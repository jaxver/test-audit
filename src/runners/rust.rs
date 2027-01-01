#![warn(clippy::all)]
//! Milestone 4.2: Rust shm bitmap + bare posix_spawn single-build schemata runner.

use crate::verdict::{
    classify_raw_outcome, rollup_site_verdict, CellOutcome, DiffSiteVerdict, InconclusiveReason,
    LanguageGateOutput, LanguageGatePlan, ProbeRecord, RawProbeOutcome, SelectedDiffSite,
    SiteGateResult, TestTraceRecord,
};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

const SCHEMATA_MOD: &str = r#"
#[doc(hidden)]
#[allow(dead_code, unused_imports)]
mod __ta_schemata {
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    static SLOT: OnceLock<usize> = OnceLock::new();
    static SHM: OnceLock<Option<std::fs::File>> = OnceLock::new();
    static HAS_SHM: AtomicBool = AtomicBool::new(false);

    fn slot() -> usize {
        *SLOT.get_or_init(|| {
            std::env::var("TA_MUTANT_ID")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        })
    }

    #[inline]
    pub fn active(site: usize) -> bool {
        slot() == site
    }

    fn shm_file() -> Option<&'static std::fs::File> {
        SHM.get_or_init(|| {
            if let Ok(fd) = std::env::var("TA_SHM_FD") {
                let path = format!("/proc/self/fd/{}", fd);
                if let Ok(file) = OpenOptions::new().write(true).open(path) {
                    HAS_SHM.store(true, Ordering::Relaxed);
                    return Some(file);
                }
            }
            if let Ok(path) = std::env::var("TA_SHM_PATH") {
                if let Ok(file) = OpenOptions::new().write(true).open(path) {
                    HAS_SHM.store(true, Ordering::Relaxed);
                    return Some(file);
                }
            }
            None
        })
        .as_ref()
    }

    #[inline]
    pub fn hit(site: usize) {
        if slot() != 0 {
            return;
        }
        if HAS_SHM.load(Ordering::Relaxed) {
            if let Some(file) = shm_file() {
                let _ = file.write_all_at(&[1u8], site as u64);
            }
        } else if let Some(file) = shm_file() {
            let _ = file.write_all_at(&[1u8], site as u64);
        }
    }
}
"#;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct FileRestoreGuard {
    saved: Vec<(PathBuf, Vec<u8>)>,
}

impl FileRestoreGuard {
    fn new() -> Self {
        Self { saved: Vec::new() }
    }

    fn record(&mut self, path: &Path) -> std::io::Result<()> {
        if self.saved.iter().any(|(p, _)| p == path) {
            return Ok(());
        }
        let bytes = fs::read(path)?;
        self.saved.push((path.to_path_buf(), bytes));
        Ok(())
    }

    fn restore(&mut self) {
        for (path, bytes) in self.saved.drain(..) {
            let _ = fs::write(&path, bytes);
        }
    }
}

impl Drop for FileRestoreGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

struct Shm {
    file: File,
    fd: Option<i32>,
    path: Option<PathBuf>,
    size: usize,
}

impl Shm {
    fn new(size: usize) -> std::io::Result<Self> {
        if let Some(file) = create_memfd() {
            file.set_len(size as u64)?;
            let fd = file.as_raw_fd();
            return Ok(Self {
                file,
                fd: Some(fd),
                path: None,
                size,
            });
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from("/dev/shm").join(format!(
            "ta_schemata_{}_{}_{}",
            std::process::id(),
            nanos,
            counter
        ));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        file.set_len(size as u64)?;
        Ok(Self {
            file,
            fd: None,
            path: Some(path),
            size,
        })
    }

    fn env_vars(&self) -> Vec<(String, String)> {
        if let Some(fd) = self.fd {
            vec![("TA_SHM_FD".to_string(), fd.to_string())]
        } else if let Some(path) = &self.path {
            vec![(
                "TA_SHM_PATH".to_string(),
                path.to_string_lossy().to_string(),
            )]
        } else {
            Vec::new()
        }
    }

    fn clear(&self) {
        let zeros = vec![0u8; self.size];
        let _ = self.file.write_all_at(&zeros, 0);
    }

    fn reached(&self, site_ids: &[u32]) -> Vec<u32> {
        let mut buf = vec![0u8; self.size];
        if self.file.read_at(&mut buf, 0).is_err() {
            return Vec::new();
        }
        let mut out: Vec<u32> = site_ids
            .iter()
            .copied()
            .filter(|id| {
                let idx = *id as usize;
                idx < buf.len() && buf[idx] == 1
            })
            .collect();
        out.sort_unstable();
        out
    }
}

impl Drop for Shm {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(unix)]
fn create_memfd() -> Option<File> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;
    let name = CString::new("ta_shm").ok()?;
    // memfd_create without MFD_CLOEXEC so test binaries inherit the fd.
    let fd = unsafe { libc::memfd_create(name.as_ptr(), 0) };
    if fd < 0 {
        return None;
    }
    unsafe {
        libc::fcntl(fd, libc::F_SETFD, 0);
    }
    Some(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn create_memfd() -> Option<File> {
    None
}

fn line_range(source: &str, line: usize) -> Option<(usize, usize)> {
    if line == 0 {
        return None;
    }
    let mut starts = vec![0usize];
    for (idx, b) in source.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    if line > starts.len() {
        return None;
    }
    let start = starts[line - 1];
    let end = if line < starts.len() {
        starts[line]
    } else {
        source.len()
    };
    Some((start, end))
}

fn locate_span(source: &str, site: &SelectedDiffSite) -> Option<(usize, usize)> {
    let before = site.before.as_str();
    if !before.is_empty() {
        if let Some((ls, le)) = line_range(source, site.line) {
            if let Some(rel) = source[ls..le].find(before) {
                let start = ls + rel;
                return Some((start, start + before.len()));
            }
        }
        if let Some(start) = source.find(before) {
            return Some((start, start + before.len()));
        }
        return None;
    }
    if site.byte_span[0] < site.byte_span[1] && site.byte_span[1] <= source.len() {
        return Some((site.byte_span[0], site.byte_span[1]));
    }
    if let Some((ls, le)) = line_range(source, site.line) {
        let line_text = &source[ls..le];
        if !site.after.is_empty() {
            if let Some(rel) = line_text.find(site.after.trim()) {
                return Some((ls + rel, ls + rel + site.after.trim().len()));
            }
        }
        let trimmed_len = line_text.trim_end().len();
        if trimmed_len > 0 {
            return Some((ls, ls + trimmed_len));
        }
    }
    None
}

fn flip_constant(text: &str) -> String {
    let s = text.trim().trim_end_matches(';').trim();
    if s == "true" {
        return "false".to_string();
    }
    if s == "false" {
        return "true".to_string();
    }
    if let Ok(n) = s.parse::<i64>() {
        return if n != 0 { "0" } else { "1" }.to_string();
    }
    if let Ok(f) = s.parse::<f64>() {
        return if f != 0.0 { "0" } else { "1" }.to_string();
    }
    if s.starts_with('"') && s.ends_with('"') {
        return "\"\"".to_string();
    }
    "Default::default()".to_string()
}

fn derive_mutation(op: &str, original: &str) -> String {
    match op {
        "relational-flip" => {
            for (from, to) in [
                ("<=", "<"),
                (">=", ">"),
                ("==", "!="),
                ("!=", "=="),
                ("<", "<="),
                (">", ">="),
            ] {
                if let Some(pos) = original.find(from) {
                    return format!("{}{}{}", &original[..pos], to, &original[pos + from.len()..]);
                }
            }
            original.to_string()
        }
        "arith-flip" => {
            for (from, to) in [("+", "-"), ("-", "+"), ("*", "/"), ("/", "*")] {
                if let Some(pos) = original.find(from) {
                    return format!("{}{}{}", &original[..pos], to, &original[pos + from.len()..]);
                }
            }
            original.to_string()
        }
        "boolean-flip" => {
            if let Some(pos) = original.find("&&") {
                format!("{}||{}", &original[..pos], &original[pos + 2..])
            } else if let Some(pos) = original.find("||") {
                format!("{}&&{}", &original[..pos], &original[pos + 2..])
            } else {
                original.to_string()
            }
        }
        "negate-condition" => format!("!({original})"),
        "remove-not" => {
            let trimmed = original.trim_start();
            if let Some(rest) = trimmed.strip_prefix('!') {
                rest.trim_start().to_string()
            } else {
                original.to_string()
            }
        }
        "constant-flip" => flip_constant(original),
        "return-constant" => {
            let t = original.trim();
            if let Some(rest) = t.strip_prefix("return") {
                let expr = rest.trim().trim_end_matches(';').trim();
                let flipped = flip_constant(expr);
                format!("return {flipped};")
            } else {
                flip_constant(original)
            }
        }
        "delete-statement" => String::new(),
        _ => original.to_string(),
    }
}

fn make_wrapper(site: &SelectedDiffSite, original: &str, mutated: &str) -> String {
    let id = site.site_id;
    let trimmed = original.trim_start();
    let is_statement = site.op == "delete-statement"
        || trimmed.starts_with("return")
        || trimmed.starts_with("let ")
        || trimmed.ends_with(';');
    if is_statement {
        let mut_stmt = if site.op == "delete-statement" && mutated.trim().is_empty() {
            String::new()
        } else if mutated.trim_start().starts_with("return")
            || mutated.trim_start().starts_with("let ")
            || mutated.trim_end().ends_with(';')
        {
            mutated.to_string()
        } else if trimmed.starts_with("return") {
            format!("return {};", mutated.trim())
        } else {
            mutated.to_string()
        };
        format!(
            "{{ crate::__ta_schemata::hit({id}); if crate::__ta_schemata::active({id}) {{ {mut_stmt} }} else {{ {{ {original} }} }} }}"
        )
    } else {
        format!(
            "({{ crate::__ta_schemata::hit({id}); if crate::__ta_schemata::active({id}) {{ {mutated} }} else {{ {original} }} }})"
        )
    }
}

fn resolve_site_file(root: &Path, file_path: &str) -> PathBuf {
    let p = Path::new(file_path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

fn find_crate_root_file(site_file: &Path, package_root: &Path) -> PathBuf {
    if let Ok(rel) = site_file.strip_prefix(package_root) {
        let first = rel.components().next().map(|c| c.as_os_str());
        if first == Some(std::ffi::OsStr::new("tests"))
            || first == Some(std::ffi::OsStr::new("benches"))
            || first == Some(std::ffi::OsStr::new("examples"))
        {
            return site_file.to_path_buf();
        }
        let lib = package_root.join("src").join("lib.rs");
        if lib.is_file() {
            return lib;
        }
        let main = package_root.join("src").join("main.rs");
        if main.is_file() {
            return main;
        }
    }
    site_file.to_path_buf()
}

fn find_package_root(site_file: &Path, workspace_root: &Path) -> PathBuf {
    let mut dir = site_file.parent().unwrap_or(workspace_root);
    loop {
        if dir.join("Cargo.toml").is_file() {
            return dir.to_path_buf();
        }
        if dir == workspace_root {
            break;
        }
        match dir.parent() {
            Some(parent) if parent.starts_with(workspace_root) => dir = parent,
            _ => break,
        }
    }
    workspace_root.to_path_buf()
}

fn inject_schemata(
    root: &Path,
    sites: &[SelectedDiffSite],
    guard: &mut FileRestoreGuard,
    diagnostics: &mut Vec<String>,
) {
    let mut by_file: HashMap<PathBuf, Vec<&SelectedDiffSite>> = HashMap::new();
    for site in sites {
        let p = resolve_site_file(root, &site.file_path);
        by_file.entry(p).or_default().push(site);
    }
    let mut root_files: HashSet<PathBuf> = HashSet::new();
    for (file_path, file_sites) in &by_file {
        let original = match fs::read_to_string(file_path) {
            Ok(s) => s,
            Err(e) => {
                diagnostics.push(format!(
                    "inject failed reading {}: {e}",
                    file_path.display()
                ));
                continue;
            }
        };
        let mut replacements: Vec<(usize, usize, String)> = Vec::new();
        for site in file_sites.iter().copied() {
            let (start, end) = match locate_span(&original, site) {
                Some(span) => span,
                None => {
                    diagnostics.push(format!(
                        "site {} span not found in {}",
                        site.site_id,
                        file_path.display()
                    ));
                    let pkg = find_package_root(file_path, root);
                    root_files.insert(find_crate_root_file(file_path, &pkg));
                    continue;
                }
            };
            let original_slice = &original[start..end];
            let mutated = if site.after.is_empty() {
                derive_mutation(&site.op, original_slice)
            } else {
                site.after.clone()
            };
            let wrapped = make_wrapper(site, original_slice, &mutated);
            replacements.push((start, end, wrapped));
            let pkg = find_package_root(file_path, root);
            root_files.insert(find_crate_root_file(file_path, &pkg));
        }
        replacements.sort_by_key(|(start, _, _)| *start);
        let mut overlap = false;
        for pair in replacements.windows(2) {
            if pair[0].1 > pair[1].0 {
                overlap = true;
            }
        }
        if overlap {
            diagnostics.push(format!(
                "overlapping schema sites skipped in {}",
                file_path.display()
            ));
            continue;
        }
        if replacements.is_empty() {
            continue;
        }
        let mut out = String::with_capacity(original.len() + 512);
        let mut cursor = 0usize;
        for (start, end, rep) in &replacements {
            if *start > original.len() || *end > original.len() || *start < cursor {
                continue;
            }
            out.push_str(&original[cursor..*start]);
            out.push_str(rep);
            cursor = *end;
        }
        out.push_str(&original[cursor..]);
        if guard.record(file_path).is_err() || fs::write(file_path, out).is_err() {
            diagnostics.push(format!("inject failed writing {}", file_path.display()));
        }
    }
    for root_file in root_files {
        let current = match fs::read_to_string(&root_file) {
            Ok(s) => s,
            Err(_) => continue,
        };
        if current.contains("mod __ta_schemata") {
            continue;
        }
        let mut updated = current;
        updated.push_str(SCHEMATA_MOD);
        if guard.record(&root_file).is_err() || fs::write(&root_file, updated).is_err() {
            diagnostics.push(format!(
                "inject failed appending module to {}",
                root_file.display()
            ));
        }
    }
}

fn run_captured(mut cmd: Command, timeout: Duration) -> (bool, bool, String, u64) {
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "ta_probe_{}_{}",
        std::process::id(),
        counter
    ));
    let out_path = base.with_extension("out");
    let err_path = base.with_extension("err");
    if let Ok(f) = File::create(&out_path) {
        cmd.stdout(Stdio::from(f));
    }
    if let Ok(f) = File::create(&err_path) {
        cmd.stderr(Stdio::from(f));
    }
    cmd.stdin(Stdio::null());
    let start = Instant::now();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_file(&out_path);
            let _ = fs::remove_file(&err_path);
            return (
                false,
                false,
                format!("spawn failed: {e}"),
                start.elapsed().as_millis() as u64,
            );
        }
    };
    let mut timed_out = false;
    let mut status = None;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                status = Some(st);
                break;
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => break,
        }
    }
    let elapsed = start.elapsed().as_millis() as u64;
    let mut output = String::new();
    if let Ok(bytes) = fs::read(&out_path) {
        output.push_str(&String::from_utf8_lossy(&bytes));
    }
    if let Ok(bytes) = fs::read(&err_path) {
        output.push_str(&String::from_utf8_lossy(&bytes));
    }
    let _ = fs::remove_file(&out_path);
    let _ = fs::remove_file(&err_path);
    let success = !timed_out && status.is_some_and(|s| s.success());
    (success, timed_out, output, elapsed)
}

fn classify_rust_output(output: &str, timed_out: bool) -> RawProbeOutcome {
    if timed_out {
        return RawProbeOutcome::TimedOut;
    }
    let lower = output.to_ascii_lowercase();
    if lower.contains("assertion")
        || (lower.contains("left:") && lower.contains("right:"))
        || lower.contains("should panic")
        || lower.contains("did not panic")
    {
        return RawProbeOutcome::AssertionFailure;
    }
    if lower.contains("unwrap()")
        || lower.contains("index out of bounds")
        || lower.contains("slice index")
        || lower.contains("out of range")
    {
        return RawProbeOutcome::GuardedDownstreamException;
    }
    RawProbeOutcome::OtherCrash
}

fn list_tests(bin: &Path) -> Vec<(String, bool)> {
    let mut list_cmd = Command::new(bin);
    list_cmd.arg("--list");
    let (_, _, out, _) = run_captured(list_cmd, Duration::from_secs(10));
    let names: Vec<String> = out
        .lines()
        .filter_map(|line| line.trim().strip_suffix(": test").map(|s| s.to_string()))
        .collect();
    let mut ignored_cmd = Command::new(bin);
    ignored_cmd.args(["--list", "--ignored"]);
    let (_, _, ignored_out, _) =
        run_captured(ignored_cmd, Duration::from_secs(10));
    let ignored: HashSet<String> = ignored_out
        .lines()
        .filter_map(|line| line.trim().strip_suffix(": test").map(|s| s.to_string()))
        .collect();
    names
        .into_iter()
        .map(|n| {
            let ign = ignored.contains(&n);
            (n, ign)
        })
        .collect()
}

fn parse_artifacts(stdout: &str, root: &Path) -> Vec<(PathBuf, String, PathBuf)> {
    let mut out = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for line in stdout.lines() {
        let value: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if value.get("reason").and_then(|v| v.as_str()) != Some("compiler-artifact") {
            continue;
        }
        let is_test = value
            .pointer("/profile/test")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !is_test {
            continue;
        }
        let exe = match value.get("executable").and_then(|v| v.as_str()) {
            Some(e) if !e.is_empty() => PathBuf::from(e),
            _ => continue,
        };
        if !seen.insert(exe.clone()) {
            continue;
        }
        let name = value
            .pointer("/target/name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let src_raw = value
            .pointer("/target/src_path")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let src_path = if Path::new(src_raw).is_absolute() {
            PathBuf::from(src_raw)
        } else {
            root.join(src_raw)
        };
        out.push((exe, name, src_path));
    }
    out
}

fn rel_path_string(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn target_matches_trace(
    trace_files: &[String],
    target_name: &str,
    src_path: &Path,
    root: &Path,
) -> bool {
    if trace_files.is_empty() {
        return true;
    }
    let rel = rel_path_string(src_path, root);
    for raw in trace_files {
        let entry = raw.trim().trim_start_matches("./").replace('\\', "/");
        if entry.is_empty() {
            continue;
        }
        if entry == target_name || entry == rel {
            return true;
        }
        if rel.ends_with(&format!("/{entry}")) || entry.ends_with(&format!("/{rel}")) {
            return true;
        }
        let stem = Path::new(&entry)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if !stem.is_empty() && stem == target_name {
            return true;
        }
    }
    false
}

fn tokens(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            out.insert(current.to_lowercase());
            current.clear();
        }
    }
    if !current.is_empty() {
        out.insert(current.to_lowercase());
    }
    out
}

fn sapient_score(site: &SelectedDiffSite, test_id: &str, test_source: &str) -> i64 {
    let site_text = format!("{} {} {}", site.before, site.after, site.symbol);
    let site_tokens = tokens(&site_text);
    let mut test_tokens = tokens(test_id);
    test_tokens.extend(tokens(test_source));
    let overlap = site_tokens.intersection(&test_tokens).count() as i64;
    overlap * 2
}

struct DiscoveredTest {
    bin: PathBuf,
    name: String,
    src_path: PathBuf,
    ignored: bool,
}

fn order_reach(
    site: &SelectedDiffSite,
    discovered: &[DiscoveredTest],
    traces: &[TestTraceRecord],
    root: &Path,
    delta_ids: &[String],
) -> Vec<usize> {
    let mut scored: Vec<(i64, usize, usize)> = Vec::new();
    for (idx, trace) in traces.iter().enumerate() {
        if !trace.reached_site_ids.contains(&site.site_id) {
            continue;
        }
        let tc = &discovered[idx];
        let src = fs::read_to_string(root.join(&tc.src_path)).unwrap_or_default();
        let score = sapient_score(site, &tc.name, &src);
        let delta_pos = delta_ids
            .iter()
            .position(|d| d == &tc.name || d.ends_with(&tc.name))
            .unwrap_or(usize::MAX / 2);
        scored.push((score, delta_pos, idx));
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    scored.into_iter().map(|row| row.2).collect()
}

fn idle_output(
    plan: &LanguageGatePlan,
    reason: InconclusiveReason,
    diagnostics: Vec<String>,
    build_ms: u64,
) -> LanguageGateOutput {
    let site_results = plan
        .sites
        .iter()
        .map(|site| SiteGateResult {
            site: site.clone(),
            verdict: DiffSiteVerdict::VerificationInconclusive { reason },
            reached_tests: Vec::new(),
            probes: Vec::new(),
            elapsed_ms: 0,
        })
        .collect();
    LanguageGateOutput {
        language: plan.language.clone(),
        site_results,
        test_traces: Vec::new(),
        build_ms,
        trace_ms: 0,
        probe_ms: 0,
        diagnostics,
    }
}

/// Run the Rust schemata gate and return its LanguageGateOutput.
pub fn run_rust_gate(root: &Path, plan: &LanguageGatePlan) -> LanguageGateOutput {
    let mut diagnostics: Vec<String> = Vec::new();
    let mut guard = FileRestoreGuard::new();
    inject_schemata(root, &plan.sites, &mut guard, &mut diagnostics);

    let build_start = Instant::now();
    let mut cargo_args = vec!["test", "--no-run", "--message-format=json"];
    if std::env::var("CARGO_NET_OFFLINE")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
        .unwrap_or(false)
    {
        cargo_args.push("--offline");
    }
    let build_output = Command::new("cargo")
        .args(&cargo_args)
        .current_dir(root)
        .env("CARGO_TERM_COLOR", "never")
        .stdin(Stdio::null())
        .output();
    let build_ms = build_start.elapsed().as_millis() as u64;
    let build = match build_output {
        Ok(out) if out.status.success() => out,
        Ok(out) => {
            guard.restore();
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: String = stderr
                .chars()
                .rev()
                .take(1000)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            diagnostics.push(format!("cargo test --no-run failed: {tail}"));
            return idle_output(
                plan,
                InconclusiveReason::SchemataCompileFailed,
                diagnostics,
                build_ms,
            );
        }
        Err(e) => {
            guard.restore();
            diagnostics.push(format!("failed to spawn cargo: {e}"));
            return idle_output(
                plan,
                InconclusiveReason::SchemataCompileFailed,
                diagnostics,
                build_ms,
            );
        }
    };
    guard.restore();
    let stdout = String::from_utf8_lossy(&build.stdout);
    let artifacts = parse_artifacts(&stdout, root);
    if artifacts.is_empty() {
        diagnostics.push("no test executables from cargo".to_string());
        return idle_output(
            plan,
            InconclusiveReason::SchemataCompileFailed,
            diagnostics,
            build_ms,
        );
    }

    let all_tests: Vec<DiscoveredTest> = artifacts
        .iter()
        .flat_map(|(exe, _name, src)| {
            list_tests(exe)
                .into_iter()
                .map(move |(tname, ignored)| DiscoveredTest {
                    bin: exe.clone(),
                    name: tname,
                    src_path: src.clone(),
                    ignored,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut discovered: Vec<DiscoveredTest> = all_tests
        .iter()
        .filter(|tc| {
            let target_name = artifacts
                .iter()
                .find(|(exe, _, _)| exe == &tc.bin)
                .map(|(_, name, _)| name.as_str())
                .unwrap_or("");
            target_matches_trace(&plan.trace_test_files, target_name, &tc.src_path, root)
        })
        .map(|tc| DiscoveredTest {
            bin: tc.bin.clone(),
            name: tc.name.clone(),
            src_path: tc.src_path.clone(),
            ignored: tc.ignored,
        })
        .collect();
    if discovered.is_empty() && !all_tests.is_empty() {
        diagnostics.push("no trace target matched; tracing all tests".to_string());
        discovered = all_tests;
    }

    // Order Stage A (PR-touched + 1-hop) tests ahead of Stage B (outer cone) tests.
    let stage_a_files = if !plan.stage_a_test_files.is_empty() {
        &plan.stage_a_test_files
    } else {
        &plan.trace_test_files
    };
    let mut stage_a_tests: Vec<DiscoveredTest> = Vec::new();
    let mut stage_b_tests: Vec<DiscoveredTest> = Vec::new();
    for tc in discovered {
        let target_name = artifacts
            .iter()
            .find(|(exe, _, _)| exe == &tc.bin)
            .map(|(_, name, _)| name.as_str())
            .unwrap_or("");
        if plan.stage_b_test_files.is_empty()
            || target_matches_trace(stage_a_files, target_name, &tc.src_path, root)
            || plan.delta_test_ids.iter().any(|d| d.ends_with(&tc.name))
        {
            stage_a_tests.push(tc);
        } else {
            stage_b_tests.push(tc);
        }
    }
    let mut ordered_discovered: Vec<DiscoveredTest> = Vec::new();
    ordered_discovered.extend(stage_a_tests);
    let stage_a_count = ordered_discovered.len();
    ordered_discovered.extend(stage_b_tests);
    let discovered = ordered_discovered;

    let max_site = plan
        .sites
        .iter()
        .map(|s| s.site_id)
        .max()
        .unwrap_or(0) as usize;
    let shm_size = (max_site + 1).max(64);
    let shm = match Shm::new(shm_size) {
        Ok(s) => s,
        Err(e) => {
            diagnostics.push(format!("failed to allocate shm: {e}"));
            return idle_output(
                plan,
                InconclusiveReason::SchemataCompileFailed,
                diagnostics,
                build_ms,
            );
        }
    };
    let site_ids: Vec<u32> = plan.sites.iter().map(|s| s.site_id).collect();
    let shm_env = shm.env_vars();

    let overall_start = Instant::now();
    let budget_dur = Duration::from_millis(plan.gate_budget_ms);
    let trace_ceiling = if plan.gate_budget_ms > 0 {
        Some(overall_start + budget_dur.mul_f64(0.60))
    } else {
        None
    };
    let overall_deadline = if plan.gate_budget_ms > 0 {
        Some(overall_start + budget_dur)
    } else {
        None
    };
    let mut traces: Vec<TestTraceRecord> = Vec::new();
    let mut trace_ms: u64 = 0;
    let mut probe_ms_total: u64 = 0;
    let mut trace_budget_hit = false;

    let run_trace = |tc: &DiscoveredTest| -> TestTraceRecord {
        shm.clear();
        let mut cmd = Command::new(&tc.bin);
        cmd.arg(&tc.name)
            .arg("--exact")
            .arg("--test-threads=1")
            .arg("--nocapture")
            .current_dir(root)
            .env("TA_MUTANT_ID", "0");
        for (k, v) in &shm_env {
            cmd.env(k, v);
        }
        let timeout = trace_ceiling
            .map(|d| {
                d.saturating_duration_since(Instant::now())
                    .min(Duration::from_secs(30))
                    .max(Duration::from_millis(500))
            })
            .unwrap_or_else(|| Duration::from_secs(30));
        let (success, timed_out, _out, elapsed) = run_captured(cmd, timeout);
        let passed = success && !timed_out;
        let reached = shm.reached(&site_ids);
        let prod_hits = reached.len() as u32;
        TestTraceRecord {
            test_id: tc.name.clone(),
            file_path: rel_path_string(&tc.src_path, root),
            was_skipped: tc.ignored,
            passed,
            baseline_ms: elapsed,
            reached_site_ids: reached,
            prod_frames_hit: if passed { prod_hits.max(1) } else { prod_hits },
            assertions_executed: if passed { 1 } else { 0 },
            traced_error_branches: 0,
            traced_negative_return_branches: 0,
            has_static_sut_ref: plan.delta_test_ids.iter().any(|d| d.ends_with(&tc.name)),
        }
    };

    let mut ordered_sites: Vec<&SelectedDiffSite> = plan.sites.iter().collect();
    ordered_sites.sort_by(|a, b| {
        b.survival_score
            .partial_cmp(&a.survival_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    struct RustSiteAccum {
        reached_indices: Vec<usize>,
        probes: Vec<ProbeRecord>,
        killed: Option<(String, u32)>,
        probe_budget_hit: bool,
        elapsed_ms: u64,
    }
    let mut accum_by_site: HashMap<u32, RustSiteAccum> = plan
        .sites
        .iter()
        .map(|s| {
            (
                s.site_id,
                RustSiteAccum {
                    reached_indices: Vec::new(),
                    probes: Vec::new(),
                    killed: None,
                    probe_budget_hit: false,
                    elapsed_ms: 0,
                },
            )
        })
        .collect();

    let probe_new_range = |start_idx: usize,
                               traces: &[TestTraceRecord],
                               accum_by_site: &mut HashMap<u32, RustSiteAccum>,
                               probe_ms_total: &mut u64| {
        for site in &ordered_sites {
            let Some(accum) = accum_by_site.get_mut(&site.site_id) else {
                continue;
            };
            if accum.killed.is_some() {
                continue;
            }
            let site_start = Instant::now();
            let all_reach = order_reach(site, &discovered, traces, root, &plan.delta_test_ids);
            let new_reach: Vec<usize> = all_reach
                .into_iter()
                .filter(|&idx| idx >= start_idx && !accum.reached_indices.contains(&idx))
                .collect();
            if new_reach.is_empty() {
                continue;
            }
            for &idx in &new_reach {
                accum.reached_indices.push(idx);
            }
            for &idx in &new_reach {
                let budget_exhausted = overall_deadline
                    .map(|dl| Instant::now() >= dl)
                    .unwrap_or(true);
                if budget_exhausted {
                    accum.probe_budget_hit = true;
                    break;
                }
                let tc = &discovered[idx];
                let baseline_ms = traces[idx].baseline_ms;
                let timeout_ms = baseline_ms.saturating_mul(3).max(250);
                let mut cmd = Command::new(&tc.bin);
                cmd.arg(&tc.name)
                    .arg("--exact")
                    .arg("--test-threads=1")
                    .arg("--nocapture")
                    .current_dir(root)
                    .env("TA_MUTANT_ID", site.site_id.to_string());
                for (k, v) in &shm_env {
                    cmd.env(k, v);
                }
                let (success, timed_out, output, elapsed) =
                    run_captured(cmd, Duration::from_millis(timeout_ms));
                *probe_ms_total += elapsed;
                let raw = if success && !timed_out {
                    RawProbeOutcome::Passed
                } else {
                    classify_rust_output(&output, timed_out)
                };
                let outcome = classify_raw_outcome(site.role, raw);
                let killed = matches!(outcome, CellOutcome::AssertKill { .. });
                accum.probes.push(ProbeRecord {
                    test_id: tc.name.clone(),
                    outcome,
                    elapsed_ms: elapsed,
                });
                if killed {
                    accum.killed = Some((tc.name.clone(), accum.probes.len() as u32));
                    break;
                }
            }
            accum.elapsed_ms += site_start.elapsed().as_millis() as u64;
        }
    };

    // Stage A: trace direct tests up to 60% trace ceiling, then probe immediately.
    let ta0 = Instant::now();
    for (idx, tc) in discovered.iter().take(stage_a_count).enumerate() {
        if let Some(dl) = trace_ceiling {
            if Instant::now() >= dl {
                trace_budget_hit = true;
                diagnostics.push(format!(
                    "gate_budget_exceeded: rust stage_a trace stopped at {}/{} tests",
                    idx, stage_a_count
                ));
                break;
            }
        }
        traces.push(run_trace(tc));
    }
    trace_ms += ta0.elapsed().as_millis() as u64;
    probe_new_range(0, &traces, &mut accum_by_site, &mut probe_ms_total);

    // Stage B: trace outer cone tests only if open sites remain and trace ceiling allows.
    let any_open = plan.sites.iter().any(|s| {
        accum_by_site
            .get(&s.site_id)
            .map(|a| a.killed.is_none())
            .unwrap_or(false)
    });
    if any_open && stage_a_count < discovered.len() {
        let b_start = traces.len();
        let tb0 = Instant::now();
        for (offset, tc) in discovered.iter().skip(stage_a_count).enumerate() {
            if let Some(dl) = trace_ceiling {
                if Instant::now() >= dl {
                    trace_budget_hit = true;
                    diagnostics.push(format!(
                        "gate_budget_exceeded: rust stage_b trace stopped at {}/{} tests",
                        stage_a_count + offset,
                        discovered.len()
                    ));
                    break;
                }
            }
            traces.push(run_trace(tc));
        }
        trace_ms += tb0.elapsed().as_millis() as u64;
        if traces.len() > b_start {
            probe_new_range(b_start, &traces, &mut accum_by_site, &mut probe_ms_total);
        }
    }

    let site_results: Vec<SiteGateResult> = plan
        .sites
        .iter()
        .map(|site| {
            let accum = accum_by_site.remove(&site.site_id).unwrap_or(RustSiteAccum {
                reached_indices: Vec::new(),
                probes: Vec::new(),
                killed: None,
                probe_budget_hit: false,
                elapsed_ms: 0,
            });
            let reached_tests: Vec<String> = accum
                .reached_indices
                .iter()
                .map(|&idx| discovered[idx].name.clone())
                .collect();
            let verdict = if let Some((killer_test, probes_run)) = accum.killed {
                DiffSiteVerdict::Killed {
                    killer_test,
                    probes_run,
                }
            } else if reached_tests.is_empty() {
                if trace_budget_hit {
                    DiffSiteVerdict::VerificationInconclusive {
                        reason: InconclusiveReason::GateBudgetExceeded,
                    }
                } else {
                    rollup_site_verdict(site.role, 0, &accum.probes, &plan.cone)
                }
            } else if accum.probes.is_empty() && accum.probe_budget_hit {
                DiffSiteVerdict::VerificationInconclusive {
                    reason: InconclusiveReason::GateBudgetExceeded,
                }
            } else {
                rollup_site_verdict(
                    site.role,
                    reached_tests.len() as u32,
                    &accum.probes,
                    &plan.cone,
                )
            };
            SiteGateResult {
                site: site.clone(),
                verdict,
                reached_tests,
                probes: accum.probes,
                elapsed_ms: accum.elapsed_ms,
            }
        })
        .collect();
    LanguageGateOutput {
        language: plan.language.clone(),
        site_results,
        test_traces: traces,
        build_ms,
        trace_ms,
        probe_ms: probe_ms_total,
        diagnostics,
    }
}
