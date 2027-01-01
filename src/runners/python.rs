#![warn(clippy::all)]
//! Milestone 4.2: Pre-pool single-threaded Python 3.12+ fork zygote driver.

use crate::verdict::{
    DiffSiteVerdict, InconclusiveReason, LanguageGateOutput, LanguageGatePlan, SiteGateResult,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Locate the bundled ml/zygote_py.py driver for a workspace.
pub fn resolve_zygote_py(root: &Path) -> PathBuf {
    let local = root.join("ml").join("zygote_py.py");
    if local.is_file() {
        return local;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("ml")
        .join("zygote_py.py");
    if manifest.is_file() {
        return manifest;
    }
    local
}

fn degrade(
    plan: &LanguageGatePlan,
    reason: InconclusiveReason,
    diagnostic: String,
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
        build_ms: 0,
        trace_ms: 0,
        probe_ms: 0,
        diagnostics: vec![diagnostic],
    }
}

fn git_common_repo_root(root: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "--git-common-dir"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(&raw);
    let abs = if p.is_absolute() { p } else { root.join(p) };
    let canon = abs.canonicalize().ok()?;
    canon.parent().map(Path::to_path_buf)
}

fn push_unique(out: &mut Vec<PathBuf>, p: PathBuf) {
    if !out.iter().any(|x| x == &p) {
        out.push(p);
    }
}

fn collect_venvs_in_root(search_root: &Path, plan: &LanguageGatePlan, out: &mut Vec<PathBuf>) {
    let search_root = search_root
        .canonicalize()
        .unwrap_or_else(|_| search_root.to_path_buf());
    for tf in &plan.trace_test_files {
        let p = Path::new(tf);
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            search_root.join(p)
        };
        let Some(mut dir) = abs.parent().map(Path::to_path_buf) else {
            continue;
        };
        loop {
            let candidate = dir.join(".venv").join("bin").join("python");
            if candidate.is_file() {
                push_unique(out, candidate);
            }
            if dir == search_root {
                break;
            }
            match dir.parent() {
                Some(parent) if parent.starts_with(&search_root) => dir = parent.to_path_buf(),
                _ => break,
            }
        }
    }
    for site in &plan.sites {
        let abs = search_root.join(&site.file_path);
        let Some(mut dir) = abs.parent().map(Path::to_path_buf) else {
            continue;
        };
        loop {
            let candidate = dir.join(".venv").join("bin").join("python");
            if candidate.is_file() {
                push_unique(out, candidate);
            }
            if dir == search_root {
                break;
            }
            match dir.parent() {
                Some(parent) if parent.starts_with(&search_root) => dir = parent.to_path_buf(),
                _ => break,
            }
        }
    }
    let direct = search_root.join(".venv").join("bin").join("python");
    if direct.is_file() {
        push_unique(out, direct);
    }
}

fn discover_nested_venvs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name == ".venv" {
            let py = path.join("bin").join("python");
            if py.is_file() {
                push_unique(out, py);
            }
            continue;
        }
        if name.starts_with('.')
            || matches!(
                name,
                "node_modules" | "target" | "bin" | "obj" | "__pycache__" | "dist" | "build"
            )
        {
            continue;
        }
        discover_nested_venvs(&path, depth + 1, out);
    }
}

fn python_candidates(
    root: &Path,
    plan: &LanguageGatePlan,
    python_override: Option<&Path>,
) -> Vec<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = python_override {
        push_unique(&mut cands, p.to_path_buf());
        return cands;
    }
    if let Ok(env_py) = std::env::var("TEST_AUDIT_PYTHON") {
        if !env_py.trim().is_empty() {
            push_unique(&mut cands, PathBuf::from(env_py));
        }
    }
    collect_venvs_in_root(root, plan, &mut cands);
    let common_root = git_common_repo_root(root);
    if let Some(ref cr) = common_root {
        if cr != root {
            collect_venvs_in_root(cr, plan, &mut cands);
        }
    }
    discover_nested_venvs(root, 0, &mut cands);
    if let Some(ref cr) = common_root {
        if cr != root {
            discover_nested_venvs(cr, 0, &mut cands);
        }
    }
    push_unique(&mut cands, PathBuf::from("python3"));
    cands
}

fn resolve_valid_python(
    root: &Path,
    plan: &LanguageGatePlan,
    python_override: Option<&Path>,
) -> Result<PathBuf, String> {
    let cands = python_candidates(root, plan, python_override);
    for cand in &cands {
        if runtime_is_valid(cand) {
            return Ok(cand.clone());
        }
    }
    let first = cands
        .first()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "python3".to_string());
    Err(format!(
        "python runtime {} missing or <3.12 or pytest unavailable",
        first
    ))
}

fn runtime_is_valid(python: &Path) -> bool {
    const CHECK: &str = "import sys\nif sys.version_info < (3, 12): sys.exit(2)\ntry:\n    import pytest\nexcept Exception:\n    sys.exit(3)\n";
    match Command::new(python)
        .arg("-c")
        .arg(CHECK)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(status) => status.success(),
        Err(_) => false,
    }
}

/// Run the Python zygote gate and return its LanguageGateOutput.
pub fn run_python_gate(
    root: &Path,
    plan: &LanguageGatePlan,
    python_override: Option<&Path>,
) -> LanguageGateOutput {
    let python = match resolve_valid_python(root, plan, python_override) {
        Ok(p) => p,
        Err(msg) => {
            return degrade(plan, InconclusiveReason::MissingRuntimeEnv, msg);
        }
    };
    let plan_json = match serde_json::to_vec(plan) {
        Ok(v) => v,
        Err(e) => {
            return degrade(
                plan,
                InconclusiveReason::SchemataCompileFailed,
                format!("failed to serialize plan: {e}"),
            );
        }
    };
    let script = resolve_zygote_py(root);
    if !script.is_file() {
        return degrade(
            plan,
            InconclusiveReason::MissingRuntimeEnv,
            format!("zygote driver not found at {}", script.display()),
        );
    }
    let mut child = match Command::new(&python)
        .arg(&script)
        .arg("--root")
        .arg(root)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return degrade(
                plan,
                InconclusiveReason::MissingRuntimeEnv,
                format!("failed to spawn python zygote: {e}"),
            );
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&plan_json);
    }
    match child.wait_with_output() {
        Ok(out) => {
            if let Ok(parsed) = serde_json::from_slice::<LanguageGateOutput>(&out.stdout) {
                return parsed;
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: String = stderr.chars().rev().take(500).collect::<String>().chars().rev().collect();
            degrade(
                plan,
                InconclusiveReason::SchemataCompileFailed,
                format!("zygote output unparseable: {tail}"),
            )
        }
        Err(e) => degrade(
            plan,
            InconclusiveReason::SchemataCompileFailed,
            format!("zygote wait failed: {e}"),
        ),
    }
}
