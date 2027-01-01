#![warn(clippy::all)]
//! Model tier routing (`fast` | `cascade` | `deep`) and optional pure-Rust `candle` runtime
//! for the 137M `NomicBert` (`CodeRankEmbed`) cross-encoder student + fusion GBDT.

use crate::dump::{DumpRecord, TaintSignals};
use crate::model::ModelFinding;
use crate::native_xgb::{
    extract_v32_clean_features, CompactTree, LangThresholds, NativeCalibrator, SchemaVersion,
    V32_CLEAN_FEATURE_NAMES,
};
use crate::rules::ToolError;
use serde::{Deserialize, Deserializer};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_NEURAL_VERSION: &str = "v3.2";
pub const FALLBACK_NEURAL_VERSION: &str = "v2.2.1";
pub const DEFAULT_TAU_ROUTE_AUDIT: f64 = 0.20;
pub const DEFAULT_TAU_ROUTE_BLOCK: f64 = 0.55;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelTier {
    #[default]
    Fast,
    Cascade,
    Deep,
}

impl ModelTier {
    pub fn parse(raw: &str) -> Result<Self, ToolError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "cascade" => Ok(Self::Cascade),
            "deep" => Ok(Self::Deep),
            other => Err(ToolError(format!(
                "invalid --model-tier '{other}' (expected fast, cascade, or deep)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Cascade => "cascade",
            Self::Deep => "deep",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct CascadeConfig {
    #[serde(default = "default_tau_route_audit")]
    pub tau_route_audit: f64,
    #[serde(default = "default_tau_route_block")]
    pub tau_route_block: f64,
    #[serde(default)]
    pub tau_route_balanced: Option<f64>,
}

fn default_tau_route_audit() -> f64 {
    DEFAULT_TAU_ROUTE_AUDIT
}

fn default_tau_route_block() -> f64 {
    DEFAULT_TAU_ROUTE_BLOCK
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            tau_route_audit: DEFAULT_TAU_ROUTE_AUDIT,
            tau_route_block: DEFAULT_TAU_ROUTE_BLOCK,
            tau_route_balanced: None,
        }
    }
}

pub fn load_cascade_config(root: &Path) -> CascadeConfig {
    const RELS: [&str; 2] = [
        "models/v32_cascade_config.json",
        "models/v221_cascade_config.json",
    ];
    for rel in RELS {
        let mut candidates = vec![root.join(rel)];
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join(rel));
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut dir = exe.parent();
            for _ in 0..3 {
                if let Some(d) = dir {
                    candidates.push(d.join(rel));
                    dir = d.parent();
                } else {
                    break;
                }
            }
        }
        candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel));
        for p in candidates {
            if p.is_file() {
                if let Ok(text) = fs::read_to_string(&p) {
                    if let Ok(cfg) = serde_json::from_str::<CascadeConfig>(&text) {
                        return cfg;
                    }
                }
            }
        }
    }
    CascadeConfig::default()
}

pub fn resolve_neural_model_dir(explicit: Option<&Path>, version: &str) -> Result<PathBuf, ToolError> {
    if let Some(p) = explicit {
        if p.is_dir() {
            return Ok(p.to_path_buf());
        }
        return Err(ToolError(format!(
            "--neural-model-dir directory not found: {}",
            p.display()
        )));
    }
    let versions: Vec<&str> = if version == DEFAULT_NEURAL_VERSION {
        vec![version, FALLBACK_NEURAL_VERSION]
    } else {
        vec![version]
    };
    if let Ok(env_dir) = std::env::var("TEST_AUDIT_MODEL_CACHE") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let base = PathBuf::from(trimmed);
            if base.join("manifest.json").is_file() || base.join("student.safetensors").is_file() {
                return Ok(base);
            }
            for ver in &versions {
                let ver_dir = base.join(ver);
                if ver_dir.is_dir() {
                    return Ok(ver_dir);
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        for ver in &versions {
            let p = PathBuf::from(&home)
                .join(".cache")
                .join("test-audit")
                .join("models")
                .join(ver);
            if p.is_dir() {
                return Ok(p);
            }
        }
    }
    Err(ToolError(format!(
        "neural model weights not found for version '{version}'. \
         Download them with `huggingface-cli download jaxver/test-audit --revision v3.2.1 \
         --local-dir ~/.cache/test-audit/models/{version}`, or pass --neural-model-dir <DIR>, \
         set TEST_AUDIT_MODEL_CACHE, or use --model-tier fast."
    )))
}

#[derive(Clone, Debug, Deserialize)]
pub struct NeuralConfig {
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub n_inner: usize,
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_epsilon: f64,
    #[serde(default = "default_rope_base")]
    pub rotary_emb_base: f64,
    #[serde(default = "default_max_len")]
    pub max_len: usize,
    #[serde(default = "default_test_cap")]
    pub test_cap: usize,
    #[serde(default = "default_pair_order")]
    pub pair_order: String,
    #[serde(default)]
    pub sut_anchor: Option<usize>,
    #[serde(default)]
    pub n_positions: Option<usize>,
    #[serde(default)]
    pub dtype: Option<String>,
}

fn default_type_vocab_size() -> usize { 2 }
fn default_ln_eps() -> f64 { 1e-12 }
fn default_rope_base() -> f64 { 1000.0 }
fn default_max_len() -> usize { 2048 }
fn default_test_cap() -> usize { 768 }
fn default_pair_order() -> String { "assertion_first".to_string() }

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ManifestFileEntry {
    Hash(String),
    Meta { sha256: String },
}

impl ManifestFileEntry {
    pub fn sha256(&self) -> &str {
        match self {
            Self::Hash(s) => s.as_str(),
            Self::Meta { sha256 } => sha256.as_str(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct NeuralManifest {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub files: HashMap<String, ManifestFileEntry>,
}

fn de_opt_tau<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(match v {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Number(n)) => n.as_f64(),
        Some(serde_json::Value::Object(m)) => m.get("threshold").and_then(|x| x.as_f64()),
        _ => None,
    })
}

#[derive(Debug, Deserialize)]
pub struct FusionModelSet {
    pub base_score: f64,
    pub trees: Vec<CompactTree>,
}

#[derive(Debug, Deserialize)]
pub struct StudentFusionBundle {
    pub schema_version: SchemaVersion,
    #[serde(default)]
    pub kind: String,
    pub feature_names: Vec<String>,
    pub calibrators: Vec<NativeCalibrator>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_block: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_audit: Option<f64>,
    #[serde(default)]
    pub tau_by_language: HashMap<String, LangThresholds>,
    #[serde(default)]
    pub per_language_offsets: HashMap<String, f64>,
    #[serde(default)]
    pub tau_route_audit: Option<f64>,
    #[serde(default)]
    pub tau_route_block: Option<f64>,
    pub models: Vec<FusionModelSet>,
}

pub struct FusionScorer {
    bundle: StudentFusionBundle,
    /// `None` means `z_student` logit; `Some(idx)` indexes into `V32_CLEAN_FEATURE_NAMES`.
    feature_map: Vec<Option<usize>>,
    base_margins: Vec<f64>,
}

impl FusionScorer {
    pub fn from_path(path: &Path) -> Result<Self, ToolError> {
        let text = fs::read_to_string(path)
            .map_err(|e| ToolError(format!("fusion bundle read failed ({}): {e}", path.display())))?;
        let bundle: StudentFusionBundle = serde_json::from_str(&text)
            .map_err(|e| ToolError(format!("fusion bundle parse failed ({}): {e}", path.display())))?;
        Self::from_bundle(bundle)
    }

    pub fn from_bundle(bundle: StudentFusionBundle) -> Result<Self, ToolError> {
        let _ = bundle.schema_version;
        if bundle.models.is_empty() || bundle.models.len() != bundle.calibrators.len() {
            return Err(ToolError(format!(
                "fusion bundle models ({}) and calibrators ({}) must be non-empty and equal",
                bundle.models.len(),
                bundle.calibrators.len()
            )));
        }
        let mut feature_map = Vec::with_capacity(bundle.feature_names.len());
        for name in &bundle.feature_names {
            if name == "z_student" || name == "z_cross" {
                feature_map.push(None);
            } else if let Some(i) = V32_CLEAN_FEATURE_NAMES.iter().position(|n| n == name) {
                feature_map.push(Some(i));
            } else {
                return Err(ToolError(format!("unknown fusion bundle feature: {name}")));
            }
        }
        let mut base_margins = Vec::with_capacity(bundle.models.len());
        for m in &bundle.models {
            if !(m.base_score > 0.0 && m.base_score < 1.0) {
                return Err(ToolError(format!("invalid fusion base_score: {}", m.base_score)));
            }
            base_margins.push((m.base_score / (1.0 - m.base_score)).ln());
        }
        Ok(Self {
            bundle,
            feature_map,
            base_margins,
        })
    }

    fn margin(&self, model_idx: usize, x: &[f32]) -> f64 {
        let m = &self.bundle.models[model_idx];
        let mut sum = self.base_margins[model_idx];
        for t in &m.trees {
            let mut node = 0usize;
            while t.left_children[node] != -1 {
                let feat = t.split_indices[node] as usize;
                let val = x[feat];
                let go_left = if val.is_nan() {
                    t.default_left[node] != 0
                } else {
                    val < t.split_conditions[node] as f32
                };
                node = if go_left {
                    t.left_children[node] as usize
                } else {
                    t.right_children[node] as usize
                };
            }
            sum += t.split_conditions[node];
        }
        sum
    }

    pub fn score(&self, rec: &DumpRecord, z_student: f32) -> f64 {
        let feats = extract_v32_clean_features(rec);
        let x: Vec<f32> = self
            .feature_map
            .iter()
            .map(|slot| match slot {
                None => z_student,
                Some(i) => feats[*i],
            })
            .collect();
        let b_lang = self
            .bundle
            .per_language_offsets
            .get(&rec.language)
            .copied()
            .unwrap_or(0.0);
        let mut total = 0.0f64;
        for (k, cal) in self.bundle.calibrators.iter().enumerate() {
            let margin = self.margin(k, &x);
            let p_raw = (1.0 / (1.0 + (-margin).exp())).clamp(1e-9, 1.0 - 1e-9);
            let raw_logit = (p_raw / (1.0 - p_raw)).ln();
            let p_cal = (1.0 / (1.0 + (-(cal.coef * raw_logit + cal.intercept)).exp()))
                .clamp(1e-6, 1.0 - 1e-6);
            let cal_logit = (p_cal / (1.0 - p_cal)).ln();
            let p = 1.0 / (1.0 + (-(cal_logit + b_lang)).exp());
            total += p;
        }
        total / self.bundle.calibrators.len() as f64
    }

    pub fn tier_for(&self, language: &str, p: f64) -> &'static str {
        let (tau_block, tau_audit) = match self.bundle.tau_by_language.get(language) {
            Some(lt) => (
                lt.tau_block.or(self.bundle.tau_block),
                lt.tau_audit.or(self.bundle.tau_audit),
            ),
            None => (self.bundle.tau_block, self.bundle.tau_audit),
        };
        if let Some(tb) = tau_block {
            if p >= tb {
                return "block";
            }
        }
        if let Some(ta) = tau_audit {
            if p >= ta {
                return "audit";
            }
        }
        "ok"
    }

    pub fn tau_route_audit(&self) -> Option<f64> {
        self.bundle.tau_route_audit
    }

    pub fn tau_route_block(&self) -> Option<f64> {
        self.bundle.tau_route_block
    }
}

/// Byte-exact parity with `ml/v2/v2_features.py::taint_summary`.
pub fn format_taint_summary(t: &TaintSignals) -> String {
    let py_bool = |b: bool| if b { "True" } else { "False" };
    format!(
        "taint mock_passthrough={}({:.2}) untouched_literal={} sut_ret_value={} sut_ret_smoke={} mock_targets_sut={} mock_verify_only={} arity_ratio={:.2} sut_branches={} distinct_sut_calls={}",
        t.mock_passthrough_assert_count,
        t.mock_passthrough_ratio,
        t.untouched_literal_assert_count,
        t.sut_ret_value_assert_count,
        t.sut_ret_smoke_assert_count,
        py_bool(t.mock_targets_resolved_sut),
        py_bool(t.mock_verify_only_oracle),
        t.sut_return_arity_vs_asserted,
        t.sut_branch_count,
        t.test_distinct_sut_calls,
    )
}

/// Byte-exact parity with `ml/v2/v2_features.py::sut_block`.
pub fn format_sut_block(rec: &DumpRecord) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(
        rec.resolved_sut.len() + rec.resolved_sut_callees.len(),
    );
    for s in rec.resolved_sut.iter().chain(rec.resolved_sut_callees.iter()) {
        parts.push(format!("# {}::{}\n{}", s.path, s.symbol, s.code));
    }
    parts.join("\n\n")
}

/// Byte-exact parity with `ml/v2/v2_features.py::pair_texts_assertion_first`.
pub fn pair_texts_assertion_first(rec: &DumpRecord) -> (String, String) {
    let helper = rec.inlined_helpers.join("\n");
    let first = if helper.is_empty() {
        rec.test_code_normalized.clone()
    } else {
        format!("{}\n{}", rec.test_code_normalized, helper)
    };
    let second = format!(
        "<|{}|> <|taint_summary|> {}\n{}",
        rec.language,
        format_taint_summary(&rec.taint_signals),
        format_sut_block(rec),
    );
    (first, second)
}

/// Byte-exact parity with `ml/v32/train_student_v32.py::format_v32_pruned_pair`.
pub fn pair_texts_v32_pruned(rec: &DumpRecord) -> (String, String) {
    use regex::Regex;
    use std::collections::HashSet;
    use std::sync::OnceLock;

    static RE_CSHARP_USING: OnceLock<Regex> = OnceLock::new();
    static RE_RUST_USE: OnceLock<Regex> = OnceLock::new();
    static RE_PY_TS_IMPORT: OnceLock<Regex> = OnceLock::new();
    static RE_MOCK_SETUP: OnceLock<Regex> = OnceLock::new();
    static RE_ASSERTION: OnceLock<Regex> = OnceLock::new();
    static RE_IDENT: OnceLock<Regex> = OnceLock::new();
    static RE_BLANK_RUN: OnceLock<Regex> = OnceLock::new();

    let re_cs = RE_CSHARP_USING
        .get_or_init(|| Regex::new(r"^(?:global\s+)?using\s+(?:static\s+)?[A-Za-z0-9_.\s=]+;\s*$").unwrap());
    let re_rs = RE_RUST_USE
        .get_or_init(|| Regex::new(r"^(?:pub(?:\([^)]*\))?\s+)?use\s+[^;]+;\s*$").unwrap());
    let re_py_ts = RE_PY_TS_IMPORT.get_or_init(|| {
        Regex::new(
            r#"^(?:from\s+[A-Za-z0-9_.]+\s+import\s+.+|import\s+(?:type\s+)?(?:.+\s+from\s+['"][^'"]+['"]|['"][^'"]+['"]|[A-Za-z0-9_.,*{}\s]+);?)\s*$"#,
        )
        .unwrap()
    });
    let re_mock = RE_MOCK_SETUP
        .get_or_init(|| Regex::new(r"Mock<|Substitute\.For|MagicMock|AsyncMock|vi\.fn|jest\.fn").unwrap());
    let re_assert = RE_ASSERTION
        .get_or_init(|| Regex::new(r"assert|expect|Assert\.|Should\(").unwrap());
    let re_ident = RE_IDENT.get_or_init(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_]*").unwrap());
    let re_blank = RE_BLANK_RUN.get_or_init(|| Regex::new(r"\n{3,}").unwrap());

    let lang = rec.language.to_ascii_lowercase();
    let mut sut_symbols: HashSet<String> = HashSet::new();
    for entry in rec.resolved_sut.iter().chain(rec.resolved_sut_callees.iter()) {
        let raw = entry.symbol.trim();
        if raw.is_empty() {
            continue;
        }
        for part in raw.split("::").flat_map(|s| s.split(['.', '/'])) {
            let tok = part
                .trim()
                .split('<')
                .next()
                .unwrap_or("")
                .split('(')
                .next()
                .unwrap_or("");
            if tok.len() >= 2 {
                sut_symbols.insert(tok.to_string());
            }
        }
    }

    let is_import = |stripped: &str| -> bool {
        if stripped.is_empty() {
            return false;
        }
        match lang.as_str() {
            "csharp" | "cs" => re_cs.is_match(stripped),
            "rust" | "rs" => re_rs.is_match(stripped),
            "python" | "py" | "typescript" | "ts" | "tsx" | "javascript" | "js" => {
                re_py_ts.is_match(stripped)
            }
            _ => re_cs.is_match(stripped) || re_rs.is_match(stripped) || re_py_ts.is_match(stripped),
        }
    };

    let prune = |code: &str| -> String {
        if code.is_empty() {
            return String::new();
        }
        let mut kept: Vec<&str> = Vec::new();
        for line in code.lines() {
            let stripped = line.trim();
            if is_import(stripped) {
                continue;
            }
            let refs_sut = !sut_symbols.is_empty()
                && re_ident
                    .find_iter(line)
                    .any(|m| sut_symbols.contains(m.as_str()));
            if re_mock.is_match(line) && !re_assert.is_match(line) && !refs_sut {
                continue;
            }
            kept.push(line);
        }
        let joined = kept.join("\n");
        let collapsed = re_blank.replace_all(&joined, "\n\n");
        let trimmed = collapsed.trim();
        if trimmed.is_empty() {
            code.trim().to_string()
        } else {
            trimmed.to_string()
        }
    };

    let pruned_test = prune(&rec.test_code_normalized);
    let raw_helpers: String = rec
        .inlined_helpers
        .iter()
        .filter(|h| !h.is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    let helpers = if raw_helpers.trim().is_empty() {
        String::new()
    } else {
        prune(&raw_helpers)
    };
    let first = if helpers.is_empty() {
        format!("[LANG={lang}] [TEST]\n{pruned_test}")
    } else {
        format!("[LANG={lang}] [TEST]\n{pruned_test}\n[HELPERS]\n{helpers}")
    };
    let second = format!("[SUT]\n{}", format_sut_block(rec));
    (first, second)
}

pub fn pair_texts_for_order(pair_order: &str, rec: &DumpRecord) -> (String, String) {
    if pair_order.starts_with("v32_pruned") {
        pair_texts_v32_pruned(rec)
    } else {
        pair_texts_assertion_first(rec)
    }
}

/// Discover `ml/v2/score_student_cli.py` for non-`neural` fallback scoring.
pub fn resolve_fallback_script(root: &Path) -> Result<PathBuf, ToolError> {
    if let Ok(env_path) = std::env::var("TEST_AUDIT_NEURAL_SCRIPT") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
        return Err(ToolError(format!(
            "TEST_AUDIT_NEURAL_SCRIPT not found: {}",
            p.display()
        )));
    }
    let mut candidates = vec![root.join("ml/v2/score_student_cli.py")];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("ml/v2/score_student_cli.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..=3 {
            if let Some(d) = dir {
                candidates.push(d.join("ml/v2/score_student_cli.py"));
                candidates.push(d.join("share/test-audit/ml/v2/score_student_cli.py"));
                dir = d.parent();
            } else {
                break;
            }
        }
    }
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("ml/v2/score_student_cli.py"));
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(ToolError(
        "neural fallback script ml/v2/score_student_cli.py not found; build with --features neural or set TEST_AUDIT_NEURAL_SCRIPT".into(),
    ))
}

#[cfg(feature = "neural")]
mod candle_runtime {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{embedding, layer_norm, linear, linear_no_bias, ops, Embedding, LayerNorm, Linear, Module, VarBuilder};
    use sha2::{Digest, Sha256};
    use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

    fn verify_manifest(dir: &Path) -> Result<(), ToolError> {
        let mf_path = dir.join("manifest.json");
        if !mf_path.is_file() {
            return Ok(());
        }
        let text = fs::read_to_string(&mf_path)
            .map_err(|e| ToolError(format!("manifest read failed: {e}")))?;
        let manifest: NeuralManifest = serde_json::from_str(&text)
            .map_err(|e| ToolError(format!("manifest parse failed: {e}")))?;
        for (name, entry) in &manifest.files {
            let expected_hex = entry.sha256();
            let p = dir.join(name);
            if !p.is_file() {
                return Err(ToolError(format!(
                    "neural bundle missing file declared in manifest: {}",
                    p.display()
                )));
            }
            let bytes = fs::read(&p)
                .map_err(|e| ToolError(format!("failed reading {}: {e}", p.display())))?;
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let got = format!("{:x}", hasher.finalize());
            if !got.eq_ignore_ascii_case(expected_hex) {
                return Err(ToolError(format!(
                    "SHA-256 mismatch for {}: expected {expected_hex}, got {got}",
                    p.display()
                )));
            }
        }
        Ok(())
    }

    fn select_device() -> Device {
        #[cfg(feature = "neural-cuda")]
        {
            if let Ok(dev) = Device::new_cuda(0) {
                return dev;
            }
        }
        #[cfg(feature = "neural-metal")]
        {
            if let Ok(dev) = Device::new_metal(0) {
                return dev;
            }
        }
        Device::Cpu
    }

    fn rotate_half(x: &Tensor) -> candle_core::Result<Tensor> {
        let last = x.dims().len() - 1;
        let half = x.dim(last)? / 2;
        let x1 = x.narrow(last, 0, half)?;
        let x2 = x.narrow(last, half, half)?;
        Tensor::cat(&[&x2.neg()?, &x1], last)
    }

    fn rope_cos_sin_positions(
        positions: &[usize],
        head_dim: usize,
        base: f64,
        device: &Device,
        dtype: DType,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let seq_len = positions.len();
        let half = head_dim / 2;
        let mut cos_data = Vec::with_capacity(seq_len * head_dim);
        let mut sin_data = Vec::with_capacity(seq_len * head_dim);
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (2 * i) as f64 / (head_dim as f64);
            inv_freq.push(1.0 / base.powf(exp));
        }
        for &pos in positions {
            let tf = pos as f64;
            for _rep in 0..2 {
                for &f in &inv_freq {
                    cos_data.push((tf * f).cos() as f32);
                }
            }
            for _rep in 0..2 {
                for &f in &inv_freq {
                    sin_data.push((tf * f).sin() as f32);
                }
            }
        }
        let cos = Tensor::from_vec(cos_data, (1, 1, seq_len, head_dim), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_data, (1, 1, seq_len, head_dim), device)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }

    fn rope_cos_sin(
        seq_len: usize,
        head_dim: usize,
        base: f64,
        device: &Device,
        dtype: DType,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let positions: Vec<usize> = (0..seq_len).collect();
        rope_cos_sin_positions(&positions, head_dim, base, device, dtype)
    }

    fn apply_rotary(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let a = x.broadcast_mul(cos)?;
        let b = rotate_half(x)?.broadcast_mul(sin)?;
        a + b
    }

    struct NomicAttention {
        wqkv: Linear,
        out_proj: Linear,
        num_heads: usize,
        head_dim: usize,
        scale: f64,
    }

    impl NomicAttention {
        fn load(cfg: &NeuralConfig, vb: VarBuilder) -> candle_core::Result<Self> {
            let wqkv = linear_no_bias(cfg.n_embd, 3 * cfg.n_embd, vb.pp("Wqkv"))?;
            let out_proj = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("out_proj"))?;
            let head_dim = cfg.n_embd / cfg.n_head;
            Ok(Self {
                wqkv,
                out_proj,
                num_heads: cfg.n_head,
                head_dim,
                scale: 1.0 / (head_dim as f64).sqrt(),
            })
        }

        fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
            let (b, s, e) = x.dims3()?;
            let qkv = self
                .wqkv
                .forward(x)?
                .reshape((b, s, 3, self.num_heads, self.head_dim))?;
            let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
            let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
            let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
            let q = apply_rotary(&q, cos, sin)?;
            let k = apply_rotary(&k, cos, sin)?;
            let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
            let probs = ops::softmax_last_dim(&scores)?;
            let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, s, e))?;
            self.out_proj.forward(&ctx)
        }
    }

    struct NomicGatedMlp {
        fc11: Linear,
        fc12: Linear,
        fc2: Linear,
    }

    impl NomicGatedMlp {
        fn load(cfg: &NeuralConfig, vb: VarBuilder) -> candle_core::Result<Self> {
            Ok(Self {
                fc11: linear_no_bias(cfg.n_embd, cfg.n_inner, vb.pp("fc11"))?,
                fc12: linear_no_bias(cfg.n_embd, cfg.n_inner, vb.pp("fc12"))?,
                fc2: linear_no_bias(cfg.n_inner, cfg.n_embd, vb.pp("fc2"))?,
            })
        }

        fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
            let y = self.fc11.forward(x)?;
            let gate = ops::silu(&self.fc12.forward(x)?)?;
            self.fc2.forward(&(y * gate)?)
        }
    }

    struct NomicBlock {
        attn: NomicAttention,
        mlp: NomicGatedMlp,
        norm1: LayerNorm,
        norm2: LayerNorm,
    }

    impl NomicBlock {
        fn load(cfg: &NeuralConfig, vb: VarBuilder) -> candle_core::Result<Self> {
            Ok(Self {
                attn: NomicAttention::load(cfg, vb.pp("attn"))?,
                mlp: NomicGatedMlp::load(cfg, vb.pp("mlp"))?,
                norm1: layer_norm(cfg.n_embd, cfg.layer_norm_epsilon, vb.pp("norm1"))?,
                norm2: layer_norm(cfg.n_embd, cfg.layer_norm_epsilon, vb.pp("norm2"))?,
            })
        }

        fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
            let attn_out = self.attn.forward(x, cos, sin)?;
            let x = self.norm1.forward(&(attn_out + x)?)?;
            let mlp_out = self.mlp.forward(&x)?;
            self.norm2.forward(&(mlp_out + x)?)
        }
    }

    struct NomicBertStudent {
        word_embeddings: Embedding,
        token_type_embeddings: Option<Embedding>,
        emb_ln: LayerNorm,
        layers: Vec<NomicBlock>,
        head: Linear,
        cfg: NeuralConfig,
        device: Device,
        dtype: DType,
    }

    impl NomicBertStudent {
        fn load(cfg: NeuralConfig, weights_path: &Path, device: Device) -> candle_core::Result<Self> {
            // Compute in F32 for maximum parity & fast CPU SIMD; weights in safetensors may be F16/BF16/F32.
            let dtype = DType::F32;
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device)? };
            let bb = vb.pp("backbone");
            let emb = bb.pp("embeddings");
            let word_embeddings = embedding(cfg.vocab_size, cfg.n_embd, emb.pp("word_embeddings"))?;
            let token_type_embeddings = if cfg.type_vocab_size > 0 {
                Some(embedding(
                    cfg.type_vocab_size,
                    cfg.n_embd,
                    emb.pp("token_type_embeddings"),
                )?)
            } else {
                None
            };
            let emb_ln = layer_norm(cfg.n_embd, cfg.layer_norm_epsilon, bb.pp("emb_ln"))?;
            let mut layers = Vec::with_capacity(cfg.n_layer);
            for i in 0..cfg.n_layer {
                layers.push(NomicBlock::load(&cfg, bb.pp(format!("encoder.layers.{i}")))?);
            }
            let head = linear(cfg.n_embd, 1, vb.pp("head"))?;
            Ok(Self {
                word_embeddings,
                token_type_embeddings,
                emb_ln,
                layers,
                head,
                cfg,
                device,
                dtype,
            })
        }

        fn forward_ids(&self, input_ids: &[u32], token_type_ids: &[u32]) -> candle_core::Result<f32> {
            let seq_len = input_ids.len();
            let ids = Tensor::from_slice(input_ids, (1, seq_len), &self.device)?;
            let mut h = self.word_embeddings.forward(&ids)?;
            if let Some(tte) = &self.token_type_embeddings {
                let tt = Tensor::from_slice(token_type_ids, (1, seq_len), &self.device)?;
                h = (h + tte.forward(&tt)?)?;
            }
            h = self.emb_ln.forward(&h)?;
            let head_dim = self.cfg.n_embd / self.cfg.n_head;
            let (cos, sin) = if let Some(anchor) = self.cfg.sut_anchor {
                let max_pos = self.cfg.n_positions.unwrap_or(8192).saturating_sub(1);
                let mut seg1_idx = 0usize;
                let positions: Vec<usize> = token_type_ids
                    .iter()
                    .enumerate()
                    .map(|(i, &tt)| {
                        if tt == 0 {
                            i.min(max_pos)
                        } else {
                            let p = (anchor + seg1_idx).min(max_pos);
                            seg1_idx += 1;
                            p
                        }
                    })
                    .collect();
                rope_cos_sin_positions(
                    &positions,
                    head_dim,
                    self.cfg.rotary_emb_base,
                    &self.device,
                    self.dtype,
                )?
            } else {
                rope_cos_sin(
                    seq_len,
                    head_dim,
                    self.cfg.rotary_emb_base,
                    &self.device,
                    self.dtype,
                )?
            };
            for layer in &self.layers {
                h = layer.forward(&h, &cos, &sin)?;
            }
            let cls = h.narrow(1, 0, 1)?.squeeze(1)?;
            let out = self.head.forward(&cls)?.squeeze(1)?;
            Ok(out.to_vec1::<f32>()?[0])
        }
    }

    pub struct NeuralStudent {
        model: NomicBertStudent,
        tokenizer: Tokenizer,
        raw_tokenizer: Tokenizer,
        fusion: FusionScorer,
    }

    impl NeuralStudent {
        pub fn from_dir(dir: &Path) -> Result<Self, ToolError> {
            verify_manifest(dir)?;
            let cfg_text = fs::read_to_string(dir.join("config.json"))
                .map_err(|e| ToolError(format!("neural config.json read failed: {e}")))?;
            let cfg: NeuralConfig = serde_json::from_str(&cfg_text)
                .map_err(|e| ToolError(format!("neural config.json parse failed: {e}")))?;
            let mut raw_tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|e| ToolError(format!("neural tokenizer.json load failed: {e}")))?;
            let _ = raw_tokenizer.with_padding(None);
            let _ = raw_tokenizer.with_truncation(None);
            let mut tokenizer = raw_tokenizer.clone();
            let _ = tokenizer.with_truncation(Some(TruncationParams {
                max_length: cfg.max_len,
                strategy: TruncationStrategy::OnlySecond,
                ..Default::default()
            }));
            let fusion = FusionScorer::from_path(&dir.join("fusion_compact.json"))?;
            let device = select_device();
            let weights_path = dir.join("student.safetensors");
            if !weights_path.is_file() {
                return Err(ToolError(format!(
                    "neural weights not found: {}",
                    weights_path.display()
                )));
            }
            let model = NomicBertStudent::load(cfg, &weights_path, device)
                .map_err(|e| ToolError(format!("candle model load failed: {e}")))?;
            Ok(Self {
                model,
                tokenizer,
                raw_tokenizer,
                fusion,
            })
        }

        pub fn tokenize_pair(&self, first: &str, second: &str) -> Result<(Vec<u32>, Vec<u32>), ToolError> {
            let cap_limit = match (self.model.cfg.test_cap, self.model.cfg.sut_anchor) {
                (0, _) => 0,
                (tc, Some(anchor)) => tc.min(anchor.saturating_sub(2)).max(1),
                (tc, None) => tc,
            };
            let capped_first = if cap_limit > 0 {
                let raw = self
                    .raw_tokenizer
                    .encode(first, false)
                    .map_err(|e| ToolError(format!("tokenize first failed: {e}")))?;
                let ids = raw.get_ids();
                if ids.len() > cap_limit {
                    let half = cap_limit / 2;
                    let head = self
                        .raw_tokenizer
                        .decode(&ids[..half], false)
                        .map_err(|e| ToolError(format!("decode head failed: {e}")))?;
                    let tail = self
                        .raw_tokenizer
                        .decode(&ids[ids.len() - half..], false)
                        .map_err(|e| ToolError(format!("decode tail failed: {e}")))?;
                    format!("{head}\n...\n{tail}")
                } else {
                    first.to_string()
                }
            } else {
                first.to_string()
            };
            let enc = self
                .tokenizer
                .encode((capped_first.as_str(), second), true)
                .map_err(|e| ToolError(format!("tokenize pair failed: {e}")))?;
            Ok((enc.get_ids().to_vec(), enc.get_type_ids().to_vec()))
        }

        pub fn score_ids(&self, input_ids: &[u32], token_type_ids: &[u32]) -> Result<f32, ToolError> {
            self.model
                .forward_ids(input_ids, token_type_ids)
                .map_err(|e| ToolError(format!("candle forward failed: {e}")))
        }

        pub fn pair_order(&self) -> &str {
            &self.model.cfg.pair_order
        }

        pub fn score_record(&self, rec: &DumpRecord) -> Result<(f32, f64, &'static str), ToolError> {
            let (first, second) = pair_texts_for_order(&self.model.cfg.pair_order, rec);
            let (ids, type_ids) = self.tokenize_pair(&first, &second)?;
            let z = self.score_ids(&ids, &type_ids)?;
            let p = self.fusion.score(rec, z);
            let tier = self.fusion.tier_for(&rec.language, p);
            Ok((z, p, tier))
        }

        pub fn fusion(&self) -> &FusionScorer {
            &self.fusion
        }

        pub fn evaluate(&self, records: &[DumpRecord]) -> Result<Vec<ModelFinding>, ToolError> {
            let mut out = Vec::with_capacity(records.len());
            for rec in records {
                let (_z, p, tier) = self.score_record(rec)?;
                out.push(ModelFinding {
                    file_path: rec.file_path.clone(),
                    test_id: rec.test_id.clone(),
                    defect_probability: p,
                    category: "model-audit".to_string(),
                    tier: tier.to_string(),
                    reasons: Vec::new(),
                });
            }
            Ok(out)
        }
    }
}

#[cfg(feature = "neural")]
pub use candle_runtime::NeuralStudent;

#[cfg(feature = "neural")]
pub fn evaluate_neural(
    _root: &Path,
    model_dir: &Path,
    records: &[DumpRecord],
) -> Result<Vec<ModelFinding>, ToolError> {
    if records.is_empty() {
        return Ok(Vec::new());
    }
    let student = NeuralStudent::from_dir(model_dir)?;
    student.evaluate(records)
}

#[cfg(not(feature = "neural"))]
pub fn evaluate_neural(
    root: &Path,
    model_dir: &Path,
    records: &[DumpRecord],
) -> Result<Vec<ModelFinding>, ToolError> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    if records.is_empty() {
        return Ok(Vec::new());
    }
    let script = resolve_fallback_script(root)?;
    let python = std::env::var("TEST_AUDIT_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let payload = serde_json::to_vec(records)
        .map_err(|e| ToolError(format!("neural fallback serialize failed: {e}")))?;
    let mut child = Command::new(&python)
        .arg(&script)
        .arg("--model-dir")
        .arg(model_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ToolError(format!(
            "neural fallback spawn failed ({python} {}): {e}. Build with --features neural for native candle inference.",
            script.display()
        )))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|e| ToolError(format!("neural fallback stdin write failed: {e}")))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| ToolError(format!("neural fallback wait failed: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(ToolError(format!(
            "neural fallback exited {}: {}",
            out.status,
            stderr.trim()
        )));
    }
    let parsed: Vec<ModelFinding> = serde_json::from_slice(&out.stdout).map_err(|e| {
        ToolError(format!(
            "neural fallback JSON parse failed: {e} (stdout={})",
            String::from_utf8_lossy(&out.stdout).trim()
        ))
    })?;
    if parsed.len() != records.len() {
        return Err(ToolError(format!(
            "neural fallback returned {} results for {} records",
            parsed.len(),
            records.len()
        )));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_tier_parse_valid_and_invalid() {
        assert_eq!(ModelTier::parse("fast").unwrap(), ModelTier::Fast);
        assert_eq!(ModelTier::parse("CASCADE").unwrap(), ModelTier::Cascade);
        assert_eq!(ModelTier::parse("deep").unwrap(), ModelTier::Deep);
        assert!(ModelTier::parse("ultra").is_err());
    }

    #[test]
    fn taint_summary_matches_python_format() {
        let t = TaintSignals {
            mock_passthrough_assert_count: 1,
            mock_passthrough_ratio: 0.5,
            untouched_literal_assert_count: 2,
            sut_ret_value_assert_count: 3,
            sut_ret_smoke_assert_count: 1,
            mock_targets_resolved_sut: true,
            mock_verify_only_oracle: false,
            sut_return_arity_vs_asserted: 0.25,
            sut_branch_count: 4,
            test_distinct_sut_calls: 2,
            ..Default::default()
        };
        assert_eq!(
            format_taint_summary(&t),
            "taint mock_passthrough=1(0.50) untouched_literal=2 sut_ret_value=3 sut_ret_smoke=1 mock_targets_sut=True mock_verify_only=False arity_ratio=0.25 sut_branches=4 distinct_sut_calls=2"
        );
    }

    #[cfg(feature = "neural")]
    #[test]
    fn neural_parity_from_env() {
        let Ok(fixture_path) = std::env::var("TEST_NEURAL_PARITY_FIXTURE") else {
            return;
        };
        let model_dir = resolve_neural_model_dir(None, DEFAULT_NEURAL_VERSION)
            .expect("neural model dir must exist when TEST_NEURAL_PARITY_FIXTURE is set");
        let student = NeuralStudent::from_dir(&model_dir).expect("load NeuralStudent");
        let text = fs::read_to_string(&fixture_path).expect("read parity fixture");
        #[derive(Deserialize)]
        struct ParityRow {
            id: String,
            language: String,
            record: DumpRecord,
            first: String,
            second: String,
            input_ids: Vec<u32>,
            token_type_ids: Vec<u32>,
            z_student_fp32: f32,
            z_student_fp16: f32,
            p_fusion_calibrated: f64,
            tier: String,
        }
        let rows: Vec<ParityRow> = serde_json::from_str(&text).expect("parse parity fixture");
        assert!(!rows.is_empty());
        let mut max_z_fp32_diff = 0.0f32;
        let mut max_z_fp16_diff = 0.0f32;
        let mut max_p_diff = 0.0f64;
        let mut tok_mismatches = 0usize;
        let mut text_mismatches = 0usize;
        let mut tier_mismatches = 0usize;
        for row in &rows {
            let (first, second) = pair_texts_assertion_first(&row.record);
            if first != row.first || second != row.second {
                text_mismatches += 1;
                eprintln!(
                    "TEXT_MISMATCH id={} lang={} first_eq={} second_eq={}",
                    row.id,
                    row.language,
                    first == row.first,
                    second == row.second
                );
            }
            let (ids, tt) = student.tokenize_pair(&first, &second).unwrap();
            if ids != row.input_ids || tt != row.token_type_ids {
                tok_mismatches += 1;
                eprintln!(
                    "TOK_MISMATCH id={} lang={} got_len={} exp_len={}",
                    row.id,
                    row.language,
                    ids.len(),
                    row.input_ids.len()
                );
            }
            let z = student.score_ids(&row.input_ids, &row.token_type_ids).unwrap();
            let dz32 = (z - row.z_student_fp32).abs();
            let dz16 = (z - row.z_student_fp16).abs();
            let p = student.fusion().score(&row.record, z);
            let dp = (p - row.p_fusion_calibrated).abs();
            let tier = student.fusion().tier_for(&row.record.language, p);
            if tier != row.tier {
                tier_mismatches += 1;
                eprintln!("TIER_MISMATCH id={} got={} exp={}", row.id, tier, row.tier);
            }
            max_z_fp32_diff = max_z_fp32_diff.max(dz32);
            max_z_fp16_diff = max_z_fp16_diff.max(dz16);
            max_p_diff = max_p_diff.max(dp);
        }
        eprintln!(
            "neural_parity rows={} text_mismatches={} tok_mismatches={} tier_mismatches={} max_z_fp32={:.6} max_z_fp16={:.6} max_p_diff={:.6}",
            rows.len(),
            text_mismatches,
            tok_mismatches,
            tier_mismatches,
            max_z_fp32_diff,
            max_z_fp16_diff,
            max_p_diff,
        );
        assert_eq!(text_mismatches, 0, "pair text formatting mismatch");
        assert_eq!(tok_mismatches, 0, "tokenizer mismatch");
        assert!(max_z_fp16_diff < 5e-3, "fp16 logit parity exceeded: {max_z_fp16_diff}");
        assert!(max_z_fp32_diff < 5e-3, "fp32 logit parity exceeded: {max_z_fp32_diff}");
        assert!(max_p_diff < 5e-3, "fusion prob parity exceeded: {max_p_diff}");
    }

    #[test]
    fn fusion_scorer_accepts_v22_and_v32_schemas() {
        let mut names_v22 = vec!["z_student".to_string()];
        names_v22.extend(crate::native_xgb::V22_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()));
        let b22 = StudentFusionBundle {
            schema_version: SchemaVersion::V2,
            kind: "student_fusion".to_string(),
            feature_names: names_v22,
            calibrators: vec![NativeCalibrator { kind: "platt".into(), coef: 1.0, intercept: 0.0 }],
            tau_block: Some(0.9),
            tau_audit: Some(0.5),
            tau_by_language: HashMap::new(),
            per_language_offsets: HashMap::new(),
            tau_route_audit: None,
            tau_route_block: None,
            models: vec![FusionModelSet { base_score: 0.5, trees: vec![] }],
        };
        assert!(FusionScorer::from_bundle(b22).is_ok());

        let mut names_v32 = vec!["z_student".to_string()];
        names_v32.extend(V32_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()));
        assert_eq!(names_v32.len(), 52);
        let raw = serde_json::json!({
            "schema_version": "v3.2",
            "kind": "student_fusion",
            "feature_names": names_v32,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "models": [{"base_score": 0.5, "trees": []}]
        });
        let b32: StudentFusionBundle = serde_json::from_value(raw).unwrap();
        assert_eq!(b32.schema_version, SchemaVersion::V32);
        assert!(FusionScorer::from_bundle(b32).is_ok());
    }

    #[cfg(feature = "neural")]
    #[test]
    fn v32_neural_smoke_parity_from_env() {
        let (Ok(model_dir), Ok(fixture_path)) = (
            std::env::var("TEST_NEURAL_V32_SMOKE_DIR"),
            std::env::var("TEST_NEURAL_V32_PARITY_JSON"),
        ) else {
            return;
        };
        let student = NeuralStudent::from_dir(Path::new(&model_dir)).expect("load v3.2 NeuralStudent");
        let text = fs::read_to_string(&fixture_path).expect("read v3.2 parity fixture");
        #[derive(Deserialize)]
        struct ParityRow {
            id: String,
            record: DumpRecord,
            #[serde(default)]
            first: Option<String>,
            #[serde(default)]
            second: Option<String>,
            input_ids: Vec<u32>,
            token_type_ids: Vec<u32>,
            z_student_fp32: f32,
            z_student_fp16: f32,
            p_fusion_calibrated: f64,
            tier: String,
        }
        let rows: Vec<ParityRow> = serde_json::from_str(&text).expect("parse v3.2 parity fixture");
        assert!(!rows.is_empty());
        let mut max_z_fp32_diff = 0.0f32;
        let mut max_z_fp16_diff = 0.0f32;
        let mut max_p_exact_diff = 0.0f64;
        let mut max_p_e2e_diff = 0.0f64;
        let mut tier_mismatches = 0usize;
        let mut pair_text_mismatches = 0usize;
        for row in &rows {
            if let (Some(exp_f), Some(exp_s)) = (&row.first, &row.second) {
                let (got_f, got_s) = pair_texts_for_order(student.pair_order(), &row.record);
                if got_f != *exp_f || got_s != *exp_s {
                    pair_text_mismatches += 1;
                    eprintln!("V32_PAIR_TEXT_MISMATCH id={}", row.id);
                }
            }
            let z = student.score_ids(&row.input_ids, &row.token_type_ids).unwrap();
            let dz32 = (z - row.z_student_fp32).abs();
            let dz16 = (z - row.z_student_fp16).abs();
            let p_exact = student.fusion().score(&row.record, row.z_student_fp32);
            let p_e2e = student.fusion().score(&row.record, z);
            let tier = student.fusion().tier_for(&row.record.language, p_exact);
            if tier != row.tier {
                tier_mismatches += 1;
                eprintln!("V32_TIER_MISMATCH id={} got={} exp={}", row.id, tier, row.tier);
            }
            max_z_fp32_diff = max_z_fp32_diff.max(dz32);
            max_z_fp16_diff = max_z_fp16_diff.max(dz16);
            max_p_exact_diff = max_p_exact_diff.max((p_exact - row.p_fusion_calibrated).abs());
            max_p_e2e_diff = max_p_e2e_diff.max((p_e2e - row.p_fusion_calibrated).abs());
        }
        eprintln!(
            "v32_neural_parity rows={} pair_text_mismatches={} tier_mismatches={} max_z_fp32={:.6} max_z_fp16={:.6} max_p_exact={:.3e} max_p_e2e={:.6}",
            rows.len(),
            pair_text_mismatches,
            tier_mismatches,
            max_z_fp32_diff,
            max_z_fp16_diff,
            max_p_exact_diff,
            max_p_e2e_diff,
        );
        assert_eq!(pair_text_mismatches, 0, "v3.2 pair_texts_v32_pruned mismatch");
        assert_eq!(tier_mismatches, 0, "v3.2 tier mismatch");
        assert!(max_z_fp16_diff < 1.5e-2, "v3.2 fp16 logit parity exceeded: {max_z_fp16_diff}");
        assert!(max_z_fp32_diff < 2e-3, "v3.2 fp32 logit parity exceeded: {max_z_fp32_diff}");
        assert!(max_p_exact_diff < 1e-12, "v3.2 exact fusion prob parity exceeded: {max_p_exact_diff}");
        assert!(max_p_e2e_diff < 0.02, "v3.2 e2e fusion prob parity exceeded: {max_p_e2e_diff}");
    }

    #[cfg(feature = "neural")]
    #[test]
    fn v32_score_records_jsonl_from_env() {
        let (Ok(model_dir), Ok(in_jsonl), Ok(out_jsonl)) = (
            std::env::var("TEST_NEURAL_SCORE_DIR"),
            std::env::var("TEST_NEURAL_SCORE_IN"),
            std::env::var("TEST_NEURAL_SCORE_OUT"),
        ) else {
            return;
        };
        let shard_idx: usize = std::env::var("TEST_NEURAL_SHARD_IDX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let shard_count: usize = std::env::var("TEST_NEURAL_SHARD_COUNT")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1);
        let student = NeuralStudent::from_dir(Path::new(&model_dir)).expect("load NeuralStudent");
        let text = fs::read_to_string(&in_jsonl).expect("read input jsonl");
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let t0 = std::time::Instant::now();
        let mut out = String::new();
        let mut done = 0usize;
        for (i, line) in lines.iter().enumerate() {
            if i % shard_count != shard_idx {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line).expect("parse json line");
            let id = v
                .get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .or_else(|| v.get("test_selector").and_then(|x| x.as_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| i.to_string());
            let rec_val = v.get("record").unwrap_or(&v);
            let rec: DumpRecord = serde_json::from_value(rec_val.clone()).expect("parse DumpRecord");
            let (z, p, tier) = student.score_record(&rec).expect("score_record");
            out.push_str(&format!(
                "{}\n",
                serde_json::json!({
                    "id": id,
                    "language": rec.language,
                    "z_student": z,
                    "p_fusion": p,
                    "tier": tier,
                })
            ));
            done += 1;
            if done.is_multiple_of(100) || i + shard_count >= lines.len() {
                eprintln!(
                    "shard {}/{} scored {} ({:.1}s)",
                    shard_idx,
                    shard_count,
                    done,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        fs::write(&out_jsonl, out).expect("write output jsonl");
    }
}
