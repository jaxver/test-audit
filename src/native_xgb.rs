#![warn(clippy::all)]
//! Pure-Rust Tier-1 scorer for v2.1/v2.2/v3.2 direct_xgb bundles (36, 43, or 51 features).

use crate::dump::DumpRecord;
use crate::model::{ModelFinding, ReasonTag};
use crate::pyast::{self, BoolOpKind, CmpOp, PyKind, PyNode};
use crate::pyparse;
use crate::rules::ToolError;
use regex::Regex;
use serde::{Deserialize, Deserializer};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const V21_CLEAN_FEATURE_NAMES: [&str; 36] = [
    "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
    "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
    "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
    "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
    "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
    "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
    "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
    "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
    "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
    "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
];

pub const V22_CLEAN_FEATURE_NAMES: [&str; 43] = [
    "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
    "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
    "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
    "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
    "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
    "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
    "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
    "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
    "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
    "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
    "v22_wildcard_mock_verify", "v22_stateful_observer_assert", "v22_guarded_or_unawaited_assert",
    "v22_delegated_helper_assert", "v22_read_mock_verify", "v22_reflection_metadata_only",
    "v22_constructor_getter_tautology",
];

pub const V32_CLEAN_FEATURE_NAMES: [&str; 51] = [
    "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
    "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
    "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
    "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
    "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
    "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
    "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
    "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
    "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
    "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
    "v22_wildcard_mock_verify", "v22_stateful_observer_assert", "v22_guarded_or_unawaited_assert",
    "v22_delegated_helper_assert", "v22_read_mock_verify", "v22_reflection_metadata_only",
    "v22_constructor_getter_tautology",
    "lang_python", "lang_csharp", "lang_typescript", "lang_rust",
    "v32_mock_verify_predicate", "v32_param_case_count", "v32_test_has_boundary_inputs",
    "v32_weak_variant_only_asserts",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaVersion {
    V2,
    V32,
}

impl std::fmt::Display for SchemaVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SchemaVersion::V2 => write!(f, "2"),
            SchemaVersion::V32 => write!(f, "v3.2"),
        }
    }
}

impl<'de> Deserialize<'de> for SchemaVersion {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = serde_json::Value::deserialize(deserializer)?;
        match v {
            serde_json::Value::Number(n) if n.as_u64() == Some(2) => Ok(SchemaVersion::V2),
            serde_json::Value::Number(n) if n.as_u64() == Some(3) => Ok(SchemaVersion::V32),
            serde_json::Value::String(s) if s == "v3.2" => Ok(SchemaVersion::V32),
            other => Err(serde::de::Error::custom(format!(
                "unsupported model bundle schema_version: {other}"
            ))),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct NativeBundle {
    pub schema_version: SchemaVersion,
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
    pub models: Vec<NativeModelTreeSet>,
}

#[derive(Debug, Deserialize)]
pub struct NativeCalibrator {
    pub kind: String,
    pub coef: f64,
    pub intercept: f64,
}

#[derive(Debug, Default, Deserialize)]
pub struct LangThresholds {
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_block: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_audit: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct NativeModelTreeSet {
    pub base_score: f64,
    pub trees: Vec<CompactTree>,
}

#[derive(Debug, Deserialize)]
pub struct CompactTree {
    pub left_children: Vec<i32>,
    pub right_children: Vec<i32>,
    pub split_indices: Vec<i32>,
    pub split_conditions: Vec<f64>,
    pub default_left: Vec<i32>,
    #[serde(default)]
    pub base_weights: Vec<f64>,
    #[serde(default)]
    pub sum_hessian: Vec<f64>,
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

pub struct NativeModel {
    bundle: NativeBundle,
    feature_map: Vec<usize>,
    base_margins: Vec<f64>,
}

impl NativeModel {
    pub fn from_path(path: &Path) -> Result<Self, ToolError> {
        if !path.is_file() {
            return Err(ToolError(format!("model bundle not found: {}", path.display())));
        }
        let text = fs::read_to_string(path)
            .map_err(|e| ToolError(format!("model bundle read failed: {}", e)))?;
        let bundle: NativeBundle = serde_json::from_str(&text)
            .map_err(|e| ToolError(format!("model bundle parse failed: {}", e)))?;
        Self::from_bundle(bundle)
    }

    fn from_bundle(bundle: NativeBundle) -> Result<Self, ToolError> {
        let n_features = bundle.feature_names.len();
        match (bundle.schema_version, n_features) {
            (SchemaVersion::V2, 36 | 43) | (SchemaVersion::V32, 51) => {}
            (SchemaVersion::V2, n) => {
                return Err(ToolError(format!(
                    "model bundle schema_version 2 must name 36 or 43 features, got {}",
                    n
                )));
            }
            (SchemaVersion::V32, n) => {
                return Err(ToolError(format!(
                    "model bundle schema_version {} must name 51 features, got {}",
                    bundle.schema_version, n
                )));
            }
        }
        let mut feature_map = Vec::with_capacity(n_features);
        for name in &bundle.feature_names {
            match V32_CLEAN_FEATURE_NAMES.iter().position(|n| n == name) {
                Some(i) => feature_map.push(i),
                None => return Err(ToolError(format!("unknown model feature: {}", name))),
            }
        }
        for c in &bundle.calibrators {
            if c.kind != "platt" {
                return Err(ToolError(format!("unsupported calibrator kind: {}", c.kind)));
            }
        }
        if bundle.models.is_empty() || bundle.models.len() != bundle.calibrators.len() {
            return Err(ToolError(format!(
                "model bundle models ({}) and calibrators ({}) must be non-empty and equal",
                bundle.models.len(), bundle.calibrators.len()
            )));
        }
        let mut base_margins = Vec::with_capacity(bundle.models.len());
        for m in &bundle.models {
            let bs = m.base_score;
            if !(bs > 0.0 && bs < 1.0) {
                return Err(ToolError(format!("invalid base_score: {}", bs)));
            }
            base_margins.push((bs / (1.0 - bs)).ln());
        }
        Ok(Self { bundle, feature_map, base_margins })
    }

    fn margin(&self, model_idx: usize, x: &[f32]) -> f64 {
        let m = &self.bundle.models[model_idx];
        let mut sum = self.base_margins[model_idx];
        for t in &m.trees {
            let mut node = 0usize;
            while t.left_children[node] != -1 {
                let feat = t.split_indices[node] as usize;
                let val = x[feat];
                // XGBoost compares float32 feature values against float32 split thresholds.
                let go_left = if val.is_nan() {
                    t.default_left[node] != 0
                } else {
                    val < t.split_conditions[node] as f32
                };
                node = if go_left { t.left_children[node] as usize } else { t.right_children[node] as usize };
            }
            sum += t.split_conditions[node];
        }
        sum
    }

    pub fn score_record(&self, rec: &DumpRecord) -> f64 {
        let feats = extract_v32_clean_features(rec);
        let x: Vec<f32> = self.feature_map.iter().map(|&src_idx| feats[src_idx]).collect();
        let b_lang = self.bundle.per_language_offsets.get(&rec.language).copied().unwrap_or(0.0);
        let mut total = 0.0f64;
        for (k, cal) in self.bundle.calibrators.iter().enumerate() {
            let margin = self.margin(k, &x);
            let p = 1.0 / (1.0 + (-(cal.coef * margin + cal.intercept + b_lang)).exp());
            total += p;
        }
        total / self.bundle.calibrators.len() as f64
    }

    pub fn tier_for(&self, language: &str, p: f64) -> &'static str {
        let (tau_block, tau_audit) = match self.bundle.tau_by_language.get(language) {
            Some(lt) => (lt.tau_block.or(self.bundle.tau_block), lt.tau_audit.or(self.bundle.tau_audit)),
            None => (self.bundle.tau_block, self.bundle.tau_audit),
        };
        if let Some(tb) = tau_block {
            if p >= tb { return "block"; }
        }
        if let Some(ta) = tau_audit {
            if p >= ta { return "audit"; }
        }
        "ok"
    }

    pub fn raw_tree_shap_fold(&self, fold_idx: usize, features: &[f32]) -> (Vec<f64>, f64) {
        let m = &self.bundle.models[fold_idx];
        let mut phi = vec![0.0f64; features.len()];
        if m.trees.iter().any(|t| t.sum_hessian.len() != t.left_children.len()) {
            return (phi, self.margin(fold_idx, features));
        }
        let mut max_nodes = 1usize;
        for t in &m.trees {
            max_nodes = max_nodes.max(t.left_children.len());
        }
        let mut path_buf = vec![PathElement::default(); (max_nodes + 1) * (max_nodes + 2) / 2 + max_nodes + 4];
        let mut expected_sum = 0.0f64;
        for t in &m.trees {
            if t.left_children.is_empty() {
                continue;
            }
            expected_sum += tree_expected_value(t, 0);
            tree_shap(t, features, 0, 0, &mut path_buf, 0, 1.0, 1.0, -1, &mut phi);
        }
        (phi, self.base_margins[fold_idx] + expected_sum)
    }

    pub fn explain_record(&self, rec: &DumpRecord, top_k: usize) -> NativeExplanation {
        let feats = extract_v32_clean_features(rec);
        let x: Vec<f32> = self.feature_map.iter().map(|&src_idx| feats[src_idx]).collect();
        let n_features = x.len();
        let n_folds = self.bundle.models.len();
        let b_lang = self.bundle.per_language_offsets.get(&rec.language).copied().unwrap_or(0.0);
        let mut phi = vec![0.0f64; n_features];
        let mut bias = 0.0f64;
        let mut prob_sum = 0.0f64;
        for k in 0..n_folds {
            let cal = &self.bundle.calibrators[k];
            let fold_margin = self.margin(k, &x);
            prob_sum += 1.0 / (1.0 + (-(cal.coef * fold_margin + cal.intercept + b_lang)).exp());
            let (pk, bk) = self.raw_tree_shap_fold(k, &x);
            for j in 0..n_features {
                phi[j] += cal.coef * pk[j];
            }
            bias += cal.coef * bk + cal.intercept + b_lang;
        }
        let probability = prob_sum / n_folds as f64;
        let tier = self.tier_for(&rec.language, probability).to_string();
        let inv = 1.0 / n_folds as f64;
        for v in phi.iter_mut() {
            *v *= inv;
        }
        bias *= inv;
        let contributions: Vec<FeatureContribution> = (0..n_features)
            .map(|j| {
                let canonical = self.feature_map[j];
                FeatureContribution {
                    feature: self
                        .bundle
                        .feature_names
                        .get(j)
                        .cloned()
                        .unwrap_or_else(|| V32_CLEAN_FEATURE_NAMES[canonical].to_string()),
                    label: reason_label(canonical).to_string(),
                    value: x[j],
                    contribution: phi[j],
                }
            })
            .collect();
        let top_reasons = positive_top_reasons(&contributions, top_k);
        NativeExplanation { probability, tier, bias, contributions, top_reasons }
    }

    pub fn evaluate(&self, records: &[DumpRecord]) -> Vec<ModelFinding> {
        self.evaluate_with_options(records, false, 2)
    }

    pub fn evaluate_with_options(&self, records: &[DumpRecord], explain_all: bool, top_k: usize) -> Vec<ModelFinding> {
        let mut shap_calls = 0usize;
        self.evaluate_with_options_impl(records, explain_all, top_k, &mut shap_calls)
    }

    #[cfg(test)]
    fn evaluate_with_options_counted(&self, records: &[DumpRecord], explain_all: bool, top_k: usize) -> (Vec<ModelFinding>, usize) {
        let mut shap_calls = 0usize;
        let findings = self.evaluate_with_options_impl(records, explain_all, top_k, &mut shap_calls);
        (findings, shap_calls)
    }

    fn evaluate_with_options_impl(
        &self,
        records: &[DumpRecord],
        explain_all: bool,
        top_k: usize,
        shap_calls: &mut usize,
    ) -> Vec<ModelFinding> {
        records.iter().map(|rec| {
            let p = self.score_record(rec);
            let tier = self.tier_for(&rec.language, p);
            let reasons = if tier != "ok" || explain_all {
                *shap_calls += 1;
                self.explain_record(rec, top_k)
                    .top_reasons
                    .into_iter()
                    .map(|r| ReasonTag { feature: r.feature, label: r.label, contribution: r.contribution })
                    .collect()
            } else {
                Vec::new()
            };
            ModelFinding {
                file_path: rec.file_path.clone(),
                test_id: rec.test_id.clone(),
                defect_probability: p,
                category: "model-audit".to_string(),
                tier: tier.to_string(),
                reasons,
            }
        }).collect()
    }
}


// ---------------------------------------------------------------------------
// Exact Lundberg TreeSHAP (Algorithm 2) + human-readable reason codes
// ---------------------------------------------------------------------------

const V21_REASON_LABELS: [&str; 36] = [
    "assertions", "mock_setups", "mock_verifies", "cannot_fail",
    "strong_asserts", "weak_asserts", "value_asserts", "raises_tested",
    "unchecked_raises", "always_true", "try_swallow", "strong_ratio",
    "weak_ratio", "raises_ratio", "unasserted_calls", "n_stmts",
    "has_helpers", "has_sut_code", "sut_symbol_ratio", "mock_targets_sut",
    "mock_targets_ratio", "assert_mentions_sut", "assert_mentions_ratio",
    "ident_jaccard", "ident_overlap", "mock_passthrough_count",
    "mock_passthrough", "untouched_literal", "sut_return_value",
    "smoke_only_oracle", "mock_targets_sut_resolved", "verify_only_oracle",
    "sut_return_arity", "ret_value_per_branch", "asserts_per_sut_line",
    "test_to_sut_ratio",
];

const V22_REASON_LABELS: [&str; 7] = [
    "wildcard_mock_verify", "stateful_observer_assert", "guarded_or_unawaited_assert",
    "delegated_helper_assert", "read_mock_verify", "reflection_metadata_only",
    "constructor_getter_tautology",
];

const V32_REASON_LABELS: [&str; 8] = [
    "lang_python", "lang_csharp", "lang_typescript", "lang_rust",
    "mock_verify_predicate", "param_case_count", "boundary_inputs",
    "weak_variant_only_asserts",
];

fn reason_label(canonical: usize) -> &'static str {
    if canonical < V21_REASON_LABELS.len() {
        V21_REASON_LABELS[canonical]
    } else if canonical < V21_REASON_LABELS.len() + V22_REASON_LABELS.len() {
        V22_REASON_LABELS[canonical - V21_REASON_LABELS.len()]
    } else {
        V32_REASON_LABELS[canonical - V21_REASON_LABELS.len() - V22_REASON_LABELS.len()]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FeatureContribution {
    pub feature: String,
    pub label: String,
    pub value: f32,
    pub contribution: f64,
}

#[derive(Clone, Debug)]
pub struct NativeExplanation {
    pub probability: f64,
    pub tier: String,
    pub bias: f64,
    pub contributions: Vec<FeatureContribution>,
    pub top_reasons: Vec<FeatureContribution>,
}

pub fn format_reasons(reasons: &[FeatureContribution]) -> String {
    reasons
        .iter()
        .map(|r| format!("{} ({:+.2})", r.label, r.contribution))
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn format_reason_tags(reasons: &[ReasonTag]) -> String {
    reasons
        .iter()
        .map(|r| format!("{} ({:+.2})", r.label, r.contribution))
        .collect::<Vec<_>>()
        .join(", ")
}

fn positive_top_reasons(contributions: &[FeatureContribution], top_k: usize) -> Vec<FeatureContribution> {
    let mut top: Vec<FeatureContribution> = contributions
        .iter()
        .filter(|c| c.contribution > 0.0)
        .cloned()
        .collect();
    top.sort_by(|a, b| {
        b.contribution
            .total_cmp(&a.contribution)
            .then_with(|| a.feature.cmp(&b.feature))
    });
    top.truncate(top_k);
    top
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PathElement {
    pub feature_index: i32,
    pub zero_fraction: f64,
    pub one_fraction: f64,
    pub pweight: f64,
}

fn extend_path(
    path: &mut [PathElement],
    unique_depth: usize,
    zero_fraction: f64,
    one_fraction: f64,
    feature_index: i32,
) {
    path[unique_depth].feature_index = feature_index;
    path[unique_depth].zero_fraction = zero_fraction;
    path[unique_depth].one_fraction = one_fraction;
    path[unique_depth].pweight = if unique_depth == 0 { 1.0 } else { 0.0 };
    for i in (0..unique_depth).rev() {
        path[i + 1].pweight += one_fraction * path[i].pweight * (i + 1) as f64
            / (unique_depth + 1) as f64;
        path[i].pweight = zero_fraction * path[i].pweight * (unique_depth - i) as f64
            / (unique_depth + 1) as f64;
    }
}

fn unwind_path(path: &mut [PathElement], unique_depth: usize, path_index: usize) {
    let one_fraction = path[path_index].one_fraction;
    let zero_fraction = path[path_index].zero_fraction;
    let mut next_one_portion = path[unique_depth].pweight;
    for i in (0..unique_depth).rev() {
        if one_fraction != 0.0 {
            let tmp = path[i].pweight;
            path[i].pweight = next_one_portion * (unique_depth + 1) as f64
                / ((i + 1) as f64 * one_fraction);
            next_one_portion = tmp
                - path[i].pweight * zero_fraction * (unique_depth - i) as f64
                    / (unique_depth + 1) as f64;
        } else {
            path[i].pweight = path[i].pweight * (unique_depth + 1) as f64
                / (zero_fraction * (unique_depth - i) as f64);
        }
    }
    for i in path_index..unique_depth {
        path[i].feature_index = path[i + 1].feature_index;
        path[i].zero_fraction = path[i + 1].zero_fraction;
        path[i].one_fraction = path[i + 1].one_fraction;
    }
}

fn unwound_path_sum(path: &[PathElement], unique_depth: usize, path_index: usize) -> f64 {
    let one_fraction = path[path_index].one_fraction;
    let zero_fraction = path[path_index].zero_fraction;
    let mut next_one_portion = path[unique_depth].pweight;
    let mut total = 0.0;
    if one_fraction != 0.0 {
        for i in (0..unique_depth).rev() {
            let tmp = next_one_portion / ((i + 1) as f64 * one_fraction);
            total += tmp;
            next_one_portion = path[i].pweight - tmp * zero_fraction * (unique_depth - i) as f64;
        }
    } else {
        for i in (0..unique_depth).rev() {
            total += path[i].pweight / (zero_fraction * (unique_depth - i) as f64);
        }
    }
    total * (unique_depth + 1) as f64
}

fn tree_expected_value(tree: &CompactTree, node: usize) -> f64 {
    let left = tree.left_children[node];
    if left == -1 {
        return tree.split_conditions[node];
    }
    let l = left as usize;
    let r = tree.right_children[node] as usize;
    let lw = tree.sum_hessian[l];
    let rw = tree.sum_hessian[r];
    let lv = tree_expected_value(tree, l);
    let rv = tree_expected_value(tree, r);
    if lw == 0.0 && rw == 0.0 {
        0.0
    } else {
        (lw * lv + rw * rv) / (lw + rw)
    }
}

#[allow(clippy::too_many_arguments)]
fn tree_shap(
    tree: &CompactTree,
    x: &[f32],
    node: usize,
    unique_depth: usize,
    path_buf: &mut [PathElement],
    parent_ptr: usize,
    parent_zero_fraction: f64,
    parent_one_fraction: f64,
    parent_feature_index: i32,
    phi: &mut [f64],
) {
    let ptr = parent_ptr + unique_depth + 1;
    path_buf.copy_within(parent_ptr..parent_ptr + unique_depth + 1, ptr);
    extend_path(&mut path_buf[ptr..], unique_depth, parent_zero_fraction, parent_one_fraction, parent_feature_index);

    let split_index = tree.split_indices[node];
    if tree.left_children[node] == -1 {
        let leaf_value = tree.split_conditions[node];
        for i in 1..=unique_depth {
            let w = unwound_path_sum(&path_buf[ptr..], unique_depth, i);
            let el = path_buf[ptr + i];
            if el.feature_index >= 0 {
                let f = el.feature_index as usize;
                if f < phi.len() {
                    phi[f] += w * (el.one_fraction - el.zero_fraction) * leaf_value;
                }
            }
        }
        return;
    }

    let feat = split_index as usize;
    let val = x[feat];
    let go_left = if val.is_nan() {
        tree.default_left[node] != 0
    } else {
        val < tree.split_conditions[node] as f32
    };
    let (hot, cold) = if go_left {
        (tree.left_children[node] as usize, tree.right_children[node] as usize)
    } else {
        (tree.right_children[node] as usize, tree.left_children[node] as usize)
    };
    let node_weight = tree.sum_hessian[node];
    let hot_zero_fraction = tree.sum_hessian[hot] / node_weight;
    let cold_zero_fraction = tree.sum_hessian[cold] / node_weight;

    let mut incoming_zero_fraction = 1.0f64;
    let mut incoming_one_fraction = 1.0f64;
    let mut depth = unique_depth;
    let mut path_index = 0usize;
    while path_index <= depth {
        if path_buf[ptr + path_index].feature_index == split_index {
            break;
        }
        path_index += 1;
    }
    if path_index != depth + 1 {
        incoming_zero_fraction = path_buf[ptr + path_index].zero_fraction;
        incoming_one_fraction = path_buf[ptr + path_index].one_fraction;
        unwind_path(&mut path_buf[ptr..], depth, path_index);
        depth -= 1;
    }

    tree_shap(
        tree, x, hot, depth + 1, path_buf, ptr,
        hot_zero_fraction * incoming_zero_fraction, incoming_one_fraction,
        split_index, phi,
    );
    tree_shap(
        tree, x, cold, depth + 1, path_buf, ptr,
        cold_zero_fraction * incoming_zero_fraction, 0.0,
        split_index, phi,
    );
}

// ---------------------------------------------------------------------------
// 36-feature extractor (parity with ml/serve_endpoint.py::v2_feature_dict)
// ---------------------------------------------------------------------------

thread_local! {
    static RE_CACHE: RefCell<HashMap<String, Regex>> = RefCell::new(HashMap::new());
}

fn cached_re(p: &str) -> Regex {
    RE_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(r) = map.get(p) {
            return r.clone();
        }
        let r = Regex::new(p).unwrap_or_else(|e| panic!("bad regex {}: {}", p, e));
        map.insert(p.to_string(), r.clone());
        r
    })
}

fn re_count(p: &str, text: &str) -> usize {
    cached_re(p).find_iter(text).count()
}

fn py_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('\\');
            out.push(ch);
        }
    }
    out
}

fn sym_alt(syms: &[String]) -> Option<String> {
    if syms.is_empty() {
        None
    } else {
        Some(syms.iter().map(|s| py_escape(s)).collect::<Vec<_>>().join("|"))
    }
}

const KEYWORDS: &str = concat!(
    "def class return if else elif for while in and or not is None True False import from as with try except ",
    "finally raise pass break continue lambda yield global nonlocal assert del async await self cls this var let const ",
    "function new public private protected static void async await string number boolean true false null undefined ",
    "expect it test describe function return from import export type interface enum struct impl fn pub mut use mod crate ",
    "Self Option Some Result Ok Err unwrap expect assert_eq assert_ne matches"
);

fn idents(text: &str) -> HashSet<String> {
    let kw: HashSet<&str> = KEYWORDS.split_whitespace().collect();
    let mut out = HashSet::new();
    for m in cached_re(r"[A-Za-z_][A-Za-z0-9_]{2,}").find_iter(text) {
        let tok = m.as_str().to_lowercase();
        if !kw.contains(tok.as_str()) {
            out.insert(tok);
        }
    }
    out
}

fn sut_symbols(rec: &DumpRecord) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in &rec.resolved_sut {
        let sym = s.symbol.rsplit('.').next().unwrap_or("").to_string();
        if !sym.is_empty() && !out.contains(&sym) {
            out.push(sym);
        }
    }
    out
}

fn sut_modules(rec: &DumpRecord) -> HashSet<String> {
    let ext_re = cached_re(r"\.(py|cs|ts|tsx|js|jsx|rs)$");
    let mut mods: HashSet<String> = HashSet::new();
    for s in &rec.resolved_sut {
        let p = s.path.as_str();
        let stem = ext_re.replace(p, "").into_owned();
        mods.insert(stem.replace('/', "."));
        mods.insert(stem.clone());
        if let Some(last) = stem.split('/').next_back() {
            mods.insert(last.to_string());
        }
    }
    mods.retain(|m| !m.is_empty());
    mods
}

const WEAK_TS: [&str; 7] = [
    "toBeTruthy", "toBeFalsy", "toBeDefined", "toBeUndefined", "toBeNull", "toBeInstanceOf", "toHaveBeenCalled",
];
const STRONG_TS: [&str; 18] = [
    "toBe", "toEqual", "toStrictEqual", "toContain", "toMatch", "toThrow", "toHaveLength", "toHaveProperty",
    "toBeCloseTo", "toMatchSnapshot", "toMatchInlineSnapshot", "toHaveBeenCalledWith", "toBeGreaterThan",
    "toBeLessThan", "toHaveBeenLastCalledWith", "toHaveBeenNthCalledWith", "rejects", "resolves",
];
const STRONG_CS: [&str; 22] = [
    "Assert.Equal", "Assert.NotEqual", "Assert.StrictEqual", "Assert.Equivalent", "Assert.Contains",
    "Assert.Matches", "Assert.Throws", "Assert.ThrowsAsync", "Assert.Empty", "Assert.NotEmpty", "Assert.Count",
    "Assert.InRange", "Assert.Single", ".Should().Be", ".Should().Equal", ".Should().Contain", ".Should().Match",
    ".Should().Throw", ".Should().HaveCount", ".Should().BeEquivalentTo", ".Should().BeTrue", ".Should().BeFalse",
];
const WEAK_CS: [&str; 7] = [
    "Assert.True", "Assert.False", "Assert.NotNull", "Assert.Null", "Assert.IsType", "Assert.IsAssignableFrom",
    "Assert.ObjectHasProperty",
];

#[derive(Default)]
struct RawCounts {
    asserts: f64,
    assert_strong: f64,
    assert_weak: f64,
    assert_value: f64,
    raises: f64,
    raises_unchecked: f64,
    always_true: f64,
    try_swallow: f64,
    sut_calls: f64,
    sut_calls_unasserted: f64,
    n_stmts: f64,
    assert_mentions_sut: f64,
    mock_targets_sut: f64,
}

fn csharp_features(test: &str, syms: &[String]) -> RawCounts {
    let mut f = RawCounts { asserts: re_count(r"\bAssert\.\w+|\.Should\(\)", test) as f64, ..Default::default() };
    for m in STRONG_CS { f.assert_strong += test.matches(m).count() as f64; }
    for m in WEAK_CS { f.assert_weak += test.matches(m).count() as f64; }
    f.asserts = f.asserts.max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"Assert\.Throws(Async)?\b|\.Should\(\)\.Throw", test) as f64;
    let checked = re_count(r"WithMessage|ParamName|Message", test) as f64;
    f.raises_unchecked = (f.raises - checked).max(0.0);
    f.try_swallow = re_count(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test) as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = format!(r"\b({})\b", alt);
        let re = cached_re(&sym_re);
        for l in test.lines() {
            if (l.contains("Assert.") || l.contains(".Should()")) && re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.mock_targets_sut = re_count(&format!(r"(?:Mock|Substitute\.For|new Mock)<\s*({})\s*>", alt), test) as f64;
        f.sut_calls = re_count(&format!(r"\b({})\s*[.(]", alt), test) as f64;
    }
    f.n_stmts = test.matches(';').count() as f64;
    f.always_true = re_count(r"Assert\.True\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn typescript_features(test: &str, syms: &[String], mods: &HashSet<String>) -> RawCounts {
    let mut f = RawCounts::default();
    for m in STRONG_TS { f.assert_strong += re_count(&format!(r"\.{}\b", m), test) as f64; }
    for m in WEAK_TS { f.assert_weak += re_count(&format!(r"\.{}\b", m), test) as f64; }
    f.assert_strong += re_count(r"\bassert\.(?:equal|strictEqual|deepEqual|deepStrictEqual|ok|throws|match)\b", test) as f64;
    let expect_assert = re_count(r"\bexpect\s*\(|\bassert\b", test) as f64;
    f.asserts = expect_assert.max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"\.toThrow(Error)?\b", test) as f64;
    f.raises_unchecked = re_count(r"\.toThrow(Error)?\s*\(\s*\)", test) as f64;
    f.try_swallow = re_count(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test) as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = cached_re(&format!(r"\b({})\b", alt));
        for l in test.lines() {
            if (l.contains("expect(") || l.contains("assert")) && sym_re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.sut_calls = re_count(&format!(r"\b({})\s*\(", alt), test) as f64;
    }
    let mut targets: Vec<String> = Vec::new();
    for cap in cached_re(r#"(?:vi|jest)\.(?:mock|spyOn)\(\s*['"]([^'"]+)['"]"#).captures_iter(test) {
        if let Some(m) = cap.get(1) { targets.push(m.as_str().to_string()); }
    }
    for cap in cached_re(r#"(?:vi|jest)\.spyOn\(\s*\w+\s*,\s*['"](\w+)['"]"#).captures_iter(test) {
        if let Some(m) = cap.get(1) { targets.push(m.as_str().to_string()); }
    }
    for t in &targets {
        let mod_hit = mods.iter().any(|m| !m.is_empty() && (t.contains(m) || m.contains(t)));
        if mod_hit || syms.contains(t) {
            f.mock_targets_sut += 1.0;
        }
    }
    f.n_stmts = (test.matches(';').count() + re_count(r"\bexpect\s*\(", test)) as f64;
    f.always_true = re_count(r"expect\(\s*true\s*\)\.toBe\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn count_unchecked_should_panic(test: &str) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    while let Some(rel) = test[pos..].find("#[should_panic") {
        let idx = pos + rel;
        let end = test[idx..].find(']').map(|e| idx + e + 1).unwrap_or(test.len());
        let attr = &test[idx..end];
        let has_nonempty_expected = attr.find("expected").is_some_and(|ep| {
            let after = attr[ep + "expected".len()..].trim_start();
            let Some(after_eq) = after.strip_prefix('=') else { return false };
            let after_eq = after_eq.trim_start();
            if let Some(rest) = after_eq.strip_prefix('"') {
                rest.find('"').is_some_and(|q| q > 0)
            } else {
                false
            }
        });
        if !has_nonempty_expected {
            count += 1;
        }
        pos = end;
    }
    count
}

fn rust_features(test: &str, syms: &[String]) -> RawCounts {
    let mut f = RawCounts::default();
    f.assert_strong = (re_count(r"\bassert_eq!|\bassert_ne!", test)
        + re_count(r"\bassert!\s*\([^)]*(?:==|!=|contains\(|matches!\()", test)) as f64;
    f.assert_weak = (re_count(r"\bassert!\s*\([^)]*\.(?:is_ok|is_err|is_some|is_none|is_empty)\(", test)
        + re_count(r"\.(?:unwrap|expect)\(", test)
        + re_count(r"\bassert!\s*\(\s*\w+\s*\)", test)) as f64;
    f.asserts = (re_count(r"\bassert(?:_eq|_ne)?!", test) as f64).max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"#\[should_panic", test) as f64;
    f.raises_unchecked = count_unchecked_should_panic(test) as f64;
    f.try_swallow = test.matches("catch_unwind").count() as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = cached_re(&format!(r"\b({})\b", alt));
        for l in test.lines() {
            if l.contains("assert") && sym_re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.sut_calls = re_count(&format!(r"\b({})\s*\(", alt), test) as f64;
    }
    f.mock_targets_sut = 0.0;
    f.n_stmts = (test.matches(';').count() + re_count(r"(?m);\s*$|^\s*assert", test)) as f64;
    f.always_true = re_count(r"assert!\s*\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn is_comment_kind(k: &str) -> bool {
    k == "comment" || k == "line_continuation"
}

fn named_children_no_comments<'t>(n: tree_sitter::Node<'t>) -> Vec<tree_sitter::Node<'t>> {
    let mut cur = n.walk();
    n.named_children(&mut cur).filter(|c| !is_comment_kind(c.kind())).collect()
}

fn count_python_stmts(root: tree_sitter::Node) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "expression_statement" => {
                let kids = named_children_no_comments(n);
                count += kids.len().max(1);
            }
            "function_definition" | "class_definition" | "return_statement" | "delete_statement"
            | "type_alias_statement" | "for_statement" | "while_statement" | "if_statement"
            | "elif_clause" | "with_statement" | "match_statement" | "raise_statement"
            | "try_statement" | "assert_statement" | "import_statement" | "import_from_statement"
            | "future_import_statement" | "global_statement" | "nonlocal_statement"
            | "pass_statement" | "break_statement" | "continue_statement" => {
                count += 1;
            }
            _ => {}
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    count
}

fn count_python_try_swallow(root: tree_sitter::Node) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "try_statement" {
            let mut handlers: Vec<tree_sitter::Node> = Vec::new();
            let mut is_star = false;
            let mut cur = n.walk();
            for c in n.named_children(&mut cur) {
                match c.kind() {
                    "except_clause" => handlers.push(c),
                    "except_group_clause" => is_star = true,
                    _ => {}
                }
            }
            if !is_star && !handlers.is_empty() {
                let mut ok = true;
                for h in handlers {
                    let kids = named_children_no_comments(h);
                    let body = kids.into_iter().find(|c| c.kind() == "block");
                    let Some(body) = body else { ok = false; break; };
                    let stmts = named_children_no_comments(body);
                    if stmts.is_empty() { continue; }
                    for s in stmts {
                        if !matches!(s.kind(), "pass_statement" | "return_statement" | "continue_statement" | "break_statement") {
                            ok = false;
                        }
                    }
                }
                if ok { count += 1; }
            }
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    count
}

fn parse_python_source(test: &str) -> Option<(String, tree_sitter::Tree)> {
    if let Some(t) = pyparse::parse_python_tree(test) {
        if !t.root_node().has_error() {
            return Some((test.to_string(), t));
        }
    }
    let dedented: String = test.split('\n')
        .map(|l| if let Some(rest) = l.strip_prefix("    ") { rest } else { l })
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(t) = pyparse::parse_python_tree(&dedented) {
        if !t.root_node().has_error() {
            return Some((dedented, t));
        }
    }
    None
}

fn python_features(test: &str, syms: &[String], mods: &HashSet<String>) -> Option<RawCounts> {
    let (src, tree) = parse_python_source(test)?;
    let root = tree.root_node();
    let ast = pyparse::ast_from_tree(root, &src)?;
    let sym_re = sym_alt(syms).map(|alt| cached_re(&format!(r"\b({})\b", alt)));

    let mut f = RawCounts {
        n_stmts: count_python_stmts(root) as f64,
        try_swallow: count_python_try_swallow(root) as f64,
        ..Default::default()
    };

    let all = pyast::walk_bfs(&ast);
    let mut by_id: HashMap<usize, &PyNode> = HashMap::with_capacity(all.len());
    for n in &all {
        by_id.insert(pyast::node_id(n), *n);
    }
    let mut parents: HashMap<usize, usize> = HashMap::with_capacity(all.len());
    for n in &all {
        let pid = pyast::node_id(n);
        for c in n.children() {
            parents.insert(pyast::node_id(c), pid);
        }
    }

    for node in &all {
        match &node.kind {
            PyKind::Assert { test: expr, .. } => {
                f.asserts += 1.0;
                let truthy_const = matches!(&expr.kind, PyKind::Constant { value } if value.truthy());
                let or_truthy = matches!(
                    &expr.kind,
                    PyKind::BoolOp { op: BoolOpKind::Or, values }
                        if values.iter().any(|v| matches!(&v.kind, PyKind::Constant { value } if value.truthy()))
                );
                if truthy_const || or_truthy { f.always_true += 1.0; }
                let subtree = pyast::walk_bfs(expr);
                let compares: Vec<&&PyNode> = subtree.iter().filter(|n| matches!(n.kind, PyKind::Compare { .. })).collect();
                let mut self_cmp = false;
                for c in &compares {
                    if let PyKind::Compare { left, comparators, .. } = &c.kind {
                        if comparators.len() == 1 && pyast::dump_eq(left, &comparators[0]) {
                            self_cmp = true;
                        }
                    }
                }
                if self_cmp { f.always_true += 1.0; }
                let has_call = subtree.iter().any(|n| matches!(n.kind, PyKind::Call { .. }));
                if !compares.is_empty() && has_call && !self_cmp {
                    f.assert_value += 1.0;
                }
                let mut is_weak = compares.is_empty()
                    || matches!(expr.kind, PyKind::Name { .. } | PyKind::Attribute { .. } | PyKind::Call { .. } | PyKind::Subscript { .. });
                for c in &compares {
                    if let PyKind::Compare { ops, comparators, .. } = &c.kind {
                        if !ops.is_empty()
                            && ops.iter().all(|o| matches!(o, CmpOp::Is | CmpOp::IsNot))
                            && comparators.iter().any(|x| pyast::const_is_none(x))
                        {
                            is_weak = true;
                        }
                    }
                }
                if matches!(&expr.kind, PyKind::UnaryOp { op, operand } if op == "Not" && matches!(operand.kind, PyKind::Call { .. })) {
                    is_weak = true;
                }
                let is_const = matches!(expr.kind, PyKind::Constant { .. });
                if is_weak && !self_cmp && !is_const {
                    f.assert_weak += 1.0;
                } else if !self_cmp {
                    f.assert_strong += 1.0;
                }
                if let Some(re) = &sym_re {
                    let text = &src[node.start_byte..node.end_byte];
                    if re.is_match(text) { f.assert_mentions_sut += 1.0; }
                }
            }
            PyKind::With { is_async, .. } => {
                if *is_async { continue; }
                let ctx = &src[node.start_byte..node.end_byte];
                if ctx.contains("raises") || ctx.contains("assertRaises") {
                    f.raises += 1.0;
                    if !ctx.contains("match=") && !ctx.contains("assertRaisesRegex") {
                        f.raises_unchecked += 1.0;
                    }
                }
            }
            PyKind::Call { func, .. } => {
                let name: &str = match &func.kind {
                    PyKind::Name { id, .. } => id.as_str(),
                    PyKind::Attribute { attr, .. } => attr.as_str(),
                    _ => "",
                };
                if !name.is_empty() && syms.iter().any(|s| s == name) {
                    f.sut_calls += 1.0;
                    let mut cur = parents.get(&pyast::node_id(node)).copied();
                    let mut in_assert = false;
                    while let Some(pid) = cur {
                        if let Some(p) = by_id.get(&pid) {
                            if matches!(p.kind, PyKind::Assert { .. }) {
                                in_assert = true;
                                break;
                            }
                        }
                        cur = parents.get(&pid).copied();
                    }
                    if !in_assert { f.sut_calls_unasserted += 1.0; }
                }
                if matches!(name, "patch" | "setattr" | "spy" | "object") {
                    let text = &src[node.start_byte..node.end_byte];
                    let mod_hit = mods.iter().any(|m| !m.is_empty() && text.contains(m.as_str()));
                    let sym_hit = sym_re.as_ref().map(|re| re.is_match(text)).unwrap_or(false);
                    if mod_hit || sym_hit { f.mock_targets_sut += 1.0; }
                }
            }
            _ => {}
        }
    }
    Some(f)
}

fn extract_v21_clean_features_f64(rec: &DumpRecord) -> [f64; 36] {
    let test = rec.test_code_normalized.as_str();
    let helpers = rec.inlined_helpers.join("\n");
    let text = format!("{}\n{}", test, helpers);
    let sig = &rec.static_signals;
    let syms = sut_symbols(rec);
    let mods = sut_modules(rec);
    let f = match rec.language.as_str() {
        "python" => python_features(test, &syms, &mods).unwrap_or_else(|| csharp_features(test, &syms)),
        "typescript" => typescript_features(test, &syms, &mods),
        "rust" => rust_features(test, &syms),
        _ => csharp_features(test, &syms),
    };
    let sut_code = rec.resolved_sut.iter().map(|s| s.code.as_str()).collect::<Vec<_>>().join("\n");
    let asserts = f.asserts.max(1.0);
    let hits = match sym_alt(&syms) {
        Some(alt) => re_count(&format!(r"\b({})\b", alt), &text) as f64,
        None => 0.0,
    };
    let ti = idents(&text);
    let si = idents(&sut_code);
    let shared = ti.intersection(&si).count() as f64;
    let union = (ti.len() + si.len()) as f64 - shared;
    let taint = &rec.taint_signals;
    let sut_lines = sut_code.lines().filter(|l| !l.trim().is_empty()).count() as f64;
    let helper_text = rec.inlined_helpers.join("\n");
    let test_text = if helper_text.is_empty() {
        test.to_string()
    } else {
        format!("{}\n{}", test, helper_text)
    };
    let mut out = [0f64; 36];
    out[0] = (sig.assertions as f64).ln_1p();
    out[1] = (sig.mock_setups as f64).ln_1p();
    out[2] = (sig.mock_verifies as f64).ln_1p();
    out[3] = if sig.cannot_fail { 1.0 } else { 0.0 };
    out[4] = f.assert_strong.ln_1p();
    out[5] = f.assert_weak.ln_1p();
    out[6] = f.assert_value.ln_1p();
    out[7] = f.raises.ln_1p();
    out[8] = f.raises_unchecked.ln_1p();
    out[9] = f.always_true.ln_1p();
    out[10] = f.try_swallow.ln_1p();
    out[11] = f.assert_strong / asserts;
    out[12] = f.assert_weak / asserts;
    out[13] = f.raises / asserts;
    out[14] = f.sut_calls_unasserted / f.sut_calls.max(1.0);
    out[15] = f.n_stmts.ln_1p();
    out[16] = if helpers.is_empty() { 0.0 } else { 1.0 };
    out[17] = if sut_code.is_empty() { 0.0 } else { 1.0 };
    out[18] = hits / asserts;
    out[19] = f.mock_targets_sut.ln_1p();
    out[20] = f.mock_targets_sut / (sig.mock_setups as f64).max(1.0);
    out[21] = f.assert_mentions_sut.ln_1p();
    out[22] = f.assert_mentions_sut / asserts;
    out[23] = shared / union.max(1.0);
    out[24] = shared / (ti.len() as f64).max(1.0);
    out[25] = (taint.mock_passthrough_assert_count as f64).ln_1p();
    out[26] = taint.mock_passthrough_ratio;
    out[27] = (taint.untouched_literal_assert_count as f64).ln_1p();
    out[28] = (taint.sut_ret_value_assert_count as f64).ln_1p();
    out[29] = (taint.sut_ret_smoke_assert_count as f64).ln_1p();
    out[30] = if taint.mock_targets_resolved_sut { 1.0 } else { 0.0 };
    out[31] = if taint.mock_verify_only_oracle { 1.0 } else { 0.0 };
    out[32] = taint.sut_return_arity_vs_asserted;
    out[33] = (taint.sut_ret_value_assert_count as f64) / (taint.sut_branch_count as f64).max(1.0);
    out[34] = (sig.assertions as f64) / sut_lines.max(1.0);
    out[35] = (test_text.chars().count() as f64) / (sut_code.chars().count() as f64).max(1.0);
    out
}

pub fn extract_v21_clean_features(rec: &DumpRecord) -> [f32; 36] {
    let raw = extract_v21_clean_features_f64(rec);
    let mut out = [0f32; 36];
    for (i, v) in raw.iter().enumerate() {
        out[i] = *v as f32;
    }
    out
}

fn extract_v22_extra_f64(rec: &DumpRecord) -> [f64; 7] {
    let taint = &rec.taint_signals;
    [
        (taint.wildcard_mock_verify_count as f64).ln_1p(),
        (taint.sut_stateful_observer_assert_count as f64).ln_1p(),
        (taint.guarded_or_unawaited_assert_count as f64).ln_1p(),
        (taint.delegated_helper_assert_count as f64).ln_1p(),
        (taint.read_mock_verify_count as f64).ln_1p(),
        if taint.reflection_metadata_only { 1.0 } else { 0.0 },
        if taint.constructor_getter_tautology { 1.0 } else { 0.0 },
    ]
}

pub fn extract_v22_clean_features(rec: &DumpRecord) -> [f32; 43] {
    let base = extract_v21_clean_features(rec);
    let extra = extract_v22_extra_f64(rec);
    let mut out = [0f32; 43];
    out[..36].copy_from_slice(&base);
    for (i, v) in extra.iter().enumerate() {
        out[36 + i] = *v as f32;
    }
    out
}

pub fn extract_v32_clean_features(rec: &DumpRecord) -> [f32; 51] {
    let base = extract_v22_clean_features(rec);
    let mut out = [0f32; 51];
    out[..43].copy_from_slice(&base);
    let lang = rec.language.to_ascii_lowercase();
    out[43] = if matches!(lang.as_str(), "python" | "py") { 1.0 } else { 0.0 };
    out[44] = if matches!(lang.as_str(), "csharp" | "cs") { 1.0 } else { 0.0 };
    out[45] = if matches!(lang.as_str(), "typescript" | "ts" | "tsx") { 1.0 } else { 0.0 };
    out[46] = if matches!(lang.as_str(), "rust" | "rs") { 1.0 } else { 0.0 };
    let taint = &rec.taint_signals;
    out[47] = (taint.mock_verify_predicate_count as f64).ln_1p() as f32;
    out[48] = (taint.param_case_count as f64).ln_1p() as f32;
    out[49] = if taint.test_has_boundary_inputs { 1.0 } else { 0.0 };
    out[50] = (taint.weak_variant_only_asserts as f64).ln_1p() as f32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn rejects_unknown_feature_names() {
        let bundle = NativeBundle {
            schema_version: SchemaVersion::V2,
            feature_names: vec!["nope".to_string(); 36],
            calibrators: vec![NativeCalibrator { kind: "platt".into(), coef: 1.0, intercept: 0.0 }],
            tau_block: None,
            tau_audit: None,
            tau_by_language: HashMap::new(),
            per_language_offsets: HashMap::new(),
            models: vec![NativeModelTreeSet { base_score: 0.5, trees: vec![] }],
        };
        assert!(NativeModel::from_bundle(bundle).is_err());
    }

    #[test]
    #[ignore]
    fn parity_from_env() {
        let bundle = std::env::var("TEST_NATIVE_BUNDLE").expect("TEST_NATIVE_BUNDLE");
        let input = std::env::var("TEST_PARITY_INPUT").expect("TEST_PARITY_INPUT");
        let model = NativeModel::from_path(Path::new(&bundle)).expect("load bundle");
        let text = fs::read_to_string(&input).expect("read input");
        let recs: Vec<DumpRecord> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("DumpRecord line")).collect();
        for (i, rec) in recs.iter().enumerate() {
            let p = model.score_record(rec);
            let tier = model.tier_for(&rec.language, p);
            println!("SCORE {{\"i\":{},\"score\":{:.12},\"tier\":\"{}\"}}", i, p, tier);
        }
        if let Ok(bench) = std::env::var("TEST_PARITY_BENCH") {
            let n: usize = bench.parse().unwrap_or(500);
            let t0 = Instant::now();
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += model.score_record(&recs[k % recs.len()]);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("BENCH {{\"n\":{},\"ms\":{:.3},\"tests_per_s\":{:.1},\"acc\":{:.6}}}",
                n, ms, n as f64 / (ms / 1000.0), acc);
        }
    }

    #[test]
    #[ignore]
    fn features_from_env() {
        let input = std::env::var("TEST_PARITY_INPUT").expect("TEST_PARITY_INPUT");
        let text = fs::read_to_string(&input).expect("read input");
        let recs: Vec<DumpRecord> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("DumpRecord line")).collect();
        for (i, rec) in recs.iter().enumerate() {
            let f = extract_v21_clean_features_f64(rec);
            let parts: Vec<String> = f.iter().map(|v| format!("{}", v)).collect();
            println!("FEATURES {{\"i\":{},\"f\":[{}]}}", i, parts.join(","));
        }
    }

    fn legacy_bundle_json() -> String {
        let names: Vec<String> = V21_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        serde_json::json!({
            "schema_version": 2,
            "feature_names": names,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "models": [{
                "base_score": 0.5,
                "trees": [{
                    "left_children": [-1],
                    "right_children": [-1],
                    "split_indices": [0],
                    "split_conditions": [0.25],
                    "default_left": [0]
                }]
            }]
        })
        .to_string()
    }

    #[test]
    fn legacy_bundle_degrades_without_shap_fields() {
        let bundle: NativeBundle = serde_json::from_str(&legacy_bundle_json()).expect("parse legacy bundle");
        assert!(bundle.models[0].trees[0].base_weights.is_empty());
        assert!(bundle.models[0].trees[0].sum_hessian.is_empty());
        let model = NativeModel::from_bundle(bundle).expect("model");
        let x = [0.0f32; 36];
        let (phi, bias) = model.raw_tree_shap_fold(0, &x);
        assert_eq!(phi, vec![0.0f64; 36]);
        assert_eq!(bias, model.margin(0, &x));

        let rec: DumpRecord = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "repo_id": "r",
            "test_id": "t",
            "test_selector": "s",
            "language": "python",
            "file_path": "t.py",
            "span": [1, 1],
            "test_code_normalized": "def test_x():\n    assert f(1) == 1\n",
            "static_signals": {
                "assertions": 1,
                "mock_setups": 0,
                "mock_verifies": 0,
                "cannot_fail": false
            }
        }))
        .expect("record");
        let ex = model.explain_record(&rec, 5);
        assert_eq!(ex.contributions.len(), 36);
        assert!(ex.contributions.iter().all(|c| c.contribution == 0.0));
        assert!(ex.top_reasons.is_empty());
        assert_eq!(ex.bias, 0.25);
        assert!((ex.probability - 1.0 / (1.0 + (-0.25f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn lazy_shap_counts_only_flagged_or_explain_all() {
        let names: Vec<String> = V21_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        let bundle: NativeBundle = serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "feature_names": names,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "tau_audit": 0.5,
            "models": [{
                "base_score": 0.3,
                "trees": [{
                    "left_children": [1, -1, 3, -1, -1],
                    "right_children": [2, -1, 4, -1, -1],
                    "split_indices": [0, 0, 1, 0, 0],
                    "split_conditions": [0.5, 0.0, 0.5, 0.5, 2.0],
                    "default_left": [0, 0, 0, 0, 0],
                    "base_weights": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "sum_hessian": [4.0, 2.0, 2.0, 1.0, 1.0]
                }]
            }]
        }))
        .expect("bundle");
        let model = NativeModel::from_bundle(bundle).expect("model");
        let mk_rec = |assertions: usize, mock_setups: usize| -> DumpRecord {
            serde_json::from_value(serde_json::json!({
                "schema_version": 1,
                "repo_id": "r",
                "test_id": format!("t_{}_{}", assertions, mock_setups),
                "test_selector": "s",
                "language": "python",
                "file_path": "t.py",
                "span": [1, 1],
                "test_code_normalized": "def test_x():\n    assert f(1) == 1\n",
                "static_signals": {
                    "assertions": assertions,
                    "mock_setups": mock_setups,
                    "mock_verifies": 0,
                    "cannot_fail": false
                }
            }))
            .expect("record")
        };
        let ok_rec = mk_rec(1, 0);
        let flagged_rec = mk_rec(1, 1);
        let records = vec![ok_rec, flagged_rec];

        let (findings, calls) = model.evaluate_with_options_counted(&records, false, 2);
        assert_eq!(calls, 1);
        assert_eq!(findings[0].tier, "ok");
        assert!(findings[0].reasons.is_empty());
        assert_eq!(findings[1].tier, "audit");
        assert!(!findings[1].reasons.is_empty());
        assert!(findings[1].reasons.len() <= 2);
        assert!(findings[1].reasons.iter().all(|r| r.contribution > 0.0));

        let (findings, calls) = model.evaluate_with_options_counted(&records, true, 2);
        assert_eq!(calls, 2);
        assert_eq!(findings[0].tier, "ok");
        assert!(!findings[0].reasons.is_empty());
    }

    #[test]
    fn format_reasons_and_positive_top_reasons() {
        let reasons = vec![
            FeatureContribution {
                feature: "taint_sut_ret_smoke_count".into(),
                label: "smoke_only_oracle".into(),
                value: 1.0,
                contribution: 0.41,
            },
            FeatureContribution {
                feature: "taint_sut_return_arity_vs_asserted".into(),
                label: "sut_return_arity".into(),
                value: 1.0,
                contribution: 0.29,
            },
        ];
        assert_eq!(
            format_reasons(&reasons),
            "smoke_only_oracle (+0.41), sut_return_arity (+0.29)"
        );
        let contribs = vec![
            FeatureContribution { feature: "b".into(), label: "b".into(), value: 0.0, contribution: 0.5 },
            FeatureContribution { feature: "a".into(), label: "a".into(), value: 0.0, contribution: 0.5 },
            FeatureContribution { feature: "c".into(), label: "c".into(), value: 0.0, contribution: 0.9 },
            FeatureContribution { feature: "d".into(), label: "d".into(), value: 0.0, contribution: 0.0 },
            FeatureContribution { feature: "e".into(), label: "e".into(), value: 0.0, contribution: -0.3 },
        ];
        let top = positive_top_reasons(&contribs, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].feature, "c");
        assert_eq!(top[1].feature, "a");
        assert_eq!(positive_top_reasons(&contribs, 10).len(), 3);
    }

    #[test]
    #[ignore]
    fn shap_parity_from_env() {
        let bundle = std::env::var("TEST_NATIVE_BUNDLE").expect("TEST_NATIVE_BUNDLE");
        let input = std::env::var("TEST_PARITY_INPUT").expect("TEST_PARITY_INPUT");
        let model = NativeModel::from_path(Path::new(&bundle)).expect("load bundle");
        let text = fs::read_to_string(&input).expect("read input");
        let recs: Vec<DumpRecord> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("DumpRecord line"))
            .collect();
        for (i, rec) in recs.iter().enumerate() {
            let feats = extract_v22_clean_features(rec);
            let x: Vec<f32> = model.feature_map.iter().map(|&src_idx| feats[src_idx]).collect();
            for k in 0..model.bundle.models.len() {
                let (phi, bias) = model.raw_tree_shap_fold(k, &x);
                let parts: Vec<String> = phi
                    .iter()
                    .map(|v| format!("{}", v))
                    .chain(std::iter::once(format!("{}", bias)))
                    .collect();
                println!("SHAP {{\"i\":{},\"fold\":{},\"c\":[{}]}}", i, k, parts.join(","));
            }
            let ex = model.explain_record(rec, 3);
            let reasons = format_reasons(&ex.top_reasons).replace('"', "'");
            println!(
                "REASONS {{\"i\":{},\"probability\":{:.12},\"reasons\":\"{}\"}}",
                i, ex.probability, reasons
            );
        }
        if let Ok(bench) = std::env::var("TEST_BENCH_ITERS") {
            let n: usize = bench.parse().unwrap_or(500);
            let t0 = Instant::now();
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += model.explain_record(&recs[k % recs.len()], 3).probability;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "SHAP_BENCH {{\"n\":{},\"ms\":{:.3},\"ms_per_test\":{:.4},\"tests_per_s\":{:.1},\"acc\":{:.6}}}",
                n, ms, ms / n as f64, n as f64 / (ms / 1000.0), acc
            );
        }
    }

    #[test]
    fn frozen_v221_stage1_bundle_loads_and_scores() {
        let bundle_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("direct_v221_mono_lang_bundle.json");
        assert!(bundle_path.is_file(), "missing {}", bundle_path.display());
        let model = NativeModel::from_path(&bundle_path).expect("load Stage-1 bundle");
        assert_eq!(model.bundle.feature_names.len(), 43);
        assert_eq!(model.bundle.models.len(), 5);
        assert!(
            model
                .bundle
                .per_language_offsets
                .values()
                .any(|&v| v.abs() > 1e-6),
            "expected non-zero per-language Platt offsets"
        );
        let rec: DumpRecord = serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "extractor_version": "2.2.1",
            "repo_id": "test/repo",
            "test_id": "test_sample",
            "test_selector": "test_sample",
            "language": "python",
            "file_path": "test_sample.py",
            "span": [1, 3],
            "test_code_normalized": "def test_sample():\n    out = calc(1)\n    assert out == 2\n",
            "inlined_helpers": [],
            "resolved_sut": [{
                "path": "sut.py",
                "symbol": "calc",
                "line_span": [1, 2],
                "code": "def calc(x):\n    return x * 2\n"
            }],
            "static_signals": {
                "assertions": 1,
                "mock_setups": 0,
                "mock_verifies": 0,
                "cannot_fail": false,
                "rules": []
            }
        }))
        .expect("sample DumpRecord");
        let p = model.score_record(&rec);
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "bad prob: {p}");
    }

    #[test]
    fn v32_schema_version_deserializes_string_and_int_and_rejects_bad() {
        let s_v2: SchemaVersion = serde_json::from_str("2").expect("v2 int");
        assert_eq!(s_v2, SchemaVersion::V2);
        let s_v3_int: SchemaVersion = serde_json::from_str("3").expect("v3 int");
        assert_eq!(s_v3_int, SchemaVersion::V32);
        let s_v3_str: SchemaVersion = serde_json::from_str("\"v3.2\"").expect("v3.2 str");
        assert_eq!(s_v3_str, SchemaVersion::V32);
        assert!(serde_json::from_str::<SchemaVersion>("99").is_err());
        assert!(serde_json::from_str::<SchemaVersion>("\"v9.9\"").is_err());
    }

    #[test]
    fn v32_51_feature_extraction_and_treeshap_parity() {
        let rec: DumpRecord = serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "extractor_version": "3.2",
            "repo_id": "r",
            "test_id": "t",
            "test_selector": "t",
            "language": "rust",
            "file_path": "src/lib.rs",
            "span": [1, 3],
            "test_code_normalized": "#[test]\nfn test_fn() { assert_eq!(calc(0), 1); }",
            "static_signals": {
                "assertions": 1,
                "mock_setups": 0,
                "mock_verifies": 0,
                "cannot_fail": false
            },
            "taint_signals": {
                "mock_passthrough_assert_count": 0,
                "mock_passthrough_ratio": 0.0,
                "untouched_literal_assert_count": 0,
                "sut_ret_value_assert_count": 1,
                "sut_ret_smoke_assert_count": 0,
                "mock_targets_resolved_sut": false,
                "mock_verify_only_oracle": false,
                "sut_return_arity_vs_asserted": 0.0,
                "sut_branch_count": 0,
                "test_distinct_sut_calls": 1,
                "mock_verify_predicate_count": 2,
                "param_case_count": 3,
                "test_has_boundary_inputs": true,
                "weak_variant_only_asserts": 1
            }
        }))
        .expect("v32 record");
        let f22 = extract_v22_clean_features(&rec);
        let f32_v = extract_v32_clean_features(&rec);
        assert_eq!(&f32_v[..43], &f22[..]);
        assert_eq!(f32_v[43], 0.0); // lang_python
        assert_eq!(f32_v[44], 0.0); // lang_csharp
        assert_eq!(f32_v[45], 0.0); // lang_typescript
        assert_eq!(f32_v[46], 1.0); // lang_rust
        assert!((f32_v[47] - (2.0f32).ln_1p()).abs() < 1e-6);
        assert!((f32_v[48] - (3.0f32).ln_1p()).abs() < 1e-6);
        assert_eq!(f32_v[49], 1.0);
        assert!((f32_v[50] - (1.0f32).ln_1p()).abs() < 1e-6);

        let names: Vec<String> = V32_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        let bundle: NativeBundle = serde_json::from_value(serde_json::json!({
            "schema_version": "v3.2",
            "feature_names": names,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "tau_audit": 0.5,
            "models": [{
                "base_score": 0.5,
                "trees": [{
                    "left_children": [1, -1, 3, -1, -1],
                    "right_children": [2, -1, 4, -1, -1],
                    "split_indices": [46, 0, 50, 0, 0],
                    "split_conditions": [0.5, -0.5, 0.5, 0.2, 1.2],
                    "default_left": [0, 0, 0, 0, 0],
                    "base_weights": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "sum_hessian": [4.0, 2.0, 2.0, 1.0, 1.0]
                }]
            }]
        }))
        .expect("v32 bundle");
        let model = NativeModel::from_bundle(bundle).expect("v32 model");
        let p = model.score_record(&rec);
        let ex = model.explain_record(&rec, 5);
        assert_eq!(ex.contributions.len(), 51);
        let shap_sum: f64 = ex.bias + ex.contributions.iter().map(|c| c.contribution).sum::<f64>();
        let logit = (p / (1.0 - p)).ln();
        assert!((shap_sum - logit).abs() < 1e-9, "shap_sum={shap_sum} logit={logit}");
        assert!(ex.top_reasons.iter().any(|r| r.label == "weak_variant_only_asserts"), "{:?}", ex.top_reasons);
        assert!(ex.top_reasons.iter().any(|r| r.label == "lang_rust"), "{:?}", ex.top_reasons);
    }

    #[test]
    fn v32_bundle_rejects_wrong_feature_count() {
        let names43: Vec<String> = V22_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        let bad_v32: NativeBundle = serde_json::from_value(serde_json::json!({
            "schema_version": "v3.2",
            "feature_names": names43,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "models": [{"base_score": 0.5, "trees": []}]
        }))
        .expect("parse");
        assert!(NativeModel::from_bundle(bad_v32).is_err());

        let names51: Vec<String> = V32_CLEAN_FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        let bad_v2: NativeBundle = serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "feature_names": names51,
            "calibrators": [{"kind": "platt", "coef": 1.0, "intercept": 0.0}],
            "models": [{"base_score": 0.5, "trees": []}]
        }))
        .expect("parse");
        assert!(NativeModel::from_bundle(bad_v2).is_err());
    }

    #[test]
    fn rust_should_panic_expected_not_counted_as_unchecked() {
        let bare = "#[test]\n#[should_panic]\nfn t() { boom(); }";
        let f_bare = rust_features(bare, &["boom".into()]);
        assert_eq!(f_bare.raises, 1.0);
        assert_eq!(f_bare.raises_unchecked, 1.0);

        let expected = "#[test]\n#[should_panic(expected = \"invalid input\")]\nfn t() { boom(); }";
        let f_exp = rust_features(expected, &["boom".into()]);
        assert_eq!(f_exp.raises, 1.0);
        assert_eq!(f_exp.raises_unchecked, 0.0);

        let empty_exp = "#[test]\n#[should_panic(expected = \"\")]\nfn t() { boom(); }";
        let f_empty = rust_features(empty_exp, &["boom".into()]);
        assert_eq!(f_empty.raises, 1.0);
        assert_eq!(f_empty.raises_unchecked, 1.0);
    }
}
