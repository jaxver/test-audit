#![warn(clippy::all)]
//! Pure-Rust Stage-3 mutant-site ranker (`0.25 * site_gbdt_native + 0.75 * op_freq`).

use crate::native_xgb::CompactTree;
use crate::rules::ToolError;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const DEFAULT_BLEND_GBDT_WEIGHT: f64 = 0.25;
pub const DEFAULT_BLEND_OP_WEIGHT: f64 = 0.75;

#[derive(Debug, Deserialize)]
pub struct SiteRankerModelSet {
    #[serde(default)]
    pub base_score: f64,
    #[serde(default)]
    pub base_margin: Option<f64>,
    pub trees: Vec<CompactTree>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct LangBlendWeights {
    pub gbdt_weight: f64,
    pub op_weight: f64,
}

#[derive(Debug, Deserialize)]
pub struct SiteRankerBundle {
    pub schema_version: u32,
    pub kind: String,
    #[serde(default = "default_objective")]
    pub objective: String,
    pub feature_names: Vec<String>,
    pub models: Vec<SiteRankerModelSet>,
    #[serde(default)]
    pub op_survival_priors: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub lang_op_survival_priors: Option<BTreeMap<String, BTreeMap<String, f64>>>,
    #[serde(default)]
    pub global_op_prior: Option<f64>,
    #[serde(default)]
    pub blend_gbdt_weight: Option<f64>,
    #[serde(default)]
    pub blend_op_weight: Option<f64>,
    #[serde(default)]
    pub blend_by_language: Option<BTreeMap<String, LangBlendWeights>>,
}

fn default_objective() -> String {
    "rank:pairwise".to_string()
}

fn default_base_margin(base_score: f64, objective: &str) -> f64 {
    if objective == "rank:pairwise" || objective == "reg:squarederror" || objective == "reg:linear" {
        return base_score;
    }
    let p = base_score.clamp(1e-7, 1.0 - 1e-7);
    (p / (1.0 - p)).ln()
}

fn sigmoid(x: f64) -> f64 {
    let c = x.clamp(-50.0, 50.0);
    1.0 / (1.0 + (-c).exp())
}

fn eval_tree_margin(tree: &CompactTree, x: &[f32]) -> f64 {
    if tree.left_children.is_empty() {
        return 0.0;
    }
    let mut node: usize = 0;
    loop {
        let left = tree.left_children[node];
        let right = tree.right_children[node];
        if left == -1 && right == -1 {
            return tree.split_conditions[node];
        }
        let fi = tree.split_indices[node];
        let next = if fi < 0 || (fi as usize) >= x.len() {
            left
        } else {
            let val = x[fi as usize];
            if val.is_nan() {
                if tree.default_left.get(node).copied().unwrap_or(1) != 0 {
                    left
                } else {
                    right
                }
            } else if val < (tree.split_conditions[node] as f32) {
                left
            } else {
                right
            }
        };
        if next < 0 {
            return tree.split_conditions[node];
        }
        node = next as usize;
    }
}

pub struct SiteRanker {
    bundle: SiteRankerBundle,
    base_margins: Vec<f64>,
    lower_priors: BTreeMap<String, f64>,
    lower_lang_priors: BTreeMap<String, BTreeMap<String, f64>>,
    lower_blend_by_lang: BTreeMap<String, LangBlendWeights>,
}

impl SiteRanker {
    pub fn from_path(path: &Path) -> Result<Self, ToolError> {
        if !path.is_file() {
            return Err(ToolError(format!(
                "site ranker bundle not found: {}",
                path.display()
            )));
        }
        let text = fs::read_to_string(path)
            .map_err(|e| ToolError(format!("site ranker bundle read failed: {e}")))?;
        Self::parse_json(&text)
    }

    pub fn parse_json(text: &str) -> Result<Self, ToolError> {
        let bundle: SiteRankerBundle = serde_json::from_str(text)
            .map_err(|e| ToolError(format!("site ranker bundle parse failed: {e}")))?;
        Self::from_bundle(bundle)
    }

    pub fn from_bundle(bundle: SiteRankerBundle) -> Result<Self, ToolError> {
        if bundle.schema_version != 3 {
            return Err(ToolError(format!(
                "unsupported site ranker schema_version: {}",
                bundle.schema_version
            )));
        }
        if bundle.kind != "site_gbdt_native" {
            return Err(ToolError(format!(
                "unsupported site ranker kind: {}",
                bundle.kind
            )));
        }
        if bundle.models.is_empty() {
            return Err(ToolError("site ranker bundle has no models".to_string()));
        }
        let base_margins: Vec<f64> = bundle
            .models
            .iter()
            .map(|m| {
                m.base_margin
                    .unwrap_or_else(|| default_base_margin(m.base_score, &bundle.objective))
            })
            .collect();
        let mut lower_priors = BTreeMap::new();
        if let Some(priors) = &bundle.op_survival_priors {
            for (k, &v) in priors {
                lower_priors.entry(k.to_lowercase()).or_insert(v);
            }
        }
        let mut lower_lang_priors: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        if let Some(by_lang) = &bundle.lang_op_survival_priors {
            for (lang, ops) in by_lang {
                let inner = lower_lang_priors.entry(lang.to_lowercase()).or_default();
                for (op, &v) in ops {
                    inner.entry(op.to_lowercase()).or_insert(v);
                }
            }
        }
        let mut lower_blend_by_lang: BTreeMap<String, LangBlendWeights> = BTreeMap::new();
        if let Some(by_lang) = &bundle.blend_by_language {
            for (lang, &w) in by_lang {
                lower_blend_by_lang.entry(lang.to_lowercase()).or_insert(w);
            }
        }
        Ok(Self {
            bundle,
            base_margins,
            lower_priors,
            lower_lang_priors,
            lower_blend_by_lang,
        })
    }

    pub fn feature_names(&self) -> &[String] {
        &self.bundle.feature_names
    }

    pub fn op_prior(&self, op: &str) -> f64 {
        let fallback = self.bundle.global_op_prior.unwrap_or(0.5);
        if let Some(priors) = &self.bundle.op_survival_priors {
            if let Some(&v) = priors.get(op) {
                return v;
            }
            if let Some(&v) = self.lower_priors.get(&op.to_lowercase()) {
                return v;
            }
        }
        fallback
    }

    pub fn op_prior_for_lang(&self, lang: &str, op: &str) -> f64 {
        if let Some(by_lang) = &self.bundle.lang_op_survival_priors {
            if let Some(ops) = by_lang.get(lang) {
                if let Some(&v) = ops.get(op) {
                    return v;
                }
            }
        }
        if let Some(ops) = self.lower_lang_priors.get(&lang.to_lowercase()) {
            if let Some(&v) = ops.get(&op.to_lowercase()) {
                return v;
            }
        }
        self.op_prior(op)
    }

    pub fn blend_weights_for_lang(&self, lang: &str) -> (f64, f64) {
        if let Some(w) = self.lower_blend_by_lang.get(&lang.to_lowercase()) {
            return (w.gbdt_weight, w.op_weight);
        }
        (
            self.bundle.blend_gbdt_weight.unwrap_or(DEFAULT_BLEND_GBDT_WEIGHT),
            self.bundle.blend_op_weight.unwrap_or(DEFAULT_BLEND_OP_WEIGHT),
        )
    }

    pub fn score_margin(&self, x: &[f32]) -> Result<f64, ToolError> {
        if x.len() != self.bundle.feature_names.len() {
            return Err(ToolError(format!(
                "site ranker feature length mismatch: got {} expected {}",
                x.len(),
                self.bundle.feature_names.len()
            )));
        }
        let mut sum = 0.0;
        for (mi, model) in self.bundle.models.iter().enumerate() {
            let mut m = self.base_margins[mi];
            for tree in &model.trees {
                m += eval_tree_margin(tree, x);
            }
            sum += m;
        }
        Ok(sum / (self.bundle.models.len() as f64))
    }

    pub fn score_feature_rows(&self, features: &[Vec<f32>], ops: &[&str]) -> Result<Vec<f64>, ToolError> {
        if features.len() != ops.len() {
            return Err(ToolError(format!(
                "site ranker features/ops length mismatch: {} vs {}",
                features.len(),
                ops.len()
            )));
        }
        let has_priors = self.bundle.op_survival_priors.is_some();
        let w_gbdt = self.bundle.blend_gbdt_weight.unwrap_or(DEFAULT_BLEND_GBDT_WEIGHT);
        let w_op = self.bundle.blend_op_weight.unwrap_or(DEFAULT_BLEND_OP_WEIGHT);
        let mut out = Vec::with_capacity(features.len());
        for (x, op) in features.iter().zip(ops.iter()) {
            let margin = self.score_margin(x)?;
            let p_gbdt = sigmoid(margin);
            let score = if has_priors {
                w_gbdt * p_gbdt + w_op * self.op_prior(op)
            } else {
                p_gbdt
            };
            out.push(score);
        }
        Ok(out)
    }

    pub fn score_feature_rows_with_lang(
        &self,
        features: &[Vec<f32>],
        ops: &[&str],
        langs: &[&str],
    ) -> Result<Vec<f64>, ToolError> {
        if features.len() != ops.len() || features.len() != langs.len() {
            return Err(ToolError(format!(
                "site ranker features/ops/langs length mismatch: {} vs {} vs {}",
                features.len(),
                ops.len(),
                langs.len()
            )));
        }
        let has_priors = self.bundle.op_survival_priors.is_some()
            || self.bundle.lang_op_survival_priors.is_some();
        let mut out = Vec::with_capacity(features.len());
        for ((x, op), lang) in features.iter().zip(ops.iter()).zip(langs.iter()) {
            let margin = self.score_margin(x)?;
            let p_gbdt = sigmoid(margin);
            let score = if has_priors {
                let (w_gbdt, w_op) = self.blend_weights_for_lang(lang);
                w_gbdt * p_gbdt + w_op * self.op_prior_for_lang(lang, op)
            } else {
                p_gbdt
            };
            out.push(score);
        }
        Ok(out)
    }

    pub fn order_indices(
        &self,
        features: &[Vec<f32>],
        ops: &[&str],
        xmt_tiers: &[u8],
    ) -> Result<Vec<usize>, ToolError> {
        if features.len() != xmt_tiers.len() {
            return Err(ToolError(format!(
                "site ranker features/xmt_tiers length mismatch: {} vs {}",
                features.len(),
                xmt_tiers.len()
            )));
        }
        let scores = self.score_feature_rows(features, ops)?;
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| xmt_tiers[a].cmp(&xmt_tiers[b]))
                .then_with(|| a.cmp(&b))
        });
        Ok(idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bundle_json() -> &'static str {
        r#"{
            "schema_version": 3,
            "kind": "site_gbdt_native",
            "objective": "rank:pairwise",
            "feature_names": ["f0", "f1"],
            "models": [{
                "base_score": 0.0,
                "base_margin": 0.0,
                "trees": [{
                    "left_children": [1, -1, -1],
                    "right_children": [2, -1, -1],
                    "split_indices": [0, -1, -1],
                    "split_conditions": [0.5, -1.0, 2.0],
                    "default_left": [1, 0, 0]
                }]
            }],
            "op_survival_priors": {"boolean-flip": 0.60, "return-constant": 0.20},
            "global_op_prior": 0.35,
            "blend_gbdt_weight": 0.25,
            "blend_op_weight": 0.75
        }"#
    }

    #[test]
    fn site_ranker_blends_gbdt_and_op_priors_with_fallback() {
        let ranker = SiteRanker::parse_json(sample_bundle_json()).unwrap();
        let feats = vec![vec![0.0_f32, 0.0], vec![1.0_f32, 0.0], vec![1.0_f32, 0.0]];
        let ops = ["return-constant", "Boolean-Flip", "unseen-op"];
        let scores = ranker.score_feature_rows(&feats, &ops).unwrap();

        let p_low = sigmoid(-1.0);
        let p_hi = sigmoid(2.0);
        assert!((scores[0] - (0.25 * p_low + 0.75 * 0.20)).abs() < 1e-12);
        assert!((scores[1] - (0.25 * p_hi + 0.75 * 0.60)).abs() < 1e-12);
        assert!((scores[2] - (0.25 * p_hi + 0.75 * 0.35)).abs() < 1e-12);

        let order = ranker.order_indices(&feats, &ops, &[0, 1, 2]).unwrap();
        assert_eq!(order, vec![1, 2, 0]);
    }

    #[test]
    fn frozen_v3_bundle_loads_and_matches_optional_parity_fixture() {
        let bundle_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("v3_site_ranker_bundle.json");
        assert!(bundle_path.is_file(), "missing {}", bundle_path.display());
        let ranker = SiteRanker::from_path(&bundle_path).unwrap();
        assert_eq!(ranker.feature_names().len(), 53);

        if let Ok(fixture) = std::env::var("TEST_SITE_RANKER_PARITY_JSON") {
            #[derive(Deserialize)]
            struct ParityRow {
                x: Vec<f32>,
                op: String,
                expected: f64,
            }
            let text = fs::read_to_string(&fixture).unwrap();
            let rows: Vec<ParityRow> = serde_json::from_str(&text).unwrap();
            let feats: Vec<Vec<f32>> = rows.iter().map(|r| r.x.clone()).collect();
            let ops: Vec<&str> = rows.iter().map(|r| r.op.as_str()).collect();
            let t0 = std::time::Instant::now();
            let got = ranker.score_feature_rows(&feats, &ops).unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut max_diff = 0.0_f64;
            for (g, r) in got.iter().zip(rows.iter()) {
                let d = (g - r.expected).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            eprintln!(
                "site_ranker_parity rows={} max_abs_diff={:.3e} total_ms={:.3} ms_per_site={:.5}",
                rows.len(),
                max_diff,
                elapsed_ms,
                elapsed_ms / (rows.len().max(1) as f64)
            );
            assert!(max_diff < 1e-6, "parity diff {max_diff} >= 1e-6");
        }
    }

    #[test]
    fn hierarchical_lang_op_priors_and_per_lang_blend_weights() {
        let json = r#"{
            "schema_version": 3,
            "kind": "site_gbdt_native",
            "objective": "rank:pairwise",
            "feature_names": ["f0", "f1"],
            "models": [{
                "base_score": 0.0,
                "base_margin": 0.0,
                "trees": [{
                    "left_children": [1, -1, -1],
                    "right_children": [2, -1, -1],
                    "split_indices": [0, -1, -1],
                    "split_conditions": [0.5, -1.0, 2.0],
                    "default_left": [1, 0, 0]
                }]
            }],
            "op_survival_priors": {"boolean-flip": 0.50, "return-constant": 0.20},
            "lang_op_survival_priors": {
                "rust": {"boolean-flip": 0.72},
                "csharp": {"return-constant": 0.44}
            },
            "global_op_prior": 0.30,
            "blend_gbdt_weight": 0.25,
            "blend_op_weight": 0.75,
            "blend_by_language": {
                "rust": {"gbdt_weight": 0.60, "op_weight": 0.40},
                "csharp": {"gbdt_weight": 0.40, "op_weight": 0.60}
            }
        }"#;
        let ranker = SiteRanker::parse_json(json).unwrap();
        let feats = vec![
            vec![1.0_f32, 0.0],
            vec![1.0_f32, 0.0],
            vec![0.0_f32, 0.0],
            vec![1.0_f32, 0.0],
        ];
        let ops = ["boolean-flip", "boolean-flip", "return-constant", "unseen-op"];
        let langs = ["Rust", "typescript", "CSharp", "python"];
        let got = ranker.score_feature_rows_with_lang(&feats, &ops, &langs).unwrap();
        let p_hi = sigmoid(2.0);
        let p_low = sigmoid(-1.0);
        assert!((got[0] - (0.60 * p_hi + 0.40 * 0.72)).abs() < 1e-12);
        assert!((got[1] - (0.25 * p_hi + 0.75 * 0.50)).abs() < 1e-12);
        assert!((got[2] - (0.40 * p_low + 0.60 * 0.44)).abs() < 1e-12);
        assert!((got[3] - (0.25 * p_hi + 0.75 * 0.30)).abs() < 1e-12);
    }

    #[test]
    fn v32_site_ranker_parity_from_env() {
        let (Ok(bundle_path), Ok(fixture_path)) = (
            std::env::var("TEST_SITE_RANKER_V32_BUNDLE"),
            std::env::var("TEST_SITE_RANKER_V32_PARITY_JSON"),
        ) else {
            return;
        };
        #[derive(Deserialize)]
        struct ParityRow {
            x: Vec<f32>,
            op: String,
            lang: String,
            expected: f64,
        }
        let ranker = SiteRanker::from_path(Path::new(&bundle_path)).unwrap();
        let rows: Vec<ParityRow> = serde_json::from_str(&fs::read_to_string(&fixture_path).unwrap()).unwrap();
        let feats: Vec<Vec<f32>> = rows.iter().map(|r| r.x.clone()).collect();
        let ops: Vec<&str> = rows.iter().map(|r| r.op.as_str()).collect();
        let langs: Vec<&str> = rows.iter().map(|r| r.lang.as_str()).collect();
        let got = ranker.score_feature_rows_with_lang(&feats, &ops, &langs).unwrap();
        let max_diff = got
            .iter()
            .zip(rows.iter())
            .map(|(g, r)| (g - r.expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("site_ranker_v32_parity rows={} max_abs_diff={:.3e}", rows.len(), max_diff);
        assert!(max_diff < 1e-12, "v32 site ranker parity diff {max_diff} >= 1e-12");
    }
}
