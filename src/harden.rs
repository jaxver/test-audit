#![warn(clippy::all)]

use crate::rollup::RollupReport;
use crate::verify::{SurvivingDiff, VerifyItem};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AchHardenItem {
    pub file_path: String,
    pub test_id: String,
    pub sut_file_path: String,
    pub sut_span: [usize; 2],
    pub recommended_strategy: String,
    pub surviving_diffs: Vec<SurvivingDiff>,
    pub unobserved_fields: Vec<String>,
    pub acceptance_contract: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JitCatchItem {
    pub file_path: String,
    pub test_id: String,
    pub sut_file_path: String,
    pub base_ref: String,
    pub existed_on_base: bool,
    pub base_sut_excerpt: String,
    pub head_sut_excerpt: String,
    pub surviving_diffs: Vec<SurvivingDiff>,
    pub guidance: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardenReport {
    pub mode: String,
    pub ach_items: Vec<AchHardenItem>,
    pub jit_items: Vec<JitCatchItem>,
}

fn git_show(root: &Path, rev: &str, path: &str) -> Option<String> {
    let spec = format!("{}:{}", rev, path);
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["show", &spec])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn merge_base(root: &Path, base_ref: &str) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["merge-base", base_ref, "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.is_empty() {
        None
    } else {
        Some(sha)
    }
}

fn excerpt(text: &str) -> String {
    // Keep reports bounded while retaining the head of the SUT excerpt.
    text.chars().take(4000).collect()
}

fn sut_file_for(item: &VerifyItem) -> Option<String> {
    item.surviving_diffs
        .first()
        .map(|d| d.file.clone())
        .filter(|f| !f.is_empty())
}

fn sut_span_for(diffs: &[SurvivingDiff]) -> [usize; 2] {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for d in diffs {
        lo = lo.min(d.line);
        hi = hi.max(d.line);
    }
    if lo == usize::MAX {
        [0, 0]
    } else {
        [lo, hi]
    }
}

fn unobserved_for(test_id: &str, sut_file_path: &str, rollup: Option<&RollupReport>) -> Vec<String> {
    let Some(report) = rollup else { return Vec::new() };
    let mut by_test = Vec::new();
    for f in &report.sut_findings {
        if f.member_test_ids.iter().any(|t| t == test_id) {
            for field in &f.unobserved_fields {
                if !by_test.contains(field) {
                    by_test.push(field.clone());
                }
            }
        }
    }
    if !by_test.is_empty() {
        return by_test;
    }
    let mut by_file = Vec::new();
    for f in &report.sut_findings {
        if f.sut_file_path == sut_file_path {
            for field in &f.unobserved_fields {
                if !by_file.contains(field) {
                    by_file.push(field.clone());
                }
            }
        }
    }
    by_file
}

fn recommended_strategy(diffs: &[SurvivingDiff]) -> &'static str {
    if diffs.len() >= 3 {
        "property_invariant"
    } else {
        "value_assertion"
    }
}

fn jit_guidance() -> &'static str {
    "Review BASE(x) vs HEAD(x) vs HEAD_mutant(x): compare base_sut_excerpt, head_sut_excerpt, and surviving_diffs, then write assertions that distinguish HEAD(x) from HEAD_mutant(x) instead of a blind Pass(HEAD) assertion."
}

/// Stage 4: split hardening work from JiT catching depending on whether a
/// base ref was supplied for diff-scoped verification.
pub fn build_harden_report(
    root: &Path,
    verified: &[VerifyItem],
    rollup: Option<&RollupReport>,
    base_ref: Option<&str>,
) -> HardenReport {
    if let Some(br) = base_ref {
        let mb = merge_base(root, br);
        let mut jit_items = Vec::new();
        for v in verified {
            if v.surviving_diffs.is_empty() {
                continue;
            }
            let Some(sut_file_path) = sut_file_for(v) else { continue };
            let base_content = mb
                .as_deref()
                .and_then(|sha| git_show(root, sha, &sut_file_path));
            let existed_on_base = base_content.is_some();
            let base_sut_excerpt = base_content.map(|c| excerpt(&c)).unwrap_or_default();
            let head_text = git_show(root, "HEAD", &sut_file_path)
                .or_else(|| std::fs::read_to_string(root.join(&sut_file_path)).ok())
                .unwrap_or_default();
            jit_items.push(JitCatchItem {
                file_path: v.file_path.clone(),
                test_id: v.test_id.clone(),
                sut_file_path,
                base_ref: br.to_string(),
                existed_on_base,
                base_sut_excerpt,
                head_sut_excerpt: excerpt(&head_text),
                surviving_diffs: v.surviving_diffs.clone(),
                guidance: jit_guidance().to_string(),
            });
        }
        return HardenReport {
            mode: "jit_catch".to_string(),
            ach_items: Vec::new(),
            jit_items,
        };
    }

    let mut ach_items = Vec::new();
    for v in verified {
        if v.surviving_diffs.is_empty() {
            continue;
        }
        let sut_file_path = sut_file_for(v).unwrap_or_default();
        ach_items.push(AchHardenItem {
            file_path: v.file_path.clone(),
            test_id: v.test_id.clone(),
            sut_span: sut_span_for(&v.surviving_diffs),
            unobserved_fields: unobserved_for(&v.test_id, &sut_file_path, rollup),
            recommended_strategy: recommended_strategy(&v.surviving_diffs).to_string(),
            surviving_diffs: v.surviving_diffs.clone(),
            acceptance_contract: "Pass(HEAD) && AssertKill(m)".to_string(),
            sut_file_path,
        });
    }
    HardenReport {
        mode: "ach_harden".to_string(),
        ach_items,
        jit_items: Vec::new(),
    }
}
