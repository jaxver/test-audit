use crate::dump::DumpRecord;
use crate::model::{ModelFinding, ReasonTag};
use crate::rules::{is_blocking_rule, ToolError};
use crate::verify::{VerifyItem, VerifyResponse, VerifySkipped};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct RefereeConfig {
    pub top_k: usize,
    pub max_blocks: usize,
    pub strict_unverified: bool,
    pub best_effort: bool,
    /// (file_path, test_id) pairs excluded from the shortlist (stage-1 static block or baseline-exempt).
    pub exclude_keys: HashSet<(String, String)>,
}

impl Default for RefereeConfig {
    fn default() -> Self {
        RefereeConfig {
            top_k: 10,
            max_blocks: 32,
            strict_unverified: false,
            best_effort: false,
            exclude_keys: HashSet::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ShortlistEntry {
    pub file_path: String,
    pub test_id: String,
    pub tier: String,
    pub defect_probability: f64,
    pub category: String,
    pub reasons: Vec<ReasonTag>,
}

#[derive(Clone, Debug, Default)]
pub struct Shortlist {
    pub entries: Vec<ShortlistEntry>,
    pub pre_skipped: Vec<VerifySkipped>,
    pub unshortlisted_audits: Vec<ModelFinding>,
    pub excluded: usize,
}

fn empty_sut(rec: Option<&DumpRecord>) -> bool {
    match rec {
        Some(r) => match r.sut_file_path.as_deref() {
            Some(p) => p.trim().is_empty(),
            None => true,
        },
        None => true,
    }
}

pub fn build_shortlist(records: &[DumpRecord], model_findings: &[ModelFinding], cfg: &RefereeConfig) -> Shortlist {
    let mut rec_map: HashMap<(&str, &str), &DumpRecord> = HashMap::new();
    for r in records {
        rec_map.insert((r.file_path.as_str(), r.test_id.as_str()), r);
    }
    let mut blocks: Vec<ShortlistEntry> = Vec::new();
    let mut audits: Vec<ShortlistEntry> = Vec::new();
    let mut skipped: Vec<VerifySkipped> = Vec::new();
    let mut excluded = 0usize;
    for f in model_findings {
        if f.tier != "block" && f.tier != "audit" {
            continue;
        }
        let key = (f.file_path.clone(), f.test_id.clone());
        if cfg.exclude_keys.contains(&key) {
            excluded += 1;
            continue;
        }
        let rec = rec_map.get(&(f.file_path.as_str(), f.test_id.as_str())).copied();
        if let Some(r) = rec {
            if r.static_signals.rules.iter().any(|rule| is_blocking_rule(rule)) {
                excluded += 1;
                continue;
            }
        }
        let entry = ShortlistEntry {
            file_path: f.file_path.clone(),
            test_id: f.test_id.clone(),
            tier: f.tier.clone(),
            defect_probability: f.defect_probability,
            category: f.category.clone(),
            reasons: f.reasons.clone(),
        };
        if empty_sut(rec) {
            skipped.push(VerifySkipped {
                file_path: f.file_path.clone(),
                test_id: f.test_id.clone(),
                reason: "no_resolved_sut".into(),
            });
        }
        if f.tier == "block" {
            blocks.push(entry);
        } else {
            audits.push(entry);
        }
    }
    blocks.sort_by(|a, b| b.defect_probability.partial_cmp(&a.defect_probability).unwrap_or(std::cmp::Ordering::Equal));
    audits.sort_by(|a, b| b.defect_probability.partial_cmp(&a.defect_probability).unwrap_or(std::cmp::Ordering::Equal));
    blocks.truncate(cfg.max_blocks);
    let remaining = cfg.top_k.saturating_sub(blocks.len()).min(audits.len());
    let mut entries = blocks;
    entries.extend(audits[..remaining].to_vec());
    let unshortlisted: Vec<ModelFinding> = audits[remaining..]
        .iter()
        .map(|a| ModelFinding {
            file_path: a.file_path.clone(),
            test_id: a.test_id.clone(),
            defect_probability: a.defect_probability,
            category: a.category.clone(),
            tier: "audit".into(),
            reasons: a.reasons.clone(),
        })
        .collect();
    Shortlist { entries, pre_skipped: skipped, unshortlisted_audits: unshortlisted, excluded }
}

#[derive(Clone, Debug)]
pub struct RefereeFailure {
    pub file_path: String,
    pub test_id: String,
    pub line: usize,
    pub message: String,
    pub transition: String,
}

#[derive(Clone, Debug, Default)]
pub struct RefereeOutcome {
    pub failures: Vec<RefereeFailure>,
    pub audits: Vec<ModelFinding>,
    pub verified: Vec<VerifyItem>,
    pub refuted_blocks: usize,
    pub refuted_audits: usize,
    pub unverified_downgraded: usize,
    pub skipped: Vec<VerifySkipped>,
}

fn sac_str(item: &VerifyItem) -> String {
    match &item.sac_counts {
        Some(s) => format!("S={} A={} C={}", s.s, s.a, s.c),
        None => "S=? A=? C=?".into(),
    }
}

fn numbered_diffs(item: &VerifyItem) -> String {
    let mut out = String::new();
    for (i, d) in item.surviving_diffs.iter().enumerate() {
        out.push_str(&format!("\n  {}. line {} [{}]: `{}` -> `{}`", i + 1, d.line, d.op, d.before, d.after));
    }
    out
}

pub fn adjudicate(
    shortlist: &Shortlist,
    model_findings: &[ModelFinding],
    resp: &VerifyResponse,
    cfg: &RefereeConfig,
) -> Result<RefereeOutcome, ToolError> {
    let mut verified_map: HashMap<(String, String), VerifyItem> = HashMap::new();
    for v in &resp.verified {
        verified_map.insert((v.file_path.clone(), v.test_id.clone()), v.clone());
    }
    let mut skipped_map: HashMap<(String, String), String> = HashMap::new();
    for s in &resp.skipped {
        skipped_map.insert((s.file_path.clone(), s.test_id.clone()), s.reason.clone());
    }
    for s in &shortlist.pre_skipped {
        skipped_map.entry((s.file_path.clone(), s.test_id.clone())).or_insert_with(|| s.reason.clone());
    }
    let mut out = RefereeOutcome::default();
    let mut audit_seen: HashSet<(String, String)> = HashSet::new();
    let shortlisted_keys: HashSet<(String, String)> = shortlist.entries.iter().map(|e| (e.file_path.clone(), e.test_id.clone())).collect();

    for entry in &shortlist.entries {
        let key = (entry.file_path.clone(), entry.test_id.clone());
        let item = verified_map.get(&key).cloned();
        let skip_reason = skipped_map.get(&key).cloned();
        if item.is_none() && skip_reason.is_none() {
            if !cfg.best_effort {
                return Err(ToolError(format!(
                    "verify response missing shortlisted test {}::{}",
                    entry.file_path, entry.test_id
                )));
            }
        }
        let verdict = item.as_ref().map(|v| v.verdict.as_str()).unwrap_or("skipped");
        let mut ev_item = item.clone();
        if entry.tier == "block" {
            match verdict {
                "verified_defect" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.ml_tier_in = Some("block".into());
                    it.final_tier = Some("block".into());
                    it.transition = Some("block_confirmed".into());
                    let line = it.line;
                    let msg = format!(
                        "{} [verified-defect] (ml={:.2} block -> {} in {:.2}s){}",
                        it.test_id,
                        entry.defect_probability,
                        sac_str(it),
                        it.elapsed_s,
                        numbered_diffs(it)
                    );
                    out.failures.push(RefereeFailure {
                        file_path: entry.file_path.clone(),
                        test_id: entry.test_id.clone(),
                        line,
                        message: msg,
                        transition: "block_confirmed".into(),
                    });
                }
                "verified_ok" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.ml_tier_in = Some("block".into());
                    it.final_tier = Some("ok".into());
                    it.transition = Some("block_refuted".into());
                    out.refuted_blocks += 1;
                }
                _ => {
                    let reason = skip_reason.clone().unwrap_or_else(|| "inconclusive".into());
                    if let Some(it) = ev_item.as_mut() {
                        it.ml_tier_in = Some("block".into());
                        it.final_tier = Some(if cfg.strict_unverified { "block".into() } else { "audit".into() });
                        it.transition = Some("block_unverified".into());
                    }
                    if cfg.strict_unverified {
                        out.failures.push(RefereeFailure {
                            file_path: entry.file_path.clone(),
                            test_id: entry.test_id.clone(),
                            line: ev_item.as_ref().map(|v| v.line).unwrap_or(0),
                            message: format!(
                                "{} [verified-defect] (ml={:.2} block -> unverified: {})",
                                entry.test_id, entry.defect_probability, reason
                            ),
                            transition: "block_unverified".into(),
                        });
                    } else {
                        out.unverified_downgraded += 1;
                        audit_seen.insert(key.clone());
                        out.audits.push(ModelFinding {
                            file_path: entry.file_path.clone(),
                            test_id: entry.test_id.clone(),
                            defect_probability: entry.defect_probability,
                            category: entry.category.clone(),
                            tier: "audit".into(),
                            reasons: entry.reasons.clone(),
                        });
                    }
                }
            }
        } else {
            match verdict {
                "verified_defect" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.ml_tier_in = Some("audit".into());
                    it.final_tier = Some("block".into());
                    it.transition = Some("audit_promoted".into());
                    let line = it.line;
                    let msg = format!(
                        "{} [verified-defect] (ml={:.2} audit -> {} in {:.2}s){}",
                        it.test_id,
                        entry.defect_probability,
                        sac_str(it),
                        it.elapsed_s,
                        numbered_diffs(it)
                    );
                    out.failures.push(RefereeFailure {
                        file_path: entry.file_path.clone(),
                        test_id: entry.test_id.clone(),
                        line,
                        message: msg,
                        transition: "audit_promoted".into(),
                    });
                }
                "verified_ok" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.ml_tier_in = Some("audit".into());
                    it.final_tier = Some("ok".into());
                    it.transition = Some("audit_refuted".into());
                    out.refuted_audits += 1;
                }
                _ => {
                    if let Some(it) = ev_item.as_mut() {
                        it.ml_tier_in = Some("audit".into());
                        it.final_tier = Some("audit".into());
                        it.transition = Some("audit_unverified".into());
                    }
                    audit_seen.insert(key.clone());
                    out.audits.push(ModelFinding {
                        file_path: entry.file_path.clone(),
                        test_id: entry.test_id.clone(),
                        defect_probability: entry.defect_probability,
                        category: entry.category.clone(),
                        tier: "audit".into(),
                        reasons: entry.reasons.clone(),
                    });
                }
            }
        }
        if let Some(it) = ev_item {
            out.verified.push(it);
        }
    }
    // Unshortlisted audits stay non-blocking WARNs.
    for a in &shortlist.unshortlisted_audits {
        let k = (a.file_path.clone(), a.test_id.clone());
        if audit_seen.insert(k) {
            out.audits.push(a.clone());
        }
    }
    // Model audit findings that were never in the shortlist (excluded/unresolved handled above).
    for f in model_findings {
        if f.tier != "audit" {
            continue;
        }
        let k = (f.file_path.clone(), f.test_id.clone());
        if shortlisted_keys.contains(&k) || audit_seen.contains(&k) || cfg.exclude_keys.contains(&k) {
            continue;
        }
        audit_seen.insert(k);
        out.audits.push(f.clone());
    }
    out.skipped = resp.skipped.clone();
    Ok(out)
}
