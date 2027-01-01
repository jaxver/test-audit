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
    pub null_tau_block_languages: HashSet<String>,
    pub null_lang_audit_min_prob: f64,
}

impl Default for RefereeConfig {
    fn default() -> Self {
        RefereeConfig {
            top_k: 10,
            max_blocks: 32,
            strict_unverified: false,
            best_effort: false,
            exclude_keys: HashSet::new(),
            null_tau_block_languages: HashSet::new(),
            null_lang_audit_min_prob: 0.75,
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
    let mut audits_2a: Vec<ShortlistEntry> = Vec::new();
    let mut audits_2b: Vec<ShortlistEntry> = Vec::new();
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
        } else if f.defect_probability >= cfg.null_lang_audit_min_prob
            && rec.is_some_and(|r| cfg.null_tau_block_languages.contains(&r.language))
        {
            audits_2a.push(entry);
        } else {
            audits_2b.push(entry);
        }
    }
    let by_prob = |a: &ShortlistEntry, b: &ShortlistEntry| b.defect_probability.partial_cmp(&a.defect_probability).unwrap_or(std::cmp::Ordering::Equal);
    blocks.sort_by(by_prob);
    audits_2a.sort_by(by_prob);
    audits_2b.sort_by(by_prob);
    blocks.truncate(cfg.max_blocks);
    let mut entries = blocks;
    let mut remaining = cfg.top_k.saturating_sub(entries.len());
    let take_2a = remaining.min(audits_2a.len());
    entries.extend(audits_2a[..take_2a].to_vec());
    remaining -= take_2a;
    let take_2b = remaining.min(audits_2b.len());
    entries.extend(audits_2b[..take_2b].to_vec());
    let to_finding = |a: &ShortlistEntry| ModelFinding {
        file_path: a.file_path.clone(),
        test_id: a.test_id.clone(),
        defect_probability: a.defect_probability,
        category: a.category.clone(),
        tier: "audit".into(),
        reasons: a.reasons.clone(),
    };
    let mut unshortlisted: Vec<ModelFinding> = Vec::new();
    unshortlisted.extend(audits_2a[take_2a..].iter().map(to_finding));
    unshortlisted.extend(audits_2b[take_2b..].iter().map(to_finding));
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
    pub crash_only_info: usize,
    pub unverified_downgraded: usize,
    pub skipped: Vec<VerifySkipped>,
}

fn has_surviving_mutant(item: &VerifyItem) -> bool {
    match &item.sac_counts {
        Some(s) => s.s >= 1,
        None => !item.surviving_diffs.is_empty(),
    }
}

fn is_crash_only_without_survivor(item: &VerifyItem) -> bool {
    match &item.sac_counts {
        Some(s) => s.s == 0 && s.a == 0 && s.c >= 1,
        None => false,
    }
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
        let raw_verdict = item.as_ref().map(|v| v.verdict.as_str()).unwrap_or("skipped");
        let verdict = match (raw_verdict, item.as_ref()) {
            ("verified_defect", Some(it)) if !has_surviving_mutant(it) => {
                if is_crash_only_without_survivor(it) {
                    "verify_crash_only"
                } else {
                    "verified_inconclusive"
                }
            }
            (v, _) => v,
        };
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
                "verify_crash_only" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.verdict = "verify_crash_only".into();
                    it.ml_tier_in = Some("block".into());
                    it.final_tier = Some("info".into());
                    it.transition = Some("crash_only_info".into());
                    out.crash_only_info += 1;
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
                "verify_crash_only" => {
                    let it = ev_item.as_mut().expect("verified item");
                    it.verdict = "verify_crash_only".into();
                    it.ml_tier_in = Some("audit".into());
                    it.final_tier = Some("info".into());
                    it.transition = Some("crash_only_info".into());
                    out.crash_only_info += 1;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(language: &str, file_path: &str, test_id: &str) -> DumpRecord {
        serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "repo_id": "r",
            "test_id": test_id,
            "test_selector": test_id,
            "language": language,
            "file_path": file_path,
            "span": [1, 2],
            "test_code_normalized": "test_fn()",
            "sut_file_path": "sut.txt",
            "static_signals": {
                "assertions": 1,
                "mock_setups": 0,
                "mock_verifies": 0,
                "cannot_fail": false
            }
        }))
        .unwrap()
    }

    fn finding(file_path: &str, test_id: &str, p: f64, tier: &str) -> ModelFinding {
        ModelFinding {
            file_path: file_path.to_string(),
            test_id: test_id.to_string(),
            defect_probability: p,
            category: "model-test".into(),
            tier: tier.to_string(),
            reasons: Vec::new(),
        }
    }

    fn cfg_with_null_langs(langs: &[&str], top_k: usize) -> RefereeConfig {
        RefereeConfig {
            top_k,
            null_tau_block_languages: langs.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn null_tau_block_language_audit_precedes_higher_prob_other_language() {
        let records = vec![
            rec("csharp", "tests/CalcTests.cs", "cs"),
            rec("typescript", "src/math.test.ts", "ts"),
        ];
        let findings = vec![
            finding("src/math.test.ts", "ts", 0.85, "audit"),
            finding("tests/CalcTests.cs", "cs", 0.80, "audit"),
        ];
        let cfg = cfg_with_null_langs(&["csharp"], 1);
        let sl = build_shortlist(&records, &findings, &cfg);
        assert_eq!(sl.entries.len(), 1);
        assert_eq!(sl.entries[0].test_id, "cs");
        assert_eq!(sl.unshortlisted_audits.len(), 1);
        assert_eq!(sl.unshortlisted_audits[0].test_id, "ts");
    }

    #[test]
    fn null_tau_block_language_audit_below_min_prob_is_not_prioritized() {
        let records = vec![
            rec("csharp", "tests/CalcTests.cs", "cs"),
            rec("typescript", "src/math.test.ts", "ts"),
        ];
        let findings = vec![
            finding("src/math.test.ts", "ts", 0.85, "audit"),
            finding("tests/CalcTests.cs", "cs", 0.70, "audit"),
        ];
        let cfg = cfg_with_null_langs(&["csharp"], 1);
        let sl = build_shortlist(&records, &findings, &cfg);
        assert_eq!(sl.entries.len(), 1);
        assert_eq!(sl.entries[0].test_id, "ts");
        let unshortlisted: Vec<&str> = sl.unshortlisted_audits.iter().map(|f| f.test_id.as_str()).collect();
        assert_eq!(unshortlisted, vec!["cs"]);
    }

    #[test]
    fn block_rows_precede_null_tau_block_audits() {
        let records = vec![
            rec("csharp", "tests/CalcTests.cs", "cs"),
            rec("typescript", "src/math.test.ts", "blk"),
        ];
        let findings = vec![
            finding("tests/CalcTests.cs", "cs", 0.95, "audit"),
            finding("src/math.test.ts", "blk", 0.60, "block"),
        ];
        let cfg = cfg_with_null_langs(&["csharp"], 2);
        let sl = build_shortlist(&records, &findings, &cfg);
        let order: Vec<&str> = sl.entries.iter().map(|e| e.test_id.as_str()).collect();
        assert_eq!(order, vec!["blk", "cs"]);
    }

    #[test]
    fn empty_null_tau_block_languages_keeps_probability_order() {
        let records = vec![
            rec("csharp", "tests/CalcTests.cs", "cs_hi"),
            rec("typescript", "src/math.test.ts", "ts_mid"),
            rec("csharp", "tests/CalcTests.cs", "cs_lo"),
        ];
        let findings = vec![
            finding("tests/CalcTests.cs", "cs_lo", 0.70, "audit"),
            finding("src/math.test.ts", "ts_mid", 0.85, "audit"),
            finding("tests/CalcTests.cs", "cs_hi", 0.90, "audit"),
        ];
        let cfg = cfg_with_null_langs(&[], 2);
        let sl = build_shortlist(&records, &findings, &cfg);
        let order: Vec<&str> = sl.entries.iter().map(|e| e.test_id.as_str()).collect();
        assert_eq!(order, vec!["cs_hi", "ts_mid"]);
        assert_eq!(sl.unshortlisted_audits.len(), 1);
        assert_eq!(sl.unshortlisted_audits[0].test_id, "cs_lo");
    }

    #[test]
    fn crash_only_without_survivor_is_non_blocking_info() {
        let records = vec![rec("python", "tests/test_x.py", "t1")];
        let findings = vec![finding("tests/test_x.py", "t1", 0.90, "block")];
        let mut cfg = RefereeConfig::default();
        cfg.strict_unverified = true;
        let sl = build_shortlist(&records, &findings, &cfg);
        let resp = VerifyResponse {
            verified: vec![VerifyItem {
                file_path: "tests/test_x.py".into(),
                test_id: "t1".into(),
                test_selector: "tests/test_x.py::t1".into(),
                language: "python".into(),
                line: 1,
                verdict: "verified_defect".into(),
                verdict_reason: "WEAK_ORACLE_CRASH_ONLY".into(),
                sac_counts: Some(crate::verify::SacCounts { s: 0, a: 0, c: 2, ..Default::default() }),
                surviving_diffs: vec![],
                mutants_run: Some(2),
                early_exit: false,
                elapsed_s: 0.2,
                ml_tier_in: None,
                final_tier: None,
                transition: None,
                cached: false,
                probe_order_source: None,
                unchecked_outcomes: vec![],
            }],
            ..Default::default()
        };
        let out = adjudicate(&sl, &findings, &resp, &cfg).unwrap();
        assert!(out.failures.is_empty(), "{:?}", out.failures);
        assert!(out.audits.is_empty(), "{:?}", out.audits);
        assert_eq!(out.crash_only_info, 1);
        assert_eq!(out.verified[0].verdict, "verify_crash_only");
    }
}
