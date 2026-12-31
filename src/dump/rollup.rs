use super::DumpRecord;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct SutRollupInput<'a> {
    pub record: &'a DumpRecord,
    pub defect_probability: Option<f64>,
    pub flagged: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SutRollup {
    pub sut_file_path: String,
    pub sut_symbol: String,
    pub covering_tests: usize,
    pub flagged_tests: usize,
    pub strong_oracle_tests: usize,
    pub min_defect_probability: Option<f64>,
    pub max_sut_ret_value_asserts: usize,
    pub pseudo_tested: bool,
    pub test_ids: Vec<String>,
}

/// Group covered tests by (sut file, primary SUT symbol) and flag pseudo-tested SUTs:
/// all covering tests flagged, zero strong (return-value or stateful observer) oracles.
pub fn group_by_sut(items: &[SutRollupInput<'_>]) -> Vec<SutRollup> {
    let mut groups: BTreeMap<(String, String), SutRollup> = BTreeMap::new();
    for item in items {
        let Some(path) = item.record.sut_file_path.as_deref().filter(|p| !p.is_empty()) else {
            continue;
        };
        let symbol = item
            .record
            .resolved_sut
            .first()
            .map(|s| s.symbol.clone())
            .unwrap_or_else(|| "<module>".to_string());
        let entry = groups.entry((path.to_string(), symbol.clone())).or_insert_with(|| SutRollup {
            sut_file_path: path.to_string(),
            sut_symbol: symbol,
            covering_tests: 0,
            flagged_tests: 0,
            strong_oracle_tests: 0,
            min_defect_probability: None,
            max_sut_ret_value_asserts: 0,
            pseudo_tested: false,
            test_ids: Vec::new(),
        });
        entry.covering_tests += 1;
        if item.flagged {
            entry.flagged_tests += 1;
        }
        let taint = &item.record.taint_signals;
        let has_strong = taint.sut_ret_value_assert_count > 0
            || taint.sut_stateful_observer_assert_count > 0;
        if has_strong && !item.flagged {
            entry.strong_oracle_tests += 1;
        }
        if let Some(p) = item.defect_probability {
            entry.min_defect_probability = Some(match entry.min_defect_probability {
                Some(cur) => cur.min(p),
                None => p,
            });
        }
        entry.max_sut_ret_value_asserts = entry
            .max_sut_ret_value_asserts
            .max(taint.sut_ret_value_assert_count);
        entry.test_ids.push(item.record.test_id.clone());
    }
    let mut out: Vec<SutRollup> = groups.into_values().collect();
    for row in &mut out {
        row.test_ids.sort();
        row.pseudo_tested = row.covering_tests >= 1
            && row.flagged_tests == row.covering_tests
            && row.strong_oracle_tests == 0;
    }
    out.sort_by(|a, b| {
        b.pseudo_tested
            .cmp(&a.pseudo_tested)
            .then_with(|| b.flagged_tests.cmp(&a.flagged_tests))
            .then_with(|| a.sut_file_path.cmp(&b.sut_file_path))
            .then_with(|| a.sut_symbol.cmp(&b.sut_symbol))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::{StaticSignals, SutEntry, TaintSignals};

    fn rec(id: &str, path: Option<&str>, sym: Option<&str>, ret: usize, obs: usize) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "2.2".into(),
            repo_id: "r".into(),
            test_id: id.into(),
            test_selector: id.into(),
            language: "rust".into(),
            file_path: "tests/t.rs".into(),
            span: [1, 2],
            test_code_normalized: "assert_eq!(x, 1)".into(),
            inlined_helpers: vec![],
            helper_line_spans: vec![],
            diff_reason: None,
            resolved_sut: sym
                .map(|s| vec![SutEntry {
                    path: path.unwrap_or("src/lib.rs").into(),
                    symbol: s.into(),
                    code: String::new(),
                    line_span: [1, 2],
                }])
                .unwrap_or_default(),
            resolved_sut_callees: vec![],
            module_ids: vec![],
            module_id: String::new(),
            module_resolved: false,
            sut_file_path: path.map(str::to_string),
            sut_line_span: None,
            static_signals: StaticSignals {
                assertions: 1,
                mock_setups: 0,
                mock_verifies: 0,
                cannot_fail: false,
                rules: vec![],
            },
            taint_signals: TaintSignals {
                sut_ret_value_assert_count: ret,
                sut_stateful_observer_assert_count: obs,
                ..TaintSignals::default()
            },
            assertion_sites: Vec::new(),
        }
    }

    #[test]
    fn pseudo_tested_when_all_flagged_and_no_strong_oracles() {
        let a = rec("t3", Some("src/a.rs"), Some("f"), 0, 0);
        let b = rec("t1", Some("src/a.rs"), Some("f"), 0, 0);
        let c = rec("t2", Some("src/a.rs"), Some("f"), 0, 0);
        let items = vec![
            SutRollupInput { record: &a, defect_probability: Some(0.9), flagged: true },
            SutRollupInput { record: &b, defect_probability: Some(0.4), flagged: true },
            SutRollupInput { record: &c, defect_probability: Some(0.7), flagged: true },
        ];
        let rows = group_by_sut(&items);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert!(row.pseudo_tested);
        assert_eq!(row.covering_tests, 3);
        assert_eq!(row.flagged_tests, 3);
        assert_eq!(row.strong_oracle_tests, 0);
        assert_eq!(row.min_defect_probability, Some(0.4));
        assert_eq!(row.test_ids, vec!["t1", "t2", "t3"]);
    }

    #[test]
    fn smoke_sibling_beside_strong_value_tests_not_pseudo_tested() {
        let smoke = rec("smoke", Some("src/a.rs"), Some("f"), 0, 0);
        let v1 = rec("v1", Some("src/a.rs"), Some("f"), 2, 0);
        let v2 = rec("v2", Some("src/a.rs"), Some("f"), 1, 0);
        let v3 = rec("v3", Some("src/a.rs"), Some("f"), 1, 0);
        let items = vec![
            SutRollupInput { record: &smoke, defect_probability: Some(0.8), flagged: true },
            SutRollupInput { record: &v1, defect_probability: Some(0.1), flagged: false },
            SutRollupInput { record: &v2, defect_probability: None, flagged: false },
            SutRollupInput { record: &v3, defect_probability: Some(0.2), flagged: false },
        ];
        let rows = group_by_sut(&items);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert!(!row.pseudo_tested);
        assert_eq!(row.covering_tests, 4);
        assert_eq!(row.flagged_tests, 1);
        assert_eq!(row.strong_oracle_tests, 3);
        assert_eq!(row.min_defect_probability, Some(0.1));
        assert_eq!(row.max_sut_ret_value_asserts, 2);
    }

    #[test]
    fn unresolved_skipped_module_fallback_and_deterministic_sort() {
        let unresolved = rec("skip", None, None, 0, 0);
        let no_sym = rec("mod_test", Some("src/b.rs"), None, 0, 0);
        let pseudo = rec("p", Some("src/a.rs"), Some("x"), 0, 0);
        let flagged_weak = rec("w", Some("src/c.rs"), Some("y"), 1, 0);
        let strong = rec("s", Some("src/a.rs"), Some("z"), 1, 0);
        let items = vec![
            SutRollupInput { record: &unresolved, defect_probability: Some(0.5), flagged: true },
            SutRollupInput { record: &no_sym, defect_probability: None, flagged: false },
            SutRollupInput { record: &pseudo, defect_probability: Some(0.6), flagged: true },
            SutRollupInput { record: &flagged_weak, defect_probability: Some(0.5), flagged: true },
            SutRollupInput { record: &strong, defect_probability: Some(0.2), flagged: false },
        ];
        let rows = group_by_sut(&items);
        assert_eq!(rows.len(), 4);
        // pseudo_tested desc, flagged_tests desc, path asc, symbol asc
        assert_eq!(rows[0].sut_symbol, "x");
        assert!(rows[0].pseudo_tested);
        assert_eq!(rows[1].sut_symbol, "y");
        assert!(rows[1].pseudo_tested);
        assert_eq!(rows[2].sut_symbol, "z");
        assert_eq!(rows[2].sut_file_path, "src/a.rs");
        assert_eq!(rows[3].sut_symbol, "<module>");
        assert_eq!(rows[3].sut_file_path, "src/b.rs");
        assert_eq!(rows[2].min_defect_probability, Some(0.2));
    }

    #[test]
    fn legacy_taint_signals_json_deserializes_with_new_fields_defaulted() {
        let legacy = r#"{
            "mock_passthrough_assert_count": 1,
            "mock_passthrough_ratio": 0.5,
            "untouched_literal_assert_count": 0,
            "sut_ret_value_assert_count": 1,
            "sut_ret_smoke_assert_count": 0,
            "mock_targets_resolved_sut": false,
            "mock_verify_only_oracle": false,
            "sut_return_arity_vs_asserted": 1.0,
            "sut_branch_count": 2,
            "test_distinct_sut_calls": 1
        }"#;
        let signals: TaintSignals = serde_json::from_str(legacy).expect("legacy taint json");
        assert_eq!(signals.mock_passthrough_assert_count, 1);
        assert_eq!(signals.wildcard_mock_verify_count, 0);
        assert_eq!(signals.sut_stateful_observer_assert_count, 0);
    }
}
