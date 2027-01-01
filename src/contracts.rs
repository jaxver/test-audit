#![warn(clippy::all)]
//! Milestone 4.4: Two-class Claim-vs-Trace contract verifier and anti-gaming diff-rename guard.

use crate::dump::DumpRecord;
use crate::verdict::TestTraceRecord;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContractClass {
    StrictFault,
    ValidationClaim,
}

impl ContractClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            ContractClass::StrictFault => "strict_fault",
            ContractClass::ValidationClaim => "validation_claim",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractClaim {
    pub class: ContractClass,
    pub token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractViolation {
    pub file_path: String,
    pub test_id: String,
    pub line: usize,
    pub class: ContractClass,
    pub matched_claim: String,
    pub traced_error_branches: u32,
    pub fault_mocks: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContractClaimStripped {
    pub file_path: String,
    pub base_test_id: String,
    pub head_test_id: String,
    pub line: usize,
    pub stripped_claim: String,
    pub body_similarity: f64,
    pub acknowledged: bool,
    pub acknowledgement: Option<String>,
}

const STRICT_TOKENS: &[&str] = &[
    "atomic",
    "atomicity",
    "rollback",
    "rolls_back",
    "revert",
    "transactional",
    "partial_write",
    "no_mutate_on_err",
    "crash_safe",
    "timeout",
    "timed_out",
    "retry",
    "retries",
    "backoff",
    "disconnect",
    "reconnect",
    "circuit_breaker",
];

const VALIDATION_TOKENS: &[&str] = &[
    "reject",
    "rejects",
    "rejected",
    "unauthorized",
    "forbidden",
    "invalid",
    "malformed",
    "corrupt",
    "out_of_bounds",
    "disallow",
    "deny",
    "bound_scope",
];

fn split_words(ident: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = ident.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_alphanumeric() && c != '_' {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if c == '_' {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if c.is_uppercase() && !cur.is_empty() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).map(|n| n.is_lowercase()).unwrap_or(false);
            let boundary = prev.is_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_uppercase() && next_lower);
            if boundary {
                words.push(std::mem::take(&mut cur));
            }
        }
        cur.push(c.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn scan_identifiers(text: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(split_words(&cur));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(split_words(&cur));
    }
    out
}

fn claims_from_text(text: &str, out: &mut Vec<ContractClaim>) {
    for words in scan_identifiers(text) {
        let mut i = 0;
        while i < words.len() {
            let mut matched = false;
            // Strict/validation contiguous spans, shortest match first at this position.
            for len in 1..=4usize.min(words.len() - i) {
                let span = &words[i..i + len];
                let joined = span.join("_");
                if let Some(tok) = STRICT_TOKENS.iter().find(|t| **t == joined) {
                    out.push(ContractClaim {
                        class: ContractClass::StrictFault,
                        token: (*tok).to_string(),
                    });
                    matched = true;
                    break;
                }
                if let Some(tok) = VALIDATION_TOKENS.iter().find(|t| **t == joined) {
                    out.push(ContractClaim {
                        class: ContractClass::ValidationClaim,
                        token: (*tok).to_string(),
                    });
                    matched = true;
                    break;
                }
            }
            if matched {
                i += 1;
                continue;
            }
            if words[i] == "negative" && i + 1 < words.len() {
                out.push(ContractClaim {
                    class: ContractClass::ValidationClaim,
                    token: format!("negative_{}", words[i + 1]),
                });
            }
            i += 1;
        }
    }
}

fn leading_docstring(code: &str) -> String {
    let mut doc = String::new();
    let lines: Vec<&str> = code.lines().collect();
    for line in &lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("#[") || t.starts_with('@') {
            continue;
        }
        if t.starts_with("///") || t.starts_with("//!") {
            doc.push_str(t.trim_start_matches('/'));
            doc.push('\n');
            continue;
        }
        if t.starts_with("//") {
            doc.push_str(t.trim_start_matches('/'));
            doc.push('\n');
            continue;
        }
        if t.starts_with("/*") || t.starts_with('*') {
            doc.push_str(t);
            doc.push('\n');
            continue;
        }
        break;
    }
    // Python triple-quoted docstring anywhere in the leading signature block.
    let mut collected = String::new();
    let mut in_triple: Option<&str> = None;
    for (idx, line) in lines.iter().enumerate().take(20) {
        if let Some(delim) = in_triple {
            if let Some(end) = line.find(delim) {
                collected.push_str(&line[..end]);
                in_triple = None;
            } else {
                collected.push_str(line);
                collected.push('\n');
            }
            continue;
        }
        if line.trim_start().starts_with('#') {
            continue;
        }
        for delim in ["\"\"\"", "'''"] {
            if let Some(pos) = line.find(delim) {
                let (before, rest) = line.split_at(pos);
                if before.contains("def ") || before.contains("async def ") || idx <= 2 {
                    let tail = &rest[3..];
                    if let Some(end) = tail.find(delim) {
                        collected.push_str(&tail[..end]);
                    } else {
                        collected.push_str(tail);
                        in_triple = Some(delim);
                    }
                    break;
                }
            }
        }
    }
    if !collected.trim().is_empty() {
        doc.push_str(&collected);
    }
    doc
}

pub fn extract_contract_claims(test_id: &str, test_code: &str) -> Vec<ContractClaim> {
    let mut raw: Vec<ContractClaim> = Vec::new();
    claims_from_text(test_id, &mut raw);
    let doc = leading_docstring(test_code);
    if !doc.trim().is_empty() {
        claims_from_text(&doc, &mut raw);
    }
    let mut seen: HashSet<(ContractClass, String)> = HashSet::new();
    let mut out: Vec<ContractClaim> = Vec::new();
    for c in raw {
        if seen.insert((c.class, c.token.clone())) {
            out.push(c);
        }
    }
    out.sort_by_key(|c| match c.class {
        ContractClass::StrictFault => 0,
        ContractClass::ValidationClaim => 1,
    });
    out
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

fn call_args<'a>(code: &'a str, needle: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = code[from..].find(needle) {
        let at = from + rel;
        let after = at + needle.len();
        let rest = &code[after..];
        let open = rest.find('(');
        if let Some(open_rel) = open {
            let start = after + open_rel + 1;
            let mut depth = 1i32;
            let bytes = code.as_bytes();
            let mut j = start;
            while j < code.len() {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if j <= code.len() && depth == 0 {
                out.push(&code[start..j]);
            }
            from = j.min(code.len());
        } else {
            break;
        }
        if from >= code.len() {
            break;
        }
    }
    out
}

fn count_in_chunk(lang: &str, code: &str) -> u32 {
    let mut n = 0u32;
    match lang {
        "python" | "py" => {
            let side = re("(?is)side_effect\\s*=\\s*([^\\n,)]+)");
            for cap in side.captures_iter(code) {
                let val = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                let low = val.to_ascii_lowercase();
                if low.contains("error")
                    || low.contains("exception")
                    || low.contains("lambda")
                    || low.contains("rais")
                    || low.contains("throw")
                    || low.contains("fault")
                    || low.contains("fail")
                    || low.contains("boom")
                    || low.contains("explode")
                    || low.contains("broken")
                {
                    n += 1;
                }
            }
            for args in call_args(code, "monkeypatch.setattr") {
                let low = args.to_ascii_lowercase();
                if low.contains("rais")
                    || low.contains("error")
                    || low.contains("exception")
                    || low.contains("fault")
                    || low.contains("fail")
                    || low.contains("boom")
                    || low.contains("throw")
                    || low.contains("explode")
                    || low.contains("broken")
                {
                    n += 1;
                }
            }
            let cls = re("(?i)\\bclass\\s+\\w*(?:fault|rais|fail|throw|broken|explod)\\w*");
            n += cls.find_iter(code).count() as u32;
        }
        "csharp" | "c#" | "cs" => {
            let throws = re("(?i)\\.\\s*throws(?:async)?\\s*\\(");
            n += throws.find_iter(code).count() as u32;
            let double = re("(?i)\\b(?:class|struct|new)\\s+\\w*(?:faulting|throwing|failing)\\w*");
            n += double.find_iter(code).count() as u32;
            let throw_new = re("(?i)\\bthrow\\s+new\\b");
            n += throw_new.find_iter(code).count() as u32;
        }
        "rust" | "rs" => {
            let err_ret = re("(?i)\\bErr\\s*\\(");
            n += err_ret.find_iter(code).count() as u32;
            let io_err = re("(?i)io::Error::new");
            n += io_err.find_iter(code).count() as u32;
            let double = re("(?i)\\b(?:struct|enum|impl|type)\\s+\\w*(?:fault|failing|throwing|broken)\\w*");
            n += double.find_iter(code).count() as u32;
            let writer = re("(?i)\\b\\w*(?:fault|failing|throwing|broken)\\w*(?:writer|reader)\\b");
            n += writer.find_iter(code).count() as u32;
        }
        "typescript" | "ts" | "tsx" | "javascript" | "js" | "jsx" => {
            let rejected = re(r"\.\s*mockRejectedValue(?:Once)?\s*\(");
            n += rejected.find_iter(code).count() as u32;
            let impl_re = re(r"\.\s*mockImplementation(?:Once)?\s*\(");
            for m in impl_re.find_iter(code) {
                let rest = &code[m.end()..];
                let mut depth = 1i32;
                let mut end = 0usize;
                for (j, ch) in rest.char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            end = j;
                            break;
                        }
                    }
                }
                if rest[..end].contains("throw") {
                    n += 1;
                }
            }
            let promise_reject = re(r"Promise\.reject\s*\(");
            n += promise_reject.find_iter(code).count() as u32;
            let cls = re("(?i)\\bclass\\s+\\w*(?:fault|fail|throw|broken)\\w*");
            n += cls.find_iter(code).count() as u32;
        }
        _ => {
            n += count_in_chunk("python", code);
            n += count_in_chunk("csharp", code);
            n += count_in_chunk("rust", code);
            n += count_in_chunk("typescript", code);
        }
    }
    n
}

pub fn count_fault_doubles(language: &str, test_code: &str, helpers: &[String]) -> u32 {
    let lang = language.to_ascii_lowercase();
    let mut total = count_in_chunk(&lang, test_code);
    for h in helpers {
        total += count_in_chunk(&lang, h);
    }
    total
}

fn has_negative_assertion(code: &str) -> bool {
    const PATTERNS: &[&str] = &[
        r"(?i)\bis\s+(?:false|none|null)\b",
        r"(?i)==\s*(?:false|none|null|err\s*\()",
        r"(?i)\bassert(?:_eq!|_ne!|!)?\s*\([^\n]*\bErr\s*\(",
        r"(?i)\bassert\s+not\b",
        r"(?i)\bassert!\s*\(\s*!",
        r"(?i)\bassert_ne!",
        r"(?i)\.is_err\s*\(",
        r"(?i)\.is_none\s*\(",
        r"(?i)should_panic",
        r"(?i)\bassert\.(?:false|throws|throwsasync|null|isnull)\b",
        r"(?i)pytest\.raises",
        r"(?i)\.toThrow\s*\(",
        r"(?i)rejects\.toThrow",
        r"(?i)\.toBe(?:Falsy|null|Undefined)\b",
        r"(?i)!\s*\w+\.(?:ok|valid|allowed|authorized)\b",
        r"(?i)\bnot\s+\w+\.(?:valid|ok|allowed|authorized)\b",
        r"(?i)==\s*4\d\d\b",
        r"(?i)status\w*\s*(?:==|,)\s*4\d\d\b",
        r"(?i)\bassert\b[^\n]*\bnot\s+in\b",
        r"(?i)\bassert\b[^\n]*(?:returncode|exit_code|exitcode|\brun\s*\()[^\n]*(?:!=\s*0|==\s*[1-9]\d*)",
        r"(?i)\bassert[^\n]*\b(?:errors|violations|findings|diagnostics|rejections|offenders|counts)\b",
    ];
    PATTERNS.iter().any(|p| re(p).is_match(code))
}

fn has_assertion(code: &str) -> bool {
    code.contains("assert")
        || code.contains("Assert")
        || code.contains("expect(")
        || code.contains("pytest.raises")
        || code.contains("should_panic")
}

fn short_test_name(id: &str) -> &str {
    let tail = id
        .rsplit("::")
        .next()
        .unwrap_or(id)
        .rsplit('.')
        .next()
        .unwrap_or(id);
    tail.split('[').next().unwrap_or(tail)
}

fn find_traces<'a>(rec: &DumpRecord, traces: &'a [TestTraceRecord]) -> Vec<&'a TestTraceRecord> {
    let exact: Vec<&TestTraceRecord> = traces
        .iter()
        .filter(|t| {
            t.test_id == rec.test_selector
                || (t.file_path == rec.file_path && t.test_id == rec.test_id)
        })
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    let rec_short = short_test_name(&rec.test_id);
    let same_file: Vec<&TestTraceRecord> = traces
        .iter()
        .filter(|t| t.file_path == rec.file_path && short_test_name(&t.test_id) == rec_short)
        .collect();
    if !same_file.is_empty() {
        return same_file;
    }
    traces
        .iter()
        .filter(|t| t.test_id == rec.test_id || short_test_name(&t.test_id) == rec_short)
        .collect()
}

fn validation_static_ok(rec: &DumpRecord) -> bool {
    let mut chunks: Vec<&str> = vec![rec.test_code_normalized.as_str()];
    chunks.extend(rec.inlined_helpers.iter().map(|s| s.as_str()));
    let neg = chunks.iter().any(|c| has_negative_assertion(c));
    let asserted = rec.taint_signals.sut_ret_value_assert_count > 0
        || chunks.iter().any(|c| has_assertion(c));
    neg && asserted
}

fn strict_fault_ok(traced_error_branches: u32, fault_mocks: u32) -> bool {
    traced_error_branches > 0 || fault_mocks > 0
}

pub fn verify_contracts(
    delta_tests: &[DumpRecord],
    traces: &[TestTraceRecord],
) -> Vec<ContractViolation> {
    let mut out = Vec::new();
    for rec in delta_tests {
        let claims = extract_contract_claims(&rec.test_id, &rec.test_code_normalized);
        if claims.is_empty() {
            continue;
        }
        let matched = find_traces(rec, traces);
        if matched.is_empty() {
            // Dynamic Claim-vs-Trace cannot assert 0 traced branches when the test
            // never ran (e.g. missing runtime or baseline setup failure).
            continue;
        }
        let traced_error_branches: u32 = matched
            .iter()
            .map(|t| t.traced_error_branches)
            .sum();
        let traced_negative_return_branches: u32 = matched
            .iter()
            .map(|t| t.traced_negative_return_branches)
            .sum();
        let fault_mocks = count_fault_doubles(
            &rec.language,
            &rec.test_code_normalized,
            &rec.inlined_helpers,
        );
        let class_a_ok = strict_fault_ok(traced_error_branches, fault_mocks);

        let strict_claims: Vec<&ContractClaim> = claims
            .iter()
            .filter(|c| c.class == ContractClass::StrictFault)
            .collect();
        let validation_claims: Vec<&ContractClaim> = claims
            .iter()
            .filter(|c| c.class == ContractClass::ValidationClaim)
            .collect();

        if let Some(c) = strict_claims.first() {
            if !class_a_ok {
                out.push(ContractViolation {
                    file_path: rec.file_path.clone(),
                    test_id: rec.test_id.clone(),
                    line: rec.span[0],
                    class: ContractClass::StrictFault,
                    matched_claim: c.token.clone(),
                    traced_error_branches,
                    fault_mocks,
                });
            }
        }
        if let Some(c) = validation_claims.first() {
            let neg_branches = traced_negative_return_branches > 0;
            if !(class_a_ok || neg_branches || validation_static_ok(rec)) {
                out.push(ContractViolation {
                    file_path: rec.file_path.clone(),
                    test_id: rec.test_id.clone(),
                    line: rec.span[0],
                    class: ContractClass::ValidationClaim,
                    matched_claim: c.token.clone(),
                    traced_error_branches,
                    fault_mocks,
                });
            }
        }
    }
    out.sort_by(|a, b| {
        (a.file_path.as_str(), a.test_id.as_str(), a.line).cmp(&(
            b.file_path.as_str(),
            b.test_id.as_str(),
            b.line,
        ))
    });
    out
}

pub fn extract_contract_renamed_trailer(root: &Path) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["log", "-1", "--format=%B", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let msg = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<String> = msg
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.starts_with("Contract-Renamed:") {
                Some(trimmed.to_string())
            } else {
                None
            }
        })
        .collect();
    if lines.is_empty() {
        None
    } else {
        Some(lines.join(" | "))
    }
}

fn is_header_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty()
        || t.starts_with("//")
        || t.starts_with('#')
        || t.starts_with("/*")
        || t.starts_with('*')
    {
        return false;
    }
    const KEYS: &[&str] = &[
        "fn ",
        "def ",
        "func ",
        "function ",
        "void ",
        "public ",
        "private ",
        "protected ",
        "internal ",
        "async ",
    ];
    KEYS.iter()
        .any(|k| t.starts_with(k) || t.contains(&format!(" {}", k)))
}

fn strip_comments(code: &str) -> String {
    let chars: Vec<char> = code.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '#' && !(i + 1 < chars.len() && chars[i + 1] == '[') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn tokenize_code(code: &str) -> Vec<String> {
    let chars: Vec<char> = code.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' || c == '`' {
            let quote = c;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            toks.push("str".to_string());
            continue;
        }
        if c.is_alphanumeric() || c == '_' {
            let mut cur = String::new();
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                cur.push(chars[i].to_ascii_lowercase());
                i += 1;
            }
            if cur.chars().all(|x| x.is_ascii_digit()) {
                toks.push("num".to_string());
            } else {
                toks.push(cur);
            }
            continue;
        }
        toks.push(c.to_string());
        i += 1;
    }
    toks
}

fn body_tokens(code: &str) -> Vec<String> {
    let stripped = strip_comments(code);
    let lines: Vec<&str> = stripped.lines().collect();
    let mut out_lines: Vec<&str> = Vec::new();
    let mut skipped_header = false;
    for line in lines {
        if !skipped_header && is_header_line(line) {
            skipped_header = true;
            continue;
        }
        out_lines.push(line);
    }
    tokenize_code(&out_lines.join("\n"))
}

pub fn ast_token_jaccard(base_code: &str, head_code: &str) -> f64 {
    let a = body_tokens(base_code);
    let b = body_tokens(head_code);
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut ca: HashMap<&str, usize> = HashMap::new();
    let mut cb: HashMap<&str, usize> = HashMap::new();
    for t in &a {
        *ca.entry(t.as_str()).or_insert(0) += 1;
    }
    for t in &b {
        *cb.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut inter = 0usize;
    let mut union = 0usize;
    for (k, va) in &ca {
        let vb = cb.get(k).copied().unwrap_or(0);
        inter += (*va).min(vb);
        union += (*va).max(vb);
    }
    for (k, vb) in &cb {
        if !ca.contains_key(k) {
            union += *vb;
        }
    }
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

fn spans_overlap_hunks(span: [usize; 2], hunks: &[[u32; 2]]) -> bool {
    let s = span[0] as u64;
    let e = span[1].max(span[0]) as u64;
    hunks
        .iter()
        .any(|h| (h[0] as u64) <= e && (h[1] as u64) >= s)
}

fn head_satisfies_stripped(
    class: ContractClass,
    head: &DumpRecord,
    traces: &[&TestTraceRecord],
) -> bool {
    let fault_mocks = count_fault_doubles(
        &head.language,
        &head.test_code_normalized,
        &head.inlined_helpers,
    );
    let traced_err: u32 = traces.iter().map(|t| t.traced_error_branches).sum();
    let traced_neg: u32 = traces
        .iter()
        .map(|t| t.traced_negative_return_branches)
        .sum();
    let class_a = strict_fault_ok(traced_err, fault_mocks);
    match class {
        ContractClass::StrictFault => class_a,
        ContractClass::ValidationClaim => class_a || traced_neg > 0 || validation_static_ok(head),
    }
}

pub fn detect_contract_claim_stripped(
    base_records: &[DumpRecord],
    head_records: &[DumpRecord],
    hunks: &[[u32; 2]],
    traces: &[TestTraceRecord],
    contract_renamed_trailer: Option<&str>,
) -> Vec<ContractClaimStripped> {
    let base_ids: HashSet<&str> = base_records.iter().map(|r| r.test_id.as_str()).collect();
    let head_ids: HashSet<&str> = head_records.iter().map(|r| r.test_id.as_str()).collect();
    let deleted: Vec<&DumpRecord> = base_records
        .iter()
        .filter(|r| !head_ids.contains(r.test_id.as_str()))
        .collect();
    let added: Vec<&DumpRecord> = head_records
        .iter()
        .filter(|r| !base_ids.contains(r.test_id.as_str()))
        .collect();
    let ack = contract_renamed_trailer
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let acknowledged = ack.is_some();

    let mut used_head: HashSet<usize> = HashSet::new();
    let mut out: Vec<ContractClaimStripped> = Vec::new();
    for b in &deleted {
        let mut best: Option<(usize, f64)> = None;
        for (hi, h) in added.iter().enumerate() {
            if used_head.contains(&hi) {
                continue;
            }
            let sim = ast_token_jaccard(&b.test_code_normalized, &h.test_code_normalized);
            let in_place = b.file_path == h.file_path
                && spans_overlap_hunks(b.span, hunks)
                && spans_overlap_hunks(h.span, hunks);
            if (sim >= 0.70 || in_place) && best.map(|(_, s)| sim > s).unwrap_or(true) {
                best = Some((hi, sim));
            }
        }
        let Some((hi, sim)) = best else {
            continue;
        };
        used_head.insert(hi);
        let h = added[hi];
        let base_claims = extract_contract_claims(&b.test_id, &b.test_code_normalized);
        let head_claims = extract_contract_claims(&h.test_id, &h.test_code_normalized);
        let head_tokens: HashSet<&str> = head_claims.iter().map(|c| c.token.as_str()).collect();
        let matched_traces = find_traces(h, traces);
        for c in &base_claims {
            if head_tokens.contains(c.token.as_str()) {
                continue;
            }
            if head_satisfies_stripped(c.class, h, &matched_traces) {
                continue;
            }
            out.push(ContractClaimStripped {
                file_path: h.file_path.clone(),
                base_test_id: b.test_id.clone(),
                head_test_id: h.test_id.clone(),
                line: h.span[0],
                stripped_claim: c.token.clone(),
                body_similarity: sim,
                acknowledged,
                acknowledgement: ack.clone(),
            });
        }
    }
    out.sort_by(|a, b| {
        (
            a.file_path.as_str(),
            a.base_test_id.as_str(),
            a.head_test_id.as_str(),
            a.stripped_claim.as_str(),
        )
            .cmp(&(
                b.file_path.as_str(),
                b.base_test_id.as_str(),
                b.head_test_id.as_str(),
                b.stripped_claim.as_str(),
            ))
    });
    out.dedup_by(|a, b| {
        a.file_path == b.file_path
            && a.base_test_id == b.base_test_id
            && a.head_test_id == b.head_test_id
            && a.stripped_claim == b.stripped_claim
    });
    out
}
