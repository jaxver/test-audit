#![warn(clippy::all)]
//! Milestone 4.1: Cross-language arid-node filter and `SiteRole::DefensiveGuard` classifier.

use crate::verdict::SiteRole;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AridReason {
    DiagnosticsOrTelemetry,
    CapacityOrAllocationHint,
    AsyncOrFormattingPlumbing,
    DefensiveTautology,
    ClockOrIdFallback,
    ReadThroughCache,
    PathCompositionOperator,
    StringConcatOperator,
    FloatEpsilonBoundary,
    DeclarativeWiringOrUiLayout,
}

fn is_epsilon_token(lower: &str) -> bool {
    lower.contains("epsilon")
        || lower.contains("1e-5")
        || lower.contains("1e-6")
        || lower.contains("1e-7")
        || lower.contains("1e-8")
        || lower.contains("1e-9")
        || lower.contains("1e-10")
        || lower.contains("1e-12")
}

fn is_strictness_only_relational_flip(before: &str, after: &str) -> bool {
    for (a, b) in [("<=", "<"), (">=", ">"), ("<", "<="), (">", ">=")] {
        if before.contains(a) && before.replacen(a, b, 1) == after {
            return true;
        }
    }
    false
}

/// Returns `Some(reason)` when a changed line is semantically arid (not worth mutating).
pub fn classify_arid(
    language: &str,
    line_text: &str,
    before: &str,
    after: &str,
    enclosing_fn: &str,
    delta_t_text: &str,
) -> Option<AridReason> {
    let line = line_text.trim();
    if line.is_empty() {
        return None;
    }
    let lower = line.to_lowercase();
    let before_lower = before.trim().to_lowercase();
    let after_lower = after.trim().to_lowercase();
    let changed_lower = format!("{} {}", before, after).to_lowercase();

    // Diagnostics / telemetry.
    if lower.contains("tracing::")
        || lower.contains("log::")
        || lower.contains("_logger.log")
        || lower.contains("ilogger")
        || lower.contains("logging.")
        || lower.contains("logger.")
        || lower.contains("console.")
        || lower.contains("debug.write")
        || lower.contains("metrics::")
        || lower.contains("metrics.")
        || lower.contains("_metrics")
        || lower.contains(".counter(")
        || lower.contains(".timer(")
        || lower.contains("stopwatch")
    {
        return Some(AridReason::DiagnosticsOrTelemetry);
    }

    // Python pathlib.Path `/` path composition is not arithmetic division (`/` -> `*` always TypeErrors).
    if language == "python" && before_lower.contains('/') && after_lower.contains('*') {
        let is_path_join = before_lower.contains("path(")
            || before_lower.contains("parents[")
            || before_lower.contains("/ \"")
            || before_lower.contains("/ '")
            || before_lower.contains("/\"")
            || before_lower.contains("/'")
            || before_lower.contains("/ f\"")
            || before_lower.contains("/ f'")
            || before_lower.contains("/f\"")
            || before_lower.contains("/f'")
            || lower.contains("path(")
            || lower.contains("parents[")
            || lower.contains("directory() /")
            || lower.contains("_dir /")
            || lower.contains("_path /")
            || lower.contains("root /")
            || lower.contains("dir /");
        if is_path_join {
            return Some(AridReason::PathCompositionOperator);
        }
    }

    // String concatenation `+` -> `-` is a non-arithmetic operator flip (always TypeError/invalid).
    if before_lower.contains('+') && after_lower.contains('-') {
        let is_string_concat = before_lower.contains("+ \"")
            || before_lower.contains("+ '")
            || before_lower.contains("+\"")
            || before_lower.contains("+'")
            || before_lower.contains("+ f\"")
            || before_lower.contains("+ f'")
            || before_lower.contains("\" +")
            || before_lower.contains("' +")
            || before_lower.contains("json.dumps(")
            || before_lower.contains("string.concat")
            || before_lower.contains("format!(")
            || lower.contains("json.dumps(") && (lower.contains("+ \"") || lower.contains("+ '"))
            || lower.contains("string.concat");
        if is_string_concat {
            return Some(AridReason::StringConcatOperator);
        }
    }

    // Measure-zero floating-point epsilon strictness toggles (`<`/`<=` or `>`/`>=` against epsilon).
    if is_strictness_only_relational_flip(before.trim(), after.trim())
        && (is_epsilon_token(&before_lower) || is_epsilon_token(&lower))
    {
        return Some(AridReason::FloatEpsilonBoundary);
    }

    // Declarative DI container registrations, UI styling/layout constants, property-setter dedup, and schema docs metadata.
    let fn_lower_early = enclosing_fn.to_lowercase();
    let is_cs_setter_dedup = language == "csharp"
        && fn_lower_early == "set"
        && (lower.contains("equalitycomparer")
            || (lower.contains("return")
                && (lower.contains("== value")
                    || lower.contains("value ==")
                    || lower.contains("equals("))))
        && !delta_t_text.to_lowercase().contains("propertychanged");
    if is_cs_setter_dedup
        || lower.contains(".addsingleton")
        || lower.contains(".addscoped")
        || lower.contains(".addtransient")
        || lower.contains(".tryaddsingleton")
        || lower.contains(".tryaddscoped")
        || lower.contains(".tryaddtransient")
        || lower.contains(".registersingleton")
        || lower.contains(".registerscoped")
        || lower.contains(".registertransient")
        || lower.contains("avaloniaproperty.register")
        || lower.contains("styledproperty")
        || lower.contains("directproperty")
        || lower.contains("pseudoclasses.set(")
        || lower.contains("new thickness(")
        || lower.contains("new cornerradius(")
        || lower.contains("new solidcolorbrush(")
        || lower.contains("color.parse(")
        || lower.contains("horizontalalignment.")
        || lower.contains("verticalalignment.")
        || lower.contains("grid.setrow(")
        || lower.contains("grid.setcolumn(")
        || (language == "python"
            && (lower.contains("json_schema_extra=")
                || (lower.contains("field(") && lower.contains("description="))))
    {
        return Some(AridReason::DeclarativeWiringOrUiLayout);
    }

    // Capacity / allocation hints.
    if lower.contains("vec::with_capacity")
        || lower.contains("hashmap::with_capacity")
        || lower.contains("hashset::with_capacity")
        || lower.contains("string::with_capacity")
        || lower.contains("with_capacity(")
        || lower.contains("arraypool")
        || ((lower.contains("new list<")
            || lower.contains("new dictionary<")
            || lower.contains("new hashset<"))
            && lower.contains('('))
        || (lower.contains("new stringbuilder(") && !lower.contains("new stringbuilder()"))
    {
        return Some(AridReason::CapacityOrAllocationHint);
    }

    // Async / mechanical plumbing & deterministic serialization ordering flags.
    if lower.contains(".configureawait(")
        || (lower.contains("cancellationtoken")
            && (lower.contains("none") || lower.contains("default")))
        || (lower.contains("sort_keys") && lower.contains("json.dumps"))
    {
        return Some(AridReason::AsyncOrFormattingPlumbing);
    }

    // Formatting bodies unless the formatting symbol is asserted/called in delta-T.
    let fn_lower = enclosing_fn.to_lowercase();
    let formatting_fn = fn_lower == "fmt"
        || fn_lower == "__repr__"
        || fn_lower == "__str__"
        || fn_lower == "tostring"
        || fn_lower == "display"
        || lower.contains("fn fmt")
        || lower.contains("__repr__")
        || lower.contains("tostring(");
    if formatting_fn {
        let referenced = delta_t_text.contains(enclosing_fn)
            || delta_t_text.contains(&fn_lower)
            || delta_t_text.to_lowercase().contains(&fn_lower);
        if !referenced {
            return Some(AridReason::AsyncOrFormattingPlumbing);
        }
    }

    // Defensive tautologies (len == 0 -> len <= 0).
    let before_n = before.trim();
    let after_n = after.trim();
    if (before_n.contains("== 0") || before_n.contains("=== 0"))
        && (after_n.contains("<= 0") || after_n.contains("<=0"))
        && (lower.contains("len(")
            || lower.contains(".count")
            || lower.contains(".len()")
            || lower.contains(".length"))
    {
        return Some(AridReason::DefensiveTautology);
    }
    if (lower.contains("len(")
        || lower.contains(".count")
        || lower.contains(".len()")
        || lower.contains(".length"))
        && (changed_lower.contains("== 0") || changed_lower.contains("=== 0"))
        && changed_lower.contains("<= 0")
    {
        return Some(AridReason::DefensiveTautology);
    }

    // Non-semantic clock / ID fallback defaults.
    if lower.contains("now_utc or _utc_now")
        || lower.contains("?? datetimeoffset.utcnow")
        || lower.contains("?? datetime.utcnow")
        || lower.contains("unwrap_or_else(uuid::new_v4")
        || lower.contains("unwrap_or_else(|| uuid::new_v4")
        || lower.contains("guid.newguid()")
        || lower.contains("uuid4()")
    {
        return Some(AridReason::ClockOrIdFallback);
    }

    // Pure read-through memoization fast-paths.
    if (lower.contains("_cache") || lower.contains(".cache") || lower.contains("cache.trygetvalue"))
        && (lower.contains("return") || lower.contains("trygetvalue"))
    {
        return Some(AridReason::ReadThroughCache);
    }
    if lower.contains("if k in self._cache") || lower.contains("cache.get(") && lower.contains("return")
    {
        return Some(AridReason::ReadThroughCache);
    }

    None
}

/// Classifies a diff line as a precondition/null/bounds guard check.
pub fn classify_site_role(
    _language: &str,
    line_text: &str,
    next_line: &str,
    _before: &str,
) -> SiteRole {
    let line = line_text.trim();
    let line_lower = line.to_lowercase();
    let next_lower = next_line.trim().to_lowercase();
    let combined = format!("{} {}", line_lower, next_lower);
    let is_guard = line_lower.contains("argumentnullexception.throwifnull")
        || line_lower.contains("isinstance(")
        || line_lower.contains("??")
        || ((line_lower.contains("is none") || line_lower.contains("is null") || line_lower.contains(".is_none()")
            || line_lower.contains(".is_null()") || line_lower.contains("== null")
            || line_lower.contains("=== null") || line_lower.contains("=== undefined")
            || line_lower.contains("== undefined"))
            && (combined.contains("return") || combined.contains("throw") || combined.contains("raise")))
        || ((line_lower.contains("let some(") || line_lower.contains("if let some"))
            && combined.contains("else")
            && (combined.contains("return") || combined.contains("throw")))
        || ((line_lower.contains("idx >= len") || line_lower.contains("index >= len")
            || line_lower.contains(".length") || line_lower.contains(".len()"))
            && line_lower.contains(">=")
            && (combined.contains("throw")
                || combined.contains("return")
                || combined.contains("raise")
                || combined.contains("panic")))
        || (line_lower.contains("if (!") && (combined.contains("return") || combined.contains("throw")))
        || (line_lower.starts_with("if ") && line_lower.ends_with('{')
            && (next_lower.contains("throw") || next_lower.contains("return"))
            && (line_lower.contains("== null")
                || line_lower.contains("is null")
                || line_lower.contains("is none")
                || line_lower.contains("!")))
        || (line_lower.starts_with("if ") && line_lower.ends_with(':'))
            && (next_lower.starts_with("raise") || next_lower.starts_with("return"))
            && (line_lower.contains("is none") || line_lower.contains("is null") || line_lower.contains("not "));
    if is_guard {
        SiteRole::DefensiveGuard
    } else {
        SiteRole::Standard
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_arid_categories() {
        assert_eq!(
            classify_arid("rust", "tracing::info!(\"x\");", "", "", "run", ""),
            Some(AridReason::DiagnosticsOrTelemetry)
        );
        assert_eq!(
            classify_arid("rust", "let v = Vec::with_capacity(10);", "", "", "run", ""),
            Some(AridReason::CapacityOrAllocationHint)
        );
        assert_eq!(
            classify_arid("csharp", "await task.ConfigureAwait(false);", "", "", "run", ""),
            Some(AridReason::AsyncOrFormattingPlumbing)
        );
        assert_eq!(
            classify_arid("python", "if len(items) <= 0:", "== 0", "<= 0", "f", ""),
            Some(AridReason::DefensiveTautology)
        );
        assert_eq!(
            classify_arid("csharp", "var t = stamp ?? DateTime.UtcNow;", "", "", "f", ""),
            Some(AridReason::ClockOrIdFallback)
        );
        assert_eq!(
            classify_arid("python", "if k in self._cache: return self._cache[k]", "", "", "f", ""),
            Some(AridReason::ReadThroughCache)
        );
        assert_eq!(classify_arid("rust", "let total = a + b;", "", "", "sum", ""), None);
    }

    #[test]
    fn classifies_defensive_guards() {
        assert_eq!(
            classify_site_role("python", "if x is None:", "    return None", ""),
            SiteRole::DefensiveGuard
        );
        assert_eq!(
            classify_site_role("csharp", "ArgumentNullException.ThrowIfNull(value);", "", ""),
            SiteRole::DefensiveGuard
        );
        assert_eq!(
            classify_site_role("rust", "if let Some(v) = opt else { return None; }", "", ""),
            SiteRole::DefensiveGuard
        );
        assert_eq!(
            classify_site_role("rust", "let total = a + b;", "", ""),
            SiteRole::Standard
        );
    }
}
