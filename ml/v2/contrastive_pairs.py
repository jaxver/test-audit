#!/usr/bin/env python3
"""Deterministic 4-language assertion-weakening twin generator (v2.2).

Turns verified OK tests (sac A >= 2) into minimal-edit weakened twins that are
labelled DEFECT. Twins preserve repo/SUT/identifier context so training focuses on
the assertion-oracle difference instead of repo-identifier memorization.
"""
import argparse
import ast
import copy
import json
import subprocess
from pathlib import Path


def _reject_forbidden_path(path):
    p = str(path).lower()
    if "holdout" in p or "canary" in p:
        raise SystemExit(f"refusing forbidden path: {path}")


def _line_starts(code):
    starts = [0]
    for line in code.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _offset(starts, lineno, col):
    return starts[lineno - 1] + col


def _weaken_python(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    starts = _line_starts(code)
    edits = []
    for node in ast.walk(tree):
        stmt = node
        replacement = None
        if isinstance(node, ast.Assert):
            test = node.test
            if isinstance(test, ast.Compare) and not isinstance(test, (ast.BoolOp,)):
                if len(test.ops) == 1 and len(test.comparators) == 1:
                    op = test.ops[0]
                    is_weak = (
                        isinstance(op, (ast.Is, ast.IsNot))
                        or isinstance(test.left, ast.Call)
                        and isinstance(test.left.func, ast.Name)
                        and test.left.func.id == "isinstance"
                        or isinstance(test.left, ast.Call)
                        and isinstance(test.left.func, ast.Attribute)
                        and test.left.func.attr == "isinstance"
                    )
                    if not is_weak:
                        lhs = ast.get_source_segment(code, test.left)
                        if lhs is None:
                            lhs = code[_offset(starts, test.left.lineno, test.left.col_offset):
                                       _offset(starts, test.left.end_lineno, test.left.end_col_offset)]
                        replacement = f"assert ({lhs.strip()}) is not None"
                        op_name = "weaken_assert"
            else:
                continue
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            f = call.func
            if isinstance(f, ast.Attribute) and f.attr in ("assertEqual", "assertNotEqual") and len(call.args) >= 2:
                recv = ast.get_source_segment(code, f.value) or "self"
                a = ast.get_source_segment(code, call.args[0])
                if a is None:
                    continue
                replacement = f"{recv}.assertIsNotNone({a.strip()})"
                op_name = f"weaken_{f.attr}"
        if replacement is None:
            continue
        start = _offset(starts, stmt.lineno, stmt.col_offset)
        end = _offset(starts, stmt.end_lineno, stmt.end_col_offset)
        before = code[start:end]
        if before == replacement:
            continue
        edits.append((start, end, replacement, {
            "line": stmt.lineno, "op": op_name, "before": before, "after": replacement,
        }))
    edits.sort(key=lambda e: e[0], reverse=True)
    out = code
    for start, end, replacement, _ in edits:
        out = out[:start] + replacement + out[end:]
    try:
        ast.parse(out)
    except SyntaxError:
        return code, []
    return out, [e[3] for e in edits]


_TS_METHODS = {
    "toEqual", "toStrictEqual", "toBe", "toContain", "toMatch",
    "toBeGreaterThan", "toBeLessThan", "toBeCloseTo", "toHaveLength",
}


def _scan_balanced(text, open_idx, open_ch="(", close_ch=")"):
    """Return index just past matching close delimiter, or None. Skips strings/comments."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("'", '"', "`"):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _split_top_args(inner):
    args = []
    depth = 0
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch in ("'", '"', "`"):
            q = ch
            i += 1
            while i < n:
                if inner[i] == "\\":
                    i += 2
                    continue
                if inner[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i])
            start = i + 1
        i += 1
    tail = inner[start:]
    if tail.strip() or args:
        args.append(tail)
    return [a.strip() for a in args]


def _weaken_ts(code):
    out = code
    edits = []
    i = 0
    while i < len(out):
        if out[i] != ".":
            i += 1
            continue
        j = i + 1
        while j < len(out) and (out[j].isalnum() or out[j] == "_"):
            j += 1
        name = out[i + 1:j]
        if name not in _TS_METHODS or j >= len(out) or out[j] != "(":
            i += 1
            continue
        prev = out[:i].rstrip()
        if prev.endswith(".not"):
            i = j
            continue
        end = _scan_balanced(out, j)
        if end is None:
            i = j
            continue
        before = out[i:end]
        after = ".toBeDefined()"
        line = out[:i].count("\n") + 1
        edits.append({"line": line, "op": f"ts_{name}_to_defined", "before": before, "after": after,
                      "_start": i, "_end": end})
        out = out[:i] + after + out[end:]
        i += len(after)
    for e in edits:
        e.pop("_start", None)
        e.pop("_end", None)
    return out, edits


def _find_calls(code, patterns):
    """Find calls starting with one of patterns, yielding (start, open_paren_idx, end)."""
    found = []
    i = 0
    while i < len(code):
        for pat in patterns:
            if code.startswith(pat, i):
                if i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_"):
                    break
                open_idx = i + len(pat) - 1
                end = _scan_balanced(code, open_idx)
                if end is not None:
                    found.append((i, open_idx, end, pat))
                    i = end
                    break
        i += 1
    return found


def _weaken_csharp(code):
    edits = []
    replacements = []
    for start, open_idx, end, pat in _find_calls(code, ["Assert.Equal(", "Assert.AreEqual(", "Assert.StrictEqual("]):
        inner = code[open_idx + 1:end - 1]
        args = _split_top_args(inner)
        if len(args) < 2:
            continue
        after = f"Assert.NotNull({args[1]})"
        replacements.append((start, end, after, {"line": code[:start].count("\n") + 1,
                                                 "op": "cs_assert_equal_to_notnull",
                                                 "before": code[start:end], "after": after}))
    for start, open_idx, end, pat in _find_calls(code, ["Assert.That("]):
        inner = code[open_idx + 1:end - 1]
        args = _split_top_args(inner)
        if len(args) < 2 or "Is.EqualTo" not in args[1]:
            continue
        after = f"Assert.NotNull({args[0]})"
        replacements.append((start, end, after, {"line": code[:start].count("\n") + 1,
                                                 "op": "cs_assert_that_to_notnull",
                                                 "before": code[start:end], "after": after}))
    should_methods = ("Be", "Equal", "BeEquivalentTo", "Contain")
    i = 0
    while i < len(code):
        idx = code.find(".Should()", i)
        if idx < 0:
            break
        j = idx + len(".Should()")
        while j < len(code) and code[j].isspace():
            j += 1
        matched = None
        for m in should_methods:
            if code.startswith("." + m + "(", j):
                matched = m
                break
        if matched is None:
            i = idx + len(".Should()")
            continue
        open_idx = j + len("." + matched)
        end = _scan_balanced(code, open_idx)
        if end is None:
            i = j
            continue
        after = ".Should().NotBeNull()"
        replacements.append((idx, end, after, {"line": code[:idx].count("\n") + 1,
                                               "op": f"cs_should_{matched}_to_notnull",
                                               "before": code[idx:end], "after": after}))
        i = end
    replacements.sort(key=lambda r: r[0], reverse=True)
    out = code
    for start, end, after, ed in replacements:
        out = out[:start] + after + out[end:]
        edits.append(ed)
    edits.reverse()
    return out, edits


def _find_rust_macros(code, names):
    found = []
    i = 0
    n = len(code)
    while i < n:
        for name in names:
            pat = name + "!("
            if code.startswith(pat, i):
                if i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_"):
                    break
                open_idx = i + len(pat) - 1
                end = _scan_balanced(code, open_idx)
                if end is not None:
                    found.append((i, open_idx, end, name))
                    i = end
                    break
        i += 1
    return found


def _weaken_rust(code):
    replacements = []
    for start, open_idx, end, name in _find_rust_macros(code, ["assert_eq", "assert_ne"]):
        inner = code[open_idx + 1:end - 1]
        args = _split_top_args(inner)
        if len(args) < 2:
            continue
        lhs, rhs = args[0], args[1]
        after = f"let _ = (&({lhs}), &({rhs})); assert!(true);"
        replacements.append((start, end, after, {"line": code[:start].count("\n") + 1,
                                                 "op": f"rs_{name}_to_true",
                                                 "before": code[start:end], "after": after}))
    replacements.sort(key=lambda r: r[0], reverse=True)
    out = code
    edits = []
    for start, end, after, ed in replacements:
        out = out[:start] + after + out[end:]
        edits.append(ed)
    edits.reverse()
    return out, edits


def weaken_test_code(code, language):
    """Return (weakened_code, edits). Edits: [{line, op, before, after}]."""
    if not code:
        return code, []
    lang = (language or "").lower()
    if lang == "python":
        return _weaken_python(code)
    if lang in ("typescript", "ts", "tsx", "javascript", "js", "jsx"):
        return _weaken_ts(code)
    if lang in ("csharp", "c#", "cs"):
        return _weaken_csharp(code)
    if lang == "rust":
        return _weaken_rust(code)
    return code, []


def _taint_means(rows):
    rv = rs = n = 0
    for row in rows:
        rec = row.get("record") or row
        taint = rec.get("taint_signals") or {}
        rv += int(taint.get("sut_ret_value_assert_count", 0) or 0)
        rs += int(taint.get("sut_ret_smoke_assert_count", 0) or 0)
        n += 1
    if n == 0:
        return 0.0, 0.0
    return rv / n, rs / n


def generate_contrastive_twins(pool_path, out_path, reextract_bin=None, limit=0):
    _reject_forbidden_path(pool_path)
    _reject_forbidden_path(out_path)
    pool_path = Path(pool_path)
    out_path = Path(out_path)
    total_scanned = 0
    eligible_ok = 0
    twins = []
    parents = []
    by_language = {}
    with pool_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if limit and total_scanned >= limit:
                break
            if not line.strip():
                continue
            total_scanned += 1
            row = json.loads(line)
            rec = row.get("record") or row
            y = int(row.get("y", 1 if row.get("label") == "DEFECT" else 0) or 0)
            sac = row.get("sac_counts") or row.get("stats") or {}
            a_count = int(sac.get("A", 0) or 0)
            if y != 0 or a_count < 2:
                continue
            eligible_ok += 1
            lang = row.get("language") or rec.get("language") or ""
            code = rec.get("test_code_normalized") or ""
            weakened, edits = weaken_test_code(code, lang)
            if not edits or weakened == code:
                continue
            parent_id = row.get("id") or rec.get("test_id") or row.get("test_selector") or f"row_{total_scanned}"
            twin = copy.deepcopy(row)
            twin_rec = copy.deepcopy(rec)
            twin_rec["test_code_normalized"] = weakened
            twin["record"] = twin_rec
            twin["id"] = f"{parent_id}::weak_twin"
            twin["parent_id"] = parent_id
            twin["y"] = 1
            twin["label"] = "DEFECT"
            twin["is_contrastive_twin"] = True
            twin["sampling_slice"] = "contrastive_twin"
            twin["weakening_edits"] = edits
            twin["repo_id"] = row.get("repo_id") or rec.get("repo_id")
            twin["language"] = lang
            for k in ("module_id", "resolved_sut", "resolved_sut_callees", "inlined_helpers"):
                if k in twin_rec:
                    twin[k] = copy.deepcopy(twin_rec[k])
            if "fold" in row:
                twin["fold"] = row["fold"]
            elif "fold" in rec:
                twin["fold"] = rec["fold"]
            key = (lang or "unknown").lower()
            by_language[key] = by_language.get(key, 0) + 1
            parents.append(row)
            twins.append(twin)

    after_rows = twins
    if reextract_bin and twins:
        payload = "".join(json.dumps(t) + "\n" for t in twins)
        proc = subprocess.run([str(reextract_bin), "--reextract-records"],
                              input=payload, text=True, capture_output=True)
        if proc.returncode != 0:
            raise SystemExit(f"reextract failed rc={proc.returncode}: {proc.stderr[:500]}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(out_lines) != len(twins):
            raise SystemExit(f"reextract row count mismatch before={len(twins)} after={len(out_lines)}")
        after_rows = []
        for orig, ln in zip(twins, out_lines):
            new_row = json.loads(ln)
            if "record" not in new_row:
                new_row = {"record": new_row}
            for k, v in orig.items():
                if k == "record":
                    continue
                if k not in new_row or new_row.get(k) is None:
                    new_row[k] = v
            new_row["id"] = orig["id"]
            new_row["parent_id"] = orig["parent_id"]
            new_row["y"] = 1
            new_row["label"] = "DEFECT"
            new_row["is_contrastive_twin"] = True
            new_row["sampling_slice"] = "contrastive_twin"
            new_row["weakening_edits"] = orig["weakening_edits"]
            after_rows.append(new_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in after_rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    before_rv, before_smoke = _taint_means(parents)
    after_rv, after_smoke = _taint_means(after_rows)
    return {
        "total_scanned": total_scanned,
        "eligible_ok": eligible_ok,
        "twins_emitted": len(twins),
        "by_language": sorted(by_language.items()),
        "before_mean_ret_value": before_rv,
        "after_mean_ret_value": after_rv,
        "before_mean_smoke": before_smoke,
        "after_mean_smoke": after_smoke,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reextract-bin", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    summary = generate_contrastive_twins(args.pool, args.out, args.reextract_bin, args.limit)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
