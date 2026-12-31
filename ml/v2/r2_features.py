"""Deterministic per-test oracle-strength and Test<->SUT alignment scalars for Python, C#, TypeScript, Rust.
Reads r2_rows.jsonl, writes r2_feats.npz (X, names, ids). No embeddings, no repo context."""
import ast, json, math, re, sys
from collections import Counter

import numpy as np

import common

KEYWORDS = set("""def class return if else elif for while in and or not is None True False import from as with try except
finally raise pass break continue lambda yield global nonlocal assert del async await self cls this var let const
function new public private protected static void async await string number boolean true false null undefined
expect it test describe function return from import export type interface enum struct impl fn pub mut use mod crate
Self Option Some Result Ok Err unwrap expect assert_eq assert_ne matches""".split())
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def idents(text):
    return {t.lower() for t in IDENT.findall(text)} - KEYWORDS


def sut_symbols(rec):
    out = []
    for s in rec["resolved_sut"]:
        sym = (s.get("symbol") or "").split(".")[-1]
        if sym and sym not in out:
            out.append(sym)
    return out


def sut_modules(rec):
    mods = set()
    for s in rec["resolved_sut"]:
        p = s.get("path") or ""
        stem = re.sub(r"\.(py|cs|ts|tsx|js|jsx|rs)$", "", p)
        mods.add(stem.replace("/", "."))
        mods.add(stem.replace("/", "/"))
        mods.add(stem.split("/")[-1])
    return {m for m in mods if m}


WEAK_TS = ("toBeTruthy", "toBeFalsy", "toBeDefined", "toBeUndefined", "toBeNull", "toBeInstanceOf", "toHaveBeenCalled")
STRONG_TS = ("toBe", "toEqual", "toStrictEqual", "toContain", "toMatch", "toThrow", "toHaveLength", "toHaveProperty",
             "toBeCloseTo", "toMatchSnapshot", "toMatchInlineSnapshot", "toHaveBeenCalledWith", "toBeGreaterThan",
             "toBeLessThan", "toHaveBeenLastCalledWith", "toHaveBeenNthCalledWith", "rejects", "resolves")
STRONG_CS = ("Assert.Equal", "Assert.NotEqual", "Assert.StrictEqual", "Assert.Equivalent", "Assert.Contains",
             "Assert.Matches", "Assert.Throws", "Assert.ThrowsAsync", "Assert.Empty", "Assert.NotEmpty", "Assert.Count",
             "Assert.InRange", "Assert.Single", ".Should().Be", ".Should().Equal", ".Should().Contain", ".Should().Match",
             ".Should().Throw", ".Should().HaveCount", ".Should().BeEquivalentTo", ".Should().BeTrue", ".Should().BeFalse")
WEAK_CS = ("Assert.True", "Assert.False", "Assert.NotNull", "Assert.Null", "Assert.IsType", "Assert.IsAssignableFrom",
           "Assert.ObjectHasProperty")


def python_ast(rec, test, sut_syms, sut_mods):
    f = Counter()
    try:
        tree = ast.parse(test)
    except SyntaxError:
        try:
            tree = ast.parse("\n".join(l[4:] if l.startswith("    ") else l for l in test.splitlines()))
        except SyntaxError:
            return None
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    f["n_stmts"] = sum(isinstance(n, ast.stmt) for n in ast.walk(tree))
    sym_re = re.compile(r"\b(" + "|".join(re.escape(s) for s in sut_syms) + r")\b") if sut_syms else None

    def has_call(node):
        return any(isinstance(n, ast.Call) for n in ast.walk(node))

    def mentions_sut(node):
        return bool(sym_re and sym_re.search(ast.unparse(node)))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            f["asserts"] += 1
            expr = node.test
            if isinstance(expr, ast.Constant) and expr.value or (
                    isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or)
                    and any(isinstance(v, ast.Constant) and v.value for v in expr.values)):
                f["always_true"] += 1
            compares = [n for n in ast.walk(expr) if isinstance(n, ast.Compare)]
            self_cmp = any(ast.dump(c.left) == ast.dump(c.comparators[0]) for c in compares if len(c.comparators) == 1)
            if self_cmp:
                f["always_true"] += 1
            if compares and has_call(expr) and not self_cmp:
                f["assert_value"] += 1
            is_weak = False
            if not compares or (isinstance(expr, (ast.Name, ast.Attribute, ast.Call, ast.Subscript))):
                is_weak = True
            for c in compares:
                ops = [type(o) for o in c.ops]
                if all(o in (ast.Is, ast.IsNot) for o in ops) and any(isinstance(x, ast.Constant) and x.value is None for x in c.comparators):
                    is_weak = True
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not) and isinstance(expr.operand, ast.Call):
                is_weak = True
            if is_weak and not self_cmp and not (isinstance(expr, ast.Constant)):
                f["assert_weak"] += 1
            elif not self_cmp:
                f["assert_strong"] += 1
            if mentions_sut(node):
                f["assert_mentions_sut"] += 1
        if isinstance(node, ast.With):
            ctx = ast.unparse(node)
            if "raises" in ctx or "assertRaises" in ctx:
                f["raises"] += 1
                if "match=" not in ctx and "assertRaisesRegex" not in ctx:
                    f["raises_unchecked"] += 1
        if isinstance(node, ast.Try):
            if all(not isinstance(s, (ast.Assert, ast.Raise)) for h in node.handlers for s in h.body
                   for s in (s if isinstance(s, ast.If) else [])) and all(
                    all(isinstance(x, (ast.Pass, ast.Return, ast.Continue, ast.Break)) for x in h.body) and not h.body
                    is None for h in node.handlers) and node.handlers:
                f["try_swallow"] += 1
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in sut_syms:
                f["sut_calls"] += 1
                p = parents.get(node)
                while p is not None and not isinstance(p, ast.Assert):
                    p = parents.get(p)
                if p is None:
                    f["sut_calls_unasserted"] += 1
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in ("patch", "setattr", "spy") or (name == "object"):
                s = ast.unparse(node)
                if any(m and m in s for m in sut_mods) or any(sym_re and sym_re.search(s) for _ in [0]):
                    f["mock_targets_sut"] += 1
    return f


def csharp(rec, test, sut_syms, sut_mods):
    f = Counter()
    f["asserts"] = len(re.findall(r"\bAssert\.\w+|\.Should\(\)", test))
    for m in STRONG_CS:
        f["assert_strong"] += test.count(m)
    for m in WEAK_CS:
        f["assert_weak"] += test.count(m)
    f["asserts"] = max(f["asserts"], f["assert_strong"] + f["assert_weak"])
    f["assert_value"] = f["assert_strong"]
    f["raises"] = len(re.findall(r"Assert\.Throws(Async)?\b|\.Should\(\)\.Throw", test))
    f["raises_unchecked"] = max(0, f["raises"] - len(re.findall(r"WithMessage|ParamName|Message", test)))
    f["try_swallow"] = len(re.findall(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test))
    sym_re = "|".join(re.escape(s) for s in sut_syms) or r"(?!x)x"
    asserts_lines = [l for l in test.splitlines() if "Assert." in l or ".Should()" in l]
    f["assert_mentions_sut"] = sum(1 for l in asserts_lines if re.search(r"\b(" + sym_re + r")\b", l))
    f["mock_targets_sut"] = len(re.findall(r"(?:Mock|Substitute\.For|new Mock)<\s*(" + sym_re + r")\s*>", test))
    f["sut_calls"] = len(re.findall(r"\b(" + sym_re + r")\s*[(\.]", test))
    f["n_stmts"] = test.count(";")
    f["always_true"] = len(re.findall(r"Assert\.True\(\s*true\s*\)", test))
    f["sut_calls_unasserted"] = max(0, f["sut_calls"] - f["assert_mentions_sut"])
    return f


def typescript(rec, test, sut_syms, sut_mods):
    f = Counter()
    for m in STRONG_TS:
        f["assert_strong"] += len(re.findall(r"\." + m + r"\b", test))
    for m in WEAK_TS:
        f["assert_weak"] += len(re.findall(r"\." + m + r"\b", test))
    f["assert_strong"] += len(re.findall(r"\bassert\.(?:equal|strictEqual|deepEqual|deepStrictEqual|ok|throws|match)\b", test))
    f["asserts"] = max(len(re.findall(r"\bexpect\s*\(|\bassert\b", test)), f["assert_strong"] + f["assert_weak"])
    f["assert_value"] = f["assert_strong"]
    f["raises"] = len(re.findall(r"\.toThrow(Error)?\b", test))
    f["raises_unchecked"] = len(re.findall(r"\.toThrow(Error)?\s*\(\s*\)", test))
    f["try_swallow"] = len(re.findall(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test))
    sym_re = "|".join(re.escape(s) for s in sut_syms) or r"(?!x)x"
    assert_lines = [l for l in test.splitlines() if "expect(" in l or "assert" in l]
    f["assert_mentions_sut"] = sum(1 for l in assert_lines if re.search(r"\b(" + sym_re + r")\b", l))
    targets = re.findall(r"(?:vi|jest)\.(?:mock|spyOn)\(\s*['\"]([^'\"]+)['\"]", test)
    targets += re.findall(r"(?:vi|jest)\.spyOn\(\s*\w+\s*,\s*['\"](\w+)['\"]", test)
    f["mock_targets_sut"] = sum(1 for t in targets if any(m and (m in t or t in m) for m in sut_mods) or t in sut_syms)
    f["sut_calls"] = len(re.findall(r"\b(" + sym_re + r")\s*\(", test))
    f["n_stmts"] = test.count(";") + len(re.findall(r"\bexpect\s*\(", test))
    f["always_true"] = len(re.findall(r"expect\(\s*true\s*\)\.toBe\(\s*true\s*\)", test))
    f["sut_calls_unasserted"] = max(0, f["sut_calls"] - f["assert_mentions_sut"])
    return f


def rust(rec, test, sut_syms, sut_mods):
    f = Counter()
    f["assert_strong"] = len(re.findall(r"\bassert_eq!|\bassert_ne!", test))
    f["assert_strong"] += len(re.findall(r"\bassert!\s*\([^)]*(?:==|!=|contains\(|matches!\()", test))
    f["assert_weak"] = len(re.findall(r"\bassert!\s*\([^)]*\.(?:is_ok|is_err|is_some|is_none|is_empty)\(", test))
    f["assert_weak"] += len(re.findall(r"\.(?:unwrap|expect)\(", test))
    f["assert_weak"] += len(re.findall(r"\bassert!\s*\(\s*\w+\s*\)", test))
    f["asserts"] = max(len(re.findall(r"\bassert(?:_eq|_ne)?!", test)), f["assert_strong"] + f["assert_weak"])
    f["assert_value"] = f["assert_strong"]
    f["raises"] = len(re.findall(r"#\[should_panic", test))
    f["raises_unchecked"] = f["raises"]
    f["try_swallow"] = len(re.findall(r"catch_unwind", test))
    sym_re = "|".join(re.escape(s) for s in sut_syms) or r"(?!x)x"
    assert_lines = [l for l in test.splitlines() if "assert" in l]
    f["assert_mentions_sut"] = sum(1 for l in assert_lines if re.search(r"\b(" + sym_re + r")\b", l))
    f["mock_targets_sut"] = 0
    f["sut_calls"] = len(re.findall(r"\b(" + sym_re + r")\s*\(", test))
    f["n_stmts"] = test.count(";") + len(re.findall(r";\s*$|^\s*assert", test, re.M))
    f["always_true"] = len(re.findall(r"assert!\s*\(\s*true\s*\)", test))
    f["sut_calls_unasserted"] = max(0, f["sut_calls"] - f["assert_mentions_sut"])
    return f


EXTRACT = {"python": python_ast, "csharp": csharp, "typescript": typescript, "rust": rust}


def features(rec):
    test = rec["test_code_normalized"]
    helpers = "\n".join(rec.get("inlined_helpers") or [])
    text = test + "\n" + helpers
    lang = rec["language"]
    sig = rec["static_signals"]
    syms, mods = sut_symbols(rec), sut_modules(rec)
    f = EXTRACT[lang](rec, test, syms, mods)
    if f is None:
        f = csharp(rec, test, syms, mods)
    sut_code = "\n".join((s.get("code") or "") for s in rec["resolved_sut"])
    asserts = max(1, f["asserts"])
    sym_re = re.compile(r"\b(" + "|".join(re.escape(s) for s in syms) + r")\b") if syms else None
    hits = len(sym_re.findall(text)) if sym_re else 0
    ti, si = idents(text), idents(sut_code)
    shared = ti & si
    out = {
        "base_assertions": math.log1p(sig["assertions"]), "base_mock_setups": math.log1p(sig["mock_setups"]),
        "base_mock_verifies": math.log1p(sig["mock_verifies"]), "base_cannot_fail": float(sig["cannot_fail"]),
        "lang_python": float(lang == "python"), "lang_csharp": float(lang == "csharp"),
        "lang_typescript": float(lang == "typescript"), "lang_rust": float(lang == "rust"),
        "or_assert_strong": math.log1p(f["assert_strong"]), "or_assert_weak": math.log1p(f["assert_weak"]),
        "or_assert_value": math.log1p(f["assert_value"]), "or_raises": math.log1p(f["raises"]),
        "or_raises_unchecked": math.log1p(f["raises_unchecked"]), "or_always_true": math.log1p(f["always_true"]),
        "or_try_swallow": math.log1p(f["try_swallow"]),
        "or_strong_ratio": f["assert_strong"] / asserts, "or_weak_ratio": f["assert_weak"] / asserts,
        "or_raises_ratio": f["raises"] / asserts,
        "or_sut_calls_unasserted_ratio": f["sut_calls_unasserted"] / max(1, f["sut_calls"]),
        "or_n_stmts": math.log1p(f["n_stmts"]), "or_test_chars": math.log1p(len(text)),
        "al_sut_symbol_hits": math.log1p(hits), "al_sut_symbol_ratio": hits / asserts,
        "al_mock_targets_sut": math.log1p(f["mock_targets_sut"]),
        "al_mock_targets_ratio": f["mock_targets_sut"] / max(1, sig["mock_setups"]),
        "al_assert_mentions_sut": math.log1p(f["assert_mentions_sut"]),
        "al_assert_mentions_ratio": f["assert_mentions_sut"] / asserts,
        "al_ident_jaccard": len(shared) / max(1, len(ti | si)), "al_shared_ident": math.log1p(len(shared)),
        "al_ident_overlap": len(shared) / max(1, len(ti)),
        "al_sut_chars": math.log1p(len(sut_code)), "al_has_helpers": float(bool(helpers)),
        "al_has_sut_code": float(bool(sut_code)),
    }
    return out


FEATURE_NAMES = [
    "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
    "lang_python", "lang_csharp", "lang_typescript", "lang_rust",
    "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises", "or_raises_unchecked",
    "or_always_true", "or_try_swallow", "or_strong_ratio", "or_weak_ratio", "or_raises_ratio",
    "or_sut_calls_unasserted_ratio", "or_n_stmts", "or_test_chars",
    "al_sut_symbol_hits", "al_sut_symbol_ratio", "al_mock_targets_sut", "al_mock_targets_ratio",
    "al_assert_mentions_sut", "al_assert_mentions_ratio", "al_ident_jaccard", "al_shared_ident",
    "al_ident_overlap", "al_sut_chars", "al_has_helpers", "al_has_sut_code",
]
SCALAR_NAMES = [n for n in FEATURE_NAMES if not n.startswith("lang_") or True]
BASE = [n for n in FEATURE_NAMES if n.startswith("base_") or n.startswith("lang_")]
ORACLE = [n for n in FEATURE_NAMES if n.startswith("or_") or n in ("al_has_helpers", "al_has_sut_code")]
ALIGN = [n for n in FEATURE_NAMES if n.startswith("al_") and n not in ("al_has_helpers", "al_has_sut_code")]
V2_COLS = BASE + ORACLE + ALIGN


def vector(rec, names=V2_COLS):
    f = features(rec)
    return np.array([float(f[n]) for n in names], dtype=np.float32)


def main():
    rows = [json.loads(l) for l in open(common.ML / "r2_rows.jsonl")]
    feats = [features(r["record"]) for r in rows]
    names = list(feats[0])
    assert names == FEATURE_NAMES, (names, FEATURE_NAMES)
    X = np.array([[float(f[n]) for n in names] for f in feats], dtype=np.float32)
    assert np.isfinite(X).all()
    np.savez(common.ML / "r2_feats.npz", X=X, names=np.array(names), ids=np.array([r["id"] for r in rows]))
    print("rows", len(rows), "features", len(names))


if __name__ == "__main__":
    main()
