#!/usr/bin/env python3
"""Experimental scoring endpoint for an audit-only test-defect model (tier audit/ok; never block).

POST /v1/score with {"records": [dump-pairs record, ...]} returns {"results": [{file_path, test_id,
defect_probability, category, tier}]}. GET /healthz reports the loaded artifact. The model, PCA and calibration are
read from --artifacts (model.ubj, pca.npz, meta.json, calibration.json); the CodeRankEmbed snapshot must be in the
Hugging Face cache (HF_HUB_CACHE or ~/.cache/huggingface/hub).

v1 artifacts (meta.json schema_version absent/1): coderank test embedding (768, CLS, max 2048 tokens) + 33
deterministic features + cosine(test, sut) + 16-dim SUT PCA -> XGBoost margin -> Platt calibration -> audit/ok.

v2 artifacts (meta.json schema_version 2, feature_names = 43 v2 features): bundle_type "v2_xgb" loads model.ubj over the
43 features; bundle_type "v2_fusion" loads folds/fold*.pt cross-encoder checkpoints (gte or coderank backbone, tokenizer
text/text_pair pair boundary, max_len from meta) + fusion/fusion*.json XGBoost models over [z_cross, 43 features] +
per-fold calibrators (calibration.json or meta.json "calibrators") and averages the calibrated fold probabilities.
CPU pair micro-batches stay <= 2, or 1 when a sequence exceeds 1,024 tokens. bundle_type "v2_distilled" scores the
4M_coderank base artifact bundled under base_4m/ plus a student XGBRegressor over [logit(p_4m), 43 v2 features];
bundle_type "v2_direct_xgb" uses five fold XGBClassifiers with per-fold Platt calibrators over the same features."""
import argparse, ast, glob, hashlib, json, math, os, re, sys, threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier, XGBRegressor

CAP, GPU_BATCH, CPU_PAIR_MAX_TOKENS = 2048, 32, 1024

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v2"))
from backbones.nomic_bert_fast import NomicBertModel  # noqa: E402


def sut_text(rec):
    syms = rec["resolved_sut"]
    owners = {(s["path"], s["symbol"].rsplit(".", 1)[0]) for s in syms if "." in s["symbol"]}
    syms = [s for s in syms if (s["path"], s["symbol"]) not in owners]
    test, helpers = rec["test_code_normalized"], "\n".join(rec.get("inlined_helpers") or [])
    rank = lambda s: 0 if s["symbol"].rsplit(".", 1)[-1] in test else 1 if s["symbol"].rsplit(".", 1)[-1] in helpers else 2
    return "\n\n".join(f"# {s['path']}\n{s['code']}" for s in sorted(syms, key=lambda s: (rank(s), s["path"], s["symbol"])))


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


def vector(rec):
    f = features(rec)
    return np.array([float(f[n]) for n in V2_COLS], dtype=np.float32)


TAINT_COLS = [
    "taint_mock_passthrough_count", "taint_mock_passthrough_ratio", "taint_untouched_literal_count",
    "taint_sut_ret_value_count", "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted", "taint_sut_branch_count",
    "taint_test_distinct_sut_calls",
]
V2_FEATURE_NAMES = list(V2_COLS) + TAINT_COLS
CLEAN_DROP = {
    "lang_python", "lang_csharp", "lang_typescript", "lang_rust",
    "al_sut_chars", "al_sut_symbol_hits", "al_shared_ident", "or_test_chars",
    "taint_sut_branch_count", "taint_test_distinct_sut_calls",
}
CLEAN_EXTRA = ["clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio"]
V2_CLEAN_FEATURE_NAMES = [n for n in V2_FEATURE_NAMES if n not in CLEAN_DROP] + CLEAN_EXTRA
V22_EXTRA = [
    "v22_wildcard_mock_verify",
    "v22_stateful_observer_assert",
    "v22_guarded_or_unawaited_assert",
    "v22_delegated_helper_assert",
    "v22_read_mock_verify",
    "v22_reflection_metadata_only",
    "v22_constructor_getter_tautology",
]
V22_CLEAN_FEATURE_NAMES = list(V2_CLEAN_FEATURE_NAMES) + V22_EXTRA


def taint_features(taint):
    g = taint or {}
    num = lambda k: float(g.get(k, 0) or 0)
    return {
        "taint_mock_passthrough_count": math.log1p(num("mock_passthrough_assert_count")),
        "taint_mock_passthrough_ratio": num("mock_passthrough_ratio"),
        "taint_untouched_literal_count": math.log1p(num("untouched_literal_assert_count")),
        "taint_sut_ret_value_count": math.log1p(num("sut_ret_value_assert_count")),
        "taint_sut_ret_smoke_count": math.log1p(num("sut_ret_smoke_assert_count")),
        "taint_mock_targets_resolved_sut": float(bool(g.get("mock_targets_resolved_sut"))),
        "taint_mock_verify_only_oracle": float(bool(g.get("mock_verify_only_oracle"))),
        "taint_sut_return_arity_vs_asserted": num("sut_return_arity_vs_asserted"),
        "taint_sut_branch_count": math.log1p(num("sut_branch_count")),
        "taint_test_distinct_sut_calls": math.log1p(num("test_distinct_sut_calls")),
    }


def v2_feature_dict(rec):
    f = features(rec)
    out = {name: float(f[name]) for name in V2_COLS}
    out.update(taint_features(rec.get("taint_signals")))
    taint = rec.get("taint_signals") or {}
    sut = "\n".join((s.get("code") or "") for s in (rec.get("resolved_sut") or []))
    sut_lines = sum(1 for line in sut.splitlines() if line.strip())
    helper = "\n".join(rec.get("inlined_helpers") or [])
    test_text = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    num = lambda k: float(taint.get(k, 0) or 0)
    assertions = float((rec.get("static_signals") or {}).get("assertions", 0) or 0)
    out["clean_ret_value_per_sut_branch"] = num("sut_ret_value_assert_count") / max(1.0, num("sut_branch_count"))
    out["clean_asserts_per_sut_line"] = assertions / max(1.0, float(sut_lines))
    out["clean_test_to_sut_ratio"] = float(len(test_text)) / max(1.0, float(len(sut)))
    out["v22_wildcard_mock_verify"] = math.log1p(num("wildcard_mock_verify_count"))
    out["v22_stateful_observer_assert"] = math.log1p(num("sut_stateful_observer_assert_count"))
    out["v22_guarded_or_unawaited_assert"] = math.log1p(num("guarded_or_unawaited_assert_count"))
    out["v22_delegated_helper_assert"] = math.log1p(num("delegated_helper_assert_count"))
    out["v22_read_mock_verify"] = math.log1p(num("read_mock_verify_count"))
    out["v22_reflection_metadata_only"] = float(bool(taint.get("reflection_metadata_only")))
    out["v22_constructor_getter_tautology"] = float(bool(taint.get("constructor_getter_tautology")))
    return out


def v2_vector(rec, names=None):
    names = list(names or V2_FEATURE_NAMES)
    d = v2_feature_dict(rec)
    missing = [n for n in names if n not in d]
    if missing:
        raise ValueError(f"unknown v2 feature names: {missing}")
    return np.array([d[n] for n in names], dtype=np.float32)


def sut_block_v2(rec):
    parts = []
    for key in ("resolved_sut", "resolved_sut_callees"):
        for s in rec.get(key) or []:
            parts.append(f"# {s.get('path', '')}::{s.get('symbol', '')}\n{s.get('code', '')}")
    return "\n\n".join(parts)


def taint_summary(taint):
    g = taint or {}
    return (f"taint mock_passthrough={g.get('mock_passthrough_assert_count', 0)}({g.get('mock_passthrough_ratio', 0.0):.2f}) "
            f"untouched_literal={g.get('untouched_literal_assert_count', 0)} "
            f"sut_ret_value={g.get('sut_ret_value_assert_count', 0)} sut_ret_smoke={g.get('sut_ret_smoke_assert_count', 0)} "
            f"mock_targets_sut={bool(g.get('mock_targets_resolved_sut', False))} "
            f"mock_verify_only={bool(g.get('mock_verify_only_oracle', False))} "
            f"arity_ratio={g.get('sut_return_arity_vs_asserted', 0.0):.2f} "
            f"sut_branches={g.get('sut_branch_count', 0)} distinct_sut_calls={g.get('test_distinct_sut_calls', 0)}")


def pair_texts_v2(rec):
    helper = "\n".join(rec.get("inlined_helpers") or [])
    right = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    left = (f"<|{rec.get('language', '')}|> <|taint_summary|> {taint_summary(rec.get('taint_signals'))}\n"
            f"{sut_block_v2(rec)}")
    return left, right


def pair_texts_v2_assertion_first(rec):
    helper = "\n".join(rec.get("inlined_helpers") or [])
    first = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    second = (f"<|{rec.get('language', '')}|> <|taint_summary|> {taint_summary(rec.get('taint_signals'))}\n"
              f"{sut_block_v2(rec)}")
    return first, second


def _cap_head_tail_tokens(tok, text, cap=768):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= cap:
        return text
    half = cap // 2
    return tok.decode(ids[:half], skip_special_tokens=False) + "\n...\n" + tok.decode(ids[-half:], skip_special_tokens=False)


class CrossStudent(torch.nn.Module):
    def __init__(self, backbone, hidden, dtype):
        super().__init__()
        self.backbone = backbone
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(hidden, 1).to(dtype=dtype)

    def forward(self, **enc):
        h = self.backbone(**enc).last_hidden_state[:, 0].float()
        return self.head(self.dropout(h).to(self.head.weight.dtype)).squeeze(-1).float()


V2_BACKBONES = {"gte": "Alibaba-NLP/gte-reranker-modernbert-base", "coderank": "nomic-ai/CodeRankEmbed"}


def _apply_cpu_thread_env():
    raw = os.environ.get("TEST_AUDIT_CPU_THREADS")
    if not raw:
        return
    try:
        n = int(raw)
    except ValueError:
        return
    if n > 0:
        torch.set_num_threads(n)


def load_v2_cross_bundle(meta, bundle):
    _apply_cpu_thread_env()
    name = meta.get("backbone")
    repo_id = meta.get("backbone_repo") or V2_BACKBONES.get(name)
    if not repo_id:
        raise SystemExit(f"unknown v2 backbone: {name}")
    path = _snapshot(repo_id)
    is_coderank = repo_id == "nomic-ai/CodeRankEmbed"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    folds_dir = bundle / meta.get("folds_dir", "folds")
    fold_paths = sorted(folds_dir.glob("fold*.pt"),
                        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0)
    if not fold_paths:
        raise SystemExit(f"no fold checkpoints under {folds_dir}")
    device = torch.device("cpu")
    models = []
    for fp in fold_paths:
        if is_coderank:
            bb = NomicBertModel.from_pretrained(path, dtype=torch.float32, device=device, log_backend=False)
        else:
            bb = AutoModel.from_pretrained(path, trust_remote_code=False, dtype=torch.float32).to(device).eval()
        model = CrossStudent(bb, bb.config.hidden_size, torch.float32).to(device)
        state = torch.load(fp, map_location="cpu")
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        model.eval()
        models.append(model)
    fusion_dir = bundle / meta.get("fusion_dir", "fusion")
    fusion_paths = sorted(fusion_dir.glob("fusion*.json"),
                          key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0)
    fusion = []
    for fp in fusion_paths:
        x = XGBClassifier()
        x.load_model(str(fp))
        fusion.append(x)
    if len(fusion) != len(models):
        raise SystemExit(f"fusion models {len(fusion)} != fold models {len(models)}")
    return {"tok": tok, "pad": pad, "models": models, "fusion": fusion,
            "max_len": int(meta.get("max_len", CAP)), "device": device,
            "pair_order": meta.get("pair_order", "legacy"), "test_cap": int(meta.get("test_cap", 768))}


def _tokenize_pairs(tok, pairs, max_len, pair_order="legacy", test_cap=768):
    out = []
    for left, right in pairs:
        if pair_order == "assertion_first":
            left = _cap_head_tail_tokens(tok, left, cap=test_cap)
            enc = tok(left if left.strip() else " ", right if right.strip() else " ",
                      add_special_tokens=True, truncation="only_second", max_length=max_len)
        else:
            enc = tok(left if left.strip() else " ", right if right.strip() else " ",
                      add_special_tokens=True, truncation=True, max_length=max_len)
        out.append({k: list(v) for k, v in enc.items() if isinstance(v, list)})
    return out


def _v2_cross_margins(cross, pairs):
    _apply_cpu_thread_env()
    tok, pad, device, max_len, models = (cross["tok"], cross["pad"], cross["device"],
                                         cross["max_len"], cross["models"])
    device_type = getattr(device, "type", str(device).split(":")[0])
    use_bf16 = device_type == "cpu" and os.environ.get("TEST_AUDIT_CPU_BF16") == "1"
    encs = _tokenize_pairs(tok, pairs, max_len,
                            pair_order=cross.get("pair_order", "legacy"),
                            test_cap=int(cross.get("test_cap", 768)))
    batches = _plan_batches([len(e["input_ids"]) for e in encs], device)
    out_all = []
    pad_mult = 64 if str(device) == "cuda" else 1
    for model in models:
        z = np.zeros(len(pairs), np.float32)
        with torch.no_grad():
            for batch in batches:
                keys = list(encs[batch[0]].keys())
                feeds = {}
                lengths = [len(encs[i].get("input_ids", [])) for i in batch]
                raw_width = max(lengths)
                width = raw_width
                if pad_mult > 1:
                    width = min(max_len, ((raw_width + pad_mult - 1) // pad_mult) * pad_mult)
                width = max(width, raw_width)
                all_valid = all(n == width for n in lengths)
                for key in keys:
                    if key == "attention_mask":
                        if all_valid:
                            feeds[key] = None
                            continue
                        arr = np.zeros((len(batch), width), dtype=np.int64)
                        for row, n in enumerate(lengths):
                            arr[row, :n] = 1
                        feeds[key] = torch.tensor(arr, device=device)
                        continue
                    seqs = [encs[i].get(key, []) for i in batch]
                    pad_val = pad if key == "input_ids" else 0
                    arr = np.full((len(batch), width), pad_val, dtype=np.int64)
                    for row, s in enumerate(seqs):
                        if s:
                            take = min(len(s), width)
                            arr[row, :take] = s[:take]
                    feeds[key] = torch.tensor(arr, device=device)
                if use_bf16:
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        logits = model(**feeds)
                else:
                    logits = model(**feeds)
                if isinstance(logits, torch.Tensor):
                    logits = logits.detach().float().cpu().numpy()
                z[batch] = np.asarray(logits, np.float32).reshape(-1)
        out_all.append(z)
    return np.stack(out_all) if out_all else np.zeros((0, len(pairs)), np.float32)


def apply_calibrator(cal, margins, offsets=None):
    m = np.asarray(margins, float)
    if cal.get("kind") == "isotonic":
        return np.interp(m, cal["x"], cal["y"])
    if cal.get("kind") not in (None, "platt"):
        raise ValueError(f"unknown calibrator kind: {cal.get('kind')}")
    coef = cal.get("coef", cal.get("platt_coef"))
    intercept = cal.get("intercept", cal.get("platt_intercept"))
    if coef is None or intercept is None:
        raise ValueError("calibrator needs coef/intercept or platt_coef/platt_intercept")
    if offsets is not None:
        intercept = float(intercept) + np.asarray(offsets, dtype=float)
    return 1.0 / (1.0 + np.exp(-(float(coef) * m + intercept)))


def _threshold(value):
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("threshold")
    return None if value is None else float(value)


def validate_records(recs, schema_version):
    for r in recs:
        rv = int(r.get("schema_version", schema_version))
        if rv != schema_version:
            raise ValueError(f"schema_version mismatch: record {rv}, bundle {schema_version}")
        for key in ("file_path", "test_id", "test_code_normalized", "resolved_sut", "inlined_helpers",
                    "static_signals", "language"):
            if key not in r:
                raise ValueError(f"missing {key}")
        if schema_version == 2:
            r.setdefault("taint_signals", {})
            r.setdefault("resolved_sut_callees", [])
    return recs


# --- CodeRankEmbed encoder: length-sorted micro-batches (GPU 32, CPU 2 or 1 for long sequences) ---

def _snapshot(repo_id):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    found = glob.glob(f"{hub}/models--{repo_id.replace('/', '--')}/snapshots/*")
    if not found:
        raise SystemExit(f"missing Hugging Face snapshot for {repo_id} under {hub}")
    return found[0]


def load_encoder(device=None):
    path = _snapshot("nomic-ai/CodeRankEmbed")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = NomicBertModel.from_pretrained(path, dtype=dtype, device=device, log_backend=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    return tok, model, device, pad


def _plan_batches(lengths, device):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        limit = GPU_BATCH if device == "cuda" else (1 if lengths[i] > CPU_PAIR_MAX_TOKENS else 2)
        if cur and len(cur) >= limit:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def encode_texts(tok, model, device, pad, texts):
    ids = tok([t if t.strip() else " " for t in texts], add_special_tokens=True, truncation=True, max_length=CAP)["input_ids"]
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    pad_mult = 64 if str(device) == "cuda" else 1
    for batch in _plan_batches([len(x) for x in ids], device):
        lengths = [len(ids[i]) for i in batch]
        raw_width = max(lengths)
        width = raw_width
        if pad_mult > 1:
            width = min(CAP, ((raw_width + pad_mult - 1) // pad_mult) * pad_mult)
        width = max(width, raw_width)
        all_valid = all(n == width for n in lengths)
        arr = np.full((len(batch), width), pad, dtype=np.int64)
        mask = np.zeros((len(batch), width), dtype=np.int64)
        for row, i in enumerate(batch):
            arr[row, :len(ids[i])] = ids[i]
            mask[row, :len(ids[i])] = 1
        feeds = {"input_ids": torch.tensor(arr, device=device)}
        feeds["attention_mask"] = None if all_valid else torch.tensor(mask, device=device)
        h = model(**feeds)
        v = torch.nn.functional.normalize(h.last_hidden_state[:, 0].float(), dim=-1)
        out[batch] = v.cpu().numpy()
    return out


class Model:
    def __init__(self, artifacts, calibration, encoder=None, cross_loader=None):
        if isinstance(calibration, dict):
            self.cal = dict(calibration)
            digest = hashlib.sha256(json.dumps(self.cal, sort_keys=True).encode()).hexdigest()
        else:
            self.cal = json.loads(calibration.read_text())
            digest = hashlib.sha256(calibration.read_bytes()).hexdigest()
        self.meta = json.loads((artifacts / "meta.json").read_text())
        if not isinstance(calibration, dict) and self.meta.get("calibration_sha256") and self.meta["calibration_sha256"] != digest:
            raise SystemExit("calibration.json does not match the sha256 recorded in meta.json")
        self.schema_version = int(self.meta.get("schema_version", 1))
        self.tau_block = _threshold(self.cal.get("tau_block", self.meta.get("tau_block")))
        self.tau_audit = _threshold(self.cal.get("tau_audit", self.meta.get("tau_audit")))
        self.per_language_offsets = {k: float(v) for k, v in (self.cal.get("per_language_offsets") or {}).items()}
        self.tau_by_language = {}
        raw_tau_by_lang = self.cal.get("tau_by_language") or self.meta.get("tau_by_language") or {}
        for lang, entry in raw_tau_by_lang.items():
            if isinstance(entry, dict):
                self.tau_by_language[lang] = (
                    _threshold(entry.get("tau_block")),
                    _threshold(entry.get("tau_audit")),
                )
        self.lock = threading.Lock()
        if self.schema_version == 1:
            self.xgb = XGBClassifier()
            self.xgb.load_model(str(artifacts / "model.ubj"))
            pca = np.load(artifacts / "pca.npz")
            self.mean, self.components = pca["mean"], pca["components"]
            self.tok, self.model, self.device, self.pad = encoder if encoder else load_encoder()
            return
        if self.schema_version != 2:
            raise SystemExit(f"unsupported schema_version: {self.schema_version}")
        self.feature_names = list(self.meta.get("feature_names") or V2_FEATURE_NAMES)
        valid_names = set(V2_FEATURE_NAMES) | set(V2_CLEAN_FEATURE_NAMES) | set(V22_CLEAN_FEATURE_NAMES)
        unknown = [n for n in self.feature_names if n not in valid_names]
        if unknown:
            raise SystemExit(f"unknown feature names: {unknown}")
        self.bundle_type = self.meta.get("bundle_type") or (
            "v2_fusion" if (artifacts / "folds").exists() else "v2_xgb")
        if "stage1_dir" in self.meta and "tau_route" in self.meta:
            self.bundle_type = "v2_cascade"
        self.device = "cpu"
        if self.bundle_type == "v2_xgb":
            self.xgb = XGBClassifier()
            self.xgb.load_model(str(artifacts / self.meta.get("model_file", "model.ubj")))
        elif self.bundle_type == "v2_cascade":
            self.stage1_dir = artifacts / str(self.meta.get("stage1_dir", "stage1"))
            if not (self.stage1_dir / "meta.json").is_file():
                raise SystemExit(f"cascade stage1 metadata missing: {self.stage1_dir}")
            stage1_cal = self._load_stage1_calibration()
            self.stage1 = Model(self.stage1_dir, stage1_cal, encoder=encoder)
            raw_tau_route = self.meta.get("tau_route", self.cal.get("tau_route"))
            if raw_tau_route is None:
                raise SystemExit("v2 cascade bundle needs tau_route")
            self.tau_route = float(raw_tau_route)
            stage2_artifacts = artifacts
            stage2_meta = self.meta
            stage2_dir = self.meta.get("stage2_dir")
            if stage2_dir:
                stage2_artifacts = artifacts / str(stage2_dir)
                stage2_meta_path = stage2_artifacts / "meta.json"
                if stage2_meta_path.is_file():
                    stage2_meta = {**self.meta, **json.loads(stage2_meta_path.read_text())}
            loader = cross_loader or load_v2_cross_bundle
            self.cross = loader(stage2_meta, stage2_artifacts)
            cals = self.cal.get("calibrators") or self.meta.get("calibrators")
            if not cals and (stage2_artifacts / "calibration.json").is_file():
                stage2_cal = json.loads((stage2_artifacts / "calibration.json").read_text())
                cals = stage2_cal.get("calibrators") or stage2_cal.get("calibrator")
            if not isinstance(cals, list) or len(cals) != len(self.cross["models"]):
                raise SystemExit("v2 cascade bundle needs one calibrator per stage2 fold")
            self.calibrators = cals
            self.device = str(self.cross["device"])
        elif self.bundle_type == "v2_fusion":
            loader = cross_loader or load_v2_cross_bundle
            self.cross = loader(self.meta, artifacts)
            cals = self.cal.get("calibrators") or self.meta.get("calibrators")
            if not isinstance(cals, list) or len(cals) != len(self.cross["models"]):
                raise SystemExit("v2 fusion bundle needs one calibrator per fold")
            self.calibrators = cals
            self.device = str(self.cross["device"])
        elif self.bundle_type == "v2_distilled":
            self.student = XGBRegressor()
            self.student.load_model(str(artifacts / self.meta.get("student_file", "student.ubj")))
            self._load_base_4m(artifacts, encoder)
        elif self.bundle_type == "v2_direct_xgb":
            self.include_logit_p4 = bool(self.meta.get("include_logit_p4", True))
            if self.include_logit_p4:
                self._load_base_4m(artifacts, encoder)
            self.direct_models = []
            mdir = artifacts / self.meta.get("models_dir", "models")
            for fp in sorted(mdir.glob(self.meta.get("model_glob", "model*.ubj"))):
                x = XGBClassifier()
                x.load_model(str(fp))
                self.direct_models.append(x)
            cals = self.cal.get("calibrators") or self.meta.get("calibrators")
            if not self.direct_models or not isinstance(cals, list) or len(cals) != len(self.direct_models):
                raise SystemExit("v2 direct_xgb bundle needs one calibrator per model")
            self.calibrators = cals
        else:
            raise SystemExit(f"unknown v2 bundle_type: {self.bundle_type}")

    def _load_stage1_calibration(self):
        cal_path = self.stage1_dir / "calibration.json"
        if cal_path.is_file():
            return cal_path
        stage1 = self.cal.get("stage1_calibration")
        if not isinstance(stage1, dict):
            stage1 = self.cal.get("stage1")
        if isinstance(stage1, dict):
            merged = dict(stage1)
            for key in ("tau_block", "tau_audit", "tau_by_language", "per_language_offsets"):
                if key not in merged and key in self.cal:
                    merged[key] = self.cal[key]
            return merged
        stage1_cals = self.cal.get("stage1_calibrators")
        if isinstance(stage1_cals, list):
            merged = {"calibrators": stage1_cals}
            for key in ("tau_block", "tau_audit", "tau_by_language", "per_language_offsets"):
                if key in self.cal:
                    merged[key] = self.cal[key]
            return merged
        raise SystemExit(f"cascade stage1 calibration missing under {self.stage1_dir}")

    def _load_base_4m(self, artifacts, encoder=None):
        base_dir = artifacts / self.meta.get("base_dir", "base_4m")
        self.base_meta = json.loads((base_dir / "meta.json").read_text())
        self.base_cal = json.loads((base_dir / "calibration.json").read_text())
        self.base_xgb = XGBClassifier()
        self.base_xgb.load_model(str(base_dir / "model.ubj"))
        pca = np.load(base_dir / "pca.npz")
        self.mean, self.components = pca["mean"], pca["components"]
        self.tok, self.model, self.device, self.pad = encoder if encoder else load_encoder("cpu")

    def score(self, recs):
        if self.schema_version == 2:
            return self._score_v2(recs)
        tests = [r["test_code_normalized"] + ("\n" + "\n".join(r.get("inlined_helpers") or []) if r.get("inlined_helpers") else "") for r in recs]
        suts = [sut_text(r) for r in recs]
        has = [bool(s.strip()) for s in suts]
        T = encode_texts(self.tok, self.model, self.device, self.pad, tests)
        S = encode_texts(self.tok, self.model, self.device, self.pad, [s if h else " " for s, h in zip(suts, has)])
        S[~np.array(has)] = 0.0
        Xv = np.array([vector(r) for r in recs], dtype=np.float32)
        cos = (T * S).sum(1, keepdims=True).astype(np.float32)
        P = ((S - self.mean) @ self.components.T).astype(np.float32)
        X = np.hstack([T, Xv, cos, P])
        margin = self.xgb.predict(X, output_margin=True)
        prob = 1.0 / (1.0 + np.exp(-(self.cal["platt_coef"] * margin + self.cal["platt_intercept"])))
        tau = self.cal["tau_audit"]
        return [{"file_path": r["file_path"], "test_id": r["test_id"], "defect_probability": float(p),
                 "category": "model-audit", "tier": "audit" if p >= tau else "ok"} for r, p in zip(recs, prob)]

    def _language_offsets(self, recs):
        if not self.per_language_offsets:
            return None
        return np.array([self.per_language_offsets.get(r.get("language", ""), 0.0) for r in recs], dtype=float)

    def _tier_for(self, language, p):
        tb, ta = self.tau_by_language.get(language, (None, None))
        if tb is None:
            tb = self.tau_block
        if ta is None:
            ta = self.tau_audit
        if tb is not None and p >= tb:
            return "block"
        if ta is not None and p >= ta:
            return "audit"
        return "ok"

    def _cross_fusion_probs(self, recs):
        if not recs:
            return np.zeros(0, dtype=float)
        pair_fn = pair_texts_v2_assertion_first if self.cross.get("pair_order") == "assertion_first" else pair_texts_v2
        pairs = [pair_fn(r) for r in recs]
        z = _v2_cross_margins(self.cross, pairs)
        if len(self.cross["fusion"]) != len(z):
            raise SystemExit(f"fusion models {len(self.cross['fusion'])} != fold margins {len(z)}")
        X = np.array([v2_vector(r, self.feature_names) for r in recs], dtype=np.float32)
        offs = self._language_offsets(recs)
        per_fold = []
        for k, fusion_model in enumerate(self.cross["fusion"]):
            Xk = np.hstack([z[k][:, None].astype(np.float32), X])
            p_raw = np.clip(fusion_model.predict_proba(Xk)[:, 1], 1e-6, 1.0 - 1e-6)
            margin = np.log(p_raw / (1.0 - p_raw)).astype(np.float32)
            per_fold.append(apply_calibrator(self.calibrators[k], margin, offs))
        return np.mean(per_fold, axis=0) if per_fold else np.full(len(recs), 0.5)

    def _score_v2(self, recs):
        X = np.array([v2_vector(r, self.feature_names) for r in recs], dtype=np.float32)
        offs = self._language_offsets(recs)
        if self.bundle_type == "v2_xgb":
            margin = self.xgb.predict(X, output_margin=True)
            cal = self.cal.get("calibrator") or self.cal
            prob = apply_calibrator(cal, margin, offs)
        elif self.bundle_type == "v2_distilled":
            tests = [r["test_code_normalized"] + ("\n" + "\n".join(r.get("inlined_helpers") or []) if r.get("inlined_helpers") else "") for r in recs]
            suts = [sut_text(r) for r in recs]
            has = [bool(s.strip()) for s in suts]
            T = encode_texts(self.tok, self.model, self.device, self.pad, tests)
            S = encode_texts(self.tok, self.model, self.device, self.pad, [s if h else " " for s, h in zip(suts, has)])
            S[~np.array(has)] = 0.0
            cos = (T * S).sum(1, keepdims=True).astype(np.float32)
            P = ((S - self.mean) @ self.components.T).astype(np.float32)
            Xv1 = X[:, :len(V2_COLS)].astype(np.float32) if self.feature_names == V2_FEATURE_NAMES else np.array([vector(r) for r in recs], dtype=np.float32)
            X4 = np.hstack([T, Xv1, cos, P]).astype(np.float32)
            margin4 = self.base_xgb.predict(X4, output_margin=True)
            p4 = 1.0 / (1.0 + np.exp(-(self.base_cal["platt_coef"] * margin4 + self.base_cal["platt_intercept"])))
            p4 = np.clip(p4, 1e-6, 1.0 - 1e-6)
            p4l = np.log(p4 / (1.0 - p4))[:, None].astype(np.float32)
            Xst = np.hstack([p4l, X]).astype(np.float32)
            raw = self.student.predict(Xst)
            cal = self.cal.get("calibrator") or self.cal
            prob = apply_calibrator(cal, raw, offs)
        elif self.bundle_type == "v2_direct_xgb":
            if not self.include_logit_p4:
                per = [apply_calibrator(cal, m.predict(X, output_margin=True), offs)
                       for m, cal in zip(self.direct_models, self.calibrators)]
                prob = np.mean(per, axis=0)
            else:
                tests = [r["test_code_normalized"] + ("\n" + "\n".join(r.get("inlined_helpers") or []) if r.get("inlined_helpers") else "") for r in recs]
                suts = [sut_text(r) for r in recs]
                has = [bool(s.strip()) for s in suts]
                T = encode_texts(self.tok, self.model, self.device, self.pad, tests)
                S = encode_texts(self.tok, self.model, self.device, self.pad, [s if h else " " for s, h in zip(suts, has)])
                S[~np.array(has)] = 0.0
                cos = (T * S).sum(1, keepdims=True).astype(np.float32)
                P = ((S - self.mean) @ self.components.T).astype(np.float32)
                if self.feature_names == V2_FEATURE_NAMES:
                    Xv1 = X[:, :len(V2_COLS)].astype(np.float32)
                else:
                    Xv1 = np.array([vector(r) for r in recs], dtype=np.float32)
                X4 = np.hstack([T, Xv1, cos, P]).astype(np.float32)
                margin4 = self.base_xgb.predict(X4, output_margin=True)
                p4 = 1.0 / (1.0 + np.exp(-(self.base_cal["platt_coef"] * margin4 + self.base_cal["platt_intercept"])))
                p4 = np.clip(p4, 1e-6, 1.0 - 1e-6)
                p4l = np.log(p4 / (1.0 - p4))[:, None].astype(np.float32)
                Xst = np.hstack([p4l, X]).astype(np.float32)
                per = [apply_calibrator(cal, m.predict(Xst, output_margin=True), offs)
                       for m, cal in zip(self.direct_models, self.calibrators)]
                prob = np.mean(per, axis=0)
        elif self.bundle_type == "v2_cascade":
            p1 = np.array([float(r["defect_probability"]) for r in self.stage1.score(recs)], dtype=float)
            prob = p1.copy()
            routed = np.where(p1 >= self.tau_route)[0]
            if len(routed):
                sub = [recs[i] for i in routed]
                prob[routed] = self._cross_fusion_probs(sub)
        else:
            prob = self._cross_fusion_probs(recs)
        results = []
        for r, p in zip(recs, prob):
            p = float(p)
            results.append({"file_path": r["file_path"], "test_id": r["test_id"], "defect_probability": p,
                            "category": "model-audit", "tier": self._tier_for(r.get("language", ""), p)})
        return results


def handler_for(scorer, health):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json(200, health) if self.path == "/healthz" else self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/score":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("content-length", "0"))
                body = json.loads(self.rfile.read(n))
                recs = body["records"]
                req_version = body.get("schema_version")
                if req_version is not None and int(req_version) != scorer.schema_version:
                    raise ValueError(f"schema_version mismatch: request {req_version}, bundle {scorer.schema_version}")
                recs = validate_records(recs, scorer.schema_version)
            except Exception as e:
                self._json(400, {"error": f"bad request: {e}"})
                return
            with scorer.lock:
                results = scorer.score(recs)
            self._json(200, {"results": results})
    return Handler


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Audit-only scoring endpoint for --model-endpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--artifacts", default=os.environ.get("TEST_AUDIT_MODEL_DIR", os.path.join(here, "artifacts")))
    ap.add_argument("--calibration", default=None)
    args = ap.parse_args()
    from pathlib import Path
    artifacts = Path(args.artifacts)
    cal = Path(args.calibration) if args.calibration else artifacts / "calibration.json"
    if not cal.exists():
        cal = artifacts.parent / "calibration.json"
    scorer = Model(artifacts, cal)
    health = {"status": "ok", "model": scorer.meta.get("model"), "backbone": scorer.meta.get("backbone"),
              "schema_version": scorer.schema_version, "bundle_type": getattr(scorer, "bundle_type", "v1"),
              "tau_block": scorer.tau_block, "tau_audit": scorer.tau_audit,
              "calibration_sha256": hashlib.sha256(cal.read_bytes()).hexdigest(), "pca_dim": scorer.meta.get("pca_dim"),
              "device": scorer.device}
    srv = ThreadingHTTPServer((args.host, args.port), handler_for(scorer, health))
    print(f"serving {scorer.meta.get('model')} schema_version={scorer.schema_version} on http://{args.host}:{args.port} "
          f"device={scorer.device} (tau_audit={scorer.tau_audit}, tau_block={scorer.tau_block})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()