"""Unit tests for rotten_green, ripr_schemata, order_probe, and outside-method mutators."""
from __future__ import annotations

import ast
import importlib.util
import json
import operator
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MINING_DIR))

import csharp_mutator as cm
import order_probe as op
import py_mutator as pm
import ripr_schemata as rs
import rotten_green as rg
import rust_mutator as rm


def _load_module(tmp: str, name: str, source: str):
    path = Path(tmp) / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


class RottenGreenTests(unittest.TestCase):
    def test_cross_file_line_collision_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_a = _load_module(tmp, "_rg_a", "def fa():\n    x = 1\n    return x + 1\n")
            mod_b = _load_module(tmp, "_rg_b", "def fb():\n    y = 2\n    return y + 2\n")
            covered = rg.trace_test_coverage_by_file_py(
                [("both", lambda: (mod_a.fa(), mod_b.fb()))],
                [mod_a.fa, mod_b.fb],
            )
            files = covered["both"]
            real_a = os.path.realpath(mod_a.__file__)
            real_b = os.path.realpath(mod_b.__file__)
            self.assertIn(real_a, files)
            self.assertIn(real_b, files)
            self.assertIn(mod_a.fa.__code__.co_firstlineno + 1, files[real_a])
            self.assertIn(mod_b.fb.__code__.co_firstlineno + 1, files[real_b])
            # Same line numbers in both files must remain keyed by file (no collision).
            self.assertEqual(files[real_a], files[real_b])
            only_a = rg.trace_test_coverage_by_file_py(
                [("a_only", lambda: mod_a.fa())], [mod_a.fa, mod_b.fb]
            )
            self.assertIn(real_a, only_a["a_only"])
            self.assertNotIn(real_b, only_a["a_only"])

    def test_nested_closure_and_comprehension_tracing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = (
                "def outer(n):\n"
                "    def inner(v):\n"
                "        return v * 2\n"
                "    return sum(inner(i) for i in range(n))\n"
            )
            mod = _load_module(tmp, "_rg_nested", source)
            covered = rg.trace_test_coverage_by_file_py(
                [("nested", lambda: mod.outer(2))],
                [mod.outer],
            )
            lines = covered["nested"][os.path.realpath(mod.__file__)]
            # inner return (line 3) and comprehension (line 4)
            self.assertIn(3, lines)
            self.assertIn(4, lines)

    def test_liveness_absent_and_skipped_and_inside_raises(self):
        sites_absent = [{"file": "t.py", "line_span": [2, 2], "kind": "expected_exception", "inside_raises_body": True}]
        self.assertEqual(rg.classify_assertion_liveness(sites_absent, {})["status"], "absent")
        self.assertEqual(rg.classify_assertion_liveness([], {})["status"], "absent")
        skipped = rg.classify_assertion_liveness(
            [{"file": "t.py", "line_span": [3, 3], "inside_raises_body": False}],
            {},
            test_status="skipped",
        )
        self.assertEqual(skipped["status"], "skipped_non_passing")
        self.assertEqual(skipped["unexecuted_sites"], [])
        self.assertEqual(skipped["executed_sites"], [])

    def test_liveness_four_way_and_partial(self):
        f_real = os.path.realpath("tests/test_mod.py")
        site1 = {"file": "./tests/test_mod.py", "line_span": [10, 10], "inside_raises_body": False}
        site2 = {"file": os.path.abspath("tests/test_mod.py"), "line_span": [20, 20], "inside_raises_body": False}
        # executed
        res = rg.classify_assertion_liveness([site1, site2], {f_real: {1, 10, 20}})
        self.assertEqual(res["status"], "executed")
        self.assertEqual(len(res["executed_sites"]), 2)
        # partially executed
        res = rg.classify_assertion_liveness([site1, site2], {f_real: {10}})
        self.assertEqual(res["status"], "partially_executed")
        self.assertEqual(len(res["executed_sites"]), 1)
        self.assertEqual(len(res["unexecuted_sites"]), 1)
        # present but unexecuted (early return / empty loop)
        res = rg.classify_assertion_liveness([site1, site2], {f_real: {1, 2, 3}})
        self.assertEqual(res["status"], "present_but_unexecuted")
        self.assertEqual(len(res["unexecuted_sites"]), 2)

    def test_branch_group_and_parametrize_aggregation(self):
        f_real = os.path.realpath("tests/test_mod.py")
        arm_a = {"file": "tests/test_mod.py", "line_span": [5, 5], "branch_group_id": 7}
        arm_b = {"file": "tests/test_mod.py", "line_span": [8, 8], "branch_group_id": 7}
        res = rg.classify_assertion_liveness([arm_a, arm_b], {f_real: {8}})
        self.assertEqual(res["status"], "executed")
        extra = {"file": "tests/test_mod.py", "line_span": [20, 20], "branch_group_id": None}
        res = rg.classify_assertion_liveness([arm_a, arm_b, extra], {f_real: {8}})
        self.assertEqual(res["status"], "partially_executed")
        res = rg.classify_assertion_liveness([arm_a, arm_b], {f_real: {1, 2}})
        self.assertEqual(res["status"], "present_but_unexecuted")

        site1 = {"file": "tests/test_mod.py", "line_span": [10, 10], "branch_group_id": None}
        site2 = {"file": "tests/test_mod.py", "line_span": [20, 20], "branch_group_id": None}
        res = rg.classify_assertion_liveness(
            [site1, site2],
            {f_real: {10}},
            parametrize_group_executed={f_real: {20}},
        )
        self.assertEqual(res["status"], "executed")

    def test_path_normalization_backslash_dot_and_suffix(self):
        f_real = os.path.realpath("tests/test_mod.py")
        site_bs = {"file": "tests\\test_mod.py", "line_span": [10, 10]}
        site_dot = {"file": "././tests/test_mod.py", "line_span": [20, 20]}
        res = rg.classify_assertion_liveness([site_bs, site_dot], {f_real: {10, 20}})
        self.assertEqual(res["status"], "executed")
        hidden = {"file": "./.hidden/mod.py", "line_span": [5, 5]}
        res_hidden = rg.classify_assertion_liveness(
            [hidden], {os.path.realpath(".hidden/mod.py"): {5}}
        )
        self.assertEqual(res_hidden["status"], "executed")
        abs_site = {"file": "/elsewhere/pkg/mod.py", "line_span": [10, 10]}
        res_bidi = rg.classify_assertion_liveness([abs_site], {"pkg/mod.py": {10}})
        self.assertEqual(res_bidi["status"], "executed")


class RustCovBoundaryTests(unittest.TestCase):
    def test_single_line_region_end_boundary_not_marked_when_next_count_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            src_path = repo / "demo.rs"
            src_path.write_text("fn demo() {}\n", encoding="utf-8")
            segments = [
                [1, 1, 1, True, True, False],
                [2, 1, 0, True, False, False],
                [3, 1, 2, True, True, False],
                [5, 1, 0, True, False, False],
                [6, 1, 1, True, True, False],
                [7, 1, 2, True, True, False],
            ]

            def fake_run(argv, repo_dir, **kwargs):
                if "--output-path" in argv:
                    out = Path(argv[argv.index("--output-path") + 1])
                    out.write_text(
                        json.dumps({
                            "data": [{
                                "files": [{
                                    "filename": str(src_path.resolve()),
                                    "segments": segments,
                                }]
                            }]
                        }),
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(argv, 0, "1 passed; 0 failed\n", "")

            with mock.patch.object(rm, "has_cargo_subcommand", return_value=True), mock.patch.object(rm, "_run_cmd", side_effect=fake_run):
                covered = rm.collect_llvm_cov_lines(repo, "demo::tests::test_x")
            self.assertEqual(covered.get("demo.rs"), {1, 3, 4, 6, 7})
            self.assertNotIn(2, covered["demo.rs"])
            self.assertNotIn(5, covered["demo.rs"])


class RiprSchemataTests(unittest.TestCase):
    def test_ta_cmp_non_infected_vs_infected_boundary(self):
        infected: set[str] = set()
        # x=3: both x>=2 and x>2 are True -> non_infected
        val = rs.ta_cmp("s1", 3, 2, operator.ge, operator.gt, infected)
        self.assertTrue(val)
        self.assertEqual(infected, set())
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=True,
                infected=("s1" in infected),
                base_digest=rs.structural_digest(True),
                mut_digest=rs.structural_digest(True),
            ),
            "non_infected",
        )
        # x=2: x>=2 True but x>2 False -> infected, return mut when active
        infected2: set[str] = set()
        val2 = rs.ta_cmp("s1", 2, 2, operator.ge, operator.gt, infected2, active_slot="s1")
        self.assertFalse(val2)
        self.assertIn("s1", infected2)
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=True,
                infected=True,
                base_digest=rs.structural_digest(True),
                mut_digest=rs.structural_digest(False),
            ),
            "unrevealed_oracle",
        )

    def test_ta_cmp_inactive_mut_op_error_is_guarded(self):
        infected: set[str] = set()

        def bad_mut(a, b):
            raise ValueError("incomparable")

        self.assertTrue(rs.ta_cmp("s1", 2, 2, operator.ge, bad_mut, infected))
        self.assertEqual(infected, set())
        with self.assertRaises(ValueError):
            rs.ta_cmp("s1", 2, 2, operator.ge, bad_mut, infected, active_slot="s1")

    def test_ta_cmp_single_evaluation(self):
        calls = {"n": 0}

        def get_x():
            calls["n"] += 1
            return 2

        infected: set[str] = set()
        rs.ta_cmp("s", get_x(), 2, operator.ge, operator.gt, infected)
        self.assertEqual(calls["n"], 1)

    def test_ta_ret_strict_type_true_vs_one(self):
        infected: set[str] = set()
        value = rs.ta_ret("r1", True, 1, infected)
        self.assertIs(value, True)
        self.assertIn("r1", infected)
        infected2: set[str] = set()
        rs.ta_ret("r2", 1, 1, infected2)
        self.assertEqual(infected2, set())
        self.assertEqual(rs.ta_ret("r2", 1, 1, infected2, active_slot="r2"), 1)

    def test_structural_digest_address_stripping_and_unserializable(self):
        class ReprObj:
            def __init__(self, n):
                self.n = n

            def __repr__(self):
                return f"<ReprObj at 0x{id(self):x}>"

        d1 = rs.structural_digest(ReprObj(1))
        d2 = rs.structural_digest(ReprObj(2))
        self.assertEqual(d1, d2)
        self.assertNotIn("0x", d1)
        self.assertEqual(rs.structural_digest(lambda: None), rs.UNSERIALIZABLE)
        self.assertEqual(rs.structural_digest(iter([1, 2])), rs.UNSERIALIZABLE)

        class Plain:
            pass

        self.assertEqual(rs.structural_digest(Plain()), rs.UNSERIALIZABLE)
        self.assertNotEqual(rs.structural_digest("0x10"), rs.structural_digest("0x20"))
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=True,
                infected=True,
                base_digest=rs.UNSERIALIZABLE,
                mut_digest=rs.structural_digest(1),
            ),
            "unknown",
        )

    def test_non_propagated_vs_unrevealed_oracle(self):
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=True,
                infected=True,
                base_digest=rs.structural_digest(3),
                mut_digest=rs.structural_digest(3),
            ),
            "non_propagated",
        )
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=True,
                infected=True,
                base_digest=rs.structural_digest(3),
                mut_digest=rs.structural_digest(4),
            ),
            "unrevealed_oracle",
        )
        self.assertEqual(
            rs.classify_ripr_stage(
                reached=False,
                infected=None,
                base_digest=None,
                mut_digest=None,
            ),
            "not_reached",
        )

    def test_is_pure_expr(self):
        def expr(src: str) -> ast.AST:
            return ast.parse(src, mode="eval").body

        self.assertTrue(rs.is_pure_expr(expr("x + 1")))
        self.assertTrue(rs.is_pure_expr(expr("a[0] == 2")))
        self.assertTrue(rs.is_pure_expr(expr("[1, 2]")))
        self.assertFalse(rs.is_pure_expr(expr("f(x)")))
        self.assertFalse(rs.is_pure_expr(expr("obj.attr")))
        self.assertFalse(rs.is_pure_expr(expr("x is not None and x.y > 0")))
        self.assertFalse(rs.is_pure_expr(expr("(lambda y: y)(1)")))

    def test_probe_python_ripr_relational_flip(self):
        sut_src = "def f(x):\n    return x >= 2\n"

        def factory(mod):
            return lambda: mod.f(2)

        result = rs.probe_python_ripr(sut_src, factory, {"line": 2, "op": "relational-flip", "site_id": 1})
        self.assertEqual(result["ripr_stage"], "unrevealed_oracle")
        self.assertTrue(result["infected"])
        self.assertIsNotNone(result["ret_delta"])

    def test_probe_boolean_flip_unsafe_rhs_is_skipped(self):
        sut_src = "def f(d, k):\n    return k in d and d[k] > 0\n"

        def factory(mod):
            return lambda: mod.f({}, "a")

        result = rs.probe_python_ripr(
            sut_src, factory, {"line": 2, "op": "boolean-flip", "site_id": 1}
        )
        self.assertEqual(
            result, {"ripr_stage": "unknown", "infected": None, "ret_delta": None}
        )

    def test_probe_returns_unknown_when_execution_probe_not_ok(self):
        with mock.patch.object(rs, "_execute_probe", return_value=(False, set(), "none", False)):
            result = rs.probe_python_ripr(
                "def f(x):\n    return x >= 2\n",
                lambda mod: (lambda: mod.f(2)),
                {"line": 2, "op": "relational-flip", "site_id": 1},
            )
        self.assertEqual(
            result, {"ripr_stage": "unknown", "infected": None, "ret_delta": None}
        )

    def test_run_factory_domain_error_not_retried(self):
        calls = []

        def factory(mod):
            calls.append(1)
            raise ValueError("domain")

        rs.probe_python_ripr(
            "def f(x):\n    return x >= 2\n",
            factory,
            {"line": 2, "op": "relational-flip", "site_id": 1},
        )
        self.assertEqual(len(calls), 2)


class OrderProbeTests(unittest.TestCase):
    def test_classify_order_outcome_direct(self):
        self.assertEqual(op.classify_order_outcome(True, False, False, [False, False]), "order-dependent-victim")
        self.assertEqual(op.classify_order_outcome(False, False, True, [False, False]), "order-dependent-brittle")
        self.assertEqual(op.classify_order_outcome(False, False, False, [False, False]), "consistent-fail")
        self.assertEqual(op.classify_order_outcome(True, True, True, [True, True]), "stable")

    def _runner(self, status_fn, collected):
        def runner(cmd, cwd=None, timeout=None):
            if "--collect-only" in cmd:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout="\n".join(collected) + "\n2 tests collected\n",
                    stderr="",
                )
            nodeids = [a for a in cmd if "::" in a]
            lines = []
            all_ok = True
            for nid in nodeids:
                ok, status = status_fn(nid, nodeids)
                all_ok = all_ok and ok
                lines.append(f"{nid} {status}")
            return types.SimpleNamespace(
                returncode=0 if all_ok else 1,
                stdout="\n".join(lines) + "\n",
                stderr="",
            )
        return runner

    def _probe_result(self, setup):
        file_name = "tests/test_order.py"
        collected = [f"{file_name}::{t}" for t in setup["collected"]]
        runner = self._runner(setup["status_fn"], collected)
        with tempfile.TemporaryDirectory() as tmp:
            return op.probe_pytest_file_order(
                tmp,
                file_name,
                runner=runner,
                seeds=setup.get("seeds", (1, 2)),
            )

    def test_probe_victim(self):
        a = "tests/test_order.py::test_a"
        b = "tests/test_order.py::test_b"

        def status(nid, nodeids):
            if nid == a:
                # Passes only when b runs before a (state left behind).
                ok = nodeids.index(b) < nodeids.index(a) if b in nodeids else False
                return ok, "PASSED" if ok else "FAILED"
            return True, "PASSED"

        res = self._probe_result({"collected": ["test_b", "test_a"], "status_fn": status})
        self.assertEqual(res["tests"][a]["classification"], "order-dependent-victim")
        self.assertEqual(res["tests"][b]["classification"], "stable")

    def test_probe_brittle_and_consistent_fail_and_stable(self):
        a = "tests/test_order.py::test_a"
        b = "tests/test_order.py::test_b"

        def brittle_status(nid, nodeids):
            if nid == a:
                ok = len(nodeids) == 1
                return ok, "PASSED" if ok else "FAILED"
            return True, "PASSED"

        res = self._probe_result({"collected": ["test_a", "test_b"], "status_fn": brittle_status})
        self.assertEqual(res["tests"][a]["classification"], "order-dependent-brittle")
        self.assertEqual(res["tests"][b]["classification"], "stable")

        def always_fail(nid, nodeids):
            return False, "FAILED"

        res = self._probe_result({"collected": ["test_a", "test_b"], "status_fn": always_fail})
        self.assertEqual(res["tests"][a]["classification"], "consistent-fail")
        self.assertEqual(res["tests"][b]["classification"], "consistent-fail")

        def always_pass(nid, nodeids):
            return True, "PASSED"

        res = self._probe_result({"collected": ["test_a", "test_b"], "status_fn": always_pass})
        self.assertEqual(res["counts"].get("stable"), 2)
        self.assertIn("elapsed_s", res)

    def test_skipped_and_xfail_are_non_failing_without_shuffles(self):
        file_name = "tests/test_order.py"
        skipped_id = f"{file_name}::test_s"
        xfail_id = f"{file_name}::test_x"
        invocations = []

        def runner(cmd, cwd=None, timeout=None):
            invocations.append(list(cmd))
            if "--collect-only" in cmd:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=f"{skipped_id}\n{xfail_id}\n2 tests collected\n",
                    stderr="",
                )
            return types.SimpleNamespace(
                returncode=0,
                stdout=f"{skipped_id} SKIPPED\n{xfail_id} XFAIL\n",
                stderr="",
            )

        with tempfile.TemporaryDirectory() as tmp:
            res = op.probe_pytest_file_order(tmp, file_name, runner=runner)
        self.assertEqual(res["tests"][skipped_id]["classification"], "stable")
        self.assertEqual(res["tests"][xfail_id]["classification"], "stable")
        self.assertEqual(res["tests"][skipped_id]["status"], "SKIPPED")
        # collect + normal + reversed only; no isolated/shuffle runs
        self.assertEqual(len(invocations), 3)

    def test_parametrized_nodeid_with_spaces(self):
        file_name = "tests/test_order.py"
        nid = f"{file_name}::test_x[a b]"

        def always_pass(_nid, _nodeids):
            return True, "PASSED"

        res = self._probe_result({"collected": ["test_x[a b]"], "status_fn": always_pass})
        self.assertEqual(res["nodeids"], [nid])
        self.assertEqual(res["tests"][nid]["classification"], "stable")


class OutsideMethodPythonTests(unittest.TestCase):
    SRC = (
        "from dataclasses import dataclass\n"
        "TIMEOUT = 30\n"
        "NAME = \"svc\"\n"
        "FLAG = True\n"
        "def f(x=5, flag=True, name=\"a\", opt=None):\n"
        "    return x\n"
        "class C:\n"
        "    LIMIT = 5\n"
        "    only: int\n"
        "@dataclass\n"
        "class D:\n"
        "    retries: int = 3\n"
    )

    def test_candidates_opt_in_and_mutants_compile(self):
        tree = ast.parse(self.SRC)
        lines = pm.body_lines(tree)
        default_cands = pm.candidates(tree, lines)
        self.assertTrue(all(op_name != "constant-flip" for _i, op_name, _l in default_cands))
        outside_lines = pm.outside_method_lines(tree)
        # TIMEOUT line, FLAG line, def f line, LIMIT line, retries line
        for needle in ("TIMEOUT = 30", "FLAG = True", "def f(", "LIMIT = 5", "retries: int = 3"):
            line_no = next(
                i for i, line in enumerate(self.SRC.splitlines(), 1) if needle in line
            )
            self.assertIn(line_no, outside_lines)
        # type-only annotation must not be targeted
        only_line = next(
            i for i, line in enumerate(self.SRC.splitlines(), 1) if "only: int" in line
        )
        self.assertNotIn(only_line, outside_lines)

        uncovered = pm.candidates(tree, lines, include_outside_method=True)
        self.assertTrue(all(op_name != "constant-flip" for _i, op_name, _l in uncovered))
        cands = pm.candidates(tree, lines | outside_lines, include_outside_method=True)
        const_cands = [c for c in cands if c[1] == "constant-flip"]
        self.assertGreaterEqual(len(const_cands), 6)
        for idx, op_name, _line in cands:
            mutated, _before, _after = pm.apply_mutant(tree, idx, op_name)
            ast.parse(mutated)
            self.assertTrue(mutated.strip())
        # check a concrete default + module constant mutation changed text
        mutated_srcs = [pm.apply_mutant(tree, idx, op_name)[0] for idx, op_name, _ in const_cands]
        self.assertTrue(any("FLAG = False" in src for src in mutated_srcs))
        self.assertTrue(any("x=0" in src for src in mutated_srcs))


class OutsideMethodCSharpTests(unittest.TestCase):
    SRC = (
        "namespace App;\n"
        "public class Config\n"
        "{\n"
        "    [Obsolete]\n"
        "    public static readonly int SkipAttr = 3;\n"
        "    public const int ConstVal = 4;\n"
        "    public static readonly int Limit = 5;\n"
        "    public static readonly string Name = \"app\";\n"
        "    public static readonly bool Enabled = true;\n"
        "    public static readonly byte Small = 5;\n"
        "    public static readonly uint Count = 7;\n"
        "    public int Retries { get; set; } = 7;\n"
        "    public string Label { get; init; } = \"x\";\n"
        "}\n"
    )

    def test_static_readonly_and_auto_property_ternary_schemata(self):
        instrumented, entries = cm.generate_cs_outside_method_schemata(self.SRC)
        self.assertEqual(len(entries), 5)
        entry_lines = {e["line"] for e in entries}
        lines = self.SRC.splitlines()
        limit_line = next(i for i, l in enumerate(lines, 1) if "Limit = 5" in l)
        skip_line = next(i for i, l in enumerate(lines, 1) if "SkipAttr = 3" in l)
        const_line = next(i for i, l in enumerate(lines, 1) if "ConstVal = 4" in l)
        self.assertIn(limit_line, entry_lines)
        self.assertNotIn(skip_line, entry_lines)
        self.assertNotIn(const_line, entry_lines)
        self.assertIn("__TestAuditCov.Slot == 1 ? 0 : 5", instrumented)
        self.assertIn("? false : true", instrumented)
        self.assertIn("public const int ConstVal = 4;", instrumented)
        self.assertIn("public static readonly int SkipAttr = 3;", instrumented)
        self.assertIn("public static readonly byte Small = 5;", instrumented)
        self.assertIn("public static readonly uint Count = 7;", instrumented)
        self.assertIn("class __TestAuditCov", instrumented)

    def test_sut_span_limits_lines(self):
        lines = self.SRC.splitlines()
        limit_line = next(i for i, l in enumerate(lines, 1) if "Limit = 5" in l)
        instrumented, entries = cm.generate_cs_outside_method_schemata(
            self.SRC, sut_span=[limit_line, limit_line]
        )
        self.assertEqual(len(entries), 1)
        self.assertIn("__TestAuditCov.Slot == 1 ? 0 : 5", instrumented)

    def test_multiline_and_pre_span_attributes_are_skipped(self):
        src = (
            "namespace App;\n"
            "public class Config\n"
            "{\n"
            "    [Obsolete(\n"
            "        \"x\"\n"
            "    )]\n"
            "    public static readonly int MultiAttr = 9;\n"
            "    public static readonly int AfterAttr = 11;\n"
            "    public static readonly int Ok = 13;\n"
            "}\n"
        )
        lines = src.splitlines()
        multi_line = next(i for i, l in enumerate(lines, 1) if "MultiAttr = 9" in l)
        after_line = next(i for i, l in enumerate(lines, 1) if "AfterAttr = 11" in l)
        ok_line = next(i for i, l in enumerate(lines, 1) if "Ok = 13" in l)
        instrumented, entries = cm.generate_cs_outside_method_schemata(src)
        entry_lines = {e["line"] for e in entries}
        self.assertNotIn(multi_line, entry_lines)
        self.assertIn(after_line, entry_lines)
        self.assertIn(ok_line, entry_lines)
        self.assertIn("public static readonly int MultiAttr = 9;", instrumented)
        _, span_entries = cm.generate_cs_outside_method_schemata(
            src, sut_span=[multi_line, multi_line]
        )
        self.assertEqual(span_entries, [])


class NegateConditionRiprTests(unittest.TestCase):
    def test_clamp_upper_and_controlled_nine_cases(self):
        cases = [
            (
                "discount_calc",
                "def apply_discount(price, pct):\n    if price >= 100:\n        return price - pct\n    return price\n",
                {"line": 2, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.apply_discount(100, 15),
                "unrevealed_oracle",
            ),
            (
                "tax_amount",
                "def total_with_tax(amount, rate):\n    return amount + amount * rate\n",
                {"line": 2, "op": "return-constant", "before": "amount + amount * rate", "after": "None"},
                lambda mod: mod.total_with_tax(50, 0.1),
                "unrevealed_oracle",
            ),
            (
                "clamp_upper",
                "def clamp(x, hi):\n    if x > hi:\n        return hi\n    return x\n",
                {"line": 2, "op": "negate-condition", "before": "x > hi", "after": "not (x > hi)"},
                lambda mod: mod.clamp(10, 5),
                "unrevealed_oracle",
            ),
            (
                "boundary_non_infected",
                "def tier(score):\n    if score >= 90:\n        return 'A'\n    return 'B'\n",
                {"line": 2, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.tier(50),
                "non_infected",
            ),
            (
                "bool_non_infected",
                "def gate(a, b):\n    if a and b:\n        return 1\n    return 0\n",
                {"line": 2, "op": "boolean-flip", "before": "and", "after": "or"},
                lambda mod: mod.gate(True, True),
                "non_infected",
            ),
            (
                "neg_non_infected",
                "def sign(x):\n    if x >= 0:\n        return 'pos'\n    return 'neg'\n",
                {"line": 2, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.sign(10),
                "non_infected",
            ),
            (
                "dead_local_flag",
                "def compute(x):\n    flag = x >= 0\n    return x * 2\n",
                {"line": 2, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.compute(0),
                "non_propagated",
            ),
            (
                "max_clamped_branch",
                "def bounded(x):\n    y = 10\n    if x >= 10:\n        y = x\n    return y\n",
                {"line": 3, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.bounded(10),
                "non_propagated",
            ),
            (
                "overwritten_temp",
                "def normalize(a):\n    tmp = a >= 5\n    tmp = True\n    return 1 if tmp else 0\n",
                {"line": 2, "op": "relational-flip", "before": ">=", "after": ">"},
                lambda mod: mod.normalize(5),
                "non_propagated",
            ),
        ]
        for name, src, site, factory, expected in cases:
            with self.subTest(case=name):
                res = rs.probe_python_ripr(src, factory, site)
                self.assertEqual(res["ripr_stage"], expected, msg=f"{name}: {res}")

    def test_elif_ifexp_and_short_circuit_safety(self):
        elif_src = (
            "def f(x):\n"
            "    if x < 0:\n"
            "        return -1\n"
            "    elif x == 0:\n"
            "        return 0\n"
            "    return 1\n"
        )
        res_elif = rs.probe_python_ripr(
            elif_src,
            lambda mod: mod.f(0),
            {"line": 4, "op": "negate-condition"},
        )
        self.assertEqual(res_elif["ripr_stage"], "unrevealed_oracle")
        self.assertTrue(res_elif["infected"])

        ifexp_src = "def pick(x):\n    return 10 if x > 0 else 20\n"
        res_ifexp = rs.probe_python_ripr(
            ifexp_src,
            lambda mod: mod.pick(5),
            {"line": 2, "op": "negate-condition"},
        )
        self.assertEqual(res_ifexp["ripr_stage"], "unrevealed_oracle")
        self.assertTrue(res_ifexp["infected"])

        sc_src = (
            "def safe_val(x):\n"
            "    if x is not None and x.val > 0:\n"
            "        return 1\n"
            "    return 0\n"
        )
        res_sc = rs.probe_python_ripr(
            sc_src,
            lambda mod: mod.safe_val(None),
            {"line": 2, "op": "negate-condition"},
        )
        self.assertEqual(res_sc["ripr_stage"], "unrevealed_oracle")
        self.assertTrue(res_sc["infected"])


if __name__ == "__main__":
    unittest.main()
