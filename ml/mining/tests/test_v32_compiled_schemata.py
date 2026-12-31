"""Unit tests for v3.2 compiled-language catalog and Rust/C# schemata upgrades."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import catalog_v32_compiled as cat
import csharp_mutator as cm
import rust_mutator as rm
import rust_schemata as rs


class CatalogV32Tests(unittest.TestCase):
    def test_builtin_catalogs_count_and_zero_overlap_with_v2_manifest(self):
        blocked = cat.load_blocked_sets(manifest_path=cat.DEFAULT_MANIFEST_PATH)
        rust_cat = cat.build_catalog(cat.builtin_candidates("rust"), "rust", blocked)
        cs_cat = cat.build_catalog(cat.builtin_candidates("csharp"), "csharp", blocked)

        self.assertGreaterEqual(rust_cat["count"], 80)
        self.assertLessEqual(rust_cat["count"], 100)
        self.assertGreaterEqual(cs_cat["count"], 80)
        self.assertLessEqual(cs_cat["count"], 100)
        self.assertTrue(all(v == 0 for v in rust_cat["overlap_checks"].values()))
        self.assertTrue(all(v == 0 for v in cs_cat["overlap_checks"].values()))
        self.assertEqual(sum(rust_cat["fold_counts"].values()), rust_cat["count"])
        self.assertEqual(sum(cs_cat["fold_counts"].values()), cs_cat["count"])

    def test_owner_repo_name_and_sha256_blocked_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            bo_file = Path(tmp) / "blocked.txt"
            hashed_owner = hashlib.sha256(b"secretorg").hexdigest()
            bo_file.write_text(f"# comment\n{hashed_owner}\nBlockedPlainOrg\n", encoding="utf-8")

            eval_dir = Path(tmp) / "holdout_eval"
            eval_dir.mkdir()
            (eval_dir / "eval.json").write_text(
                json.dumps({"repos": ["EvalOrg/SharedWidget"]}), encoding="utf-8"
            )

            with mock.patch.dict(
                os.environ,
                {
                    "TEST_AUDIT_EXTRA_BLOCKED_OWNERS_FILE": str(bo_file),
                    "TEST_AUDIT_HOLDOUT_EVAL_DIR": str(eval_dir),
                },
                clear=False,
            ):
                blocked = cat.load_blocked_sets(manifest_path=None)

            cands = [
                {"repo_id": "SecretOrg/libfoo", "license": "MIT"},
                {"repo_id": "blockedplainorg/libbar", "license": "Apache-2.0"},
                {"repo_id": "evalorg/other", "license": "MIT"},
                {"repo_id": "DifferentOrg/sharedwidget", "license": "MIT"},
                {"repo_id": "CleanOrg/CleanLib", "license": "MIT"},
                {"repo_id": "CleanOrg/ProprietaryLib", "license": "GPL-3.0"},
            ]
            out = cat.build_catalog(cands, "rust", blocked)
            self.assertEqual([r["repo_id"] for r in out["repos"]], ["CleanOrg/CleanLib"])
            self.assertEqual(out["rejected_counts"]["blocked_owner_sha256"], 1)
            self.assertEqual(out["rejected_counts"]["blocked_owner"], 2)
            self.assertEqual(out["rejected_counts"]["blocked_repo_name"], 1)
            self.assertEqual(out["rejected_counts"]["non_permissive_license"], 1)

    def test_csharp_windows_and_ui_excluded(self):
        blocked = cat.BlockedSets()
        cands = [
            {"repo_id": "org1/MyApp.WinForms", "license": "MIT"},
            {"repo_id": "org2/LegacyNet48Lib", "license": "MIT"},
            {"repo_id": "org3/CoolDomainLib", "license": "MIT"},
        ]
        out = cat.build_catalog(cands, "csharp", blocked)
        self.assertEqual([r["repo_id"] for r in out["repos"]], ["org3/CoolDomainLib"])
        self.assertEqual(out["rejected_counts"]["windows_or_ui_excluded"], 2)

    def test_existing_pool_fold_preservation_and_deterministic_owner_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "climb_cv.jsonl"
            pool.write_text(
                "\n".join(
                    [
                        json.dumps({"repo_id": "ExistingOrg/RepoA", "fold": 3}),
                        json.dumps({"repo_id": "ExistingOrg/RepoB", "cv_fold": 4}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            existing_folds = cat.load_existing_pool_folds([pool])
            blocked = cat.BlockedSets()
            cands = [
                {"repo_id": "ExistingOrg/RepoA", "license": "MIT"},
                {"repo_id": "NewOrg/LibOne", "license": "Apache-2.0"},
                {"repo_id": "neworg/LibTwo", "license": "BSD-3-Clause"},
            ]
            out = cat.build_catalog(cands, "rust", blocked, existing_folds)
            by_id = {r["repo_id"]: r for r in out["repos"]}
            self.assertEqual(by_id["ExistingOrg/RepoA"]["fold"], 3)
            self.assertEqual(by_id["ExistingOrg/RepoA"]["fold_source"], "existing_pool")
            expected = int(hashlib.sha256(b"neworg").hexdigest(), 16) % 5
            self.assertEqual(by_id["NewOrg/LibOne"]["fold"], expected)
            self.assertEqual(by_id["neworg/LibTwo"]["fold"], expected)
            self.assertEqual(by_id["NewOrg/LibOne"]["fold_source"], "sha256_owner")
            self.assertEqual(out["preserved_existing_count"], 1)
            self.assertEqual(out["new_repo_count"], 2)


class RustSchemataUpgradeTests(unittest.TestCase):
    def test_cargo_no_run_and_direct_binary_cmd_construction(self):
        self.assertEqual(
            rs.build_cargo_no_run_cmd(),
            ["cargo", "test", "--no-run", "--message-format=json"],
        )
        self.assertEqual(
            rs.build_cargo_no_run_cmd(package_name="demo-core", lib_only=True),
            ["cargo", "test", "--lib", "-p", "demo-core", "--no-run", "--message-format=json"],
        )
        self.assertEqual(
            rs.build_rust_binary_test_cmd("/build/demo-abc123", "math::tests::adds"),
            ["/build/demo-abc123", "math::tests::adds", "--exact", "--nocapture"],
        )
        self.assertEqual(
            rs.build_rust_binary_test_cmd("/build/demo-abc123", "math::tests::adds", test_threads=1),
            ["/build/demo-abc123", "math::tests::adds", "--exact", "--nocapture", "--test-threads=1"],
        )

    def test_parse_compiler_json_extracts_test_binary(self):
        stdout = "\n".join(
            [
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "profile": {"test": True},
                        "executable": "/target/debug/deps/demo-1122",
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "profile": {"test": False},
                        "executable": "/target/debug/demo",
                    }
                ),
            ]
        )
        exes, failed, unmapped = rs.parse_compiler_json(stdout, "src/lib.rs", [])
        self.assertEqual(exes, ["/target/debug/deps/demo-1122"])
        self.assertEqual(failed, set())
        self.assertFalse(unmapped)

    def test_render_injects_cov_helper_and_pretrace_filters_unreached(self):
        src = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
        mutants = [
            {
                "file": "src/lib.rs",
                "function": {"span": {"start": {"line": 1, "column": 1}, "end": {"line": 3, "column": 2}}},
                "span": {"start": {"line": 2, "column": 7}, "end": {"line": 2, "column": 8}},
                "replacement": "-",
                "genre": "BinaryOperator",
            }
        ]
        rendered, arms, ineligible = rs.render_instrumented_file(src, mutants, inject_helper=True)
        self.assertEqual(ineligible, [])
        self.assertEqual(len(arms), 1)
        self.assertIn(rs.COV_HELPER_FN_NAME, rendered)
        self.assertIn(rs.COV_FILE_ENV_VAR, rendered)
        self.assertIn(f"crate::{rs.COV_HELPER_FN_NAME}(1);", rendered)

        with tempfile.TemporaryDirectory() as tmp:
            cov_file = Path(tmp) / "cov.txt"
            cov_file.write_text("1\n3\n1\n", encoding="utf-8")
            reached = rs.load_reached_site_ids(cov_file)
            self.assertEqual(reached, {1, 3})
            all_arms = [
                rs.ArmRange(1, 1, 2, {"id": 1}),
                rs.ArmRange(2, 3, 4, {"id": 2}),
                rs.ArmRange(3, 5, 6, {"id": 3}),
            ]
            kept, discarded = rs.filter_mutants_by_reachability(all_arms, reached)
            self.assertEqual([a.slot for a in kept], [1, 3])
            self.assertEqual(discarded, 1)

    def test_reachability_pretrace_invokes_binary_with_mutant_id_zero_and_cov_file(self):
        seen_calls: list[tuple[list[str], dict[str, str]]] = []

        def fake_run(cmd, cwd=None, env=None, **kwargs):
            seen_calls.append((list(cmd), dict(env or {})))
            cov_path = Path(env[rs.COV_FILE_ENV_VAR])
            cov_path.write_text("1\n" if "t1" in cmd[1] else "2\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="1 passed; 0 failed", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(rs.subprocess, "run", side_effect=fake_run):
                reached = rs.run_reachability_pretrace(
                    "/bin/demo_test", ["t1", "t2"], Path(tmp)
                )
        self.assertEqual(reached, {"t1": {1}, "t2": {2}})
        self.assertEqual(seen_calls[0][0], ["/bin/demo_test", "t1", "--exact", "--nocapture", "--test-threads=1"])
        self.assertEqual(seen_calls[0][1][rs.MUTANT_ENV_VAR], "0")
        self.assertIn(rs.COV_FILE_ENV_VAR, seen_calls[0][1])

    def test_kill_matrix_serialization_and_outcomes(self):
        self.assertEqual(rs.outcome_to_matrix_cell("MissedMutant", None), "SURVIVED")
        self.assertEqual(rs.outcome_to_matrix_cell("CaughtMutant", "A"), "ASSERT_KILL")
        self.assertEqual(rs.outcome_to_matrix_cell("CaughtMutant", "C"), "CRASH_OR_TIMEOUT")
        self.assertEqual(rs.outcome_to_matrix_cell("Timeout", "C"), "CRASH_OR_TIMEOUT")

        matrix = rs.build_kill_matrix(
            ["t1", "t2"],
            ["m_1", "m_2"],
            {("t1", "m_1"): "ASSERT_KILL", ("t1", "m_2"): "SURVIVED", ("t2", "m_2"): "CRASH_OR_TIMEOUT"},
            reached_by_test={"t1": {"m_1", "m_2"}, "t2": {"m_2"}},
            language="rust",
        )
        raw = rs.serialize_kill_matrix(matrix)
        parsed = json.loads(raw)
        self.assertEqual(parsed["counts"], {"SURVIVED": 1, "ASSERT_KILL": 1, "CRASH_OR_TIMEOUT": 1})
        self.assertEqual(parsed["unreached_cells"], 1)
        self.assertEqual(parsed["matrix"]["t1"]["m_1"], "ASSERT_KILL")
        self.assertNotIn("m_1", parsed["matrix"]["t2"])

    def test_rust_matrix_runner_compile_once_and_filters_unreached(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
            (repo / "src").mkdir()
            sut = repo / "src" / "lib.rs"
            orig_src = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
            sut.write_text(orig_src, encoding="utf-8")
            mutants = [
                {
                    "file": "src/lib.rs",
                    "function": {"span": {"start": {"line": 1, "column": 1}, "end": {"line": 3, "column": 2}}},
                    "span": {"start": {"line": 2, "column": 7}, "end": {"line": 2, "column": 8}},
                    "replacement": "-",
                    "genre": "BinaryOperator",
                }
            ]
            cargo_json = json.dumps(
                {"reason": "compiler-artifact", "profile": {"test": True}, "executable": "/bin/demo_tests"}
            )
            batch_calls: list[tuple[str, list[int]]] = []

            def fake_run_cargo(argv, repo_dir, **kwargs):
                return subprocess.CompletedProcess(argv, 0, stdout=cargo_json, stderr="")

            def fake_pretrace(test_bin, tests, repo_dir, **kwargs):
                return {"t_hit": {1}, "t_miss": set()}

            def fake_batch(test_bin, arms, test_selector, repo_dir, **kwargs):
                batch_calls.append((test_selector, [a.slot for a in arms]))
                return [rs.SchemataOutcome(arms[0].mutant, "CaughtMutant", "A", 0.01)]

            with (
                mock.patch.object(rs, "_run_cargo", side_effect=fake_run_cargo),
                mock.patch.object(rs, "_select_test_binary", return_value="/bin/demo_tests"),
                mock.patch.object(rs, "run_reachability_pretrace", side_effect=fake_pretrace),
                mock.patch.object(rs, "_run_slots_batch", side_effect=fake_batch),
            ):
                ok, matrix, note = rs.run_schemata_matrix_for_tests(
                    repo, "src/lib.rs", ["t_hit", "t_miss"], mutants
                )

            self.assertTrue(ok)
            self.assertEqual(note, "ok")
            self.assertEqual(batch_calls, [("t_hit", [1])])
            self.assertEqual(matrix["matrix"]["t_hit"]["m_1"], "ASSERT_KILL")
            self.assertEqual(matrix["matrix"]["t_miss"], {})
            self.assertEqual(matrix["unreached_cells"], 1)
            self.assertEqual(sut.read_text(encoding="utf-8"), orig_src)

    def test_rust_benign_equivalence_scrubber(self):
        self.assertEqual(
            rs.classify_benign_rust_mutant("Vec::new()", "Vec::with_capacity(16)"),
            "capacity_hint",
        )
        self.assertEqual(
            rs.classify_benign_rust_mutant("HashMap::with_capacity(n)", "HashMap::new()"),
            "capacity_hint",
        )
        self.assertEqual(
            rs.classify_benign_rust_mutant("String::with_capacity(64)", "String::new()"),
            "capacity_hint",
        )
        for macro in (
            "tracing::debug!(\"x={}\", x)",
            "tracing::trace!(\"tick\")",
            "tracing::info!(\"started\")",
            "log::debug!(\"x={}\", x)",
            "log::trace!(\"tick\")",
            "log::info!(\"started\")",
        ):
            self.assertEqual(rs.classify_benign_rust_mutant(macro, "()"), "logging_stmt")
        self.assertEqual(rs.classify_benign_rust_mutant('eprintln!("err")', "()"), "stdio_print")
        self.assertEqual(rs.classify_benign_rust_mutant('println!("ok")', "()"), "stdio_print")
        self.assertIsNone(rs.classify_benign_rust_mutant("a + b", "a - b"))
        self.assertIsNone(
            rs.classify_benign_rust_mutant(
                "",
                "a - b",
                line_text='println!("sum"); let z = a + b;',
            )
        )

        # Verify parse_schemata_outcomes tags benign_tag without breaking counts
        out = rs.SchemataOutcome(
            {
                "file": "src/lib.rs",
                "span": {"start": {"line": 10, "column": 1}, "end": {"line": 10, "column": 12}},
                "genre": "Expr",
                "replacement": "Vec::with_capacity(8)",
            },
            "MissedMutant",
            None,
            0.01,
        )
        _label, _reason, stats = rm.parse_schemata_outcomes([out], 0)
        self.assertEqual(stats["all_mutant_outcomes"][0]["benign_tag"], "capacity_hint")


class CSharpSchemataUpgradeTests(unittest.TestCase):
    def test_cov_helper_supports_slot_zero_and_env_var(self):
        self.assertIn("TESTAUDIT_COV_FILE", cm.COV_HELPER_CS)
        self.assertIn("Slot == -1 || Slot == 0", cm.COV_HELPER_CS)
        self.assertIn("HitSite", cm.COV_HELPER_CS)

    def test_release_build_vstest_cmd_and_assembly_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "Demo.Tests"
            dll_dir = proj_dir / "bin" / "Release" / "net8.0"
            dll_dir.mkdir(parents=True)
            proj = proj_dir / "Demo.Tests.csproj"
            proj.write_text("<Project />", encoding="utf-8")
            dll = dll_dir / "Demo.Tests.dll"
            dll.write_bytes(b"")

            bcmd = cm.build_cs_release_build_cmd(proj, tfm="net8.0")
            self.assertEqual(bcmd[:6], ["dotnet", "build", str(proj), "-f", "net8.0", "-c"])
            self.assertIn("Release", bcmd)
            self.assertIn("--nologo", bcmd)
            for flag in cm.MSBUILD_FAST_FLAGS:
                self.assertIn(flag, bcmd)

            resolved = cm.resolve_cs_test_assembly(proj, tfm="net8.0", configuration="Release")
            self.assertEqual(resolved, dll)

            vcmd = cm.build_cs_vstest_cmd(dll, ["Ns.Tests.A", "Ns.Tests.B"])
            self.assertEqual(
                vcmd,
                ["dotnet", "vstest", str(dll), "/Tests:Ns.Tests.A,Ns.Tests.B"],
            )
            self.assertNotIn("--build", vcmd)

    def test_reachability_filter_and_vstest_output_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cov_file = Path(tmp) / "cov.txt"
            cov_file.write_text("12\n25\n12\n", encoding="utf-8")
            reached = cm.load_cs_reached_lines(cov_file)
            self.assertEqual(reached, {12, 25})
            entries = [{"line": 12, "slot": 1}, {"line": 19, "slot": 2}, {"line": 25, "slot": 3}]
            kept, discarded = cm.filter_cs_entries_by_reachability(entries, reached)
            self.assertEqual([e["slot"] for e in kept], [1, 3])
            self.assertEqual(discarded, 1)

        output = (
            "Passed Ns.Tests.T1 [1 ms]\n"
            "Failed Ns.Tests.T2 [3 ms]\n"
            "  Assert.Equal() Failure: Expected: 5 Actual: 4\n"
            "Failed Ns.Tests.T3 [2 ms]\n"
            "  System.NullReferenceException: Object reference not set\n"
        )
        parsed = cm.parse_vstest_per_test_outcomes(
            output, ["Ns.Tests.T1", "Ns.Tests.T2", "Ns.Tests.T3"], returncode=1
        )
        self.assertEqual(
            parsed,
            {
                "Ns.Tests.T1": "SURVIVED",
                "Ns.Tests.T2": "ASSERT_KILL",
                "Ns.Tests.T3": "CRASH_OR_TIMEOUT",
            },
        )

    def test_cs_matrix_runner_compile_once_pretrace_and_vstest_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            proj_dir = repo / "Demo.Tests"
            dll_dir = proj_dir / "bin" / "Release" / "net8.0"
            dll_dir.mkdir(parents=True)
            proj = proj_dir / "Demo.Tests.csproj"
            proj.write_text("<Project />", encoding="utf-8")
            dll = dll_dir / "Demo.Tests.dll"
            dll.write_bytes(b"")
            sut = repo / "Calc.cs"
            orig = "class Calc {\n    int Add(int a, int b) {\n        return a == b ? 1 : 2;\n    }\n}\n"
            sut.write_text(orig, encoding="utf-8")
            mutants = cm.generate_cs_mutants(orig, [2, 4])

            calls: list[tuple[list[str], dict[str, str]]] = []

            def fake_dotnet(cmd, cwd, timeout_sec=120, extra_env=None):
                env = dict(extra_env or {})
                calls.append((list(cmd), env))
                if cmd[:2] == ["dotnet", "build"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Build succeeded", stderr="")
                if env.get(cm.MUTANT_ENV_VAR) == "0" and cm.COV_FILE_ENV_VAR in env:
                    cov_p = Path(env[cm.COV_FILE_ENV_VAR])
                    if "T1" in cmd[3]:
                        cov_p.write_text("3\n", encoding="utf-8")
                    else:
                        cov_p.write_text("", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="Passed Ns.T", stderr="")
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="Failed Ns.T1 [1 ms]\n  Assert.Equal() Failure\n",
                    stderr="",
                )

            with mock.patch.object(cm, "_run_dotnet", side_effect=fake_dotnet):
                ok, matrix, note = cm.run_cs_schemata_matrix_for_tests(
                    repo, proj, sut, ["Ns.T1", "Ns.T2"], mutants, tfm="net8.0"
                )

            self.assertTrue(ok)
            self.assertEqual(note, "ok")
            build_calls = [c for c, _ in calls if c[:2] == ["dotnet", "build"]]
            self.assertEqual(len(build_calls), 1)
            self.assertIn("Release", build_calls[0])
            probe_calls = [(c, e) for c, e in calls if c[:2] == ["dotnet", "vstest"] and cm.COV_FILE_ENV_VAR not in e]
            self.assertTrue(len(probe_calls) >= 1)
            # Only T1 reached line 3; T2 must never be probed for it.
            for cmd, _env in probe_calls:
                self.assertEqual(cmd[3], "/Tests:Ns.T1")
            serialized = json.loads(cm.serialize_cs_kill_matrix(matrix))
            self.assertEqual(serialized["language"], "csharp")
            self.assertEqual(serialized["matrix"]["Ns.T2"], {})
            self.assertGreater(serialized["counts"]["ASSERT_KILL"], 0)
            self.assertEqual(sut.read_text(encoding="utf-8"), orig)

    def test_csharp_benign_equivalence_scrubber(self):
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                "var xs = new List<int>(16);",
                "var xs = new List<int>();",
            ),
            "capacity_hint",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                "var map = new Dictionary<string, int>(cap);",
                "var map = new Dictionary<string, int>();",
            ),
            "capacity_hint",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                "var sb = new StringBuilder(128);",
                "var sb = new StringBuilder();",
            ),
            "capacity_hint",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                '_logger.LogInformation("done {Id}", id);',
                "/* deleted */",
            ),
            "logging_stmt",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                'ILogger.LogDebug("dbg");',
                "/* deleted */",
            ),
            "logging_stmt",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                "return await FooAsync().ConfigureAwait(false);",
                "return await FooAsync();",
            ),
            "configure_await",
        )
        self.assertEqual(
            cm.classify_benign_csharp_mutant(
                "return await FooAsync().ConfigureAwait(false);",
                "return await FooAsync().ConfigureAwait(true);",
            ),
            "configure_await",
        )
        # Unrelated behavioral mutation on the same line must NOT be scrubbed.
        self.assertIsNone(
            cm.classify_benign_csharp_mutant(
                "if (a == b) await FooAsync().ConfigureAwait(false);",
                "if (a != b) await FooAsync().ConfigureAwait(false);",
            )
        )
        self.assertIsNone(
            cm.classify_benign_csharp_mutant("return a + b;", "return a - b;")
        )

    def test_const_and_case_and_optional_param_skipped(self):
        src = (
            "class C {\n"
            '    public const string ReadyLine = "ok";\n'
            "    internal const int Buf = 4096;\n"
            "    void F(int x = 10)\n"
            "    {\n"
            "        switch (x) {\n"
            "            case 10: break;\n"
            "            default: break;\n"
            "        }\n"
            "    }\n"
            "}\n"
        )
        muts = cm.generate_cs_mutants(src, [1, 12])
        self.assertEqual(muts, [])
        _sch, entries = cm.generate_cs_schemata(src, muts)
        self.assertEqual(entries, [])

    def test_typed_local_uses_branch_b_and_continuation_not_wrapped(self):
        src = (
            "class C {\n"
            "    string M(int x) {\n"
            "        string[] lines = x > 0 ? a : b;\n"
            "        return lines[0];\n"
            "    }\n"
            "    int Arrow(int a, int b) =>\n"
            "        Call(a, b);\n"
            "}\n"
        )
        muts = cm.generate_cs_mutants(src, [2, 7])
        sch, entries = cm.generate_cs_schemata(src, muts)
        self.assertTrue(any(e["line"] == 3 for e in entries))
        self.assertIn("__TestAuditCov.HitVal(3,", sch)
        self.assertNotIn("if (__TestAuditCov.Slot", sch.splitlines()[2])
        # Line 7 follows "=>" continuation and must NEVER be wrapped in Branch C if/else.
        self.assertFalse(any(e["line"] == 7 for e in entries))

    def test_expr_bodied_switch_arm_and_is_not_null(self):
        src = (
            "class C {\n"
            "    public int Count => a + b;\n"
            "    void CopyTo(int[] dst) => _v.CopyTo(dst, 0);\n"
            "    bool Check(object? o) => o is not null;\n"
            "    int Pick(int x) => x switch {\n"
            "        1 => 10,\n"
            "        _ => 0,\n"
            "    };\n"
            "}\n"
        )
        muts = cm.generate_cs_mutants(src, [1, 8])
        sch, entries = cm.generate_cs_schemata(src, muts)
        lines_hit = {e["line"] for e in entries}
        self.assertIn(2, lines_hit)
        self.assertIn(3, lines_hit)
        self.assertIn(4, lines_hit)
        self.assertIn(6, lines_hit)
        self.assertIn("__TestAuditCov.HitVal(2,", sch)
        self.assertIn("__TestAuditCov.Hit(3);", sch)
        self.assertIn("o is null", sch)
        self.assertIn("__TestAuditCov.HitVal(6,", sch)
        self.assertNotIn("void CopyTo(int[] dst) =>", sch)

    def test_resolve_assembly_from_stdout_and_msbuild_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_dir = root / "tests" / "Foo.Test"
            proj_dir.mkdir(parents=True)
            proj = proj_dir / "Foo.Test.roslyn5.0.csproj"
            proj.write_text("<Project />", encoding="utf-8")
            art_dir = root / "artifacts" / "bin" / "Foo.Test.roslyn5.0" / "release"
            art_dir.mkdir(parents=True)
            art_dll = art_dir / "Foo.Test.dll"
            art_dll.write_bytes(b"")
            dep_dll = root / "artifacts" / "bin" / "Foo" / "release" / "Foo.dll"
            dep_dll.parent.mkdir(parents=True)
            dep_dll.write_bytes(b"")

            stdout = f"  Foo -> {dep_dll}\n  Foo.Test.roslyn5.0 -> {art_dll}\n"
            resolved = cm.resolve_cs_test_assembly(proj, build_stdout=stdout)
            self.assertEqual(resolved, art_dll)

            def fake_msbuild(cmd, cwd, timeout_sec=120, extra_env=None):
                self.assertIn("-getProperty:TargetPath", cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{art_dll}\n", stderr="")

            with mock.patch.object(cm, "_run_dotnet", side_effect=fake_msbuild):
                resolved_fb = cm.resolve_cs_test_assembly(proj, build_stdout="", cwd=root)
            self.assertEqual(resolved_fb, art_dll)


if __name__ == "__main__":
    unittest.main()
