"""Behavioral unit tests for the test-audit static validation suite.

Every historical bug class covered by ``tools/validators/`` has both a positive
regression test (reproducing the bug shape -> FAIL) and a negative test (fixed
code or valid exemption -> PASS).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from tools.validators import (
    check_assert_weakening,
    check_commit_message,
    check_file_hygiene,
    check_fix_has_test,
    check_oss_hygiene,
    check_python_invariants,
    check_repo_contracts,
    check_rust_invariants,
    check_workflow_gates,
)
from tools.validators._baseline import compare_baseline, load_baseline, write_baseline
from tools.validators.failure_format import ToolError


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    return repo


def _commit(repo: Path, rel_path: str, content: str, message: str) -> None:
    full = repo / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")
    _git(repo, "add", rel_path)
    _git(repo, "commit", "-q", "-m", message)


class TestPythonInvariants:
    def test_id_cache_key_caught_and_node_key_passes(self) -> None:
        bad = (
            "class Scanner:\n"
            "    def run(self, fn):\n"
            "        cached = self._summaries.get(id(fn))\n"
            "        self._summaries[id(fn)] = cached\n"
        )
        findings = check_python_invariants.scan_source(bad, "testaudit.py")
        ids = [f.rule_id for f in findings]
        assert ids.count("py-id-cache-key") == 2

        good = (
            "class Scanner:\n"
            "    def run(self, fn):\n"
            "        cached = self._summaries.get(fn)\n"
            "        self._summaries[fn] = cached\n"
        )
        assert check_python_invariants.scan_source(good, "testaudit.py") == []

    def test_silent_io_skip_in_core_scanner(self) -> None:
        bad = (
            "def read_src(p):\n"
            "    try:\n"
            "        return p.read_text()\n"
            "    except OSError:\n"
            "        return ''\n"
        )
        findings = check_python_invariants.scan_source(bad, "testaudit.py")
        assert [f.rule_id for f in findings] == ["py-silent-io-skip"]

        good = (
            "def read_src(p):\n"
            "    return p.read_text()\n"
        )
        assert check_python_invariants.scan_source(good, "testaudit.py") == []

    def test_torch_fp16_train_autocast_requires_bf16_guard(self) -> None:
        bad = (
            "import torch\n"
            "def _autocast(device):\n"
            "    return torch.autocast(device_type='cuda', dtype=torch.float16)\n"
        )
        findings = check_python_invariants.scan_source(bad, "ml/v32/train_student_v32.py")
        assert [f.rule_id for f in findings] == ["py-torch-fp16-train-autocast"]

        good = (
            "import torch\n"
            "def _autocast(device, for_train=False):\n"
            "    if for_train and torch.cuda.is_bf16_supported():\n"
            "        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)\n"
            "    return torch.autocast(device_type='cuda', dtype=torch.float16)\n"
        )
        assert check_python_invariants.scan_source(good, "ml/v32/train_student_v32.py") == []

    def test_swallowed_error_and_exemptions(self) -> None:
        bad = "try:\n    work()\nexcept Exception:\n    pass\n"
        assert [f.rule_id for f in check_python_invariants.scan_source(bad, "ml/mod.py")] == ["py-swallowed-error"]

        exempt = "try:\n    work()\nexcept Exception:  # swallow: exempt optional telemetry\n    pass\n"
        assert check_python_invariants.scan_source(exempt, "ml/mod.py") == []

        empty_reason = "try:\n    work()\nexcept Exception:  # swallow: exempt\n    pass\n"
        assert [f.rule_id for f in check_python_invariants.scan_source(empty_reason, "ml/mod.py")] == [
            "py-empty-exempt-reason"
        ]

    def test_subprocess_timeout_and_guarded_noqa(self) -> None:
        bad = (
            "import subprocess\n"
            "subprocess.run(['git', 'status'], check=True)\n"
            "x = 1  # noqa: BLE001\n"
            "s = '# noqa: BLE001'\n"
        )
        findings = check_python_invariants.scan_source(bad, "ml/mod.py")
        assert sorted(f.rule_id for f in findings) == ["py-guarded-noqa", "py-subprocess-timeout"]

        good = (
            "import subprocess\n"
            "subprocess.run(['git', 'status'], check=True, timeout=30)\n"
            "subprocess.run(['git', 'status'], **opts)\n"
            "subprocess.run(['git', 'status'])  # timeout: exempt interactive shell\n"
        )
        assert check_python_invariants.scan_source(good, "ml/mod.py") == []

    def test_shrink_only_baseline_ratchet(self, tmp_path: Path) -> None:
        bl_path = tmp_path / "baseline.json"
        write_baseline(bl_path, Counter({("py-swallowed-error", "ml/a.py"): 2}), allow_growth=True)
        loaded = load_baseline(bl_path)
        assert loaded == {("py-swallowed-error", "ml/a.py"): 2}

        with pytest.raises(ToolError):
            write_baseline(bl_path, Counter({("py-swallowed-error", "ml/a.py"): 3}), allow_growth=False)

        stale = compare_baseline(
            "python-invariants",
            Counter({("py-swallowed-error", "ml/a.py"): 1}),
            {},
            loaded,
            baseline_rel="baseline.json",
            lock_in_cmd="re-run --write-baseline",
        )
        assert len(stale) == 1
        assert "STALE" in stale[0].message


class TestRustInvariants:
    def test_unsafe_str_slice_caught_and_char_safe_passes(self) -> None:
        bad = "fn f(code: &str, i: usize) {\n    let tail = &code[(i + 2).min(code.len())..(i + 90).min(code.len())];\n}\n"
        found = check_rust_invariants.scan_rust_file(bad, "src/diff.rs")
        assert len(found) == 1
        assert "rs-unsafe-str-slice" in found[0].message

        good = "fn f(code: &str, i: usize) {\n    let tail: String = code.get(i..).unwrap_or(\"\").chars().take(90).collect();\n}\n"
        assert check_rust_invariants.scan_rust_file(good, "src/diff.rs") == []

    def test_line_index_rescan_caught(self) -> None:
        bad = "fn line_index(src: &str, byte: usize) -> usize { src.as_bytes()[..byte].iter().filter(|&&b| b == b'\\n').count() }\n"
        found = check_rust_invariants.scan_rust_file(bad, "src/dump/fields.rs")
        assert any("rs-line-index-rescan" in f.message for f in found)

    def test_raw_model_bundle_alias_caught_in_main(self) -> None:
        lines = [
            "fn run() {",
            "    let mut resolved_model_bundle: Option<PathBuf> = None;",
            "    let m = match (&args.model_bundle, args.model_tier) {",
            "        _ => None,",
            "    };",
            *["    let _pad = 0;" for _ in range(30)],
            "    let langs = args.model_bundle.as_deref();",
            "}",
        ]
        found = check_rust_invariants.scan_rust_file("\n".join(lines) + "\n", "src/main.rs")
        assert len(found) == 1
        assert "rs-raw-model-bundle-alias" in found[0].message

    def test_silent_read_skip_and_cycle_guard(self) -> None:
        bad_read = "fn load(p: &Path) -> String { std::fs::read_to_string(p).unwrap_or_default() }\n"
        found = check_rust_invariants.scan_rust_file(bad_read, "src/discover.rs")
        assert any("rs-silent-read-skip" in f.message for f in found)

        bad_cycle = "fn mutated_fields_for_var(lang: Lang, n: Node, var: &str) {\n    mutated_fields_for_var(lang, n, var);\n}\n"
        found_cycle = check_rust_invariants.scan_rust_file(bad_cycle, "src/dump/fields.rs")
        assert any("rs-cycle-guard-missing" in f.message for f in found_cycle)

        good_cycle = "fn mutated_fields_for_var(lang: Lang, n: Node, var: &str) {\n    static ACTIVE_VARS: usize = 0;\n}\n"
        assert check_rust_invariants.scan_rust_file(good_cycle, "src/dump/fields.rs") == []


class TestRepoContracts:
    def test_conformance_sha256_detects_untracked_and_mismatch(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path)
        _commit(repo, "conformance/cases/c1/case.json", "{}\n", "test: add fixture")
        digest = hashlib.sha256(b"{}\n").hexdigest()
        _commit(repo, "conformance/SHA256SUMS", f"{digest}  conformance/cases/c1/case.json\n", "test: add sums")
        entries, failures = check_repo_contracts.check_conformance_sums(repo)
        assert entries == 1
        assert failures == []

        # Tamper with fixture -> mismatch
        (repo / "conformance/cases/c1/case.json").write_text('{"x": 1}\n', encoding="utf-8")
        _, mismatch = check_repo_contracts.check_conformance_sums(repo)
        assert any("digest mismatch" in f.message for f in mismatch)

        # Untracked fixture in SHA256SUMS -> fails
        untracked = repo / "conformance/cases/c1/untracked.py"
        untracked.write_text("x = 1\n", encoding="utf-8")
        u_digest = hashlib.sha256(b"x = 1\n").hexdigest()
        c_digest = hashlib.sha256(b'{"x": 1}\n').hexdigest()
        (repo / "conformance/SHA256SUMS").write_text(
            f"{c_digest}  conformance/cases/c1/case.json\n"
            f"{u_digest}  conformance/cases/c1/untracked.py\n",
            encoding="utf-8",
        )
        _, untracked_fail = check_repo_contracts.check_conformance_sums(repo)
        assert any("not tracked by git" in f.message for f in untracked_fail)

    def test_model_bundle_schema_catches_tau_block_and_cascade_errors(self, tmp_path: Path) -> None:
        models = tmp_path / "models"
        models.mkdir()
        (models / "v32_cascade_config.json").write_text(
            json.dumps({"tau_route_audit": 0.60, "tau_route_block": 0.40}), encoding="utf-8"
        )
        (models / "direct_v32_mono_lang_bundle.json").write_text(
            json.dumps({
                "schema_version": "v3.2",
                "feature_names": ["f0", "f1"],
                "models": {"python": {"trees": [{"split_indices": [5]}]}},
                "tau_by_language": {"python": {"tau_block": 0.85, "tau_audit": 0.3}},
            }),
            encoding="utf-8",
        )
        count, failures = check_repo_contracts.check_model_bundles(tmp_path)
        assert count == 2
        messages = "\n".join(f.message for f in failures)
        assert "invalid cascade cutoffs" in messages
        assert "feature index 5 >= 2" in messages
        assert "tau_block=0.85 (< 1.0)" in messages

    def test_package_metadata_detects_version_drift(self, tmp_path: Path) -> None:
        (tmp_path / "Cargo.toml").write_text('[package]\nname = "test-audit"\nversion = "0.1.0"\n', encoding="utf-8")
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "test-audit"\nversion = "0.2.0"\n', encoding="utf-8")
        _, failures = check_repo_contracts.check_package_metadata(tmp_path)
        assert len(failures) == 1
        assert "version" in failures[0].message


class TestOssHygiene:
    def test_local_path_secret_tmp_and_denylist(self, tmp_path: Path) -> None:
        local_prefix = "/" + "home" + "/alice/project"
        token_val = "live_" + "9876543210abcdef123456"
        content = (
            f'ROOT = "{local_prefix}"\n'
            f'API_KEY = "{token_val}"\n'
            'OUT = "/tmp/leaked_output.json"\n'
            'SAFE = "test_placeholder_1234567890"\n'
        )
        deny = [check_oss_hygiene.re.compile(r"secret_internal_codename", check_oss_hygiene.re.IGNORECASE)]
        strict, ratchet = check_oss_hygiene.scan_text(
            content + "x = 'secret_internal_codename'\n",
            "ml/script.py",
            denylist=deny,
        )
        strict_msgs = "\n".join(f.message for f in strict)
        assert "oss-local-path" in strict_msgs
        assert "oss-secret" in strict_msgs
        assert "oss-local-denylist" in strict_msgs
        assert [r[0] for r in ratchet] == ["oss-tmp-default"]

        # Rust #[cfg(test)] /tmp/ fixture is ignored
        rs_test = "#[cfg(test)]\nmod tests {\n    const P: &str = \"/tmp/x\";\n}\n"
        rs_strict, rs_ratchet = check_oss_hygiene.scan_text(rs_test, "src/dump/mod.rs")
        assert rs_strict == []
        assert rs_ratchet == []


class TestWorkflowAndFileHygiene:
    def test_workflow_gates_catches_all_bypass_patterns(self) -> None:
        bad_wf = (
            "on:\n"
            "  push:\n"
            "    paths:\n"
            "      - 'src/*'\n"
            "jobs:\n"
            "  ci:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - uses: actions/checkout@main\n"
            "      - name: Run lint\n"
            "        if: always()\n"
            "        continue-on-error: true\n"
            "        run: ruff check . || true\n"
            "      - name: Run pytest\n"
            "        run: |\n"
            "          echo skipping && exit 0\n"
            "          pytest -q tests | tee out.log\n"
            "      - name: Run pytest again\n"
            "        run: pytest -q tests\n"
        )
        jobs, findings = check_workflow_gates.scan_workflow(bad_wf, ".github/workflows/bad.yml")
        assert jobs == 1
        rules = {f.rule_id for f in findings}
        assert rules == {
            "paths-single-star",
            "uses-floating-branch",
            "always-validation",
            "continue-on-error-validation",
            "or-true-validation",
            "skip-exit-zero",
            "pipe-exit-mask",
            "duplicate-test-run",
        }

    def test_file_hygiene_catches_invalid_json_toml_crlf_and_conflict(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"x": NaN}\n', encoding="utf-8")
        assert any("invalid-json" in f.message for f in check_file_hygiene.scan_file(bad_json, "bad.json"))

        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("a = [1, 2\n", encoding="utf-8")
        assert any("invalid-toml" in f.message for f in check_file_hygiene.scan_file(bad_toml, "bad.toml"))

        crlf = tmp_path / "win.py"
        crlf.write_bytes(b"x = 1\r\n<<<<<<< HEAD\r\ny = 2\r\n")
        msgs = "\n".join(f.message for f in check_file_hygiene.scan_file(crlf, "win.py"))
        assert "mixed-line-ending" in msgs
        assert "merge-conflict" in msgs


class TestCommitAndDiffGuards:
    def test_commit_message_validation(self) -> None:
        assert check_commit_message.validate_subject("fix(validators): catch id() cache reuse") is None
        assert check_commit_message.validate_subject("Merge branch 'main' into feat/x") is None
        assert check_commit_message.validate_subject("Revert \"feat: foo\"") is None
        assert check_commit_message.validate_subject("wip stuff") is not None
        assert check_commit_message.validate_subject("fix: " + "a" * 100) is not None

    def test_assert_weakening_and_trailer_exemption(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path)
        _commit(
            repo,
            "tests/test_sample.py",
            "TIMEOUT_S = 10\ndef test_a():\n    assert result == 42\n    assert len(items) == 3\n",
            "test: initial assertions",
        )
        _commit(
            repo,
            "tests/test_sample.py",
            "TIMEOUT_S = 60\ndef test_a():\n    assert result is not None\n",
            "test: weaken assertion and raise timeout",
        )
        failures = check_assert_weakening.check_range(repo, "HEAD~1..HEAD")
        msgs = "\n".join(f.message for f in failures)
        assert "W1:" in msgs
        assert "W2:" in msgs
        assert "W3:" in msgs

        # Trailer exempts an explicitly justified weakening
        _commit(
            repo,
            "tests/test_sample.py",
            "TIMEOUT_S = 120\ndef test_a():\n    assert result\n",
            "test: relax check\n\nAssert-Weakened: upstream nondeterministic latency budget",
        )
        assert check_assert_weakening.check_range(repo, "HEAD~1..HEAD") == []

    def test_fix_has_test_detects_untested_fix_and_accepts_rust_inline_test(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path)
        _commit(repo, "src/lib.rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }\n", "feat: initial")
        _commit(repo, "src/lib.rs", "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }\n", "fix(core): avoid overflow")
        commits = check_fix_has_test.load_commits(repo, "HEAD~1..HEAD")
        failures = check_fix_has_test.find_failures(commits, root=repo)
        assert len(failures) == 1

        # Adding an inline Rust #[test] satisfies the gate
        _commit(
            repo,
            "src/lib.rs",
            "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }\n#[cfg(test)]\nmod t {\n    #[test]\n    fn checks_add() { assert_eq!(super::add(1, 2), 3); }\n}\n",
            "fix(core): add regression test",
        )
        commits2 = check_fix_has_test.load_commits(repo, "HEAD~1..HEAD")
        assert check_fix_has_test.find_failures(commits2, root=repo) == []

        # Test-Exempt trailer satisfies the gate
        _commit(
            repo,
            "src/lib.rs",
            "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n",
            "fix(core): adjust wrap\n\nTest-Exempt: covered by conformance suite",
        )
        commits3 = check_fix_has_test.load_commits(repo, "HEAD~1..HEAD")
        assert check_fix_has_test.find_failures(commits3, root=repo) == []
