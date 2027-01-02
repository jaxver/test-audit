"""Tests for tools/static_guards.py (pre-commit static analysis guards)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "tools" / "static_guards.py"


def _run_guard(cwd: Path, files: list[Path]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *(str(f) for f in files)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def test_ta001_flags_id_in_persistent_cache_and_code_object_id_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad_tracer.py"
    bad.write_text(
        "class Tracer:\n"
        "    def __init__(self):\n"
        "        self.local_codes = set()\n"
        "        self.cache = {}\n"
        "        self.hits = set()\n"
        "    def on_start(self, code, lineno):\n"
        "        cid = id(code)\n"
        "        if cid not in self.local_codes:\n"
        "            self.local_codes.add(cid)\n"
        "        self.cache[id(code)] = True\n"
        "        key = (id(code), lineno)\n"
        "        self.hits.add(key)\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert res.stdout.count("TA001") >= 4


def test_ta001_allows_non_escaping_single_call_walk_helper(tmp_path: Path) -> None:
    good = tmp_path / "walk_helper.py"
    good.write_text(
        "def collect_unique(tree):\n"
        "    seen = set()\n"
        "    out = []\n"
        "    def _visit(items):\n"
        "        for item in items:\n"
        "            if id(item) not in seen:\n"
        "                seen.add(id(item))\n"
        "                out.append(item)\n"
        "    _visit(tree)\n"
        "    return out\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [good])
    assert res.returncode == 0, res.stdout + res.stderr


def test_ta001_flags_id_in_closure_cache(tmp_path: Path) -> None:
    bad = tmp_path / "bad_closure.py"
    bad.write_text(
        "def make_tracer():\n"
        "    retry_cache = {}\n"
        "    def check(code):\n"
        "        cid = id(code)\n"
        "        if cid in retry_cache:\n"
        "            return retry_cache[cid]\n"
        "        retry_cache[cid] = False\n"
        "        return False\n"
        "    return check\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA001" in res.stdout


def test_ta001_allows_ephemeral_local_walk_seen_set_and_object_keys(tmp_path: Path) -> None:
    good = tmp_path / "good_tracer.py"
    good.write_text(
        "class Tracer:\n"
        "    def __init__(self):\n"
        "        self.local_codes = set()\n"
        "        self.cache = {}\n"
        "    def on_start(self, code):\n"
        "        if code not in self.local_codes:\n"
        "            self.local_codes.add(code)\n"
        "        self.cache[code] = True\n"
        "\n"
        "def walk_ast(nodes):\n"
        "    seen = set()\n"
        "    out = []\n"
        "    for n in nodes:\n"
        "        if id(n) not in seen:\n"
        "            seen.add(id(n))\n"
        "            out.append(n)\n"
        "    return out\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [good])
    assert res.returncode == 0, res.stdout + res.stderr


def test_ta002_flags_private_hygiene_strings(tmp_path: Path) -> None:
    bad = tmp_path / "notes.md"
    # Construct forbidden literal dynamically so this test file itself stays clean.
    leak = "/ho" + "me/alice/project"
    bad.write_text(f"Run from {leak}\n", encoding="utf-8")
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA002" in res.stdout


def test_ta002_allows_clean_oss_docs(tmp_path: Path) -> None:
    good = tmp_path / "docs.md"
    good.write_text("Run `./target/release/test-audit gate --diff origin/main`\n", encoding="utf-8")
    res = _run_guard(tmp_path, [good])
    assert res.returncode == 0, res.stdout + res.stderr


def test_ta002_loads_local_git_info_hygiene_patterns(tmp_path: Path) -> None:
    git_info = tmp_path / ".git" / "info"
    git_info.mkdir(parents=True)
    (git_info / "hygiene-patterns").write_text("# local rules\ninternal-secret-host\n", encoding="utf-8")
    bad = tmp_path / "report.md"
    bad.write_text("Measured on internal-secret-host\n", encoding="utf-8")
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA002" in res.stdout


def test_ta003_flags_sites_first_in_runners(tmp_path: Path) -> None:
    runners = tmp_path / "src" / "runners"
    runners.mkdir(parents=True)
    bad = runners / "csharp.rs"
    bad.write_text(
        "fn has_ref(plan: &Plan) -> bool {\n"
        "    plan.sites.first().is_some()\n"
        "}\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA003" in res.stdout


def test_ta004_flags_fail_only_prefix_filter_in_gate_report(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir(parents=True)
    bad = src / "gate_report.rs"
    bad.write_text(
        'fn fmt(line: &str) -> bool {\n'
        '    line.starts_with("[FAIL] ASSERTION_WEAKENED ")\n'
        '}\n',
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA004" in res.stdout

    good = src / "gate_report.rs"
    good.write_text(
        'fn fmt(line: &str) -> bool {\n'
        '    line.starts_with("[FAIL] ASSERTION_WEAKENED ")\n'
        '        || line.starts_with("[WARN] ASSERTION_WEAKENED ")\n'
        '}\n',
        encoding="utf-8",
    )
    res_ok = _run_guard(tmp_path, [good])
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr


def test_ta005_flags_meta_path_hook_without_spec_from_file_location(tmp_path: Path) -> None:
    bad = tmp_path / "hook.py"
    bad.write_text(
        "import sys\n"
        "def install(finder):\n"
        "    sys.meta_path.insert(0, finder)\n",
        encoding="utf-8",
    )
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA005" in res.stdout

    good = tmp_path / "hook_ok.py"
    good.write_text(
        "import importlib.util, sys\n"
        "def install(finder, patched):\n"
        "    sys.meta_path.insert(0, finder)\n"
        "    importlib.util.spec_from_file_location = patched\n",
        encoding="utf-8",
    )
    res_ok = _run_guard(tmp_path, [good])
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr


def test_ta006_flags_invalid_yaml_workflow_scalar(tmp_path: Path) -> None:
    bad = tmp_path / "ci.yml"
    bad.write_text('steps:\n  - run: "$PWD/bin" gate --diff HEAD~1\n', encoding="utf-8")
    res = _run_guard(tmp_path, [bad])
    assert res.returncode == 1
    assert "TA006" in res.stdout

    good = tmp_path / "ci_ok.yml"
    good.write_text('steps:\n  - run: ./bin gate --diff HEAD~1\n', encoding="utf-8")
    res_ok = _run_guard(tmp_path, [good])
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
