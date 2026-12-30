"""Unit tests for the test-smell ratchet: one inline snippet per rule and per false-positive class."""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from testaudit import BASELINE, Scanner, main


def write(root: Path, rel: str, body: str) -> str:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return rel


def rules(root: Path, rel: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for finding in Scanner(root).scan_file(rel):
        found.setdefault(finding.test.split("::")[-1], set()).add(finding.rule)
    return found


def py(root: Path, body: str, rel: str = "pkg/tests/test_sample.py") -> dict[str, set[str]]:
    return rules(root, write(root, rel, body))


def cs(root: Path, body: str, rel: str = "App.Tests/SampleTests.cs") -> dict[str, set[str]]:
    return rules(root, write(root, rel, body))


def test_python_test_without_assertion_is_flagged(tmp_path):
    found = py(tmp_path, """
        def test_nothing():
            compute(1)
    """)
    assert found == {"test_nothing": {"py-no-assert"}}


def test_python_plain_assert_is_clean(tmp_path):
    assert py(tmp_path, """
        def test_value():
            assert compute(1) == 2
    """) == {}


@pytest.mark.parametrize(
    "helper",
    [
        "def _assert_twin(a, b):\n    assert a == b\n",
        "def _refused(fn):\n    with pytest.raises(ValueError):\n        fn()\n",
        "def _roundtrip(x):\n    _check(x)\n\ndef _check(x):\n    pytest.fail('bad')\n",
    ],
)
def test_python_same_file_helper_assertions_count(tmp_path, helper):
    name = helper.split("(")[0].removeprefix("def ")
    found = py(tmp_path, f"import pytest\n\n{helper}\n\ndef test_uses_helper():\n    {name}(compute)\n")
    assert found == {}


def test_python_conftest_helper_assertions_count(tmp_path):
    write(tmp_path, "pkg/conftest.py", """
        def expect_error(fn, code):
            try:
                fn()
            except Exception as exc:
                assert exc.code == code
    """)
    assert py(tmp_path, """
        def test_uses_conftest_helper():
            expect_error(lambda: run(), "E1")
    """) == {}


def test_python_imported_helper_assertions_count(tmp_path):
    write(tmp_path, "pkg/tests/helpers.py", """
        def check_round_trip(value):
            assert decode(encode(value)) == value
    """)
    assert py(tmp_path, """
        from pkg.tests.helpers import check_round_trip

        def test_uses_imported_helper():
            check_round_trip({"a": 1})
    """) == {}


def test_python_fixture_returning_an_asserting_function_counts(tmp_path):
    write(tmp_path, "pkg/conftest.py", """
        import pytest

        @pytest.fixture
        def assert_stored():
            def check(value):
                assert value in STORE
            return check
    """)
    assert py(tmp_path, """
        def test_uses_fixture(assert_stored):
            assert_stored(3)
    """) == {}


@pytest.mark.parametrize(
    "body",
    [
        "    self.assertEqual(compute(), 2)\n",
        "    if broken():\n        pytest.fail('never')\n",
        "    try:\n        compute()\n    except ValueError:\n        pass\n    else:\n        raise AssertionError('no error')\n",
        "    hook = Mock(side_effect=AssertionError)\n    compute(hook)\n",
    ],
)
def test_python_other_assertion_forms_count(tmp_path, body):
    source = "import pytest\nfrom unittest.mock import Mock\n\nclass TestX:\n    def test_form(self):\n" + textwrap.indent(body, "    ")
    assert py(tmp_path, source) == {}


def test_python_guard_accept_path_with_raising_sibling_is_clean(tmp_path):
    assert py(tmp_path, """
        import pytest

        def test_guard_rejects_running():
            with pytest.raises(BlockedError):
                check_guard(running())

        def test_guard_allows_completed():
            check_guard(completed())
    """) == {}


def test_python_guard_accept_path_with_helper_raising_sibling_is_clean(tmp_path):
    assert py(tmp_path, """
        import pytest

        def _expect_error(fn, *args):
            with pytest.raises(ValueError):
                fn(*args)

        def test_validator_rejects_bad():
            _expect_error(validate_payload, {"bad": 1})

        def test_validator_accepts_good():
            validate_payload({"good": 1})
    """) == {}


def test_python_weak_only_assertions_are_flagged(tmp_path):
    found = py(tmp_path, """
        def test_builds():
            server = build_server()
            assert server is not None
            assert isinstance(server, Server)
    """)
    assert found == {"test_builds": {"py-weak-only"}}


def test_python_truthy_boolean_output_is_not_weak(tmp_path):
    assert py(tmp_path, """
        def test_decision():
            assert decide(1).self_heal
    """) == {}


def test_python_weak_helper_keeps_test_weak(tmp_path):
    found = py(tmp_path, """
        def _render(x):
            assert x is not None

        def test_renders():
            _render(make())
    """)
    assert found == {"test_renders": {"py-weak-only"}}


def test_python_wiring_on_boundary_patch_is_clean(tmp_path):
    write(tmp_path, "pkg/service.py", "import subprocess\n\ndef handle(x):\n    subprocess.run(x)\n")
    assert py(tmp_path, """
        from unittest.mock import patch
        from pkg.service import handle

        def test_handle_runs():
            with patch("pkg.service.subprocess.run") as run:
                handle(["ls"])
            run.assert_called_once_with(["ls"])
    """) == {}


def test_python_boundary_patches_are_not_internal_mocks(tmp_path):
    write(tmp_path, "pkg/service.py", "def handle(): ...\n")
    assert py(tmp_path, """
        from pkg import service

        def test_handle(monkeypatch):
            monkeypatch.setattr(service.subprocess, "run", fake_run)
            monkeypatch.setattr(service.time, "monotonic", lambda: 1.0)
            monkeypatch.setenv("HOME", "/tmp")
            monkeypatch.setattr(service, "_gh", fake_gh)
            monkeypatch.setattr("pkg.service.requests.get", fake_get)
            assert service.handle() == 1
    """) == {}


def test_python_assert_not_called_on_known_attribute_is_clean(tmp_path):
    write(tmp_path, "pkg/service.py", "def start(store, flag):\n    if flag:\n        store.register_run_link(1)\n")
    assert py(tmp_path, """
        from unittest.mock import Mock
        from pkg.service import start

        def test_start_skips_link():
            store = Mock()
            start(store, False)
            store.register_run_link.assert_not_called()
            assert store.method_calls == []
    """) == {}


def test_python_non_strict_xfail_is_flagged(tmp_path):
    found = py(tmp_path, """
        import pytest

        @pytest.mark.xfail(reason="slow")
        def test_ratio():
            assert ratio() < 2

        @pytest.mark.xfail(strict=True, reason="bug 12")
        def test_strict():
            assert ratio() < 2
    """)
    assert found == {"test_ratio": {"py-xfail-non-strict"}}


def test_python_skips_non_test_functions_and_vendored_skills(tmp_path):
    rel = write(tmp_path, ".agents/skills/x/tests/test_v.py", "def test_v():\n    run()\n")
    assert Scanner(tmp_path).scan_file(rel) == []
    assert py(tmp_path, "def helper():\n    run()\n") == {}


CS_HEADER = "using Xunit;\nnamespace App.Tests;\npublic class SampleTests\n{\n"


def setup_repo(root: Path) -> None:
    write(root, "pkg/tests/test_a.py", "def test_one():\n    assert len(run(1)) >= 0\n\ndef test_two():\n    assert len(run(2)) >= 0\n")


def test_check_mode_fails_on_new_findings_and_names_the_fix(tmp_path, capsys):
    setup_repo(tmp_path)
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    code = main(["--root", str(tmp_path), "--check"])
    out = capsys.readouterr().out
    assert code == 1
    assert "py-cannot-fail" in out and "Remedy:" in out


def test_update_baseline_refuses_to_add_without_flag_and_only_shrinks(tmp_path, capsys):
    setup_repo(tmp_path)
    baseline = tmp_path / BASELINE
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--update-baseline"]) == 2
    assert main(["--root", str(tmp_path), "--update-baseline", "--allow-new"]) == 0
    assert json.loads(baseline.read_text())["files"] == {"pkg/tests/test_a.py::py-cannot-fail": 2}
    assert main(["--root", str(tmp_path), "--check"]) == 0
    write(tmp_path, "pkg/tests/test_a.py", "def test_one():\n    assert len(run(1)) >= 0\n")
    assert main(["--root", str(tmp_path), "--check"]) == 1
    assert main(["--root", str(tmp_path), "--update-baseline"]) == 0
    assert json.loads(baseline.read_text())["files"] == {"pkg/tests/test_a.py::py-cannot-fail": 1}
    capsys.readouterr()


def test_report_mode_emits_json(tmp_path, capsys):
    setup_repo(tmp_path)
    assert main(["--root", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {(row["test"], row["rule"]) for row in rows} == {("test_one", "py-cannot-fail"), ("test_two", "py-cannot-fail")}
    assert all(row["hint"] for row in rows)


def test_report_scans_tracked_unicode_path_without_writing_baseline(tmp_path, capsys):
    rel = write(tmp_path, "tests/test_café.py", "def test_example():\n    run()\n")
    write(tmp_path, "tests/test_untracked.py", "def test_other():\n    run()\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", rel], cwd=tmp_path, check=True)
    assert main(["--root", str(tmp_path), "--json"]) == 0
    assert [row["path"] for row in json.loads(capsys.readouterr().out)] == [rel]
    assert not (tmp_path / BASELINE).exists()


def test_check_supports_a_consumer_owned_baseline_path(tmp_path):
    setup_repo(tmp_path)
    baseline = "checks/allowances.json"
    args = ["--root", str(tmp_path), "--baseline", baseline]
    assert main([*args, "--update-baseline", "--allow-new"]) == 0
    assert (tmp_path / baseline).is_file()
    assert not (tmp_path / BASELINE).exists()
    assert main([*args, "--check"]) == 0


def test_report_rejects_an_explicit_file_outside_the_root(tmp_path):
    root = tmp_path / "target"
    root.mkdir()
    write(tmp_path, "test_outside.py", "def test_example():\n    run()\n")
    with pytest.raises(SystemExit) as exc:
        main(["--root", str(root), "../test_outside.py"])
    assert exc.value.code == 2


def test_python_fixture_named_like_a_test_is_not_a_test(tmp_path):
    assert py(tmp_path, """
        import pytest

        @pytest.fixture
        def test_aggregate():
            return build()
    """) == {}


def test_python_private_assert_helper_without_assert_statement_counts(tmp_path):
    assert py(tmp_path, """
        import jsonschema

        def _assert_valid(schema, payload):
            jsonschema.validate(payload, schema)

        def test_schema_takes_full_fixture():
            _assert_valid(SCHEMA, {"a": 1})
    """) == {}


@pytest.mark.parametrize(
    "call",
    [
        "validate_references(aggregate)",
        "case.validate_response(response, checks=(not_a_server_error,))",
        "asyncio.run(asyncio.wait_for(sent.wait(), timeout=1))",
    ],
)
def test_python_raising_validators_and_timeouts_count_as_assertions(tmp_path, call):
    assert py(tmp_path, f"import asyncio\n\ndef test_cascade_leaves_valid_state():\n    aggregate = cascade()\n    {call}\n") == {}


def test_python_helper_that_only_ensures_a_file_is_not_an_assertion(tmp_path):
    write(tmp_path, "pkg/tests/metrics_logger.py", "def append_metric(name, value):\n    _ensure_header(name)\n")
    found = py(tmp_path, """
        from pkg.tests.metrics_logger import append_metric

        def test_scaling_load_warm():
            append_metric("load_ms", measure())
    """)
    assert found == {"test_scaling_load_warm": {"py-no-assert"}}


def test_python_named_accept_path_without_raising_sibling_is_flagged(tmp_path):
    found = py(tmp_path, """
        def test_projection_accepts_domain_model():
            build_projection(model())
    """)
    assert found == {"test_projection_accepts_domain_model": {"py-no-assert"}}


def test_python_hypothesis_find_counts_as_assertion(tmp_path):
    assert py(tmp_path, """
        from hypothesis import find

        def test_negative_control_is_sometimes_worse():
            example = find(plans(), lambda plan: worse(plan))
            assert example is not None
    """) == {}


def test_python_nonzero_exit_code_and_stderr_are_negative_assertions(tmp_path):
    assert py(tmp_path, """
        def test_main_throttle_chain_exhausts_and_fails(capsys):
            assert run_pi.main() == 3
            assert "throttled" in capsys.readouterr().err
    """) == {}


INTERNAL_SERVICE = (
    "import subprocess\n"
    "from pathlib import Path\n"
    "from pkg.store import Store\n"
    "LIMIT_SECONDS = 5\n"
    "store = Store()\n"
    "rows = []\n"
    "def a(): ...\n"
    "def b(): ...\n"
    "def c(): ...\n"
    "def runner_status():\n    return _gh(['api'])\n"
    "def _gh(args):\n    return subprocess.run(args)\n"
    "def load_cov(path):\n    return Path(path).read_text()\n"
    "def handle(): return a(), b(), c()\n"
)


def internal_mocks(tmp_path, body: str) -> dict[str, set[str]]:
    write(tmp_path, "pkg/store.py", "class Store:\n    def load(self): ...\n    def save(self): ...\n")
    write(tmp_path, "pkg/service.py", INTERNAL_SERVICE)
    return py(tmp_path, "from pkg import service\nfrom pkg.store import Store\n\n" + textwrap.dedent(body))


def test_python_constant_and_state_patches_are_not_internal_mocks(tmp_path):
    assert internal_mocks(tmp_path, """
        def test_handle(monkeypatch, tmp_store):
            monkeypatch.setattr(service, "LIMIT_SECONDS", 0)
            monkeypatch.setattr(service, "store", tmp_store)
            monkeypatch.setattr("pkg.service.rows", [])
            monkeypatch.setattr(service, "a", lambda: 1)
            assert service.handle()[0] == 1
    """) == {}


def test_python_functions_that_reach_a_boundary_are_not_internal_mocks(tmp_path):
    assert internal_mocks(tmp_path, """
        def test_handle(monkeypatch):
            monkeypatch.setattr(service, "runner_status", lambda: "idle")
            monkeypatch.setattr(service, "load_cov", lambda path: "{}")
            monkeypatch.setattr(service, "a", lambda: 1)
            monkeypatch.setattr(service, "b", lambda: 2)
            assert service.handle() == (1, 2, None)
    """) == {}


def test_python_fault_injection_and_refuse_guards_are_not_internal_mocks(tmp_path):
    assert internal_mocks(tmp_path, """
        import pytest
        from unittest.mock import patch

        def test_handle(monkeypatch):
            def refuse(*args):
                raise AssertionError("full load")

            monkeypatch.setattr(Store, "load", refuse)
            monkeypatch.setattr(Store, "save", lambda self: pytest.fail("no save"))
            with patch("pkg.service.c", side_effect=OSError("disk")):
                monkeypatch.setattr(service, "a", lambda: 1)
                assert service.handle()[0] == 1
    """) == {}


def test_python_repeated_patch_of_one_function_counts_once(tmp_path):
    assert internal_mocks(tmp_path, """
        def test_handle(monkeypatch):
            monkeypatch.setattr(service, "a", lambda: 1)
            monkeypatch.setattr(service, "a", lambda: 2)
            monkeypatch.setattr(service, "b", lambda: 2)
            assert service.handle()[0] == 2
    """) == {}


def test_python_cli_arg_forwarding_spy_is_not_flagged(tmp_path):
    write(tmp_path, "pkg/cli.py", "def run(**kwargs): return kwargs\ndef main(argv): return run()\n")
    write(tmp_path, "pkg/tests/test_cli.py", """
from pkg import cli

def test_main_passes_parsed_flags(monkeypatch):
    captured = {}
    monkeypatch.setattr(cli, "run", lambda **kw: captured.update(kw) or {})
    cli.main(["--cars", "7,8", "--concurrency", "2"])
    assert captured["cars"] == ["7", "8"]
    assert captured["concurrency"] == 2
""")
    assert {f.rule for f in Scanner(tmp_path).scan(["pkg/tests/test_cli.py"])} == set()


def test_python_source_text_grep_is_flagged(tmp_path):
    found = py(tmp_path, """
        from pathlib import Path

        def _repo_root():
            return Path(__file__).resolve().parents[2]

        ROOT = _repo_root()
        VIEW = ROOT / "App" / "Views" / "MainWindow.xaml"

        def _read(path):
            return path.read_text(encoding="utf-8")

        def test_menu_is_bound():
            assert 'Command="{Binding Open}"' in _read(VIEW)

        def test_script_order():
            script = (Path(__file__).parent / "scrape.py").read_text()
            assert script.index("def a") < script.index("b = a()")
    """)
    assert found == {"test_menu_is_bound": {"py-source-grep"}, "test_script_order": {"py-source-grep"}}


def test_python_subprocess_and_class_state_count_as_repository_code(tmp_path):
    found = py(tmp_path, """
        import subprocess
        import sys

        def test_runs_the_script():
            result = subprocess.run([sys.executable, "tool.py"], capture_output=True)
            assert result.returncode == 0

        class TestState:
            def setup_method(self):
                self.value = make()

            def test_reads_state(self):
                assert self.value == 1
    """)
    assert found == {}


def test_python_guard_defined_in_the_test_file_and_schema_fixtures_count_as_code(tmp_path):
    found = py(tmp_path, """
        import json
        import re
        from pathlib import Path

        HERE = Path(__file__).parent

        def find_violations(text):
            return re.findall(r"new \\w+", text)

        def test_guard_finds_racing():
            assert find_violations("new Racing") == ["new Racing"]

        def test_fixture_matches_the_schema():
            payload = json.loads((HERE / "fixtures" / "env.json").read_text())
            schema = json.loads((HERE / "schemas" / "env.schema.json").read_text())
            assert set(payload) == set(schema["required"])
    """)
    assert found == {}


def test_python_rule_pattern_live_socket_and_parsed_config_count_as_code(tmp_path):
    found = py(tmp_path, """
        import re
        import socket
        import xml.etree.ElementTree as ET
        from pathlib import Path

        DROPPED_TASK = re.compile(r"_ = \\w+\\.ExecuteAsync")
        ROOT = Path(__file__).resolve().parents[2]

        def test_the_rule_matches_the_pattern_it_bans():
            assert DROPPED_TASK.search("_ = vm.ExecuteAsync(null);")

        def test_loopback_server_binds():
            with socket.create_server(("127.0.0.1", 0)) as server:
                assert server.getsockname()[0] == "127.0.0.1"

        def test_project_pins_python():
            project = ET.parse(ROOT / "App" / "App.csproj")
            assert len(project.findall("./PropertyGroup/Python")) == 1
    """)
    assert found == {}


def test_python_mutable_globals_and_sha256_pins_are_not_constant_restated(tmp_path):
    write(tmp_path, "pkg/grants.py", "_GRANTS = {}\ndef issue(k):\n    _GRANTS[k] = 1\n")
    write(tmp_path, "pkg/runner.py", "CSV_PATH = \"\"\ndef run():\n    global CSV_PATH\n    CSV_PATH = \"\"\n")
    write(tmp_path, "pkg/installer.py", "VERSION = \"0.30.1\"\nASSET_SHA256 = \"\" + \"a\" * 64 + \"\"\n")
    found = py(tmp_path, """
        import pkg.grants as grants
        import pkg.runner as runner
        import pkg.installer as installer

        def test_invalid_request_leaves_grants_empty():
            assert grants._GRANTS == {}

        def test_runner_resets_csv_path():
            runner.run()
            assert runner.CSV_PATH == ""

        def test_installer_pins_sha256():
            assert installer.VERSION == "0.30.1"
            assert installer.ASSET_SHA256 == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    """)
    assert found == {}


def test_python_fixture_directory_scans_are_not_no_production_call(tmp_path):
    found = py(tmp_path, """
        from pathlib import Path

        FIXTURES_ROOT = Path(__file__).parent / "fixtures"

        def test_every_provider_replay_manifest_is_found():
            manifests = sorted(FIXTURES_ROOT.rglob("manifest.json"))
            assert len(manifests) >= 3
    """)
    assert found == {}


def test_scan_of_many_files_matches_scanning_each_alone(tmp_path):
    """Trees are dropped after each file; a cache keyed on id() then answers for another function."""
    paths = []
    for n in range(400):
        check = "with pytest.raises(ValueError):\n        run()" if n % 2 else "assert run() == 1"
        helper = f"def _check_{n}():\n    {check}\n" + "".join(f"def _pad_{k}():\n    pass\n" for k in range(n % 7))
        body = f"import pytest\n\n{helper}\ndef test_rejects_input_{n}():\n    _check_{n}()\n"
        paths.append(write(tmp_path, f"pkg/tests/test_many_{n}.py", body))

    def keys(findings):
        return {(f.path, f.test, f.rule) for f in findings}

    alone = set()
    for path in paths:
        alone |= keys(Scanner(tmp_path).scan([path]))
    assert keys(Scanner(tmp_path).scan(paths)) == alone


def test_unittest_assert_true_is_judged_like_a_plain_assert(tmp_path):
    found = py(tmp_path, """
        class Sample(unittest.TestCase):
            def test_predicate(self):
                self.assertTrue(any("override" in e for e in run()))

            def test_type_only(self):
                self.assertTrue(isinstance(run(), list))
    """)
    assert found == {"test_type_only": {"py-weak-only"}}


def test_unreadable_source_is_a_tool_error_not_a_silent_skip(tmp_path, monkeypatch, capsys):
    write(tmp_path, "pkg/tests/test_sample.py", "def test_nothing():\n    compute(1)\n")
    real = Path.read_text

    def fail(self, *args, **kwargs):
        if self.name == "test_sample.py":
            raise OSError(5, "read failed")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail)
    assert main(["--root", str(tmp_path)]) == 2
    assert "read failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "assertion",
    [
        "assert len(run()) >= 0",
        "assert 0 <= len(run())",
        "assert len(run()) > -1",
        "assert 'key' in run() or True",
        "assert run() is not None or run() is None",
        "assert not run().ok or run().ok",
        "assert isinstance(run(), type(run()))",
        "assert (run() == 1, 'message')",
        "assert True",
    ],
)
def test_python_assertion_that_cannot_fail_is_flagged(tmp_path, assertion):
    found = py(tmp_path, f"""
        def test_value():
            assert run() == 1
            {assertion}
    """)
    assert "py-cannot-fail" in found.get("test_value", set())


@pytest.mark.parametrize(
    "assertion",
    ["self.assertTrue(True)", "self.assertGreaterEqual(len(run()), 0)", "self.assertTrue(len(run()) >= 0)"],
)
def test_unittest_assertion_that_cannot_fail_is_flagged(tmp_path, assertion):
    found = py(tmp_path, f"""
        class Sample(unittest.TestCase):
            def test_value(self):
                {assertion}
    """)
    assert "py-cannot-fail" in found.get("test_value", set())


@pytest.mark.parametrize(
    "body",
    [
        "assert len(run()) >= 1",
        "assert len(run()) > 0",
        "assert run() or other()",
        "assert run() is None or run() > 0",
        "assert isinstance(run(), type(other()))",
        "assert False, 'unreachable'",
        "try:\n        run()\n        assert False\n    except ValueError:\n        assert True",
        "if run():\n        pytest.fail('bad')\n    assert True",
    ],
)
def test_python_assertion_that_can_fail_is_clean(tmp_path, body):
    found = py(tmp_path, f"def test_value():\n    {body}\n")
    assert "py-cannot-fail" not in found.get("test_value", set())


def test_report_only_findings_are_reported_but_never_block(tmp_path, capsys):
    write(tmp_path, "pkg/tests/test_a.py", """
        def test_one():
            run(1)

        def test_two():
            assert run(2) is not None
    """)
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--check"]) == 0
    capsys.readouterr()
    assert main(["--root", str(tmp_path), "--json"]) == 0
    assert {row["rule"] for row in json.loads(capsys.readouterr().out)} == {"py-no-assert", "py-weak-only"}


def test_issubclass_is_a_complete_check(tmp_path):
    assert py(tmp_path, """
        def test_error_is_an_import_error():
            assert issubclass(MissingDependency, ImportError)
    """) == {}


def test_csharp_only_repository_passes_check_and_counts_its_tests(tmp_path, capsys):
    write(tmp_path, "App.Tests/SampleTests.cs", """
        public class SampleTests
        {
            [Fact]
            public void One() { Assert.Equal(1, Build()); }

            [Theory]
            [InlineData(1)]
            public void Two(int x) => Assert.Equal(x, Build());

            [Test]
            public async Task Three() { await Run(); }

            [TestMethod]
            public void Four() { }

            public void NotATest() { }
        }
    """)
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--check"]) == 0
    assert "scanned 4 tests in 1 files, violations 0" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("rel", "body"),
    [
        ("pkg/tests/test_empty.py", "import os\n"),
        ("App.Tests/HelperTests.cs", "public class HelperTests { public void Build() { } }\n"),
        ("src/app.py", "def run():\n    pass\n"),
    ],
)
def test_check_fails_when_no_test_function_is_found(tmp_path, capsys, rel, body):
    write(tmp_path, rel, body)
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--check"]) == 1
    assert "scanned zero items" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "--update-baseline"]) == 2


def test_mistyped_explicit_path_is_a_hard_error(tmp_path, capsys):
    write(tmp_path, "pkg/tests/test_a.py", "def test_one():\n    run(1)\n")
    for flags in (["--json"], ["--check"], []):
        with pytest.raises(SystemExit) as stop:
            main(["--root", str(tmp_path), *flags, "pkg/tests/test_a.py", "pkg/tests/test_typo.py"])
        assert stop.value.code == 2
        assert "no such file or directory: pkg/tests/test_typo.py" in capsys.readouterr().err


def test_directory_argument_scans_the_tests_under_it(tmp_path, capsys):
    write(tmp_path, "a/tests/test_a.py", "def test_one():\n    run(1)\n")
    write(tmp_path, "b/tests/test_b.py", "def test_two():\n    run(2)\n")
    write(tmp_path, "docs/notes.py", "X = 1\n")
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--json", "./a"]) == 0
    assert [row["path"] for row in json.loads(capsys.readouterr().out)] == ["a/tests/test_a.py"]
    assert main(["--root", str(tmp_path), "--check", "docs"]) == 1
    assert "scanned zero items" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "--check", "docs/notes.py"]) == 0


@pytest.mark.parametrize(
    "attribute",
    ["[Fact]", "[FactAttribute]", "[Xunit.Fact]", "[RealBackendTheory]", "[NUnit.Framework.TestAttribute]",
     "[TestCaseSource(nameof(Rows))]", "[DataTestMethod]", '[Trait("k", "v"), Fact]'],
)
def test_csharp_test_attributes_are_counted(tmp_path, capsys, attribute):
    write(tmp_path, "App.Tests/SampleTests.cs", f"public class T\n{{\n    {attribute}\n    public void Runs() {{ }}\n}}\n")
    assert main(["--root", str(tmp_path)]) == 0
    assert "scanned 1 tests in 1 files" in capsys.readouterr().out


@pytest.mark.parametrize("attribute", ["[InlineData(1, Test)]", "[Obsolete]", "[TestFixture]"])
def test_csharp_non_test_attributes_are_not_counted(tmp_path, capsys, attribute):
    write(tmp_path, "App.Tests/SampleTests.cs", f"public class T\n{{\n    {attribute}\n    public void Runs() {{ }}\n}}\n")
    assert main(["--root", str(tmp_path)]) == 0
    assert "scanned 0 tests in 1 files" in capsys.readouterr().out


@pytest.mark.parametrize(
    "body",
    [
        "private static T Named<T>(string id) where T : class =>\n        Find<T>(id);\n\n    [Fact]\n    public void Runs() { }",
        "#if FAKE\n    [RealFact]\n#else\n    [OtherFact]\n#endif\n    public void Runs() { }",
    ],
)
def test_csharp_test_after_a_constrained_arrow_method_or_inside_if_attributes_is_counted(tmp_path, capsys, body):
    write(tmp_path, "App.Tests/SampleTests.cs", f"public class T\n{{\n    {body}\n}}\n")
    assert main(["--root", str(tmp_path)]) == 0
    assert "scanned 1 tests in 1 files" in capsys.readouterr().out
