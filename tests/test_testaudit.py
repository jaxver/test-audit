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


def test_python_wiring_only_on_internal_patch_is_flagged(tmp_path):
    write(tmp_path, "pkg/service.py", "def save(x):\n    return x\n\ndef handle(x):\n    save(x)\n")
    found = py(tmp_path, """
        from unittest.mock import patch
        from pkg.service import handle

        def test_handle_saves():
            with patch("pkg.service.save") as save:
                handle(1)
            save.assert_called_once_with(1)
    """)
    assert found == {"test_handle_saves": {"py-wiring-only"}}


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


def test_python_internal_mock_heavy_is_flagged(tmp_path):
    write(tmp_path, "pkg/service.py", "def a(): ...\ndef b(): ...\ndef c(): ...\ndef handle(): return a(), b(), c()\n")
    found = py(tmp_path, """
        from pkg import service

        def test_handle(monkeypatch):
            monkeypatch.setattr(service, "a", lambda: 1)
            monkeypatch.setattr(service, "b", lambda: 2)
            monkeypatch.setattr("pkg.service.c", lambda: 3)
            assert service.handle() == (1, 2, 3)
    """)
    assert found == {"test_handle": {"py-internal-mocks"}}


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


def test_python_assert_not_called_on_unknown_attribute_is_flagged(tmp_path):
    write(tmp_path, "pkg/service.py", "def start(store):\n    store.register_run_link(1)\n")
    found = py(tmp_path, """
        from unittest.mock import Mock
        from pkg.service import start

        def test_start_skips_link():
            store = Mock()
            start(store)
            store.add_run_link.assert_not_called()
    """)
    assert found == {"test_start_skips_link": {"py-unknown-mock-attr"}}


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


def test_python_perf_test_without_bound_is_flagged(tmp_path):
    found = py(tmp_path, """
        import time

        def test_load_latency():
            start = time.perf_counter()
            load()
            print("took", time.perf_counter() - start)
            assert load() is not None

        def test_load_latency_bound():
            start = time.perf_counter()
            load()
            assert time.perf_counter() - start < 0.5
    """)
    assert found == {"test_load_latency": {"py-perf-unbounded"}}


def test_python_name_claims_failure_without_negative_assertion_is_flagged(tmp_path):
    found = py(tmp_path, """
        def test_route_rejects_unknown_car(client):
            response = client.post("/cars", json={"id": "x"})
            assert response.json() == {"id": "x"}

        def test_route_rejects_unknown_driver(client):
            response = client.post("/drivers", json={"id": "x"})
            assert response.status_code == 422
    """)
    assert found == {"test_route_rejects_unknown_car": {"py-name-claims-failure"}}


def test_python_skips_non_test_functions_and_vendored_skills(tmp_path):
    rel = write(tmp_path, ".agents/skills/x/tests/test_v.py", "def test_v():\n    run()\n")
    assert Scanner(tmp_path).scan_file(rel) == []
    assert py(tmp_path, "def helper():\n    run()\n") == {}


CS_HEADER = "using Xunit;\nnamespace App.Tests;\npublic class SampleTests\n{\n"


def test_csharp_constructor_not_null_only_is_flagged(tmp_path):
    found = cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Constructor_InitializesChildren()
        {
            var vm = new DashboardViewModel();
            Assert.NotNull(vm.Left);
            Assert.NotNull(vm.Right);
        }

        [Fact]
        public void Loads_Value()
        {
            var vm = new DashboardViewModel();
            Assert.Equal(3, vm.Count);
        }
    }
    """)
    assert found == {"Constructor_InitializesChildren": {"cs-null-only"}}


def test_csharp_no_assert_is_flagged(tmp_path):
    found = cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Logs_Nothing()
        {
            var logger = new Logger();
            logger.Write("x");
        }
    }
    """)
    assert found == {"Logs_Nothing": {"cs-no-assert"}}


def test_csharp_helper_assertions_in_other_file_count(tmp_path):
    write(tmp_path, "App.Tests/ContractTestHelpers.cs", """
        using Xunit;
        namespace App.Tests;
        public static class ContractTestHelpers
        {
            public static void AssertPreserved(object a, object b)
            {
                Assert.Equal(a, b);
            }

            public static T RoundTrip<T>(T value) => Check(value);

            private static T Check<T>(T value)
            {
                Assert.NotStrictEqual(default, value);
                return value;
            }
        }
    """)
    found = cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Recorded_list_round_trips()
        {
            ContractTestHelpers.AssertPreserved(Load("a"), Load("a"));
        }

        [Fact]
        public void Generic_round_trip() => ContractTestHelpers.RoundTrip<string>("x");

        [AvaloniaFact]
        public void Gate_holds() => Gate("a");

        private static void Gate(string name)
        {
            if (name != "a") throw new Xunit.Sdk.XunitException("gate");
        }
    }
    """)
    assert found == {}


def test_csharp_helper_with_only_not_null_stays_weak(tmp_path):
    found = cs(tmp_path, CS_HEADER + """
        [AvaloniaFact]
        public void Logs_seeded() => Render(new LogsView());

        private static void Render(object view)
        {
            Assert.NotNull(view);
            Assert.NotNull(Capture(view));
        }
    }
    """)
    assert found == {"Logs_seeded": {"cs-null-only"}}


def test_csharp_accept_path_and_record_exception_are_clean(tmp_path):
    assert cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Trace_rejects_partial()
        {
            Assert.Throws<ArgumentException>(() => TraceRule.Check(1));
        }

        [Fact]
        public void Trace_allows_none()
        {
            TraceRule.Check(0);
        }

        [Fact]
        public void Dispose_is_safe()
        {
            var error = Record.Exception(() => new Owner().Dispose());
            Assert.Null(error);
        }
    }
    """) == {}


def test_csharp_read_call_count_is_flagged_but_write_verify_is_clean(tmp_path):
    found = cs(tmp_path, CS_HEADER + """
        [Fact]
        public async Task Delete_reloads()
        {
            await vm.DeleteAsync();
            api.Verify(a => a.DeleteCategoryAsync("p", "c", 4), Times.Once);
            api.Verify(a => a.ListPartCategoriesAsync(It.IsAny<string>()), Times.Exactly(2));
            Assert.Empty(vm.Categories);
        }

        [Fact]
        public async Task Delete_posts_revision()
        {
            await vm.DeleteAsync();
            api.Verify(a => a.DeleteCategoryAsync("p", "c", 4), Times.Once);
        }
    }
    """)
    assert found == {"Delete_reloads": {"cs-read-call-count"}}


def test_csharp_strings_and_comments_do_not_confuse_the_parser(tmp_path):
    found = cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Text_with_braces()
        {
            var s = "Assert.Equal(1, 1) }";
            var r = \"\"\"
                { Assert.True(true); }
                \"\"\";
            Use(s, r);
        }
    }
    """)
    assert found == {"Text_with_braces": {"cs-no-assert"}}


def setup_repo(root: Path) -> None:
    write(root, "pkg/tests/test_a.py", "def test_one():\n    run(1)\n\ndef test_two():\n    run(2)\n")


def test_check_mode_fails_on_new_findings_and_names_the_fix(tmp_path, capsys):
    setup_repo(tmp_path)
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    code = main(["--root", str(tmp_path), "--check"])
    out = capsys.readouterr().out
    assert code == 1
    assert "py-no-assert" in out and "Remedy:" in out


def test_update_baseline_refuses_to_add_without_flag_and_only_shrinks(tmp_path, capsys):
    setup_repo(tmp_path)
    baseline = tmp_path / BASELINE
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--update-baseline"]) == 2
    assert main(["--root", str(tmp_path), "--update-baseline", "--allow-new"]) == 0
    assert json.loads(baseline.read_text())["files"] == {"pkg/tests/test_a.py::py-no-assert": 2}
    assert main(["--root", str(tmp_path), "--check"]) == 0
    write(tmp_path, "pkg/tests/test_a.py", "def test_one():\n    run(1)\n")
    assert main(["--root", str(tmp_path), "--check"]) == 1
    assert main(["--root", str(tmp_path), "--update-baseline"]) == 0
    assert json.loads(baseline.read_text())["files"] == {"pkg/tests/test_a.py::py-no-assert": 1}
    capsys.readouterr()


def test_report_mode_emits_json(tmp_path, capsys):
    setup_repo(tmp_path)
    assert main(["--root", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {(row["test"], row["rule"]) for row in rows} == {("test_one", "py-no-assert"), ("test_two", "py-no-assert")}
    assert all(row["hint"] for row in rows)


def test_mock_payload_field_echoes_are_advisory(tmp_path):
    found = py(tmp_path, """
        from datetime import datetime
        from unittest.mock import Mock

        def test_echoes_fixture(client, store):
            payload = [{"id": 3, "name": "title", "at": datetime.now()}]
            store.list_items = Mock(return_value=payload)
            response = client.get("/items")
            rows = response.json()
            assert response.status_code == 200
            assert isinstance(rows, list)
            assert len(rows) == 1
            assert rows[0]["id"] == 3
            assert rows[0]["name"] == "title"
            store.list_items.assert_called_once()

        def test_not_just_an_echo(client, store):
            store.list_items = Mock(return_value=[{"id": 3, "secret": "hidden"}])
            rows = client.get("/items").json()
            assert rows[0]["id"] == 3
            assert "secret" not in rows[0]
    """)
    assert found == {"test_echoes_fixture": {"py-mock-payload-echo"}}


def test_csharp_exact_compute_count_with_a_state_assertion_is_advisory(tmp_path):
    found = cs(tmp_path, """
        public class TimetableTests
        {
            [Fact]
            public void RendersRoutes()
            {
                var view = ReadView();
                Assert.Equal(8, view.RouteCount);
                planner.Verify(p => p.BuildRoutes(), Times.Exactly(1));
            }

            [Fact]
            public void DoesNotRecomputeAfterCancellation()
            {
                Cancel();
                planner.Verify(p => p.BuildRoutes(), Times.Never);
            }

            [Fact]
            public void BudgetIsNotExceeded()
            {
                ReadView();
                planner.Verify(p => p.BuildRoutes(), Times.Exactly(1));
            }
        }
    """)
    assert found == {"RendersRoutes": {"cs-compute-count-with-outcome"}}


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


def test_injected_fake_call_history_can_be_ratcheted(tmp_path):
    write(tmp_path, "pkg/service.py", "adapter = object()\ndef render(value): ...\n")
    found = py(tmp_path, """
        from pkg import service

        class FakeAdapter:
            pass

        def test_calls_only(monkeypatch):
            adapter = FakeAdapter()
            monkeypatch.setattr(service, "adapter", adapter)
            service.render(3)
            assert adapter.render_calls[-1] == (3, adapter.DEFAULT_FORMAT)

        def test_checks_an_outcome(monkeypatch):
            adapter = FakeAdapter()
            monkeypatch.setattr(service, "adapter", adapter)
            assert service.render(3) == "three"
            assert adapter.render_calls[-1] == (3, adapter.DEFAULT_FORMAT)
    """)
    assert found == {"test_calls_only": {"py-injected-fake-calls-only"}}


def test_injected_fake_echo_report_does_not_flag_transformed_data(tmp_path):
    write(tmp_path, "pkg/service.py", "adapter = object()\ndef read(): ...\n")
    found = py(tmp_path, """
        from pkg import service

        class FakeAdapter:
            def __init__(self, read_result):
                self.read_result = read_result

        def test_echo(monkeypatch):
            adapter = FakeAdapter(read_result={"id": 3})
            monkeypatch.setattr(service, "adapter", adapter)
            assert service.read() == {"id": 3}
            assert adapter.read_calls == [()]

        def test_transforms(monkeypatch):
            adapter = FakeAdapter(read_result={"id": 3})
            monkeypatch.setattr(service, "adapter", adapter)
            assert service.read() == {"id": "3"}
    """)
    assert found == {"test_echo": {"py-injected-fake-echo"}}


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


@pytest.mark.parametrize(
    "name",
    ["test_broadcast_failure_does_not_escape_into_ingest", "test_link_failure_never_blocks_the_pr", "test_close_does_not_raise"],
)
def test_python_name_declaring_no_throw_is_not_no_assert(tmp_path, name):
    assert py(tmp_path, f"def {name}():\n    service.ingest(broken_broadcaster())\n") == {}


def test_python_named_accept_path_with_raising_sibling_is_clean(tmp_path):
    assert py(tmp_path, """
        import pytest

        def test_manifest_rejects_hash_mismatch():
            with pytest.raises(ManifestError):
                verify_digest(bad_manifest())

        def test_manifest_accepts_matching_archive_identity():
            load_archive(matching_manifest())
    """) == {}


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


def test_python_not_none_of_a_rejection_message_is_not_weak(tmp_path):
    assert py(tmp_path, """
        def test_placeholder_reason_is_rejected():
            assert reason_problem("tbd") is not None
    """) == {}


def test_python_nonzero_exit_code_and_stderr_are_negative_assertions(tmp_path):
    assert py(tmp_path, """
        def test_main_throttle_chain_exhausts_and_fails(capsys):
            assert run_pi.main() == 3
            assert "throttled" in capsys.readouterr().err
    """) == {}


def test_csharp_named_accept_path_with_raising_sibling_is_clean(tmp_path):
    assert cs(tmp_path, CS_HEADER + """
        [Fact]
        public void Assessment_RejectsPartialTrace()
        {
            Assert.Throws<ArgumentException>(() => Build(present: 1));
        }

        [Fact]
        public void Assessment_AllowsNoTrace()
        {
            new Assessment(trace: null);
        }
    }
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


def test_python_methods_patched_on_a_module_instance_still_count(tmp_path):
    found = internal_mocks(tmp_path, """
        def test_handle(monkeypatch):
            monkeypatch.setattr(service.store, "load", lambda: 1)
            monkeypatch.setattr(service.store, "save", lambda: 2)
            monkeypatch.setattr(service, "a", lambda: 3)
            assert service.handle()[0] == 3
    """)
    assert found == {"test_handle": {"py-internal-mocks"}}


def test_report_only_rules_are_reported_but_not_ratcheted(tmp_path, capsys):
    write(tmp_path, "pkg/service.py", "def compute(): ...\n")
    write(tmp_path, "pkg/tests/test_a.py", """
def test_route_rejects_unknown_car(client):
    assert client.post("/cars").json() == {"id": "x"}

def test_forwards(monkeypatch):
    monkeypatch.setattr("pkg.service.compute", fake)
    assert fake.calls == [1]
""")
    write(tmp_path, BASELINE, json.dumps({"version": 1, "files": {}}))
    assert main(["--root", str(tmp_path), "--json"]) == 0
    assert {row["rule"] for row in json.loads(capsys.readouterr().out)} == {"py-name-claims-failure", "py-spy-only"}
    assert main(["--root", str(tmp_path), "--check"]) == 0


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


def test_python_test_that_calls_no_repository_code_is_flagged(tmp_path):
    write(tmp_path, "pkg/tracks.py", "def find_track(name): ...\n")
    found = py(tmp_path, """
        import json
        from pathlib import Path

        import pytest

        from pkg.tracks import find_track

        FIXTURE = {"silverstone": 1}

        def _load():
            return json.loads((Path(__file__).parent / "fixtures" / "cars.json").read_text())

        def test_dict_lookup():
            assert FIXTURE.get("silverstone") == 1

        def test_fixture_content():
            assert _load()["cars"] == [1]

        @pytest.mark.parametrize("name", ["silverstone"])
        def test_real_lookup(name):
            assert find_track(name) == 1

        def test_fixture_from_conftest(store):
            assert store.get("x") == 1

        def test_unknown_name():
            assert compute(1) == 2
    """)
    assert found == {"test_dict_lookup": {"py-no-production-call"}, "test_fixture_content": {"py-no-production-call"}}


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


def test_python_assertion_restating_a_module_constant_is_flagged(tmp_path):
    write(tmp_path, "pkg/policy.py", "FLUSH_TIMEOUT_SECONDS = 30.0\nNAMES = ('a', 'b')\n")
    found = py(tmp_path, """
        from pkg import policy
        from pkg.policy import FLUSH_TIMEOUT_SECONDS, NAMES

        def test_pinned():
            assert FLUSH_TIMEOUT_SECONDS == 30.0
            assert policy.NAMES == ("a", "b")

        def test_uses_constant():
            assert run(timeout=FLUSH_TIMEOUT_SECONDS) == "ok"
    """)
    assert found == {"test_pinned": {"py-constant-restated"}}


def test_python_exact_duplicate_test_body_is_flagged_once(tmp_path):
    found = py(tmp_path, """
        def test_first():
            result = parse("a")
            assert result == 1

        def test_second():
            result = parse("a")
            assert result == 1

        def test_other_input():
            result = parse("b")
            assert result == 1
    """)
    assert found == {"test_second": {"py-duplicate-body"}}


def test_python_canned_mock_value_echoed_back_is_flagged(tmp_path):
    found = py(tmp_path, """
        from unittest.mock import AsyncMock

        def test_logs(client):
            test_client, manager = client
            canned = [{"run_id": "r1", "level": "INFO"}]
            manager.get_run_logs = AsyncMock(return_value=canned)
            response = test_client.get("/api/scrapers/r1/logs")
            assert response.status_code == 200
            assert response.json()[0]["level"] == "INFO"

        def test_computed(client):
            test_client, manager = client
            manager.load.return_value = {"laps": [80.0, 82.0]}
            response = test_client.get("/api/average")
            assert response.json()["average"] == 81.0
    """)
    assert found == {"test_logs": {"py-mock-echo"}}


def test_csharp_exact_duplicate_test_body_is_flagged_once(tmp_path):
    found = cs(tmp_path, """
        public class SampleTests
        {
            [Fact]
            public void First()
            {
                var vm = new ViewModel();
                Assert.Equal(1, vm.Count);
            }

            [Fact]
            public void Second()
            {
                var vm   = new ViewModel();
                Assert.Equal(1, vm.Count);
            }

            [Theory]
            [InlineData("a")]
            public void Detects(string url)
            {
                Assert.Equal(url, Detect(url));
            }

            [Theory]
            [InlineData("b")]
            public void DetectsOther(string url)
            {
                Assert.Equal(url, Detect(url));
            }
        }
    """)
    assert found == {"Second": {"cs-duplicate-body"}}


def test_csharp_record_getter_tautology_is_flagged(tmp_path):
    found = cs(tmp_path, """
        public class SampleTests
        {
            [Fact]
            public void Request_KeepsValues()
            {
                var context = new Context { Id = "c-1" };
                var request = new NavigationRequest("run-1", Fuel: 42.5, true, Context: context);
                Assert.Equal("run-1", request.RunId);
                Assert.Equal(42.5, request.Fuel);
                Assert.True(request.Recommended);
                Assert.Same(context, request.Context);
            }

            [Fact]
            public void Request_Computes()
            {
                var request = new NavigationRequest("run-1", 42.5, true);
                Assert.Equal(85.0, request.DoubleFuel);
            }

            [Fact]
            public void Dialog_PrefersTheGivenModel()
            {
                var dialog = new Dialog(models, preferredModelId: "model-2") { SelectedSetupId = "s-1" };
                Assert.Equal("model-2", dialog.SelectedModelId);
                dialog.SelectedSetupId = "s-2";
                Assert.Equal("s-1", dialog.SelectedSetupId);
            }
        }
    """)
    assert found == {"Request_KeepsValues": {"cs-getter-tautology"}}


def test_python_repository_lints_and_contract_reads_are_not_no_production_call(tmp_path):
    found = py(tmp_path, """
        from pathlib import Path

        ROOT = Path(__file__).resolve().parents[2]
        FIXTURES = Path(__file__).parent / "fixtures"

        def test_every_view_binds_its_buttons():
            for view in (ROOT / "Views").glob("*.xaml"):
                assert "Click=" not in view.read_text()

        def test_workflow_pins_python():
            assert "setup-python" not in (ROOT / ".github" / "ci.yml").read_text()

        def test_fixture_holds_rows():
            assert "ROW" in (FIXTURES / "page.html").read_text()
    """)
    assert found == {"test_fixture_holds_rows": {"py-no-production-call"}}


def test_python_constant_restated_through_a_local_module_alias(tmp_path):
    write(tmp_path, "pkg/policy.py", "RETRIES = 2\n")
    found = py(tmp_path, """
        import pkg.policy as delivery

        def test_pinned():
            policy = delivery
            assert policy.RETRIES == 2
    """)
    assert found == {"test_pinned": {"py-constant-restated"}}


def test_python_source_drift_check_comparing_derived_values_is_not_a_grep(tmp_path):
    found = py(tmp_path, """
        import re
        from pathlib import Path

        ROOT = Path(__file__).resolve().parents[2]

        def test_routes_match_the_launcher():
            source = (ROOT / "App" / "Preview.cs").read_text()
            launcher = (ROOT / "tools" / "launch.ps1").read_text()
            assert set(re.findall(r'"(\\w+)"', source)) == set(re.findall(r'"(\\w+)"', launcher))

        def test_view_greps():
            xaml = (ROOT / "App" / "View.xaml").read_text()
            assert xaml.count("<Row/>") >= 8
            assert re.search(r"Grid\\.Row", xaml)
            assert "IsEnabled" not in xaml
    """)
    assert found == {"test_view_greps": {"py-source-grep"}}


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


def test_csharp_expression_bodied_test_with_a_lambda_block_reads_the_whole_block(tmp_path):
    found = cs(tmp_path, """
        public class SampleTests
        {
            [Fact]
            public Task First()
                => Host.RunAsync(async () =>
                {
                    var harness = new Harness();
                    Assert.Equal(1, harness.Count);
                });

            [Fact]
            public Task Second()
                => Host.RunAsync(async () =>
                {
                    var harness = new Harness();
                    Assert.Equal(2, harness.Total);
                });
        }
    """)
    assert found == {}
