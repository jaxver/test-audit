"""Write the synthetic case inputs. Run once, then record expected.json from the Python reference."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

CASES = Path(__file__).resolve().parent / "cases"
REPORT = [["--json"], []]


def case(name: str, files: dict[str, str], steps=None, **spec) -> None:
    root = CASES / name / "repo"
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body).lstrip("\n"), encoding="utf-8")
    (CASES / name / "case.json").write_text(json.dumps({"steps": steps or REPORT, **spec}, indent=1) + "\n")


SERVICE = "def run(*a):\n    return a\n\n\nclass Item:\n    def validate(self):\n        pass\n"

case("cannot_fail", {"pkg/service.py": SERVICE, "pkg/tests/test_a.py": """
    import unittest
    import pytest
    from pkg.service import run

    def test_len(): assert len(run()) >= 0
    def test_len_reversed(): assert 0 <= len(run())
    def test_len_minus_one(): assert len(run()) > -1
    def test_or_true(): assert "k" in run() or True
    def test_a_or_not_a(): assert run() is not None or run() is None
    def test_not_ok_or_ok(): assert not run().ok or run().ok
    def test_isinstance_self(): assert isinstance(run(), type(run()))
    def test_tuple(): assert (run() == 1, "message")
    def test_true_beside_real():
        assert run() == 1
        assert True
    def test_clean_len(): assert len(run()) >= 1
    def test_clean_or(): assert run() or run(1)
    def test_clean_other_type(): assert isinstance(run(), type(run(1)))
    def test_clean_marker():
        try:
            run()
            assert False
        except ValueError:
            assert True
    def test_clean_marker_with_fail():
        if run():
            pytest.fail("bad")
        assert True

    class Unit(unittest.TestCase):
        def test_true(self): self.assertTrue(True)
        def test_ge(self): self.assertGreaterEqual(len(run()), 0)
        def test_true_len(self): self.assertTrue(len(run()) >= 0)
        def test_clean(self): self.assertGreater(len(run()), 0)
"""})

case("no_assert", {
    "pkg/service.py": SERVICE,
    "pkg/tests/helpers.py": "def check_value(x):\n    assert x == 1\n",
    "pkg/tests/conftest.py": """
        import pytest

        def assert_shape(x):
            assert x == (1,)

        @pytest.fixture
        def verifier():
            def verify(x):
                assert x == 1
            return verify
    """,
    "pkg/tests/test_a.py": """
        import asyncio
        import unittest
        from unittest.mock import Mock
        import pytest
        from hypothesis import find
        from pkg.service import Item, run
        from pkg.tests.helpers import check_value
        from pkg.tests.conftest import assert_shape

        def test_nothing(): run(1)
        def test_print_only():
            print(run(1))
        def test_plain(): assert run(1) == (1,)
        def test_raises():
            with pytest.raises(ValueError):
                Item.parse("x")
        def _local(x): assert x == 1
        def test_local_helper(): _local(run())
        def _deep(x): _local(x)
        def test_deep_helper(): _deep(run())
        def test_imported_helper(): check_value(run())
        def test_conftest_helper(): assert_shape(run(1))
        def test_fixture_helper(verifier): verifier(run())
        def test_validate(): validate_references(run())
        def test_wait(): asyncio.run(asyncio.wait_for(run(), timeout=1))
        def test_find(): find(None, lambda x: run(x))
        def test_raise_assertion():
            if run():
                raise AssertionError("bad")
        def test_side_effect():
            hook = Mock(side_effect=AssertionError)
            run(hook)
        def test_mock_assert():
            hook = Mock()
            run(hook)
            hook.assert_called_once()
        def test_accept_path():
            Item().validate()
        def test_reject_path():
            with pytest.raises(ValueError):
                Item().validate()

        class Unit(unittest.TestCase):
            def test_assert_equal(self): self.assertEqual(run(), ())
            def test_nothing(self): run()

        class TestGroup:
            def test_method_without_assert(self):
                run(2)
    """,
})

case("weak_only", {"pkg/service.py": SERVICE, "pkg/tests/test_a.py": """
    import unittest
    from pkg.service import run

    def test_not_none(): assert run() is not None
    def test_isinstance(): assert isinstance(run(), tuple)
    def test_non_empty(): assert len(run()) > 0
    def test_non_empty_ge(): assert len(run()) >= 1
    def test_non_zero(): assert len(run()) != 0
    def test_hasattr(): assert hasattr(run(), "count")
    def test_callable(): assert callable(run)
    def test_and(): assert run() is not None and isinstance(run(), tuple)
    def test_clean_issubclass(): assert issubclass(KeyError, LookupError)
    def test_clean_mixed():
        assert run() is not None
        assert run() == ()
    def test_clean_truthy(): assert run().ok
    def _weak(x): assert x is not None
    def test_weak_helper(): _weak(run())

    class Unit(unittest.TestCase):
        def test_is_not_none(self): self.assertIsNotNone(run())
        def test_instance(self): self.assertIsInstance(run(), tuple)
        def test_true_type(self): self.assertTrue(isinstance(run(), tuple))
        def test_clean_true_predicate(self): self.assertTrue(any("x" in e for e in run()))
"""})

case("source_grep", {"pkg/service.py": SERVICE, "pkg/tests/test_a.py": """
    import inspect
    from pathlib import Path
    from pkg import service

    ROOT = Path(__file__).resolve().parents[1]

    def test_grep_source():
        text = (ROOT / "service.py").read_text()
        assert "def run" in text
        assert "print(" not in text

    def test_getsource():
        assert "return" in inspect.getsource(service.run)

    def test_clean_repo_lint():
        for path in ROOT.rglob("*.py"):
            assert "breakpoint(" not in path.read_text()

    def test_clean_runs_code():
        assert service.run(1) == (1,)
"""})

case("xfail", {"pkg/service.py": SERVICE, "pkg/tests/test_a.py": """
    import pytest
    from pkg.service import run

    @pytest.mark.xfail(reason="bug")
    def test_loose(): assert run() == 1

    @pytest.mark.xfail(strict=True, reason="bug")
    def test_strict(): assert run() == 1

    @pytest.mark.xfail(raises=KeyError)
    def test_raises(): assert run() == 1
"""})

FAILS = {"pkg/tests/test_a.py": "def test_one():\n    assert len(run(1)) >= 0\n\n\ndef test_two():\n    assert len(run(2)) >= 0\n"}
WARNS = {"pkg/tests/test_b.py": "def test_three():\n    run(3)\n"}
EMPTY_BASELINE = {".test-audit-baseline.json": '{"version": 1, "files": {}}\n'}
ONE_BASELINE = {".test-audit-baseline.json": '{"version": 1, "files": {"pkg/tests/test_a.py::py-cannot-fail": 2}}\n'}
HIGH_BASELINE = {".test-audit-baseline.json": '{"version": 1, "files": {"pkg/tests/test_a.py::py-cannot-fail": 3}}\n'}

case("check_fails", {**FAILS, **WARNS, **EMPTY_BASELINE}, [["--check"]])
case("check_at_baseline", {**FAILS, **WARNS, **ONE_BASELINE}, [["--check"]])
case("check_below_baseline", {**FAILS, **HIGH_BASELINE}, [["--check"], ["--check", "pkg/tests/test_a.py"]])
case("check_report_only_never_blocks", {**WARNS, **EMPTY_BASELINE}, [["--check"], ["--json"]])
case("check_missing_baseline", FAILS, [["--check"]])
case("check_custom_baseline", {**FAILS, "ci/base.json": '{"version": 1, "files": {}}\n'}, [["--check", "--baseline", "ci/base.json"]])
case("check_zero_scanned", {"App.Tests/SampleTests.cs": "public class SampleTests { }\n", **EMPTY_BASELINE}, [["--check"]])
case("update_baseline", {**FAILS, **WARNS, **EMPTY_BASELINE},
     [["--update-baseline"], ["--update-baseline", "--allow-new"], ["--check"]])
case("file_args", {**FAILS, **WARNS}, [["--json", "pkg/tests/test_b.py"], ["pkg/tests/test_a.py"]])
case("path_outside_root", FAILS, [["--json", "../x.py"]])
case("update_with_files", FAILS, [["--update-baseline", "pkg/tests/test_a.py"]])
case("unreadable_file", {**FAILS, **WARNS, **EMPTY_BASELINE}, [["--json"], [], ["--check"]], unreadable=["pkg/tests/test_b.py"])
case("syntax_error_file", {**WARNS, "pkg/tests/test_broken.py": "def test_x(:\n    pass\n"}, [["--json"]])
case("skipped_directories", {
    **WARNS,
    ".venv/lib/test_venv.py": "def test_v():\n    run()\n",
    "node_modules/x/test_node.py": "def test_n():\n    run()\n",
    ".agents/skills/s/test_skill.py": "def test_s():\n    run()\n",
    "pkg/helper.py": "def test_not_a_test_file():\n    run()\n",
    "pkg/thing_test.py": "def test_suffix():\n    run()\n",
}, [["--json"]])
case("git_discovery", {**WARNS, "pkg/tests/test_untracked.py": "def test_u():\n    run()\n"}, [["--json"]],
     git=["pkg/tests/test_b.py"])
case("unicode_path", {"pkg/tests/test_ünïcode.py": "def test_é():\n    run()\n"}, [["--json"], []], git=["."])

CS_TESTS = {"App.Tests/SampleTests.cs": """
    public class SampleTests
    {
        private readonly Calculator _sut = new Calculator();

        [Fact]
        public void One() { Assert.Equal(2, _sut.Add(1, 1)); }

        [Theory]
        [InlineData(1)]
        public void Two(int x) => Assert.Equal(x, _sut.Add(x, 0));

        [RealBackendFact]
        public async Task Three() { await _sut.RunAsync($"{{literal {1}}}"); }

        public void NotATest() { }
    }
"""}
case("check_csharp_only_passes", {**CS_TESTS, **EMPTY_BASELINE}, [["--check"], [], ["--json"]])
case("check_no_test_functions", {"pkg/tests/test_empty.py": "import os\n", **EMPTY_BASELINE}, [["--check"], ["--update-baseline"]])

ATTRIBUTES = "public class T\n{\n    [FactAttribute]\n    public void A() { }\n\n    [RealBackendTheory]\n    public void B() { }\n\n    [Trait(\"k\", \"v\"), NUnit.Framework.TestAttribute]\n    public void C() { }\n\n    [TestFixture]\n    public void D() { }\n}\n"
case("explicit_paths", {**WARNS, "App.Tests/AttributeTests.cs": ATTRIBUTES, "docs/notes.py": "X = 1\n", **EMPTY_BASELINE},
     [["--json", "pkg/tests/test_typo.py"], ["--check", "nope/"], ["--json", "./pkg"], ["--check", "docs"],
      ["--check", "docs/notes.py"], ["--check", "App.Tests"]])
