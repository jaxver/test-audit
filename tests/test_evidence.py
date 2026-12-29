"""Unit and integration tests for testaudit_evidence."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from testaudit import Finding
from testaudit_evidence import (
    SCHEMA_VERSION,
    attach_evidence,
    classify_test,
    load_evidence,
    merge_evidence,
    run_scratch_mutations,
)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_stdlib_only_imports() -> None:
    src = Path(__file__).resolve().parent.parent / "testaudit_evidence.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names


def test_fermut_adapter_first_kill_params_and_prefix(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    test_file = repo / "backend" / "tests" / "test_calc.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_a(): pass\ndef test_b(): pass\n", encoding="utf-8")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "fermut-selection.txt").write_text(
        "\n".join(
            [
                "tests/test_calc.py::test_a[case1]",
                "tests/test_calc.py::test_a[case2]",
                "tests/test_calc.py::test_b",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = _write_json(
        art_dir / "fermut-calc.json",
        {
            "config_hash": "abc123",
            "outcomes": [
                {
                    "status": "killed",
                    "killer": "tests/test_calc.py::test_a[case1]",
                    "mutant": {
                        "id": "m1",
                        "file": "app/calc.py",
                        "operator": "compare-op",
                        "line": 10,
                    },
                },
                {
                    "status": "survived",
                    "mutant": {
                        "id": "m2",
                        "file": "app/calc.py",
                        "operator": "number-shift",
                        "original": "1",
                        "replacement": "2",
                        "line": 12,
                    },
                },
                {
                    "status": "skipped",
                    "filter": "coverage",
                    "mutant": {"id": "m3", "file": "app/calc.py", "operator": "op", "line": 15},
                },
                {
                    "status": "killed",
                    "killer": "tests/test_deleted.py::test_gone",
                    "mutant": {"id": "m4", "file": "app/calc.py", "operator": "op", "line": 20},
                },
            ],
        },
    )

    ev = load_evidence([report], root=repo, evidence_root="backend")
    assert ev["schema"] == SCHEMA_VERSION
    assert ev["attribution"] == "first-kill"
    assert ev["scope"]["selected_tests"] == [
        "backend/tests/test_calc.py::test_a",
        "backend/tests/test_calc.py::test_b",
    ]

    test_a = ev["tests"]["backend/tests/test_calc.py::test_a"]
    assert test_a["kills"] == 1
    assert test_a["unique_kills"] is None
    assert test_a["params_seen"] == 3
    assert classify_test(test_a, ev["attribution"]) == "kills"

    test_b = ev["tests"]["backend/tests/test_calc.py::test_b"]
    assert test_b["kills"] == 0
    assert test_b["unique_kills"] is None
    assert classify_test(test_b, ev["attribution"]) == "selected-no-kill"

    gone = ev["tests"]["backend/tests/test_deleted.py::test_gone"]
    assert gone["unmapped"] is True
    assert classify_test(gone, ev["attribution"]) == "unmapped"

    survived = [m for m in ev["mutants"] if m["status"] == "survived"]
    assert survived[0]["survivor_hint"] == "[number-shift] 1 -> 2"


def test_stryker_adapter_all_killers_and_unique_kills(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "mutation-report.json",
        {
            "testFiles": {
                "Tests/CalcTests.cs": {
                    "tests": [
                        {"id": "t1", "name": "AddsNumbers"},
                        {"id": "t2", "name": "SharedOnly"},
                        {"id": "t3", "name": "NoKillTest(1)"},
                    ]
                }
            },
            "files": {
                "Src/Calc.cs": {
                    "mutants": [
                        {
                            "id": "m1",
                            "mutatorName": "Arithmetic",
                            "status": "Killed",
                            "location": {"start": {"line": 5}},
                            "killedBy": ["t1"],
                            "coveredBy": ["t1", "t2"],
                        },
                        {
                            "id": "m2",
                            "mutatorName": "Equality",
                            "status": "Killed",
                            "location": {"start": {"line": 8}},
                            "killedBy": ["t1", "t2"],
                            "coveredBy": ["t1", "t2"],
                        },
                        {
                            "id": "m3",
                            "mutatorName": "Boolean",
                            "status": "Survived",
                            "location": {"start": {"line": 11}},
                            "coveredBy": ["t3"],
                        },
                        {
                            "id": "m4",
                            "mutatorName": "Boolean",
                            "status": "NoCoverage",
                            "location": {"start": {"line": 14}},
                        },
                        {
                            "id": "m5",
                            "mutatorName": "Equality",
                            "status": "Killed",
                            "location": {"start": {"line": 18}},
                            "killedBy": ["missing-id"],
                        },
                    ]
                }
            },
        },
    )

    ev = load_evidence([report], evidence_root="cs")
    assert ev["attribution"] == "all-killers"

    t1 = ev["tests"]["cs/Tests/CalcTests.cs::AddsNumbers"]
    assert t1["kills"] == 2
    assert t1["unique_kills"] == 1
    assert classify_test(t1, ev["attribution"]) == "unique-kill"

    t2 = ev["tests"]["cs/Tests/CalcTests.cs::SharedOnly"]
    assert t2["kills"] == 1
    assert t2["unique_kills"] == 0
    assert classify_test(t2, ev["attribution"]) == "kills"

    t3 = ev["tests"]["cs/Tests/CalcTests.cs::NoKillTest"]
    assert t3["kills"] == 0
    assert t3["params_seen"] == 1
    assert classify_test(t3, ev["attribution"]) == "selected-no-kill"

    missing = ev["tests"]["cs/missing-id"]
    assert missing["unmapped"] is True
    assert classify_test(missing, ev["attribution"]) == "unmapped"


def test_stryker_without_per_test_coverage_falls_back_to_none(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "mutation-report.json",
        {
            "files": {
                "Src/Calc.cs": {
                    "mutants": [
                        {"id": "m1", "mutatorName": "Arithmetic", "status": "Killed"},
                    ]
                }
            }
        },
    )
    ev = load_evidence([report])
    assert ev["attribution"] == "none"
    assert classify_test(None, ev["attribution"]) == "unknown"


def test_cargo_mutants_adapter_attribution_none(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "outcomes.json",
        {
            "outcomes": [
                {"scenario": "Baseline", "summary": "Success"},
                {
                    "scenario": {
                        "Mutant": {
                            "name": "src/lib.rs:10:5: replace + with -",
                            "file": "src/lib.rs",
                            "span": {"start": {"line": 10, "column": 5}},
                            "genre": "BinaryOperator",
                        }
                    },
                    "summary": "CaughtMutant",
                },
                {
                    "scenario": {
                        "Mutant": {
                            "name": "src/lib.rs:15:5: replace == with !=",
                            "file": "src/lib.rs",
                            "span": {"start": {"line": 15, "column": 5}},
                            "genre": "BinaryOperator",
                        }
                    },
                    "summary": "MissedMutant",
                },
                {
                    "scenario": {
                        "Mutant": {
                            "name": "src/lib.rs:20:5: unviable",
                            "file": "src/lib.rs",
                            "span": {"start": {"line": 20, "column": 5}},
                            "genre": "FnValue",
                        }
                    },
                    "summary": "Unviable",
                },
            ]
        },
    )

    ev = load_evidence([report])
    assert ev["attribution"] == "none"
    assert ev["tests"] == {}
    assert [m["status"] for m in ev["mutants"]] == ["killed", "survived", "skipped"]
    assert classify_test(None, ev["attribution"]) == "unknown"


def test_prenormalized_evidence_enforces_first_kill_null_unique_kills(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "evidence.json",
        {
            "schema": SCHEMA_VERSION,
            "producer": {"tool": "custom"},
            "source": {},
            "attribution": "first-kill",
            "scope": {
                "language": "python",
                "test_root": ".",
                "targets": ["app/mod.py"],
                "selected_tests": ["tests/test_mod.py::test_one[p1]"],
            },
            "mutants": [],
            "tests": {
                "tests/test_mod.py::test_one[p1]": {
                    "selected": True,
                    "kills": 2,
                    "unique_kills": 2,
                }
            },
        },
    )

    ev = load_evidence([report])
    entry = ev["tests"]["tests/test_mod.py::test_one"]
    assert entry["kills"] == 2
    assert entry["unique_kills"] is None
    assert classify_test(entry, ev["attribution"]) == "kills"


def test_classify_all_five_states() -> None:
    assert classify_test({"selected": True, "kills": 2, "unique_kills": 1}, "all-killers") == "unique-kill"
    assert classify_test({"selected": True, "kills": 2, "unique_kills": 0}, "all-killers") == "kills"
    assert classify_test({"selected": True, "kills": 2, "unique_kills": None}, "first-kill") == "kills"
    assert classify_test({"selected": True, "kills": 0, "unique_kills": 0}, "all-killers") == "selected-no-kill"
    assert (
        classify_test({"selected": True, "kills": 0, "unique_kills": 0}, "all-killers", all_skipped=True) == "not-run"
    )
    assert classify_test(None, "first-kill") == "not-run"
    assert classify_test({"selected": False, "kills": 0, "unmapped": True}, "first-kill") == "unmapped"
    assert classify_test({"selected": True, "kills": 1}, "none") == "unknown"


def test_attach_evidence_corroboration_and_no_double_counting() -> None:
    evidence = {
        "schema": SCHEMA_VERSION,
        "attribution": "all-killers",
        "scope": {"targets": ["app/calc.py"], "selected_tests": []},
        "mutants": [
            {"id": "m0", "status": "killed", "killers": ["tests/test_calc.py::test_flagged_killer"]},
            {"id": "m1", "status": "skipped", "skip_reason": "coverage"},
            {"id": "m2", "status": "skipped", "skip_reason": "parity"},
        ],
        "tests": {
            "tests/test_calc.py::test_flagged_twice": {
                "selected": True,
                "kills": 0,
                "unique_kills": 0,
            },
            "tests/test_calc.py::test_flagged_killer": {
                "selected": True,
                "kills": 3,
                "unique_kills": 1,
            },
            "tests/test_calc.py::test_unflagged_unique": {
                "selected": True,
                "kills": 1,
                "unique_kills": 1,
            },
            "tests/test_calc.py::test_unflagged_nokill": {
                "selected": True,
                "kills": 0,
                "unique_kills": 0,
            },
        },
    }
    findings = [
        Finding("tests/test_calc.py", "test_flagged_twice", 10, "py-weak-assertion", "hint1"),
        Finding("tests/test_calc.py", "test_flagged_twice", 10, "py-constant-restated", "hint2"),
        Finding("tests/test_calc.py", "test_flagged_killer", 20, "py-name-claims-failure", "hint3"),
        Finding("tests/test_calc.py", "test_not_selected", 30, "py-no-assertions", "hint4"),
    ]

    attached = attach_evidence(findings, evidence)

    assert len(attached["findings"]) == 4
    assert [f["rule"] for f in attached["findings"]] == [
        "py-weak-assertion",
        "py-constant-restated",
        "py-name-claims-failure",
        "py-no-assertions",
    ]
    assert attached["findings"][0]["evidence"]["state"] == "selected-no-kill"
    assert "not proof of no value" in attached["findings"][0]["evidence"]["note"]
    assert attached["findings"][2]["evidence"]["state"] == "unique-kill"
    assert attached["findings"][2]["evidence"]["unique_kills"] == 1
    assert attached["findings"][3]["evidence"]["state"] == "not-run"

    evidence_only_tests = {item["test"]: item["state"] for item in attached["evidence_only"]}
    assert evidence_only_tests == {
        "tests/test_calc.py::test_unflagged_nokill": "selected-no-kill",
        "tests/test_calc.py::test_unflagged_unique": "unique-kill",
    }

    assert attached["summary"] == "2 of 3 flagged tests have evidence; 2 mutants skipped (coverage/parity)"


def test_run_scratch_mutations_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    calc_src = (
        "def classify(x: int) -> str:\n"
        "    if x < 0:\n"
        "        return 'neg'\n"
        "    if x == 10:\n"
        "        return 'ten'\n"
        "    return 'other'\n"
    )
    calc_path = repo / "app" / "calc.py"
    calc_path.write_text(calc_src, encoding="utf-8")

    test_src = (
        "from app.calc import classify\n\n"
        "def test_killing() -> None:\n"
        "    assert classify(-1) == 'neg'\n"
        "    assert classify(10) == 'ten'\n"
        "    assert classify(5) == 'other'\n\n"
        "def test_weak() -> None:\n"
        "    result = classify(10)\n"
        "    assert isinstance(result, object)\n"
    )
    (repo / "tests" / "test_calc.py").write_text(test_src, encoding="utf-8")

    ev = run_scratch_mutations(repo, ["app/calc.py"], max_mutants_per_file=20, timeout_s=10.0)

    assert calc_path.read_text(encoding="utf-8") == calc_src
    assert ev["schema"] == SCHEMA_VERSION
    assert ev["attribution"] == "all-killers"

    operators_seen = {m["operator"] for m in ev["mutants"]}
    assert operators_seen >= {
        "compare-op-swap",
        "boundary-shift",
        "return-none",
        "guard-skip",
    }

    killing_entry = ev["tests"]["tests/test_calc.py::test_killing"]
    weak_entry = ev["tests"]["tests/test_calc.py::test_weak"]
    assert killing_entry["kills"] >= 1
    assert killing_entry["unique_kills"] >= 1
    assert classify_test(killing_entry, ev["attribution"]) == "unique-kill"

    assert weak_entry["kills"] == 0
    assert weak_entry["unique_kills"] == 0
    assert classify_test(weak_entry, ev["attribution"]) == "selected-no-kill"


def test_run_scratch_mutations_rejects_escape_and_missing_target(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "app" / "calc.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")

    import pytest

    with pytest.raises(ValueError, match="repository-relative"):
        run_scratch_mutations(repo, [str(outside)], max_mutants_per_file=2)
    with pytest.raises(ValueError, match="escapes"):
        run_scratch_mutations(repo, ["../outside.py"], max_mutants_per_file=2)
    with pytest.raises(ValueError, match="not found"):
        run_scratch_mutations(repo, ["app/missing.py"], max_mutants_per_file=2)
    assert outside.read_text(encoding="utf-8") == "x = 1\n"


def test_run_scratch_mutations_excludes_prefailing_tests_from_killers(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "app" / "calc.py").write_text("def f(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calc import f\n\n"
        "def test_prefailing() -> None:\n"
        "    assert False\n\n"
        "def test_ok() -> None:\n"
        "    assert f(1) == 2\n",
        encoding="utf-8",
    )

    ev = run_scratch_mutations(repo, ["app/calc.py"], max_mutants_per_file=5, timeout_s=10.0)
    assert ev["tests"]["tests/test_calc.py::test_prefailing"]["kills"] == 0
    assert ev["tests"]["tests/test_calc.py::test_ok"]["kills"] >= 1


def test_malformed_outcomes_raises_value_error(tmp_path: Path) -> None:
    import pytest

    bad = _write_json(tmp_path / "bad.json", {"outcomes": [1]})
    with pytest.raises(ValueError, match="Malformed outcomes"):
        load_evidence([bad], root=tmp_path)


def test_ambiguous_empty_outcomes_raises_value_error(tmp_path: Path) -> None:
    import pytest

    empty = _write_json(tmp_path / "empty.json", {"outcomes": []})
    with pytest.raises(ValueError, match="Ambiguous empty outcomes"):
        load_evidence([empty], root=tmp_path)

    unknown = _write_json(tmp_path / "unknown.json", {"outcomes": [{"foo": "bar"}]})
    with pytest.raises(ValueError, match="Unrecognized outcomes format"):
        load_evidence([unknown], root=tmp_path)

    fermut_empty = _write_json(tmp_path / "fermut-empty.json", {"config_hash": "abc", "outcomes": []})
    ev = load_evidence([fermut_empty], root=tmp_path)
    assert ev["producer"]["tool"] == "fermut"
    assert ev["attribution"] == "first-kill"


def test_merge_evidence_preserves_per_test_attribution_with_none_bundle() -> None:
    stryker = {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "stryker"},
        "source": {},
        "attribution": "all-killers",
        "scope": {
            "language": "csharp",
            "test_root": ".",
            "targets": ["Src/Calc.cs"],
            "selected_tests": ["Tests/CalcTests.cs::Adds"],
        },
        "mutants": [{"id": "m1", "status": "killed", "killers": ["Tests/CalcTests.cs::Adds"]}],
        "tests": {
            "Tests/CalcTests.cs::Adds": {
                "selected": True,
                "kills": 1,
                "unique_kills": 1,
                "params_seen": 0,
            }
        },
    }
    cargo = {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "cargo-mutants"},
        "source": {},
        "attribution": "none",
        "scope": {
            "language": "rust",
            "test_root": ".",
            "targets": ["src/lib.rs"],
            "selected_tests": [],
        },
        "mutants": [{"id": "r1", "status": "killed", "killers": []}],
        "tests": {},
    }

    merged = merge_evidence([stryker, cargo])
    assert merged["attribution"] == "none"
    entry = merged["tests"]["Tests/CalcTests.cs::Adds"]
    assert entry["attribution"] == "all-killers"
    assert entry["unique_kills"] == 1

    attached = attach_evidence(
        [
            Finding("Tests/CalcTests.cs", "Adds", 10, "cs-weak", "hint"),
            Finding("src/lib.rs", "rust_test", 5, "rs-weak", "hint"),
        ],
        merged,
    )
    assert attached["findings"][0]["evidence"]["state"] == "unique-kill"
    assert attached["findings"][0]["evidence"]["unique_kills"] == 1
    assert attached["findings"][0]["evidence"]["attribution"] == "all-killers"
    assert attached["findings"][1]["evidence"]["state"] == "unknown"
    assert attached["findings"][1]["evidence"]["attribution"] == "none"


def test_run_scratch_mutations_tracks_parametrized_baseline_failures(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "app" / "calc.py").write_text("def f(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import f\n\n"
        "@pytest.mark.parametrize('x,expected', [(0, 999), (1, 2)])\n"
        "def test_param(x: int, expected: int) -> None:\n"
        "    assert f(x) == expected\n",
        encoding="utf-8",
    )

    ev = run_scratch_mutations(repo, ["app/calc.py"], max_mutants_per_file=5, timeout_s=10.0)
    assert ev["tests"]["tests/test_calc.py::test_param"]["kills"] >= 1
    assert any(m["status"] == "killed" for m in ev["mutants"])
