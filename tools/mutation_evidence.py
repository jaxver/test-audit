"""Offline mutation evidence adapters, classification, and scratch runner."""

from __future__ import annotations

import ast
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "test-audit-evidence/1"

_COMPARE_OP_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}

_FAILED_NODEID_RE = re.compile(r"^FAILED\s+(\S+)")


def _normalize_prefix(prefix: str | Path | None) -> str:
    if prefix is None:
        return ""
    return str(prefix).replace("\\", "/").strip("/")


def _apply_evidence_root(test_key: str, evidence_root: str) -> str:
    normalized = test_key.replace("\\", "/")
    if not evidence_root:
        return normalized
    if normalized == evidence_root or normalized.startswith(f"{evidence_root}/"):
        return normalized
    return f"{evidence_root}/{normalized.lstrip('/')}"


def _strip_param_suffix(nodeid: str) -> tuple[str, bool]:
    normalized = nodeid.replace("\\", "/").strip()
    if "::" not in normalized:
        idx = normalized.find("[")
        if idx != -1:
            return normalized[:idx], True
        return normalized, False
    head, tail = normalized.rsplit("::", 1)
    idx = tail.find("[")
    if idx != -1:
        return f"{head}::{tail[:idx]}", True
    return normalized, False


def _strip_stryker_params(name: str) -> tuple[str, bool]:
    cleaned = name.strip()
    for opener in ("(", "["):
        idx = cleaned.find(opener)
        if idx != -1:
            return cleaned[:idx].strip(), True
    return cleaned, False


def _is_unmapped_key(key: str, root: Path | None) -> bool:
    if "::" not in key:
        return True
    if root is not None:
        file_part = key.split("::", 1)[0]
        if not (root / file_part).is_file():
            return True
    return False


def _ensure_test_entry(tests: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    if key not in tests:
        tests[key] = {
            "selected": False,
            "kills": 0,
            "unique_kills": None,
            "params_seen": 0,
        }
    return tests[key]


def _normalize_fermut_status(status: str) -> str:
    if status == "timed_out":
        return "timeout"
    return status


def _load_fermut_selection(json_path: Path, evidence_root: str) -> list[tuple[str, bool]]:
    selection_path = json_path.parent / "fermut-selection.txt"
    if not selection_path.is_file():
        return []
    items: list[tuple[str, bool]] = []
    for raw_line in selection_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        base_key, had_param = _strip_param_suffix(line)
        items.append((_apply_evidence_root(base_key, evidence_root), had_param))
    return items


def _parse_fermut(path: Path, data: dict[str, Any], root: Path | None, evidence_root: str) -> dict[str, Any]:
    tests: dict[str, dict[str, Any]] = {}
    selected_tests: list[str] = []
    selected_seen: set[str] = set()
    targets: list[str] = []
    targets_seen: set[str] = set()

    for key, had_param in _load_fermut_selection(path, evidence_root):
        entry = _ensure_test_entry(tests, key)
        entry["selected"] = True
        if had_param:
            entry["params_seen"] += 1
        if _is_unmapped_key(key, root):
            entry["unmapped"] = True
        if key not in selected_seen:
            selected_seen.add(key)
            selected_tests.append(key)

    mutants: list[dict[str, Any]] = []
    for outcome in data.get("outcomes", []):
        status = _normalize_fermut_status(str(outcome.get("status", "errored")))
        mutant_meta = outcome.get("mutant") or {}
        file_path = str(mutant_meta.get("file", "")).replace("\\", "/")
        if file_path and file_path not in targets_seen:
            targets_seen.add(file_path)
            targets.append(file_path)

        killers: list[str] = []
        raw_killer = outcome.get("killer")
        if status == "killed" and raw_killer:
            base_key, had_param = _strip_param_suffix(str(raw_killer))
            full_key = _apply_evidence_root(base_key, evidence_root)
            killers.append(full_key)
            entry = _ensure_test_entry(tests, full_key)
            entry["kills"] += 1
            if had_param:
                entry["params_seen"] += 1
            if _is_unmapped_key(full_key, root):
                entry["unmapped"] = True

        mutant_record: dict[str, Any] = {
            "id": str(mutant_meta.get("id", "")),
            "file": file_path,
            "line": mutant_meta.get("line"),
            "operator": mutant_meta.get("operator"),
            "status": status,
            "skip_reason": outcome.get("filter"),
            "killers": killers,
        }
        if status == "survived":
            op = mutant_meta.get("operator", "")
            orig = mutant_meta.get("original", "")
            repl = mutant_meta.get("replacement", "")
            if orig or repl:
                mutant_record["survivor_hint"] = f"[{op}] {orig} -> {repl}".strip()
        if killers and tests[killers[0]].get("unmapped"):
            mutant_record["unmapped"] = True
        mutants.append(mutant_record)

    return {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "fermut"},
        "source": {"config_hash": data.get("config_hash")},
        "attribution": "first-kill",
        "scope": {
            "language": "python",
            "test_root": evidence_root or ".",
            "targets": targets,
            "selected_tests": selected_tests,
        },
        "mutants": mutants,
        "tests": tests,
    }


def _normalize_stryker_status(status: str) -> str:
    lowered = status.strip().lower()
    mapping = {
        "killed": "killed",
        "survived": "survived",
        "nocoverage": "skipped",
        "ignored": "skipped",
        "compileerror": "skipped",
        "runtimeerror": "errored",
        "timeout": "timeout",
        "pending": "skipped",
    }
    return mapping.get(lowered, "errored")


def _parse_stryker(data: dict[str, Any], root: Path | None, evidence_root: str) -> dict[str, Any]:
    tests: dict[str, dict[str, Any]] = {}
    id_to_key: dict[str, str] = {}
    selected_tests: list[str] = []
    selected_seen: set[str] = set()

    test_files = data.get("testFiles") or {}
    for test_file_path, file_info in test_files.items():
        norm_file = str(test_file_path).replace("\\", "/")
        for test_obj in file_info.get("tests", []):
            tid = str(test_obj.get("id", ""))
            raw_name = str(test_obj.get("name", tid))
            clean_name, had_param = _strip_stryker_params(raw_name)
            key = _apply_evidence_root(f"{norm_file}::{clean_name}", evidence_root)
            id_to_key[tid] = key
            entry = _ensure_test_entry(tests, key)
            entry["selected"] = True
            if had_param:
                entry["params_seen"] += 1
            if _is_unmapped_key(key, root):
                entry["unmapped"] = True
            if key not in selected_seen:
                selected_seen.add(key)
                selected_tests.append(key)

    files_dict = data.get("files") or {}
    has_per_test_attribution = False
    for file_info in files_dict.values():
        for mutant in file_info.get("mutants", []):
            if isinstance(mutant.get("killedBy"), list) or isinstance(mutant.get("coveredBy"), list):
                has_per_test_attribution = True
                break
        if has_per_test_attribution:
            break

    attribution = "all-killers" if has_per_test_attribution else "none"
    if attribution == "all-killers":
        for entry in tests.values():
            entry["unique_kills"] = 0

    targets: list[str] = []
    mutants: list[dict[str, Any]] = []

    for file_path, file_info in files_dict.items():
        norm_target = str(file_path).replace("\\", "/")
        targets.append(norm_target)
        for mutant in file_info.get("mutants", []):
            raw_status = str(mutant.get("status", "errored"))
            status = _normalize_stryker_status(raw_status)
            skip_reason = raw_status.lower() if status == "skipped" else None

            covered_ids = mutant.get("coveredBy") or []
            for cid in covered_ids:
                cid_str = str(cid)
                mapped = id_to_key.get(cid_str)
                if mapped is None:
                    mapped = _apply_evidence_root(cid_str, evidence_root)
                    entry = _ensure_test_entry(tests, mapped)
                    entry["unmapped"] = True
                else:
                    entry = _ensure_test_entry(tests, mapped)
                entry["selected"] = True
                if attribution == "all-killers" and entry["unique_kills"] is None:
                    entry["unique_kills"] = 0
                if mapped not in selected_seen:
                    selected_seen.add(mapped)
                    selected_tests.append(mapped)

            killer_ids = mutant.get("killedBy") or []
            killers: list[str] = []
            for kid in killer_ids:
                kid_str = str(kid)
                mapped = id_to_key.get(kid_str)
                if mapped is None:
                    mapped = _apply_evidence_root(kid_str, evidence_root)
                    entry = _ensure_test_entry(tests, mapped)
                    entry["unmapped"] = True
                else:
                    entry = _ensure_test_entry(tests, mapped)
                entry["selected"] = True
                if attribution == "all-killers" and entry["unique_kills"] is None:
                    entry["unique_kills"] = 0
                killers.append(mapped)
                if mapped not in selected_seen:
                    selected_seen.add(mapped)
                    selected_tests.append(mapped)

            unique_killers = list(dict.fromkeys(killers))
            if status == "killed" and attribution == "all-killers":
                for k in unique_killers:
                    tests[k]["kills"] += 1
                if len(unique_killers) == 1:
                    tests[unique_killers[0]]["unique_kills"] += 1

            loc = (mutant.get("location") or {}).get("start") or {}
            mutants.append(
                {
                    "id": str(mutant.get("id", "")),
                    "file": norm_target,
                    "line": loc.get("line"),
                    "operator": mutant.get("mutatorName"),
                    "status": status,
                    "skip_reason": skip_reason,
                    "killers": unique_killers,
                }
            )

    return {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "stryker"},
        "source": {},
        "attribution": attribution,
        "scope": {
            "language": "csharp",
            "test_root": evidence_root or ".",
            "targets": targets,
            "selected_tests": selected_tests,
        },
        "mutants": mutants,
        "tests": tests,
    }


def _parse_cargo_mutants(data: dict[str, Any], evidence_root: str) -> dict[str, Any]:
    targets: list[str] = []
    targets_seen: set[str] = set()
    mutants: list[dict[str, Any]] = []

    summary_map = {
        "CaughtMutant": ("killed", None),
        "MissedMutant": ("survived", None),
        "Unviable": ("skipped", "unviable"),
        "Timeout": ("timeout", None),
    }

    for outcome in data.get("outcomes", []):
        scenario = outcome.get("scenario")
        if not isinstance(scenario, dict) or "Mutant" not in scenario:
            continue
        mutant_info = scenario["Mutant"]
        file_path = str(mutant_info.get("file", "")).replace("\\", "/")
        if file_path and file_path not in targets_seen:
            targets_seen.add(file_path)
            targets.append(file_path)
        raw_summary = str(outcome.get("summary", ""))
        status, skip_reason = summary_map.get(raw_summary, ("errored", None))
        span_start = ((mutant_info.get("span") or {}).get("start")) or {}
        mutants.append(
            {
                "id": str(mutant_info.get("name", "")),
                "file": file_path,
                "line": span_start.get("line"),
                "operator": mutant_info.get("genre"),
                "status": status,
                "skip_reason": skip_reason,
                "killers": [],
            }
        )

    return {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "cargo-mutants"},
        "source": {},
        "attribution": "none",
        "scope": {
            "language": "rust",
            "test_root": evidence_root or ".",
            "targets": targets,
            "selected_tests": [],
        },
        "mutants": mutants,
        "tests": {},
    }


def _parse_normalized(data: dict[str, Any], root: Path | None, evidence_root: str) -> dict[str, Any]:
    attribution = str(data.get("attribution", "none"))
    raw_scope = data.get("scope") or {}
    raw_selected = raw_scope.get("selected_tests") or []

    tests: dict[str, dict[str, Any]] = {}
    selected_tests: list[str] = []
    for raw_key in raw_selected:
        base_key, had_param = _strip_param_suffix(str(raw_key))
        full_key = _apply_evidence_root(base_key, evidence_root)
        entry = _ensure_test_entry(tests, full_key)
        entry["selected"] = True
        if had_param:
            entry["params_seen"] += 1
        if full_key not in selected_tests:
            selected_tests.append(full_key)

    for raw_key, raw_entry in (data.get("tests") or {}).items():
        base_key, had_param = _strip_param_suffix(str(raw_key))
        full_key = _apply_evidence_root(base_key, evidence_root)
        entry = _ensure_test_entry(tests, full_key)
        entry["selected"] = bool(raw_entry.get("selected", entry["selected"]))
        entry["kills"] += int(raw_entry.get("kills", 0))
        entry["params_seen"] += int(raw_entry.get("params_seen", 0)) + (1 if had_param else 0)
        if attribution == "all-killers":
            uk = raw_entry.get("unique_kills")
            entry["unique_kills"] = (entry["unique_kills"] or 0) + (int(uk) if uk is not None else 0)
        else:
            entry["unique_kills"] = None
        if raw_entry.get("unmapped") or _is_unmapped_key(full_key, root):
            entry["unmapped"] = True

    mutants: list[dict[str, Any]] = []
    for mutant in data.get("mutants") or []:
        killers: list[str] = []
        for raw_killer in mutant.get("killers") or []:
            base_key, _ = _strip_param_suffix(str(raw_killer))
            killers.append(_apply_evidence_root(base_key, evidence_root))
        m_copy = dict(mutant)
        m_copy["killers"] = killers
        mutants.append(m_copy)

    return {
        "schema": SCHEMA_VERSION,
        "producer": dict(data.get("producer") or {}),
        "source": dict(data.get("source") or {}),
        "attribution": attribution,
        "scope": {
            "language": raw_scope.get("language", "unknown"),
            "test_root": raw_scope.get("test_root", evidence_root or "."),
            "targets": list(raw_scope.get("targets") or []),
            "selected_tests": selected_tests,
        },
        "mutants": mutants,
        "tests": tests,
    }


def _load_single_evidence(path: Path, root: Path | None, evidence_root: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Evidence file must contain a JSON object: {path}")

    if data.get("schema") == SCHEMA_VERSION:
        return _parse_normalized(data, root, evidence_root)

    if isinstance(data.get("outcomes"), list):
        outcomes = data["outcomes"]
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                raise ValueError(f"Malformed outcomes entry in evidence: {path}")
            if "scenario" in outcome:
                return _parse_cargo_mutants(data, evidence_root)
        if not outcomes:
            if "config_hash" in data or (path.parent / "fermut-selection.txt").is_file():
                return _parse_fermut(path, data, root, evidence_root)
            raise ValueError(f"Ambiguous empty outcomes in evidence: {path}")
        if any("mutant" in outcome for outcome in outcomes):
            return _parse_fermut(path, data, root, evidence_root)
        raise ValueError(f"Unrecognized outcomes format in evidence: {path}")

    if isinstance(data.get("files"), dict):
        return _parse_stryker(data, root, evidence_root)

    raise ValueError(f"Unrecognized mutation evidence format: {path}")


def merge_evidence(bundles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple normalized evidence bundles into a single bundle."""
    return _merge_evidence(list(bundles))


def _merge_evidence(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    if len(bundles) == 1:
        return bundles[0]

    attr_rank = {"none": 0, "first-kill": 1, "all-killers": 2}
    attributions = {b["attribution"] for b in bundles}
    merged_attribution = min(attributions, key=lambda a: attr_rank.get(a, 0))

    merged_tests: dict[str, dict[str, Any]] = {}
    merged_mutants: list[dict[str, Any]] = []
    merged_targets: list[str] = []
    targets_seen: set[str] = set()
    merged_selected: list[str] = []
    selected_seen: set[str] = set()

    for bundle in bundles:
        bundle_attr = str(bundle.get("attribution", "none"))
        merged_mutants.extend(bundle.get("mutants", []))
        scope = bundle.get("scope", {})
        for t in scope.get("targets", []):
            if t not in targets_seen:
                targets_seen.add(t)
                merged_targets.append(t)
        for s in scope.get("selected_tests", []):
            if s not in selected_seen:
                selected_seen.add(s)
                merged_selected.append(s)

        for key, entry in bundle.get("tests", {}).items():
            entry_attr = str(entry.get("attribution") or bundle_attr)
            if key not in merged_tests:
                target = _ensure_test_entry(merged_tests, key)
                target["attribution"] = entry_attr
            else:
                target = merged_tests[key]
                prev_attr = str(target.get("attribution") or entry_attr)
                if attr_rank.get(entry_attr, 0) < attr_rank.get(prev_attr, 0):
                    target["attribution"] = entry_attr
            target["selected"] = target["selected"] or bool(entry.get("selected"))
            target["kills"] += int(entry.get("kills", 0))
            target["params_seen"] += int(entry.get("params_seen", 0))
            if entry.get("unmapped"):
                target["unmapped"] = True
            if target["attribution"] == "all-killers":
                uk = entry.get("unique_kills")
                target["unique_kills"] = (target["unique_kills"] or 0) + (int(uk) if uk is not None else 0)
            else:
                target["unique_kills"] = None

    first_scope = bundles[0].get("scope", {})
    return {
        "schema": SCHEMA_VERSION,
        "producer": dict(bundles[0].get("producer") or {}),
        "source": dict(bundles[0].get("source") or {}),
        "attribution": merged_attribution,
        "scope": {
            "language": first_scope.get("language", "unknown"),
            "test_root": first_scope.get("test_root", "."),
            "targets": merged_targets,
            "selected_tests": merged_selected,
        },
        "mutants": merged_mutants,
        "tests": merged_tests,
    }


def load_evidence(
    paths: Sequence[str | Path] | str | Path,
    root: Path | str | None = None,
    evidence_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and normalize one or more mutation evidence files into test-audit-evidence/1."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not path_list:
        raise ValueError("At least one evidence path is required")
    resolved_root = Path(root).resolve() if root is not None else None
    norm_prefix = _normalize_prefix(evidence_root)
    bundles = [_load_single_evidence(p, resolved_root, norm_prefix) for p in path_list]
    return _merge_evidence(bundles)


def classify_test(
    test_entry: dict[str, Any] | None,
    attribution: str,
    *,
    all_skipped: bool = False,
) -> str:
    """Classify a single test's mutation evidence into an explicit state."""
    if attribution == "none":
        return "unknown"
    if test_entry is None:
        return "not-run"
    if test_entry.get("unmapped"):
        return "unmapped"
    kills = int(test_entry.get("kills", 0))
    unique_kills = test_entry.get("unique_kills")
    if attribution == "all-killers" and unique_kills is not None and int(unique_kills) >= 1:
        return "unique-kill"
    if kills >= 1:
        return "kills"
    if all_skipped:
        return "not-run"
    if test_entry.get("selected"):
        return "selected-no-kill"
    return "not-run"


def _note_for_state(state: str, attribution: str) -> str:
    if state == "unique-kill":
        return "kill evidence: keep or strengthen; do not delete (unique kill)"
    if state == "kills":
        if attribution == "first-kill":
            return "kill evidence: keep or strengthen; do not delete (first-kill only, not proven unique)"
        return "kill evidence: keep or strengthen; do not delete (shared kill)"
    if state == "selected-no-kill":
        return "corroborated: selected with 0 recorded kills (no-kill is not proof of no value)"
    if state == "not-run":
        return "not run or all mutants skipped; no mutation evidence"
    if state == "unmapped":
        return "killer id could not be mapped to scanned test"
    return "mutation tool provides no per-test attribution"


def _finding_to_dict(finding: Any) -> dict[str, Any]:
    if isinstance(finding, dict):
        return dict(finding)
    if is_dataclass(finding):
        return asdict(finding)
    return {
        "path": finding.path,
        "test": finding.test,
        "line": finding.line,
        "rule": finding.rule,
        "hint": finding.hint,
    }


def _resolve_test_entry(
    key: str,
    tests: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any] | None]:
    norm_key = key.replace("\\", "/")
    if norm_key in tests:
        return norm_key, tests[norm_key]
    base_key, _ = _strip_param_suffix(norm_key)
    if base_key in tests:
        return base_key, tests[base_key]
    return norm_key, None


def attach_evidence(findings: Iterable[Any], evidence: dict[str, Any]) -> dict[str, Any]:
    """Enrich findings with corroborating mutation evidence without altering counts or exit codes."""
    attribution = str(evidence.get("attribution", "none"))
    tests = evidence.get("tests") or {}
    mutants = evidence.get("mutants") or []
    all_skipped = bool(mutants) and all(m.get("status") == "skipped" for m in mutants)

    enriched_findings: list[dict[str, Any]] = []
    flagged_keys: set[str] = set()
    flagged_with_evidence: set[str] = set()

    for raw_finding in findings:
        fdict = _finding_to_dict(raw_finding)
        raw_key = f"{str(fdict.get('path', '')).replace(chr(92), '/')}::{fdict.get('test', '')}"
        resolved_key, entry = _resolve_test_entry(raw_key, tests)
        flagged_keys.add(resolved_key)
        entry_attribution = str(entry.get("attribution") or attribution) if entry else attribution

        state = classify_test(entry, entry_attribution, all_skipped=all_skipped)
        kills = int(entry.get("kills", 0)) if entry else 0
        unique_kills = entry.get("unique_kills") if (entry and entry_attribution == "all-killers") else None

        if state in {"unique-kill", "kills", "selected-no-kill"}:
            flagged_with_evidence.add(resolved_key)

        fdict["evidence"] = {
            "state": state,
            "kills": kills,
            "unique_kills": unique_kills,
            "attribution": entry_attribution,
            "note": _note_for_state(state, entry_attribution),
        }
        enriched_findings.append(fdict)

    evidence_only: list[dict[str, Any]] = []
    for key in sorted(tests):
        if key in flagged_keys:
            continue
        entry = tests[key]
        entry_attribution = str(entry.get("attribution") or attribution)
        state = classify_test(entry, entry_attribution, all_skipped=all_skipped)
        if state in {"selected-no-kill", "unique-kill"}:
            evidence_only.append(
                {
                    "test": key,
                    "state": state,
                    "kills": int(entry.get("kills", 0)),
                    "unique_kills": entry.get("unique_kills") if entry_attribution == "all-killers" else None,
                    "attribution": entry_attribution,
                    "note": _note_for_state(state, entry_attribution),
                }
            )

    skip_counts: dict[str, int] = {}
    total_skipped = 0
    for mutant in mutants:
        if mutant.get("status") == "skipped":
            total_skipped += 1
            reason = str(mutant.get("skip_reason") or "unknown")
            skip_counts[reason] = skip_counts.get(reason, 0) + 1

    if total_skipped:
        reasons = "/".join(sorted(skip_counts))
        skip_text = f"{total_skipped} mutants skipped ({reasons})"
    else:
        skip_text = "0 mutants skipped"

    summary = f"{len(flagged_with_evidence)} of {len(flagged_keys)} flagged tests have evidence; {skip_text}"
    return {
        "findings": enriched_findings,
        "evidence_only": evidence_only,
        "summary": summary,
    }


def _is_int_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)


def _is_guard_stmt(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If) or node.orelse or len(node.body) != 1:
        return False
    return isinstance(node.body[0], (ast.Return, ast.Raise))


def _generate_python_mutants(source: str, rel_path: str, max_mutants: int) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in mutation target {rel_path}: {exc}") from exc
    mutants: list[dict[str, Any]] = []

    for idx, node in enumerate(ast.walk(tree)):
        if len(mutants) >= max_mutants:
            break

        if isinstance(node, ast.Compare) and node.ops:
            op_type = type(node.ops[0])
            if op_type in _COMPARE_OP_SWAPS:
                mutated = copy.deepcopy(tree)
                target = list(ast.walk(mutated))[idx]
                if not isinstance(target, ast.Compare):
                    continue
                target.ops[0] = _COMPARE_OP_SWAPS[op_type]()
                ast.fix_missing_locations(mutated)
                mutants.append(
                    {
                        "id": f"{rel_path}:{getattr(node, 'lineno', 0)}:compare-op-swap:{len(mutants)}",
                        "file": rel_path,
                        "line": getattr(node, "lineno", 0),
                        "operator": "compare-op-swap",
                        "source": ast.unparse(mutated),
                    }
                )
                continue

        if _is_int_constant(node) and isinstance(node, ast.Constant):
            mutated = copy.deepcopy(tree)
            target = list(ast.walk(mutated))[idx]
            if not isinstance(target, ast.Constant):
                continue
            target.value = int(node.value) + 1
            ast.fix_missing_locations(mutated)
            mutants.append(
                {
                    "id": f"{rel_path}:{getattr(node, 'lineno', 0)}:boundary-shift:{len(mutants)}",
                    "file": rel_path,
                    "line": getattr(node, "lineno", 0),
                    "operator": "boundary-shift",
                    "source": ast.unparse(mutated),
                }
            )
            continue

        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                mutated = copy.deepcopy(tree)
                target = list(ast.walk(mutated))[idx]
                if not isinstance(target, ast.Return):
                    continue
                target.value = ast.Constant(value=None)
                ast.fix_missing_locations(mutated)
                mutants.append(
                    {
                        "id": f"{rel_path}:{getattr(node, 'lineno', 0)}:return-none:{len(mutants)}",
                        "file": rel_path,
                        "line": getattr(node, "lineno", 0),
                        "operator": "return-none",
                        "source": ast.unparse(mutated),
                    }
                )
                continue

        if isinstance(node, ast.If):
            if _is_guard_stmt(node):
                mutated = copy.deepcopy(tree)
                target = list(ast.walk(mutated))[idx]
                if not isinstance(target, ast.If):
                    continue
                target.test = ast.Constant(value=False)
                ast.fix_missing_locations(mutated)
                mutants.append(
                    {
                        "id": f"{rel_path}:{getattr(node, 'lineno', 0)}:guard-skip:{len(mutants)}",
                        "file": rel_path,
                        "line": getattr(node, "lineno", 0),
                        "operator": "guard-skip",
                        "source": ast.unparse(mutated),
                    }
                )
                continue

            mutated = copy.deepcopy(tree)
            target = list(ast.walk(mutated))[idx]
            if not isinstance(target, ast.If):
                continue
            target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
            ast.fix_missing_locations(mutated)
            mutants.append(
                {
                    "id": f"{rel_path}:{getattr(node, 'lineno', 0)}:negate-condition:{len(mutants)}",
                    "file": rel_path,
                    "line": getattr(node, "lineno", 0),
                    "operator": "negate-condition",
                    "source": ast.unparse(mutated),
                }
            )

    return mutants


def _parse_pytest_failures(output: str) -> list[str]:
    failures: list[str] = []
    seen: set[str] = set()
    for line in output.splitlines():
        match = _FAILED_NODEID_RE.match(line.strip())
        if match:
            nodeid = match.group(1)
            if nodeid not in seen:
                seen.add(nodeid)
                failures.append(nodeid)
    return failures


def _collect_pytest_tests(scratch_root: Path, timeout_s: float) -> list[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=scratch_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    selected: list[str] = []
    seen: set[str] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or "::" not in line or line.startswith(("<", "=", "-")):
            continue
        base_key, _ = _strip_param_suffix(line)
        if base_key not in seen:
            seen.add(base_key)
            selected.append(base_key)
    return selected


def run_scratch_mutations(
    root: Path | str,
    targets: Sequence[str | Path],
    test_cmd: Sequence[str] | None = None,
    max_mutants_per_file: int = 20,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Run allowlisted Python AST mutations in an isolated scratch copy and return all-killers evidence."""
    src_root = Path(root).resolve()
    cmd = list(test_cmd) if test_cmd is not None else [sys.executable, "-m", "pytest", "-v", "--tb=no", "--no-header"]
    ignored = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "node_modules")

    with tempfile.TemporaryDirectory(prefix="testaudit-mut-") as tmpdir:
        scratch_root = Path(tmpdir) / "repo"
        shutil.copytree(src_root, scratch_root, ignore=ignored)
        scratch_resolved = scratch_root.resolve()

        selected_tests = _collect_pytest_tests(scratch_root, max(timeout_s * 6, 60.0))
        base_proc = subprocess.run(
            cmd,
            cwd=scratch_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=max(timeout_s * 6, 60.0),
        )
        baseline_failures = (
            set(_parse_pytest_failures(base_proc.stdout + "\n" + base_proc.stderr))
            if base_proc.returncode != 0
            else set()
        )
        tests: dict[str, dict[str, Any]] = {}
        for key in selected_tests:
            entry = _ensure_test_entry(tests, key)
            entry["selected"] = True
            entry["unique_kills"] = 0

        mutants_out: list[dict[str, Any]] = []
        norm_targets: list[str] = []

        for raw_target in targets:
            if Path(raw_target).is_absolute():
                raise ValueError(f"Mutation target must be repository-relative: {raw_target}")
            rel_target = str(raw_target).replace("\\", "/")
            target_path = (scratch_root / rel_target).resolve()
            if not target_path.is_relative_to(scratch_resolved):
                raise ValueError(f"Mutation target escapes repository root: {raw_target}")
            if not target_path.is_file():
                raise ValueError(f"Mutation target not found: {rel_target}")
            norm_targets.append(rel_target)

            original_source = target_path.read_text(encoding="utf-8")
            generated = _generate_python_mutants(original_source, rel_target, max_mutants_per_file)

            for mutant in generated:
                status = "survived"
                killers: list[str] = []
                try:
                    target_path.write_text(mutant["source"], encoding="utf-8")
                    proc = subprocess.run(
                        cmd,
                        cwd=scratch_root,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                    if proc.returncode == 0:
                        status = "survived"
                    else:
                        killers_seen: set[str] = set()
                        for nodeid in _parse_pytest_failures(proc.stdout + "\n" + proc.stderr):
                            if nodeid in baseline_failures:
                                continue
                            base_key, _ = _strip_param_suffix(nodeid)
                            if base_key not in killers_seen:
                                killers_seen.add(base_key)
                                killers.append(base_key)
                        status = "killed" if killers else "errored"
                except subprocess.TimeoutExpired:
                    status = "timeout"
                finally:
                    target_path.write_text(original_source, encoding="utf-8")

                for killer in killers:
                    entry = _ensure_test_entry(tests, killer)
                    entry["selected"] = True
                    if entry["unique_kills"] is None:
                        entry["unique_kills"] = 0
                    entry["kills"] += 1
                    if killer not in selected_tests:
                        selected_tests.append(killer)
                if len(killers) == 1:
                    tests[killers[0]]["unique_kills"] += 1

                mutants_out.append(
                    {
                        "id": mutant["id"],
                        "file": mutant["file"],
                        "line": mutant["line"],
                        "operator": mutant["operator"],
                        "status": status,
                        "skip_reason": None,
                        "killers": killers,
                    }
                )

    return {
        "schema": SCHEMA_VERSION,
        "producer": {"tool": "test-audit-scratch"},
        "source": {},
        "attribution": "all-killers",
        "scope": {
            "language": "python",
            "test_root": ".",
            "targets": norm_targets,
            "selected_tests": selected_tests,
        },
        "mutants": mutants_out,
        "tests": tests,
    }
