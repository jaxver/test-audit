"""Shared shrink-only ratchet baseline engine for static validators.

A baseline JSON maps ``{"version": 1, "counts": {<rule_id>: {<rel_path>: <int>}}}``.
- If observed count > baseline allowance (default 0): FAIL (regression).
- If observed count < baseline allowance: FAIL (stale baseline; re-run with ``--write-baseline`` to lock in gains).
- ``write_baseline`` refuses to raise any allowance unless ``allow_growth=True``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tools.validators.failure_format import Failure, ToolError

Key = tuple[str, str]


@dataclass(frozen=True)
class SampleHit:
    line: int
    message: str
    remedy: str


def load_baseline(path: Path) -> dict[Key, int]:
    if not path.is_file():
        raise ToolError(f"baseline missing: {path}; generate it with --write-baseline")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_counts = payload["counts"]
        result: dict[Key, int] = {}
        for rule_id, by_path in raw_counts.items():
            for rel_path, count in by_path.items():
                val = int(count)
                if val < 0:
                    raise ValueError(f"negative baseline count for {rule_id} {rel_path}")
                if val > 0:
                    result[(str(rule_id), str(rel_path))] = val
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ToolError(f"baseline {path} is unreadable: {exc}") from exc


def write_baseline(
    path: Path,
    observed: Counter[Key],
    *,
    allow_growth: bool = False,
) -> None:
    if path.is_file() and not allow_growth:
        current = load_baseline(path)
        raised = [
            f"{rule_id} {rel_path} ({current.get((rule_id, rel_path), 0)} -> {count})"
            for (rule_id, rel_path), count in sorted(observed.items())
            if count > current.get((rule_id, rel_path), 0)
        ]
        if raised:
            raise ToolError(
                f"refusing to raise baseline for: {', '.join(raised[:10])}; "
                "fix the new findings or pass --allow-growth"
            )
    tree: dict[str, dict[str, int]] = {}
    for (rule_id, rel_path), count in sorted(observed.items()):
        if count > 0:
            tree.setdefault(rule_id, {})[rel_path] = int(count)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "counts": tree}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def compare_baseline(
    check_id: str,
    observed: Counter[Key],
    first_hit: dict[Key, SampleHit],
    baseline: dict[Key, int],
    *,
    baseline_rel: str,
    lock_in_cmd: str,
) -> list[Failure]:
    failures: list[Failure] = []
    for key, found in sorted(observed.items()):
        rule_id, rel_path = key
        allowed = baseline.get(key, 0)
        if found > allowed:
            sample = first_hit[key]
            failures.append(
                Failure(
                    check_id=check_id,
                    path=rel_path,
                    line=sample.line,
                    message=f"{rule_id}: {found} finding(s), baseline allows {allowed}; first: {sample.message}",
                    remedy=sample.remedy,
                )
            )
    for key, allowed in sorted(baseline.items()):
        rule_id, rel_path = key
        found = observed.get(key, 0)
        if found < allowed:
            failures.append(
                Failure(
                    check_id=check_id,
                    path=baseline_rel,
                    message=f"STALE baseline entry {rule_id} {rel_path}: recorded {allowed}, found {found}",
                    remedy=f"lock the gain in: {lock_in_cmd}",
                )
            )
    return failures
