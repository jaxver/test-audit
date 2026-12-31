"""Zero-plugin-dependency Python test-order dependence probe."""
from __future__ import annotations

import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_OK_STATUSES = {"PASSED", "XPASS"}
_NON_FAILING_STATUSES = {"PASSED", "XPASS", "SKIPPED", "XFAIL"}
_SKIPPED_STATUSES = {"SKIPPED", "XFAIL"}
_STATUS_RE = re.compile(r"^(?P<nodeid>.+?::.+?)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_STATUS_PREFIX_RE = re.compile(r"^(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(?P<nodeid>.+::.+)$")
_ANY_STATUS_RE = re.compile(r"\b(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")


def classify_order_outcome(
    normal_ok: bool,
    reversed_ok: bool,
    isolated_ok: bool,
    shuffle_oks: list[bool] | tuple[bool, ...],
) -> str:
    if normal_ok and not isolated_ok:
        return "order-dependent-victim"
    if isolated_ok and (not normal_ok or not reversed_ok or not all(shuffle_oks)):
        return "order-dependent-brittle"
    if not normal_ok and not reversed_ok and not isolated_ok:
        return "consistent-fail"
    return "stable"


def _normalize_result(result: Any) -> tuple[int, str, str]:
    if result is None:
        return 0, "", ""
    if isinstance(result, dict):
        return (
            int(result.get("returncode", result.get("rc", 0))),
            str(result.get("stdout", "")),
            str(result.get("stderr", "")),
        )
    if isinstance(result, tuple):
        vals = list(result) + [0, "", ""]
        return int(vals[0]), str(vals[1] or ""), str(vals[2] or "")
    return (
        int(getattr(result, "returncode", getattr(result, "rc", 0))),
        str(getattr(result, "stdout", "") or ""),
        str(getattr(result, "stderr", "") or ""),
    )


def _invoke_runner(
    runner: Any,
    cmd: list[str],
    cwd: Path,
    timeout: float,
) -> tuple[int, str, str]:
    if runner is None:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124, "", "timeout"
        return _normalize_result(proc)
    attempts = (
        lambda: runner(cmd, cwd=cwd, timeout=timeout),
        lambda: runner(cmd, cwd=str(cwd), timeout=timeout),
        lambda: runner(cmd, cwd, timeout),
        lambda: runner(cmd),
    )
    last_err: TypeError | None = None
    for attempt in attempts:
        try:
            result = attempt()
            return _normalize_result(result)
        except TypeError as exc:
            last_err = exc
            continue
    assert last_err is not None
    raise last_err


def _cmd(python_bin: str, args: list[str]) -> list[str]:
    return [python_bin, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", *args]


def _parse_nodeids(stdout: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or "::" not in line:
            continue
        if line.startswith(("=", "-", "no tests ran", "collected ")):
            continue
        m = _STATUS_RE.match(line) or _STATUS_PREFIX_RE.match(line)
        token = m.group("nodeid").strip() if m else line
        if "::" not in token or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def _parse_statuses(stdout: str, nodeids: list[str]) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or "::" not in line:
            continue
        m = _STATUS_RE.match(line)
        if m:
            statuses[m.group("nodeid")] = m.group("status")
            continue
        m = _STATUS_PREFIX_RE.match(line)
        if m:
            statuses[m.group("nodeid")] = m.group("status")
            continue
        for nid in nodeids:
            if nid in line:
                sm = _ANY_STATUS_RE.search(line)
                if sm:
                    statuses[nid] = sm.group(1)
                    break
    return statuses


def _status_ok(
    statuses: dict[str, str],
    returncode: int,
    nodeid: str,
) -> bool:
    status = statuses.get(nodeid)
    if status is None:
        return returncode == 0
    return status in _NON_FAILING_STATUSES


def probe_pytest_file_order(
    repo_dir: str | Path,
    test_file: str,
    *,
    python_bin: str | None = None,
    timeout_s: float = 60,
    seeds: tuple[int, ...] | list[int] = (1, 2),
    runner: Any = None,
) -> dict[str, Any]:
    """Probe one pytest file for order-dependent victims and brittle tests."""
    started = time.monotonic()
    repo = Path(repo_dir)
    py = python_bin or sys.executable
    seed_list = [int(s) for s in seeds]
    collect_cmd = _cmd(py, ["--collect-only", "-q", test_file])
    rc, out, _err = _invoke_runner(runner, collect_cmd, repo, timeout_s)
    nodeids = _parse_nodeids(out) if rc == 0 else []
    if not nodeids:
        elapsed = time.monotonic() - started
        return {
            "test_file": test_file,
            "nodeids": [],
            "tests": {},
            "classifications": {},
            "counts": {},
            "elapsed_s": elapsed,
            "elapsed_seconds": elapsed,
            "error": "no_tests_collected",
        }

    normal_cmd = _cmd(py, ["-v", "--tb=no", *nodeids])
    nrc, nout, _ = _invoke_runner(runner, normal_cmd, repo, timeout_s)
    normal_statuses = _parse_statuses(nout, nodeids)
    normal_ok = {nid: _status_ok(normal_statuses, nrc, nid) for nid in nodeids}

    reversed_cmd = _cmd(py, ["-v", "--tb=no", *list(reversed(nodeids))])
    rrc, rout, _ = _invoke_runner(runner, reversed_cmd, repo, timeout_s)
    reversed_statuses = _parse_statuses(rout, nodeids)
    reversed_ok = {nid: _status_ok(reversed_statuses, rrc, nid) for nid in nodeids}

    def _is_skipped(nid: str) -> bool:
        return (
            normal_statuses.get(nid) in _SKIPPED_STATUSES
            or reversed_statuses.get(nid) in _SKIPPED_STATUSES
        )

    candidates = [
        nid for nid in nodeids
        if not _is_skipped(nid) and ((normal_ok[nid] != reversed_ok[nid]) or not normal_ok[nid])
    ]

    shuffle_statuses: list[tuple[int, dict[str, str]]] = []
    if candidates:
        for seed in seed_list:
            order = list(nodeids)
            random.Random(seed).shuffle(order)
            scmd = _cmd(py, ["-v", "--tb=no", *order])
            src, sout, _ = _invoke_runner(runner, scmd, repo, timeout_s)
            shuffle_statuses.append((src, _parse_statuses(sout, nodeids)))

    tests: dict[str, dict[str, Any]] = {}
    for nid in nodeids:
        n_ok = normal_ok[nid]
        rev_ok = reversed_ok[nid]
        if nid not in candidates:
            cls = classify_order_outcome(n_ok, rev_ok, n_ok, [n_ok] * len(seed_list))
            tests[nid] = {
                "classification": cls,
                "normal_ok": n_ok,
                "reversed_ok": rev_ok,
                "isolated_ok": n_ok,
                "shuffle_oks": [n_ok] * len(seed_list),
                "status": normal_statuses.get(nid, ""),
            }
            continue
        irc, iout, _ = _invoke_runner(
            runner, _cmd(py, ["-v", "--tb=no", nid]), repo, timeout_s
        )
        istatuses = _parse_statuses(iout, [nid])
        iso_ok = _status_ok(istatuses, irc, nid)
        shuffle_oks = [
            _status_ok(statuses, rc_s, nid) for rc_s, statuses in shuffle_statuses
        ]
        cls = classify_order_outcome(n_ok, rev_ok, iso_ok, shuffle_oks)
        tests[nid] = {
            "classification": cls,
            "normal_ok": n_ok,
            "reversed_ok": rev_ok,
            "isolated_ok": iso_ok,
            "shuffle_oks": shuffle_oks,
            "status": normal_statuses.get(nid, ""),
        }

    counts = Counter(item["classification"] for item in tests.values())
    elapsed = time.monotonic() - started
    return {
        "test_file": test_file,
        "nodeids": nodeids,
        "tests": tests,
        "classifications": {nid: item["classification"] for nid, item in tests.items()},
        "counts": dict(counts),
        "elapsed_s": elapsed,
        "elapsed_seconds": elapsed,
    }
