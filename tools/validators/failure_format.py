"""Shared agent-readable failure formatting for static validators.

Every failure renders as::

    FAIL <check-id> - <path>:<line> <message>
    Remedy: <what to do>

and every validator ends with ``<check-id>: scanned N, violations M``.
A validator that scanned zero items fails closed with :func:`zero_scan_failure`.
Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TextIO


class ToolError(Exception):
    """Raised when a validator cannot make a reliable decision (exit 2)."""


@dataclass(frozen=True)
class Failure:
    check_id: str
    path: str
    message: str
    remedy: str
    line: int | None = None

    def render(self) -> str:
        location = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"FAIL {self.check_id} - {location} {self.message}\nRemedy: {self.remedy}"


def summary_line(check_id: str, scanned: int, violations: int) -> str:
    return f"{check_id}: scanned {scanned}, violations {violations}"


def zero_scan_failure(check_id: str, target: str, remedy: str) -> Failure:
    return Failure(
        check_id=check_id,
        path=target,
        message="scanned zero items; a vacuous pass hides a broken scanner",
        remedy=remedy,
    )


def emit(
    check_id: str,
    scanned: int,
    failures: Sequence[Failure],
    stream: TextIO | None = None,
) -> int:
    out = stream or sys.stdout
    for failure in failures:
        print(failure.render(), file=out)
    print(summary_line(check_id, scanned, len(failures)), file=out)
    return 1 if failures else 0
