"""Black-box conformance runner. usage: python conformance/run.py [--write] -- CMD...

Each case is cases/<name>/{case.json, repo/}. The command is run as CMD --root <copy of repo> <args>.
--write records the current command's behaviour as expected (only for the Python reference).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = ".test-audit-baseline.json"


def run_case(case: Path, cmd: list[str]) -> dict:
    spec = json.loads((case / "case.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        shutil.copytree(case / "repo", root)
        if spec.get("git"):
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", "--", *spec["git"]], cwd=root, check=True)
        for rel in spec.get("unreadable", []):
            os.chmod(root / rel, 0)
        steps = []
        for args in spec["steps"]:
            p = subprocess.run([*cmd, "--root", str(root), *args], capture_output=True, text=True, timeout=120, check=False)
            step = {"args": args, "exit": p.returncode}
            if p.returncode == 2:
                step["stderr_nonempty"] = bool(p.stderr.strip())
            elif "--json" in args:
                step["json"] = json.loads(p.stdout)
            else:
                step["stdout"] = p.stdout.replace(str(root), "<root>").splitlines()
            baseline = root / BASELINE
            if "--update-baseline" in args and baseline.is_file():
                step["baseline"] = json.loads(baseline.read_text(encoding="utf-8"))
            steps.append(step)
    return {"steps": steps}


def main(argv: list[str]) -> int:
    write = "--write" in argv[: argv.index("--")]
    cmd = argv[argv.index("--") + 1 :]
    failed = []
    cases = sorted(p for p in (HERE / "cases").iterdir() if p.is_dir())
    for case in cases:
        got = run_case(case, cmd)
        expected = case / "expected.json"
        if write:
            expected.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
        elif got != json.loads(expected.read_text(encoding="utf-8")):
            failed.append(case.name)
            want = json.loads(expected.read_text(encoding="utf-8"))
            for a, b in zip(want["steps"], got["steps"]):
                if a != b:
                    print(f"FAIL {case.name} {a['args']}\n  expected {json.dumps(a)[:600]}\n  got      {json.dumps(b)[:600]}")
    print(f"conformance: {len(cases) - len(failed)}/{len(cases)} cases pass")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
