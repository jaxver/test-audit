"""Linux os.fork() pytest runner: imports pytest once, forks per mutant.

The parent speaks newline-delimited JSON to a persistent worker subprocess. The worker
imports pytest once and forks a child per mutant; the child runs pytest and exits, so
the SUT module is never cached in the worker and every mutant is freshly imported.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _worker_run_one(req: dict[str, Any], pytest_mod: Any) -> dict[str, Any]:
    target_file = str(req["target_file"])
    target_path = Path(target_file)
    try:
        if target_path.exists() and target_path.stat().st_nlink > 1:
            target_path.unlink()
    except OSError:
        pass
    target_path.write_text(str(req.get("mut_src") or ""), encoding="utf-8")
    test_arg = str(req.get("test_arg") or "")
    timeout_sec = float(req.get("timeout_sec") or 30)

    sys.stdout.flush()
    sys.stderr.flush()
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    pid = os.fork()
    if pid == 0:
        try:
            os.setsid()
            os.dup2(out_f.fileno(), 1)
            os.dup2(err_f.fileno(), 2)
            rc = int(pytest_mod.main(["-q", "--no-header", "-x", test_arg]))
        except BaseException:
            rc = 1
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException:
            pass
        os._exit(rc)

    deadline = time.monotonic() + timeout_sec
    status = None
    timed_out = False
    while True:
        wpid, st = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            status = st
            break
        if time.monotonic() >= deadline:
            timed_out = True
            try:
                os.killpg(pid, 9)
            except OSError:
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass
            _, status = os.waitpid(pid, 0)
            break
        time.sleep(0.01)

    def _read(f: Any) -> str:
        try:
            f.seek(0)
            return f.read().decode("utf-8", errors="replace")
        finally:
            f.close()

    stdout = _read(out_f)
    stderr = _read(err_f)
    if timed_out:
        return {"returncode": 124, "stdout": stdout, "stderr": "timeout"}
    if os.WIFEXITED(status):
        returncode = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        returncode = 128 + os.WTERMSIG(status)
    else:
        returncode = 1
    return {"returncode": returncode, "stdout": stdout, "stderr": stderr}


def worker_main(work_dir: str) -> int:
    import pytest  # imported once before any fork; SUT is never imported here

    wd = Path(work_dir).resolve()
    os.chdir(wd)
    for p in (str(wd / "src"), str(wd)):
        if p not in sys.path:
            sys.path.insert(0, p)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"error": "bad_json"}), flush=True)
            continue
        if req.get("cmd") == "quit":
            break
        try:
            resp = _worker_run_one(req, pytest)
        except BaseException as exc:  # protocol must stay alive
            resp = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(resp), flush=True)
    return 0


class ForkPytestRunner:
    """Context manager spawning one pre-imported pytest worker subprocess."""

    def __init__(self, py_bin: str, work_dir: Path, env: dict[str, str] | None = None) -> None:
        self.py_bin = py_bin
        self.work_dir = Path(work_dir)
        self._env = dict(env or os.environ)
        self._env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc: subprocess.Popen[str] | None = None

    def start(self) -> "ForkPytestRunner":
        self.proc = subprocess.Popen(
            [self.py_bin, str(Path(__file__).resolve()), "--worker", "--work-dir", str(self.work_dir)],
            cwd=self.work_dir,
            env=self._env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready, _, _ = select.select([self.proc.stdout.fileno()], [], [], 30)
        if not ready:
            self.close()
            raise RuntimeError("fork worker did not become ready")
        line = self.proc.stdout.readline()
        if not line or not json.loads(line).get("ready"):
            self.close()
            raise RuntimeError("fork worker failed to start")
        return self

    def run_mutant(self, target_file: str, mut_src: str, test_arg: str, timeout_sec: float = 30) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("fork worker is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {"target_file": str(target_file), "mut_src": mut_src, "test_arg": test_arg, "timeout_sec": timeout_sec}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout.fileno()], [], [], float(timeout_sec) + 30)
        if not ready:
            raise RuntimeError("fork worker response timeout")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("fork worker closed stdout")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"fork worker error: {resp['error']}")
        return resp

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            for s in (self.proc.stdin, self.proc.stdout):
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass
            self.proc = None

    def __enter__(self) -> "ForkPytestRunner":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        wd = sys.argv[sys.argv.index("--work-dir") + 1] if "--work-dir" in sys.argv else os.getcwd()
        raise SystemExit(worker_main(wd))
    raise SystemExit("usage: py_fork_runner.py --worker --work-dir DIR")
