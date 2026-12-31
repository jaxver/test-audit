#!/usr/bin/env python3
"""Pipe a training pool JSONL through test-audit --reextract-records into *_v21.jsonl."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path


def _zero_assertions(rows):
    c = r = 0
    for row in rows:
        rec = row.get("record") or row
        lang = rec.get("language")
        if int((rec.get("static_signals") or {}).get("assertions", 0) or 0) == 0:
            if lang == "csharp":
                c += 1
            elif lang == "rust":
                r += 1
    return c, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--binary", default=None)
    args = ap.parse_args()
    if "holdout" in args.input.lower() or "holdout" in args.output.lower():
        raise SystemExit("refusing holdout path")
    binary = args.binary or os.environ.get("TEST_AUDIT_BIN") or shutil.which("test-audit")
    if not binary or not Path(binary).is_file():
        raise SystemExit("reextract binary missing; pass --binary or set TEST_AUDIT_BIN")
    inp = Path(args.input)
    outp = Path(args.output)
    raw = inp.read_text(encoding="utf-8")
    proc = subprocess.run([binary, "--reextract-records"], input=raw, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"reextract failed rc={proc.returncode}: {proc.stderr[:500]}")
    in_lines = [line for line in raw.splitlines() if line.strip()]
    out_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(in_lines) != len(out_lines):
        raise SystemExit(f"row count mismatch before={len(in_lines)} after={len(out_lines)}")
    before_rows = [json.loads(line) for line in in_lines]
    after_rows = [json.loads(line) for line in out_lines]
    c_before, r_before = _zero_assertions(before_rows)
    c_after, r_after = _zero_assertions(after_rows)
    fd, tmp = tempfile.mkstemp(dir=str(outp.parent), prefix=outp.name + ".tmp.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in out_lines:
                fh.write(json.dumps(json.loads(line), ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, outp)
        tmp = None
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    print(json.dumps({"input": str(inp), "output": str(outp), "rows": len(out_lines),
                      "csharp_assertions_zero_before": c_before, "csharp_assertions_zero_after": c_after,
                      "rust_assertions_zero_before": r_before, "rust_assertions_zero_after": r_after}, indent=1))


if __name__ == "__main__":
    main()
