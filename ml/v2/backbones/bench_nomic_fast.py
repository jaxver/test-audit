"""Throughput benchmarks for nomic_bert_fast on GPU and CPU."""
import argparse
import json
import os
import tempfile
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
for _p in (str(V2_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nomic_bert_fast import (  # noqa: E402
    LengthBucketBatchSampler,
    collate_encoded_batch,
    detect_sdpa_backend,
)
import train_cross_student as tc  # noqa: E402

POOL_DEFAULT = os.environ.get("V2_POOL", str(Path(tempfile.gettempdir()) / "test-audit-work" / "v2_train_pool_v21.jsonl"))
STEPS_PER_FOLD = 1034
BASELINE_MIN_PER_FOLD = 34.1


def _load_rows(pool, limit=None):
    rows = tc.hillclimb.load_pool(pool)
    return rows[:limit] if limit else rows


def bench_gpu(pool, steps=100, warmup=5, batch=8):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GPU bench")
    device = torch.device("cuda")
    tok, bb, dtype = tc.load_backbone("coderank", device)
    rows = _load_rows(pool)
    t0 = time.perf_counter()
    items = tc._encode_items(tok, [r["record"] for r in rows])
    tokenize_s = time.perf_counter() - t0
    lengths = [len(it["input_ids"]) for it in items]
    model = tc.CrossStudent(bb, bb.config.hidden_size, dtype).to(device)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    sampler = LengthBucketBatchSampler(lengths, batch, seed=0, shuffle=True, megabatch_mult=16)
    pad_id = tok.pad_token_id or 0
    epoch = 0
    step = 0
    times = []
    loss_val = None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    while step < warmup + steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for batch_idx in sampler:
            if step >= warmup + steps:
                break
            idx = np.asarray(batch_idx)
            t0 = time.perf_counter()
            enc = collate_encoded_batch([items[i] for i in idx], pad_token_id=pad_id,
                                        pad_to_multiple=64, max_len=tc.MAX_LEN)
            enc = {k: (v.to(device) if v is not None else None) for k, v in enc.items()}
            batch_rows = [rows[i] for i in idx]
            y = torch.tensor([r["y"] for r in batch_rows], dtype=torch.float32, device=device)
            kill_vals = [r.get("assert_kill_rate") for r in batch_rows]
            kill = torch.tensor([float("nan") if k is None else float(k) for k in kill_vals],
                                dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = tc.dual_loss(model(**enc), y, kill)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if step >= warmup:
                times.append(dt)
            loss_val = float(loss.detach())
            step += 1
    total_s = sum(times)
    steps_per_s = len(times) / total_s
    s_per_step = total_s / len(times)
    projected_min = STEPS_PER_FOLD * s_per_step / 60.0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 2 ** 30
    unmasked = detect_sdpa_backend(device, torch.bfloat16, seq_len=512, has_mask=False)
    masked = detect_sdpa_backend(device, torch.bfloat16, seq_len=512, has_mask=True)
    result = {
        "mode": "gpu",
        "pool_rows": len(rows),
        "tokenize_seconds": tokenize_s,
        "warmup_steps": warmup,
        "timed_steps": len(times),
        "batch_size": batch,
        "steps_per_s": steps_per_s,
        "s_per_step": s_per_step,
        "projected_min_per_fold": projected_min,
        "baseline_min_per_fold": BASELINE_MIN_PER_FOLD,
        "speedup_vs_baseline": BASELINE_MIN_PER_FOLD / projected_min,
        "peak_vram_gb": peak_vram_gb,
        "sdpa_unmasked": unmasked,
        "sdpa_masked": masked,
        "final_loss": loss_val,
    }
    return result


def bench_cpu(pool, n_pairs=128):
    device = torch.device("cpu")
    tok, model, dtype = tc.load_backbone("coderank", device)
    rows = _load_rows(pool, limit=n_pairs)
    items = tc._encode_items(tok, [r["record"] for r in rows])
    lengths = [len(it["input_ids"]) for it in items]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches = []
    cur = []
    for i in order:
        limit = 1 if lengths[i] > 1024 else 2
        if cur and len(cur) >= limit:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    pad_id = tok.pad_token_id or 0
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch_idx in batches:
            enc = collate_encoded_batch([items[i] for i in batch_idx], pad_token_id=pad_id,
                                        pad_to_multiple=1, max_len=tc.MAX_LEN)
            enc = {k: (v.to(device) if v is not None else None) for k, v in enc.items()}
            out = model(**enc)
            _ = out.last_hidden_state[:, 0]
    elapsed = time.perf_counter() - t0
    tests_per_s = len(rows) / elapsed
    ms_per_test = 1000.0 * elapsed / len(rows)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    unmasked = detect_sdpa_backend(device, torch.float32, seq_len=256, has_mask=False)
    masked = detect_sdpa_backend(device, torch.float32, seq_len=256, has_mask=True)
    return {
        "mode": "cpu",
        "pairs": len(rows),
        "microbatches": len(batches),
        "elapsed_s": elapsed,
        "tests_per_s": tests_per_s,
        "ms_per_test": ms_per_test,
        "peak_rss_mb": peak_rss_mb,
        "sdpa_unmasked": unmasked,
        "sdpa_masked": masked,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gpu", "cpu", "both"), default="both")
    ap.add_argument("--pool", default=POOL_DEFAULT)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cpu-pairs", type=int, default=128)
    args = ap.parse_args()
    if args.mode == "both":
        procs = []
        for m in ("gpu", "cpu"):
            procs.append((m, subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--mode", m,
                                               "--pool", args.pool, "--steps", str(args.steps),
                                               "--warmup", str(args.warmup), "--batch", str(args.batch),
                                               "--cpu-pairs", str(args.cpu_pairs)])))
        rc = 0
        for m, proc in procs:
            code = proc.wait()
            if code != 0:
                rc = code
                print(json.dumps({"mode": m, "error": f"child exited {code}"}), flush=True)
        if rc:
            sys.exit(rc)
        return
    if args.mode == "gpu":
        result = bench_gpu(args.pool, steps=args.steps, warmup=args.warmup, batch=args.batch)
    else:
        result = bench_cpu(args.pool, n_pairs=args.cpu_pairs)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
