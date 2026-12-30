# Mutation Mining (`ml/mining/`)

All scratch outputs live under `/tmp/ta-scratch-mining` (local disk). Scripts never modify the source corpus or primary worktree.

## Isolation & Memory Budget
- **Shared GPU training host:** `CUDA_VISIBLE_DEVICES=""`, `CARGO_BUILD_JOBS=2` (or `4` when memory allows), `CARGO_TARGET_DIR=/tmp/ta-scratch-mining/target`, Docker `--memory 1024m`.
- **Dedicated node (`free -g` > 20 GiB, no training job):** scale workers up with `--workers` / `--jobs` / `--concurrency`.
- **Holdout protection:** `holdout_guard.py` loads `$TEST_AUDIT_CORPUS_ROOT/ml/holdout_ids.txt` (if present), `holdout_clean_ids.json`, `ml/split.json`, and `ml/pairs.jsonl` read-only and rejects any candidate sharing a holdout repository or module (both `dump-pairs` resolution and word-based SUT overlap).

## Outputs (`/tmp/ta-scratch-mining/`)
- `all_pairs.jsonl`: full `--dump-pairs` export across corpus repos.
- `py_queue.jsonl`: repo-balanced unseen Python queue (45% M1 top-risk, 40% high `mock_setups/assertions`, 15% random control).
- `mined_py_pairs.jsonl`: verified Python positives (`DEFECT`) and strong negatives (`OK`), flushed line-by-line.
- `mined_py_skipped.jsonl`: non-runnable, unreached-without-mocks, and ambiguous probes.
- `aidev/`: `rust_repos.jsonl`, `ts_repos.jsonl`, `summary.json` (queried via DuckDB streaming from `repository.parquet` + `pull_request.parquet` only; never downloads `pr_commit_details.parquet`).
- `mined_rs_pairs.jsonl`: verified Rust pairs from `cargo-mutants` with mandatory `cargo llvm-cov` covered-line filtering.
- `mined_ts_pairs.jsonl`: verified TypeScript/Vitest pairs from StrykerJS (`perTest`).

## Commands

### 1. Python Unseen Harvest
```bash
CUDA_VISIBLE_DEVICES="" python3 ml/mining/harvest_py_unseen.py \
  --v3-root /path/to/corpus/v3 \
  --binary /tmp/ta-scratch-mining/target/release/test-audit \
  --out-dir /tmp/ta-scratch-mining \
  --workers 4 --limit 600
```
Optional per-repo flags: `--skip-repos repo1,repo2`, `--repo-subdir repo=subdir`, `--extra-ro-mount repo=/path/to/readonly`.

### 2. AIDev Permissive Rust & TypeScript Catalog
```bash
CUDA_VISIBLE_DEVICES="" python3 ml/mining/aidev_catalog.py \
  --out-dir /tmp/ta-scratch-mining/aidev
```

### 3. Rust Worker (`cargo-mutants` + mandatory `cargo llvm-cov`)
```bash
rustup component add llvm-tools-preview
CARGO_BUILD_JOBS=4 cargo install cargo-llvm-cov --locked

python3 ml/mining/rust_mutator.py \
  --repo-dir /path/to/rust-repo \
  --binary /tmp/ta-scratch-mining/target/release/test-audit \
  --sandbox-docker --out /tmp/ta-scratch-mining/mined_rs_pairs.jsonl
```

### 4. TypeScript / Vitest Worker (StrykerJS `perTest`)
```bash
python3 ml/mining/vitest_mutator.py \
  --repo-dir /path/to/vitest-repo \
  --binary /tmp/ta-scratch-mining/target/release/test-audit \
  --sandbox-docker --out /tmp/ta-scratch-mining/mined_ts_pairs.jsonl
```
