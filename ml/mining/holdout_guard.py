"""Read-only holdout & dev_pool exclusion guard for mutation mining.

Loads locked holdout identifiers and module pairs from v3/ (read-only) and
rejects any candidate sharing a holdout-only repository, a holdout module
(either via dump-pairs resolution or the independent word-based resolver from
v3/leakage.py), or (in unseen pool mode) a dev_pool module / known test.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_CORPUS_ROOT = Path(os.environ.get("TEST_AUDIT_CORPUS_ROOT", "."))
DEFAULT_V3_ROOT = DEFAULT_CORPUS_ROOT
TESTY_RE = re.compile(
    r"(^|/)(tests?|integration_tests|[^/]*\.Tests)(/|$)"
    r"|(^|/)(test_[^/]*|[^/]*_test|conftest)\.py$"
    r"|Tests?\.cs$"
)
IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def _build_word_production_index(repo_dir: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Mirror v3/leakage.py production_index()."""
    if not repo_dir.is_dir():
        return {}, {}
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    files = res.stdout.split("\n") if res.returncode == 0 else []
    py: dict[str, set[str]] = collections.defaultdict(set)
    cs: dict[str, str] = {}
    for f in files:
        if not f or TESTY_RE.search(f):
            continue
        if f.endswith(".py"):
            parts = f[:-3].removesuffix("/__init__").split("/")
            for k in range(len(parts)):
                py[".".join(parts[k:])].add(f)
        elif f.endswith(".cs"):
            cs.setdefault(Path(f).name.split(".")[0], f)
    return py, cs


def _resolve_py(py: dict[str, set[str]], name: str, test_file: str) -> str | None:
    hits = py.get(name)
    if not hits:
        return None
    here = test_file.split("/")
    return max(hits, key=lambda h: sum(a == b for a, b in zip(h.split("/"), here)))


class WordSutResolver:
    """Independent word-based SUT resolver matching v3/leakage.py."""

    def __init__(self, repos_root: Path) -> None:
        self.repos_root = repos_root
        self._prod_idx: dict[str, tuple[dict[str, set[str]], dict[str, str]]] = {}
        self._import_cache: dict[tuple[str, str], dict[str, str]] = {}
        self._lines_cache: dict[tuple[str, str], list[str]] = {}

    def _get_index(self, repo: str) -> tuple[dict[str, set[str]], dict[str, str]]:
        if repo not in self._prod_idx:
            self._prod_idx[repo] = _build_word_production_index(self.repos_root / repo)
        return self._prod_idx[repo]

    def _get_lines(self, repo: str, rel_file: str) -> list[str]:
        key = (repo, rel_file)
        if key not in self._lines_cache:
            path = self.repos_root / repo / rel_file
            if not path.is_file():
                self._lines_cache[key] = []
            else:
                self._lines_cache[key] = path.read_text(
                    encoding="utf-8-sig", errors="replace"
                ).split("\n")
        return self._lines_cache[key]

    def _get_py_imports(self, repo: str, rel_file: str) -> dict[str, str]:
        key = (repo, rel_file)
        if key not in self._import_cache:
            py, _ = self._get_index(repo)
            lines = self._get_lines(repo, rel_file)
            names: dict[str, str] = {}
            if lines:
                try:
                    tree = ast.parse("\n".join(lines))
                except SyntaxError:
                    tree = ast.Module(body=[], type_ignores=[])
                for n in ast.walk(tree):
                    if isinstance(n, ast.Import):
                        for a in n.names:
                            resolved = _resolve_py(py, a.name, rel_file)
                            if resolved:
                                names[(a.asname or a.name).split(".")[0]] = resolved
                    elif isinstance(n, ast.ImportFrom) and n.module:
                        for a in n.names:
                            resolved = _resolve_py(py, f"{n.module}.{a.name}", rel_file) or _resolve_py(
                                py, n.module, rel_file
                            )
                            if resolved:
                                names[a.asname or a.name] = resolved
            self._import_cache[key] = names
        return self._import_cache[key]

    def suts_for_span(self, repo: str, rel_file: str, line_start: int, line_end: int) -> set[tuple[str, str]]:
        lines = self._get_lines(repo, rel_file)
        if not lines:
            return set()
        body = "\n".join(lines[max(0, line_start - 1) : line_end])
        words = set(IDENT_RE.findall(body))
        if rel_file.endswith(".cs"):
            _, cs = self._get_index(repo)
            return {(repo, cs[w]) for w in words if w in cs}
        if rel_file.endswith(".py"):
            imports = self._get_py_imports(repo, rel_file)
            return {(repo, v) for k, v in imports.items() if k in words}
        return set()


def _record_module_pairs(rec: dict[str, Any]) -> set[tuple[str, str]]:
    repo = rec["repo_id"]
    mods: set[tuple[str, str]] = set()
    for m in rec.get("module_ids") or []:
        if m:
            mods.add((repo, m))
    for key in ("module_id", "file_path", "sut_file_path"):
        val = rec.get(key)
        if val:
            mods.add((repo, val))
    for s in rec.get("resolved_sut") or []:
        p = s.get("path")
        if p:
            mods.add((repo, p))
    return mods


class HoldoutGuard:
    """Rejects candidates overlapping with holdout_v1, holdout_v2 (and optionally dev_pool)."""

    def __init__(
        self,
        v3_root: Path = DEFAULT_V3_ROOT,
        *,
        holdout_v2_dir: Path | None = None,
        v2_manifest_path: Path | None = None,
        aidev_holdout_v2_path: Path | None = None,
        print_summary: bool = True,
    ) -> None:
        self.v3_root = Path(v3_root)
        self.ml_root = self.v3_root / "ml"
        self.repos_root = self.v3_root / "repos"
        self.word_resolver = WordSutResolver(self.repos_root)

        self.holdout_ids: set[int] = set()
        self.holdout_repos: set[str] = set()
        self.dev_repos: set[str] = set()
        self.holdout_only_repos: set[str] = set()
        self.holdout_mod_pairs: set[tuple[str, str]] = set()
        self.dev_mod_pairs: set[tuple[str, str]] = set()
        self.known_selectors: set[tuple[str, str]] = set()
        self.known_test_keys: set[tuple[str, str, str]] = set()
        self.holdout_v2_repos: set[str] = set()
        self.holdout_v2_mod_pairs: set[tuple[str, str]] = set()
        self.holdout_v2_selectors: set[tuple[str, str]] = set()
        self.holdout_v2_test_keys: set[tuple[str, str, str]] = set()
        self.holdout_v2_code_hashes: set[str] = set()

        # Future-proof: load ml/holdout_ids.txt if present
        holdout_txt = self.ml_root / "holdout_ids.txt"
        self.loaded_sources: list[str] = []
        if holdout_txt.is_file():
            for raw in holdout_txt.read_text(encoding="utf-8").splitlines():
                tok = raw.strip()
                if tok and not tok.startswith("#"):
                    try:
                        self.holdout_ids.add(int(tok))
                    except ValueError:
                        pass
            self.loaded_sources.append(str(holdout_txt))

        clean_json = self.v3_root / "holdout_clean_ids.json"
        if clean_json.is_file():
            for item in json.loads(clean_json.read_text(encoding="utf-8")):
                self.holdout_ids.add(int(item))
            self.loaded_sources.append(str(clean_json))

        split_json = self.ml_root / "split.json"
        if split_json.is_file():
            split_map = json.loads(split_json.read_text(encoding="utf-8"))
            for k, v in split_map.items():
                if v.get("split") == "holdout":
                    self.holdout_ids.add(int(k))
            self.loaded_sources.append(str(split_json))

        pairs_path = self.ml_root / "pairs.jsonl"
        assert pairs_path.is_file(), f"Missing pairs.jsonl at {pairs_path}"
        self.loaded_sources.append(str(pairs_path))

        holdout_rows = 0
        dev_rows = 0
        with open(pairs_path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                rec = row["record"]
                repo = rec["repo_id"]
                self.known_selectors.add((repo, rec.get("test_selector", "")))
                self.known_test_keys.add((repo, rec.get("file_path", ""), rec.get("test_id", "")))
                mods = _record_module_pairs(rec)
                span = rec.get("span") or [0, 0]
                if row.get("split") == "holdout" or int(row["id"]) in self.holdout_ids:
                    holdout_rows += 1
                    self.holdout_ids.add(int(row["id"]))
                    self.holdout_repos.add(repo)
                    self.holdout_mod_pairs |= mods
                    if rec.get("file_path") and len(span) == 2:
                        self.holdout_mod_pairs |= self.word_resolver.suts_for_span(
                            repo, rec["file_path"], int(span[0]), int(span[1])
                        )
                elif row.get("split") == "dev_pool":
                    dev_rows += 1
                    self.dev_repos.add(repo)
                    self.dev_mod_pairs |= mods

        self.holdout_only_repos = self.holdout_repos - self.dev_repos
        assert len(self.holdout_mod_pairs) > 0, "Holdout module exclusion set is empty!"

        # Load holdout_v2 (sealed 4-language benchmark) when present
        v2_dir = Path(holdout_v2_dir) if holdout_v2_dir is not None else (self.v3_root / "holdout_v2")
        v2_pairs = v2_dir / "v2_holdout_pairs.jsonl"
        if v2_pairs.is_file():
            self.loaded_sources.append(str(v2_pairs))
            with open(v2_pairs, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rec = row.get("record") or {}
                    repo = str(row.get("repo_id") or rec.get("repo_id") or "")
                    if repo:
                        self.holdout_v2_repos.add(repo)
                    self.holdout_v2_mod_pairs |= _record_module_pairs({**rec, "repo_id": repo}) if repo else set()
                    sel = str(row.get("test_selector") or rec.get("test_selector") or "")
                    if repo and sel:
                        self.holdout_v2_selectors.add((repo, sel))
                    fp = str(rec.get("file_path") or "")
                    tid = str(rec.get("test_id") or "")
                    if repo and fp and tid:
                        self.holdout_v2_test_keys.add((repo, fp, tid))
                    chash = row.get("code_hash")
                    if not chash:
                        txt = str(rec.get("test_code_normalized") or "").strip()
                        if len(txt) >= 40:
                            chash = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if chash:
                        self.holdout_v2_code_hashes.add(str(chash))

        v2_manifest = (
            Path(v2_manifest_path)
            if v2_manifest_path is not None
            else Path(__file__).resolve().parents[1] / "splits" / "v2_holdout_manifest.json"
        )
        if v2_manifest.is_file():
            self.loaded_sources.append(str(v2_manifest))
            mdata = json.loads(v2_manifest.read_text(encoding="utf-8"))
            for repo in mdata.get("repos") or []:
                self.holdout_v2_repos.add(str(repo))

        if aidev_holdout_v2_path is not None and Path(aidev_holdout_v2_path).is_file():
            self.loaded_sources.append(str(aidev_holdout_v2_path))
            for raw in Path(aidev_holdout_v2_path).read_text(encoding="utf-8").splitlines():
                tok = raw.strip()
                if tok and not tok.startswith("#"):
                    self.holdout_v2_repos.add(tok)

        if print_summary:
            print(
                f"[holdout_guard] holdout_ids={len(self.holdout_ids)} "
                f"holdout_rows={holdout_rows} dev_rows={dev_rows} "
                f"holdout_only_repos={sorted(self.holdout_only_repos)} "
                f"holdout_mod_pairs={len(self.holdout_mod_pairs)} "
                f"dev_mod_pairs={len(self.dev_mod_pairs)} "
                f"holdout_v2_repos={len(self.holdout_v2_repos)} "
                f"holdout_v2_hashes={len(self.holdout_v2_code_hashes)}",
                flush=True,
            )

    def reject_reason(
        self,
        rec: dict[str, Any],
        *,
        exclude_dev_modules: bool = True,
        exclude_holdout_v2: bool = True,
        check_word_sut: bool = True,
    ) -> str | None:
        repo = rec.get("repo_id", "")
        if repo in self.holdout_only_repos:
            return "holdout_repo"

        mods = _record_module_pairs(rec)
        if mods & self.holdout_mod_pairs:
            return "holdout_module"

        if exclude_holdout_v2:
            if repo in self.holdout_v2_repos:
                return "holdout_v2_repo"
            if mods & self.holdout_v2_mod_pairs:
                return "holdout_v2_module"
            if (repo, rec.get("test_selector", "")) in self.holdout_v2_selectors:
                return "holdout_v2_test"
            if (repo, rec.get("file_path", ""), rec.get("test_id", "")) in self.holdout_v2_test_keys:
                return "holdout_v2_test"
            txt = str(rec.get("test_code_normalized") or "").strip()
            if len(txt) >= 40 and hashlib.sha256(txt.encode("utf-8")).hexdigest() in self.holdout_v2_code_hashes:
                return "holdout_v2_code_hash"

        if check_word_sut:
            rel_file = rec.get("file_path", "")
            span = rec.get("span") or []
            if rel_file and len(span) == 2 and rel_file.endswith((".py", ".cs")):
                word_mods = self.word_resolver.suts_for_span(
                    repo, rel_file, int(span[0]), int(span[1])
                )
                if word_mods & self.holdout_mod_pairs:
                    return "holdout_word_sut"
                if exclude_dev_modules and (word_mods & self.dev_mod_pairs):
                    return "dev_pool_word_sut"

        if exclude_dev_modules:
            if (repo, rec.get("test_selector", "")) in self.known_selectors:
                return "known_test"
            if (repo, rec.get("file_path", ""), rec.get("test_id", "")) in self.known_test_keys:
                return "known_test"
            if mods & self.dev_mod_pairs:
                return "dev_pool_module"

        return None
