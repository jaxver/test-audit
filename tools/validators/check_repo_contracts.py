#!/usr/bin/env python3
"""Cross-file repository contract validator for test-audit.

Validates invariants that have drifted or regressed in past commits:
1. ``conformance-sha256``: every entry in ``conformance/SHA256SUMS`` matches disk SHA-256,
   is tracked in git (prevents gitignored fixtures like ``.venv`` going missing on fresh clones),
   and covers every tracked file under ``conformance/cases/``.
2. ``model-bundle-schema``: every ``models/*.json`` parses strictly without NaN/Inf, matches
   the exact feature-name arrays defined in ``src/native_xgb.rs``, has in-bounds tree feature
   indices, keeps guarded ``tau_block`` (``null`` or ``>= 1.0``) on v3.2 bundles, and keeps
   cascade routing cutoffs ordered ``0 <= tau_route_audit <= tau_route_block <= 1``.
3. ``rule-parity``: every structural rule in ``testaudit.py`` exists in ``src/rules.rs`` with
   matching description text.
4. ``package-metadata``: ``Cargo.toml`` and ``pyproject.toml`` agree on package name and version.

Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

from tools.validators._git import repo_root, tracked_files
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "repo-contracts"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path: Path) -> Any:
    def reject_non_finite(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_non_finite)


def check_conformance_sums(root: Path) -> tuple[int, list[Failure]]:
    sums_path = root / "conformance" / "SHA256SUMS"
    if not sums_path.is_file():
        return 0, [Failure(CHECK, "conformance/SHA256SUMS", "conformance/SHA256SUMS missing", "restore conformance/SHA256SUMS")]

    failures: list[Failure] = []
    tracked = set(tracked_files(root, "conformance")) - {"conformance/SHA256SUMS"}
    listed: set[str] = set()
    entries = 0

    for line_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            failures.append(
                Failure(CHECK, "conformance/SHA256SUMS", f"conformance-sha256: malformed line {line!r}", "use `<64-hex>  <path>` format", line=line_no)
            )
            continue
        expected_hash, rel_path = parts[0].strip(), parts[1].strip()
        entries += 1
        listed.add(rel_path)
        full = root / rel_path
        if not full.is_file():
            failures.append(
                Failure(
                    CHECK,
                    rel_path,
                    "conformance-sha256: file listed in SHA256SUMS is missing on disk",
                    "restore the fixture file or regenerate conformance/SHA256SUMS",
                    line=line_no,
                )
            )
            continue
        if tracked and rel_path not in tracked:
            failures.append(
                Failure(
                    CHECK,
                    rel_path,
                    "conformance-sha256: fixture file is not tracked by git (e.g., hidden by .gitignore)",
                    f"run `git add -f {rel_path}` so fresh clones receive the full conformance fixture set",
                    line=line_no,
                )
            )
        actual_hash = _sha256_file(full)
        if actual_hash != expected_hash:
            failures.append(
                Failure(
                    CHECK,
                    rel_path,
                    f"conformance-sha256: digest mismatch (expected {expected_hash[:12]}..., got {actual_hash[:12]}...)",
                    "verify the fixture change is intentional and update conformance/SHA256SUMS",
                    line=line_no,
                )
            )

    for rel_path in sorted(tracked - listed):
        failures.append(
            Failure(
                CHECK,
                rel_path,
                "conformance-sha256: tracked conformance fixture missing from conformance/SHA256SUMS",
                "add the file's SHA-256 entry to conformance/SHA256SUMS",
            )
        )
    return entries, failures


def _parse_rust_feature_arrays(native_xgb_path: Path) -> dict[str, list[str]]:
    text = native_xgb_path.read_text(encoding="utf-8")
    arrays: dict[str, list[str]] = {}
    for const_name in ("V21_CLEAN_FEATURE_NAMES", "V22_CLEAN_FEATURE_NAMES", "V32_CLEAN_FEATURE_NAMES"):
        match = re.search(rf"pub const {const_name}:\s*\[&str;\s*(\d+)\]\s*=\s*\[(.*?)\];", text, re.DOTALL)
        if not match:
            raise ToolError(f"could not locate {const_name} in {native_xgb_path}")
        declared_len = int(match.group(1))
        names = re.findall(r'"([^"]+)"', match.group(2))
        if len(names) != declared_len:
            raise ToolError(f"{const_name} declared length {declared_len}, parsed {len(names)}")
        arrays[const_name] = names
    return arrays


def _walk_finite_floats(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, list):
        return all(_walk_finite_floats(item) for item in obj)
    if isinstance(obj, dict):
        return all(_walk_finite_floats(v) for v in obj.values())
    return True


def _check_tree_feature_bounds(trees: Any, n_features: int, rel_path: str) -> list[Failure]:
    failures: list[Failure] = []
    if not isinstance(trees, list) or not trees:
        return [Failure(CHECK, rel_path, "model-bundle-schema: models contain empty or non-list trees", "export non-empty tree arrays")]
    for tree_idx, tree in enumerate(trees):
        if not isinstance(tree, dict):
            continue
        features = tree.get("split_indices") or tree.get("feature") or tree.get("f") or []
        if isinstance(features, list):
            for feat in features:
                if isinstance(feat, int) and feat >= n_features:
                    failures.append(
                        Failure(
                            CHECK,
                            rel_path,
                            f"model-bundle-schema: tree[{tree_idx}] references feature index {feat} >= {n_features}",
                            "re-export the bundle with matching feature_names and tree feature indices",
                        )
                    )
                    return failures
    return failures


def check_model_bundles(root: Path) -> tuple[int, list[Failure]]:
    models_dir = root / "models"
    if not models_dir.is_dir():
        return 0, [Failure(CHECK, "models", "model-bundle-schema: models/ directory missing", "restore packaged models/ bundles")]

    native_xgb = root / "src" / "native_xgb.rs"
    rust_features = _parse_rust_feature_arrays(native_xgb) if native_xgb.is_file() else {}

    bundle_paths = sorted(models_dir.glob("*.json"))
    failures: list[Failure] = []
    for path in bundle_paths:
        rel_path = path.relative_to(root).as_posix()
        try:
            data = _strict_json_load(path)
        except (OSError, ValueError) as exc:
            failures.append(Failure(CHECK, rel_path, f"model-bundle-schema: invalid JSON ({exc})", "fix or re-export the JSON bundle"))
            continue
        if not isinstance(data, dict) or not _walk_finite_floats(data):
            failures.append(Failure(CHECK, rel_path, "model-bundle-schema: bundle must be a JSON object with finite numbers", "re-export without NaN/Inf"))
            continue

        name = path.name
        if name.startswith("direct_") and name.endswith("_bundle.json"):
            schema = data.get("schema_version")
            feat_names = data.get("feature_names")
            if not isinstance(feat_names, list):
                failures.append(Failure(CHECK, rel_path, "model-bundle-schema: missing feature_names list", "re-export bundle with feature_names"))
                continue
            if rust_features:
                if schema == 2:
                    allowed = (rust_features["V21_CLEAN_FEATURE_NAMES"], rust_features["V22_CLEAN_FEATURE_NAMES"])
                    if feat_names not in allowed:
                        failures.append(
                            Failure(
                                CHECK,
                                rel_path,
                                f"model-bundle-schema: schema_version 2 feature_names ({len(feat_names)}) drifted from src/native_xgb.rs",
                                "align bundle feature_names with V21_CLEAN_FEATURE_NAMES or V22_CLEAN_FEATURE_NAMES",
                            )
                        )
                elif str(schema) == "v3.2":
                    if feat_names != rust_features["V32_CLEAN_FEATURE_NAMES"]:
                        failures.append(
                            Failure(
                                CHECK,
                                rel_path,
                                f"model-bundle-schema: v3.2 feature_names ({len(feat_names)}) drifted from V32_CLEAN_FEATURE_NAMES in src/native_xgb.rs",
                                "align bundle feature_names with V32_CLEAN_FEATURE_NAMES",
                            )
                        )
                else:
                    failures.append(
                        Failure(CHECK, rel_path, f"model-bundle-schema: unsupported schema_version {schema!r}", "use schema_version 2 or 'v3.2'")
                    )

            models_map = data.get("models")
            if isinstance(models_map, dict):
                for lang_model in models_map.values():
                    if isinstance(lang_model, dict) and "trees" in lang_model:
                        failures.extend(_check_tree_feature_bounds(lang_model["trees"], len(feat_names), rel_path))
            elif isinstance(models_map, list):
                for entry in models_map:
                    if isinstance(entry, dict) and "trees" in entry:
                        failures.extend(_check_tree_feature_bounds(entry["trees"], len(feat_names), rel_path))

            if str(schema) == "v3.2":
                tau_by_lang = data.get("tau_by_language")
                if not isinstance(tau_by_lang, dict) or not tau_by_lang:
                    failures.append(Failure(CHECK, rel_path, "model-bundle-schema: v3.2 bundle missing tau_by_language", "include guarded tau_by_language entries"))
                else:
                    for lang, cfg in sorted(tau_by_lang.items()):
                        tb = cfg.get("tau_block") if isinstance(cfg, dict) else None
                        if tb is not None and float(tb) < 1.0:
                            failures.append(
                                Failure(
                                    CHECK,
                                    rel_path,
                                    f"model-bundle-schema: v3.2 tau_by_language[{lang!r}].tau_block={tb} (< 1.0) bypasses audit/verify guard",
                                    "set tau_block to 1.01 or null unless recalibrated and explicitly updated in policy",
                                )
                            )

        elif name.endswith("cascade_config.json"):
            audit = data.get("tau_route_audit")
            block = data.get("tau_route_block")
            if not isinstance(audit, int | float) or not isinstance(block, int | float) or not (0.0 <= audit <= block <= 1.0):
                failures.append(
                    Failure(
                        CHECK,
                        rel_path,
                        f"model-bundle-schema: invalid cascade cutoffs tau_route_audit={audit!r}, tau_route_block={block!r}",
                        "ensure 0.0 <= tau_route_audit <= tau_route_block <= 1.0",
                    )
                )

        elif name.endswith("site_ranker_bundle.json"):
            feat_names = data.get("feature_names")
            models_list = data.get("models")
            if not isinstance(feat_names, list) or not feat_names:
                failures.append(Failure(CHECK, rel_path, "model-bundle-schema: site ranker missing feature_names", "re-export site ranker bundle"))
            if not isinstance(models_list, list) or not models_list:
                failures.append(Failure(CHECK, rel_path, "model-bundle-schema: site ranker missing models list", "re-export site ranker bundle"))
            else:
                for entry in models_list:
                    if isinstance(entry, dict) and "trees" in entry and isinstance(feat_names, list):
                        failures.extend(_check_tree_feature_bounds(entry["trees"], len(feat_names), rel_path))
            for key in ("blend_gbdt_weight", "blend_op_weight"):
                val = data.get(key)
                if val is not None and not (0.0 <= float(val) <= 1.0):
                    failures.append(
                        Failure(CHECK, rel_path, f"model-bundle-schema: {key}={val} outside [0, 1]", f"set {key} within [0.0, 1.0]")
                    )

    return len(bundle_paths), failures


def check_rule_parity(root: Path) -> tuple[int, list[Failure]]:
    py_path = root / "testaudit.py"
    rs_path = root / "src" / "rules.rs"
    if not py_path.is_file() or not rs_path.is_file():
        return 0, [Failure(CHECK, "src/rules.rs", "rule-parity: testaudit.py or src/rules.rs missing", "restore both reference and Rust rule tables")]

    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename="testaudit.py")
    py_rules: dict[str, str] = {}
    for node in tree.body:
        target_name = None
        value_node = None
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "HINTS":
                    target_name = "HINTS"
                    value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "HINTS":
            target_name = "HINTS"
            value_node = node.value
        if target_name == "HINTS" and isinstance(value_node, ast.Dict):
            for k, v in zip(value_node.keys, value_node.values):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant) and isinstance(k.value, str) and isinstance(v.value, str):
                    py_rules[k.value] = v.value

    rs_text = rs_path.read_text(encoding="utf-8")
    rs_rules = dict(re.findall(r'\(\s*"([a-z]+-[a-z-]+)"\s*,\s*"([^"]+)"\s*\)', rs_text))

    failures: list[Failure] = []
    if not py_rules:
        failures.append(Failure(CHECK, "testaudit.py", "rule-parity: could not parse HINTS dict from testaudit.py", "preserve top-level HINTS mapping"))
        return 0, failures

    for rule_id, py_desc in sorted(py_rules.items()):
        if rule_id not in rs_rules:
            failures.append(
                Failure(
                    CHECK,
                    "src/rules.rs",
                    f"rule-parity: Python rule {rule_id!r} missing from src/rules.rs",
                    f"add {rule_id!r} to RULES in src/rules.rs to maintain CLI parity",
                )
            )
        elif rs_rules[rule_id] != py_desc:
            failures.append(
                Failure(
                    CHECK,
                    "src/rules.rs",
                    f"rule-parity: description drift for {rule_id!r} between testaudit.py and src/rules.rs",
                    "keep rule descriptions identical between testaudit.py and src/rules.rs",
                )
            )
    return len(py_rules), failures


def check_package_metadata(root: Path) -> tuple[int, list[Failure]]:
    cargo_path = root / "Cargo.toml"
    pyproj_path = root / "pyproject.toml"
    failures: list[Failure] = []
    if not cargo_path.is_file() or not pyproj_path.is_file():
        return 0, [Failure(CHECK, "Cargo.toml", "package-metadata: Cargo.toml or pyproject.toml missing", "restore package manifests")]

    try:
        cargo = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
        pyproj = tomllib.loads(pyproj_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        return 2, [Failure(CHECK, "Cargo.toml", f"package-metadata: invalid TOML ({exc})", "fix TOML syntax")]

    c_pkg = cargo.get("package") or {}
    p_proj = pyproj.get("project") or {}
    for field in ("name", "version"):
        if c_pkg.get(field) != p_proj.get(field):
            failures.append(
                Failure(
                    CHECK,
                    "pyproject.toml",
                    f"package-metadata: Cargo.toml {field}={c_pkg.get(field)!r} != pyproject.toml {field}={p_proj.get(field)!r}",
                    f"align {field} across Cargo.toml and pyproject.toml",
                )
            )
    return 2, failures


def run(root: Path) -> int:
    c_n, c_fail = check_conformance_sums(root)
    m_n, m_fail = check_model_bundles(root)
    r_n, r_fail = check_rule_parity(root)
    p_n, p_fail = check_package_metadata(root)
    total_scanned = c_n + m_n + r_n + p_n
    failures = [*c_fail, *m_fail, *r_fail, *p_fail]
    if total_scanned == 0:
        failures.append(zero_scan_failure(CHECK, ".", "run from the repository root containing conformance/, models/, and manifests"))
    return emit(CHECK, total_scanned, failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve() if args.root else repo_root()
        return run(root)
    except (ToolError, OSError) as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
