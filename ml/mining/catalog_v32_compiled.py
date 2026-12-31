#!/usr/bin/env python3
"""Curated v3.2 compiled-language (Rust & C#) catalog builder with strict disjointness.

Enforces:
- Permissive license filtering (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / 0BSD).
- Strict owner/org AND repo-name disjointness against:
  * ml/splits/v2_holdout_manifest.json
  * HoldoutGuard (when corpus pairs.jsonl is available via --v3-root / TEST_AUDIT_CORPUS_ROOT)
  * optional holdout evaluation directory (--holdout-eval-dir / TEST_AUDIT_HOLDOUT_EVAL_DIR)
  * optional AIDev holdout repo lists (--aidev-holdout)
  * optional SHA-256 or plain-name blocked-owners file (--blocked-owners-file /
    TEST_AUDIT_EXTRA_BLOCKED_OWNERS_FILE)
- Preserves existing climb_cv / pool fold assignments when provided (--existing-pool /
  TEST_AUDIT_EXISTING_POOL) and assigns new repos deterministically to folds 0..4 by
  SHA-256 of lowercase repo owner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Unlicense",
    }
)
_PERMISSIVE_LOWER: frozenset[str] = frozenset(lic.lower() for lic in PERMISSIVE_LICENSES)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Optional pre-hashed blocked owner/repo digests (never store private names in tracked files).
DEFAULT_BLOCKED_OWNER_SHA256: frozenset[str] = frozenset()
DEFAULT_BLOCKED_REPO_SHA256: frozenset[str] = frozenset()

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "splits" / "v2_holdout_manifest.json"
DEFAULT_OUT_DIR = Path(
    os.environ.get("TEST_AUDIT_CATALOG_OUT_DIR")
    or (Path(tempfile.gettempdir()) / "test-audit-v32-harvest")
)

_CSHARP_WINDOWS_OR_UI_RE = re.compile(
    r"(unity|maui|blazor|xaml|avalonia|winforms|wpf|unoplatform|skia|mapsui|"
    r"livecharts|writeablebitmap|winquicklook|sqlquerystress|agopengps|novashader|"
    r"mirrornetworking|dapplo\.windows|net48)",
    re.IGNORECASE,
)

# Curated permissive-licensed Rust repositories (owner- and repo-name-disjoint from v2 holdout).
CURATED_RUST_REPOS: tuple[tuple[str, str, str], ...] = (
    ("jdx/mise", "MIT", "cli_domain"),
    ("oxc-project/oxc", "MIT", "parser"),
    ("rue-language/rue", "Apache-2.0", "parser"),
    ("NikolayS/rpg", "Apache-2.0", "domain_lib"),
    ("OpenAgentsInc/openagents", "Apache-2.0", "service"),
    ("web-infra-dev/rspack", "MIT", "compiler"),
    ("rustfs/rustfs", "Apache-2.0", "storage"),
    ("datadog-labs/pup", "Apache-2.0", "cli_domain"),
    ("qhkm/zeptoclaw", "Apache-2.0", "service"),
    ("514-labs/moosestack", "MIT", "service"),
    ("mpecan/tokf", "MIT", "cli_domain"),
    ("jdx/fnox", "MIT", "cli_domain"),
    ("jdx/hk", "MIT", "cli_domain"),
    ("codervisor/lean-spec", "MIT", "parser"),
    ("gluesql/gluesql", "Apache-2.0", "database"),
    ("BoundaryML/baml", "Apache-2.0", "parser"),
    ("jstime/jstime", "Apache-2.0", "runtime"),
    ("nanvix/nanvix", "MIT", "systems"),
    ("GlareDB/glaredb", "MIT", "database"),
    ("jdx/pitchfork", "MIT", "state_machine"),
    ("jdx/usage", "MIT", "parser"),
    ("airalab/robonomics", "Apache-2.0", "state_machine"),
    ("bzsanti/oxidizePdf", "MIT", "parser"),
    ("lance-format/lance", "Apache-2.0", "codec"),
    ("s3s-project/s3s", "Apache-2.0", "service"),
    ("eitsupi/arf", "MIT", "cli_domain"),
    ("foxglove/foxglove-sdk", "MIT", "codec"),
    ("RustPython/RustPython", "MIT", "parser"),
    ("tursodatabase/turso", "MIT", "database"),
    ("harehare/mq", "MIT", "parser"),
    ("jlucaso1/whatsapp-rust", "MIT", "protocol"),
    ("Feel-ix-343/markdown-oxide", "Apache-2.0", "parser"),
    ("sisshiki1969/monoruby", "Apache-2.0", "runtime"),
    ("gluesql/glues", "Apache-2.0", "domain_lib"),
    ("lakehq/sail", "Apache-2.0", "database"),
    ("oxc-project/oxc-resolver", "MIT", "domain_lib"),
    ("GitoxideLabs/gitoxide", "Apache-2.0", "domain_lib"),
    ("obi1kenobi/cargo-semver-checks", "Apache-2.0", "analyzer"),
    ("tilework-tech/nori-cli", "Apache-2.0", "cli_domain"),
    ("sqlpage/SQLPage", "MIT", "service"),
    ("fedimint/fedimint", "MIT", "state_machine"),
    ("rivet-dev/rivet", "Apache-2.0", "service"),
    ("op-rs/kona", "MIT", "state_machine"),
    ("0xMiden/protocol", "MIT", "protocol"),
    ("josefbacik/systing", "MIT", "systems"),
    ("pheuter/svelte-check-rs", "MIT", "analyzer"),
    ("localgpt-app/localgpt", "Apache-2.0", "service"),
    ("utooland/utoo", "MIT", "domain_lib"),
    ("s2-streamstore/s2", "MIT", "service"),
    ("Devolutions/devolutions-gateway", "Apache-2.0", "service"),
    ("jiangzhe/doradb", "Apache-2.0", "database"),
    ("finos/morphir", "Apache-2.0", "domain_lib"),
    ("powdr-labs/powdr", "Apache-2.0", "compiler"),
    ("boxlite-ai/boxlite", "Apache-2.0", "systems"),
    ("Watfaq/clash-rs", "Apache-2.0", "protocol"),
    ("hahwul/smugglex", "MIT", "protocol"),
    ("leerob/pixo", "MIT", "codec"),
    ("bearcove/tracey", "Apache-2.0", "analyzer"),
    ("Boshen/cargo-shear", "MIT", "analyzer"),
    ("mech-lang/mech", "Apache-2.0", "parser"),
    ("mikeyobrien/ralph-orchestrator", "MIT", "state_machine"),
    ("openvm-org/openvm", "Apache-2.0", "runtime"),
    ("base/base", "MIT", "domain_lib"),
    ("tomhrr/cosh", "BSD-3-Clause", "parser"),
    ("taskbook-sh/taskbook", "MIT", "cli_domain"),
    ("BeaconBay/ck", "Apache-2.0", "domain_lib"),
    ("michaelneale/mesh-llm", "Apache-2.0", "service"),
    ("penso/arbor", "MIT", "domain_lib"),
    ("j178/prek", "MIT", "cli_domain"),
    ("luminal-ai/luminal", "Apache-2.0", "domain_lib"),
    ("razvandimescu/numa", "MIT", "domain_lib"),
    ("tanu-rs/tanu", "Apache-2.0", "service"),
    ("yologdev/yoagent", "MIT", "service"),
    ("drasi-project/drasi-core", "Apache-2.0", "state_machine"),
    ("Jij-Inc/pyo3-stub-gen", "Apache-2.0", "analyzer"),
    ("lucasgelfond/zerobrew", "Apache-2.0", "cli_domain"),
    ("mohsen1/yek", "MIT", "cli_domain"),
    ("alexhallam/tv", "MIT", "cli_domain"),
    ("foxglove/mcap", "MIT", "codec"),
    ("kornia/kornia-rs", "Apache-2.0", "domain_lib"),
    ("mofa-org/mofa", "Apache-2.0", "service"),
    ("xmtp/libxmtp", "MIT", "protocol"),
    ("hyperlight-dev/hyperlight", "Apache-2.0", "systems"),
    ("rustcoreutils/posixutils-rs", "MIT", "cli_domain"),
    ("tlepoint/fhe.rs", "MIT", "crypto"),
    ("slatedb/slatedb", "Apache-2.0", "storage"),
    ("junhoyeo/tokscale", "MIT", "cli_domain"),
    ("KSXGitHub/parallel-disk-usage", "Apache-2.0", "cli_domain"),
    ("vortex-data/vortex", "Apache-2.0", "codec"),
    ("hahwul/jwt-hack", "MIT", "codec"),
    ("algesten/str0m", "MIT", "protocol"),
    ("ozontech/pg_doorman", "MIT", "service"),
    ("hahwul/urx", "MIT", "parser"),
    ("anweiss/cddl", "MIT", "parser"),
    ("veeso/suppaftp", "Apache-2.0", "protocol"),
)

# Curated permissive-licensed modern .NET (Linux-capable, non-Windows-only) C# repositories.
CURATED_CSHARP_REPOS: tuple[tuple[str, str, str], ...] = (
    ("DaveSkender/Stock.Indicators", "Apache-2.0", "domain_lib"),
    ("oocx/tfplan2md", "MIT", "parser"),
    ("OpenRakis/Spice86", "Apache-2.0", "state_machine"),
    ("hardkoded/puppeteer-sharp", "MIT", "protocol"),
    ("fpindej/netrock", "MIT", "service"),
    ("jonathanpeppers/dotnes", "MIT", "compiler"),
    ("JasperFx/wolverine", "MIT", "service"),
    ("adamhathcock/sharpcompress", "MIT", "codec"),
    ("meziantou/Meziantou.Analyzer", "MIT", "analyzer"),
    ("meziantou/Meziantou.Framework", "MIT", "domain_lib"),
    ("SuperJMN/DotnetPackaging", "MIT", "domain_lib"),
    ("litedb-org/LiteDB", "MIT", "database"),
    ("Puchaczov/Musoq", "MIT", "parser"),
    ("jonathanpeppers/spice", "MIT", "domain_lib"),
    ("POW-Software/ByteSync", "MIT", "service"),
    ("fluentmigrator/fluentmigrator", "Apache-2.0", "database"),
    ("JasperFx/marten", "MIT", "database"),
    ("GeneralLibrary/GeneralUpdate", "Apache-2.0", "domain_lib"),
    ("reqnroll/Reqnroll", "BSD-3-Clause", "parser"),
    ("jscarle/LightResults", "MIT", "domain_lib"),
    ("RicoSuter/NJsonSchema", "MIT", "parser"),
    ("drasi-project/drasi-platform", "Apache-2.0", "service"),
    ("eiriktsarpalis/PolyType", "MIT", "domain_lib"),
    ("foxminchan/BookWorm", "MIT", "service"),
    ("AArnott/Nerdbank.MessagePack", "MIT", "codec"),
    ("a2aproject/a2a-dotnet", "Apache-2.0", "protocol"),
    ("graphql-dotnet/graphql-dotnet", "MIT", "parser"),
    ("kubernetes-client/csharp", "Apache-2.0", "service"),
    ("managedcode/dotnet-skills", "MIT", "domain_lib"),
    ("andrewlock/NetEscapades.EnumGenerators", "MIT", "analyzer"),
    ("rubenwe/StlVault", "MIT", "domain_lib"),
    ("danielgerlag/workflow-core", "MIT", "state_machine"),
    ("Eventuous/eventuous", "Apache-2.0", "state_machine"),
    ("micro-elements/MicroElements.Swashbuckle.FluentValidation", "MIT", "service"),
    ("sensslen/nuget-license", "Apache-2.0", "domain_lib"),
    ("stevehansen/csv", "MIT", "parser"),
    ("stryker-mutator/stryker-net", "Apache-2.0", "analyzer"),
    ("ErikEJ/SqlServer.Rules", "MIT", "analyzer"),
    ("BeSmarterWithData/ImpactIQ", "Apache-2.0", "domain_lib"),
    ("BrighterCommand/Brighter", "MIT", "service"),
    ("Sicos1977/MSGReader", "MIT", "parser"),
    ("AIDotNet/OpenDeepWiki", "MIT", "service"),
    ("alirezanet/Gridify", "MIT", "parser"),
    ("tonybaloney/CSnakes", "MIT", "runtime"),
    ("MiCake/MiCake", "MIT", "service"),
    ("nietras/Sep", "MIT", "parser"),
    ("sandrohanea/whisper.net", "MIT", "codec"),
    ("sharpliner/sharpliner", "MIT", "domain_lib"),
    ("clawdotnet/openclaw.net", "MIT", "service"),
    ("VladimirKhil/SI", "MIT", "state_machine"),
    ("hazzik/DelegateDecompiler", "MIT", "analyzer"),
    ("GitTools/GitVersion", "MIT", "state_machine"),
    ("mivano/azure-cost-cli", "Apache-2.0", "domain_lib"),
    ("alirezanet/Husky.Net", "MIT", "domain_lib"),
    ("nbuilder/nbuilder", "MIT", "domain_lib"),
    ("poppastring/dasblog-core", "MIT", "service"),
    ("EFNext/EntityFrameworkCore.Projectables", "MIT", "analyzer"),
    ("daohainam/microservice-patterns", "MIT", "service"),
    ("devlooped/nugetizer", "MIT", "domain_lib"),
    ("YodasMyDad/ZauberCMS", "MIT", "service"),
    ("Cysharp/MagicOnion", "MIT", "protocol"),
    ("koculu/ZoneTree", "MIT", "storage"),
    ("IntelliTect/EssentialCSharp", "MIT", "domain_lib"),
    ("ptr727/PlexCleaner", "MIT", "domain_lib"),
    ("salihcantekin/Space", "MIT", "domain_lib"),
    ("mehrandvd/skunit", "MIT", "domain_lib"),
    ("FritzAndFriends/TagzApp", "MIT", "service"),
    ("hishamco/My.Extensions.Localization.Json", "MIT", "service"),
    ("Finbuckle/Finbuckle.MultiTenant", "Apache-2.0", "service"),
    ("awaescher/OllamaSharp", "MIT", "service"),
    ("lofcz/LLMTornado", "MIT", "service"),
    ("bitfaster/BitFaster.Caching", "MIT", "storage"),
    ("hadashiA/VYaml", "MIT", "parser"),
    ("mizrael/OpenSleigh", "Apache-2.0", "state_machine"),
    ("net-daemon/netdaemon", "MIT", "state_machine"),
    ("pine-vm/pine", "MIT", "runtime"),
    ("Gremlinq/ExRam.Gremlinq", "MIT", "database"),
    ("PhenX/PhenX.EntityFrameworkCore.BulkInsert", "MIT", "database"),
    ("ydb-platform/ydb-dotnet-sdk", "Apache-2.0", "database"),
    ("HMBSbige/NatTypeTester", "MIT", "protocol"),
    ("shibayan/Sharprompt", "MIT", "domain_lib"),
    ("serdedotnet/serde", "BSD-3-Clause", "codec"),
    ("NCronJob-Dev/NCronJob", "MIT", "state_machine"),
    ("daohainam/mini-web-server", "MIT", "service"),
    ("nager/Nager.Country", "MIT", "domain_lib"),
    ("bdunderscore/ndmf", "MIT", "domain_lib"),
    ("AkiKurisu/Ceres", "MIT", "state_machine"),
    ("serilog-contrib/serilog-enrichers-clientinfo", "MIT", "service"),
    ("ChilliCream/graphql-platform", "MIT", "parser"),
    ("kerryjiang/SuperSocket", "Apache-2.0", "protocol"),
    ("natemcmaster/CommandLineUtils", "Apache-2.0", "parser"),
    ("zzzprojects/System.Linq.Dynamic.Core", "Apache-2.0", "parser"),
    ("SteeltoeOSS/Steeltoe", "Apache-2.0", "service"),
    ("Giorgi/DuckDB.NET", "MIT", "database"),
    ("byme8/ZeroQL", "MIT", "parser"),
    ("grate-devs/grate", "MIT", "database"),
    ("sa-es-ir/DotNet.RateLimit", "MIT", "service"),
    ("managedcode/Storage", "MIT", "storage"),
    ("maxmind/MaxMind-DB-Reader-dotnet", "Apache-2.0", "parser"),
    ("App-vNext/Polly", "BSD-3-Clause", "state_machine"),
)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_repo_id(raw: str) -> str:
    s = str(raw or "").strip()
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:"):
        if s.lower().startswith(prefix):
            s = s[len(prefix) :]
            break
    s = s.removesuffix(".git").strip("/")
    return s


def owner_of(repo_id: str) -> str:
    norm = normalize_repo_id(repo_id)
    if "/" not in norm:
        return norm.lower()
    return norm.split("/", 1)[0].strip().lower()


def repo_name_of(repo_id: str) -> str:
    norm = normalize_repo_id(repo_id)
    if "/" not in norm:
        return norm.lower()
    return norm.split("/", 1)[1].strip().lower()


def deterministic_owner_fold(repo_id: str, n_folds: int = 5) -> int:
    if n_folds <= 0:
        raise ValueError(f"n_folds must be positive, got {n_folds}")
    own = owner_of(repo_id)
    return int(sha256_hex(own), 16) % n_folds


def _is_permissive_license(lic: str | None) -> bool:
    if not lic:
        return False
    return str(lic).strip().lower() in _PERMISSIVE_LOWER


def _extract_repo_ids_from_obj(obj: Any, out: set[str]) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("repo_id", "repo", "full_name") and isinstance(v, str) and "/" in v:
                out.add(normalize_repo_id(v))
            elif kl in ("repos", "holdout_repos", "blocked_repos") and isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and "/" in item:
                        out.add(normalize_repo_id(item))
                    else:
                        _extract_repo_ids_from_obj(item, out)
            else:
                _extract_repo_ids_from_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_repo_ids_from_obj(item, out)


@dataclass
class BlockedSets:
    repos: set[str] = field(default_factory=set)
    owners: set[str] = field(default_factory=set)
    repo_names: set[str] = field(default_factory=set)
    owner_sha256: set[str] = field(default_factory=lambda: set(DEFAULT_BLOCKED_OWNER_SHA256))
    repo_sha256: set[str] = field(default_factory=lambda: set(DEFAULT_BLOCKED_REPO_SHA256))
    sources: list[str] = field(default_factory=list)

    def add_repo(self, raw_repo: str) -> None:
        norm = normalize_repo_id(raw_repo)
        if not norm:
            return
        low = norm.lower()
        self.repos.add(low)
        self.repo_sha256.add(sha256_hex(low))
        if "/" in low:
            own, rn = low.split("/", 1)
            if own:
                self.owners.add(own)
                self.owner_sha256.add(sha256_hex(own))
            if rn:
                self.repo_names.add(rn)
                self.repo_sha256.add(sha256_hex(rn))
        else:
            self.owners.add(low)
            self.owner_sha256.add(sha256_hex(low))

    def add_blocked_entry(self, raw_entry: str) -> None:
        tok = raw_entry.strip().lower()
        if not tok or tok.startswith("#"):
            return
        if _SHA256_RE.match(tok):
            self.owner_sha256.add(tok)
            self.repo_sha256.add(tok)
            return
        if "/" in tok:
            self.add_repo(tok)
        else:
            self.owners.add(tok)
            self.owner_sha256.add(sha256_hex(tok))


def load_blocked_sets(
    *,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    v3_root: Path | None = None,
    holdout_eval_dir: Path | None = None,
    aidev_holdout_paths: Sequence[Path] = (),
    blocked_owners_file: Path | None = None,
    extra_blocked_repos: Sequence[str] = (),
) -> BlockedSets:
    """Aggregate locked holdout, canary, v1, and extra blocked owners/repos read-only."""
    blocked = BlockedSets()

    if manifest_path is not None and manifest_path.is_file():
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        for repo in mdata.get("repos") or []:
            blocked.add_repo(str(repo))
        blocked.sources.append(str(manifest_path))

    # Optionally consult HoldoutGuard when corpus pairs.jsonl is present.
    corpus_root = v3_root
    if corpus_root is None:
        env_root = os.environ.get("TEST_AUDIT_CORPUS_ROOT")
        if env_root:
            corpus_root = Path(env_root)
    if corpus_root is not None and (corpus_root / "ml" / "pairs.jsonl").is_file():
        from holdout_guard import HoldoutGuard

        guard = HoldoutGuard(v3_root=corpus_root, print_summary=False)
        for repo in guard.holdout_only_repos | guard.holdout_repos | guard.holdout_v2_repos:
            blocked.add_repo(repo)
        blocked.sources.extend(guard.loaded_sources)

    # Optionally inspect holdout evaluation artifacts directory (read-only).
    eval_dir = holdout_eval_dir
    if eval_dir is None:
        env_eval = os.environ.get("TEST_AUDIT_HOLDOUT_EVAL_DIR")
        if env_eval:
            eval_dir = Path(env_eval)
    if eval_dir is not None and eval_dir.is_dir():
        found: set[str] = set()
        for fp in sorted(eval_dir.glob("*.json")):
            try:
                _extract_repo_ids_from_obj(json.loads(fp.read_text(encoding="utf-8")), found)
            except (OSError, json.JSONDecodeError):
                continue
        for fp in sorted(eval_dir.glob("*.jsonl")):
            try:
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        _extract_repo_ids_from_obj(json.loads(line), found)
            except (OSError, json.JSONDecodeError):
                continue
        for repo in found:
            blocked.add_repo(repo)
        blocked.sources.append(str(eval_dir))

    for hp in aidev_holdout_paths:
        if hp.is_file():
            for raw in hp.read_text(encoding="utf-8").splitlines():
                tok = raw.strip()
                if tok and not tok.startswith("#"):
                    blocked.add_repo(tok)
            blocked.sources.append(str(hp))

    bo_path = blocked_owners_file
    if bo_path is None:
        env_bo = os.environ.get("TEST_AUDIT_EXTRA_BLOCKED_OWNERS_FILE")
        if env_bo:
            bo_path = Path(env_bo)
    if bo_path is not None and bo_path.is_file():
        for raw in bo_path.read_text(encoding="utf-8").splitlines():
            blocked.add_blocked_entry(raw)
        blocked.sources.append(str(bo_path))

    for raw in extra_blocked_repos:
        blocked.add_repo(raw)

    return blocked


def blocked_reason(
    repo_id: str,
    blocked: BlockedSets,
    *,
    enforce_repo_name_disjoint: bool = True,
) -> str | None:
    norm = normalize_repo_id(repo_id).lower()
    if not norm or "/" not in norm:
        return "invalid_repo_id"
    own, rn = norm.split("/", 1)
    if norm in blocked.repos:
        return "blocked_repo"
    if own in blocked.owners:
        return "blocked_owner"
    if sha256_hex(own) in blocked.owner_sha256:
        return "blocked_owner_sha256"
    if sha256_hex(norm) in blocked.repo_sha256:
        return "blocked_repo_sha256"
    if enforce_repo_name_disjoint:
        if rn in blocked.repo_names:
            return "blocked_repo_name"
        if sha256_hex(rn) in blocked.repo_sha256:
            return "blocked_repo_name_sha256"
    return None


def load_existing_pool_folds(paths: Sequence[Path], *, n_folds: int = 5) -> dict[str, int]:
    """Load existing climb_cv / pool JSONL repos and preserve their fold assignments."""
    folds: dict[str, int] = {}
    for path in paths:
        if not path.is_file():
            continue
        lines: list[str]
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            items = data.get("repos") if isinstance(data, Mapping) else data
            if isinstance(items, list):
                for row in items:
                    if not isinstance(row, Mapping):
                        continue
                    raw_repo = row.get("repo_id") or row.get("full_name") or ""
                    norm = normalize_repo_id(str(raw_repo)).lower()
                    if not norm or "/" not in norm:
                        continue
                    fold_val = _extract_fold(row, n_folds)
                    folds[norm] = fold_val if fold_val is not None else deterministic_owner_fold(norm, n_folds)
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, Mapping):
                continue
            raw_repo = row.get("repo_id") or (row.get("record") or {}).get("repo_id") or ""
            norm = normalize_repo_id(str(raw_repo)).lower()
            if not norm or "/" not in norm:
                continue
            fold_val = _extract_fold(row, n_folds)
            if fold_val is not None:
                folds[norm] = fold_val
            elif norm not in folds:
                folds[norm] = deterministic_owner_fold(norm, n_folds)
    return folds


def _extract_fold(row: Mapping[str, Any], n_folds: int) -> int | None:
    for key in ("fold", "cv_fold", "group_fold"):
        val = row.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            ival = int(val)
        except (TypeError, ValueError):
            continue
        if 0 <= ival < n_folds:
            return ival
    return None


def _load_candidate_jsonl(path: Path, language: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        repo_id = normalize_repo_id(str(row.get("full_name") or row.get("repo_id") or ""))
        if not repo_id or "/" not in repo_id:
            continue
        items.append(
            {
                "repo_id": repo_id,
                "license": str(row.get("license") or ""),
                "category": str(row.get("category") or "aidev"),
                "url": str(row.get("url") or f"https://github.com/{repo_id}"),
                "stars": int(row.get("stars") or 0),
                "pr_count": int(row.get("pr_count") or 0),
                "language": language,
            }
        )
    return items


def builtin_candidates(language: str) -> list[dict[str, Any]]:
    raw = CURATED_RUST_REPOS if language == "rust" else CURATED_CSHARP_REPOS
    out: list[dict[str, Any]] = []
    for repo_id, lic, cat in raw:
        entry: dict[str, Any] = {
            "repo_id": repo_id,
            "license": lic,
            "category": cat,
            "url": f"https://github.com/{repo_id}",
            "language": language,
        }
        if language == "csharp":
            entry["tfm_hint"] = "net8.0/net9.0/net10.0"
        out.append(entry)
    return out


def build_catalog(
    candidates: Sequence[Mapping[str, Any]],
    language: str,
    blocked: BlockedSets,
    existing_folds: Mapping[str, int] | None = None,
    *,
    max_repos: int | None = None,
    n_folds: int = 5,
    enforce_repo_name_disjoint: bool = True,
) -> dict[str, Any]:
    """Validate candidates, enforce disjointness, and assign deterministic folds."""
    existing = existing_folds or {}
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    rejected_counts: Counter[str] = Counter()
    rejected_samples: list[dict[str, str]] = []

    for cand in candidates:
        repo_id = normalize_repo_id(str(cand.get("repo_id") or cand.get("full_name") or ""))
        low = repo_id.lower()
        if not repo_id or "/" not in repo_id:
            rejected_counts["invalid_repo_id"] += 1
            continue
        if low in seen:
            rejected_counts["duplicate"] += 1
            continue
        seen.add(low)

        lic = str(cand.get("license") or "")
        if not _is_permissive_license(lic):
            rejected_counts["non_permissive_license"] += 1
            if len(rejected_samples) < 20:
                rejected_samples.append({"repo_id": repo_id, "reason": "non_permissive_license"})
            continue

        if language == "csharp" and _CSHARP_WINDOWS_OR_UI_RE.search(low):
            rejected_counts["windows_or_ui_excluded"] += 1
            if len(rejected_samples) < 20:
                rejected_samples.append({"repo_id": repo_id, "reason": "windows_or_ui_excluded"})
            continue

        breason = blocked_reason(repo_id, blocked, enforce_repo_name_disjoint=enforce_repo_name_disjoint)
        if breason is not None:
            rejected_counts[breason] += 1
            if len(rejected_samples) < 20:
                rejected_samples.append({"repo_id": repo_id, "reason": breason})
            continue

        if low in existing:
            fold = int(existing[low])
            fold_source = "existing_pool"
        else:
            fold = deterministic_owner_fold(repo_id, n_folds)
            fold_source = "sha256_owner"

        own, rn = low.split("/", 1)
        row: dict[str, Any] = {
            "repo_id": repo_id,
            "owner": own,
            "repo_name": rn,
            "url": str(cand.get("url") or f"https://github.com/{repo_id}"),
            "license": lic,
            "category": str(cand.get("category") or "general"),
            "fold": fold,
            "fold_source": fold_source,
        }
        if "stars" in cand:
            row["stars"] = int(cand["stars"])
        if "pr_count" in cand:
            row["pr_count"] = int(cand["pr_count"])
        if cand.get("tfm_hint"):
            row["tfm_hint"] = str(cand["tfm_hint"])
        kept.append(row)
        if max_repos is not None and len(kept) >= max_repos:
            break

    # Final hard disjointness assertions across all emitted repos.
    out_repos = {r["repo_id"].lower() for r in kept}
    out_owners = {r["owner"] for r in kept}
    out_names = {r["repo_name"] for r in kept}
    out_owner_sha = {sha256_hex(o) for o in out_owners}
    out_repo_sha = {sha256_hex(r) for r in out_repos}
    out_name_sha = {sha256_hex(n) for n in out_names}

    overlap = {
        "repo_overlap": len(out_repos & blocked.repos),
        "owner_overlap": len(out_owners & blocked.owners),
        "repo_name_overlap": len(out_names & blocked.repo_names) if enforce_repo_name_disjoint else 0,
        "owner_sha256_overlap": len(out_owner_sha & blocked.owner_sha256),
        "repo_sha256_overlap": len(out_repo_sha & blocked.repo_sha256),
        "repo_name_sha256_overlap": len(out_name_sha & blocked.repo_sha256) if enforce_repo_name_disjoint else 0,
    }
    if any(v != 0 for v in overlap.values()):
        raise AssertionError(f"Disjointness violation in {language} catalog: {overlap}")

    fold_counts = {str(i): sum(1 for r in kept if r["fold"] == i) for i in range(n_folds)}
    preserved_n = sum(1 for r in kept if r["fold_source"] == "existing_pool")
    return {
        "schema_version": "v3.2",
        "language": language,
        "count": len(kept),
        "fold_counts": fold_counts,
        "preserved_existing_count": preserved_n,
        "new_repo_count": len(kept) - preserved_n,
        "overlap_checks": overlap,
        "blocked_sources": list(blocked.sources),
        "rejected_counts": dict(sorted(rejected_counts.items())),
        "rejected_samples": rejected_samples,
        "repos": kept,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build validated v3.2 Rust and C# repo catalogs")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--v3-root", type=Path, default=None)
    parser.add_argument("--holdout-eval-dir", type=Path, default=None)
    parser.add_argument("--aidev-holdout", type=Path, action="append", default=[])
    parser.add_argument("--blocked-owners-file", type=Path, default=None)
    parser.add_argument("--existing-pool", type=Path, action="append", default=[])
    parser.add_argument("--aidev-rust", type=Path, default=None)
    parser.add_argument("--aidev-csharp", type=Path, default=None)
    parser.add_argument("--max-repos", type=int, default=100)
    args = parser.parse_args(argv)

    pool_paths = list(args.existing_pool)
    env_pool = os.environ.get("TEST_AUDIT_EXISTING_POOL")
    if env_pool:
        for item in env_pool.split(os.pathsep):
            if item.strip():
                pool_paths.append(Path(item.strip()))

    blocked = load_blocked_sets(
        manifest_path=args.manifest,
        v3_root=args.v3_root,
        holdout_eval_dir=args.holdout_eval_dir,
        aidev_holdout_paths=args.aidev_holdout,
        blocked_owners_file=args.blocked_owners_file,
    )
    existing_folds = load_existing_pool_folds(pool_paths)

    rust_cands = (
        _load_candidate_jsonl(args.aidev_rust, "rust")
        if args.aidev_rust and args.aidev_rust.is_file()
        else builtin_candidates("rust")
    )
    cs_cands = (
        _load_candidate_jsonl(args.aidev_csharp, "csharp")
        if args.aidev_csharp and args.aidev_csharp.is_file()
        else builtin_candidates("csharp")
    )

    rust_cat = build_catalog(rust_cands, "rust", blocked, existing_folds, max_repos=args.max_repos)
    cs_cat = build_catalog(cs_cands, "csharp", blocked, existing_folds, max_repos=args.max_repos)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rust_out = args.out_dir / "catalog_rust_v32.json"
    cs_out = args.out_dir / "catalog_csharp_v32.json"
    rust_out.write_text(json.dumps(rust_cat, indent=2) + "\n", encoding="utf-8")
    cs_out.write_text(json.dumps(cs_cat, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "rust": {
                    "path": str(rust_out),
                    "count": rust_cat["count"],
                    "fold_counts": rust_cat["fold_counts"],
                    "overlap_checks": rust_cat["overlap_checks"],
                    "rejected_counts": rust_cat["rejected_counts"],
                    "preserved_existing": rust_cat["preserved_existing_count"],
                },
                "csharp": {
                    "path": str(cs_out),
                    "count": cs_cat["count"],
                    "fold_counts": cs_cat["fold_counts"],
                    "overlap_checks": cs_cat["overlap_checks"],
                    "rejected_counts": cs_cat["rejected_counts"],
                    "preserved_existing": cs_cat["preserved_existing_count"],
                },
                "blocked_sources": blocked.sources,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
