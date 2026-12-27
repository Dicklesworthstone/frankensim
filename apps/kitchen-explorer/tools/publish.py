#!/usr/bin/env python3
"""Stage and audit the public static bundle for https://frankensim.org/kitchen-tests/.

Responsibilities:
1. Copies static web assets (`index.html`, `styles.css`, `app.js`, `js/*.js`) and built
   JSON data (`data/**`) to an output staging directory — excluding `tools/` and `tests/`.
2. Strips designated internal/non-redistributable clip reference keys (`non_redistributable_clip`,
   `raw_lab_clip_path`, `local_media_src`, `internal_workdir`) and withholds media items whose
   `redistributable` flag is explicitly `false`.
3. Performs a ZERO-TOLERANCE HARD-FAIL redaction scan over EVERY staged file. Exits non-zero if
   ANY of the following match ANY staged file:
   - Configurable `--private-names <file>` / `--private-name <regex>` customer, site, or private
     product identifiers (e.g., private SaaS brand, pilot restaurant/commissary names);
   - Local workstation or build-host paths (`/Users/...`, `/home/...`, `/data/tmp/...`, `C:\\...`);
   - PII patterns (email addresses, US phone numbers, SSN patterns);
   - API keys / secrets / private key headers (`sk-...`, `ghp_...`, `AKIA...`, `xox...`, `Bearer ...`);
   - Law V-L16 OEM brand tokens in fixture archetypes (`archetype_id` / `fixture_id` / `archetype`)
     or public text (narrowly exempting only the two committed upstream schema slugs
     `hot-holding-cabinets-and-cambros` and `kitchen-cambro-upc-hot-decay-rate` when used as
     immutable `kitchen-claims.json` / `kitchen-v1.tsv` identifiers).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
SITE_URL = "https://frankensim.org/kitchen-tests/"
DISCLAIMER = "PreOperationalDesignScreen / NoRegulatoryCertification"

# Keys stripped before public staging (non-redistributable lab clips / internal build metadata).
DROP_KEYS = {
    "non_redistributable_clip",
    "raw_lab_clip_path",
    "local_media_src",
    "internal_workdir",
    "private_notes",
}

ARCHETYPE_KEYS = {
    "archetype_id",
    "fixture_id",
    "equipment_archetype",
    "appliance_archetype",
    "fixture_archetype",
}
ARCHETYPE_ID_RE = re.compile(r"^(?:NSF|ARCH)-[A-Z0-9-]+$")

# Built-in hard-fail patterns for public verification bundles.
DEFAULT_PRIVATE_PRODUCT_PATTERNS = [
    r"\bvittles\.cloud\b",
]

LOCAL_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("macos-users-path", re.compile(r"(?:^|[\s'\"(=:,\[])/Users/[A-Za-z0-9._-]+(?:/[^\s'\"`),;\]]*)?")),
    ("linux-home-path", re.compile(r"(?:^|[\s'\"(=:,\[])/home/[A-Za-z0-9._-]+(?:/[^\s'\"`),;\]]*)?")),
    ("host-tmp-path", re.compile(r"(?:^|[\s'\"(=:,\[])/data/tmp/[^\s'\"`),;\]]*")),
    ("windows-drive-path", re.compile(r"(?:^|[\s'\"(=:,\[])[A-Za-z]:(?:\\|\\\\)(?:Users|Windows|Program Files|Temp)(?:\\|\\\\)[^\s'\"`),;\]]*", re.I)),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email-address", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.invalid\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("us-phone", re.compile(r"(?<!\d)(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
]

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("github-pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b")),
    ("private-key-pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
]

# Mirrors crates/fs-surrogate/src/quantized.rs LAW_V_L16_OEM_DENYLIST (unambiguous OEM brands).
LAW_V_L16_OEM_BRANDS = [
    "rational",
    "icombi",
    "blodgett",
    "cambro",
    "alto-shaam",
    "altoshaam",
    "halo heat",
    "halo-heat",
    "hatco",
    "polyscience",
    "hydropro",
    "turbochef",
    "merrychef",
    "panasonic",
    "captiveaire",
    "hobart",
    "robot coupe",
    "robot-coupe",
    "robotcoupe",
    "vulcan",
    "garland",
    "pitco",
    "fry" + "mas" + "ter",
    "henny penny",
    "henny-penny",
    "hennypenny",
    "kolpak",
    "traulsen",
    "hoshizaki",
    "manitowoc",
    "scotsman",
    "middleby",
    "groen",
    "vollrath",
    "vitamix",
    "meiko",
    "electrolux",
    "unox",
    "convotherm",
    "lainox",
    "miwe",
    "doyon",
    "southbend",
    "montague",
    "sammic",
]

OEM_WORD_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    (brand, re.compile(r"(?<![A-Za-z0-9])" + re.escape(brand) + r"(?![A-Za-z0-9])", re.I))
    for brand in LAW_V_L16_OEM_BRANDS
]

# Two immutable upstream identifiers in kitchen-claims.json / kitchen-v1.tsv (never allowed inside
# fixture archetype IDs or standalone brand mentions).
UPSTREAM_SLUG_ALLOWLIST = (
    "hot-holding-cabinets-and-cambros",
    "kitchen-cambro-upc-hot-decay-rate",
)

TEXT_SUFFIXES = {".html", ".css", ".js", ".mjs", ".json", ".tsv", ".csv", ".txt", ".svg", ".md"}


def load_private_patterns(private_names_file: Path | None, inline_patterns: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("private-product", re.compile(pat, re.I)) for pat in DEFAULT_PRIVATE_PRODUCT_PATTERNS
    ]
    if private_names_file is not None:
        if not private_names_file.is_file():
            raise RuntimeError(f"private-names policy file not found: {private_names_file}")
        lines = [
            ln.strip()
            for ln in private_names_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if not lines:
            raise RuntimeError(f"private-names policy file is empty: {private_names_file}")
        for idx, pat in enumerate(lines, start=1):
            patterns.append((f"private-names:{idx}", re.compile(pat, re.I)))
    for idx, pat in enumerate(inline_patterns, start=1):
        if pat.strip():
            patterns.append((f"cli-private-name:{idx}", re.compile(pat, re.I)))
    return patterns


def strip_non_redistributable_json(node: Any) -> tuple[Any, int]:
    """Strip explicitly marked non-redistributable clip refs and internal-only keys."""
    stripped = 0
    if isinstance(node, dict):
        if node.get("redistributable") is False:
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k in DROP_KEYS:
                    stripped += 1
                    continue
                if k in ("clip_url", "media_url", "video_path", "image_path", "clip_path"):
                    out[k] = None
                    stripped += 1
                else:
                    cleaned, n = strip_non_redistributable_json(v)
                    out[k] = cleaned
                    stripped += n
            out.setdefault("withheld_reason", "Non-redistributable lab clip withheld from public bundle.")
            return out, stripped
        out = {}
        for k, v in node.items():
            if k in DROP_KEYS:
                stripped += 1
                continue
            cleaned, n = strip_non_redistributable_json(v)
            out[k] = cleaned
            stripped += n
        return out, stripped
    if isinstance(node, list):
        items = []
        for item in node:
            cleaned, n = strip_non_redistributable_json(item)
            items.append(cleaned)
            stripped += n
        return items, stripped
    return node, 0


def audit_archetype_fields(node: Any, rel_path: str, violations: list[str], trail: str = "$") -> None:
    """Enforce Law V-L16 strictly on every fixture/equipment archetype field in JSON."""
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{trail}.{k}"
            if k in ARCHETYPE_KEYS and isinstance(v, str) and v.strip():
                low = v.lower()
                for brand in LAW_V_L16_OEM_BRANDS:
                    if brand in low:
                        violations.append(f"{rel_path} {here}: Law V-L16 OEM brand {brand!r} in archetype {v!r}")
                if k == "archetype_id" and not ARCHETYPE_ID_RE.match(v):
                    violations.append(
                        f"{rel_path} {here}: archetype_id {v!r} does not satisfy ^(NSF|ARCH)-[A-Z0-9-]+$"
                    )
            audit_archetype_fields(v, rel_path, violations, here)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            audit_archetype_fields(item, rel_path, violations, f"{trail}[{i}]")


def audit_collision_receipts(node: Any, rel_path: str, violations: list[str], trail: str = "$") -> None:
    """Hard-fail publish if any staged 3D exemplar/scenario receipt reports > 1.0 mm collision penetration."""
    if isinstance(node, dict):
        pen = node.get("max_penetration_mm")
        if isinstance(pen, (int, float)) and not isinstance(pen, bool) and float(pen) >= 1.0:
            violations.append(
                f"{rel_path} {trail}.max_penetration_mm: [collision-penetration-exceeded] {pen} mm >= 1.0 mm ceiling"
            )
        for k, v in node.items():
            audit_collision_receipts(v, rel_path, violations, f"{trail}.{k}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            audit_collision_receipts(item, rel_path, violations, f"{trail}[{i}]")


def scan_staged_text(
    rel_path: str,
    text: str,
    private_patterns: list[tuple[str, re.Pattern[str]]],
    violations: list[str],
) -> None:
    """Zero-tolerance scan over every line of a staged public file."""
    for line_no, line in enumerate(text.splitlines(), start=1):
        for name, rx in private_patterns:
            m = rx.search(line)
            if m:
                violations.append(f"{rel_path}:{line_no} [{name}] matched {m.group(0)!r}")
        for name, rx in LOCAL_PATH_PATTERNS:
            m = rx.search(line)
            if m:
                violations.append(f"{rel_path}:{line_no} [{name}] local host path leak {m.group(0).strip()!r}")
        for name, rx in PII_PATTERNS:
            m = rx.search(line)
            if m:
                violations.append(f"{rel_path}:{line_no} [{name}] PII leak {m.group(0)!r}")
        for name, rx in SECRET_PATTERNS:
            m = rx.search(line)
            if m:
                violations.append(f"{rel_path}:{line_no} [{name}] secret/token leak")

        # Law V-L16 OEM brand scan across public text, masking only the two immutable upstream schema slugs.
        masked = line
        for allowed in UPSTREAM_SLUG_ALLOWLIST:
            masked = masked.replace(allowed, "__UPSTREAM_SCHEMA_SLUG__")
        for brand, rx in OEM_WORD_REGEXES:
            m = rx.search(masked)
            if m:
                violations.append(f"{rel_path}:{line_no} [law-v-l16-oem] OEM brand token {brand!r} matched {m.group(0)!r}")


def stage_and_audit(
    src_app: Path,
    data_dir: Path,
    out_dir: Path,
    private_patterns: list[tuple[str, re.Pattern[str]]],
) -> dict[str, Any]:
    if not (src_app / "index.html").is_file():
        raise RuntimeError(f"missing {src_app / 'index.html'}")
    if not (data_dir / "index.json").is_file():
        raise RuntimeError(f"missing built data {data_dir / 'index.json'}; run tools/build.py first")

    out_dir.mkdir(parents=True, exist_ok=True)
    staged_files: list[Path] = []
    stripped_total = 0

    # 1. Stage static web assets (strictly excluding tools/ and tests/).
    static_files = ["index.html", "styles.css", "app.js"]
    js_dir = src_app / "js"
    if js_dir.is_dir():
        static_files.extend(sorted(str(p.relative_to(src_app)).replace("\\", "/") for p in js_dir.rglob("*.js")))

    for rel in static_files:
        src = src_app / rel
        if not src.is_file():
            raise RuntimeError(f"required static asset missing: {src}")
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "index.html":
            html = src.read_text(encoding="utf-8")
            if 'rel="canonical"' not in html:
                html = html.replace(
                    '<link rel="stylesheet" href="./styles.css">',
                    f'<link rel="canonical" href="{SITE_URL}">\n  <meta property="og:url" content="{SITE_URL}">\n  <link rel="stylesheet" href="./styles.css">',
                    1,
                )
            dst.write_text(html, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        staged_files.append(dst)

    # 2. Stage built JSON data (stripping explicitly designated non-redistributable clip keys).
    out_data = out_dir / "data"
    out_data.mkdir(parents=True, exist_ok=True)
    violations: list[str] = []
    for src in sorted(data_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(data_dir)
        dst = out_data / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".json":
            raw = src.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            cleaned, n_strip = strip_non_redistributable_json(doc)
            stripped_total += n_strip
            text = json.dumps(cleaned, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            if rel.parts[0] == "examples":
                # Changing even one input can change the calculation. Scan decoded
                # strings as usual and audit the original bytes again below.
                if n_strip or cleaned != doc:
                    raise RedactionViolationError(f"{rel}: kitchen input requires redaction")
                scan_staged_text(str(rel), text, private_patterns, violations)
                dst.write_bytes(raw)
            else:
                dst.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        staged_files.append(dst)

    # 3. Verify mandatory non-waivable disclaimer is present in index.html & js/method.js.
    for req_rel in ("index.html", "js/method.js"):
        req_path = out_dir / req_rel
        if not req_path.is_file() or DISCLAIMER not in req_path.read_text(encoding="utf-8"):
            violations.append(f"{req_rel}: missing mandatory non-waivable disclaimer {DISCLAIMER!r}")

    # 4. Verify zero external http:// or https:// CDN script/stylesheet/font references in index.html.
    index_html = (out_dir / "index.html").read_text(encoding="utf-8")
    for m in re.finditer(r"""<(?:script|link)\b[^>]+(?:src|href)\s*=\s*['"](https?://[^'"]+)['"]""", index_html, re.I):
        url = m.group(1)
        if not url.startswith(SITE_URL):
            violations.append(f"index.html: external CDN asset forbidden: {url}")

    # 5. Full hard-fail byte/text redaction & archetype audit over EVERY file in the staged output tree
    #    (including any pre-existing file left in out_dir, so stale leaks can never slip through).
    all_output_files = sorted(
        p for p in out_dir.rglob("*") if p.is_file() and p.name != "publish-manifest.json"
    )
    staged_set = {p.resolve() for p in staged_files}
    digests: dict[str, str] = {}
    for p in all_output_files:
        rel = str(p.relative_to(out_dir)).replace("\\", "/")
        if p.resolve() not in staged_set:
            violations.append(f"{rel}: unexpected pre-existing stale file in staging output directory")
        raw = p.read_bytes()
        digests[rel] = hashlib.sha256(raw).hexdigest()
        if p.suffix.lower() in TEXT_SUFFIXES:
            text = raw.decode("utf-8", errors="replace")
            scan_staged_text(rel, text, private_patterns, violations)
            if p.suffix.lower() == ".json":
                try:
                    parsed = json.loads(text)
                    audit_archetype_fields(parsed, rel, violations)
                    audit_collision_receipts(parsed, rel, violations)
                except json.JSONDecodeError as exc:
                    violations.append(f"{rel}: invalid JSON ({exc})")

    if violations:
        summary = "\n  ".join(violations[:40])
        more = f"\n  ... and {len(violations) - 40} more violation(s)" if len(violations) > 40 else ""
        raise RedactionViolationError(
            f"HARD-FAIL REDACTION GATE REFUSED PUBLISH ({len(violations)} violation(s)):\n  {summary}{more}"
        )

    publish_manifest = {
        "schema": "frankensim-kitchen-explorer-publish-manifest-v1",
        "site_url": SITE_URL,
        "disclaimer": DISCLAIMER,
        "staged_file_count": len(digests),
        "stripped_internal_fields": stripped_total,
        "files": digests,
    }
    (out_dir / "publish-manifest.json").write_text(
        json.dumps(publish_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return publish_manifest


class RedactionViolationError(RuntimeError):
    """Raised when the hard-fail redaction gate detects any disallowed leak."""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage and hard-fail audit the public frankensim.org/kitchen-tests/ bundle.")
    ap.add_argument("--src", type=Path, default=APP_DIR, help="Path to apps/kitchen-explorer source directory.")
    ap.add_argument("--data", type=Path, default=None, help="Path to built JSON data directory (default: <src>/data).")
    ap.add_argument("--out", type=Path, required=True, help="Destination directory for staged public bundle.")
    ap.add_argument("--private-names", type=Path, default=None, help="File of private customer/site/product regexes (one per line).")
    ap.add_argument("--private-name", action="append", default=[], help="Additional private regex to forbid (repeatable).")
    args = ap.parse_args(argv)

    data_dir = args.data if args.data is not None else (args.src / "data")
    try:
        patterns = load_private_patterns(args.private_names, args.private_name)
        manifest = stage_and_audit(args.src, data_dir, args.out, patterns)
    except RedactionViolationError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        print(f"publish.py error: {exc}", file=sys.stderr, flush=True)
        return 1

    print(
        f"publish.py PASSED -> {args.out} ({manifest['staged_file_count']} files staged, "
        f"{manifest['stripped_internal_fields']} internal/non-redistributable fields stripped, 0 redaction leaks)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
