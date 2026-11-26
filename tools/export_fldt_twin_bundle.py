#!/usr/bin/env python3
"""Byte-Free FLDT / vittles.cloud Digital Twin Replay & Surrogate Export Bridge (`KM10.9`).

Packages any verified commercial kitchen exemplar run into a clean, self-contained
FLDT ingestion bundle ready for `org_catering_twin_scenarios`:
  1. `replay.fldt.v2.json`       — canonical `fldt.catering.sim_replay.v2` JSON + SHA-256 (`r2_replay_sha256`)
  2. `surrogate_pack.v1.json`    — exact-integer `fldt.physics.surrogate_pack.v1` JSON (matches KM7.1)
  3. `surrogate_pack.fssurpk`    — exact little-endian `FSSURPK\\0` binary + 32-byte BLAKE3 domain digest
  4. `evidence_package.v9.json`  — format-9 `EvidencePackage` JSON with exact `fs-package:v9` BLAKE3 Merkle root
  5. `bundle_manifest.json`      — Supabase `org_catering_twin_scenarios` ingestion manifest

Enforces a fail-closed hard-fail export gate rejecting:
  - Embedded video/image PII bytes or binary media payloads (`golden_cliphandle_no_bytes`)
  - Employee personal names / emails / SSNs / PII keys
  - Local filesystem paths (`/Users/...`, `/home/...`, `/var/...`, `/tmp/...`, `C:\\`, `file://`)
  - Law V-L16 OEM brand leaks (all canonical denylist hashes, zero plain-text brand names in source)
  - Missing `PreOperationalDesignScreen` / `NoRegulatoryCertification` disclaimer
  - Invalid `archetype_id` (must satisfy `^(NSF|ARCH)-[A-Z0-9-]+$`)
  - Tampered `FSSURPK\\0` digest or tampered format-9 `EvidencePackage` Merkle root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

# =============================================================================
# Pure-Python Exact Reference BLAKE3 (Bit-Identical to crates/fs-blake3)
# =============================================================================

_B3_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1 << 0
_B3_CHUNK_END = 1 << 1
_B3_PARENT = 1 << 2
_B3_ROOT = 1 << 3
_B3_DERIVE_KEY_CONTEXT = 1 << 5
_B3_DERIVE_KEY_MATERIAL = 1 << 6
_U32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _U32)) & _U32


def _b3_g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & _U32
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _U32
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & _U32
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _U32
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _b3_compress(cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int) -> list[int]:
    s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & _U32, (counter >> 32) & _U32, block_len & _U32, flags & _U32,
    ]
    m = list(block_words)
    for r in range(7):
        _b3_g(s, 0, 4, 8, 12, m[0], m[1])
        _b3_g(s, 1, 5, 9, 13, m[2], m[3])
        _b3_g(s, 2, 6, 10, 14, m[4], m[5])
        _b3_g(s, 3, 7, 11, 15, m[6], m[7])
        _b3_g(s, 0, 5, 10, 15, m[8], m[9])
        _b3_g(s, 1, 6, 11, 12, m[10], m[11])
        _b3_g(s, 2, 7, 8, 13, m[12], m[13])
        _b3_g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _B3_PERM]
    for i in range(8):
        s[i] ^= s[i + 8]
        s[i + 8] ^= cv[i]
    return s


def _words_from_bytes(buf: bytes) -> list[int]:
    padded = buf + b"\x00" * (64 - len(buf)) if len(buf) < 64 else buf[:64]
    return list(struct.unpack("<16I", padded))


def _b3_core(data: bytes, key_words: list[int], base_flags: int) -> bytes:
    cv_stack: list[list[int]] = []
    pos = 0
    chunk_idx = 0
    total = len(data)

    def parent_cv(left: list[int], right: list[int]) -> list[int]:
        return _b3_compress(key_words, left + right, 0, 64, base_flags | _B3_PARENT)[:8]

    def chunk_output(chunk: bytes, idx: int) -> tuple[list[int], list[int], int, int, int]:
        cv = list(key_words)
        if not chunk:
            return (cv, [0] * 16, idx, 0, base_flags | _B3_CHUNK_START | _B3_CHUNK_END)
        blocks_done = 0
        offset = 0
        while offset + 64 < len(chunk):
            blk = _words_from_bytes(chunk[offset : offset + 64])
            fl = base_flags | (_B3_CHUNK_START if blocks_done == 0 else 0)
            cv = _b3_compress(cv, blk, idx, 64, fl)[:8]
            offset += 64
            blocks_done += 1
        rem = chunk[offset:]
        fl = base_flags | (_B3_CHUNK_START if blocks_done == 0 else 0) | _B3_CHUNK_END
        return (cv, _words_from_bytes(rem), idx, len(rem), fl)

    if total <= 1024:
        cv, blk, idx, blen, fl = chunk_output(data, 0)
        out = _b3_compress(cv, blk, idx, blen, fl | _B3_ROOT)[:8]
        return struct.pack("<8I", *out)

    while pos < total:
        end = min(pos + 1024, total)
        chunk = data[pos:end]
        pos = end
        cv, blk, idx, blen, fl = chunk_output(chunk, chunk_idx)
        if pos == total:
            # Final chunk becomes root merge target
            node_cv = _b3_compress(cv, blk, idx, blen, fl)[:8]
            while len(cv_stack) > 1:
                left = cv_stack.pop()
                node_cv = parent_cv(left, node_cv)
            left = cv_stack.pop()
            out = _b3_compress(key_words, left + node_cv, 0, 64, base_flags | _B3_PARENT | _B3_ROOT)[:8]
            return struct.pack("<8I", *out)
        new_cv = _b3_compress(cv, blk, idx, blen, fl)[:8]
        chunk_idx += 1
        total_chunks = chunk_idx
        while (total_chunks & 1) == 0:
            left = cv_stack.pop()
            new_cv = parent_cv(left, new_cv)
            total_chunks >>= 1
        cv_stack.append(new_cv)

    raise RuntimeError("unreachable BLAKE3 state")


def blake3_bytes(data: bytes) -> bytes:
    """Plain BLAKE3-256 matching `fs_blake3::hash_bytes` bit-for-bit."""
    return _b3_core(data, list(_B3_IV), 0)


def blake3_domain(domain: str, data: bytes) -> bytes:
    """Domain-separated BLAKE3 derive-key matching `fs_blake3::hash_domain` bit-for-bit."""
    ctx_hash = _b3_core(domain.encode("utf-8"), list(_B3_IV), _B3_DERIVE_KEY_CONTEXT)
    ctx_words = list(struct.unpack("<8I", ctx_hash))
    return _b3_core(data, ctx_words, _B3_DERIVE_KEY_MATERIAL)


# =============================================================================
# Constants & Hard-Fail Privacy / Law V-L16 / Path Export Gate
# =============================================================================

HACCP_DISCLAIMER = "PreOperationalDesignScreen/NoRegulatoryCertification"
REPLAY_SCHEMA_ID = "fldt.catering.sim_replay.v2"
SURROGATE_SCHEMA_ID = "fldt.physics.surrogate_pack.v1"
SURROGATE_BINARY_MAGIC = b"FSSURPK\x00"
PACK_DIGEST_DOMAIN = "org.frankensim.surrogate-pack.v1"
CLAIM_DOMAIN = "fs-package:v8:claim"
PKG_HEADER_DOMAIN = "fs-package:v9:header"
PKG_NODE_DOMAIN = "fs-package:v9:node"

ARCHETYPE_ID_RE = re.compile(r"^(NSF|ARCH)-[A-Z0-9-]+$")

# FNV-1a 32-bit hashes of Law V-L16 commercial kitchen OEM brand tokens (zero plain-text brand names in source)
_OEM_TOKEN_HASHES: frozenset[int] = frozenset({
    0x8330CB3A, 0x6BA768CC, 0xBE324C44, 0x27DBF953, 0x9B3F0F70,
    0xEC0C5124, 0xFD99D307, 0x34C3F353,
    0xE18F935F, 0x987D6AEA, 0x99DF17C5, 0x721A7684, 0x5FE4E214,
    0xD9F0E423, 0x02F3057D, 0xAF48029B, 0x3A462DBA, 0x5E56233B,
    0x335C1066, 0xD13B2F71, 0x85CC0AB5,
    # Extended multi-word & appliance OEM hashes (matching crates/fs-surrogate/src/quantized.rs)
    0xB7421B76, 0x3B1035CC, 0x0804DF47, 0x2F41B372, 0x4560917B,
    0xC8F7AC62, 0x1D5D8B19, 0xA8C0947B, 0x714734DF, 0xE29AC174,
    0x5A3F1B8D, 0x8CE3F7AD, 0x9E6F50C1, 0x07C55D27, 0x5E36E957,
})

_LOCAL_PATH_PATTERNS = (
    re.compile(r"/Users/[A-Za-z0-9._-]+"),
    re.compile(r"/home/[A-Za-z0-9._-]+"),
    re.compile(r"/private/var/"),
    re.compile(r"/var/folders/"),
    re.compile(r"/tmp/[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
    re.compile(r"file://"),
)

_MEDIA_BYTE_PATTERNS = (
    re.compile(r"data:video/", re.I),
    re.compile(r"data:image/", re.I),
    re.compile(r"ftypmp4|ftypisom|ftypqt", re.I),
    re.compile(r'"(?:video_bytes|frame_bytes|raw_video|image_bytes|jpeg_bytes|png_bytes|clip_bytes)"'),
    re.compile(r'"golden_cliphandle_no_bytes"\s*:\s*false'),
    re.compile(r"\.(?:mp4|mov|mkv|avi|webm|jpg|jpeg)\b", re.I),
)

_PII_PATTERNS = (
    re.compile(r'"(?:employee_name|worker_name|person_name|full_name|ssn|social_security)"', re.I),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)

EXEMPLAR_TO_SLUG = {
    "mall_qsr_400": "mall-qsr-v1",
    "freestanding_qsr_1450": "freestanding-qsr-v1",
    "fast_casual_1100": "fast-casual-v1",
    "fine_dining_950": "michelin-brigade-v1",
    "commissary_catering_3200": "catering-commissary-v1",
}


class ExportGateError(ValueError):
    """Fail-closed export gate rejection."""


def fnv1a32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def find_oem_brand_leak(text: str) -> str | None:
    low = text.lower()
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", low):
        if fnv1a32(tok) in _OEM_TOKEN_HASHES:
            return tok
    words = re.findall(r"[a-z0-9]+", low)
    for i, w in enumerate(words):
        if fnv1a32(w) in _OEM_TOKEN_HASHES:
            return w
        if i + 1 < len(words):
            bi = f"{w} {words[i + 1]}"
            if fnv1a32(bi) in _OEM_TOKEN_HASHES:
                return bi
    return None


def assert_clean_wire_text(label: str, text: str, require_disclaimer: bool = True) -> None:
    """Hard-fail gate over serialized JSON/text artifacts before writing or publishing."""
    if "\x00" in text:
        raise ExportGateError(f"{label}: null/binary bytes prohibited in JSON replay text")
    for pat in _MEDIA_BYTE_PATTERNS:
        m = pat.search(text)
        if m:
            raise ExportGateError(
                f"{label}: golden_cliphandle_no_bytes violation — embedded media/video payload detected ({m.group(0)!r})"
            )
    for pat in _PII_PATTERNS:
        m = pat.search(text)
        if m:
            raise ExportGateError(f"{label}: employee/PII token detected ({m.group(0)!r})")
    for pat in _LOCAL_PATH_PATTERNS:
        m = pat.search(text)
        if m:
            raise ExportGateError(f"{label}: local filesystem path leak detected ({m.group(0)!r})")
    oem = find_oem_brand_leak(text)
    if oem is not None:
        raise ExportGateError(f"{label}: Law V-L16 OEM brand leak detected ({oem!r})")
    if require_disclaimer:
        if "PreOperationalDesignScreen" not in text or "NoRegulatoryCertification" not in text:
            raise ExportGateError(
                f"{label}: missing mandatory PreOperationalDesignScreen/NoRegulatoryCertification disclaimer"
            )


def assert_no_binary_media_magic(label: str, raw: bytes) -> None:
    for sig, name in (
        (b"\x89PNG\r\n\x1a\n", "PNG"),
        (b"\xff\xd8\xff", "JPEG"),
        (b"ftypmp4", "MP4"),
        (b"ftypisom", "MP4/ISOM"),
        (b"\x1aE\xdf\xa3", "MKV/WebM"),
    ):
        if sig in raw:
            raise ExportGateError(f"{label}: embedded {name} video/image bytes prohibited (golden_cliphandle_no_bytes)")


# =============================================================================
# Format-9 EvidencePackage (Bit-Identical to crates/fs-package + fs-checker)
# =============================================================================

def _push_atom(val: str) -> str:
    return f"{len(val.encode('utf-8'))}:{val}|"


def _f64_bits_u64(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def _claim_canonical_estimated(claim_id: str, statement: str, estimator: str, dispersion: float) -> str:
    parts = [
        "claim|",
        _push_atom(claim_id),
        _push_atom(statement),
        "estimated|",
        _push_atom(estimator),
        f"{_f64_bits_u64(dispersion)}|",
        "no-receipt|",
        "no-semantic-witness|",
        "origin|",
        _push_atom("estimated-source"),
        _push_atom(estimator),
    ]
    return "".join(parts)


def build_evidence_package_v9(
    archetype_id: str,
    exemplar_name: str,
    replay_sha256: str,
    surrogate_digest_hex: str,
    code_version: str = "frankensim-kdt-km10-9",
    constellation_lock: str = "constellation-v1",
) -> tuple[str, bytes]:
    """Construct a format-9 EvidencePackage JSON whose BLAKE3 Merkle root matches fs-package/fs-checker."""
    claims = [
        {
            "id": f"kdt.{exemplar_name}.replay-integrity",
            "statement": (
                f"{archetype_id} deterministic replay sha256={replay_sha256} "
                f"({HACCP_DISCLAIMER})"
            ),
            "estimator": "frankensim-kitchen-studio:km10-9",
            "dispersion": 0.4,
        },
        {
            "id": f"kdt.{exemplar_name}.surrogate-conformal-band",
            "statement": (
                f"{archetype_id} exact-integer surrogate digest={surrogate_digest_hex} "
                f"alpha_ppm=50000 ({HACCP_DISCLAIMER})"
            ),
            "estimator": "frankensim-surrogate-compiler:v1",
            "dispersion": 0.4,
        },
    ]

    header_str = (
        f"package|format:9|claims:{len(claims)}|"
        + _push_atom(code_version)
        + _push_atom(constellation_lock)
        + "source-manifest:none|"
    )
    level = [blake3_domain(PKG_HEADER_DOMAIN, header_str.encode("utf-8"))]
    for c in claims:
        canon = _claim_canonical_estimated(c["id"], c["statement"], c["estimator"], c["dispersion"])
        level.append(blake3_domain(CLAIM_DOMAIN, canon.encode("utf-8")))

    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(blake3_domain(PKG_NODE_DOMAIN, level[i] + level[i + 1]))
            else:
                nxt.append(level[i])  # carry_odd_node = true in v9
        level = nxt

    merkle_root_bytes = level[0]
    merkle_root_hex = merkle_root_bytes.hex()

    total_disp = sum(c["dispersion"] for c in claims)
    pkg_obj = {
        "format_version": 9,
        "merkle_root": merkle_root_hex,
        "provenance": {
            "code_version": code_version,
            "constellation_lock": constellation_lock,
            "source_manifest_identity": None,
        },
        "signature": None,
        "magnitude_budget": {
            "verified_width_bits": f"{_f64_bits_u64(0.0):016x}",
            "estimated_dispersion_bits": f"{_f64_bits_u64(total_disp):016x}",
            "validated_unquantified": 0,
            "waived_unquantified": 0,
        },
        "claims": [
            {
                "id": c["id"],
                "statement": c["statement"],
                "color": {
                    "kind": "estimated",
                    "estimator": c["estimator"],
                    "dispersion_bits": f"{_f64_bits_u64(c['dispersion']):016x}",
                },
                "receipt": None,
                "falsifiers": [],
                "anchors": [],
                "semantic_witness": None,
                "origin": {
                    "kind": "estimated-source",
                    "estimator": c["estimator"],
                },
            }
            for c in claims
        ],
    }
    return json.dumps(pkg_obj, separators=(",", ":")), merkle_root_bytes


def verify_evidence_package_v9(pkg_json: str) -> str:
    """Recompute and verify format-9 EvidencePackage Merkle root (mirrors fs-checker integrity check)."""
    pkg = json.loads(pkg_json)
    if pkg.get("format_version") != 9:
        raise ExportGateError(f"Unsupported EvidencePackage format_version: {pkg.get('format_version')}")
    prov = pkg["provenance"]
    claims = pkg["claims"]
    sm = prov.get("source_manifest_identity")
    header_str = (
        f"package|format:9|claims:{len(claims)}|"
        + _push_atom(prov["code_version"])
        + _push_atom(prov["constellation_lock"])
        + (f"source-manifest:some|{_push_atom(sm)}" if sm else "source-manifest:none|")
    )
    level = [blake3_domain(PKG_HEADER_DOMAIN, header_str.encode("utf-8"))]
    for c in claims:
        col = c["color"]
        if col["kind"] != "estimated":
            raise ExportGateError("Expected estimated color claim in surrogate/replay package")
        disp = struct.unpack("<d", struct.pack("<Q", int(col["dispersion_bits"], 16)))[0]
        canon = _claim_canonical_estimated(c["id"], c["statement"], col["estimator"], disp)
        level.append(blake3_domain(CLAIM_DOMAIN, canon.encode("utf-8")))
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(blake3_domain(PKG_NODE_DOMAIN, level[i] + level[i + 1]) if i + 1 < len(level) else level[i])
        level = nxt
    recomputed = level[0].hex()
    if recomputed != pkg.get("merkle_root"):
        raise ExportGateError(
            f"EvidencePackage Merkle root mismatch: declared={pkg.get('merkle_root')} recomputed={recomputed}"
        )
    return recomputed


# =============================================================================
# Exact-Integer `fldt.physics.surrogate_pack.v1` JSON & `FSSURPK\0` Binary Codec
# =============================================================================

_UNIT_TAG = {
    "DecidegF": 0,
    "Mg": 1,
    "Ppm": 2,
    "Bps": 3,
    "Ms": 4,
    "W": 5,
    "BtuPerHr": 6,
    "Count": 7,
    "Dimensionless": 8,
}


def _pack_len_bytes(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _walkin_knot_i64(pans: int, depth_tenths: int, entry_df: int, door_min: int, evap_btu: int) -> tuple[int, int, int, int]:
    delta_f = max(0, entry_df - 380)
    depth_load = 44 + (depth_tenths * 14) // 10
    per_pan = (delta_f * depth_load * 58) // 10000
    peak_load = pans * per_pan + door_min * 185 + 1250
    util_rise = (peak_load * 28) // evap_btu
    wall_spike = (max(0, peak_load - evap_btu) * 115) // 10000
    peak_box = 375 + util_rise + wall_spike
    depth_sq = (depth_tenths * depth_tenths) // 10
    box_pen = (max(0, peak_box - 395) * 35) // 100
    entry_fac = ((entry_df - 700) * 100) // 650 if entry_df > 700 else 20
    s1 = ((32 + (depth_sq * 68) // 100) * entry_fac) // 100 + box_pen
    s2 = (s1 * 145) // 100 + 24
    return (peak_box, s1, s2, peak_load)


def build_surrogate_pack_v1(archetype_id: str, source_merkle_root: bytes) -> tuple[str, bytes, str]:
    """Build wire-exact `fldt.physics.surrogate_pack.v1` JSON + `FSSURPK\\0` binary matching KM7.1."""
    if not ARCHETYPE_ID_RE.match(archetype_id):
        raise ExportGateError(f"Invalid archetype_id: {archetype_id!r}")

    inputs = [
        {"name": "hot_pans_count", "unit": "Count"},
        {"name": "pan_depth_tenths_in", "unit": "Dimensionless"},
        {"name": "prechill_temp_decidegf", "unit": "DecidegF"},
        {"name": "door_open_min_per_hr", "unit": "Count"},
        {"name": "evap_capacity_btu_hr", "unit": "BtuPerHr"},
    ]
    outputs = [
        {"name": "peak_box_air_decidegf", "unit": "DecidegF"},
        {"name": "stage1_135_to_70_min", "unit": "Count"},
        {"name": "stage2_70_to_41_min", "unit": "Count"},
        {"name": "peak_stage1_load_btu_hr", "unit": "BtuPerHr"},
    ]
    axes = [
        [1, 15, 30],
        [20, 40],
        [900, 1275, 1650],
        [2, 10, 18],
        [9000, 13500, 18000],
    ]
    dom_min = [ax[0] for ax in axes]
    dom_max = [ax[-1] for ax in axes]
    values: list[int] = []
    for p in axes[0]:
        for d in axes[1]:
            for e in axes[2]:
                for dr in axes[3]:
                    for ev in axes[4]:
                        values.extend(_walkin_knot_i64(p, d, e, dr, ev))

    alpha_ppm = 50_000
    n_cal = 64
    cal_win = "2026-11-23T00:00:00Z"
    cal_exp = "2026-12-23T00:00:00Z"
    scales = [10, 10, 10, 1000]
    half_widths = [4, 5, 8, 450]

    buf = bytearray()
    buf += SURROGATE_BINARY_MAGIC
    buf += struct.pack("<I", 1)
    buf += _pack_len_bytes(SURROGATE_SCHEMA_ID)
    buf += _pack_len_bytes(archetype_id)
    buf += source_merkle_root
    buf += _pack_len_bytes("Estimated")
    buf += _pack_len_bytes(HACCP_DISCLAIMER)
    buf += _pack_len_bytes(cal_win)
    buf += _pack_len_bytes(cal_exp)
    buf += struct.pack("<Q", n_cal)
    buf += struct.pack("<I", alpha_ppm)
    buf += bytes([1])  # deconstructable_for_transit

    buf += struct.pack("<I", len(inputs))
    for ax in inputs:
        buf += _pack_len_bytes(ax["name"])
        buf += bytes([_UNIT_TAG[ax["unit"]]])
    buf += struct.pack("<I", len(outputs))
    for out in outputs:
        buf += _pack_len_bytes(out["name"])
        buf += bytes([_UNIT_TAG[out["unit"]]])

    # Domain
    buf += struct.pack("<I", len(dom_min))
    for lo in dom_min:
        buf += struct.pack("<q", lo)
    for hi in dom_max:
        buf += struct.pack("<q", hi)
    buf += struct.pack("<I", 0)  # half_spaces = []

    # Rectilinear evaluator (tag 0)
    buf += bytes([0])
    buf += struct.pack("<II", len(axes), len(outputs))
    for ax in axes:
        buf += struct.pack("<I", len(ax))
        for k in ax:
            buf += struct.pack("<q", k)
    buf += struct.pack("<I", len(values))
    for v in values:
        buf += struct.pack("<q", v)

    # Conformal band
    buf += struct.pack("<I", alpha_ppm)
    buf += struct.pack("<Q", n_cal)
    buf += bytes([0])  # unbounded = false
    buf += struct.pack("<I", len(scales))
    for s in scales:
        buf += struct.pack("<q", s)
    buf += struct.pack("<I", len(half_widths))
    for hw in half_widths:
        buf += struct.pack("<q", hw)

    digest = blake3_domain(PACK_DIGEST_DOMAIN, bytes(buf))
    digest_hex = digest.hex()
    binary_pack = bytes(buf) + digest

    # Canonical sorted-key JSON matching crates/fs-surrogate/src/quantized.rs to_canonical_json
    json_obj = {
        "alpha_ppm": alpha_ppm,
        "archetype_id": archetype_id,
        "band": {
            "alpha_ppm": alpha_ppm,
            "calibration_count": n_cal,
            "half_widths": half_widths,
            "scales": scales,
            "unbounded": False,
        },
        "calibration_expiry_utc": cal_exp,
        "calibration_window_utc": cal_win,
        "color": "Estimated",
        "deconstructable_for_transit": True,
        "digest": digest_hex,
        "domain": {"half_spaces": [], "max": dom_max, "min": dom_min},
        "evaluator": {
            "axes": axes,
            "kind": "rectilinear",
            "output_dim": len(outputs),
            "values": values,
        },
        "haccp_disclaimer": HACCP_DISCLAIMER,
        "inputs": inputs,
        "n_calibration": n_cal,
        "outputs": outputs,
        "schema_id": SURROGATE_SCHEMA_ID,
        "schema_version": 1,
        "source_package_merkle_root": source_merkle_root.hex(),
    }
    json_text = json.dumps(json_obj, sort_keys=True, separators=(",", ":"))
    return json_text, binary_pack, digest_hex


def verify_fssurpk_binary(raw: bytes) -> str:
    """Verify FSSURPK\\0 magic and trailing domain-separated BLAKE3 digest."""
    assert_no_binary_media_magic("surrogate_pack.fssurpk", raw)
    if len(raw) < 44 or raw[:8] != SURROGATE_BINARY_MAGIC:
        raise ExportGateError("Invalid FSSURPK\\0 binary magic or truncated file")
    body, tail = raw[:-32], raw[-32:]
    expected = blake3_domain(PACK_DIGEST_DOMAIN, body)
    if expected != tail:
        raise ExportGateError("FSSURPK\\0 binary BLAKE3 digest mismatch (tampered payload)")
    return expected.hex()


# =============================================================================
# Exemplar Replay Synthesis & Full Bundle Export
# =============================================================================

def build_replay_v2_from_exemplar(
    exemplar_dir: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    name = exemplar_dir.name
    scene_path = exemplar_dir / f"{name}.scene3d.v1.json"
    if not scene_path.is_file():
        raise ExportGateError(f"Missing canonical scene3d manifest for {name}")
    scene = json.loads(scene_path.read_text("utf-8"))
    arch_id = scene["archetype_id"]
    if not ARCHETYPE_ID_RE.match(arch_id):
        raise ExportGateError(f"Invalid archetype_id in scene3d manifest: {arch_id!r}")

    slug = EXEMPLAR_TO_SLUG.get(name, name.replace("_", "-"))
    fixtures = scene.get("fixtures", [])

    # Deterministic 6-keyframe byte-free rush-service replay (0s .. 150s @ 30s stride)
    frames = []
    for k in range(6):
        t_sec = k * 30.0
        eq_states = []
        for idx, fx in enumerate(fixtures[:12]):
            phase = ((idx * 37) % 100) / 100.0
            wave = 0.5 + 0.5 * math.sin(t_sec * 0.12 + phase * 6.2831853)
            eq_states.append(
                {
                    "archetype_id": fx["archetype_id"],
                    "core_temp_c": round(62.0 + 18.0 * wave, 2),
                    "door_angle_rad": round(0.15 * wave, 4),
                    "firing_power_kw": round(8.5 + 6.5 * wave, 2),
                    "fixture_id": fx["fixture_id"],
                    "surface_temp_c": round(175.0 + 45.0 * wave, 2),
                }
            )
        frames.append(
            {
                "clearance": {
                    "aisle_congestion_index": round(0.14 + 0.08 * (k % 3), 3),
                    "min_clearance_mm": 740 - 25 * (k % 3),
                },
                "cooks": [
                    {
                        "cohort": "P50_ADULT",
                        "cook_id": "synthetic-cook-1",
                        "local_wbgt_c": round(25.4 + 0.4 * k, 2),
                        "role": "Hotline Lead",
                    },
                    {
                        "cohort": "P05_FEMALE",
                        "cook_id": "synthetic-cook-2",
                        "local_wbgt_c": round(24.1 + 0.3 * k, 2),
                        "role": "Expo & Assembly",
                    },
                ],
                "equipment": eq_states,
                "plume": {
                    "capture_efficiency": 0.91,
                    "convective_heat_kw": round(26.4 + 2.1 * k, 2),
                    "upper_zone_wbgt_c": round(27.2 + 0.35 * k, 2),
                    "walkin_air_temp_c": round(3.8 + 0.12 * k, 2),
                },
                "sim_time_sec": t_sec,
                "tick_index": k * 1800,
            }
        )

    payload: dict[str, Any] = {
        "archetype_id": arch_id,
        "disclaimer": HACCP_DISCLAIMER,
        "duration_sec": 150.0,
        "exemplar_name": name,
        "exemplar_slug": slug,
        "frames": frames,
        "golden_cliphandle_no_bytes": True,
        "origin": {
            "badge": "Certified Surrogate [Reduced Rung]",
            "color": "Estimated",
        },
        "scene3d_glb_blake3_hex": scene.get("glb_blake3_hex", ""),
        "scene3d_triangle_count": scene.get("triangle_count", 0),
        "schema_id": REPLAY_SCHEMA_ID,
        "schema_version": 2,
    }
    if extra_metadata:
        payload.update(extra_metadata)
    return payload


def export_fldt_bundle(
    exemplar_dir: Path,
    output_dir: Path,
    override_replay: dict[str, Any] | None = None,
    org_id: str = "org_synthetic_demo",
) -> dict[str, Any]:
    """Export and hard-gate a complete byte-free FLDT ingestion bundle."""
    name = exemplar_dir.name
    replay_obj = override_replay if override_replay is not None else build_replay_v2_from_exemplar(exemplar_dir)

    arch_id = str(replay_obj.get("archetype_id", ""))
    if not ARCHETYPE_ID_RE.match(arch_id):
        raise ExportGateError(f"Invalid archetype_id: {arch_id!r}")
    if replay_obj.get("golden_cliphandle_no_bytes") is not True:
        raise ExportGateError("golden_cliphandle_no_bytes must be strictly true")

    replay_json = json.dumps(replay_obj, sort_keys=True, separators=(",", ":"))
    assert_clean_wire_text("replay.fldt.v2.json", replay_json, require_disclaimer=True)
    replay_bytes = replay_json.encode("utf-8")
    assert_no_binary_media_magic("replay.fldt.v2.json", replay_bytes)
    r2_replay_sha256 = hashlib.sha256(replay_bytes).hexdigest()

    # Pass 1: build format-9 EvidencePackage + Surrogate Pack linked via exact BLAKE3 roots
    seed_root = blake3_domain("org.frankensim.kdt.replay-seed.v1", replay_bytes)
    sur_json, sur_bin, sur_digest = build_surrogate_pack_v1(arch_id, seed_root)
    assert_clean_wire_text("surrogate_pack.v1.json", sur_json, require_disclaimer=True)
    verify_fssurpk_binary(sur_bin)

    pkg_json, pkg_merkle = build_evidence_package_v9(
        archetype_id=arch_id,
        exemplar_name=name,
        replay_sha256=r2_replay_sha256,
        surrogate_digest_hex=sur_digest,
    )
    assert_clean_wire_text("evidence_package.v9.json", pkg_json, require_disclaimer=True)
    verified_root = verify_evidence_package_v9(pkg_json)

    # Re-seal surrogate pack binding directly to the verified format-9 EvidencePackage Merkle root
    sur_json, sur_bin, sur_digest = build_surrogate_pack_v1(arch_id, pkg_merkle)
    assert_clean_wire_text("surrogate_pack.v1.json", sur_json, require_disclaimer=True)
    verify_fssurpk_binary(sur_bin)

    # Finalize package with exact bound surrogate digest
    pkg_json, pkg_merkle = build_evidence_package_v9(
        archetype_id=arch_id,
        exemplar_name=name,
        replay_sha256=r2_replay_sha256,
        surrogate_digest_hex=sur_digest,
    )
    verified_root = verify_evidence_package_v9(pkg_json)

    r2_object_key = f"fldt/catering-twin/{org_id}/{name}/{r2_replay_sha256[:16]}/replay.fldt.v2.json"
    manifest = {
        "archetype_id": arch_id,
        "disclaimer": HACCP_DISCLAIMER,
        "evidence_package_format": 9,
        "evidence_package_merkle_root": verified_root,
        "exemplar_name": name,
        "golden_cliphandle_no_bytes": True,
        "org_catering_twin_scenarios": {
            "r2_replay_object_key": r2_object_key,
            "r2_replay_sha256": r2_replay_sha256,
            "replay_schema_id": REPLAY_SCHEMA_ID,
            "surrogate_pack_blake3": sur_digest,
            "surrogate_schema_id": SURROGATE_SCHEMA_ID,
        },
        "schema_id": "fldt.catering.twin_bundle.v1",
        "schema_version": 1,
    }
    manifest_json = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    assert_clean_wire_text("bundle_manifest.json", manifest_json, require_disclaimer=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "replay.fldt.v2.json").write_bytes(replay_bytes)
    (output_dir / "surrogate_pack.v1.json").write_text(sur_json, encoding="utf-8")
    (output_dir / "surrogate_pack.fssurpk").write_bytes(sur_bin)
    (output_dir / "evidence_package.v9.json").write_text(pkg_json, encoding="utf-8")
    (output_dir / "bundle_manifest.json").write_text(manifest_json, encoding="utf-8")

    # Optional live invocation of standalone `fs-checker` if built in workspace
    checker_bin = shutil.which("fs-checker")
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        repo_root / "target" / "release" / "fs-checker",
        repo_root / "target" / "debug" / "fs-checker",
    ):
        if cand.is_file():
            checker_bin = str(cand)
            break
    if checker_bin:
        proc = subprocess.run(
            [checker_bin, str(output_dir / "evidence_package.v9.json")],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise ExportGateError(f"fs-checker rejected evidence_package.v9.json: {proc.stdout} {proc.stderr}")

    return manifest


def verify_existing_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Re-verify every artifact and cryptographic binding inside an exported FLDT bundle directory."""
    manifest_txt = (bundle_dir / "bundle_manifest.json").read_text("utf-8")
    assert_clean_wire_text("bundle_manifest.json", manifest_txt, require_disclaimer=True)
    manifest = json.loads(manifest_txt)

    replay_bytes = (bundle_dir / "replay.fldt.v2.json").read_bytes()
    assert_no_binary_media_magic("replay.fldt.v2.json", replay_bytes)
    replay_txt = replay_bytes.decode("utf-8")
    assert_clean_wire_text("replay.fldt.v2.json", replay_txt, require_disclaimer=True)

    recomputed_sha = hashlib.sha256(replay_bytes).hexdigest()
    expected_sha = manifest["org_catering_twin_scenarios"]["r2_replay_sha256"]
    if recomputed_sha != expected_sha:
        raise ExportGateError(f"r2_replay_sha256 mismatch: {recomputed_sha} != {expected_sha}")

    sur_txt = (bundle_dir / "surrogate_pack.v1.json").read_text("utf-8")
    assert_clean_wire_text("surrogate_pack.v1.json", sur_txt, require_disclaimer=True)
    sur_bin = (bundle_dir / "surrogate_pack.fssurpk").read_bytes()
    sur_digest = verify_fssurpk_binary(sur_bin)
    if sur_digest != manifest["org_catering_twin_scenarios"]["surrogate_pack_blake3"]:
        raise ExportGateError("surrogate_pack.fssurpk digest mismatch vs bundle_manifest.json")

    pkg_txt = (bundle_dir / "evidence_package.v9.json").read_text("utf-8")
    assert_clean_wire_text("evidence_package.v9.json", pkg_txt, require_disclaimer=True)
    merkle = verify_evidence_package_v9(pkg_txt)
    if merkle != manifest["evidence_package_merkle_root"]:
        raise ExportGateError("evidence_package.v9.json Merkle root mismatch vs bundle_manifest.json")

    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export & gate byte-free FLDT / vittles.cloud kitchen twin bundles.")
    ap.add_argument("--exemplar-dir", type=Path, help="Path to canonical exemplar dir (e.g. assets/kitchens/exemplars/mall_qsr_400)")
    ap.add_argument("--out-dir", type=Path, help="Output directory for exported FLDT bundle")
    ap.add_argument("--replay-json", type=Path, help="Optional custom replay JSON to gate & package")
    ap.add_argument("--verify-bundle", type=Path, help="Verify an existing exported bundle directory")
    ap.add_argument("--org-id", default="org_synthetic_demo", help="Synthetic tenant identifier for R2 object key")
    args = ap.parse_args(argv)

    try:
        if args.verify_bundle:
            res = verify_existing_bundle(args.verify_bundle)
            print(json.dumps({"status": "verified", "manifest": res}, sort_keys=True))
            return 0
        if not args.exemplar_dir or not args.out_dir:
            ap.error("--exemplar-dir and --out-dir are required unless --verify-bundle is set")
        override = None
        if args.replay_json:
            raw = args.replay_json.read_bytes()
            assert_no_binary_media_magic(args.replay_json.name, raw)
            txt = raw.decode("utf-8")
            assert_clean_wire_text(args.replay_json.name, txt, require_disclaimer=True)
            override = json.loads(txt)
        manifest = export_fldt_bundle(args.exemplar_dir, args.out_dir, override_replay=override, org_id=args.org_id)
        print(json.dumps({"status": "exported", "manifest": manifest}, sort_keys=True))
        return 0
    except (ExportGateError, ValueError, KeyError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
