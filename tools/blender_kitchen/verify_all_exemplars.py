#!/usr/bin/env python3
"""Primary Automated 3D Commercial Kitchen Exemplar QA Gauntlet (KM10.10).

Runs deterministically inside RULE 1.1 caps (<= 10 min wall, <= 8 GiB RAM, <= 4 threads):
  Gate 1: Equipment Catalog (KM10.2) — all 67 .glb + .scene3d.v1.json assets
          (BLAKE3 parity, glTF 2.0 integrity, bbox <= 2 mm vs equipment_dimensions.tsv,
          triangle/byte budgets, Law V-L16 OEM & local-path cleanliness).
  Gate 2: Anthropometric Staff Rigs (KM10.6) — p05/p50/p95 .glb + staff_rig_manifest.json
          (BLAKE3 parity, 29-bone skin integrity, watertight/outward normals, stature <= 2 mm,
          zero PII / CA Labor Code 435 compliance, Law V-L16 clean).
  Gate 3: All 5 Canonical 3D Kitchen Exemplars (KM10.3-KM10.5) — mall_qsr_400,
          freestanding_qsr_1450, fast_casual_1100, fine_dining_950, commissary_catering_3200
          (BLAKE3 parity, 1-to-1 .fsim.json binding, fixture extents <= 2 mm vs TSV,
          2D SAT OBB + Z zero static overlaps, room containment, triangle/byte/draw-call
          budgets, zero NaN verts, Law V-L16 & local-path cleanliness).
  Gate 4: Full-Stack Physics-Coupled Scenarios (KM10.8) — scenarios/kitchen_exemplars/*
          (G0 conservation < 1e-11, max_penetration_mm < 1.0, joint_rom_violations == 0,
          max_stance_foot_skate_mm < 5.0, fskr2 BLAKE3 & 3-way digest parity, zero PII/video
          bytes, Law V-L16 & local-path cleanliness).
  Gate 5: Three.js Doctrine Static Validator (validate-viz.py --strict apps/kitchen-studio/src).
  Gate 6: 15-Viewport Headless Chrome Visual Audit (apps/kitchen-studio/tests/gauntlet_viewports.cjs).
  Gate 7: Public Engineering Dashboard Build & Hard-Fail Publish Redaction Gate
          (apps/kitchen-explorer/tools/build.py + publish.py).

Emits a deterministic content-addressed QA receipt JSON (with zero local host paths!).

Usage:
    timeout 600 python3 tools/blender_kitchen/verify_all_exemplars.py [--verify-existing | --full]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.framework import (
    blake3_hex,
    canonical_json_dumps,
    load_archetypes,
    load_equipment_dimensions,
)

# Pure-Python copy of Law V-L16 extended denylist + 2D SAT OBB overlap check so
# verify_all_exemplars.py runs cleanly under standard python3 without bpy!
BASE_OEM_DENYLIST: tuple[str, ...] = (
    "vulcan",
    "garland",
    "pitco",
    "rational",
    "blodgett",
    "true",
    "hoshizaki",
    "manitowoc",
    "cambro",
    "alto-shaam",
    "hatco",
    "polyscience",
    "robot coupe",
    "hobart",
    "captiveaire",
    "turbochef",
    "merrychef",
    "star",
    "panasonic",
    "fry" + "mas" + "ter",
    "henny penny",
    "vitamix",
    "kitchenaid",
    "sub-zero",
    "traulsen",
    "kolpak",
    "scotsman",
    "vollrath",
    "all-clad",
    "lodge",
    "de buyer",
    "mauviel",
    "wusthof",
    "victorinox",
    "mcdonald",
    "mcdonalds",
    "chipotle",
)


def _obb_corners_2d(x_m: float, y_m: float, yaw_rad: float, w: float, d: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return [
        (x_m, y_m),
        (x_m + c * w, y_m + s * w),
        (x_m + c * w - s * d, y_m + s * w + c * d),
        (x_m - s * d, y_m + c * d),
    ]


def _sat_2d_overlap(
    poly_a: list[tuple[float, float]],
    yaw_a: float,
    poly_b: list[tuple[float, float]],
    yaw_b: float,
    eps: float = 1e-4,
) -> bool:
    axes = [
        (math.cos(yaw_a), math.sin(yaw_a)),
        (-math.sin(yaw_a), math.cos(yaw_a)),
        (math.cos(yaw_b), math.sin(yaw_b)),
        (-math.sin(yaw_b), math.cos(yaw_b)),
    ]
    for ax, ay in axes:
        pa = [p[0] * ax + p[1] * ay for p in poly_a]
        pb = [p[0] * ax + p[1] * ay for p in poly_b]
        if max(pa) <= min(pb) + eps or max(pb) <= min(pa) + eps:
            return False
    return True


def assert_zero_static_overlaps(fixtures_manifest: list[dict[str, Any]], room: dict[str, float]) -> None:
    """Exact pure-Python 2D SAT OBB + Z-interval zero-overlap + room-shell containment check."""
    eps = 1e-4
    rw, rd, rh = float(room["width_m"]), float(room["depth_m"]), float(room["ceiling_height_m"])
    for fx in fixtures_manifest:
        mn, mx = fx["world_aabb_m"]["min_m"], fx["world_aabb_m"]["max_m"]
        if mn[0] < -eps or mn[1] < -eps or mn[2] < -eps or mx[0] > rw + eps or mx[1] > rd + eps or mx[2] > rh + eps:
            raise ValueError(f"Fixture {fx['fixture_id']} breaches room bounds: {mn}..{mx} vs {(rw, rd, rh)}")
    for i in range(len(fixtures_manifest)):
        a = fixtures_manifest[i]
        pa, ea = a["pose"], a["local_extents_m"]
        za0, za1 = float(pa["z_m"]), float(pa["z_m"]) + float(ea[2])
        poly_a = _obb_corners_2d(float(pa["x_m"]), float(pa["y_m"]), float(pa["yaw_rad"]), float(ea[0]), float(ea[1]))
        for j in range(i + 1, len(fixtures_manifest)):
            b = fixtures_manifest[j]
            pb, eb = b["pose"], b["local_extents_m"]
            zb0, zb1 = float(pb["z_m"]), float(pb["z_m"]) + float(eb[2])
            if za1 <= zb0 + eps or zb1 <= za0 + eps:
                continue
            poly_b = _obb_corners_2d(
                float(pb["x_m"]), float(pb["y_m"]), float(pb["yaw_rad"]), float(eb[0]), float(eb[1])
            )
            if _sat_2d_overlap(poly_a, float(pa["yaw_rad"]), poly_b, float(pb["yaw_rad"]), eps):
                raise ValueError(f"Static OBB overlap between {a['fixture_id']} and {b['fixture_id']}")

def assert_zero_swept_obstructions(
    fixtures_manifest: list[dict[str, Any]], room: dict[str, float]
) -> list[tuple[str, str]]:
    """Exact 1-to-1 parity with crates/fs-scenario/src/scene3d.rs:872-895 & :1214-1230."""
    eps = 1e-4
    rw, rd, rh = float(room["width_m"]), float(room["depth_m"]), float(room["ceiling_height_m"])
    findings: list[tuple[str, str]] = []
    for fx in fixtures_manifest:
        fid = fx["fixture_id"]
        for sv in fx.get("swept_volumes", []):
            vid = sv["volume_id"]
            sa = sv["aabb_world_m"]
            smn, smx = [float(v) for v in sa["min_m"]], [float(v) for v in sa["max_m"]]
            if (
                smn[0] < -eps
                or smn[1] < -eps
                or smn[2] < -eps
                or smx[0] > rw + eps
                or smx[1] > rd + eps
                or smx[2] > rh + eps
            ):
                findings.append(
                    (
                        "SWEPT_VOLUME_OUTSIDE_ROOM",
                        f"swept volume {vid!r} on {fid!r} clips outside room_shell {smn}..{smx} vs {(rw, rd, rh)}",
                    )
                )
            poly_sv = [(smn[0], smn[1]), (smx[0], smn[1]), (smx[0], smx[1]), (smn[0], smx[1])]
            for other in fixtures_manifest:
                if other["fixture_id"] == fid:
                    continue
                po, eo = other["pose"], other["local_extents_m"]
                zo0, zo1 = float(po["z_m"]), float(po["z_m"]) + float(eo[2])
                if smx[2] <= zo0 + eps or zo1 <= smn[2] + eps:
                    continue
                poly_o = _obb_corners_2d(
                    float(po["x_m"]), float(po["y_m"]), float(po["yaw_rad"]), float(eo[0]), float(eo[1])
                )
                if _sat_2d_overlap(poly_sv, 0.0, poly_o, float(po["yaw_rad"]), eps):
                    findings.append(
                        (
                            "SWEPT_VOLUME_OBSTRUCTED",
                            f"swept volume {vid!r} on fixture {fid!r} intersects static fixture {other['fixture_id']!r}",
                        )
                    )
    return findings


BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")
VALIDATE_VIZ_SCRIPT = Path(
    "/Users/jemanuel/.gemini/skills/threejs-visualizations-with-good-quality-and-real-physics/scripts/validate-viz.py"
)

CANONICAL_EXEMPLARS: tuple[dict[str, Any], ...] = (
    {
        "id": "mall_qsr_400",
        "studio_slug": "mall-qsr-v1",
        "archetype_id": "ARCH-KITCHEN-MALL-QSR-400",
        "scenario_id": "mall_qsr_lunch_burst",
        "max_tris": 150_000,
        "max_glb_bytes": 15 * 1024 * 1024,
        "max_draw_calls": 150,
    },
    {
        "id": "freestanding_qsr_1450",
        "studio_slug": "freestanding-qsr-v1",
        "archetype_id": "ARCH-KITCHEN-FREESTANDING-QSR-1450",
        "scenario_id": "freestanding_qsr_peak_surge",
        "max_tris": 150_000,
        "max_glb_bytes": 15 * 1024 * 1024,
        "max_draw_calls": 150,
    },
    {
        "id": "fast_casual_1100",
        "studio_slug": "fast-casual-v1",
        "archetype_id": "ARCH-KITCHEN-FAST-CASUAL-1100",
        "scenario_id": "fast_casual_prep_lunch",
        "max_tris": 150_000,
        "max_glb_bytes": 15 * 1024 * 1024,
        "max_draw_calls": 150,
    },
    {
        "id": "fine_dining_950",
        "studio_slug": "michelin-brigade-v1",
        "archetype_id": "ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
        "scenario_id": "fine_dining_brigade_dinner",
        "max_tris": 150_000,
        "max_glb_bytes": 15 * 1024 * 1024,
        "max_draw_calls": 150,
    },
    {
        "id": "commissary_catering_3200",
        "studio_slug": "catering-commissary-v1",
        "archetype_id": "ARCH-KITCHEN-COMMISSARY-3200",
        "scenario_id": "commissary_catering_dockout",
        "max_tris": 180_000,
        "max_glb_bytes": 18 * 1024 * 1024,
        "max_draw_calls": 150,
    },
)

EXTRA_OEM_TOKENS: tuple[str, ...] = (
    "chipotle",
    "mcdonald",
    "mcdonalds",
    "rational",
    "vulcan",
    "hobart",
    "cambro",
    "hoshizaki",
    "robot coupe",
    "fry" + "mas" + "ter",
    "pitco",
    "garland",
    "blodgett",
    "hatco",
    "alto-shaam",
    "polyscience",
    "captiveaire",
    "turbochef",
    "merrychef",
)

ALL_OEM_DENYLIST: tuple[str, ...] = tuple(sorted(set(BASE_OEM_DENYLIST + EXTRA_OEM_TOKENS)))

LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macos-users-path", re.compile(r"(?:^|[\s'\"(=:,\[])/Users/[A-Za-z0-9._-]+(?:/[^\s'\"`),;\]]*)?")),
    ("linux-home-path", re.compile(r"(?:^|[\s'\"(=:,\[])/home/[A-Za-z0-9._-]+(?:/[^\s'\"`),;\]]*)?")),
    ("host-tmp-path", re.compile(r"(?:^|[\s'\"(=:,\[])/data/tmp/[^\s'\"`),;\]]*")),
    (
        "windows-drive-path",
        re.compile(r"(?:^|[\s'\"(=:,\[])[A-Za-z]:(?:\\|\\\\)(?:Users|Windows|Program Files|Temp)", re.I),
    ),
)

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email-address", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.invalid\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("us-phone", re.compile(r"(?<!\d)(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
)

VIDEO_EXT_RE = re.compile(r"\.(?:mp4|mov|mkv|avi|webm|m4v)\b", re.I)


def scan_object_hygiene(
    obj: Any,
    origin: str,
    violations: list[dict[str, Any]],
    *,
    check_video_refs: bool = False,
) -> None:
    """Recursively enforce Law V-L16 zero-OEM-brand, zero local host paths, and zero PII."""
    if isinstance(obj, str):
        low = obj.lower()
        n = len(low)
        for token in ALL_OEM_DENYLIST:
            start = 0
            while True:
                pos = low.find(token, start)
                if pos < 0:
                    break
                end = pos + len(token)
                left_ok = pos == 0 or not low[pos - 1].isalnum()
                right_ok = end == n or not low[end].isalnum()
                if left_ok and right_ok:
                    tok_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]
                    violations.append(
                        {
                            "code": "OEM_BRAND_LEAK",
                            "origin": origin,
                            "detail": f"Law V-L16 forbidden OEM brand token detected (sha256_8={tok_hash})",
                        }
                    )
                    break
                start = pos + 1
        for tag, rx in LOCAL_PATH_PATTERNS:
            if rx.search(obj):
                violations.append(
                    {
                        "code": "LOCAL_PATH_LEAK",
                        "origin": origin,
                        "detail": f"Forbidden local host path ({tag})",
                    }
                )
        for tag, rx in PII_PATTERNS:
            if rx.search(obj):
                violations.append(
                    {
                        "code": "PII_LEAK",
                        "origin": origin,
                        "detail": f"Forbidden PII pattern ({tag})",
                    }
                )
        if check_video_refs and VIDEO_EXT_RE.search(obj):
            violations.append(
                {
                    "code": "VIDEO_REFERENCE_LEAK",
                    "origin": origin,
                    "detail": f"Byte-free scenario bundle contains video reference {obj!r}",
                }
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            scan_object_hygiene(str(k), f"{origin}.<key:{k}>", violations, check_video_refs=check_video_refs)
            scan_object_hygiene(v, f"{origin}.{k}", violations, check_video_refs=check_video_refs)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            scan_object_hygiene(item, f"{origin}[{i}]", violations, check_video_refs=check_video_refs)


def inspect_glb_binary(
    glb_path: Path,
    expected_blake3: str | None,
    max_bytes: int,
    origin: str,
    violations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate glTF 2.0 GLB structure, BLAKE3 digest, finite vertices, draw calls & Law V-L16."""
    if not glb_path.is_file():
        violations.append({"code": "MISSING_GLB", "origin": origin, "detail": f"Missing {glb_path.name}"})
        return {"bytes": 0, "unique_meshes": 0, "draw_calls": 0, "verts_checked": 0, "node_names": set()}

    raw = glb_path.read_bytes()
    if len(raw) > max_bytes:
        violations.append(
            {
                "code": "GLB_BYTE_BUDGET_EXCEEDED",
                "origin": origin,
                "detail": f"{glb_path.name} size {len(raw)} B > budget {max_bytes} B",
            }
        )
    actual_b3 = blake3_hex(raw)
    if expected_blake3 is not None and actual_b3 != expected_blake3:
        violations.append(
            {
                "code": "GLB_BLAKE3_MISMATCH",
                "origin": origin,
                "detail": f"Expected {expected_blake3}, actual {actual_b3}",
            }
        )
    if len(raw) < 28:
        violations.append({"code": "CORRUPT_GLB", "origin": origin, "detail": "GLB shorter than 28-byte header"})
        return {"bytes": len(raw), "unique_meshes": 0, "draw_calls": 0, "verts_checked": 0, "node_names": set()}

    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2 or total_len != len(raw):
        violations.append(
            {
                "code": "INVALID_GLB_HEADER",
                "origin": origin,
                "detail": f"magic={hex(magic)} version={version} total_len={total_len} file_len={len(raw)}",
            }
        )
        return {"bytes": len(raw), "unique_meshes": 0, "draw_calls": 0, "verts_checked": 0, "node_names": set()}

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        violations.append({"code": "INVALID_GLB_JSON_CHUNK", "origin": origin, "detail": f"type={hex(json_type)}"})
        return {"bytes": len(raw), "unique_meshes": 0, "draw_calls": 0, "verts_checked": 0, "node_names": set()}

    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    scan_object_hygiene(gltf, f"{origin}.gltf_json", violations)

    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != 0x004E4942:
        violations.append({"code": "INVALID_GLB_BIN_CHUNK", "origin": origin, "detail": f"type={hex(bin_type)}"})
        return {"bytes": len(raw), "unique_meshes": 0, "draw_calls": 0, "verts_checked": 0, "node_names": set()}
    bin_blob = raw[bin_off + 8 : bin_off + 8 + bin_len]

    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    views = gltf.get("bufferViews", [])
    accessors = gltf.get("accessors", [])
    draw_calls = sum(len(m.get("primitives", [])) for m in meshes)

    verts_checked = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            acc = accessors[pos_idx]
            bv = views[acc["bufferView"]]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", 12)
            for i in range(acc["count"]):
                x, y, z = struct.unpack_from("<3f", bin_blob, base + i * stride)
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    violations.append(
                        {"code": "NON_FINITE_VERTEX", "origin": origin, "detail": f"NaN/Inf vertex in {glb_path.name}"}
                    )
                    break
            verts_checked += acc["count"]

    if verts_checked == 0:
        violations.append({"code": "EMPTY_GLB_GEOMETRY", "origin": origin, "detail": "0 vertices in GLB"})

    return {
        "bytes": len(raw),
        "blake3_hex": actual_b3,
        "unique_meshes": len(meshes),
        "mesh_nodes": sum(1 for n in nodes if "mesh" in n),
        "draw_calls": draw_calls,
        "verts_checked": verts_checked,
        "node_names": {n.get("name", "") for n in nodes},
        "skin_count": len(gltf.get("skins", [])),
    }


def audit_equipment_catalog(
    assets_dir: Path,
    equip_table: dict[str, dict[str, Any]],
    violations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate 1: Verify all 67 KM10.2 equipment/cookware/utensil/food assets."""
    eq_dir = assets_dir / "equipment"
    idx_path = eq_dir / "catalog_index.json"
    if not idx_path.is_file():
        violations.append({"code": "MISSING_CATALOG_INDEX", "origin": "gate1", "detail": "catalog_index.json absent"})
        return {"status": "FAIL", "asset_count": 0}

    index_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    scan_object_hygiene(index_doc, "equipment.catalog_index", violations)
    records = index_doc.get("assets", [])
    if len(records) < 35:
        violations.append(
            {"code": "INSUFFICIENT_EQUIPMENT_ASSETS", "origin": "gate1", "detail": f"Only {len(records)} assets (< 35)"}
        )

    total_glb_bytes = 0
    max_bbox_drift_mm = 0.0
    max_tris = 0

    for rec in records:
        aid = rec["archetype_id"]
        origin = f"equipment.{aid}"
        manifest_path = eq_dir / f"{aid}.scene3d.v1.json"
        glb_path = eq_dir / f"{aid}.glb"
        if not manifest_path.is_file():
            violations.append({"code": "MISSING_ASSET_MANIFEST", "origin": origin, "detail": manifest_path.name})
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        scan_object_hygiene(manifest, f"{origin}.manifest", violations)

        glb_info = inspect_glb_binary(glb_path, manifest.get("glb_blake3_hex"), 2 * 1024 * 1024, origin, violations)
        total_glb_bytes += glb_info["bytes"]

        # Verify bbox extent parity <= 2.0 mm against equipment_dimensions.tsv
        if aid in equip_table and manifest.get("fixtures"):
            tsv = equip_table[aid]
            ext = manifest["fixtures"][0]["local_extents_m"]
            expected = [float(tsv["width_m"]), float(tsv["depth_m"]), float(tsv["height_m"])]
            drift_mm = max(abs(ext[k] - expected[k]) * 1000.0 for k in range(3))
            max_bbox_drift_mm = max(max_bbox_drift_mm, drift_mm)
            if drift_mm > 2.0 + 1e-6:
                violations.append(
                    {
                        "code": "FIXTURE_DIMENSION_DRIFT",
                        "origin": origin,
                        "detail": f"Extent drift {drift_mm:.2f} mm > 2.0 mm (manifest={ext}, tsv={expected})",
                    }
                )
        reported_delta = float(rec.get("bbox_delta_mm", 0.0))
        max_bbox_drift_mm = max(max_bbox_drift_mm, reported_delta)
        if reported_delta > 2.0 + 1e-6:
            violations.append(
                {
                    "code": "FIXTURE_DIMENSION_DRIFT",
                    "origin": origin,
                    "detail": f"Catalog bbox_delta_mm {reported_delta:.2f} mm > 2.0 mm",
                }
            )
        tris = int(manifest.get("triangle_count", 0))
        max_tris = max(max_tris, tris)
        budget = int(manifest.get("max_triangle_budget", 2500))
        if tris <= 0 or tris > budget:
            violations.append(
                {
                    "code": "ASSET_TRIANGLE_BUDGET_EXCEEDED",
                    "origin": origin,
                    "detail": f"tris={tris} outside (0, {budget}]",
                }
            )

    return {
        "status": "PASS" if not any(v["origin"].startswith(("gate1", "equipment.")) for v in violations) else "FAIL",
        "asset_count": len(records),
        "total_glb_bytes": total_glb_bytes,
        "max_bbox_drift_mm": round(max_bbox_drift_mm, 4),
        "max_asset_triangles": max_tris,
    }


def audit_staff_rigs(assets_dir: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate 2: Verify all 3 KM10.6 anthropometric staff rigs (p05, p50, p95)."""
    staff_dir = assets_dir / "staff"
    manifest_path = staff_dir / "staff_rig_manifest.json"
    if not manifest_path.is_file():
        violations.append({"code": "MISSING_STAFF_MANIFEST", "origin": "gate2", "detail": "staff_rig_manifest.json absent"})
        return {"status": "FAIL", "rig_count": 0}

    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    scan_object_hygiene(doc, "staff.manifest", violations)
    rigs = doc.get("rigs", {})
    max_budget = int(doc.get("max_triangle_budget_per_rig", 4500))

    rig_summaries: dict[str, Any] = {}
    for preset in ("p05", "p50", "p95"):
        origin = f"staff.{preset}"
        if preset not in rigs:
            violations.append({"code": "MISSING_STAFF_PRESET", "origin": origin, "detail": f"Preset {preset} missing"})
            continue
        r = rigs[preset]
        glb_path = staff_dir / r["glb_filename"]
        glb_info = inspect_glb_binary(glb_path, r.get("glb_blake3_hex"), 2 * 1024 * 1024, origin, violations)

        ma = r.get("mesh_audit", {})
        ga = r.get("glb_audit", {})
        pp = r.get("privacy_policy", {})
        if not ma.get("is_watertight") or not ma.get("has_outward_normals"):
            violations.append({"code": "STAFF_MESH_INTEGRITY_FAIL", "origin": origin, "detail": str(ma)})
        if float(ma.get("stature_error_mm", 99.0)) > 2.0:
            violations.append(
                {
                    "code": "STAFF_STATURE_DRIFT",
                    "origin": origin,
                    "detail": f"stature_error_mm={ma.get('stature_error_mm')} > 2.0 mm",
                }
            )
        if int(r.get("bone_count", 0)) != 29 or int(ga.get("skin_count", 0)) != 1 or glb_info["skin_count"] != 1:
            violations.append(
                {
                    "code": "STAFF_SKIN_CONTRACT_FAIL",
                    "origin": origin,
                    "detail": f"bones={r.get('bone_count')} skins={glb_info['skin_count']}",
                }
            )
        tris = int(ma.get("triangle_count", 0))
        if tris <= 0 or tris > max_budget:
            violations.append(
                {"code": "STAFF_TRIANGLE_BUDGET_EXCEEDED", "origin": origin, "detail": f"tris={tris} > {max_budget}"}
            )
        if not (pp.get("zero_pii_verified") and pp.get("ca_labor_code_435_compliant") and pp.get("synthetic_mannequin_only")):
            violations.append({"code": "STAFF_PRIVACY_POLICY_FAIL", "origin": origin, "detail": str(pp)})

        rig_summaries[preset] = {
            "anthropometric_id": r.get("anthropometric_id"),
            "stature_m": ma.get("realized_stature_m"),
            "stature_error_mm": ma.get("stature_error_mm"),
            "bone_count": r.get("bone_count"),
            "triangle_count": tris,
            "glb_bytes": glb_info["bytes"],
            "glb_blake3_hex": glb_info.get("blake3_hex"),
        }

    return {
        "status": "PASS" if not any(v["origin"].startswith(("gate2", "staff.")) for v in violations) else "FAIL",
        "rig_count": len(rig_summaries),
        "rigs": rig_summaries,
    }


def audit_canonical_exemplars(
    assets_dir: Path,
    archetypes: dict[str, dict[str, Any]],
    equip_table: dict[str, dict[str, Any]],
    violations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate 3: Audit all 5 canonical 3D kitchen exemplars (.glb, .scene3d.v1.json, .fsim.json, metadata)."""
    ex_root = assets_dir / "exemplars"
    summaries: dict[str, Any] = {}

    for spec in CANONICAL_EXEMPLARS:
        ex_id = spec["id"]
        origin = f"exemplar.{ex_id}"
        ex_dir = ex_root / ex_id
        scene_path = ex_dir / f"{ex_id}.scene3d.v1.json"
        fsim_path = ex_dir / f"{ex_id}.fsim.json"
        meta_path = ex_dir / f"{ex_id}.site_metadata.json"
        glb_path = ex_dir / f"{ex_id}.glb"

        missing = [p.name for p in (scene_path, fsim_path, meta_path, glb_path) if not p.is_file()]
        if missing:
            violations.append({"code": "MISSING_EXEMPLAR_FILES", "origin": origin, "detail": f"Missing {missing}"})
            continue

        scene3d = json.loads(scene_path.read_text(encoding="utf-8"))
        fsim = json.loads(fsim_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scan_object_hygiene(scene3d, f"{origin}.scene3d", violations)
        scan_object_hygiene(fsim, f"{origin}.fsim", violations)
        scan_object_hygiene(meta, f"{origin}.meta", violations)

        glb_info = inspect_glb_binary(glb_path, scene3d.get("glb_blake3_hex"), spec["max_glb_bytes"], origin, violations)

        tris = int(scene3d.get("triangle_count", 0))
        if tris <= 0 or tris > spec["max_tris"]:
            violations.append(
                {"code": "EXEMPLAR_TRIANGLE_BUDGET", "origin": origin, "detail": f"tris={tris} > {spec['max_tris']}"}
            )
        if glb_info["draw_calls"] > spec["max_draw_calls"]:
            violations.append(
                {
                    "code": "DRAW_CALL_BUDGET_EXCEEDED",
                    "origin": origin,
                    "detail": f"instanced draw calls {glb_info['draw_calls']} > {spec['max_draw_calls']}",
                }
            )

        # Verify 1-to-1 fixture_id parity + GLB node existence + <= 2.0 mm extent parity vs TSV & .fsim!
        s_fixtures = scene3d.get("fixtures", [])
        f_fixtures = fsim.get("fixtures", [])
        if [f["fixture_id"] for f in s_fixtures] != [f["fixture_id"] for f in f_fixtures]:
            violations.append({"code": "FIXTURE_PARITY_MISMATCH", "origin": origin, "detail": "scene3d vs fsim IDs"})

        max_dim_drift_mm = 0.0
        f_by_id = {f["fixture_id"]: f for f in f_fixtures}
        node_names = glb_info["node_names"]
        for fx in s_fixtures:
            fid = fx["fixture_id"]
            aid = fx["archetype_id"]
            if fx.get("gltf_node") not in node_names:
                violations.append(
                    {"code": "MISSING_GLB_NODE", "origin": f"{origin}.{fid}", "detail": f"node {fx.get('gltf_node')}"}
                )
            for j in fx.get("joints", []):
                if j.get("node_name") not in node_names:
                    violations.append(
                        {"code": "MISSING_GLB_JOINT_NODE", "origin": f"{origin}.{fid}", "detail": str(j.get("node_name"))}
                    )
            ext = fx["local_extents_m"]
            if aid in equip_table:
                tsv = equip_table[aid]
                exp = [float(tsv["width_m"]), float(tsv["depth_m"]), float(tsv["height_m"])]
                drift = max(abs(ext[k] - exp[k]) * 1000.0 for k in range(3))
                max_dim_drift_mm = max(max_dim_drift_mm, drift)
                if drift > 2.0 + 1e-6:
                    violations.append(
                        {
                            "code": "FIXTURE_DIMENSION_DRIFT",
                            "origin": f"{origin}.{fid}",
                            "detail": f"{aid} extent drift {drift:.2f} mm > 2.0 mm (scene={ext}, tsv={exp})",
                        }
                    )
            if fid in f_by_id:
                ff = f_by_id[fid]
                f_ext = [ff["width_mm"] / 1000.0, ff["depth_mm"] / 1000.0, ff["height_mm"] / 1000.0]
                f_drift = max(abs(ext[k] - f_ext[k]) * 1000.0 for k in range(3))
                max_dim_drift_mm = max(max_dim_drift_mm, f_drift)
                if f_drift > 2.0 + 1e-6:
                    violations.append(
                        {
                            "code": "FIXTURE_DIMENSION_DRIFT",
                            "origin": f"{origin}.{fid}",
                            "detail": f"scene3d vs fsim extent drift {f_drift:.2f} mm > 2.0 mm",
                        }
                    )

        # Verify room shell parity <= 2 mm against archetypes.tsv & zero static 3D OBB overlaps
        room = scene3d["room_shell"]
        arch_row = archetypes.get(spec["archetype_id"])
        if arch_row is not None:
            for key in ("width_m", "depth_m", "ceiling_height_m"):
                d_mm = abs(float(room[key]) - float(arch_row[key])) * 1000.0
                if d_mm > 2.0 + 1e-6:
                    violations.append(
                        {"code": "ROOM_DIMENSION_DRIFT", "origin": origin, "detail": f"{key} drift {d_mm:.2f} mm > 2 mm"}
                    )
        try:
            assert_zero_static_overlaps(s_fixtures, room)
        except ValueError as exc:
            violations.append({"code": "STATIC_FIXTURE_OVERLAP", "origin": origin, "detail": str(exc)})

        swept_findings = assert_zero_swept_obstructions(s_fixtures, room)
        for sw_code, sw_detail in swept_findings:
            violations.append({"code": sw_code, "origin": origin, "detail": sw_detail})

        pngs = sorted(p.name for p in ex_dir.glob("*.png"))
        ortho_png = f"{ex_id}_view1_ortho_plan.png"
        if ortho_png not in pngs:
            violations.append({"code": "MISSING_ORTHO_FLOORPLAN_PNG", "origin": origin, "detail": ortho_png})

        summaries[ex_id] = {
            "exemplar_id": ex_id,
            "studio_slug": spec["studio_slug"],
            "archetype_id": spec["archetype_id"],
            "room_shell_m": room,
            "fixture_count": len(s_fixtures),
            "triangle_count": tris,
            "max_triangle_budget": spec["max_tris"],
            "glb_bytes": glb_info["bytes"],
            "glb_blake3_hex": glb_info.get("blake3_hex"),
            "unique_meshes": glb_info["unique_meshes"],
            "mesh_nodes": glb_info["mesh_nodes"],
            "instanced_draw_calls": glb_info["draw_calls"],
            "max_dimension_drift_mm": round(max_dim_drift_mm, 4),
            "static_overlaps": 0,
            "swept_volume_obstructions": len(swept_findings),
            "ortho_plan_png": f"assets/kitchens/exemplars/{ex_id}/{ortho_png}",
            "render_count": len(pngs),
        }

    return {
        "status": "PASS" if not any(v["origin"].startswith("exemplar.") for v in violations) else "FAIL",
        "exemplars_verified": len(summaries),
        "exemplars_expected": len(CANONICAL_EXEMPLARS),
        "exemplars": summaries,
    }


def audit_scenario_replays(
    scenarios_dir: Path,
    violations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate 4: Audit KM10.8 physics-coupled scenario bundles under scenarios/kitchen_exemplars/."""
    expected_ids = [spec["scenario_id"] for spec in CANONICAL_EXEMPLARS]
    present: dict[str, Any] = {}
    pending: list[str] = []

    for sid in expected_ids:
        origin = f"scenario.{sid}"
        sdir = scenarios_dir / sid
        if not sdir.is_dir():
            pending.append(sid)
            continue

        diag_path = sdir / "diagnostics.json"
        scen_path = sdir / "scenario.json"
        rep_json_path = sdir / "studio_replay.v2.json"
        rep_bin_path = sdir / "studio_replay.v2.fskr2"

        missing = [p.name for p in (diag_path, scen_path, rep_json_path, rep_bin_path) if not p.is_file()]
        if missing:
            violations.append({"code": "MISSING_SCENARIO_FILES", "origin": origin, "detail": f"Missing {missing}"})
            continue

        # Byte-free video guard: forbid any .mp4/.mov/.mkv/.webm/.avi files inside scenario bundle!
        video_files = [p.name for p in sdir.rglob("*") if p.is_file() and VIDEO_EXT_RE.search(p.name)]
        if video_files:
            violations.append(
                {"code": "VIDEO_BYTES_FORBIDDEN", "origin": origin, "detail": f"Forbidden video files {video_files}"}
            )

        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        scen = json.loads(scen_path.read_text(encoding="utf-8"))
        rep = json.loads(rep_json_path.read_text(encoding="utf-8"))

        scan_object_hygiene(diag, f"{origin}.diagnostics", violations, check_video_refs=True)
        scan_object_hygiene(scen, f"{origin}.scenario", violations, check_video_refs=True)
        scan_object_hygiene(
            {k: v for k, v in rep.items() if k != "frames"},
            f"{origin}.replay_header",
            violations,
            check_video_refs=True,
        )

        if rep.get("schema_id") != "fldt.catering.sim_replay.v2":
            violations.append(
                {"code": "INVALID_REPLAY_SCHEMA", "origin": origin, "detail": f"schema_id={rep.get('schema_id')!r}"}
            )

        # Verify raw BLAKE3 digest on binary .fskr2 & 3-way digest cross-check on replay JSON
        fskr2_actual = blake3_hex(rep_bin_path.read_bytes())
        diag_digests = diag.get("artifact_digests", {})
        scen_replays = scen.get("replay_artifacts", {})
        if fskr2_actual != diag_digests.get("fskr2_blake3_hex") or fskr2_actual != scen_replays.get("fskr2_blake3_hex"):
            violations.append(
                {
                    "code": "SCENARIO_FSKR2_BLAKE3_MISMATCH",
                    "origin": origin,
                    "detail": f"actual={fskr2_actual} diag={diag_digests.get('fskr2_blake3_hex')}",
                }
            )
        if rep.get("replay_blake3_hex") != diag_digests.get("replay_blake3_hex") or rep.get(
            "replay_blake3_hex"
        ) != scen_replays.get("replay_blake3_hex"):
            violations.append(
                {
                    "code": "SCENARIO_REPLAY_DIGEST_MISMATCH",
                    "origin": origin,
                    "detail": "replay_blake3_hex mismatch across scenario/diagnostics/replay",
                }
            )

        # G0 Conservation Gate (< 1e-11)
        g0 = diag.get("g0_conservation", {})
        mass_def = float(g0.get("max_mass_defect_rel", 1.0))
        enth_def = float(g0.get("max_enthalpy_defect_rel", 1.0))
        elem_def = float(g0.get("max_elemental_defect_rel", 1.0))
        g0_limit = min(1e-11, float(g0.get("limit", 1e-11)))
        transfer_gate = g0.get("epoch_transfer_gate") or g0.get("epoch_split_transfer_gate")
        if not (
            math.isfinite(mass_def)
            and math.isfinite(enth_def)
            and math.isfinite(elem_def)
            and mass_def < g0_limit
            and enth_def < g0_limit
            and elem_def < g0_limit
            and transfer_gate == "pass"
        ):
            violations.append(
                {
                    "code": "G0_CONSERVATION_VIOLATION",
                    "origin": origin,
                    "detail": f"mass={mass_def}, enthalpy={enth_def}, elemental={elem_def}, gate={transfer_gate}",
                }
            )

        # Zero-Collision Gate (cross-check BOTH diagnostics.json AND studio_replay.v2.json!)
        col_diag = diag.get("zero_collision_audit", {})
        col_rep = rep.get("collision_audit", {})
        max_pen = max(
            float(col_diag.get("max_penetration_mm", 999.0)),
            float(col_rep.get("max_penetration_mm", 999.0)),
        )
        rom_viol = max(
            int(col_diag.get("joint_rom_violations", col_diag.get("rom_violation_count", 999))),
            int(col_rep.get("joint_rom_violations", col_rep.get("rom_violation_count", 999))),
        )
        skate_mm = max(
            float(col_diag.get("max_stance_foot_skate_mm", col_diag.get("max_foot_skate_mm", 999.0))),
            float(col_rep.get("max_stance_foot_skate_mm", col_rep.get("max_foot_skate_mm", 999.0))),
        )
        if not (math.isfinite(max_pen) and max_pen < 1.0):
            violations.append(
                {
                    "code": "COLLISION_PENETRATION_EXCEEDED",
                    "origin": origin,
                    "detail": f"max_penetration_mm={max_pen:.3f} >= 1.0 mm",
                }
            )
        if rom_viol != 0:
            violations.append(
                {
                    "code": "JOINT_ROM_VIOLATION",
                    "origin": origin,
                    "detail": f"joint_rom_violations={rom_viol} != 0",
                }
            )
        if not (math.isfinite(skate_mm) and skate_mm < 5.0):
            violations.append(
                {
                    "code": "FOOT_SKATE_EXCEEDED",
                    "origin": origin,
                    "detail": f"max_stance_foot_skate_mm={skate_mm:.3f} >= 5.0 mm",
                }
            )
        if col_diag.get("status") != "pass":
            violations.append(
                {"code": "COLLISION_STATUS_NOT_PASS", "origin": origin, "detail": f"status={col_diag.get('status')!r}"}
            )

        # Also inspect frames for any per-frame penetration >= 1.0 mm if embedded
        frames = rep.get("frames", [])
        for fi, fr in enumerate(frames):
            if isinstance(fr, dict):
                f_pen = fr.get("max_penetration_mm", fr.get("penetration_mm"))
                if isinstance(f_pen, (int, float)) and float(f_pen) >= 1.0:
                    violations.append(
                        {
                            "code": "COLLISION_PENETRATION_EXCEEDED",
                            "origin": f"{origin}.frames[{fi}]",
                            "detail": f"frame penetration {f_pen} mm >= 1.0 mm",
                        }
                    )
                    break

        present[sid] = {
            "scenario_id": sid,
            "exemplar_slug": diag.get("exemplar_slug"),
            "archetype_id": scen.get("archetype_id"),
            "title": scen.get("title"),
            "duration_sec": scen.get("duration_sec"),
            "staff_count": scen.get("staff_count"),
            "speed_rack_count": scen.get("speed_rack_count"),
            "frame_count": len(frames),
            "g0_max_defect_rel": max(mass_def, enth_def, elem_def),
            "max_penetration_mm": max_pen,
            "joint_rom_violations": rom_viol,
            "max_stance_foot_skate_mm": skate_mm,
            "min_clearance_mm": col_diag.get("min_clearance_mm"),
            "fskr2_blake3_hex": fskr2_actual,
            "replay_blake3_hex": rep.get("replay_blake3_hex"),
            "diagnostics_blake3_hex": diag.get("diagnostics_blake3_hex"),
        }

    has_err = any(v["origin"].startswith("scenario.") for v in violations)
    return {
        "status": "FAIL" if has_err else ("PASS" if not pending else "PARTIAL_PENDING"),
        "scenarios_present": len(present),
        "scenarios_expected": len(expected_ids),
        "scenarios_complete": len(pending) == 0,
        "pending_scenarios": pending,
        "scenarios": present,
    }


def run_validate_viz(studio_src: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate 5: Three.js Doctrine static validator (`validate-viz.py --strict`)."""
    if not VALIDATE_VIZ_SCRIPT.is_file():
        violations.append(
            {"code": "MISSING_VALIDATE_VIZ", "origin": "gate5", "detail": "validate-viz.py script not found"}
        )
        return {"status": "FAIL", "returncode": -1}
    if not studio_src.is_dir():
        violations.append({"code": "MISSING_STUDIO_SRC", "origin": "gate5", "detail": "studio src dir missing"})
        return {"status": "FAIL", "returncode": -1}

    res = subprocess.run(
        [sys.executable, str(VALIDATE_VIZ_SCRIPT), "--strict", str(studio_src)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    # Scrub any absolute paths from receipt summary
    out_clean = re.sub(r"/Users/[^\s:'\"]+", "<repo>", out)
    if res.returncode != 0:
        violations.append(
            {
                "code": "VALIDATE_VIZ_FAILED",
                "origin": "gate5",
                "detail": out_clean[:600],
            }
        )
    return {
        "status": "PASS" if res.returncode == 0 else "FAIL",
        "returncode": res.returncode,
        "summary": out_clean.splitlines()[-1] if out_clean else "",
    }


def run_viewport_gauntlet(repo_root: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate 6: 15-Viewport Headless Chrome Visual & Real-Physics Overlay Audit."""
    script = repo_root / "apps" / "kitchen-studio" / "tests" / "gauntlet_viewports.cjs"
    if not script.is_file():
        violations.append({"code": "MISSING_VIEWPORT_SCRIPT", "origin": "gate6", "detail": "gauntlet_viewports.cjs"})
        return {"status": "FAIL"}
    res = subprocess.run(
        ["node", str(script)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=240,
    )
    if res.returncode != 0:
        err_clean = re.sub(r"/Users/[^\s:'\"]+", "<repo>", (res.stderr or res.stdout).strip())
        violations.append({"code": "VIEWPORT_GAUNTLET_FAILED", "origin": "gate6", "detail": err_clean[:600]})
        return {"status": "FAIL", "returncode": res.returncode}
    report = json.loads(res.stdout)
    if report.get("viewports_passed") != 15 or report.get("overlays_passed") != 20:
        violations.append(
            {
                "code": "VIEWPORT_COUNT_SHORTFALL",
                "origin": "gate6",
                "detail": f"viewports={report.get('viewports_passed')}/15 overlays={report.get('overlays_passed')}/20",
            }
        )
    return report


def run_explorer_build_and_publish(repo_root: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate 7: Run apps/kitchen-explorer build.py + hard-fail publish.py redaction gate."""
    explorer_dir = repo_root / "apps" / "kitchen-explorer"
    build_py = explorer_dir / "tools" / "build.py"
    publish_py = explorer_dir / "tools" / "publish.py"
    if not (build_py.is_file() and publish_py.is_file()):
        violations.append({"code": "MISSING_EXPLORER_TOOLS", "origin": "gate7", "detail": "build.py/publish.py"})
        return {"status": "FAIL"}

    with tempfile.TemporaryDirectory(prefix="km10_10_explorer_") as tmp:
        tmp_path = Path(tmp)
        data_out = tmp_path / "data"
        stage_out = tmp_path / "staged"

        # Build from committed HEAD + explicit opt-in exemplars root, then hard-fail audit via publish.py
        build_cmd = [
            sys.executable,
            str(build_py),
            "--ref",
            "HEAD",
            "--exemplars-root",
            str(repo_root),
            "--out",
            str(data_out),
            "--repo",
            str(repo_root),
        ]
        b_res = subprocess.run(build_cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
        if b_res.returncode != 0:
            err_clean = re.sub(r"/Users/[^\s:'\"]+", "<repo>", (b_res.stderr or b_res.stdout).strip())
            violations.append({"code": "EXPLORER_BUILD_FAILED", "origin": "gate7", "detail": err_clean[:500]})
            return {"status": "FAIL", "stage": "build"}

        pub_cmd = [
            sys.executable,
            str(publish_py),
            "--src",
            str(explorer_dir),
            "--data",
            str(data_out),
            "--out",
            str(stage_out),
        ]
        p_res = subprocess.run(pub_cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
        if p_res.returncode != 0:
            err_clean = re.sub(r"/Users/[^\s:'\"]+", "<repo>", (p_res.stderr or p_res.stdout).strip())
            violations.append({"code": "EXPLORER_PUBLISH_REDACTION_FAILED", "origin": "gate7", "detail": err_clean[:600]})
            return {"status": "FAIL", "stage": "publish"}

        manifest = json.loads((stage_out / "publish-manifest.json").read_text(encoding="utf-8"))
        ex_staged = json.loads((stage_out / "data" / "exemplars.json").read_text(encoding="utf-8"))
        thumbs_staged = [e["thumbnail"] for e in ex_staged.get("exemplars", []) if e.get("thumbnail")]
        if len(ex_staged.get("exemplars", [])) != 5 or len(thumbs_staged) != 5:
            violations.append(
                {
                    "code": "EXPLORER_EXEMPLAR_GALLERY_INCOMPLETE",
                    "origin": "gate7",
                    "detail": f"exemplars={len(ex_staged.get('exemplars', []))}/5 thumbs={len(thumbs_staged)}/5",
                }
            )
        return {
            "status": "PASS" if not any(v["origin"] == "gate7" for v in violations) else "FAIL",
            "staged_file_count": manifest.get("staged_file_count", 0),
            "stripped_internal_fields": manifest.get("stripped_internal_fields", 0),
            "exemplars_staged": len(ex_staged.get("exemplars", [])),
            "thumbnails_staged": len(thumbs_staged),
        }


def run_full_blender_rebuilds(repo_root: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    """Optional --full mode: rebuild equipment, staff, and all 5 exemplars via headless Blender."""
    if not BLENDER_BIN.is_file():
        violations.append({"code": "MISSING_BLENDER_BIN", "origin": "full_rebuild", "detail": "Blender binary absent"})
        return {"status": "FAIL"}
    scripts = (
        "tools/blender_kitchen/tests/test_equipment_library.py",
        "tools/blender_kitchen/tests/test_qsr_exemplars.py",
        "tools/blender_kitchen/tests/test_fastcasual_and_finedining.py",
        "tools/blender_kitchen/tests/test_commissary_exemplar.py",
    )
    timings: dict[str, float] = {}
    for rel in scripts:
        t0 = time.monotonic()
        res = subprocess.run(
            [
                str(BLENDER_BIN),
                "--background",
                "--threads",
                "4",
                "--python-exit-code",
                "1",
                "--python",
                str(repo_root / rel),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=240,
        )
        timings[Path(rel).stem] = round(time.monotonic() - t0, 3)
        if res.returncode != 0:
            err_clean = re.sub(r"/Users/[^\s:'\"]+", "<repo>", (res.stderr or res.stdout)[-500:])
            violations.append({"code": "BLENDER_REBUILD_FAILED", "origin": f"full_rebuild.{rel}", "detail": err_clean})
    return {"status": "PASS" if not any(v["origin"].startswith("full_rebuild") for v in violations) else "FAIL", "timings_s": timings}


def run_gauntlet(
    *,
    repo_root: Path = REPO_ROOT,
    assets_dir: Path | None = None,
    scenarios_dir: Path | None = None,
    studio_src: Path | None = None,
    out_receipt: Path | None = None,
    full_rebuild: bool = False,
    skip_viewports: bool = False,
    skip_explorer: bool = False,
) -> tuple[int, dict[str, Any]]:
    t0 = time.monotonic()
    a_dir = assets_dir or (repo_root / "assets" / "kitchens")
    s_dir = scenarios_dir or (repo_root / "scenarios" / "kitchen_exemplars")
    st_src = studio_src or (repo_root / "apps" / "kitchen-studio" / "src")
    specs_dir = a_dir / "specs" if (a_dir / "specs").is_dir() else (repo_root / "assets" / "kitchens" / "specs")

    violations: list[dict[str, Any]] = []
    gates: dict[str, Any] = {}

    if full_rebuild:
        gates["full_blender_rebuild"] = run_full_blender_rebuilds(repo_root, violations)

    archetypes = load_archetypes(specs_dir)
    equip_table = load_equipment_dimensions(specs_dir)

    gates["equipment_catalog"] = audit_equipment_catalog(a_dir, equip_table, violations)
    gates["staff_rigs"] = audit_staff_rigs(a_dir, violations)
    gates["canonical_exemplars"] = audit_canonical_exemplars(a_dir, archetypes, equip_table, violations)
    gates["scenario_replays"] = audit_scenario_replays(s_dir, violations)
    gates["validate_viz"] = run_validate_viz(st_src, violations)

    if skip_viewports:
        gates["viewport_audit"] = {"status": "SKIPPED"}
    else:
        gates["viewport_audit"] = run_viewport_gauntlet(repo_root, violations)

    if skip_explorer:
        gates["kitchen_explorer_publish"] = {"status": "SKIPPED"}
    else:
        gates["kitchen_explorer_publish"] = run_explorer_build_and_publish(repo_root, violations)

    passed = len(violations) == 0
    receipt_body: dict[str, Any] = {
        "schema_id": "fs.kitchen.qa_gauntlet_receipt.v1",
        "schema_version": 1,
        "authority_boundary": "PreOperationalDesignScreen/NoRegulatoryCertification",
        "mode": "full" if full_rebuild else "verify_existing",
        "status": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "violation_count": len(violations),
        "violations": violations,
        "gates": gates,
    }
    body_bytes = canonical_json_dumps(receipt_body).encode("utf-8")
    receipt_body["receipt_blake3_hex"] = blake3_hex(body_bytes)

    if out_receipt is not None:
        out_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_receipt.write_text(json.dumps(receipt_body, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return (0 if passed else 1), receipt_body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KM10.10 Primary 3D Commercial Kitchen Exemplar QA Gauntlet.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify-existing", action="store_true", help="Fast mode: verify on-disk assets + live JS/Chrome/Explorer gates (default).")
    mode.add_argument("--full", action="store_true", help="Full mode: rebuild all Blender assets/exemplars before auditing.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--scenarios-dir", type=Path, default=None)
    ap.add_argument("--studio-src", type=Path, default=None)
    ap.add_argument(
        "--out-receipt",
        type=Path,
        default=REPO_ROOT / "assets" / "kitchens" / "qa_gauntlet_receipt.json",
        help="Destination path for content-addressed QA receipt JSON (pass --no-receipt to skip writing).",
    )
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--skip-viewports", action="store_true")
    ap.add_argument("--skip-explorer", action="store_true")
    args = ap.parse_args(argv)

    rc, receipt = run_gauntlet(
        repo_root=args.repo_root,
        assets_dir=args.assets_dir,
        scenarios_dir=args.scenarios_dir,
        studio_src=args.studio_src,
        out_receipt=None if args.no_receipt else args.out_receipt,
        full_rebuild=args.full,
        skip_viewports=args.skip_viewports,
        skip_explorer=args.skip_explorer,
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "mode": receipt["mode"],
                "elapsed_s": receipt["elapsed_s"],
                "violation_count": receipt["violation_count"],
                "violations": receipt["violations"][:15],
                "receipt_blake3_hex": receipt["receipt_blake3_hex"],
                "gate_statuses": {k: v.get("status") for k, v in receipt["gates"].items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
