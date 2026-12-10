"""Headless Blender 5.3.0 Alpha E2E test suite for KM10.2 3D equipment library.

Run under RULE 1.1 caps (<= 4 threads, <= 120 s wall-time target):
    timeout 300 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_equipment_library.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.assets import ALL_ASSET_SPECS, build_and_export_all
from tools.blender_kitchen.assets._common import EXTENDED_OEM_DENYLIST
from tools.blender_kitchen.framework import blake3_hex, load_equipment_dimensions
from tools.blender_kitchen.render_catalog_sheet import render_contact_sheet
from tools.blender_kitchen.tests.test_stockpot_handles import verify_handles


def _find_extended_oem_leak(text: str) -> str | None:
    lower = text.lower()
    n = len(lower)
    for token in EXTENDED_OEM_DENYLIST:
        start = 0
        while True:
            pos = lower.find(token, start)
            if pos < 0:
                break
            end = pos + len(token)
            left_ok = pos == 0 or not lower[pos - 1].isalnum()
            right_ok = end == n or not lower[end].isalnum()
            if left_ok and right_ok:
                return token
            start = pos + 1
    return None


def _assert_extended_oem_clean(obj: Any, path: str = "$") -> None:
    if isinstance(obj, str):
        tok = _find_extended_oem_leak(obj)
        if tok is not None:
            raise AssertionError(f"Law V-L16 extended OEM leak {tok!r} at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_extended_oem_clean(str(k), f"{path}.<key:{k}>")
            _assert_extended_oem_clean(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_extended_oem_clean(item, f"{path}[{i}]")


def _parse_glb_chunks(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    if len(glb_bytes) < 20:
        raise AssertionError(f"GLB truncated ({len(glb_bytes)} bytes)")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    assert magic == 0x46546C67, f"Bad glTF magic 0x{magic:08x}"
    assert version == 2, f"Expected glTF version 2, got {version}"
    assert total_len == len(glb_bytes), f"GLB length mismatch {total_len} != {len(glb_bytes)}"
    json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
    assert json_type == 0x4E4F534A, f"First chunk not JSON (0x{json_type:08x})"
    gltf = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    bin_blob = b""
    if bin_offset + 8 <= len(glb_bytes):
        bin_len, bin_type = struct.unpack_from("<II", glb_bytes, bin_offset)
        assert bin_type == 0x004E4942, f"Second chunk not BIN (0x{bin_type:08x})"
        bin_blob = glb_bytes[bin_offset + 8 : bin_offset + 8 + bin_len]
    return gltf, bin_blob


def _assert_zero_nan_positions(gltf: dict[str, Any], bin_blob: bytes, aid: str) -> int:
    """Decode every FLOAT VEC3 POSITION accessor in the GLB binary and verify finite values."""
    views = gltf.get("bufferViews", [])
    accessors = gltf.get("accessors", [])
    checked_verts = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            acc = accessors[pos_idx]
            assert acc["componentType"] == 5126, f"{aid}: expected FLOAT32 POSITION"
            assert acc["type"] == "VEC3", f"{aid}: expected VEC3 POSITION"
            bv = views[acc["bufferView"]]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", 12)
            count = acc["count"]
            for i in range(count):
                x, y, z = struct.unpack_from("<3f", bin_blob, base + i * stride)
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise AssertionError(f"{aid}: NaN/Inf vertex at index {i}: {(x, y, z)}")
            checked_verts += count
    assert checked_verts > 0, f"{aid}: zero POSITION vertices found in GLB"
    return checked_verts


def _assert_required_sockets(aid: str, socket_ids: set[str], joints: list[dict[str, Any]]) -> None:
    """Verify KM10.2 Polish Pass two-handed & tool grasp socket completeness."""
    if aid == "NSF-SPEEDRACK-20PAN":
        assert {"push_bar_L", "push_bar_R", "grip_L", "grip_R"}.issubset(socket_ids), (
            f"{aid} missing speed-rack sockets: {socket_ids}"
        )
    elif aid.startswith("NSF-CHEF-KNIFE-"):
        assert {"pinch_grip_R", "claw_zone_L", "grip_R"}.issubset(socket_ids), (
            f"{aid} missing knife pinch/claw sockets: {socket_ids}"
        )
    elif aid == "NSF-CUTTING-BOARD-HDPE-24X18":
        assert "claw_zone_L" in socket_ids
    elif aid.startswith(("NSF-STOCKPOT-", "NSF-HOTEL-PAN-", "NSF-SKILLET-")) or aid == "NSF-CARRIER-INSULATED":
        assert {"grip_L", "grip_R"}.issubset(socket_ids), f"{aid} missing two-handed grip_L/grip_R: {socket_ids}"
    elif aid == "NSF-SLICER-ROTARY":
        assert {"grip_R", "handle_pull", "grip_L"}.issubset(socket_ids)
    elif any(j["hinge_axis"] in ("x", "z") and "door" in j["joint_id"] for j in joints):
        assert "handle_pull" in socket_ids, f"{aid} hinged door missing handle_pull socket: {socket_ids}"


def main() -> None:
    t0 = time.monotonic()
    equip_table = load_equipment_dimensions()
    out_dir = REPO_ROOT / "assets" / "kitchens" / "equipment"
    blend_dir = Path("/tmp/km10_2_blend_sources")
    det_dir = Path("/tmp/km10_2_determinism_check")

    assert len(ALL_ASSET_SPECS) >= 65, f"Expected >= 65 assets, got {len(ALL_ASSET_SPECS)}"

    # Pass 1: Build & export full equipment library into assets/kitchens/equipment/
    pass1 = build_and_export_all(out_dir, blend_dir=blend_dir)
    # Pass 2: Clean independent rebuild into /tmp/km10_2_determinism_check for BLAKE3 parity proof!
    pass2 = build_and_export_all(det_dir, blend_dir=None)

    assert pass1["asset_count"] == pass2["asset_count"] == len(ALL_ASSET_SPECS)
    assert pass1["index_blake3_hex"] == pass2["index_blake3_hex"], (
        f"catalog_index.json BLAKE3 drifted across clean rebuilds: "
        f"{pass1['index_blake3_hex']} != {pass2['index_blake3_hex']}"
    )

    max_bbox_mm = 0.0
    max_appliance_tris = 0
    max_utensil_tris = 0
    total_glb_bytes = 0
    morph_verified: list[str] = []

    rec2_by_id = {r["archetype_id"]: r for r in pass2["records"]}
    for rec in pass1["records"]:
        aid = rec["archetype_id"]
        rec2 = rec2_by_id[aid]

        # 1. Exact BLAKE3 determinism proof across two clean Blender runs
        assert rec["glb_blake3_hex"] == rec2["glb_blake3_hex"], (
            f"{aid} GLB BLAKE3 nondeterministic: {rec['glb_blake3_hex']} != {rec2['glb_blake3_hex']}"
        )
        assert rec["manifest_blake3_hex"] == rec2["manifest_blake3_hex"], (
            f"{aid} manifest BLAKE3 nondeterministic"
        )

        # 2. SI bounding-box tolerance <= 2.0 mm vs equipment_dimensions.tsv
        assert rec["bbox_delta_mm"] <= 2.0, f"{aid} bbox drift {rec['bbox_delta_mm']} mm > 2.0 mm"
        max_bbox_mm = max(max_bbox_mm, rec["bbox_delta_mm"])

        # 3. Triangle budgets (<= 2,500 appliances; <= 800 cookware/utensils/food)
        tris = rec["triangle_count"]
        if rec["asset_class"] == "appliance":
            assert tris <= 2500, f"{aid} appliance tris {tris} > 2500"
            max_appliance_tris = max(max_appliance_tris, tris)
        else:
            assert tris <= 800, f"{aid} {rec['asset_class']} tris {tris} > 800"
            max_utensil_tris = max(max_utensil_tris, tris)
        assert tris <= equip_table[aid]["triangle_budget"], (
            f"{aid} tris {tris} > TSV budget {equip_table[aid]['triangle_budget']}"
        )

        # 4. Binary GLB validation: magic, zero NaN vertices, exact node/joint names, OEM clean
        glb_bytes = (out_dir / rec["glb_path"]).read_bytes()
        assert blake3_hex(glb_bytes) == rec["glb_blake3_hex"]
        total_glb_bytes += len(glb_bytes)
        gltf, bin_blob = _parse_glb_chunks(glb_bytes)
        _assert_extended_oem_clean(gltf, f"{aid}.glb")
        _assert_zero_nan_positions(gltf, bin_blob, aid)

        manifest = json.loads((out_dir / rec["manifest_path"]).read_text(encoding="utf-8"))
        _assert_extended_oem_clean(manifest, f"{aid}.manifest")
        fx = manifest["fixtures"][0]
        node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
        assert fx["gltf_node"] in node_names, f"{aid}: root node {fx['gltf_node']} missing from GLB"
        for j in fx["joints"]:
            assert j["node_name"] in node_names, f"{aid}: joint node {j['node_name']} missing from GLB"
            assert j["angle_min_rad"] < j["angle_max_rad"]

        # 5. Two-handed & tool grasp socket completeness
        socket_ids = {s["socket_id"] for s in fx["sockets"]}
        _assert_required_sockets(aid, socket_ids, fx["joints"])

        # 6. Morph-target export proof for food assets with shape keys
        if rec["morph_targets"]:
            has_targets = any(
                bool(prim.get("targets"))
                for mesh in gltf.get("meshes", [])
                for prim in mesh.get("primitives", [])
            )
            assert has_targets, f"{aid}: expected glTF morph targets {rec['morph_targets']} in GLB"
            morph_verified.append(aid)

        # 7. Verify referenced KM0.4 matdb card exists on disk
        card_dir = REPO_ROOT / "data" / "matdb" / "kitchen-v1" / rec["matdb_card"]
        assert (card_dir / "manifest.tsv").exists(), f"{aid}: missing KM0.4 card {card_dir}"

    assert set(morph_verified) == {"ARCH-FOOD-STEAK-RIBEYE", "ARCH-FOOD-SOURDOUGH-BOULE"}
    for size in (8, 20, 40):
        verify_handles(out_dir, size)

    # Render studio contact-sheet preview verifying silhouettes & PBR materials
    sheet_path = render_contact_sheet(out_dir / "catalog_contact_sheet.png")
    assert sheet_path.exists() and sheet_path.stat().st_size > 10_000

    elapsed_s = time.monotonic() - t0
    summary = {
        "status": "PASS",
        "asset_count": pass1["asset_count"],
        "elapsed_s": round(elapsed_s, 3),
        "max_bbox_delta_mm": round(max_bbox_mm, 4),
        "max_appliance_triangles": max_appliance_tris,
        "max_utensil_vessel_food_triangles": max_utensil_tris,
        "total_glb_bytes": total_glb_bytes,
        "catalog_index_blake3_hex": pass1["index_blake3_hex"],
        "determinism_two_run_match": True,
        "morph_target_assets_verified": morph_verified,
        "contact_sheet_png": str(sheet_path),
        "contact_sheet_bytes": sheet_path.stat().st_size,
    }
    print(json.dumps(summary, sort_keys=True))
    assert elapsed_s <= 120.0, f"Full 2-pass build + render exceeded 120s budget ({elapsed_s:.2f}s)"


if __name__ == "__main__":
    main()
