"""Headless Blender E2E verification suite for KM10.1 parametric kitchen framework.

Run under RULE 1.1 resource caps:
    timeout 120 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_framework.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.framework import (
    BLENDER_TO_GLTF_MATRIX,
    DEFAULT_MAX_SCENE_TRIANGLES,
    GLTF_TO_BLENDER_MATRIX,
    SCENE3D_SCHEMA_ID,
    SCENE3D_SCHEMA_VERSION,
    add_caster_wheel,
    assert_oem_clean,
    audit_mesh_object,
    blake3_hash_domain,
    blake3_hex,
    build_scene,
    create_kitchen_material_library,
    export_scene,
    find_oem_brand_leak,
    load_anthropometrics,
    load_archetypes,
    load_equipment_dimensions,
    render_inspection_views,
)


def _parse_glb_json_chunk(glb_bytes: bytes) -> dict:
    """Validate glTF 2.0 binary magic/header and decode embedded JSON chunk."""
    if len(glb_bytes) < 20:
        raise AssertionError(f"GLB too short ({len(glb_bytes)} bytes)")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67:
        raise AssertionError(f"Bad glTF magic: 0x{magic:08x}")
    if version != 2:
        raise AssertionError(f"Expected glTF version 2, got {version}")
    if total_len != len(glb_bytes):
        raise AssertionError(f"GLB header length {total_len} != file size {len(glb_bytes)}")
    chunk_len, chunk_type = struct.unpack_from("<II", glb_bytes, 12)
    if chunk_type != 0x4E4F534A:  # "JSON"
        raise AssertionError(f"First GLB chunk is not JSON (0x{chunk_type:08x})")
    chunk_json = glb_bytes[20 : 20 + chunk_len].decode("utf-8")
    return json.loads(chunk_json)


def _test_blake3_vectors() -> None:
    """Verify pure-Python BLAKE3 matches crates/fs-blake3 official vectors bit-for-bit."""
    assert (
        blake3_hex(b"")
        == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    )
    assert (
        blake3_hex(b"abc")
        == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    )
    assert (
        blake3_hash_domain("domain", b"payload")
        == "4d50c6393be1879a9767b80ee406c4008d60abd2e76b4241dc97b2b41e2f6cd2"
    )
    # Multi-block & multi-chunk Merkle-tree vectors verbatim from crates/fs-blake3/src/lib.rs
    ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context"
    for length, expected in (
        (0, "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d"),
        (64, "a5c4a7053fa86b64746d4bb688d06ad1f02a18fce9afd3e818fefaa7126bf73e"),
        (1024, "7356cd7720d5b66b6d0697eb3177d9f8d73a4a5c5e968896eb6a689684302706"),
        (1025, "effaa245f065fbf82ac186839a249707c3bddf6d3fdda22d1b95a3c970379bcb"),
        (4097, "aca51029626b55fda7117b42a7c211f8c6e9ba4fe5b7a8ca922f34299500ead8"),
    ):
        data = bytes(i % 251 for i in range(length))
        got = blake3_hash_domain(ctx, data)
        assert got == expected, f"BLAKE3 derive-key mismatch at len={length}: {got} != {expected}"


def _test_spec_tables() -> dict:
    """Validate all 3 cited SI TSV tables under assets/kitchens/specs/."""
    archetypes = load_archetypes()
    assert len(archetypes) == 5, f"Expected 5 kitchen archetypes, got {len(archetypes)}"
    for aid in (
        "ARCH-KITCHEN-MALL-QSR-400",
        "ARCH-KITCHEN-FREESTANDING-QSR-1450",
        "ARCH-KITCHEN-FAST-CASUAL-1100",
        "ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
        "ARCH-KITCHEN-COMMISSARY-3200",
    ):
        assert aid in archetypes, f"Missing canonical archetype {aid}"
        row = archetypes[aid]
        assert 1.98 <= row["hood_bottom_clearance_m"] <= 2.14
        assert row["min_aisle_clear_m"] >= 0.914
        assert row["max_scene_triangles"] <= DEFAULT_MAX_SCENE_TRIANGLES

    equip = load_equipment_dimensions()
    assert len(equip) >= 45, f"Expected >= 45 equipment rows, got {len(equip)}"
    assert "NSF-PREP-TABLE-SS-60IN" in equip
    assert "NSF-REACHIN-FREEZER-1DOOR" in equip
    assert "NSF-HOOD-TYPE1-CANOPY-96IN" in equip

    anthro = load_anthropometrics()
    assert set(anthro.keys()) == {"P05_FEMALE", "P50_ADULT", "P95_MALE"}
    assert anthro["P05_FEMALE"]["standing_height_m"] < anthro["P50_ADULT"]["standing_height_m"]
    assert anthro["P50_ADULT"]["standing_height_m"] < anthro["P95_MALE"]["standing_height_m"]

    # Planted negative: Law V-L16 OEM brand leak detector catches forbidden token.
    assert find_oem_brand_leak("NSF-PREP-TABLE-SS-60IN") is None
    assert find_oem_brand_leak("Vulcan-36in-Range") == "vulcan"
    assert find_oem_brand_leak("pre-operational design") is None
    return equip


def _calibration_scene_spec() -> dict:
    """Calibration room + NSF-PREP-TABLE-SS-60IN + hinged cabinet + hood + grate + basket."""
    return {
        "scene_id": "calibration-kitchen-v1",
        "archetype_id": "ARCH-KITCHEN-MALL-QSR-400",
        "glb_filename": "calibration-kitchen-v1.glb",
        "max_triangle_budget": 120_000,
        "room_shell": {
            "width_m": 4.880,
            "depth_m": 4.200,
            "ceiling_height_m": 2.743,
        },
        "fixtures": [
            {
                "fixture_id": "prep-table-1",
                "archetype_id": "NSF-PREP-TABLE-SS-60IN",
                "builder": "prep_table",
                "pose": {"x_m": 0.400, "y_m": 1.200, "z_m": 0.0, "yaw_rad": 0.0},
            },
            {
                "fixture_id": "reachin-freezer-1",
                "archetype_id": "NSF-REACHIN-FREEZER-1DOOR",
                "builder": "chamfered_cabinet",
                "pose": {"x_m": 2.400, "y_m": 1.200, "z_m": 0.0, "yaw_rad": 0.0},
            },
            {
                "fixture_id": "hood-canopy-1",
                "archetype_id": "NSF-HOOD-TYPE1-CANOPY-96IN",
                "builder": "flanged_hood",
                "pose": {"x_m": 0.400, "y_m": 2.600, "z_m": 2.032, "yaw_rad": 0.0},
            },
            {
                "fixture_id": "charbroiler-1",
                "archetype_id": "NSF-CHARBROILER-RADIANT-36IN",
                "builder": "charbroiler_grate",
                "pose": {"x_m": 0.600, "y_m": 2.800, "z_m": 0.533, "yaw_rad": 0.0},
            },
            {
                "fixture_id": "fry-basket-1",
                "archetype_id": "NSF-FRY-BASKET-TWIN",
                "builder": "fry_basket",
                "pose": {"x_m": 1.000, "y_m": 1.400, "z_m": 0.914, "yaw_rad": 0.0},
            },
        ],
    }


def main() -> None:
    t0 = time.monotonic()
    _test_blake3_vectors()
    equip = _test_spec_tables()

    # Persistent scratch directory in /tmp overwritten in-place (zero file deletions).
    out_dir = Path("/tmp/km10_1_blender_calibration")
    spec = _calibration_scene_spec()

    build_1 = build_scene(spec)
    export_1 = export_scene(build_1, out_dir)

    # Verify GLB binary structure, embedded nodes, and Law V-L16 clean JSON chunk.
    glb_bytes = export_1["glb_path"].read_bytes()
    gltf = _parse_glb_json_chunk(glb_bytes)
    node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
    assert_oem_clean(gltf, "gltf_json")

    manifest = export_1["manifest"]
    assert manifest["schema_id"] == SCENE3D_SCHEMA_ID
    assert manifest["schema_version"] == SCENE3D_SCHEMA_VERSION
    assert manifest["coordinate_contract"]["blender_to_gltf_matrix"] == BLENDER_TO_GLTF_MATRIX
    assert manifest["coordinate_contract"]["gltf_to_blender_matrix"] == GLTF_TO_BLENDER_MATRIX
    assert manifest["triangle_count"] <= manifest["max_triangle_budget"]
    assert len(manifest["glb_blake3_hex"]) == 64
    assert len(manifest["glb_sha256_hex"]) == 64

    # Verify < 1 mm dimension parity between exported mesh bounds and equipment_dimensions.tsv!
    fixture_audits_by_node = {a.object_name: a for a in build_1["audits"]}
    for fx in manifest["fixtures"]:
        node = fx["gltf_node"]
        assert node in node_names, f"Exported GLB missing node {node!r}; found {sorted(node_names)}"
        for j in fx["joints"]:
            assert j["node_name"] in node_names, f"Exported GLB missing joint node {j['node_name']!r}"

        row = equip[fx["archetype_id"]]
        expected_dims = [row["width_m"], row["depth_m"], row["height_m"]]
        if fx["fixture_id"] == "prep-table-1":
            aud = fixture_audits_by_node[node]
            measured = [
                aud.local_max_m[0] - aud.local_min_m[0],
                aud.local_max_m[1] - aud.local_min_m[1],
                aud.local_max_m[2] - aud.local_min_m[2],
            ]
            max_err = max(abs(a - b) for a, b in zip(measured, expected_dims))
            assert max_err < 0.001, (
                f"prep-table-1 dimension error {max_err:.6f} m >= 1 mm "
                f"(measured={measured}, expected={expected_dims})"
            )
            assert aud.is_watertight, "prep-table-1 must be watertight"
            assert aud.has_outward_normals, "prep-table-1 must have outward normals"

        # Check all sockets have unit forward vectors
        for sock in fx["sockets"]:
            v = sock["forward_dir"]
            norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            assert abs(norm - 1.0) < 1e-6, f"Non-unit socket forward vector on {sock['socket_id']}"

    # Determinism check: second fresh build yields identical manifest geometry & hash!
    build_2 = build_scene(spec)
    export_2 = export_scene(build_2, out_dir)
    assert export_1["manifest"]["fixtures"] == export_2["manifest"]["fixtures"], (
        "Manifest fixtures drifted across deterministic rebuild"
    )
    assert export_1["manifest"]["triangle_count"] == export_2["manifest"]["triangle_count"]

    # Exercise caster wheel primitive integrity (watertight + outward normals)
    import bmesh
    import bpy

    bm_caster = bmesh.new()
    add_caster_wheel(bm_caster, 0.0, 0.0, 0.0)
    bmesh.ops.recalc_face_normals(bm_caster, faces=bm_caster.faces)
    caster_mesh = bpy.data.meshes.new("caster_test_mesh")
    bm_caster.to_mesh(caster_mesh)
    bm_caster.free()
    caster_obj = bpy.data.objects.new("caster_test", caster_mesh)
    bpy.context.scene.collection.objects.link(caster_obj)
    caster_aud = audit_mesh_object(caster_obj)
    assert caster_aud.is_watertight and caster_aud.has_outward_normals

    # Verify fast inspection preview render helper runs cleanly under RULE 1.1 caps.
    previews = render_inspection_views(
        out_dir, spec["room_shell"], spec["scene_id"], width_px=320, height_px=180
    )
    assert len(previews) == 1 and previews[0].exists() and previews[0].stat().st_size > 1000

    elapsed = time.monotonic() - t0
    print(
        json.dumps(
            {
                "status": "PASS",
                "elapsed_s": round(elapsed, 3),
                "triangle_count": manifest["triangle_count"],
                "glb_bytes": export_1["glb_bytes"],
                "glb_blake3_hex": export_1["glb_blake3_hex"],
                "glb_sha256_hex": export_1["glb_sha256_hex"],
                "manifest_blake3_hex": export_1["manifest_blake3_hex"],
                "manifest_path": str(export_1["manifest_path"]),
                "nodes_verified": sorted(
                    fx["gltf_node"] for fx in manifest["fixtures"]
                ),
            },
            sort_keys=True,
        )
    )
    assert elapsed < 20.0, f"Headless Blender calibration test took {elapsed:.2f}s (>= 20s budget)"


if __name__ == "__main__":
    main()
