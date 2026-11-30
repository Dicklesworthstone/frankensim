"""Headless Blender 5.3.0 Alpha E2E test suite for KM10.6 anthropometric staff rigs.

Run under RULE 1.1 resource caps:
    timeout 180 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_staff_rig.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.assets.staff_rig import (
    MAX_STAFF_RIG_TRIANGLES,
    MIN_BONE_LENGTH_M,
    PRESET_KEY_TO_TSV_ID,
    REQUIRED_BONE_NAMES,
    STAFF_RIG_SCHEMA_ID,
    assert_zero_pii_clean,
    audit_exported_skinned_glb,
    build_all_staff_rigs,
    build_staff_rig,
)
from tools.blender_kitchen.framework import (
    assert_oem_clean,
    blake3_hex,
    load_anthropometrics,
)


def main() -> None:
    t0 = time.perf_counter()
    anthro = load_anthropometrics()

    # 1. Build canonical tracked assets under assets/kitchens/staff/
    staff_dir = REPO_ROOT / "assets" / "kitchens" / "staff"
    res1 = build_all_staff_rigs(out_dir=staff_dir)
    elapsed_build = time.perf_counter() - t0
    assert elapsed_build <= 30.0, (
        f"Building all 3 staff rigs took {elapsed_build:.2f} s (> 30 s budget)"
    )

    manifest = res1["manifest"]
    assert manifest["schema_id"] == STAFF_RIG_SCHEMA_ID
    assert set(manifest["rigs"].keys()) == {"p05", "p50", "p95"}

    # 2. Verify every rig's bone hierarchy, skinning, sockets, capsules, stature, and poly budget
    for preset_key, tsv_id in PRESET_KEY_TO_TSV_ID.items():
        rig = manifest["rigs"][preset_key]
        row = anthro[tsv_id]
        glb_path = staff_dir / rig["glb_filename"]
        assert glb_path.is_file(), f"Missing exported GLB {glb_path}"
        glb_bytes = glb_path.read_bytes()
        assert blake3_hex(glb_bytes) == rig["glb_blake3_hex"]

        # Bone count, names, and zero degenerate lengths
        assert rig["bone_count"] >= 28, f"{preset_key} bone_count={rig['bone_count']} < 28"
        bone_names = {b["name"] for b in rig["bones"]}
        for req_bone in REQUIRED_BONE_NAMES:
            assert req_bone in bone_names, f"{preset_key} missing bone {req_bone!r}"
        for b in rig["bones"]:
            assert b["length_m"] >= MIN_BONE_LENGTH_M, (
                f"{preset_key} bone {b['name']} degenerate length {b['length_m']}"
            )

        # Tool & gaze attachment sockets
        for sock in ("grip_L", "grip_R", "claw_grip_L", "pinch_grip_R", "gaze_target", "carry_chest"):
            assert sock in rig["sockets"], f"{preset_key} missing socket {sock!r}"

        # Swept collision capsules
        cap_ids = {c["capsule_id"] for c in rig["collision_capsules"]}
        for req_cap in (
            "torso_lower",
            "torso_upper",
            "head_neck",
            "upper_arm_L",
            "upper_arm_R",
            "forearm_L",
            "forearm_R",
            "hand_L",
            "hand_R",
            "thigh_L",
            "thigh_R",
            "shin_L",
            "shin_R",
            "foot_L",
            "foot_R",
        ):
            assert req_cap in cap_ids, f"{preset_key} missing collision capsule {req_cap!r}"

        # Mesh watertightness, outward normals, stature <= 2 mm, poly budget <= 4,500
        ma = rig["mesh_audit"]
        assert ma["is_watertight"] is True
        assert ma["has_outward_normals"] is True
        assert ma["triangle_count"] <= MAX_STAFF_RIG_TRIANGLES
        assert ma["stature_error_mm"] <= 2.0
        assert ma["max_weight_sum_error"] <= 1.0e-4
        assert ma["max_influences_per_vertex"] <= 4

        # Direct binary GLB SkinnedMesh inspection (Three.js compatibility)
        glb_audit = audit_exported_skinned_glb(glb_bytes, float(row["standing_height_m"]))
        assert glb_audit["skin_count"] == 1
        assert glb_audit["skin_joint_count"] >= 28
        assert glb_audit["glb_triangle_count"] <= MAX_STAFF_RIG_TRIANGLES
        assert glb_audit["glb_max_weight_error"] <= 1.0e-4
        assert abs(glb_audit["glb_stature_m"] - float(row["standing_height_m"])) <= 0.002

        # Law V-L16 & Zero-PII compliance
        assert_oem_clean(rig, f"rig.{preset_key}")
        assert_zero_pii_clean(rig, f"rig.{preset_key}")
        assert rig["privacy_policy"]["synthetic_generic_head_only"] is True
        assert rig["privacy_policy"]["synthetic_mannequin_only"] is True
        assert rig["privacy_policy"]["zero_pii_verified"] is True
        assert "Color::Estimated" in rig["ergonomic_disclaimer"]

    # Strict monotonicity p05 < p50 < p95 stature
    h05 = manifest["rigs"]["p05"]["mesh_audit"]["realized_stature_m"]
    h50 = manifest["rigs"]["p50"]["mesh_audit"]["realized_stature_m"]
    h95 = manifest["rigs"]["p95"]["mesh_audit"]["realized_stature_m"]
    assert h05 < h50 < h95, f"Non-monotonic statures: {h05}, {h50}, {h95}"

    # 3. Deterministic digest check: rebuild p50 in a temp directory and verify bit-identical BLAKE3
    with tempfile.TemporaryDirectory(prefix="km10_6_det_") as td:
        det_entry = build_staff_rig("p50", Path(td))
        assert det_entry["glb_blake3_hex"] == manifest["rigs"]["p50"]["glb_blake3_hex"], (
            "Non-deterministic GLB BLAKE3 across clean rebuilds: "
            f"{det_entry['glb_blake3_hex']} != {manifest['rigs']['p50']['glb_blake3_hex']}"
        )

    # 4. Planted-negative zero-PII & OEM brand leak checks
    caught_pii = False
    try:
        assert_zero_pii_clean({"employee_name": "Jane"}, "negative_test")
    except ValueError:
        caught_pii = True
    assert caught_pii, "Zero-PII gate failed to reject employee_name"

    caught_oem = False
    try:
        assert_oem_clean({"label": "Hobart Kitchen Staff"}, "negative_test")
    except ValueError:
        caught_oem = True
    assert caught_oem, "Law V-L16 gate failed to reject forbidden OEM token"

    total_elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "status": "PASS",
                "build_seconds": round(elapsed_build, 3),
                "total_seconds": round(total_elapsed, 3),
                "manifest_blake3_hex": res1["manifest_blake3_hex"],
                "rigs": {
                    k: {
                        "bones": v["bone_count"],
                        "tris": v["mesh_audit"]["triangle_count"],
                        "stature_m": v["mesh_audit"]["realized_stature_m"],
                        "stature_err_mm": v["mesh_audit"]["stature_error_mm"],
                        "glb_bytes": v["glb_bytes"],
                        "glb_blake3_hex": v["glb_blake3_hex"],
                    }
                    for k, v in manifest["rigs"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
