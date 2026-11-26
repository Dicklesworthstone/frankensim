"""Parametric anthropometric 3D articulated commercial kitchen staff rig builder (KM10.6).

Generates three dimension-exact glTF 2.0 SkinnedMesh rigs strictly from
`assets/kitchens/specs/anthropometrics.tsv` (ISO 7250 / NASA-STD-3000):
  - `assets/kitchens/staff/chef_rig_p05.glb` (5th percentile adult female chef)
  - `assets/kitchens/staff/chef_rig_p50.glb` (50th percentile combined adult chef)
  - `assets/kitchens/staff/chef_rig_p95.glb` (95th percentile adult male chef)
  - `assets/kitchens/staff/staff_rig_manifest.json` (canonical manifest with bone
    hierarchy, bind poses, tool/gaze sockets, swept collision capsules, ROM limits,
    and BLAKE3/SHA-256 content digests)

Design & Compliance Guarantees:
  - Pure Blender 5.3.0 Alpha `bpy`/`bmesh` API (zero removed 3.x APIs).
  - 29 articulated named bones (zero degenerate zero-length bones; >= 28 required),
    clean glTF 2.0 `SkinnedMesh` compatible with Three.js `Skeleton`/`SkinnedMesh`.
  - Normalized vertex skin weights (`sum(w) == 1.0 ± 1e-4`, <= 4 influences/vertex).
  - Closed watertight manifold geometry with outward normals, <= 4,500 triangles/rig,
    and exact anthropometric standing height (`<= 2 mm` error vs `anthropometrics.tsv`).
  - Strictly synthetic stylized-commercial attire & generic smooth oval mannequin head:
    ZERO real faces, ZERO biometric PII, ZERO Law V-L16 OEM brand tokens.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.framework import (
    BLENDER_TO_GLTF_MATRIX,
    EXPORT_FRAME_GLTF_Y_UP,
    GLTF_TO_BLENDER_MATRIX,
    SOURCE_FRAME_BLENDER_Z_UP,
    _make_pbr_material,
    assert_oem_clean,
    audit_mesh_object,
    blake3_hex,
    canonical_json_dumps,
    clear_scene,
    load_anthropometrics,
    sha256_hex,
)

try:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # pragma: no cover - outside Blender runtime
    bmesh = None
    bpy = None
    Matrix = None
    Vector = None

STAFF_RIG_SCHEMA_ID = "fs.kitchen.staff_rig.v1"
STAFF_RIG_SCHEMA_VERSION = 1
MAX_STAFF_RIG_TRIANGLES = 4_500
MIN_BONE_LENGTH_M = 0.025
ARM_APOSE_ANGLE_DEG = 24.0

PRESET_KEY_TO_TSV_ID: dict[str, str] = {
    "p05": "P05_FEMALE",
    "p50": "P50_ADULT",
    "p95": "P95_MALE",
}

REQUIRED_BONE_NAMES: tuple[str, ...] = (
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "neck",
    "head",
    "gaze_target",
    "carry_chest",
    "clavicle_L",
    "clavicle_R",
    "upper_arm_L",
    "upper_arm_R",
    "forearm_L",
    "forearm_R",
    "hand_L",
    "hand_R",
    "grip_L",
    "grip_R",
    "claw_grip_L",
    "pinch_grip_R",
    "thigh_L",
    "thigh_R",
    "shin_L",
    "shin_R",
    "foot_L",
    "foot_R",
    "toe_L",
    "toe_R",
)

FORBIDDEN_PII_TOKENS: tuple[str, ...] = (
    "employee_name",
    "employee_id",
    "face_mesh",
    "facial_landmarks",
    "biometric",
    "ssn",
    "badge_number",
    "video_bytes",
    "raw_frame",
    "jpeg_base64",
    "png_base64",
    "mp4",
)


def _require_bpy() -> None:
    if bpy is None or bmesh is None or Matrix is None or Vector is None:
        raise RuntimeError(
            "staff_rig.py geometry builders require Blender's embedded Python (`bpy`, `bmesh`)."
        )


def assert_zero_pii_clean(obj: Any, context: str = "staff_rig") -> None:
    """Recursively ensure no biometric, facial, or employee-PII identifiers appear."""
    if isinstance(obj, str):
        low = obj.lower()
        for tok in FORBIDDEN_PII_TOKENS:
            if tok in low:
                raise ValueError(f"Zero-PII refusal in {context}: forbidden token {tok!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_zero_pii_clean(str(k), f"{context}.{k}")
            assert_zero_pii_clean(v, f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_zero_pii_clean(item, f"{context}[{i}]")


def _r(val: float) -> float:
    """Round floating coordinates cleanly for deterministic manifests."""
    return round(float(val), 6)


def _create_chef_materials() -> dict[str, Any]:
    """Build stylized commercial PBR chef attire materials (strictly generic, zero PII)."""
    _require_bpy()
    return {
        "chef_jacket_white": _make_pbr_material(
            "chef_jacket_white",
            base_color=(0.91, 0.90, 0.87, 1.0),
            metallic=0.0,
            roughness=0.78,
        ),
        "chef_apron_charcoal": _make_pbr_material(
            "chef_apron_charcoal",
            base_color=(0.13, 0.14, 0.16, 1.0),
            metallic=0.0,
            roughness=0.84,
        ),
        "chef_pants_slate": _make_pbr_material(
            "chef_pants_slate",
            base_color=(0.19, 0.21, 0.24, 1.0),
            metallic=0.0,
            roughness=0.86,
        ),
        "chef_clog_nonslip": _make_pbr_material(
            "chef_clog_nonslip",
            base_color=(0.06, 0.06, 0.07, 1.0),
            metallic=0.0,
            roughness=0.60,
        ),
        "chef_brigade_piping": _make_pbr_material(
            "chef_brigade_piping",
            base_color=(0.11, 0.37, 0.56, 1.0),
            metallic=0.05,
            roughness=0.48,
        ),
        "synthetic_mannequin_neutral": _make_pbr_material(
            "synthetic_mannequin_neutral",
            base_color=(0.76, 0.71, 0.66, 1.0),
            metallic=0.0,
            roughness=0.65,
        ),
    }


def compute_skeleton_layout(row: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 29-bone joint coordinates (Blender Z-up, +Y forward, +X right)
    strictly from an `anthropometrics.tsv` row.
    """
    h = float(row["standing_height_m"])
    eye_z = float(row["eye_height_m"])
    shoulder_z = float(row["shoulder_height_m"])
    hip_z = float(row["hip_height_m"])
    knee_z = float(row["knee_height_m"])
    ankle_z = float(row["ankle_height_m"])
    shoulder_breadth = float(row["shoulder_breadth_m"])
    chest_depth = float(row["chest_depth_m"])
    upper_arm_len = float(row["upper_arm_m"])
    forearm_len = float(row["forearm_m"])
    hand_len = float(row["hand_length_m"])
    shoe_len = float(row["shoe_length_m"])
    shoe_width = float(row["shoe_width_m"])
    shoe_sole = float(row["shoe_sole_m"])
    torso_r = float(row["torso_capsule_radius_m"])

    # Axial spine landmarks
    pelvis_top_z = hip_z + 0.19 * (shoulder_z - hip_z)
    spine1_top_z = hip_z + 0.45 * (shoulder_z - hip_z)
    spine2_top_z = hip_z + 0.74 * (shoulder_z - hip_z)
    neck_base_z = shoulder_z + 0.030
    head_base_z = eye_z - 0.088
    if head_base_z <= neck_base_z + 0.045:
        head_base_z = neck_base_z + 0.048
    head_top_z = h  # exact standing height crown!

    # Lateral joint coordinates
    hip_x = 0.215 * shoulder_breadth
    shoulder_x = 0.415 * shoulder_breadth
    clavicle_in_x = 0.032
    clavicle_in_z = shoulder_z - 0.015

    # Clean A-pose arm vectors so arms separate cleanly from torso with exact bone lengths
    apose_rad = math.radians(ARM_APOSE_ANGLE_DEG)
    sin_a = math.sin(apose_rad)
    cos_a = math.cos(apose_rad)

    def _arm_chain(side_sign: float) -> dict[str, tuple[float, float, float]]:
        sh = (side_sign * shoulder_x, 0.0, shoulder_z)
        el = (
            sh[0] + side_sign * upper_arm_len * sin_a,
            0.0,
            sh[2] - upper_arm_len * cos_a,
        )
        wr = (
            el[0] + side_sign * forearm_len * (sin_a * 0.88),
            0.018,
            el[2] - forearm_len * math.sqrt(max(0.0, 1.0 - (sin_a * 0.88) ** 2)),
        )
        # Re-normalize forearm exact length
        fv = (wr[0] - el[0], wr[1] - el[1], wr[2] - el[2])
        fl = math.sqrt(fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2])
        wr = (
            el[0] + fv[0] * (forearm_len / fl),
            el[1] + fv[1] * (forearm_len / fl),
            el[2] + fv[2] * (forearm_len / fl),
        )
        # Hand continues downward along forearm direction
        hd = (
            wr[0] + (fv[0] / fl) * hand_len,
            wr[1] + (fv[1] / fl) * hand_len,
            wr[2] + (fv[2] / fl) * hand_len,
        )
        palm = (
            wr[0] + (fv[0] / fl) * (0.48 * hand_len),
            wr[1] + (fv[1] / fl) * (0.48 * hand_len),
            wr[2] + (fv[2] / fl) * (0.48 * hand_len),
        )
        return {"shoulder": sh, "elbow": el, "wrist": wr, "hand_tip": hd, "palm": palm}

    arm_l = _arm_chain(-1.0)
    arm_r = _arm_chain(+1.0)

    # Foot landmarks (heel at -0.26 * shoe_len, toe tip at +0.74 * shoe_len, sole at z = 0)
    ball_y = 0.44 * shoe_len
    toe_y = 0.72 * shoe_len
    foot_mid_z = max(shoe_sole + 0.012, 0.42 * ankle_z)

    # 29 named bones: (name, parent, head_xyz, tail_xyz, use_deform)
    bones: list[dict[str, Any]] = [
        {
            "name": "root",
            "parent": None,
            "head": (0.0, 0.0, 0.0),
            "tail": (0.0, 0.0, 0.14),
            "use_deform": False,
        },
        {
            "name": "pelvis",
            "parent": "root",
            "head": (0.0, 0.0, hip_z),
            "tail": (0.0, 0.0, pelvis_top_z),
            "use_deform": True,
        },
        {
            "name": "spine_01",
            "parent": "pelvis",
            "head": (0.0, 0.0, pelvis_top_z),
            "tail": (0.0, 0.0, spine1_top_z),
            "use_deform": True,
        },
        {
            "name": "spine_02",
            "parent": "spine_01",
            "head": (0.0, 0.0, spine1_top_z),
            "tail": (0.0, 0.0, spine2_top_z),
            "use_deform": True,
        },
        {
            "name": "spine_03",
            "parent": "spine_02",
            "head": (0.0, 0.0, spine2_top_z),
            "tail": (0.0, 0.0, neck_base_z),
            "use_deform": True,
        },
        {
            "name": "neck",
            "parent": "spine_03",
            "head": (0.0, 0.0, neck_base_z),
            "tail": (0.0, 0.0, head_base_z),
            "use_deform": True,
        },
        {
            "name": "head",
            "parent": "neck",
            "head": (0.0, 0.0, head_base_z),
            "tail": (0.0, 0.0, head_top_z),
            "use_deform": True,
        },
        {
            "name": "gaze_target",
            "parent": "head",
            "head": (0.0, 0.095, eye_z),
            "tail": (0.0, 0.175, eye_z),
            "use_deform": False,
        },
        {
            "name": "carry_chest",
            "parent": "spine_02",
            "head": (0.0, 0.52 * chest_depth + 0.04, 0.5 * (spine1_top_z + spine2_top_z)),
            "tail": (0.0, 0.52 * chest_depth + 0.10, 0.5 * (spine1_top_z + spine2_top_z)),
            "use_deform": False,
        },
        {
            "name": "clavicle_L",
            "parent": "spine_03",
            "head": (-clavicle_in_x, 0.0, clavicle_in_z),
            "tail": arm_l["shoulder"],
            "use_deform": True,
        },
        {
            "name": "clavicle_R",
            "parent": "spine_03",
            "head": (+clavicle_in_x, 0.0, clavicle_in_z),
            "tail": arm_r["shoulder"],
            "use_deform": True,
        },
        {
            "name": "upper_arm_L",
            "parent": "clavicle_L",
            "head": arm_l["shoulder"],
            "tail": arm_l["elbow"],
            "use_deform": True,
        },
        {
            "name": "upper_arm_R",
            "parent": "clavicle_R",
            "head": arm_r["shoulder"],
            "tail": arm_r["elbow"],
            "use_deform": True,
        },
        {
            "name": "forearm_L",
            "parent": "upper_arm_L",
            "head": arm_l["elbow"],
            "tail": arm_l["wrist"],
            "use_deform": True,
        },
        {
            "name": "forearm_R",
            "parent": "upper_arm_R",
            "head": arm_r["elbow"],
            "tail": arm_r["wrist"],
            "use_deform": True,
        },
        {
            "name": "hand_L",
            "parent": "forearm_L",
            "head": arm_l["wrist"],
            "tail": arm_l["hand_tip"],
            "use_deform": True,
        },
        {
            "name": "hand_R",
            "parent": "forearm_R",
            "head": arm_r["wrist"],
            "tail": arm_r["hand_tip"],
            "use_deform": True,
        },
        {
            "name": "grip_L",
            "parent": "hand_L",
            "head": arm_l["palm"],
            "tail": (arm_l["palm"][0], arm_l["palm"][1] + 0.055, arm_l["palm"][2]),
            "use_deform": False,
        },
        {
            "name": "grip_R",
            "parent": "hand_R",
            "head": arm_r["palm"],
            "tail": (arm_r["palm"][0], arm_r["palm"][1] + 0.055, arm_r["palm"][2]),
            "use_deform": False,
        },
        {
            "name": "claw_grip_L",
            "parent": "hand_L",
            "head": (
                arm_l["palm"][0] + 0.015,
                arm_l["palm"][1] + 0.030,
                arm_l["palm"][2] - 0.025,
            ),
            "tail": (
                arm_l["palm"][0] + 0.015,
                arm_l["palm"][1] + 0.075,
                arm_l["palm"][2] - 0.025,
            ),
            "use_deform": False,
        },
        {
            "name": "pinch_grip_R",
            "parent": "hand_R",
            "head": (
                arm_r["palm"][0] - 0.015,
                arm_r["palm"][1] + 0.032,
                arm_r["palm"][2] - 0.022,
            ),
            "tail": (
                arm_r["palm"][0] - 0.015,
                arm_r["palm"][1] + 0.082,
                arm_r["palm"][2] - 0.022,
            ),
            "use_deform": False,
        },
        {
            "name": "thigh_L",
            "parent": "pelvis",
            "head": (-hip_x, 0.0, hip_z),
            "tail": (-hip_x, 0.0, knee_z),
            "use_deform": True,
        },
        {
            "name": "thigh_R",
            "parent": "pelvis",
            "head": (+hip_x, 0.0, hip_z),
            "tail": (+hip_x, 0.0, knee_z),
            "use_deform": True,
        },
        {
            "name": "shin_L",
            "parent": "thigh_L",
            "head": (-hip_x, 0.0, knee_z),
            "tail": (-hip_x, 0.0, ankle_z),
            "use_deform": True,
        },
        {
            "name": "shin_R",
            "parent": "thigh_R",
            "head": (+hip_x, 0.0, knee_z),
            "tail": (+hip_x, 0.0, ankle_z),
            "use_deform": True,
        },
        {
            "name": "foot_L",
            "parent": "shin_L",
            "head": (-hip_x, 0.0, ankle_z),
            "tail": (-hip_x, ball_y, foot_mid_z),
            "use_deform": True,
        },
        {
            "name": "foot_R",
            "parent": "shin_R",
            "head": (+hip_x, 0.0, ankle_z),
            "tail": (+hip_x, ball_y, foot_mid_z),
            "use_deform": True,
        },
        {
            "name": "toe_L",
            "parent": "foot_L",
            "head": (-hip_x, ball_y, foot_mid_z),
            "tail": (-hip_x, toe_y, shoe_sole),
            "use_deform": True,
        },
        {
            "name": "toe_R",
            "parent": "foot_R",
            "head": (+hip_x, ball_y, foot_mid_z),
            "tail": (+hip_x, toe_y, shoe_sole),
            "use_deform": True,
        },
    ]

    for b in bones:
        hx, hy, hz = b["head"]
        tx, ty, tz = b["tail"]
        length = math.sqrt((tx - hx) ** 2 + (ty - hy) ** 2 + (tz - hz) ** 2)
        if length < MIN_BONE_LENGTH_M:
            raise ValueError(
                f"Degenerate bone {b['name']!r} length {length:.5f} m < {MIN_BONE_LENGTH_M} m"
            )
        b["length_m"] = length

    # Exact swept collision capsule hierarchy aligned to skeletal bones
    scale = h / 1.715
    capsules = [
        {
            "capsule_id": "torso_lower",
            "bone_name": "pelvis",
            "p0_m": [_r(0.0), _r(0.0), _r(hip_z)],
            "p1_m": [_r(0.0), _r(0.0), _r(spine1_top_z)],
            "radius_m": _r(torso_r * 0.94),
        },
        {
            "capsule_id": "torso_upper",
            "bone_name": "spine_02",
            "p0_m": [_r(0.0), _r(0.0), _r(spine1_top_z)],
            "p1_m": [_r(0.0), _r(0.0), _r(shoulder_z)],
            "radius_m": _r(torso_r),
        },
        {
            "capsule_id": "head_neck",
            "bone_name": "head",
            "p0_m": [_r(0.0), _r(0.0), _r(neck_base_z)],
            "p1_m": [_r(0.0), _r(0.0), _r(head_top_z - 0.08 * scale)],
            "radius_m": _r(0.098 * scale),
        },
        {
            "capsule_id": "upper_arm_L",
            "bone_name": "upper_arm_L",
            "p0_m": [_r(c) for c in arm_l["shoulder"]],
            "p1_m": [_r(c) for c in arm_l["elbow"]],
            "radius_m": _r(0.052 * scale),
        },
        {
            "capsule_id": "upper_arm_R",
            "bone_name": "upper_arm_R",
            "p0_m": [_r(c) for c in arm_r["shoulder"]],
            "p1_m": [_r(c) for c in arm_r["elbow"]],
            "radius_m": _r(0.052 * scale),
        },
        {
            "capsule_id": "forearm_L",
            "bone_name": "forearm_L",
            "p0_m": [_r(c) for c in arm_l["elbow"]],
            "p1_m": [_r(c) for c in arm_l["wrist"]],
            "radius_m": _r(0.044 * scale),
        },
        {
            "capsule_id": "forearm_R",
            "bone_name": "forearm_R",
            "p0_m": [_r(c) for c in arm_r["elbow"]],
            "p1_m": [_r(c) for c in arm_r["wrist"]],
            "radius_m": _r(0.044 * scale),
        },
        {
            "capsule_id": "hand_L",
            "bone_name": "hand_L",
            "p0_m": [_r(c) for c in arm_l["wrist"]],
            "p1_m": [_r(c) for c in arm_l["hand_tip"]],
            "radius_m": _r(0.040 * scale),
        },
        {
            "capsule_id": "hand_R",
            "bone_name": "hand_R",
            "p0_m": [_r(c) for c in arm_r["wrist"]],
            "p1_m": [_r(c) for c in arm_r["hand_tip"]],
            "radius_m": _r(0.040 * scale),
        },
        {
            "capsule_id": "thigh_L",
            "bone_name": "thigh_L",
            "p0_m": [_r(-hip_x), _r(0.0), _r(hip_z)],
            "p1_m": [_r(-hip_x), _r(0.0), _r(knee_z)],
            "radius_m": _r(0.082 * scale),
        },
        {
            "capsule_id": "thigh_R",
            "bone_name": "thigh_R",
            "p0_m": [_r(+hip_x), _r(0.0), _r(hip_z)],
            "p1_m": [_r(+hip_x), _r(0.0), _r(knee_z)],
            "radius_m": _r(0.082 * scale),
        },
        {
            "capsule_id": "shin_L",
            "bone_name": "shin_L",
            "p0_m": [_r(-hip_x), _r(0.0), _r(knee_z)],
            "p1_m": [_r(-hip_x), _r(0.0), _r(ankle_z)],
            "radius_m": _r(0.056 * scale),
        },
        {
            "capsule_id": "shin_R",
            "bone_name": "shin_R",
            "p0_m": [_r(+hip_x), _r(0.0), _r(knee_z)],
            "p1_m": [_r(+hip_x), _r(0.0), _r(ankle_z)],
            "radius_m": _r(0.056 * scale),
        },
        {
            "capsule_id": "foot_L",
            "bone_name": "foot_L",
            "p0_m": [_r(-hip_x), _r(-0.22 * shoe_len), _r(0.5 * ankle_z)],
            "p1_m": [_r(-hip_x), _r(0.70 * shoe_len), _r(0.5 * ankle_z)],
            "radius_m": _r(0.5 * shoe_width),
        },
        {
            "capsule_id": "foot_R",
            "bone_name": "foot_R",
            "p0_m": [_r(+hip_x), _r(-0.22 * shoe_len), _r(0.5 * ankle_z)],
            "p1_m": [_r(+hip_x), _r(0.70 * shoe_len), _r(0.5 * ankle_z)],
            "radius_m": _r(0.5 * shoe_width),
        },
    ]

    return {
        "bones": bones,
        "capsules": capsules,
        "landmarks": {
            "standing_height_m": h,
            "eye_z": eye_z,
            "shoulder_z": shoulder_z,
            "hip_z": hip_z,
            "knee_z": knee_z,
            "ankle_z": ankle_z,
            "pelvis_top_z": pelvis_top_z,
            "spine1_top_z": spine1_top_z,
            "spine2_top_z": spine2_top_z,
            "neck_base_z": neck_base_z,
            "head_base_z": head_base_z,
            "head_top_z": head_top_z,
            "hip_x": hip_x,
            "shoulder_x": shoulder_x,
            "shoulder_breadth": shoulder_breadth,
            "chest_depth": chest_depth,
            "shoe_len": shoe_len,
            "shoe_width": shoe_width,
            "shoe_sole": shoe_sole,
            "torso_r": torso_r,
            "arm_L": arm_l,
            "arm_R": arm_r,
            "scale": scale,
        },
    }


def _assign_vert_weights(
    v: Any,
    tag_layer: Any,
    weight_table: list[dict[str, float]],
    weights: dict[str, float],
) -> None:
    """Tag a bmesh vertex with a deterministic normalized weight-table entry index."""
    v[tag_layer] = len(weight_table)
    weight_table.append(_normalize_weights(weights))


def _add_closed_loft(
    bm: Any,
    rings: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float, int, dict[str, float]]],
    segments: int,
    tag_layer: Any,
    weight_table: list[dict[str, float]],
    cap_bottom_mat: int,
    cap_top_mat: int,
) -> None:
    """Append a closed watertight manifold elliptical loft with per-ring bone weights.

    Each ring tuple is `(center, u_axis, v_axis, rx, ry, band_mat_index, weights_dict)`.
    `band_mat_index` sets the material on the quad strip immediately above ring `i`.
    """
    ring_verts: list[list[Any]] = []
    ring_w_list: list[dict[str, float]] = []
    ring_mats: list[int] = []

    for center, u_ax, v_ax, rx, ry, mat_idx, w_dict in rings:
        cx, cy, cz = center
        ux, uy, uz = u_ax
        vx, vy, vz = v_ax
        r_vs = []
        for s in range(segments):
            ang = 2.0 * math.pi * (s / segments)
            ca = math.cos(ang)
            sa = math.sin(ang)
            px = cx + rx * ca * ux + ry * sa * vx
            py = cy + rx * ca * uy + ry * sa * vy
            pz = cz + rx * ca * uz + ry * sa * vz
            v = bm.verts.new((px, py, pz))
            _assign_vert_weights(v, tag_layer, weight_table, w_dict)
            r_vs.append(v)
        ring_verts.append(r_vs)
        ring_w_list.append(w_dict)
        ring_mats.append(mat_idx)

    # Bottom cap (with pole vertex to stay strictly triangulatable and manifold)
    bot_center = rings[0][0]
    v_bot = bm.verts.new(bot_center)
    _assign_vert_weights(v_bot, tag_layer, weight_table, ring_w_list[0])
    for s in range(segments):
        s_next = (s + 1) % segments
        f = bm.faces.new((v_bot, ring_verts[0][s_next], ring_verts[0][s]))
        f.material_index = cap_bottom_mat

    # Side quad strips (smooth shaded for organic sculpted mannequin silhouettes!)
    for i in range(len(ring_verts) - 1):
        r0 = ring_verts[i]
        r1 = ring_verts[i + 1]
        m_idx = ring_mats[i]
        for s in range(segments):
            s_next = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
            f.material_index = m_idx
            f.smooth = True

    # Top cap
    top_center = rings[-1][0]
    v_top = bm.verts.new(top_center)
    _assign_vert_weights(v_top, tag_layer, weight_table, ring_w_list[-1])
    last = ring_verts[-1]
    for s in range(segments):
        s_next = (s + 1) % segments
        f = bm.faces.new((v_top, last[s], last[s_next]))
        f.material_index = cap_top_mat
        f.smooth = True


def _add_weighted_box(
    bm: Any,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    mat_index: int,
    weights: dict[str, float],
    tag_layer: Any,
    weight_table: list[dict[str, float]],
) -> None:
    """Append a closed watertight manifold box with uniform bone weights."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    sx = x1 - x0
    sy = y1 - y0
    sz = z1 - z0
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    vset = set(ret["verts"])
    for v in ret["verts"]:
        _assign_vert_weights(v, tag_layer, weight_table, weights)
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_index


def _orthonormal_frame(axis: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return deterministic right-handed basis `(u, v)` orthogonal to unit vector `axis`."""
    ax, ay, az = axis
    ln = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / ln, ay / ln, az / ln
    # Pick reference vector not parallel to axis
    ref = (0.0, 1.0, 0.0) if abs(ay) < 0.85 else (1.0, 0.0, 0.0)
    # u = normalize(ref x axis)
    ux = ref[1] * az - ref[2] * ay
    uy = ref[2] * ax - ref[0] * az
    uz = ref[0] * ay - ref[1] * ax
    ul = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / ul, uy / ul, uz / ul
    # v = axis x u
    vx = ay * uz - az * uy
    vy = az * ux - ax * uz
    vz = ax * uy - ay * ux
    return (ux, uy, uz), (vx, vy, vz)


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Keep top-4 positive bone weights and normalize strictly to sum == 1.0."""
    pos = [(k, float(v)) for k, v in weights.items() if float(v) > 1.0e-6]
    if not pos:
        raise ValueError("Vertex has zero positive bone weights")
    pos.sort(key=lambda kv: (-kv[1], kv[0]))
    top = pos[:4]
    total = sum(v for _, v in top)
    return {k: v / total for k, v in top}


def _build_skinned_chef_mesh(
    preset_key: str,
    layout: dict[str, Any],
    armature_obj: Any,
    materials: dict[str, Any],
    collection: Any,
) -> tuple[Any, dict[str, Any]]:
    """Build stylized-commercial PBR watertight SkinnedMesh bound to `armature_obj`."""
    _require_bpy()
    lm = layout["landmarks"]
    h = lm["standing_height_m"]
    scale = lm["scale"]
    hip_z = lm["hip_z"]
    knee_z = lm["knee_z"]
    ankle_z = lm["ankle_z"]
    pelvis_top_z = lm["pelvis_top_z"]
    spine1_top_z = lm["spine1_top_z"]
    spine2_top_z = lm["spine2_top_z"]
    shoulder_z = lm["shoulder_z"]
    neck_base_z = lm["neck_base_z"]
    head_base_z = lm["head_base_z"]
    head_top_z = lm["head_top_z"]
    hip_x = lm["hip_x"]
    shoulder_breadth = lm["shoulder_breadth"]
    chest_depth = lm["chest_depth"]
    shoe_len = lm["shoe_len"]
    shoe_width = lm["shoe_width"]
    shoe_sole = lm["shoe_sole"]

    # Material slot indices:
    # 0: chef_jacket_white, 1: chef_apron_charcoal, 2: chef_pants_slate,
    # 3: chef_clog_nonslip, 4: chef_brigade_piping, 5: synthetic_mannequin_neutral
    mat_list = [
        materials["chef_jacket_white"],
        materials["chef_apron_charcoal"],
        materials["chef_pants_slate"],
        materials["chef_clog_nonslip"],
        materials["chef_brigade_piping"],
        materials["synthetic_mannequin_neutral"],
    ]

    bm = bmesh.new()
    tag_layer = bm.verts.layers.int.new("w_tag")
    weight_table: list[dict[str, float]] = []

    u_x = (1.0, 0.0, 0.0)
    v_y = (0.0, 1.0, 0.0)

    # 1. Torso + Tailored Double-Breasted Chef Coat + Standing Mandarin Collar (16-seg smooth loft)
    hip_rx = 0.365 * shoulder_breadth
    hip_ry = 0.45 * chest_depth
    waist_rx = 0.342 * shoulder_breadth
    waist_ry = 0.43 * chest_depth
    chest_rx = 0.450 * shoulder_breadth
    chest_ry = 0.51 * chest_depth
    neck_r = 0.056 * scale

    torso_rings = [
        ((0.0, 0.0, hip_z - 0.050 * scale), u_x, v_y, hip_rx * 0.94, hip_ry * 0.94, 0, {"pelvis": 1.0}),
        ((0.0, 0.0, hip_z + 0.02 * scale), u_x, v_y, hip_rx, hip_ry, 0, {"pelvis": 0.85, "spine_01": 0.15}),
        ((0.0, 0.0, pelvis_top_z), u_x, v_y, waist_rx * 1.02, waist_ry * 1.02, 1, {"pelvis": 0.40, "spine_01": 0.60}),
        ((0.0, 0.0, spine1_top_z), u_x, v_y, waist_rx, waist_ry, 0, {"spine_01": 0.55, "spine_02": 0.45}),
        ((0.0, 0.0, spine2_top_z), u_x, v_y, chest_rx, chest_ry, 0, {"spine_02": 0.55, "spine_03": 0.45}),
        ((0.0, 0.0, shoulder_z - 0.010), u_x, v_y, chest_rx * 1.03, chest_ry * 0.96, 0, {"spine_03": 0.90, "spine_02": 0.10}),
        ((0.0, 0.0, neck_base_z - 0.006), u_x, v_y, neck_r * 1.52, neck_r * 1.42, 4, {"spine_03": 0.75, "neck": 0.25}),
        ((0.0, 0.0, neck_base_z + 0.024 * scale), u_x, v_y, neck_r * 1.18, neck_r * 1.14, 4, {"spine_03": 0.30, "neck": 0.70}),
    ]
    _add_closed_loft(
        bm,
        torso_rings,
        segments=16,
        tag_layer=tag_layer,
        weight_table=weight_table,
        cap_bottom_mat=0,
        cap_top_mat=4,
    )

    # 2. Form-Fitting Curved Commercial Charcoal Bib Apron (elliptical wrap skirt + chest bib + double-row coat buttons)
    apron_y0 = chest_ry * 0.88
    apron_y1 = chest_ry * 1.06 + 0.008
    apron_half_w = waist_rx * 0.86
    # Contoured lower wrap apron hugging hips to upper knees (centered cleanly outside coat hem -> zero poke-through)
    apron_rings = [
        ((0.0, 0.004 * scale, knee_z + 0.05 * scale), u_x, v_y, hip_rx * 1.08, hip_ry * 1.08, 1, {"pelvis": 0.85, "thigh_L": 0.075, "thigh_R": 0.075}),
        ((0.0, 0.002 * scale, hip_z - 0.01 * scale), u_x, v_y, hip_rx * 1.10, hip_ry * 1.12, 1, {"pelvis": 0.90, "spine_01": 0.10}),
        ((0.0, 0.002 * scale, pelvis_top_z + 0.02 * scale), u_x, v_y, waist_rx * 1.11, waist_ry * 1.14, 1, {"pelvis": 0.45, "spine_01": 0.55}),
    ]
    _add_closed_loft(
        bm,
        apron_rings,
        segments=16,
        tag_layer=tag_layer,
        weight_table=weight_table,
        cap_bottom_mat=1,
        cap_top_mat=1,
    )
    # Upper bib panel & front towel pocket
    _add_weighted_box(
        bm,
        -apron_half_w * 0.66,
        apron_y0,
        pelvis_top_z + 0.01 * scale,
        apron_half_w * 0.66,
        apron_y1,
        shoulder_z - 0.065 * scale,
        mat_index=1,
        weights={"spine_02": 0.60, "spine_03": 0.40},
        tag_layer=tag_layer,
        weight_table=weight_table,
    )
    # Double-breasted chef jacket placket trim & 4 knot-button pips on upper chest
    for bx_sign in (-1.0, 1.0):
        for bz_off in (0.012, 0.045):
            bx = bx_sign * 0.048 * scale
            bz = shoulder_z - 0.055 * scale + bz_off * scale
            _add_weighted_box(
                bm,
                bx - 0.007 * scale,
                chest_ry * 0.96,
                bz - 0.007 * scale,
                bx + 0.007 * scale,
                apron_y1 + 0.006,
                bz + 0.007 * scale,
                mat_index=4,
                weights={"spine_03": 1.0},
                tag_layer=tag_layer,
                weight_table=weight_table,
            )

    # 3. Generic Smooth Oval Synthetic Head + Neck + Sculpted Commercial Chef Skullcap
    #    ZERO facial features, ZERO biometric PII; crown sits strictly at z = standing_height_m!
    head_h = head_top_z - head_base_z
    head_rx = 0.076 * scale
    head_ry = 0.094 * scale
    head_mid_z = head_base_z + 0.48 * head_h
    cap_band_z = head_base_z + 0.62 * head_h
    head_rings = [
        ((0.0, 0.0, neck_base_z + 0.010 * scale), u_x, v_y, neck_r, neck_r, 5, {"neck": 0.80, "spine_03": 0.20}),
        ((0.0, 0.0, head_base_z), u_x, v_y, neck_r * 0.98, neck_r * 1.02, 5, {"neck": 0.45, "head": 0.55}),
        ((0.0, 0.004 * scale, head_base_z + 0.20 * head_h), u_x, v_y, head_rx * 0.86, head_ry * 0.88, 5, {"head": 0.92, "neck": 0.08}),
        ((0.0, 0.006 * scale, head_mid_z), u_x, v_y, head_rx, head_ry, 5, {"head": 1.0}),
        ((0.0, 0.003 * scale, cap_band_z), u_x, v_y, head_rx * 1.04, head_ry * 1.04, 4, {"head": 1.0}),
        ((0.0, 0.002 * scale, head_base_z + 0.72 * head_h), u_x, v_y, head_rx * 1.05, head_ry * 1.05, 1, {"head": 1.0}),
        ((0.0, 0.0, head_base_z + 0.89 * head_h), u_x, v_y, head_rx * 0.86, head_ry * 0.88, 1, {"head": 1.0}),
        ((0.0, 0.0, head_top_z), u_x, v_y, head_rx * 0.36, head_ry * 0.38, 1, {"head": 1.0}),
    ]
    _add_closed_loft(
        bm,
        head_rings,
        segments=16,
        tag_layer=tag_layer,
        weight_table=weight_table,
        cap_bottom_mat=5,
        cap_top_mat=1,
    )

    # 4. Left and Right Articulated Arms (Upper Arm Sleeve + Cuff Piping + Forearm + Stylized Hand)
    for side in ("L", "R"):
        arm = lm[f"arm_{side}"]
        sh = arm["shoulder"]
        el = arm["elbow"]
        wr = arm["wrist"]
        hd = arm["hand_tip"]

        u_ax = (el[0] - sh[0], el[1] - sh[1], el[2] - sh[2])
        u_u, u_v = _orthonormal_frame(u_ax)
        f_ax = (wr[0] - el[0], wr[1] - el[1], wr[2] - el[2])
        f_u, f_v = _orthonormal_frame(f_ax)

        def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))

        cl_b = f"clavicle_{side}"
        ua_b = f"upper_arm_{side}"
        fa_b = f"forearm_{side}"
        hd_b = f"hand_{side}"

        arm_rings = [
            (_lerp3(sh, el, -0.04), u_u, u_v, 0.054 * scale, 0.056 * scale, 0, {cl_b: 0.55, ua_b: 0.45}),
            (_lerp3(sh, el, 0.14), u_u, u_v, 0.055 * scale, 0.055 * scale, 0, {cl_b: 0.15, ua_b: 0.85}),
            (_lerp3(sh, el, 0.55), u_u, u_v, 0.049 * scale, 0.049 * scale, 0, {ua_b: 1.0}),
            (_lerp3(sh, el, 0.92), u_u, u_v, 0.046 * scale, 0.046 * scale, 4, {ua_b: 0.65, fa_b: 0.35}),
            (el, f_u, f_v, 0.044 * scale, 0.044 * scale, 0, {ua_b: 0.45, fa_b: 0.55}),
            (_lerp3(el, wr, 0.32), f_u, f_v, 0.043 * scale, 0.042 * scale, 4, {fa_b: 0.92, ua_b: 0.08}),
            (_lerp3(el, wr, 0.40), f_u, f_v, 0.039 * scale, 0.038 * scale, 5, {fa_b: 1.0}),
            (_lerp3(el, wr, 0.88), f_u, f_v, 0.031 * scale, 0.028 * scale, 5, {fa_b: 0.70, hd_b: 0.30}),
            (wr, f_u, f_v, 0.030 * scale, 0.024 * scale, 5, {fa_b: 0.30, hd_b: 0.70}),
            (_lerp3(wr, hd, 0.50), f_u, f_v, 0.038 * scale, 0.020 * scale, 5, {hd_b: 1.0}),
            (_lerp3(wr, hd, 0.92), f_u, f_v, 0.028 * scale, 0.014 * scale, 5, {hd_b: 1.0}),
            (hd, f_u, f_v, 0.012 * scale, 0.008 * scale, 5, {hd_b: 1.0}),
        ]
        _add_closed_loft(
            bm,
            arm_rings,
            segments=12,
            tag_layer=tag_layer,
            weight_table=weight_table,
            cap_bottom_mat=0,
            cap_top_mat=5,
        )

    # 5. Left and Right Legs (Commercial Chef Trousers) + Non-Slip Commercial Clogs (sole flush z = 0.000)
    for side, side_sign in (("L", -1.0), ("R", +1.0)):
        lx = side_sign * hip_x
        th_b = f"thigh_{side}"
        sh_b = f"shin_{side}"
        ft_b = f"foot_{side}"
        to_b = f"toe_{side}"

        leg_rings = [
            ((lx, 0.0, hip_z + 0.015 * scale), u_x, v_y, 0.084 * scale, 0.086 * scale, 2, {"pelvis": 0.40, th_b: 0.60}),
            ((lx, 0.0, hip_z - 0.38 * (hip_z - knee_z)), u_x, v_y, 0.078 * scale, 0.080 * scale, 2, {th_b: 1.0}),
            ((lx, 0.0, knee_z + 0.035 * scale), u_x, v_y, 0.066 * scale, 0.068 * scale, 2, {th_b: 0.72, sh_b: 0.28}),
            ((lx, 0.0, knee_z - 0.020 * scale), u_x, v_y, 0.062 * scale, 0.064 * scale, 2, {th_b: 0.28, sh_b: 0.72}),
            ((lx, 0.0, 0.5 * (knee_z + ankle_z)), u_x, v_y, 0.058 * scale, 0.060 * scale, 2, {sh_b: 1.0}),
            ((lx, 0.0, ankle_z + 0.012 * scale), u_x, v_y, 0.052 * scale, 0.054 * scale, 2, {sh_b: 0.75, ft_b: 0.25}),
            ((lx, 0.0, shoe_sole + 0.008), u_x, v_y, 0.044 * scale, 0.046 * scale, 3, {sh_b: 0.20, ft_b: 0.80}),
        ]
        _add_closed_loft(
            bm,
            leg_rings,
            segments=12,
            tag_layer=tag_layer,
            weight_table=weight_table,
            cap_bottom_mat=2,
            cap_top_mat=3,
        )

        # Non-slip kitchen clog: heel/midfoot + rounded toe box, bottom flush strictly at z = 0.000!
        heel_y = -0.26 * shoe_len
        ball_y = 0.44 * shoe_len
        toe_y = 0.74 * shoe_len
        hw = 0.5 * shoe_width
        clog_h = max(ankle_z * 0.92, shoe_sole + 0.038)
        _add_weighted_box(
            bm,
            lx - hw,
            heel_y,
            0.0,
            lx + hw,
            ball_y,
            clog_h,
            mat_index=3,
            weights={ft_b: 0.90, to_b: 0.10},
            tag_layer=tag_layer,
            weight_table=weight_table,
        )
        _add_weighted_box(
            bm,
            lx - hw * 0.92,
            ball_y - 0.005,
            0.0,
            lx + hw * 0.92,
            toe_y,
            clog_h * 0.72,
            mat_index=3,
            weights={ft_b: 0.20, to_b: 0.80},
            tag_layer=tag_layer,
            weight_table=weight_table,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    ordered_weights = [weight_table[v[tag_layer]] for v in bm.verts]
    bm.verts.layers.int.remove(tag_layer)

    mesh_name = f"chef_rig_{preset_key}_mesh"
    mesh = bpy.data.meshes.new(name=mesh_name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.validate(verbose=False)
    mesh.update()

    for mat in mat_list:
        mesh.materials.append(mat)

    obj_name = f"chef_rig_{preset_key}_body"
    mesh_obj = bpy.data.objects.new(name=obj_name, object_data=mesh)
    collection.objects.link(mesh_obj)

    vgroups: dict[str, Any] = {}
    for b in layout["bones"]:
        vgroups[b["name"]] = mesh_obj.vertex_groups.new(name=b["name"])
    for v_idx, w_dict in enumerate(ordered_weights):
        for bone_name, weight in sorted(w_dict.items()):
            vgroups[bone_name].add([v_idx], weight, "REPLACE")

    # Parent mesh to armature and bind ARMATURE modifier (preserve for SkinnedMesh glTF!)
    mesh_obj.parent = armature_obj
    arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = armature_obj
    arm_mod.use_vertex_groups = True

    # Audit mesh watertightness, outward normals, stature & skin weights
    audit = audit_mesh_object(mesh_obj)
    if not audit.is_watertight:
        raise ValueError(
            f"{obj_name} is not watertight (non_manifold={audit.non_manifold_edges}, wire={audit.wire_edges})"
        )
    if not audit.has_outward_normals:
        raise ValueError(f"{obj_name} has inverted normals (signed_vol={audit.signed_volume_m3})")
    if audit.triangle_count > MAX_STAFF_RIG_TRIANGLES:
        raise ValueError(
            f"{obj_name} has {audit.triangle_count} triangles > budget {MAX_STAFF_RIG_TRIANGLES}"
        )

    realized_min_z = audit.world_min_m[2]
    realized_max_z = audit.world_max_m[2]
    realized_stature = realized_max_z - realized_min_z
    if abs(realized_min_z) > 0.0015:
        raise ValueError(f"{obj_name} sole min_z={realized_min_z:.6f} m != 0.0")
    if abs(realized_stature - h) > 0.002:
        raise ValueError(
            f"{obj_name} realized stature {realized_stature:.6f} m deviates > 2 mm from target {h:.6f} m"
        )

    # Verify per-vertex weight sum == 1.0 ± 1e-4 and max 4 influences on Blender Mesh data
    max_weight_err = 0.0
    max_influences = 0
    for v in mesh.vertices:
        w_sum = sum(g.weight for g in v.groups)
        max_weight_err = max(max_weight_err, abs(w_sum - 1.0))
        max_influences = max(max_influences, len(v.groups))
        if abs(w_sum - 1.0) > 1.0e-4:
            raise ValueError(f"{obj_name} vertex {v.index} weight sum {w_sum:.6f} != 1.0")
        if len(v.groups) > 4:
            raise ValueError(f"{obj_name} vertex {v.index} has {len(v.groups)} > 4 bone influences")

    stats = {
        "object_name": obj_name,
        "vertex_count": audit.vertex_count,
        "triangle_count": audit.triangle_count,
        "is_watertight": audit.is_watertight,
        "has_outward_normals": audit.has_outward_normals,
        "signed_volume_m3": _r(audit.signed_volume_m3),
        "world_min_m": [_r(x) for x in audit.world_min_m],
        "world_max_m": [_r(x) for x in audit.world_max_m],
        "realized_stature_m": _r(realized_stature),
        "target_stature_m": _r(h),
        "stature_error_mm": _r(abs(realized_stature - h) * 1000.0),
        "max_weight_sum_error": _r(max_weight_err),
        "max_influences_per_vertex": max_influences,
    }
    return mesh_obj, stats


def _build_armature(
    preset_key: str,
    layout: dict[str, Any],
    collection: Any,
) -> Any:
    """Create the 29-bone articulated Blender Armature with deterministic edit-bone roll."""
    _require_bpy()
    arm_data = bpy.data.armatures.new(name=f"chef_rig_{preset_key}_armature")
    arm_obj = bpy.data.objects.new(name=f"chef_rig_{preset_key}_rig", object_data=arm_data)
    collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: dict[str, Any] = {}
    for b in layout["bones"]:
        eb = arm_data.edit_bones.new(b["name"])
        eb.head = Vector(b["head"])
        eb.tail = Vector(b["tail"])
        eb.roll = 0.0
        eb.use_deform = bool(b["use_deform"])
        eb.use_connect = False
        if b["parent"] is not None:
            eb.parent = edit_bones[b["parent"]]
        edit_bones[b["name"]] = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _skinned_gltf_export_kwargs(filepath: Path) -> dict[str, Any]:
    """Build Blender-version-verified glTF 2.0 SkinnedMesh .glb export kwargs."""
    _require_bpy()
    rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    desired: dict[str, Any] = {
        "filepath": str(filepath),
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": False,  # CRITICAL: keep Armature modifier & glTF skins intact!
        "export_skins": True,
        "export_all_influences": False,
        "export_def_bones": False,  # Export socket bones alongside deform bones!
        "export_extras": True,
        "export_materials": "EXPORT",
        "export_normals": True,
        "export_texcoords": True,
        "export_animations": False,
        "export_cameras": False,
        "export_lights": False,
    }
    return {k: v for k, v in desired.items() if k in rna_props}


def parse_glb_chunks(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    """Parse glTF 2.0 binary header, embedded JSON chunk, and BIN buffer chunk."""
    if len(glb_bytes) < 20:
        raise ValueError(f"GLB truncated ({len(glb_bytes)} bytes)")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67 or version != 2 or total_len != len(glb_bytes):
        raise ValueError(
            f"Invalid GLB header (magic=0x{magic:08x}, version={version}, len={total_len}/{len(glb_bytes)})"
        )
    json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
    if json_type != 0x4E4F534A:
        raise ValueError(f"Expected JSON chunk first, got 0x{json_type:08x}")
    gltf = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_blob = b""
    if bin_off + 8 <= len(glb_bytes):
        bin_len, bin_type = struct.unpack_from("<II", glb_bytes, bin_off)
        if bin_type == 0x004E4942:
            bin_blob = glb_bytes[bin_off + 8 : bin_off + 8 + bin_len]
    return gltf, bin_blob


def audit_exported_skinned_glb(
    glb_bytes: bytes,
    expected_stature_m: float,
    expected_bones: tuple[str, ...] = REQUIRED_BONE_NAMES,
) -> dict[str, Any]:
    """Inspect an exported `.glb` binary directly to certify glTF 2.0 SkinnedMesh integrity."""
    gltf, bin_blob = parse_glb_chunks(glb_bytes)
    nodes = gltf.get("nodes", [])
    node_names = {n.get("name", "") for n in nodes}

    missing_bones = [b for b in expected_bones if b not in node_names]
    if missing_bones:
        raise ValueError(f"Exported GLB missing bone nodes: {missing_bones}")

    skins = gltf.get("skins", [])
    if not skins:
        raise ValueError("Exported GLB has zero `skins` — SkinnedMesh binding lost!")
    skin_joint_names = [nodes[idx].get("name", "") for idx in skins[0].get("joints", [])]

    meshes = gltf.get("meshes", [])
    if not meshes:
        raise ValueError("Exported GLB has zero `meshes`")

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])

    def _read_accessor(acc_idx: int) -> list[tuple[float, ...]]:
        acc = accessors[acc_idx]
        bv = buffer_views[acc["bufferView"]]
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp_type = acc["componentType"]
        acc_type = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc_type]
        fmt_char, comp_size = {
            5120: ("b", 1),
            5121: ("B", 1),
            5122: ("h", 2),
            5123: ("H", 2),
            5125: ("I", 4),
            5126: ("f", 4),
        }[comp_type]
        stride = bv.get("byteStride", ncomp * comp_size)
        norm = bool(acc.get("normalized", False))
        scale_div = {5121: 255.0, 5123: 65535.0}.get(comp_type, 1.0) if norm else 1.0
        out = []
        for i in range(count):
            vals = struct.unpack_from(f"<{ncomp}{fmt_char}", bin_blob, base + i * stride)
            out.append(tuple(v / scale_div for v in vals))
        return out

    total_tris = 0
    min_y = float("inf")
    max_y = float("-inf")
    max_w_err = 0.0
    checked_verts = 0

    for prim in meshes[0].get("primitives", []):
        attrs = prim.get("attributes", {})
        if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs or "POSITION" not in attrs:
            raise ValueError(f"Primitive missing POSITION/JOINTS_0/WEIGHTS_0: {list(attrs.keys())}")
        pos_acc = accessors[attrs["POSITION"]]
        if "min" in pos_acc and "max" in pos_acc:
            min_y = min(min_y, float(pos_acc["min"][1]))
            max_y = max(max_y, float(pos_acc["max"][1]))
        else:
            for _, y, _ in _read_accessor(attrs["POSITION"]):
                min_y = min(min_y, y)
                max_y = max(max_y, y)

        weights = _read_accessor(attrs["WEIGHTS_0"])
        for w4 in weights:
            wsum = sum(w4)
            err = abs(wsum - 1.0)
            max_w_err = max(max_w_err, err)
            if err > 1.0e-4:
                raise ValueError(f"GLB vertex WEIGHTS_0 sum {wsum:.6f} deviates > 1e-4 from 1.0")
            checked_verts += 1

        if "indices" in prim:
            total_tris += accessors[prim["indices"]]["count"] // 3
        else:
            total_tris += pos_acc["count"] // 3

    glb_stature_m = max_y - min_y
    if abs(glb_stature_m - expected_stature_m) > 0.002:
        raise ValueError(
            f"GLB Y-up stature {glb_stature_m:.6f} m deviates > 2 mm from {expected_stature_m:.6f} m"
        )
    if total_tris > MAX_STAFF_RIG_TRIANGLES:
        raise ValueError(f"GLB triangle count {total_tris} > {MAX_STAFF_RIG_TRIANGLES}")

    return {
        "skin_count": len(skins),
        "skin_joint_count": len(skin_joint_names),
        "node_count": len(nodes),
        "glb_triangle_count": total_tris,
        "checked_skinned_vertices": checked_verts,
        "glb_max_weight_error": _r(max_w_err),
        "glb_min_y_m": _r(min_y),
        "glb_max_y_m": _r(max_y),
        "glb_stature_m": _r(glb_stature_m),
    }


def build_staff_rig(
    preset_key: str,
    out_dir: Path,
    specs_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and export one anthropometric chef SkinnedMesh rig (`p05`, `p50`, or `p95`)."""
    _require_bpy()
    if preset_key not in PRESET_KEY_TO_TSV_ID:
        raise KeyError(
            f"Unknown staff preset {preset_key!r}; expected one of {sorted(PRESET_KEY_TO_TSV_ID)}"
        )

    tsv_id = PRESET_KEY_TO_TSV_ID[preset_key]
    anthro_table = load_anthropometrics(specs_dir)
    if tsv_id not in anthro_table:
        raise KeyError(f"Anthropometric row {tsv_id!r} missing from anthropometrics.tsv")
    row = anthro_table[tsv_id]

    clear_scene()
    materials = _create_chef_materials()
    col = bpy.data.collections.new(f"chef_rig_{preset_key}")
    bpy.context.scene.collection.children.link(col)

    layout = compute_skeleton_layout(row)
    arm_obj = _build_armature(preset_key, layout, col)
    _, mesh_stats = _build_skinned_chef_mesh(preset_key, layout, arm_obj, materials, col)

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_name = f"chef_rig_{preset_key}.glb"
    glb_path = out_dir / glb_name

    kwargs = _skinned_gltf_export_kwargs(glb_path)
    result = bpy.ops.export_scene.gltf(**kwargs)
    if "FINISHED" not in result:
        raise RuntimeError(f"glTF SkinnedMesh export failed for {preset_key}: {result!r}")

    glb_bytes = glb_path.read_bytes()
    glb_audit = audit_exported_skinned_glb(glb_bytes, float(row["standing_height_m"]))

    bone_records = [
        {
            "name": b["name"],
            "parent": b["parent"],
            "head_blender_m": [_r(c) for c in b["head"]],
            "tail_blender_m": [_r(c) for c in b["tail"]],
            "length_m": _r(b["length_m"]),
            "use_deform": bool(b["use_deform"]),
        }
        for b in layout["bones"]
    ]
    socket_names = ("grip_L", "grip_R", "claw_grip_L", "pinch_grip_R", "gaze_target", "carry_chest")
    sockets = {
        b["name"]: {
            "parent_bone": b["parent"],
            "head_blender_m": [_r(c) for c in b["head"]],
            "tail_blender_m": [_r(c) for c in b["tail"]],
        }
        for b in layout["bones"]
        if b["name"] in socket_names
    }

    entry = {
        "preset_key": preset_key,
        "anthropometric_id": tsv_id,
        "label": row.get("cohort_label") or row.get("label", tsv_id),
        "glb_filename": glb_name,
        "glb_bytes": len(glb_bytes),
        "glb_blake3_hex": blake3_hex(glb_bytes),
        "glb_sha256_hex": sha256_hex(glb_bytes),
        "bone_count": len(bone_records),
        "bones": bone_records,
        "sockets": sockets,
        "collision_capsules": layout["capsules"],
        "joint_rom_deg": row["joint_rom_deg"],
        "anthropometrics_si": {
            k: _r(v)
            for k, v in row.items()
            if isinstance(v, (int, float))
        },
        "mesh_audit": mesh_stats,
        "glb_audit": glb_audit,
        "privacy_policy": {
            "synthetic_generic_head_only": True,
            "synthetic_mannequin_only": True,
            "zero_pii_verified": True,
            "ca_labor_code_435_compliant": True,
        },
        "ergonomic_disclaimer": "Color::Estimated/PreOperationalDesignScreen/NoClinicalOrOshaCertification",
    }
    assert_oem_clean(entry, f"staff_rig.{preset_key}")
    assert_zero_pii_clean(entry, f"staff_rig.{preset_key}")
    return entry


def build_all_staff_rigs(
    out_dir: Path | None = None,
    specs_dir: Path | None = None,
) -> dict[str, Any]:
    """Build all 3 anthropometric rigs (`p05`, `p50`, `p95`) and write `staff_rig_manifest.json`."""
    _require_bpy()
    target_dir = out_dir or (REPO_ROOT / "assets" / "kitchens" / "staff")
    target_dir.mkdir(parents=True, exist_ok=True)

    rigs: dict[str, Any] = {}
    for preset_key in ("p05", "p50", "p95"):
        rigs[preset_key] = build_staff_rig(preset_key, target_dir, specs_dir=specs_dir)

    manifest = {
        "schema_id": STAFF_RIG_SCHEMA_ID,
        "schema_version": STAFF_RIG_SCHEMA_VERSION,
        "source_table": "assets/kitchens/specs/anthropometrics.tsv",
        "coordinate_contract": {
            "source_frame": SOURCE_FRAME_BLENDER_Z_UP,
            "export_frame": EXPORT_FRAME_GLTF_Y_UP,
            "blender_to_gltf_matrix": BLENDER_TO_GLTF_MATRIX,
            "gltf_to_blender_matrix": GLTF_TO_BLENDER_MATRIX,
        },
        "max_triangle_budget_per_rig": MAX_STAFF_RIG_TRIANGLES,
        "required_bone_names": list(REQUIRED_BONE_NAMES),
        "rigs": rigs,
    }
    assert_oem_clean(manifest, "staff_rig_manifest")
    assert_zero_pii_clean(manifest, "staff_rig_manifest")

    canonical_json = canonical_json_dumps(manifest)
    manifest_bytes = canonical_json.encode("utf-8")
    manifest_path = target_dir / "staff_rig_manifest.json"
    manifest_path.write_bytes(manifest_bytes)

    return {
        "manifest_path": manifest_path,
        "manifest_blake3_hex": blake3_hex(manifest_bytes),
        "manifest_sha256_hex": sha256_hex(manifest_bytes),
        "manifest": manifest,
    }


if __name__ == "__main__":
    summary = build_all_staff_rigs()
    print(
        json.dumps(
            {
                "manifest_path": str(summary["manifest_path"]),
                "manifest_blake3_hex": summary["manifest_blake3_hex"],
                "rigs": {
                    k: {
                        "glb_filename": v["glb_filename"],
                        "glb_bytes": v["glb_bytes"],
                        "glb_blake3_hex": v["glb_blake3_hex"],
                        "bone_count": v["bone_count"],
                        "triangle_count": v["mesh_audit"]["triangle_count"],
                        "stature_m": v["mesh_audit"]["realized_stature_m"],
                    }
                    for k, v in summary["manifest"]["rigs"].items()
                },
            },
            indent=2,
        )
    )
