"""Deterministic Blender MCP + headless bpy parametric commercial kitchen builder (KM10.1).

Design invariants:
- Pure Python standard library + Blender bundled bpy/bmesh/mathutils (zero pip deps).
- Blender 4.x/5.x safe (tested on Blender 5.3.0 Alpha): never calls removed 3.x APIs
  (no calc_normals_split, no mesh.use_auto_smooth, no legacy BSDF socket names).
- Local fixture coordinate frame: front-left-bottom origin [0, width_m] x [0, depth_m]
  x [0, height_m] in Blender right-handed Z-up meters, exported cleanly to glTF 2.0
  right-handed Y-up meters with explicit inverse transform matrix recorded in
  fs.kitchen.scene3d.v1 manifests.
- Law V-L16 zero-OEM-brand enforcement across specs, objects, materials, and manifests.
- Pure-Python bit-exact BLAKE3 + SHA-256 provenance digests matching fs-blake3.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # Allows spec/hash/audit imports outside Blender for inspection.
    bmesh = None  # type: ignore[assignment]
    bpy = None  # type: ignore[assignment]
    Matrix = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]

SCENE3D_SCHEMA_ID = "fs.kitchen.scene3d.v1"
SCENE3D_SCHEMA_VERSION = 1
SOURCE_FRAME_BLENDER_Z_UP = "blender_z_up_meters_rh"
EXPORT_FRAME_GLTF_Y_UP = "gltf2_y_up_meters_rh"
DEFAULT_MAX_SCENE_TRIANGLES = 150_000
DIMENSION_TOLERANCE_M = 0.002

# Exact right-handed basis rotation: Blender (x, y, z) -> glTF (x, z, -y)
BLENDER_TO_GLTF_MATRIX: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# Exact inverse: glTF (x, y, z) -> Blender (x, -z, y)
GLTF_TO_BLENDER_MATRIX: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# Exact mirror of crates/fs-scenario/src/kitchen.rs::KITCHEN_OEM_DENYLIST (Law V-L16).
KITCHEN_OEM_DENYLIST: tuple[str, ...] = (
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
)

_ARCHETYPE_RE = re.compile(r"^(NSF|ARCH)-[A-Z0-9]+(?:-[A-Z0-9]+)*$")


# ===========================================================================
# Pure-Python BLAKE3 (Bit-Exact with crates/fs-blake3) & SHA-256
# ===========================================================================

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
_B3_MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1 << 0
_B3_CHUNK_END = 1 << 1
_B3_PARENT = 1 << 2
_B3_ROOT = 1 << 3
_B3_DERIVE_KEY_CONTEXT = 1 << 5
_B3_DERIVE_KEY_MATERIAL = 1 << 6
_U32_MASK = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _U32_MASK)) & _U32_MASK


def _b3_g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _b3_round(state: list[int], m: list[int]) -> None:
    _b3_g(state, 0, 4, 8, 12, m[0], m[1])
    _b3_g(state, 1, 5, 9, 13, m[2], m[3])
    _b3_g(state, 2, 6, 10, 14, m[4], m[5])
    _b3_g(state, 3, 7, 11, 15, m[6], m[7])
    _b3_g(state, 0, 5, 10, 15, m[8], m[9])
    _b3_g(state, 1, 6, 11, 12, m[10], m[11])
    _b3_g(state, 2, 7, 8, 13, m[12], m[13])
    _b3_g(state, 3, 4, 9, 14, m[14], m[15])


def _b3_compress(
    cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int
) -> list[int]:
    state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _B3_IV[0],
        _B3_IV[1],
        _B3_IV[2],
        _B3_IV[3],
        counter & _U32_MASK,
        (counter >> 32) & _U32_MASK,
        block_len & _U32_MASK,
        flags & _U32_MASK,
    ]
    m = list(block_words)
    for round_idx in range(7):
        _b3_round(state, m)
        if round_idx < 6:
            m = [m[i] for i in _B3_MSG_PERM]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def _b3_words_from_bytes(block: bytes) -> list[int]:
    padded = block.ljust(64, b"\x00")
    return list(struct.unpack("<16I", padded))


def _blake3_raw(data: bytes, key_words: list[int], base_flags: int) -> bytes:
    """Core BLAKE3 Merkle-tree digest matching crates/fs-blake3::Blake3 bit-for-bit."""
    if len(data) == 0:
        out = _b3_compress(
            list(key_words),
            [0] * 16,
            0,
            0,
            base_flags | _B3_CHUNK_START | _B3_CHUNK_END | _B3_ROOT,
        )
        return struct.pack("<8I", *out[:8])

    cv_stack: list[list[int]] = []
    total_chunks = (len(data) + 1023) // 1024

    for chunk_idx in range(total_chunks):
        chunk = data[chunk_idx * 1024 : (chunk_idx + 1) * 1024]
        cv = list(key_words)
        num_blocks = (len(chunk) + 63) // 64
        for blk_idx in range(num_blocks):
            blk = chunk[blk_idx * 64 : (blk_idx + 1) * 64]
            words = _b3_words_from_bytes(blk)
            flags = base_flags
            if blk_idx == 0:
                flags |= _B3_CHUNK_START
            if blk_idx == num_blocks - 1:
                flags |= _B3_CHUNK_END
                if total_chunks == 1:
                    flags |= _B3_ROOT
                    out = _b3_compress(cv, words, chunk_idx, len(blk), flags)
                    return struct.pack("<8I", *out[:8])
            cv = _b3_compress(cv, words, chunk_idx, len(blk), flags)[:8]

        new_cv = cv
        t = chunk_idx + 1
        while (t & 1) == 0 and chunk_idx + 1 < total_chunks:
            left_cv = cv_stack.pop()
            parent_words = left_cv + new_cv
            new_cv = _b3_compress(
                list(key_words), parent_words, 0, 64, base_flags | _B3_PARENT
            )[:8]
            t >>= 1
        cv_stack.append(new_cv)

    while len(cv_stack) > 1:
        right_cv = cv_stack.pop()
        left_cv = cv_stack.pop()
        parent_words = left_cv + right_cv
        is_root = len(cv_stack) == 0
        flags = base_flags | _B3_PARENT | (_B3_ROOT if is_root else 0)
        out = _b3_compress(list(key_words), parent_words, 0, 64, flags)
        if is_root:
            return struct.pack("<8I", *out[:8])
        cv_stack.append(out[:8])

    return struct.pack("<8I", *cv_stack[0])


def blake3_hex(data: bytes) -> str:
    """Compute canonical 64-char lowercase hex BLAKE3 digest (matches fs-blake3::hash_bytes)."""
    return _blake3_raw(data, list(_B3_IV), 0).hex()


def blake3_hash_domain(domain: str, data: bytes) -> str:
    """Compute domain-separated BLAKE3 digest (matches fs-blake3::hash_domain)."""
    ctx_hash = _blake3_raw(domain.encode("utf-8"), list(_B3_IV), _B3_DERIVE_KEY_CONTEXT)
    ctx_key = list(struct.unpack("<8I", ctx_hash))
    return _blake3_raw(data, ctx_key, _B3_DERIVE_KEY_MATERIAL).hex()


def sha256_hex(data: bytes) -> str:
    """Compute canonical 64-char lowercase hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# Law V-L16 OEM Sanitization & Canonical JSON Emission
# ===========================================================================


def find_oem_brand_leak(text: str) -> str | None:
    """Case-insensitive ASCII word-boundary scan mirroring fs-scenario::kitchen."""
    lower = text.lower()
    n = len(lower)
    for token in KITCHEN_OEM_DENYLIST:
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


def assert_oem_clean(obj: Any, path: str = "$") -> None:
    """Recursively verify every string key/value is free of Law V-L16 OEM tokens."""
    if isinstance(obj, str):
        tok = find_oem_brand_leak(obj)
        if tok is not None:
            raise ValueError(f"Law V-L16 OEM brand token {tok!r} detected at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_oem_clean(str(k), f"{path}.<key:{k}>")
            assert_oem_clean(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_oem_clean(item, f"{path}[{i}]")


def _sanitize_floats(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} forbidden in canonical JSON")
        rounded = round(obj, 9)
        if rounded == 0.0:
            return 0
        if rounded.is_integer():
            return int(rounded)
        return rounded
    if isinstance(obj, dict):
        return {str(k): _sanitize_floats(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_floats(v) for v in obj]
    return obj


def canonical_json_dumps(obj: Any) -> str:
    """Emit compact, deterministic sorted-key RFC 8259 canonical JSON (Law V-L16 verified)."""
    assert_oem_clean(obj)
    clean = _sanitize_floats(obj)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)


# ===========================================================================
# Cited SI TSV Specification Loaders (assets/kitchens/specs/*.tsv)
# ===========================================================================


def default_specs_dir() -> Path:
    """Resolve assets/kitchens/specs relative to tools/blender_kitchen/framework.py."""
    return Path(__file__).resolve().parents[2] / "assets" / "kitchens" / "specs"


def load_archetypes(specs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate assets/kitchens/specs/archetypes.tsv."""
    path = (specs_dir or default_specs_dir()) / "archetypes.tsv"
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row_idx, row in enumerate(reader, start=2):
            assert_oem_clean(row, f"archetypes.tsv:{row_idx}")
            aid = row["archetype_id"]
            if not _ARCHETYPE_RE.match(aid):
                raise ValueError(f"Invalid archetype_id {aid!r} at line {row_idx}")
            parsed = {
                "archetype_id": aid,
                "display_name": row["display_name"],
                "width_m": float(row["width_m"]),
                "depth_m": float(row["depth_m"]),
                "ceiling_height_m": float(row["ceiling_height_m"]),
                "floor_area_m2": float(row["floor_area_m2"]),
                "hood_bottom_clearance_m": float(row["hood_bottom_clearance_m"]),
                "min_aisle_clear_m": float(row["min_aisle_clear_m"]),
                "primary_corridor_m": float(row["primary_corridor_m"]),
                "door_leaf_width_m": float(row["door_leaf_width_m"]),
                "door_swing_clearance_m": float(row["door_swing_clearance_m"]),
                "elec_voltage_v": int(row["elec_voltage_v"]),
                "elec_phases": int(row["elec_phases"]),
                "elec_panel_amps": int(row["elec_panel_amps"]),
                "gas_fuel": row["gas_fuel"],
                "gas_supply_wc_in": float(row["gas_supply_wc_in"]),
                "gas_manifold_wc_in": float(row["gas_manifold_wc_in"]),
                "exhaust_cfm": float(row["exhaust_cfm"]),
                "makeup_air_cfm": float(row["makeup_air_cfm"]),
                "station_zones": json.loads(row["station_zones_json"]),
                "max_scene_triangles": int(row["max_scene_triangles"]),
                "source_citation": row["source_citation"],
            }
            if parsed["width_m"] <= 0.0 or parsed["depth_m"] <= 0.0 or parsed["ceiling_height_m"] <= 0.0:
                raise ValueError(f"Non-positive room dimension on {aid}")
            out[aid] = parsed
    return out


def load_equipment_dimensions(specs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate assets/kitchens/specs/equipment_dimensions.tsv."""
    path = (specs_dir or default_specs_dir()) / "equipment_dimensions.tsv"
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row_idx, row in enumerate(reader, start=2):
            assert_oem_clean(row, f"equipment_dimensions.tsv:{row_idx}")
            aid = row["archetype_id"]
            if not _ARCHETYPE_RE.match(aid):
                raise ValueError(f"Invalid equipment archetype_id {aid!r} at line {row_idx}")
            parsed = {
                "archetype_id": aid,
                "category": row["category"],
                "display_name": row["display_name"],
                "width_m": float(row["width_m"]),
                "depth_m": float(row["depth_m"]),
                "height_m": float(row["height_m"]),
                "work_surface_m": float(row["work_surface_m"]),
                "door_hinge_offset_m": float(row["door_hinge_offset_m"]),
                "door_swing_deg": float(row["door_swing_deg"]),
                "active_zone_local_m": json.loads(row["active_zone_local_m"]),
                "utility_ports": row["utility_ports"],
                "triangle_budget": int(row["triangle_budget"]),
                "source_citation": row["source_citation"],
            }
            if parsed["width_m"] <= 0.0 or parsed["depth_m"] <= 0.0 or parsed["height_m"] <= 0.0:
                raise ValueError(f"Non-positive equipment dimension on {aid}")
            if not parsed["source_citation"].strip():
                raise ValueError(f"Missing citation on {aid}")
            out[aid] = parsed
    return out


def load_anthropometrics(specs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate assets/kitchens/specs/anthropometrics.tsv."""
    path = (specs_dir or default_specs_dir()) / "anthropometrics.tsv"
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row_idx, row in enumerate(reader, start=2):
            assert_oem_clean(row, f"anthropometrics.tsv:{row_idx}")
            pid = row["percentile_id"]
            parsed: dict[str, Any] = {
                "percentile_id": pid,
                "cohort_label": row["cohort_label"],
                "joint_rom_deg": json.loads(row["joint_rom_deg_json"]),
                "source_citation": row["source_citation"],
            }
            for col in (
                "standing_height_m",
                "eye_height_m",
                "shoulder_height_m",
                "elbow_height_m",
                "knuckle_height_m",
                "hip_height_m",
                "knee_height_m",
                "ankle_height_m",
                "shoulder_breadth_m",
                "chest_depth_m",
                "upper_arm_m",
                "forearm_m",
                "hand_length_m",
                "forward_reach_m",
                "overhead_reach_m",
                "shoe_length_m",
                "shoe_width_m",
                "shoe_sole_m",
                "torso_capsule_radius_m",
            ):
                val = float(row[col])
                if val <= 0.0:
                    raise ValueError(f"Non-positive anthropometric value {col} on {pid}")
                parsed[col] = val
            out[pid] = parsed
    return out


# ===========================================================================
# Blender 5.x-Safe Scene & Procedural PBR Material Library
# ===========================================================================


def _require_bpy() -> None:
    if bpy is None or bmesh is None:
        raise RuntimeError("This operation must run inside Blender (bpy/bmesh unavailable)")


def set_bsdf_input(bsdf: Any, name: str, value: Any) -> bool:
    """Blender 4.x/5.x-safe Principled BSDF socket setter (never crashes on removed sockets)."""
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value
        return True
    return False


def clear_scene() -> None:
    """Reset the active Blender scene cleanly for deterministic builds."""
    _require_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"


def _make_pbr_material(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    ior: float = 1.45,
    specular_ior_level: float = 0.5,
    anisotropic: float = 0.0,
    anisotropic_rotation: float = 0.0,
    transmission_weight: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    procedural_kind: str | None = None,
) -> Any:
    _require_bpy()
    if name in bpy.data.materials:
        mat = bpy.data.materials[name]
    else:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (420, 0)
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    set_bsdf_input(bsdf, "Base Color", base_color)
    set_bsdf_input(bsdf, "Metallic", metallic)
    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "IOR", ior)
    set_bsdf_input(bsdf, "Specular IOR Level", specular_ior_level)
    set_bsdf_input(bsdf, "Anisotropic", anisotropic)
    set_bsdf_input(bsdf, "Anisotropic Rotation", anisotropic_rotation)
    set_bsdf_input(bsdf, "Transmission Weight", transmission_weight)
    set_bsdf_input(bsdf, "Coat Weight", coat_weight)
    set_bsdf_input(bsdf, "Coat Roughness", coat_roughness)
    if emission_color is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, "Emission Color", emission_color)
        set_bsdf_input(bsdf, "Emission Strength", emission_strength)

    # Procedural micro-surface detail (compact, zero uncompressed image textures).
    if procedural_kind == "brushed_metal":
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        tex_coord.location = (-680, 0)
        mapping = nodes.new(type="ShaderNodeMapping")
        mapping.location = (-480, 0)
        mapping.inputs["Scale"].default_value = (120.0, 6.0, 120.0)
        noise = nodes.new(type="ShaderNodeTexNoise")
        noise.location = (-260, 0)
        noise.inputs["Scale"].default_value = 4.0
        noise.inputs["Detail"].default_value = 6.0
        bump = nodes.new(type="ShaderNodeBump")
        bump.location = (-60, -140)
        bump.inputs["Strength"].default_value = 0.04
        bump.inputs["Distance"].default_value = 0.0005
        links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        if "Normal" in bsdf.inputs:
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif procedural_kind == "quarry_tile":
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        tex_coord.location = (-680, 0)
        brick = nodes.new(type="ShaderNodeTexBrick")
        brick.location = (-360, 60)
        brick.offset = 0.0
        brick.inputs["Color1"].default_value = (0.36, 0.14, 0.10, 1.0)
        brick.inputs["Color2"].default_value = (0.31, 0.12, 0.09, 1.0)
        brick.inputs["Mortar"].default_value = (0.16, 0.15, 0.14, 1.0)
        brick.inputs["Scale"].default_value = 6.56  # ~152 mm (6 in) quarry tile
        brick.inputs["Mortar Size"].default_value = 0.025
        brick.inputs["Brick Width"].default_value = 1.0
        brick.inputs["Row Height"].default_value = 1.0
        bump = nodes.new(type="ShaderNodeBump")
        bump.location = (-100, -120)
        bump.inputs["Strength"].default_value = 0.18
        bump.inputs["Distance"].default_value = 0.002
        links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])
        links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(brick.outputs["Fac"], bump.inputs["Height"])
        if "Normal" in bsdf.inputs:
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif procedural_kind == "frp_pebble":
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        tex_coord.location = (-640, 0)
        vor = nodes.new(type="ShaderNodeTexVoronoi")
        vor.location = (-380, -80)
        vor.inputs["Scale"].default_value = 180.0
        bump = nodes.new(type="ShaderNodeBump")
        bump.location = (-120, -100)
        bump.inputs["Strength"].default_value = 0.08
        bump.inputs["Distance"].default_value = 0.0008
        links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])
        links.new(vor.outputs["Distance"], bump.inputs["Height"])
        if "Normal" in bsdf.inputs:
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif procedural_kind == "cast_iron":
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        tex_coord.location = (-640, 0)
        noise = nodes.new(type="ShaderNodeTexNoise")
        noise.location = (-360, -80)
        noise.inputs["Scale"].default_value = 260.0
        noise.inputs["Detail"].default_value = 8.0
        bump = nodes.new(type="ShaderNodeBump")
        bump.location = (-100, -100)
        bump.inputs["Strength"].default_value = 0.14
        bump.inputs["Distance"].default_value = 0.0006
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        if "Normal" in bsdf.inputs:
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def create_kitchen_material_library() -> dict[str, Any]:
    """Create the calibrated commercial kitchen procedural PBR material library."""
    _require_bpy()
    return {
        "brushed_ss304": _make_pbr_material(
            "brushed_ss304",
            base_color=(0.74, 0.76, 0.78, 1.0),
            metallic=0.94,
            roughness=0.28,
            anisotropic=0.65,
            anisotropic_rotation=0.0,
            procedural_kind="brushed_metal",
        ),
        "stainless_backsplash": _make_pbr_material(
            "stainless_backsplash",
            base_color=(0.78, 0.80, 0.82, 1.0),
            metallic=0.96,
            roughness=0.22,
            anisotropic=0.55,
            procedural_kind="brushed_metal",
        ),
        "quarry_tile_floor": _make_pbr_material(
            "quarry_tile_floor",
            base_color=(0.35, 0.14, 0.10, 1.0),
            metallic=0.0,
            roughness=0.62,
            specular_ior_level=0.35,
            procedural_kind="quarry_tile",
        ),
        "frp_wall_panel": _make_pbr_material(
            "frp_wall_panel",
            base_color=(0.88, 0.89, 0.87, 1.0),
            metallic=0.0,
            roughness=0.38,
            coat_weight=0.15,
            coat_roughness=0.25,
            procedural_kind="frp_pebble",
        ),
        "ceiling_acoustic_washable": _make_pbr_material(
            "ceiling_acoustic_washable",
            base_color=(0.86, 0.87, 0.88, 1.0),
            metallic=0.0,
            roughness=0.72,
        ),
        "cast_iron_bare": _make_pbr_material(
            "cast_iron_bare",
            base_color=(0.14, 0.14, 0.15, 1.0),
            metallic=0.82,
            roughness=0.58,
            procedural_kind="cast_iron",
        ),
        "cast_iron_seasoned": _make_pbr_material(
            "cast_iron_seasoned",
            base_color=(0.06, 0.06, 0.065, 1.0),
            metallic=0.60,
            roughness=0.36,
            coat_weight=0.25,
            coat_roughness=0.30,
            procedural_kind="cast_iron",
        ),
        "copper_cookware": _make_pbr_material(
            "copper_cookware",
            base_color=(0.88, 0.48, 0.30, 1.0),
            metallic=0.98,
            roughness=0.20,
        ),
        "anodized_aluminum": _make_pbr_material(
            "anodized_aluminum",
            base_color=(0.68, 0.70, 0.72, 1.0),
            metallic=0.88,
            roughness=0.38,
        ),
        "ptfe_nonstick": _make_pbr_material(
            "ptfe_nonstick",
            base_color=(0.09, 0.095, 0.10, 1.0),
            metallic=0.08,
            roughness=0.34,
        ),
        "butcher_block_wood": _make_pbr_material(
            "butcher_block_wood",
            base_color=(0.56, 0.39, 0.22, 1.0),
            metallic=0.0,
            roughness=0.48,
        ),
        "hdpe_cutting_board": _make_pbr_material(
            "hdpe_cutting_board",
            base_color=(0.91, 0.91, 0.89, 1.0),
            metallic=0.0,
            roughness=0.42,
        ),
        "polymer_handle_dark": _make_pbr_material(
            "polymer_handle_dark",
            base_color=(0.08, 0.08, 0.09, 1.0),
            metallic=0.0,
            roughness=0.45,
        ),
        "tempered_oven_glass": _make_pbr_material(
            "tempered_oven_glass",
            base_color=(0.82, 0.88, 0.86, 1.0),
            metallic=0.0,
            roughness=0.06,
            ior=1.52,
            transmission_weight=0.86,
        ),
        "liquid_oil_amber": _make_pbr_material(
            "liquid_oil_amber",
            base_color=(0.76, 0.48, 0.08, 1.0),
            metallic=0.0,
            roughness=0.04,
            ior=1.47,
            transmission_weight=0.72,
        ),
        "liquid_water_clear": _make_pbr_material(
            "liquid_water_clear",
            base_color=(0.88, 0.94, 0.96, 1.0),
            metallic=0.0,
            roughness=0.02,
            ior=1.333,
            transmission_weight=0.92,
        ),
        "thermal_calrod_glow": _make_pbr_material(
            "thermal_calrod_glow",
            base_color=(0.24, 0.14, 0.12, 1.0),
            metallic=0.75,
            roughness=0.45,
            emission_color=(1.0, 0.22, 0.04, 1.0),
            emission_strength=1.5,
        ),
        "thermal_gas_flame_blue": _make_pbr_material(
            "thermal_gas_flame_blue",
            base_color=(0.12, 0.48, 1.0, 1.0),
            metallic=0.0,
            roughness=0.2,
            emission_color=(0.18, 0.56, 1.0, 1.0),
            emission_strength=4.0,
        ),
        "thermal_induction_zone": _make_pbr_material(
            "thermal_induction_zone",
            base_color=(0.05, 0.05, 0.06, 1.0),
            metallic=0.0,
            roughness=0.08,
            coat_weight=0.8,
            coat_roughness=0.04,
            emission_color=(0.9, 0.15, 0.05, 1.0),
            emission_strength=0.25,
        ),
    }


# ===========================================================================
# Parametric CAD-Grade BMesh Primitives (Watertight, Outward Normals)
# ===========================================================================


def _add_box_bmesh(
    bm: Any,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    bevel_width: float = 0.0,
    bevel_segments: int = 1,
    mat_index: int = 0,
) -> list[Any]:
    """Append a closed manifold box [x0,x1]x[y0,y1]x[z0,z1] with optional bevel."""
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"Degenerate box extents ({dx}, {dy}, {dz})")

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((dx, dy, dz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    vert_set = set(verts)
    faces = [f for f in bm.faces if all(v in vert_set for v in f.verts)]
    edges = [e for e in bm.edges if e.verts[0] in vert_set and e.verts[1] in vert_set]

    max_bevel = 0.35 * min(dx, dy, dz)
    if bevel_width > 0.0 and bevel_width < max_bevel:
        bev = bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel_width,
            segments=bevel_segments,
            affect="EDGES",
            clamp_overlap=True,
        )
        faces = list(set(faces) | set(bev.get("faces", [])))

    for f in faces:
        if f.is_valid:
            f.material_index = mat_index
    return faces


def _add_cylinder_z_bmesh(
    bm: Any,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius_bottom: float,
    radius_top: float | None = None,
    segments: int = 16,
    mat_index: int = 0,
) -> list[Any]:
    """Append a closed manifold Z-aligned cylinder/frustum with outward normals."""
    if radius_top is None:
        radius_top = radius_bottom
    depth = z1 - z0
    if depth <= 0.0 or radius_bottom <= 0.0 or radius_top <= 0.0:
        raise ValueError("Degenerate cylinder parameters")
    cz = 0.5 * (z0 + z1)
    mat = Matrix.Translation((cx, cy, cz))
    ret = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius_bottom,
        radius2=radius_top,
        depth=depth,
        matrix=mat,
    )
    vert_set = set(ret["verts"])
    faces = [f for f in bm.faces if all(v in vert_set for v in f.verts)]
    for f in faces:
        f.material_index = mat_index
    return faces


def _add_cylinder_x_bmesh(
    bm: Any,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    radius: float,
    segments: int = 16,
    mat_index: int = 0,
) -> list[Any]:
    """Append a closed manifold X-aligned cylinder (e.g. caster wheel/axle)."""
    depth = x1 - x0
    cx = 0.5 * (x0 + x1)
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y")
    ret = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
        matrix=mat,
    )
    vert_set = set(ret["verts"])
    faces = [f for f in bm.faces if all(v in vert_set for v in f.verts)]
    for f in faces:
        f.material_index = mat_index
    return faces


def add_tubular_leg(
    bm: Any,
    cx: float,
    cy: float,
    z_bottom: float,
    z_top: float,
    radius: float = 0.0206,
    foot_height: float = 0.032,
    segments: int = 14,
    mat_index: int = 0,
) -> None:
    """Append a 1-5/8 in NSF tubular stainless leg with tapered adjustable bullet foot."""
    foot_top = min(z_bottom + foot_height, z_top - 0.02)
    _add_cylinder_z_bmesh(
        bm,
        cx,
        cy,
        z_bottom,
        foot_top,
        radius_bottom=radius * 0.74,
        radius_top=radius * 0.96,
        segments=segments,
        mat_index=mat_index,
    )
    _add_cylinder_z_bmesh(
        bm,
        cx,
        cy,
        foot_top,
        z_top,
        radius_bottom=radius,
        radius_top=radius,
        segments=segments,
        mat_index=mat_index,
    )


def add_caster_wheel(
    bm: Any,
    cx: float,
    cy: float,
    z_bottom: float,
    wheel_radius: float = 0.0635,
    wheel_width: float = 0.032,
    mat_metal: int = 0,
    mat_tread: int = 1,
) -> None:
    """Append a closed-manifold 5 in commercial swivel caster wheel assembly."""
    axle_z = z_bottom + wheel_radius
    top_plate_z0 = z_bottom + 2.0 * wheel_radius + 0.012
    top_plate_z1 = top_plate_z0 + 0.008
    # Tread wheel
    _add_cylinder_x_bmesh(
        bm,
        cx - 0.5 * wheel_width,
        cx + 0.5 * wheel_width,
        cy,
        axle_z,
        radius=wheel_radius,
        segments=16,
        mat_index=mat_tread,
    )
    # Left/right fork arms
    arm_t = 0.005
    _add_box_bmesh(
        bm,
        cx - 0.5 * wheel_width - arm_t - 0.002,
        cy - 0.018,
        axle_z - 0.014,
        cx - 0.5 * wheel_width - 0.002,
        cy + 0.018,
        top_plate_z0,
        mat_index=mat_metal,
    )
    _add_box_bmesh(
        bm,
        cx + 0.5 * wheel_width + 0.002,
        cy - 0.018,
        axle_z - 0.014,
        cx + 0.5 * wheel_width + arm_t + 0.002,
        cy + 0.018,
        top_plate_z0,
        mat_index=mat_metal,
    )
    # Mounting plate
    _add_box_bmesh(
        bm,
        cx - 0.045,
        cy - 0.045,
        top_plate_z0,
        cx + 0.045,
        cy + 0.045,
        top_plate_z1,
        bevel_width=0.001,
        mat_index=mat_metal,
    )


def _finalize_bmesh_object(
    name: str,
    bm: Any,
    materials: list[Any],
    collection: Any,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> Any:
    """Convert bmesh to a Blender object with recalculated outward normals."""
    _require_bpy()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name=f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name=name, object_data=mesh)
    obj.location = location
    obj.rotation_euler = (0.0, 0.0, yaw_rad)
    collection.objects.link(obj)
    return obj


# ===========================================================================
# Mesh Watertightness, Outward-Normal & Triangle-Budget Auditor
# ===========================================================================


@dataclass
class MeshAuditReport:
    """Structured mesh integrity audit for a Blender mesh object."""

    object_name: str
    vertex_count: int
    triangle_count: int
    non_manifold_edges: int
    wire_edges: int
    signed_volume_m3: float
    local_min_m: list[float]
    local_max_m: list[float]
    world_min_m: list[float]
    world_max_m: list[float]
    is_watertight: bool
    has_outward_normals: bool


def audit_mesh_object(obj: Any) -> MeshAuditReport:
    """Audit watertightness, outward normals (signed volume), AABB, and tri count."""
    _require_bpy()
    if obj.type != "MESH":
        raise ValueError(f"Object {obj.name!r} is not a MESH (got {obj.type})")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for v in bm.verts:
        if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
            bm.free()
            raise ValueError(f"Non-finite vertex coordinate in {obj.name!r}")

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    wire = sum(1 for e in bm.edges if e.is_wire)
    tri_count = sum(max(0, len(f.verts) - 2) for f in bm.faces)
    signed_vol = float(bm.calc_volume(signed=True))

    xs = [float(v.co.x) for v in bm.verts]
    ys = [float(v.co.y) for v in bm.verts]
    zs = [float(v.co.z) for v in bm.verts]
    local_min = [min(xs), min(ys), min(zs)]
    local_max = [max(xs), max(ys), max(zs)]

    bpy.context.view_layer.update()
    mw = obj.matrix_world
    wpts = [mw @ v.co for v in bm.verts]
    wmin = [min(p.x for p in wpts), min(p.y for p in wpts), min(p.z for p in wpts)]
    wmax = [max(p.x for p in wpts), max(p.y for p in wpts), max(p.z for p in wpts)]
    vcount = len(bm.verts)
    bm.free()

    return MeshAuditReport(
        object_name=obj.name,
        vertex_count=vcount,
        triangle_count=tri_count,
        non_manifold_edges=non_manifold,
        wire_edges=wire,
        signed_volume_m3=signed_vol,
        local_min_m=local_min,
        local_max_m=local_max,
        world_min_m=wmin,
        world_max_m=wmax,
        is_watertight=(non_manifold == 0 and wire == 0),
        has_outward_normals=(signed_vol > 0.0),
    )


def _world_aabb_from_pose(
    x_m: float, y_m: float, z_m: float, yaw_rad: float, w: float, d: float, h: float
) -> dict[str, list[float]]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    corners = (
        (x_m, y_m),
        (x_m + c * w, y_m + s * w),
        (x_m + c * w - s * d, y_m + s * w + c * d),
        (x_m - s * d, y_m + c * d),
    )
    return {
        "min_m": [min(p[0] for p in corners), min(p[1] for p in corners), z_m],
        "max_m": [max(p[0] for p in corners), max(p[1] for p in corners), z_m + h],
    }


def _local_to_world_pt(
    x_m: float, y_m: float, z_m: float, yaw_rad: float, pt: tuple[float, float, float]
) -> list[float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return [x_m + c * pt[0] - s * pt[1], y_m + s * pt[0] + c * pt[1], z_m + pt[2]]


# ===========================================================================
# High-Level Commercial Kitchen Builders (Room + Equipment Primitives)
# ===========================================================================


@dataclass
class BuiltFixture:
    """Container pairing created Blender object(s) with exact manifest metadata."""

    root_object: Any
    child_objects: list[Any]
    manifest_entry: dict[str, Any]
    audits: list[MeshAuditReport] = field(default_factory=list)


def build_calibration_room(
    width_m: float,
    depth_m: float,
    ceiling_height_m: float,
    materials: dict[str, Any],
    collection: Any,
) -> list[Any]:
    """Build quarry-tile floor slab, FRP sanitary walls, cove base, and ceiling."""
    _require_bpy()
    wall_t = 0.12
    slab_t = 0.10
    objs: list[Any] = []

    # Floor slab: top finished floor sits exactly at z = 0.0
    bm_floor = bmesh.new()
    _add_box_bmesh(bm_floor, -wall_t, -wall_t, -slab_t, width_m + wall_t, depth_m + wall_t, 0.0)
    objs.append(
        _finalize_bmesh_object(
            "room_floor_quarry_tile", bm_floor, [materials["quarry_tile_floor"]], collection
        )
    )

    # Back (+Y), Left (-X), Right (+X) walls with 0.15 m stainless sanitary cove base
    bm_walls = bmesh.new()
    # Back wall (y in [depth_m, depth_m + wall_t])
    _add_box_bmesh(bm_walls, -wall_t, depth_m, 0.0, width_m + wall_t, depth_m + wall_t, ceiling_height_m, mat_index=0)
    # Left wall (x in [-wall_t, 0])
    _add_box_bmesh(bm_walls, -wall_t, 0.0, 0.0, 0.0, depth_m, ceiling_height_m, mat_index=0)
    # Right wall (x in [width_m, width_m + wall_t])
    _add_box_bmesh(bm_walls, width_m, 0.0, 0.0, width_m + wall_t, depth_m, ceiling_height_m, mat_index=0)
    # Stainless sanitary cove strip along back wall (recessed flush at y=depth_m, outside interior!)
    _add_box_bmesh(bm_walls, 0.0, depth_m - 0.008, 0.0, width_m, depth_m, 0.15, mat_index=1)
    objs.append(
        _finalize_bmesh_object(
            "room_walls_frp",
            bm_walls,
            [materials["frp_wall_panel"], materials["stainless_backsplash"]],
            collection,
        )
    )

    # Ceiling slab: bottom sits at z = ceiling_height_m
    bm_ceil = bmesh.new()
    _add_box_bmesh(
        bm_ceil,
        -wall_t,
        -wall_t,
        ceiling_height_m,
        width_m + wall_t,
        depth_m + wall_t,
        ceiling_height_m + slab_t,
    )
    objs.append(
        _finalize_bmesh_object(
            "room_ceiling_slab", bm_ceil, [materials["ceiling_acoustic_washable"]], collection
        )
    )
    return objs


def build_prep_table(
    fixture_id: str,
    archetype_id: str,
    spec: dict[str, Any],
    pose: dict[str, float],
    materials: dict[str, Any],
    collection: Any,
) -> BuiltFixture:
    """Build dimension-exact NSF 16-ga SS304 prep table with undershelf & bullet feet."""
    _require_bpy()
    w = float(spec["width_m"])
    d = float(spec["depth_m"])
    h = float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    x_m = float(pose["x_m"])
    y_m = float(pose["y_m"])
    z_m = float(pose.get("z_m", 0.0))
    yaw_rad = float(pose.get("yaw_rad", 0.0))

    top_thick = 0.040
    top_z0 = work_z - top_thick
    leg_inset = 0.055
    leg_r = 0.0206
    shelf_z0 = 0.220
    shelf_z1 = 0.250

    bm = bmesh.new()
    # Chamfered 16-ga SS304 tabletop [0, w] x [0, d] x [top_z0, work_z]
    _add_box_bmesh(bm, 0.0, 0.0, top_z0, w, d, work_z, bevel_width=0.004, bevel_segments=1, mat_index=0)
    # Optional integral backsplash when h > work_z
    if h > work_z + 0.002:
        _add_box_bmesh(bm, 0.0, d - 0.022, work_z, w, d, h, bevel_width=0.002, mat_index=0)
    # 4 tubular legs with bullet feet reaching z = 0.0 exactly
    for lx in (leg_inset, w - leg_inset):
        for ly in (leg_inset, d - leg_inset):
            add_tubular_leg(bm, lx, ly, 0.0, top_z0, radius=leg_r, mat_index=0)
    # Adjustable galvanized/SS304 undershelf
    _add_box_bmesh(
        bm,
        leg_inset,
        leg_inset,
        shelf_z0,
        w - leg_inset,
        d - leg_inset,
        shelf_z1,
        bevel_width=0.002,
        mat_index=0,
    )
    # Under-top cross hat channels for structural rigidity
    _add_box_bmesh(
        bm,
        leg_inset,
        0.5 * d - 0.025,
        top_z0 - 0.032,
        w - leg_inset,
        0.5 * d + 0.025,
        top_z0,
        mat_index=0,
    )

    node_name = f"fx_{fixture_id.replace('-', '_')}"
    obj = _finalize_bmesh_object(
        node_name, bm, [materials["brushed_ss304"]], collection, (x_m, y_m, z_m), yaw_rad
    )
    audit = audit_mesh_object(obj)

    entry = {
        "fixture_id": fixture_id,
        "archetype_id": archetype_id,
        "gltf_node": node_name,
        "pose": {"x_m": x_m, "y_m": y_m, "z_m": z_m, "yaw_rad": yaw_rad},
        "local_extents_m": [w, d, h],
        "world_aabb_m": _world_aabb_from_pose(x_m, y_m, z_m, yaw_rad, w, d, h),
        "swept_volumes": [],
        "joints": [],
        "sockets": [
            {
                "socket_id": "stance_front_center",
                "kind": "stance_anchor",
                "local_pos_m": [0.5 * w, -0.45, 0.0],
                "forward_dir": [0.0, 1.0, 0.0],
            },
            {
                "socket_id": "pan_seat_center",
                "kind": "pan_seat",
                "local_pos_m": [0.5 * w, 0.5 * d, work_z],
                "forward_dir": [0.0, 0.0, 1.0],
            },
            {
                "socket_id": "left_hand_work",
                "kind": "left_hand_grasp",
                "local_pos_m": [0.35 * w, 0.25 * d, work_z],
                "forward_dir": [0.0, 1.0, 0.0],
            },
            {
                "socket_id": "right_hand_work",
                "kind": "right_hand_grasp",
                "local_pos_m": [0.65 * w, 0.25 * d, work_z],
                "forward_dir": [0.0, 1.0, 0.0],
            },
        ],
        "thermal_slots": [
            {
                "slot_id": "worktop_surface",
                "material_name": "brushed_ss304",
                "bound_channel": f"{fixture_id}.surface_temp_k",
            }
        ],
        "triangle_count": audit.triangle_count,
    }
    return BuiltFixture(root_object=obj, child_objects=[], manifest_entry=entry, audits=[audit])


def build_chamfered_cabinet(
    fixture_id: str,
    archetype_id: str,
    spec: dict[str, Any],
    pose: dict[str, float],
    materials: dict[str, Any],
    collection: Any,
    bound_signal: str | None = None,
) -> BuiltFixture:
    """Build beveled SS304 cabinet with hinged door child node, recessed handle & sweep volume."""
    _require_bpy()
    w = float(spec["width_m"])
    d = float(spec["depth_m"])
    h = float(spec["height_m"])
    hinge_off = max(0.025, float(spec["door_hinge_offset_m"]))
    swing_deg = float(spec["door_swing_deg"])
    swing_rad = math.radians(swing_deg if swing_deg > 0.0 else 110.0)
    x_m = float(pose["x_m"])
    y_m = float(pose["y_m"])
    z_m = float(pose.get("z_m", 0.0))
    yaw_rad = float(pose.get("yaw_rad", 0.0))

    leg_h = 0.152  # 6 in NSF sanitary clearance
    door_t = 0.048
    body_y0 = door_t
    body_z0 = leg_h
    door_w = w - 0.020
    door_h = h - leg_h - 0.180
    door_z0 = leg_h + 0.040
    door_z1 = door_z0 + door_h

    # Main static cabinet body + 4 legs (occupies [0, w] x [door_t, d] x [0, h])
    bm_body = bmesh.new()
    _add_box_bmesh(
        bm_body, 0.0, body_y0, body_z0, w, d, h, bevel_width=0.006, bevel_segments=1, mat_index=0
    )
    # Upper louvered condenser grill trim
    _add_box_bmesh(
        bm_body, 0.04, 0.008, door_z1 + 0.025, w - 0.04, body_y0, h - 0.025, mat_index=1
    )
    for lx in (0.065, w - 0.065):
        for ly in (0.095, d - 0.095):
            add_tubular_leg(bm_body, lx, ly, 0.0, leg_h, radius=0.022, mat_index=0)

    node_name = f"fx_{fixture_id.replace('-', '_')}"
    root_obj = _finalize_bmesh_object(
        node_name,
        bm_body,
        [materials["brushed_ss304"], materials["polymer_handle_dark"]],
        collection,
        (x_m, y_m, z_m),
        yaw_rad,
    )

    # Articulated hinged door child mesh with local origin at hinge pivot
    pivot_local = (hinge_off, 0.0, 0.5 * (door_z0 + door_z1))
    bm_door = bmesh.new()
    # Door leaf spans local x in [-hinge_off + 0.01, door_w - hinge_off + 0.01], y in [0, door_t]
    dx0 = 0.010 - hinge_off
    dx1 = dx0 + door_w
    dz0 = -0.5 * door_h
    dz1 = 0.5 * door_h
    _add_box_bmesh(
        bm_door, dx0, 0.0, dz0, dx1, door_t, dz1, bevel_width=0.004, bevel_segments=1, mat_index=0
    )
    # Vertical recessed-style grab handle near latch side
    _add_box_bmesh(
        bm_door, dx1 - 0.055, -0.028, -0.14, dx1 - 0.032, 0.0, 0.14, bevel_width=0.002, mat_index=1
    )
    door_node = f"{node_name}_door"
    door_obj = _finalize_bmesh_object(
        door_node,
        bm_door,
        [materials["brushed_ss304"], materials["polymer_handle_dark"]],
        collection,
        pivot_local,
        0.0,
    )
    door_obj.parent = root_obj

    root_audit = audit_mesh_object(root_obj)
    door_audit = audit_mesh_object(door_obj)
    total_tris = root_audit.triangle_count + door_audit.triangle_count

    # Swept world AABB for door swing forward along local -Y by door_w
    sweep_radius = door_w
    sweep_corners = (
        _local_to_world_pt(x_m, y_m, z_m, yaw_rad, (0.0, -sweep_radius, door_z0)),
        _local_to_world_pt(x_m, y_m, z_m, yaw_rad, (w, -sweep_radius, door_z0)),
        _local_to_world_pt(x_m, y_m, z_m, yaw_rad, (w, 0.0, door_z1)),
        _local_to_world_pt(x_m, y_m, z_m, yaw_rad, (0.0, 0.0, door_z1)),
    )
    sweep_aabb = {
        "min_m": [
            min(p[0] for p in sweep_corners),
            min(p[1] for p in sweep_corners),
            min(p[2] for p in sweep_corners),
        ],
        "max_m": [
            max(p[0] for p in sweep_corners),
            max(p[1] for p in sweep_corners),
            max(p[2] for p in sweep_corners),
        ],
    }

    signal = bound_signal or f"{fixture_id}.door_open_fraction"
    entry = {
        "fixture_id": fixture_id,
        "archetype_id": archetype_id,
        "gltf_node": node_name,
        "pose": {"x_m": x_m, "y_m": y_m, "z_m": z_m, "yaw_rad": yaw_rad},
        "local_extents_m": [w, d, h],
        "world_aabb_m": _world_aabb_from_pose(x_m, y_m, z_m, yaw_rad, w, d, h),
        "swept_volumes": [
            {
                "volume_id": "door_front_swing",
                "kind": "door_swing",
                "aabb_world_m": sweep_aabb,
                "clearance_required_m": sweep_radius,
            }
        ],
        "joints": [
            {
                "joint_id": "front_door",
                "node_name": door_node,
                "hinge_axis": "z",
                "pivot_local_m": list(pivot_local),
                "angle_min_rad": 0.0,
                "angle_max_rad": swing_rad,
                "bound_signal": signal,
            }
        ],
        "sockets": [
            {
                "socket_id": "door_handle_grasp",
                "kind": "right_hand_grasp",
                "local_pos_m": [w - 0.055, -0.028, 0.5 * (door_z0 + door_z1)],
                "forward_dir": [0.0, 1.0, 0.0],
            },
            {
                "socket_id": "stance_front",
                "kind": "stance_anchor",
                "local_pos_m": [0.5 * w, -0.50, 0.0],
                "forward_dir": [0.0, 1.0, 0.0],
            },
        ],
        "thermal_slots": [
            {
                "slot_id": "cabinet_shell",
                "material_name": "brushed_ss304",
                "bound_channel": f"{fixture_id}.shell_temp_k",
            }
        ],
        "triangle_count": total_tris,
    }
    return BuiltFixture(
        root_object=root_obj,
        child_objects=[door_obj],
        manifest_entry=entry,
        audits=[root_audit, door_audit],
    )


def build_flanged_hood(
    fixture_id: str,
    archetype_id: str,
    spec: dict[str, Any],
    pose: dict[str, float],
    materials: dict[str, Any],
    collection: Any,
) -> BuiltFixture:
    """Build Type I flanged stainless exhaust canopy hood with baffle bank & exhaust collar."""
    _require_bpy()
    w = float(spec["width_m"])
    d = float(spec["depth_m"])
    h = float(spec["height_m"])
    x_m = float(pose["x_m"])
    y_m = float(pose["y_m"])
    z_m = float(pose.get("z_m", spec["work_surface_m"]))
    yaw_rad = float(pose.get("yaw_rad", 0.0))

    bm = bmesh.new()
    # Lower perimeter grease flange lip
    _add_box_bmesh(bm, 0.0, 0.0, 0.0, w, d, 0.060, bevel_width=0.003, mat_index=0)
    # Main canopy shell
    _add_box_bmesh(bm, 0.015, 0.015, 0.060, w - 0.015, d - 0.015, h - 0.050, bevel_width=0.005, mat_index=0)
    # Rear baffle filter bank ribs
    baffle_count = max(3, int(round(w / 0.48)))
    slot_w = (w - 0.24) / baffle_count
    for idx in range(baffle_count):
        bx0 = 0.12 + idx * slot_w + 0.01
        bx1 = 0.12 + (idx + 1) * slot_w - 0.01
        _add_box_bmesh(bm, bx0, d - 0.30, 0.10, bx1, d - 0.08, h - 0.12, mat_index=1)
    # Top exhaust duct collar reaching exact z = h
    cw = min(0.60, 0.35 * w)
    cd = min(0.30, 0.30 * d)
    _add_box_bmesh(
        bm,
        0.5 * (w - cw),
        0.5 * (d - cd),
        h - 0.050,
        0.5 * (w + cw),
        0.5 * (d + cd),
        h,
        mat_index=0,
    )

    node_name = f"fx_{fixture_id.replace('-', '_')}"
    obj = _finalize_bmesh_object(
        node_name,
        bm,
        [materials["brushed_ss304"], materials["stainless_backsplash"]],
        collection,
        (x_m, y_m, z_m),
        yaw_rad,
    )
    audit = audit_mesh_object(obj)
    entry = {
        "fixture_id": fixture_id,
        "archetype_id": archetype_id,
        "gltf_node": node_name,
        "pose": {"x_m": x_m, "y_m": y_m, "z_m": z_m, "yaw_rad": yaw_rad},
        "local_extents_m": [w, d, h],
        "world_aabb_m": _world_aabb_from_pose(x_m, y_m, z_m, yaw_rad, w, d, h),
        "swept_volumes": [],
        "joints": [],
        "sockets": [],
        "thermal_slots": [
            {
                "slot_id": "hood_plume_emitter",
                "material_name": "stainless_backsplash",
                "bound_channel": f"{fixture_id}.exhaust_plume_temp_k",
            }
        ],
        "triangle_count": audit.triangle_count,
    }
    return BuiltFixture(root_object=obj, child_objects=[], manifest_entry=entry, audits=[audit])


def build_ribbed_charbroiler_grate(
    fixture_id: str,
    archetype_id: str,
    spec: dict[str, Any],
    pose: dict[str, float],
    materials: dict[str, Any],
    collection: Any,
) -> BuiltFixture:
    """Build commercial countertop radiant charbroiler with cast-iron ribbed grates."""
    _require_bpy()
    w = float(spec["width_m"])
    d = float(spec["depth_m"])
    h = float(spec["height_m"])
    x_m = float(pose["x_m"])
    y_m = float(pose["y_m"])
    z_m = float(pose.get("z_m", 0.0))
    yaw_rad = float(pose.get("yaw_rad", 0.0))

    bm = bmesh.new()
    foot_h = 0.080
    for lx in (0.06, w - 0.06):
        for ly in (0.06, d - 0.06):
            add_tubular_leg(bm, lx, ly, 0.0, foot_h, radius=0.018, foot_height=0.020, mat_index=0)
    # Stainless outer chassis + side splash guards reaching z = h
    _add_box_bmesh(bm, 0.0, 0.0, foot_h, w, d, h - 0.060, bevel_width=0.004, mat_index=0)
    _add_box_bmesh(bm, 0.0, 0.04, h - 0.060, 0.025, d, h, mat_index=0)
    _add_box_bmesh(bm, w - 0.025, 0.04, h - 0.060, w, d, h, mat_index=0)
    _add_box_bmesh(bm, 0.025, d - 0.025, h - 0.060, w - 0.025, d, h, mat_index=0)
    # Cast-iron ribbed grates
    rib_count = 14
    rib_pitch = (w - 0.08) / rib_count
    for r in range(rib_count):
        rx0 = 0.04 + r * rib_pitch + 0.008
        rx1 = rx0 + 0.016
        _add_box_bmesh(bm, rx0, 0.08, h - 0.060, rx1, d - 0.05, h - 0.025, bevel_width=0.002, mat_index=1)
    # Radiant glowing burner deck beneath grates
    _add_box_bmesh(bm, 0.05, 0.10, h - 0.085, w - 0.05, d - 0.07, h - 0.062, mat_index=2)

    node_name = f"fx_{fixture_id.replace('-', '_')}"
    obj = _finalize_bmesh_object(
        node_name,
        bm,
        [materials["brushed_ss304"], materials["cast_iron_seasoned"], materials["thermal_calrod_glow"]],
        collection,
        (x_m, y_m, z_m),
        yaw_rad,
    )
    audit = audit_mesh_object(obj)
    entry = {
        "fixture_id": fixture_id,
        "archetype_id": archetype_id,
        "gltf_node": node_name,
        "pose": {"x_m": x_m, "y_m": y_m, "z_m": z_m, "yaw_rad": yaw_rad},
        "local_extents_m": [w, d, h],
        "world_aabb_m": _world_aabb_from_pose(x_m, y_m, z_m, yaw_rad, w, d, h),
        "swept_volumes": [],
        "joints": [],
        "sockets": [
            {
                "socket_id": "pan_seat_grates",
                "kind": "pan_seat",
                "local_pos_m": [0.5 * w, 0.5 * d, h - 0.025],
                "forward_dir": [0.0, 0.0, 1.0],
            }
        ],
        "thermal_slots": [
            {
                "slot_id": "radiant_burner_deck",
                "material_name": "thermal_calrod_glow",
                "bound_channel": f"{fixture_id}.radiant_temp_k",
            }
        ],
        "triangle_count": audit.triangle_count,
    }
    return BuiltFixture(root_object=obj, child_objects=[], manifest_entry=entry, audits=[audit])


def build_perforated_fry_basket(
    fixture_id: str,
    archetype_id: str,
    spec: dict[str, Any],
    pose: dict[str, float],
    materials: dict[str, Any],
    collection: Any,
) -> BuiltFixture:
    """Build commercial twin wire fry basket with open lattice ribs and grip handle."""
    _require_bpy()
    w = float(spec["width_m"])
    d = float(spec["depth_m"])
    h = float(spec["height_m"])
    x_m = float(pose["x_m"])
    y_m = float(pose["y_m"])
    z_m = float(pose.get("z_m", 0.0))
    yaw_rad = float(pose.get("yaw_rad", 0.0))

    bm = bmesh.new()
    bar = 0.006
    # Bottom perimeter + longitudinal perforated slat bars
    _add_box_bmesh(bm, 0.0, 0.0, 0.0, w, d, bar, mat_index=0)
    # Top rim frame bars (4 sides)
    _add_box_bmesh(bm, 0.0, 0.0, h - bar, w, bar, h, mat_index=0)
    _add_box_bmesh(bm, 0.0, d - bar, h - bar, w, d, h, mat_index=0)
    _add_box_bmesh(bm, 0.0, bar, h - bar, bar, d - bar, h, mat_index=0)
    _add_box_bmesh(bm, w - bar, bar, h - bar, w, d - bar, h, mat_index=0)
    # Vertical side wire ribs creating open perforated basket walls
    for idx in range(5):
        ry = 0.015 + idx * ((d - 0.030) / 4.0)
        _add_box_bmesh(bm, 0.0, ry - 0.003, bar, bar, ry + 0.003, h - bar, mat_index=0)
        _add_box_bmesh(bm, w - bar, ry - 0.003, bar, w, ry + 0.003, h - bar, mat_index=0)
    for idx in range(3):
        rx = 0.020 + idx * ((w - 0.040) / 2.0)
        _add_box_bmesh(bm, rx - 0.003, 0.0, bar, rx + 0.003, bar, h - bar, mat_index=0)
        _add_box_bmesh(bm, rx - 0.003, d - bar, bar, rx + 0.003, d, h - bar, mat_index=0)
    # Polymer-coated grip handle projecting along front edge within footprint
    _add_box_bmesh(bm, 0.5 * w - 0.012, 0.0, h - 0.020, 0.5 * w + 0.012, 0.040, h, mat_index=1)

    node_name = f"fx_{fixture_id.replace('-', '_')}"
    obj = _finalize_bmesh_object(
        node_name,
        bm,
        [materials["brushed_ss304"], materials["polymer_handle_dark"]],
        collection,
        (x_m, y_m, z_m),
        yaw_rad,
    )
    audit = audit_mesh_object(obj)
    entry = {
        "fixture_id": fixture_id,
        "archetype_id": archetype_id,
        "gltf_node": node_name,
        "pose": {"x_m": x_m, "y_m": y_m, "z_m": z_m, "yaw_rad": yaw_rad},
        "local_extents_m": [w, d, h],
        "world_aabb_m": _world_aabb_from_pose(x_m, y_m, z_m, yaw_rad, w, d, h),
        "swept_volumes": [],
        "joints": [],
        "sockets": [
            {
                "socket_id": "basket_handle_grasp",
                "kind": "right_hand_grasp",
                "local_pos_m": [0.5 * w, 0.01, h - 0.01],
                "forward_dir": [0.0, 1.0, 0.0],
            }
        ],
        "thermal_slots": [],
        "triangle_count": audit.triangle_count,
    }
    return BuiltFixture(root_object=obj, child_objects=[], manifest_entry=entry, audits=[audit])


# ===========================================================================
# Unified Blender MCP + Headless Scene Builder & glTF/Manifest Exporter
# ===========================================================================


def build_scene(scene_spec: dict[str, Any], specs_dir: Path | None = None) -> dict[str, Any]:
    """Unified Blender MCP + headless scene builder from a canonical scene_spec dict.

    Callable verbatim from Blender MCP execute_blender_code or headless CI scripts.
    Returns scene build summary including manifest skeleton, audits, and objects.
    """
    _require_bpy()
    assert_oem_clean(scene_spec, "scene_spec")
    clear_scene()

    equip_table = load_equipment_dimensions(specs_dir)
    materials = create_kitchen_material_library()

    scene = bpy.context.scene
    root_col = bpy.data.collections.new(scene_spec["scene_id"])
    scene.collection.children.link(root_col)

    room_shell = scene_spec["room_shell"]
    room_objs = build_calibration_room(
        float(room_shell["width_m"]),
        float(room_shell["depth_m"]),
        float(room_shell["ceiling_height_m"]),
        materials,
        root_col,
    )

    built_fixtures: list[BuiltFixture] = []
    builder_dispatch = {
        "prep_table": build_prep_table,
        "chamfered_cabinet": build_chamfered_cabinet,
        "flanged_hood": build_flanged_hood,
        "charbroiler_grate": build_ribbed_charbroiler_grate,
        "fry_basket": build_perforated_fry_basket,
    }

    for fx_spec in scene_spec["fixtures"]:
        aid = fx_spec["archetype_id"]
        if aid not in equip_table:
            raise KeyError(f"Archetype {aid!r} not found in equipment_dimensions.tsv")
        kind = fx_spec["builder"]
        if kind not in builder_dispatch:
            raise ValueError(f"Unknown parametric builder {kind!r}")
        built = builder_dispatch[kind](
            fx_spec["fixture_id"],
            aid,
            equip_table[aid],
            fx_spec["pose"],
            materials,
            root_col,
        )
        built_fixtures.append(built)

    # Add crisp studio overhead & front-fill lights + neutral environment for inspection.
    light_data = bpy.data.lights.new(name="kitchen_overhead_led", type="AREA")
    light_data.energy = 320.0
    light_data.size = 1.8
    light_obj = bpy.data.objects.new(name="kitchen_overhead_led", object_data=light_data)
    light_obj.location = (
        0.5 * float(room_shell["width_m"]),
        0.5 * float(room_shell["depth_m"]),
        float(room_shell["ceiling_height_m"]) - 0.15,
    )
    root_col.objects.link(light_obj)

    fill_data = bpy.data.lights.new(name="kitchen_front_fill", type="AREA")
    fill_data.energy = 180.0
    fill_data.size = 2.0
    fill_obj = bpy.data.objects.new(name="kitchen_front_fill", object_data=fill_data)
    fill_obj.location = (0.45 * float(room_shell["width_m"]), -0.8, 1.8)
    fill_obj.rotation_euler = (math.radians(65.0), 0.0, 0.0)
    root_col.objects.link(fill_obj)

    world = bpy.data.worlds.new(name="kitchen_studio_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.28, 0.29, 0.31, 1.0)
        bg.inputs["Strength"].default_value = 0.6
    scene.world = world

    room_audits = [audit_mesh_object(o) for o in room_objs]
    all_audits = list(room_audits)
    for bf in built_fixtures:
        all_audits.extend(bf.audits)

    total_triangles = sum(a.triangle_count for a in all_audits)
    max_budget = int(scene_spec.get("max_triangle_budget", DEFAULT_MAX_SCENE_TRIANGLES))
    if total_triangles > max_budget:
        raise ValueError(
            f"Scene triangle count {total_triangles} exceeds budget {max_budget}"
        )
    for rep in all_audits:
        if not rep.is_watertight:
            raise ValueError(
                f"Mesh {rep.object_name!r} is not watertight "
                f"(non_manifold={rep.non_manifold_edges}, wire={rep.wire_edges})"
            )
        if not rep.has_outward_normals:
            raise ValueError(
                f"Mesh {rep.object_name!r} has inverted/non-positive volume ({rep.signed_volume_m3})"
            )

    manifest = {
        "schema_id": SCENE3D_SCHEMA_ID,
        "schema_version": SCENE3D_SCHEMA_VERSION,
        "scene_id": scene_spec["scene_id"],
        "archetype_id": scene_spec["archetype_id"],
        "glb_path": scene_spec.get("glb_filename", f"{scene_spec['scene_id']}.glb"),
        "glb_blake3_hex": "0" * 64,
        "glb_sha256_hex": "0" * 64,
        "triangle_count": total_triangles,
        "max_triangle_budget": max_budget,
        "coordinate_contract": {
            "source_frame": SOURCE_FRAME_BLENDER_Z_UP,
            "export_frame": EXPORT_FRAME_GLTF_Y_UP,
            "blender_to_gltf_matrix": BLENDER_TO_GLTF_MATRIX,
            "gltf_to_blender_matrix": GLTF_TO_BLENDER_MATRIX,
        },
        "room_shell": {
            "width_m": float(room_shell["width_m"]),
            "depth_m": float(room_shell["depth_m"]),
            "ceiling_height_m": float(room_shell["ceiling_height_m"]),
        },
        "fixtures": [bf.manifest_entry for bf in built_fixtures],
    }

    return {
        "manifest": manifest,
        "audits": all_audits,
        "built_fixtures": built_fixtures,
        "room_objects": room_objs,
        "collection": root_col,
    }


def _gltf_export_kwargs(filepath: Path) -> dict[str, Any]:
    """Build Blender-version-verified glTF 2.0 .glb export kwargs via runtime RNA query."""
    _require_bpy()
    rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    desired: dict[str, Any] = {
        "filepath": str(filepath),
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": True,
        "export_extras": True,
        "export_materials": "EXPORT",
        "export_normals": True,
        "export_texcoords": True,
        "export_cameras": False,
        "export_lights": False,
    }
    return {k: v for k, v in desired.items() if k in rna_props}


def export_scene(build_result: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Export .blend, .glb, canonical fs.kitchen.scene3d.v1 manifest & provenance receipt."""
    _require_bpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(build_result["manifest"])
    scene_id = manifest["scene_id"]
    glb_name = Path(manifest["glb_path"]).name
    blend_path = out_dir / f"{scene_id}.blend"
    glb_path = out_dir / glb_name
    manifest_path = out_dir / f"{scene_id}.scene3d.v1.json"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    kwargs = _gltf_export_kwargs(glb_path)
    result = bpy.ops.export_scene.gltf(**kwargs)
    if "FINISHED" not in result:
        raise RuntimeError(f"glTF export failed with result {result!r}")

    glb_bytes = glb_path.read_bytes()
    glb_b3 = blake3_hex(glb_bytes)
    glb_sha = sha256_hex(glb_bytes)
    manifest["glb_path"] = glb_name
    manifest["glb_blake3_hex"] = glb_b3
    manifest["glb_sha256_hex"] = glb_sha

    canonical_json = canonical_json_dumps(manifest)
    manifest_bytes = canonical_json.encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    return {
        "blend_path": blend_path,
        "glb_path": glb_path,
        "manifest_path": manifest_path,
        "glb_bytes": len(glb_bytes),
        "glb_blake3_hex": glb_b3,
        "glb_sha256_hex": glb_sha,
        "manifest_blake3_hex": blake3_hex(manifest_bytes),
        "manifest_json": canonical_json,
        "manifest": manifest,
    }


def render_inspection_views(
    out_dir: Path,
    room_shell: dict[str, float],
    scene_id: str,
    width_px: int = 640,
    height_px: int = 360,
) -> list[Path]:
    """Render fast Workbench/Eevee inspection previews within RULE 1.1 resource limits."""
    _require_bpy()
    scene = bpy.context.scene
    available = [
        item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items
    ]
    if "BLENDER_WORKBENCH" in available:
        scene.render.engine = "BLENDER_WORKBENCH"
    elif "BLENDER_EEVEE" in available:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = available[0]

    scene.render.resolution_x = min(width_px, 640)
    scene.render.resolution_y = min(height_px, 360)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new(name="inspect_cam")
    cam_data.lens = 24.0
    cam_obj = bpy.data.objects.new(name="inspect_cam", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    rw = float(room_shell["width_m"])
    rd = float(room_shell["depth_m"])
    rh = float(room_shell["ceiling_height_m"])
    target = Vector((0.42 * rw, 0.52 * rd, 0.95))
    cam_pos = Vector((0.28 * rw, -1.25, min(rh - 0.25, 2.15)))
    cam_obj.location = cam_pos
    direction = target - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    out_path = out_dir / f"{scene_id}_preview_persp.png"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return [out_path]
