"""Shared Blender 5.3-safe CAD primitives, material extensions & glTF asset exporter (KM10.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Matrix

from ..framework import (
    BLENDER_TO_GLTF_MATRIX,
    EXPORT_FRAME_GLTF_Y_UP,
    GLTF_TO_BLENDER_MATRIX,
    SCENE3D_SCHEMA_ID,
    SCENE3D_SCHEMA_VERSION,
    SOURCE_FRAME_BLENDER_Z_UP,
    MeshAuditReport,
    _add_box_bmesh,
    _add_cylinder_x_bmesh,
    _add_cylinder_z_bmesh,
    add_caster_wheel,
    add_tubular_leg,
    assert_oem_clean,
    audit_mesh_object,
    blake3_hex,
    canonical_json_dumps,
    clear_scene,
    create_kitchen_material_library,
    set_bsdf_input,
    sha256_hex,
)

# Canonical standalone asset validation pose in virtual calibration bay (meters).
# Keeps front/side door sweeps strictly within [0, room_w] x [0, room_d] x [0, room_h].
STANDALONE_POSE_X = 2.0
STANDALONE_POSE_Y = 2.0
STANDALONE_POSE_Z = 0.0

EXTENDED_OEM_DENYLIST: tuple[str, ...] = (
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
    "vitamix",
    "mcdonald",
    "chipotle",
)


@dataclass
class AssetBuildSpec:
    """Registry entry binding an archetype ID to its parametric builder & KM0.4 matdb card."""

    archetype_id: str
    family: str  # hot_line | cold_and_support | cookware_and_food
    asset_class: str  # appliance | cookware | utensil | food
    matdb_card: str  # Relative path under data/matdb/kitchen-v1/
    max_triangles: int
    builder: Callable[[dict[str, Any], dict[str, Any], Any], "AssetGeometry"]
    has_morph_targets: bool = False


@dataclass
class AssetGeometry:
    """Built Blender root + articulated child objects + kinematic/socket/thermal metadata."""

    root_object: Any
    child_objects: list[Any]
    joints: list[dict[str, Any]] = field(default_factory=list)
    swept_volumes_local: list[dict[str, Any]] = field(default_factory=list)
    sockets: list[dict[str, Any]] = field(default_factory=list)
    thermal_slots: list[dict[str, Any]] = field(default_factory=list)
    morph_target_names: list[str] = field(default_factory=list)


def _make_simple_mat(
    name: str,
    color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.45,
    transmission: float = 0.0,
    ior: float = 1.45,
    coat: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> Any:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    set_bsdf_input(bsdf, "Base Color", color)
    set_bsdf_input(bsdf, "Metallic", metallic)
    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "IOR", ior)
    set_bsdf_input(bsdf, "Transmission Weight", transmission)
    set_bsdf_input(bsdf, "Coat Weight", coat)
    if emission is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, "Emission Color", emission)
        set_bsdf_input(bsdf, "Emission Strength", emission_strength)
    return mat


def create_extended_kitchen_materials() -> dict[str, Any]:
    """Extend framework.py PBR materials with food, frost, PVC, brass & glass slots."""
    mats = create_kitchen_material_library()
    extras = {
        "pvc_strip_clear": _make_simple_mat(
            "pvc_strip_clear", (0.86, 0.93, 0.96, 1.0), roughness=0.14, transmission=0.78, ior=1.53
        ),
        "polycarbonate_clear": _make_simple_mat(
            "polycarbonate_clear", (0.90, 0.94, 0.95, 1.0), roughness=0.08, transmission=0.84, ior=1.58
        ),
        "frost_evaporator": _make_simple_mat(
            "frost_evaporator", (0.88, 0.94, 0.99, 1.0), roughness=0.68, coat=0.2
        ),
        "foam_bikerman_white": _make_simple_mat(
            "foam_bikerman_white", (0.96, 0.95, 0.92, 1.0), roughness=0.58
        ),
        "steak_maillard_crust": _make_simple_mat(
            "steak_maillard_crust", (0.28, 0.12, 0.06, 1.0), roughness=0.46, coat=0.22
        ),
        "steak_fond_brown": _make_simple_mat(
            "steak_fond_brown", (0.16, 0.07, 0.03, 1.0), roughness=0.28, coat=0.45
        ),
        "fry_golden_crust": _make_simple_mat(
            "fry_golden_crust", (0.78, 0.56, 0.18, 1.0), roughness=0.38, coat=0.35
        ),
        "egg_albumen_white": _make_simple_mat(
            "egg_albumen_white", (0.96, 0.95, 0.90, 1.0), roughness=0.22, coat=0.35
        ),
        "egg_yolk_gold": _make_simple_mat(
            "egg_yolk_gold", (0.95, 0.62, 0.05, 1.0), roughness=0.16, coat=0.50
        ),
        "sourdough_crust_brown": _make_simple_mat(
            "sourdough_crust_brown", (0.58, 0.34, 0.14, 1.0), roughness=0.72
        ),
        "braised_beef_dark": _make_simple_mat(
            "braised_beef_dark", (0.22, 0.10, 0.05, 1.0), roughness=0.34, coat=0.40
        ),
        "wine_burgundy_glass": _make_simple_mat(
            "wine_burgundy_glass", (0.18, 0.03, 0.04, 1.0), roughness=0.06, transmission=0.68, ior=1.52
        ),
        "digital_led_green": _make_simple_mat(
            "digital_led_green",
            (0.05, 0.12, 0.06, 1.0),
            roughness=0.2,
            emission=(0.12, 0.95, 0.35, 1.0),
            emission_strength=2.2,
        ),
        "brass_valve": _make_simple_mat(
            "brass_valve", (0.82, 0.66, 0.24, 1.0), metallic=0.92, roughness=0.30
        ),
        "carbon_steel_dark": _make_simple_mat(
            "carbon_steel_dark", (0.18, 0.19, 0.21, 1.0), metallic=0.88, roughness=0.36
        ),
        "carrier_poly_slate": _make_simple_mat(
            "carrier_poly_slate", (0.22, 0.24, 0.27, 1.0), roughness=0.54
        ),
        "ice_cube_translucent": _make_simple_mat(
            "ice_cube_translucent", (0.85, 0.93, 0.98, 1.0), roughness=0.08, transmission=0.82, ior=1.31
        ),
    }
    mats.update(extras)
    return mats


def box(
    bm: Any,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    bevel: float = 0.0,
    mat_index: int = 0,
) -> None:
    """Append a closed manifold box [x0,x1]x[y0,y1]x[z0,z1] (skipping degenerate eps)."""
    if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6 or z1 - z0 <= 1e-6:
        raise ValueError(f"Degenerate box ({x0},{y0},{z0})..({x1},{y1},{z1})")
    _add_box_bmesh(
        bm, x0, y0, z0, x1, y1, z1, bevel_width=bevel, bevel_segments=1, mat_index=mat_index
    )


def cyl_z(
    bm: Any,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    r_bot: float,
    r_top: float | None = None,
    segments: int = 16,
    mat_index: int = 0,
    smooth: bool = True,
) -> None:
    """Append closed manifold Z-aligned cylinder/frustum via deterministic pole-capped lathe_z."""
    rt = r_bot if r_top is None else r_top
    if z1 <= z0 or r_bot <= 0.0 or rt <= 0.0:
        raise ValueError("Degenerate cylinder parameters")
    lathe_z(bm, cx, cy, [(r_bot, z0), (rt, z1)], segments=segments, mat_index=mat_index, smooth=smooth)


def cyl_x(
    bm: Any,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    radius: float,
    segments: int = 16,
    mat_index: int = 0,
    smooth: bool = False,
) -> None:
    """Append closed manifold X-aligned cylinder."""
    faces = _add_cylinder_x_bmesh(bm, x0, x1, cy, cz, radius, segments, mat_index)
    if smooth:
        for f in faces:
            if f.is_valid:
                f.normal_update()
                if abs(f.normal.x) < 0.75:
                    f.smooth = True


def cyl_y(
    bm: Any,
    cx: float,
    y0: float,
    y1: float,
    cz: float,
    radius: float,
    segments: int = 16,
    mat_index: int = 0,
    smooth: bool = False,
) -> None:
    """Append closed manifold Y-aligned cylinder."""
    depth = y1 - y0
    cy = 0.5 * (y0 + y1)
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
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
    vset = set(ret["verts"])
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_index
            if smooth:
                f.normal_update()
                if abs(f.normal.y) < 0.75:
                    f.smooth = True


def lathe_z(
    bm: Any,
    cx: float,
    cy: float,
    profile_rz: list[tuple[float, float]],
    segments: int = 24,
    mat_index: int = 0,
    smooth: bool = True,
) -> None:
    """Append a closed watertight manifold surface of revolution around (cx, cy, Z).

    `profile_rz` is a list of `(radius, z)` pairs ordered along the exterior then
    interior (or bottom-to-top). First and last rings are capped to their center poles.
    Use `segments` divisible by 4 (e.g. 24) so extrema hit exact `cx +/- r`, `cy +/- r`.
    """
    if len(profile_rz) < 2:
        raise ValueError("lathe_z requires at least 2 (r, z) rings")
    rings: list[list[Any]] = []
    for r, z in profile_rz:
        rr = max(1e-5, float(r))
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * (s / segments)
            ring.append(bm.verts.new((cx + rr * math.cos(ang), cy + rr * math.sin(ang), float(z))))
        rings.append(ring)

    # Bottom pole cap
    v_bot = bm.verts.new((cx, cy, float(profile_rz[0][1])))
    for s in range(segments):
        sn = (s + 1) % segments
        f = bm.faces.new((v_bot, rings[0][sn], rings[0][s]))
        f.material_index = mat_index
        f.smooth = False

    # Side quad strips
    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_index
            f.smooth = smooth

    # Top pole cap
    v_top = bm.verts.new((cx, cy, float(profile_rz[-1][1])))
    last = rings[-1]
    for s in range(segments):
        sn = (s + 1) % segments
        f = bm.faces.new((v_top, last[s], last[sn]))
        f.material_index = mat_index
        f.smooth = False


def uv_ellipsoid(
    bm: Any,
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    u_segs: int = 16,
    v_rings: int = 10,
    mat_index: int = 0,
    smooth: bool = True,
) -> None:
    """Append a closed manifold ellipsoid scaled exactly to [cx-rx..cx+rx] etc."""
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((rx, ry, rz, 1.0))
    ret = bmesh.ops.create_uvsphere(
        bm, u_segments=u_segs, v_segments=v_rings, radius=1.0, matrix=mat
    )
    vset = set(ret["verts"])
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_index
            f.smooth = smooth


def add_four_legs(
    bm: Any, w: float, d: float, leg_h: float, inset: float = 0.055, radius: float = 0.020
) -> None:
    """Append 4 NSF tubular legs with bullet feet at z=0..leg_h."""
    ix = min(inset, 0.22 * w)
    iy = min(inset, 0.22 * d)
    for lx in (ix, w - ix):
        for ly in (iy, d - iy):
            add_tubular_leg(
                bm, lx, ly, 0.0, leg_h, radius=radius, foot_height=min(0.028, 0.4 * leg_h), segments=10
            )


def add_open_top_box_walls(
    bm: Any,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    wall: float,
    bottom: float,
    mat_index: int = 0,
) -> None:
    """Append a hollow open-top rectangular vessel (pan/vat/basin) from 5 watertight slabs."""
    box(bm, x0, y0, z0, x1, y1, z0 + bottom, mat_index=mat_index)
    box(bm, x0, y0, z0 + bottom, x1, y0 + wall, z1, mat_index=mat_index)
    box(bm, x0, y1 - wall, z0 + bottom, x1, y1, z1, mat_index=mat_index)
    box(bm, x0, y0 + wall, z0 + bottom, x0 + wall, y1 - wall, z1, mat_index=mat_index)
    box(bm, x1 - wall, y0 + wall, z0 + bottom, x1, y1 - wall, z1, mat_index=mat_index)


def finalize_part(
    name: str,
    bm: Any,
    mat_list: list[Any],
    collection: Any,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: Any = None,
) -> Any:
    """Finalize bmesh into a deterministic, Blender 5.3-validated mesh with outward normals."""
    bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="FIXED", ngon_method="EAR_CLIP")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    vert_order = sorted(
        bm.verts, key=lambda v: (round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6))
    )
    vert_rank = {v: i for i, v in enumerate(vert_order)}
    bm.verts.sort(key=lambda v: vert_rank[v])
    bm.verts.index_update()
    face_order = sorted(
        bm.faces,
        key=lambda f: (f.material_index, tuple(sorted(v.index for v in f.verts))),
    )
    face_rank = {f: i for i, f in enumerate(face_order)}
    bm.faces.sort(key=lambda f: face_rank[f])
    bm.faces.index_update()
    mesh = bpy.data.meshes.new(name=f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.validate(verbose=False)
    mesh.update()
    for m in mat_list:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name=name, object_data=mesh)
    obj.location = location
    collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def make_socket(
    socket_id: str,
    kind: str,
    pos: tuple[float, float, float],
    fwd: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> dict[str, Any]:
    """Build a normalized InteractionSocket3d entry."""
    norm = math.sqrt(fwd[0] ** 2 + fwd[1] ** 2 + fwd[2] ** 2)
    nf = [fwd[0] / norm, fwd[1] / norm, fwd[2] / norm]
    return {
        "socket_id": socket_id,
        "kind": kind,
        "local_pos_m": [float(pos[0]), float(pos[1]), float(pos[2])],
        "forward_dir": nf,
    }


def make_joint(
    joint_id: str,
    node_name: str,
    axis: str,
    pivot: tuple[float, float, float],
    angle_min_rad: float,
    angle_max_rad: float,
    signal: str,
) -> dict[str, Any]:
    """Build an ArticulationJoint3d entry anchored at the physical hinge line."""
    return {
        "joint_id": joint_id,
        "node_name": node_name,
        "hinge_axis": axis,
        "pivot_local_m": [float(pivot[0]), float(pivot[1]), float(pivot[2])],
        "angle_min_rad": float(angle_min_rad),
        "angle_max_rad": float(angle_max_rad),
        "bound_signal": signal,
    }


def make_swept_local(
    volume_id: str,
    kind: str,
    min_local: tuple[float, float, float],
    max_local: tuple[float, float, float],
    clearance_m: float,
) -> dict[str, Any]:
    """Build a local-space swept volume descriptor (shifted to world pose on export)."""
    return {
        "volume_id": volume_id,
        "kind": kind,
        "min_local": [float(min_local[0]), float(min_local[1]), float(min_local[2])],
        "max_local": [float(max_local[0]), float(max_local[1]), float(max_local[2])],
        "clearance_required_m": float(clearance_m),
    }


def make_thermal_slot(slot_id: str, material_name: str, bound_channel: str) -> dict[str, Any]:
    """Build a ThermalMaterialSlot3d entry."""
    return {
        "slot_id": slot_id,
        "material_name": material_name,
        "bound_channel": bound_channel,
    }


def node_prefix(archetype_id: str) -> str:
    """Deterministic Law V-L16-clean glTF node name prefix from archetype_id."""
    return f"asset_{archetype_id.lower().replace('-', '_')}"


def _gltf_export_kwargs(filepath: Path, has_morphs: bool) -> dict[str, Any]:
    rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    desired: dict[str, Any] = {
        "filepath": str(filepath),
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": False,  # Preserves morph targets; bmesh primitives have no modifiers.
        "export_extras": True,
        "export_materials": "EXPORT",
        "export_normals": True,
        "export_texcoords": True,
        "export_morph": bool(has_morphs),
        "export_morph_normal": bool(has_morphs),
        "export_cameras": False,
        "export_lights": False,
    }
    return {k: v for k, v in desired.items() if k in rna_props}


def build_and_export_single_asset(
    descriptor: AssetBuildSpec,
    dim_spec: dict[str, Any],
    out_dir: Path,
    blend_dir: Path | None = None,
) -> dict[str, Any]:
    """Cleanly build, audit, and export one asset's .glb + .scene3d.v1.json (+ optional .blend)."""
    clear_scene()
    mats = create_extended_kitchen_materials()
    col = bpy.data.collections.new(descriptor.archetype_id)
    bpy.context.scene.collection.children.link(col)

    geom = descriptor.builder(dim_spec, mats, col)
    all_objs = [geom.root_object, *geom.child_objects]
    bpy.context.view_layer.update()

    audits: list[MeshAuditReport] = []
    for obj in all_objs:
        rep = audit_mesh_object(obj)
        if not rep.is_watertight:
            raise ValueError(
                f"{descriptor.archetype_id}/{obj.name} not watertight: "
                f"non_manifold={rep.non_manifold_edges}, wire={rep.wire_edges}"
            )
        if not rep.has_outward_normals:
            raise ValueError(
                f"{descriptor.archetype_id}/{obj.name} inverted/zero volume: {rep.signed_volume_m3}"
            )
        audits.append(rep)

    # Combined hierarchy world bounding box (root sits at (0,0,0) in exported .glb).
    cmin = [min(a.world_min_m[k] for a in audits) for k in range(3)]
    cmax = [max(a.world_max_m[k] for a in audits) for k in range(3)]
    measured_extents = [cmax[k] - cmin[k] for k in range(3)]
    expected_extents = [
        float(dim_spec["width_m"]),
        float(dim_spec["depth_m"]),
        float(dim_spec["height_m"]),
    ]
    bbox_delta_m = max(abs(measured_extents[k] - expected_extents[k]) for k in range(3))
    if bbox_delta_m > 0.002:
        raise ValueError(
            f"{descriptor.archetype_id} bbox drift {bbox_delta_m * 1000.0:.2f} mm > 2.0 mm "
            f"(measured={measured_extents}, expected={expected_extents}, min={cmin}, max={cmax})"
        )

    total_tris = sum(a.triangle_count for a in audits)
    if total_tris > descriptor.max_triangles:
        raise ValueError(
            f"{descriptor.archetype_id} triangle count {total_tris} > budget {descriptor.max_triangles}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_name = f"{descriptor.archetype_id}.glb"
    glb_path = out_dir / glb_name
    manifest_path = out_dir / f"{descriptor.archetype_id}.scene3d.v1.json"

    if blend_dir is not None:
        blend_dir.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_dir / f"{descriptor.archetype_id}.blend"))

    res = bpy.ops.export_scene.gltf(**_gltf_export_kwargs(glb_path, descriptor.has_morph_targets))
    if "FINISHED" not in res:
        raise RuntimeError(f"glTF export failed for {descriptor.archetype_id}: {res!r}")

    glb_bytes = glb_path.read_bytes()
    glb_b3 = blake3_hex(glb_bytes)
    glb_sha = sha256_hex(glb_bytes)

    w, d, h = expected_extents
    px, py, pz = STANDALONE_POSE_X, STANDALONE_POSE_Y, STANDALONE_POSE_Z
    room_w = max(6.0, px + w + 2.0)
    room_d = max(6.0, py + d + 2.0)
    room_h = max(3.6, pz + h + 1.2)

    swept_world = [
        {
            "volume_id": sv["volume_id"],
            "kind": sv["kind"],
            "aabb_world_m": {
                "min_m": [px + sv["min_local"][0], py + sv["min_local"][1], pz + sv["min_local"][2]],
                "max_m": [px + sv["max_local"][0], py + sv["max_local"][1], pz + sv["max_local"][2]],
            },
            "clearance_required_m": sv["clearance_required_m"],
        }
        for sv in geom.swept_volumes_local
    ]

    fixture_id = f"fx-{descriptor.archetype_id.lower()}"
    manifest = {
        "schema_id": SCENE3D_SCHEMA_ID,
        "schema_version": SCENE3D_SCHEMA_VERSION,
        "scene_id": f"equip-{descriptor.archetype_id.lower()}",
        "archetype_id": descriptor.archetype_id,
        "glb_path": glb_name,
        "glb_blake3_hex": glb_b3,
        "glb_sha256_hex": glb_sha,
        "triangle_count": total_tris,
        "max_triangle_budget": max(descriptor.max_triangles, 2500),
        "coordinate_contract": {
            "source_frame": SOURCE_FRAME_BLENDER_Z_UP,
            "export_frame": EXPORT_FRAME_GLTF_Y_UP,
            "blender_to_gltf_matrix": BLENDER_TO_GLTF_MATRIX,
            "gltf_to_blender_matrix": GLTF_TO_BLENDER_MATRIX,
        },
        "room_shell": {
            "width_m": room_w,
            "depth_m": room_d,
            "ceiling_height_m": room_h,
        },
        "fixtures": [
            {
                "fixture_id": fixture_id,
                "archetype_id": descriptor.archetype_id,
                "gltf_node": geom.root_object.name,
                "pose": {"x_m": px, "y_m": py, "z_m": pz, "yaw_rad": 0.0},
                "local_extents_m": expected_extents,
                "world_aabb_m": {
                    "min_m": [px, py, pz],
                    "max_m": [px + w, py + d, pz + h],
                },
                "swept_volumes": swept_world,
                "joints": geom.joints,
                "sockets": geom.sockets,
                "thermal_slots": geom.thermal_slots,
                "triangle_count": total_tris,
            }
        ],
    }

    assert_oem_clean(manifest, descriptor.archetype_id)
    manifest_json = canonical_json_dumps(manifest)
    manifest_bytes = manifest_json.encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    return {
        "archetype_id": descriptor.archetype_id,
        "family": descriptor.family,
        "asset_class": descriptor.asset_class,
        "matdb_card": descriptor.matdb_card,
        "glb_path": glb_name,
        "manifest_path": manifest_path.name,
        "glb_bytes": len(glb_bytes),
        "glb_blake3_hex": glb_b3,
        "glb_sha256_hex": glb_sha,
        "manifest_blake3_hex": blake3_hex(manifest_bytes),
        "triangle_count": total_tris,
        "max_triangles": descriptor.max_triangles,
        "bbox_delta_mm": round(bbox_delta_m * 1000.0, 4),
        "measured_extents_m": [round(x, 6) for x in measured_extents],
        "expected_extents_m": expected_extents,
        "joint_count": len(geom.joints),
        "socket_ids": [s["socket_id"] for s in geom.sockets],
        "morph_targets": geom.morph_target_names,
    }
