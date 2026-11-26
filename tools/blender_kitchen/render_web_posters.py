#!/usr/bin/env python3
"""Render dark-studio instant-paint Hero Posters of fine_dining_950 for frankensim.org/kitchen-lab.

Produces:
  - assets/kitchens/web_posters/hero-desktop.png (1920x1100)
  - assets/kitchens/web_posters/hero-mobile.png  (1080x1180)

Run under RULE 1.1 caps:
    timeout 120 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/render_web_posters.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.framework import blake3_hex, set_bsdf_input
from tools.blender_kitchen.scenes.fine_dining_950 import build_fine_dining_950

# Exact sRGB #080605 -> linear RGB for seamless web hero edge blend
BG_HEX = "#080605"
BG_LINEAR = (0.002428, 0.001821, 0.001518, 1.0)


def _load_or_build_fine_dining() -> None:
    # Always build fresh from the latest upgraded equipment & cookware builders
    build_fine_dining_950(out_dir=Path("/tmp/km10_poster_tmp"), blend_dir=None, render_views=False)


def _make_dark_studio_floor(col: bpy.types.Collection) -> bpy.types.Object:
    bm = bmesh.new()
    # Large matte forged-iron studio sweep under the hero island
    s = 28.0
    verts = [
        bm.verts.new((-s, -s, -0.002)),
        bm.verts.new((s, -s, -0.002)),
        bm.verts.new((s, s, -0.002)),
        bm.verts.new((-s, s, -0.002)),
    ]
    bm.faces.new(verts)
    mesh = bpy.data.meshes.new("studio_dark_floor_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("studio_dark_floor", mesh)
    col.objects.link(obj)

    mat = bpy.data.materials.new(name="forged_iron_studio_floor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    # Ultra-dark forged iron floor that melts cleanly into #080605 edges
    set_bsdf_input(bsdf, "Base Color", (0.0024, 0.0018, 0.0015, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.25)
    set_bsdf_input(bsdf, "Roughness", 0.62)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.18)
    obj.data.materials.append(mat)
    return obj


def _make_area_light(
    col: bpy.types.Collection,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    size: float,
    size_y: float | None = None,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.color = color
    if size_y is not None:
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size_y
    else:
        ld.shape = "DISK"
        ld.size = size
    lo = bpy.data.objects.new(name=name, object_data=ld)
    lo.location = Vector(location)
    lo.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(lo)
    return lo


def _make_copper_hero_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="hero_burnished_copper")
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        set_bsdf_input(bsdf, "Base Color", (0.78, 0.30, 0.11, 1.0))
        set_bsdf_input(bsdf, "Metallic", 0.96)
        set_bsdf_input(bsdf, "Roughness", 0.24)
    return mat


def _make_forged_iron_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="hero_forged_cast_iron")
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        set_bsdf_input(bsdf, "Base Color", (0.04, 0.038, 0.04, 1.0))
        set_bsdf_input(bsdf, "Metallic", 0.72)
        set_bsdf_input(bsdf, "Roughness", 0.52)
    return mat


def _polish_hero_materials() -> None:
    """Tune material contrast & warm copper/iron accents for dark-studio photography (in-memory only)."""
    for mat in bpy.data.materials:
        if mat.node_tree is None:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        name = mat.name.lower()
        if "copper" in name or "brass" in name:
            set_bsdf_input(bsdf, "Base Color", (0.78, 0.30, 0.11, 1.0))
            set_bsdf_input(bsdf, "Metallic", 0.96)
            set_bsdf_input(bsdf, "Roughness", 0.24)
        elif "cast_iron" in name or "grate" in name or "carbon" in name:
            set_bsdf_input(bsdf, "Base Color", (0.045, 0.042, 0.044, 1.0))
            set_bsdf_input(bsdf, "Metallic", 0.75)
            set_bsdf_input(bsdf, "Roughness", 0.50)
        elif "ss304" in name or "stainless" in name or "steel" in name:
            set_bsdf_input(bsdf, "Base Color", (0.34, 0.35, 0.37, 1.0))
            set_bsdf_input(bsdf, "Metallic", 0.92)
            set_bsdf_input(bsdf, "Roughness", 0.30)
        elif "infrared" in name or "heatlamp" in name or "burner" in name or "glow" in name or "ember" in name:
            set_bsdf_input(bsdf, "Emission Color", (1.0, 0.26, 0.04, 1.0))
            set_bsdf_input(bsdf, "Emission Strength", 12.0)
        elif "induction" in name or "ceramic" in name or "glass" in name:
            set_bsdf_input(bsdf, "Base Color", (0.012, 0.012, 0.016, 1.0))
            set_bsdf_input(bsdf, "Metallic", 0.05)
            set_bsdf_input(bsdf, "Roughness", 0.08)
            set_bsdf_input(bsdf, "Coat Weight", 0.75)

    # Accent hero Michelin copper cookware & forged cast-iron skillet for unmistakable focal contrast
    copper_mat = _make_copper_hero_mat()
    iron_mat = _make_forged_iron_mat()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        nm = obj.name.lower()
        if any(k in nm for k in ("stockpot_saucier", "skillet_ss_10", "skillet_ptfe_14")):
            if obj.data.materials:
                obj.data.materials[0] = copper_mat
            else:
                obj.data.materials.append(copper_mat)
        elif "skillet_ci_8" in nm or "skillet_cs_12" in nm:
            if obj.data.materials:
                obj.data.materials[0] = iron_mat
            else:
                obj.data.materials.append(iron_mat)


def _hide_shell_for_dark_studio() -> None:
    """Hide bright white walls/ceiling/far scullery clutter so the Euro Island floats in #080605."""
    hide_prefixes = (
        "arch_ceiling_slab",
        "arch_walls_frp_and_ss",
        "arch_floor_quarry_tile",
        "arch_utilities_and_mua",
        "fx_walkin_cooler_fd",
        "fx_dishwasher_fd",
        "fx_sink_scullery_fd",
        "fx_undercounter_garde_1",
        "fx_slicer_garde_1",
        "fx_processor_garde_1",
        "fx_preptable_garde_1",
    )
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            obj.hide_render = True
            continue
        if any(obj.name.startswith(pref) for pref in hide_prefixes):
            obj.hide_render = True


def _configure_render_engine(scene: bpy.types.Scene) -> str:
    available = [item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items]
    engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in available else available[0]
    scene.render.engine = engine
    if hasattr(scene, "eevee"):
        ee = scene.eevee
        if hasattr(ee, "taa_render_samples"):
            ee.taa_render_samples = 64
        if hasattr(ee, "use_raytracing"):
            ee.use_raytracing = True
        if hasattr(ee, "use_shadows"):
            ee.use_shadows = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    # Rich cinematic contrast while preserving exact deep #080605 studio shadows
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = -0.35
    return engine


def _setup_world_and_lights(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.new("hero_poster_studio_rig")
    scene.collection.children.link(col)

    world = bpy.data.worlds.new(name="forged_iron_studio_world")
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = BG_LINEAR
        bg.inputs["Strength"].default_value = 1.0
    scene.world = world

    _make_dark_studio_floor(col)

    # 1. Sculpted warm tungsten key from front-right (controlled luminance — no blown highlights!)
    _make_area_light(
        col,
        "hero_warm_key",
        location=(6.8, 1.2, 3.2),
        target=(3.0, 4.9, 1.05),
        energy=290.0,
        color=(1.0, 0.74, 0.48),
        size=2.4,
        size_y=1.2,
    )
    # 2. Dramatic warm amber-copper rim from behind-left (carves specular chrome edge on hood & skillets)
    _make_area_light(
        col,
        "hero_copper_rim_back",
        location=(0.2, 8.4, 3.0),
        target=(3.2, 5.1, 1.35),
        energy=520.0,
        color=(1.0, 0.46, 0.16),
        size=3.6,
        size_y=0.9,
    )
    # 3. Cool forged-steel edge rim from west-front (crisp metallic separation on brushed SS304)
    _make_area_light(
        col,
        "hero_cool_steel_rim",
        location=(-1.0, 2.0, 2.7),
        target=(3.0, 4.8, 1.15),
        energy=185.0,
        color=(0.60, 0.76, 1.0),
        size=2.4,
        size_y=1.2,
    )
    # 4. Warm infrared plating-pass strip glow directly under heatlamp-pass-left/right
    _make_area_light(
        col,
        "hero_pass_heatlamp_glow",
        location=(3.02, 2.82, 1.21),
        target=(3.02, 2.82, 0.91),
        energy=42.0,
        color=(1.0, 0.28, 0.04),
        size=2.2,
        size_y=0.14,
    )
    # 5. Focused under-hood cooking-deck warm pool (highlights copper stockpot & range grates)
    _make_area_light(
        col,
        "hero_underhood_worklight",
        location=(3.10, 5.10, 2.00),
        target=(3.10, 5.10, 0.90),
        energy=95.0,
        color=(1.0, 0.78, 0.54),
        size=2.2,
        size_y=1.1,
    )
    # 6. Fiery salamander / charbroiler orange hearth accent
    _make_area_light(
        col,
        "hero_salamander_hearth",
        location=(2.55, 4.78, 1.66),
        target=(2.55, 4.45, 1.10),
        energy=48.0,
        color=(1.0, 0.24, 0.03),
        size=0.72,
        size_y=0.20,
    )
    return col


def main() -> None:
    t0 = time.monotonic()
    _load_or_build_fine_dining()
    scene = bpy.context.scene
    _hide_shell_for_dark_studio()
    _polish_hero_materials()
    engine = _configure_render_engine(scene)
    rig_col = _setup_world_and_lights(scene)

    cam_data = bpy.data.cameras.new(name="hero_poster_cam")
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name="hero_poster_cam", object_data=cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    out_dir = REPO_ROOT / "assets" / "kitchens" / "web_posters"
    out_dir.mkdir(parents=True, exist_ok=True)

    shots = (
        # Desktop 1920x1100: cinematic 3/4 view framing Michelin Euro island + copper cookware + pass
        # shifted right-of-center so left side carries clean #080605 breathing space for hero copy
        ("hero-desktop.png", 1920, 1100, 36.0, (6.95, 0.05, 2.42), (2.15, 4.95, 1.25)),
        # Mobile 1080x1180: balanced vertical 3/4 portrait hero centered cleanly on island + pass
        ("hero-mobile.png", 1080, 1180, 31.0, (6.35, -0.15, 2.38), (2.95, 4.75, 1.25)),
    )

    outputs = []
    for filename, rx, ry, lens_mm, pos, tgt in shots:
        scene.render.resolution_x = rx
        scene.render.resolution_y = ry
        scene.render.resolution_percentage = 100
        cam_data.type = "PERSP"
        cam_data.lens = lens_mm
        cam_obj.location = Vector(pos)
        cam_obj.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        dest = out_dir / filename
        scene.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
        raw = dest.read_bytes()
        outputs.append(
            {
                "file": f"assets/kitchens/web_posters/{filename}",
                "width": rx,
                "height": ry,
                "bytes": len(raw),
                "blake3_hex": blake3_hex(raw),
            }
        )

    print(
        json.dumps(
            {
                "status": "PASS",
                "engine": engine,
                "backdrop_hex": BG_HEX,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "posters": outputs,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
