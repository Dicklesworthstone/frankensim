"""Studio contact-sheet preview renderer for the KM10.2 3D commercial kitchen library.

Run headlessly under RULE 1.1 resource limits:
    timeout 120 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/render_catalog_sheet.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.assets import EQUIPMENT_CATALOG
from tools.blender_kitchen.assets._common import box, create_extended_kitchen_materials, finalize_part
from tools.blender_kitchen.framework import clear_scene, load_equipment_dimensions


SHOWCASE_ROWS: tuple[tuple[str, ...], ...] = (
    # Back row: tall/large cold & hot appliances
    (
        "NSF-WALKIN-COOLER",
        "NSF-COMBI-10PAN",
        "NSF-RANGE-GAS-6B",
        "NSF-FRYER-TWIN-50LB",
        "NSF-REACHIN-2D",
        "NSF-SPEEDRACK-20PAN",
    ),
    # Mid row: worktables, sink, tilt skillet, kettle, makeline, slicer
    (
        "NSF-TILT-SKILLET-40GAL",
        "NSF-KETTLE-40GAL",
        "NSF-GRIDDLE-36",
        "NSF-CHARBROILER-36",
        "NSF-MAKELINE-COLD-72",
        "NSF-SINK-3COMP",
        "NSF-PREPTABLE-72",
    ),
    # Front row: cookware, vessels, mechanical prep & morph-target food on display plinth
    (
        "NSF-STOCKPOT-40QT",
        "NSF-CARRIER-INSULATED",
        "NSF-SLICER-ROTARY",
        "NSF-PROCESSOR-SBLADE",
        "NSF-HOTEL-PAN-FULL-4IN",
        "NSF-SKILLET-12IN",
        "NSF-CHEF-KNIFE-10IN",
        "ARCH-FOOD-STEAK-RIBEYE",
        "ARCH-FOOD-SOURDOUGH-BOULE",
        "ARCH-FOOD-FRY-LOAD",
        "ARCH-FOOD-EGG-FRIED",
    ),
)


def render_contact_sheet(
    out_path: Path | None = None,
    width_px: int = 960,
    height_px: int = 540,
) -> Path:
    """Render a multi-family contact sheet verifying silhouettes and commercial PBR materials."""
    import bmesh

    clear_scene()
    equip_table = load_equipment_dimensions()
    mats = create_extended_kitchen_materials()
    col = bpy.data.collections.new("km10_2_contact_sheet")
    bpy.context.scene.collection.children.link(col)

    # Studio quarry-tile floor & seamless FRP backdrop
    bm_floor = bmesh.new()
    box(bm_floor, -1.5, -2.0, -0.05, 13.5, 10.0, 0.0, mat_index=0)
    finalize_part("studio_floor", bm_floor, [mats["quarry_tile_floor"]], col)

    bm_wall = bmesh.new()
    box(bm_wall, -1.5, 9.8, 0.0, 13.5, 10.0, 4.2, mat_index=0)
    finalize_part("studio_backdrop", bm_wall, [mats["frp_wall_panel"]], col)

    # Front display plinth for compact cookware, utensils & morph-target food items
    plinth_h = 0.72
    bm_plinth = bmesh.new()
    box(bm_plinth, 0.2, 0.1, 0.0, 7.6, 1.35, plinth_h, bevel=0.006, mat_index=0)
    finalize_part("cookware_plinth", bm_plinth, [mats["brushed_ss304"]], col)

    row_x0 = (0.45, 0.45, 1.35)
    row_y = (5.8, 2.7, 0.45)
    row_z = (0.0, 0.0, plinth_h)
    row_gap = (0.35, 0.30, 0.14)

    for r_idx, row_ids in enumerate(SHOWCASE_ROWS):
        cursor_x = row_x0[r_idx]
        y = row_y[r_idx]
        z = row_z[r_idx]
        gap = row_gap[r_idx]
        for aid in row_ids:
            spec = EQUIPMENT_CATALOG[aid]
            dim = equip_table[aid]
            geom = spec.builder(dim, mats, col)
            geom.root_object.location = (cursor_x, y, z)
            cursor_x += float(dim["width_m"]) + gap

    # Place Type I exhaust canopy overhead above back hot-line appliances
    hood_spec = EQUIPMENT_CATALOG["NSF-HOOD-TYPE1-CANOPY"]
    hood_geom = hood_spec.builder(equip_table["NSF-HOOD-TYPE1-CANOPY"], mats, col)
    hood_geom.root_object.location = (3.8, 5.7, 2.15)

    # Studio 3-point lighting + neutral environment
    scene = bpy.context.scene
    for name, loc, rot_deg, energy, size in (
        ("key_light", (5.5, -2.5, 4.5), (58.0, 0.0, 0.0), 1800.0, 4.0),
        ("fill_light", (0.5, 2.0, 3.6), (48.0, 0.0, -35.0), 900.0, 3.0),
        ("rim_light", (6.0, 8.8, 3.8), (-45.0, 0.0, 0.0), 750.0, 4.0),
    ):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        col.objects.link(lobj)

    world = bpy.data.worlds.new(name="catalog_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.34, 0.36, 0.39, 1.0)
        bg.inputs["Strength"].default_value = 0.75
    scene.world = world

    available = [
        item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items
    ]
    if "BLENDER_WORKBENCH" in available:
        scene.render.engine = "BLENDER_WORKBENCH"
    elif "BLENDER_EEVEE" in available:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = available[0]

    scene.render.resolution_x = width_px
    scene.render.resolution_y = height_px
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new(name="catalog_cam")
    cam_data.lens = 26.0
    cam_obj = bpy.data.objects.new(name="catalog_cam", object_data=cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_pos = Vector((5.4, -4.6, 3.6))
    target = Vector((5.1, 3.4, 0.95))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()

    dest = out_path or (REPO_ROOT / "assets" / "kitchens" / "equipment" / "catalog_contact_sheet.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(dest)
    bpy.ops.render.render(write_still=True)
    return dest


if __name__ == "__main__":
    rendered = render_contact_sheet()
    print(f"Rendered contact sheet: {rendered} ({rendered.stat().st_size} bytes)")
