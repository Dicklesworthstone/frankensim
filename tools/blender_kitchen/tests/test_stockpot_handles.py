"""Measure the stockpot handle passages, bearing surfaces and mounts on exported triangles.

Run with Blender --background --python-exit-code 1 --python <this file>.
After --, optionally supply an asset directory and --original <pre-repair directory>
to run the same probe on both exports.
"""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def accessor(doc, binary, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
    element = struct.Struct("<" + {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[acc["componentType"]] * width)
    offset = acc.get("byteOffset", 0) + view.get("byteOffset", 0)
    stride = view.get("byteStride", element.size)
    return [element.unpack_from(binary, offset + i * stride) for i in range(acc["count"])]


def load(directory, size):
    from tools.blender_kitchen.tests.test_equipment_library import _parse_glb_chunks

    prefix = f"NSF-STOCKPOT-{size}QT"
    data = (directory / (prefix + ".glb")).read_bytes()
    manifest = json.loads((directory / (prefix + ".scene3d.v1.json")).read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    assert digest == manifest["glb_sha256_hex"]
    doc, binary = _parse_glb_chunks(data)
    (fx,) = manifest["fixtures"]
    geometry = {}
    materials = set()
    (root_node,) = doc["scenes"][doc.get("scene", 0)]["nodes"]
    root = doc["nodes"][root_node]
    assert root["name"] == fx["gltf_node"]
    assert not any(field in root for field in ("matrix", "translation", "rotation", "scale"))
    assert len(root["children"]) == 1 and len(doc["nodes"]) == 2
    for node in doc["nodes"]:
        assert not any(field in node for field in ("matrix", "rotation", "scale"))
        tx, ty, tz = node.get("translation", [0, 0, 0])
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            assert primitive.get("mode", 4) == 4
            coords = accessor(doc, binary, primitive["attributes"]["POSITION"])
            vertices = [(x + tx, -z - tz, y + ty) for x, y, z in coords]
            indices = [i for (i,) in accessor(doc, binary, primitive["indices"])]
            triangles = [tuple(vertices[i] for i in indices[j : j + 3]) for j in range(0, len(indices), 3)]
            material = doc["materials"][primitive["material"]]["name"]
            materials.add(material)
            key = (node["name"], material)
            geometry.setdefault(key, []).extend(triangles)
    assert materials == {"brushed_ss304", "liquid_water_clear", "foam_bikerman_white"}
    assert sum(map(len, geometry.values())) == fx["triangle_count"] == manifest["triangle_count"] <= 800
    return fx, geometry, digest


def projected_distance(point, triangle):
    """Distance to the filled XY projection, including edge-on triangles."""
    px, py = point
    signs, distances = [], []
    for a, b in zip(triangle, (triangle[1], triangle[2], triangle[0])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        x, y = px - a[0], py - a[1]
        length2 = dx * dx + dy * dy
        t = min(1, max(0, (dx * x + dy * y) / length2)) if length2 else 0
        distances.append(math.hypot(x - t * dx, y - t * dy))
        signs.append(dx * y - dy * x)
    if abs(sum(signs)) > 1e-14 and (min(signs) >= -1e-14 or max(signs) <= 1e-14):
        return 0
    return min(distances)


def components(triangles):
    # glTF splits position indices at normal seams. Join identical positions.
    at_vertex = {}
    for i, triangle in enumerate(triangles):
        for pos in triangle:
            at_vertex.setdefault(pos, []).append(i)
    unseen = set(range(len(triangles)))
    while unseen:
        group, queue = [], [unseen.pop()]
        while queue:
            triangle = triangles[queue.pop()]
            group.append(triangle)
            for pos in triangle:
                for neighbor in at_vertex[pos]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)
        yield group


def bounds(triangles):
    points = [p for tri in triangles for p in tri]
    return tuple((min(axis), max(axis)) for axis in zip(*points))


def tree(triangles):
    vertices = [v for tri in triangles for v in tri]
    return BVHTree.FromPolygons(
        vertices, [(i, i + 1, i + 2) for i in range(0, len(vertices), 3)], all_triangles=True
    )


def witness(fx, geometry, old_geometry=None):
    shell_key = (fx["gltf_node"], "brushed_ss304")
    shell = geometry[shell_key]
    pieces = sorted(components(shell), key=len, reverse=True)
    if old_geometry is not None:
        assert set(geometry) == set(old_geometry)
        for key in geometry:
            if key != shell_key:
                assert geometry[key] == old_geometry[key], f"{key} geometry changed"
        old_wall = max(components(old_geometry[shell_key]), key=len)
        assert set(pieces[0]) == set(old_wall), "vessel wall changed"
    body_tree = tree(pieces[0])
    width, depth, _ = fx["local_extents_m"]
    all_tris = [tri for tris in geometry.values() for tri in tris]
    grips = {s["socket_id"]: s for s in fx["sockets"]}
    for name in ("grip_L", "grip_R"):
        socket = grips[name]
        x, y, z = socket["local_pos_m"]
        toward_body = socket["forward_dir"][1]
        assert socket["forward_dir"] == ([0, 1, 0] if name == "grip_L" else [0, -1, 0])
        nearest_wall_y = depth / 2 - toward_body * width / 2
        center = (x, (y + nearest_wall_y) / 2)
        radius = min(projected_distance(center, tri) for tri in all_tris)
        assert radius >= 0.009, (name, "18 mm finger blocked", radius)
        if old_geometry is not None:
            old_radius = min(projected_distance(center, tri) for tri in old_geometry[shell_key])
            assert old_radius < 1e-7, (name, "original aperture centre should intersect steel", old_radius)
        side = [tris for tris in pieces[1:] if (depth / 2 - bounds(tris)[1][0]) * toward_body > 0]
        assert len(side) == 3, (name, "expected crossbar and two mounts")
        bar, *mounts = sorted(side, key=lambda ts: bounds(ts)[0][1] - bounds(ts)[0][0], reverse=True)
        bar_tree = tree(bar)
        _, _, _, socket_error = bar_tree.find_nearest(Vector((x, y, z)))
        assert socket_error < 2e-6, (socket, socket_error)
        # Trace a finger pad rising from below the outer bar. Require an
        # upward load to bear on a real downward-facing steel face.
        start = Vector((x, y - toward_body * 0.005, z - 0.030))
        contact, normal, _, _ = bar_tree.ray_cast(start, Vector((0, 0, 1)), 0.030)
        assert contact is not None and abs(contact.z - (z - 0.005)) < 2e-6
        assert normal.z < -0.9, (socket, normal)
        connections = []
        for mount in mounts:
            mount_tree = tree(mount)
            cross = len(mount_tree.overlap(bar_tree))
            wall = len(mount_tree.overlap(body_tree))
            assert min(cross, wall) > 0, (socket, "disconnected mounting arm", cross, wall)
            connections.append((cross, wall))
        yield {
            "socket": name,
            "probe_diameter_mm": 18,
            "clearance_mm": round(1000 * radius - 9, 3),
            "bearing_z_mm": round(1000 * contact.z, 3),
            "socket_error_um": round(1e6 * socket_error, 3),
            "mount_bar_wall_triangle_pairs": connections,
        }


def verify_handles(directory, size, original=None):
    fx, geometry, digest = load(directory, size)
    old_geometry = None
    if original is not None:
        original_fx, old_geometry, _ = load(original, size)
        assert {k: v for k, v in fx.items() if k != "triangle_count"} == {
            k: v for k, v in original_fx.items() if k != "triangle_count"
        }
    return {
        "size_qt": size,
        "sha256": digest,
        "triangles": fx["triangle_count"],
        "compared_original": original is not None,
        "handles": list(witness(fx, geometry, old_geometry)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=REPO_ROOT / "assets/kitchens/equipment")
    parser.add_argument("--original", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    for size in (8, 20, 40):
        print(json.dumps(verify_handles(args.directory, size, args.original)))


if __name__ == "__main__":
    main()
