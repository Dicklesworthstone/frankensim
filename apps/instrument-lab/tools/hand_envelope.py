"""Build a right hand in the frames of the shared anatomical joints.

Pass a directory containing base.obj and weights.default.json from
https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data
(3dobjs and rigs/standard respectively). Both assets are CC0. This is
offline geometry preparation. No mesh reader or rig library ships.

With --reflectance, also supply skins02.zip from
https://files.makehumancommunity.org/asset_packs/skins02/skins02_cc0.zip
and Pillow. This produces only vertex attributes of the selected hand.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SOURCE = "https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data"
HASH = {
    "base.obj": "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    "weights.default.json": "154b866774a8c2b055a8e86419f22a87b76c60440fdcb70bcb78345f00924e89",
}


def unit(v):
    return v / np.linalg.norm(v)


def read(directory):
    def asset(name):
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != HASH[name]:
            raise ValueError(f"Unexpected version of {name}")
        return data.decode()

    positions, tex, faces, uv = [], [], defaultdict(list), []
    group = ""
    for line in asset("base.obj").splitlines():
        if line.startswith("v "):
            positions.append(list(map(float, line.split()[1:])))
        elif line.startswith("vt "):
            tex.append(list(map(float, line.split()[1:3])))
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f "):
            tags = [t.split("/") for t in line.split()[1:]]
            faces[group].append([int(t[0]) - 1 for t in tags])
            if group == "body":
                uv.append([int(t[1]) - 1 for t in tags])

    v = 100 * np.array(positions)  # decimetres to mm

    def centre(part):
        return v[np.unique(faces["joint-r-" + part])].mean(axis=0)

    wrist = centre("hand")
    j = np.array([[centre(f"finger-{i}-{k}") - wrist for k in range(1, 5)]
                  for i in range(1, 6)])
    long = unit(j[1:4, 0].mean(axis=0))
    up = unit(np.cross(j[4, 0] - j[1, 0], long))
    axes = np.stack((np.cross(long, up), long, up), axis=1)
    j, v = j @ axes, (v - wrist) @ axes

    names = (["lowerarm02.R", "wrist.R"] +
             [f"metacarpal{i}.R" for i in range(1, 5)] +
             [f"finger{i}-{k}.R" for i in range(1, 6) for k in range(1, 4)])
    skin = json.loads(asset("weights.default.json"))["weights"]
    w = np.zeros((len(v), len(names)))
    for col, name in enumerate(names):
        for index, weight in skin[name]:
            w[index, col] = weight
    f = np.array(faces["body"])
    keep = np.all(w[f].sum(axis=2) > .015, axis=1) & (v[f, 1].mean(axis=1) >= -42)
    ids = np.unique(f[keep])
    q = np.searchsorted(ids, f[keep])
    edges = Counter(tuple(sorted((a, b))) for face in q for a, b in zip(face, np.roll(face, 1)))
    rim = [edge for edge, n in edges.items() if n == 1]
    # Disk topology, with a single opening inside the cuff.
    assert max(edges.values()) == 2 and len(ids) - len(edges) + len(q) == 1
    assert len(rim) == 20 and v[ids][rim, 1].max() < -35
    return v[ids], j, w[ids], q, np.array(tex)[np.array(uv)[keep]]


def bind(v, j, w):
    # The source wrist locator is near the dorsum. Centre the narrow
    # cross section on the carpus, then remove the forearm's rest slope.
    v = v.copy()
    v[:, 2] += 7 * np.clip(1 - v[:, 1] / 48, 0, 1) - .19 * np.minimum(v[:, 1] + 10, 0)
    # Locate the pivot between the metacarpal condyles, behind the web.
    # The distal landmarks, by contrast, are at the ends of the nails.
    j = j.copy()
    j[1:, 0, 1] -= 7
    j[0, 0] += [4, -9, 7]
    j[0, 1] += [0, 4, 0]
    zero = np.zeros(3)
    bases = [(zero, np.array([0., 1., 0.])), (zero, j[1:4, 0].mean(axis=0))]
    bases += [(zero, b[0]) for b in j[1:]]
    bases += [(a, b) for ray in j for a, b in zip(ray, ray[1:])]
    w = w / w.sum(axis=1)[:, None]
    influences = [[] for _ in v]
    for i, (a, b) in enumerate(bases):
        front = unit(b - a)
        side = unit(np.cross(front, [0, 0, 1]))
        # The thumb nail in this rest mesh faces radially. Keep its roll
        # separate from opposition, which comes from the live joint plane.
        if 6 <= i <= 8:
            side = unit(.18 * side + np.cross(side, front))
        local = (v - a) @ np.stack([side, front, np.cross(side, front)]).T
        if i == 0:
            local[:, 0] *= 1.14
        else:
            local[:, 1] /= np.linalg.norm(b - a)
        for k in np.flatnonzero(w[:, i] > 0):
            x, y, z = local[k]
            influences[k].extend([i, round(65535 * w[k, i]), round(100*x),
                                  round(10000*y), round(100*z)])
    return influences


def prepare(directory):
    v, j, w, q, uv = read(directory)
    # Nail plates in this revision of the base topology. The surrounding
    # fold shares the edge and the normal. No second cap floats on the bed.
    nails = [[744 + i for i in [*range(93, 99), *range(100, 106)]]]
    for i in range(4):
        nails.append([22 + 186*i + k for k in range(142, 154)] +
                     [892 + 38*i + k for k in range(4)])
    for d, faces in enumerate(nails):
        assert w[q[faces], 8 + 3*d].mean() > .8
    # Each vertex carries a fixed material coordinate through every pose.
    grain = np.zeros((len(v), 2))
    grain[q] = uv
    grain -= grain.min(axis=0)
    return {
        "source": SOURCE,
        "license": "CC0 1.0. MakeHuman base 2020 Data Collection AB, Joel Palmius, Jonas Hauquier. MPFB default rig weights CC0.",
        "frames": "Forearm (mm), palm, metacarpals II-V, three links per ray from thumb to little. Weight /65535, transverse and dorsal 0.01 mm, longitudinal /10000.",
        "joints": bind(v, j, w),
        "quads": q.ravel().tolist(),
        "nails": nails,
        "uv": np.rint(grain.ravel() * 65535).astype(int).tolist(),
    }


def reflectance(directory):
    """Sample the shared hand at the two subdivision levels of handEnvelope.

    Material seams belong to individual corners. Refine in patch space
    before averaging the incident colours at the welded geometry vertices.
    """
    from base64 import b64encode
    from zipfile import ZipFile
    from PIL import Image

    v, _, _, q, uv = read(directory)
    count = len(v)
    for _ in range(2):
        edges = {}
        first = count + len(q)
        def edge(a, b):
            return edges.setdefault((min(a, b), max(a, b)), first + len(edges))
        corners = np.array([[edge(a, b) for a, b in zip(face, np.roll(face, -1))] for face in q])
        centres = np.broadcast_to(np.arange(count, first)[:, None], q.shape)
        q = np.stack([q, corners, centres, np.roll(corners, 1, 1)], axis=2).reshape(-1, 4)
        count = first + len(edges)
        mid = (uv + np.roll(uv, -1, 1)) / 2
        centre = np.broadcast_to(uv.mean(axis=1, keepdims=True), uv.shape)
        uv = np.stack([uv, mid, centre, np.roll(mid, 1, 1)], axis=2).reshape(-1, 4, 2)

    pack = directory / "skins02.zip"
    if sha256(pack.read_bytes()).hexdigest() != "1613f1ef3afca53094511d26620ed7cf1d2dedc29ed3d384d60bdebe250698ae":
        raise ValueError("Unexpected edition of skins02_cc0")
    path = "skins/mindfront_aksel_skin/Aksel_Skin_diffuse.png"
    with ZipFile(pack) as archive, archive.open(path) as material, Image.open(material) as tex:
        if tex.size != (2048, 2048) or tex.mode != "RGBA":
            raise ValueError("Unexpected material")
        # Stay within each face when the atlas has a seam.
        pos = uv * .94 + uv.mean(axis=1, keepdims=True) * .06
        x, y = (pos * 2048).astype(int).transpose(2, 0, 1)
        colors = np.asarray(tex)[2047-y, x, :3].astype(float)
    sums = np.zeros((count, 3))
    np.add.at(sums, q, colors)
    rgb = np.rint(sums / np.bincount(q.ravel())[:, None]).astype(np.uint8)
    return {
        "source": "https://static.makehumancommunity.org/assets/assetpacks/skins02.html",
        "license": "CC0. Aksel Skin by Mindfront. Per-vertex hand reflectance, sRGB.",
        "rgb": b64encode(rgb.tobytes()).decode("ascii"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reflectance", action="store_true")
    args = cli.parse_args()
    data = reflectance(args.directory) if args.reflectance else prepare(args.directory)
    with args.output.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"))
        stream.write("\n")
