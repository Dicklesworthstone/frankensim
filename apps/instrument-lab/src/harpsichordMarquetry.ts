/** Painted and turned furniture for the concert view. All ornament is
 * illustrative. The mounting dimensions come from the instrument layout. */
import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const gold = 0xe5ae57;
const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
// Snapshot a finished drawing once. The renderer can accumulate temporal
// samples while the camera rests because there is no mutable canvas behind
// the texture. Texture storage retains the exact RGBA artwork for recovery.
export function finishPainting(
  c: CanvasRenderingContext2D,
  anisotropy = 1,
  rgba = c.getImageData(0, 0, c.canvas.width, c.canvas.height),
) {
  const { width, height } = c.canvas;

  const texture = new T.DataTexture(new Uint8Array(rgba.data.buffer), width, height);
  texture.flipY = true;
  texture.colorSpace = T.SRGBColorSpace;
  texture.generateMipmaps = true;
  texture.minFilter = T.LinearMipmapLinearFilter;
  texture.magFilter = T.LinearFilter;
  texture.anisotropy = anisotropy;
  texture.needsUpdate = true;
  return texture;
}
export function canvas(w: number, h: number, density = 1) {
  const el = document.createElement("canvas");
  el.width = w * density;
  el.height = h * density;
  const c = el.getContext("2d")!;
  c.scale(density, density);
  return c;
}
function panel(w: number, h: number, density = 1) {
  let state = 1786;
  const roll = () => (state = (state * 48271) % 2147483647) / 2147483647;
  return { c: canvas(w, h, density), roll };
}

function lacquer(side: boolean, metal: boolean) {
  const h = side ? 256 : 1024;
  const { c, roll } = panel(2048, h, 2);
  const sky = c.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, side ? "#1d2222" : "#603124");
  sky.addColorStop(0.64, side ? "#0a1917" : "#c0522e");
  sky.addColorStop(1, side ? "#242020" : "#692416");
  c.fillStyle = sky;
  c.fillRect(0, 0, 2048, h);
  function path(p: string, fill: string, stroke?: string, line = 1) {
    const curve = new Path2D(p);
    c.fillStyle = fill;
    c.fill(curve);
    if (stroke) {
      c.lineWidth = line;
      c.strokeStyle = stroke;
      c.stroke(curve);
    }
  }
  function dot(x: number, y: number, r: number, ink: string) {
    c.fillStyle = ink;
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    c.fill();
  }
  // Foreground pines. Build the gold line on the lit edge of each limb.
  function pine(x: number, y: number, width: number, scale: number) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    function bough(len: number, thick: number, level: number) {
      const skew = roll() * len * 0.36 - len * 0.18;
      const d = "M0 0 Q " + (-thick + skew) + " " + -len * 0.4 + " " + skew + " " + -len;
      path(
        d + " l " + thick * 0.52 + " 0 Q " + (skew + thick * 0.31) + " " + -len * 0.45 + " " + thick + " 0Z",
        "#221813",
        "#bb813f",
        1.2,
      );
      c.save();
      c.translate(skew, -len);
      if (level) {
        for (let t = 0; t < 3; t++) {
          c.save();
          c.rotate((t - 1) * (0.53 + roll() * 0.55) + 0.24 * (roll() - 0.5));
          bough(len * (0.6 + 0.16 * roll()), thick * 0.57, level - 1);
          c.restore();
        }
      } else {
        for (let j = 0; j < 42; j++) {
          const dx = roll() * 55 - 28;
          dot(
            dx,
            roll() * 13 + dx * dx * 0.012,
            1 + roll() * 4,
            ["#25190f", "#62401f", "#dcb563", "#a27731", "#ead18e"][j % 5]!,
          );
        }
      }
      c.restore();
    }
    bough(110, width, 3);
    c.restore();
  }
  function pavilion(x: number, y: number, scale: number) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    for (let floor = 0; floor < 3; floor++) {
      for (const a of [-43, -28, -12, 9, 23, 38]) {
        c.fillStyle = "#efc276";
        c.fillRect(a, -41, 4, 41);
        c.fillStyle = "#211a14";
        c.fillRect(a + 3, -39, 4, 39);
      }
      path(
        "M-73 -60 Q-52 -37 0 -86 Q55 -37 73 -60 Q62 -42 38 -40 L-38 -40 Q-68 -44 -73 -60Z",
        "#2d1c11",
        "#edc173",
        3,
      );
      path("M-50 -51 L0 -81 L50 -51 L0 -74Z", "#c5913f");
      c.translate(0, -72);
      c.scale(0.79, 0.79);
    }
    c.fillStyle = "#d8a659";
    c.fillRect(-3, -44, 6, 54);
    dot(0, -46, 6, "#ffda84");
    c.restore();
  }
  if (!side) {
    dot(438, 370, 99, "#efba60");
    for (let j = 0; j < 16; j++) {
      c.strokeStyle = "#f7c66775";
      c.lineWidth = 0.8;
      c.beginPath();
      c.arc(438, 370, 103 + j * 3, 0, Math.PI * 2);
      c.stroke();
    }
    for (let j = 0; j < 13; j++) {
      c.save();
      c.translate(430 + roll() * 380, 250 + roll() * 240);
      c.scale(0.3 + roll(), 0.4 + roll());
      path("M-31 -7 Q-9 -8 0 6 Q13 -17 35 -10 Q14 -11 0 11 Q-13 -5 -31 -7", "#251917");
      c.restore();
    }
  }
  for (let j = 0; j < 3; j++) {
    c.beginPath();
    c.moveTo(0, h);
    for (let x = 0; x <= 2048; x += 4) {
      const hill =
        Math.sin(x * 0.011 + j * 5) + 0.28 * Math.cos(x * 0.032) + 0.063 * Math.sin(x * 0.24) + 0.1 * roll();
      c.lineTo(
        x,
        h - (side ? 42 : 104) * (1.4 - j * 0.32 + hill * 0.46) * (side ? 1 : 1 + Math.max(0, 1 - x / 1440)),
      );
    }
    c.lineTo(2048, h);
    c.closePath();
    c.strokeStyle = "#deb16a";
    c.lineWidth = 2;
    c.stroke();
    c.fillStyle = ["#bc854395", "#7e5630d8", "#30231b"][j]!;
    c.fill();
  }
  for (let i = 0; i < 1800; i++) {
    const y = h * (0.84 + 0.16 * roll());
    c.fillStyle = roll() > 0.5 ? "#dbb46782" : "#3d241ca3";
    c.fillRect(2048 * roll(), y, roll() * 46, 1 + roll());
  }
  if (side) {
    for (let k = 0; k < 4; k++) {
      pine(k * 512 + 58, 202, 12, 0.46);
      pavilion(k * 512 + 310, 214, 0.65);
      pine(k * 512 + 452, 207, 12, 0.32);
    }
  } else {
    for (const [x, y, s] of [
      [94, 904, 1.16],
      [282, 856, 0.84],
      [916, 891, 1.47],
      [1065, 837, 0.71],
      [1416, 892, 0.47],
      [1763, 912, 0.31],
    ] as const)
      pine(x, y, 14, s);
    pavilion(685, 810, 1.31);
    pavilion(1297, 901, 0.72);
    pavilion(1624, 886, 0.46);
  }
  c.strokeStyle = "#e4b968";
  c.lineWidth = 4;
  for (const i of [12, 23]) c.strokeRect(i, i, 2048 - 2 * i, h - 2 * i);
  for (let i = 0; i < 40000; i++) {
    c.fillStyle = roll() > 0.5 ? "#f5d99920" : "#341c1824";
    c.fillRect(2048 * roll(), h * roll(), 1 + roll() * 4, roll() * 2);
  }
  let chased: ImageData | undefined;
  if (metal) {
    // Chase the pavilion into the burnished surface. The same drawing
    // modulates reflectance instead of covering the metal in coloured paint.
    const plate = c.getImageData(0, 0, c.canvas.width, c.canvas.height),
      p = plate.data;
    for (let i = 0; i < p.length; i += 4) {
      const tone = (p[i]! * 0.32 + p[i + 1]! * 0.58 + p[i + 2]! * 0.1) / 255;
      p[i] = 84 + tone * 215;
      p[i + 1] = 39 + tone * 205;
      p[i + 2] = 9 + tone * 141;
    }
    chased = plate;
  }
  return new T.MeshStandardMaterial({
    map: finishPainting(c, 8, chased),
    metalness: metal ? 0.74 : side ? 0.34 : 0.17,
    roughness: metal ? 0.27 : side ? 0.24 : 0.33,
    side: T.DoubleSide,
  });
}

// Sweep one continuous moulding. At each station the two adjacent faces
// end in exactly the same mitre plane, including at the spine and tail.
// Offsets are measured normal to each segment, not along its bisector.
export function moulding(path: T.Vector2[], profile: [number, number][], closed = false) {
  const n = path.length;
  const direction = (i: number) => {
    const d = path[(i + 1) % n]!.clone().sub(path[i]!).normalize();
    return new T.Vector2(-d.y, d.x);
  };
  const mitres = path.map((_, i) => {
    if (!closed && i === 0) return direction(0);
    if (!closed && i === n - 1) return direction(n - 2);
    const a = direction((i + n - 1) % n),
      b = direction(i);
    const bisector = a.add(b);
    return bisector.divideScalar(bisector.dot(b));
  });
  const vertices: number[] = [],
    uv: number[] = [];
  const vertex = (i: number, k: number, distance: number) => {
    const [r, y] = profile[k]!,
      a = path[i]!,
      m = mitres[i]!;
    vertices.push(a.x + m.x * r, y, -a.y - m.y * r);
    uv.push(distance / 0.982, 1 - k / (profile.length - 1));
  };
  let s = 0;
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const j = (i + 1) % n,
      end = s + path[i]!.distanceTo(path[j]!);
    for (let k = 1; k < profile.length; k++) {
      vertex(i, k - 1, s);
      vertex(j, k - 1, end);
      vertex(i, k, s);
      vertex(i, k, s);
      vertex(j, k - 1, end);
      vertex(j, k, end);
    }
    s = end;
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  return g;
}

export const floorY = -0.817;
export function decoration(
  root: T.Group,
  side: T.Vector2[],
  width: number,
  card: { scale_ratio?: number; lid_rad: number; hinge_m: number },
  caseWood: T.Material,
) {
  const ratio = card.scale_ratio ?? 1;
  const metal = ratio !== 1;
  const goldLeaf = new T.MeshStandardMaterial({ color: gold, metalness: 0.61, roughness: 0.27 });
  const patina = new T.MeshStandardMaterial({ color: 0x885022, metalness: 0.56, roughness: 0.38 });
  const black = new T.MeshStandardMaterial({
    color: metal ? 0xcb8a33 : 0x1d1915,
    metalness: metal ? 0.85 : 0.12,
    roughness: 0.25,
  });
  const pieces = new Map<T.Material, T.BufferGeometry[]>();
  function add(g: T.BufferGeometry, m: T.Material, x: number, y: number, z: number) {
    const p = pieces.get(m) ?? [];
    p.push((g.index ? g.toNonIndexed() : g).translate(x, y, z));
    pieces.set(m, p);
  }
  function bead(r: number, t: number, m: T.Material, x: number, y: number, z: number) {
    add(new T.TorusGeometry(r, t, 10, 48).rotateX(Math.PI / 2), m, x, y, z);
  }
  // The case sits in a separate underframe, with a rail below the keybed.
  const yAt = (y: number) => -0.129 + (y + 0.129) * ((-floorY - 0.129) / 0.498);
  const leg = metal ? goldLeaf : caseWood;
  add(new T.BoxGeometry(width - 0.068, 0.049, 0.038), leg, width / 2, -0.155, 0.219);
  add(new T.BoxGeometry(width - 0.06, 0.003, 0.041), goldLeaf, width / 2, -0.174, 0.219);
  add(new T.BoxGeometry(0.036, 0.044, 0.35), leg, width - 0.05, -0.154, 0.047);
  add(
    new T.BoxGeometry(0.036, 0.044, 0.219 + 1.386 * ratio),
    leg,
    0.045,
    -0.154,
    (0.219 - 1.386 * ratio) / 2,
  );
  // Tapered legs with parting beads, neck mouldings and longitudinal flutes.
  for (const [x, z] of [
    [0.043, 0.219],
    [width - 0.043, 0.219],
    [0.046, -1.386 * ratio],
    [0.205, -0.883 * ratio],
    [width - 0.055, -0.125],
  ] as const) {
    const profile = [
      [0.016, -0.627],
      [0.019, -0.624],
      [0.022, -0.614],
      [0.02, -0.601],
      [0.014, -0.588],
      [0.016, -0.57],
      [0.012, -0.55],
      [0.023, -0.252],
      [0.029, -0.246],
      [0.029, -0.236],
      [0.023, -0.232],
      [0.034, -0.211],
      [0.034, -0.194],
      [0.039, -0.193],
      [0.039, -0.164],
      [0.043, -0.151],
      [0.043, -0.129],
    ];
    add(
      new T.LatheGeometry(
        profile.map(([r, y]) => new T.Vector2(r! * 1.1, yAt(y!))),
        64,
      ),
      leg,
      x,
      0,
      z,
    );
    for (const [y, r] of [
      [-0.601, 0.02],
      [-0.57, 0.016],
      [-0.55, 0.014],
      [-0.25, 0.026],
      [-0.23, 0.026],
      [-0.194, 0.036],
      [-0.157, 0.043],
    ] as const) {
      bead(r * 1.1, 0.0025, patina, x, yAt(y), z);
      bead(r * 1.1, 0.002, goldLeaf, x, yAt(y) + 0.004, z);
    }
    for (let i = 0; i < 16; i++) {
      const a = (2 * Math.PI * i) / 16;
      add(
        new T.CylinderGeometry(0.0018, 0.0011, yAt(-0.26) - yAt(-0.542), 12).rotateX(0.03).rotateY(a),
        i % 2 ? leg : patina,
        x + 0.0187 * Math.sin(a),
        yAt(-0.401),
        z + 0.0187 * Math.cos(a),
      );
      add(
        new T.SphereGeometry(0.007, 16, 12).scale(0.89, 2.5, 0.89),
        goldLeaf,
        x + 0.041 * Math.sin(a),
        yAt(-0.177),
        z + 0.041 * Math.cos(a),
      );
    }
  }
  // A single skin from liner to lip to painted frieze to the stand.
  // The frieze itself is the wall, with no second wall behind it.
  const trim = (material: T.Material, ...profile: [number, number][]) =>
    add(moulding(side, profile), material, 0, 0, 0);
  trim(caseWood, [-0.009, -0.111], [-0.009, 0.051], [-0.011, 0.054], [-0.011, 0.058]);
  trim(
    goldLeaf,
    [-0.011, 0.058],
    [-0.009, 0.06],
    [0.012, 0.06],
    [0.014, 0.058],
    [0.014, 0.055],
    [0.01, 0.052],
  );
  trim(caseWood, [0.01, 0.052], [0.01, 0.047], [0.012, 0.045]);
  trim(goldLeaf, [0.012, 0.045], [0.012, 0.043], [0.009, 0.042]);
  const fascia = moulding(side, [
    [0.009, 0.042],
    [0.009, -0.101],
  ]);
  const finish = lacquer(true, metal);
  finish.map!.wrapS = T.RepeatWrapping;
  add(fascia, finish, 0, 0, 0);
  trim(goldLeaf, [0.009, -0.101], [0.012, -0.103], [0.012, -0.105], [0.009, -0.106]);
  trim(caseWood, [0.009, -0.106], [0.009, -0.113], [0.016, -0.12]);
  trim(goldLeaf, [0.016, -0.12], [0.018, -0.122], [0.018, -0.126], [0.015, -0.129], [0, -0.13]);
  trim(
    leg,
    [-0.018, -0.131],
    [0.012, -0.131],
    [0.015, -0.136],
    [0.015, -0.163],
    [0.012, -0.168],
    [-0.018, -0.168],
    [-0.018, -0.131],
  );
  for (const x of [0, width]) {
    add(new T.BoxGeometry(0.019, 0.189, 0.003), caseWood, x, -0.035, -side[0]!.y + 0.0015);
    add(new T.BoxGeometry(0.021, 0.005, 0.004), goldLeaf, x, 0.057, -side[0]!.y + 0.002);
  }
  // Hinge, crown and two bands of gilding on the inner face.
  const lid = new T.Group();
  lid.rotation.z = card.lid_rad ?? 1.015;
  lid.position.y = card.hinge_m ?? 0.069;
  const length = side[1]!.y - side[0]!.y;
  const panelShape = new T.Shape(side);
  const shell = new T.Mesh(
    new T.ExtrudeGeometry(panelShape, { depth: 0.014, bevelEnabled: false }).rotateX(-Math.PI / 2),
    black,
  );
  shell.castShadow = true;
  const art = new T.ShapeGeometry(panelShape),
    tex = art.getAttribute("uv");
  for (let i = 0; i < tex.count; i++) tex.setXY(i, (tex.getY(i) - side[0]!.y) / length, tex.getX(i) / width);
  const painting = new T.Mesh(art.rotateX(-Math.PI / 2), lacquer(false, metal));
  painting.position.y = -0.001;
  lid.add(shell, painting);
  lid.add(
    new T.Mesh(
      moulding(
        side,
        [
          [-0.008, 0.014],
          [-0.006, 0.016],
          [0.003, 0.016],
          [0.006, 0.013],
          [0.006, -0.001],
          [0.004, -0.004],
          [-0.002, -0.005],
          [-0.005, -0.003],
          [-0.012, -0.003],
          [-0.014, -0.001],
        ],
        true,
      ),
      goldLeaf,
    ),
  );
  for (const z of [0.208, -0.18, -0.87 * ratio, -1.297 * ratio]) {
    add(new T.CylinderGeometry(0.007, 0.007, 0.039, 16).rotateX(Math.PI / 2), goldLeaf, 0, 0.066, z);
  }
  const lower = v(width - 0.035, 0.057, 0.036),
    upper = v(
      0.73 * Math.cos(lid.rotation.z),
      lid.position.y - 0.001 + 0.73 * Math.sin(lid.rotation.z),
      0.036,
    );
  const shaft = new T.Mesh(new T.CylinderGeometry(0.004, 0.007, lower.distanceTo(upper), 32), patina);
  shaft.quaternion.setFromUnitVectors(v(0, 1, 0), upper.clone().sub(lower).normalize());
  shaft.position.lerpVectors(lower, upper, 0.5);
  shaft.castShadow = true;
  for (const [m, parts] of pieces) {
    const mesh = new T.Mesh(mergeGeometries(parts), m);
    mesh.castShadow = mesh.receiveShadow = true;
    root.add(mesh);
    for (const part of parts) part.dispose();
  }
  root.add(lid, shaft);
  return (raised: boolean) => {
    lid.visible = shaft.visible = raised;
  };
}

/** A parquet platform with a baked ambient footprint and a falloff to
 * the sides. The directional key still casts the live geometry shadow. */
export function platform(root: T.Scene, width: number) {
  const { c, roll } = panel(1536, 1536, 2);
  for (let y = 0; y < 1536; y += 36) {
    for (let x = -Math.round(280 * roll()); x < 1536; x += 280) {
      const value = 14 + roll() * 7;
      c.fillStyle = "hsl(21 33% " + value + "%)";
      c.fillRect(x, y, 280, 36);
      c.fillStyle = "#100b0750";
      c.fillRect(x, y, 280, 1);
      c.fillRect(x, y, 1, 36);
      for (let j = 0; j < 51; j++) {
        c.fillStyle = roll() > 0.55 ? "#fdb7870b" : "#0a050819";
        c.fillRect(x + roll() * 160, y + roll() * 35, roll() * 120, 0.7);
      }
    }
  }
  // Radial marquetry around the stand. The narrow lines of brass and
  // contrasting heartwood give a scale reference on the dark floor.
  c.save();
  c.translate(768, 768);
  const ring = (r: number, line: number, col: string) => {
    c.strokeStyle = col;
    c.lineWidth = line;
    c.beginPath();
    c.arc(0, 0, r, 0, Math.PI * 2);
    c.stroke();
  };
  for (let i = 0; i < 48; i++) {
    c.rotate(Math.PI / 24);
    c.fillStyle = i % 2 ? "#a76c412a" : "#c4815309";
    c.beginPath();
    c.moveTo(0, 0);
    c.arc(0, 0, 426, 0, Math.PI / 24);
    c.fill();
  }
  ring(406, 33, "#261810");
  for (const r of [284, 289, 369, 383, 388, 424, 428, 454]) ring(r, r === 388 ? 3 : 1.4, "#c19254");
  for (let i = 0; i < 72; i++) {
    c.rotate(Math.PI / 36);
    c.beginPath();
    c.moveTo(390, 0);
    c.lineTo(405, 12);
    c.lineTo(421, 0);
    c.lineTo(405, -12);
    c.closePath();
    c.fillStyle = i % 2 ? "#79452b" : "#ab7242";
    c.fill();
    c.strokeStyle = "#e5ba76";
    c.lineWidth = 0.85;
    c.stroke();
  }
  c.restore();
  // Soft shadows baked into the receiver plane in its own UV system.
  const shade = c.createRadialGradient(750, 670, 30, 768, 768, 748);
  shade.addColorStop(0, "#c77f3317");
  shade.addColorStop(0.52, "#18101460");
  shade.addColorStop(1, "#02070bee");
  c.fillStyle = shade;
  c.fillRect(0, 0, 1536, 1536);
  function dark(x: number, z: number, w: number, h: number, alpha: number) {
    c.save();
    c.translate(768 + (x - 0.43) * 256, 768 + (z + 0.51) * 256);
    c.scale(w * 256, h * 256);
    const g = c.createRadialGradient(0, 0, 0.02, 0, 0, 1);
    g.addColorStop(0, "rgba(3,2,1," + alpha + ")");
    g.addColorStop(1, "rgba(6,3,2,0)");
    c.fillStyle = g;
    c.fillRect(-1, -1, 2, 2);
    c.restore();
  }
  dark(0.4, -0.18, 0.73, 1.1, 0.74);
  dark(0.13, -0.88, 0.41, 0.81, 0.62);
  for (const [x, z] of [
    [0.043, 0.219],
    [width - 0.043, 0.219],
    // Rear feet move with the active case. Their shadows are dynamic.
    [width - 0.055, -0.125],
  ] as const) {
    dark(x, z, 0.18, 0.11, 0.61);
    dark(x, z, 0.05, 0.04, 1);
  }

  // Recessed panels and warm lamps painted on a cylindrical backdrop.
  // A separate mesh keeps the side light from bleaching the parquet.
  const wall = panel(4096, 1024);
  const b = wall.c,
    wallPaint = b.createLinearGradient(0, 0, 0, 1024);
  wallPaint.addColorStop(0, "#151a24");
  wallPaint.addColorStop(0.6, "#192536");
  wallPaint.addColorStop(0.98, "#101421");
  b.fillStyle = wallPaint;
  b.fillRect(0, 0, 4096, 1024);
  for (let x = 0; x < 4096; x += 256) {
    for (const [a, h] of [
      [115, 682],
      [855, 141],
    ] as const) {
      for (const [d, col] of [
        [0, "#10151d"],
        [3, "#273142"],
        [7, "#131923"],
        [13, "#42362c"],
        [15, "#141b27"],
      ] as const) {
        b.strokeStyle = col;
        b.lineWidth = 2;
        b.strokeRect(x + 8 + d, a + d, 240 - 2 * d, h - 2 * d);
      }
    }
    for (let i = 0; i < 18; i++) {
      b.fillStyle = i % 2 ? "#34415242" : "#191e2945";
      b.fillRect(x + 33 + 10 * i, 144, 6, 620);
    }
    const y = 678;
    const halo = b.createRadialGradient(x + 128, y, 2, x + 128, y, 147);
    halo.addColorStop(0, "#ffdd97");
    halo.addColorStop(0.18, "#dc8b4580");
    halo.addColorStop(0.37, "#f7994033");
    halo.addColorStop(1, "#fc9b5100");
    b.fillStyle = halo;
    b.fillRect(x - 22, y - 150, 300, 300);
    b.fillStyle = "#875327";
    b.fillRect(x + 124, y + 22, 8, 36);
    for (const j of [112, 144]) {
      b.fillStyle = "#dfa251";
      b.fillRect(x + j, y, 4, 34);
      b.fillRect(x + j - 4, y + 24, 12, 3);
      b.fillStyle = "#fff0b9";
      b.beginPath();
      b.ellipse(x + j + 2, y - 4, 3.5, 13, 0, 0, Math.PI * 2);
      b.fill();
    }
  }
  for (const y of [813, 819, 835, 1004, 1015]) {
    b.fillStyle = "#0c1018";
    b.fillRect(0, y, 4096, 8);
    b.fillStyle = "#503927";
    b.fillRect(0, y + 1, 4096, 2);
  }
  // Keep the wall in the penumbra. The lacquer and pale wood should
  // catch the eye before the sconces do, especially at playing distance.
  const surround = new T.Mesh(
    new T.CylinderGeometry(2.78, 2.78, 3.35, 96, 1, true),
    new T.MeshBasicMaterial({ map: finishPainting(b, 8), color: 0x645348, side: T.BackSide }),
  );
  surround.position.set(0.43, floorY + 1.673, -0.51);
  const stage = new T.Group();
  stage.add(surround);
  root.add(stage);
  const floor = new T.Mesh(
    new T.PlaneGeometry(6, 6),
    new T.MeshBasicMaterial({ map: finishPainting(c, 8), color: 0xb5a19c }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0.43, floorY, -0.51);
  floor.receiveShadow = true;
  stage.add(floor);
  return stage;
}
