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
  return paintingTexture(rgba, anisotropy);
}

function paintingTexture(rgba: ImageData, anisotropy: number) {
  const { width, height } = rgba;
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

function paintLacquer(side: boolean, h: number) {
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
    const halo = c.createRadialGradient(438, 370, 98, 438, 370, 169);
    halo.addColorStop(0, "#ffc55d68");
    halo.addColorStop(1, "#f7c66700");
    c.fillStyle = halo;
    c.fillRect(268, 200, 340, 340);
    dot(438, 370, 99, "#ffcc73");
    c.strokeStyle = "#ffdd8dba";
    c.lineWidth = 3;
    c.beginPath();
    c.arc(438, 370, 109, 0, Math.PI * 2);
    c.stroke();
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
    c.fillStyle = roll() > 0.5 ? "#f5d9990f" : "#341c1816";
    c.fillRect(2048 * roll(), h * roll(), 1 + roll() * 4, roll() * 2);
  }
  return c;
}

// The wood texture owns the full-size bytes. Only the small, unprocessed
// masks need extra storage (2.5 MiB for the fascia and lid together).
type LacquerSource = { plate: ImageData; pixels: ImageData };
const woodPanels = new WeakMap<T.Object3D, Map<boolean, LacquerSource>>();

function copyPixels(image: ImageData) {
  return new ImageData(image.data.slice(), image.width, image.height);
}

function lacquer(side: boolean, metal: boolean, scene?: T.Object3D | null) {
  const h = side ? 256 : 1024;
  const panels = scene && woodPanels.get(scene);
  const source = metal && panels?.get(side);
  const mask = canvas(1024, h / 2);
  let plate: ImageData, pixels: ImageData;
  if (source) {
    plate = copyPixels(source.plate);
    pixels = copyPixels(source.pixels);
  } else {
    const c = paintLacquer(side, h);
    const snapshot = () => c.getImageData(0, 0, c.canvas.width, c.canvas.height);
    // Preserve the original readback order relative to canvas downsampling.
    const chased = metal ? snapshot() : undefined;
    mask.imageSmoothingQuality = "high";
    mask.drawImage(c.canvas, 0, 0, 1024, h / 2);
    pixels = mask.getImageData(0, 0, 1024, h / 2);
    plate = chased ?? snapshot();
    if (!metal && scene) {
      const sources = panels ?? new Map<boolean, LacquerSource>();
      sources.set(side, { plate, pixels: copyPixels(pixels) });
      woodPanels.set(scene, sources);
    }
  }
  if (metal) {
    // Chase the pavilion into the burnished surface. The same drawing
    // modulates reflectance instead of covering the metal in coloured paint.
    const p = plate.data;
    for (let i = 0; i < p.length; i += 4) {
      const tone = (p[i]! * 0.32 + p[i + 1]! * 0.58 + p[i + 2]! * 0.1) / 255;
      p[i] = 84 + tone * 215;
      p[i + 1] = 39 + tone * 205;
      p[i + 2] = 9 + tone * 141;
    }
  }
  // Pack the leaf and pigment response into a single linear texture.
  // Average before extracting the mask so individual brush flecks
  // cannot flash independently at grazing angles.
  const p = pixels.data;
  for (let i = 0; i < p.length; i += 4) {
    const leaf = T.MathUtils.smoothstep(p[i + 1]!, 78, 179);
    p[i] = 255 * leaf;
    p[i + 1] = 255 * (side ? 0.5 - 0.14 * leaf : 0.72 - 0.06 * leaf);
    p[i + 2] = 255 * (metal ? 0.69 + 0.17 * leaf : 0.05 + (side ? 0.55 : 0.32) * leaf);
  }
  const strength = (metal ? -1 : 1) * (side ? 0.38 : 0.19);
  const { normalMap, relief } = engraving(mask, pixels, strength);
  const map = paintingTexture(plate, 16);
  if (side) map.wrapS = relief.wrapS = normalMap.wrapS = T.RepeatWrapping;
  return new T.MeshPhysicalMaterial({
    map,
    normalMap,
    roughnessMap: relief,
    metalnessMap: relief,
    metalness: 1,
    roughness: 1,
    specularIntensity: metal ? 0.8 : 0.32,
    clearcoat: metal ? 0.12 : 0.2,
    clearcoatRoughness: side ? 0.27 : 0.39,
  });
}

export function engraving(mask: CanvasRenderingContext2D, pixels: ImageData, depth: number) {
  const relief = finishPainting(mask, 16, pixels);
  relief.colorSpace = T.NoColorSpace;
  // Shallow, raised leaf on wood and incised lines on the alloy.
  // Pair tangent normals and roughness on the same grid for
  // FrankenThreeD's variance-aware (Toksvig) mip conditioning.
  const { width, height, data: p } = pixels;
  const normals = mask.createImageData(width, height);
  const strength = depth / 255;
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = 4 * (x + width * y);
      const dx = x === 0 || x === width - 1 ? 0 : (p[i - 4]! - p[i + 4]!) * strength;
      // Painting coordinates point down, texture V points up.
      const dy = y === 0 || y === height - 1 ? 0 : (p[i + 4 * width]! - p[i - 4 * width]!) * strength;
      const scale = 127.5 / Math.sqrt(1 + dx * dx + dy * dy);
      normals.data[i] = 127.5 + dx * scale;
      normals.data[i + 1] = 127.5 + dy * scale;
      normals.data[i + 2] = 127.5 + scale;
      normals.data[i + 3] = 255;
    }
  const normalMap = finishPainting(mask, 16, normals);
  normalMap.colorSpace = T.NoColorSpace;
  return { normalMap, relief };
}

// Offsets are measured normal to each segment, not along its bisector.
function mitresOf(path: T.Vector2[], closed: boolean) {
  const n = path.length;
  const direction = (i: number) => {
    const d = path[(i + 1) % n]!.clone().sub(path[i]!).normalize();
    return new T.Vector2(-d.y, d.x);
  };
  return path.map((_, i) => {
    if (!closed && i === 0) return direction(0);
    if (!closed && i === n - 1) return direction(n - 2);
    const a = direction((i + n - 1) % n),
      b = direction(i);
    const bisector = a.add(b);
    return bisector.divideScalar(bisector.dot(b));
  });
}

// Sweep one continuous moulding. At each station the two adjacent faces
// end in exactly the same mitre plane, including at the spine and tail.
export function moulding(path: T.Vector2[], profile: [number, number][], closed = false) {
  const n = path.length,
    mitres = mitresOf(path, closed);
  const vertices: number[] = [],
    normals: number[] = [],
    uv: number[] = [];
  const vertex = (i: number, k: number, distance: number, normal: T.Vector3) => {
    const [r, y] = profile[k]!,
      a = path[i]!,
      m = mitres[i]!;
    vertices.push(a.x + m.x * r, y, -a.y - m.y * r);
    normals.push(normal.x, normal.y, normal.z);
    uv.push(distance / 0.982, 1 - k / (profile.length - 1));
  };
  let s = 0;
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const j = (i + 1) % n,
      end = s + path[i]!.distanceTo(path[j]!);
    // Follow the bend between stations without rounding off the tail,
    // the cheek corners, or any crease in the moulding profile.
    const axis = path[j]!.clone().sub(path[i]!).normalize();
    const outward = new T.Vector2(-axis.y, axis.x);
    const at = (index: number) =>
      mitres[index]!.lengthSq() < 1.02 ? mitres[index]!.clone().normalize() : outward;
    const start = at(i),
      finish = at(j);
    for (let k = 1; k < profile.length; k++) {
      const dr = profile[k]![0] - profile[k - 1]![0],
        dy = profile[k]![1] - profile[k - 1]![1];
      const face = (m: T.Vector2) => v(-dy * m.x, dr, dy * m.y).normalize();
      const a = face(start),
        b = face(finish);
      vertex(i, k - 1, s, a);
      vertex(j, k - 1, end, b);
      vertex(i, k, s, a);
      vertex(i, k, s, a);
      vertex(j, k - 1, end, b);
      vertex(j, k, end, b);
    }
    s = end;
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  g.setAttribute("normal", new T.Float32BufferAttribute(normals, 3));
  return g;
}

// A vitreous enamel cartouche set flush into a chased frame. Signed
// engraving depth and the two finish channels share one registration.
export function nameplate(mid: number, metal: boolean) {
  const root = new T.Group();
  root.position.set(mid, 0.009, 0.117);
  const brass = new T.MeshPhysicalMaterial({
    color: 0xffc56e,
    metalness: 0.78,
    roughness: 0.43,
    clearcoat: 0.23,
    clearcoatRoughness: 0.25,
  });
  const silver = new T.MeshStandardMaterial({ color: 0xe0f0fa, metalness: 0.72, roughness: 0.38 });
  const c = canvas(2560, 512);
  c.translate(1280, 256);
  const lake = c.createLinearGradient(0, -256, 0, 256);
  lake.addColorStop(0, "#09213e");
  lake.addColorStop(0.42, "#16506a");
  lake.addColorStop(1, "#051831");
  c.fillStyle = lake;
  c.fillRect(-1280, -256, 2560, 512);
  const cream = c.createLinearGradient(0, -214, 0, 214);
  cream.addColorStop(0, "#c3a373");
  cream.addColorStop(0.17, "#fff3cf");
  cream.addColorStop(0.55, "#fff7dc");
  cream.addColorStop(1, "#ceb384");
  const gilt = "#efb456";
  const edge = new Path2D(
    "M-750 -191 L-144 -191 Q-68 -191 0 -231 Q68 -191 144 -191 L750 -191 Q779 -119 842 -103 Q843 -47 905 0 Q843 47 842 103 Q779 119 750 191 H-750 Q-779 119 -842 103 Q-843 47 -905 0 Q-843 -47 -842 -103 Q-779 -119 -750 -191Z",
  );
  c.fillStyle = cream;
  c.fill(edge);
  for (const [ink, w] of [
    [gilt, 24],
    ["#5d341c", 10],
    ["#ffdc87", 5],
  ] as const) {
    c.strokeStyle = ink;
    c.lineWidth = w;
    c.stroke(edge);
  }
  // Spandrels and acanthus scrolls mirrored round the two garnets.
  for (const x of [-1, 1])
    for (const y of [-1, 1]) {
      c.save();
      c.scale(x, y);
      c.strokeStyle = gilt;
      c.fillStyle = gilt;
      c.lineWidth = 7;
      c.stroke(
        new Path2D(
          "M113 232 H1080 L1250 62 V0 M869 0 Q925 60 931 111 C940 184 850 182 872 137 Q887 118 902 139 M1152 0 Q1156 118 1051 155 C978 181 1012 222 1068 190 L1213 54",
        ),
      );
      c.fill(
        new Path2D(
          "M950 145 Q892 12 978 47 Q935 68 967 97 Q1007 133 950 145 M795 213 Q879 204 845 152 Q793 114 795 213 M1118 97 Q1177 12 1196 29 Q1211 62 1118 97",
        ),
      );
      for (let i = 0; i < 6; i++) {
        c.beginPath();
        c.arc(980 + i * 22, 219 - i * 7, 5, 0, 2 * Math.PI);
        c.fill();
      }
      c.restore();
    }
  // Keep the inscription centred on the ink bounds across platform fonts.
  c.font = 'italic bold 340px "Baskerville", "Palatino Linotype", Georgia, serif';
  const word = "FrankenSim",
    m = c.measureText(word);
  c.save();
  c.scale(
    1450 / (m.actualBoundingBoxLeft + m.actualBoundingBoxRight),
    249 / (m.actualBoundingBoxAscent + m.actualBoundingBoxDescent),
  );
  const x = (m.actualBoundingBoxLeft - m.actualBoundingBoxRight) / 2,
    y = (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2;
  c.strokeStyle = "#a25a23";
  c.lineWidth = 9;
  c.strokeText(word, x, y);
  c.strokeStyle = "#ffd788";
  c.lineWidth = 5;
  c.strokeText(word, x, y);
  c.fillStyle = "#0c2636";
  c.fillText(word, x, y);
  c.restore();
  c.strokeStyle = "#a56124";
  c.lineWidth = 5;
  c.stroke(
    new Path2D(
      "M-637 143 C-420 167 -229 118 0 148 C229 118 420 167 637 143 M-687 -147 Q-330 -136 -86 -155 M687 -147 Q330 -136 86 -155",
    ),
  );
  c.fillStyle = "#942441";
  c.fill(new Path2D("M-50 -154 L0 -175 L50 -154 L0 -140Z"));
  if (metal) {
    c.fillStyle = "#fce6aa";
    c.font = "bold 39px Georgia";
    c.textAlign = "center";
    c.fillText("A U   ·   5 8 5", 0, 243);
  }
  const mask = c.getImageData(0, 0, 2560, 512),
    p = mask.data;
  const map = finishPainting(c, 16, new ImageData(p.slice(), mask.width, mask.height));
  // Smoothstep saturates outside these 83 red-minus-blue rows. Round
  // through clamped bytes before copying whole pixels in native byte order.
  const low = 47,
    high = 129;
  const table = new Uint32Array((high - low + 1) * 256);
  const rgba = new Uint8ClampedArray(table.buffer);
  for (let d = low; d <= high; d++) {
    const leaf = T.MathUtils.smoothstep(d, low, high);
    for (let green = 0; green < 256; green++) {
      const i = ((d - low) * 256 + green) * 4;
      rgba[i] = 0.73 * green + 98 * leaf;
      rgba[i + 1] = 104 - 35 * leaf;
      rgba[i + 2] = 8 + 208 * leaf;
      rgba[i + 3] = 255; // The lake under the artwork is opaque.
    }
  }
  const pixels = new Uint32Array(p.buffer, p.byteOffset, p.length / 4);
  for (let j = 0; j < pixels.length; j++) {
    const i = j * 4;
    const d = Math.max(low, Math.min(high, p[i]! - p[i + 2]!));
    pixels[j] = table[(d - low) * 256 + p[i + 1]!]!;
  }
  const { normalMap, relief } = engraving(c, mask, 0.85);
  const porcelain = new T.MeshPhysicalMaterial({
    map,
    normalMap,
    roughnessMap: relief,
    metalnessMap: relief,
    metalness: 1,
    roughness: 1,
    clearcoat: 0.34,
    clearcoatRoughness: 0.23,
    specularIntensity: 0.44,
  });
  const outline = [
    [-128, -7],
    [-128, 7],
    [-109, 25.6],
    [109, 25.6],
    [128, 7],
    [128, -7],
    [109, -25.6],
    [-109, -25.6],
  ].map(([x, y]) => new T.Vector2(x! * 0.001, y! * 0.001));
  const tile = new T.ShapeGeometry(new T.Shape(outline));
  const uv = tile.getAttribute("uv");
  for (let i = 0; i < uv.count; i++) uv.setXY(i, 0.5 + uv.getX(i) / 0.256, 0.5 + uv.getY(i) / 0.0512);
  root.add(new T.Mesh(tile.translate(0, 0, 0.006), porcelain));
  const rim = (profile: [number, number][]) => moulding(outline, profile, true).rotateX(Math.PI / 2);
  const goldParts = [
    rim([
      [0, 0.006],
      [0.0014, 0.0076],
      [0.0028, 0.0076],
      [0.004, 0.006],
    ]),
    rim([
      [0.006, 0.006],
      [0.007, 0.0066],
      [0.008, 0.005],
      [0.008, 0.0015],
      [0.007, 0],
    ]),
  ];
  const bright = [
    rim([
      [0.004, 0.006],
      [0.005, 0.0067],
      [0.006, 0.006],
    ]),
  ];
  // Two staggered courses of triangular facets, a girdle and a small
  // table. Each facet owns its normal, so highlights travel with the eye.
  const cuts: number[] = [],
    tints: number[] = [];
  const cut = (a: T.Vector3, b: T.Vector3, c: T.Vector3, colour: number) => {
    const tint = new T.Color(colour);
    for (const p of [a, b, c]) {
      cuts.push(p.x, p.y, p.z);
      tints.push(tint.r, tint.g, tint.b);
    }
  };
  for (const sign of [-1, 1]) {
    const center = sign * 0.105;
    goldParts.push(
      new T.TorusGeometry(0.0105, 0.0018, 12, 64).scale(0.86, 1.25, 1).translate(center, 0, 0.0069),
    );
    bright.push(new T.TorusGeometry(0.009, 0.0009, 12, 64).scale(0.86, 1.25, 1).translate(center, 0, 0.0078));
    const ring = (i: number, r: number, z: number) =>
      v(center + 0.0076 * r * Math.cos((i * Math.PI) / 8), 0.0112 * r * Math.sin((i * Math.PI) / 8), z);
    for (let i = 0; i < 16; i++) {
      const bottom = ring(i, 1, 0.0074),
        next = ring(i + 1, 1, 0.0074);
      const a = ring(i - 0.5, 0.75, 0.0107),
        b = ring(i + 0.5, 0.75, 0.0107);
      const inner = ring(i, 0.4, 0.0121),
        end = ring(i + 1, 0.4, 0.0121);
      cut(bottom, next, b, i % 2 ? 0x911534 : 0x600b2f);
      cut(bottom, b, a, i % 2 ? 0xd8294c : 0x9d0633);
      cut(a, b, inner, i % 2 ? 0x9a0a34 : 0x670a29);
      cut(inner, b, end, i % 2 ? 0xf54867 : 0xc41744);
      cut(inner, end, v(center, 0, 0.0121), 0x8f0b2c);
    }
    for (let i = 0; i < 12; i++) {
      const a = (i * Math.PI) / 6;
      bright.push(
        new T.SphereGeometry(0.00094, 12, 8).translate(
          center + 0.012 * Math.cos(a),
          0.017 * Math.sin(a),
          0.006,
        ),
      );
    }
  }
  const gems = new T.BufferGeometry();
  gems.setAttribute("position", new T.Float32BufferAttribute(cuts, 3));
  gems.setAttribute("color", new T.Float32BufferAttribute(tints, 3));
  gems.computeVertexNormals();
  const ruby = new T.MeshPhysicalMaterial({
    vertexColors: true,
    emissive: 0x2b0008,
    roughness: 0.19,
    metalness: 0.18,
    ior: 1.76,
    clearcoat: 0.75,
    clearcoatRoughness: 0.17,
  });
  for (const [parts, material] of [
    [goldParts, brass],
    [bright, silver],
  ] as const)
    root.add(new T.Mesh(mergeGeometries(parts.map((g) => (g.index ? g.toNonIndexed() : g))), material));
  root.add(new T.Mesh(gems, ruby));
  return root;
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
  const goldLeaf = new T.MeshPhysicalMaterial({
    color: gold, metalness: 0.73, roughness: 0.3, clearcoat: 0.18, clearcoatRoughness: 0.24,
  });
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
  // Shape each part once, then clone before add translates it in place.
  const legProfile = [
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
  ] as const;
  const turnedLeg = new T.LatheGeometry(
    legProfile.map(([r, y]) => new T.Vector2(r * 1.1, yAt(y))),
    64,
  ).toNonIndexed();
  const bead = (r: number, t: number) =>
    new T.TorusGeometry(r * 1.1, t, 10, 48).rotateX(Math.PI / 2).toNonIndexed();
  const beadPair = (r: number) => [bead(r, 0.0025), bead(r, 0.002)] as const;
  const neck = beadPair(0.026);
  const beads = [
    [-0.601, beadPair(0.02)],
    [-0.57, beadPair(0.016)],
    [-0.55, beadPair(0.014)],
    [-0.25, neck],
    [-0.23, neck],
    [-0.194, beadPair(0.036)],
    [-0.157, beadPair(0.043)],
  ] as const;
  const oval = new T.SphereGeometry(0.007, 16, 12).scale(0.89, 2.5, 0.89).toNonIndexed();
  const flutes = Array.from({ length: 16 }, (_, i) => {
    const a = (2 * Math.PI * i) / 16;
    const shaft = new T.CylinderGeometry(0.0018, 0.0011, yAt(-0.26) - yAt(-0.542), 12)
      .rotateX(0.03)
      .rotateY(a)
      .toNonIndexed();
    return { shaft, material: i % 2 ? leg : patina, sin: Math.sin(a), cos: Math.cos(a) };
  });
  for (const [x, z] of [
    [0.043, 0.219],
    [width - 0.043, 0.219],
    [0.046, -1.386 * ratio],
    [0.205, -0.883 * ratio],
    [width - 0.055, -0.125],
  ] as const) {
    add(turnedLeg.clone(), leg, x, 0, z);
    for (const [y, [dark, bright]] of beads) {
      add(dark.clone(), patina, x, yAt(y), z);
      add(bright.clone(), goldLeaf, x, yAt(y) + 0.004, z);
    }
    for (const { shaft, material, sin, cos } of flutes) {
      add(shaft.clone(), material, x + 0.0187 * sin, yAt(-0.401), z + 0.0187 * cos);
      add(oval.clone(), goldLeaf, x + 0.041 * sin, yAt(-0.177), z + 0.041 * cos);
    }
  }
  // A single skin from liner to lip to painted frieze to the stand.
  // The frieze itself is the wall, with no second wall behind it.
  const trim = (material: T.Material, ...profile: [number, number][]) =>
    add(moulding(side, profile), material, 0, 0, 0);
  trim(caseWood, [-0.009, -0.111], [-0.009, 0.051], [-0.011, 0.054], [-0.011, 0.058]);
  // Rolled edges and a recessed fillet share the same stations as
  // the liner. Each finish ends where the next begins, even at the bend.
  trim(goldLeaf, [-0.011, 0.058], [-0.0107, 0.0592], [-0.0098, 0.0599],
    [-0.008, 0.0603], [-0.006, 0.0598], [-0.005, 0.0588]);
  trim(caseWood, [-0.005, 0.0588], [-0.004, 0.0583], [0.006, 0.0583], [0.007, 0.0588]);
  trim(goldLeaf, [0.007, 0.0588], [0.008, 0.0598], [0.01, 0.0603],
    [0.012, 0.06], [0.0134, 0.0593], [0.014, 0.058], [0.014, 0.055], [0.01, 0.052]);
  trim(caseWood, [0.01, 0.052], [0.01, 0.047], [0.012, 0.045]);
  trim(goldLeaf, [0.012, 0.045], [0.012, 0.043], [0.009, 0.042]);
  const fascia = moulding(side, [
    [0.009, 0.042],
    [0.009, -0.101],
  ]);
  const finish = lacquer(true, metal, root.parent);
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
    add(new T.BoxGeometry(0.019, 0.184, 0.003), caseWood, x, -0.0375, -side[0]!.y + 0.0015);
    add(new T.BoxGeometry(0.021, 0.005, 0.004), goldLeaf, x, 0.057, -side[0]!.y + 0.002);
  }
  // Hinge, crown and two bands of gilding on the inner face.
  const lid = new T.Group();
  lid.rotation.z = card.lid_rad ?? 1.015;
  lid.position.y = card.hinge_m ?? 0.069;
  const length = side[1]!.y - side[0]!.y;
  // Both faces terminate at the very same mitres as the rolled edge.
  // The painting is the underside, with no hidden cap behind it.
  const joins = mitresOf(side, true);
  const skin = (offset: number) =>
    new T.ShapeGeometry(
      new T.Shape(side.map((p, i) => p.clone().addScaledVector(joins[i]!, offset))),
    ).rotateX(-Math.PI / 2);
  const shell = new T.Mesh(skin(-0.008).translate(0, 0.014, 0), black);
  shell.castShadow = true;
  const art = skin(-0.014).translate(0, -0.001, 0),
    triangles = art.getIndex()!,
    tex = art.getAttribute("uv");
  for (let i = 0; i < triangles.count; i += 3) {
    const first = triangles.getX(i);
    triangles.setX(i, triangles.getX(i + 2));
    triangles.setX(i + 2, first);
  }
  art.computeVertexNormals();
  for (let i = 0; i < tex.count; i++) tex.setXY(i, (tex.getY(i) - side[0]!.y) / length, tex.getX(i) / width);
  const painting = new T.Mesh(art, lacquer(false, metal, root.parent));
  painting.castShadow = true;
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
  const lower = v(width - 0.002, 0.057, 0.036),
    upper = v(
      0.73 * Math.cos(lid.rotation.z),
      lid.position.y - 0.001 + 0.73 * Math.sin(lid.rotation.z),
      0.036,
    );
  // Turned prop with collars cut into the shaft. The two end points
  // remain on the rim and lid, with no concentric overlay cylinders.
  const half = lower.distanceTo(upper) * 0.5;
  const shaft = new T.Mesh(new T.LatheGeometry([
    [0.009, -half], [0.009, 0.014 - half], [0.012, 0.018 - half],
    [0.012, 0.022 - half], [0.007, 0.029 - half], [0.005, half - 0.032],
    [0.009, half - 0.023], [0.009, half - 0.018], [0.006, half - 0.015], [0.006, half],
  ].map(([x, y]) => new T.Vector2(x, y)), 48), patina);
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
    c.fillStyle = i % 2 ? "#a76c4120" : "#c4815309";
    c.beginPath();
    c.arc(0, 0, 383, 0, Math.PI / 24);
    c.arc(0, 0, 289, Math.PI / 24, 0, true);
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
  dark(0.35, -0.51, 0.85, 1.35, 0.68);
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
    new T.MeshBasicMaterial({ map: finishPainting(b, 8), color: 0xe1c2a9, toneMapped: false, side: T.BackSide }),
  );
  surround.position.set(0.43, floorY + 1.673, -0.51);
  const stage = new T.Group();
  stage.add(surround);
  root.add(stage);
  const floor = new T.Mesh(
    new T.PlaneGeometry(6, 6),
    new T.MeshPhysicalMaterial({
      map: finishPainting(c, 16),
      color: 0xd4b9ac,
      roughness: 0.76,
      specularIntensity: 0.12,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0.43, floorY, -0.51);
  floor.receiveShadow = true;
  stage.add(floor);
  return stage;
}
