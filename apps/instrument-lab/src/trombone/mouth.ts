// The player's right is removed. z=0 is the plane of the cut. The two
// cushions, teeth, jaw and tongue are the common adult wind anatomy.
import * as T from "three";
import { oralFrame } from "../windAnatomy.ts";
import { jawDrop, rimSeal } from "../anatomy/rimSeal.ts";
import { softNormals } from "../anatomy/softNormals.ts";
import { turning, type Profile } from "./turning.ts";
import { clamp } from "./positions.ts";
import { BODY, TIP, type Horn, type Snapshot } from "./take.ts";
import { cupProfile, type Design } from "./model.ts";
import { tint } from "./fields.ts";

const { PI, abs, max } = Math;
// Compression between the incisor and rim and bite above rest are
// illustrative. Use the same bite as the other cupped brass player.
const CHEEK = 7.4, BITE = 3.4;

export function embouchure(h: Design, horn: Horn) {
  const root = new T.Group(), frame = oralFrame(4);
  root.name = "Median section · lip valve";
  frame.root.position.x = -1.2;
  root.add(frame.root);
  const tongue = frame.root.children.at(-1) as T.Mesh;
  frame.root.traverse(o => { if (o instanceof T.Mesh && o !== tongue) softNormals(o.geometry); });
  const smooth = softNormals(tongue.geometry);
  const slit = horn.lips;
  const seal = rimSeal(root, { inside: h.radius(0), outside: 18.04, free: 500 * slit.width_m,
    teeth: CHEEK, sag: 1000 * slit.sag_m, power: slit.power, longSection: true });

  const outline = cupProfile(h), blank = new T.Mesh(turning(outline, 96, PI, PI),
    new T.MeshStandardMaterial({ color: 0xefeae6, roughness: .24, metalness: .91 }));
  blank.castShadow = blank.receiveShadow = true; root.add(blank);
  const metal = new T.MeshStandardMaterial({ color: 0xdfd9cc, metalness: .65, roughness: .4, side: T.DoubleSide });
  function cut(points: Profile, material: T.Material) {
    const face = new T.Shape(points.map(q => new T.Vector2(...q)));
    const mesh = new T.Mesh(new T.ShapeGeometry(face), material);
    mesh.receiveShadow = true;
    root.add(mesh);
    return mesh;
  }
  for (const sign of [-1, 1]) cut(outline.map(([x, r]) => [x, r * sign]), metal);
  const lining = new T.MeshPhysicalMaterial({ side: T.DoubleSide, metalness: .18, roughness: .35, clearcoat: .3 });
  const cone = outline.slice(0, outline.findIndex(q => q[0] < 0));
  const inside = new T.Mesh(turning(cone.map(([x, r]) => [x, r - .02]), 96, PI, PI), lining);
  root.add(inside);
  const chamber = new T.MeshBasicMaterial({ side: T.DoubleSide, toneMapped: false });
  const air = cut([[-2, -9], [2, 0], [-2, 9], [-14, 14], [-42, 21], [-68, 21], [-78, 14],
    [-82, 4], [-83, -12], [-80, -30], [-80, -45], [-73, -51], [-58, -36], [-38, -24], [-13, -14]], chamber);
  air.position.z = -10.6; air.receiveShadow = false;
  // Fade into the cheek towards the back of the throat.
  const points = air.geometry.getAttribute("position");
  const shade = new T.BufferAttribute(new Float32Array(3 * points.count), 3);
  for (let i = 0; i < points.count; i++) {
    const t = .08 + .58 * clamp((90 + points.getX(i)) / 82);
    shade.setXYZ(i, t, t, t);
  }
  air.geometry.setAttribute("color", shade); chamber.vertexColors = true;

  // Mark the stream at the exit. Width there is the physical opening.
  // The downstream fan indicates flow direction and flux, not a CFD field.
  const n = 24, stripe = new T.PlaneGeometry(1, 1, n, 1);
  const rgba = new T.BufferAttribute(new Float32Array(8 * (n + 1)), 4);
  const p = stripe.getAttribute("position");
  stripe.setAttribute("color", rgba);
  const ink = new T.MeshBasicMaterial({ vertexColors: true, transparent: true, side: T.DoubleSide,
    depthWrite: false, toneMapped: false });
  const stream = new T.Mesh(stripe, ink); stream.frustumCulled = false; stream.renderOrder = 3; root.add(stream);
  let gap = NaN, drop = NaN;
  return { root, pose({ body: b, tip: q, metal: alloy }: Snapshot) {
    const blade = b[BODY.blade]!, turn = b[BODY.jaw]!, fall = jawDrop(turn);
    frame.jaw.rotation.z = BITE / 95 - turn;
    if (!(abs(gap - blade) < .004 && abs(drop - fall) < .01)) {
      gap = blade; drop = fall; frame.blade(gap, drop - BITE); smooth();
    }
    const out = q[TIP.out]!, half = q[TIP.gap]!, flux = q[TIP.jet]!;
    seal(out, half, fall, b[BODY.corners]!);
    metal.color.setHex(alloy === "gold" ? 0xf9c16c : 0xdfd9cc);
    blank.material.color.setHex(alloy === "gold" ? 0xffbc57 : 0xefeae6);
    tint(lining.color, q[TIP.cup]! / 4500, false);
    tint(chamber.color, q[TIP.mouth]! / 7200, false);
    stream.visible = half > .002 && abs(flux) > 1;
    if (!stream.visible) return;
    ink.opacity = clamp(abs(flux) / 410);
    const d = flux < 0 ? -1 : 1;
    for (let j = 0; j <= n; j++) {
      const t = j / n, y = max(0, half) + 1.65 * t ** 1.4;
      for (const side of [0, 1]) {
        const i = j + side * (n + 1);
        p.setXYZ(i, out + 22 * t * d, side ? -y : y, .06);
        rgba.setXYZW(i, d < 0 ? .36 : 1, .91, d < 0 ? 1 : .52, (1 - t) ** 1.4);
      }
    }
    p.needsUpdate = rgba.needsUpdate = true;
  } };
}
