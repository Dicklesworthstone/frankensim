import pad from "../../../data/anatomy/human/flexion_pad.json" with { type: "json" };

export const fingerPorts=[5,7,10,12,14,16,21,20,2] as const;

// Quasi-static normal balance on the rest. Project the weight of a
// 690 g wooden instrument held at 45° onto the key axis. Eight presses
// add to that load, the opposing left thumb takes some of it. The grip
// supplies the balancing couple. No strap or reaction at the mouth.
export function thumbRest(row: Float32Array, offset = 0) {
  let normal = 0.690 * 9.80665 * Math.SQRT1_2;
  for (let i = 0; i < 9; i++) normal += (i === 8 ? -1 : 1) * row[offset + 5*i + 2]!;
  const force = Math.max(0, normal);
  // Fully relaxed fs_biomech::flexion pad. Invert F = k d + c d³
  // with the triple-angle identity, including the unloaded limit.
  const k = pad[0]!, c = pad[2]!, r = Math.sqrt(k / (3*c));
  const depth = 2*r * Math.sinh(Math.asinh(3*force / (2*r*k)) / 3);
  return { force, depth };
}
