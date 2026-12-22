import type { Take } from "./harpsichord";

// The packet is shared by the worklet and the offline composition kernel.
export const offsets: Record<string, [number, number]> = {
  "spruce-sitka": [0, 95980],
  "cedar-western-red": [95980, 95980],
  "gold-14k-px0314": [191960, 95848],
};

// The bridge changes both the bending modes and the moment arm of each
// wire. Older catalogs use the original board, including in live play.
export function boardVariant({ card, arm }: Take) {
  if (card.section_m) {
    if (card.section_m[0] === 0.0035 && card.section_m[1] === 0.0025 &&
      card.bridge_height_m === 0.01825 && card.bridge_width_m === 0.01125) return arm ? "Coupled" : "Planed";
    throw Error("No live modes for this board thickness.");
  }
  if (card.bridge_height_m === 0.012 && card.bridge_width_m === 0.011) return "Live";
  if (card.bridge_height_m === 0.01825 && card.bridge_width_m === 0.01125) return "Tall";
  throw Error("No live board for this bridge.");
}

export function construction(data: ArrayBuffer, take: Take) {
  const card = take.card;
  const geometry = new Float64Array(
    take.wires.flatMap((w) => [
      w.length,
      w.mu,
      w.ei,
      w.tension,
      w.pluck,
      w.diameter,
      w.overlap,
      w.lift,
      w.clearance,
      card.leaf_length_m,
      card.leaf_width_m,
      w.thickness,
      card.leaf_e,
    ]),
  );
  if (geometry.length !== 112 * 13 || !geometry.every(Number.isFinite))
    throw Error("This construction is missing live wire data.");
  if (!take.arm) {
    const offset = offsets[take.wood];
    if (!offset) throw Error("No bridge table for this material.");
    const [start, count] = offset;
    return { geometry, ports: new Float32Array(data, 4 * start, count), stop: 0 };
  }
  // The number of modes below the cutoff changes with the material.
  // Each construction has a two-word header with both section lengths.
  const sizes = new Uint32Array(data);
  let start = 0;
  for (const [wood, [, expected]] of Object.entries(offsets)) {
    const count = sizes[start++],
      stop = sizes[start++];
    if (count !== expected || !stop || stop % 118 || stop > 127 * 118 || start + count + stop > sizes.length) break;
    if (wood === take.wood) return { geometry, ports: new Float32Array(data, 4 * start, count + stop), stop };
    start += count + stop;
  }
  throw Error("Missing bridge or stop modes for this construction.");
}

/** Fixed-support score commands. A zero velocity means release. The smallest
 * positive command below leaves the 38 ms cam duration unchanged in f64. */
export function scoreCommands(take: Take) {
  if (take.levers || take.arm || take.rate !== 48000)
    throw Error("This renderer needs the fixed-support, cam-operated score at 48 kHz.");
  return take.events
    .flatMap(({ key, on, off, rise }) => {
      const start = Math.round(on * take.rate),
        end = Math.round(off * take.rate);
      if (!(
        Number.isInteger(key) &&
        key >= 36 &&
        key < 92 &&
        rise >= 0.016 - 1e-12 &&
        rise <= 0.038 + 1e-12 &&
        start >= 0 &&
        end > start &&
        end <= Math.round(take.seconds * take.rate)
      ))
        throw Error("A stroke lies outside the cam or score range.");
      const velocity = Math.min(1, Math.max(Number.EPSILON / 2, (0.038 - rise) / 0.022));
      return [
        { frame: start, key, velocity },
        { frame: end, key, velocity: 0 },
      ];
    })
    .sort((a, b) => a.frame - b.frame || a.velocity - b.velocity);
}
