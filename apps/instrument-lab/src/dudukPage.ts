import { FlacReader } from "./flac.ts";

// One page of measurements is two seconds of the solve, laid out by
// tools/duduk.py. It travels packed by tools/duduk-build.mjs and comes back
// byte for byte, so the digests in the manifest are those of the page itself.
export const pageBytes = 2452748;
/** Full scales: the reed tip's, the airway's, the player's. As they are. */
export const scales = [[0, 24], [2008024, 164], [2172188, 560]] as const;
type Table = readonly [at: number, rows: number, columns: number];
/** The reed tip at every sample, 16 bit. Packed as a FLAC of six channels. */
export const tip: Table = [768024, 96000, 6];
/** 32-bit floats, the bore and the outlets. Column by column, then all first
 * bytes, all second bytes and so on. */
export const floats: Table[] = [[24, 2000, 96], [1920024, 2000, 11]];
/** 16-bit steps, the airway and the player. Column by column as differences
 * in time, the sign in the lowest bit, then all low bytes and all high ones. */
export const steps: Table[] = [[2008188, 2000, 41], [2172748, 1000, 140]];

/** A packed page: the length of the FLAC, the FLAC, then everything else in gzip. */
export async function unpackPage(file: ArrayBuffer) {
  const page = new ArrayBuffer(pageBytes), out = new Uint8Array(page);
  const [at, rows, columns] = tip;
  const samples = new Int16Array(page, at, rows * columns);
  const flac = new FlacReader((channels, count, from) => {
    for (let c = 0; c < columns; c++) {
      const x = channels[c]!;
      for (let i = 0, j = from * columns + c; i < count; i++, j += columns) samples[j] = x[i]!;
    }
  });
  const length = new DataView(file).getUint32(0, true);
  flac.push(new Uint8Array(file, 4, length));
  flac.end();
  if (flac.channels !== columns || flac.bits !== 16 || flac.length !== rows) throw Error("Invalid probe page");

  const zipped = new Blob([new Uint8Array(file, 4 + length)]).stream().pipeThrough(new DecompressionStream("gzip"));
  const rest = new Uint8Array(await new Response(zipped).arrayBuffer());
  if (rest.length !== pageBytes - 2 * rows * columns) throw Error("Invalid probe page");
  let p = 0;
  for (const [start, size] of scales) {
    out.set(rest.subarray(p, p + size), start);
    p += size;
  }
  for (const [start, height, width] of floats) {
    const n = height * width;
    for (let c = 0; c < width; c++)
      for (let r = 0, to = start + 4 * c; r < height; r++, p++, to += 4 * width)
        for (let k = 0; k < 4; k++) out[to + k] = rest[p + k * n]!;
    p += 3 * n;
  }
  for (const [start, height, width] of steps) {
    const n = height * width, values = new Int16Array(page, start, n);
    for (let c = 0; c < width; c++)
      for (let r = 0, x = 0; r < height; r++, p++) {
        const folded = rest[p]! | (rest[p + n]! << 8);
        values[r * width + c] = x += (folded >>> 1) ^ -(folded & 1);
      }
    p += n;
  }
  return page;
}
