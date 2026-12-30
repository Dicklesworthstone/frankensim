import { FlacReader } from "./flac.ts";

// The layout of one page of the take, in floats. All offsets refer to one
// second of a single solve. There are two coincident display frames in every
// microscope aperture.
export const rate = 48000,
  width = 132,
  traceCount = 240,
  quarter = 253 * width;
export const aperture = 1 + 6 * 48;
// Each decoded page contains the selected seat only. For a mono
// receiver the second channel is unused. Probe offsets stay constant.
export const channels = 2;
export const stride = channels * rate + 4 * quarter + 3000 + 4 * aperture;

export type Files = {
  fields: ArrayBuffer;
  audio: ArrayBuffer;
  seconds: number;
  /** Body readings beside every acoustic row, zero for a take without them. */
  contacts: number;
  /** Pressure at digital full scale, one for each channel of the seat. */
  fullScale: number[];
};
/** The two files of a page back into the numbers they were made from. */
export function readPage({ fields, audio, seconds, contacts, fullScale }: Files) {
  const values = new Float32Array(seconds * stride);
  const reader = new FlacReader((samples, count, at) => {
    fullScale.forEach((full, ch) => {
      const from = samples[ch]!, scale = full / 32768;
      for (let i = 0; i < count; i++) {
        const t = at + i, s = Math.floor(t / rate);
        values[s * stride + ch * rate + t - s * rate] = from[i]! * scale;
      }
    });
  });
  reader.push(new Uint8Array(audio));
  reader.end();
  if (reader.channels !== fullScale.length || reader.bits !== 16 || reader.rate !== rate || reader.length !== seconds * rate)
    throw Error("Damaged performance data");

  // The inverse of measurements() in tools/build-oboe.mjs. A step is a 32767th
  // of the column's largest value on this page. The steps come as differences
  // in time, those of the 64 taps along the bore also against their neighbour.
  const perSecond = 4 * 253, ledger = 3000 + 4 * aperture;
  const rows = seconds * perSecond, columns = width + contacts, n = rows * columns;
  const bytes = new Uint8Array(fields), tail = 4 * columns + 2 * n, words = seconds * ledger;
  if (bytes.length !== tail + 4 * words) throw Error("Damaged performance data");
  const largest = new Float32Array(fields, 0, columns);
  const body = new Float32Array(rows * contacts);
  let near = new Int16Array(rows), here = new Int16Array(rows), j = 4 * columns;
  for (let c = 0; c < columns; c++) {
    const top = largest[c]!, field = c < width, along = c > 51 && c < 115;
    if (!Number.isFinite(top)) throw Error("Invalid reading");
    const to = field ? values : body, across = field ? width : contacts;
    let at = field ? channels * rate + c : c - width, step = 0;
    for (let r = 0; r < rows; r++, j++, at += across) {
      const folded = bytes[j]! | (bytes[n + j]! << 8);
      step += (folded >>> 1) ^ -(folded & 1);
      here[r] = along ? step + near[r]! : step;
      to[at] = (here[r]! * top) / 32767;
      if (field && r % perSecond === perSecond - 1) at += stride - perSecond * width;
    }
    [near, here] = [here, near];
  }
  const out = new Uint8Array(values.buffer);
  for (let s = 0, i = tail; s < seconds; s++) {
    const from = 4 * (s * stride + channels * rate + 4 * quarter);
    for (let b = from; b < from + 4 * ledger; b += 4, i++)
      for (let k = 0; k < 4; k++) out[b + k] = bytes[i + k * words]!;
  }
  return { values, body };
}
