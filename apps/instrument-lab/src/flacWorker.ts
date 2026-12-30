import { FlacReader } from "./flac.ts";

// Decodes one recording. Every message is the next piece of the file, null
// follows the last. Answers with the samples as they become known, then with
// the SHA-256 of the file.
export type Heard = {
  error?: string; digest?: string;
  rate: number; length: number; known: number; blocks: Float32Array<ArrayBuffer>[][];
};
const file: Uint8Array<ArrayBuffer>[] = [];
let blocks: Float32Array<ArrayBuffer>[][] = [];
const flac = new FlacReader((samples, count) => {
  const unit = 2 ** (1 - flac.bits);
  blocks.push(samples.map(x => {
    const y = new Float32Array(count);
    for (let i = 0; i < count; i++) y[i] = x[i]! * unit;
    return y;
  }));
});
self.onmessage = async ({ data }: MessageEvent<Uint8Array<ArrayBuffer> | null>) => {
  try {
    if (data) {
      file.push(data);
      flac.push(data);
    } else flac.end();
    const { rate, length, known } = flac;
    if (blocks.length) self.postMessage({ rate, length, known, blocks }, { transfer: blocks.flat().map(x => x.buffer) });
    blocks = [];
    if (data) return;
    const sha = await crypto.subtle.digest("SHA-256", await new Blob(file).arrayBuffer());
    self.postMessage({ digest: Array.from(new Uint8Array(sha), b => b.toString(16).padStart(2, "0")).join("") });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
};
