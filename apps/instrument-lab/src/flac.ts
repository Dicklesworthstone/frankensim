/** Decodes a FLAC stream handed over in pieces of any size. */
export class FlacReader {
  rate = 0;
  channels = 0;
  bits = 0;
  /** Frames in the file and frames decoded so far. */
  length = 0;
  known = 0;
  private data = new Uint8Array(1 << 16);
  private held = 0;
  private largest = 0;
  // Bit cursor. The top `have` bits of `word` are the next bits of the stream.
  private at = 0;
  private word = 0;
  private have = 0;
  private work: Int32Array[] = [];
  private put: (samples: Int32Array[], count: number, at: number) => void;
  constructor(put: (samples: Int32Array[], count: number, at: number) => void) { this.put = put; }

  push(bytes: Uint8Array) {
    if (this.held + bytes.length > this.data.length) {
      const grown = new Uint8Array(Math.max(2 * this.data.length, this.held + bytes.length));
      grown.set(this.data.subarray(0, this.held));
      this.data = grown;
    }
    this.data.set(bytes, this.held);
    this.held += bytes.length;
    let used = 0;
    if (!this.rate) {
      used = this.header();
      if (!used) return;
    }
    // A frame is complete once the largest frame of this file would be.
    while (this.known < this.length && this.held - used >= this.largest) used = this.frame(used);
    this.drop(used);
  }
  /** The last frames are shorter than the largest one. */
  end() {
    let used = 0;
    if (!this.rate) throw Error("Incomplete recording");
    while (this.known < this.length) used = this.frame(used);
    this.drop(used);
  }
  private drop(used: number) {
    if (!used) return;
    this.data.copyWithin(0, used, this.held);
    this.held -= used;
  }

  // The metadata blocks. Zero until all of them are here.
  private header() {
    const d = this.data;
    if (this.held < 42) return 0;
    if (d[0] !== 0x66 || d[1] !== 0x4c || d[2] !== 0x61 || d[3] !== 0x43 || d[4]! & 127)
      throw Error("Not a FLAC recording");
    let at = 4;
    for (;;) {
      if (at + 4 > this.held) return 0;
      const final = d[at]! & 128;
      at += 4 + (d[at + 1]! << 16) + (d[at + 2]! << 8) + d[at + 3]!;
      if (final) break;
    }
    if (at > this.held) return 0;
    const block = (d[10]! << 8) + d[11]!;
    this.channels = ((d[20]! >> 1) & 7) + 1;
    this.bits = ((d[20]! & 1) << 4) + (d[21]! >> 4) + 1;
    this.length = (d[21]! & 15) * 2 ** 32 + (((d[22]! << 24) | (d[23]! << 16) | (d[24]! << 8) | d[25]!) >>> 0);
    this.largest = (d[15]! << 16) + (d[16]! << 8) + d[17]!;
    if (!this.length || !this.largest || this.bits > 24) throw Error("Unsupported FLAC recording");
    this.work = Array.from({ length: this.channels }, () => new Int32Array(block));
    this.rate = (d[18]! << 12) + (d[19]! << 4) + (d[20]! >> 4);
    return at;
  }

  private fill() {
    while (this.have <= 24) {
      this.word |= (this.at < this.held ? this.data[this.at]! : 0) << (24 - this.have);
      this.at++;
      this.have += 8;
    }
  }
  private take(n: number): number {
    if (!n) return 0;
    if (n > 24) return this.take(n - 16) * 65536 + this.take(16);
    this.fill();
    const v = this.word >>> (32 - n);
    this.word <<= n;
    this.have -= n;
    return v;
  }
  private signed(n: number) {
    const v = this.take(n);
    return v >= 2 ** (n - 1) ? v - 2 ** n : v;
  }
  private zeros() {
    let n = 0;
    for (;;) {
      this.fill();
      const z = Math.clz32(this.word);
      if (z < this.have) {
        this.word = this.word << z << 1;
        this.have -= z + 1;
        return n + z;
      }
      n += this.have;
      this.word = this.have = 0;
      if (this.at > this.held) throw Error("Damaged recording");
    }
  }

  private frame(from: number) {
    this.at = from;
    this.word = this.have = 0;
    const sync = this.take(16);
    if (sync >> 1 !== 0x7ffc) throw Error("Damaged recording");
    const size = this.take(4), rate = this.take(4), assignment = this.take(4), depth = this.take(4);
    // The frame number, coded like UTF-8. Frames are decoded in order.
    for (let first = this.take(8), more = first < 192 ? 0 : Math.clz32(~(first << 24)) - 1; more > 0; more--) this.take(8);
    const count = size === 1 ? 192 : size === 6 ? this.take(8) + 1 : size === 7 ? this.take(16) + 1 :
      size < 6 ? 576 << (size - 2) : 256 << (size - 8);
    if (rate > 11) this.take(rate === 12 ? 8 : 16);
    this.take(8);
    const bits = [0, 8, 12, 0, 16, 20, 24, 0][depth >> 1]! || this.bits;
    const channels = assignment < 8 ? assignment + 1 : 2;
    if (!size || assignment > 10 || channels !== this.channels || bits !== this.bits || count > this.work[0]!.length)
      throw Error("Damaged recording");
    // Side carries one more bit than the channel it replaces.
    const side = assignment === 9 ? 0 : assignment > 7 ? 1 : -1;
    for (let c = 0; c < channels; c++) this.subframe(this.work[c]!, count, bits + (c === side ? 1 : 0));
    const [a, b] = this.work as [Int32Array, Int32Array];
    if (assignment === 8) for (let i = 0; i < count; i++) b[i] = a[i]! - b[i]!;
    if (assignment === 9) for (let i = 0; i < count; i++) a[i]! += b[i]!;
    if (assignment === 10) for (let i = 0; i < count; i++) {
      const mid = (a[i]! << 1) | (b[i]! & 1), s = b[i]!;
      a[i] = (mid + s) >> 1;
      b[i] = (mid - s) >> 1;
    }
    const end = this.at - (this.have >> 3), d = this.data;
    if (end + 2 > this.held) throw Error("Incomplete recording");
    let crc = 0;
    for (let i = from; i < end; i++) crc = ((crc << 8) & 0xffff) ^ remainders[(crc >> 8) ^ d[i]!]!;
    if (crc !== (d[end]! << 8) + d[end + 1]!) throw Error("Damaged recording");
    this.put(this.work, Math.min(count, this.length - this.known), this.known);
    this.known += count;
    return end + 2;
  }

  private subframe(x: Int32Array, count: number, bits: number) {
    const type = this.take(7);
    let wasted = 0;
    if (this.take(1)) bits -= wasted = this.zeros() + 1;
    if (type === 0) x.fill(this.signed(bits), 0, count);
    else if (type === 1) for (let i = 0; i < count; i++) x[i] = this.signed(bits);
    else if (type >= 8 && type <= 12) {
      const order = type - 8;
      for (let i = 0; i < order; i++) x[i] = this.signed(bits);
      this.residual(x, count, order);
      for (let i = order; i < count; i++)
        x[i]! += order === 1 ? x[i - 1]! : order === 2 ? 2 * x[i - 1]! - x[i - 2]! :
          order === 3 ? 3 * (x[i - 1]! - x[i - 2]!) + x[i - 3]! :
          order === 4 ? 4 * (x[i - 1]! + x[i - 3]!) - 6 * x[i - 2]! - x[i - 4]! : 0;
    } else if (type >= 32 && type < 64) {
      const order = type - 31;
      for (let i = 0; i < order; i++) x[i] = this.signed(bits);
      const precision = this.take(4) + 1, shift = this.signed(5), k = new Float64Array(order);
      if (precision > 15 || shift < 0) throw Error("Damaged recording");
      for (let j = 0; j < order; j++) k[j] = this.signed(precision);
      this.residual(x, count, order);
      // The sums can pass 32 bits. Doubles hold them exactly.
      const scale = 2 ** -shift;
      for (let i = order; i < count; i++) {
        let sum = 0;
        for (let j = 0; j < order; j++) sum += k[j]! * x[i - 1 - j]!;
        x[i]! += Math.floor(sum * scale);
      }
    } else throw Error("Damaged recording");
    if (wasted) for (let i = 0; i < count; i++) x[i]! <<= wasted;
  }

  // Rice codes in partitions, each with its own parameter.
  private residual(x: Int32Array, count: number, order: number) {
    const method = this.take(2), width = method ? 5 : 4, parts = 1 << this.take(4);
    if (method > 1 || count % parts) throw Error("Damaged recording");
    let i = order;
    for (let p = 1; p <= parts; p++) {
      const end = (count / parts) * p, k = this.take(width);
      if (k === (method ? 31 : 15)) {
        const raw = this.take(5);
        for (; i < end; i++) x[i] = raw ? this.signed(raw) : 0;
      } else for (; i < end; i++) {
        const high = this.zeros(), v = high * 2 ** k + this.take(k);
        x[i] = v % 2 ? -(v + 1) / 2 : v / 2;
      }
    }
  }
}
const remainders = Uint16Array.from({ length: 256 }, (_, i) => {
  let r = i << 8;
  for (let j = 0; j < 8; j++) r = r & 0x8000 ? (r << 1) ^ 0x8005 : r << 1;
  return r;
});
