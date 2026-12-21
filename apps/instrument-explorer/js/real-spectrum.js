// Shared by the static viewer and the lab. A read-only observation of uniformly
// sampled real data, e.g. pressure, force, accelerometer or voltage measurements.
// Bins are complex DFT coefficients, unscaled. Calibration and units are the
// caller's, including whether a finite impulse or a steady signal is measured.
export function hann(size, symmetric = false) {
  const period = symmetric ? size - 1 : size;
  return Float64Array.from({ length: size }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / period));
}

/** Prepare once per window. The next synchronous observation reuses both arrays.
 *  Samples beyond either end are zero. No periodic wrapping at a record boundary.
 *  Two arithmetic choices preserve prior controls. Table roots evaluate sin/cos
 *  at each phase. The recurrence advances by one complex rotation per phase.
 */
export function realSpectrum(weights, { recurrence = false, single = false } = {}) {
  const n = weights.length;
  if (n < 2 || n > 0x40000000 || (n & (n - 1)) || !weights.every(Number.isFinite)) {
    throw new RangeError('Expected a finite, power-of-two analysis window');
  }
  const order = new Uint32Array(n);
  for (let i = 1; i < n; i++) order[i] = (order[i >> 1] >> 1) | ((i & 1) * (n >> 1));
  const cos = new Float64Array(n), sin = new Float64Array(n);
  for (let half = 1; half < n; half *= 2) {
    const phase = -Math.PI / half;
    const c = Math.cos(phase), s = Math.sin(phase);
    let x = 1, y = 0;
    for (let j = 0; j < half; j++) {
      cos[half + j] = recurrence ? x : Math.cos(phase * j);
      sin[half + j] = recurrence ? y : Math.sin(phase * j);
      if (recurrence) {
        const next = x * c - y * s;
        y = x * s + y * c;
        x = next;
      }
    }
  }
  const BufferType = single ? Float32Array : Float64Array;
  const re = new BufferType(n), im = new BufferType(n);
  const result = { re, im };
  return (samples, start = 0, bins = n / 2) => {
    if (!Number.isSafeInteger(start) || !Number.isInteger(bins) || bins < 1 || bins > n / 2 + 1) {
      throw new RangeError('Expected a sample index and a positive-frequency bin count');
    }
    im.fill(0);
    for (let i = 0; i < n; i++) re[order[i]] = (samples[start + i] ?? 0) * weights[i];
    for (let half = 1; half < n; half *= 2) {
      // An output b reads only pairs j = b mod half at this stage.
      // All subsequent offsets are multiples of half.
      const limit = Math.min(half, bins);
      for (let j = 0; j < limit; j++) {
        const c = cos[half + j], s = sin[half + j];
        for (let a = j; a < n; a += 2 * half) {
          const b = a + half;
          const x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
          re[b] = re[a] - x;
          im[b] = im[a] - y;
          re[a] += x;
          im[a] += y;
        }
      }
    }
    return result;
  };
}
