type Samples = Float32Array | Float64Array;
/** Periodic Hann for a spectrum, symmetric Hann for a finite, tapered record. */
export function hann(size: number, symmetric?: boolean): Float64Array;
/** Only the requested prefix is valid. Copy before the next call to retain it. */
export function realSpectrum(weights: Samples, options?: { recurrence?: boolean; single?: boolean }):
  (samples: Samples, start?: number, bins?: number) => { re: Samples; im: Samples };
