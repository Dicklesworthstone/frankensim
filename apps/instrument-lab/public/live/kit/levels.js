// A common peak pressure range (140 dB re 20 µPa) leaves headroom for
// simultaneous impacts. Preserve the relative levels of the pressure probes,
// including changes with geometry, discretization, gas and material.
export const PRESSURE_FULL_SCALE_PA = 200;

/** Linear device conversion in full-scale units per pascal. Hosts may set an explicit sensitivity. */
export function pressureGain(sensitivity = 1 / PRESSURE_FULL_SCALE_PA) {
  if (!Number.isFinite(sensitivity) || sensitivity < 0) {
    throw new RangeError('Receiver sensitivity must be finite and nonnegative [FS/Pa].');
  }
  return sensitivity;
}

// Monitor controls belong to playback. Never apply these corrections to
// pressure comparisons, solver state, material parameters or event velocities.
export const PEAK_CEILING = 0.55;

/** Log interpolation of the monitor's measured pressure at the selected resolution. */
export function levelAt(rows, scale) {
  const keys = Object.keys(rows).map(Number).filter((s) => Number.isFinite(s) && rows[s]).sort((a, b) => a - b);
  if (!keys.length || !Number.isFinite(scale)) return null;
  if (rows[scale]) return rows[scale];
  if (scale <= keys[0]) return rows[keys[0]];
  if (scale >= keys[keys.length - 1]) return rows[keys[keys.length - 1]];
  let i = 1;
  while (keys[i] < scale) i++;
  const lo = rows[keys[i - 1]], hi = rows[keys[i]], t = (scale - keys[i - 1]) / (keys[i] - keys[i - 1]);
  const mix = (a, b) => Math.exp((1 - t) * Math.log(a) + t * Math.log(b));
  return { level: mix(lo.level, hi.level), peak: mix(lo.peak, hi.peak) };
}

/** Constant playback factor, computed once for an explicitly mixed channel. */
export function levelFix(table, piece, scale, gain) {
  const rows = table?.pieces?.[piece];
  if (!rows || table.refused?.[piece]?.[scale] !== undefined) return 1;
  const ref = rows[table.reference], at = levelAt(rows, scale);
  if (!ref || !at || !Number.isFinite(ref.level) || !(ref.level > 0)
    || !Number.isFinite(at.level) || !(at.level > 0)) return 1;
  const room = Number.isFinite(gain) && gain > 0 && Number.isFinite(at.peak) && at.peak > 0
    ? PEAK_CEILING / (gain * at.peak) : Infinity;
  return Math.min(ref.level / at.level, room);
}

// The wire preload ramp can finish while the head is still moving. Start
// diagnostics and playback from the same unstruck state. Use Live's own
// sleep decision and its 8.4 s snare test horizon at 48 kHz.
/** Return the settled snare, freeing the unpublished candidate on refusal. */
export function settleSnare(p) {
  try {
    for (let frames = 0; !p.asleep(); frames += 128) {
      if (frames >= 8.4 * 48000) throw new Error('Snare wire preload did not settle within 8.4 s.');
      if (!p.render(128, 1).every(Number.isFinite) || !Number.isFinite(p.kinetic())) {
        throw new Error('Snare wire preload produced nonfinite pressure or kinetic energy.');
      }
    }
    return p;
  } catch (e) {
    p.free();
    throw e;
  }
}
