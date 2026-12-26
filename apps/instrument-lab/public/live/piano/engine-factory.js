// Shared by standalone and scheduled-lane playback, including their timing probes.
// This chooses an existing WASM constructor, never a JavaScript audio resampler.
import { gasSourcePacket } from '../gas-sources.js';

// The embedded bank selector must never replace a prepared instrument.
export function hasPreparation(options) {
  return ['scaleCsv', 'stretchTuning', 'gas', 'gasSources', 'stringMaterials',
    'stringStretching', 'damperSpecification', 'plainSteelWaves'].some(k => options[k] !== undefined);
}

// Rust reads the board format. Preserve the visible bytes of typed-array subviews.
export function suppliedBoard(options) {
  if (options.boardBytes === undefined) return null;
  if (options.boardCoordinates !== undefined && options.boardCoordinates !== 0) {
    throw new RangeError('boardBytes supplies the complete board; omit boardCoordinates or use 0');
  }
  const bytes = options.boardBytes instanceof ArrayBuffer ? new Uint8Array(options.boardBytes) : options.boardBytes;
  if (!(bytes instanceof Uint8Array) || !(bytes.buffer instanceof ArrayBuffer)
      || !bytes.byteLength || bytes.byteLength > 64 * 1024 * 1024) {
    throw new RangeError('boardBytes must be a nonempty board file of at most 64 MiB');
  }
  return bytes;
}

/** The controller effort whose press throws the hammer at this speed [m/s], for an engine that has
 * no strikeKey. It is that engine's own finger and lever solved forwards and read back: with the
 * middle finger on C4, 39 mm behind the front edge, 0.74, 1.43, 2.49, 3.92 and 5.71 m/s come from
 * efforts 0.05, 0.5, 1.3, 2.6 and 4.5. A finger that lands nearer the balance rail, 246 mm behind
 * the edge, turns the key faster in proportion. From 1.3 to 4 m/s, nine of ten presses over all
 * keys and fingers come within 13 % (1.2 dB) of the wanted speed. The scale ends near 0.65 m/s. */
export function effortForHammer(hammerMS, stationMm = 39) {
  const wanted = (hammerMS * (246 - stationMm)) / (246 - 39);
  const commanded = 0.034 + (0.0404 + 0.00415 * wanted) * wanted;
  return Math.max(0.001, Math.min(4.5, (4.5 * (100 * commanded - 6.25)) / 33.75));
}

export function createPianoEngine(Engine, sampleRate, options = {}, bytes = null) {
  bytes = suppliedBoard(options) ?? bytes;
  const substeps = options.substeps === undefined ? 1 : Number(options.substeps);
  if (![1, 2, 4].includes(substeps) || !Number.isInteger(sampleRate)
      || sampleRate < 8000 || sampleRate * substeps > 192000) {
    throw new RangeError('piano substeps must be 1, 2 or 4 with a mechanical rate at most 192000 Hz');
  }
  // Constructor budgets cross an unsigned WASM boundary; zero keeps the engine
  // default, but negative/fractional/nonfinite values must not wrap or truncate.
  const budget = (value, name) => {
    const n = value === undefined ? 0 : Number(value);
    if (!Number.isInteger(n) || n < 0 || n > 0xffffffff) {
      throw new RangeError(`${name} must be a nonnegative 32-bit integer`);
    }
    return n;
  };
  const limits = [budget(options.courseModeBudget, 'courseModeBudget'),
    budget(options.maxDynamicModes, 'maxDynamicModes'), Number(options.fullScalePa) || 0];
  const coords = Number(options.boardCoordinates) || 0;
  if (options.receiversM !== undefined) {
    const { receiversM, scaleCsv, publishedFelt, voicedFelt, damperSpecification, ...rest } = options;
    if (substeps !== 1 || hasPreparation(rest))
      throw new RangeError('paired piano output needs a single-rate board and standard atmosphere and materials');
    if (!Array.isArray(receiversM) || receiversM.length !== 6 ||
        !Array.from(receiversM).every(Number.isFinite) ||
        (publishedFelt !== undefined && typeof publishedFelt !== 'boolean') ||
        (voicedFelt !== undefined && typeof voicedFelt !== 'boolean') ||
        (damperSpecification !== undefined && typeof damperSpecification !== 'string'))
      throw new TypeError('expected two receiver positions in metres, optional felt switches and damper text');
    // An older binary would ignore the last two arguments without a word.
    if ((voicedFelt || damperSpecification !== undefined) &&
        (typeof Engine.supportsVoicedFelt !== 'function' || !Engine.supportsVoicedFelt()))
      throw new Error('voicedFelt and damperSpecification need a newer piano WASM for paired output');
    if (scaleCsv !== undefined && (typeof scaleCsv !== 'string' || !scaleCsv.trim()
        || new TextEncoder().encode(scaleCsv).length > 256 * 1024))
      throw new RangeError('scaleCsv requires nonempty text of at most 256 KiB');
    const band = options.silentBankHz === undefined ? 600 : options.silentBankHz;
    if (!Number.isFinite(band) || band < 0 || band > 600)
      throw new RangeError('silentBankHz must be in [0, 600] Hz');
    if (!bytes && (!Number.isInteger(coords) || coords < 0 || (coords > 16 && coords !== 32)))
      throw new RangeError('paired receivers require an admitted board');
    if (typeof Engine.spaced !== 'function')
      throw new Error('the selected piano WASM does not support two receivers');
    const engine = Engine.spaced(sampleRate, bytes ?? new Uint8Array(), bytes || coords === 32 ? 0 : coords,
      ...limits, band, new Float64Array(receiversM), publishedFelt ?? false, scaleCsv ?? '',
      voicedFelt ?? false, damperSpecification);
    const field = options.fieldBytes;
    if (field !== undefined) {
      try {
        if (!bytes || !(field instanceof ArrayBuffer) || field.byteLength < 48 ||
            new TextDecoder().decode(new Uint8Array(field, 0, 8)) !== 'FSFIELD1')
          throw new TypeError('enclosed pressure needs a board and a prepared modal field');
        const header = new DataView(field);
        const modes = header.getUint32(8, true), frames = header.getUint32(12, true);
        const offset = 48 + 8 * (9 + modes);
        if (modes < 1 || modes > 128 || frames * modes * 2 > 6000000 ||
            field.byteLength !== offset + 8 * modes * frames)
          throw new RangeError('field exceeds the live budget or has the wrong shape');
        engine.enclose(new Float64Array(field, 48, 9 + modes), new Float32Array(field, offset));
      } catch (error) {
        engine.free();
        throw error;
      }
    }
    return engine;
  }
  if (options.fieldBytes !== undefined)
    throw new RangeError('fieldBytes requires paired receivers');
  if (options.publishedFelt !== undefined)
    throw new RangeError('publishedFelt requires the paired receiver constructor');
  if (options.voicedFelt !== undefined)
    throw new RangeError('voicedFelt requires the paired receiver constructor');
  if (options.silentBankHz !== undefined) {
    const hz = options.silentBankHz;
    if (!Number.isFinite(hz) || hz < 0 || hz > 600) {
      throw new RangeError('silentBankHz must be in [0, 600] Hz');
    }
    const prefix = options.boardCoordinates === undefined ? 0 : options.boardCoordinates;
    if (bytes || !Number.isInteger(prefix) || prefix < 0 || (prefix > 16 && prefix !== 32)
        || hasPreparation(options)) {
      throw new RangeError('silentBankHz requires the unmodified embedded piano');
    }
    if (typeof Engine.embedded !== 'function') {
      throw new Error('silentBankHz requires rebuilding the piano WASM with embedded bank selection');
    }
    return Engine.embedded(sampleRate, prefix === 32 ? 0 : prefix, ...limits, substeps, hz);
  }
  const specifications = [];
  let stringStretching = options.stringStretching;
  if (options.plainSteelWaves !== undefined) {
    if (typeof options.plainSteelWaves !== 'boolean') {
      throw new TypeError('plainSteelWaves must be a boolean');
    }
    if (options.plainSteelWaves && stringStretching !== undefined) {
      throw new RangeError('plainSteelWaves and stringStretching cannot both be supplied');
    }
    if (options.plainSteelWaves) {
      if (typeof Engine.supportsStringStretching !== 'function' || Engine.supportsStringStretching() !== true
          || typeof Engine.plainSteelWavesSpec !== 'function') {
        throw new Error('selected plain-steel longitudinal waves require rebuilding the piano WASM with plainSteelWavesSpec support');
      }
      stringStretching = Engine.plainSteelWavesSpec();
    }
  }
  if (stringStretching !== undefined) {
    if (typeof stringStretching !== 'string' || !stringStretching.trim()
        || new TextEncoder().encode(stringStretching).length > 64 * 1024) {
      throw new RangeError('stringStretching must be nonempty reference specification text of at most 64 KiB');
    }
    if (typeof Engine.supportsStringStretching !== 'function' || Engine.supportsStringStretching() !== true) {
      throw new Error('selected nonlinear strings require rebuilding the piano WASM with stringStretching support');
    }
    specifications.push(stringStretching);
  }
  if (options.damperSpecification !== undefined) {
    if (typeof options.damperSpecification !== 'string' || !options.damperSpecification.trim()
        || new TextEncoder().encode(options.damperSpecification).length > 1024 * 1024) {
      throw new RangeError('damperSpecification must be nonempty reference specification text of at most 1 MiB');
    }
    if (typeof Engine.supportsDamperSpecification !== 'function' || Engine.supportsDamperSpecification() !== true) {
      throw new Error('selected per-key dampers require rebuilding the piano WASM with damperSpecification support');
    }
    // Keep the earlier optional stretching argument in its original ABI slot.
    if (!specifications.length) specifications.push(undefined);
    specifications.push(options.damperSpecification);
  }
  if (options.scaleCsv !== undefined || options.stretchTuning !== undefined || options.gas !== undefined
      || options.stringMaterials !== undefined || options.gasSources !== undefined || specifications.length) {
    let scale = '';
    if (options.scaleCsv !== undefined) {
      if (typeof options.scaleCsv !== 'string' || !options.scaleCsv.trim()
          || new TextEncoder().encode(options.scaleCsv).length > 256 * 1024) {
        throw new RangeError('scaleCsv must be nonempty physical SI CSV text of at most 256 KiB');
      }
      scale = options.scaleCsv;
    }
    const tuning = tuningValues(options.stretchTuning);
    if (options.gas !== undefined) {
      if (typeof options.gas !== 'string' || !options.gas.trim()
          || new TextEncoder().encode(options.gas).length > 8192) {
        throw new RangeError('gas must be a nonempty material atmosphere declaration of at most 8 KiB');
      }
    }
    const sources = gasSourcePacket(options.gas, options.gasSources);
    if (options.stringMaterials !== undefined) {
      const materials = stringMaterialValues(options.stringMaterials);
      const method = sources ? 'withStringMaterialsAndGasSources' : 'withStringMaterials';
      if (typeof Engine[method] !== 'function') {
        throw new Error(`selected string materials require rebuilding the piano WASM with ${method} support`);
      }
      return Engine[method](sampleRate, bytes ?? new Uint8Array(),
        bytes ? 0 : (coords > 16 ? 0 : coords), ...limits, substeps, scale, tuning,
        options.gas ?? '293.15 101325 0', ...materials, ...(sources ?? []), ...specifications);
    }
    if (sources) {
      if (typeof Engine.withGasSources !== 'function') {
        throw new Error('selected atmosphere sources require rebuilding the piano WASM with withGasSources support');
      }
      return Engine.withGasSources(sampleRate, bytes ?? new Uint8Array(),
        bytes ? 0 : (coords > 16 ? 0 : coords), ...limits, substeps, scale, tuning,
        options.gas, ...sources, ...specifications);
    }
    if (options.gas !== undefined) {
      if (typeof Engine.withAtmosphere !== 'function') {
        throw new Error('selected atmosphere requires rebuilding the piano WASM with withAtmosphere support');
      }
      return Engine.withAtmosphere(sampleRate, bytes ?? new Uint8Array(),
        bytes ? 0 : (coords > 16 ? 0 : coords), ...limits, substeps, scale, tuning, options.gas, ...specifications);
    }
    if (typeof Engine.withPreparation !== 'function') {
      throw new Error('selected physical scale preparation requires rebuilding the piano WASM with withPreparation support');
    }
    return Engine.withPreparation(sampleRate, bytes ?? new Uint8Array(),
      bytes ? 0 : (coords > 16 ? 0 : coords), ...limits, substeps, scale, tuning, ...specifications);
  }
  // Preserve the original calls at 1x, including compatibility with deployed
  // WASM. An explicitly higher clock MUST NOT silently fall back on old code.
  if (substeps === 1) {
    return bytes ? Engine.withBoard(sampleRate, bytes, ...limits)
      : new Engine(sampleRate, coords > 16 ? 0 : coords, ...limits);
  }
  const method = bytes ? 'withBoardOversampling' : 'withOversampling';
  if (typeof Engine[method] !== 'function') {
    throw new Error('selected piano oversampling requires rebuilding the piano WASM with PianoAudio support');
  }
  return Engine[method](sampleRate, bytes ?? (coords > 16 ? 0 : coords), ...limits, substeps);
}

// Frame unchanged canonical packs, including byte-offset views. Rust owns
// source admission, the concentric-section integrals and complete scale coverage.
function stringMaterialValues(value) {
  const fields = ['packs', 'geometry', 'temperatureAxis', 'temperatureK',
    'viscosityProperty', 'frequencyAxis', 'frequencyHz'];
  if (!value || typeof value !== 'object' || Array.isArray(value)
      || Object.keys(value).some((key) => !fields.includes(key))) {
    throw new TypeError('stringMaterials needs explicit packs, geometry, temperature and frequency axes/values, and viscosityProperty');
  }
  const { packs, geometry, temperatureAxis, temperatureK, viscosityProperty, frequencyAxis, frequencyHz } = value;
  if (!Array.isArray(packs) || packs.length < 1 || packs.length > 128) {
    throw new RangeError('stringMaterials.packs must contain 1..128 nonempty canonical material packs');
  }
  let total = 0;
  for (const pack of packs) {
    if (!(pack instanceof Uint8Array || pack instanceof ArrayBuffer) || !pack.byteLength) {
      throw new TypeError('each stringMaterials pack must be a nonempty Uint8Array or ArrayBuffer');
    }
    total += pack.byteLength;
    if (total > 16 * 1024 * 1024) throw new RangeError('combined stringMaterials packs must fit 16 MiB');
  }
  const encoder = new TextEncoder();
  if (typeof geometry !== 'string' || !geometry.trim() || encoder.encode(geometry).length > 256 * 1024) {
    throw new RangeError('stringMaterials.geometry must be nonempty CSV text of at most 256 KiB');
  }
  for (const name of ['temperatureAxis', 'frequencyAxis', 'viscosityProperty']) {
    if (typeof value[name] !== 'string' || !value[name] || value[name].trim() !== value[name]
        || encoder.encode(value[name]).length > 128) {
      throw new TypeError(`stringMaterials.${name} must be an explicit trimmed name of at most 128 UTF-8 bytes`);
    }
  }
  if (temperatureAxis === frequencyAxis) throw new TypeError('stringMaterials temperature and frequency axes must be distinct');
  if (!Number.isFinite(temperatureK) || temperatureK <= 0 || !Number.isFinite(frequencyHz) || frequencyHz <= 0) {
    throw new RangeError('stringMaterials temperatureK and frequencyHz must be explicit finite positive numbers');
  }
  const bytes = new Uint8Array(total), lengths = new Uint32Array(packs.length);
  let offset = 0;
  for (let i = 0; i < packs.length; i++) {
    const pack = packs[i] instanceof Uint8Array ? packs[i] : new Uint8Array(packs[i]);
    bytes.set(pack, offset);
    lengths[i] = pack.byteLength;
    offset += pack.byteLength;
  }
  return [bytes, lengths, geometry, temperatureAxis, temperatureK, viscosityProperty, frequencyAxis, frequencyHz];
}

// Input admission only. The Rust owner alone computes all tensions and partials.
function tuningValues(value) {
  if (value === undefined) return new Float64Array();
  const fields = ['concertAHz', 'bassOctaveWeights', 'trebleOctaveWeights', 'maxPartialHz'];
  if (!value || typeof value !== 'object' || Array.isArray(value)
      || Object.keys(value).some((key) => !fields.includes(key))) {
    throw new TypeError('stretchTuning needs explicit concertAHz and optional bass/treble weights and maxPartialHz');
  }
  if (!Number.isFinite(value.concertAHz) || value.concertAHz < 430 || value.concertAHz > 450) {
    throw new RangeError('stretchTuning.concertAHz must be finite and in 430..450 Hz');
  }
  const weights = (input) => {
    if (input === undefined) return [1, 0, 0, 0];
    if (!(Array.isArray(input) || ArrayBuffer.isView(input)) || input.length !== 4) {
      throw new TypeError('octave weights need four numeric entries for 2:1, 4:2, 6:3 and 8:4');
    }
    const entries = Array.from(input); // holes cannot pass Array.every unnoticed
    const scale = Math.max(...entries);
    if (entries.some((x) => !Number.isFinite(x) || x < 0) || !(scale > 0)
        || entries.some((x) => x > 0 && x / scale === 0)) {
      throw new RangeError('octave weights must be finite, nonnegative and representable, with a positive entry');
    }
    return entries;
  };
  let band = 0;
  if (value.maxPartialHz !== undefined) {
    if (!Number.isFinite(value.maxPartialHz) || value.maxPartialHz <= 0) {
      throw new RangeError('stretchTuning.maxPartialHz must be finite and positive');
    }
    band = value.maxPartialHz;
  }
  return new Float64Array([value.concertAHz, ...weights(value.bassOctaveWeights),
    ...weights(value.trebleOctaveWeights), band]);
}
