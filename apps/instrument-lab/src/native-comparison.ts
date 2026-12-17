import {el} from './util';
import type {NativePerformanceResult} from './native-wind-client.mjs';
import {compareAttackAt, compareLevelAt, inspectNativeWave, validatePressureReceipt,
  type NativeAttackPressure, type NativePressureReceipt} from './native-wave.mjs';
import {NativeComparisonPlayback} from './native-comparison-playback.mjs';
import {compareSourceAt, sourceChannels, sourceReadings, type MechanicalTrace} from './native-flue-trace.mjs';
import './native-comparison.css';

interface Capture {
  wave: Blob;
  bytes: Uint8Array;
  receipt: NativePressureReceipt | null;
  trace?: MechanicalTrace;
  label: string;
  details: string;
  url: string;
}
const errorText = (error: unknown): string => error instanceof Error ? error.message : String(error);
const pa = (value: number): string => `${value.toPrecision(5)} Pa`;
const row = (label: string, left: string, right: string) => el('tr', {},
  el('th', {scope:'row'}, label), el('td', {}, left), el('td', {}, right));

interface SpectrumChoice {channel: number; matchReceiver: boolean}

function describeSource(a: MechanicalTrace, b: MechanicalTrace, left: NativePressureReceipt, right: NativePressureReceipt,
  seconds: number, choice: SpectrumChoice) {
  if (a.kind === 'bridge' && a.channels.length !== b.channels.length)
    throw new Error('A and B have different numbers of connections. Inspect their force traces separately.');
  const x = sourceReadings(a, left, seconds), y = sourceReadings(b, right, seconds);
  const start = Math.round(seconds * left.sampleRateHz) / left.sampleRateHz;
  const format = (value: number) => {
    if (!Number.isFinite(value)) throw new Error('Source measurement is outside the numeric range.');
    const text = Number.isInteger(value) ? String(value) : value.toPrecision(5);
    return text.length > 10 ? value.toExponential(4) : text;
  };
  const channels = sourceChannels(a).map(i => a.channels[i]!);
  const select = el('select', {'aria-label':'Source spectrum channel'},
    ...channels.map(c => el('option', {}, c.name)));
  select.selectedIndex = choice.channel;
  const match = el('input', {type:'checkbox'});
  match.checked = choice.matchReceiver;
  const canMatch = left.receiverBandHz && right.receiverBandHz &&
    Math.min(left.receiverBandHz, right.receiverBandHz, left.sampleRateHz / 2) < Math.min(12000, a.rate / 2, b.rate / 2);
  const spectrum = el('div', {'aria-live':'polite'});
  const update = () => {
    choice.channel = select.selectedIndex;
    choice.matchReceiver = match.checked;
    const {name, unit} = channels[choice.channel]!;
    try {
      const {upperHz, a:x, b:y} = compareSourceAt(a, left, b, right, seconds, choice.channel, choice.matchReceiver);
      const share = (v: number | null) => v === null ? 'Silent' : (100 * v).toPrecision(4) + '%';
      const body = el('tbody', {}, row(`0–${upperHz} Hz (${unit} RMS)`, format(x.rms), format(y.rms)));
      if (x.high !== null && y.high !== null)
        body.append(row(`4000–${upperHz} Hz (${unit} RMS)`, format(x.high), format(y.high)),
          row('High band share', share(x.highShare), share(y.highShare)));
      spectrum.replaceChildren(el('table', {},
        el('caption', {}, `${name} · ${start.toFixed(6)}–${(start + 0.15).toFixed(6)} s · Hann window`),
        el('thead', {}, el('tr', {}, ...['Before decimation', 'A', 'B'].map(label => el('th', {scope:'col'}, label)))), body),
        el('p', {class:'muted'}, x.high === null ? 'No resolved interval in 4000–12000 Hz. '
          : `The share uses the signal’s mean square below ${upperHz} Hz, including DC. `,
        match.checked ? 'The bounds match the receiver comparison. ' : 'Bounds use the solver clocks only. ',
        'These samples do not establish physical bandwidth or microphone response.'));
    } catch (error) { spectrum.textContent = errorText(error); }
  };
  select.addEventListener('change', update);
  match.addEventListener('change', update);
  update();
  return el('div', {},
    el('table', {},
      el('caption', {}, `${start.toFixed(6)}–${(start + 0.15).toFixed(6)} s · unfiltered solver samples`),
      el('thead', {}, el('tr', {}, ...['Captured on render', 'A', 'B'].map(label => el('th', {scope:'col'}, label)))),
      el('tbody', {},
        row('Solver rate (Hz)', String(a.rate), String(b.rate)),
        row('Steps', String(a.rate * 0.15), String(b.rate * 0.15)),
        ...Object.entries(x).map(([label, value]) => row(label, format(value), format(y[label]!))))),
    el('p', {class:'muted'}, a.kind === 'bridge'
      ? 'Forces include all accepted steps before audio processing. Check the network order before comparing connections by index.'
      : a.kind === 'reed'
      ? 'Step ends after the start through the end. Counts describe blade position. The WAV keeps its receiver delay.'
      : 'Frame starts include the start and exclude the end. Positive work transfers energy into the bore.'),
    el('div', {class:'nc-control nw-gas-controls'}, channels.length > 1 && el('label', {}, 'Source spectrum ', select),
      !!canMatch && el('label', {}, match, ' Match receiver frequency limits')),
    spectrum);
}

function describeAttack(attack: ReturnType<typeof compareAttackAt>, a: NativePressureReceipt, b: NativePressureReceipt) {
  const {upperHz, startSeconds} = attack;
  const share = (side: NativeAttackPressure) => side.highShare === null ? 'Silent' : `${(100 * side.highShare).toPrecision(4)}%`;
  const body = el('tbody', {},
    row('Receiver limit (Hz)', String(a.receiverBandHz), String(b.receiverBandHz)),
    row(`0–${upperHz} Hz (Pa RMS)`, attack.a.rmsPa.toPrecision(5), attack.b.rmsPa.toPrecision(5)));
  let excluded = '';
  if (attack.a.highPa !== null && attack.b.highPa !== null) {
    body.append(row(`4000–${upperHz} Hz (Pa RMS)`, attack.a.highPa.toPrecision(5), attack.b.highPa.toPrecision(5)),
      row('High band share', share(attack.a), share(attack.b)));
    if (upperHz < 12000) excluded = `${upperHz}–12000 Hz excluded from both measurements.`;
  } else excluded = 'No resolved interval in 4000–12000 Hz. The high band is excluded.';
  if (a.reedGridDelaySeconds !== undefined || b.reedGridDelaySeconds !== undefined) {
    const ms = (s?: number) => s === undefined ? 'Unreported' : (s * 1000).toFixed(3);
    body.append(row('Reed grid delay (ms)', ms(a.reedGridDelaySeconds), ms(b.reedGridDelaySeconds)));
  }
  return el('div', {},
    el('table', {},
      el('caption', {}, `${startSeconds.toFixed(6)}–${(startSeconds + 0.15).toFixed(6)} s · Hann window`),
      el('thead', {}, el('tr', {}, ...['Original WAV clock', 'A', 'B'].map(label => el('th', {scope:'col'}, label)))), body),
    excluded && el('p', {}, excluded),
    el('p', {class:'muted'}, attack.a.highPa !== null && 'The share uses mean square pressure in the common band. ',
      'Receiver limits describe the observation only. One PCM step is ',
      pa(a.fullScalePa / 32767), '.'));
}

/** Two immutable native renders on one listening clock and one playback gain. */
export function createNativeComparisonPanel(pausePreview: () => void) {
  const player = new NativeComparisonPlayback();
  let reference: Capture | null = null, current: Capture | null = null;
  let generation = 0, timer: number | undefined, starting = false, admitted = false;
  const name = el('input', {type:'text', maxlength:'120', 'aria-label':'Current result label', placeholder:'Label this gesture, material or atmosphere'});
  const keep = el('button', {type:'button', class:'btn'}, 'Keep current result as A');
  const clear = el('button', {type:'button', class:'btn'}, 'Clear reference');
  const aLabel = el('p', {class:'small'}), bLabel = el('p', {class:'small'});
  const aDownload = el('a', {class:'btn', download:'reference-a.wav'}, 'Download A');
  const bDownload = el('a', {class:'btn', download:'candidate-b.wav'}, 'Download B');
  const aSource = el('pre', {class:'nc-source'}), bSource = el('pre', {class:'nc-source'});
  const metrics = el('p', {class:'nc-metrics small', role:'status', 'aria-live':'polite'});
  const attack = el('div', {class:'nc-attack small', role:'status'});
  const note = el('p', {class:'small muted'});
  const play = el('button', {type:'button', class:'btn primary'}, 'Play comparison');
  const stopButton = el('button', {type:'button', class:'btn'}, 'Pause');
  const aButton = el('button', {type:'button', class:'btn', 'aria-pressed':'true'}, 'Listen A');
  const bButton = el('button', {type:'button', class:'btn', 'aria-pressed':'false'}, 'Listen B');
  const seek = el('input', {type:'range', min:'0', max:'0', step:'0.001', value:'0', 'aria-label':'Shared simulation time in seconds'});
  const time = el('input', {type:'number', min:'0', max:'0', step:'0.001', required:'', inputmode:'decimal',
    'aria-label':'Set shared time in seconds'});
  const position = el('span', {class:'small muted'});
  const measure = el('button', {type:'button', class:'btn'}, 'Measure next 500 ms');
  const bands = el('button', {type:'button', class:'btn'}, 'Measure next 150 ms by band');
  const selectedLevel = el('span', {class:'small', role:'status'});
  const volume = el('input', {type:'range', min:'0', max:'100', step:'1', value:'25', 'aria-label':'Shared A and B playback volume'});
  const volumeText = el('span', {}, '25%');
  const controls = (syncTime = true): void => {
    if (syncTime) {
      time.max = seek.max;
      time.value = Number(seek.value).toFixed(3);
    }
    const unavailable = !admitted || starting || !time.validity.valid;
    play.disabled = unavailable || player.playing;
    stopButton.disabled = !starting && !player.playing;
    aButton.disabled = bButton.disabled = !admitted;
    seek.disabled = time.disabled = !admitted || starting;
    measure.disabled = unavailable || player.duration < 0.5;
    const hasBands = reference?.receipt?.receiverBandHz && current?.receipt?.receiverBandHz;
    const paired = reference?.trace && reference.trace.kind === current?.trace?.kind;
    bands.disabled = unavailable || player.duration < 0.15 || (!hasBands && !paired);
    bands.textContent = paired && !hasBands ? 'Measure next 150 ms at source' : 'Measure next 150 ms by band';
    keep.disabled = !current?.receipt || current.receipt.clippedSamples !== 0 || starting;
    clear.disabled = !reference || starting;
    aButton.setAttribute('aria-pressed', String(player.side === 'a'));
    bButton.setAttribute('aria-pressed', String(player.side === 'b'));
    position.textContent = `/ ${player.duration.toFixed(3)} s`;
  };
  const stop = (): void => {
    if (player.playing) seek.value = String(player.positionSeconds);
    player.stop();
    if (timer !== undefined) window.clearInterval(timer);
    timer = undefined; controls();
  };
  const captureLabel = (capture: Capture | null, role: string) => {
    if (!capture) return `${role}: no render retained`;
    const shell = capture.receipt?.dryShell;
    return `${role}: ${capture.label}` + (shell
      ? ` · ${shell.modes} retained dry shell modes from ${shell.minHz.toPrecision(6)} to ${shell.maxHz.toPrecision(6)} Hz before coupling. Receiver bandwidth is separate.`
      : '');
  };
  const describe = (capture: Capture | null, role: string, label: HTMLElement,
    download: HTMLAnchorElement, source: HTMLElement): void => {
    label.textContent = captureLabel(capture, role);
    download.hidden = !capture;
    if (capture) download.href = capture.url; else download.removeAttribute('href');
    source.textContent = capture ? `${capture.details}\n\nNative pressure calibration:\n${JSON.stringify(capture.receipt, null, 2)}` : '';
  };
  let choice: SpectrumChoice = {channel:0, matchReceiver:false};
  const measureBands = (): void => {
    if (!admitted || !reference?.receipt || !current?.receipt) return;
    const a = reference.receipt, b = current.receipt, seconds = Number(seek.value);
    const x = reference.trace, y = current.trace;
    let pressureError = '';
    try {
      const result = compareAttackAt(reference.bytes, a, current.bytes, b, seconds);
      attack.replaceChildren(describeAttack(result, a, b));
    } catch (error) {
      pressureError = errorText(error);
      attack.textContent = 'Pressure spectrum unavailable. ' + pressureError;
    }
    if (x && y && x.kind === y.kind) {
      try { attack.append(describeSource(x, y, a, b, seconds, choice)); }
      catch (error) {
        if (pressureError !== errorText(error)) attack.append(el('p', {}, errorText(error)));
      }
    } else if (x || y) {
      attack.append(el('p', {}, 'For source measurements, record the same type of trace on both renders.'));
    }
  };
  const refresh = (): void => {
    stop(); player.clear(); admitted = false; seek.value = '0'; seek.max = '0';
    choice = {channel:0, matchReceiver:false};
    selectedLevel.textContent = '';
    attack.textContent = ''; attack.hidden = true;
    describe(reference, 'Reference A', aLabel, aDownload, aSource);
    describe(current, 'Current B', bLabel, bDownload, bSource);
    metrics.classList.remove('nw-refused');
    note.textContent = 'Measurements reconstruct pressure from quantized PCM. Speaker SPL is unknown. Both clips use one playback gain without onset or pitch matching.';
    if (!current) metrics.textContent = 'Render a baseline, keep it as A, then edit a gesture, material or atmosphere and render B.';
    else if (!current.receipt) metrics.textContent = 'This executable supplied no pressure calibration. The WAV is playable above, but cannot be used for a calibrated comparison.';
    else if (current.receipt.clippedSamples) {
      metrics.textContent = `The current native render clipped ${current.receipt.clippedSamples} samples. Increase the declared full-scale pressure and render both variants again.`;
      metrics.classList.add('nw-refused');
    } else if (!reference?.receipt) metrics.textContent = `Current render: ${current.receipt.fullScalePa} Pa full scale, no native clips. Keep this result as A to compare the next render.`;
    else {
      try {
        const result = player.setPair(reference.bytes, reference.receipt, current.bytes, current.receipt);
        admitted = true; seek.max = String(result.durationSeconds);
        attack.hidden = false; measureBands();
        const level = result.levelDifferenceDb === null ? 'level ratio undefined for a silent result'
          : `B − A level: ${result.levelDifferenceDb.toFixed(3)} dB`;
        metrics.textContent = `RMS A: ${pa(result.rmsA)} · B: ${pa(result.rmsB)} · ${level}. Peak A: ${pa(result.peakA)} · B: ${pa(result.peakB)}. RMS difference: ${pa(result.rmsDifference)}. ${result.identical ? 'Identical PCM in the compared interval.' : 'Different PCM in the compared interval.'}`;
        const variation = result.levelVariationDb;
        if (variation) {
          metrics.textContent += ` Level variation from 300 to 800 ms of simulation time · A ${variation.a.toFixed(3)} dB · B ${variation.b.toFixed(3)} dB.`;
        } else {
          note.textContent += ' The 300–800 ms interval is incomplete, silent in part or off the sample grid.';
        }
        note.textContent += ' Variation is the standard deviation of ten Hann-windowed 50 ms levels after removing a linear trend. Move the time slider to a shared sustain and measure again to exclude the attack.';
        note.textContent += ` Both start at native simulation time zero. ${result.truncated
          ? `Unequal durations: playback and measurements use only the shared first ${result.durationSeconds.toFixed(6)} seconds; complete WAVs remain available.`
          : `Compared window: ${result.durationSeconds.toFixed(6)} seconds.`}`;
      } catch (error) { metrics.textContent = errorText(error); metrics.classList.add('nw-refused'); }
    }
    controls();
  };

  keep.addEventListener('click', () => {
    if (!current?.receipt || current.receipt.clippedSamples || starting) return;
    const next = {...current, label:name.value.trim() || current.label, url:URL.createObjectURL(current.wave)};
    if (reference) URL.revokeObjectURL(reference.url);
    reference = next; refresh();
  });
  clear.addEventListener('click', () => {
    if (reference) URL.revokeObjectURL(reference.url);
    reference = null; refresh();
  });
  name.addEventListener('input', () => {
    if (current) { current.label = name.value.trim() || 'Untitled result'; bLabel.textContent = captureLabel(current, 'Current B'); }
  });
  for (const [button, side] of [[aButton, 'a'], [bButton, 'b']] as const) {
    button.addEventListener('click', () => { player.select(side); controls(); });
  }
  volume.addEventListener('input', () => {
    player.setVolume(Number(volume.value) / 100); volumeText.textContent = `${volume.value}%`;
  });
  bands.addEventListener('click', measureBands);
  measure.addEventListener('click', () => {
    if (!admitted || !reference?.receipt || !current?.receipt) return;
    try {
      const {startSeconds, a, b} = compareLevelAt(reference.bytes, reference.receipt,
        current.bytes, current.receipt, Number(seek.value));
      selectedLevel.textContent = `Detrended level variation · ${startSeconds.toFixed(6)}–${(startSeconds + 0.5).toFixed(6)} s · A ${a.toFixed(5)} dB · B ${b.toFixed(5)} dB`;
    } catch (error) { selectedLevel.textContent = errorText(error); }
  });
  time.addEventListener('focus', () => { if (player.playing) stop(); });
  time.addEventListener('input', () => {
    if (time.validity.valid) seek.value = time.value;
    // Allow intermediate text such as "1." without rewriting the active field.
    controls(false);
  });
  time.addEventListener('change', () => { if (!time.reportValidity()) return; controls(); });
  seek.addEventListener('input', () => {
    // Preserve the requested seek position rather than overwriting it with
    // the currently playing position. Resume is explicit after scrubbing.
    const requested = seek.value; stop(); seek.value = requested; controls();
  });
  stopButton.addEventListener('click', stop);
  play.addEventListener('click', () => {
    if (!admitted || starting || player.playing) return;
    pausePreview(); starting = true; controls();
    const offset = Number(seek.value) >= player.duration ? 0 : Number(seek.value);
    void player.play(offset).then(started => {
      if (!started) return;
      timer = window.setInterval(() => {
        seek.value = String(player.playing ? player.positionSeconds : player.duration);
        controls();
        if (!player.playing && timer !== undefined) { window.clearInterval(timer); timer = undefined; }
      }, 100);
    }).catch(error => { metrics.textContent = `Playback unavailable: ${errorText(error)}`; })
      .finally(() => { starting = false; controls(); });
  });
  const element = el('section', {class:'nc-panel', 'aria-label':'Calibrated gesture, material and atmosphere comparison'},
    el('h4', {}, 'Compare gestures, materials and atmospheres'),
    el('p', {class:'small muted'}, 'Keep one native render as A. Later successful renders become B. Editing inputs or a refused render leaves A unchanged.'),
    el('div', {class:'btn-row'}, name, keep, clear),
    el('div', {class:'nc-captures'},
      el('div', {}, aLabel, aDownload, el('details', {}, el('summary', {}, 'A source and calibration'), aSource)),
      el('div', {}, bLabel, bDownload, el('details', {}, el('summary', {}, 'B source and calibration'), bSource))),
    metrics, note,
    el('div', {class:'btn-row'}, play, stopButton, aButton, bButton),
    el('div', {class:'nc-control'}, 'Shared simulation time ', seek, el('span', {}, time, ' ', position)),
    el('div', {class:'btn-row'}, bands, measure), attack, selectedLevel,
    el('label', {class:'nc-control'}, 'Shared listening volume ', volume, volumeText),
    el('p', {class:'small muted'}, 'A/B switching uses a 5 ms crossfade on one running clock. It does not restart either note, normalize loudness, or alter downloaded audio. Device playback may resample; the measurements use original PCM at the native output rate. A and B must use the same rate.'));
  refresh();
  return {element, stop,
    async setCurrent(result: NativePerformanceResult, label: string, details: string, signal?: AbortSignal): Promise<void> {
      const version = ++generation;
      const bytes = new Uint8Array(await result.wave.arrayBuffer());
      const info = inspectNativeWave(bytes);
      const receipt = result.receipt ? validatePressureReceipt(result.receipt, info) : null;
      if (version !== generation || signal?.aborted) return;
      // Keep the capture from this render, independent of the standalone plot and its file imports.
      const next = {wave:result.wave, bytes, receipt, label, details, url:URL.createObjectURL(result.wave),
        trace:result.reedTrace ?? result.flueTrace ?? result.bridgeTrace};
      if (current) URL.revokeObjectURL(current.url);
      current = next; name.value = label; refresh();
    },
    dispose(): void {
      generation++; stop(); player.clear();
      if (reference) URL.revokeObjectURL(reference.url);
      if (current) URL.revokeObjectURL(current.url);
      reference = null; current = null; name.value = ''; refresh();
      void player.close().catch(() => {});
    },
  };
}
