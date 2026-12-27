// The site's LIVE PIANO section: the reduced real-time concert grand running
// in WebAssembly, played from an 88-key strip, a computer keyboard or MIDI,
// with the strings and the soundboard drawn from the engine's own state, the
// live energy ledger, and an honest account of what the live model omits.
//
// Nothing is fetched and no audio starts until the visitor presses
// "Start the live piano".

import './live-piano.css';
import { claimPlayback, registerPlayer, resumeContext } from '../audio';
import { LivePianoClient, midiVelocityToMS, parsePianoSnapshot, type PianoEngineOptions, type PianoInfo, type PianoSnapshot, type PianoStats, type PianoStringMaterials } from './pianoClient';
import { exercises } from './pianoExercise';
import { createLiveMix, PianoLane } from './mix';
import { ScoreAhead, aboutTime } from './ahead';
import { LiveRefusal } from './liveAudio';
import { PianoStage, noteName, type PianoView, type StageScales } from './pianoStage';
import { LiveMidiInput, type MidiInputState } from './midiInput';
import { PianoMidi, combinePianoPedals, type PianoMidiPedals } from './pianoMidi';
import { detailChoice, KEYBOARD_BOARDS, type Detail } from './detail';

const FIRST = 21;
const LAST = 108;
const BLACK = new Set([1, 3, 6, 8, 10]);
/** Black-key offsets from the white-key boundary, in black-key widths (as on a real keyboard). */
const BLACK_OFFSET: Record<number, number> = { 1: -0.12, 3: 0.12, 6: -0.16, 8: 0, 10: 0.16 };
/** Computer keys -> semitones above the current C (A = C, W = C sharp, ...). */
const KEY_OFFSETS: Record<string, number> = {
  KeyA: 0, KeyW: 1, KeyS: 2, KeyE: 3, KeyD: 4, KeyF: 5, KeyT: 6, KeyG: 7, KeyY: 8, KeyH: 9,
  KeyU: 10, KeyJ: 11, KeyK: 12, KeyO: 13, KeyL: 14, KeyP: 15, Semicolon: 16,
};
/**
 * RMS octave-balance error [dB, 63 Hz-8 kHz] of the live piano part of Strandbar on each board against the
 * studio render (grand_piano, 128 coordinates), with the silent strings' 600 Hz bank;
 * public/live/piano/boards.js, README "Larger live soundboards".
 */
const BOARD_ERROR_DB: Record<number, number> = { 32: 1.52, 48: 0.79, 64: 1.17, 96: 0.5, 128: 0.2 };
const SPEED_MIN = 0.5;
const SPEED_MAX = 4.5;

const DEMOS: Record<keyof typeof exercises, { label: string; text: string }> = {
  dynamics: {
    label: 'pp → ff on one key',
    text: 'A3 three times, at 0.6, 2.0 and 4.5 m/s. The wool felt is a stiffening power law, so a faster hammer drives it into its stiff range: the contact is shorter and stronger and excites more of the upper partials. Watch the felt force on the hammer, listen for the brighter attack.',
  },
  octave: {
    label: 'Octave with pedal',
    text: 'Pedal down, then C3 and C4. The keys come up at once, but with the dampers lifted both notes keep ringing, coupled through the one bridge and soundboard they share. After five seconds the pedal comes up.',
  },
  chord: {
    label: 'A chord, then lift the pedal',
    text: 'Six keys play C major. The keys rise together and the pedal holds the chord. After three seconds the pedal lifts. Watch the damper share of the dissipated energy in the ledger.',
  },
  sympathetic: {
    label: 'Sympathetic strings',
    text: 'C4, E4 and G4 held down without a sound, then C3 struck short. Their dampers are up, so the soundboard drives their strings, and the partials of C3 that match theirs keep ringing in them after C3 itself is damped. After four seconds the three keys come up and their dampers fall.',
  },
  lowest: {
    label: 'Lowest string (A0)',
    text: 'A0: one wound string, 2.01 m long. Its partials follow from its tension, bending stiffness and mass, so they stretch progressively above whole multiples of 27.5 Hz. This live model keeps its first 200 of them.',
  },
};

let serial = 0;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function q<T extends Element>(root: ParentNode, selector: string): T {
  const found = root.querySelector<T>(selector);
  if (!found) throw new Error(`live piano: missing ${selector}`);
  return found;
}

function setText(node: Element, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}

function millijoules(value: number): string {
  const mj = value * 1e3;
  if (mj !== 0 && Math.abs(mj) < 0.01) return `${(value * 1e6).toFixed(Math.abs(value) < 1e-7 ? 3 : 1)} µJ`;
  if (Math.abs(mj) >= 100) return `${mj.toFixed(1)} mJ`;
  if (Math.abs(mj) >= 1) return `${mj.toFixed(2)} mJ`;
  return `${mj.toFixed(3)} mJ`;
}

function scientific(value: number): string {
  if (value === 0) return '0 J';
  const [mantissa, exponent] = value.toExponential(1).split('e');
  return `${mantissa} × 10${(exponent ?? '0').replace('+', '').replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)] ?? d)} J`;
}

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    const type = (target as HTMLInputElement).type;
    return !['range', 'checkbox', 'radio', 'button'].includes(type);
  }
  return false;
}

export class LivePianoSection {
  private readonly root: HTMLElement;
  private readonly id = `lp${++serial}`;
  private readonly stage: PianoStage;
  private readonly stageEl: HTMLElement;
  private readonly kbd: HTMLElement;
  private readonly scroll: HTMLElement;
  private readonly keyEls = new Map<number, HTMLElement>();
  private client: LivePianoClient | null = null;
  private readonly detail: { element: HTMLElement; readonly value: Detail };
  private starting = false;
  private disposed = false;
  private visible = false;
  private raf = 0;
  private lastFrame = 0;
  private queue: Array<{ due: number; snapshot: PianoSnapshot }> = [];
  private lastShown: PianoSnapshot | null = null;
  private readonly down = new Map<number, number>();
  private readonly pointerKeys = new Map<number, number>();
  private readonly codeKeys = new Map<string, number>();
  private options: PianoEngineOptions = {};
  private touchMode: 'position' | 'fixed' = 'position';
  private fixedSpeed = 2.5;
  private octave = 4;
  private pedal = 0;
  private pedalBeforeSpace = 0;
  private sostenuto = false;
  private unaCorda = false;
  private localPedals: PianoMidiPedals = { sustain: 0, sostenuto: false, unaCorda: false };
  private midiPedals: PianoMidiPedals = { sustain: 0, sostenuto: false, unaCorda: false };
  private silentKeys = false;
  private demo: AbortController | null = null;
  private lastStats: PianoStats | null = null;
  private sounding = new Set<number>();
  private lastAnnounce = 0;
  private readonly midiInput: LiveMidiInput;
  private readonly midiPerformance: PianoMidi;
  private midiStatus: MidiInputState['status'] = 'disconnected';
  private readonly reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  private readonly cleanups: Array<() => void> = [];

  constructor(root: HTMLElement) {
    this.root = root;
    root.classList.add('lp', 'live-scope');
    root.innerHTML = this.skeleton();
    this.detail = detailChoice('Detail of the live piano', () => this.redetail());
    q<HTMLElement>(root, '.lp-detail .label').after(this.detail.element);
    this.stageEl = q<HTMLElement>(root, '.lp-stage');
    this.kbd = q<HTMLElement>(root, '.lp-kbd');
    this.scroll = q<HTMLElement>(root, '.lp-kbd-scroll');
    this.stage = new PianoStage(this.stageEl);
    this.stage.reducedMotion = this.reduced.matches;
    this.stage.onScales = (scales) => this.paintScales(scales);
    this.buildKeyboard();
    this.buildDemos();
    this.buildHonesty(null);
    this.midiPerformance = new PianoMidi({
      noteOn: (key, velocity, acquireHold) => this.pressMidi(key, midiVelocityToMS(velocity), acquireHold),
      noteOff: (key, velocity) => this.release(key, 'midi', velocity),
      pedals: (pedals) => { this.midiPedals = pedals; this.syncPedals(); },
    });
    this.midiInput = new LiveMidiInput({
      onMessage: (message) => {
        if (this.client && !this.disposed) this.midiPerformance.receive(message);
      },
      onReset: () => this.midiPerformance.reset(),
      onState: (state) => this.paintMidi(state),
    });
    this.wire();
    this.layoutKeyboard(true);
    this.stage.draw(0);
    this.syncView();
  }

  // ------------------------------------------------------------------ markup
  private skeleton(): string {
    const id = this.id;
    return `
<div class="lp-instrument">
  <div class="stage lp-stage" role="group" aria-label="Live piano: sounding strings and soundboard" aria-describedby="${id}-stage-help">
    <div class="stage-top">
      <span class="tag live">live</span>
      <div class="seg live lp-seg-sm lp-view" role="group" aria-label="View">
        <button type="button" data-view="strings" aria-pressed="true">Strings</button>
        <button type="button" data-view="board" aria-pressed="false">Soundboard</button>
      </div>
    </div>
    <div class="stage-hud"><span class="lp-hud-strings"></span><span class="lp-hud-board"></span></div>
    <div class="stage-note lp-note">
      <div class="lp-note-body" style="max-height:100%;overflow:auto;min-width:0">
        <span class="tag live">Live engine</span>
        <p class="lp-note-title">A concert grand solved in your browser while you play it.</p>
        <p class="small lp-note-text">Starting downloads FrankenSim's reduced piano engine as WebAssembly (about 700&nbsp;kB
          compressed, the Model&nbsp;D soundboard included) and assembles all 88 keys from the published string scale.
          The piano starts silent and at rest.</p>
        <details class="evidence" style="width:100%;text-align:left">
          <summary>Choose a soundboard</summary>
          <div class="evidence-body field">
            <label for="${id}-board-file">Soundboard file from <code>gen_board</code> (.bin, up to 64 MiB)</label>
            <input id="${id}-board-file" class="lp-board-file" type="file" accept=".bin">
            <p class="small muted">Leave empty to play this page's own board, the same on every device.</p>
          </div>
        </details>
        <details class="evidence lp-materials" style="width:100%;text-align:left">
          <summary>Choose string materials</summary>
          <div class="evidence-body">
            <label class="small"><input type="checkbox" class="lp-material-enabled"> Use my canonical material packs and section geometry</label>
            <p class="small muted">Perfectly bonded concentric core layers, optionally under helical wraps that add only their mass, with
              sourced bending loss at a fixed temperature. Choose every value before Start; the construction stays fixed during playback.</p>
            <fieldset class="lp-material-fields" disabled style="display:grid;gap:10px;border:0;padding:0;min-width:0">
              <legend class="sr-only">String material source data</legend>
              <div class="field"><label for="${id}-material-packs">Canonical packs · up to 128, 16 MiB total</label>
                <input id="${id}-material-packs" class="lp-material-packs" type="file" multiple required style="width:100%;min-width:0"></div>
              <p class="small num lp-material-index" role="status" style="white-space:pre-wrap;overflow-wrap:anywhere">Material indices will appear here in file selection order.</p>
              <div class="field"><label for="${id}-material-geometry">String construction CSV · up to 256 KiB</label>
                <input id="${id}-material-geometry" class="lp-material-geometry" type="file" accept=".csv,text/csv,text/plain" required style="width:100%;min-width:0"></div>
              <p class="small muted">Start with <code>frankensim-piano-materials-v2</code>, a <code>tension,…</code> policy line
                (<code>target-pitch</code>, <code>installed-tension</code> or <code>yield-fraction,&lt;x&gt;</code>), a
                <code>strength,&lt;tensile-limit property&gt;</code> line with optional <code>pack=&lt;index&gt;</code>,
                <code>extrapolate-diameter</code> or <code>diameter-free</code> flags, an optional <code>loss,…</code> line and an optional
                <code>geometry,back-solved,&lt;first&gt;-&lt;last&gt;</code> line, then <code>key,layer,outer_radius_m,wire_diameter_m,pitch_m,material_index</code>.
                Supply each MIDI key 21–108; list its core layers from inner to outer, then any wraps, using the pack indices above.</p>
              <div class="lp-controls">
                <div class="field"><label for="${id}-material-t-axis">Temperature axis in the packs</label>
                  <input id="${id}-material-t-axis" class="lp-material-t-axis" type="text" placeholder="e.g. T" maxlength="128" required></div>
                <div class="field"><label for="${id}-material-t">String temperature [K]</label>
                  <input id="${id}-material-t" class="lp-material-t" type="number" step="any" min="0" placeholder="e.g. 293.15" required></div>
                <div class="field"><label for="${id}-material-viscosity">Bending-loss property (viscosity [Pa s] or loss tangent)</label>
                  <input id="${id}-material-viscosity" class="lp-material-viscosity" type="text" placeholder="Exact property name in the packs" maxlength="128" required></div>
                <div class="field"><label for="${id}-material-f-axis">Cyclic-frequency axis in the packs</label>
                  <input id="${id}-material-f-axis" class="lp-material-f-axis" type="text" placeholder="e.g. frequency" maxlength="128" required></div>
                <div class="field"><label for="${id}-material-f">Source query frequency [Hz]</label>
                  <input id="${id}-material-f" class="lp-material-f" type="number" step="any" min="0" placeholder="e.g. 1000" required></div>
              </div>
              <p class="small muted">Each core's tensile limit is its claim at the core's own diameter; a string that would break refuses,
                naming every overstressed key and its highest pitch. The source band must cover the simulated partials. Wrap stiffness,
                interlayer slip and evolving string temperature are not modelled.</p>
            </fieldset>
          </div>
        </details>
        <details class="evidence lp-waves" style="width:100%;text-align:left">
          <summary>Longitudinal string waves (plain-steel keys)</summary>
          <div class="evidence-body">
            <label class="small"><input type="checkbox" class="lp-waves-enabled"> Enable longitudinal string waves on the 68 plain-steel keys (MIDI 41–108, 10&nbsp;kHz axial band)</label>
            <p class="small muted">Uses the reference's geometric extension and axial sine modes (<code>EA = E·A</code> from the scale's <code>EI</code>)
              coupled to the <code>FSLPBRD2</code> soundboard's geometry-derived axial bridge rows, with a <code>dT/T = 10⁻⁶</code> dormancy gate
              that sleeps quiet and silent-bank strings while booking transition energy in the ledger. The 20 wound bass keys (MIDI 21–40)
              stay linear because wound axial rigidity <code>EA</code> is not in the scale. Off by default because waves add ~42–46&nbsp;µs/step
              in V8 (1.85–2.63× linear on the sustained comping probe), which costs more than stepping from 32 to 128 board coordinates (+27.6&nbsp;µs/step).</p>
          </div>
        </details>
        <button type="button" class="btn live lp-start">Start the live piano</button>
        <p class="small lp-note-status" role="status"></p>
      </div>
    </div>
  </div>
  <p id="${id}-stage-help" class="sr-only">The picture shows, for every sounding key, the real transverse shape of its first
    string between the agraffe and the bridge, its hammer and felt force, and the soundboard's signed displacement.</p>

  <div class="lp-deck">
    <div class="lp-controls">
      <div class="field lp-touch">
        <span class="label"><span>Hammer speed</span><output class="lp-speed-out num">from key position</output></span>
        <div class="lp-row">
          <div class="seg live lp-seg-sm lp-touch-mode" role="group" aria-label="Hammer speed source">
            <button type="button" data-touch="position" aria-pressed="true">Where you press</button>
            <button type="button" data-touch="fixed" aria-pressed="false">Fixed</button>
          </div>
          <input type="range" class="lp-speed" min="0.3" max="4.5" step="0.1" value="2.5" aria-label="Fixed hammer speed in metres per second">
        </div>
      </div>
      <div class="field lp-pedal">
        <span class="label"><span>Sustain pedal</span><output class="lp-pedal-out num">up</output></span>
        <div class="lp-row">
          <button type="button" class="btn sm lp-pedal-btn" aria-pressed="false">Pedal</button>
          <input type="range" class="lp-pedal-range" min="0" max="1" step="0.01" value="0" aria-label="Sustain pedal travel, 0 to 1">
        </div>
      </div>
      <div class="field lp-pedals">
        <span class="label"><span>Other pedals</span></span>
        <div class="lp-row">
          <button type="button" class="btn sm lp-sostenuto-btn" aria-pressed="false" title="Holds up the dampers of the keys held down when you press it">Sostenuto</button>
          <button type="button" class="btn sm lp-una-btn" aria-pressed="false" title="The hammers miss the last string of each key">Una corda</button>
        </div>
      </div>
      <div class="field lp-silent">
        <span class="label"><span>Silent keys</span></span>
        <div class="lp-row">
          <button type="button" class="btn sm lp-silent-btn" aria-pressed="false" title="Keys you press go down without a strike: their dampers lift and their strings ring along with what the board plays into them">Press silently</button>
        </div>
      </div>
      <div class="field lp-midi" hidden>
        <span class="label"><span>MIDI</span><output class="lp-midi-out" role="status">not connected</output></span>
        <div class="lp-row"><button type="button" class="btn sm lp-midi-btn">Connect MIDI</button></div>
        <div class="lp-row">
          <label for="${id}-midi-input">Input</label>
          <select id="${id}-midi-input" class="lp-midi-input" disabled style="max-width:100%;min-width:0"><option value="">No input connected</option></select>
        </div>
        <div class="lp-row">
          <label for="${id}-midi-channel">Channel</label>
          <select id="${id}-midi-channel" class="lp-midi-channel">
            <option value="pitched">All pitched channels (except 10)</option>
            ${Array.from({ length: 16 }, (_, channel) => `<option value="${channel}">${channel + 1}${channel === 9 ? ' (percussion)' : ''}</option>`).join('')}
          </select>
        </div>
        <p class="small muted">CC64 sustain, CC66 sostenuto and CC67 una corda. MIDI and on-screen pedal holds combine; disconnect releases only MIDI controls.</p>
      </div>
    </div>
    <div class="lp-scrub" aria-hidden="true"><div class="lp-scrub-keys"></div><div class="lp-scrub-window"></div></div>
    <div class="kbd-scroll lp-kbd-scroll">
      <div class="kbd live tall lp-kbd" role="group" aria-label="Piano keyboard, A0 to C8" aria-describedby="${id}-legend"></div>
    </div>
    <p id="${id}-legend" class="small muted lp-legend">
      <span class="lp-legend-keys"><kbd>A</kbd><kbd>W</kbd><kbd>S</kbd><kbd>E</kbd><kbd>D</kbd><kbd>F</kbd><kbd>T</kbd><kbd>G</kbd><kbd>Y</kbd><kbd>H</kbd><kbd>U</kbd><kbd>J</kbd><kbd>K</kbd><kbd>O</kbd><kbd>L</kbd><kbd>P</kbd><kbd>;</kbd>
        play <b class="lp-range">C4–E5</b></span>
      <span><kbd>Z</kbd> <kbd>X</kbd> octave</span>
      <span><kbd>Space</kbd> pedal (hold)</span>
      <span class="lp-touch-hint">Press near the front edge of a key for a faster hammer; slide for a glissando.</span>
    </p>
  </div>
</div>

<div class="grid wide-left lp-grid">
  <div class="stack">
    <div class="panel lp-try" aria-labelledby="${id}-try">
      <div class="panel-head"><h3 id="${id}-try">Try this</h3><button type="button" class="btn sm ghost lp-demo-stop" hidden>Stop</button></div>
      <div class="lp-demos"></div>
      <p class="small lp-demo-text" role="status">The piano computes these examples ahead to keep every note. Play a key to take over.</p>
    </div>
    <div class="panel lp-ledger-panel" aria-labelledby="${id}-ledger">
      <div class="panel-head"><h3 id="${id}-ledger">Energy ledger</h3><span class="tag live">live</span></div>
      <div class="ledger lp-ledger">
        <div class="ledger-bar" role="img" aria-label="Share of the supplied energy now stored, dissipated and retired">
          <i class="s"></i><i class="d"></i><i class="r"></i>
        </div>
        <div class="ledger-keys">
          <span><i style="background:var(--supplied)"></i>supplied <b class="num" data-k="input">0 mJ</b></span>
          <span><i style="background:var(--stored)"></i>stored <b class="num" data-k="stored">0 mJ</b></span>
          <span><i style="background:var(--lost)"></i>dissipated <b class="num" data-k="dissipated">0 mJ</b></span>
          <span><i style="background:var(--supplied);opacity:.55"></i>retired <b class="num" data-k="retired">0 mJ</b></span>
        </div>
        <p class="lp-breakdown small num muted" data-k="breakdown"></p>
        <p class="lp-residual"><span class="muted">balance residual</span> <b class="num" data-k="residual">0 J</b>
          <span class="muted small" data-k="balance">supplied − stored − dissipated − retired</span></p>
      </div>
      <p class="small muted lp-ledger-note">Supplied is the work the hammers bring in. It is either still stored (strings,
        board, hammers, felt), dissipated (string and board losses, dampers, felt and shank, the hammer caught on its
        rest), or retired: relative string energy discarded when a quiet key returns to its resting image, or when
        more notes ring than this device holds and the quietest one ends early. When the silent-string bank is active, its signed numerical
        exchange is shown separately and included in the balance. The residual is what the arithmetic fails to close;
        a small residual does not prove that this numerical exchange is physically negligible.</p>
    </div>
  </div>
  <div class="stack lp-side">
    <div class="field lp-detail"><span class="label"><span>Detail</span></span>
      <p class="small muted">Every device plays the same model. Light has a coarser soundboard: a little duller, and it
        leaves a slow device room for more notes.</p></div>
    <dl class="stats lp-stats">
      <div class="stat"><dt>Sounding keys</dt><dd data-s="voices">–</dd></div>
      <div class="stat"><dt>Strings · modes</dt><dd data-s="modes">–</dd></div>
      <div class="stat"><dt>Real time</dt><dd data-s="rtf">–</dd></div>
      <div class="stat"><dt>Latency</dt><dd data-s="latency">–</dd></div>
      <div class="stat"><dt>Underruns</dt><dd data-s="underruns">–</dd></div>
      <div class="stat"><dt>Peak pressure</dt><dd data-s="peak">–</dd></div>
      <div class="stat"><dt>Clipped</dt><dd data-s="clipped">–</dd></div>
      <div class="stat"><dt>Ended early</dt><dd data-s="forced">–</dd></div>
      <div class="stat lp-stat-wide"><dt>Voice budget</dt><dd data-s="quality">–</dd></div>
    </dl>
    <p class="small muted lp-stats-note">Latency is the audio queued ahead of the playhead, plus the sound's travel to
      the microphone 1&nbsp;m above the board, plus your output device. The hammer's 2&nbsp;mm flight to the string adds
      0.4 to 4&nbsp;ms. Peak pressure is at that microphone; 10&nbsp;Pa is digital full scale.</p>
    <div class="refusal lp-refusal" hidden><p></p><pre></pre></div>
  </div>
</div>
<div class="panel lp-honesty"></div>
<div class="sr-only" aria-live="polite" data-announce></div>`;
  }

  private buildKeyboard(): void {
    const scrubKeys = q<HTMLElement>(this.root, '.lp-scrub-keys');
    for (let midi = FIRST; midi <= LAST; midi++) {
      const black = BLACK.has(midi % 12);
      const key = el('div', black ? 'k' : 'w');
      key.dataset.midi = String(midi);
      if (!black && midi % 12 === 0) key.append(el('span', 'lp-oct', noteName(midi)));
      this.kbd.append(key);
      this.keyEls.set(midi, key);
      if (!black) scrubKeys.append(el('i', midi % 12 === 0 ? 'c' : undefined));
    }
  }

  private layoutKeyboard(centre: boolean): void {
    const avail = this.scroll.clientWidth || 320;
    const coarse = window.matchMedia('(pointer: coarse)').matches;
    const ww = Math.max(coarse ? 22 : 15, avail / 52);
    const bw = ww * 0.6;
    let white = 0;
    for (let midi = FIRST; midi <= LAST; midi++) {
      const key = this.keyEls.get(midi);
      if (!key) continue;
      const pitch = midi % 12;
      if (BLACK.has(pitch)) {
        key.style.left = `${(white * ww - bw / 2 + (BLACK_OFFSET[pitch] ?? 0) * bw).toFixed(2)}px`;
        key.style.width = `${bw.toFixed(2)}px`;
      } else {
        key.style.left = `${(white * ww).toFixed(2)}px`;
        key.style.width = `${(ww + 0.5).toFixed(2)}px`;
        white++;
      }
    }
    this.kbd.style.width = `${(52 * ww).toFixed(1)}px`;
    const overflow = 52 * ww > avail + 1;
    q<HTMLElement>(this.root, '.lp-scrub').hidden = !overflow;
    this.root.classList.toggle('lp-narrow', overflow);
    if (centre && overflow) {
      const c4 = this.keyEls.get(60);
      if (c4) this.scroll.scrollLeft = c4.offsetLeft + ww / 2 - avail / 2;
    }
    this.paintScrub();
  }

  private paintScrub(): void {
    const total = this.kbd.offsetWidth || 1;
    const avail = this.scroll.clientWidth;
    const win = q<HTMLElement>(this.root, '.lp-scrub-window');
    win.style.left = `${((this.scroll.scrollLeft / total) * 100).toFixed(2)}%`;
    win.style.width = `${Math.min(100, (avail / total) * 100).toFixed(2)}%`;
  }

  private buildDemos(): void {
    const host = q<HTMLElement>(this.root, '.lp-demos');
    for (const [name, demo] of Object.entries(DEMOS)) {
      const button = el('button', 'btn sm lp-demo', demo.label);
      button.type = 'button';
      button.dataset.demo = name;
      button.disabled = true;
      host.append(button);
    }
  }

  private buildHonesty(info: PianoInfo | null): void {
    const host = q<HTMLElement>(this.root, '.lp-honesty');
    host.replaceChildren();
    // 0 before Start: the text then gives the page's own boards
    const board = info ? info.boardCoordinates : 0;
    const supplied = info && q<HTMLInputElement>(this.root, '.lp-board-file').files?.length;
    const exact = info ? info.boardExactLowModes : 0;
    // Capabilities come from the loaded engine, including older engines without a bank.
    const bank = info?.silentBankHz ?? 0;
    const bankModes = info?.silentBankModes ?? 0;
    const materials = info?.stringMaterials;
    const wavesOn = Boolean(info?.stringStretchingSelected && (info?.stretchWavesKeys ?? 0) > 0);
    const wavesKeys = info?.stretchWavesKeys ?? 0;
    const linearKeys = info?.stretchLinearKeys ?? 0;
    const dormancy = info?.stretchDormancyRatio ?? 0;
    const details = el('details', 'evidence');
    details.append(el('summary', undefined, 'What this live model is — and is not'));
    const body = el('div', 'evidence-body lp-evidence');
    body.append(el('p', undefined, 'The reduced real-time model. It steps the same equations, with the same time discretisation, as FrankenSim\'s offline grand-piano reference, compiled from the reference\'s own source files: stiff strings whose partials follow from tension, bending stiffness, mass and length (never assigned pitches), a moving bridge coupled reciprocally to the soundboard, a felt hammer with crush memory and relaxation solved implicitly against the strings, and sound pressure from the Rayleigh integral over the moving board. What it reduces is listed here, with the measured cost of each reduction.'));
    if (materials) {
      body.append(el('p', undefined, `This engine uses ${materials.importedPacks} imported canonical material packs across ${materials.sections.length} explicit string sections. Their density, elastic modulus and solid bending viscosity determine the line mass, axial and bending stiffness, and Kelvin–Voigt loss of the bonded concentric layers. Their resolved temperature stays fixed during playback. Helical winding and interlayer slip need additional physical models. The measurements below describe the default published-string configuration; imported sections define a different physical instrument.`));
    }
    const lists = el('div', 'lp-incl');
    const column = (title: string, items: string[], cls: string): HTMLElement => {
      const box = el('div');
      box.append(el('h4', undefined, title));
      const list = el('ul', `lp-list ${cls}`);
      for (const item of items) list.append(el('li', undefined, item));
      box.append(list);
      return box;
    };
    lists.append(
      column('In the live model', [
        'All 88 keys of the published scale, 234 speaking strings on the bridge. Struck or silently held keys use every unison string and duplex segment, up to 200 string modes per key (low trichords keep partials to about 5–7 kHz). The reduction for the other keys is described below.',
        !info ? 'The loaded engine reports its silent-string band when it starts.' : bank > 0
          ? `Every other string is on the bridge too: its partials up to ${bank} Hz (${bankModes.toLocaleString('en-US')} of them) move as the bridge drives them, each with its damper and its string losses, and the rest of it is a quasi-static chord (mass and tension). A struck key takes over its partials as they are and returns them when quiet.`
          : 'Every other string stays attached as a quasi-static chord (its mass and tension load the bridge); a key becomes dynamic at its strike and returns to rest when quiet.',
        supplied ? `The selected soundboard supplies all ${board} coordinates, including ${exact} exact low modes. Its source description is shown below.` : board
          ? `One shared soundboard: ${board} coordinates of the Model D board, on the 16-division mesh of the graded offline renders, with its full damping matrix: ${exact} exact modes, plus the ${board - exact} shapes that best reproduce every key's bridge response from there up to 8 kHz (a proper orthogonal decomposition of the 0–2400 Hz slice). Every device plays this board: ${KEYBOARD_BOARDS.full} coordinates, or ${KEYBOARD_BOARDS.light} if you choose Light.`
          : `One shared soundboard: a reduction of the Model D board on the 16-division mesh of the graded offline renders, with its full damping matrix: exact low modes, plus the shapes that best reproduce every key's bridge response up to 8 kHz (a proper orthogonal decomposition of the 0–2400 Hz slice). It has ${KEYBOARD_BOARDS.full} coordinates on every device, or ${KEYBOARD_BOARDS.light} if you choose Light.`,
        'The published hammer shank (rigid rotation plus bending) and RT-0425\'s published felt law: its stiffness on each string of the unison and its rate loss R_H, contact solved implicitly every step.',
        ...(wavesOn ? [
          `Longitudinal string waves on all ${wavesKeys} plain-steel keys (MIDI 41–108, 10 kHz axial band, EA = E·A from scale EI) through symmetric exact half-flows coupled to the soundboard's geometry-derived FSLPBRD2 axial bridge rows${dormancy > 0 ? `, gated dormant below dT/T = ${dormancy.toExponential(0)} with sleep/wake energy booked in the ledger` : ''}.`,
        ] : []),
        'The estimated damper pad on every string up to E6 (four quadrature points), continuous sustain, sostenuto (latching the dampers of held keys), and una corda (the hammer misses the last string of each course). Press silently lifts a key\'s dampers without a hammer strike.',
        'Pressure from the time-domain Rayleigh integral at a microphone 1 m above the board, at a fixed 10 Pa full scale. No samples, no normalisation, no EQ, no reverb.',
      ], 'in'),
      column('Reduced or absent', [
        'One mechanical step per sample at 48 kHz; the offline reference uses four (on A3 that is 0.1 dB of the energy above 2 kHz).',
        !board
          ? `${KEYBOARD_BOARDS.full} board coordinates (Light: ${KEYBOARD_BOARDS.light}) where the offline render keeps 128: the live piano part of Strandbar sits ${BOARD_ERROR_DB[KEYBOARD_BOARDS.full]} dB from the studio render in octave balance on ${KEYBOARD_BOARDS.full} coordinates, ${BOARD_ERROR_DB[KEYBOARD_BOARDS.light]} dB on ${KEYBOARD_BOARDS.light} and ${BOARD_ERROR_DB[128]} dB on 128.`
          : board >= 128
          ? `${board} board coordinates, as many as the offline render: the live piano part of Strandbar on this board is ${BOARD_ERROR_DB[128]} dB from the studio render in octave balance.`
          : `${board} board coordinates instead of the offline render's 128: the live piano part of Strandbar on this board is ${BOARD_ERROR_DB[board] ?? '—'} dB from the studio render in octave balance (128 coordinates: ${BOARD_ERROR_DB[128]} dB).`,
        !info ? 'Strings of silent keys: how much of them moves is stated here once the engine has started.' : bank > 0
          ? `Strings of silent keys, in part: above ${bank} Hz they stay rigid, each partial feels its damper alone (a pad also couples the partials of its string), and they trade work with the board in one explicit step per sample, whose numerical work the ledger shows. Against the same partials attached as full strings an A3 strike differs by −48 dB with the dampers down and −54 dB under the pedal. With them an A3 mf strike decays early at −14.9 dB/s (offline −14.8, on the same board) and has 0.6 dB more energy above 2 kHz than offline; held as rigid chords it decayed at −7.1 dB/s with 2.4 dB less. Higher notes lean on the silent partials above the band: C6 has 1.8 dB less energy above 2 kHz, and decays early 1.4 dB/s more slowly, than with every silent partial to 2.4 kHz moving (a 1200 Hz band leaves 1.0 dB and matches the decay, for about a fifth more computation). A key you hold down silently (Press silently) joins with all its partials.`
          : 'Strings of silent keys stay on the bridge as rigid chords: their mass and tension load it, but they do not move. Offline, on the same board, they move: their partials near the struck note\'s partials take about 13 % of an A3 mf strike into their dampers, and above each of their partials that partial\'s share of their mass no longer loads the bridge. So the live A3 decays more slowly early on (−7.1 against −14.8 dB/s) and has 2.4 dB less energy above 2 kHz. A key you hold down silently (Press silently) is not reduced: its strings join from rest and ring along with what you play.',
        `The engine admits up to ${info ? info.maxSoundingKeys : 24} keys. ${this.client?.limit ? this.holds(this.client) : 'Start measures a large and a small chord to set the voice budget.'} When a new strike exceeds that budget, the quietest note can end even if its key is held. “Ended early” counts those notes and the ledger records their remaining energy as retired. Each sounding note keeps all its string modes.`,
        wavesOn
          ? `Longitudinal string waves cover the ${wavesKeys} plain-steel keys (MIDI 41–108) only; the ${linearKeys} wound bass keys (MIDI 21–40) remain linear until wound axial rigidity EA is measured. Measured V8 cost on the sustained comping probe is +42 to +46 µs/step (1.85–2.63× linear across 128–32 board coordinates, with the dT/T = 10⁻⁶ dormancy gate), exceeding the +27.6 µs/step cost of stepping from 32 to 128 board coordinates.`
          : 'Strings stay linear by default; opt-in longitudinal string waves cover the 68 plain-steel keys (MIDI 41–108, 10 kHz axial band, dT/T = 10⁻⁶ dormancy gate) while the 20 wound bass keys (MIDI 21–40) stay linear until wound axial rigidity EA is measured. Measured V8 cost is +42 to +46 µs/step on the sustained comping probe (1.85–2.63× linear across 128–32 board coordinates), exceeding the +27.6 µs/step cost of stepping from 32 to 128 board coordinates.',
        'No key or action beyond the shank, no room, lid or case, no air loading of the board. Una corda shifts no felt: the hammer meets the same felt card on fewer strings.',
      ], 'out'),
    );
    body.append(lists);
    body.append(el('h4', undefined, 'Checked against the offline reference'));
    body.append(el('p', undefined, 'The comparisons below concern specific isolated-key kernels and labelled offline renders. They are not a real-instrument fidelity score for the live engine loaded in this tab. Its soundboard reduction and silent-string bank also affect the result.'));
    body.append(el('p', undefined, 'With nothing but one key on the bridge, the live kernel and the reference engine (the same source files) agree on bridge velocity to within 4 × 10⁻¹² relative over one second, for eight keys at three hammer speeds, with the default published string, felt and hammer laws; their energy books agree to about ten digits. That configuration reproduces the native build sample for sample on an isolated C6; on A3 one sample in 144,000 differs, by one float32 step (7.5 × 10⁻⁹ of full scale). Against the full offline render, the first 15 partials of A3 mf sit within 3 cents on every board and the fitted inharmonicity is 2.41–2.44 × 10⁻⁴ (offline 2.41 × 10⁻⁴). Against the offline render with the live physics on the 128-coordinate board (no air loading, no string waves) they sit within 0.4 cents on 64 and 128 coordinates and within 2.5 on the others.'));
    const chips = (title: string, cls: string, items: string[]): HTMLElement => {
      const row = el('div', 'lp-chiprow');
      row.append(el('h4', undefined, title));
      const list = el('div', 'chips');
      for (const item of items) list.append(el('span', `chip ${cls}`, item));
      row.append(list);
      return row;
    };
    body.append(
      chips('Published', 'pub', ['RT-0425 string scale, 84 keys', 'RT-0425 hammer mass, exponent, stiffness, dissipation', ...(materials ? [] : ['RT-0425 string losses']), 'RT-0425 bridge coupling points', 'Model D dimensions', 'Model D board drawing (Boutillon et al.)', 'Hammer shank geometry (Chabassier & Durufle)']),
      chips('Estimated', 'est', ['4 end keys of the scale', 'Unison detune 0.8 cents', 'Damper pads, 0.4 N s/m', ...(!supplied ? ['Board damping 1.5 %'] : []), 'Rib and bridge widths']),
      chips('Not modelled live', 'not', [...(!info ? [] : bank > 0 ? [`Silent strings above ${bank} Hz`] : ['Silent-string resonance', 'Silent-string damper loss']), ...(wavesOn ? ['Wound-string longitudinal waves (MIDI 21–40)'] : ['Wound-string longitudinal waves (MIDI 21–40)', 'Plain-steel longitudinal waves (opt-in)']), ...(!board ? [`Board above ${KEYBOARD_BOARDS.full} coordinates`] : board < 128 ? [`Board above ${board} coordinates`] : []), 'Action beyond the shank', 'Room, lid, case']),
    );
    if (info) {
      const prov = el('p', 'small muted');
      prov.textContent = `Engine statement: ${info.boardCoordinates} board coordinates (${info.boardExactLowModes} exact); ${info.speakingStrings} strings on the bridge; ${info.tablePartials.toLocaleString('en-US')} partials in the string tables; microphone at ${info.microphoneM.join(', ')} m.${info.hammerLaw ? ` Hammers: ${info.hammerLaw}.` : ''}${info.stringDamping ? ` String loss: ${info.stringDamping}.` : ''} Board: ${info.boardProvenance}.`;
      body.append(prov);
    }
    details.append(body);
    host.append(details);
  }

  // ------------------------------------------------------------------ wiring
  private listen<K extends keyof WindowEventMap>(target: Window, type: K, fn: (e: WindowEventMap[K]) => void, options?: AddEventListenerOptions): void;
  private listen<K extends keyof DocumentEventMap>(target: Document, type: K, fn: (e: DocumentEventMap[K]) => void, options?: AddEventListenerOptions): void;
  private listen(target: Window | Document, type: string, fn: (e: Event) => void, options?: AddEventListenerOptions): void {
    target.addEventListener(type, fn, options);
    this.cleanups.push(() => target.removeEventListener(type, fn, options));
  }

  private wire(): void {
    q<HTMLButtonElement>(this.root, '.lp-start').addEventListener('click', () => void this.start());
    q<HTMLInputElement>(this.root, '.lp-material-enabled').addEventListener('change', () => this.syncMaterialControls());
    q<HTMLInputElement>(this.root, '.lp-board-file').addEventListener('change', () => this.syncMaterialControls());
    q<HTMLInputElement>(this.root, '.lp-material-packs').addEventListener('change', (event) => {
      const files = Array.from((event.target as HTMLInputElement).files ?? []);
      q<HTMLElement>(this.root, '.lp-material-index').textContent = files.length
        ? files.map((file, index) => `${index}: ${file.name} (${file.size.toLocaleString('en-US')} bytes)`).join('\n')
        : 'Material indices will appear here in file selection order.';
    });

    for (const button of this.root.querySelectorAll<HTMLButtonElement>('.lp-view button')) {
      button.addEventListener('click', () => {
        this.stage.view = (button.dataset.view as PianoView) ?? 'strings';
        this.syncView();
        this.stage.draw(0);
      });
    }

    // hammer speed source
    const speed = q<HTMLInputElement>(this.root, '.lp-speed');
    const paintSpeed = (): void => {
      this.fixedSpeed = Number(speed.value);
      speed.style.setProperty('--fill', `${(((this.fixedSpeed - 0.3) / 4.2) * 100).toFixed(1)}%`);
      if (this.touchMode === 'fixed') setText(q(this.root, '.lp-speed-out'), `${this.fixedSpeed.toFixed(1)} m/s`);
    };
    speed.addEventListener('input', paintSpeed);
    paintSpeed();
    for (const button of this.root.querySelectorAll<HTMLButtonElement>('.lp-touch-mode button')) {
      button.addEventListener('click', () => {
        this.touchMode = button.dataset.touch === 'fixed' ? 'fixed' : 'position';
        for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-touch-mode button')) {
          b.setAttribute('aria-pressed', String(b === button));
        }
        setText(q(this.root, '.lp-speed-out'), this.touchMode === 'fixed' ? `${this.fixedSpeed.toFixed(1)} m/s` : 'from key position');
        this.root.classList.toggle('lp-fixed', this.touchMode === 'fixed');
      });
    }

    // pedal
    const pedalRange = q<HTMLInputElement>(this.root, '.lp-pedal-range');
    pedalRange.addEventListener('input', () => this.setPedal(Number(pedalRange.value), 'ui'));
    q<HTMLButtonElement>(this.root, '.lp-pedal-btn').addEventListener('click', () => this.setPedal(this.localPedals.sustain > 0 ? 0 : 1, 'ui'));
    q<HTMLButtonElement>(this.root, '.lp-sostenuto-btn').addEventListener('click', () => this.setSostenuto(!this.localPedals.sostenuto));
    q<HTMLButtonElement>(this.root, '.lp-una-btn').addEventListener('click', () => this.setUnaCorda(!this.localPedals.unaCorda));
    q<HTMLButtonElement>(this.root, '.lp-silent-btn').addEventListener('click', () => {
      this.silentKeys = !this.silentKeys;
      q<HTMLButtonElement>(this.root, '.lp-silent-btn').setAttribute('aria-pressed', String(this.silentKeys));
    });
    this.paintPedal();

    // MIDI
    if (typeof navigator.requestMIDIAccess === 'function') {
      q<HTMLElement>(this.root, '.lp-midi').hidden = false;
      q<HTMLButtonElement>(this.root, '.lp-midi-btn').addEventListener('click', () => {
        if (this.midiStatus === 'connected' || this.midiStatus === 'connecting' || this.midiStatus === 'waiting') {
          this.midiInput.disconnect();
        } else void this.connectMidi();
      });
      const input = q<HTMLSelectElement>(this.root, '.lp-midi-input');
      input.addEventListener('change', () => { if (input.value) this.midiInput.select(input.value); });
      const channel = q<HTMLSelectElement>(this.root, '.lp-midi-channel');
      channel.addEventListener('change', () => this.midiPerformance.selectChannel(
        channel.value === 'pitched' ? 'pitched' : Number(channel.value),
      ));
    }

    // keyboard strip: pointer capture per pointer, glissando by hit-testing
    this.kbd.addEventListener('pointerdown', (e) => this.onPointerDown(e));
    this.kbd.addEventListener('pointermove', (e) => this.onPointerMove(e));
    const end = (e: PointerEvent): void => this.onPointerEnd(e);
    this.kbd.addEventListener('pointerup', end);
    this.kbd.addEventListener('pointercancel', end);
    this.kbd.addEventListener('lostpointercapture', end);
    this.kbd.addEventListener('contextmenu', (e) => e.preventDefault());
    this.scroll.addEventListener('scroll', () => this.paintScrub(), { passive: true });
    this.wireScrub();

    // demos
    for (const button of this.root.querySelectorAll<HTMLButtonElement>('.lp-demo')) {
      button.addEventListener('click', () => void this.runDemo(button.dataset.demo ?? ''));
    }
    q<HTMLButtonElement>(this.root, '.lp-demo-stop').addEventListener('click', this.cancelDemo);
    this.cleanups.push(registerPlayer(this.cancelDemo));

    // computer keyboard
    this.listen(window, 'keydown', (e) => this.onKeyDown(e));
    this.listen(window, 'keyup', (e) => this.onKeyUp(e));

    // lifecycle
    this.listen(window, 'blur', () => this.silence());
    this.listen(window, 'pagehide', () => this.dispose());
    this.listen(document, 'visibilitychange', () => {
      if (document.hidden) {
        this.silence();
      } else if (this.client) {
        void resumeContext().catch(() => undefined);
      }
      this.syncSnapshots();
    });
    const onMotion = (): void => {
      this.stage.reducedMotion = this.reduced.matches;
      this.stage.draw(0);
    };
    this.reduced.addEventListener('change', onMotion);
    this.cleanups.push(() => this.reduced.removeEventListener('change', onMotion));

    const resize = new ResizeObserver(() => {
      this.stage.resize();
      this.syncView();
      this.layoutKeyboard(false);
      this.stage.draw(0);
    });
    resize.observe(this.stageEl);
    resize.observe(this.scroll);
    this.cleanups.push(() => resize.disconnect());
    const io = new IntersectionObserver((entries) => {
      this.visible = entries.some((entry) => entry.isIntersecting);
      this.syncSnapshots();
    }, { rootMargin: '80px 0px' });
    io.observe(this.root);
    this.cleanups.push(() => io.disconnect());
  }

  private wireScrub(): void {
    const scrub = q<HTMLElement>(this.root, '.lp-scrub');
    let active = -1;
    const seek = (e: PointerEvent): void => {
      const rect = scrub.getBoundingClientRect();
      const t = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.scroll.scrollLeft = t * this.kbd.offsetWidth - this.scroll.clientWidth / 2;
    };
    scrub.addEventListener('pointerdown', (e) => {
      active = e.pointerId;
      scrub.setPointerCapture(e.pointerId);
      seek(e);
    });
    scrub.addEventListener('pointermove', (e) => { if (e.pointerId === active) seek(e); });
    const stop = (e: PointerEvent): void => { if (e.pointerId === active) active = -1; };
    scrub.addEventListener('pointerup', stop);
    scrub.addEventListener('pointercancel', stop);
  }

  private syncView(): void {
    const split = this.stage.split;
    q<HTMLElement>(this.root, '.lp-view').hidden = split;
    for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-view button')) {
      b.setAttribute('aria-pressed', String(b.dataset.view === this.stage.view));
    }
  }

  // ------------------------------------------------------------------ start
  private syncMaterialControls(): void {
    const enabled = q<HTMLInputElement>(this.root, '.lp-material-enabled');
    const boardInput = q<HTMLInputElement>(this.root, '.lp-board-file');
    const waves = q<HTMLInputElement>(this.root, '.lp-waves-enabled');
    enabled.disabled = this.starting || this.client !== null;
    boardInput.disabled = enabled.disabled;
    q<HTMLFieldSetElement>(this.root, '.lp-material-fields').disabled = enabled.disabled || !enabled.checked;
    const customOverride = enabled.checked || Boolean(boardInput.files?.length);
    if (customOverride) waves.checked = false;
    waves.disabled = enabled.disabled || customOverride;
  }

  private async readStringMaterials(): Promise<PianoStringMaterials | undefined> {
    if (!q<HTMLInputElement>(this.root, '.lp-material-enabled').checked) return undefined;
    const files = Array.from(q<HTMLInputElement>(this.root, '.lp-material-packs').files ?? []);
    if (!files.length || files.length > 128 || files.some((file) => file.size === 0)
        || files.reduce((sum, file) => sum + file.size, 0) > 16 * 1024 * 1024) {
      throw new RangeError('Select 1–128 nonempty canonical material packs, with at most 16 MiB in total.');
    }
    const geometryFile = q<HTMLInputElement>(this.root, '.lp-material-geometry').files?.[0];
    if (!geometryFile || !geometryFile.size || geometryFile.size > 256 * 1024) {
      throw new RangeError('Select a nonempty concentric geometry CSV of at most 256 KiB.');
    }
    const name = (selector: string, label: string): string => {
      const value = q<HTMLInputElement>(this.root, selector).value;
      if (!value || value !== value.trim() || new TextEncoder().encode(value).length > 128) {
        throw new RangeError(`Enter the exact ${label}, with no surrounding spaces and at most 128 UTF-8 bytes.`);
      }
      return value;
    };
    const positive = (selector: string, label: string): number => {
      const value = q<HTMLInputElement>(this.root, selector).valueAsNumber;
      if (!Number.isFinite(value) || value <= 0) throw new RangeError(`Enter a finite positive ${label}.`);
      return value;
    };
    const temperatureAxis = name('.lp-material-t-axis', 'temperature-axis name');
    const frequencyAxis = name('.lp-material-f-axis', 'cyclic-frequency-axis name');
    const viscosityProperty = name('.lp-material-viscosity', 'solid-viscosity property name');
    const temperatureK = positive('.lp-material-t', 'string temperature in kelvin');
    const frequencyHz = positive('.lp-material-f', 'source query frequency in hertz');
    if (temperatureAxis === frequencyAxis) throw new RangeError('The temperature and frequency axes must have distinct names.');
    const [geometry, packs] = await Promise.all([geometryFile.text(), Promise.all(files.map((file) => file.arrayBuffer()))]);
    return { packs, geometry, temperatureAxis, temperatureK, viscosityProperty, frequencyAxis, frequencyHz };
  }

  private async start(): Promise<void> {
    if (this.starting || this.client || this.disposed) return;
    this.starting = true;
    const detail = this.detail.value;
    const button = q<HTMLButtonElement>(this.root, '.lp-start');
    const status = q<HTMLElement>(this.root, '.lp-note-status');
    button.disabled = true;
    this.syncMaterialControls();
    status.textContent = 'Starting the audio clock…';
    try {
      const ctx = await resumeContext();
      const file = q<HTMLInputElement>(this.root, '.lp-board-file').files?.[0];
      if (file && (!file.size || file.size > 64 * 1024 * 1024)) {
        throw new RangeError('Choose a nonempty soundboard file of at most 64 MiB.');
      }
      const [boardBytes, stringMaterials] = await Promise.all([file?.arrayBuffer(), this.readStringMaterials()]);
      if (this.disposed) return;
      status.textContent = `Loading the ${boardBytes ? 'selected soundboard' : 'engine'}, assembling 88 keys and measuring how many notes this device holds…`;
      const plainSteelWaves = !boardBytes && !stringMaterials && q<HTMLInputElement>(this.root, '.lp-waves-enabled').checked;
      this.options = { ...(boardBytes ? { boardBytes } : { boardCoordinates: KEYBOARD_BOARDS[detail] }),
        ...(stringMaterials ? { stringMaterials } : {}),
        ...(plainSteelWaves ? { plainSteelWaves: true } : {}) };
      const client = await LivePianoClient.create(ctx, this.options);
      if (this.disposed) {
        client.dispose();
        return;
      }
      this.client = client;
      this.stage.setBoard(client.board);
      this.stage.setGeometry(client.keyGeometry);
      client.onSnapshot((s) => this.onSnapshot(s));
      client.onStats((s) => this.onStats(s));
      client.onError((e) => this.onRefusal(e));
      q<HTMLElement>(this.root, '.lp-note').hidden = true;
      for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-demo')) b.disabled = false;
      this.buildHonesty(client.info);
      this.root.classList.add('lp-running');
      // A fresh engine has no key held: a sostenuto left down could catch nothing.
      this.localPedals.sostenuto = false;
      this.syncPedals(true);
      const few = client.limit !== undefined && (client.limit.short || client.limit.notes < 4);
      this.announce(`Live piano ready in ${Math.round(client.initMs)} milliseconds. ${few ? this.holds(client) : 'Play the keys, or use the computer keyboard.'}`, few);
      this.syncSnapshots();
      // A browser that already allows MIDI needs no second click: the keyboard plays now.
      void this.midiInput.connectIfAllowed();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      status.textContent = `The engine did not start: ${message}`;
      button.disabled = false;
      button.textContent = 'Try again';
    } finally {
      this.starting = false;
      this.syncMaterialControls();
    }
    if (detail !== this.detail.value) this.redetail(); // chosen while the engine was loading
  }

  /** The visitor chose another detail: a playing piano is built again on that board and starts at rest. */
  private redetail(): void {
    if (!this.client || this.starting || this.disposed) return;
    if (q<HTMLInputElement>(this.root, '.lp-board-file').files?.length) {
      this.announce('Your soundboard file sets the detail of this piano.', true);
      return;
    }
    this.silence();
    this.client.dispose();
    this.client = null;
    this.queue.length = 0;
    this.lastShown = null;
    this.stage.clear();
    this.stage.draw(0);
    this.lastStats = null;
    for (const stat of this.root.querySelectorAll('[data-s]')) stat.textContent = '–';
    this.root.classList.remove('lp-running');
    for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-demo')) b.disabled = true;
    q<HTMLElement>(this.root, '.lp-note').hidden = false;
    void this.start();
  }

  /** What this device can play at once, in words. */
  private holds(client: LivePianoClient): string {
    const limit = client.limit;
    if (!limit) return '';
    const notes = `${limit.notes} ${limit.notes === 1 ? 'note' : 'notes'}`;
    if (!limit.short) return `The measured budget is about ${notes} at this detail.`;
    const probe = limit.probe;
    const speed = probe && probe.load > 1
      ? `The ${probe.notes}-note test ran at ${(1 / probe.load).toFixed(2)}× real time.`
      : 'The test left little room for other work.';
    return `${speed} The minimum budget allows about ${notes}. Sound may drop out.`;
  }

  private nudgeStart(): void {
    const status = q<HTMLElement>(this.root, '.lp-note-status');
    if (!this.client && !this.starting) status.textContent = 'Press “Start the live piano” first.';
  }

  // ------------------------------------------------------------------ notes
  /** Strike (counted per key: a key already down is not struck again). */
  press(midi: number, speed: number, _source: 'pointer' | 'kbd' | 'midi'): void {
    if (!this.client || midi < FIRST || midi > LAST) return;
    this.cancelDemo();
    const count = this.down.get(midi) ?? 0;
    this.down.set(midi, count + 1);
    if (count > 0) return;
    this.soundKey(midi, speed, this.silentKeys);
  }

  /** MIDI re-strikes are gestures, not additional holds on an already-owned key. */
  private pressMidi(midi: number, speed: number, acquireHold: boolean): void {
    if (!this.client) return;
    this.cancelDemo();
    if (acquireHold) this.down.set(midi, (this.down.get(midi) ?? 0) + 1);
    this.soundKey(midi, speed, this.silentKeys);
  }

  private soundKey(midi: number, speed: number, silent: boolean): void {
    if (silent) {
      this.client?.silentKeyDown(midi);
      this.keyEls.get(midi)?.classList.add('on');
      setText(q(this.root, '.lp-speed-out'), `${noteName(midi)} held down silently`);
      return;
    }
    const v = Math.max(0.05, Math.min(8, speed));
    this.client?.noteOn(midi, v);
    this.keyEls.get(midi)?.classList.add('on');
    setText(q(this.root, '.lp-speed-out'), `${noteName(midi)} at ${v.toFixed(2)} m/s`);
  }

  release(midi: number, _source: 'pointer' | 'kbd' | 'midi', velocity = 0): void {
    const count = this.down.get(midi) ?? 0;
    if (count <= 0) return;
    if (count > 1) {
      this.down.set(midi, count - 1);
      return;
    }
    this.down.delete(midi);
    this.client?.noteOff(midi, velocity);
    this.keyEls.get(midi)?.classList.remove('on');
  }

  setPedal(value: number, _source: 'ui' | 'space'): void {
    this.localPedals.sustain = Math.max(0, Math.min(1, value));
    this.syncPedals();
  }

  private paintPedal(travel = this.pedal): void {
    const range = q<HTMLInputElement>(this.root, '.lp-pedal-range');
    range.value = String(travel);
    range.style.setProperty('--fill', `${(travel * 100).toFixed(0)}%`);
    q<HTMLButtonElement>(this.root, '.lp-pedal-btn').setAttribute('aria-pressed', String(travel > 0));
    setText(q(this.root, '.lp-pedal-out'), travel === 0 ? 'up' : travel === 1 ? 'down' : `${Math.round(travel * 100)} % travel`);
  }

  /** Pressing it latches the dampers of the keys held down at that moment (engine `set_sostenuto`). */
  setSostenuto(on: boolean): void {
    this.localPedals.sostenuto = on;
    this.syncPedals();
  }

  /** Strikes that start while it is down miss the last string of each course. */
  setUnaCorda(on: boolean): void {
    this.localPedals.unaCorda = on;
    this.syncPedals();
  }

  private syncPedals(force = false): void {
    this.cancelDemo();
    const pedals = combinePianoPedals(this.localPedals, this.midiPedals);
    if (force || pedals.sustain !== this.pedal) this.client?.sustain(pedals.sustain);
    if (force || pedals.sostenuto !== this.sostenuto) this.client?.sostenuto(pedals.sostenuto);
    if (force || pedals.unaCorda !== this.unaCorda) this.client?.unaCorda(pedals.unaCorda);
    this.pedal = pedals.sustain;
    this.sostenuto = pedals.sostenuto;
    this.unaCorda = pedals.unaCorda;
    this.paintPedal();
    q<HTMLButtonElement>(this.root, '.lp-sostenuto-btn').setAttribute('aria-pressed', String(this.sostenuto));
    q<HTMLButtonElement>(this.root, '.lp-una-btn').setAttribute('aria-pressed', String(this.unaCorda));
  }

  /** Every key up, the pedals up, the engine told so (blur, hidden tab). */
  private silence(): void {
    this.cancelDemo();
    this.midiPerformance.reset();
    for (const [pointer] of this.pointerKeys) {
      try { this.kbd.releasePointerCapture(pointer); } catch { /* not captured */ }
    }
    this.pointerKeys.clear();
    this.codeKeys.clear();
    this.down.clear();
    for (const key of this.keyEls.values()) key.classList.remove('on');
    this.pedal = 0;
    this.pedalBeforeSpace = 0;
    this.localPedals = { sustain: 0, sostenuto: false, unaCorda: false };
    this.midiPedals = { sustain: 0, sostenuto: false, unaCorda: false };
    this.paintPedal();
    this.client?.allNotesOff(); // lifts sostenuto and una corda too
    this.sostenuto = false;
    this.unaCorda = false;
    q<HTMLButtonElement>(this.root, '.lp-sostenuto-btn').setAttribute('aria-pressed', 'false');
    q<HTMLButtonElement>(this.root, '.lp-una-btn').setAttribute('aria-pressed', 'false');
  }

  private keyFromPoint(x: number, y: number): number | null {
    const hit = document.elementFromPoint(x, y)?.closest<HTMLElement>('[data-midi]');
    if (!hit || !this.kbd.contains(hit)) return null;
    return Number(hit.dataset.midi);
  }

  private speedAt(midi: number, clientY: number): number {
    if (this.touchMode === 'fixed') return this.fixedSpeed;
    const key = this.keyEls.get(midi);
    if (!key) return this.fixedSpeed;
    const rect = key.getBoundingClientRect();
    const t = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    return SPEED_MIN + (SPEED_MAX - SPEED_MIN) * t;
  }

  private onPointerDown(e: PointerEvent): void {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if (!this.client) {
      this.nudgeStart();
      return;
    }
    e.preventDefault();
    try { this.kbd.setPointerCapture(e.pointerId); } catch { /* synthetic pointer */ }
    const midi = this.keyFromPoint(e.clientX, e.clientY);
    if (midi === null) return;
    this.pointerKeys.set(e.pointerId, midi);
    this.press(midi, this.speedAt(midi, e.clientY), 'pointer');
  }

  private onPointerMove(e: PointerEvent): void {
    const current = this.pointerKeys.get(e.pointerId);
    if (current === undefined) return;
    const midi = this.keyFromPoint(e.clientX, e.clientY);
    if (midi === null || midi === current) return;
    this.release(current, 'pointer');
    this.pointerKeys.set(e.pointerId, midi);
    this.press(midi, this.speedAt(midi, e.clientY), 'pointer');
  }

  private onPointerEnd(e: PointerEvent): void {
    const current = this.pointerKeys.get(e.pointerId);
    if (current === undefined) return;
    this.pointerKeys.delete(e.pointerId);
    this.release(current, 'pointer');
  }

  private onKeyDown(e: KeyboardEvent): void {
    if (!this.client || !this.visible || e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (!e.repeat) {
        this.pedalBeforeSpace = this.localPedals.sustain;
        this.setPedal(1, 'space');
      }
      return;
    }
    if (e.code === 'KeyZ' || e.code === 'KeyX') {
      e.preventDefault();
      if (!e.repeat) {
        this.octave = Math.max(1, Math.min(7, this.octave + (e.code === 'KeyZ' ? -1 : 1)));
        const low = 12 * (this.octave + 1);
        setText(q(this.root, '.lp-range'), `${noteName(low)}–${noteName(Math.min(LAST, low + 16))}`);
      }
      return;
    }
    const offset = KEY_OFFSETS[e.code];
    if (offset === undefined) return;
    e.preventDefault();
    if (e.repeat || this.codeKeys.has(e.code)) return;
    const midi = 12 * (this.octave + 1) + offset;
    if (midi < FIRST || midi > LAST) return;
    this.codeKeys.set(e.code, midi);
    this.press(midi, this.fixedSpeed, 'kbd');
  }

  private onKeyUp(e: KeyboardEvent): void {
    if (e.code === 'Space') {
      if (this.client && this.visible && !isTyping(e.target)) {
        e.preventDefault();
        this.setPedal(this.pedalBeforeSpace, 'space');
      }
      return;
    }
    const midi = this.codeKeys.get(e.code);
    if (midi === undefined) return;
    this.codeKeys.delete(e.code);
    this.release(midi, 'kbd');
  }

  private async connectMidi(): Promise<void> {
    if (this.disposed) return;
    const out = q<HTMLElement>(this.root, '.lp-midi-out');
    if (!this.client) {
      out.textContent = 'start the piano first';
      return;
    }
    await this.midiInput.connect();
  }

  private paintMidi(state: MidiInputState): void {
    if (this.disposed) return;
    this.midiStatus = state.status;
    const out = q<HTMLElement>(this.root, '.lp-midi-out');
    out.textContent = state.message;
    out.title = state.message;
    const input = q<HTMLSelectElement>(this.root, '.lp-midi-input');
    const options = state.inputs.map(({ id, name }) => {
      const option = el('option', undefined, name);
      option.value = id;
      return option;
    });
    if (state.selectedId && !state.inputs.some(({ id }) => id === state.selectedId)) {
      const option = el('option', undefined, 'Selected input disconnected');
      option.value = state.selectedId;
      options.unshift(option);
    } else if (!options.length) {
      const option = el('option', undefined, 'No input connected');
      option.value = '';
      options.push(option);
    }
    input.replaceChildren(...options);
    input.value = state.selectedId ?? '';
    input.disabled = state.inputs.length === 0;
    q<HTMLButtonElement>(this.root, '.lp-midi-btn').textContent = state.status === 'connecting'
      ? 'Cancel MIDI connection' : state.status === 'connected' || state.status === 'waiting'
      ? 'Disconnect MIDI' : 'Connect MIDI';
  }

  // ------------------------------------------------------------------ demos
  private async runDemo(name: string): Promise<void> {
    const demo = DEMOS[name];
    const score = exercises[name];
    if (!demo || !score || !this.client) return;
    claimPlayback(this.cancelDemo);
    this.silence();
    const { signal } = this.demo = new AbortController();
    this.syncSnapshots();
    const message = q<HTMLElement>(this.root, '.lp-demo-text');
    setText(message, 'Preparing the complete score on your piano…');
    q<HTMLElement>(this.root, '.lp-demo-stop').hidden = false;
    for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-demo')) {
      b.classList.toggle('is-running', b.dataset.demo === name);
    }
    const fail = (error: unknown) => {
      if (signal.aborted) return;
      this.cancelDemo();
      this.announce(`The example stopped. ${error instanceof Error ? error.message : String(error)}`, true);
    };
    try {
      const ctx = await resumeContext();
      if (signal.aborted) return;
      const mix = await createLiveMix(ctx, ctx.destination);
      if (signal.aborted) { mix.dispose(); return; }
      let lane: PianoLane | undefined;
      signal.addEventListener('abort', () => {
        // Allow the mixer's five-millisecond ramp to finish before disconnecting.
        mix.hold();
        window.setTimeout(() => { lane?.dispose(); mix.dispose(); }, 20);
      });
      const ahead = new ScoreAhead(mix, wait => {
        setText(message, wait ? `Computing the complete score${wait.seconds === null ? '…' : ' · ' + aboutTime(wait.seconds)}` : demo.text);
      });
      signal.addEventListener('abort', () => ahead.dispose());
      // The same construction, without the interactive worker's measured voice limit.
      lane = new PianoLane(mix, { options: this.options, chunk: 512, handOver: 48000, snapshotHz: 30 });
      lane.onFailure = fail;
      lane.onStats = s => {
        if (s.refusedNoteOns || s.forcedRetirements) fail('The piano could not keep every note.');
        else if (s.stretchOutOfDomain) fail('Motion exceeded the selected string model’s bounds.');
      };
      await lane.ready;
      if (signal.aborted) return;
      const snaps: { frame: number; data: Float32Array }[] = [];
      lane.onSnapshot = (frame, data, epoch) => {
        if (epoch === ahead.epoch) snaps.push({ frame, data });
      };
      let end = 0;
      if (!await ahead.start([['piano', lane]], start => {
        // Leave a second for the dampers and receiver after the last gesture.
        end = start + score[score.length - 1]!.frame + 48000;
        return { end, play: () => ({ events: score.map(e => ({ ...e, frame: start + e.frame })) }) };
      }) || signal.aborted) return;
      const delay = this.client?.latencyEstimateMs();
      const offset = delay ? 48 * (delay.receiverMs + delay.outputMs) : 0;
      const tick = () => {
        if (signal.aborted) return;
        // Follow the mix clock through any holds. A waiting score has rendered
        // future states that must not yet be displayed or counted as heard.
        const now = mix.frame(ctx.currentTime * 48000 - offset);
        let last;
        while (snaps.length && snaps[0]!.frame <= now) last = snaps.shift();
        if (last && this.running()) this.showExercise(parsePianoSnapshot(last.data));
        if (now >= end) this.cancelDemo();
        else requestAnimationFrame(tick);
      };
      tick();
    } catch (error) {
      fail(error);
    }
  }

  private showExercise(s: PianoSnapshot): void {
    const held = new Set(s.keys.filter(k => k.held).map(k => k.midi));
    for (const [midi, key] of this.keyEls) key.classList.toggle('on', held.has(midi));
    this.paintPedal(s.sustain);
    this.show(s, performance.now());
    const value = (id: string, v: string) => setText(q(this.root, `[data-s="${id}"]`), v);
    value('voices', String(s.keys.length));
    value('modes', `${s.dynamicStrings} · ${s.dynamicModes}`);
    value('peak', `${s.peakPa.toFixed(2)} Pa`);
    value('forced', String(s.forcedRetirements));
    value('quality', 'Full score');
    for (const id of ['rtf', 'latency', 'underruns', 'clipped']) value(id, '–');
  }

  private cancelDemo = (): void => {
    if (!this.demo) return;
    this.demo.abort();
    this.demo = null;
    setText(q(this.root, '.lp-demo-text'), 'Ready to play. Press a key or choose another example.');
    this.paintPedal();
    for (const key of this.keyEls.values()) key.classList.remove('on', 'held');
    this.sounding.clear();
    if (this.client?.stats) this.onStats(this.client.stats);
    q<HTMLElement>(this.root, '.lp-demo-stop').hidden = true;
    for (const b of this.root.querySelectorAll<HTMLButtonElement>('.lp-demo')) b.classList.remove('is-running');
    this.syncSnapshots();
  };

  // ------------------------------------------------------------------ engine reports
  private onSnapshot(snapshot: PianoSnapshot): void {
    if (this.demo || !this.running()) return;
    const latency = this.client?.latencyEstimateMs();
    // Show each state when it is heard: after the queued audio, the
    // receiver's travel and filter delay, and the output device.
    const delay = snapshot.aheadMs + (latency ? latency.receiverMs + latency.outputMs : 0);
    this.queue.push({ due: performance.now() + delay, snapshot });
    if (this.queue.length > 24) this.queue.splice(0, this.queue.length - 24);
    this.kick();
  }

  private onStats(stats: PianoStats): void {
    if (this.demo) return;
    const previous = this.lastStats;
    this.lastStats = stats;
    const set = (key: string, html: string): void => {
      const node = this.root.querySelector(`[data-s="${key}"]`);
      if (node && node.innerHTML !== html) node.innerHTML = html;
    };
    const latency = this.client?.latencyEstimateMs();
    set('voices', String(stats.voices));
    set('modes', `${stats.dynamicStrings}<small>·</small>${stats.dynamicModes.toLocaleString('en-US')}`);
    set('rtf', stats.realtimeFactor ? `${stats.realtimeFactor.toFixed(2)}<small>×</small>` : '–');
    set('latency', latency ? `${latency.totalMs.toFixed(0)}<small>ms</small>` : '–');
    set('underruns', String(stats.underruns));
    set('peak', `${stats.peakPa.toFixed(2)}<small>Pa</small>`);
    set('clipped', String(stats.clippedSamples));
    set('forced', String(stats.forcedRetirements));
    const holds = this.client?.limit;
    set('quality', `${holds ? `about ${holds.notes} <small>${holds.notes === 1 ? 'note' : 'notes'} · </small>` : ''}${stats.quality.maxDynamicModes.toLocaleString('en-US')} <small>modes</small>`);
    if ((stats.stretchOutOfDomain ?? 0) > 0 && (previous?.stretchOutOfDomain ?? 0) === 0) {
      this.announce('String motion exceeded the supplied slope/strain bounds or lost positive tension. Playback has included motion outside the selected extension model\'s valid range.', true);
    } else if (previous) {
      const now = performance.now();
      if (stats.forcedRetirements > previous.forcedRetirements && now - this.lastAnnounce > 4000) {
        this.announce(`${this.client ? `${this.holds(this.client)} ` : ''}The quietest one ended early (${stats.forcedRetirements} so far); its remaining energy is booked as retired.`, true);
      } else if (stats.contactFailures > previous.contactFailures) {
        this.announce('A strike could not be resolved at this clock and was withdrawn; its energy is booked in the ledger.', true);
      }
    }
  }

  private onRefusal(error: LiveRefusal): void {
    if (error.code === 'refused') {
      this.announce(error.message, true);
      return;
    }
    const box = q<HTMLElement>(this.root, '.lp-refusal');
    box.hidden = false;
    setText(q(box, 'p'), error.code === 'engine' ? 'The engine declined a step and said why:' : 'The engine reported a problem:');
    setText(q(box, 'pre'), error.message);
  }

  private announce(text: string, visible = false): void {
    this.lastAnnounce = performance.now();
    const region = q<HTMLElement>(this.root, '[data-announce]');
    region.textContent = text;
    if (visible) setText(q(this.root, '.lp-demo-text'), text);
  }

  // ------------------------------------------------------------------ drawing
  private running(): boolean {
    return this.visible && !document.hidden && !this.disposed;
  }

  // This view is the only consumer. The audio and the energy ledger
  // keep advancing when the view leaves the screen.
  private syncSnapshots(): void {
    const visible = !this.demo && this.running();
    this.client?.setSnapshotHz(visible ? 30 : 0);
    if (!visible) this.queue.length = 0;
  }

  private kick(): void {
    if (!this.raf && this.running()) this.raf = requestAnimationFrame((t) => this.frame(t));
  }

  private frame(now: number): void {
    this.raf = 0;
    if (!this.running()) return;
    let shown: PianoSnapshot | null = null;
    while (this.queue.length && (this.queue[0]?.due ?? Infinity) <= now) shown = this.queue.shift()?.snapshot ?? shown;
    if (shown) this.show(shown, now);
    if (this.queue.length) this.kick();
  }

  private show(shown: PianoSnapshot, now: number): void {
    // An empty keyboard can still have a ringing board. Only skip a
    // repeated empty pose when every board coordinate is unchanged.
    const previous = this.lastShown;
    if (!previous || shown.keys.length || previous.keys.length ||
        shown.boardCoordinates.some((v, i) => v !== previous.boardCoordinates[i])) {
      this.stage.show(shown);
      this.lastShown = shown;
      this.stage.draw(this.lastFrame ? Math.min(250, now - this.lastFrame) : 16);
      this.lastFrame = now;
      this.paintSounding(shown);
    }
    this.paintLedger(shown);
  }

  private paintScales(scales: StageScales): void {
    const strings = scales.laneM > 0
      ? `strings: lane <b>±${scales.laneM >= 1e-3 ? `${(scales.laneM * 1e3).toFixed(2)} mm` : `${(scales.laneM * 1e6).toFixed(0)} µm`}</b> · height <b>×${Math.round(scales.exaggeration).toLocaleString('en-US')}</b>`
      : 'strings: at rest';
    const board = scales.boardM > 0 && this.lastShown && this.lastShown.keys.length
      ? `board: colour <b>±${scales.boardM >= 1e-6 ? `${(scales.boardM * 1e6).toFixed(2)} µm` : `${(scales.boardM * 1e9).toFixed(0)} nm`}</b> <span class="lp-up">up</span> / <span class="lp-down">down</span>`
      : 'board: at rest';
    const hudS = q<HTMLElement>(this.root, '.lp-hud-strings');
    const hudB = q<HTMLElement>(this.root, '.lp-hud-board');
    const showS = scales.split || this.stage.view === 'strings';
    const showB = scales.split || this.stage.view === 'board';
    if (hudS.innerHTML !== strings) hudS.innerHTML = strings;
    if (hudB.innerHTML !== board) hudB.innerHTML = board;
    hudS.hidden = !showS;
    hudB.hidden = !showB;
  }

  private paintLedger(s: PianoSnapshot): void {
    const l = s.ledger;
    const basis = Math.max(l.inputJ, l.storedJ + l.dissipatedJ + l.retiredJ, 1e-12);
    const bar = this.root.querySelectorAll<HTMLElement>('.lp-ledger .ledger-bar i');
    const parts = [l.storedJ, l.dissipatedJ, l.retiredJ];
    bar.forEach((node, i) => { node.style.flexBasis = `${((Math.max(0, parts[i] ?? 0) / basis) * 100).toFixed(2)}%`; });
    const set = (k: string, text: string): void => setText(q(this.root, `[data-k="${k}"]`), text);
    set('input', millijoules(l.inputJ));
    set('stored', millijoules(l.storedJ));
    set('dissipated', millijoules(l.dissipatedJ));
    set('retired', millijoules(l.retiredJ));
    set('residual', scientific(l.residualJ));
    const wavesSelected = Boolean(this.client?.info.stringStretchingSelected);
    set('breakdown', `of which strings ${millijoules(l.stringLossJ)} · board ${millijoules(l.boardLossJ)} · dampers ${millijoules(l.damperLossJ)} · felt and shank ${millijoules(l.hammerLossJ)} · hammer caught ${millijoules(l.catchLossJ)}`
      + (l.couplingJ !== 0 ? ` · ${wavesSelected ? 'silent-string and string-wave' : 'the silent strings\''} explicit exchange added ${scientific(l.couplingJ)} (numerical)` : ''));
    set('balance', l.couplingJ !== 0 ? 'supplied + numerical exchange − stored − dissipated − retired' : 'supplied − stored − dissipated − retired');
  }

  /** Keys that sound with no finger on them (pedal or still ringing) get the held outline. */
  private paintSounding(s: PianoSnapshot): void {
    const now = new Set<number>();
    for (const k of s.keys) if (k.relativeEnergyJ > 1e-7) now.add(k.midi);
    for (const midi of this.sounding) if (!now.has(midi)) this.keyEls.get(midi)?.classList.remove('held');
    for (const midi of now) {
      const key = this.keyEls.get(midi);
      key?.classList.toggle('held', !key.classList.contains('on'));
    }
    this.sounding = now;
  }

  // ------------------------------------------------------------------ teardown
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.midiInput.dispose();
    this.silence();
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    for (const cleanup of this.cleanups.splice(0)) cleanup();
    this.client?.dispose();
    this.client = null;
  }
}

/** Build the live piano inside `root` (called once, when the section scrolls into view). */
export function mountLivePiano(root: HTMLElement): void {
  new LivePianoSection(root);
}
