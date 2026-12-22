import { claimPlayback, registerPlayer } from "./audio";
import { DualSpectrogram, type Strip } from "./spectro";
import { Switch3D, type SwitchState } from "./switch3d";
import { asset, el } from "./util";
import { createLiveAudioContext } from "./live/liveAudio";
import { createLiveMix, KitLane, PianoLane, type LaneWorkerStats, type LiveMix } from "./live/mix";
import { aboutTime, ScoreAhead, type Wait } from "./live/ahead";
import { SCORE_BOARDS, SCORE_GRIDS } from "./live/detail";

interface KitEvent { offset: number; x: number; y: number; speed: number }
interface PianoEvent { offset: number; on?: number; off?: number; speed?: number }
interface StrandbarData {
  title: string;
  credit: string;
  bpm: number;
  beatsPerBar: number;
  bars: number;
  loopFrames: number;
  form: { name: string; chords: { slot: number; name: string }[] }[];
  audio: string;
  piano: PianoEvent[];
  kick: KitEvent[];
  hihat: KitEvent[];
  live: { piano: { gain: number }; kick: { gain: number }; hihat: { gain: number } };
  studio: { part: string; detail: string; computeS: number }[];
  liveParts: { part: string; detail: string }[];
  balance: string;
}

const SR = 48_000;
/** Audio leaves a lane this long before it is heard, 512 frames a message (public/live/lane.js). */
const HAND_OVER = SR;
const CHUNK = 512;
/** Both versions start this long after the music's clock [frames]. */
const LEAD = 4800;
const IDLE_STATUS = "The live engines start when you press play: a piano and two drum pieces, each in its own Worker.";
type Phase = "idle" | "loading" | "playing";

/** Strandbar on the studio render and on the live engines at once, with a switch between them. */
export async function mountStrandbar(root: HTMLElement): Promise<void> {
  let data: StrandbarData;
  try {
    const res = await fetch(asset("data/strandbar.json"));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = (await res.json()) as StrandbarData;
  } catch (e) {
    root.style.minHeight = "0";
    root.replaceChildren(el("p", { class: "panel small", role: "status" }, `The groove could not be loaded (${(e as Error).message}). Reload to try again.`));
    return;
  }
  const beatFrames = data.loopFrames / (data.bars * data.beatsPerBar);

  // ------------------------------------------------------------------ DOM
  const switchHost = el("div", { class: "sb-switch", role: "switch", tabindex: "0", "aria-checked": "false", "aria-label": "Hear the version computed live in this tab" });
  const nowLabel = el("b", {}, "Studio render");
  const caption = el("div", { class: "sb-caption" }, el("span", { class: "small muted" }, "You are hearing"), nowLabel, el("span", { class: "small muted sb-hint" }, "Tap the switch or drag the lever"));
  const play = el("button", { class: "btn primary sb-play", type: "button" }, "▶ Play Strandbar");
  const barEl = el("span", { class: "sb-bar num" }, "Bar –");
  const chordEl = el("span", { class: "sb-chord" }, "");
  const canvas = el("canvas", { class: "sb-canvas", "aria-hidden": "true" });
  const stripLabel = (s: Strip, text: string): HTMLElement => el("div", { class: `sb-strip ${s}` }, el("span", {}, text), el("em", {}, "hearing"));
  const labelStudio = stripLabel("studio", "Studio render");
  const labelLive = stripLabel("live", "Live in this tab");
  const axis = el("div", { class: "sb-axis", "aria-hidden": "true" });
  for (const half of [0, 1]) for (const [f, t] of [[100, "100"], [1000, "1k"], [10000, "10k"]] as const) {
    const y = 1 - Math.log(f / 40) / Math.log(16000 / 40);
    axis.append(el("span", { style: `top: calc(${half * 50}% + ${(y * 50).toFixed(2)}% - ${half ? 1 : 6}px)` }, t));
  }
  const idleHint = el("div", { class: "sb-idle" }, "Press play: both versions scroll here, the one you hear lit");
  const spectro = el("div", { class: "sb-spectro" }, canvas, labelStudio, labelLive, axis, idleHint);
  const meters: Record<string, { root: HTMLElement; value: HTMLElement; bar: HTMLElement }> = {};
  const lanesEl = el("div", { class: "sb-lanes" });
  for (const [id, name] of [["piano", "Piano"], ["kick", "Kick"], ["hihat", "Hi-hat"]] as const) {
    const value = el("span", { class: "num" }, "—");
    const bar = el("i", {});
    const r = el("div", { class: "sb-lane" }, el("span", { class: "sb-lane-name" }, name), el("span", { class: "sb-meter" }, bar), value);
    meters[id] = { root: r, value, bar };
    lanesEl.append(r);
  }
  const status = el("p", { class: "small muted sb-status", role: "status" }, IDLE_STATUS);
  const evidence = el("details", { class: "evidence" }, el("summary", {}, "What each version computes"),
    el("div", { class: "sb-ev" },
      el("div", {}, el("h4", {}, "Studio render"), el("ul", {}, ...data.studio.map((s) => el("li", {}, el("b", {}, `${s.part}: `), `${s.detail} `, el("span", { class: "muted" }, `(${fmtDur(s.computeS)} of computing)`))))),
      el("div", {}, el("h4", {}, "Live in this tab"), el("ul", {}, ...data.liveParts.map((s) => el("li", {}, el("b", {}, `${s.part}: `), s.detail))))),
    el("p", { class: "small muted" }, data.balance),
    el("p", { class: "small muted" }, data.credit));
  root.replaceChildren(el("div", { class: "panel sb" },
    el("div", { class: "sb-grid" },
      el("div", { class: "sb-left" }, switchHost, caption),
      el("div", { class: "sb-main" },
        el("div", { class: "sb-transport" }, play, el("div", { class: "sb-pos" }, barEl, chordEl)),
        spectro, lanesEl, status)),
    evidence));
  root.style.minHeight = "0";

  // --------------------------------------------------------------- switch
  let heard: SwitchState = "studio";
  let sw: Switch3D | null = null;
  try {
    sw = new Switch3D(switchHost);
  } catch {
    switchHost.classList.add("sb-switch-flat");
    switchHost.textContent = "Studio render ⇄ Live";
  }
  const applySwitch = (s: SwitchState): void => {
    heard = s;
    switchHost.setAttribute("aria-checked", String(s === "live"));
    nowLabel.textContent = s === "studio" ? "Studio render" : "Live in this tab";
    nowLabel.className = s;
    labelStudio.classList.toggle("on", s === "studio");
    labelLive.classList.toggle("on", s === "live");
    if (spec) spec.active = s;
    crossfade();
  };
  if (sw) sw.onChange = applySwitch;
  const flip = (): void => {
    if (sw) sw.toggle();
    else applySwitch(heard === "studio" ? "live" : "studio");
  };
  switchHost.addEventListener("keydown", (e) => {
    if (e.key === " " || e.key === "Enter") { e.preventDefault(); flip(); }
  });
  if (!sw) switchHost.addEventListener("click", flip);

  // ---------------------------------------------------------------- audio
  let phase: Phase = "idle";
  let ctx: AudioContext | null = null;
  let buffer: AudioBuffer | null = null;
  let studio: { source: AudioBufferSourceNode; gain: GainNode; shift: number } | null = null;
  let preGain: GainNode | null = null;
  let liveGain: GainNode | null = null;
  let spec: DualSpectrogram | null = null;
  let mix: LiveMix | null = null;
  let lanes: { piano: PianoLane; kick: KitLane; hihat: KitLane } | null = null;
  let ahead: ScoreAhead | null = null;
  let startFrame = Infinity; // the music's frame of the first beat
  let posRaf = 0;
  const laneHealth: Record<string, { late: number; gap: number; rt: number; scale?: number; board?: number }> = {};

  function crossfade(): void {
    if (!ctx || !preGain || !liveGain) return;
    const t = ctx.currentTime;
    preGain.gain.setTargetAtTime(heard === "studio" ? 1 : 0, t, 0.006);
    liveGain.gain.setTargetAtTime(heard === "live" ? 1 : 0, t, 0.006);
  }

  function setPhase(p: Phase): void {
    phase = p;
    play.textContent = p === "playing" ? "■ Stop" : p === "loading" ? "Starting…" : "▶ Play Strandbar";
    play.toggleAttribute("disabled", p === "loading");
    root.classList.toggle("sb-playing", p === "playing");
    idleHint.hidden = p === "playing";
  }

  // the studio render follows the live clock: it stops when the live version waits and goes on with it
  function stopStudio(): void {
    if (!ctx || !studio) return;
    const { source, gain } = studio;
    studio = null;
    const t = ctx.currentTime;
    gain.gain.cancelScheduledValues(t);
    gain.gain.setValueAtTime(gain.gain.value, t);
    gain.gain.linearRampToValueAtTime(0, t + 0.005);
    source.onended = () => gain.disconnect();
    source.stop(t + 0.006);
  }
  function playStudio(into: AudioNode, frame: number, at: number): void {
    if (!ctx || !buffer) return;
    const shift = at - frame; // context frames the music has stood still so far
    if (studio?.shift === shift) return; // as planned
    stopStudio();
    const when = Math.max(Math.ceil(ctx.currentTime * SR) + 256, at, startFrame + shift);
    const into0 = (when - shift - startFrame) / SR;
    const source = ctx.createBufferSource();
    const gain = ctx.createGain();
    source.buffer = buffer;
    source.loop = true;
    source.connect(gain).connect(into);
    if (into0 > 0) {
      gain.gain.setValueAtTime(0, when / SR);
      gain.gain.linearRampToValueAtTime(1, when / SR + 0.005);
    }
    source.start(when / SR, into0 % buffer.duration);
    studio = { source, gain, shift };
  }

  // every start is a session: stop() ends it, and a start still loading finds out at its next await
  let session = 0;
  // the nodes of the session playing now (the two paths and their analysers), disconnected after it stops
  let graph: AudioNode[] = [];
  let unStats: (() => void) | null = null;
  const stop = (): void => {
    const wasLoading = phase === "loading";
    const ended = ++session;
    cancelAnimationFrame(posRaf);
    const nodes = graph;
    graph = [];
    // Both paths fade out now. The live lanes have rendered seconds ahead, so letting the mix
    // ring on played the groove's next notes for as long as it rang and then cut them off.
    if (ctx) {
      const t = ctx.currentTime;
      for (const gn of [preGain, liveGain]) if (gn) { gn.gain.cancelScheduledValues(t); gn.gain.setValueAtTime(gn.gain.value, t); gn.gain.linearRampToValueAtTime(0, t + 0.03); }
      studio?.source.stop(t + 0.03);
    }
    if (studio) nodes.push(studio.source, studio.gain);
    studio = null;
    ahead?.dispose();
    ahead = null;
    preGain = liveGain = null; // the switch no longer reaches a stopped session
    unStats?.();
    unStats = null;
    const l = lanes;
    lanes = null;
    const m = mix;
    mix = null;
    if (l) for (const lane of [l.piano, l.kick, l.hihat]) { lane.onStats = null; lane.stop(); }
    // the engines and the nodes go once the fade is over (at once while loading: nothing sounds yet)
    const ringMs = wasLoading ? 0 : 150;
    setTimeout(() => {
      if (l) { l.piano.dispose(); l.kick.dispose(); l.hihat.dispose(); }
      m?.dispose();
      for (const n of nodes) n.disconnect();
      // nothing plays: the audio device rests until the next start resumes it (unless that start came first)
      if (session === ended && ctx?.state === "running") void ctx.suspend();
    }, ringMs);
    spec?.stop();
    barEl.textContent = "Bar –";
    chordEl.textContent = "";
    delete chordEl.dataset.name;
    status.textContent = IDLE_STATUS; // not "playing in step" once nothing plays
    setPhase("idle");
  };
  const onClaimed = (): void => { if (phase !== "idle") stop(); };
  registerPlayer(onClaimed);

  async function start(): Promise<void> {
    claimPlayback(onClaimed);
    const my = ++session;
    setPhase("loading");
    try {
      ctx ??= createLiveAudioContext();
      await ctx.resume();
      const c = ctx;
      if (my !== session) return;
      status.textContent = "Loading the studio render…";
      if (!buffer) {
        const res = await fetch(asset(data.audio));
        if (!res.ok) throw new Error(`studio render: HTTP ${res.status}`);
        buffer = await c.decodeAudioData(await res.arrayBuffer());
      }
      if (my !== session) return;
      // the two signal paths: each analysed before its gain, so both spectrograms keep running
      const preIn = c.createGain();
      const liveIn = c.createGain();
      preGain = c.createGain();
      liveGain = c.createGain();
      const aPre = c.createAnalyser(), aLive = c.createAnalyser();
      for (const a of [aPre, aLive]) { a.fftSize = 4096; a.smoothingTimeConstant = 0; a.minDecibels = -130; a.maxDecibels = 0; }
      preIn.connect(aPre); preIn.connect(preGain).connect(c.destination);
      liveIn.connect(aLive); liveIn.connect(liveGain).connect(c.destination);
      graph = [preIn, liveIn, preGain, liveGain, aPre, aLive];
      preGain.gain.value = heard === "studio" ? 1 : 0;
      liveGain.gain.value = heard === "live" ? 1 : 0;
      spec?.dispose();
      spec = new DualSpectrogram(canvas, { studio: aPre, live: aLive }, {
        pxPerSecond: window.matchMedia("(max-width: 720px)").matches ? 60 : 96,
        beatsPerBar: data.beatsPerBar,
        beatAt: (t) => {
          const f = mix ? mix.frame(t * SR) - startFrame : -1;
          return f >= 0 ? f / beatFrames : null;
        },
      });
      spec.active = heard;

      startFrame = Infinity;
      status.textContent = "Starting the live engines…";
      const m = await createLiveMix(c, liveIn);
      if (my !== session) { m.dispose(); return; }
      mix = m;
      for (const k of Object.keys(laneHealth)) delete laneHealth[k];
      // the meters start blank, not with the last session's speeds and dropouts
      for (const mtr of Object.values(meters)) { mtr.value.textContent = "—"; mtr.bar.style.width = "0%"; mtr.root.classList.remove("warn", "bad"); }
      unStats = m.onStats((_f, ls) => {
        for (const [id, s] of Object.entries(ls)) {
          const h = (laneHealth[id] ??= { late: 0, gap: 0, rt: 0 });
          h.late = s.lateFrames;
          h.gap = s.gapFrames;
        }
      });
      // a fixed score is computed ahead, with the same detail on every computer (src/live/ahead.ts)
      const lane = { chunk: CHUNK, handOver: HAND_OVER };
      const piano = new PianoLane(m, { ...lane, gain: data.live.piano.gain, options: { boardCoordinates: SCORE_BOARDS.full } });
      const kick = new KitLane(m, "kick", { ...lane, gain: data.live.kick.gain, scales: SCORE_GRIDS.full.kick, fieldHz: 0 });
      const hihat = new KitLane(m, "hihat-closed", { ...lane, gain: data.live.hihat.gain, scales: SCORE_GRIDS.full["hihat-closed"], fieldHz: 0 });
      // held from here, so a stop while they start disposes them
      lanes = { piano, kick, hihat };
      // An engine that fails once it is ready (while the others still start, or mid-loop) has left the mix
      // (mix.ts LaneWorker): the status says so from then on rather than play on without it.
      let failure: string | null = null;
      const failed = (part: string, id: string) => (e: Error): void => {
        if (my !== session) return;
        ahead?.leave(id);
        failure = `The live ${part} stopped (${e.message}). Stop and play again to restart it.`;
        status.textContent = failure;
      };
      piano.onFailure = failed("piano", "piano");
      kick.onFailure = failed("kick", "kick");
      hihat.onFailure = failed("hi-hat", "hihat-closed");
      const meter = (id: string) => (s: LaneWorkerStats): void => {
        const h = (laneHealth[id] ??= { late: 0, gap: 0, rt: 0 });
        h.rt = s.realtime;
        paintMeter(id);
      };
      piano.onStats = meter("piano");
      kick.onStats = meter("kick");
      hihat.onStats = meter("hihat-closed");
      const [pr, kr, hr] = await Promise.all([piano.ready, kick.ready, hihat.ready]);
      if (my !== session) return;
      (laneHealth["piano"] ??= { late: 0, gap: 0, rt: 0 }).board = pr.boardCoordinates;
      (laneHealth["kick"] ??= { late: 0, gap: 0, rt: 0 }).scale = kr.scale;
      (laneHealth["hihat-closed"] ??= { late: 0, gap: 0, rt: 0 }).scale = hr.scale;

      // one clock for everything: the loop and all three engines start on the same frame
      const playingText = `Both versions are playing in step. The live drums run on a grid ${kr.scale}× (kick) and ${hr.scale}× (hi-hat) coarser than the studio render and the live soundboard has ${pr.boardCoordinates} coordinates, on every computer.`;
      const onWait = (w: Wait | null): void => {
        if (w?.again) stopStudio();
        barEl.textContent = w ? "Computing ahead" : "Bar –";
        const about = w?.seconds ? ` in about ${aboutTime(w.seconds)}` : " in a moment";
        const line = failure ?? (!w ? playingText
          : w.again ? `Both versions wait until more of the live one is computed. They go on${about}, from the same note.`
          : `Computing the live version ahead: both start${about}. Nothing is skipped or thinned.`);
        if (status.textContent !== line) status.textContent = line;
      };
      ahead = new ScoreAhead(m, onWait, (frame, at) => playStudio(preIn, frame, at));
      const parts = { piano: data.piano, kick: data.kick, "hihat-closed": data.hihat } as Record<string, object[]>;
      const started = await ahead.start([["piano", piano], ["kick", kick], ["hihat-closed", hihat]], (frame) => {
        startFrame = frame + LEAD;
        return { end: Infinity, play: (id) => ({ startFrame, loopFrames: data.loopFrames, events: parts[id]! }) };
      });
      if (!started || my !== session) return;
      spec.start();
      setPhase("playing");
      onWait({ seconds: null, lane: null, speed: null, again: false });
      const pos = (): void => {
        posRaf = requestAnimationFrame(pos);
        const f = m.frame() - startFrame;
        if (f < 0 || !studio) return;
        const inLoop = f % data.loopFrames;
        const beat = inLoop / beatFrames;
        const bar = Math.floor(beat / data.beatsPerBar);
        const slot = Math.floor((beat % data.beatsPerBar) * 4);
        const form = data.form[bar];
        if (!form) return;
        barEl.textContent = `Bar ${bar + 1} of ${data.bars}`;
        const chord = [...form.chords].reverse().find((ch) => ch.slot <= slot);
        const name = chord ? chord.name : "";
        if (chordEl.dataset.name !== name) {
          chordEl.dataset.name = name;
          chordEl.replaceChildren(...name.split(/([♭♯])/).filter(Boolean).map((t) => (t === "♭" || t === "♯" ? el("span", { class: "acc" }, t) : document.createTextNode(t))));
        }
      };
      pos();
    } catch (e) {
      if (my !== session) return; // stopped while loading: its lanes were disposed on purpose
      stop();
      status.textContent = `Could not start: ${(e as Error).message}`;
    }
  }

  function paintMeter(id: string): void {
    const key = id === "hihat-closed" ? "hihat" : id;
    const mtr = meters[key];
    const h = laneHealth[id];
    if (!mtr || !h) return;
    const rt = h.rt;
    // the mixer counts late frames (arrived after they played) and gap frames (missing inside a stream).
    // It stands still before either can happen, so any is a defect, and is shown
    const lost = (h.late + h.gap) / 48;
    const troubled = h.late + h.gap > 0;
    mtr.bar.style.width = `${Math.min(100, (rt / 6) * 100).toFixed(1)}%`;
    mtr.root.classList.toggle("warn", rt > 0 && rt < 1);
    mtr.root.classList.toggle("bad", troubled);
    const grid = h.scale ? ` · grid ${h.scale}×` : h.board ? ` · board ${h.board}` : "";
    mtr.value.textContent = rt > 0 ? `${rt.toFixed(1)}× real time${grid}${troubled ? ` · ${lost < 10 ? lost.toFixed(1) + " ms" : lost < 1000 ? Math.round(lost) + " ms" : (lost / 1000).toFixed(1) + " s"} dropped` : ""}` : "—";
    mtr.root.dataset.late = String(h.late);
    mtr.root.dataset.gap = String(h.gap);
  }

  play.addEventListener("click", () => {
    if (phase === "playing") stop();
    else if (phase === "idle") void start();
  });
  applySwitch("studio");
}

function fmtDur(s: number): string {
  if (s >= 3600) return `${(s / 3600).toFixed(1)} h`;
  if (s >= 90) return `${Math.round(s / 60)} min`;
  return `${Math.round(s)} s`;
}
