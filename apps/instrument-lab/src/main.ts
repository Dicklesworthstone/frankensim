import "@fontsource-variable/fraunces/full.css";
import "@fontsource-variable/inter";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "./styles.css";
import kitCard from "../../../data/instruments/descriptions/kit/salamander-kit.preset.tsv?raw";
import { GroupPlayer, claimPlayback } from "./audio";
import { ClipGroupView, type Manifest } from "./clipgroup";
import { LineChart, type Series } from "./chart";
import type { BoardView, PianoModel } from "./board3d";
import { SoundboardMixer } from "./mixer";
import { dpr, el, fmt, fmtSci, hidpi, json, noteName, onVisible, onWidthChange, sciNode, asset } from "./util";

// Right after a deploy, the CDN can serve the new page a little before the new lazily loaded chunks it names
// (Cloudflare took up to a minute), and a browser never retries a module import that failed once. Vite reports
// such a failure as `vite:preloadError`: reload a few seconds later, at most once a minute, so a visitor who
// arrived in that window gets a whole page instead of a section that never appears.
window.addEventListener("vite:preloadError", (event) => {
  const KEY = "struck:preload-reload";
  let last = 0;
  try { last = Number(sessionStorage.getItem(KEY)) || 0; } catch { /* storage unavailable */ }
  if (Date.now() - last < 60_000) return; // reloaded just now: let the error stand
  try { sessionStorage.setItem(KEY, String(Date.now())); } catch { return; } // cannot remember it: never risk a loop
  event.preventDefault();
  setTimeout(() => {
    if (!document.querySelector('#hero-toggle[aria-pressed="true"]')) location.reload();
  }, 3000);
});

type SeriesData = Record<string, Record<string, number[] | number>>;

const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T | null => root.querySelector<T>(sel);
const $$ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T[] => [...root.querySelectorAll<T>(sel)];

const manifestP = json<Manifest & { performances?: Record<string, [number, string, number, number][]> }>(asset("data/manifest.json"));
let seriesCache: Promise<SeriesData> | null = null;
const seriesP = (): Promise<SeriesData> => (seriesCache ??= json<SeriesData>(asset("data/series.json")));
const pianoP = json<PianoModel>(asset("data/piano-model.json")).catch(() => null);

// ------------------------------------------------------------------- navigation
/** Sections build themselves as they come near the screen, so those above a link's target grow after the
 * jump has begun. Stay with the target until the page has settled or the visitor takes over. */
function keepTarget(hash: string): void {
  const target = document.getElementById(hash.slice(1));
  if (!target) return;
  const takeovers = ["wheel", "touchstart", "pointerdown", "keydown"];
  const growth = new ResizeObserver(() => target.scrollIntoView());
  const leave = (): void => {
    growth.disconnect();
    clearTimeout(settled);
    for (const type of takeovers) removeEventListener(type, leave);
  };
  const settled = setTimeout(leave, 15_000);
  for (const type of takeovers) addEventListener(type, leave, { passive: true });
  growth.observe(document.body);
}

function initNav(): void {
  document.addEventListener("click", (event) => {
    const link = (event.target as Element).closest<HTMLAnchorElement>('a[href^="#"]');
    if (link) keepTarget(link.hash);
  });
  keepTarget(location.hash);
  const links = $$<HTMLAnchorElement>(".topnav a");
  const byId = new Map(links.map((a) => [a.getAttribute("href")!.slice(1), a]));
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      for (const a of links) a.removeAttribute("aria-current");
      const a = byId.get(e.target.id);
      if (a) {
        a.setAttribute("aria-current", "true");
        // Scroll only the nav strip sideways; never the page (it would cancel a jump in progress).
        const nav = a.parentElement!;
        const left = a.offsetLeft - nav.clientWidth / 2 + a.clientWidth / 2;
        nav.scrollTo({ left: Math.max(0, left), behavior: "instant" as ScrollBehavior });
      }
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  for (const s of $$("main > section[id]")) io.observe(s);
}

// ------------------------------------------------------------------------ hero
/** An 88-key strip (A0..C8) with absolutely positioned keys. */
function buildKeyboard(host: HTMLElement): Map<number, HTMLElement> {
  const keys = new Map<number, HTMLElement>();
  const isBlack = (m: number): boolean => [1, 3, 6, 8, 10].includes(m % 12);
  const whites: number[] = [];
  for (let m = 21; m <= 108; m++) if (!isBlack(m)) whites.push(m);
  const ww = 100 / whites.length;
  for (let m = 21; m <= 108; m++) {
    const k = document.createElement("div");
    if (isBlack(m)) {
      const left = whites.indexOf(m - 1);
      k.className = "k";
      k.style.left = `${(left + 1) * ww - ww * 0.32}%`;
      k.style.width = `${ww * 0.64}%`;
    } else {
      k.className = "w";
      k.style.left = `${whites.indexOf(m) * ww}%`;
      k.style.width = `${ww}%`;
    }
    host.append(k);
    keys.set(m, k);
  }
  return keys;
}

async function initHero(): Promise<void> {
  const manifest = await manifestP;
  const clip = manifest.clips["hero"];
  if (!clip) return;
  const ev = clip.evidence;
  const facts = $("#hero-facts")!;
  const stat = (k: string, v: string | Node, unit = ""): HTMLElement => el("div", { class: "stat" }, el("dt", {}, k), el("dd", {}, v, unit ? el("small", {}, unit) : null));
  facts.append(
    stat("string partials", fmt(ev.string_modes ?? 0)),
    stat("board modes", String(ev.board_modes ?? "—")),
    stat("render", fmt((ev.wall_s ?? 0) / 60, 2), "min"),
    stat("energy closure", sciNode(ev.energy_closure_j ?? 0), "J"),
  );
  $("#hero-render-note")!.textContent = `rendered in ${fmt((ev.wall_s ?? 0) / 60, 2)} min for ${clip.duration_s.toFixed(1)} s of sound (${fmt(ev.wall_audio_ratio ?? 0)}× slower than real time)`;

  const player = new GroupPlayer({ hero: asset(clip.audio) }, "hero");
  const btn = $<HTMLButtonElement>("#hero-play")!;
  const toggle = $<HTMLButtonElement>("#hero-toggle")!;
  const seek = $<HTMLInputElement>("#hero-seek")!;
  const stage = $("#hero-stage")!;
  const keys = buildKeyboard($("#hero-kbd")!);
  const perf = manifest.performances?.["hero"] ?? [];
  const clock = $("#hero-clock")!;
  const hud = $("#hero-hud-right")!;
  const duration = clip.duration_s;
  let board: BoardView | undefined;

  // Draw each side of the waveform once per size. Only its reveal and
  // the native range input move while the pressure recording plays.
  const scope = $<HTMLCanvasElement>("#hero-scope")!;
  const played = el("canvas", { "aria-hidden": "true" });
  scope.after(played);
  onWidthChange(scope, () => {
    hidpi(scope, 0.12, 64);
    const { width: W, height: H } = scope;
    played.width = W;
    played.height = H;
    const g = scope.getContext("2d")!;
    g.clearRect(0, 0, W, H);
    const env = clip.envelope_pa;
    const n = env.hi.length;
    const scale = (H / 2 - 3) / clip.peak_pa;
    g.fillStyle = "#706d68";
    for (let i = 0; i < n; i++) {
      const top = H / 2 - env.hi[i]! * scale;
      const bot = H / 2 - env.lo[i]! * scale;
      g.fillRect(i * W / n, top, Math.max(1, W / n + 0.5), Math.max(1, bot - top));
    }
    const ink = played.getContext("2d")!;
    ink.drawImage(scope, 0, 0);
    ink.globalCompositeOperation = "source-in";
    ink.fillStyle = "#e4b965";
    ink.fillRect(0, 0, W, H);
    g.fillStyle = "#b9b4aa";
    g.font = `${10 * dpr()}px "JetBrains Mono", monospace`;
    g.fillText(`left microphone · peak ${fmt(clip.peak_pa)} Pa`, 8 * dpr(), 13 * dpr());
  });

  // These are score indicators. Reconstruct from the last pedal lifts
  // on a seek so a later pedal press cannot revive a released chord.
  const down = new Set<number>(), sustained = new Set<number>();
  let next = -1;
  function display(t: number): void {
    clock.textContent = `${t.toFixed(2)} s`;
    seek.valueAsNumber = t;
    seek.setAttribute("aria-valuetext", `${t.toFixed(2)} of ${duration.toFixed(2)} seconds`);
    played.style.clipPath = `inset(0 ${100 * Math.max(0, 1 - t / duration)}% 0 0)`;
    if (next >= 0 && (next === 0 || t >= perf[next - 1]![0]) && (next === perf.length || t < perf[next]![0])) return;
    let pedal = false;
    down.clear();
    sustained.clear();
    next = 0;
    for (const [time, event, key, value] of perf) {
      if (time > t) break;
      next++;
      if (event === "sustain") {
        pedal = value > 0.5;
        if (!pedal) sustained.clear();
      } else if (event === "note_on") {
        sustained.delete(key);
        down.add(key);
      } else if (event === "note_off" && down.delete(key) && pedal) {
        sustained.add(key);
      }
    }
    for (const [midi, key] of keys) {
      key.classList.toggle("on", down.has(midi));
      key.classList.toggle("held", sustained.has(midi));
    }
    board?.setActivity(down, sustained);
    const notes = Array.from(down, noteName).join(" ");
    hud.textContent = next === 0 ? (board ? "88 bridge stations · Drag to rotate" : "88 keys · Seek in the waveform") :
      `${pedal ? "Pedal down" : "Pedal up"}${notes ? " · " + notes : ""}${sustained.size ? " · " + sustained.size + " sustained" : ""}`;
  }
  player.onTime = display;
  player.onState = (state) => {
    const busy = state === "loading", active = busy || state === "playing";
    btn.querySelector("span")!.textContent = busy ? "Loading…" : active ? "Pause" : state === "paused" ? "Resume the offline grand" : "Hear the offline grand";
    btn.querySelector("path")!.setAttribute("d", active ? "M4 2.5h3v11H4zM9 2.5h3v11H9z" : "M4 2.5v11l9-5.5z");
    toggle.replaceChildren(btn.querySelector("svg")!.cloneNode(true));
    toggle.setAttribute("aria-pressed", String(active));
    toggle.setAttribute("aria-label", busy ? "Cancel loading" : active ? "Pause the offline grand" : "Play the offline grand");
    if (state === "paused") display(player.time);
  };
  for (const button of [btn, toggle]) button.onclick = () => player.toggle();
  let resume = false;
  seek.max = String(duration);
  seek.oninput = () => {
    const t = seek.valueAsNumber;
    if (player.state === "playing" || player.state === "loading") {
      resume = true;
      player.pause();
    }
    player.seek(t);
  };
  seek.onchange = () => {
    if (resume) player.toggle();
    resume = false;
  };
  player.onState("idle");
  display(0);
  btn.disabled = toggle.disabled = seek.disabled = false;

  onVisible(stage, () => {
    void Promise.all([pianoP, import("./board3d")]).then(([model, { BoardView }]) => {
      if (!model) throw Error("Piano mesh unavailable");
      const view = new BoardView(stage, model);
      if (view.mount()) {
        board = view;
        next = -1;
        display(player.time);
      }
    }).catch(() => {
      stage.append(el("div", { class: "stage-note" }, "The board could not load. The keyboard follows the performance below."));
    });
  }, "100px");
}

// ---------------------------------------------------------------- clip groups
async function initGroups(): Promise<void> {
  const manifest = await manifestP;
  const views = new Map<string, ClipGroupView>();
  for (const article of $$("[data-group]")) {
    const id = article.dataset.group!;
    const host = $(".clip-host", article);
    const pending = $(`[data-group-pending="${id}"]`);
    if (!manifest.groups[id]) {
      if (host && !pending) host.append(el("p", { class: "small muted" }, "This comparison is not available in this build."));
      continue;
    }
    pending?.remove();
    if (!host) continue;
    views.set(id, new ClipGroupView(host, manifest, id, id === "piano-silent" ? { listenCloserDb: 18 } : {}));
  }
}

// ----------------------------------------------------------------------- charts
const SPEED = ["#8fb9d6", "#d9a94f", "#e86a3c"];
async function initCharts(): Promise<void> {
  const [manifest, model] = await Promise.all([manifestP, pianoP]);
  const seriesHost = $('[data-chart="microscope"]');
  const series = await new Promise<SeriesData>((resolve) => {
    if (!seriesHost) resolve({});
    else onVisible(seriesHost, () => void seriesP().then(resolve), "1200px");
  });

  const pitch = $<HTMLCanvasElement>('[data-chart="pitch"]');
  const tracks = manifest.groups["hard"]?.pitch_tracks;
  if (pitch && tracks) onVisible(pitch, () => {
    const s: Series[] = [];
    const speeds = ["08", "25", "50"];
    const label = (v: string): string => `${v === "08" ? "0.8" : v === "25" ? "2.5" : "5"} m/s`;
    speeds.forEach((v, i) => {
      const nl = tracks[`hard-nl-${v}`];
      const ln = tracks[`hard-lin-${v}`];
      if (ln) s.push({ label: `linear ${label(v)}`, color: SPEED[i]!, x: ln.t, y: ln.f, dash: [5, 4], width: 1.4 });
      if (nl) s.push({ label: `stretching ${label(v)}`, color: SPEED[i]!, x: nl.t, y: nl.f, width: 2.2 });
    });
    new LineChart(pitch, { xLabel: "time [s]", yLabel: "fundamental [Hz]", aspect: 0.58, xFormat: (v) => v.toFixed(2), yFormat: (v) => v.toFixed(1) }, $('[data-legend="pitch"]')).set(s);
  });

  const micro = $<HTMLCanvasElement>('[data-chart="microscope"]');
  const d = series["drum_stretch_4ms"];
  if (micro && d) onVisible(micro, () => {
    const t = (d["time_s"] as number[]).map((v) => v * 1000);
    const stored = d["total_energy_j"] as number[];
    const lost = d["loss_cumulative_j"] as number[];
    const sum = stored.map((v, i) => v + lost[i]!);
    const stretch = d["head_stretching_energy_j"] as number[] | undefined;
    const s: Series[] = [
      { label: "stored in the instrument", color: "#63d2c0", x: t, y: stored.map((v) => v * 1000), width: 2 },
      { label: "dissipated (cumulative)", color: "#e86a3c", x: t, y: lost.map((v) => v * 1000), width: 2 },
      { label: "stored + dissipated", color: "#d9a94f", x: t, y: sum.map((v) => v * 1000), dash: [6, 4], width: 1.6 },
    ];
    if (stretch) s.push({ label: "head stretching energy", color: "#8fb9d6", x: t, y: stretch.map((v) => v * 1000), width: 1.4 });
    new LineChart(micro, { xLabel: "time [ms]", yLabel: "energy [mJ]", aspect: 0.62, xFormat: (v) => v.toFixed(0) }, $('[data-legend="microscope"]')).set(s);
    const worst = d["balance_abs_max_j"] as number | undefined;
    const cap = micro.closest("figure")?.querySelector("figcaption");
    if (cap && worst !== undefined) cap.replaceChildren(`The first 50 ms of a 4 m/s strike on the stretching drum, 25,000 steps of 2 µs. Stored energy (stick, heads, air, contact) and cumulative loss always add up to the stick's initial kinetic energy of ${fmt((stored[0] ?? 0) * 1000)} mJ. The largest single-step balance residual the integrator reported was `, sciNode(worst), " J.");
  });

  const snare = $<HTMLCanvasElement>('[data-chart="snare-ledger"]');
  const on = series["snare_on"], off = series["snare_off"];
  if (snare && on && off) onVisible(snare, () => {
    const mk = (src: Record<string, number[] | number>, label: string, color: string, dash?: number[]): Series => ({ label, color, dash, x: (src["time_s"] as number[]).map((v) => v * 1000), y: (src["point_b_displacement_m"] as number[]).map((v) => -v * 1e6) });
    new LineChart(snare, { xLabel: "time [ms]", yLabel: "resonant head, up [µm]", aspect: 0.56, zeroLine: true, xFormat: (v) => v.toFixed(0) }, $('[data-legend="snare-ledger"]')).set([mk(on, "wires on", "#d9a94f"), mk(off, "wires off", "#8fb9d6", [5, 4])]);
  });

  const drag = $<HTMLCanvasElement>('[data-chart="drag"]');
  const a = series["drag_ordinary"], b = series["drag_counterfactual"];
  if (drag && a && b) onVisible(drag, () => {
    const mk = (src: Record<string, number[] | number>, label: string, color: string, dash?: number[]): Series => {
      const pa = src["cavity_point_a_pa"] as number[], pb = src["cavity_point_b_pa"] as number[];
      return { label, color, dash, x: (src["time_s"] as number[]).map((v) => v * 1000), y: pa.map((v, i) => v - pb[i]!) };
    };
    new LineChart(drag, { xLabel: "time [ms]", yLabel: "p(A) − p(B) [Pa]", aspect: 0.56, zeroLine: true, xFormat: (v) => v.toFixed(0) }, $('[data-legend="drag"]')).set([mk(a, "ordinary air", "#8fb9d6"), mk(b, "10⁵ s⁻¹ momentum drag", "#e86a3c", [5, 4])]);
  });

  const bridge = $<HTMLCanvasElement>('[data-chart="bridge"]');
  if (bridge) onVisible(bridge, () => {
    const s: Series[] = [];
    (["a3-pp", "a3-mf", "a3-ff"] as const).forEach((id, i) => {
      const bv = manifest.clips[id]?.evidence["bridge_velocity_first_60ms"] as { t: number[]; v: number[] } | undefined;
      if (!bv) return;
      const peak = Math.max(...bv.v.map(Math.abs)) || 1;
      const n = bv.t.findIndex((v) => v > 0.03);
      const end = n < 0 ? bv.t.length : n;
      s.push({ label: `${["pp 0.6", "mf 2.0", "ff 4.5"][i]} m/s (peak ${fmt(peak * 1000)} mm/s)`, color: SPEED[i]!, x: bv.t.slice(0, end).map((v) => v * 1000), y: bv.v.slice(0, end).map((v) => v / peak + (2 - i) * 2.2), width: 1.4,
        readout: (index) => `${fmt(bv.v[index]! * 1000)} mm/s` });
    });
    new LineChart(bridge, { xLabel: "time [ms]", yLabel: "bridge velocity / peak (offset)", aspect: 0.62, xFormat: (v) => v.toFixed(0), yFormat: () => "" }, $('[data-legend="bridge"]')).set(s);
  });

  const beats = $<HTMLCanvasElement>('[data-chart="beats"]');
  if (beats && model) onVisible(beats, () => {
    const s: Series[] = [];
    const partial2 = (r: PianoModel["scale_et"][number]): number => 2 * r.f1 * Math.sqrt(1 + 4 * r.B) / Math.sqrt(1 + r.B);
    for (const [id, label, color, dash, sc] of [["octhi2-et", "equal-tempered", "#e86a3c", undefined, model.scale_et], ["octhi3-stretch", "stretch-tuned", "#63d2c0", [6, 4], model.scale_stretch]] as const) {
      const z = manifest.clips[id]?.evidence["zoom_1760"] as { f: number[]; db: number[] } | undefined;
      if (!z) continue;
      s.push({ label: `${label}: rendered spectrum`, color, dash: dash ? [...dash] : undefined, x: z.f, y: z.db, width: 1.6 });
      const a5 = sc.find((r) => r.midi === 81), a6 = sc.find((r) => r.midi === 93);
      if (a5 && a6) s.push({ label: `${label}: scale predicts A6 f₁ ${a6.f1.toFixed(2)} Hz, A5 partial 2 ${partial2(a5).toFixed(2)} Hz`, color, x: [a6.f1, a6.f1, NaN, partial2(a5), partial2(a5)], y: [-40, 3, NaN, -40, 3], width: 1, dash: [2, 3] });
    }
    if (s.length) new LineChart(beats, { xLabel: "frequency [Hz]", yLabel: "level [dB]", aspect: 0.5, xRange: [1752, 1774], yRange: [-40, 3], xFormat: (v) => v.toFixed(0), yFormat: (v) => v.toFixed(0) }, $('[data-legend="beats"]')).set(s);
    else beats.closest("figure")?.setAttribute("hidden", "");
  });

  const stretch = $<HTMLCanvasElement>('[data-chart="stretch"]');
  if (stretch && model) onVisible(stretch, () => {
    const et = model.scale_et, st = model.scale_stretch;
    const midi = et.map((r) => r.midi);
    const cents = et.map((r, i) => 1200 * Math.log2(st[i]!.f1 / r.f1));
    new LineChart(stretch, { xLabel: "key (MIDI number; 21 = A0, 60 = C4, 108 = C8)", yLabel: "stretch [cents]", y2Label: "inharmonicity B", y2Log: true, y2Range: [1e-5, 1e-2], aspect: 0.5, xFormat: (v) => v.toFixed(0), yFormat: (v) => v.toFixed(0), y2Format: (v) => fmtSci(v, 1), zeroLine: true }).set([
      { label: "stretch", color: "#63d2c0", x: midi, y: cents, width: 2 },
      { label: "B", color: "#d9a94f", x: midi, y: et.map((r) => r.B), axis: "right", width: 1.4, dash: [4, 3] },
    ]);
  });
}

// --------------------------------------------------------------------- viewers
function initViewers(): void {
  const panel = $<HTMLDetailsElement>("#percussion-motion");
  if (!panel) return;
  const followLink = () => { if (location.hash === "#" + panel.id) panel.open = true; };
  window.addEventListener("hashchange", followLink);
  followLink();
  let started = false;
  const open = () => {
    if (!panel.open || started) return;
    started = true;
    void import("./modal3d").then(({ ModalViewer }) => new ModalViewer(panel)).catch(() => {
      $("[data-viz-status]", panel)!.textContent = "The 3D viewer could not start. Reload to try again.";
    });
  };
  panel.addEventListener("toggle", open);
  open();
}

// ------------------------------------------------------------------------ live
function initLive(): void {
  // The sections only build DOM here; no wasm is fetched until a Start button is pressed.
  const kit = $("#live-kit-root");
  const piano = $("#live-piano-root");
  const panel = $<HTMLDetailsElement>("#live-drum");
  const drum = $("#live-drum-root");
  if (panel && drum) {
    // The 3D stage only needs a WebGL context when someone opens it.
    const mount = async (): Promise<void> => {
      if (!panel.open || drum.dataset.liveDrum) return;
      try {
        const section = await import("./live/drumSection");
        if (panel.open) section.mountLiveDrum(drum);
      } catch {
        drum.textContent = "The drum controls could not load. Close and reopen the panel to retry.";
      }
    };
    panel.addEventListener("toggle", () => void mount());
    const openLinkedPanel = (): void => {
      if (location.hash === "#live-drum") panel.open = true;
    };
    window.addEventListener("hashchange", openLinkedPanel);
    openLinkedPanel();
    if (panel.open) void mount();
  }
  const opened = (root: HTMLElement): void => {
    const d = root.querySelector<HTMLDetailsElement>("details.evidence");
    if (d) d.open = true;
  };
  if (kit) onVisible(kit, () => void import("./live/kitStage").then((m) => {
    m.mountLiveKit(kit);
  }).catch(() => {
    kit.textContent = "The live kit could not load. Reload the page to try again.";
  }), "900px");
  if (piano) onVisible(piano, () => void import("./live/pianoSection").then((m) => {
    m.mountLivePiano(piano);
    opened(piano);
  }).catch(() => {
    piano.textContent = "The live piano could not load. Reload the page to try again.";
  }), "900px");
  // An engine start is a deliberate act: offline clips yield to it.
  for (const root of [kit, piano]) root?.addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest("button");
    if (b && /start/i.test(b.textContent ?? "")) claimPlayback(() => {});
  }, true);
}

// ---------------------------------------------------------------------- method
const REFUSALS: [string, string][] = [
  ["grand_piano: audio sample 713760 after 32 frames in block: sample 713760, event 83: hammer/key has not returned for another strike",
    "A mistake in this page's own score: Satie's melody holds F♯4 while the left-hand chord also asks for F♯4. One physical key cannot be struck again while it is held, so the performance was refused before the 41-minute render. The chord now leaves out the held key."],
  ["grand_piano: adaptive bridge response work estimate 9667910336 exceeds 8000000000; use fewer source modes, retained modes or admitted bridge ports",
    "An adaptive soundboard reduction to 3.2 kHz was refused against its declared work budget before it started. The renders here use an explicit 128-mode Ritz reduction of the 0–2.4 kHz board instead."],];

async function initMethod(): Promise<void> {
  // Same rows and column positions as fs_vkplate::kit_card::shipped.
  function preset(id: string, key: string, fields: Record<number, string>): void {
    const row = kitCard.split("\n").find(line => line.startsWith(key + "\t"));
    if (!row) return;
    const [, , raw, units] = row.split("\t");
    const values = raw!.split(","), unit = units!.split(",");
    $(id)!.textContent = Object.entries(fields).map(([index, label]) =>
      label.padEnd(20) + values[+index] + " " + unit[+index]).join("\n");
  }
  preset("#spec-drum", "drum\tsnare 14x6", {
    0: "Shell radius", 1: "Depth", 2: "Batter thickness", 3: "Batter tension",
    8: "Snare-side film", 9: "Snare-side tension", 14: "Grid spacing",
  });
  preset("#spec-cymbal", "cymbal\tcrash 18", {
    0: "Radius", 1: "Bow thickness", 2: "Bell thickness", 3: "Bell radius",
    4: "Bow rise", 5: "Bell rise", 6: "Grid spacing",
  });
  const pm = await pianoP;
  const table = $("#scale-table")!;
  const cols: [string, (r: PianoModel["scale_et"][number]) => string][] = [
    ["key", (r) => noteName(r.midi)], ["strings", (r) => String(r.unison)], ["length", (r) => `${r.L.toFixed(3)} m`],
    ["mass/length", (r) => `${(r.mu * 1000).toFixed(2)} g/m`], ["tension", (r) => `${r.T.toFixed(0)} N`],
    ["stiffness EI", (r) => r.EI.toExponential(2) + " N·m²"], ["B", (r) => r.B.toExponential(2)], ["f₁", (r) => `${r.f1.toFixed(2)} Hz`],
  ];
  table.append(el("thead", {}, el("tr", {}, ...cols.map(([h]) => el("th", {}, h)))));
  const body = el("tbody");
  for (const midi of [21, 33, 48, 60, 69, 96]) {
    const r = pm?.scale_et.find((x) => x.midi === midi);
    if (r) body.append(el("tr", {}, ...cols.map(([, f]) => el("td", { class: "num" }, f(r)))));
  }
  if (pm) table.append(body);
  else table.replaceWith(el("p", { class: "muted" }, "The piano scale could not load."));
  const list = $("#refusals")!;
  for (const [msg, why] of REFUSALS) list.append(el("div", { class: "refusal" }, el("p", {}, why), el("pre", {}, msg)));
  const manifest = await manifestP;
  $("#commit")!.textContent = manifest.commit;
  const clips = Object.values(manifest.clips);
  const cpu = clips.reduce((a, c) => a + (c.evidence.wall_s ?? 0), 0);
  const audio = clips.reduce((a, c) => a + c.duration_s, 0);
  const closures = clips.map((c) => Math.abs(c.evidence.energy_closure_j ?? 0)).filter((v) => v > 0);
  const stats = $("#method-stats")!;
  const stat = (k: string, v: string | Node, unit = ""): HTMLElement => el("div", { class: "stat" }, el("dt", {}, k), el("dd", {}, v, unit ? el("small", {}, unit) : null));
  stats.append(
    stat("offline clips", String(clips.length)),
    stat("seconds of sound", audio.toFixed(1), "s"),
    stat("CPU time to render", (cpu / 3600).toFixed(1), "h"),
    stat("worst piano energy closure", sciNode(Math.max(...closures)), "J"),
    stat("comparison groups", String(Object.keys(manifest.groups).length)),
  );
}

// --------------------------------------------------------------------- mixer
function initMixer(): void {
  const host = $("[data-mixer]");
  if (host) onVisible(host, () => new SoundboardMixer(host));
}

async function initRegisterNote(): Promise<void> {
  const model = await pianoP;
  const a0 = model?.scale_et.find((r) => r.midi === 21);
  const p = $('[data-group="piano-register"] p.muted');
  if (!a0 || !p) return;
  const cents = (n: number): number => 1200 * Math.log2(Math.sqrt(1 + a0.B * n * n) / Math.sqrt(1 + a0.B));
  p.textContent = `A0 is a single ${a0.L.toFixed(2)} m wound string with B = ${fmtSci(a0.B)}, so its 20th partial lies ${cents(20).toFixed(0)} cents and its 40th ${cents(40).toFixed(0)} cents sharp of the harmonic series. C6 has three short plain strings and a much shorter hammer contact.`;
}

function initKit(): void {
  const root = $("#kit-root");
  if (root) onVisible(root, () => void import("./kit").then((m) => m.mountKit(root)).catch(() => {
    root.style.minHeight = "0";
    root.textContent = "The kit could not be loaded. Reload the page to try again.";
  }), "800px");
}

function initStrandbar(): void {
  const root = $("#strandbar-root");
  if (root) onVisible(root, () => void import("./strandbar").then((m) => m.mountStrandbar(root)).catch(() => {
    root.style.minHeight = "0";
    root.textContent = "The groove could not be loaded. Reload the page to try again.";
  }), "800px");
}

function initPlayer(): void {
  const root = $("#player-root");
  if (root) onVisible(root, () => void import("./player/player").then((m) => m.mountPlayer(root)).catch(() => {
    root.style.minHeight = "0";
    root.textContent = "The player could not be loaded. Reload the page to try again.";
  }), "900px");
}

function initVerisim(): void {
  const root = $("#verisim-root");
  if (root) onVisible(root, () => void import("./verisim").then((m) => m.mountVerisim(root)).catch(() => {
    root.style.minHeight = "0";
    root.textContent = "The comparison could not be loaded. Reload the page to try again.";
  }), "800px");
}

initNav();
// The family browser also boots on the standalone instrument review page.
const families = $("#instruments-root");
if (families) onVisible(families, () => void import("./instruments").catch(() => {
  families.textContent = "The instrument families could not load. Reload the page to try again.";
}), "1000px");
void initHero();
initVerisim();
initStrandbar();
initKit();
initPlayer();
void initGroups();
void initCharts();
initViewers();
initLive();
void initMethod();
initMixer();
void initRegisterNote();
