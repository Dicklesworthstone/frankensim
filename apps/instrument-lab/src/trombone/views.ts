import { BODY, TIP, type Event, type Program, type Seat, type Snapshot } from "./take.ts";
import { type Focus, type Stage } from "./stage.ts";
import { amber, axis, button, choice, dim, dot, grid, ice, ivory, jade, key, label, line, node,
  graph, number, pad, paper, peak, pointer, pressed, spelling, text, type G } from "./draw.ts";
import { clamp } from "./positions.ts";
import { v, type V } from "./turning.ts";
import { contactY } from "./model.ts";
import type { Microphone, Panel } from "./scope.ts";
import { analyser } from "./spectrum.ts";
import { listener, pattern } from "./radiation.ts";
import type { Played } from "./monitor.ts";

const names = {
  whole: "Full", grip: "Hand brace", cup: "Cup", flare: "Flare", crook: "Crook",
  stamp: "Engraving", return: "Tuning bow", medal: "Badge", long: "Side",
  lips: "Lips", tongue: "Tongue", contact: "Contact",
  player: "Full", portrait: "Portrait", slideHand: "Right hand", pads: "Finger pads", support: "Left hand",
  tendons: "Tendons", bone: "Bones", lungs: "Lungs", ribs: "Rib cage", diaphragm: "Diaphragm",
  polar: "Side", elevated: "Above", axial: "On axis",
};
type Chapter = { title: string; panel: Panel; lenses: Focus[]; hint: string };
const chapters = {
  horn: { title: "Trombone", panel: "Pulse",
    lenses: ["whole", "grip", "flare", "cup", "crook", "return", "medal", "stamp"],
    hint: "Drag to turn. Follow the slide or bell label to look closer. Click a panel trace to freeze the sound at that instant." },
  person: { title: "Player", panel: "Forces", lenses: ["player", "portrait", "slideHand", "pads", "support", "tendons", "bone"],
    hint: "The left hand supports the horn. The right thumb pushes the slide out. Index and middle fingers pull it back. In Grip, a negative pad reading means the fingertip has lifted." },
  slide: { title: "Slide", panel: "Forces", lenses: ["long", "grip", "crook", "whole"],
    hint: "Moving the hand brace lengthens two tubes at once. The target is the player’s order. The marker follows the arm under load." },
  mouth: { title: "Embouchure", panel: "Pulse", lenses: ["lips", "contact", "tongue"],
    hint: "The tongue releases the air. Blue and red mark low and high pressure. Try 1/400 speed to follow one buzz. The strip looks into the 12 mm slit, enlarged vertically." },
  breath: { title: "Breath", panel: "Breath", lenses: ["lungs", "ribs", "diaphragm"],
    hint: "The diaphragm descends as the lungs fill. Each lung follows its own volume. Look for quick breaths between phrases, especially in the Allegro." },
  bore: { title: "Bore", panel: "Pulse", lenses: ["whole", "long", "cup", "flare", "crook", "return"],
    hint: "Drag along the graph or use its arrow keys to follow the 81 taps from mouthpiece to bell. Compare the selected pressure with the cup and microphone. Pause for the signed wave." },
  bell: { title: "Bell modes", panel: "Power", lenses: ["flare", "stamp", "return"],
    hint: "Colour shows motion perpendicular to the bell wall. The white hoop marks the rim at rest. Pause to see inward and outward motion. Choose Stem to compare axial and radial travel." },
  radiation: { title: "Radiation", panel: "Pulse", lenses: ["polar", "elevated", "axial"],
    hint: "Radius shows far-field pressure relative to the strongest direction at this frequency. The ray points to the seat centre. Move the frequency slider or change seats. The diagram excludes room reflections." },
  spectrum: { title: "Spectrum", panel: "Pulse", lenses: [],
    hint: "Amber tracks the selected ear. Blue tracks the other. Each line uses the last 85 ms of pressure at the seat, in dB re 20 µPa. Click the two-second history to freeze the view there. The strongest line may be an overtone." },
  study: { title: "Two positions", panel: "Forces", lenses: ["long", "whole", "grip"],
    hint: "Play the two Ds in the Adagio. Count the pressure peaks from cup to bell. The longer tube fits one more at the same pitch." },
} satisfies Record<string, Chapter>;
export type View = keyof typeof chapters;

function ruler(g: G, w: number, h: number, x: number, wanted: number, note?: Played) {
  const first = 10, last = w - 16;
  const point = (metres: number) => first + (last - first) * clamp(metres / .616);
  const center = h * .33;
  line(g, first, center, last, center, "#b9ccd161", 2);
  line(g, first, center, point(x), center, amber, 2.2);
  for (let i = 0; i < 7; i++) {
    const p = point(1.48 * (2 ** (i / 12) - 1));
    line(g, p, center - 5, p, center + 5, dim);
    axis(g, p, h - 1, String(1 + i), note?.number === i + 1 ? amber : dim, "center", 11);
  }
  const goal = point(wanted);
  g.beginPath(); g.arc(goal, center, 7.5, 0, Math.PI * 2); g.strokeStyle = jade; g.lineWidth = 1.3; g.stroke();
  dot(g, point(x), center, 4.2, amber);
}

function movableTap(el: HTMLCanvasElement, stage: Stage) {
  const field = stage.field!, s = field.lengths;
  const set = (i: number) => {
    field.tap = clamp(i, 0, s.length - 1);
    el.setAttribute("aria-valuenow", String(field.tap + 1));
    stage.wake();
  };
  el.removeAttribute("aria-hidden");
  el.tabIndex = 0;
  el.setAttribute("role", "slider");
  el.setAttribute("aria-label", "Pressure tap from mouthpiece to bell");
  el.setAttribute("aria-valuemin", "1");
  el.setAttribute("aria-valuemax", String(s.length));
  el.onkeydown = e => {
    const n = field.tap;
    const next = { ArrowLeft: n - 1, ArrowDown: n - 1, ArrowRight: n + 1, ArrowUp: n + 1,
      Home: 0, End: s.length - 1, PageUp: n + 10, PageDown: n - 10 };
    if (!Object.hasOwn(next, e.key)) return;
    e.preventDefault(); e.stopPropagation(); set(next[e.key as keyof typeof next]);
  };
  const pick = (e: PointerEvent) => {
    if (!el.hasPointerCapture(e.pointerId)) return;
    // Grid labels stay put. Physical spacing changes under the hand.
    const mm = clamp((pointer(e, el) * el.clientWidth - 5) / Math.max(1, el.clientWidth - 10)) * s.at(-1)!;
    let i = 0;
    while (i + 1 < s.length && mm > (s[i]! + s[i + 1]!) / 2) i++;
    if (field.tap !== i) set(i);
  };
  el.onpointerdown = e => {
    if (e.button !== 0) return;
    el.setPointerCapture(e.pointerId); pick(e);
  };
  el.onpointermove = pick;
  set(field.tap);
}

function trace(g: G, w: number, h: number, stage: Stage, unsigned: boolean) {
  const { lengths: s, values: p, tap } = stage.field!;
  const x = (j: number) => 5 + (w - 10) * s[j]! / (s.at(-1) || 1);
  const base = unsigned ? h - 3 : h / 2, scale = (base - 2) / (unsigned ? 3450 : 5550);
  line(g, 0, base, w, base, "#c0e4ee5e");
  for (let i = 0; i < p.length; i++) {
    const y = base - p[i]! * scale, c = p[i]! < 0 ? ice : amber;
    line(g, x(i), base, x(i), y, c + "60", 2);
    if (i) line(g, x(i - 1), base - p[i - 1]! * scale, x(i), y, c, 1.55);
    dot(g, x(i), y, 1.65, c);
  }
  line(g, x(tap), 0, x(tap), h, jade, 1.8);
  const y = clamp(base - p[tap]! * scale, 5, h - 5);
  dot(g, x(tap), y, 5.3, "#101e28");
  dot(g, x(tap), y, 3.6, jade);
}

function motion(q: number) {
  return Math.abs(q) >= .1 || !q ? number(q, 3) + " µm" : number(q * 1000, 2) + " nm";
}

// A side view alone hides radial motion. Plot both components
// against physical distance along the axis, including the curvature
// near the rim where the station spacing falls below a millimetre.
function profiles(g: G, w: number, height: number, wall: Float32Array, s: number[]) {
  const left = 20, right = w * .76, base = height - 92, half = Math.min(30, height * .055);
  const x = (i: number) => right - (right - left) * s[i]! / s[0]!;
  line(g, left, base, right, base, "#ccede17a");
  axis(g, left, base + half + 14, "STEM", ivory);
  axis(g, right, base + half + 14, "RIM", ivory, "right");
  for (let i = 1; i < 6; i++) {
    const u = left + (right - left) * i * .1 / s[0]!;
    line(g, u, base - half, u, base + half, "#b5eada38");
  }
  for (const j of [0, 1]) {
    const offset = j * s.length, colour = j ? jade : amber;
    let peak = 0;
    for (let i = 0; i < s.length; i++) peak = Math.max(peak, Math.abs(wall[offset + i]!));
    axis(g, j ? right : left, base - half - 8, (j ? "RADIAL " : "AXIAL ") + motion(peak), colour,
      j ? "right" : "left");
    g.strokeStyle = colour; g.lineWidth = 1.65;
    g.beginPath();
    for (let i = 0; i < s.length; i++) {
      const y = base - half * wall[offset + i]! / Math.max(1e-8, peak);
      g.lineTo(x(i), y);
    }
    g.stroke();
  }
}

// The upper scale follows the hand brace. The lower two dimensions
// compare the lengths of the two legs with the instrument shut.
// Unroll the air column at a fixed distance scale. Show the measured
// pressure lobes even in a slur or a missed attack. No pitch or partial
// is needed to draw them.
function column(g: G, stage: Stage, frame: Snapshot, left: number, right: number, y: number, height: number) {
  const field = stage.field, width = right - left;
  if (!field || width < 88 || height < 272) return;
  field.profile(frame, true);
  const { lengths, values } = field;
  const high = peak(values), mm = width / 4000, compact = width < 194;
  const h = Math.min(46, height * .095), base = y + h / 2;
  const end = left + lengths[lengths.length - 1]! * mm;
  for (let j = 0; j <= 4; j++) {
    const x = left + j * 1000 * mm;
    line(g, x, base - h, x, base + 4, "#bdced74d");
    if (j === 4 || !compact || j === 0) axis(g, x, base + 15, j === 4 ? "4 m" : String(j), dim, "center");
  }
  line(g, left, base, right, base, "#bdced76b");
  const fill = g.createLinearGradient(0, base, 0, base - h);
  fill.addColorStop(0, "#58ddc30d"); fill.addColorStop(.65, "#65e0bd66"); fill.addColorStop(1, "#ffda927f");
  g.beginPath();
  for (let j = 0; j < values.length; j++) {
    g.lineTo(left + lengths[j]! * mm, base - h * values[j]! / Math.max(high, 100));
  }
  g.strokeStyle = jade; g.lineWidth = compact ? 1.35 : 1.8; g.stroke();
  g.lineTo(end, base); g.lineTo(left, base); g.closePath(); g.fillStyle = fill; g.fill();
  dot(g, end, base, 2.8, amber);
  const heading = (compact ? "RMS" : "Peak RMS · 52 ms") + "  " + number(high / 1000, 2) + " kPa";
  axis(g, left, base - h - 7, heading, ivory, "left", compact ? 10 : width < 235 ? 11 : 12);
}

function slideLengths(g: G, w: number, height: number, stage: Stage, d: number, goal: number,
                      travel: number, frame: Snapshot, choices?: Event[]) {
  const { grip, end, bend, length } = stage.model.h;
  const hand = (mm: number) => stage.project(v(grip + mm, -bend));
  const a = hand(0), p = hand(d), b = hand(travel), y = height * .25;
  const small = w < 540, size = small ? 11 : 13;
  const centre = (a.x + b.x) / 2;
  line(g, a.x, y, b.x, y, "#c1d2df77", 1.4);
  if (choices) {
    for (const n of choices) {
      const x = hand(n.metres * 1000).x;
      line(g, x, y - 6, x, y + 6, jade);
      axis(g, x, y - 14, "D₄ · " + n.partial, jade, "center", size);
    }
  } else {
    for (let i = 0; i <= 6; i++) {
      const x = hand(Math.min(travel, 1480 * (2 ** (i / 12) - 1))).x;
      line(g, x, y - 5, x, y + 5, dim);
      axis(g, x, y - 12, String(i + 1), ivory, "center", size);
    }
  }
  line(g, p.x, y, p.x, p.y, amber);
  dot(g, p.x, p.y, 4, amber); dot(g, p.x, y, 4.5, amber);
  g.beginPath(); g.arc(hand(goal * 1000).x, y, 8, 0, Math.PI * 2);
  g.strokeStyle = jade; g.lineWidth = 1.5; g.stroke();
  if (!small) axis(g, centre, y - 39, choices ? "Partial" : "Position", dim, "center", 12);
  const start = stage.project(v(end, -bend)).x, finish = stage.project(v(end + d, -bend)).x;
  const lower = height * .72;
  g.setLineDash([3, 4]);
  for (const x of [start, finish]) line(g, x, p.y + 10, x, lower + 16, "#bbcfdc99");
  g.setLineDash([]);
  for (const sign of [1, -1]) {
    const sy = lower - sign * 9, color = sign === 1 ? amber : jade;
    const from = sign === 1 ? start : finish, to = sign === 1 ? finish : start;
    line(g, from, sy, to, sy, color, 1.8);
    const head = Math.min(7, Math.abs(finish - start) * .48);
    for (const side of [-1, 1]) line(g, to, sy, to - sign * head, sy + side * head * .55, color, 1.8);
  }
  const left = Math.max(12, w * .07);
  axis(g, left, lower - 5, "2 × " + number(d) + " mm", amber, "left", size);
  axis(g, left, lower + 14, "Bore " + number((length + 2 * d) / 1000, 3) + " m", ivory, "left", size);
  if (choices) column(g, stage, frame, Math.max(w * .23, left + size * 8.6), start - 22, lower + 3, height);
  return p;
}

// A leader touches the actual projected world point. Hide it when the
// visitor has turned the instrument or the label would cover its subject.
function leader(g: G, w: number, h: number, stage: Stage, tag: HTMLElement, a: V, x: number, y: number,
                title: string, value: string, ink: string) {
  const p = stage.project(a);
  if (tag.hidden) tag.hidden = false;
  label(tag.firstElementChild as HTMLElement, title); label(tag.lastElementChild as HTMLElement, value);
  const tw = tag.offsetWidth, th = tag.offsetHeight;
  const left = x < 0 ? w + x - tw : x, top = y < 0 ? h + y - th : y;
  tag.style.left = left + "px"; tag.style.top = top + "px";
  const edge = (p.x < left || p.x > left + tw) && p.y > top - 12 && p.y < top + th + 12;
  const tx = edge ? (p.x < left ? left : left + tw) : clamp(p.x, left + 12, left + tw - 12);
  const ty = edge ? clamp(p.y, top + 12, top + th - 12) : clamp(p.y, top, top + th);
  if (!p.front || Math.hypot(tx - p.x, ty - p.y) < 32) { tag.hidden = true; return; }
  g.beginPath(); g.moveTo(p.x, p.y);
  if (edge) g.lineTo(tx + .2 * (p.x - tx), ty);
  else g.lineTo(tx, ty + .28 * (p.y - ty));
  g.lineTo(tx, ty);
  g.strokeStyle = ink; g.lineWidth = 1; g.stroke();
  dot(g, p.x, p.y, 8, "#0b1528ad");
  g.beginPath(); g.arc(p.x, p.y, 8, 0, Math.PI * 2); g.stroke();
  dot(g, p.x, p.y, 3.2, ink);
}

// Draw each normal load in the plane of its own fingertip. An empty
// ring marks separation. The projected scale is 1.8 mm on the rod per N.
function pressure(g: G, stage: Stage, body: Float32Array, brace: number, radius: number) {
  for (const [i, k] of [BODY.thumb, BODY.index, BODY.middle].entries()) {
    const sign = i ? 1 : -1, ink = [amber, jade, ice][i]!;
    const f = body[k]!, site = v(brace + sign * radius, contactY[i]!);
    const p = stage.project(site), q = stage.project(site.add(v(sign * f * 1.8)));
    if (!p.front) continue;
    const angle = Math.atan2(q.y - p.y, q.x - p.x), length = Math.hypot(q.x - p.x, q.y - p.y);
    g.save(); g.translate(p.x, p.y); g.rotate(angle);
    if (length < 8) {
      dot(g, 0, 0, 5.2, "#0a1924ea");
      g.strokeStyle = ink; g.lineWidth = 1.6; g.stroke();
      if (f > 0) dot(g, 0, 0, 2.7, ink);
    } else {
      const a = Math.min(length * .64, 11);
      g.beginPath(); g.moveTo(length, 0); g.lineTo(0, 0);
      g.lineTo(a, -a / 2); g.moveTo(0, 0); g.lineTo(a, a / 2);
      g.strokeStyle = "#081523eb"; g.lineWidth = 6.5; g.stroke();
      g.strokeStyle = ink; g.lineWidth = 3; g.stroke();
    }
    g.restore();
  }
}

export function views(stage: Stage, program: Program, panel: (name: Panel, bore?: boolean) => void, jump: (n: Event) => void,
                      inspect: (time: number) => void) {
  const { model, layers } = stage, { h } = model;
  const tags = [button("call1"), button("call2")] as const;
  const tapLabel = node("tap");
  const brace = node("brace"), manual = node<HTMLInputElement>("manual");
  const travel = 1000 * program.horn.wrap.travel;
  let offset = 0;
  // In the side camera the projection of the track is monotone. Invert
  // that projection, including perspective, down to the range control's
  // 0.1 mm resolution. Change only the order to the arm.
  brace.onpointerdown = e => {
    if (e.button !== 0 || !e.isPrimary) return;
    const box = brace.getBoundingClientRect();
    offset = e.clientX - box.left - box.width / 2;
    brace.setPointerCapture(e.pointerId);
  };
  brace.onpointermove = e => {
    if (brace.hidden || !brace.hasPointerCapture(e.pointerId)) return;
    const x = e.clientX - pad("horn").getBoundingClientRect().left - offset;
    let lo = 0, hi = travel;
    for (let i = 0; i < 16; i++) {
      const mid = .5 * (lo + hi);
      if (stage.project(v(h.grip + mid, -h.bend)).x < x) lo = mid;
      else hi = mid;
    }
    manual.value = (.5 * (lo + hi)).toFixed(1);
    manual.dispatchEvent(new Event("input"));
  };
  const strip = node("lens"), shots = node("shots"), nav = node("views");
  let view: View = "horn", metal = "", drawStrip: HTMLCanvasElement | undefined;
  let hz = 1760, ear = 0, band = 6000, bars = false;
  let spectrum: ReturnType<typeof analyser> | undefined;
  const compass = new Map<Seat, number[]>();
  let point: ((x: number, y: number) => number | undefined) | undefined;
  pad("front").onclick = e => {
    const t = point?.(e.offsetX, e.offsetY);
    if (Number.isFinite(t)) inspect(t!);
  };
  const buttons = (Object.keys(chapters) as View[]).map(id => {
    const button = key(chapters[id].title, () => select(id), nav);
    if (id === "person") {
      button.onpointerenter = button.onfocus = () => { void stage.anticipatePlayer(); };
    }
    return button;
  });
  const ds = [5, 6].map(partial => program.score.notes.find(n =>
    n.pitch === "D4" && n.movement === 1 && n.partial === partial && n.end - n.start >= .33)!);
  // Two instants in the same outward stroke. These are bookmarks in
  // the solved recital. Even the sign of the reaction comes from it.
  const pushAt = 97.028, brakeAt = 97.078;
  const hint = node("hint"), title = document.createElement("b");
  let help = "";
  const focus = (id: Focus) => {
    stage.reset(id);
    if (view === "person") panel(id === "slideHand" || id === "pads" || id === "tendons" || id === "bone" ? "Grip" : "Forces");
    for (const el of shots.children as HTMLCollectionOf<HTMLButtonElement>) {
      const selected = el.dataset.focus === id;
      pressed(el, selected);
      if (selected) {
        const x = el.offsetLeft - shots.scrollLeft;
        if (x < 0 || x + el.offsetWidth > shots.clientWidth) shots.scrollLeft += x - (shots.clientWidth - el.offsetWidth) / 2;
      }
    }
    if (id === "pads" && !document.body.classList.contains("live")) {
      hint.replaceChildren();
      key("Thumb pushes", () => inspect(pushAt), hint);
      key("Fingers brake", () => inspect(brakeAt), hint);
      hint.append("50 ms apart");
    } else hint.replaceChildren(title, help);
  };
  // The choice and the mesh must agree on the first frame, even when
  // paused on a cached page. A mode index belongs to just one metal.
  function prepare(next: Snapshot["metal"]) {
    if (view !== "bell" || metal === next) return;
    metal = next;
    const options = choice("mode");
    options.replaceChildren(new Option("All modes", "-1"));
    program.horn.metals[next].modes.forEach((m, i) => options.add(new Option(number(m.hz) + " Hz", String(i))));
    options.value = String(layers.mode = -1);
  }
  function select(next: View) {
    view = next;
    const chapter = chapters[next];
    node("scene").classList.toggle("flat", next === "spectrum");
    pad("horn").tabIndex = next === "spectrum" ? -1 : 0;
    point = undefined; spectrum = undefined;
    panel(chapter.panel, next === "bore");
    buttons.forEach(b => {
      const chosen = b.textContent === chapter.title;
      pressed(b, chosen);
      if (chosen && nav.scrollWidth > nav.clientWidth) {
        const center = b.getBoundingClientRect().left - nav.getBoundingClientRect().left + b.clientWidth / 2;
        nav.scrollLeft += center - nav.clientWidth / 2;
      }
    });
    pressed(button("study"), view === "study");
    shots.replaceChildren();
    for (const f of chapter.lenses) {
      const button = key(names[f], () => focus(f), shots);
      if (next === "bell") button.textContent = f === "return" ? "Stem" : f === "stamp" ? "Rim" : names[f];
      button.dataset.focus = f;
    }
    shots.scrollLeft = 0;
    title.textContent = chapter.title;
    const live = document.body.classList.contains("live");
    help = live && next === "slide"
      ? "Choose Hold note, then drag the hand brace in Side view. The green ring shows the target. Two arrows show how much tube you’ve added."
      : live && next === "study"
      ? "Sound D₄ twice with the same breath and lip settings. Count the pressure peaks. The longer slide lets the sixth partial sound instead of the fifth."
      : live && next === "mouth"
        ? "Freeze the view to explore the last four seconds. Step sample by sample to see contact and release at the rim."
        : chapter.hint;
    if (chapter.lenses.length) focus(chapter.lenses[0]!);
    else hint.replaceChildren(title, help);
    layers.show = next === "horn" || next === "slide" || next === "study" ? "outside" : next;
    strip.replaceChildren(); drawStrip = undefined;
    metal = "";
    if (next === "radiation") {
      strip.innerHTML = '<select id="octave" aria-label="Frequency presets"></select><input id="beam" aria-label="Radiation frequency" type="range" min="0" max="1000"><span id="hz"></span>';
      const preset = choice("octave"), slider = node<HTMLInputElement>("beam");
      preset.add(new Option("Overtones", ""));
      for (const f of [110, 220, 440, 880, 1760, 3520, 7040, 14000]) preset.add(new Option(f + " Hz", String(f)));
      function draw() {
        stage.pattern(hz);
        slider.value = String(1000 * Math.log(hz / 60) / Math.log(14000 / 60));
        text("hz", hz + " Hz");
        slider.setAttribute("aria-valuetext", hz + " Hz"); stage.wake();
      }
      preset.onchange = () => { if (preset.value) { hz = +preset.value; draw(); } };
      slider.oninput = () => { preset.value = ""; hz = Math.round(60 * (14000 / 60) ** (+slider.value / 1000)); draw(); };
      draw();
    } else if (next === "spectrum") {
      spectrum = analyser();
      strip.innerHTML = '<select id="ear" aria-label="Microphone"><option>Left ear</option><option>Right ear</option></select>' +
        '<select id="span" aria-label="Upper limit"><option value="2000">2 kHz</option><option value="6000">6 kHz</option><option value="14000">14 kHz</option></select>';
      const side = choice("ear"), range = choice("span");
      side.selectedIndex = ear; range.value = String(band);
      side.onchange = () => { ear = side.selectedIndex; stage.wake(); };
      range.onchange = () => { band = +range.value; stage.wake(); };
      const toggle = key("Lines only", () => { bars = !bars; pressed(toggle, bars); stage.wake(); }, strip);
      pressed(toggle, bars);
    } else if (next === "bell") {
      strip.innerHTML = '<select id="mode" aria-label="Wall mode"></select><select id="gain" aria-label="Displacement magnification"></select><span id="deflection"></span>';
      const gain = choice("gain");
      for (const k of [1, 100, 500, 2000, 10000, 100000]) gain.add(new Option(k + "×", String(k)));
      gain.value = String(layers.gain);
      gain.onchange = () => { layers.gain = +gain.value; stage.wake(); };
      choice("mode").onchange = () => { layers.mode = +choice("mode").value; stage.wake(); };
    } else if (next === "study") {
      ds.forEach(n => {
        const b = key("Position " + n.number + " · partial " + n.partial, () => jump(n), strip);
        b.title = live ? "Play D4 with this reach" : "Hear D4 in bar " + n.bar + " of the Adagio";
      });
      const value = document.createElement("span"); value.id = "studyValue"; strip.append(value);
    } else {
      strip.innerHTML = '<span id="legend"></span><canvas aria-hidden="true"></canvas><span id="distance"></span>';
      drawStrip = strip.querySelector("canvas")!;
      if (next === "bore") movableTap(drawStrip, stage);
    }
    stage.wake();
  }
  button("study").onclick = () => {
    select("study"); jump(ds[0]!);
    node("studio").scrollIntoView();
  };
  button("gripStudy").onclick = () => {
    select("person"); focus("pads"); inspect(pushAt);
    node("studio").scrollIntoView();
  };
  tags[0].onclick = () => select("slide");
  tags[1].onclick = () => select("bell");
  button("plus").onclick = () => stage.magnify(1.2);
  button("minus").onclick = () => stage.magnify(1 / 1.2);
  button("reset").onclick = () => stage.reset();
  select(view);
  function draw(frame: Snapshot | undefined, n: Played | undefined, tail: Microphone, seat: Seat) {
    const { g, w, h: height } = paper(pad("front"), 1.5);
    const showTags = view === "horn" && stage.focus === "whole" && !stage.moved && w >= 415 && frame;
    if (!showTags) for (const tag of tags) if (!tag.hidden) tag.hidden = true;
    if ((view !== "bore" || !frame) && !tapLabel.hidden) tapLabel.hidden = true;
    const side = (view === "slide" || view === "study") && stage.focus === "long" && !stage.moved;
    brace.hidden = !(side && view === "slide" && frame && document.body.classList.contains("live"));
    if (view === "radiation") {
      const a = stage.pattern(hz).ray(seat);
      const p = stage.project(h.axis), q = stage.project(a.end), cross = stage.project(a.contact);
      g.setLineDash([4, 5]);
      line(g, p.x, p.y, q.x, q.y, "#ffe7c6ba", 1.4);
      g.setLineDash([]);
      dot(g, p.x, p.y, 3.5, ivory);
      dot(g, cross.x, cross.y, 7, "#17211c");
      dot(g, cross.x, cross.y, 4.2, amber);
      dot(g, q.x, q.y, 4.4, ivory);
      const db = 20 * Math.log10(a.relative);
      g.shadowBlur = 6; g.shadowColor = "#051519";
      axis(g, 16, 62, number(a.angle * 180 / Math.PI, 0) + "°  ·  " + number(a.distance, 2) + " m", ivory, "left", 12);
      axis(g, 16, 80, number(db) + " dB", amber, "left", 13);
      if (w >= 555 && height >= 343) {
        // The same angle cut through every measured frequency. The
        // reference for each point is the strongest sector on that ring.
        const { f } = program.beam;
        if (!compass.has(seat)) {
          const theta = listener(program.book.room, seat).angle;
          compass.set(seat, f.map(freq => {
            const p = pattern(program.beam, freq);
            return 20 * Math.log10(p.nearest(theta) / p.scale);
          }));
        }
        const values = compass.get(seat)!;
        const left = w - Math.min(302, .42 * w), right = w - 24, bottom = height - 30;
        const x = (f: number) => left + (right - left) * Math.log(f / 60) / Math.log(14000 / 60);
        const y = (d: number) => bottom - 54 * clamp(1 + d / 32);
        g.fillStyle = "#07141ed8"; g.beginPath(); g.roundRect(left - 33, bottom - 67, right - left + 48, 90, 9); g.fill();
        for (const d of [0, -12, -24]) {
          line(g, left, y(d), right, y(d), grid);
          axis(g, left - 6, y(d) + 4, number(d, 0), dim, "right");
        }
        for (const f of [110, 440, 1760, 7040]) {
          line(g, x(f), y(0), x(f), bottom, grid);
          axis(g, x(f), bottom + 15, String(f), dim, "center");
        }
        g.beginPath();
        f.forEach((freq, i) => g.lineTo(x(freq), y(values[i]!)));
        g.strokeStyle = jade; g.lineWidth = 1.8; g.stroke();
        line(g, x(hz), y(0), x(hz), bottom, amber);
        dot(g, x(hz), y(db), 3.6, amber);
      }
      g.shadowBlur = 0;
      return;
    }
    if (spectrum) {
      point = spectrum.render(g, w, height, frame?.time ?? 0, tail, seat + frame?.metal, band, ear, bars);
      return;
    }
    if (!frame) return;
    const b = frame.body, x = b[BODY.actual]!, goal = b[BODY.goal]!, d = x * 1000;
    if (side) {
      const at = slideLengths(g, w, height, stage, d, goal, travel, frame, view === "study" ? ds : undefined);
      if (!brace.hidden) {
        brace.style.left = at.x + "px"; brace.style.top = at.y + "px";
      }
    }
    const pads = view === "person" && stage.focus === "pads";
    if (view === "bore" && drawStrip) {
      const field = stage.field!, i = field.tap;
      const id = "Tap " + (i + 1) + " · " + number(field.lengths[i]!, 0) + " mm";
      const value = number(field.values[i]!, 0) + (layers.rms ? " Pa RMS" : " Pa");
      drawStrip.setAttribute("aria-valuetext", id + ", " + value);
      leader(g, w, height, stage, tapLabel, field.centre(i), 14, 46, id, value, jade);
    }
    if (pads && !stage.loading) pressure(g, stage, b, h.grip + d, program.horn.wrap.braceRadius * 1000);
    if (showTags) {
      const mini = w >= 610 && height >= 366;
      for (const tag of tags) tag.classList.toggle("mini", mini);
      leader(g, w, height, stage, tags[0], v(h.grip + d, -h.bend), 18, 49,
        "Slide ↗", number(d) + " mm", amber);
      leader(g, w, height, stage, tags[1], h.axis, -20, -58,
        "Bell flow ↗", number(frame.tip[TIP.bell]!, 0) + " mL/s", jade);
      if (mini && !tags[0].hidden) {
        const rail = frame.trace("body", BODY.actual, .6), aim = frame.trace("body", BODY.goal, .6);
        graph(pad("stroke"), rail, amber, Math.max(.012, peak(rail.values), peak(aim.values)), true, undefined, x, aim);
      }
      if (mini && !tags[1].hidden) {
        const out = frame.trace("tip", TIP.bell, .024);
        graph(pad("outlet"), out, jade, Math.max(20, peak(out.values)), false, undefined, frame.tip[TIP.bell]);
      }
    }
    if (view === "bell") {
      const wall = stage.field!.wall, end = wall.length / 2 - 1;
      text("deflection", "Rim " + motion(wall[end]!) + " · " + number(layers.scale, 0) + "×");
      if (!stage.moved && stage.focus === "return" && w >= 300 && height >= 315)
        profiles(g, w, height, wall, program.horn.metals[frame.metal].points);
      if (!stage.moved && stage.focus === "stamp") {
        const right = w - 18;
        axis(g, right, height / 2 - 8, "AXIAL  " + motion(wall[end]!), amber, "right");
        axis(g, right, height / 2 + 10, "RADIAL  " + motion(wall[wall.length - 1]!), jade, "right");
      }
      const palette = g.createLinearGradient(18, 0, 112, 0);
      palette.addColorStop(0, layers.rms ? "#102f59" : "#428fff");
      palette.addColorStop(layers.rms ? .29 : .5, layers.rms ? "#49d2ce" : "#f2eeda");
      palette.addColorStop(1, layers.rms ? "#ffce69" : "#ff4e2f");
      g.save();
      g.shadowBlur = 4; g.shadowColor = "#081825";
      axis(g, 18, 60, layers.rms ? "RMS · 52 ms" : "IN         OUT", ivory, "left", 11);
      g.fillStyle = palette; g.fillRect(18, 68, 94, 5);
      axis(g, 18, 90, (layers.rms ? "0–" : "±") + motion(stage.field!.normalScale), ivory, "left", 11);
      g.restore();
    } else if (view === "study") {
      text("studyValue", n ? spelling(n.pitch) + " · " + number(d, 0) + " mm" : "Rest");
      ds.forEach((a, i) => pressed(strip.children[i] as HTMLElement,
        a === n || !!frame.layout && n?.midi === a.midi && n.partial === a.partial));
    } else if (drawStrip) {
      const { g, w, h } = paper(drawStrip);
      if (pads) {
        const thumb = b[BODY.thumb]!, first = b[BODY.index]!, second = b[BODY.middle]!;
        const net = thumb - first - second;
        text("legend", "Force on brace");
        text("distance", number(Math.abs(net)) + (net < 0 ? " N in" : " N out"));
        const mid = w / 2, y = h / 2, unit = mid / 42;
        line(g, 0, y, w, y, "#b9ccd12e", 6);
        line(g, mid, y, mid + unit * thumb, y, amber, 6);
        line(g, mid, y, mid - unit * first, y, jade, 6);
        line(g, mid - unit * first, y, mid - unit * (first + second), y, ice, 6);
        line(g, mid, y - 9, mid, y + 9, ivory);
        if (w > 230) {
          axis(g, 0, y + 4, "Pull", ice, "left", 11);
          axis(g, w, y + 4, "Push", amber, "right", 11);
        }
      } else if (view === "bore") {
        text("legend", layers.rms ? "RMS · 52 ms" : "Pressure · Pa");
        text("distance", number((stage.model.h.length + 2 * d) / 1000, 3) + " m");
        trace(g, w, h, stage, layers.rms);
      } else if (view === "breath") {
        const intake = b[BODY.inhale]! > 2;
        const flow = frame.trace("body", BODY.flow, .052).values;
        const out = flow.reduce((s, q) => s + q, 0) / flow.length;
        text("legend", intake ? "Filling" : out > 2 ? "Exhaling" : "Rest");
        text("distance", number(.001 * (b[BODY.left]! + b[BODY.right]!), 3) + " L");
        for (const [i, j] of [BODY.left, BODY.right].entries()) {
          const x = (w / 2 + 5) * i, length = w / 2 - 5, y = h * .5;
          line(g, x, y, x + length, y, "#b9ccd12e", 6);
          line(g, x, y, x + length * clamp(b[j]! / 3550), y, intake ? jade : amber, 6);
        }
      } else if (view === "mouth") {
        const half = frame.tip[TIP.gap]!, { sag_m, power } = program.horn.lips;
        text("legend", half <= 0 ? "Closed" : "Aperture");
        text("distance", number(2 * Math.max(0, half), 3) + " mm");
        const a = h * .5, cc = half <= 0 ? amber : jade;
        line(g, 0, a, w, a, "#cadae544");
        for (const side of [-1, 1]) {
          g.beginPath(); g.moveTo(0, a);
          for (let j = 0; j <= 112; j++) {
            const height = Math.max(0, half - 1000 * sag_m * Math.abs(j / 56 - 1) ** power);
            g.lineTo(w * j / 112, a + (a - 1) * side * clamp(height / 1.5));
          }
          g.strokeStyle = cc; g.lineWidth = 1.4; g.stroke();
          g.lineTo(w, a); g.fillStyle = cc + "44"; g.fill();
        }
      } else {
        text("legend", view === "slide" ? "Target ◯" : "Slide position");
        text("distance", view === "slide" ? number(d, 1) + " mm" : n ? "Partial " + n.partial : "Rest");
        ruler(g, w, h, x, goal, n);
      }
    }
  }
  // The listening score links to an instant and a view. Limit camera
  // choices to the ones this view actually offers in its shot strip.
  function open(params: URLSearchParams) {
    const next = params.get("view") as View | null;
    if (!next || !Object.hasOwn(chapters, next)) return;
    select(next);
    const shot = chapters[next].lenses.find(f => f === params.get("focus"));
    if (shot) focus(shot);
  }
  return { select, prepare, draw, open, get view() { return view; } };
}
