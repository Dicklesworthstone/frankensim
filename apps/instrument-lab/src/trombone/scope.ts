import { BODY as B, TIP as P, type Snapshot, type Trace } from "./take.ts";
import { amber, jade, ice, graph, key, label, node, number, peak, pointer, pressed, text } from "./draw.ts";

type Probe = [
  name: string, family: "body" | "tip" | "mic" | "field", column: number, unit: string,
  multiplier: number, decimals: number, minimum: number, nonnegative?: boolean
];
const probes = {
  cup: ["Cup pressure", "tip", P.cup, "Pa", 1, 0, 40],
  bore: ["Bore tap", "field", 0, "Pa", 1, 0, 25],
  gap: ["Lip gap", "tip", P.gap, "mm", 2, 3, .12],
  seat: ["Mic · left", "mic", 0, "mPa", 1000, 1, 16],
  other: ["Mic · right", "mic", 1, "mPa", 1000, 1, 16],
  chamber: ["Mouth pressure", "tip", P.mouth, "Pa", 1, 0, 100],
  jet: ["Lip jet", "tip", P.jet, "mL/s", 1, 0, 25],
  sweep: ["Swept flow", "tip", P.swept, "mL/s", 1, 1, 10],
  load: ["Lip contact", "tip", P.contact, "mN", 1000, 2, .5, true],
  forward: ["Lip reach", "tip", P.out, "mm", 1, 3, .2],
  bell: ["Bell flow", "tip", P.bell, "mL/s", 1, 0, 20],
  effort: ["Breath drive", "body", B.effort, "Pa", 1, 0, 100],
  air: ["Lung pressure", "body", B.lungs, "Pa", 1, 0, 100],
  in: ["Intake", "body", B.inhale, "L/s", .001, 2, .1, true],
  out: ["Tracheal flow", "body", B.flow, "mL/s", 1, 0, 20],
  descent: ["Diaphragm", "body", B.descent, "mm", 1, 2, 2],
  recoil: ["Lung recoil", "body", B.recoil, "Pa", 1, 0, 50],
  muscle: ["Muscle pressure", "body", B.muscle, "Pa", 1, 0, 50],
  elbow: ["Elbow bend", "body", B.elbow, "°", 180 / Math.PI, 1, 10, true],
  tongue: ["Tongue gap", "body", B.blade, "mm", 1, 2, .2, true],
  jaw: ["Jaw opening", "body", B.jaw, "°", 180 / Math.PI, 2, .2],
  x: ["Slide travel", "body", B.actual, "mm", 1000, 1, 12, true],
  target: ["Hand target", "body", B.goal, "mm", 1000, 1, 12, true],
  speed: ["Slide speed", "body", B.speed, "m/s", 1, 2, .1],
  hand: ["Hand force", "body", B.hand, "N", 1, 2, .1],
  return: ["Air on slide", "body", B.reaction, "mN", 1000, 1, 1],
  palm: ["Palm travel", "body", B.palm, "mm", 1000, 1, 12, true],
  thumb: ["Thumb force", "body", B.thumb, "N", 1, 2, .5, true],
  index: ["Index force", "body", B.index, "N", 1, 2, .5, true],
  middle: ["Middle force", "body", B.middle, "N", 1, 2, .5, true],
  padT: ["Thumb pad", "body", B.thumb + 1, "mm", 1, 2, .1],
  padI: ["Index pad", "body", B.index + 1, "mm", 1, 2, .1],
  padM: ["Middle pad", "body", B.middle + 1, "mm", 1, 2, .1],
  fpl: ["Thumb · long", "body", B.thumb + 2, "N", 1, 2, .5, true],
  fpb: ["Thumb · short", "body", B.thumb + 3, "N", 1, 2, .5, true],
  fdp1: ["Index · deep", "body", B.index + 2, "N", 1, 2, .5, true],
  fds1: ["Index · superficial", "body", B.index + 3, "N", 1, 2, .5, true],
  fdp2: ["Middle · deep", "body", B.middle + 2, "N", 1, 2, .5, true],
  fds2: ["Middle · superficial", "body", B.middle + 3, "N", 1, 2, .5, true],
  jetW: ["Jet power", "body", B.jetW, "mW", 1000, 1, 5],
  sweepW: ["Lip work rate", "body", B.sweepW, "mW", 1000, 1, 1],
  cupW: ["Into the cup", "body", B.cupW, "mW", 1000, 1, 1],
} satisfies Record<string, Probe>;
type Pick = keyof typeof probes;
const presets = {
  Pulse: ["cup", "gap", "seat"],
  Breath: ["air", "descent", "tongue"],
  Forces: ["x", "hand", "return"],
  Grip: ["thumb", "index", "middle"],
  Power: ["jetW", "sweepW", "cupW"],
} as const;
export type Panel = keyof typeof presets;

export type Microphone = (time: number, length: number, ear: number) => Trace | undefined;
export function scope(invalidate: () => void, freeze: (time: number) => void, tap: () => number) {
  let panel: Panel = "Pulse";
  let probing = false;
  const list = node("panels"), gauges = node("gauges");
  const tabs = (Object.keys(presets) as Panel[]).map(name => key(name, () => select(name), list));
  const tags = [0, 1].map(() => {
    const box = document.createElement("div");
    box.innerHTML = "<span></span><br><strong><b></b> <span></span></strong>";
    gauges.append(box);
    const [name, unit] = box.querySelectorAll("span");
    return { name: name!, value: box.querySelector("b")!, unit: unit! };
  });
  const rows = [amber, jade, ice].map(color => {
    const shell = document.createElement("div"); shell.className = "trace";
    const title = document.createElement("header"), select = document.createElement("select");
    select.setAttribute("aria-label", "Signal to plot");
    for (const [id, [name]] of Object.entries(probes)) select.add(new Option(name, id));
    select.onchange = invalidate;
    const output = document.createElement("output"), plot = document.createElement("canvas");
    output.style.color = color;
    title.append(select, output); shell.append(title, plot); node("scopes").append(shell);
    const row = { select, output, plot, color, trace: undefined as Trace | undefined };
    plot.title = "Click on a trace to freeze that instant";
    plot.onclick = e => {
      const a = row.trace;
      if (a) freeze(a.start + Math.round(pointer(e, plot) * (a.values.length - 1)) / a.rate);
    };
    return row;
  });
  function select(name: Panel, bore = probing) {
    panel = name;
    probing = bore;
    for (const b of tabs) pressed(b, b.textContent === name);
    rows.forEach((r, i) => { r.select.value = presets[name][i]!; });
    if (bore && name === "Pulse") rows[1]!.select.value = "bore";
    invalidate();
  }
  select(panel);
  function draw(t: number, frame: Snapshot | undefined, mic: Microphone, span: number) {
    const b = frame?.body;
    const hold = (i: number, title: string, n: number, unit: string, digits = 0) => {
      const el = tags[i]!;
      label(el.name, title); label(el.value, b ? number(n, digits) : "—"); label(el.unit, unit);
    };
    const f = (i: number) => b?.[i] ?? 0;
    if (panel === "Forces") {
      hold(0, "Reflected arm mass", 1000 * f(B.load), "g", 1);
      hold(1, "Slide speed", f(B.speed), "m/s", 2);
    } else if (panel === "Grip") {
      hold(0, "Net push", f(B.thumb) - f(B.index) - f(B.middle), "N", 2);
      hold(1, "Palm − slide", 1000 * (f(B.palm) - f(B.slide)), "mm", 2);
    } else if (panel === "Breath") {
      hold(0, "Lung volume", .001 * (f(B.left) + f(B.right)), "L", 2);
      hold(1, "Inhaling", .001 * f(B.inhale), "L/s", 2);
    } else if (panel === "Power") {
      hold(0, "Lip contact", f(B.closed) * 100, "% of ms");
      hold(1, "Cup work rate", f(B.cupW) * 1000, "mW", 1);
    } else {
      hold(0, "Breath pressure", f(B.lungs), "Pa");
      hold(1, "Slide extension", f(B.actual) * 1000, "mm", 1);
    }
    let fast = false, slow = false;
    for (const row of rows) {
      const [, group, column, unit, mul, digits, min, positive]: Probe = probes[row.select.value as Pick];
      // The overview field is only 250 Hz. Never plot that as an
      // acoustic waveform. Pausing loads the 12 kHz signed history.
      const bore = group === "field", rms = bore && !!frame?.pressureRms;
      if (bore) label(row.select.selectedOptions[0]!, "Tap " + (tap() + 1) + (rms ? " · RMS" : " · wave"));
      const long = group === "body" || rms, length = long ? .6 : span;
      const a = group === "mic" ? mic(t, length, column) : rms ? frame!.pressureRms!(tap(), length) :
        frame?.trace(group, bore ? tap() : column, length);
      fast ||= !long; slow ||= long;
      row.trace = a;
      // Read the interpolated picture at the cursor. The nearest stored
      // envelope sample may be four milliseconds away on a steep attack.
      const n = !frame || group === "mic" ? a?.values[a.cursor ?? (a.values.length >> 1)] :
        rms ? Math.fround(Math.sqrt(Math.max(0, frame.energy![tap()]!))) : frame[group][bore ? tap() : column];
      label(row.output, n == null ? "—" : number(n * mul, digits) + " " + unit);
      const scale = Math.max(min / mul, a ? peak(a.values) : 0);
      const contact = group === "tip" && column === P.gap ? frame?.trace("tip", P.contact, length) : undefined;
      graph(row.plot, a, row.color, scale, positive || rms, contact, n);
      row.output.title = "Full scale " + number(scale * mul, digits) + " " + unit + " · " + Math.round(length * 1000) + " ms";
    }
    const windows = [fast ? number(1000 * span, 1) : "", slow ? "600" : ""].filter(Boolean).join(" / ");
    text("probeRate", windows + " ms · " + (frame?.detail ? "detail" : "overview"));
    text("moment", t.toFixed(5) + " s");
  }
  return { draw, select, get panel() { return panel; } };
}
