// The "Air" panel: which pictures of the air are on, what their colours and lengths mean, and the
// numbers at the probe. It joins the panel, the worker and the drawings; none of them computes air.

import type { FlightRecord } from "../flightRecord.ts";
import { GRID, s, TEXT, ticks } from "../flightReport.ts";
import type { FlightView } from "../flightView.ts";
import { feet, h, mph } from "../hud.ts";
import { SCENARIO } from "../kernel/protocol.ts";
import { AirClient, type Answered } from "./airClient.ts";
import {
  FORCE_LOOK,
  forceTotals,
  gradient,
  MOMENT_PER_QUARTER,
  PART_N_PER_M,
  SPEED_RAMP,
  speedRange,
  SPIN_RAMP,
  spinRange,
  WHOLE_N_PER_M,
  windPerMetre,
} from "./airLook.ts";
import type { Probe, ProbeReading, Seen, Vec3, Views, WindBox } from "./airProtocol.ts";
import { AirScene, type Stage } from "./airScene.ts";

export interface AirPanel {
  readonly element: HTMLElement;
  /** Stand in a newly built diorama; `null` leaves the one before it is let go of. */
  attach(stage: Stage | null): void;
  /**
   * Each frame: the flight shown, which of its snapshots, the aircraft's pose there, and the pose it is drawn at.
   * Null when there is no flight.
   */
  frame(shown: { flight: FlightRecord; index: number; pose: FlightView; drawn: FlightView } | null): void;
  /** The panel was opened. The first time, a picture comes on, so that there is something to see. */
  opened(): void;
  /** How much the page has to save, 0 to 2: the air is asked for less often. */
  setThrottle(level: 0 | 1 | 2): void;
}

const NO_FLIGHT = "Start a flight, or watch one again, to see its air.";
const FIRST_PROBE: Vec3 = [-3, -3, 0];
const FIRST_BOX: WindBox = { centre: [-3, 0, 0], halfM: 7, seen: "ground" };
/** The words and the plot follow the flight this often [ms]; the drawings follow every answer. */
const WORDS_EVERY_MS = 200;
/** How near the pointer has to be to take hold of the probe [px]: a mouse, a finger. */
const GRAB_PX = { mouse: 18, touch: 34 } as const;

type Key = "forces" | "streamlines" | "vortices" | "smoke" | "wind" | "probe";

const metres = (m: number): string => `${m.toFixed(1)} m`;
const speedText = (mps: number): string => `${mps.toFixed(1)} m/s (${mph(mps).toFixed(0)} mph)`;
/** A signed number with a true minus sign, and no minus on a zero. */
const signed = (x: number, digits: number): string => {
  const text = Math.abs(x).toFixed(digits);
  return x < 0 && Number(text) !== 0 ? `−${text}` : text;
};

export function createAirPanel(host: HTMLElement): AirPanel {
  const scene = new AirScene();
  let stage: Stage | null = null;
  const on: Record<Key, boolean> = { forces: false, streamlines: false, vortices: false, smoke: false, wind: false, probe: false };
  let box: WindBox = FIRST_BOX;
  let probe: Probe = { at: FIRST_PROBE, rides: true };
  let views: Views = { forces: false, streamlines: false, vortices: false, smoke: false, wind: null, probe: null };
  let last: Answered | null = null;
  let toldAt = 0;
  /** The views whose first answer has not been logged. */
  let toLog = false;
  let everOpened = false;

  const client = new AirClient(
    (answered) => {
      last = answered;
      const { answer, moment, views: asked } = answered;
      scene.draw(answer, moment.pose, asked.wind?.seen ?? null, asked.probe?.rides ?? true);
      fault.hidden = true;
      tell(answered);
      if (toLog) {
        toLog = false;
        const [drawn, solved] = answer.wingCheck;
        console.info(
          JSON.stringify({
            suite: "wright-flyer-app",
            stage: "air-view",
            views: (Object.keys(on) as Key[]).filter((key) => on[key]),
            timeS: answer.timeS,
            points: answer.points,
            ms: Number(answer.ms.toFixed(1)),
            wingsN: solved,
            circulationError: solved === 0 ? null : (drawn - solved) / solved,
            probe: answer.probe === null ? null : { at: answer.probe.at, wind: answer.probe.wind, wings: answer.probe.wings, propellers: answer.probe.propellers },
          }),
        );
      }
    },
    (message) => {
      fault.textContent = `The air could not be worked out here: ${message}`;
      fault.hidden = false;
    },
  );

  /** Something the visitor chose changed: the next question carries it. */
  const change = (): void => {
    views = {
      forces: on.forces,
      streamlines: on.streamlines,
      vortices: on.vortices,
      smoke: on.smoke,
      wind: on.wind ? box : null,
      probe: on.probe ? probe : null,
    };
    toLog = true;
    toldAt = 0;
  };
  const anyOn = (): boolean => Object.values(on).some(Boolean);

  // ---- the parts ----
  const fault = h("p", { class: "air-fault", role: "alert", hidden: true });
  const status = h("p", { class: "air-status", role: "status" }, NO_FLIGHT);
  const checks = new Map<Key, HTMLInputElement>();
  const turn = (key: Key, wanted: boolean): void => {
    on[key] = wanted;
    checks.get(key)!.checked = wanted;
    parts.get(key)!.hidden = !wanted;
    change();
  };
  const parts = new Map<Key, HTMLElement>();
  const section = (key: Key, label: string, ...children: (Node | string)[]): HTMLElement => {
    const check = h("input", { type: "checkbox" });
    check.addEventListener("change", () => turn(key, check.checked));
    checks.set(key, check);
    const part = h("div", { class: "air-part", hidden: true }, ...children);
    parts.set(key, part);
    return h("section", { class: "air-view" }, h("label", { class: "air-switch" }, check, h("span", {}, label)), part);
  };
  /** A colour bar with its two ends. */
  const bar = (ramp: readonly string[], what: string): { element: HTMLElement; say(low: string, high: string): void } => {
    const low = h("span", {}, "");
    const high = h("span", {}, "");
    const element = h("div", { class: "air-bar" }, h("i", { style: `background:${gradient(ramp)}` }), low, h("span", { class: "air-bar-what" }, what), high);
    return {
      element,
      say(a, b) {
        low.textContent = a;
        high.textContent = b;
      },
    };
  };
  const slider = (label: string, range: readonly [number, number], onMove: (value: number) => void): { element: HTMLElement; say(value: number): void } => {
    const input = h("input", { type: "range", min: String(range[0]), max: String(range[1]), step: "0.1", "aria-label": `${label}, metres` });
    const value = h("output", {}, "");
    input.addEventListener("input", () => {
      value.textContent = metres(Number(input.value));
      onMove(Number(input.value));
    });
    return {
      element: h("div", { class: "air-slider" }, h("span", {}, label), input, value),
      say(x) {
        // A place dragged past the end of the slider stretches it.
        if (x < Number(input.min)) input.min = String(Math.floor(x));
        if (x > Number(input.max)) input.max = String(Math.ceil(x));
        input.value = String(x);
        value.textContent = metres(x).replace("-", "−");
      },
    };
  };
  const choice = <T extends string>(name: string, legend: string, options: readonly (readonly [T, string])[], first: T, onPick: (value: T) => void): HTMLElement => {
    const set = h("fieldset", { class: "fieldset" }, h("legend", {}, legend));
    for (const [value, text] of options) {
      const input = h("input", { type: "radio", name, value, checked: value === first });
      input.addEventListener("change", () => {
        if (input.checked) onPick(value);
      });
      set.append(h("label", { class: "radio" }, input, h("span", {}, text)));
    }
    return set;
  };

  const forceValues = new Map<string, HTMLElement>();
  const forceKeys = h("dl", { class: "air-keys" });
  for (const look of FORCE_LOOK) {
    const value = h("dd", {}, "—");
    forceValues.set(look.key, value);
    forceKeys.append(h("dt", {}, h("i", { style: `background:${look.color}` }), look.label), value);
  }
  const forces = section(
    "forces",
    "Forces",
    forceKeys,
    h(
      "p",
      { class: "sub" },
      `Each number adds up all the arrows of its colour. An arrow is 1 m long for ${PART_N_PER_M} N on a strip or a propeller, and for ${WHOLE_N_PER_M.toLocaleString("en-US")} N where it is the weight, the rail and sand, or the sum. The moment is an arc: a quarter turn for ${MOMENT_PER_QUARTER} N·m.`,
    ),
  );

  const streamBar = bar(SPEED_RAMP, "speed past the Flyer");
  const streamlines = section("streamlines", "Streamlines past the wings", streamBar.element, h("p", { class: "sub" }, "The way the air goes past the machine at this moment. It speeds up over a wing and slows beneath it."));

  const spinBar = bar(SPIN_RAMP, "circulation");
  const vortices = section(
    "vortices",
    "Vortex lines",
    spinBar.element,
    h(
      "p",
      { class: "sub" },
      "The engine's own vortices, which make the lift: thick along each strip, thin in the wake. Red and blue turn opposite ways. The engine takes the wake to go straight back from the machine; a real one rolls up behind the tips.",
    ),
  );

  const smoke = section("smoke", "Smoke", h("p", { class: "sub" }, "Let go ahead of each strip of the wings and carried by the engine's air. Each trail is what was let go in the last 1.2 seconds."));

  const windBar = bar(SPEED_RAMP, "speed");
  const windSub = h("p", { class: "sub" }, "");
  const place = (axis: 0 | 1 | 2, value: number): void => {
    const centre: Vec3 = [...box.centre];
    centre[axis] = axis === 2 ? -value : value;
    box = { ...box, centre };
    change();
  };
  const boxSliders = [
    slider("Forward", [-20, 10], (x) => place(0, x)),
    slider("Right", [-10, 10], (x) => place(1, x)),
    slider("Up", [-4, 8], (x) => place(2, x)),
    slider("Width", [2, 30], (x) => {
      box = { ...box, halfM: x / 2 };
      change();
    }),
  ] as const;
  const wind = section(
    "wind",
    "Wind arrows",
    choice<Seen>(
      "air-seen",
      "The air as seen",
      [
        ["ground", "from the sand"],
        ["aboard", "from on board"],
        ["added", "by what the Flyer adds to the wind"],
      ],
      box.seen,
      (seen) => {
        box = { ...box, seen };
        change();
      },
    ),
    windBar.element,
    windSub,
    h("p", { class: "air-group" }, "The box of arrows, from the centre of gravity"),
    ...boxSliders.map((x) => x.element),
  );

  const probeSliders = [
    slider("Forward", [-20, 10], (x) => moveProbe(0, x)),
    slider("Right", [-10, 10], (x) => moveProbe(1, x)),
    slider("Up", [-4, 8], (x) => moveProbe(2, x)),
  ] as const;
  const worldSliders = [
    slider("Down the rail", [-10, 300], (x) => moveProbe(0, x)),
    slider("Right of it", [-20, 20], (x) => moveProbe(1, x)),
    slider("Above the sand", [0, 20], (x) => moveProbe(2, x)),
  ] as const;
  const ridingPart = h("div", {}, ...probeSliders.map((x) => x.element));
  const worldPart = h("div", { hidden: true }, ...worldSliders.map((x) => x.element));
  const sayProbe = (): void => {
    ridingPart.hidden = !probe.rides;
    worldPart.hidden = probe.rides;
    const [x, y, down] = probe.at;
    (probe.rides ? probeSliders : worldSliders).forEach((one, i) => one.say([x, y, -down][i]! + 0));
  };
  function moveProbe(axis: 0 | 1 | 2, value: number): void {
    const at: Vec3 = [...probe.at];
    at[axis] = axis === 2 ? -value : value;
    probe = { ...probe, at };
    change();
  }
  const reading = h("table", { class: "air-reading" });
  const probeFacts = h("p", {}, "");
  const plots = h("div", { class: "air-plots" });
  const plotReadout = h("p", { class: "air-readout", role: "status" }, "");
  const historyTable = h("table", { class: "air-reading" });
  const puffButton = h("button", { type: "button" }, "Let a puff go here");
  puffButton.addEventListener("click", () => client.letGo());
  const probePart = section(
    "probe",
    "Probe",
    h("p", { class: "sub" }, "Drag the yellow ball, or use the sliders. Its arrow is the air over the ground, 1 m for 10 m/s."),
    choice(
      "air-probe",
      "The probe",
      [
        ["rides", "rides with the Flyer"],
        ["stays", "stays over the sand"],
      ],
      "rides",
      (value) => {
        const rides = value === "rides";
        const at = last?.answer.probe?.at;
        if (rides === probe.rides) return;
        probe = { rides, at: at === undefined ? FIRST_PROBE : rides ? scene.aboard(at) : at };
        sayProbe();
        change();
      },
    ),
    ridingPart,
    worldPart,
    reading,
    probeFacts,
    plots,
    plotReadout,
    h("details", {}, h("summary", {}, "The last seconds as a table"), historyTable),
    puffButton,
  );
  boxSliders.forEach((one, i) => one.say([box.centre[0], box.centre[1], -box.centre[2] + 0, 2 * box.halfM][i]!));
  sayProbe();

  const check = h("p", { class: "air-check" }, "");
  const element = h(
    "aside",
    { class: "panel air", hidden: true, "aria-label": "The air" },
    h("h3", {}, "The air"),
    status,
    fault,
    forces,
    streamlines,
    smoke,
    vortices,
    wind,
    probePart,
    check,
    h(
      "p",
      { class: "sub" },
      "Everything here is the wind, the wings' vortices with their mirror images in the sand, and the propellers' streams: the same sum the engine takes the loads from. It has no turbulence, boundary layer or pressure, and a propeller's stream ends two of its radii behind it.",
    ),
  );

  // ---- the words ----
  const say = (el: HTMLElement, text: string): void => {
    if (el.textContent !== text) el.textContent = text;
  };
  function tell({ answer, views: asked }: Answered): void {
    const now = performance.now();
    if (element.hidden || now - toldAt < WORDS_EVERY_MS) return;
    toldAt = now;
    say(status, `At ${answer.timeS.toFixed(1)} s, ${speedText(answer.airspeedMps)} of air past the Flyer.`);
    if (answer.forces !== null) {
      const totals = forceTotals(answer.forces);
      for (const look of FORCE_LOOK) {
        const total = totals.get(look.key) ?? 0;
        say(forceValues.get(look.key)!, `${Math.round(total).toLocaleString("en-US")} ${look.key === "moment" ? "N·m" : "N"}`);
      }
    }
    const [slow, fast] = speedRange("aboard", answer.airspeedMps, answer.windMps);
    streamBar.say(`${slow} m/s`, `${fast} m/s`);
    if (answer.vortices !== null) {
      const most = spinRange(answer.vortices);
      spinBar.say(`−${most} m²/s`, `+${most} m²/s`);
    }
    if (asked.wind !== null) {
      const [low, high] = speedRange(asked.wind.seen, answer.airspeedMps, answer.windMps);
      windBar.say(`${low} m/s`, `${high} m/s`);
      say(windSub, `An arrow is 1 m long for ${windPerMetre(asked.wind.seen)} m/s.`);
    }
    if (answer.probe !== null) tellProbe(answer.probe);
    const [drawn, solved] = answer.wingCheck;
    say(
      check,
      Math.abs(solved) < 1
        ? ""
        : `Check: air density times circulation times the air each vortex meets gives ${Math.round(drawn).toLocaleString("en-US")} N on the wings. The engine has ${Math.round(solved).toLocaleString("en-US")} N there.`,
    );
  }

  const row = (cell: "th" | "td", cells: string[]): HTMLElement => h("tr", {}, ...cells.map((text, i) => h(i === 0 ? "th" : cell, {}, text)));
  function tellProbe(r: ProbeReading): void {
    const all: Vec3 = [0, 1, 2].map((i) => r.wind[i]! + r.wings[i]! + r.propellers[i]!) as Vec3;
    const line = (name: string, v: Vec3): HTMLElement => row("td", [name, signed(v[0], 2), signed(v[1], 2), signed(-v[2], 2)]);
    reading.replaceChildren(
      h("caption", {}, "The air at the probe, m/s"),
      h("thead", {}, row("th", ["", "Down the rail", "Right", "Up"])),
      h("tbody", {}, line("Wind", r.wind), line("Wings", r.wings), line("Propellers", r.propellers), line("Together", all)),
    );
    const height = -r.at[2];
    say(
      probeFacts,
      `${speedText(Math.hypot(...all))} over the ground, ${metres(height)} (${feet(height).toFixed(0)} ft) above the sand. The wings' flow spreads apart here by ${signed(r.spreading, 4)} a second: air keeps its volume, so that should be zero.`,
    );
    drawHistory(r.history);
  }

  /** Two small plots over the last seconds: how fast the air is, and how much of it goes up. */
  function drawHistory(history: Float64Array): void {
    const width = Math.max(220, plots.clientWidth);
    const steps: { t: number; speed: number; up: number }[] = [];
    for (let i = 0; i < history.length; i += 4) {
      steps.push({ t: history[i]!, speed: Math.hypot(history[i + 1]!, history[i + 2]!, history[i + 3]!), up: -history[i + 3]! });
    }
    const [first, end] = [steps[0], steps.at(-1)];
    if (first === undefined || end === undefined || end.t <= first.t) {
      plots.replaceChildren();
      say(plotReadout, "");
      return;
    }
    const [left, right, tall] = [38, 8, 64];
    const xOf = (t: number): number => left + ((t - first.t) / (end.t - first.t)) * (width - left - right);
    const height = 2 * (tall + 24) + 16;
    const svg = s("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "The air at the probe over the last seconds" });
    const plot = (top: number, name: string, of: (p: (typeof steps)[number]) => number): void => {
      const values = steps.map(of);
      let [low, high] = [Math.min(...values), Math.max(...values)];
      const pad = Math.max(0.25, 0.1 * (high - low));
      [low, high] = [low - pad, high + pad];
      const yOf = (v: number): number => top + tall - ((v - low) / (high - low)) * tall;
      svg.append(s("text", { x: left, y: top - 6, fill: "#f4eee1", "font-size": 11 }, name));
      for (const v of ticks(low, high, 3)) {
        svg.append(s("line", { x1: left, x2: width - right, y1: yOf(v), y2: yOf(v), stroke: GRID }));
        svg.append(s("text", { x: left - 5, y: yOf(v) + 4, fill: TEXT, "font-size": 10, "text-anchor": "end" }, signed(Number(v.toFixed(3)), v % 1 === 0 ? 0 : 1)));
      }
      const d = steps.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.t).toFixed(1)} ${yOf(of(p)).toFixed(1)}`).join("");
      svg.append(s("path", { d, fill: "none", stroke: "#338ced", "stroke-width": 2, "stroke-linejoin": "round" }));
    };
    plot(16, "Speed over the ground, m/s", (p) => p.speed);
    plot(16 + tall + 24, "Upward, m/s", (p) => p.up);
    for (const t of ticks(first.t, end.t, 4)) {
      svg.append(s("text", { x: xOf(t), y: height - 2, fill: TEXT, "font-size": 10, "text-anchor": "middle" }, `${Number(t.toFixed(2))} s`));
    }
    const hair = s("line", { y1: 16, y2: height - 14, stroke: "#f4eee1", visibility: "hidden" });
    svg.append(hair);
    const point = (x: number): void => {
      const p = steps.reduce((best, one) => (Math.abs(xOf(one.t) - x) < Math.abs(xOf(best.t) - x) ? one : best));
      hair.setAttribute("x1", String(xOf(p.t)));
      hair.setAttribute("x2", String(xOf(p.t)));
      hair.setAttribute("visibility", "visible");
      say(plotReadout, `${p.t.toFixed(1)} s: ${p.speed.toFixed(1)} m/s, ${signed(p.up, 2)} m/s of it upward.`);
    };
    svg.addEventListener("pointermove", (e) => {
      hoverX = (e as PointerEvent).clientX - svg.getBoundingClientRect().left;
      point(hoverX);
    });
    svg.addEventListener("pointerleave", () => {
      hoverX = null;
      hair.setAttribute("visibility", "hidden");
      say(plotReadout, "");
    });
    // The plot is drawn anew several times a second; the pointer still rests on it.
    if (hoverX !== null) point(hoverX);
    plots.replaceChildren(svg);
    const every = Math.max(1, Math.round(0.5 / ((end.t - first.t) / (steps.length - 1))));
    historyTable.replaceChildren(
      h("thead", {}, row("th", ["Time", "Speed, m/s", "Upward, m/s"])),
      h("tbody", {}, ...steps.filter((_, i) => i % every === 0).map((p) => row("td", [`${p.t.toFixed(1)} s`, p.speed.toFixed(1), signed(p.up, 2)]))),
    );
  }
  let hoverX: number | null = null;

  // ---- the probe under the pointer ----
  let dragging: number | null = null;
  /** The click that ends a drag belongs to the probe, not to the pilot's seat, which would take the pointer. */
  let dragged = false;
  const near = (e: PointerEvent): boolean => {
    if (!on.probe) return false;
    const at = scene.probeOnScreen();
    return at !== null && Math.hypot(e.clientX - at.x, e.clientY - at.y) < (e.pointerType === "mouse" ? GRAB_PX.mouse : GRAB_PX.touch);
  };
  host.addEventListener("pointerdown", (e) => {
    dragged = false;
    if (e.button !== 0 || !near(e)) return;
    dragging = e.pointerId;
    dragged = true;
    host.setPointerCapture(e.pointerId);
    e.preventDefault();
  }, true);
  host.addEventListener("pointermove", (e) => {
    if (dragging !== e.pointerId) {
      const cursor = near(e) ? "grab" : "";
      if (stage !== null && stage.canvas.style.cursor !== cursor) stage.canvas.style.cursor = cursor;
      return;
    }
    const at = scene.probeUnder(e.clientX, e.clientY, probe.rides);
    if (at !== null) {
      probe = { ...probe, at };
      sayProbe();
      change();
      toLog = false;
    }
  }, true);
  for (const name of ["pointerup", "pointercancel"] as const) {
    host.addEventListener(name, (e) => {
      if (dragging !== e.pointerId) return;
      dragging = null;
      toLog = true;
    }, true);
  }
  host.addEventListener("click", (e) => {
    if (dragged) e.stopPropagation();
    dragged = false;
  }, true);

  return {
    element,
    attach(next) {
      stage = next;
      if (next === null) scene.detach();
      else scene.attach(next);
      // The next frame's answer draws into it.
      last = null;
      scene.clear();
      change();
    },
    frame(shown) {
      if (shown === null || !anyOn()) {
        scene.clear();
        last = null;
        if (!element.hidden) say(status, shown === null ? NO_FLIGHT : "Choose what to see.");
        return;
      }
      const { flight, index, pose, drawn } = shown;
      if (last !== null && last.moment.air !== flight.air) {
        // The last answer was for another flight.
        last = null;
        scene.clear();
      }
      const { scenario, design } = flight.launch;
      client.ask({ aircraft: { scenario: SCENARIO[scenario], design }, air: flight.air, index, pose }, views);
      if (last !== null) scene.follow(drawn, design, last.views.probe?.rides ?? true);
    },
    opened() {
      if (!everOpened && !anyOn()) turn("streamlines", true);
      everOpened = true;
      toldAt = 0;
    },
    setThrottle(level) {
      client.gapMs = 50 * level;
    },
  };
}
