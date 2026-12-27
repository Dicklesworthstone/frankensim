// What a pilot opens after a flight: the bar that plays it back, and the plot of why it porpoised.
// Both draw a finished `FlightRecord`; neither computes a flight.

import { atPosition, BALANCE, positionOf, type Year } from "./design.ts";
import type { FlightRecord, FlightReplay } from "./flightRecord.ts";
import { degrees, ESTIMATED_NOTE, h, PITCH_LABEL, toolButton, WHY_LABEL } from "./hud.ts";
import { porpoised, type PorpoisePoint, type PorpoiseReport, porpoiseSentence, readPorpoise } from "./porpoise.ts";

const SVG = "http://www.w3.org/2000/svg";

export function s(tag: string, attrs: Record<string, string | number>, text?: string): SVGElement {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, String(value));
  if (text !== undefined) el.textContent = text;
  return el;
}

// ---- the replay bar ----

export interface ReplayBar {
  open(replay: FlightReplay): void;
  close(): void;
  /** Show the replay's clock as it stands. */
  sync(): void;
}

const RATES: [number, string][] = [
  [1, "1×"],
  [0.5, "½×"],
  [0.25, "¼×"],
];

export function createReplayBar(root: HTMLElement, onClose: () => void): ReplayBar {
  let replay: FlightReplay | null = null;
  const play = toolButton("pause", "Pause", { class: "replay-play" });
  const at = h("input", { type: "range", min: "0", step: "any", "aria-label": "Moment of the flight" });
  const clock = h("output", { class: "replay-clock" }, "");
  const rates = h("div", { class: "seg", role: "group", "aria-label": "Replay speed" });
  const rateButtons = RATES.map(([rate, label]) => {
    const button = h("button", { type: "button" }, label);
    button.addEventListener("click", () => {
      if (replay !== null) replay.rate = rate;
      sync();
    });
    rates.append(button);
    return button;
  });
  const done = h("button", { type: "button" }, "Back to the result");
  const bar = h("div", { class: "replay chip", hidden: true, role: "group", "aria-label": "Replay" }, play, at, clock, rates, done);
  root.append(bar);

  play.addEventListener("click", () => {
    replay?.toggle();
    sync();
  });
  at.addEventListener("input", () => {
    replay?.seek(Number(at.value));
    sync();
  });
  done.addEventListener("click", onClose);
  window.addEventListener("keydown", (e) => {
    if (replay === null || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === "KeyP") play.click();
    else if (e.code === "Escape") onClose();
  });
  let shownPlaying: boolean | null = null;

  function sync(): void {
    if (replay === null) return;
    at.value = String(replay.timeS);
    const text = `${replay.timeS.toFixed(1)} of ${replay.endS.toFixed(1)} s`;
    if (clock.textContent !== text) {
      clock.textContent = text;
      at.setAttribute("aria-valuetext", text);
    }
    if (replay.playing !== shownPlaying) {
      shownPlaying = replay.playing;
      const [name, label] = shownPlaying ? (["pause", "Pause"] as const) : (["play", "Play"] as const);
      play.replaceChildren(...toolButton(name, label).childNodes);
      play.setAttribute("aria-label", label);
    }
    rateButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(RATES[i]![0] === replay!.rate)));
  }

  return {
    open(next) {
      replay = next;
      shownPlaying = null;
      at.min = String(next.startS);
      at.max = String(next.endS);
      bar.hidden = false;
      sync();
      play.focus({ preventScroll: true });
    },
    close() {
      replay = null;
      bar.hidden = true;
    },
    sync,
  };
}

// ---- why it porpoised ----

/** The plot's colours, checked against the panel's surface for colour-blind readers. */
const INK = { pitch: "#3987e5", asked: "#d95926", actual: "#199e70" } as const;
export const GRID = "rgb(244 238 225 / 0.14)";
export const TEXT = "#c0b49d";
const LEFT = 40;
const RIGHT = 12;

/** Round tick marks over a range, about `count` of them. */
export function ticks(low: number, high: number, count: number): number[] {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((x) => x >= rough)!;
  const out: number[] = [];
  for (let k = Math.ceil(low / step); k * step <= high + 1e-9; k += 1) out.push(k * step);
  return out;
}

interface Line {
  color: string;
  of: (p: PorpoisePoint) => number;
}

/** The two plots over one time axis: the nose above, the elevator below, the moments the elevator fed the swing shaded. */
function drawPlots(report: PorpoiseReport, stopDeg: number, width: number): { svg: SVGElement; xOf: (timeS: number) => number } {
  const { points } = report;
  const from = points[0]!.timeS;
  const to = points.at(-1)!.timeS;
  const xOf = (timeS: number): number => LEFT + ((timeS - from) / (to - from)) * (width - LEFT - RIGHT);
  const height = 330;
  const svg = s("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": porpoiseSentence(report) });

  const plot = (top: number, tall: number, name: string, lines: Line[], limitDeg: number | null): void => {
    const values = points.flatMap((p) => lines.map((line) => degrees(line.of(p))));
    let low = Math.min(...values);
    let high = Math.max(...values);
    // The stop is drawn only where the elevator came near it; otherwise it would flatten the line.
    const stops = limitDeg === null ? [] : [-limitDeg, limitDeg].filter((d) => d >= low - 3 && d <= high + 3);
    low = Math.min(low, ...stops);
    high = Math.max(high, ...stops);
    const pad = Math.max(0.5, 0.08 * (high - low));
    [low, high] = [low - pad, high + pad];
    const yOf = (deg: number): number => top + tall - ((deg - low) / (high - low)) * tall;
    svg.append(s("text", { x: LEFT, y: top - 8, fill: "#f4eee1", "font-size": 12 }, name));
    // Shaded first, so the lines lie over it.
    for (let i = 0; i < points.length; ) {
      let end = i;
      while (end < points.length && points[end]!.feeding === points[i]!.feeding) end += 1;
      if (points[i]!.feeding) {
        const x = xOf(points[i]!.timeS);
        svg.append(s("rect", { x, y: top, width: xOf(points[Math.min(end, points.length - 1)]!.timeS) - x, height: tall, fill: "rgb(244 238 225 / 0.1)" }));
      }
      i = end;
    }
    for (const deg of ticks(low, high, 4)) {
      svg.append(s("line", { x1: LEFT, x2: width - RIGHT, y1: yOf(deg), y2: yOf(deg), stroke: GRID }));
      svg.append(s("text", { x: LEFT - 6, y: yOf(deg) + 4, fill: TEXT, "font-size": 11, "text-anchor": "end" }, `${Number(deg.toFixed(2))}°`));
    }
    for (const deg of stops) {
      svg.append(s("line", { x1: LEFT, x2: width - RIGHT, y1: yOf(deg), y2: yOf(deg), stroke: TEXT, "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
      svg.append(s("text", { x: width - RIGHT, y: yOf(deg) + (deg > 0 ? 13 : -5), fill: TEXT, "font-size": 11, "text-anchor": "end" }, `elevator's stop, ${deg.toFixed(0)}°`));
    }
    for (const line of lines) {
      const d = points.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.timeS).toFixed(1)} ${yOf(degrees(line.of(p))).toFixed(1)}`).join("");
      svg.append(s("path", { d, fill: "none", stroke: line.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    }
  };
  plot(22, 110, "Nose, degrees above level", [{ color: INK.pitch, of: (p) => p.pitchRad }], null);
  plot(
    172,
    110,
    "Elevator, degrees nose-up",
    [
      // Without the assist the two are one line.
      ...(report.assistShare > 0 ? [{ color: INK.asked, of: (p: PorpoisePoint) => p.askedRad }] : []),
      { color: INK.actual, of: (p) => p.actualRad },
    ],
    stopDeg,
  );
  // The moments at a limit, under the elevator: a mark's place says when, its row what.
  for (const [row, limit] of [[290, "elevator"], [297, "lever"]] as const) {
    for (let i = 0; i < points.length; ) {
      let end = i;
      while (end < points.length && points[end]!.limit === points[i]!.limit) end += 1;
      if (points[i]!.limit === limit) {
        const x = xOf(points[i]!.timeS);
        svg.append(s("rect", { x, y: row, width: Math.max(3, xOf(points[Math.min(end, points.length - 1)]!.timeS) - x), height: 4, rx: 2, fill: limit === "elevator" ? "#f4eee1" : TEXT }));
      }
      i = end;
    }
  }
  for (const t of ticks(from, to, Math.max(3, Math.floor(width / 90)))) {
    svg.append(s("text", { x: xOf(t), y: 318, fill: TEXT, "font-size": 11, "text-anchor": "middle" }, `${Number(t.toFixed(2))} s`));
  }
  return { svg, xOf };
}

const signed = (rad: number): string => `${degrees(rad).toFixed(1)}°`;

export interface WhyPanel {
  element: HTMLElement;
  /** Fill the panel from a flight. */
  show(record: FlightRecord): void;
}

/** The panel's own actions. `onFly` launches again with the centre of gravity that far forward, in the same wind. */
export interface WhyHandlers {
  onFly(cgForwardM: number): void;
  onSeek(timeS: number): void;
}

export function createWhyPanel(handlers: WhyHandlers): WhyPanel {
  const title = h("h3", {}, WHY_LABEL);
  const sentence = h("p", { class: "lead" }, "");
  const facts = h("dl", { class: "stats" });
  const key = (color: string, label: string): HTMLElement => h("span", { class: "key" }, h("i", { style: `background:${color}` }), label);
  const askedKey = key(INK.asked, "elevator you asked for");
  const actualKey = key(INK.actual, "elevator it flew with");
  const fedKey = key("rgb(244 238 225 / 0.22)", "pushed the way the nose was turning");
  const legend = h("p", { class: "legend" }, askedKey, actualKey, fedKey);
  const chart = h("div", { class: "why-chart" });
  const POINT = "Point at the plot to read a moment. Click it to watch the flight from there.";
  const readout = h("p", { class: "why-readout", role: "status" }, "");
  const limits = h("p", {}, "");
  const table = h("table", {});
  const cg = h("input", {
    type: "range",
    min: String(BALANCE.low),
    max: String(BALANCE.high),
    step: String(BALANCE.step),
    "aria-label": `${BALANCE.label}, ${BALANCE.unit}`,
  });
  const cgText = h("span", {}, "");
  const sayCg = (): void => {
    cgText.textContent = BALANCE.say(Number(cg.value));
  };
  cg.addEventListener("input", sayCg);
  /** The machine of the flight on show. */
  let year: Year = 1903;
  const fly = h("button", { type: "button", class: "primary" }, "Fly again in the same wind");
  fly.addEventListener("click", () => handlers.onFly(atPosition(BALANCE, Number(cg.value), year)));
  const element = h(
    "aside",
    { class: "panel why", hidden: true, "aria-label": WHY_LABEL },
    title,
    sentence,
    facts,
    legend,
    chart,
    readout,
    limits,
    h("details", {}, h("summary", {}, "The numbers as a table"), table),
    h("p", { class: "sub" }, ESTIMATED_NOTE),
    h("label", {}, "Centre of gravity: ", cgText),
    cg,
    h("p", {}, "Try it farther forward or back. The elevator and the engine are trimmed again for the new balance; the weight stays the same."),
    fly,
  );

  let report: PorpoiseReport | null = null;
  let stopDeg = 0;
  const draw = (): void => {
    chart.replaceChildren();
    if (report === null) return;
    const width = Math.max(260, Math.floor(chart.clientWidth));
    const { points } = report;
    const { svg, xOf } = drawPlots(report, stopDeg, width);
    const hair = s("line", { y1: 22, y2: 300, stroke: "#f4eee1", "stroke-width": 1, visibility: "hidden" });
    svg.append(hair);
    const nearest = (e: PointerEvent): PorpoisePoint => {
      const x = e.clientX - svg.getBoundingClientRect().left;
      return points.reduce((best, p) => (Math.abs(xOf(p.timeS) - x) < Math.abs(xOf(best.timeS) - x) ? p : best));
    };
    svg.addEventListener("pointermove", (e) => {
      const p = nearest(e as PointerEvent);
      hair.setAttribute("x1", String(xOf(p.timeS)));
      hair.setAttribute("x2", String(xOf(p.timeS)));
      hair.setAttribute("visibility", "visible");
      readout.textContent = `${p.timeS.toFixed(1)} s: nose ${signed(p.pitchRad)}, elevator asked ${signed(p.askedRad)}, flew ${signed(p.actualRad)}${p.limit === null ? "" : p.limit === "elevator" ? ", at its stop" : ", lever at the end of its travel"}. Click to watch from here.`;
    });
    svg.addEventListener("pointerleave", () => {
      hair.setAttribute("visibility", "hidden");
      readout.textContent = POINT;
    });
    svg.addEventListener("click", (e) => handlers.onSeek(nearest(e as PointerEvent).timeS));
    chart.append(svg);
  };
  if (typeof ResizeObserver !== "undefined") {
    let drawn = 0;
    new ResizeObserver(() => {
      if (chart.clientWidth !== drawn && !element.hidden) {
        drawn = chart.clientWidth;
        draw();
      }
    }).observe(element);
  }

  return {
    element,
    show(record) {
      report = readPorpoise(record);
      stopDeg = degrees(record.card.canardStopRad);
      const { design } = record.launch;
      year = design.year;
      cg.value = String(positionOf(BALANCE, design.cgForwardM, year));
      sayCg();
      readout.textContent = report === null ? "" : POINT;
      title.textContent = porpoised(report) ? WHY_LABEL : PITCH_LABEL;
      element.setAttribute("aria-label", title.textContent);
      askedKey.hidden = !(report !== null && report.assistShare > 0);
      actualKey.hidden = askedKey.hidden;
      fedKey.hidden = !(report !== null && report.feedingShare > 0);
      legend.hidden = askedKey.hidden && fedKey.hidden;
      table.replaceChildren();
      if (report === null) {
        sentence.textContent = "This flight was in the air for less than a second: too short to show a swing.";
        facts.replaceChildren();
        limits.textContent = "";
        draw();
        return;
      }
      const r = report;
      sentence.textContent = porpoiseSentence(r);
      const doubling = r.doublingS;
      const shown: [string, string][] = [
        ["Delay", r.delayS === null ? "none to measure" : `${r.delayS.toFixed(2)} s`],
        [doubling !== null && doubling < 0 ? "Swings halve in" : "Swings double in", doubling === null ? "too few swings" : `${Math.abs(doubling).toFixed(1)} s`],
        ["Elevator moved by the assist", `${Math.round(100 * r.assistShare)}%`],
      ];
      facts.replaceChildren(...shown.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))));
      const stepS = record.stepS;
      const time = (limit: PorpoisePoint["limit"]): number => r.points.filter((p) => p.limit === limit).length * stepS;
      const atStop = time("elevator");
      const atLever = time("lever");
      limits.textContent =
        atStop + atLever === 0
          ? "Neither the elevator nor your lever reached the end of its travel."
          : `The marks under the elevator show when it could do no more: ${atStop.toFixed(1)} s at its stop, ${atLever.toFixed(1)} s with your lever at the end of its travel.`;
      const row = (cell: "th" | "td", cells: string[]): HTMLElement => h("tr", {}, ...cells.map((text) => h(cell, {}, text)));
      const every = Math.max(1, Math.round(0.2 / stepS));
      table.append(
        h("thead", {}, row("th", ["Time", "Nose", "Asked", "Flew", "Fed the swing"])),
        h(
          "tbody",
          {},
          ...r.points
            .filter((_, i) => i % every === 0)
            .map((p) => row("td", [`${p.timeS.toFixed(1)} s`, signed(p.pitchRad), signed(p.askedRad), signed(p.actualRad), p.feeding ? "yes" : "no"])),
        ),
      );
      draw();
    },
  };
}
