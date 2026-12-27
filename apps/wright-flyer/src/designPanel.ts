// The aircraft in the Conditions panel: a slider for each value a visitor may change, and what the engine says
// about the pitch of that aircraft before it flies. The numbers are the engine's; nothing is computed here.

import { asBuilt, atPosition, type Design, DESIGN_1903, DESIGN_SLIDERS, designValues, type PitchStability, positionOf, readStability, sameDesign, stabilityText, type Year } from "./design.ts";
import { ESTIMATED_NOTE, h } from "./hud.ts";
import type { DesignAsk, DesignReply } from "./kernel/designWorker.ts";

export interface DesignControls {
  element: HTMLElement;
  /** The aircraft the sliders stand for. */
  design(): Design;
  set(design: Design): void;
  /** The panel came into view: ask the engine about the aircraft as it stands. */
  opened(): void;
  /** Why the engine will not fly this aircraft, or null while it has said nothing against it. */
  refusal(): string | null;
  /** The engine would not build the aircraft: say why. */
  refused(design: Design, reason: string): void;
}

/** The machines to choose from, and what about each is not the brothers' own. */
const MACHINE_NOTES: Readonly<Record<Year, { name: string; note: string }>> = {
  1903: { name: "1903, the first to fly", note: "The weight and how it is spread stay those of 1903." },
  1905: {
    name: "1905, the first to fly for half an hour",
    note:
      "In 1905 the rudder had a handle of its own; here it turns with the warping, as in 1903. " +
      "How high the weight sat and the shape of the propeller blades are not on record: those of 1903 stand in.",
  },
};

export function createDesignControls(): DesignControls {
  const status = h("p", { class: "stability", role: "status" }, "");
  const back = h("button", { type: "button" }, "");
  const note = h("p", { class: "sub" }, "");
  const machine = h(
    "select",
    { "aria-label": "The brothers' machine" },
    ...Object.entries(MACHINE_NOTES).map(([year, { name }]) => h("option", { value: year }, name)),
  );
  const year = (): Year => (machine.value === "1905" ? 1905 : 1903);
  const stabilizer = h("input", { type: "checkbox" });
  const modern = h(
    "div",
    {},
    h("label", { class: "radio" }, stabilizer, " A modern stabilizer"),
    h("p", { class: "why-slider" }, "Not historical: the brothers had nothing like it. Fitting it switches the assist on, which then also holds the wings level, and the hip cradle asks for a bank."),
  );
  const rows = DESIGN_SLIDERS.map((slider) => {
    const input = h("input", {
      type: "range",
      min: String(slider.low),
      max: String(slider.high),
      step: String(slider.step),
      "aria-label": `${slider.label}, ${slider.unit}`,
    });
    const value = h("span", {}, "");
    const say = (): void => {
      value.textContent = slider.say(Number(input.value));
      input.setAttribute("aria-valuetext", value.textContent);
    };
    input.addEventListener("input", () => {
      say();
      changed();
    });
    return { slider, input, say, element: h("div", {}, h("label", {}, `${slider.label}: `, value), input, h("p", { class: "why-slider" }, slider.why)) };
  });
  const element = h(
    "fieldset",
    { class: "fieldset aircraft" },
    h("legend", {}, "Aircraft"),
    machine,
    ...rows.map((row) => row.element),
    modern,
    status,
    note,
    back,
  );

  /** What the engine has said about a design. */
  let known: { design: Design; answer: PitchStability | string } | null = null;
  let of1903: PitchStability | null = null;
  let shown = false;
  let worker: Worker | null = null;
  let waiting: { id: number; design: Design } | null = null;
  let lastId = 0;

  const design = (): Design => {
    const now = { ...asBuilt(year()), stabilizer: stabilizer.checked };
    for (const { slider, input } of rows) now[slider.key] = atPosition(slider, Number(input.value), now.year);
    return now;
  };

  /** What the engine is asked about: a stabilizer changes nothing while nobody and nothing works the controls. */
  const airframe = (): Design => ({ ...design(), stabilizer: false });

  const refusal = (): string | null =>
    known !== null && typeof known.answer === "string" && sameDesign(known.design, airframe()) ? known.answer : null;

  const show = (): void => {
    const now = design();
    back.hidden = sameDesign(now, asBuilt(now.year));
    back.textContent = `Back to the machine of ${now.year}`;
    note.textContent = `${MACHINE_NOTES[now.year].note} ${ESTIMATED_NOTE}`;
    if (known === null || !sameDesign(known.design, airframe())) {
      status.textContent = "Asking the engine how this aircraft holds its nose.";
      return;
    }
    status.textContent =
      typeof known.answer === "string"
        ? `This aircraft will not fly. The engine says: ${known.answer}.`
        : stabilityText(known.answer, sameDesign(airframe(), DESIGN_1903) ? null : of1903);
  };

  /** One question at a time: what the sliders say when it is answered goes into the next one. The machine of 1903 comes first, to compare with. */
  const ask = (): void => {
    if (waiting !== null || !shown) return;
    const next = of1903 === null ? DESIGN_1903 : airframe();
    if (known !== null && sameDesign(known.design, next)) return;
    waiting = { id: (lastId += 1), design: next };
    start().postMessage({ id: waiting.id, design: designValues(next) } satisfies DesignAsk);
  };

  const fault = (message: string): void => {
    waiting = null;
    status.textContent = `The engine could not say how this aircraft holds its nose: ${message}.`;
  };

  const start = (): Worker => {
    if (worker !== null) return worker;
    const made = new Worker(new URL("./kernel/designWorker.ts", import.meta.url), { type: "module" });
    made.onmessage = ({ data }: MessageEvent<DesignReply>) => {
      if (waiting === null || data.id !== waiting.id) return;
      if ("fault" in data) {
        fault(data.fault);
        return;
      }
      const asked = waiting.design;
      waiting = null;
      known = { design: asked, answer: "refused" in data ? data.refused : readStability(data.stability) };
      if (of1903 === null) {
        if (typeof known.answer === "string") {
          fault(known.answer);
          return;
        }
        of1903 = known.answer;
      }
      show();
      ask();
    };
    made.onerror = (event) => {
      made.terminate();
      worker = null;
      fault(event.message || "its worker stopped");
    };
    worker = made;
    return made;
  };

  const changed = (): void => {
    show();
    ask();
  };

  const set = (next: Design): void => {
    machine.value = String(next.year);
    stabilizer.checked = next.stabilizer;
    for (const { slider, input, say } of rows) {
      input.value = String(positionOf(slider, next[slider.key], next.year));
      say();
    }
    changed();
  };
  // The other machine comes as the brothers built it.
  machine.addEventListener("change", () => set(asBuilt(year())));
  back.addEventListener("click", () => set(asBuilt(year())));
  stabilizer.addEventListener("change", () => changed());
  set(DESIGN_1903);

  return {
    element,
    design,
    set,
    opened() {
      shown = true;
      changed();
    },
    refusal,
    refused(asked, reason) {
      known = { design: { ...asked, stabilizer: false }, answer: reason };
      show();
    },
  };
}
