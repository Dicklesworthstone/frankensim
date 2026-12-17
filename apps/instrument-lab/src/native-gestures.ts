import { el } from "./util";
import { editNativeGestureTrack, nativeGestureTracks, type NativeGestureEvent, type NativeGestureSchedule, type NativeGestureTrack } from "./native-gesture-records.mjs";

/** Edit native command tracks through the same source callbacks as the textarea. */
export function createNativeGestureControls(readSource: () => string, writeSource: (source: string) => void,
  draftChanged: () => void) {
  const selection = el("select", {"aria-label": "Player gesture track"});
  const context = el("p", {class: "small muted"});
  const initial = el("div", {class: "nw-gas-policy"});
  const initialCommand = el("div", {}, el("h4", {}, "Initial command"), initial);
  const instructions = el("p", {class: "small muted"});
  const heading = el("h4");
  const events = el("div");
  const add = el("button", {type: "button", class: "btn"}, "Add event");
  const apply = el("button", {type: "button", class: "btn primary"}, "Apply gesture");
  const discard = el("button", {type: "button", class: "btn"}, "Discard gesture changes");
  const status = el("p", {class: "small muted", role: "status", "aria-live": "polite"});
  const fields = el("fieldset", {class: "nw-gas-fields"},
    el("legend", {}, "Player gesture"),
    el("div", {class: "nw-gas-policy"}, el("label", {}, "Track", selection)),
    context, initialCommand, heading, events,
    el("div", {class: "btn-row"}, add, apply, discard));
  const element = el("details", {class: "nw-gas-controls nw-atmosphere", "aria-label": "Edit player gestures"},
    el("summary", {}, "Player gestures"),
    instructions,
    fields, status);
  type ValueInput = HTMLInputElement | HTMLSelectElement;
  let schedule: NativeGestureSchedule | null = null;
  let selected: NativeGestureTrack | undefined;
  let snapshot = "", dirty = false, locked = false;
  let initialInputs: ValueInput[] = [];
  let rows: {time: HTMLInputElement; transition?: HTMLInputElement; values: ValueInput[]; element: HTMLElement}[] = [];
  const controls = (): void => {
    fields.disabled = locked;
    selection.disabled = locked || dirty;
    apply.disabled = discard.disabled = locked || !dirty;
    add.disabled = locked || !selected || (!!selected.voice && rows.length >= 4096);
  };
  const changed = (): void => {
    dirty = true;
    status.textContent = "Gesture changes are pending. Apply them to the performance or discard them.";
    controls(); draftChanged();
  };
  const field = (label: string, value: string): HTMLInputElement => {
    const input = el("input", {type: "text", inputmode: "decimal", spellcheck: "false", "aria-label": label});
    input.value = value;
    input.addEventListener("input", changed);
    return input;
  };
  const valueInputs = (container: HTMLElement, values: string[], prefix: string): ValueInput[] =>
    (selected?.fields ?? []).map((spec, i) => {
      const label = prefix + " " + spec.label;
      let input: ValueInput;
      if (spec.choices) {
        input = el("select", {"aria-label": label}, ...spec.choices.map(value =>
          el("option", {value}, value === "1" ? "Engaged" : "Released")));
        input.addEventListener("change", changed);
      } else {
        input = field(label, values[i] ?? "");
        if (spec.text) input.removeAttribute("inputmode");
      }
      input.value = values[i] ?? "";
      container.append(el("label", {}, spec.label, input));
      return input;
    });
  const addRow = (event?: NativeGestureEvent): void => {
    if (!selected) return;
    const index = rows.length + 1;
    const move = selected.voice?.moves ? selected.voice.points[index - 1] : undefined;
    const point = selected.voice && !move;
    const prefix = (move ? "Move " : point ? "Point " : "Event ") + index;
    const time = field(prefix + (point ? " time in seconds" : " start time in seconds"), event?.time ?? "");
    const remove = el("button", {type: "button", class: "btn"}, selected.voice ? "Remove point" : "Remove event");
    const rowElement = el("div", {class: "nw-gas-policy"},
      el("label", {}, point ? "Time (s)" : "Start (s)", time));
    let transition: HTMLInputElement | undefined;
    if (!selected.voice) {
      transition = field(prefix + " ramp duration in seconds", event?.transition ?? (selected.stepOnly ? "0" : ""));
      transition.readOnly = selected.stepOnly;
      rowElement.append(el("label", {}, "Ramp (s)", transition));
    }
    const values = valueInputs(rowElement, event?.values ?? [], prefix);
    const row = {time, transition, values, element: rowElement};
    if (move) rowElement.append(el("span", {}, "To " + move.words[3] + " · " + move.words[4] + " shapes"));
    else rowElement.append(remove);
    remove.addEventListener("click", () => {
      rows = rows.filter(item => item !== row); rowElement.remove();
      // Use the displayed order in accessible names after a deletion.
      rows.forEach((item, i) => item.element.querySelectorAll("[aria-label]").forEach(input => {
        input.setAttribute("aria-label", input.getAttribute("aria-label")!.replace(/^(Event|Point) \d+/, (_, name) => name + " " + (i + 1)));
      }));
      changed();
    });
    rows.push(row); events.append(rowElement);
  };
  const load = (): void => {
    selected = schedule?.tracks[Number(selection.value)];
    dirty = false; rows = []; initial.replaceChildren(); events.replaceChildren();
    const voice = selected?.voice;
    instructions.textContent = (voice?.moves
      ? "Set each movement’s start and end in seconds. The tract holds its last shape between moves. The destination called card returns to the original shape. Breath and fold timing stay fixed."
      : voice
      ? "Enter times in increasing order from the start of the performance. Values change linearly between points and hold at the first and last values outside them."
      : "Set the initial command and the time, ramp duration and target of each event. Times are seconds from the start of the performance. A later event can interrupt a ramp.")
      + " Apply or discard your changes before rendering or editing another part of the source.";
    heading.textContent = voice?.moves ? "Tract movements" : voice ? "Time points" : "Timed events";
    add.hidden = !!voice?.moves;
    add.textContent = voice ? "Add point" : "Add event";
    initialCommand.hidden = !!voice;
    initialInputs = voice ? [] : valueInputs(initial, selected?.initial ?? [], "Initial");
    selected?.events.forEach(addRow);
    context.textContent = schedule
      ? (voice ? "Sampled at " + voice.sampleRate.toLocaleString() : "Control clock " + schedule.controlRate.toLocaleString()) + " Hz."
        + (schedule.duration !== null ? " This source renders " + schedule.duration.toPrecision(6) + " s." : "")
        + (selected?.stepOnly ? " This discrete command uses zero-duration events." : "")
        + (voice && !voice.moves && selected?.id !== "subglottal" ? " Remove all points to use the fold’s original settings." : "")
      : "";
    controls();
  };
  const refresh = (source: string): void => {
    if (source === snapshot) return;
    const id = selected?.id;
    snapshot = source;
    try {
      schedule = nativeGestureTracks(source);
      selection.replaceChildren(...(schedule?.tracks ?? []).map((track, index) =>
        el("option", {value: String(index)}, track.id + " · " + track.target.replaceAll("\t", " "))));
      selection.value = String(Math.max(0, schedule?.tracks.findIndex(track => track.id === id) ?? 0));
      fields.hidden = !schedule?.tracks.length;
      element.hidden = !schedule;
      status.textContent = "";
      load();
    } catch (error) {
      schedule = null; selected = undefined; dirty = false;
      fields.hidden = true; element.hidden = false;
      status.textContent = error instanceof Error ? error.message : String(error);
      controls();
    }
  };
  selection.addEventListener("change", () => { load(); status.textContent = ""; });
  add.addEventListener("click", () => { addRow(); changed(); });
  discard.addEventListener("click", () => { load(); status.textContent = ""; draftChanged(); });
  apply.addEventListener("click", () => {
    if (!selected || locked) return;
    try {
      if (readSource() !== snapshot) throw new Error("The source changed. Discard these edits and select the track again.");
      const values = {initial: initialInputs.map(input => input.value),
        events: rows.map(row => ({time: row.time.value, transition: row.transition?.value ?? "0", values: row.values.map(input => input.value)}))};
      const next = editNativeGestureTrack(snapshot, selected, values);
      const duration = schedule?.duration;
      const beyondEnd = duration != null && values.events.some(event => selected?.voice
        ? Number(event.time) > duration : Number(event.time) + Number(event.transition) >= duration);
      dirty = false;
      writeSource(next);
      load();
      status.textContent = beyondEnd
        ? "Gesture applied. Some events reach beyond this source’s render duration. Extend the audio sample count in the source to hear the complete gesture."
        : "Gesture applied. Render the performance to hear it.";
      draftChanged();
    } catch (error) { status.textContent = error instanceof Error ? error.message : String(error); }
  });
  return {element, refresh, hasDraft: () => dirty, setDisabled(disabled: boolean) { locked = disabled; controls(); }};
}
