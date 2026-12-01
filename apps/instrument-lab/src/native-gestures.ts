import { el } from "./util";
import { editNativeGestureTrack, nativeGestureTracks, type NativeGestureEvent, type NativeGestureSchedule, type NativeGestureTrack } from "./native-gesture-records.mjs";

/** Edit native command tracks through the same source callbacks as the textarea. */
export function createNativeGestureControls(readSource: () => string, writeSource: (source: string) => void,
  draftChanged: () => void) {
  const selection = el("select", {"aria-label": "Player gesture track"});
  const context = el("p", {class: "small muted"});
  const initial = el("div", {class: "nw-gas-policy"});
  const events = el("div");
  const add = el("button", {type: "button", class: "btn"}, "Add event");
  const apply = el("button", {type: "button", class: "btn primary"}, "Apply gesture");
  const discard = el("button", {type: "button", class: "btn"}, "Discard gesture changes");
  const status = el("p", {class: "small muted", role: "status", "aria-live": "polite"});
  const fields = el("fieldset", {class: "nw-gas-fields"},
    el("legend", {}, "Player gesture"),
    el("div", {class: "nw-gas-policy"}, el("label", {}, "Track", selection)),
    context, el("h4", {}, "Initial command"), initial, el("h4", {}, "Timed events"), events,
    el("div", {class: "btn-row"}, add, apply, discard));
  const element = el("details", {class: "nw-gas-controls nw-atmosphere", "aria-label": "Edit player gestures"},
    el("summary", {}, "Player gestures"),
    el("p", {class: "small muted"}, "Set the initial command and the time, ramp duration and target of each event. Times are seconds from the start of the performance. A later event can interrupt a ramp. Apply or discard your changes before rendering or editing another part of the source."),
    fields, status);
  type ValueInput = HTMLInputElement | HTMLSelectElement;
  let schedule: NativeGestureSchedule | null = null;
  let selected: NativeGestureTrack | undefined;
  let snapshot = "", dirty = false, locked = false;
  let initialInputs: ValueInput[] = [];
  let rows: {time: HTMLInputElement; transition: HTMLInputElement; values: ValueInput[]; element: HTMLElement}[] = [];
  const controls = (): void => {
    fields.disabled = locked;
    selection.disabled = locked || dirty;
    apply.disabled = discard.disabled = locked || !dirty;
    add.disabled = locked || !selected;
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
    const time = field("Event " + index + " start time in seconds", event?.time ?? "");
    const transition = field("Event " + index + " ramp duration in seconds", event?.transition ?? (selected.stepOnly ? "0" : ""));
    transition.readOnly = selected.stepOnly;
    const remove = el("button", {type: "button", class: "btn"}, "Remove event");
    const rowElement = el("div", {class: "nw-gas-policy"},
      el("label", {}, "Start (s)", time), el("label", {}, "Ramp (s)", transition));
    const values = valueInputs(rowElement, event?.values ?? [], "Event " + index);
    const row = {time, transition, values, element: rowElement};
    rowElement.append(remove);
    remove.addEventListener("click", () => {
      rows = rows.filter(item => item !== row); rowElement.remove();
      // Use the displayed order in accessible names after a deletion.
      rows.forEach((item, i) => item.element.querySelectorAll("[aria-label]").forEach(input => {
        input.setAttribute("aria-label", input.getAttribute("aria-label")!.replace(/^Event \d+/, "Event " + (i + 1)));
      }));
      changed();
    });
    rows.push(row); events.append(rowElement);
  };
  const load = (): void => {
    selected = schedule?.tracks[Number(selection.value)];
    dirty = false; rows = []; initial.replaceChildren(); events.replaceChildren();
    initialInputs = valueInputs(initial, selected?.initial ?? [], "Initial");
    selected?.events.forEach(addRow);
    context.textContent = schedule
      ? "Control clock " + schedule.controlRate.toLocaleString() + " Hz."
        + (schedule.duration !== null ? " This source renders " + schedule.duration.toPrecision(6) + " s." : "")
        + (selected?.stepOnly ? " This discrete command uses zero-duration events." : "")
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
        events: rows.map(row => ({time: row.time.value, transition: row.transition.value, values: row.values.map(input => input.value)}))};
      const next = editNativeGestureTrack(snapshot, selected, values);
      const beyondEnd = schedule?.duration !== null && schedule?.duration !== undefined
        && values.events.some(event => Number(event.time) + Number(event.transition) >= schedule!.duration!);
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
