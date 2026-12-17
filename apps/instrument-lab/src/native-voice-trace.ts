import {LineChart} from "./chart";
import {nativeGestureTracks} from "./native-gesture-records.mjs";
import {el, fmt} from "./util";
import {TRACE_HEADER_LIMIT, TRACE_LIMIT, readVoiceTrace, voiceTraceWindow, type VoiceTrace} from "./native-voice-trace.mjs";

/** One view for the current native result or an explicitly imported CLI pair. */
export function createVoiceTracePanel() {
  const record = el("input", {type:"checkbox"});
  const files = el("input", {type:"file", multiple:"", accept:".f32,.json", "aria-label":"Open fold trace files"});
  files.hidden = true;
  const open = el("button", {type:"button", class:"btn"}, "Open saved fold trace");
  const error = el("p", {role:"status", class:"small nw-refused"});
  const controls = el("div", {class:"nw-gas-controls"},
    el("div", {class:"btn-row"}, el("label", {}, record, " Record fold trace on render"), open, files),
    el("p", {class:"small muted"}, "To inspect a saved trace, select the .f32 and .json files with the same base name from music_render voice --glottal-trace. The browser reads them locally. The trace limit is 16 MiB."), error);
  const title = el("h4"), identity = el("p", {class:"small muted"});
  const start = el("input", {type:"text", inputmode:"decimal"});
  const end = el("input", {type:"text", inputmode:"decimal"});
  const full = el("button", {type:"button", class:"btn"}, "Full trace");
  const movements = el("div", {class:"btn-row", role:"group", "aria-label":"Rendered tract intervals"});
  const metrics = el("p", {class:"small", role:"status"});
  const canvas = el("canvas", {"aria-label":"Glottal gap in millimetres and volume flow in millilitres per second"});
  const legend = el("div", {class:"legend"});
  const plot = el("div", {}, el("div", {class:"chart"}, canvas), legend);
  const chart = new LineChart(canvas, {xLabel:"time [s]", yLabel:"gap [mm]", y2Label:"flow [mL/s]",
    aspect:0.33, zeroLine:true, xFormat:t => fmt(t, 6)}, legend);
  const data = el("a", {class:"btn"}, "Download .f32");
  const header = el("a", {class:"btn"}, "Download trace JSON");
  const view = el("div", {class:"nw-gas-controls nw-atmosphere", role:"region", "aria-label":"Fold trace"},
    title, identity,
    el("div", {class:"nw-gas-policy"}, el("label", {}, "Trace start (s)", start), el("label", {}, "Trace end (s)", end), full),
    movements, metrics, plot,
    el("p", {class:"small muted"}, "Each crossing marks a positive gap reaching zero or below. The cycle rate uses the median interval between crossings. This alone cannot establish voicing. Measurements include every step ending after the start and up to the end. The plot retains local peaks and troughs."),
    el("div", {class:"btn-row"}, data, header));
  view.hidden = true;
  let trace: VoiceTrace | undefined, generation = 0;
  function draw() {
    if (!trace) return;
    try {
      const result = voiceTraceWindow(trace, start.value.trim() ? Number(start.value) : NaN, Number(end.value));
      const {seconds, gapMm, flowMlS, crossings, cycleHz, longestSeconds, firstSeconds, lastSeconds} = result;
      plot.hidden = false;
      chart.set([{label:"Gap (mm)", x:seconds, y:gapMm, color:"#e7b361"},
        {label:"Flow (mL/s)", x:seconds, y:flowMlS, color:"#7cd8d9", axis:"right"}]);
      metrics.textContent = result.count.toLocaleString() + " steps · " + crossings + (crossings === 1 ? " crossing" : " crossings")
        + (firstSeconds !== null && lastSeconds !== null ? " · first " + fmt(firstSeconds, 6) + " s · last " + fmt(lastSeconds, 6) + " s" : "")
        + (cycleHz !== null && longestSeconds !== null
          ? " · " + fmt(cycleHz, 6) + " Hz cycle rate · longest complete interval " + fmt(1000 * longestSeconds, 5) + " ms"
          : " · too few crossings for a cycle rate")
        + " · flow RMS " + fmt(result.flowRms * 1e6, 6) + " mL/s";
    } catch (cause) {
      plot.hidden = true;
      metrics.textContent = cause instanceof Error ? cause.message : String(cause);
    }
  }
  function resetWindow() {
    if (!trace) return;
    start.value = "0";
    end.value = String(trace.header.rows / trace.header.rate_hz);
    draw();
  }
  function clear() {
    generation++;
    trace = undefined;
    view.hidden = true;
    error.textContent = "";
    for (const link of [data, header]) {
      if (link.hasAttribute("href")) URL.revokeObjectURL(link.href);
      link.removeAttribute("href");
    }
  }
  function show(next: VoiceTrace, name: string, submitted?: string) {
    clear();
    trace = next;
    const imported = submitted === undefined;
    // Never derive observation windows from a later edit or an unrelated import.
    movements.replaceChildren();
    const interval = (label:string, from:string, to:string) => {
      const button = el("button", {type:"button", class:"btn"}, label + " · " + from + "–" + to + " s");
      button.addEventListener("click", () => { start.value = from; end.value = to; draw(); });
      movements.append(button);
    };
    const moves = submitted ? nativeGestureTracks(submitted)?.tracks.find(track => track.voice?.moves) : undefined;
    if (moves?.voice) {
      let previous = "0", held = "card";
      for (const {words} of moves.voice.points) {
        const [, from, to, target] = words;
        if (Number(from) > Number(previous)) interval("Hold " + held, previous, from!);
        interval("Move to " + target, from!, to!);
        previous = to!;
        held = target!;
      }
      const duration = next.header.rows / next.header.rate_hz;
      if (Number(previous) < duration) interval("Hold " + held, previous, String(duration));
    }
    movements.hidden = !movements.childElementCount;
    const h = trace.header;
    title.textContent = (imported ? "Imported fold trace · " : "Fold trace from the last render · ") + name;
    identity.textContent = h.rate_hz.toLocaleString() + " Hz · " + h.rows.toLocaleString() + " steps · " +
      fmt(h.fold_length_m * 1000, 5) + " mm fold · input " + h.input_blake3.slice(0, 12) + " · WAV " + h.wav_blake3.slice(0, 12)
      + (imported ? " · file pair only, independent of the editor and playback" : "");
    data.href = URL.createObjectURL(new Blob([new Uint8Array(trace.bytes)], {type:"application/octet-stream"}));
    header.href = URL.createObjectURL(new Blob([new Uint8Array(trace.headerBytes)], {type:"application/json"}));
    data.download = name + ".f32";
    header.download = name + ".json";
    view.hidden = false;
    resetWindow();
  }
  for (const field of [start, end]) {
    field.addEventListener("change", draw);
    field.addEventListener("keydown", event => { if (event.key === "Enter") field.blur(); });
  }
  full.addEventListener("click", resetWindow);
  open.addEventListener("click", () => files.click());
  files.addEventListener("change", async () => {
    const selected = Array.from(files.files ?? []);
    files.value = "";
    const token = ++generation;
    try {
      const binary = selected.find(file => file.name.endsWith(".f32"));
      const name = binary?.name.slice(0, -4);
      const json = selected.find(file => file.name === name + ".json");
      if (!binary || !name || !json || selected.length !== 2) throw new Error("Choose a .f32 and .json pair with the same base name.");
      if (binary.size > TRACE_LIMIT || json.size > TRACE_HEADER_LIMIT) throw new Error("The selected trace or header exceeds its size limit.");
      const [meta, bytes] = await Promise.all([json.arrayBuffer(), binary.arrayBuffer()]);
      if (generation === token) show(readVoiceTrace(new Uint8Array(meta), new Uint8Array(bytes)), name);
    } catch (cause) {
      if (generation === token) error.textContent = cause instanceof Error ? cause.message : String(cause);
    }
  });
  return {controls, view, clear, show, record, setDisabled(locked: boolean) { record.disabled = open.disabled = files.disabled = locked; }};
}
