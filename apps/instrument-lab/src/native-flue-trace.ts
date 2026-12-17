import {LineChart, type ChartOptions} from "./chart";
import {el, fmt} from "./util";
import {FLUE_LIMIT, bridgeTracePlan, readBridgeTrace, readFlueTrace, readReedTrace, reedTracePlan,
  traceBands, windWindow, type MechanicalTrace} from "./native-flue-trace.mjs";

interface Run {name:string; trace:MechanicalTrace; imported?:boolean}
const button = (text:string) => el("button", {type:"button", class:"btn"}, text);

export function createWindTracePanel() {
  let kind:MechanicalTrace["kind"] | undefined, card = "", decimate = false;
  const record = el("input", {type:"checkbox"});
  const prompt = document.createTextNode("");
  const capture = el("label", {}, record, prompt);
  const hint = el("p", {class:"small muted"});
  const open = button("Open flue traces");
  const files = el("input", {type:"file", accept:".flows", multiple:"", hidden:""});
  const error = el("p", {role:"alert", class:"small nw-result nw-refused"});
  const controls = el("div", {class:"nw-gas-controls"},
    el("div", {class:"btn-row"}, capture, open, files),
    hint, error);
  const channel = el("select"), start = el("input", {type:"text", inputmode:"decimal"});
  const end = el("input", {type:"text", inputmode:"decimal"});
  const full = button("Full trace"), keep = button("Keep trace A"), clear = button("Clear traces");
  const attack = button("First 150 ms");
  const identity = el("div", {class:"nw-result small"}), metrics = el("div", {class:"small nw-result", role:"status"});
  const legend = el("div", {class:"legend"}), canvas = el("canvas");
  const figure = el("div", {}, el("div", {class:"chart"}, canvas), legend);
  const options: ChartOptions = {xLabel:"frame start [ms]", yLabel:"", aspect:0.3,
    // Keep the sign inside the chart's left margin on sub-micron excursions.
    yFormat(value) {
      const decimal = String(Number(value.toPrecision(5)));
      return decimal.length <= 6 ? decimal : Number(value.toPrecision(2)).toExponential();
    }};
  const chart = new LineChart(canvas, options, legend);
  const download = el("a", {class:"btn"}, "Download .flows");
  const title = el("h4"), note = el("p", {class:"small muted"});
  const view = el("div", {class:"nw-gas-controls nw-atmosphere", role:"region"},
    title, identity,
    el("div", {class:"nw-gas-policy"}, el("label", {}, "Channel", channel),
      el("label", {}, "Start [ms]", start), el("label", {}, "End [ms]", end), full, attack),
    figure, metrics, note,
    el("div", {class:"btn-row nw-actions"}, keep, download, clear));
  view.hidden = true;
  let a:Run | undefined, b:Run | undefined, pinned:Run | undefined, generation = 0;

  function draw() {
    if (!a) return;
    const t = a.trace, index = channel.selectedIndex, col = t.channels[index]!;
    const frame = (text:string) => {
      const ms = Number(text);
      if (!text.trim() || ms < 0 || ms > t.rows * 1000 / t.rate) return NaN;
      const scaled = ms * t.rate / 1000;
      const nearest = Math.round(scaled);
      if (nearest * 1000 / t.rate === ms) return nearest;
      // End-of-step samples span (start, end], frame starts span [start, end).
      return t.kind === "flue" ? Math.ceil(scaled) : Math.floor(scaled);
    };
    try {
      const lo = frame(start.value), hi = frame(end.value);
      const {series,firstDifference} = windWindow(t,b?.trace,index,lo,hi);
      const stepEnd = t.kind !== "flue";
      options.xLabel = stepEnd ? "step end [ms]" : "frame start [ms]";
      options.yLabel = col.unit;
      canvas.setAttribute("aria-label", col.name + " [" + col.unit + "]");
      options.xRange = [Number(start.value), Number(end.value)];
      figure.hidden = false;
      chart.set(series.map(({x,y},i) => ({x,y,label:i ? "B" : "A",
        color:i ? "#73d2bf" : "#efbc63", dash:i ? [6,3] : undefined, scatter:hi-lo===1})));
      const levels = series.map((s,i) => {
        let level = (i ? "B " : "A ") + (col.unit === "µJ"
          ? fmt(s.sum,6) + " µJ total" : fmt(s.rms,6) + " " + col.unit + " RMS");
        if (stepEnd) level += ` · range ${fmt(s.minimum,6)} to ${fmt(s.maximum,6)} ${col.unit}`;
        if (t.kind === "reed" && index === 0) level += ` · ${s.zero.toLocaleString()} at zero · ${s.negative.toLocaleString()} below zero`;
        return level;
      });
      if (hi - lo === t.rate * 3 / 20 && hi - lo >= 3 && col.unit !== "µJ") {
        levels.push("150 ms Hann window on solver samples. Receiver limits do not apply here.");
        for (const run of [a,b]) {
          if (!run) continue;
          const {upperHz,rms,high,highShare} = traceBands(run.trace,index,lo);
          const share = highShare === null ? "silent" : (100 * highShare).toPrecision(5) + "% of mean square";
          levels.push(`${run === a ? "A" : "B"} 0–${upperHz} Hz · ${rms.toPrecision(5)} ${col.unit} RMS` +
            (high === null ? " · no resolved interval above 4 kHz"
              : ` · 4000–${upperHz} Hz · ${high.toPrecision(5)} ${col.unit} RMS · ${share}`));
        }
      }
      metrics.textContent = (hi-lo).toLocaleString() + " frames\n" + levels.join("\n")
        + (!b ? "" : firstDifference === null ? "\nIdentical channel across the full trace."
          : t.kind === "bridge"
          ? `\nFirst difference across the full trace at TSV sample ${(firstDifference + 1).toLocaleString()} (${fmt((firstDifference + 1) * 1000 / t.rate,7)} ms).`
          : `\nFirst difference across the full trace at frame ${firstDifference.toLocaleString()} (${fmt((firstDifference + (stepEnd ? 1 : 0)) * 1000 / t.rate,7)} ms, zero-based).`);
    } catch (e) {
      figure.hidden = true;
      metrics.textContent = String(e instanceof Error ? e.message : e);
    }
  }
  function resetWindow() {
    if (!a) return;
    start.value = "0";
    end.value = String(a.trace.rows * 1000 / a.trace.rate);
    draw();
  }
  function releaseDownload() {
    if (download.hasAttribute("href")) URL.revokeObjectURL(download.href);
    download.removeAttribute("href");
  }
  function show(first:Run, second?:Run) {
    if (second && first.trace.header !== second.trace.header)
      throw new Error("Use matching trace types, clocks, frame counts and channel layouts for A and B.");
    a = first; b = second;
    const trace = first.trace;
    const frames = trace.rate * 3 / 20;
    attack.disabled = !Number.isInteger(frames) || frames < 3 || frames > trace.rows;
    channel.replaceChildren(...trace.channels.map(c => el("option", {}, c.name + " [" + c.unit + "]")));
    const reed = trace.kind === "reed", bridge = trace.kind === "bridge";
    channel.selectedIndex = trace.kind === "flue" ? trace.inlet : 0;
    title.textContent = bridge ? "String connection forces" : reed ? "Reed measurements" : "Flue measurements";
    view.setAttribute("aria-label", title.textContent);
    note.textContent = bridge
      ? "Signed reactions in solver order, with string connections first and receiver links last. Pair forces act on the left attachment. Check that the connection numbers represent the same joints before comparing runs. The window includes step ends after Start through End."
      : reed
      ? "Each frame reports blade motion before microphone filtering. The window includes step ends after Start through End. Zero and negative counts describe blade position only. The plot keeps local extrema and the readout uses every selected step."
      : "Times follow the mechanical clock before microphone filtering. Inlet flow is positive into the bore. Each window excludes its end. The plot keeps local extrema and the readout uses every selected frame.";
    const current = second ?? first;
    const describe = (r:Run) => r.name + (r.imported
      ? reed || bridge ? " · standalone file, clock from editor at import, origin unverified" : " · standalone file"
      : " · captured on render");
    identity.textContent = `A · ${describe(first)}` + (second ? `\nB · ${describe(second)}` : "")
      + `\n${trace.rate.toLocaleString()} Hz · ${trace.rows.toLocaleString()} frames. These snapshots stay fixed when you edit or play another performance.`;
    keep.textContent = pinned ? "Release trace A" : "Keep trace A";
    releaseDownload();
    download.href = URL.createObjectURL(new Blob([new Uint8Array(current.trace.bytes)]));
    download.download = current.name;
    download.textContent = (second ? "Download B " : "Download ") + (bridge ? "force TSV" : reed ? "blade data" : ".flows");
    view.hidden = false;
    resetWindow();
  }
  keep.onclick = () => {
    if (pinned) { pinned = undefined; show((b ?? a)!); }
    else { pinned = a; keep.textContent = "Release trace A"; }
  };
  clear.onclick = () => {
    generation++;
    a = b = pinned = undefined;
    view.hidden = true;
    releaseDownload();
    error.textContent = "";
  };
  channel.onchange = start.onchange = end.onchange = draw;
  full.onclick = resetWindow;
  attack.onclick = () => { start.value = "0"; end.value = "150"; draw(); };
  open.onclick = () => files.click();
  files.onchange = async () => {
    const selection = Array.from(files.files ?? []);
    files.value = "";
    if (!selection.length) return;
    const token = ++generation;
    error.textContent = "";
    try {
      if (selection.length > 2 || selection.some(f => f.size > FLUE_LIMIT)) throw new Error("Select one or two traces up to 32 MiB each.");
      const plan = kind === "bridge" ? bridgeTracePlan(card, decimate) : kind === "reed" ? reedTracePlan(card, decimate) : undefined;
      const runs = await Promise.all(selection.map(async f => {
        const bytes = new Uint8Array(await f.arrayBuffer());
        const trace = plan?.kind === "bridge" ? readBridgeTrace(bytes, plan) : plan ? readReedTrace(bytes, plan) : readFlueTrace(bytes);
        return {name:f.name, trace, imported:true};
      }));
      if (token !== generation) return;
      if (pinned && runs.length === 1 && pinned.trace.kind === runs[0]!.trace.kind) show(pinned,runs[0]);
      else {
        show(runs[0]!,runs[1]);
        pinned = undefined;
        keep.textContent = "Keep trace A";
      }
    } catch (e) {
      if (token === generation) error.textContent = e instanceof Error ? e.message : String(e);
    }
  };
  return {controls,view,
    get capture() { return record.checked ? kind : undefined; },
    update(renderer:string, source:string, decimated:boolean, locked:boolean) {
      card = source; decimate = decimated;
      const bridge = renderer === "strings", wind = renderer === "wind";
      const next = bridge ? "bridge" : !wind ? undefined : /^frankensim-reed-performance-v1\r?\n/.test(source) ? "reed"
        : source.startsWith("frankensim-flue-performance-v1\n") ? "flue" : undefined;
      if (kind !== next) { generation++; kind = next; record.checked = false; error.textContent = ""; }
      const reed = kind === "reed";
      controls.hidden = !wind && !bridge;
      view.hidden = controls.hidden || !a || (a.trace.kind === "bridge") !== bridge;
      // A numeric zero mass has no blade state. A material-backed reed
      // ("reed source") is resolved only by the native performer.
      const massless = reed && Number(/^reed[ \t]+\S+[ \t]+\S+[ \t]+\S+[ \t]+(\S+)/m.exec(source)?.[1]) === 0;
      capture.hidden = !kind || massless;
      if (massless) record.checked = false;
      prompt.data = bridge ? " Record string connection forces on render"
        : reed ? " Record reed opening and velocity on render" : " Record flue pressure, flow and work on render";
      open.textContent = bridge ? "Open force traces" : reed ? "Open reed traces" : "Open flue traces";
      files.accept = bridge ? ".tsv" : reed ? ".txt,.flows" : ".flows";
      hint.textContent = bridge
        ? "Record with material_strings --bridge-force, or open one or two original TSV files with their matching card in the editor. Forces use the solver clock before decimation. Limit 32 MiB per trace. Capture excludes contact heat profiles and thermal rosin."
        : massless ? "This massless reed has no blade state. Choose a D3 re-entry study to record blade motion." : reed
        ? "Choose a massive reed such as the D3 re-entry study. Open one or two original text files from music_render wind --aperture-flows FILE with their matching card in the editor. Each row gives opening (m) and velocity (m/s). Limit 32 MiB each."
        : "Choose a Clare D whistle study to capture a short run, or open one or two .flows files from music_render wind --aperture-flows FILE --mouth-work. Limit 32 MiB each.";
      open.hidden = massless;
      record.disabled = open.disabled = locked;
    },
    rendered(trace:MechanicalTrace, name:string) {
      generation++;
      error.textContent = "";
      const next = {trace,name:name + (trace.kind === "bridge" ? `-${trace.rate}Hz.forces.tsv`
        : trace.kind === "reed" ? `-${trace.rate}Hz.reed.txt` : ".flows")};
      if (pinned && pinned.trace.header === trace.header) show(pinned,next);
      else {
        if (pinned) error.textContent = "The new run has a different clock or channel layout. Showing it alone and keeping trace A for the next compatible run.";
        show(next);
      }
    }};
}
