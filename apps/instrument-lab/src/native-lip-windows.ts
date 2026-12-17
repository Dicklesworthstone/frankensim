import {LineChart, type ChartOptions} from "./chart";
import {el, fmt} from "./util";
import {LIP_PROVENANCE_LIMIT, readLipWindows, type LipWindows} from "./native-lip-windows.mjs";

/** Inspect the native loop's diagnostics separately from microphone pressure. */
export function createLipWindowPanel(audio: HTMLAudioElement) {
  const file = el("input", {type:"file", accept:".json,application/json", "aria-label":"Open brass provenance"});
  file.hidden = true;
  const open = el("button", {type:"button", class:"btn"}, "Open brass measurements");
  const error = el("p", {class:"small nw-refused", role:"status"});
  const controls = el("div", {class:"nw-gas-controls"}, open, file,
    el("p", {class:"small muted"}, "Render brass locally or inspect a saved music_render lip .provenance.json file here."), error);
  const title = el("h4"), identity = el("p", {class:"small muted"});
  const canvas = el("canvas", {"aria-label":"Mean lip gap in millimetres and mouthpiece AC pressure in pascals"});
  const legend = el("div", {class:"legend"});
  const plot = el("div", {}, el("div", {class:"chart"}, canvas), legend);
  const options: ChartOptions = {xLabel:"window start [s]", yLabel:"mean gap [mm]", y2Label:"AC RMS [Pa]", aspect:0.33};
  const chart = new LineChart(canvas, options, legend);
  const slider = el("input", {type:"range", min:"0", step:"1", "aria-label":"Brass measurement window"});
  const position = el("span"), pressure = el("p", {class:"small"}), gap = el("p", {class:"small"}), work = el("p", {class:"small"});
  const download = el("a", {class:"btn"}, "Download brass provenance");
  const view = el("div", {class:"nw-gas-controls nw-atmosphere", role:"region", "aria-label":"Brass measurements"},
    title, identity, plot, el("div", {class:"nw-gas-policy"}, el("label", {}, position, slider)),
    pressure, gap, work,
    el("p", {class:"small muted"}, "The shaded interval marks the selected window, normally 100 ms. The gap averages the control chunks. Closure counts chunks that reached zero gap at least once. The microphone WAV measures radiated pressure."),
    download);
  view.hidden = true;
  let data: LipWindows | undefined, linked = false, generation = 0;
  function select(index: number) {
    const row = data?.windows[index];
    if (!row || !data) return;
    slider.value = String(index);
    const to = Math.min(row.start_s + Math.floor(data.rate / 10) / data.rate, data.samples / data.rate);
    options.bands = [{from:row.start_s, to}];
    if (!view.hidden) chart.draw();
    position.textContent = `Window ${index + 1} of ${data.windows.length} · starts at ${fmt(row.start_s, 6)} s`;
    slider.setAttribute("aria-valuetext", position.textContent);
    pressure.textContent = `Mouthpiece · AC RMS ${fmt(row.bore_ac_rms_pa, 5)} Pa · mean ${fmt(row.bore_mean_pa, 5)} Pa · half peak-to-peak ${fmt(row.bore_ac_peak_pa, 5)} Pa`;
    gap.textContent = `Lip opening · mean ${fmt(row.gap_mean_m * 1000, 5)} mm · range ${fmt(row.gap_min_m * 1000, 5)}–${fmt(row.gap_max_m * 1000, 5)} mm · closure in ${fmt(row.closed_chunk_fraction * 100, 4)}% of chunks`;
    work.hidden = !row.lip_tension_work_j;
    work.textContent = row.lip_tension_work_j
      ? "Signed tension actuator work · " + row.lip_tension_work_j.map((j, i) => `mode ${i + 1} ${fmt(j, 5)} J`).join(" · ") : "";
  }
  function clear() {
    generation++;
    data = undefined;
    linked = false;
    view.hidden = true;
    chart.set([]);
    error.textContent = "";
    if (download.hasAttribute("href")) URL.revokeObjectURL(download.href);
    download.removeAttribute("href");
  }
  function show(next: LipWindows, name: string, imported = false) {
    clear();
    data = next;
    linked = !imported;
    title.textContent = (imported ? "Imported brass measurements · " : "Brass measurements from the last render · ") + name;
    identity.textContent = `${next.rate.toLocaleString()} Hz · ${next.samples.toLocaleString()} samples · WAV ID ${next.wavDigest.slice(0, 12)}`
      + (imported ? " · standalone file, independent of the editor and playback" : " · move the slider to seek in the render");
    download.href = URL.createObjectURL(new Blob([new Uint8Array(next.bytes)], {type:"application/json"}));
    download.download = name + ".provenance.json";
    const x = next.windows.map(row => row.start_s);
    const gaps = next.windows.map(row => row.gap_mean_m * 1000);
    const rms = next.windows.map(row => row.bore_ac_rms_pa);
    options.xRange = [0, next.samples / next.rate];
    options.yRange = [0, Math.max(...gaps) || 1];
    options.y2Range = [0, Math.max(...rms) || 1];
    slider.max = String(x.length - 1);
    slider.disabled = x.length === 1;
    select(0);
    view.hidden = false;
    chart.set([{label:"Mean lip gap (mm)", x, y:gaps, color:"#e7b361", scatter:x.length === 1},
      {label:"Mouthpiece AC RMS (Pa)", x, y:rms, color:"#7cd8d9", axis:"right", scatter:x.length === 1}]);
  }
  slider.addEventListener("input", () => {
    const index = Number(slider.value);
    select(index);
    if (linked && data) audio.currentTime = data.windows[index]!.start_s;
  });
  audio.addEventListener("timeupdate", () => {
    if (!linked || !data) return;
    let index = 0;
    while (index + 1 < data.windows.length && data.windows[index + 1]!.start_s <= audio.currentTime) index++;
    if (index !== Number(slider.value)) select(index);
  });
  open.addEventListener("click", () => file.click());
  file.addEventListener("change", async () => {
    const selected = file.files?.[0];
    file.value = "";
    if (!selected) return;
    const token = ++generation;
    try {
      if (selected.size > LIP_PROVENANCE_LIMIT) throw new Error("Choose a brass provenance file up to 4 MiB.");
      const bytes = new Uint8Array(await selected.arrayBuffer());
      if (generation === token) show(readLipWindows(bytes), selected.name.replace(/(\.provenance)?\.json$/i, ""), true);
    } catch (cause) {
      if (generation === token) error.textContent = cause instanceof Error ? cause.message : String(cause);
    }
  });
  return {controls, view, show, clear, setDisabled(locked: boolean) { open.disabled = file.disabled = locked; }};
}
