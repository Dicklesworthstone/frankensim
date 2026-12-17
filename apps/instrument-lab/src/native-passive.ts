import {LineChart, type ChartOptions} from "./chart";
import {el, fmt} from "./util";
import {BUFFET_CHART, clarinetReference, readPassiveSweep, comparePassiveSweeps, type PassiveSweep} from "./native-passive-sweep.ts";
import buffet from "../../../data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/fingerings.tsv?raw";
import g4 from "../../../data/instruments/passive-impedance/oboe-g4.json?raw";
import g5 from "../../../data/instruments/passive-impedance/oboe-g5.json?raw";
import c3 from "../../../data/instruments/passive-impedance/bassoon-c3.json?raw";
import oboe from "../../../data/instruments/geometry/oboe-conservatoire-loree-authored-v1/fingerings.tsv?raw";
import bassoon from "../../../data/instruments/geometry/bassoon-german-heckel-authored-v1/fingerings.tsv?raw";
import moennich from "../../../data/instruments/geometry/oboe-moennich-1962-nederveen1967/fingerings.tsv?raw";
import heckel from "../../../data/instruments/geometry/bassoon-heckel1-murry-rachor-grenserh3-bocal/fingerings.tsv?raw";

const charts = new Map([
  [BUFFET_CHART, {rows:buffet, scope:"Buffet Prestige with mapped Moers and Kergomard fingerings"}],
  ["data/instruments/geometry/oboe-conservatoire-loree-authored-v1/fingerings.tsv",
    {rows:oboe, scope:"Authored geometry estimate"}],
  ["data/instruments/geometry/bassoon-german-heckel-authored-v1/fingerings.tsv",
    {rows:bassoon, scope:"Authored geometry estimate"}],
  ["data/instruments/geometry/oboe-moennich-1962-nederveen1967/fingerings.tsv",
    {rows:moennich, scope:"Inferred historical oboe fingerings and vent states"}],
  ["data/instruments/geometry/bassoon-heckel1-murry-rachor-grenserh3-bocal/fingerings.tsv",
    {rows:heckel, scope:"Heckel1 body with a stand-in Grenser H3 bocal"}],
]);
const frequency = (v: number) => String(Number(v.toPrecision(10)));
const label = (s: PassiveSweep, i: number) => `${i ? "B" : "A"} · ${s.concert} (${s.register})`;

/** Read saved native output independently of the editable performance and local audio server. */
export function createPassivePanel() {
  const example = el("button", {type:"button", class:"btn"}, "Oboe G4 / G5");
  const single = el("button", {type:"button", class:"btn"}, "Bassoon C3");
  const open = el("button", {type:"button", class:"btn"}, "Open sweep files");
  const file = el("input", {type:"file", multiple:"", hidden:"", accept:".json,application/json"});
  const error = el("p", {class:"small nw-refused", role:"alert"});
  const title = el("h4", {class:"nw-result"}), settings = el("p", {class:"small muted"});
  const canvas = el("canvas", {"aria-label":"Bore impedance magnitude against frequency"});
  const plot = el("div", {class:"chart"}, canvas), legend = el("div", {class:"legend"});
  const options: ChartOptions = {xLabel:"frequency [Hz]", yLabel:"|Z| [MPa·s/m³]", aspect:0.3, xFormat:frequency};
  const chart = new LineChart(canvas, options, legend);
  const slider = el("input", {type:"range", min:"0", step:"1", "aria-label":"Sweep frequency"});
  slider.disabled = true;
  const position = el("span"), readout = el("div", {class:"small"}), peaks = el("div", {class:"nw-gas-policy"});
  const info = el("div", {class:"small nw-result"});
  const reference = el("div", {class:"small"});
  const panel = el("details", {class:"nw-help nw-gas-controls nw-atmosphere", "aria-label":"Passive bore impedance"},
    el("summary", {}, "Passive bore impedance · clarinet, oboe and bassoon"),
    el("p", {class:"small"}, "Compare resonances before attaching a reed. Peaks are maxima on the sampled grid. Playing pitch also depends on the reed and player."),
    el("div", {class:"btn-row nw-actions"}, example, single, open, file),
    el("p", {class:"small muted"}, "Open one or two JSON files from music_render instrument --impedance. Files stay in this browser. Editing the performance below leaves these runs unchanged."),
    el("details", {}, el("summary", {}, "Make a clarinet D3 sweep"),
      el("p", {class:"small"}, "From the project root, save the JSON output of this command and open it above. Written E3 sounds as concert D3."),
      el("pre", {class:"nc-source"}, "music_render instrument data/instruments/descriptions/clarinet/description.tsv --impedance e3 100 300 201 293.15 101325 1 --described-holes")),
    error, title, settings, plot, legend,
    el("div", {class:"nw-gas-policy"}, el("label", {}, position, slider)), readout, peaks, reference,
    el("details", {}, el("summary", {}, "Specimens, holes and solver settings"), info));
  let current: PassiveSweep[] = [], generation = 0;
  function inspect() {
    const i = slider.valueAsNumber;
    const grid = current[0]!.hz, hz = grid[i]!;
    position.textContent = `${frequency(hz)} Hz · sample ${i+1} of ${grid.length}`;
    slider.setAttribute("aria-valuetext", position.textContent);
    slider.style.setProperty("--fill", `${100 * i / (grid.length - 1)}%`);
    const half = (grid.at(-1)! - grid[0]!) / 180;
    options.bands = [{from:Math.max(grid[0]!, hz-half), to:Math.min(grid.at(-1)!, hz+half)}];
    chart.draw();
    readout.replaceChildren(...current.map((s, k) => {
      const [, re, im] = s.samples[i]!;
      const phase = re || im ? fmt(Math.atan2(im, re) * 180 / Math.PI, 5) + "°" : "undefined";
      const fallback = s.independent_fallback_indices.includes(i) ? " · independent-hole fallback" : "";
      return el("p", {}, `${label(s,k)} · ${fmt(s.magnitude[i]!, 6)} MPa·s/m³ · phase ${phase}${fallback}`);
    }));
    const [a,b] = current;
    if (a && b && a.magnitude[i]! > 0 && b.magnitude[i]! > 0) {
      const db = 20 * (Math.log10(b.magnitude[i]!) - Math.log10(a.magnitude[i]!));
      readout.append(el("p", {}, `Impedance magnitude B / A · ${db.toFixed(2)} dB`));
    }
    peaks.querySelectorAll("select").forEach(select => {
      select.value = String(i);
      if (select.selectedIndex === -1) select.selectedIndex = 0;
    });
  }
  slider.oninput = inspect;

  function show(texts: string[], name: string) {
    const runs = texts.map(text => readPassiveSweep(text, charts));
    const a = runs[0]!, b = runs[1];
    const difference = b ? " · A → B " + comparePassiveSweeps(a,b) : "";
    current = runs;
    title.textContent = name + difference;
    const fallback = runs.some(s => s.independent_fallback_indices.length)
      ? "Independent-hole fallback at " + runs.map((s,k) => `${k ? "B" : "A"} · ${s.independent_fallback_indices.length} samples`).join(", ")
      : "No hole-model fallback";
    const scopes = new Set(runs.map(s => s.chartScope ?? "Unverified chart row"));
    settings.textContent = `${[...scopes].join(" / ")} · Dry air · ${a.temperature_k} K · ${a.static_pa} Pa · ${fallback}`;
    const law = a.open_hole_interaction;
    reference.replaceChildren();
    const anchor = runs.map(clarinetReference).find(r => r !== undefined);
    if (anchor) {
      const {hz, nearest} = anchor;
      reference.append(el("p", {}, `UNSW measured the first impedance peak at ${hz} Hz on a Yamaha Custom CX with all holes closed (written E3). Reed compliance was excluded. This is a different instrument from the Buffet Prestige. The measurement grid spacing was 2.69 Hz.`));
      if (nearest === null) reference.append("The measured frequency is outside this sweep.");
      else {
        const jump = el("button", {type:"button", class:"btn"}, `Nearest grid sample · ${frequency(a.hz[nearest]!)} Hz`);
        jump.onclick = () => { slider.value = String(nearest); inspect(); };
        reference.append(jump);
      }
    }
    info.textContent = `${a.loss} losses · ${a.termination} · ${a.subdivisions} subdivision(s) · lengths ${a.hole_lengths} · `
      + (law ? `TMMI ε = ${law.epsilon}, piston ${law.piston ? "on" : "off"}` : "independent holes");
    peaks.replaceChildren(...runs.map((s, k) => {
      const select = el("select", {}, el("option", {value:"", disabled:""}, s.peak_indices.length ? "Jump to a peak" : "No interior peaks"), ...s.peak_indices.map(i =>
        el("option", {value:String(i)}, frequency(s.hz[i]!) + " Hz")));
      select.disabled = !s.peak_indices.length;
      select.onchange = () => { slider.value = select.value; inspect(); };
      info.append(el("p", {}, `${label(s,k)} · ${s.description_id} · ${s.segments} segments · ${s.tone_holes} holes\n`
        + `${s.specimen_dir}\n${s.fingering_chart} · ${s.chartScope ? "row checked" : "row unverified"} · ${s.fingering_source_id ?? "no source ID"}\n`
        + `${s.fingering} · written ${s.written} · open holes ${s.open_holes}`));
      return el("label", {}, `${label(s,k)} · ${s.peak_indices.length} grid peaks`, select);
    }));
    options.yRange = [0, Math.max(1e-12, ...runs.flatMap(s => s.magnitude)) * 1.05];
    chart.set(runs.map((s, k) => ({label:label(s,k), color:k ? "#73d2bf" : "#efbc63",
      dash:k ? [6,3] : undefined, x:s.hz, y:s.magnitude})));
    slider.max = String(a.samples.length - 1);
    slider.disabled = false;
    slider.value = String(a.peak_indices[0] ?? 0);
    inspect();
  }
  async function load(choice: "oboe" | "bassoon" | File[]) {
    const token = ++generation;
    error.textContent = "";
    try {
      if (choice === "oboe") return show([g4,g5], "Conservatoire oboe · lower octave vent");
      if (choice === "bassoon") return show([c3], "German bassoon · C3");
      if (choice.length > 2 || choice.some(f => f.size > 2 ** 20)) throw new Error("Choose up to two files of at most 1 MiB each.");
      const texts = await Promise.all(choice.map(f => f.text()));
      if (token === generation) show(texts, choice.map(f => f.name).join(" / "));
    } catch (e) {
      if (token === generation) error.textContent = e instanceof Error ? e.message : String(e);
    }
  }
  example.onclick = () => void load("oboe");
  single.onclick = () => void load("bassoon");
  open.onclick = () => file.click();
  file.onchange = () => {
    const files = Array.from(file.files ?? []);
    file.value = "";
    if (files.length) void load(files);
  };
  panel.ontoggle = () => { if (panel.open && !current.length) void load("oboe"); };
  return panel;
}
