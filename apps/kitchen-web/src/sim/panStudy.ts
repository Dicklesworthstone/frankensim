// The thermometer is at mid-depth. Each reported time runs from that
// point's own 57.2 °C crossing. The warmest cell has a separate clock.
import study from "../../../../data/kitchens/references/fpt-2013-pan-cooling/fpt2013-tomato-sauce-pans.json";
import fridge from "../../../../data/kitchens/references/fpt-2013-pan-cooling/requests/fpt2013-tomato-sauce-3in-walkin-refrigerator.request.json";
import freezer from "../../../../data/kitchens/references/fpt-2013-pan-cooling/requests/fpt2013-tomato-sauce-3in-walkin-freezer.request.json";

export const pans = study.cases;
type Trial = typeof pans[number];
const metres = (cm: number) => cm * 0.01;

// Same geometry, material, assumptions and 2-inch air-speed fits as
// crates/fs-cli/tests/kitchen_cooling_grade.rs. No observed times enter the solve.
export function panCooling(row: Trial) {
  const { rooms, ice_bath: bath } = study;
  const frozen = row.method === "walk-in freezer";
  const ice = row.method === "ice bath, walk-in refrigerator";
  const air = 273.15 + (frozen ? rooms.walkin_freezer_c : rooms.walkin_refrigerator_c);
  const fit = (frozen ? freezer : fridge).model.computed;
  const inserts: Record<string, number[]> = bath.insert_cm;
  const boundary = ice ? {
    kind: "ice_bath", around_k: air, around_rh: 0.8,
    ice_kg: 0.55 * bath.ice_l, water_kg: bath.water_l,
    insert_m: inserts[row.depth_cm].map(metres), insert_emissivity: 0.17,
  } : { kind: "held_air", air_k: air, air_rh: 0.8 };
  return {
    step_s: 60, horizon_h: 24, start_h: 0, food_emissivity: 0.95,
    rule: { start_k: 273.15 + 57.2, stage1_k: 273.15 + 21.1, stage1_h: 2, end_k: 278.15, total_h: 6 },
    products: [{ id: "sauce", card: study.product.card, family: "plant-tissue", n_cells: 16, t0_k: fit.kettle_temp_k }],
    containers: [{ id: "pan", footprint_m: study.pan.footprint_cm.map(metres), pan_depth_m: (row.depth_cm < 6 ? 2.5 : 4) * 0.0254, food_depth_m: metres(row.depth_cm), emissivity: 0.17 }],
    devices: [{ id: "room", ...boundary, air_speed_m_s: fit.calibrated_air_speed_m_s }],
  };
}

type Times = { stage1_min: number | null; total_min: number | null };
export function panReading(report: string, row: Trial) {
  const runs = JSON.parse(report).cooling?.runs;
  const r = runs?.[0];
  if (runs?.length !== 1 || r.product !== "sauce" || r.container !== "pan" || r.device !== "room"
    || r.food_depth_m !== metres(row.depth_cm) || typeof r.passes !== "boolean" || !r.basis) {
    throw new Error("No matching pan in the engine report.");
  }
  const times = (s: Times) => [s.stage1_min, s.total_min].map((m) => {
    if (m === null) return "Unreached";
    if (!Number.isFinite(m) || m < 0) throw new Error("Invalid crossing time.");
    return m.toFixed(1);
  });
  const margin = (m: number | null) => {
    if (m === null) return "unreached";
    if (!Number.isFinite(m)) throw new Error("Invalid time margin.");
    if (m === 0) return "at the limit";
    const value = Math.abs(m) < 0.1 ? "<0.1" : Math.abs(m).toFixed(1);
    return value + " min " + (m < 0 ? "over" : "left");
  };
  const detail = "70 °F · " + margin(r.stage1_margin_min) + "   /   41 °F · " + margin(r.total_margin_min);
  return { core: times(r.core), warmest: times(r.worst), detail, passes: r.passes as boolean, basis: String(r.basis) };
}

export function initPanStudy(root: HTMLElement) {
  const pick = root.querySelector("select")!;
  const run = root.querySelector("button")!;
  const note = root.querySelector<HTMLElement>("[role=status]")!;
  const files = root.querySelector<HTMLElement>("[data-pan-files]")!;
  const basis = root.querySelector<HTMLElement>("[data-pan-basis]")!;
  const detail = root.querySelector<HTMLElement>("[data-pan-detail]")!;
  const cells = (key: string, values: string[]) =>
    root.querySelectorAll("[data-pan-" + key + "]").forEach((cell, i) => { cell.textContent = values[i]; });
  let worker: Worker | undefined;
  for (const row of pans) pick.add(new Option((row.depth_cm < 6 ? "2 in" : "3 in") + " · " + row.method, row.id));
  const selected = () => pans[pick.selectedIndex];
  const stop = () => {
    worker?.terminate();
    worker = undefined;
    run.textContent = "Run this pan";
    root.removeAttribute("aria-busy");
  };
  function reset() {
    stop();
    const row = selected();
    cells("mean", [row.stage1_min + " ± " + row.stage1_sd_min, row.total_min + " ± " + row.total_sd_min]);
    cells("core", ["—", "—"]);
    cells("worst", ["—", "—"]);
    files.replaceChildren();
    detail.textContent = "";
    basis.textContent = "";
    delete root.dataset.outcome;
    delete root.dataset.engine;
    const speed = panCooling(row).devices[0].air_speed_m_s;
    root.querySelector("[data-pan-speed]")!.textContent = speed + " m/s";
    note.textContent = "Run a pan to compare the simulated centre with the measured centre.";
  }
  pick.onchange = reset;
  reset();
  run.onclick = () => {
    if (worker) { reset(); note.textContent = "Run stopped."; return; }
    reset();
    const row = selected();
    const fail = (reason: string) => {
      stop();
      root.dataset.outcome = "unavailable";
      note.textContent = "Pan unavailable. " + reason;
    };
    try {
      const job = new Worker(new URL("./panStudy.worker.ts", import.meta.url), { type: "module" });
      worker = job;
      run.textContent = "Stop";
      note.textContent = "Running the sauce pan in Rust…";
      root.setAttribute("aria-busy", "true");
      job.onerror = () => { if (worker === job) fail("The browser could not run the worker."); };
      job.onmessage = ({ data }) => {
        if (worker !== job) return;
        if (data.error) { fail(data.error); return; }
        try {
          const result = panReading(data.report, row);
          cells("core", result.core);
          cells("worst", result.warmest);
          root.dataset.engine = "rust-wasm";
          root.dataset.outcome = result.passes ? "within" : "outside";
          note.textContent = result.passes ? "The warmest point met both limits." : "The warmest point missed a limit.";
          detail.textContent = result.detail;
          basis.textContent = result.basis;
          for (const key of ["request", "report"]) {
            const link = document.createElement("a");
            link.textContent = "Download " + key;
            link.href = "data:application/json;charset=utf-8," + encodeURIComponent(data[key]);
            link.download = row.id + "." + key + ".json";
            files.append(link);
          }
          stop();
        } catch (e) { fail(String(e)); }
      };
      job.postMessage(panCooling(row));
    } catch { fail("A browser with Web Workers is required."); }
  };
}
