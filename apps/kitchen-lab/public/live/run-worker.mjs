// Runs kitchen-run and kitchen-whatif (fs-cli's kitchen modules compiled to wasm32) off the main
// thread. The page sends the two local package URLs once, before accepting any requests.
// A replacement worker can therefore run offline, even if the first one was busy.
async function localRun(request, changes, { id, task, tickets, routes, wiring, readings, climate, pricing, seconds } = {}) {
  const response = await fetch(new URL("/api/kitchen-run", self.origin), {
    method: "POST", mode: "same-origin", redirect: "error",
    headers: { "Content-Type": "application/json", "X-Kitchen-Run": "1", Accept: "application/x-ndjson" },
    body: JSON.stringify({ request, changes, task, tickets, routes, wiring, readings, climate: climate?.text, pricing, seconds }),
  });
  let result;
  if (response.headers.get("Content-Type") === "application/x-ndjson") {
    const stream = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    for (;;) {
      const { done, value } = await stream.read();
      if (done) break;
      const parts = value.split("\n");
      parts[0] = pending + parts[0];
      pending = parts.pop();
      for (const line of parts) {
        const item = JSON.parse(line);
        if (item.progress) self.postMessage({ type: "progress", id, text: item.progress });
        else result = item;
      }
    }
    if (pending || !result) throw new Error("The native run ended before the final report arrived.");
  } else result = await response.json();
  if (!response.ok || result.error) throw new Error(result.error ?? "The local CLI refused this run.");
  return result;
}

let kitchenRun, kitchenWhatIf;
self.onmessage = async ({ data: { binding, wasm, native } }) => {
  try {
    if (native) {
      kitchenRun = kitchenWhatIf = localRun;
    } else {
      const module = await import(binding);
      await module.default({ module_or_path: wasm });
      kitchenRun = request => ({ json: module.kitchenRun(request) });
      kitchenWhatIf = module.kitchenWhatIf;
    }
    // Different editors share the same worker. Keep one solve in flight.
    let queue = Promise.resolve();
    self.onmessage = event => { queue = queue.then(() => solve(event)); };
    self.postMessage({ type: "ready" });
  } catch (e) {
    self.postMessage({ type: "failed", error: String(e?.message ?? e) });
  }
};

// The installed WASM entry point takes a request. Standalone .fsim.json files
// store the assembly directly. Mirror kitchen_file::face_the_room for these
// files only, leaving explicit requests and stated fronts alone.
function applianceFile(text) {
  let assembly;
  try { assembly = JSON.parse(text); }
  catch { return null; } // Let kitchen-run diagnose malformed request JSON.
  // The bundled browser engine predates the native single-rating check.
  // It would add all of a burner's firing watts to an electrical circuit.
  const fixtures = (assembly?.assembly ?? assembly)?.fixtures;
  if (kitchenRun !== localRun && Array.isArray(fixtures)) {
    for (const fixture of fixtures) {
      if (!(fixture?.rated_power_w > 0) || !fixture.heating_source) continue;
      const wrong = fixture.heating_source === "GasBurner" ? "circuit_id" : "gas_header_id";
      if (fixture[wrong] != null)
        throw new Error(`${fixture.fixture_id} · ${wrong} cannot carry this ${fixture.heating_source} rating. Give any auxiliary load its own fixture and rating.`);
    }
  }
  if (!assembly?.assembly_id || !Array.isArray(assembly.fixtures) || Object.hasOwn(assembly, "schema")) return null;
  if (Object.hasOwn(assembly, "operation"))
    throw new Error("A schedule or recipe needs a kitchen-run request with assembly and operation side by side.");
  const depth = assembly.shell?.depth_mm;
  const rects = assembly.fixtures.map(f => {
    if (!f || typeof f !== "object") throw new Error("Each appliance must describe a fixture.");
    if (!Object.hasOwn(f, "rated_power_w")) throw new Error(`Give the rated power in watts for ${f.fixture_id} (rated_power_w).`);
    const { x_mm: x, y_mm: y, width_mm: w, depth_mm: d } = f;
    if (![x,y,w,d,depth].every(Number.isFinite))
      throw new Error(`Check the room depth and the position, width and depth of ${f.fixture_id} in mm.`);
    return [x, y, x + w, y + d];
  });
  const faced = [];
  assembly.fixtures.forEach((f, i) => {
    if (Object.hasOwn(f, "front_facing")) return;
    const [x, y, right, top] = rects[i];
    let above = depth - top, below = y;
    for (const other of rects) {
      if (other === rects[i] || other[0] >= right || other[2] <= x) continue;
      if (other[1] >= top) above = Math.min(above, other[1] - top);
      else if (other[3] <= y) below = Math.min(below, y - other[3]);
    }
    f.front_facing = above >= below ? "+y" : "-y";
    // The input gives the low corner. A +y front uses its opposite corner.
    if (above >= below) { f.x_mm = right; f.y_mm = top; }
    faced.push(f.fixture_id + " " + f.front_facing);
  });
  const request = JSON.stringify({ schema: "frankensim.kitchen_run_request.v1", assembly });
  const assumed = faced.length ? ["the file does not say which way its appliances face, so each front looks to the side with more open floor: " + faced.join(", ")] : [];
  return { request, assumed };
}

// Older engines accept an exhaust_fan request but silently use the rated airflow.
// A comparison omits the base hood rows. Check the base once on that path until
// this worker has actually seen the engine solve a requested fan.
let observedFan = false;
let observedRecipe = false;
function missingFan(id) {
  throw new Error(`No exhaust fan result for ${id}. Check the hood inputs and use an engine with exhaust fan support.`);
}

function missingRecipe() {
  throw new Error("This engine returned no recipe result. Run frankensim kitchen-run on the recipe with a current native build, then open its kitchen_run.json as a saved report.");
}

async function checkResults(request, report, changes, baseReport) {
  const operation = JSON.parse(request).operation;
  const hoods = operation?.ventilation?.hoods ?? {};
  const recipe = operation?.recipe;
  if (!changes && operation?.cooling && !JSON.parse(report).cooling)
    throw new Error("The engine returned no cooling study. Use a build with pan cooling support.");
  // Kitchen-run accepts the same file as the spatial and rush commands.
  // Its equipment checks say nothing about staffing or ticket queues.
  const skipped = [];
  if (operation?.crew) skipped.push("Crew movement was not simulated. Run frankensim kitchen-spatial run <request.json> <folder> and open crew_report.json.");
  if (operation?.rush) skipped.push("Ticket queues were not simulated. Run frankensim kitchen-rush <request.json> <tickets.csv> <routes.json> <folder> and open kitchen_rush.json.");
  if (changes) {
    // A new fan has no base reading, so its power must appear in that
    // option's metric changes even if the objective is unrelated to airflow.
    let options;
    for (const [index, option] of JSON.parse(changes).options.entries()) {
      const added = new Set();
      let addedRecipe = false;
      for (const { op, patch } of option.ops) {
        if (op !== "set_operation") continue;
        if (Object.hasOwn(patch, "crew") || Object.hasOwn(patch, "rush"))
          throw new Error("This comparison cannot evaluate crew or rush changes. Run kitchen-spatial or kitchen-rush for each plan.");
        if (!recipe && Object.hasOwn(patch, "recipe")) addedRecipe = patch.recipe != null;
        const ventilation = patch.ventilation;
        if (ventilation === null || ventilation?.hoods === null) added.clear();
        for (const [id, hood] of Object.entries(ventilation?.hoods ?? {})) {
          if (hood === null || hood.exhaust_fan === null) added.delete(id);
          else if (Object.hasOwn(hood, "exhaust_fan") && !hoods[id]?.exhaust_fan) added.add(id);
        }
      }
      if (addedRecipe) {
        options ??= JSON.parse(report).options;
        if (!options[index]?.metric_changes?.some(m => m.path.startsWith("recipe.batches[") &&
            m.path.endsWith("].served.weight_kg") && Number.isFinite(m.after))) missingRecipe();
      }
      for (const id of added) {
        options ??= JSON.parse(report).options;
        const path = `ventilation.hoods[${id}].exhaust_fan.electrical_power_w`;
        if (!options[index]?.metric_changes?.some((m) => m.path === path && Number.isFinite(m.after))) missingFan(id);
      }
    }
  }
  // A comparison contains only changes. Check the base when this worker has
  // never seen the engine follow a food batch or solve a fan, sharing one run.
  const requested = changes && observedFan ? [] : Object.keys(hoods).filter(id => hoods[id]?.exhaust_fan);
  const needRecipe = recipe && (!changes || !observedRecipe);
  if (!requested.length && !needRecipe) return skipped;
  const base = JSON.parse(changes ? baseReport ?? (await kitchenRun(request)).json : report);
  if (needRecipe) {
    const ids = Object.keys(recipe.batches ?? {});
    if (!ids.length || !ids.every(id => base.recipe?.batches?.some(b =>
      b.batch_id === id && Number.isFinite(b.served?.weight_kg)))) missingRecipe();
    observedRecipe = true;
  }
  const rows = base.ventilation?.hoods ?? [];
  for (const id of requested) {
    if (!rows.some((row) => row.hood_id === id && Number.isFinite(row.exhaust_fan?.electrical_power_w))) missingFan(id);
  }
  if (requested.length) observedFan = true;
  return skipped;
}

async function solve({ data }) {
  const { id, changes } = data;
  try {
    const t = performance.now();
    if (data.task && kitchenRun === localRun) {
      let crewRequest, roomRequest;
      if (data.task === "crew") {
        const input = JSON.parse(data.request);
        // Spatial takes the roster from rush.cooks. The two references are
        // the only missing inputs in a standalone ticket request.
        if (input?.operation?.rush && !Object.hasOwn(input.operation, "crew")) {
          if (!data.tickets || !data.routes) throw new Error("Select both the rush tickets CSV and menu routes JSON to plan crew movement.");
          input.operation.crew = { tickets: data.tickets.name, routes: data.routes.name };
          crewRequest = JSON.stringify(input);
        }
      } else if (data.task === "coldwatch") {
        const input = JSON.parse(data.request);
        const climate = input?.operation?.cold_rooms?.climate;
        if (typeof climate?.csv === "string") {
          const name = climate.csv.split(/[\\/]/).at(-1);
          if (!data.climate?.text || data.climate.name !== name)
            throw new Error(`Select the climate CSV named ${name} in the request.`);
          // The original reference can be relative to a different study.
          // Send just the selected contents and a fixed, local filename.
          climate.csv = "climate.csv";
          roomRequest = JSON.stringify(input);
        } else if (data.climate) throw new Error("This request has no climate CSV reference. Clear the climate file.");
      }
      const result = await localRun(roomRequest ?? crewRequest ?? data.request, changes, data);
      if (crewRequest) result.crewRequest = crewRequest;
      if (roomRequest) result.roomRequest = roomRequest;
      self.postMessage({ type: "result", id, kind: data.task, ...result, ms: performance.now() - t });
      return;
    }
    const completed = applianceFile(data.request);
    const request = completed?.request ?? data.request;
    const w = kitchenRun === localRun ? await localRun(request, changes, data)
      : changes ? await kitchenWhatIf(request, changes) : await kitchenRun(request);
    if (w.partial) {
      self.postMessage({ type: "result", id, kind: "partial", json: w.json, folder: w.folder, ms: performance.now() - t });
      return;
    }
    if (changes) {
      const { json, html, folder, cases } = w;
      w.free?.();
      const skipped = await checkResults(request, json, changes, cases?.[0].json);
      const inputs = kitchenRun === localRun ? { request, changes } : undefined;
      self.postMessage({ type: "result", id, kind: "whatif", json, html, folder, cases, inputs, completed, skipped, ms: performance.now() - t });
    } else {
      let { json, folder } = w;
      const skipped = await checkResults(request, json);
      // Like kitchen_run_cli, keep the placement note with the saved report.
      // Preserve the original engine bytes for all explicit requests.
      if (completed?.assumed.length) {
        const { assembly_blake3, assembly_id, ...rest } = JSON.parse(json);
        json = JSON.stringify({ assembly_blake3, assembly_id, assumed: completed.assumed, ...rest });
      }
      self.postMessage({ type: "result", id, kind: "run", json, folder, completed, skipped, ms: performance.now() - t });
    }
  } catch (e) {
    self.postMessage({ type: "error", id, error: String((e && e.message) || e) });
  }
}
