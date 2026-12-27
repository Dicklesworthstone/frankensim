import { EXEMPLARS } from "./exemplars";
import type { KitchenBillingRuntime } from "./wasmBridge";

// The fleet's instant heat loads cannot price a month. Use the native day
// schedules and let kitchen-whatif change just the demand charge.
export function compareDemand(engine: KitchenBillingRuntime, request: string, rate: number) {
  if (!Number.isFinite(rate) || rate < 0) throw new Error("Enter a nonnegative demand charge.");
  const changes = JSON.stringify({
    schema: "frankensim.kitchen_changes.v1",
    objective: { metric: "bill.month.total_cost" },
    options: [{
      name: `Demand charge of ${rate} USD per kW`,
      ops: [{ op: "set_operation", patch: { tariff: { demand_per_kw_month: rate } } }],
    }],
  });
  const base = JSON.parse(engine.runKitchenScreen(request));
  const { json, html } = engine.runKitchenWhatIf(request, changes);
  const result = JSON.parse(json);
  const cost = result.options?.[0]?.objective;
  const originalRate = JSON.parse(request).operation.tariff.demand_per_kw_month;
  const peak = base.bill?.month?.peak_15min_kw;
  if (base.bill?.currency !== "USD" || base.assembly_id !== result.assembly_id ||
      base.bill.month?.total_cost !== cost?.before || result.objective?.metric !== "bill.month.total_cost" ||
      ![peak, originalRate, cost?.before, cost?.after, cost?.delta].every(Number.isFinite)) {
    throw new Error("No comparable monthly bill.");
  }
  return { originalRate, peak, before: cost.before, after: cost.after, delta: cost.delta, flags: base.flags.length, changes, html };
}

export function initFleetBills(ready: Promise<KitchenBillingRuntime>): void {
  const panel = document.querySelector<HTMLElement>("#fleet-bills");
  if (!panel) return;
  const form = panel.querySelector("form")!;
  const charge = form.querySelector("input")!;
  const submit = form.querySelector("button")!;
  const status = form.querySelector<HTMLElement>("[role=status]")!;
  const table = panel.querySelector<HTMLElement>("[data-bills]")!;
  const body = table.querySelector("tbody")!;
  const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 3 });
  let requests: Record<string, string> | undefined;
  // A private preview can serve the standalone Lab beside this page. The
  // fragment holds a short-lived same-origin object URL, never the tariff.
  const localLab = location.hostname === "127.0.0.1" && new URLSearchParams(location.search).has("local-lab");
  const transfers: string[] = [];
  function clear() {
    for (const url of transfers.splice(0)) URL.revokeObjectURL(url);
    body.replaceChildren();
    table.hidden = true;
    status.textContent = "";
  }
  charge.addEventListener("input", clear);
  form.onsubmit = async (event) => {
    event.preventDefault();
    clear();
    const rate = charge.valueAsNumber;
    status.textContent = "Calculating five bills…";
    submit.disabled = true;
    try {
      const engine = await ready;
      if (!requests) {
        const response = await fetch(import.meta.env.BASE_URL + "kitchen-assets/fleet-bills.json");
        if (!response.ok) throw new Error("Schedules unavailable");
        requests = await response.json() as Record<string, string>;
      }
      if (charge.valueAsNumber !== rate) return;
      let solved = 0;
      for (const { id, shortName } of EXEMPLARS) {
        const row = body.insertRow();
        const label = row.insertCell();
        label.className = "name";
        label.appendChild(document.createElement("b")).textContent = shortName;
        try {
          const request = requests[id];
          if (!request) throw new Error("Missing schedule");
          const r = compareDemand(engine, request, rate);
          label.appendChild(document.createElement("small")).textContent =
            `${usd.format(r.originalRate)}/kW · ${r.flags} design ${r.flags === 1 ? "flag" : "flags"}`;
          for (const [name, value] of [
            ["15-min peak", r.peak + " kW"], ["Original bill", usd.format(r.before)],
            ["New bill", usd.format(r.after)], ["Change", (r.delta > 0 ? "+" : "") + usd.format(r.delta)],
          ]) {
            const cell = row.insertCell();
            cell.className = "num";
            cell.dataset.label = name;
            cell.textContent = value;
          }
          const files = row.insertCell();
          files.className = "act";
          const links = document.createElement("div");
          links.className = "files";
          files.append(links);
          if (localLab) {
            const link = document.createElement("a");
            const url = new URL("kitchen-offline.html", location.href);
            const pair = JSON.stringify({ id, request, changes: r.changes });
            const ref = URL.createObjectURL(new Blob([pair], { type: "application/json" }));
            transfers.push(ref);
            url.hash = new URLSearchParams({ bill: ref }).toString();
            link.href = url.href;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = "Open in Lab";
            links.append(link);
          }
          for (const [title, suffix, data] of [["Report", "report.html", r.html], ["Request", "request.json", request], ["Changes", "changes.json", r.changes]]) {
            const link = document.createElement("a");
            link.textContent = title;
            link.download = id + "." + suffix;
            link.href = "data:" + (suffix.endsWith("html") ? "text/html" : "application/json") + ";charset=utf-8," + encodeURIComponent(data);
            links.append(link);
          }
          solved++;
        } catch {
          const cell = row.insertCell();
          cell.colSpan = 5;
          cell.className = "act";
          cell.textContent = "Monthly bill unavailable";
        }
      }
      table.hidden = false;
      status.textContent = `${solved} of ${EXEMPLARS.length} bills at ${rate} USD per kW per month.`;
    } catch {
      status.textContent = "The Rust engine or example schedules could not load. Reload the page to retry.";
    } finally {
      submit.disabled = false;
    }
  };
}
