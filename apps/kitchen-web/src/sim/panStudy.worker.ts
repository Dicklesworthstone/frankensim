import { loadKitchenBilling } from "./wasmBridge";

// Use the same public kitchen request as the fleet table. Cooling runs one
// isolated pan in prescribed air. Its conditions come from the selected trial.
self.onmessage = async ({ data }) => {
  try {
    const url = new URL(import.meta.env.BASE_URL + "kitchen-assets/fleet-bills.json", location.origin);
    const [engine, response] = await Promise.all([loadKitchenBilling(), fetch(url)]);
    if (!response.ok) throw new Error("Missing public schedule.");
    const base = JSON.parse((await response.json()).mall_qsr_400);
    base.operation.cooling = data;
    const request = JSON.stringify(base);
    self.postMessage({ request, report: engine.runKitchenScreen(request) });
  } catch (error) {
    self.postMessage({ error: String(error) });
  }
};
