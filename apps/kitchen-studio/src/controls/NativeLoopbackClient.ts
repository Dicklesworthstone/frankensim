import { findOemBrandLeak, type ExemplarSlug } from "../sim/KitchenSpecs.ts";
import { type CanonicalParamKey } from "../sim/ParamBus.ts";

/**
 * Local Native Loopback Client (`KM10.9` <-> `KM8.3 tools/serve-native-kitchen.mjs`).
 *
 * Connects cleanly to the local `frankensim` loopback companion when requested by the
 * operator, enforcing Law V-L16 zero-OEM checks before any POST and returning honest
 * availability telemetry (never auto-probing cross-origin ports on boot so E2E stays
 * 0-console-error clean).
 */

export interface NativeLoopbackResponse {
  readonly ok: boolean;
  readonly mode: "native_verified" | "unavailable" | "refused";
  readonly status: number;
  readonly summary: string;
  readonly receiptJson: string;
}

/** Generate a valid canonical single-line `fs-ir` `.fsim` project reflecting current What-If parameters. */
export function buildCanonicalWhatIfFsim(
  slug: ExemplarSlug,
  params: Readonly<Record<CanonicalParamKey, number>>,
): string {
  const isInduction = params.fuel_mode >= 0.5;
  const firingW = Math.round((isInduction ? 18500 : 38500) * (params.burner_firing_pct / 100));
  const ambK = (params.ambient_temp_c + 273.15).toFixed(2);
  const pressurePa = params.climate_preset === 1 ? "83500.0" : params.climate_preset === 2 ? "97600.0" : "101325.0";

  return `(fsim-project :version 9 (metadata :name "kitchen-studio-${slug}" :created "2026-11-23" :context-of-use "Commercial kitchen What-If screen (PreOperationalDesignScreen/NoRegulatoryCertification)" :intended-decision "Evaluate cookline fuel, hood capture, and climate load" :decision-gate "scoping-estimate" :consequence "advisory") (versions :schema 9 :constellation "0000000000000000000000000000000000000000000000000000000000000000" :workspace "1111111111111111111111111111111111111111") (seeds :root 0x741083) (budgets :solve-time 30.0s :memory-bytes 67108864 :accuracy-rel 0.01) (capabilities "thermal.conduction-solve") (units :storage "si-base" :display "engineering") (geometry (artifact :role "cookline" :format "stl" :source-hash "a0cb3d5835b363b6" :parser "0.0.1")) (assignments (assign :artifact "cookline" :target "hot_deck" :length-unit "m" :selector (half-space :normal (vec3 1.0 0.0 0.0) :offset 1.0 :side at-most :tolerance 0.0) :allow-overlap false)) (assembly (assembly-decl :name "kitchen_assembly" :display "Commercial Kitchen Assembly") (part :parent "kitchen_assembly" :name "cookline" :display "Generic Commercial Cookline") (region :parent "cookline" :name "hot_deck" :display "Cooking Surface Deck")) (materials (binding :region "hot_deck" :card "2117f2e3d70c07676e8776654aee88a45d4a36cc42852f17bdbb20672609b48e" :state "SS304/commercial rev 0" :temp-lo 273.15K :temp-hi 623.15K :source "kitchen-studio-km10-9")) (interface-cards) (power (dissipation :region "hot_deck" :watts ${firingW}.0kg·m^2·s^-3 :duty 1.0)) (cooling (fans) (vents) (leakage :watts 0.0kg·m^2·s^-3) (conduction :adiabatic-remainder false :regions (regions (region :name "hot_deck" :seed (vec3 0.01m 0.01m 0.004m))) :boundaries (boundaries (convection :target "hot_deck" :coefficient 18.0kg·s^-3·K^-1 :reference-temperature ${ambK}K)))) (envelope :ambient-lo 291.15K :ambient-hi 321.15K :pressure ${pressurePa}kg·m^-1·s^-2) (requirements (t-limit :qoi "temperature-max" :class "surface" :region "hot_deck" :direction "at-most" :limit 593.15K :margin 10.0K :source-kind "user-declaration" :source-document "kitchen-studio-km10-9" :source-version "1" :source-locator "cookline-limit" :safety-factor 1.0 :safety-source-kind "user-declaration" :safety-source-document "kitchen-studio-km10-9" :safety-source-version "1" :safety-source-locator "factor" :severity "reliability-derating")) (solver :fidelity "auto" :tolerance-rel 1e-6) (outputs (qoi :name "temperature-max" :kind "scalar")))`;
}

export async function runNativeStudioLoopback(
  slug: ExemplarSlug,
  params: Readonly<Record<CanonicalParamKey, number>>,
  endpointBase = "",
  activeOriginLabel = "Certified Surrogate [Reduced Rung]",
): Promise<NativeLoopbackResponse> {
  const fsimSource = buildCanonicalWhatIfFsim(slug, params);
  const leak = findOemBrandLeak(fsimSource);
  if (leak !== null) {
    return {
      ok: false,
      mode: "refused",
      status: 422,
      summary: `Refused under Law V-L16: OEM token "${leak}" detected.`,
      receiptJson: JSON.stringify({ status: "refused", code: "LAW_V_L16_OEM_LEAK", token: leak }),
    };
  }
  try {
    const statusRes = await fetch(`${endpointBase}/api/status`);
    if (!statusRes.ok) {
      return {
        ok: false,
        mode: "unavailable",
        status: statusRes.status,
        summary: "Native loopback not running (launch `node apps/kitchen-lab/tools/serve-native-kitchen.mjs` for live native solve).",
        receiptJson: JSON.stringify({ status: "offline" }),
      };
    }
    const statusBody = (await statusRes.json()) as { native_binary_available?: boolean };
    if (!statusBody.native_binary_available) {
      return {
        ok: false,
        mode: "unavailable",
        status: 503,
        summary: "Loopback server reachable, but native frankensim binary is not compiled yet.",
        receiptJson: JSON.stringify(statusBody),
      };
    }
    const runRes = await fetch(`${endpointBase}/api/run-fsim`, {
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8" },
      body: fsimSource,
    });
    const text = await runRes.text();
    if (runRes.ok) {
      return {
        ok: true,
        mode: "native_verified",
        status: runRes.status,
        summary: "Native frankensim binary verified .fsim conservation admission receipt.",
        receiptJson: text,
      };
    }
    return {
      ok: false,
      mode: "refused",
      status: runRes.status,
      summary: `Native frankensim refused .fsim input (HTTP ${runRes.status}).`,
      receiptJson: text,
    };
  } catch {
    return {
      ok: false,
      mode: "unavailable",
      status: 0,
      summary: `Native loopback companion offline — continuing with ${activeOriginLabel}.`,
      receiptJson: JSON.stringify({ status: "offline" }),
    };
  }
}
