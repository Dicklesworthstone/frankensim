/**
 * Semantic Colorized Governing Equations renderer for the Click-to-Inspect HUD.
 *
 * Mode P Law 5: Every variable inside a formula shares the exact color class as
 * its live SI explainer row below, making physical couplings scannable in seconds.
 */

export type EquationTone = "thermal" | "flow" | "power" | "geom" | "chem";

export interface EquationToken {
  readonly text: string;
  readonly tone?: EquationTone;
}

export interface EquationVariable {
  readonly symbol: string;
  readonly description: string;
  readonly liveValue: string;
  readonly tone: EquationTone;
}

export interface ColorizedEquationSpec {
  readonly heading: string;
  readonly formulaTokens: readonly EquationToken[];
  readonly variables: readonly EquationVariable[];
}

export function renderColorizedEquation(spec: ColorizedEquationSpec): HTMLElement {
  const block = document.createElement("div");
  block.className = "eq-block";

  const heading = document.createElement("div");
  heading.className = "eq-heading";
  heading.textContent = spec.heading;
  block.appendChild(heading);

  const formula = document.createElement("div");
  formula.className = "eq-formula";
  for (const tok of spec.formulaTokens) {
    const span = document.createElement("span");
    span.textContent = tok.text;
    if (tok.tone) {
      span.className = `eq-sym eq-tone-${tok.tone}`;
    }
    formula.appendChild(span);
  }
  block.appendChild(formula);

  const varsWrap = document.createElement("div");
  varsWrap.className = "eq-vars";
  for (const v of spec.variables) {
    const row = document.createElement("div");
    row.className = "eq-var-row";

    const left = document.createElement("span");
    const sym = document.createElement("span");
    sym.className = `eq-sym eq-tone-${v.tone}`;
    sym.textContent = v.symbol;
    left.appendChild(sym);
    left.appendChild(document.createTextNode(` — ${v.description}`));

    const right = document.createElement("span");
    right.className = "mono-readout";
    right.textContent = v.liveValue;

    row.append(left, right);
    varsWrap.appendChild(row);
  }
  block.appendChild(varsWrap);

  return block;
}

export function buildHoodPlumeEquation(
  convectiveKw: number,
  entrainmentKgS: number,
  exhaustCfm: number,
  etaCap: number,
): ColorizedEquationSpec {
  return {
    heading: "Heskestad Buoyant Plume & Hood Capture (ASHRAE 154)",
    formulaTokens: [
      { text: "m_p", tone: "flow" },
      { text: " = 0.071 · " },
      { text: "Q_c", tone: "power" },
      { text: "^(1/3) · z^(5/3)   |   " },
      { text: "η_cap", tone: "flow" },
      { text: " = 1 − exp(−2.35 · (" },
      { text: "m_exh", tone: "geom" },
      { text: " / " },
      { text: "m_p", tone: "flow" },
      { text: ")^1.35)" },
    ],
    variables: [
      { symbol: "Q_c", description: "Convective heat flux", liveValue: `${convectiveKw.toFixed(1)} kW`, tone: "power" },
      { symbol: "m_p", description: "Plume entrainment", liveValue: `${entrainmentKgS.toFixed(2)} kg/s`, tone: "flow" },
      { symbol: "m_exh", description: "Hood exhaust setpoint", liveValue: `${Math.round(exhaustCfm)} CFM`, tone: "geom" },
      { symbol: "η_cap", description: "Capture efficiency", liveValue: `${(etaCap * 100).toFixed(1)} %`, tone: "flow" },
    ],
  };
}

export function buildHotCookingEquation(
  surfaceTempC: number,
  coreTempC: number,
  firingKw: number,
  maillardProgress: number,
): ColorizedEquationSpec {
  return {
    heading: "Surface Conduction & Arrhenius Maillard Kinetics",
    formulaTokens: [
      { text: "k(T)", tone: "chem" },
      { text: " = k_0 · exp(−E_a / (R · " },
      { text: "T_surf", tone: "thermal" },
      { text: "))   |   " },
      { text: "P_fire", tone: "power" },
      { text: " → " },
      { text: "T_core", tone: "geom" },
    ],
    variables: [
      { symbol: "T_surf", description: "Platen / grate surface", liveValue: `${surfaceTempC.toFixed(1)} °C`, tone: "thermal" },
      { symbol: "T_core", description: "Product thermal core", liveValue: `${coreTempC.toFixed(1)} °C`, tone: "geom" },
      { symbol: "P_fire", description: "Active thermal input", liveValue: `${firingKw.toFixed(1)} kW`, tone: "power" },
      { symbol: "k(T)", description: "Maillard crust progress", liveValue: `${(maillardProgress * 100).toFixed(0)} %`, tone: "chem" },
    ],
  };
}

export function buildWalkinInfiltrationEquation(
  infiltrationW: number,
  coolerTempC: number,
  doorAngleDeg: number,
): ColorizedEquationSpec {
  return {
    heading: "Gosney-Olama Doorway Density Infiltration (NSF/ANSI 7)",
    formulaTokens: [
      { text: "Q_inf", tone: "power" },
      { text: " = 0.221 · A · ρ_i · c_p · Δ" },
      { text: "T", tone: "thermal" },
      { text: " · √(g·H·Δρ/ρ_i) · f(" },
      { text: "θ_door", tone: "geom" },
      { text: ")" },
    ],
    variables: [
      { symbol: "Q_inf", description: "Total doorway infiltration (sens + lat)", liveValue: `${Math.round(infiltrationW)} W`, tone: "power" },
      { symbol: "T", description: "Cooler interior air", liveValue: `${coolerTempC.toFixed(1)} °C`, tone: "thermal" },
      { symbol: "θ_door", description: "Instantaneous swing angle", liveValue: `${doorAngleDeg.toFixed(0)}°`, tone: "geom" },
    ],
  };
}

export function buildErgonomicClearanceEquation(
  localWbgtC: number,
  minClearMm: number,
  torsoRadiusMm: number,
): ColorizedEquationSpec {
  return {
    heading: "ISO 7243 Heat Stress & Swept-Volume Clearance",
    formulaTokens: [
      { text: "d_min", tone: "geom" },
      { text: " = min ‖x_i − OBB_j‖ − " },
      { text: "r_torso", tone: "flow" },
      { text: "   |   " },
      { text: "WBGT", tone: "thermal" },
      { text: " = 0.7·T_nw + 0.3·T_g" },
    ],
    variables: [
      { symbol: "WBGT", description: "Station wet-bulb globe", liveValue: `${localWbgtC.toFixed(1)} °C`, tone: "thermal" },
      { symbol: "d_min", description: "Minimum aisle clearance", liveValue: `${minClearMm} mm`, tone: "geom" },
      { symbol: "r_torso", description: "Anthropometric capsule", liveValue: `${torsoRadiusMm} mm`, tone: "flow" },
    ],
  };
}
