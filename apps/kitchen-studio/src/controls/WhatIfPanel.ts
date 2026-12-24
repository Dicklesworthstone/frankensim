import { type ExemplarSlug } from "../sim/KitchenSpecs.ts";
import { type CanonicalParamKey, type ParamBus } from "../sim/ParamBus.ts";
import { type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { type StudioWasmAdapter } from "../sim/StudioWasmBridge.ts";
import {
  CLIMATE_PRESETS,
  COMPARISON_PRESETS,
  computeComparisonDiff,
  getClimateSpec,
  type ComparisonDiffReport,
  type ComparisonPresetId,
} from "./ComparisonEngine.ts";
import { buildCanonicalWhatIfFsim, runNativeStudioLoopback } from "./NativeLoopbackClient.ts";
import { type WalkInSurrogateResult } from "./SurrogatePackEvaluator.ts";

function describeWalkInLoad(sur: WalkInSurrogateResult): string {
  const q = sur.wave;
  if (!q) return sur.escalate_reason ?? "Estimate unavailable";
  return [
    `${q.hot_pans_count} pans × ${q.pan_depth_tenths_in / 10}″ at ${q.prechill_temp_decidegf / 10}°F`,
    `Door ${q.door_open_min_per_hr} min/h · ${q.evap_capacity_btu_hr} Btu/h`,
    sur.stage1_135_to_70_min === null ? "" : `135→70°F ${sur.stage1_135_to_70_min} min`,
    sur.stage2_70_to_41_min === null ? "" : `70→41°F ${sur.stage2_70_to_41_min} min`,
    sur.escalate_reason,
  ].filter(Boolean).join(" · ");
}

/**
 * Interactive What-If Scenario Customizer & Split-Screen Diff Comparison Panel (`KM10.9`).
 *
 * Strictly registry-driven over `ParamBus` (Mode P Law 8 — one source of truth):
 * - Fuel Swap (`Gas` <-> `Induction`)
 * - Climate & Altitude Presets (`Sea Level 75°F`, `Denver 5,280 ft`, `Phoenix 115°F`)
 * - Hood CFM / MUA Cross-Draft, Crew Headcount, Pan Depth (`2"` vs `4"`), Half Load, Hot Pans
 * - Conditional walk-in estimates for one load, including unavailable cooling stages
 * - Native Loopback check (`serve-native-kitchen.mjs`)
 * - Synchronized Side-by-Side Split-Screen Comparison Mode with exact quantitative deltas.
 */

export interface WhatIfPanelCallbacks {
  readonly onParamUpdated: () => void;
  readonly onCompareModeChanged?: (enabled: boolean) => void;
  readonly getWasmAdapter?: () => StudioWasmAdapter | null;
}

export class WhatIfPanel {
  private readonly paramBus: ParamBus;
  private readonly cb: WhatIfPanelCallbacks;
  private readonly cleanup: (() => void)[];

  readonly whatIfDrawer: HTMLElement;
  readonly compareOverlay: HTMLElement;

  private activeExemplar: ExemplarSlug;
  private activeComparisonPreset: ComparisonPresetId;
  private compareVisible: boolean;
  private lastComparisonReport: ComparisonDiffReport | null;
  private lastComparisonKey: string;
  private lastSnapshot: StudioFrameSnapshot | null;
  private validation: symbol | null = null;

  private readonly fuelBtns: Map<number, HTMLButtonElement>;
  private readonly climateBtns: Map<number, HTMLButtonElement>;
  private readonly depthBtns: Map<number, HTMLButtonElement>;
  private staggerBtn!: HTMLButtonElement;
  private climateMetricsEl!: HTMLElement;
  private surrogateBannerEl!: HTMLElement;
  private loopbackStatusEl!: HTMLElement;
  private compareBodyEl!: HTMLElement;
  private readonly comparePresetBtns: Map<ComparisonPresetId, HTMLButtonElement>;
  private readonly sliders: Map<CanonicalParamKey, { input: HTMLInputElement; readout: HTMLSpanElement; unit: string }>;

  constructor(paramBus: ParamBus, initialExemplar: ExemplarSlug, cb: WhatIfPanelCallbacks) {
    this.paramBus = paramBus;
    this.cb = cb;
    this.activeExemplar = initialExemplar;
    this.activeComparisonPreset = "walkin_btu_wall";
    this.compareVisible = false;
    this.lastComparisonReport = null;
    this.lastComparisonKey = "";
    this.lastSnapshot = null;
    this.cleanup = [];
    this.fuelBtns = new Map();
    this.climateBtns = new Map();
    this.depthBtns = new Map();
    this.comparePresetBtns = new Map();
    this.sliders = new Map();

    this.whatIfDrawer = document.createElement("div");
    this.whatIfDrawer.className = "whatif-drawer";
    this.whatIfDrawer.setAttribute("data-testid", "whatif-drawer");
    this.whatIfDrawer.hidden = true;

    this.compareOverlay = document.createElement("section");
    this.compareOverlay.className = "glass-card compare-panel hud-collapsible";
    this.compareOverlay.setAttribute("data-testid", "compare-panel");
    this.compareOverlay.setAttribute("aria-label", "Side-by-Side Trajectory Comparison");
    this.compareOverlay.hidden = true;

    this.buildWhatIfDom();
    this.cleanup.push(this.paramBus.subscribe(() => { this.validation = null; }));
    this.buildCompareDom();
    this.syncControlsFromBus();
  }

  private listen<K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    fn: (ev: HTMLElementEventMap[K]) => void,
  ): void {
    el.addEventListener(type, fn);
    this.cleanup.push(() => el.removeEventListener(type, fn));
  }

  setExemplar(slug: ExemplarSlug): void {
    this.validation = null;
    this.activeExemplar = slug;
    this.lastComparisonKey = "";
    this.syncControlsFromBus();
    if (this.compareVisible && this.lastSnapshot) {
      this.updateFromSnapshot(this.lastSnapshot);
    }
  }

  setWhatIfOpen(open: boolean): void {
    this.whatIfDrawer.hidden = !open;
    if (open) {
      this.syncControlsFromBus();
    }
  }

  isWhatIfOpen(): boolean {
    return !this.whatIfDrawer.hidden;
  }

  setCompareMode(enabled: boolean, preset?: ComparisonPresetId): void {
    this.compareVisible = enabled;
    if (preset) {
      this.activeComparisonPreset = preset;
    }
    this.compareOverlay.hidden = !enabled;
    for (const [id, btn] of this.comparePresetBtns) {
      btn.setAttribute("aria-pressed", id === this.activeComparisonPreset ? "true" : "false");
    }
    this.cb.onCompareModeChanged?.(enabled);
  }

  isCompareMode(): boolean {
    return this.compareVisible;
  }

  getComparisonReport(): ComparisonDiffReport | null {
    return this.lastComparisonReport;
  }

  syncControlsFromBus(): void {
    const fuel = Math.round(this.paramBus.get("fuel_mode"));
    for (const [k, b] of this.fuelBtns) {
      b.setAttribute("aria-pressed", k === fuel ? "true" : "false");
    }
    const clim = Math.round(this.paramBus.get("climate_preset"));
    for (const [k, b] of this.climateBtns) {
      b.setAttribute("aria-pressed", k === clim ? "true" : "false");
    }
    const depth = Math.round(this.paramBus.get("pan_depth_in"));
    for (const [k, b] of this.depthBtns) {
      b.setAttribute("aria-pressed", k === depth ? "true" : "false");
    }
    const stag = this.paramBus.get("walkin_stagger_mode") >= 0.5;
    this.staggerBtn.setAttribute("aria-pressed", stag ? "true" : "false");
    this.staggerBtn.textContent = stag ? "Half the pans (round up)" : "All pans";

    for (const [key, slot] of this.sliders) {
      const v = this.paramBus.get(key);
      slot.input.value = String(v);
      slot.readout.textContent = `${v} ${slot.unit}`;
    }

    const cSpec = getClimateSpec(clim);
    const snap = this.lastSnapshot;
    const tBoil = snap?.plume.boiling_point_c ?? cSpec.boilingPointC;
    const rho = snap?.plume.air_density_kg_m3 ?? cSpec.airDensityKgM3;
    const ice = snap?.plume.ice_harvest_derate ?? cSpec.iceHarvestDerate;
    const r744Cop = snap?.plume.r744_cop ?? cSpec.r744Cop;
    const co2Tag = snap?.plume.r744_is_supercritical
      ? ` [Transcritical ${(snap.plume.r744_p_high_bar ?? 80).toFixed(0)} bar]`
      : "";
    this.climateMetricsEl.textContent =
      `P_atm ${cSpec.pressureKpa.toFixed(1)} kPa · T_boil ${tBoil.toFixed(1)}°C · ρ ${rho.toFixed(3)} kg/m³ · Ice ×${ice.toFixed(2)} · R-744 COP ${r744Cop.toFixed(2)}${co2Tag}`;
  }

  updateFromSnapshot(snap: StudioFrameSnapshot): void {
    this.lastSnapshot = snap;
    this.activeExemplar = snap.exemplar_slug;
    const clim = Math.round(this.paramBus.get("climate_preset"));
    const cSpec = getClimateSpec(clim);
    const tBoil = snap.plume.boiling_point_c ?? cSpec.boilingPointC;
    const rho = snap.plume.air_density_kg_m3 ?? cSpec.airDensityKgM3;
    const ice = snap.plume.ice_harvest_derate ?? cSpec.iceHarvestDerate;
    const r744Cop = snap.plume.r744_cop ?? cSpec.r744Cop;
    const co2Tag = snap.plume.r744_is_supercritical
      ? ` [Transcritical ${(snap.plume.r744_p_high_bar ?? 80).toFixed(0)} bar]`
      : "";
    this.climateMetricsEl.textContent =
      `P_atm ${cSpec.pressureKpa.toFixed(1)} kPa · T_boil ${tBoil.toFixed(1)}°C · ρ ${rho.toFixed(3)} kg/m³ · Ice ×${ice.toFixed(2)} · R-744 COP ${r744Cop.toFixed(2)}${co2Tag}`;

    if (!this.validation) {
      if (snap.origin.wasmExportVerified && snap.plume.state_digest_hex) {
        this.loopbackStatusEl.textContent =
          `Origin: Core Solve [WASM] · 21 crates · BLAKE3 ${snap.plume.state_digest_hex.slice(0, 12)}…`;
      } else {
        this.loopbackStatusEl.textContent = `Origin: ${snap.origin.badge} (local loopback idle)`;
      }
    }

    const sur = snap.surrogate;
    if (!sur?.wave || sur.peak_box_air_decidegf === null) {
      this.surrogateBannerEl.className = "surrogate-banner surrogate-banner--escalate";
      this.surrogateBannerEl.setAttribute("data-status", "escalate");
      this.surrogateBannerEl.textContent = `Estimate unavailable. ${sur?.escalate_reason ?? "No walk-in inputs."}`;
    } else {
      const width = sur.half_width_box_air_decidegf;
      const peak = `${(sur.peak_box_air_decidegf / 10).toFixed(1)}°F`;
      this.surrogateBannerEl.className = sur.decision === "partial" ? "surrogate-banner surrogate-banner--warn" : "surrogate-banner";
      this.surrogateBannerEl.setAttribute("data-status", sur.decision);
      this.surrogateBannerEl.textContent = [
        width === null ? `Illustrative peak ${peak}` : `Estimated peak ${peak} ±${width / 10}°F`,
        describeWalkInLoad(sur),
        width === null ? "One load only." : "24 Nov 2026 reference. Band calibrated for one random load.",
        "No schedule or safety verdict.",
      ].join(" · ");
    }

    if (this.compareVisible) {
      const busSnap = this.paramBus.snapshot();
      const adapter = this.cb.getWasmAdapter?.() ?? null;
      const compareKey = `${this.activeExemplar}|${this.activeComparisonPreset}|${adapter?.isReady() ? 1 : 0}|${JSON.stringify(busSnap)}|${Math.floor(snap.sim_time_sec)}`;
      if (compareKey !== this.lastComparisonKey) {
        this.lastComparisonKey = compareKey;
        const report = computeComparisonDiff(
          this.activeExemplar,
          this.activeComparisonPreset,
          busSnap,
          snap.sim_time_sec,
          snap.tick_index,
          adapter,
        );
        this.lastComparisonReport = report;
        this.renderComparisonBody(report);
      }
    }
  }

  private buildWhatIfDom(): void {
    // Row 1: Fuel Swap (Gas <-> Induction) + Pan Depth + Half Load
    const row1 = document.createElement("div");
    row1.className = "whatif-row";

    const fuelGroup = document.createElement("div");
    fuelGroup.className = "whatif-group";
    const fuelLbl = document.createElement("span");
    fuelLbl.className = "kpi-label";
    fuelLbl.textContent = "Fuel Swap";
    const fuelRow = document.createElement("div");
    fuelRow.className = "whatif-btn-row";
    for (const [val, text, tid] of [
      [0, "Gas Suite", "fuel-gas"],
      [1, "Induction", "fuel-induction"],
    ] as const) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("data-testid", tid);
      btn.textContent = text;
      this.listen(btn, "click", () => {
        this.paramBus.set("fuel_mode", val);
        this.syncControlsFromBus();
        this.cb.onParamUpdated();
      });
      this.fuelBtns.set(val, btn);
      fuelRow.appendChild(btn);
    }
    fuelGroup.append(fuelLbl, fuelRow);

    const panGroup = document.createElement("div");
    panGroup.className = "whatif-group";
    const panLbl = document.createElement("span");
    panLbl.className = "kpi-label";
    panLbl.textContent = "Hotel Pan Depth & Walk-In Schedule";
    const panRow = document.createElement("div");
    panRow.className = "whatif-btn-row";
    for (const [val, text, tid] of [
      [2, '2" Shallow', "pan-depth-2"],
      [4, '4" Deep', "pan-depth-4"],
    ] as const) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("data-testid", tid);
      btn.textContent = text;
      this.listen(btn, "click", () => {
        this.paramBus.set("pan_depth_in", val);
        this.syncControlsFromBus();
        this.cb.onParamUpdated();
      });
      this.depthBtns.set(val, btn);
      panRow.appendChild(btn);
    }
    this.staggerBtn = document.createElement("button");
    this.staggerBtn.type = "button";
    this.staggerBtn.className = "btn-chip btn-chip--verdigris";
    this.staggerBtn.setAttribute("data-testid", "stagger-toggle");
    this.staggerBtn.textContent = "All pans";
    this.listen(this.staggerBtn, "click", () => {
      const next = this.paramBus.get("walkin_stagger_mode") >= 0.5 ? 0 : 1;
      this.paramBus.set("walkin_stagger_mode", next);
      this.syncControlsFromBus();
      this.cb.onParamUpdated();
    });
    panRow.appendChild(this.staggerBtn);
    panGroup.append(panLbl, panRow);

    row1.append(fuelGroup, panGroup);

    // Row 2: Climate & Altitude Presets
    const climateGroup = document.createElement("div");
    climateGroup.className = "whatif-group";
    const climLbl = document.createElement("span");
    climLbl.className = "kpi-label";
    climLbl.textContent = "Climate & Altitude Preset";
    const climRow = document.createElement("div");
    climRow.className = "whatif-btn-row";
    for (const preset of CLIMATE_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("data-testid", `climate-${preset.presetId}`);
      btn.textContent = preset.label;
      this.listen(btn, "click", () => {
        this.paramBus.set("climate_preset", preset.presetId);
        this.paramBus.set("ambient_temp_c", preset.ambientC);
        this.syncControlsFromBus();
        this.cb.onParamUpdated();
      });
      this.climateBtns.set(preset.presetId, btn);
      climRow.appendChild(btn);
    }
    this.climateMetricsEl = document.createElement("div");
    this.climateMetricsEl.className = "mono-readout climate-metrics";
    this.climateMetricsEl.setAttribute("data-testid", "climate-metrics");
    climateGroup.append(climLbl, climRow, this.climateMetricsEl);

    // Row 3: Key What-If Sliders (MUA Cross-Draft, Crew Headcount, Hot Walk-In Pans, Hood CFM)
    const sliderGrid = document.createElement("div");
    sliderGrid.className = "whatif-sliders";
    const sliderDefs: readonly [CanonicalParamKey, string][] = [
      ["mua_crossdraft_pct", "MUA Cross-Draft"],
      ["crew_headcount", "Crew Headcount"],
      ["walkin_hot_pans", "Walk-In Hot Pans"],
      ["hood_cfm", "Hood Exhaust CFM"],
    ];
    for (const [key, label] of sliderDefs) {
      const spec = this.paramBus.getSpec(key)!;
      const field = document.createElement("label");
      field.className = "param-field";
      const head = document.createElement("div");
      head.className = "param-field-head";
      const lbl = document.createElement("span");
      lbl.textContent = label;
      const readout = document.createElement("span");
      readout.className = "mono-readout";
      head.append(lbl, readout);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.min = String(spec.min);
      inp.max = String(spec.max);
      inp.step = String(spec.step);
      inp.setAttribute("data-whatif-param", key);
      this.listen(inp, "input", () => {
        const v = Number(inp.value);
        this.paramBus.set(key, v);
        readout.textContent = `${v} ${spec.unit}`;
        this.cb.onParamUpdated();
      });
      this.sliders.set(key, { input: inp, readout, unit: spec.unit });
      field.append(head, inp);
      sliderGrid.appendChild(field);
    }

    // Row 4: walk-in estimate or why there is none + Native Loopback Action
    this.surrogateBannerEl = document.createElement("div");
    this.surrogateBannerEl.className = "surrogate-banner surrogate-banner--ok";
    this.surrogateBannerEl.setAttribute("data-testid", "surrogate-banner");
    this.surrogateBannerEl.textContent = "Waiting for walk-in inputs.";

    const nativeRow = document.createElement("div");
    nativeRow.className = "whatif-native-row";
    const nativeBtn = document.createElement("button");
    nativeBtn.type = "button";
    nativeBtn.className = "btn";
    nativeBtn.setAttribute("data-testid", "native-loopback-btn");
    nativeBtn.textContent = "Validate cookline project";
    const download = document.createElement("a");
    download.className = "btn";
    download.href = "#";
    download.textContent = "Download .fsim";
    download.title = "Cookline thermal study with illustrative geometry and material references";
    this.listen(download, "click", () => {
      const source = buildCanonicalWhatIfFsim(this.activeExemplar, this.paramBus.snapshot());
      download.download = `${this.activeExemplar}-cookline.fsim`;
      download.href = `data:text/plain;charset=utf-8,${encodeURIComponent(source)}`;
    });
    this.loopbackStatusEl = document.createElement("span");
    this.loopbackStatusEl.className = "mono-readout";
    this.loopbackStatusEl.setAttribute("data-testid", "native-loopback-status");
    this.loopbackStatusEl.textContent = "Origin: Page Model [Not Validated] (local loopback idle)";
    this.listen(nativeBtn, "click", () => {
      const request = Symbol();
      this.validation = request;
      nativeBtn.disabled = true;
      this.loopbackStatusEl.textContent = "Checking the local validator…";
      const activeBadge = this.lastSnapshot?.origin.badge ?? "Page Model [Not Validated]";
      void runNativeStudioLoopback(this.activeExemplar, this.paramBus.snapshot(), "", activeBadge).then((res) => {
        if (this.validation === request) this.loopbackStatusEl.textContent = res.summary;
      }).finally(() => { nativeBtn.disabled = false; });
    });
    nativeRow.append(nativeBtn, download, this.loopbackStatusEl);

    this.whatIfDrawer.append(row1, climateGroup, sliderGrid, this.surrogateBannerEl, nativeRow);
  }

  private buildCompareDom(): void {
    const head = document.createElement("div");
    head.className = "compare-head";
    const title = document.createElement("span");
    title.className = "kpi-label";
    title.textContent = "Split-Screen / Diff Trajectory Comparison";
    const presetRow = document.createElement("div");
    presetRow.className = "whatif-btn-row";
    for (const p of COMPARISON_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("data-compare-preset", p.id);
      btn.setAttribute("aria-pressed", p.id === this.activeComparisonPreset ? "true" : "false");
      btn.textContent = p.label;
      this.listen(btn, "click", () => {
        this.setCompareMode(true, p.id);
        this.cb.onParamUpdated();
      });
      this.comparePresetBtns.set(p.id, btn);
      presetRow.appendChild(btn);
    }
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "btn";
    closeBtn.setAttribute("data-testid", "compare-close-btn");
    closeBtn.textContent = "×";
    this.listen(closeBtn, "click", () => this.setCompareMode(false));

    head.append(title, presetRow, closeBtn);

    this.compareBodyEl = document.createElement("div");
    this.compareBodyEl.className = "compare-body";
    this.compareBodyEl.setAttribute("data-testid", "compare-body");
    this.compareOverlay.append(head, this.compareBodyEl);
  }

  private renderComparisonBody(r: ComparisonDiffReport): void {
    const fmtDelta = (val: number, unit: string): string => `${val >= 0 ? "+" : ""}${val.toFixed(1)} ${unit}`;
    const mkSide = (side: ComparisonDiffReport["baseline"], testId: string): HTMLElement => {
      const card = document.createElement("div");
      card.className = "compare-side";
      card.setAttribute("data-testid", testId);
      const h = document.createElement("div");
      h.className = "compare-side-head";
      const lbl = document.createElement("span");
      lbl.textContent = side.label;
      const badge = document.createElement("span");
      badge.className = "compare-badge";
      badge.textContent = side.badge;
      h.append(lbl, badge);

      const load = document.createElement("div");
      load.className = "climate-metrics";
      load.textContent = "wave" in side.surrogate
        ? describeWalkInLoad(side.surrogate)
        : side.surrogate.escalate_reason ?? "Estimate unavailable";

      const grid = document.createElement("div");
      grid.className = "compare-metrics";
      for (const [k, v] of [
        ["Peak Walk-In", side.peakWalkinF === null ? "Unavailable" : `${side.peakWalkinF.toFixed(1)}°F`],
        ["RTU Cooling", `${side.rtuCoolingKw.toFixed(1)} kW`],
        ["15-min Demand", `${side.peakDemand15MinKw.toFixed(1)} kW`],
        ["Aisle Wait", `${side.aisleWaitSec.toFixed(1)} s`],
        ["Upper WBGT", `${side.upperWbgtC.toFixed(1)}°C`],
        ["Hood η_cap", `${side.captureEfficiencyPct.toFixed(0)}%`],
      ] as const) {
        const cell = document.createElement("div");
        cell.className = "compare-cell";
        const ke = document.createElement("span");
        ke.className = "kpi-label";
        ke.textContent = k;
        const ve = document.createElement("span");
        ve.className = "mono-readout";
        ve.textContent = v;
        cell.append(ke, ve);
        grid.appendChild(cell);
      }
      card.append(h, load, grid);
      return card;
    };

    const deltaStrip = document.createElement("div");
    deltaStrip.className = "compare-deltas";
    deltaStrip.setAttribute("data-testid", "compare-deltas");
    for (const [k, v, unit] of [
      ["Δ Peak Walk-In", r.deltaPeakWalkinF, "°F"],
      ["Δ RTU Cooling", r.deltaRtuCoolingKw, "kW"],
      ["Δ 15-min Peak kW", r.deltaPeakDemand15MinKw, "kW"],
      ["Δ Aisle Wait", r.deltaAisleWaitSec, "s"],
      ["Δ Upper WBGT", r.deltaUpperWbgtC, "°C"],
    ] as const) {
      const chip = document.createElement("div");
      chip.className = "delta-chip";
      if (v !== null) chip.classList.add(v <= 0 ? "delta-chip--good" : "delta-chip--warn");
      chip.textContent = `${k}: ${v === null ? "Unavailable" : fmtDelta(v, unit)}`;
      deltaStrip.appendChild(chip);
    }

    const cols = document.createElement("div");
    cols.className = "compare-cols";
    cols.append(mkSide(r.baseline, "compare-baseline"), mkSide(r.candidate, "compare-candidate"));

    const scope = document.createElement("div");
    scope.className = "surrogate-banner";
    scope.textContent = r.presetId === "walkin_btu_wall"
      ? `${r.title} No schedule or safety verdict.`
      : "Each walk-in estimate covers one isolated load. No schedule or safety verdict.";
    this.compareBodyEl.replaceChildren(scope, cols, deltaStrip);
  }

  dispose(): void {
    for (const off of this.cleanup) off();
    this.cleanup.length = 0;
  }
}
