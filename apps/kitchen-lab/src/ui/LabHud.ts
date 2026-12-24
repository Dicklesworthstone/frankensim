import {
  DEFAULT_FSIM_SNIPPET,
  runNativeLoopbackFsim,
  type LabId,
  type LabOriginBadge,
  type LabSnapshot,
} from "../sim/LabBridge.ts";

/**
 * Interactive FrankenSim Kitchen Lab Workbench HUD (4 Flagship Multiphysics Labs).
 *
 * Displays:
 * - 4 Flagship Interactive Labs:
 *   1. Stovetop EM/Gas & 10-Cell ALE Searing (`fs-system`, `fs-em`, `fs-gas`, `fs-multiphase`, `fs-porous`, `fs-airflow`)
 *   2. Combi Oven & 2.45 GHz Microwave (`fs-porous` yeast/ethanol, `fs-multiphase` Colburn-Hougen, `fs-em` dielectric)
 *   3. Walk-In PR-EOS & Insulated Carrier (`fs-multiphase` R-448A/R-290/R-744, `fs-airflow` Gosney-Olama, `fs-surrogate` Q32)
 *   4. Prep Mechanics & Spatial Flow (`fs-solid` Atkins cutting + `1->8` split, `fs-mbd` 36"/48"/54" aisle falsifier)
 * - Live FrankenSim Conservation Ledger, BLAKE3 State Digest, `fs-eproc` Anytime E-Value,
 *   10-Cell ALE Depth Profile Strip, and 48 kHz `fs-modal`/`fs-aeroac`/`fs-psycho` Sound Toggle.
 */

export interface LabUiConfigState {
  stoveSource: "gas" | "electric" | "induction";
  stovePan: "cast_iron" | "tri_ply" | "stainless_304" | "aluminum" | "copper";
  stoveFat: "butter" | "canola" | "lard";
  stovePowerFrac: number;
  steakMassG: number;
  ambientPressurePa: number;
  panLiftMm: number;
  hoodCfm: number;
  crossdraftMS: number;

  ovenTempC: number;
  ovenSteamRh: number;
  ovenFanSpeed: number;
  ovenHydration: number;
  microwavePowerW: number;
  microwavePulsed: boolean;
  trayEdgeM: number;

  walkinPanCount: number;
  walkinPanDepthIn: number;
  walkinAmbientC: number;
  walkinDoorOpenFrac: number;
  walkinStripCurtain: boolean;
  walkinRefrigerant: "r448a" | "r290" | "r744";
  walkinFouling: number;
  carrierVentFraction: number;
  carrierAmbientC: number;
  carrierFoodMassKg: number;
  surrogateEnabled: boolean;

  prepFood: "raw_carrot" | "cooked_beef" | "aged_cheddar";
  prepSlicePushXi: number;
  prepBladeWearCuts: number;
  prepSplitStages: number;
  prepAisleWidthIn: number;
}

export interface LabHudCallbacks {
  readonly onSelectLab: (lab: LabId) => void;
  readonly onConfigChange: (cfg: LabUiConfigState, reset: boolean) => void;
  readonly onDeglaze: () => void;
  readonly onKnifeCut: () => void;
  readonly onToggleSurrogate: (enabled: boolean) => void;
  readonly onToggleAudio: () => boolean;
  readonly onTogglePause: () => void;
  readonly onReset: () => void;
}

const IND_STATUS_NAMES = [
  "Nominal",
  "Derated Over-Temp",
  "CUTOUT: Pan Lift (>20mm)",
  "CUTOUT: Non-Magnetic Load",
  "CUTOUT: Undersized Pan",
  "CUTOUT: Curie Point",
];

const BOIL_REGIME_NAMES = ["Subcooled", "Nat. Conv", "Nucleate", "Transition", "Leidenfrost"];

function originClass(badge: LabOriginBadge): string {
  if (badge === "Walk-in estimate unavailable") return "origin-badge origin-badge--refused";
  if (badge === "Walk-in estimate") return "origin-badge origin-badge--surrogate";
  if (badge === "Step refused [WASM]") return "origin-badge origin-badge--refused";
  if (badge === "Core Solve [WASM]") return "origin-badge origin-badge--wasm";
  if (badge === "Certified Surrogate [Reduced Rung]") return "origin-badge origin-badge--surrogate";
  if (badge === "Native Loopback") return "origin-badge origin-badge--native";
  return "origin-badge origin-badge--mirror";
}

export class LabHud {
  private readonly host: HTMLElement;
  private readonly cb: LabHudCallbacks;
  private readonly cleanup: (() => void)[];
  readonly state: LabUiConfigState;

  private activeLab: LabId;
  private originBadge!: HTMLSpanElement;
  private fittedBadge!: HTMLSpanElement;
  private oodBadge!: HTMLSpanElement;
  private kpiEls: { k: HTMLSpanElement; v: HTMLSpanElement }[];
  private ledgerBar!: HTMLDivElement;
  private profileCanvas!: HTMLCanvasElement;
  private controlsBody!: HTMLElement;
  private loopbackCard!: HTMLElement;
  private loopbackOut!: HTMLElement;
  private playBtn!: HTMLButtonElement;
  private soundBtn!: HTMLButtonElement;
  private readonly tabBtns: Map<LabId, HTMLButtonElement>;

  constructor(host: HTMLElement, cb: LabHudCallbacks) {
    this.host = host;
    this.cb = cb;
    this.cleanup = [];
    this.kpiEls = [];
    this.tabBtns = new Map();
    this.activeLab = "stove";
    this.state = {
      stoveSource: "induction",
      stovePan: "cast_iron",
      stoveFat: "canola",
      stovePowerFrac: 0.78,
      steakMassG: 220,
      ambientPressurePa: 101325,
      panLiftMm: 4.0,
      hoodCfm: 450,
      crossdraftMS: 0.15,

      ovenTempC: 215,
      ovenSteamRh: 0.45,
      ovenFanSpeed: 0.70,
      ovenHydration: 0.72,
      microwavePowerW: 0,
      microwavePulsed: false,
      trayEdgeM: 0.16,

      walkinPanCount: 25,
      walkinPanDepthIn: 4.0,
      walkinAmbientC: 29,
      walkinDoorOpenFrac: 0.12,
      walkinStripCurtain: false,
      walkinRefrigerant: "r448a",
      walkinFouling: 0.0,
      carrierVentFraction: 0.0,
      carrierAmbientC: 22,
      carrierFoodMassKg: 4.5,
      surrogateEnabled: false,

      prepFood: "raw_carrot",
      prepSlicePushXi: 2.0,
      prepBladeWearCuts: 0,
      prepSplitStages: 3,
      prepAisleWidthIn: 36,
    };

    this.buildShell();
    this.renderLabControls("stove");
  }

  private listen<K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    fn: (ev: HTMLElementEventMap[K]) => void,
  ): void {
    el.addEventListener(type, fn);
    this.cleanup.push(() => el.removeEventListener(type, fn));
  }

  setPaused(paused: boolean): void {
    this.playBtn.textContent = paused ? "▶ Play" : "❚❚ Pause";
  }

  setSurrogateEnabled(enabled: boolean): void {
    this.state.surrogateEnabled = enabled;
    const btn = this.controlsBody.querySelector<HTMLButtonElement>('[data-testid="surrogate-toggle"]');
    btn?.setAttribute("aria-pressed", enabled ? "true" : "false");
  }

  setActiveLab(lab: LabId): void {
    this.activeLab = lab;
    for (const [id, btn] of this.tabBtns) {
      btn.setAttribute("aria-pressed", id === lab ? "true" : "false");
    }
    this.renderLabControls(lab);
  }

  private drawDepthProfile(snap: LabSnapshot): void {
    const ctx = this.profileCanvas.getContext("2d");
    if (!ctx) return;
    const w = this.profileCanvas.width;
    const h = this.profileCanvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "rgba(8, 11, 16, 0.72)";
    ctx.fillRect(0, 0, w, h);

    let temps: readonly number[] = [];
    let aux: readonly number[] = [];
    let label = "";
    let tMin = 10;
    let tMax = 210;

    if (snap.activeLab === "stove") {
      temps = snap.stove.slice_temps_c;
      aux = snap.stove.slice_myosin ?? [];
      label = "10-Cell ALE Steak: T(x) [orange] & Myosin Denat [teal]";
      tMin = 10;
      tMax = 200;
    } else if (snap.activeLab === "oven") {
      temps = snap.oven.slice_temps_c ?? [];
      aux = snap.oven.slice_starch_gel ?? [];
      label = "10-Cell ALE Dough: T(r) [orange] & Starch Gel [teal]";
      tMin = 20;
      tMax = 220;
    } else if (snap.activeLab === "cold") {
      temps = snap.walkin.pan_slice_temps_c ?? [];
      label = "6-Cell Hotel Pan Biot Profile T(z) [°C]";
      tMin = 0;
      tMax = 75;
    } else {
      const p = snap.prep;
      ctx.fillStyle = "#c9c4ba";
      ctx.font = "10px ui-monospace, Menlo, monospace";
      ctx.fillText(
        `MBD Corridor: max_pen=${(p?.max_penetration_mm ?? 0).toFixed(3)} mm (<1mm) | Makespan=${(p?.critical_path_makespan_s ?? 0).toFixed(1)} s | Split=${p?.split_piece_count ?? 8} pcs`,
        6,
        22,
      );
      return;
    }

    if (temps.length < 2) return;
    const padX = 8;
    const padY = 14;
    const plotW = w - padX * 2;
    const plotH = h - padY - 6;

    // Temperature curve
    ctx.beginPath();
    ctx.strokeStyle = "#f3a85b";
    ctx.lineWidth = 2;
    for (let i = 0; i < temps.length; i += 1) {
      const x = padX + (i / (temps.length - 1)) * plotW;
      const u = Math.max(0, Math.min(1, (temps[i]! - tMin) / (tMax - tMin)));
      const y = h - 5 - u * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Secondary kinetic curve [0..1]
    if (aux.length === temps.length) {
      ctx.beginPath();
      ctx.strokeStyle = "#5fc3ad";
      ctx.lineWidth = 1.5;
      for (let i = 0; i < aux.length; i += 1) {
        const x = padX + (i / (aux.length - 1)) * plotW;
        const u = Math.max(0, Math.min(1, aux[i]!));
        const y = h - 5 - u * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    ctx.fillStyle = "#b4afa5";
    ctx.font = "9.5px ui-monospace, Menlo, monospace";
    ctx.fillText(label, 6, 11);
  }

  updateSnapshot(snap: LabSnapshot): void {
    this.originBadge.className = originClass(snap.origin.badge);
    this.originBadge.textContent = snap.origin.badge;
    this.ledgerBar.style.whiteSpace = snap.activeLab === "cold" ? "normal" : "";
    this.originBadge.title = snap.origin.detail;

    if (snap.fittedParams.length > 0) {
      this.fittedBadge.hidden = false;
      this.fittedBadge.textContent = `FITTED (${snap.fittedParams.length})`;
      this.fittedBadge.title = `Parameters with fitted provenance: ${snap.fittedParams.join(", ")}`;
    } else {
      this.fittedBadge.hidden = true;
    }

    if (snap.origin.outOfDomain) {
      this.oodBadge.hidden = false;
      this.oodBadge.textContent = snap.activeLab === "cold" ? "Estimate unavailable" : "OOD ESCALATE";
      this.oodBadge.title = snap.origin.detail;
    } else if (snap.origin.surrogatePeakAirHwF != null) {
      this.oodBadge.hidden = false;
      this.oodBadge.textContent = `Model width ±${snap.origin.surrogatePeakAirHwF.toFixed(1)}°F`;
      this.oodBadge.title = snap.origin.detail;
    } else if (snap.origin.surrogateMaxBoundMin !== null) {
      this.oodBadge.hidden = false;
      this.oodBadge.textContent = `Fast ±${snap.origin.surrogateMaxBoundMin.toFixed(2)} min`;
      this.oodBadge.title = snap.origin.detail;
    } else {
      this.oodBadge.hidden = true;
    }

    const setKpi = (idx: number, label: string, val: string, tone: "" | "ok" | "warn" | "danger" = "") => {
      const slot = this.kpiEls[idx];
      if (!slot) return;
      slot.k.textContent = label;
      slot.v.textContent = val;
      slot.v.className = tone ? `kpi-v kpi-v--${tone}` : "kpi-v";
    };

    const digestShort = (snap.stateDigestHex ?? "—").slice(0, 12);
    const splStr = snap.acoustics ? `${snap.acoustics.spl_db.toFixed(0)} dB / ${snap.acoustics.loudness_sone.toFixed(1)} sone` : "—";

    if (snap.activeLab === "stove") {
      const s = snap.stove;
      const indCode = s.induction_status_code ?? 0;
      const boilCode = s.boiling_regime_code ?? 0;
      const isInd = this.state.stoveSource === "induction";
      const isGas = this.state.stoveSource === "gas";

      setKpi(0, "Pan / Source", `${s.pan_surface_c.toFixed(0)}°C · ${(s.net_power_in_w / 1000).toFixed(2)} kW`, s.smoking || indCode >= 2 ? "danger" : "ok");
      setKpi(1, "Steak Core / USDA", `${s.core_temp_c.toFixed(1)}°C · ${(s.usda_log10_reduction ?? 0).toFixed(1)} log`, s.core_temp_c >= 54 ? "ok" : "");
      setKpi(
        2,
        isInd ? "EM Skin / Status" : isGas ? "GRI-30 Flame / η" : "Maillard / Shrink",
        isInd
          ? indCode >= 2
            ? IND_STATUS_NAMES[indCode] ?? "CUTOUT"
            : `δ=${(s.induction_skin_depth_mm ?? 0).toFixed(2)}mm · ${((s.induction_coupling_eff ?? 0) * 100).toFixed(0)}%`
          : isGas
            ? `${(s.gas_flame_temp_c ?? 0).toFixed(0)}°C · ${((s.gas_efficiency ?? 0) * 100).toFixed(0)}%`
            : `${(s.maillard_progress * 100).toFixed(0)}% · V=${((s.volume_ratio ?? 1) * 100).toFixed(0)}%`,
        indCode >= 2 ? "danger" : "ok",
      );
      setKpi(
        3,
        s.deglaze_liquid_g > 0.5 ? `Nukiyama (${BOIL_REGIME_NAMES[boilCode]})` : "Hood capture / WBGT",
        s.deglaze_liquid_g > 0.5
          ? `${(s.boiling_flux_kw_m2 ?? 0).toFixed(0)} kW/m² · ${s.vapor_released_g.toFixed(0)}g`
          : `${((s.hood_capture_eff ?? 0.95) * 100).toFixed(0)}% · ${(s.cook_wbgt_c ?? 22).toFixed(1)}°C`,
        (s.cook_wbgt_c ?? 22) > 28 ? "warn" : "ok",
      );

      this.ledgerBar.textContent =
        `Ledger ΔE=${(s.ledger_energy_residual_j ?? 0).toExponential(1)} J | Porous Δm=${(s.porous_mass_defect ?? 0).toExponential(1)} | e-proc logE=${(s.eproc_log_e ?? 0).toFixed(2)} | BLAKE3:${digestShort} | ${splStr}`;
    } else if (snap.activeLab === "oven") {
      const o = snap.oven;
      setKpi(0, "Oven Spring / EtOH", `${o.oven_spring_ratio.toFixed(2)}× · ${(o.ethanol_retained_g ?? 0).toFixed(2)}g`, o.oven_spring_ratio > 1.25 ? "ok" : "");
      setKpi(1, "Crumb / Crust", `${o.core_temp_c.toFixed(1)}°C / ${o.crust_temp_c.toFixed(0)}°C`, o.core_temp_c >= 90 ? "ok" : "");
      setKpi(
        2,
        "Colburn-Hougen h",
        `${o.effective_h_w_m2_k.toFixed(0)} W/m²K (cond ${(o.condensation_h_w_m2_k ?? 0).toFixed(0)})`,
        (o.condensation_h_w_m2_k ?? 0) > 20 ? "ok" : "",
      );
      setKpi(
        3,
        this.state.microwavePowerW > 0 ? "2.45GHz MW / Dp" : "Yield / Starch",
        this.state.microwavePowerW > 0
          ? o.microwave_edge_refusal
            ? "EDGE REFUSAL (L<4Dp)"
            : `${(o.microwave_absorbed_w ?? 0).toFixed(0)}W · ${(o.microwave_penetration_mm ?? 0).toFixed(1)}mm`
          : `${(o.cook_yield_ppm / 10000).toFixed(1)}% · ${((o.starch_gelatinization_core ?? 0) * 100).toFixed(0)}%`,
        o.microwave_edge_refusal ? "danger" : "ok",
      );

      this.ledgerBar.textContent =
        `Porous Δm=${(o.porous_mass_defect ?? 0).toExponential(1)} | ΔH=${(o.porous_enthalpy_defect ?? 0).toExponential(1)} | T_dew=${(o.dew_point_c ?? 0).toFixed(1)}°C | Crust Tg=${(o.crust_tg_c ?? 0).toFixed(0)}°C | BLAKE3:${digestShort} | ${splStr}`;
    } else if (snap.activeLab === "cold") {
      const w = snap.walkin;
      const c = snap.carrier;
      const soggyMin = c.minutes_until_soggy ?? snap.carrierSurrogate.minutes_until_soggy;
      const cold135Min = c.minutes_until_below_135f ?? snap.carrierSurrogate.minutes_until_below_135f;

      setKpi(0, "Simulated air / peak", `${w.box_air_c.toFixed(1)}°C (pk ${w.peak_box_air_c.toFixed(1)}°C)`, w.box_excursion_41f ? "danger" : "ok");
      setKpi(
        1,
        w.is_supercritical_co2 ? "PR R-744 Transcrit" : "PR Cycle COP / Glide",
        `COP ${(w.cop_cooling ?? 3.0).toFixed(2)} · ΔT ${(w.evap_glide_k ?? 0).toFixed(1)}K`,
        w.is_supercritical_co2 ? "warn" : "ok",
      );
      const requested = this.state.surrogateEnabled ? w.requested : undefined;
      const portion = requested && w.portion;
      if (this.state.surrogateEnabled) {
        setKpi(
          2,
          "Isolated portion",
          portion
            ? `${portion.pans} × ${portion.depthIn}″ · peak ${portion.peakF.toFixed(1)}°F`
            : requested ? "No portion selected" : "Estimate unavailable",
          portion ? "" : "warn",
        );
      } else {
        setKpi(2, "Simulated pan core", `${w.pan_core_c.toFixed(1)}°C`, "");
      }
      setKpi(
        3,
        "Carrier Soggy / 135°F",
        `${soggyMin.toFixed(0)}m / ${cold135Min.toFixed(0)}m (Tg ${c.crust_tg_c.toFixed(0)}°C)`,
        soggyMin < 20 ? "danger" : "ok",
      );

      const interval = (v: number | string) => typeof v === "number" ? `${v} min` : v;
      const times = (load: NonNullable<typeof requested>) =>
        `135→70°F ${interval(load.stage1)} · 70→41°F ${interval(load.stage2)}`;
      this.ledgerBar.textContent = requested
        ? [
            `Requested ${requested.pans} × ${requested.depthIn}″ · peak ${requested.peakF.toFixed(1)}°F · ${times(requested)}`,
            portion ? `Isolated portion · ${times(portion)}` : "",
            `${requested.entryF}°F entry · door ${requested.doorMinPerHour} min/h · ${requested.capacityBtuPerHour} Btu/h`,
            "24 Nov 2026 reference. Width calibrated for a random load. Check pan space and room recovery. No schedule or safety verdict.",
          ].filter(Boolean).join(" · ")
        : `${this.state.surrogateEnabled ? "Walk-in estimate unavailable · " : ""}Infiltration ${w.infiltration_w.toFixed(0)} W · Frost UA ${(w.frost_ua_factor * 100).toFixed(0)}%`;
    } else {
      const p = snap.prep;
      setKpi(
        0,
        "Atkins F_push / ρ",
        `${(p?.push_force_n ?? 0).toFixed(1)} N · ${(p?.blade_edge_radius_um ?? 5).toFixed(0)} μm`,
        p?.blunt_crushing_regime ? "danger" : "ok",
      );
      setKpi(
        1,
        "1→8 Split Speedup",
        `${p?.split_piece_count ?? 8} pcs · ${(p?.cook_time_speedup_x ?? 4).toFixed(1)}× cook`,
        "ok",
      );
      setKpi(
        2,
        `${(p?.aisle_width_in ?? 36).toFixed(0)}" Aisle Yield / BTU`,
        `${(p?.aisle_yield_s ?? 0).toFixed(1)}s · ${(p?.door_infiltration_btu ?? 0).toFixed(0)} BTU`,
        (p?.aisle_yield_s ?? 0) > 2.5 ? "warn" : "ok",
      );
      setKpi(
        3,
        "Penetration / Lumbar*",
        `${(p?.max_penetration_mm ?? 0).toFixed(3)} mm · ${(p?.peak_lumbar_torque_nm ?? 0).toFixed(0)} N·m`,
        (p?.max_penetration_mm ?? 0) < 1.0 ? "ok" : "danger",
      );

      this.ledgerBar.textContent =
        `Atkins ΔE=${(p?.energy_closure_residual_j ?? 0).toExponential(1)} J | Bruise=${(p?.bruised_moisture_mg ?? 0).toFixed(1)} mg | Split:${(p?.split_receipt_hex ?? "—").slice(0, 10)} | BLAKE3:${digestShort} | *Color::Estimated | ${splStr}`;
    }

    this.drawDepthProfile(snap);
  }

  private buildShell(): void {
    const restoreWrap = document.createElement("div");
    restoreWrap.className = "hud-restore-wrap";
    const restoreBtn = document.createElement("button");
    restoreBtn.type = "button";
    restoreBtn.className = "btn-primary";
    restoreBtn.setAttribute("data-testid", "show-ui-btn");
    restoreBtn.textContent = "Show HUD";
    this.listen(restoreBtn, "click", () => this.host.classList.remove("hud-hidden"));
    restoreWrap.appendChild(restoreBtn);

    const topRow = document.createElement("div");
    topRow.className = "hud-top hud-collapsible";

    const brandCard = document.createElement("section");
    brandCard.className = "glass-card brand-card brand-card--wide";
    brandCard.setAttribute("aria-label", "Kitchen Lab Switcher & Origin Disclosure");

    const titleRow = document.createElement("div");
    titleRow.className = "title-row";
    const h1 = document.createElement("h1");
    h1.className = "lab-title";
    h1.textContent = "FrankenSim Kitchen Lab";

    const badgeRow = document.createElement("div");
    badgeRow.className = "badge-row";
    this.originBadge = document.createElement("span");
    this.originBadge.className = "origin-badge origin-badge--mirror";
    this.originBadge.setAttribute("data-testid", "origin-badge");
    this.originBadge.textContent = "Booting WASM…";

    this.fittedBadge = document.createElement("span");
    this.fittedBadge.className = "fitted-badge";
    this.fittedBadge.setAttribute("data-testid", "fitted-badge");
    this.fittedBadge.textContent = "FITTED";

    this.oodBadge = document.createElement("span");
    this.oodBadge.className = "ood-badge";
    this.oodBadge.setAttribute("data-testid", "ood-badge");
    this.oodBadge.hidden = true;

    badgeRow.append(this.originBadge, this.fittedBadge, this.oodBadge);
    titleRow.append(h1, badgeRow);

    const tabs = document.createElement("div");
    tabs.className = "tab-bar";
    tabs.setAttribute("role", "tablist");
    const labDefs: readonly [LabId, string][] = [
      ["stove", "1. Stovetop EM/Gas"],
      ["oven", "2. Combi & 2.45GHz"],
      ["cold", "3. Walk-In PR & Carrier"],
      ["prep", "4. Cutting & Aisle MBD"],
    ];
    for (const [id, label] of labDefs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("role", "tab");
      btn.setAttribute("data-lab", id);
      btn.setAttribute("aria-pressed", id === "stove" ? "true" : "false");
      btn.textContent = label;
      this.listen(btn, "click", () => {
        this.setActiveLab(id);
        this.cb.onSelectLab(id);
      });
      this.tabBtns.set(id, btn);
      tabs.appendChild(btn);
    }

    const kpiGrid = document.createElement("div");
    kpiGrid.className = "kpi-grid";
    for (let i = 0; i < 4; i += 1) {
      const box = document.createElement("div");
      box.className = "kpi-box";
      const k = document.createElement("span");
      k.className = "kpi-k";
      const v = document.createElement("span");
      v.className = "kpi-v";
      v.setAttribute("data-testid", `kpi-${i}`);
      v.textContent = "—";
      box.append(k, v);
      kpiGrid.appendChild(box);
      this.kpiEls.push({ k, v });
    }

    this.ledgerBar = document.createElement("div");
    this.ledgerBar.className = "ledger-bar";
    this.ledgerBar.setAttribute("data-testid", "ledger-bar");
    this.ledgerBar.textContent = "Initializing 21-crate FrankenSim WASM convergence kernel…";

    this.profileCanvas = document.createElement("canvas");
    this.profileCanvas.className = "profile-canvas";
    this.profileCanvas.width = 480;
    this.profileCanvas.height = 46;
    this.profileCanvas.setAttribute("aria-label", "1D ALE Porous Finite-Volume Depth Profile");

    brandCard.append(titleRow, tabs, kpiGrid, this.ledgerBar, this.profileCanvas);

    // Top-right toolbar: Play/Pause, Reset, 48 kHz Sound, Native .fsim, Hide UI
    const rightBar = document.createElement("div");
    rightBar.className = "glass-card action-strip";
    this.playBtn = document.createElement("button");
    this.playBtn.type = "button";
    this.playBtn.className = "btn";
    this.playBtn.textContent = "❚❚ Pause";
    this.listen(this.playBtn, "click", () => this.cb.onTogglePause());

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "btn";
    resetBtn.textContent = "Reset";
    this.listen(resetBtn, "click", () => this.cb.onReset());

    this.soundBtn = document.createElement("button");
    this.soundBtn.type = "button";
    this.soundBtn.className = "btn-chip";
    this.soundBtn.setAttribute("data-testid", "audio-toggle");
    this.soundBtn.setAttribute("aria-pressed", "false");
    this.soundBtn.textContent = "🔇 Audio";
    this.listen(this.soundBtn, "click", () => {
      const on = this.cb.onToggleAudio();
      this.soundBtn.setAttribute("aria-pressed", on ? "true" : "false");
      this.soundBtn.textContent = on ? "🔊 48kHz" : "🔇 Audio";
    });

    const nativeToggle = document.createElement("button");
    nativeToggle.type = "button";
    nativeToggle.className = "btn-accent";
    nativeToggle.setAttribute("data-testid", "loopback-toggle");
    nativeToggle.textContent = "Native .fsim";
    this.listen(nativeToggle, "click", () => {
      this.loopbackCard.hidden = !this.loopbackCard.hidden;
    });

    const hideBtn = document.createElement("button");
    hideBtn.type = "button";
    hideBtn.className = "btn";
    hideBtn.setAttribute("data-testid", "hide-ui-btn");
    hideBtn.setAttribute("aria-label", "Hide HUD");
    hideBtn.innerHTML = `<span aria-hidden="true">◫</span><span class="btn-hide-label"> Hide UI</span>`;
    this.listen(hideBtn, "click", () => this.host.classList.add("hud-hidden"));

    rightBar.append(this.playBtn, resetBtn, this.soundBtn, nativeToggle, hideBtn);
    topRow.append(brandCard, rightBar);

    const bottomRow = document.createElement("div");
    bottomRow.className = "hud-bottom hud-collapsible";

    const controlsCard = document.createElement("section");
    controlsCard.className = "glass-card controls-card";
    controlsCard.setAttribute("aria-label", "Physics Workbench Parameters");
    this.controlsBody = document.createElement("div");
    controlsCard.appendChild(this.controlsBody);

    this.loopbackCard = document.createElement("section");
    this.loopbackCard.className = "glass-card loopback-card";
    this.loopbackCard.setAttribute("data-testid", "loopback-drawer");
    this.loopbackCard.hidden = true;
    const lbTitle = document.createElement("div");
    lbTitle.className = "kpi-k";
    lbTitle.textContent = "Local Native Loopback (.fsim -> frankensim binary)";
    const editor = document.createElement("textarea");
    editor.className = "loopback-editor";
    editor.value = DEFAULT_FSIM_SNIPPET;
    editor.setAttribute("aria-label", "Raw .fsim source editor");
    const runNativeBtn = document.createElement("button");
    runNativeBtn.type = "button";
    runNativeBtn.className = "btn-primary";
    runNativeBtn.setAttribute("data-testid", "run-native-btn");
    runNativeBtn.textContent = "Run Native .fsim Loopback";
    this.loopbackOut = document.createElement("div");
    this.loopbackOut.className = "loopback-out";
    this.loopbackOut.textContent = "Ready. Start `npm run serve:native` for live native frankensim conservation receipts.";
    this.listen(runNativeBtn, "click", () => {
      this.loopbackOut.textContent = "Dispatching .fsim to /api/run-fsim...";
      void runNativeLoopbackFsim(editor.value).then((res) => {
        this.loopbackOut.textContent = `[${res.mode}] ${res.summary}\n${res.rawJson}`;
      });
    });
    this.loopbackCard.append(lbTitle, editor, runNativeBtn, this.loopbackOut);

    bottomRow.append(controlsCard, this.loopbackCard);
    this.host.replaceChildren(restoreWrap, topRow, bottomRow);
  }

  private renderLabControls(lab: LabId): void {
    const grid = document.createElement("div");
    grid.className = "controls-grid";
    const actions = document.createElement("div");
    actions.className = "action-strip";

    const addSelect = (
      label: string,
      opts: readonly [string, string][],
      current: string,
      onChange: (val: string) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.className = "ctrl-field";
      const head = document.createElement("div");
      head.className = "ctrl-head";
      head.textContent = label;
      const sel = document.createElement("select");
      sel.className = "ctrl-select";
      for (const [v, t] of opts) {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = t;
        if (v === current) o.selected = true;
        sel.appendChild(o);
      }
      sel.onchange = () => onChange(sel.value);
      wrap.append(head, sel);
      grid.appendChild(wrap);
    };

    const addSlider = (
      label: string,
      min: number,
      max: number,
      step: number,
      val: number,
      fmt: (v: number) => string,
      onInput: (v: number) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.className = "ctrl-field";
      const head = document.createElement("div");
      head.className = "ctrl-head";
      const lbl = document.createElement("span");
      lbl.textContent = label;
      const rd = document.createElement("span");
      rd.textContent = fmt(val);
      head.append(lbl, rd);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.min = String(min);
      inp.max = String(max);
      inp.step = String(step);
      inp.value = String(val);
      inp.oninput = () => {
        const nv = Number(inp.value);
        rd.textContent = fmt(nv);
        onInput(nv);
      };
      wrap.append(head, inp);
      grid.appendChild(wrap);
    };

    if (lab === "stove") {
      addSelect(
        "Heat Source",
        [
          ["induction", "Induction (fs-em 3.5 kW)"],
          ["gas", "Gas GRI-3.0 (10 kW CH4)"],
          ["electric", "Electric Radiant (3.2 kW)"],
        ],
        this.state.stoveSource,
        (v) => {
          this.state.stoveSource = v as LabUiConfigState["stoveSource"];
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSelect(
        "Pan Metallurgy",
        [
          ["cast_iron", "Cast Iron (Ferromag)"],
          ["tri_ply", "Tri-Ply 430/Al/304"],
          ["stainless_304", "304 SS (Weak Paramag)"],
          ["aluminum", "Pure Al (Ind. Cutout!)"],
          ["copper", "Pure Copper (Cutout!)"],
        ],
        this.state.stovePan,
        (v) => {
          this.state.stovePan = v as LabUiConfigState["stovePan"];
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSelect(
        "Fat & Elevation",
        [
          ["canola:101325", "Canola · Sea Level"],
          ["butter:101325", "Butter (177°C) · Sea Lvl"],
          ["lard:101325", "Lard · Sea Level"],
          ["canola:83400", "Canola · Denver 5280 ft"],
        ],
        `${this.state.stoveFat}:${this.state.ambientPressurePa}`,
        (v) => {
          const [fat, pa] = v.split(":");
          this.state.stoveFat = fat as LabUiConfigState["stoveFat"];
          this.state.ambientPressurePa = Number(pa);
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSlider("Pan Lift Gap (>20mm Cutout)", 4, 30, 1, this.state.panLiftMm, (v) => `${v} mm`, (v) => {
        this.state.panLiftMm = v;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("Type I Hood Exhaust", 150, 850, 25, this.state.hoodCfm, (v) => `${v} CFM`, (v) => {
        this.state.hoodCfm = v;
        this.cb.onConfigChange(this.state, false);
      });

      const deglazeBtn = document.createElement("button");
      deglazeBtn.type = "button";
      deglazeBtn.className = "btn-primary";
      deglazeBtn.setAttribute("data-testid", "deglaze-btn");
      deglazeBtn.textContent = "Deglaze w/ 120 mL Wine (NRTL)";
      deglazeBtn.onclick = () => this.cb.onDeglaze();
      actions.appendChild(deglazeBtn);
    } else if (lab === "oven") {
      addSlider("Cavity Temp", 120, 265, 5, this.state.ovenTempC, (v) => `${v}°C`, (v) => {
        this.state.ovenTempC = v;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("Steam RH (Colburn-Hougen)", 0, 95, 5, Math.round(this.state.ovenSteamRh * 100), (v) => `${v}%`, (v) => {
        this.state.ovenSteamRh = v / 100;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("Convection Fan", 10, 100, 5, Math.round(this.state.ovenFanSpeed * 100), (v) => `${v}%`, (v) => {
        this.state.ovenFanSpeed = v / 100;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("2.45 GHz MW Assist", 0, 1600, 100, this.state.microwavePowerW, (v) => (v === 0 ? "Off" : `${v} W`), (v) => {
        this.state.microwavePowerW = v;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("MW Tray Edge (L<4Dp Refusal)", 3, 24, 1, Math.round(this.state.trayEdgeM * 100), (v) => `${v} cm`, (v) => {
        this.state.trayEdgeM = v / 100;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider("Dough Hydration", 55, 85, 1, Math.round(this.state.ovenHydration * 100), (v) => `${v}%`, (v) => {
        this.state.ovenHydration = v / 100;
        this.cb.onConfigChange(this.state, true);
      });
    } else if (lab === "cold") {
      addSelect(
        "Peng-Robinson Refrigerant",
        [
          ["r448a", "R-448A (5-Comp Zeotropic)"],
          ["r290", "R-290 (Propane A3)"],
          ["r744", "R-744 (CO2 Transcritical)"],
        ],
        this.state.walkinRefrigerant,
        (v) => {
          this.state.walkinRefrigerant = v as LabUiConfigState["walkinRefrigerant"];
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSlider("Hot Walk-In Pans", 5, 35, 1, this.state.walkinPanCount, (v) => `${v} pans`, (v) => {
        this.state.walkinPanCount = v;
        this.cb.onConfigChange(this.state, true);
      });
      addSelect(
        "Pan Depth & Strip Curtain",
        [
          ["4:0", '4" Deep · Bare Door'],
          ["2:0", '2" Shallow · Bare Door'],
          ["4:1", '4" Deep · Vinyl Curtain'],
          ["2:1", '2" Shallow · Vinyl Curtain'],
        ],
        `${this.state.walkinPanDepthIn}:${this.state.walkinStripCurtain ? 1 : 0}`,
        (v) => {
          const [d, cur] = v.split(":");
          this.state.walkinPanDepthIn = Number(d);
          this.state.walkinStripCurtain = cur === "1";
          this.cb.onConfigChange(this.state, true);
        },
      );
      addSlider("Kitchen Ambient", 18, 46, 1, this.state.walkinAmbientC, (v) => `${v}°C`, (v) => {
        this.state.walkinAmbientC = v;
        this.cb.onConfigChange(this.state, false);
      });
      addSlider(
        "Walk-In Door Duty",
        0,
        40,
        2,
        Math.round(this.state.walkinDoorOpenFrac * 100),
        (v) => `${v}%`,
        (v) => {
          this.state.walkinDoorOpenFrac = v / 100;
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSlider(
        "Condenser Fouling",
        0,
        100,
        5,
        Math.round(this.state.walkinFouling * 100),
        (v) => `${(v / 100).toFixed(2)}`,
        (v) => {
          this.state.walkinFouling = v / 100;
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSlider(
        "Carrier Lid Vent",
        0,
        100,
        5,
        Math.round(this.state.carrierVentFraction * 100),
        (v) => (v === 0 ? "Sealed (0%)" : `Vented (${v}%)`),
        (v) => {
          this.state.carrierVentFraction = v / 100;
          this.cb.onConfigChange(this.state, true);
        },
      );

      const surBtn = document.createElement("button");
      surBtn.type = "button";
      surBtn.className = "btn-chip";
      surBtn.setAttribute("data-testid", "surrogate-toggle");
      surBtn.setAttribute("aria-pressed", this.state.surrogateEnabled ? "true" : "false");
      surBtn.textContent = "Walk-in model estimate";
      surBtn.onclick = () => {
        this.state.surrogateEnabled = !this.state.surrogateEnabled;
        surBtn.setAttribute("aria-pressed", this.state.surrogateEnabled ? "true" : "false");
        this.cb.onToggleSurrogate(this.state.surrogateEnabled);
      };
      actions.appendChild(surBtn);
    } else {
      addSelect(
        "Atkins Food Specimen",
        [
          ["raw_carrot", "Raw Carrot (Gc=240 J/m²)"],
          ["cooked_beef", "Cooked Beef (Gc=620 J/m²)"],
          ["aged_cheddar", "Aged Cheddar (Gc=18 J/m²)"],
        ],
        this.state.prepFood,
        (v) => {
          this.state.prepFood = v as LabUiConfigState["prepFood"];
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSlider("Slice-Push Ratio ξ", 0, 6, 0.25, this.state.prepSlicePushXi, (v) => `ξ=${v.toFixed(2)}`, (v) => {
        this.state.prepSlicePushXi = v;
        this.cb.onConfigChange(this.state, false);
      });
      let wearSliderInput: HTMLInputElement | null = null;
      let wearSliderReadout: HTMLSpanElement | null = null;
      {
        const wrap = document.createElement("label");
        wrap.className = "ctrl-field";
        const head = document.createElement("div");
        head.className = "ctrl-head";
        const lbl = document.createElement("span");
        lbl.textContent = "Archard Blade Wear";
        const rd = document.createElement("span");
        rd.textContent = `${this.state.prepBladeWearCuts} cuts`;
        head.append(lbl, rd);
        const inp = document.createElement("input");
        inp.type = "range";
        inp.min = "0";
        inp.max = "5000";
        inp.step = "25";
        inp.value = String(this.state.prepBladeWearCuts);
        inp.oninput = () => {
          const nv = Number(inp.value);
          rd.textContent = `${nv} cuts`;
          this.state.prepBladeWearCuts = nv;
          this.cb.onConfigChange(this.state, false);
        };
        wearSliderInput = inp;
        wearSliderReadout = rd;
        wrap.append(head, inp);
        grid.appendChild(wrap);
      }
      addSelect(
        "Topological Split Stages",
        [
          ["0", "1 Whole Block"],
          ["1", "1 → 2 Halves"],
          ["2", "1 → 4 Quarters"],
          ["3", "1 → 8 Diced Cubes"],
        ],
        String(this.state.prepSplitStages),
        (v) => {
          this.state.prepSplitStages = Number(v);
          this.cb.onConfigChange(this.state, false);
        },
      );
      addSelect(
        "Corridor Aisle Width (MBD)",
        [
          ["36", '36" Tight Bottleneck'],
          ["48", '48" Standard Corridor'],
          ["54", '54" Generous Clearance'],
        ],
        String(this.state.prepAisleWidthIn),
        (v) => {
          this.state.prepAisleWidthIn = Number(v);
          this.cb.onConfigChange(this.state, false);
        },
      );

      const cutBtn = document.createElement("button");
      cutBtn.type = "button";
      cutBtn.className = "btn-primary";
      cutBtn.setAttribute("data-testid", "knife-cut-btn");
      cutBtn.textContent = "Execute Knife Stroke (+25 wear)";
      cutBtn.onclick = () => {
        this.state.prepBladeWearCuts = Math.min(5000, this.state.prepBladeWearCuts + 25);
        if (wearSliderInput) wearSliderInput.value = String(this.state.prepBladeWearCuts);
        if (wearSliderReadout) wearSliderReadout.textContent = `${this.state.prepBladeWearCuts} cuts`;
        this.cb.onKnifeCut();
      };
      actions.appendChild(cutBtn);
    }

    this.controlsBody.replaceChildren(grid, actions);
  }

  dispose(): void {
    for (const off of this.cleanup) off();
    this.cleanup.length = 0;
  }
}
