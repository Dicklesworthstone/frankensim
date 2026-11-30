import { ANTHROPOMETRIC_COHORTS, EQUIPMENT_CATALOG } from "../sim/KitchenSpecs.ts";
import { type PhysicsOriginBadge, type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { type SelectedEntity } from "../three/ThreeStudioScene.ts";
import {
  buildErgonomicClearanceEquation,
  buildHoodPlumeEquation,
  buildHotCookingEquation,
  buildWalkinInfiltrationEquation,
  renderColorizedEquation,
} from "./ColorizedEquation.ts";

/**
 * Click-to-Inspect Physics Telemetry Panel.
 *
 * Displays exact single-source-of-truth SI physics telemetry, Law V-L16 clean
 * archetype metadata, colorized governing equations, and truthful OriginBadge.
 */

export function originBadgeClassName(badge: PhysicsOriginBadge): string {
  if (badge === "Core Solve [WASM]") {
    return "origin-badge origin-badge--wasm";
  }
  if (badge === "Core Solve [Native Replay]") {
    return "origin-badge origin-badge--native";
  }
  if (badge === "Kinematic Replay") {
    return "origin-badge origin-badge--kinematic";
  }
  return "origin-badge origin-badge--surrogate";
}

export class InspectorPanel {
  private readonly host: HTMLElement;
  private readonly onClose: () => void;
  private readonly onFocusPov: (cookId: string) => void;
  private currentSelection: SelectedEntity;
  private mountedKey: string | null;
  private titleEl: HTMLHeadingElement | null;
  private subEl: HTMLDivElement | null;
  private badgeEl: HTMLSpanElement | null;
  private metricsEl: HTMLDivElement | null;
  private metricKeySig: string;
  private metricValueEls: HTMLSpanElement[];
  private equationHostEl: HTMLDivElement | null;
  private lastEquationSig: string;
  private citeEl: HTMLParagraphElement | null;

  constructor(
    host: HTMLElement,
    onClose: () => void,
    onFocusPov: (cookId: string) => void,
  ) {
    this.host = host;
    this.onClose = onClose;
    this.onFocusPov = onFocusPov;
    this.currentSelection = null;
    this.mountedKey = null;
    this.titleEl = null;
    this.subEl = null;
    this.badgeEl = null;
    this.metricsEl = null;
    this.metricKeySig = "";
    this.metricValueEls = [];
    this.equationHostEl = null;
    this.lastEquationSig = "";
    this.citeEl = null;
  }

  setSelection(selection: SelectedEntity, snapshot: StudioFrameSnapshot): void {
    this.currentSelection = selection;
    if (!selection) {
      this.clearMountedDom();
      this.host.hidden = true;
      this.host.replaceChildren();
      return;
    }
    this.host.hidden = false;
    this.render(snapshot);
  }

  update(snapshot: StudioFrameSnapshot): void {
    if (!this.currentSelection || this.host.hidden) {
      return;
    }
    this.render(snapshot);
  }

  private clearMountedDom(): void {
    this.mountedKey = null;
    this.titleEl = null;
    this.subEl = null;
    this.badgeEl = null;
    this.metricsEl = null;
    this.metricKeySig = "";
    this.metricValueEls = [];
    this.equationHostEl = null;
    this.lastEquationSig = "";
    this.citeEl = null;
  }

  private mountShell(
    selectionKey: string,
    title: string,
    subtitle: string,
    badge: PhysicsOriginBadge,
    cookPovId: string | null,
    includeCitation: boolean,
  ): void {
    const fragment = document.createDocumentFragment();

    const head = document.createElement("div");
    head.className = "inspector-head";

    const titleWrap = document.createElement("div");
    const h = document.createElement("h3");
    h.className = "inspector-title";
    h.textContent = title;
    const sub = document.createElement("div");
    sub.className = "inspector-sub";
    sub.textContent = subtitle;
    const badgeEl = document.createElement("span");
    badgeEl.className = originBadgeClassName(badge);
    badgeEl.style.marginTop = "4px";
    badgeEl.textContent = badge;
    titleWrap.append(h, sub, badgeEl);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "btn";
    closeBtn.setAttribute("aria-label", "Close inspector");
    closeBtn.setAttribute("data-testid", "inspector-close-btn");
    closeBtn.textContent = "×";
    closeBtn.onclick = () => this.onClose();

    head.append(titleWrap, closeBtn);
    fragment.appendChild(head);

    const metricsEl = document.createElement("div");
    metricsEl.className = "inspector-metrics";
    fragment.appendChild(metricsEl);

    if (cookPovId !== null) {
      const povBtn = document.createElement("button");
      povBtn.type = "button";
      povBtn.className = "btn-primary";
      povBtn.setAttribute("data-testid", "inspector-pov-btn");
      povBtn.textContent = "Switch to This Chef's First-Person POV";
      povBtn.onclick = () => this.onFocusPov(cookPovId);
      fragment.appendChild(povBtn);
    }

    const equationHostEl = document.createElement("div");
    fragment.appendChild(equationHostEl);

    let citeEl: HTMLParagraphElement | null = null;
    if (includeCitation) {
      citeEl = document.createElement("p");
      citeEl.className = "mono-readout";
      citeEl.style.marginTop = "8px";
      citeEl.style.color = "var(--muted)";
      fragment.appendChild(citeEl);
    }

    this.host.replaceChildren(fragment);
    this.mountedKey = selectionKey;
    this.titleEl = h;
    this.subEl = sub;
    this.badgeEl = badgeEl;
    this.metricsEl = metricsEl;
    this.metricKeySig = "";
    this.metricValueEls = [];
    this.equationHostEl = equationHostEl;
    this.lastEquationSig = "";
    this.citeEl = citeEl;
  }

  private syncMetrics(items: readonly [string, string][]): void {
    if (!this.metricsEl) return;
    const keySig = items.map(([k]) => k).join("\0");
    if (keySig !== this.metricKeySig) {
      this.metricKeySig = keySig;
      this.metricValueEls = [];
      const frag = document.createDocumentFragment();
      for (const [k, v] of items) {
        const cell = document.createElement("div");
        cell.className = "inspector-metric";
        const ke = document.createElement("span");
        ke.className = "inspector-metric-k";
        ke.textContent = k;
        const ve = document.createElement("span");
        ve.className = "inspector-metric-v";
        ve.textContent = v;
        cell.append(ke, ve);
        frag.appendChild(cell);
        this.metricValueEls.push(ve);
      }
      this.metricsEl.replaceChildren(frag);
      return;
    }
    for (let i = 0; i < items.length; i += 1) {
      const ve = this.metricValueEls[i];
      const nextVal = items[i]![1];
      if (ve && ve.textContent !== nextVal) {
        ve.textContent = nextVal;
      }
    }
  }

  private render(snapshot: StudioFrameSnapshot): void {
    const sel = this.currentSelection;
    if (!sel) {
      return;
    }

    if (sel.kind === "fixture") {
      const state = snapshot.equipment.find((e) => e.fixture_id === sel.id);
      if (!state) {
        this.clearMountedDom();
        this.host.hidden = true;
        return;
      }
      const spec = EQUIPMENT_CATALOG[state.archetype_id];
      const selectionKey = `fixture:${state.fixture_id}:${state.archetype_id}:${spec ? 1 : 0}`;
      const title = spec?.display_name ?? state.fixture_id;
      const subtitle = `${state.fixture_id} · ${state.archetype_id}`;

      if (this.mountedKey !== selectionKey) {
        this.mountShell(selectionKey, title, subtitle, snapshot.origin.badge, null, Boolean(spec));
      } else {
        if (this.titleEl && this.titleEl.textContent !== title) this.titleEl.textContent = title;
        if (this.subEl && this.subEl.textContent !== subtitle) this.subEl.textContent = subtitle;
        if (this.badgeEl) {
          const nextClass = originBadgeClassName(snapshot.origin.badge);
          if (this.badgeEl.className !== nextClass) this.badgeEl.className = nextClass;
          if (this.badgeEl.textContent !== snapshot.origin.badge) {
            this.badgeEl.textContent = snapshot.origin.badge;
          }
        }
      }

      const doorDeg = (state.door_angle_rad * 180) / Math.PI;
      const items: [string, string][] = [
        ["Surface Temp", `${state.surface_temp_c.toFixed(1)} °C`],
        ["Core / Interior", `${state.core_temp_c.toFixed(1)} °C`],
        ["Active Firing", `${state.firing_power_kw.toFixed(2)} kW`],
        ["Door Swing", `${doorDeg.toFixed(0)}°`],
        ["Footprint (SI)", spec ? `${spec.width_m.toFixed(2)}×${spec.depth_m.toFixed(2)}×${spec.height_m.toFixed(2)} m` : "—"],
        ["Aisle Min Clear", `${snapshot.clearance.min_clearance_mm} mm`],
      ];
      if (snapshot.origin.wasmExportVerified) {
        if (spec?.category === "hot_cooking") {
          if (snapshot.plume.fuel_mode === "induction" && snapshot.plume.ind_skin_depth_mm !== undefined) {
            items.push(["25kHz Skin Depth", `${snapshot.plume.ind_skin_depth_mm.toFixed(2)} mm`]);
            items.push(["EM Coupling η", `${((snapshot.plume.ind_coupling_eff ?? 0.87) * 100).toFixed(1)}%`]);
          } else if (snapshot.plume.gas_flame_temp_c !== undefined) {
            items.push(["GRI-Mech Flame", `${snapshot.plume.gas_flame_temp_c.toFixed(0)} °C`]);
            items.push(["Gas Pan η / CO", `${((snapshot.plume.gas_pan_efficiency ?? 0.42) * 100).toFixed(0)}% · ${(snapshot.plume.gas_co_ppm ?? 0).toFixed(0)} ppm`]);
          }
        } else if (spec?.category === "ventilation" && snapshot.plume.baffle_grease_eff !== undefined) {
          items.push(["Stokes Grease η", `${(snapshot.plume.baffle_grease_eff * 100).toFixed(0)}%`]);
          items.push(["ISO 7243 T_g/T_nw", `${(snapshot.plume.cook_globe_temp_c ?? 0).toFixed(1)} / ${(snapshot.plume.cook_wet_bulb_c ?? 0).toFixed(1)} °C`]);
          items.push([
            "Plume v / MUA",
            `${(snapshot.plume.plume_velocity_m_s ?? 0).toFixed(2)} m/s · ${snapshot.plume.mua_backdraft_warning ? "BACKDRAFT WARN" : "Balanced"}`,
          ]);
        } else if (spec?.category === "cold_storage" && snapshot.plume.r744_cop !== undefined) {
          const co2Mode = snapshot.plume.r744_is_supercritical
            ? `Transcrit ${(snapshot.plume.r744_p_high_bar ?? 80).toFixed(0)} bar`
            : `Subcrit ${(snapshot.plume.r744_p_high_bar ?? 68).toFixed(0)} bar`;
          items.push(["PR R-744 COP", `${snapshot.plume.r744_cop.toFixed(2)} (${co2Mode})`]);
          items.push(["R-448A / Frost", `COP ${(snapshot.plume.r448a_cop ?? 3.0).toFixed(2)} · ${(snapshot.plume.walkin_frost_mass_kg ?? 0.14).toFixed(2)} kg`]);
          if (snapshot.plume.walkin_infil_sensible_w !== undefined) {
            items.push([
              "Infil Sens / Lat",
              `${Math.round(snapshot.plume.walkin_infil_sensible_w)} / ${Math.round(snapshot.plume.walkin_infil_latent_w ?? 0)} W`,
            ]);
          }
        }
        if (snapshot.plume.eproc_log_e !== undefined) {
          const splPart =
            snapshot.plume.spl_db && snapshot.plume.spl_db > 1
              ? ` · ${snapshot.plume.spl_db.toFixed(0)} dB`
              : "";
          items.push([
            "e-proc / SPL",
            `logE ${snapshot.plume.eproc_log_e.toFixed(2)}${snapshot.plume.eproc_alarm ? " ALARM" : ""}${splPart}`,
          ]);
        }
      }
      this.syncMetrics(items);

      // Select appropriate physical governing equation for this equipment class
      let eqSig: string;
      let buildEq: () => HTMLElement;
      if (spec?.category === "ventilation") {
        eqSig = `vent:${snapshot.plume.convective_heat_kw.toFixed(1)}:${snapshot.plume.heskestad_entrainment_kg_s.toFixed(2)}:${Math.round(snapshot.plume.hood_exhaust_cfm)}:${(snapshot.plume.capture_efficiency * 100).toFixed(0)}`;
        buildEq = () =>
          renderColorizedEquation(
            buildHoodPlumeEquation(
              snapshot.plume.convective_heat_kw,
              snapshot.plume.heskestad_entrainment_kg_s,
              snapshot.plume.hood_exhaust_cfm,
              snapshot.plume.capture_efficiency,
            ),
          );
      } else if (spec?.category === "cold_storage") {
        eqSig = `cold:${Math.round(snapshot.plume.walkin_infiltration_w)}:${state.core_temp_c.toFixed(1)}:${doorDeg.toFixed(0)}`;
        buildEq = () =>
          renderColorizedEquation(
            buildWalkinInfiltrationEquation(
              snapshot.plume.walkin_infiltration_w,
              state.core_temp_c,
              doorDeg,
            ),
          );
      } else {
        eqSig = `hot:${state.surface_temp_c.toFixed(0)}:${state.core_temp_c.toFixed(0)}:${state.firing_power_kw.toFixed(1)}:${(state.maillard_progress * 100).toFixed(0)}`;
        buildEq = () =>
          renderColorizedEquation(
            buildHotCookingEquation(
              state.surface_temp_c,
              state.core_temp_c,
              state.firing_power_kw,
              state.maillard_progress,
            ),
          );
      }
      if (this.equationHostEl && eqSig !== this.lastEquationSig) {
        this.lastEquationSig = eqSig;
        this.equationHostEl.replaceChildren(buildEq());
      }

      if (spec && this.citeEl) {
        const nextCite = snapshot.plume.state_digest_hex
          ? `Spec: ${spec.source_citation} · BLAKE3 ${snapshot.plume.state_digest_hex.slice(0, 12)}…`
          : `Spec: ${spec.source_citation}`;
        if (this.citeEl.textContent !== nextCite) {
          this.citeEl.textContent = nextCite;
        }
      }
    } else {
      const cook = snapshot.cooks.find((c) => c.cook_id === sel.id);
      if (!cook) {
        this.clearMountedDom();
        this.host.hidden = true;
        return;
      }
      const cohort = ANTHROPOMETRIC_COHORTS[cook.cohort];
      const selectionKey = `cook:${cook.cook_id}:${cook.cohort}`;
      const title = cook.role;
      const subtitle = `${cook.cook_id} · ${cohort.cohort_label}`;

      if (this.mountedKey !== selectionKey) {
        this.mountShell(selectionKey, title, subtitle, snapshot.origin.badge, cook.cook_id, false);
      } else {
        if (this.titleEl && this.titleEl.textContent !== title) this.titleEl.textContent = title;
        if (this.subEl && this.subEl.textContent !== subtitle) this.subEl.textContent = subtitle;
        if (this.badgeEl) {
          const nextClass = originBadgeClassName(snapshot.origin.badge);
          if (this.badgeEl.className !== nextClass) this.badgeEl.className = nextClass;
          if (this.badgeEl.textContent !== snapshot.origin.badge) {
            this.badgeEl.textContent = snapshot.origin.badge;
          }
        }
      }

      const items: [string, string][] = [
        ["Local WBGT", `${cook.local_wbgt_c.toFixed(1)} °C`],
        ["Standing Height", `${cohort.standing_height_m.toFixed(3)} m`],
        ["Eye Elevation", `${cohort.eye_height_m.toFixed(3)} m`],
        ["Torso Capsule r", `${Math.round(cohort.torso_capsule_radius_m * 1000)} mm`],
        ["Held Vessel", cook.held_vessel_archetype],
        ["Min Clearance", `${snapshot.clearance.min_clearance_mm} mm`],
      ];
      if (snapshot.origin.wasmExportVerified) {
        if (snapshot.plume.cook_globe_temp_c !== undefined) {
          items.push([
            "ISO 7243 T_g/T_nw",
            `${snapshot.plume.cook_globe_temp_c.toFixed(1)} / ${(snapshot.plume.cook_wet_bulb_c ?? 0).toFixed(1)} °C`,
          ]);
        }
        if (snapshot.plume.spl_db !== undefined) {
          items.push([
            "ISO 532-1 Sound",
            `${snapshot.plume.spl_db.toFixed(0)} dB · ${(snapshot.plume.loudness_sone ?? 0).toFixed(1)} sone`,
          ]);
        }
      }
      this.syncMetrics(items);

      const radiusMm = Math.round(cohort.torso_capsule_radius_m * 1000);
      const eqSig = `cook:${cook.local_wbgt_c.toFixed(1)}:${snapshot.clearance.min_clearance_mm}:${radiusMm}`;
      if (this.equationHostEl && eqSig !== this.lastEquationSig) {
        this.lastEquationSig = eqSig;
        this.equationHostEl.replaceChildren(
          renderColorizedEquation(
            buildErgonomicClearanceEquation(
              cook.local_wbgt_c,
              snapshot.clearance.min_clearance_mm,
              radiusMm,
            ),
          ),
        );
      }
    }
  }
}
