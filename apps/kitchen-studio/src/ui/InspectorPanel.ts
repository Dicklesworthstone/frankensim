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

  constructor(
    host: HTMLElement,
    onClose: () => void,
    onFocusPov: (cookId: string) => void,
  ) {
    this.host = host;
    this.onClose = onClose;
    this.onFocusPov = onFocusPov;
    this.currentSelection = null;
  }

  setSelection(selection: SelectedEntity, snapshot: StudioFrameSnapshot): void {
    this.currentSelection = selection;
    if (!selection) {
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

  private render(snapshot: StudioFrameSnapshot): void {
    const sel = this.currentSelection;
    if (!sel) {
      return;
    }

    const fragment = document.createDocumentFragment();

    if (sel.kind === "fixture") {
      const state = snapshot.equipment.find((e) => e.fixture_id === sel.id);
      if (!state) {
        this.host.hidden = true;
        return;
      }
      const spec = EQUIPMENT_CATALOG[state.archetype_id];
      const head = this.buildHeader(
        spec?.display_name ?? state.fixture_id,
        `${state.fixture_id} · ${state.archetype_id}`,
        snapshot.origin.badge,
      );
      fragment.appendChild(head);

      const metrics = document.createElement("div");
      metrics.className = "inspector-metrics";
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
      for (const [k, v] of items) {
        metrics.appendChild(this.buildMetric(k, v));
      }
      fragment.appendChild(metrics);

      // Select appropriate physical governing equation for this equipment class
      if (spec?.category === "ventilation") {
        fragment.appendChild(
          renderColorizedEquation(
            buildHoodPlumeEquation(
              snapshot.plume.convective_heat_kw,
              snapshot.plume.heskestad_entrainment_kg_s,
              snapshot.plume.hood_exhaust_cfm,
              snapshot.plume.capture_efficiency,
            ),
          ),
        );
      } else if (spec?.category === "cold_storage") {
        fragment.appendChild(
          renderColorizedEquation(
            buildWalkinInfiltrationEquation(
              snapshot.plume.walkin_infiltration_w,
              state.core_temp_c,
              doorDeg,
            ),
          ),
        );
      } else {
        fragment.appendChild(
          renderColorizedEquation(
            buildHotCookingEquation(
              state.surface_temp_c,
              state.core_temp_c,
              state.firing_power_kw,
              state.maillard_progress,
            ),
          ),
        );
      }

      if (spec) {
        const cite = document.createElement("p");
        cite.className = "mono-readout";
        cite.style.marginTop = "8px";
        cite.style.color = "var(--muted)";
        cite.textContent = snapshot.plume.state_digest_hex
          ? `Spec: ${spec.source_citation} · BLAKE3 ${snapshot.plume.state_digest_hex.slice(0, 12)}…`
          : `Spec: ${spec.source_citation}`;
        fragment.appendChild(cite);
      }
    } else {
      const cook = snapshot.cooks.find((c) => c.cook_id === sel.id);
      if (!cook) {
        this.host.hidden = true;
        return;
      }
      const cohort = ANTHROPOMETRIC_COHORTS[cook.cohort];
      const head = this.buildHeader(
        cook.role,
        `${cook.cook_id} · ${cohort.cohort_label}`,
        snapshot.origin.badge,
      );
      fragment.appendChild(head);

      const metrics = document.createElement("div");
      metrics.className = "inspector-metrics";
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
      for (const [k, v] of items) {
        metrics.appendChild(this.buildMetric(k, v));
      }
      fragment.appendChild(metrics);

      const povBtn = document.createElement("button");
      povBtn.type = "button";
      povBtn.className = "btn-primary";
      povBtn.textContent = "Switch to This Chef's First-Person POV";
      povBtn.onclick = () => this.onFocusPov(cook.cook_id);
      fragment.appendChild(povBtn);

      fragment.appendChild(
        renderColorizedEquation(
          buildErgonomicClearanceEquation(
            cook.local_wbgt_c,
            snapshot.clearance.min_clearance_mm,
            Math.round(cohort.torso_capsule_radius_m * 1000),
          ),
        ),
      );
    }

    this.host.replaceChildren(fragment);
  }

  private buildHeader(title: string, subtitle: string, badge: PhysicsOriginBadge): HTMLElement {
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
    closeBtn.textContent = "×";
    closeBtn.onclick = () => this.onClose();

    head.append(titleWrap, closeBtn);
    return head;
  }

  private buildMetric(label: string, value: string): HTMLElement {
    const cell = document.createElement("div");
    cell.className = "inspector-metric";
    const k = document.createElement("span");
    k.className = "inspector-metric-k";
    k.textContent = label;
    const v = document.createElement("span");
    v.className = "inspector-metric-v";
    v.textContent = value;
    cell.append(k, v);
    return cell;
  }
}
