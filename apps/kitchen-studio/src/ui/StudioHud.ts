import { KITCHEN_ARCHETYPES, type ExemplarSlug } from "../sim/KitchenSpecs.ts";
import { STUDIO_PARAM_SPECS, type CanonicalParamKey, type ParamBus } from "../sim/ParamBus.ts";
import { type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { RUSH_SECONDS } from "../sim/TickScheduler.ts";
import { type StudioWasmAdapter } from "../sim/StudioWasmBridge.ts";
import { type ComparisonDiffReport, type ComparisonPresetId } from "../controls/ComparisonEngine.ts";
import { WhatIfPanel } from "../controls/WhatIfPanel.ts";
import { CAMERA_PRESETS, type CameraPresetId } from "../three/CameraController.ts";
import { type OverlayMode } from "../three/Overlays.ts";
import { originBadgeClassName } from "./InspectorPanel.ts";

/**
 * Floating Glass Studio HUD (Mode P Law 2 & Law 5).
 *
 * - Keeps the 3D kitchen model visually primary at all times (`pointer-events: none` shell)
 * - Exemplar switcher across all 5 canonical commercial kitchen archetypes
 * - 6 Camera Preset buttons + 4 Real-Physics Overlay mode toggles + 48 kHz WASM Audio toggle
 * - Play / Pause, Speed selector, 180 s rush timeline scrubber & live SI KPI strip
 * - Collapsible interactive physics parameter drawer bound to ParamBus
 * - Hide UI toggle (icon-only on narrow mobile <= 640px; clean 375px layout).
 */

export interface StudioHudActions {
  readonly onSelectExemplar: (slug: ExemplarSlug) => void;
  readonly onSelectOverlay: (mode: OverlayMode) => void;
  readonly onSelectCamera: (preset: CameraPresetId) => void;
  readonly onTogglePlay: () => void;
  readonly onStepFrame?: () => void;
  readonly onSeek: (timeSec: number) => void;
  readonly onParamChange: (key: CanonicalParamKey, value: number) => void;
  readonly onRefreshFromParams?: () => void;
  readonly onToggleAudio?: () => boolean;
  readonly getWasmAdapter?: () => StudioWasmAdapter | null;
}

const OVERLAY_SPECS: readonly { readonly id: OverlayMode; readonly label: string }[] = [
  { id: "pbr", label: "Normal" },
  { id: "thermal", label: "Heat map" },
  { id: "airflow", label: "Air flow" },
  { id: "collision", label: "Collisions" },
];

export class StudioHud {
  private readonly host: HTMLElement;
  private readonly paramBus: ParamBus;
  private readonly actions: StudioHudActions;
  private readonly cleanupFns: (() => void)[];

  private exemplarSelect!: HTMLSelectElement;
  private originBadgeEl!: HTMLSpanElement;
  private playBtn!: HTMLButtonElement;
  private timeReadout!: HTMLSpanElement;
  private timelineSlider!: HTMLInputElement;
  private paramsDrawer!: HTMLElement;
  private thermalLegend!: HTMLElement;
  private kpiCaptureEl!: HTMLSpanElement;
  private kpiWbgtEl!: HTMLSpanElement;
  private kpiClearEl!: HTMLSpanElement;
  private kpiWalkinEl!: HTMLSpanElement;
  private readonly overlayButtons: Map<OverlayMode, HTMLButtonElement>;
  private readonly cameraButtons: Map<CameraPresetId, HTMLButtonElement>;
  private readonly speedButtons: Map<number, HTMLButtonElement>;
  private readonly paramInputs: Map<CanonicalParamKey, { input: HTMLInputElement; readout: HTMLSpanElement }>;
  private whatIfPanel!: WhatIfPanel;
  private whatIfToggleBtn!: HTMLButtonElement;
  private compareToggleBtn!: HTMLButtonElement;
  private audioToggleBtn!: HTMLButtonElement;

  private hudHidden: boolean;
  private paramsOpen: boolean;

  constructor(host: HTMLElement, paramBus: ParamBus, actions: StudioHudActions) {
    this.host = host;
    this.paramBus = paramBus;
    this.actions = actions;
    this.cleanupFns = [];
    this.overlayButtons = new Map();
    this.cameraButtons = new Map();
    this.speedButtons = new Map();
    this.paramInputs = new Map();
    this.hudHidden = false;
    this.paramsOpen = false;

    this.whatIfPanel = new WhatIfPanel(this.paramBus, "fast-casual-v1", {
      onParamUpdated: () => {
        this.syncParamSlidersFromBus();
        this.actions.onRefreshFromParams?.();
      },
      onCompareModeChanged: (enabled) => {
        this.compareToggleBtn?.setAttribute("aria-pressed", enabled ? "true" : "false");
      },
      getWasmAdapter: () => this.actions.getWasmAdapter?.() ?? null,
    });

    this.buildDom();
  }

  private listen<K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    handler: (ev: HTMLElementEventMap[K]) => void,
  ): void {
    el.addEventListener(type, handler);
    this.cleanupFns.push(() => el.removeEventListener(type, handler));
  }

  setHudHidden(hidden: boolean): void {
    this.hudHidden = hidden;
    this.host.classList.toggle("hud-hidden", hidden);
  }

  isHudHidden(): boolean {
    return this.hudHidden;
  }

  setActiveOverlay(mode: OverlayMode): void {
    for (const [id, btn] of this.overlayButtons) {
      btn.setAttribute("aria-pressed", id === mode ? "true" : "false");
    }
    this.thermalLegend.hidden = mode !== "thermal";
  }

  setActiveCamera(preset: CameraPresetId): void {
    for (const [id, btn] of this.cameraButtons) {
      btn.setAttribute("aria-pressed", id === preset ? "true" : "false");
    }
  }

  setActiveExemplar(slug: ExemplarSlug): void {
    this.exemplarSelect.value = slug;
    this.whatIfPanel.setExemplar(slug);
    this.syncParamSlidersFromBus();
  }

  setWhatIfOpen(open: boolean): void {
    this.whatIfPanel.setWhatIfOpen(open);
    this.whatIfToggleBtn.setAttribute("aria-pressed", open ? "true" : "false");
  }

  setComparisonMode(enabled: boolean, preset?: ComparisonPresetId): void {
    this.whatIfPanel.setCompareMode(enabled, preset);
    this.compareToggleBtn.setAttribute("aria-pressed", enabled ? "true" : "false");
    this.actions.onRefreshFromParams?.();
  }

  getComparisonReport(): ComparisonDiffReport | null {
    return this.whatIfPanel.getComparisonReport();
  }

  setPaused(paused: boolean): void {
    this.playBtn.textContent = paused ? "▶ Play" : "❚❚ Pause";
    this.playBtn.setAttribute("aria-pressed", paused ? "false" : "true");
  }

  setAudioPlaying(playing: boolean): void {
    this.audioToggleBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    this.audioToggleBtn.textContent = playing ? "🔊 48kHz" : "🔇 Audio";
  }

  syncParamSlidersFromBus(): void {
    for (const spec of STUDIO_PARAM_SPECS) {
      const pair = this.paramInputs.get(spec.key);
      if (!pair) {
        continue;
      }
      const val = this.paramBus.get(spec.key);
      pair.input.value = String(val);
      pair.readout.textContent = `${val} ${spec.unit}`;
    }
    const spd = this.paramBus.get("playback_speed");
    for (const [sVal, sBtn] of this.speedButtons) {
      sBtn.setAttribute("aria-pressed", Math.abs(spd - sVal) < 0.01 ? "true" : "false");
    }
    this.whatIfPanel.syncControlsFromBus();
  }

  updateTelemetry(snapshot: StudioFrameSnapshot): void {
    this.originBadgeEl.className = originBadgeClassName(snapshot.origin.badge);
    this.originBadgeEl.textContent = snapshot.origin.badge;
    this.originBadgeEl.title = snapshot.origin.detail;

    const etaPct = snapshot.plume.capture_efficiency * 100;
    this.kpiCaptureEl.textContent = `${etaPct.toFixed(0)}%`;
    this.kpiCaptureEl.className = `kpi-val ${etaPct >= 85 ? "kpi-val--ok" : etaPct >= 65 ? "kpi-val--warn" : "kpi-val--danger"}`;

    const wbgt = snapshot.plume.upper_zone_wbgt_c;
    this.kpiWbgtEl.textContent = `${wbgt.toFixed(1)}°C`;
    this.kpiWbgtEl.className = `kpi-val ${wbgt <= 28.5 ? "kpi-val--ok" : wbgt <= 31.5 ? "kpi-val--warn" : "kpi-val--danger"}`;

    const clearMm = snapshot.clearance.min_clearance_mm;
    this.kpiClearEl.textContent = `${clearMm} mm`;
    this.kpiClearEl.className = `kpi-val ${clearMm >= 650 ? "kpi-val--ok" : clearMm >= 350 ? "kpi-val--warn" : "kpi-val--danger"}`;

    const wiTemp = snapshot.plume.walkin_air_temp_c;
    this.kpiWalkinEl.textContent = `${wiTemp.toFixed(1)}°C`;
    this.kpiWalkinEl.className = `kpi-val ${wiTemp <= 5.0 ? "kpi-val--ok" : wiTemp <= 6.5 ? "kpi-val--warn" : "kpi-val--danger"}`;

    const sec = snapshot.sim_time_sec;
    const mins = Math.floor(sec / 60);
    const rem = Math.floor(sec % 60);
    this.timeReadout.textContent = `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")} / 03:00`;
    if (document.activeElement !== this.timelineSlider) {
      this.timelineSlider.value = sec.toFixed(1);
    }
    this.whatIfPanel.updateFromSnapshot(snapshot);
  }

  private buildDom(): void {
    // Restore button visible only when HUD is collapsed
    const restoreWrap = document.createElement("div");
    restoreWrap.className = "hud-restore-wrap";
    const restoreBtn = document.createElement("button");
    restoreBtn.type = "button";
    restoreBtn.className = "btn-primary";
    restoreBtn.setAttribute("data-testid", "show-ui-btn");
    restoreBtn.textContent = "Show HUD";
    this.listen(restoreBtn, "click", () => this.setHudHidden(false));
    restoreWrap.appendChild(restoreBtn);

    // --- TOP ROW ---
    const topRow = document.createElement("div");
    topRow.className = "hud-top-row hud-collapsible";

    // Top-Left: Brand + Exemplar Switcher + KPI Strip
    const brandCard = document.createElement("section");
    brandCard.className = "glass-card hud-brand-card";
    brandCard.setAttribute("aria-label", "Kitchen Exemplar & Telemetry");

    const headerLine = document.createElement("div");
    headerLine.className = "hud-header-line";
    const title = document.createElement("h1");
    title.className = "hud-title";
    title.textContent = "FrankenSim Kitchen Studio";
    this.originBadgeEl = document.createElement("span");
    this.originBadgeEl.className = "origin-badge origin-badge--surrogate";
    this.originBadgeEl.setAttribute("data-testid", "origin-badge");
    this.originBadgeEl.textContent = "Page Model [Not Validated]";
    headerLine.append(title, this.originBadgeEl);

    const switcherRow = document.createElement("div");
    switcherRow.className = "hud-controls-row";
    this.exemplarSelect = document.createElement("select");
    this.exemplarSelect.className = "hud-select";
    this.exemplarSelect.setAttribute("aria-label", "Select commercial kitchen exemplar");
    this.exemplarSelect.setAttribute("data-testid", "exemplar-select");
    for (const arch of KITCHEN_ARCHETYPES) {
      const opt = document.createElement("option");
      opt.value = arch.slug;
      opt.textContent = arch.display_name;
      this.exemplarSelect.appendChild(opt);
    }
    this.listen(this.exemplarSelect, "change", () => {
      this.actions.onSelectExemplar(this.exemplarSelect.value as ExemplarSlug);
    });
    switcherRow.appendChild(this.exemplarSelect);

    // 4-cell KPI strip
    const kpiStrip = document.createElement("div");
    kpiStrip.className = "kpi-strip";
    const mkKpi = (label: string, testId: string, meaning: string): HTMLSpanElement => {
      const cell = document.createElement("div");
      cell.className = "kpi-cell";
      cell.title = meaning;
      const lbl = document.createElement("span");
      lbl.className = "kpi-label";
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "kpi-val";
      val.setAttribute("data-testid", testId);
      val.textContent = "—";
      cell.append(lbl, val);
      kpiStrip.appendChild(cell);
      return val;
    };
    this.kpiCaptureEl = mkKpi("Hood catch", "kpi-capture", "Share of the hot plume over the cooking line that the hood captures");
    this.kpiWbgtEl = mkKpi("Heat stress", "kpi-wbgt", "Wet-bulb globe temperature (WBGT) of the upper air layer, an index of heat stress");
    this.kpiClearEl = mkKpi("Least gap", "kpi-clearance", "Smallest gap at this moment between people, equipment, open doors and walls");
    this.kpiWalkinEl = mkKpi("Walk-in air", "kpi-walkin", "Air temperature in the walk-in cooler");

    brandCard.append(headerLine, switcherRow, kpiStrip);

    // Top-Right: Overlay Mode Toggles + 6 Camera Presets + Hide UI Button
    const rightCol = document.createElement("div");
    rightCol.className = "hud-toolbar-right";

    const overlayCard = document.createElement("div");
    overlayCard.className = "glass-card toolbar-group";
    overlayCard.setAttribute("role", "group");
    overlayCard.setAttribute("aria-label", "Physics Overlay Modes");

    for (const ov of OVERLAY_SPECS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip";
      btn.setAttribute("aria-pressed", ov.id === "pbr" ? "true" : "false");
      btn.setAttribute("data-overlay", ov.id);
      btn.textContent = ov.label;
      this.listen(btn, "click", () => this.actions.onSelectOverlay(ov.id));
      this.overlayButtons.set(ov.id, btn);
      overlayCard.appendChild(btn);
    }

    this.audioToggleBtn = document.createElement("button");
    this.audioToggleBtn.type = "button";
    this.audioToggleBtn.className = "btn-chip btn-chip--verdigris";
    this.audioToggleBtn.setAttribute("aria-pressed", "false");
    this.audioToggleBtn.setAttribute("data-testid", "audio-toggle");
    this.audioToggleBtn.title = "Toggle 48 kHz FrankenSim Kitchen Acoustics (fs-modal + fs-aeroac + ISO 532-1)";
    this.audioToggleBtn.textContent = "🔇 Audio";
    this.listen(this.audioToggleBtn, "click", () => {
      const playing = this.actions.onToggleAudio?.() ?? false;
      this.setAudioPlaying(playing);
    });
    overlayCard.appendChild(this.audioToggleBtn);

    const hideBtn = document.createElement("button");
    hideBtn.type = "button";
    hideBtn.className = "btn";
    hideBtn.setAttribute("aria-label", "Hide HUD");
    hideBtn.setAttribute("data-testid", "hide-ui-btn");
    hideBtn.innerHTML = `<span aria-hidden="true">◫</span><span class="btn-hide-label"> Hide UI</span>`;
    this.listen(hideBtn, "click", () => this.setHudHidden(true));
    overlayCard.appendChild(hideBtn);

    const camCard = document.createElement("div");
    camCard.className = "glass-card toolbar-group";
    camCard.setAttribute("role", "group");
    camCard.setAttribute("aria-label", "Camera Presets");
    for (const cam of CAMERA_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip btn-chip--verdigris";
      btn.setAttribute("aria-pressed", cam.id === "isometric" ? "true" : "false");
      btn.setAttribute("data-camera", cam.id);
      btn.title = cam.label;
      btn.textContent = cam.shortLabel;
      this.listen(btn, "click", () => this.actions.onSelectCamera(cam.id));
      this.cameraButtons.set(cam.id, btn);
      camCard.appendChild(btn);
    }

    rightCol.append(overlayCard, camCard);
    topRow.append(brandCard, rightCol);

    // --- BOTTOM ROW ---
    const bottomRow = document.createElement("div");
    bottomRow.className = "hud-bottom-row hud-collapsible";

    // Bottom-Left: Playback + Timeline + Collapsible Physics Controls
    const timelineCard = document.createElement("section");
    timelineCard.className = "glass-card timeline-card";
    timelineCard.setAttribute("aria-label", "Playback & Physics Controls");

    const tlRow = document.createElement("div");
    tlRow.className = "timeline-row";
    this.playBtn = document.createElement("button");
    this.playBtn.type = "button";
    this.playBtn.className = "btn";
    this.playBtn.setAttribute("data-testid", "play-toggle");
    this.playBtn.textContent = "❚❚ Pause";
    this.listen(this.playBtn, "click", () => this.actions.onTogglePlay());

    this.timelineSlider = document.createElement("input");
    this.timelineSlider.type = "range";
    this.timelineSlider.className = "timeline-slider";
    this.timelineSlider.min = "0";
    this.timelineSlider.max = String(RUSH_SECONDS);
    this.timelineSlider.step = "0.5";
    this.timelineSlider.value = "0";
    this.timelineSlider.setAttribute("aria-label", "Simulation rush timeline seconds");
    this.listen(this.timelineSlider, "input", () => {
      this.actions.onSeek(Number(this.timelineSlider.value));
    });

    this.timeReadout = document.createElement("span");
    this.timeReadout.className = "mono-readout";
    this.timeReadout.textContent = "00:00 / 03:00";

    const stepBtn = document.createElement("button");
    stepBtn.type = "button";
    stepBtn.className = "btn";
    stepBtn.setAttribute("data-testid", "step-frame-btn");
    stepBtn.title = "Advance single simulation frame (+1/60 s)";
    stepBtn.textContent = "+1f";
    this.listen(stepBtn, "click", () => this.actions.onStepFrame?.());

    const speedStrip = document.createElement("div");
    speedStrip.className = "speed-strip";
    for (const spd of [0.25, 1, 4, 16]) {
      const sb = document.createElement("button");
      sb.type = "button";
      sb.className = "btn-chip";
      sb.setAttribute("data-speed", String(spd));
      sb.setAttribute("aria-pressed", spd === 1 ? "true" : "false");
      sb.textContent = `${spd}×`;
      this.listen(sb, "click", () => {
        this.actions.onParamChange("playback_speed", spd);
        this.syncParamSlidersFromBus();
      });
      this.speedButtons.set(spd, sb);
      speedStrip.appendChild(sb);
    }

    this.whatIfToggleBtn = document.createElement("button");
    this.whatIfToggleBtn.type = "button";
    this.whatIfToggleBtn.className = "btn-chip";
    this.whatIfToggleBtn.setAttribute("data-testid", "whatif-toggle");
    this.whatIfToggleBtn.setAttribute("aria-pressed", "false");
    this.whatIfToggleBtn.textContent = "What-If";
    this.listen(this.whatIfToggleBtn, "click", () => {
      const next = !this.whatIfPanel.isWhatIfOpen();
      this.setWhatIfOpen(next);
    });

    this.compareToggleBtn = document.createElement("button");
    this.compareToggleBtn.type = "button";
    this.compareToggleBtn.className = "btn-chip btn-chip--verdigris";
    this.compareToggleBtn.setAttribute("data-testid", "compare-toggle");
    this.compareToggleBtn.setAttribute("aria-pressed", "false");
    this.compareToggleBtn.textContent = "Compare";
    this.listen(this.compareToggleBtn, "click", () => {
      this.setComparisonMode(!this.whatIfPanel.isCompareMode());
    });

    const paramsToggle = document.createElement("button");
    paramsToggle.type = "button";
    paramsToggle.className = "btn";
    paramsToggle.setAttribute("data-testid", "params-toggle");
    paramsToggle.textContent = "Controls";
    this.listen(paramsToggle, "click", () => {
      this.paramsOpen = !this.paramsOpen;
      this.paramsDrawer.hidden = !this.paramsOpen;
      paramsToggle.setAttribute("aria-pressed", this.paramsOpen ? "true" : "false");
    });

    tlRow.append(
      this.playBtn,
      stepBtn,
      this.timelineSlider,
      this.timeReadout,
      speedStrip,
      this.whatIfToggleBtn,
      this.compareToggleBtn,
      paramsToggle,
    );

    this.paramsDrawer = document.createElement("div");
    this.paramsDrawer.className = "param-drawer";
    this.paramsDrawer.hidden = true;
    for (const spec of STUDIO_PARAM_SPECS.slice(0, 6)) {
      const field = document.createElement("label");
      field.className = "param-field";
      const head = document.createElement("div");
      head.className = "param-field-head";
      const lbl = document.createElement("span");
      lbl.textContent = spec.label;
      const readout = document.createElement("span");
      readout.className = "mono-readout";
      const val = this.paramBus.get(spec.key);
      readout.textContent = `${val} ${spec.unit}`;
      head.append(lbl, readout);

      const input = document.createElement("input");
      input.type = "range";
      input.min = String(spec.min);
      input.max = String(spec.max);
      input.step = String(spec.step);
      input.value = String(val);
      input.setAttribute("data-param", spec.key);
      this.listen(input, "input", () => {
        const nextVal = Number(input.value);
        readout.textContent = `${nextVal} ${spec.unit}`;
        this.actions.onParamChange(spec.key, nextVal);
      });

      this.paramInputs.set(spec.key, { input, readout });
      field.append(head, input);
      this.paramsDrawer.appendChild(field);
    }

    timelineCard.append(tlRow, this.whatIfPanel.whatIfDrawer, this.paramsDrawer);

    // Bottom-Right: Thermal IR Scale Bar (auto-shown in Thermal IR overlay mode)
    this.thermalLegend = document.createElement("div");
    this.thermalLegend.className = "glass-card thermal-legend";
    this.thermalLegend.hidden = true;
    this.thermalLegend.setAttribute("data-testid", "thermal-legend");
    const legTitle = document.createElement("div");
    legTitle.className = "kpi-label";
    legTitle.textContent = "Thermal IR Surface Scale (Inferno)";
    const bar = document.createElement("div");
    bar.className = "thermal-bar";
    const ticks = document.createElement("div");
    ticks.className = "thermal-ticks";
    for (const t of ["20°C", "100°C", "185°C", "270°C", "350°C"]) {
      const sp = document.createElement("span");
      sp.textContent = t;
      ticks.appendChild(sp);
    }
    this.thermalLegend.append(legTitle, bar, ticks);

    bottomRow.append(timelineCard, this.thermalLegend);
    this.host.replaceChildren(restoreWrap, topRow, this.whatIfPanel.compareOverlay, bottomRow);
  }

  dispose(): void {
    this.whatIfPanel.dispose();
    for (const off of this.cleanupFns) {
      off();
    }
    this.cleanupFns.length = 0;
  }
}
