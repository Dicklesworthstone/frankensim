import { KITCHEN_ARCHETYPES, type ExemplarSlug } from "./sim/KitchenSpecs.ts";
import { ParamBus, type CanonicalParamKey } from "./sim/ParamBus.ts";
import { type StudioWasmStatus } from "./sim/StudioWasmBridge.ts";
import { type ComparisonDiffReport, type ComparisonPresetId } from "./controls/ComparisonEngine.ts";
import { type CameraPresetId } from "./three/CameraController.ts";
import { type OverlayMode } from "./three/Overlays.ts";
import { ThreeStudioScene, type StudioAssetStatus } from "./three/ThreeStudioScene.ts";
import { InspectorPanel } from "./ui/InspectorPanel.ts";
import { StudioHud } from "./ui/StudioHud.ts";

/**
 * FrankenSim Kitchen Studio Entry Point (`KM10.7` + `KM10.9`).
 *
 * Mounts ThreeStudioScene once, wires ParamBus + StudioHud + WhatIfPanel + InspectorPanel
 * to one single source of truth, binds live canonical 5-exemplar & 3-staff-rig assets,
 * honors query string shortcuts (?exemplar=&overlay=&camera=), and disposes every WebGL &
 * DOM resource deterministically on pagehide.
 */

interface KitchenStudioDebugBridge {
  getExemplar(): ExemplarSlug;
  getOverlay(): OverlayMode;
  getCamera(): CameraPresetId;
  getFrameCount(): number;
  getSnapshot(): ReturnType<ThreeStudioScene["getSnapshot"]>;
  getAssetStatus(): StudioAssetStatus;
  getWasmStatus(): StudioWasmStatus;
  getRendererMemoryInfo(): { readonly geometries: number; readonly textures: number };
  waitForAssetsReady(): Promise<void>;
  waitForWasmReady(): Promise<StudioWasmStatus>;
  toggleAudio(): boolean;
  selectFixture(fixtureId: string): void;
  setOverlay(mode: OverlayMode): void;
  setCamera(preset: CameraPresetId): void;
  setExemplar(slug: ExemplarSlug): void;
  setParam(key: CanonicalParamKey, value: number): void;
  setComparisonMode(enabled: boolean, preset?: ComparisonPresetId): void;
  getComparisonReport(): ComparisonDiffReport | null;
  stepSingleFrame(): void;
}

declare global {
  interface Window {
    __KITCHEN_STUDIO__?: KitchenStudioDebugBridge;
  }
}

function resolveInitialExemplar(params: URLSearchParams): ExemplarSlug {
  const q = params.get("exemplar");
  const found = KITCHEN_ARCHETYPES.find((a) => a.slug === q);
  return found ? found.slug : "fast-casual-v1";
}

function boot(): void {
  const viewportShell = document.getElementById("viewport-shell");
  const canvas = document.getElementById("studio-canvas") as HTMLCanvasElement | null;
  const hudHost = document.getElementById("hud-overlay");
  const inspectorHost = document.getElementById("inspector-dock");
  const fallbackBox = document.getElementById("webgl-fallback");
  const fallbackReason = document.getElementById("webgl-fallback-reason");
  const retryBtn = document.getElementById("webgl-retry-btn");

  if (!viewportShell || !canvas || !hudHost || !inspectorHost) {
    throw new Error("FrankenSim Kitchen Studio: missing required DOM mount nodes");
  }

  const query = new URLSearchParams(window.location.search);
  const initialExemplar = resolveInitialExemplar(query);
  const paramBus = new ParamBus();

  let studio: ThreeStudioScene;
  let hud: StudioHud;
  let inspector: InspectorPanel;

  try {
    inspector = new InspectorPanel(
      inspectorHost,
      () => studio.selectEntity(null),
      (cookId) => {
        studio.selectEntity({ kind: "cook", id: cookId });
        studio.setCameraPreset("chef_pov");
        hud.setActiveCamera("chef_pov");
      },
    );

    studio = new ThreeStudioScene(viewportShell, canvas, paramBus, initialExemplar, {
      onSnapshot: (snap) => {
        hud.updateTelemetry(snap);
        inspector.update(snap);
      },
      onSelectEntity: (entity) => {
        inspector.setSelection(entity, studio.getSnapshot());
      },
      onContextLost: (reason) => {
        if (fallbackBox && fallbackReason) {
          fallbackReason.textContent = reason;
          fallbackBox.hidden = false;
        }
      },
      onContextRestored: () => {
        if (fallbackBox) {
          fallbackBox.hidden = true;
        }
      },
    });

    hud = new StudioHud(hudHost, paramBus, {
      onSelectExemplar: (slug) => {
        studio.switchExemplar(slug);
        hud.setActiveExemplar(slug);
      },
      onSelectOverlay: (mode) => {
        studio.setOverlayMode(mode);
        hud.setActiveOverlay(mode);
      },
      onSelectCamera: (preset) => {
        studio.setCameraPreset(preset);
        hud.setActiveCamera(preset);
      },
      onTogglePlay: () => {
        const nextPaused = !studio.isPaused();
        studio.setPaused(nextPaused);
        hud.setPaused(nextPaused);
      },
      onStepFrame: () => {
        studio.stepSingleFrame();
        hud.setPaused(true);
      },
      onSeek: (timeSec) => {
        studio.seekToSeconds(timeSec);
      },
      onParamChange: (key, value) => {
        paramBus.set(key, value);
        studio.refreshFromParams();
      },
      onRefreshFromParams: () => {
        studio.refreshFromParams();
      },
      onNativeVerified: (verified) => {
        studio.setNativeVerified(verified);
      },
      onToggleAudio: () => studio.toggleAudio(),
      getWasmAdapter: () => studio.getWasmAdapter(),
    });

    hud.setActiveExemplar(initialExemplar);
    hud.updateTelemetry(studio.getSnapshot());

    const initialOverlay = query.get("overlay") as OverlayMode | null;
    if (initialOverlay && ["pbr", "thermal", "airflow", "collision"].includes(initialOverlay)) {
      studio.setOverlayMode(initialOverlay);
      hud.setActiveOverlay(initialOverlay);
    }
    const initialCam = query.get("camera") as CameraPresetId | null;
    if (initialCam && ["isometric", "cookline", "pass", "coldchain", "chef_pov", "security_4k"].includes(initialCam)) {
      studio.setCameraPreset(initialCam);
      hud.setActiveCamera(initialCam);
    }
    if (query.get("hud") === "0") {
      hud.setHudHidden(true);
    }

    window.__KITCHEN_STUDIO__ = {
      getExemplar: () => studio.getExemplar(),
      getOverlay: () => studio.getOverlayMode(),
      getCamera: () => studio.getCameraPreset(),
      getFrameCount: () => studio.getFrameCount(),
      getSnapshot: () => studio.getSnapshot(),
      getAssetStatus: () => studio.getAssetStatus(),
      getWasmStatus: () => studio.getWasmStatus(),
      getRendererMemoryInfo: () => studio.getRendererMemoryInfo(),
      waitForAssetsReady: () => studio.waitForAssetsReady(),
      waitForWasmReady: () => studio.waitForWasmReady(),
      toggleAudio: () => studio.toggleAudio(),
      selectFixture: (fixtureId: string) => studio.selectEntity({ kind: "fixture", id: fixtureId }),
      setOverlay: (mode: OverlayMode) => {
        studio.setOverlayMode(mode);
        hud.setActiveOverlay(mode);
      },
      setCamera: (preset: CameraPresetId) => {
        studio.setCameraPreset(preset);
        hud.setActiveCamera(preset);
      },
      setExemplar: (slug: ExemplarSlug) => {
        studio.switchExemplar(slug);
        hud.setActiveExemplar(slug);
      },
      setParam: (key: CanonicalParamKey, value: number) => {
        paramBus.set(key, value);
        hud.syncParamSlidersFromBus();
        studio.refreshFromParams();
      },
      setComparisonMode: (enabled: boolean, preset?: ComparisonPresetId) => {
        hud.setComparisonMode(enabled, preset);
      },
      getComparisonReport: () => hud.getComparisonReport(),
      stepSingleFrame: () => {
        studio.stepSingleFrame();
        hud.setPaused(true);
      },
    };

    const onRetry = (): void => {
      window.location.reload();
    };
    const onTeardown = (): void => {
      retryBtn?.removeEventListener("click", onRetry);
      window.removeEventListener("pagehide", onTeardown);
      hud.dispose();
      studio.dispose();
    };
    retryBtn?.addEventListener("click", onRetry);
    window.addEventListener("pagehide", onTeardown);
  } catch (err) {
    if (fallbackBox && fallbackReason) {
      fallbackReason.textContent = err instanceof Error ? err.message : String(err);
      fallbackBox.hidden = false;
    }
  }
}

boot();
