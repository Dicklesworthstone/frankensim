import { KitchenAudioPlayer, KitchenWorkerClient, type LabId, type LabSnapshot } from "./sim/LabBridge.ts";
import { LabStudioScene } from "./three/LabStudioScene.ts";
import { LabHud, type LabUiConfigState } from "./ui/LabHud.ts";

/**
 * FrankenSim Kitchen Lab Entry Point (`frankensim.org/kitchen`, 21-crate WASM Digital Twin).
 */

interface KitchenLabDebugBridge {
  getFrameCount(): number;
  getSnapshot(): LabSnapshot | null;
  selectLab(lab: LabId): void;
  triggerDeglaze(): void;
  triggerKnifeCut(): void;
  setSurrogate(enabled: boolean): void;
}

declare global {
  interface Window {
    __KITCHEN_LAB__?: KitchenLabDebugBridge;
  }
}

function packWorkerConfig(s: LabUiConfigState): Record<string, unknown> {
  return {
    stove: {
      source: s.stoveSource,
      pan: s.stovePan,
      fat: s.stoveFat,
      powerFrac: s.stovePowerFrac,
      steakMassG: s.steakMassG,
      ambientPressurePa: s.ambientPressurePa,
      panLiftMm: s.panLiftMm,
      hoodCfm: s.hoodCfm,
      crossdraftMS: s.crossdraftMS,
    },
    oven: {
      cavityTempC: s.ovenTempC,
      steamRh: s.ovenSteamRh,
      fanSpeed: s.ovenFanSpeed,
      hydration: s.ovenHydration,
      microwavePowerW: s.microwavePowerW,
      microwavePulsed: s.microwavePulsed,
      trayEdgeM: s.trayEdgeM,
      ambientPressurePa: s.ambientPressurePa,
    },
    walkin: {
      panCount: s.walkinPanCount,
      panDepthIn: s.walkinPanDepthIn,
      kitchenAmbientC: s.walkinAmbientC,
      doorOpenFrac: s.walkinDoorOpenFrac,
      stripCurtain: s.walkinStripCurtain,
      refrigerant: s.walkinRefrigerant,
      condenserFouling: s.walkinFouling,
    },
    carrier: {
      ventFraction: s.carrierVentFraction,
      ambientC: s.carrierAmbientC,
      foodMassKg: s.carrierFoodMassKg,
    },
    prep: {
      food: s.prepFood,
      slicePushXi: s.prepSlicePushXi,
      bladeWearCuts: s.prepBladeWearCuts,
      splitStages: s.prepSplitStages,
      aisleWidthIn: s.prepAisleWidthIn,
    },
  };
}

function boot(): void {
  const viewportShell = document.getElementById("viewport-shell");
  const canvas = document.getElementById("lab-canvas") as HTMLCanvasElement | null;
  const hudHost = document.getElementById("lab-hud");
  const fallbackBox = document.getElementById("webgl-fallback");
  const fallbackReason = document.getElementById("webgl-fallback-reason");
  const retryBtn = document.getElementById("webgl-retry-btn");

  if (!viewportShell || !canvas || !hudHost) {
    throw new Error("FrankenSim Kitchen Lab: missing mount nodes");
  }

  let scene: LabStudioScene | undefined;
  let hud: LabHud;
  let worker: KitchenWorkerClient;
  let audio: KitchenAudioPlayer;

  try {
    audio = new KitchenAudioPlayer((frames) => worker.requestAudioBlock(frames));

    let lastPacked: ReturnType<typeof packWorkerConfig> | null = null;
    const diffWorkerConfig = (cfg: LabUiConfigState): Record<string, unknown> => {
      const next = packWorkerConfig(cfg);
      if (!lastPacked) {
        lastPacked = next;
        return next;
      }
      const patch: Record<string, unknown> = {};
      for (const key of ["stove", "oven", "walkin", "carrier", "prep"] as const) {
        if (JSON.stringify(next[key]) !== JSON.stringify(lastPacked[key])) {
          patch[key] = next[key];
        }
      }
      lastPacked = next;
      return patch;
    };

    hud = new LabHud(hudHost, {
      onSelectLab: (lab) => {
        scene?.setActiveLab(lab);
        worker.selectLab(lab);
      },
      onConfigChange: (cfg, reset) => {
        const patch = diffWorkerConfig(cfg);
        if (Object.keys(patch).length > 0 || reset) {
          worker.updateConfig(patch, reset);
        }
      },
      onDeglaze: () => worker.triggerDeglaze(120),
      onKnifeCut: () => {
        lastPacked = packWorkerConfig(hud.state);
        worker.triggerKnifeCut();
      },
      onToggleSurrogate: (enabled) => worker.setSurrogate(enabled),
      onToggleAudio: () => audio.toggle(),
      onTogglePause: () => {
        if (!scene) return;
        const next = !scene.isPaused();
        scene.setPaused(next);
        hud.setPaused(next);
      },
      onReset: () => worker.resetSim(),
    });
    lastPacked = packWorkerConfig(hud.state);

    worker = new KitchenWorkerClient(
      (snap) => {
        hud.updateSnapshot(snap);
        scene?.applySnapshot(snap, {
          panCount: hud.state.walkinPanCount,
          panDepthIn: hud.state.walkinPanDepthIn,
          ventFraction: hud.state.carrierVentFraction,
          steamRh: hud.state.ovenSteamRh,
          fanSpeed: hud.state.ovenFanSpeed,
          source: hud.state.stoveSource,
          panLiftMm: hud.state.panLiftMm,
          stripCurtain: hud.state.walkinStripCurtain,
          microwavePowerW: hud.state.microwavePowerW,
          prepFood: hud.state.prepFood,
        });
      },
      (pcm) => audio.enqueuePcm(pcm),
    );

    const mountedScene = new LabStudioScene(
      viewportShell,
      canvas,
      (dtS) => worker.step(dtS),
      (reason) => {
        if (fallbackBox && fallbackReason) {
          fallbackReason.textContent = reason;
          fallbackBox.hidden = false;
        }
      },
      () => {
        if (fallbackBox) fallbackBox.hidden = true;
      },
    );
    scene = mountedScene;

    window.__KITCHEN_LAB__ = {
      getFrameCount: () => mountedScene.getFrameCount(),
      getSnapshot: () => worker.getLatest(),
      selectLab: (lab) => {
        hud.setActiveLab(lab);
        mountedScene.setActiveLab(lab);
        worker.selectLab(lab);
      },
      triggerDeglaze: () => worker.triggerDeglaze(120),
      triggerKnifeCut: () => {
        hud.state.prepBladeWearCuts = Math.min(5000, hud.state.prepBladeWearCuts + 25);
        lastPacked = packWorkerConfig(hud.state);
        worker.triggerKnifeCut();
      },
      setSurrogate: (enabled) => {
        hud.setSurrogateEnabled(enabled);
        worker.setSurrogate(enabled);
      },
    };

    const onRetry = () => window.location.reload();
    const onTeardown = () => {
      retryBtn?.removeEventListener("click", onRetry);
      window.removeEventListener("pagehide", onTeardown);
      audio.stop();
      hud.dispose();
      worker.dispose();
      mountedScene.dispose();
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
