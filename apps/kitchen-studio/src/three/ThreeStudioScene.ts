import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import {
  disposeLoadedAssetTree,
  disposeStaffTemplateCache,
  loadCanonicalExemplarAsset,
  type LoadedExemplarBinaryAsset,
} from "../../loaders/kitchenAssetLoader.mjs";
import { type ExemplarSlug } from "../sim/KitchenSpecs.ts";
import { type ParamBus } from "../sim/ParamBus.ts";
import { KitchenPhysicsEngine } from "../sim/PhysicsModel.ts";
import { type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import {
  StudioAudioPlayer,
  loadStudioWasmAdapter,
  type StudioWasmAdapter,
  type StudioWasmStatus,
} from "../sim/StudioWasmBridge.ts";
import { RUSH_TICKS, TickScheduler } from "../sim/TickScheduler.ts";
import { CameraController, type CameraPresetId } from "./CameraController.ts";
import { applyEquipmentSnapshot } from "./EquipmentBinder.ts";
import { buildKitchenScene, type LoadedKitchenScene } from "./KitchenSceneLoader.ts";
import { linkShaders } from "./linkShaders.ts";
import { StudioOverlayManager, type OverlayMode } from "./Overlays.ts";
import {
  createKitchenMaterialPalette,
  thermalColorFromCelsius,
  type KitchenMaterialPalette,
} from "./ProceduralMaterials.ts";
import { StaffAnimator } from "./StaffAnimator.ts";

/**
 * Mode P Three.js Studio Scene Harness for Commercial Kitchen Digital Twin (`KM10.7` + `KM10.9`).
 *
 * Strictly enforces every Mode P non-negotiable:
 * - setPixelRatio(Math.min(window.devicePixelRatio, 2))
 * - ACESFilmicToneMapping @ exposure 1 + SRGBColorSpace
 * - Single PCFShadowMap 2048^2 key light (bias -0.0002), zero post-processing chain
 * - renderer.setSize(w, h, false) guarded by ResizeObserver with 2 px dead-band
 * - Live canonical Blender exemplar & SkinnedMesh staff loading with strict generation guard
 * - Deep geometry/material/texture/skeleton traverse dispose + renderer.forceContextLoss()
 * - WebGL context-lost / context-restored recovery handling.
 */

export type SelectedEntity =
  | { readonly kind: "fixture"; readonly id: string }
  | { readonly kind: "cook"; readonly id: string }
  | null;

export interface StudioAssetStatus {
  readonly exemplar: ExemplarSlug;
  readonly canonicalSceneLoaded: boolean;
  readonly assetDir: string | null;
  readonly meshCount: number;
  readonly triangleCount: number;
  readonly assetBytes: number;
  readonly skinnedStaffCount: number;
}

export interface StudioCallbacks {
  readonly onSnapshot: (snapshot: StudioFrameSnapshot) => void;
  readonly onSelectEntity: (entity: SelectedEntity) => void;
  readonly onCameraPresetChanged?: (preset: CameraPresetId) => void;
  readonly onAssetStatus?: (status: StudioAssetStatus) => void;
  readonly onContextLost?: (reason: string) => void;
  readonly onContextRestored?: () => void;
}

export class ThreeStudioScene {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly palette: KitchenMaterialPalette;
  private readonly cameraController: CameraController;
  private readonly paramBus: ParamBus;
  private readonly scheduler: TickScheduler;
  private readonly physics: KitchenPhysicsEngine;
  private readonly callbacks: StudioCallbacks;

  private kitchenScene: LoadedKitchenScene;
  private canonicalAsset: LoadedExemplarBinaryAsset | null;
  private canonicalHotMeshSet: Set<THREE.Object3D>;
  private canonicalColdMeshSet: Set<THREE.Object3D>;
  private canonicalHoodMeshSet: Set<THREE.Object3D>;
  private staffAnimator: StaffAnimator;
  private overlays: StudioOverlayManager;
  private activeSnapshot: StudioFrameSnapshot;
  private selectedEntity: SelectedEntity;
  private selectedCookForPov: string | undefined;
  private loadGeneration: number;
  private pendingLoadPromise: Promise<void>;
  private pendingWasmPromise: Promise<StudioWasmStatus>;
  private wasmAdapter: StudioWasmAdapter | null;
  private wasmLoadError: string | null;
  private readonly audioPlayer: StudioAudioPlayer;

  private readonly raycaster: THREE.Raycaster;
  private readonly pointerNdc: THREE.Vector2;
  private readonly resizeObserver: ResizeObserver;
  private lastCssW: number;
  private lastCssH: number;
  private rafId: number | null;
  private disposed: boolean;
  private frameCounter: number;
  /** Pictures wait while this is above zero: their kitchen, or shaders they need, are on the way. */
  private holds = 0;

  private readonly onClickBound: (e: MouseEvent) => void;
  private readonly onContextLostBound: (e: Event) => void;
  private readonly onContextRestoredBound: () => void;

  constructor(
    container: HTMLElement,
    canvas: HTMLCanvasElement,
    paramBus: ParamBus,
    initialExemplar: ExemplarSlug,
    callbacks: StudioCallbacks,
  ) {
    this.container = container;
    this.canvas = canvas;
    this.paramBus = paramBus;
    this.callbacks = callbacks;
    this.scheduler = new TickScheduler({ cycleTicks: RUSH_TICKS });
    this.physics = new KitchenPhysicsEngine(initialExemplar, null, "surrogate");
    this.selectedEntity = null;
    this.selectedCookForPov = undefined;
    this.canonicalAsset = null;
    this.canonicalHotMeshSet = new Set();
    this.canonicalColdMeshSet = new Set();
    this.canonicalHoodMeshSet = new Set();
    this.loadGeneration = 0;
    this.pendingLoadPromise = Promise.resolve();
    this.wasmAdapter = null;
    this.wasmLoadError = null;
    this.audioPlayer = new StudioAudioPlayer();
    this.pendingWasmPromise = Promise.resolve({
      ready: false,
      engineInfo: "loading",
      schemaVersion: 0,
      stateDigestHex: "",
      matdbCatalogDigest: "",
      error: null,
    });
    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this.lastCssW = 0;
    this.lastCssH = 0;
    this.rafId = null;
    this.disposed = false;
    this.frameCounter = 0;

    // Mode P Renderer Setup
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: "high-performance",
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    // three has no soft type any more: it would switch to this one in the first picture, away from every shader linked before.
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1016);
    this.scene.fog = new THREE.FogExp2(0x0d1016, 0.018);

    this.camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.1, 120);

    // Commercial Studio Lighting (single shadow-casting key light + hemisphere + cool rim fill)
    const hemiLight = new THREE.HemisphereLight(0xfff6e8, 0x2c3442, 0.5);
    this.scene.add(hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfff3de, 1.5);
    this.keyLight.position.set(-7.5, 11.5, -8.5);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.bias = -0.0002;
    this.keyLight.shadow.normalBias = 0.03; // without it the floor shades itself in waves
    this.keyLight.shadow.camera.near = 1.0;
    this.keyLight.shadow.camera.far = 42;
    this.keyLight.shadow.camera.left = -14;
    this.keyLight.shadow.camera.right = 14;
    this.keyLight.shadow.camera.top = 14;
    this.keyLight.shadow.camera.bottom = -14;
    this.scene.add(this.keyLight);

    const rimLight = new THREE.DirectionalLight(0x9fc4f0, 0.58);
    rimLight.position.set(8.5, 6.2, 7.5);
    this.scene.add(rimLight);

    this.surroundSteel();

    this.palette = createKitchenMaterialPalette();
    this.cameraController = new CameraController(this.camera, this.canvas, (preset) => {
      this.callbacks.onCameraPresetChanged?.(preset);
    });

    // Build initial kitchen exemplar & kick off canonical Blender asset load
    this.kitchenScene = buildKitchenScene(initialExemplar, this.palette);
    this.scene.add(this.kitchenScene.rootGroup);
    this.staffAnimator = new StaffAnimator(this.kitchenScene, this.palette);
    this.overlays = new StudioOverlayManager(this.kitchenScene);
    this.cameraController.bindKitchen(this.kitchenScene, true);

    // Sync initial param defaults to exemplar design hood CFM & brigade headcount
    this.paramBus.set("hood_cfm", this.kitchenScene.blueprint.spec.design_exhaust_cfm);
    this.paramBus.set("crew_headcount", this.kitchenScene.blueprint.cooks.length);
    this.activeSnapshot = this.evaluateCurrent(0, 0);
    this.applyCurrentSnapshot();
    this.kickoffCanonicalAssetLoad(initialExemplar);
    this.kickoffWasmKernelLoad();

    // ResizeObserver with 2 px dead-band and renderer.setSize(w, h, false)
    this.syncViewportSize(true);
    this.resizeObserver = new ResizeObserver(() => {
      this.syncViewportSize(false);
    });
    this.resizeObserver.observe(this.container);

    this.onClickBound = (e) => this.handleCanvasClick(e);
    this.onContextLostBound = (e) => {
      e.preventDefault();
      this.stopLoop();
      this.callbacks.onContextLost?.("WebGL graphics context was interrupted by the browser.");
    };
    this.onContextRestoredBound = () => {
      this.surroundSteel();
      this.syncViewportSize(true);
      this.callbacks.onContextRestored?.();
      this.startLoop();
    };

    this.canvas.addEventListener("click", this.onClickBound);
    this.canvas.addEventListener("webglcontextlost", this.onContextLostBound);
    this.canvas.addEventListener("webglcontextrestored", this.onContextRestoredBound);

    this.startLoop();
  }

  /** Steel shows what stands around it; with nothing there it draws black. */
  private surroundSteel(): void {
    const room = new RoomEnvironment();
    const generator = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment?.dispose();
    this.scene.environment = generator.fromScene(room, 0.03).texture;
    this.scene.environmentIntensity = 0.4;
    generator.dispose();
    room.dispose();
  }

  private evaluateCurrent(simTimeSec: number, tickIndex: number): StudioFrameSnapshot {
    return this.physics.evaluateAt(simTimeSec, tickIndex, this.paramBus.snapshot());
  }

  private disposeCanonicalAsset(): void {
    if (this.canonicalAsset) {
      this.canonicalAsset.sceneGroup.removeFromParent();
      disposeLoadedAssetTree(this.canonicalAsset.sceneGroup);
      this.canonicalAsset = null;
    }
    this.canonicalHotMeshSet.clear();
    this.canonicalColdMeshSet.clear();
    this.canonicalHoodMeshSet.clear();
  }

  private kickoffCanonicalAssetLoad(slug: ExemplarSlug): void {
    const gen = ++this.loadGeneration;
    const staffRef = this.staffAnimator;
    const kitchenRef = this.kitchenScene;

    const load = (async () => {
      const [asset, skinnedCount] = await Promise.all([
        loadCanonicalExemplarAsset(slug),
        staffRef.mountCanonicalStaffRigs(),
      ]);

      if (this.disposed || gen !== this.loadGeneration) {
        disposeLoadedAssetTree(asset?.sceneGroup);
        return;
      }

      if (asset) {
        // Hide procedural static shell/fixtures while preserving staff & live physics overlays
        for (const child of kitchenRef.rootGroup.children) {
          if (
            child.name !== "STAFF_RIG_CONTAINER" &&
            child.name !== "OVERLAY_AIRFLOW_PLUME" &&
            child.name !== "OVERLAY_COLLISION_HULLS"
          ) {
            child.visible = false;
          }
        }
        kitchenRef.rootGroup.add(asset.sceneGroup);
        this.canonicalAsset = asset;
        this.canonicalHotMeshSet = new Set(asset.hotApplianceMeshes.map((h) => h.mesh));
        this.canonicalColdMeshSet = new Set((asset.coldApplianceMeshes ?? []).map((c) => c.mesh));
        this.canonicalHoodMeshSet = new Set((asset.hoodApplianceMeshes ?? []).map((h) => h.mesh));
        this.applyCurrentSnapshot();
        this.renderSingleFrame();
      }

      this.callbacks.onAssetStatus?.({
        exemplar: slug,
        canonicalSceneLoaded: Boolean(asset?.loadedFromCanonicalBinary),
        assetDir: asset?.assetDir ?? null,
        meshCount: asset?.meshCount ?? 0,
        triangleCount: asset?.triangleCount ?? 0,
        assetBytes: asset?.assetBytes ?? 0,
        skinnedStaffCount: skinnedCount,
      });
    })();
    // A slow network gets the procedural kitchen first.
    const patience = new Promise<void>((resolve) => setTimeout(resolve, 3000));
    const pictures = [this.drawAfter(Promise.race([load, patience])), this.drawAfter(load, false)];
    this.pendingLoadPromise = Promise.all([load, ...pictures]).then(() => {
      if (!this.disposed) this.renderSingleFrame();
    });
  }

  /** Draw the next picture once `arrival` is there and the shaders are linked; the last one stays up meanwhile. */
  private async drawAfter(arrival: Promise<void>, holdNow = true): Promise<void> {
    if (holdNow) this.holds += 1;
    this.container.setAttribute("aria-busy", "true");
    await arrival.catch(() => undefined);
    if (!holdNow) this.holds += 1;
    if (!this.disposed) await linkShaders(this.renderer, this.scene, this.camera);
    this.holds -= 1;
    if (this.holds === 0) this.container.removeAttribute("aria-busy");
  }

  /** The kitchen is loaded, its shaders are linked, and it has been drawn. */
  waitForAssetsReady(): Promise<void> {
    return this.pendingLoadPromise;
  }

  private kickoffWasmKernelLoad(): void {
    this.pendingWasmPromise = (async (): Promise<StudioWasmStatus> => {
      const { adapter, error } = await loadStudioWasmAdapter();
      if (this.disposed) {
        adapter?.dispose();
        return {
          ready: false,
          engineInfo: "disposed",
          schemaVersion: 0,
          stateDigestHex: "",
          matdbCatalogDigest: "",
          error: "disposed",
        };
      }
      if (!adapter) {
        this.wasmLoadError = error ?? "WASM unavailable";
        return this.getWasmStatus();
      }
      this.wasmAdapter = adapter;
      this.wasmLoadError = null;
      this.audioPlayer.setAdapter(adapter);
      this.physics.attachWasmKernel(adapter);
      this.activeSnapshot = this.evaluateCurrent(this.scheduler.simTimeSec, this.scheduler.tickIndex);
      this.applyCurrentSnapshot();
      this.callbacks.onSnapshot(this.activeSnapshot);
      this.renderSingleFrame();
      return adapter.getStatus();
    })();
  }

  waitForWasmReady(): Promise<StudioWasmStatus> {
    return this.pendingWasmPromise;
  }

  getWasmAdapter(): StudioWasmAdapter | null {
    return this.wasmAdapter;
  }

  getWasmStatus(): StudioWasmStatus {
    if (this.wasmAdapter?.isReady()) {
      return this.wasmAdapter.getStatus();
    }
    return {
      ready: false,
      engineInfo: "Page Model [Not Validated]",
      schemaVersion: 0,
      stateDigestHex: "",
      matdbCatalogDigest: "",
      error: this.wasmLoadError,
    };
  }

  toggleAudio(): boolean {
    return this.audioPlayer.toggle();
  }

  getAssetStatus(): StudioAssetStatus {
    return {
      exemplar: this.kitchenScene.exemplar,
      canonicalSceneLoaded: Boolean(this.canonicalAsset?.loadedFromCanonicalBinary),
      assetDir: this.canonicalAsset?.assetDir ?? null,
      meshCount: this.canonicalAsset?.meshCount ?? 0,
      triangleCount: this.canonicalAsset?.triangleCount ?? 0,
      assetBytes: this.canonicalAsset?.assetBytes ?? 0,
      skinnedStaffCount: this.staffAnimator.getCanonicalSkinnedRigCount(),
    };
  }

  getRendererMemoryInfo(): { readonly geometries: number; readonly textures: number } {
    return {
      geometries: this.renderer.info.memory.geometries,
      textures: this.renderer.info.memory.textures,
    };
  }

  getExemplar(): ExemplarSlug {
    return this.kitchenScene.exemplar;
  }

  getOverlayMode(): OverlayMode {
    return this.overlays.getMode();
  }

  getCameraPreset(): CameraPresetId {
    return this.cameraController.getPreset();
  }

  getSnapshot(): StudioFrameSnapshot {
    return this.activeSnapshot;
  }

  getKitchenScene(): LoadedKitchenScene {
    return this.kitchenScene;
  }

  getFrameCount(): number {
    return this.frameCounter;
  }

  isPaused(): boolean {
    return this.scheduler.paused;
  }

  setPaused(paused: boolean): void {
    this.scheduler.setPaused(paused);
  }

  setPlaybackSpeed(speed: number): void {
    this.scheduler.setSpeed(speed);
  }

  stepSingleFrame(): void {
    this.scheduler.setPaused(true);
    this.scheduler.advanceFixedDelta(this.scheduler.fixedDtSec);
    this.publishPlaybackFrame();
  }

  private publishPlaybackFrame(): void {
    const { simTimeSec, tickIndex } = this.scheduler;
    // A fast frame can cross the loop boundary without landing on tick one.
    if (this.wasmAdapter && tickIndex < this.activeSnapshot.tick_index) {
      this.wasmAdapter.seekTick(RUSH_TICKS, this.paramBus.snapshot());
      this.wasmAdapter.reset();
    }
    // seekTick advances every intervening solver tick. Build the scene once.
    this.activeSnapshot = this.evaluateCurrent(simTimeSec, tickIndex);
    this.applyCurrentSnapshot();
    this.callbacks.onSnapshot(this.activeSnapshot);
  }

  seekToSeconds(sec: number): void {
    this.scheduler.seek(sec);
    this.activeSnapshot = this.evaluateCurrent(this.scheduler.simTimeSec, this.scheduler.tickIndex);
    this.applyCurrentSnapshot();
    this.callbacks.onSnapshot(this.activeSnapshot);
  }

  setOverlayMode(mode: OverlayMode): void {
    this.overlays.setMode(mode);
    this.applyCurrentSnapshot();
    this.renderSingleFrame();
  }

  setCameraPreset(preset: CameraPresetId): void {
    this.cameraController.applyPreset(preset, false);
    if (preset === "chef_pov" && !this.selectedCookForPov) {
      this.selectedCookForPov = this.staffAnimator.getCookIds()[0];
    }
    this.renderSingleFrame();
  }

  switchExemplar(nextExemplar: ExemplarSlug): void {
    if (nextExemplar === this.kitchenScene.exemplar) {
      return;
    }
    const prevOverlay = this.overlays.getMode();
    const prevPreset = this.cameraController.getPreset();

    // Cleanly dispose previous canonical + procedural meshes/overlays/skeletons without GPU leaks
    this.disposeCanonicalAsset();
    this.overlays.dispose();
    this.staffAnimator.dispose();
    this.scene.remove(this.kitchenScene.rootGroup);
    this.kitchenScene.dispose();

    this.physics.setExemplar(nextExemplar);
    this.kitchenScene = buildKitchenScene(nextExemplar, this.palette);
    this.scene.add(this.kitchenScene.rootGroup);
    this.staffAnimator = new StaffAnimator(this.kitchenScene, this.palette);
    this.overlays = new StudioOverlayManager(this.kitchenScene);
    this.overlays.setMode(prevOverlay);

    this.selectedEntity = null;
    this.selectedCookForPov = this.staffAnimator.getCookIds()[0];
    this.callbacks.onSelectEntity(null);

    this.cameraController.bindKitchen(this.kitchenScene, true);
    this.cameraController.applyPreset(prevPreset, true);
    this.paramBus.set("hood_cfm", this.kitchenScene.blueprint.spec.design_exhaust_cfm);
    this.paramBus.set("crew_headcount", this.kitchenScene.blueprint.cooks.length);
    this.scheduler.reset();
    this.activeSnapshot = this.evaluateCurrent(0, 0);
    this.applyCurrentSnapshot();
    this.callbacks.onSnapshot(this.activeSnapshot);
    this.renderSingleFrame();
    this.kickoffCanonicalAssetLoad(nextExemplar);
  }

  selectEntity(entity: SelectedEntity): void {
    this.selectedEntity = entity;
    if (entity?.kind === "cook") {
      this.selectedCookForPov = entity.id;
    }
    this.callbacks.onSelectEntity(entity);
  }

  getSelectedEntity(): SelectedEntity {
    return this.selectedEntity;
  }

  /** Force synchronous physics + visual evaluation after a ParamBus slider or What-If edit. */
  refreshFromParams(): void {
    this.scheduler.setSpeed(this.paramBus.get("playback_speed"));
    this.activeSnapshot = this.evaluateCurrent(this.scheduler.simTimeSec, this.scheduler.tickIndex);
    this.applyCurrentSnapshot();
    this.callbacks.onSnapshot(this.activeSnapshot);
    this.renderSingleFrame();
  }

  private applyCanonicalVisualCoupling(thermalMode: boolean): void {
    const asset = this.canonicalAsset;
    if (!asset) return;

    const isInduction = this.activeSnapshot.plume.fuel_mode === "induction";
    const firingNorm = Math.max(0.1, Math.min(1, this.paramBus.get("burner_firing_pct") / 100));
    const hotSet = this.canonicalHotMeshSet;
    const coldSet = this.canonicalColdMeshSet;
    const hoodSet = this.canonicalHoodMeshSet;

    if (thermalMode) {
      // Calibrated Inferno thermal IR colormap distinguishing hot cookline, warm exhaust hood,
      // lower cookline air, and cold walk-in/reach-in storage from live WASM temperatures
      const hotColor = thermalColorFromCelsius(185 + 130 * firingNorm);
      const hoodColor = thermalColorFromCelsius(this.activeSnapshot.plume.upper_zone_wbgt_c + 14);
      const coldColor = thermalColorFromCelsius(this.activeSnapshot.plume.walkin_air_temp_c);
      const ambColor = thermalColorFromCelsius(this.activeSnapshot.plume.lower_zone_wbgt_c);
      for (const mesh of asset.thermalMeshes) {
        const mat = mesh.material as THREE.MeshStandardMaterial | undefined;
        if (!mat || !mat.color || !mat.emissive) continue;
        const isHot = hotSet.has(mesh);
        const isCold = coldSet.has(mesh);
        const isHood = hoodSet.has(mesh);
        const c = isHot ? hotColor : isCold ? coldColor : isHood ? hoodColor : ambColor;
        mat.color.setRGB(c.r, c.g, c.b);
        mat.emissive.setRGB(c.r * 0.45, c.g * 0.45, c.b * 0.45);
        mat.emissiveIntensity = isHot ? 0.92 : isHood ? 0.36 : isCold ? 0.14 : 0.2;
      }
    } else {
      // Restore base PBR tones and drive hot cookline emissive from live fs-render Planck blackbody RGB
      const planckRgb = this.activeSnapshot.plume.hot_glow_rgb;
      for (const mesh of asset.thermalMeshes) {
        const mat = mesh.material as THREE.MeshStandardMaterial | undefined;
        if (!mat || !mat.color || !mat.emissive) continue;
        const baseHex = typeof mat.userData?.baseColorHex === "number" ? mat.userData.baseColorHex : null;
        if (baseHex !== null) {
          mat.color.setHex(baseHex);
        }
        if (hotSet.has(mesh) && mat.name.startsWith("thermal_")) {
          if (planckRgb) {
            if (isInduction) {
              // Live fs-render Planck blackbody incandescent coil/pan radiance
              mat.emissive.setRGB(
                Math.min(1, 0.35 + planckRgb[0] * 0.75),
                Math.min(1, 0.10 + planckRgb[1] * 0.55),
                Math.min(1, 0.04 + planckRgb[2] * 0.35),
              );
            } else {
              // GRI-Mech CH* methane blue flame core blended with live fs-render Planck thermal radiance
              mat.emissive.setRGB(
                Math.min(1, 0.08 + planckRgb[0] * 0.28),
                Math.min(1, 0.34 + planckRgb[1] * 0.32),
                Math.min(1, 0.78 + planckRgb[2] * 0.22),
              );
            }
          } else {
            mat.emissive.setHex(isInduction ? 0xff5a1f : 0x1b6ed6);
          }
          mat.emissiveIntensity = (isInduction ? 0.34 : 0.26) * firingNorm;
        } else {
          mat.emissive.setHex(0x000000);
          mat.emissiveIntensity = 0;
        }
      }
    }
  }

  private applyCurrentSnapshot(): void {
    const thermalActive = this.overlays.getMode() === "thermal";
    applyEquipmentSnapshot(this.kitchenScene, this.activeSnapshot, thermalActive);
    this.applyCanonicalVisualCoupling(thermalActive);
    this.staffAnimator.applySnapshot(this.activeSnapshot);
    this.overlays.update(this.activeSnapshot);
  }

  private syncViewportSize(force: boolean): void {
    const rect = this.container.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    // Mode P Non-Negotiable: 2 px dead-band prevents resize thrashing
    if (!force && Math.abs(cssW - this.lastCssW) <= 2 && Math.abs(cssH - this.lastCssH) <= 2) {
      return;
    }
    this.lastCssW = cssW;
    this.lastCssH = cssH;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(cssW, cssH, false);
    this.camera.aspect = cssW / cssH;
    this.camera.updateProjectionMatrix();
  }

  private handleCanvasClick(e: MouseEvent): void {
    if (this.cameraController.wasRecentDrag()) {
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    const targets: THREE.Object3D[] = [
      ...this.staffAnimator.getSelectableObjects(),
      ...(this.canonicalAsset ? [this.canonicalAsset.sceneGroup] : this.kitchenScene.selectableMeshes),
    ];
    const hits = this.raycaster.intersectObjects(targets, true);
    if (hits.length === 0) {
      this.selectEntity(null);
      return;
    }

    const hit = hits[0]!;
    let cursor: THREE.Object3D | null = hit.object;
    while (cursor) {
      const kind = cursor.userData?.selectableKind as string | undefined;
      if (kind === "cook" && typeof cursor.userData.cookId === "string") {
        this.selectEntity({ kind: "cook", id: cursor.userData.cookId });
        return;
      }
      if (kind === "fixture" && typeof cursor.userData.fixtureId === "string") {
        // Resolve exact per-instance fixture ID when clicking GPU-instanced canonical meshes
        const byInst = cursor.userData.fixtureByInstance as readonly ({ fixture_id?: string } | null)[] | undefined;
        const instFxId =
          typeof hit.instanceId === "number" && byInst ? byInst[hit.instanceId]?.fixture_id : undefined;
        const clickedId = typeof instFxId === "string" ? instFxId : cursor.userData.fixtureId;
        const matched = this.activeSnapshot.equipment.find((eq) => eq.fixture_id === clickedId);
        const resolvedId = matched ? clickedId : (this.activeSnapshot.equipment[0]?.fixture_id ?? clickedId);
        this.selectEntity({ kind: "fixture", id: resolvedId });
        return;
      }
      cursor = cursor.parent;
    }
  }

  private startLoop(): void {
    if (this.rafId !== null || this.disposed) {
      return;
    }
    const tick = (nowMs: number): void => {
      if (this.disposed) {
        return;
      }
      this.rafId = window.requestAnimationFrame(tick);
      const res = this.scheduler.advanceHostFrame(nowMs);
      if (res.stepsExecuted > 0) {
        this.publishPlaybackFrame();
      }
      const povPose =
        this.cameraController.getPreset() === "chef_pov"
          ? this.staffAnimator.getHeadPovPose(this.selectedCookForPov)
          : null;
      this.cameraController.update(1 / 60, povPose);
      this.renderSingleFrame();
    };
    this.rafId = window.requestAnimationFrame(tick);
  }

  private stopLoop(): void {
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private renderSingleFrame(): void {
    if (this.holds > 0) {
      return;
    }
    this.renderer.render(this.scene, this.camera);
    this.frameCounter += 1;
  }

  /** Deep traverse disposal of geometries, materials, textures, skeletons + WebGL context release. */
  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.loadGeneration += 1;
    this.stopLoop();
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener("click", this.onClickBound);
    this.canvas.removeEventListener("webglcontextlost", this.onContextLostBound);
    this.canvas.removeEventListener("webglcontextrestored", this.onContextRestoredBound);

    this.disposeCanonicalAsset();
    this.audioPlayer.dispose();
    this.physics.attachWasmKernel(null);
    this.wasmAdapter?.dispose();
    this.wasmAdapter = null;
    this.cameraController.dispose();
    this.overlays.dispose();
    this.staffAnimator.dispose();
    disposeStaffTemplateCache();
    this.kitchenScene.dispose();
    this.scene.environment?.dispose();
    this.palette.dispose();

    // Defensive deep traverse across entire scene graph for zero GPU leaks
    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) {
        mesh.geometry.dispose();
      }
      const mat = mesh.material;
      if (Array.isArray(mat)) {
        for (const item of mat) {
          disposeMaterialTextures(item);
          item.dispose();
        }
      } else if (mat) {
        disposeMaterialTextures(mat);
        mat.dispose();
      }
    });

    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}

function disposeMaterialTextures(mat: THREE.Material): void {
  const std = mat as THREE.MeshStandardMaterial;
  std.map?.dispose();
  std.normalMap?.dispose();
  std.roughnessMap?.dispose();
  std.metalnessMap?.dispose();
  std.emissiveMap?.dispose();
}
