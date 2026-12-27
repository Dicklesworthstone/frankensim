import * as THREE from "three";
import { createLcg, LabTickScheduler, type LabId, type LabSnapshot } from "../sim/LabBridge.ts";

/**
 * Mode P Three.js Cutaway Workbench Scene (`LabStudioScene.ts`) — 4 Real FrankenSim WASM Labs.
 *
 * Driven directly by real compiled FrankenSim multiphysics:
 * - Lab 1: 10-cell ALE deformable lean-beef steak (shrinking with `volume_ratio`), pan lift
 *   height (`pan_lift_mm`), `fs-render` Planck blackbody glow, Nukiyama deglaze steam plume,
 *   and overhead Type I exhaust hood canopy;
 * - Lab 2: Combi-oven cutaway with rotating radial fan, ALE expanding yeast boule, Colburn-Hougen
 *   condensation sheen, and 2.45 GHz dielectric standing-wave rings (`EdgeFocusRefusal` alert);
 * - Lab 3: Walk-In cooler cutaway with 40 hot pans, frosted evaporator coil, vinyl strip curtains,
 *   Peng-Robinson refrigerant lines (transcritical CO2 gold glow), and vented Insulated Carrier;
 * - Lab 4: Left bay Atkins chef-knife & dynamically split `1->2->4->8` food prism + Right bay
 *   live 3D `fs-mbd::kitchen_flow` corridor (`36"`/`48"`/`54"` movable North wall, swinging combi
 *   door, Cook 0, Cook 1, and rolling `20.5"x26"` speed rack with `< 1.0 mm` zero penetration).
 */

function tempToColor(tempC: number, target: THREE.Color): void {
  const u = Math.max(0, Math.min(1, (tempC - 15) / 245));
  const r = 0.14 + 0.85 * Math.min(1, u * 1.45);
  const g = 0.18 + 0.68 * Math.max(0, (u - 0.25) * 1.35);
  const b = 0.36 * Math.max(0, 1 - u * 1.65) + 0.12 * u;
  target.setRGB(r, g, b);
}

function steakSliceColor(
  tempC: number,
  maillard: number,
  myosin: number,
  isSearFace: boolean,
  target: THREE.Color,
): void {
  if (isSearFace && maillard > 0.03) {
    const p = Math.min(1, maillard);
    target.setRGB(0.62 - 0.36 * p, 0.32 - 0.19 * p, 0.22 - 0.15 * p);
    return;
  }
  const u = Math.max(0, Math.min(1, (tempC - 16) / 60 * 0.7 + myosin * 0.3));
  target.setRGB(0.70 - 0.14 * u, 0.20 + 0.26 * u, 0.22 + 0.16 * u);
}

export interface SceneVisualConfig {
  readonly panCount: number;
  readonly panDepthIn: number;
  readonly ventFraction: number;
  readonly steamRh: number;
  readonly fanSpeed: number;
  readonly source: string;
  readonly panLiftMm: number;
  readonly stripCurtain: boolean;
  readonly microwavePowerW: number;
  readonly prepFood?: "raw_carrot" | "cooked_beef" | "aged_cheddar";
}

export class LabStudioScene {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly scheduler: LabTickScheduler;
  private readonly onStepWorker: (dtS: number) => void;
  private readonly onContextLost?: (reason: string) => void;
  private readonly onContextRestored?: () => void;

  // Lab 1: Stovetop cutaway meshes
  private readonly stoveGroup: THREE.Group;
  private readonly burnerGlowMesh: THREE.Mesh;
  private readonly panAssembly: THREE.Group;
  private readonly panBodyMesh: THREE.Mesh;
  private readonly oilPoolMesh: THREE.Mesh;
  private readonly steakSlices: THREE.Mesh[];
  private readonly vaporPoints: THREE.Points;
  private readonly vaporPositions: Float32Array;
  private readonly vaporSeeds: { x: number; z: number; phase: number; speed: number }[];

  // Lab 2: Combi Oven & 2.45 GHz Microwave cutaway meshes
  private readonly ovenGroup: THREE.Group;
  private readonly ovenFanGroup: THREE.Group;
  private readonly ovenSteamMesh: THREE.Mesh;
  private readonly doughBouleMesh: THREE.Mesh;
  private readonly mwWaveRing: THREE.Mesh;

  // Lab 3: Walk-In PR-EOS & Insulated Carrier cutaway meshes
  private readonly coldGroup: THREE.Group;
  private readonly walkinPans: THREE.Mesh[];
  private readonly walkinFrostCoil: THREE.Mesh;
  private readonly walkinAirHaze: THREE.Mesh;
  private readonly walkinCurtainMesh: THREE.Mesh;
  private readonly walkinRefPipeMesh: THREE.Mesh;
  private readonly carrierLidPivot: THREE.Group;
  private readonly carrierSteamHaze: THREE.Mesh;
  private readonly carrierFoodMesh: THREE.Mesh;

  // Lab 4: Atkins Cutting + Topological Split + Spatial Aisle Flow (fs-mbd)
  private readonly prepGroup: THREE.Group;
  private readonly splitCubes: THREE.Mesh[];
  private readonly knifePivot: THREE.Group;
  private readonly knifeBladeMesh: THREE.Mesh;
  private readonly corridorNorthWall: THREE.Mesh;
  private readonly corridorCombiDoorPivot: THREE.Group;
  private readonly corridorCook0: THREE.Group;
  private readonly corridorCook1: THREE.Group;
  private readonly corridorRack: THREE.Group;

  // Camera orbit state
  private theta: number;
  private phi: number;
  private radius: number;
  private pointerDown: boolean;
  private lastX: number;
  private lastY: number;
  private touchActive: boolean;
  private lastPinchDist: number;
  private lastTapMs: number;

  private readonly resizeObserver: ResizeObserver;
  private lastCssW: number;
  private lastCssH: number;
  private rafId: number | null;
  private disposed: boolean;
  private paused: boolean;
  private frameCounter: number;
  private simAccumVisualS: number;

  private readonly onMouseDownBound: (e: MouseEvent) => void;
  private readonly onMouseMoveBound: (e: MouseEvent) => void;
  private readonly onMouseUpBound: () => void;
  private readonly onWheelBound: (e: WheelEvent) => void;
  private readonly onTouchStartBound: (e: TouchEvent) => void;
  private readonly onTouchMoveBound: (e: TouchEvent) => void;
  private readonly onTouchEndBound: (e: TouchEvent) => void;
  private readonly onContextLostBound: (e: Event) => void;
  private readonly onContextRestoredBound: () => void;

  constructor(
    container: HTMLElement,
    canvas: HTMLCanvasElement,
    onStepWorker: (dtS: number) => void,
    onContextLost?: (reason: string) => void,
    onContextRestored?: () => void,
  ) {
    this.container = container;
    this.canvas = canvas;
    this.onStepWorker = onStepWorker;
    this.onContextLost = onContextLost;
    this.onContextRestored = onContextRestored;
    this.scheduler = new LabTickScheduler(1 / 30, 3);

    this.theta = 0.62;
    this.phi = 1.04;
    this.radius = 4.2;
    this.pointerDown = false;
    this.lastX = 0;
    this.lastY = 0;
    this.touchActive = false;
    this.lastPinchDist = 0;
    this.lastTapMs = -1e9;
    this.lastCssW = 0;
    this.lastCssH = 0;
    this.rafId = null;
    this.disposed = false;
    this.paused = false;
    this.frameCounter = 0;
    this.simAccumVisualS = 0;

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.35;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap; // three has no soft type any more

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1016);
    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 60);

    this.scene.add(new THREE.HemisphereLight(0xfff4e2, 0x242c38, 0.95));
    const keyLight = new THREE.DirectionalLight(0xfff1dc, 1.95);
    keyLight.position.set(4.5, 6.8, 5.2);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.bias = -0.0002;
    keyLight.shadow.camera.left = -4.5;
    keyLight.shadow.camera.right = 4.5;
    keyLight.shadow.camera.top = 4.5;
    keyLight.shadow.camera.bottom = -4.5;
    this.scene.add(keyLight);

    const rim = new THREE.DirectionalLight(0x8bbbf0, 0.62);
    rim.position.set(-4.5, 3.5, -4.0);
    this.scene.add(rim);

    // Stainless workbench plinth
    const bench = new THREE.Mesh(
      new THREE.CylinderGeometry(2.35, 2.45, 0.14, 48),
      new THREE.MeshStandardMaterial({ color: 0x2a313b, metalness: 0.72, roughness: 0.36 }),
    );
    bench.position.y = -0.07;
    bench.receiveShadow = true;
    this.scene.add(bench);

    // =========================================================================
    // LAB 1: STOVETOP MICRO-LAB CUTAWAY (10-Cell ALE Steak + Type I Hood)
    // =========================================================================
    this.stoveGroup = new THREE.Group();
    const hobBase = new THREE.Mesh(
      new THREE.BoxGeometry(1.9, 0.18, 1.9),
      new THREE.MeshStandardMaterial({ color: 0x1d232c, metalness: 0.55, roughness: 0.45 }),
    );
    hobBase.position.y = 0.09;
    hobBase.castShadow = true;
    hobBase.receiveShadow = true;
    this.stoveGroup.add(hobBase);

    this.burnerGlowMesh = new THREE.Mesh(
      new THREE.TorusGeometry(0.56, 0.048, 14, 44),
      new THREE.MeshStandardMaterial({
        color: 0xff6229,
        emissive: new THREE.Color(0xff4a18),
        emissiveIntensity: 2.0,
        roughness: 0.2,
      }),
    );
    this.burnerGlowMesh.rotation.x = Math.PI * 0.5;
    this.burnerGlowMesh.position.y = 0.19;
    this.stoveGroup.add(this.burnerGlowMesh);

    // Overhead Type I Stainless Exhaust Hood Canopy
    const hoodCanopy = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 1.15, 0.32, 4),
      new THREE.MeshStandardMaterial({ color: 0xaab4c0, metalness: 0.85, roughness: 0.28, transparent: true, opacity: 0.38 }),
    );
    hoodCanopy.rotation.y = Math.PI * 0.25;
    hoodCanopy.position.set(0, 1.88, 0);
    this.stoveGroup.add(hoodCanopy);

    // Liftable pan + 10-cell ALE steak assembly (lifts dynamically with pan_lift_mm!)
    this.panAssembly = new THREE.Group();
    this.panBodyMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.76, 0.68, 0.16, 40),
      new THREE.MeshStandardMaterial({ color: 0x3a4048, metalness: 0.75, roughness: 0.42 }),
    );
    this.panBodyMesh.position.y = 0.30;
    this.panBodyMesh.castShadow = true;
    this.panBodyMesh.receiveShadow = true;
    this.panAssembly.add(this.panBodyMesh);

    const panHandle = new THREE.Mesh(
      new THREE.BoxGeometry(0.95, 0.06, 0.14),
      new THREE.MeshStandardMaterial({ color: 0x2d3238, metalness: 0.72, roughness: 0.48 }),
    );
    panHandle.position.set(1.12, 0.36, 0);
    panHandle.castShadow = true;
    this.panAssembly.add(panHandle);

    this.oilPoolMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.67, 0.67, 0.018, 36),
      new THREE.MeshStandardMaterial({
        color: 0xd9a838,
        emissive: new THREE.Color(0x3a2006),
        emissiveIntensity: 0.25,
        roughness: 0.18,
        metalness: 0.15,
      }),
    );
    this.oilPoolMesh.position.y = 0.388;
    this.panAssembly.add(this.oilPoolMesh);

    this.steakSlices = [];
    for (let i = 0; i < 10; i += 1) {
      const slice = new THREE.Mesh(
        new THREE.BoxGeometry(0.84, 0.036, 0.52),
        new THREE.MeshStandardMaterial({ color: 0xa43b3e, roughness: 0.68, metalness: 0.04 }),
      );
      slice.position.set(0, 0.41 + i * 0.037, 0);
      slice.castShadow = true;
      slice.receiveShadow = true;
      this.steakSlices.push(slice);
      this.panAssembly.add(slice);
    }
    this.stoveGroup.add(this.panAssembly);

    const prng = createLcg(0x741083);
    const pCount = 112;
    this.vaporPositions = new Float32Array(pCount * 3);
    this.vaporSeeds = [];
    for (let i = 0; i < pCount; i += 1) {
      const angle = prng.nextUnit() * Math.PI * 2;
      const rad = prng.nextUnit() * 0.58;
      this.vaporSeeds.push({
        x: Math.cos(angle) * rad,
        z: Math.sin(angle) * rad,
        phase: prng.nextUnit(),
        speed: 0.45 + prng.nextUnit() * 0.6,
      });
    }
    const vaporGeo = new THREE.BufferGeometry();
    vaporGeo.setAttribute("position", new THREE.BufferAttribute(this.vaporPositions, 3));
    this.vaporPoints = new THREE.Points(
      vaporGeo,
      new THREE.PointsMaterial({ color: 0xf4eee6, size: 0.075, transparent: true, opacity: 0.0 }),
    );
    this.stoveGroup.add(this.vaporPoints);
    this.scene.add(this.stoveGroup);

    // =========================================================================
    // LAB 2: COMBI OVEN & YEAST BAKING + 2.45 GHz MICROWAVE CUTAWAY
    // =========================================================================
    this.ovenGroup = new THREE.Group();
    this.ovenGroup.visible = false;

    const ssMat = new THREE.MeshStandardMaterial({ color: 0xcbd3dc, metalness: 0.82, roughness: 0.30 });
    const backWall = new THREE.Mesh(new THREE.BoxGeometry(2.0, 1.55, 0.08), ssMat);
    backWall.position.set(0, 0.82, -0.78);
    const floorDeck = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.08, 1.56), ssMat);
    floorDeck.position.set(0, 0.04, 0);
    const topDeck = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.08, 1.56), ssMat);
    topDeck.position.set(0, 1.58, 0);
    const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.08, 1.55, 1.56), ssMat);
    leftWall.position.set(-0.96, 0.82, 0);
    this.ovenGroup.add(backWall, floorDeck, topDeck, leftWall);

    this.ovenFanGroup = new THREE.Group();
    this.ovenFanGroup.position.set(0, 0.85, -0.70);
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.06, 16), ssMat);
    hub.rotation.x = Math.PI * 0.5;
    this.ovenFanGroup.add(hub);
    const bladeGeo = new THREE.BoxGeometry(0.12, 0.42, 0.02);
    for (let b = 0; b < 6; b += 1) {
      const blade = new THREE.Mesh(bladeGeo, ssMat);
      const a = (b / 6) * Math.PI * 2;
      blade.position.set(Math.cos(a) * 0.24, Math.sin(a) * 0.24, 0);
      blade.rotation.z = a + 0.35;
      this.ovenFanGroup.add(blade);
    }
    this.ovenGroup.add(this.ovenFanGroup);

    this.doughBouleMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.42, 32, 24),
      new THREE.MeshStandardMaterial({ color: 0xebd7b2, roughness: 0.78, metalness: 0.02 }),
    );
    this.doughBouleMesh.scale.set(1.2, 0.72, 1.1);
    this.doughBouleMesh.position.set(0.08, 0.38, 0.05);
    this.doughBouleMesh.castShadow = true;
    this.ovenGroup.add(this.doughBouleMesh);

    this.mwWaveRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.68, 0.025, 12, 48),
      new THREE.MeshBasicMaterial({ color: 0x6ce8ff, transparent: true, opacity: 0.0 }),
    );
    this.mwWaveRing.rotation.x = Math.PI * 0.5;
    this.mwWaveRing.position.set(0.08, 0.55, 0.05);
    this.ovenGroup.add(this.mwWaveRing);

    this.ovenSteamMesh = new THREE.Mesh(
      new THREE.BoxGeometry(1.82, 1.38, 1.36),
      new THREE.MeshBasicMaterial({ color: 0xe6f2ff, transparent: true, opacity: 0.12, depthWrite: false }),
    );
    this.ovenSteamMesh.position.set(0, 0.82, 0);
    this.ovenGroup.add(this.ovenSteamMesh);
    this.scene.add(this.ovenGroup);

    // =========================================================================
    // LAB 3: WALK-IN PR-EOS + INSULATED CARRIER CRISPNESS CUTAWAY
    // =========================================================================
    this.coldGroup = new THREE.Group();
    this.coldGroup.visible = false;

    const walkinFrame = new THREE.Mesh(
      new THREE.BoxGeometry(1.55, 1.65, 1.35),
      new THREE.MeshStandardMaterial({ color: 0x8ea2b8, metalness: 0.4, roughness: 0.5, transparent: true, opacity: 0.24 }),
    );
    walkinFrame.position.set(-0.92, 0.84, 0);
    this.coldGroup.add(walkinFrame);

    this.walkinFrostCoil = new THREE.Mesh(
      new THREE.BoxGeometry(1.15, 0.26, 0.26),
      new THREE.MeshStandardMaterial({ color: 0xdff2ff, roughness: 0.35, metalness: 0.2 }),
    );
    this.walkinFrostCoil.position.set(-0.92, 1.48, -0.42);
    this.coldGroup.add(this.walkinFrostCoil);

    this.walkinRefPipeMesh = new THREE.Mesh(
      new THREE.TorusGeometry(0.18, 0.032, 10, 28),
      new THREE.MeshStandardMaterial({ color: 0x5fc3ad, emissive: new THREE.Color(0x143832), roughness: 0.3, metalness: 0.7 }),
    );
    this.walkinRefPipeMesh.position.set(-1.55, 1.48, -0.42);
    this.coldGroup.add(this.walkinRefPipeMesh);

    this.walkinCurtainMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 1.35, 0.03),
      new THREE.MeshStandardMaterial({ color: 0xbfe6ff, transparent: true, opacity: 0.38, roughness: 0.15 }),
    );
    this.walkinCurtainMesh.position.set(-0.92, 0.72, 0.67);
    this.walkinCurtainMesh.visible = false;
    this.coldGroup.add(this.walkinCurtainMesh);

    this.walkinAirHaze = new THREE.Mesh(
      new THREE.BoxGeometry(1.45, 1.50, 1.25),
      new THREE.MeshBasicMaterial({ color: 0x5fc3ad, transparent: true, opacity: 0.10, depthWrite: false }),
    );
    this.walkinAirHaze.position.set(-0.92, 0.82, 0);
    this.coldGroup.add(this.walkinAirHaze);

    this.walkinPans = [];
    const panGeo = new THREE.BoxGeometry(0.36, 0.065, 0.24);
    for (let idx = 0; idx < 40; idx += 1) {
      const col = idx % 2;
      const row = Math.floor(idx / 2) % 2;
      const tier = Math.floor(idx / 4);
      const panMesh = new THREE.Mesh(
        panGeo,
        new THREE.MeshStandardMaterial({ color: 0xe87b44, roughness: 0.45, metalness: 0.55 }),
      );
      panMesh.position.set(-1.18 + col * 0.48, 0.14 + tier * 0.115, -0.20 + row * 0.38);
      panMesh.castShadow = true;
      this.walkinPans.push(panMesh);
      this.coldGroup.add(panMesh);
    }

    const carrierShellMat = new THREE.MeshStandardMaterial({ color: 0x3b4452, roughness: 0.72, metalness: 0.12 });
    const cBase = new THREE.Mesh(new THREE.BoxGeometry(1.05, 0.78, 0.86), carrierShellMat);
    cBase.position.set(0.95, 0.40, 0);
    cBase.castShadow = true;
    this.coldGroup.add(cBase);

    this.carrierFoodMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.76, 0.22, 0.58),
      new THREE.MeshStandardMaterial({ color: 0xd89e48, roughness: 0.65 }),
    );
    this.carrierFoodMesh.position.set(0.95, 0.86, 0);
    this.carrierFoodMesh.castShadow = true;
    this.coldGroup.add(this.carrierFoodMesh);

    this.carrierSteamHaze = new THREE.Mesh(
      new THREE.BoxGeometry(0.84, 0.34, 0.66),
      new THREE.MeshBasicMaterial({ color: 0xebf4ff, transparent: true, opacity: 0.22, depthWrite: false }),
    );
    this.carrierSteamHaze.position.set(0.95, 1.02, 0);
    this.coldGroup.add(this.carrierSteamHaze);

    this.carrierLidPivot = new THREE.Group();
    this.carrierLidPivot.position.set(0.95, 1.08, -0.42);
    const lidMesh = new THREE.Mesh(new THREE.BoxGeometry(1.06, 0.08, 0.88), carrierShellMat);
    lidMesh.position.set(0, 0.04, 0.42);
    this.carrierLidPivot.add(lidMesh);
    this.coldGroup.add(this.carrierLidPivot);
    this.scene.add(this.coldGroup);

    // =========================================================================
    // LAB 4: ATKINS CUTTING & TOPOLOGICAL SPLIT + MBD SPATIAL AISLE FLOW
    // =========================================================================
    this.prepGroup = new THREE.Group();
    this.prepGroup.visible = false;

    // Left bay: Maple Butcher Block + Dynamically Split 1->8 Food Cubes + Chef Knife
    const board = new THREE.Mesh(
      new THREE.BoxGeometry(1.35, 0.10, 0.95),
      new THREE.MeshStandardMaterial({ color: 0xb98a56, roughness: 0.72, metalness: 0.04 }),
    );
    board.position.set(-1.12, 0.06, 0);
    board.receiveShadow = true;
    board.castShadow = true;
    this.prepGroup.add(board);

    this.splitCubes = [];
    for (let idx = 0; idx < 8; idx += 1) {
      const cube = new THREE.Mesh(
        new THREE.BoxGeometry(0.24, 0.20, 0.20),
        new THREE.MeshStandardMaterial({ color: 0xe67c32, roughness: 0.55 }),
      );
      cube.castShadow = true;
      this.splitCubes.push(cube);
      this.prepGroup.add(cube);
    }

    this.knifePivot = new THREE.Group();
    this.knifePivot.position.set(-1.12, 0.58, 0);
    this.knifeBladeMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.025, 0.18, 0.72),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.9, roughness: 0.18 }),
    );
    const knifeHandle = new THREE.Mesh(
      new THREE.BoxGeometry(0.055, 0.08, 0.34),
      new THREE.MeshStandardMaterial({ color: 0x23262c, roughness: 0.6 }),
    );
    knifeHandle.position.set(0, 0.03, 0.52);
    this.knifePivot.add(this.knifeBladeMesh, knifeHandle);
    this.prepGroup.add(this.knifePivot);

    // Right bay: Scaled Commercial Corridor (`fs-mbd::kitchen_flow`, scale 0.34 m/m)
    const corrBase = new THREE.Mesh(
      new THREE.BoxGeometry(2.45, 0.04, 1.55),
      new THREE.MeshStandardMaterial({ color: 0x262d36, roughness: 0.8 }),
    );
    corrBase.position.set(0.85, 0.02, 0);
    corrBase.receiveShadow = true;
    this.prepGroup.add(corrBase);

    // South combi-oven fixture (world x=2.26..3.36, y=0.0..0.90 -> local center 0.655, z=0.527)
    const combiBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.374, 0.62, 0.306),
      new THREE.MeshStandardMaterial({ color: 0x9aa6b4, metalness: 0.75, roughness: 0.32 }),
    );
    combiBox.position.set(0.655, 0.34, 0.527);
    combiBox.castShadow = true;
    this.prepGroup.add(combiBox);

    // Combi door hinge at world (2.50, 0.90) -> local (0.55, 0.34, 0.374), leaf 0.62m -> 0.211
    this.corridorCombiDoorPivot = new THREE.Group();
    this.corridorCombiDoorPivot.position.set(0.55, 0.34, 0.374);
    const doorLeaf = new THREE.Mesh(
      new THREE.BoxGeometry(0.211, 0.46, 0.022),
      new THREE.MeshStandardMaterial({ color: 0xe0a95b, emissive: new THREE.Color(0x4a2606), roughness: 0.35 }),
    );
    doorLeaf.position.set(0.1055, 0, 0);
    this.corridorCombiDoorPivot.add(doorLeaf);
    this.prepGroup.add(this.corridorCombiDoorPivot);

    // Movable North Counter Wall (world x=1.05..5.45 -> local center 0.805, width 1.496, depth 0.306)
    this.corridorNorthWall = new THREE.Mesh(
      new THREE.BoxGeometry(1.496, 0.34, 0.306),
      new THREE.MeshStandardMaterial({ color: 0x627082, metalness: 0.6, roughness: 0.4 }),
    );
    this.corridorNorthWall.position.set(0.805, 0.20, -0.20);
    this.prepGroup.add(this.corridorNorthWall);

    // Cook 0 & Cook 1 articulated capsules + rolling 20.5"x26" Speed Rack OBB
    const makeCook = (hex: number): THREE.Group => {
      const g = new THREE.Group();
      const body = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.08, 0.24, 8, 12),
        new THREE.MeshStandardMaterial({ color: hex, roughness: 0.55 }),
      );
      body.position.y = 0.24;
      const head = new THREE.Mesh(
        new THREE.SphereGeometry(0.065, 14, 12),
        new THREE.MeshStandardMaterial({ color: 0xf0d2b8, roughness: 0.6 }),
      );
      head.position.y = 0.46;
      g.add(body, head);
      return g;
    };
    this.corridorCook0 = makeCook(0x5fc3ad);
    this.corridorCook1 = makeCook(0x7fb2ff);
    this.prepGroup.add(this.corridorCook0, this.corridorCook1);

    this.corridorRack = new THREE.Group();
    const rackMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.23, 0.48, 0.18),
      new THREE.MeshStandardMaterial({ color: 0xd8dee6, metalness: 0.85, roughness: 0.25 }),
    );
    rackMesh.position.y = 0.26;
    this.corridorRack.add(rackMesh);
    this.prepGroup.add(this.corridorRack);
    this.scene.add(this.prepGroup);

    this.syncCamera();
    this.syncViewportSize(true);
    this.resizeObserver = new ResizeObserver(() => this.syncViewportSize(false));
    this.resizeObserver.observe(this.container);

    this.onMouseDownBound = (e) => {
      this.pointerDown = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    };
    this.onMouseMoveBound = (e) => {
      if (!this.pointerDown) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.theta -= dx * 0.007;
      this.phi = Math.max(0.28, Math.min(1.42, this.phi - dy * 0.006));
      this.syncCamera();
    };
    this.onMouseUpBound = () => {
      this.pointerDown = false;
    };
    this.onWheelBound = (e) => {
      e.preventDefault();
      this.radius = Math.max(2.2, Math.min(8.5, this.radius * (1 + Math.sign(e.deltaY) * 0.08)));
      this.syncCamera();
    };
    this.onTouchStartBound = (e) => {
      if (e.touches.length === 1) {
        if (e.timeStamp - this.lastTapMs < 320) {
          this.theta = 0.62;
          this.phi = 1.04;
          this.radius = 4.2;
          this.syncCamera();
          this.lastTapMs = -1e9;
          this.touchActive = false;
          return;
        }
        this.lastTapMs = e.timeStamp;
        this.touchActive = true;
        this.lastX = e.touches[0]!.clientX;
        this.lastY = e.touches[0]!.clientY;
      } else if (e.touches.length === 2) {
        this.touchActive = true;
        this.lastPinchDist = Math.hypot(
          e.touches[1]!.clientX - e.touches[0]!.clientX,
          e.touches[1]!.clientY - e.touches[0]!.clientY,
        );
      }
    };
    this.onTouchMoveBound = (e) => {
      if (!this.touchActive) return;
      if (e.touches.length === 1) {
        const dx = e.touches[0]!.clientX - this.lastX;
        const dy = e.touches[0]!.clientY - this.lastY;
        if (Math.hypot(dx, dy) > 2) {
          e.preventDefault();
          this.lastX = e.touches[0]!.clientX;
          this.lastY = e.touches[0]!.clientY;
          this.theta -= dx * 0.008;
          this.phi = Math.max(0.28, Math.min(1.42, this.phi - dy * 0.007));
          this.syncCamera();
        }
      } else if (e.touches.length === 2) {
        e.preventDefault();
        const d = Math.hypot(
          e.touches[1]!.clientX - e.touches[0]!.clientX,
          e.touches[1]!.clientY - e.touches[0]!.clientY,
        );
        if (this.lastPinchDist > 1) {
          this.radius = Math.max(2.2, Math.min(8.5, this.radius * (this.lastPinchDist / Math.max(1, d))));
          this.syncCamera();
        }
        this.lastPinchDist = d;
      }
    };
    this.onTouchEndBound = (e) => {
      if (e.touches.length === 0) this.touchActive = false;
    };
    this.onContextLostBound = (e) => {
      e.preventDefault();
      this.stopLoop();
      this.onContextLost?.("WebGL context lost in Kitchen Lab viewport.");
    };
    this.onContextRestoredBound = () => {
      this.syncViewportSize(true);
      this.onContextRestored?.();
      this.startLoop();
    };

    this.canvas.addEventListener("mousedown", this.onMouseDownBound);
    window.addEventListener("mousemove", this.onMouseMoveBound);
    window.addEventListener("mouseup", this.onMouseUpBound);
    this.canvas.addEventListener("wheel", this.onWheelBound, { passive: false });
    this.canvas.addEventListener("touchstart", this.onTouchStartBound, { passive: true });
    this.canvas.addEventListener("touchmove", this.onTouchMoveBound, { passive: false });
    this.canvas.addEventListener("touchend", this.onTouchEndBound, { passive: true });
    this.canvas.addEventListener("webglcontextlost", this.onContextLostBound);
    this.canvas.addEventListener("webglcontextrestored", this.onContextRestoredBound);

    this.startLoop();
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (!paused) this.scheduler.reset();
  }

  isPaused(): boolean {
    return this.paused;
  }

  getFrameCount(): number {
    return this.frameCounter;
  }

  setActiveLab(lab: LabId): void {
    this.stoveGroup.visible = lab === "stove";
    this.ovenGroup.visible = lab === "oven";
    this.coldGroup.visible = lab === "cold";
    this.prepGroup.visible = lab === "prep";
  }

  applySnapshot(snap: LabSnapshot, cfg: SceneVisualConfig): void {
    this.setActiveLab(snap.activeLab);

    if (snap.activeLab === "stove") {
      const s = snap.stove;
      // Lift entire pan+steak assembly according to real pan_lift_mm slider!
      this.panAssembly.position.y = Math.max(0, (cfg.panLiftMm - 4.0) * 0.015);

      const burnerMat = this.burnerGlowMesh.material as THREE.MeshStandardMaterial;
      const glow = s.burner_glow_rgb;
      const inductionCutout = cfg.source === "induction" && (s.induction_status_code ?? 0) >= 2;
      if (cfg.source === "gas") {
        burnerMat.color.setHex(0x3ba4ff);
        burnerMat.emissive.setHex(0x2d8cff);
      } else if (inductionCutout) {
        burnerMat.color.setHex(0x455060);
        burnerMat.emissive.setHex(0x10141c);
      } else if (glow && glow[0] + glow[1] + glow[2] > 0.02) {
        const peak = Math.max(1.0, glow[0], glow[1], glow[2]);
        burnerMat.color.setRGB(glow[0] / peak, glow[1] / peak, glow[2] / peak);
        burnerMat.emissive.setRGB(glow[0] / peak, glow[1] / peak, glow[2] / peak);
      } else if (cfg.source === "induction") {
        burnerMat.color.setHex(0xff7038);
        burnerMat.emissive.setHex(0xff4a18);
      } else {
        burnerMat.color.setHex(0xff3d24);
        burnerMat.emissive.setHex(0xee240a);
      }
      burnerMat.emissiveIntensity = inductionCutout
        ? 0.1
        : 0.35 + 2.4 * Math.min(1, s.net_power_in_w / 3200);

      const panMat = this.panBodyMesh.material as THREE.MeshStandardMaterial;
      const panGlow = s.pan_glow_rgb;
      if (panGlow && panGlow[0] + panGlow[1] + panGlow[2] > 0.02) {
        const pPeak = Math.max(1.0, panGlow[0], panGlow[1], panGlow[2]);
        panMat.emissive.setRGB(panGlow[0] / pPeak, panGlow[1] / pPeak, panGlow[2] / pPeak);
      } else {
        tempToColor(s.pan_surface_c, panMat.emissive);
      }
      panMat.emissiveIntensity = Math.max(0.05, Math.min(0.65, (s.pan_surface_c - 120) / 220));

      const oilMat = this.oilPoolMesh.material as THREE.MeshStandardMaterial;
      oilMat.color.setHex(s.deglaze_liquid_g > 1 ? 0x7b2234 : s.smoking ? 0x4f3414 : 0xd9a838);

      const volScale = Math.cbrt(Math.max(0.55, Math.min(1.1, s.volume_ratio ?? 1.0)));
      for (let i = 0; i < this.steakSlices.length; i += 1) {
        const mesh = this.steakSlices[i]!;
        mesh.scale.set(volScale, volScale, volScale);
        mesh.position.y = 0.405 + i * 0.037 * volScale;
        const mat = mesh.material as THREE.MeshStandardMaterial;
        const tempC = s.slice_temps_c[i] ?? s.core_temp_c;
        const myo = s.slice_myosin?.[i] ?? 0;
        const mail = s.slice_maillard?.[i] ?? s.maillard_progress;
        steakSliceColor(tempC, mail, myo, i === 0, mat.color);
      }

      const plumeActivity = Math.min(1, s.deglaze_liquid_g / 40 + (s.smoking ? 0.45 : 0.08));
      const etaCap = Math.max(0.15, Math.min(1.0, s.hood_capture_eff ?? 0.95));
      const spillFactor = Math.max(0, 1 - etaCap);
      const plumeSpeed = Math.max(0.5, Math.min(2.4, (s.plume_velocity_m_s ?? 0.9) / 0.85));
      const vMat = this.vaporPoints.material as THREE.PointsMaterial;
      vMat.opacity = plumeActivity * 0.85;
      vMat.color.setHex(s.deglaze_liquid_g > 1 ? 0xfff5ec : 0x9aa4b2);
      const liftOff = this.panAssembly.position.y;
      for (let i = 0; i < this.vaporSeeds.length; i += 1) {
        const seed = this.vaporSeeds[i]!;
        const cycle = (this.simAccumVisualS * seed.speed * plumeSpeed + seed.phase) % 1;
        // Captured streamlines pull inward under Type I hood; spilled streamlines curl outward
        const spills = i / this.vaporSeeds.length > etaCap;
        const spread = spills ? 1 + cycle * (0.95 + 2.2 * spillFactor) : 1 + cycle * 0.35;
        const crossDrift = spills ? cycle * cycle * 0.85 * spillFactor : 0;
        this.vaporPositions[i * 3] = seed.x * spread + crossDrift;
        this.vaporPositions[i * 3 + 1] = 0.42 + liftOff + cycle * (0.65 + 1.05 * plumeActivity);
        this.vaporPositions[i * 3 + 2] = seed.z * spread;
      }
      (this.vaporPoints.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    } else if (snap.activeLab === "oven") {
      const o = snap.oven;
      if (!this.paused) {
        this.ovenFanGroup.rotation.z += 0.08 + cfg.fanSpeed * 0.35;
      }
      const spring = Math.cbrt(Math.max(1, o.oven_spring_ratio));
      this.doughBouleMesh.scale.set(1.2 * spring, 0.72 * spring * 1.15, 1.1 * spring);
      this.doughBouleMesh.position.y = 0.08 + 0.34 * spring;
      const bMat = this.doughBouleMesh.material as THREE.MeshStandardMaterial;
      const p = Math.min(1, o.maillard_progress);
      bMat.color.setRGB(0.92 - 0.45 * p * p, 0.84 - 0.52 * p, 0.68 - 0.48 * Math.sqrt(p));
      const stMat = this.ovenSteamMesh.material as THREE.MeshBasicMaterial;
      stMat.opacity = 0.04 + 0.24 * cfg.steamRh;

      const mwMat = this.mwWaveRing.material as THREE.MeshBasicMaterial;
      if (cfg.microwavePowerW > 10) {
        mwMat.opacity = 0.35 + 0.3 * Math.sin(this.simAccumVisualS * 8);
        mwMat.color.setHex(o.microwave_edge_refusal ? 0xff4d4d : 0x5ce1ff);
        this.mwWaveRing.position.y = 0.38 + 0.22 * Math.sin(this.simAccumVisualS * 4);
      } else {
        mwMat.opacity = 0;
      }
    } else if (snap.activeLab === "cold") {
      const w = snap.walkin;
      const c = snap.carrier;
      const depthScale = cfg.panDepthIn / 4.0;
      for (let i = 0; i < this.walkinPans.length; i += 1) {
        const pm = this.walkinPans[i]!;
        pm.visible = i < cfg.panCount;
        pm.scale.y = Math.max(0.45, depthScale);
        if (pm.visible) {
          const mat = pm.material as THREE.MeshStandardMaterial;
          tempToColor(w.pan_core_c, mat.color);
        }
      }
      this.walkinFrostCoil.scale.y = 1 + Math.min(0.65, w.frost_mass_kg * 0.16);
      this.walkinCurtainMesh.visible = cfg.stripCurtain;
      const pipeMat = this.walkinRefPipeMesh.material as THREE.MeshStandardMaterial;
      pipeMat.color.setHex(w.is_supercritical_co2 ? 0xf3a85b : 0x5fc3ad);
      pipeMat.emissive.setHex(w.is_supercritical_co2 ? 0x6b3508 : 0x10352e);

      const hazeMat = this.walkinAirHaze.material as THREE.MeshBasicMaterial;
      hazeMat.color.setHex(w.box_excursion_41f ? 0xf07a77 : 0x5fc3ad);
      hazeMat.opacity = w.box_excursion_41f ? 0.24 : 0.10;

      this.carrierLidPivot.rotation.x = -cfg.ventFraction * 0.38;
      const cHaze = this.carrierSteamHaze.material as THREE.MeshBasicMaterial;
      cHaze.opacity = 0.06 + 0.36 * c.headspace_rh;
      const fMat = this.carrierFoodMesh.material as THREE.MeshStandardMaterial;
      const crisp = c.crispness_index;
      fMat.color.setRGB(0.52 + 0.34 * crisp, 0.48 + 0.18 * crisp, 0.42 - 0.18 * crisp);
    } else {
      const p = snap.prep;
      if (p) {
        // Left bay: arrange 1 / 2 / 4 / 8 split daughter cubes cleanly (zero Z-fighting!)
        const pieces = p.split_piece_count;
        const foodHex =
          cfg.prepFood === "cooked_beef" ? 0x7b3a29 : cfg.prepFood === "aged_cheddar" ? 0xeab63d : 0xe67c32;
        for (let idx = 0; idx < 8; idx += 1) {
          const c = this.splitCubes[idx]!;
          (c.material as THREE.MeshStandardMaterial).color.setHex(foodHex);
          const ix = idx & 1;
          const iy = (idx >> 1) & 1;
          const iz = (idx >> 2) & 1;
          if (pieces <= 1) {
            c.visible = idx === 0;
            c.scale.set(1.95, 1.85, 1.85);
            c.position.set(-1.12, 0.30, 0);
          } else if (pieces === 2) {
            c.visible = idx < 2;
            c.scale.set(0.95, 1.85, 1.85);
            c.position.set(-1.12 + (ix ? 0.165 : -0.165), 0.30, 0);
          } else if (pieces <= 4) {
            c.visible = idx < 4;
            c.scale.set(0.95, 0.92, 1.85);
            c.position.set(-1.12 + (ix ? 0.165 : -0.165), 0.21 + (iy ? 0.215 : 0), 0);
          } else {
            c.visible = true;
            c.scale.set(0.92, 0.92, 0.92);
            c.position.set(
              -1.12 + (ix ? 0.175 : -0.175),
              0.21 + (iy ? 0.215 : 0),
              iz ? 0.155 : -0.155,
            );
          }
        }

        // Knife chop animation + dull blade amber warning tint
        const stroke = 0.5 + 0.5 * Math.sin(this.simAccumVisualS * 4.5);
        this.knifePivot.position.y = 0.40 + 0.24 * stroke;
        this.knifePivot.rotation.x = -0.12 + 0.24 * stroke;
        const kMat = this.knifeBladeMesh.material as THREE.MeshStandardMaterial;
        kMat.emissive.setHex(p.blunt_crushing_regime ? 0x6e2018 : 0x000000);

        // Right bay: live MBD corridor animation (`fs-mbd::kitchen_flow`, world [0..7.2m] -> local [-0.35..2.05])
        const mapX = (wx: number) => -0.30 + wx * 0.34;
        const mapZ = (wy: number) => 0.68 - wy * 0.34;
        const aisleM = p.aisle_width_in * 0.0254;
        this.corridorNorthWall.position.z = mapZ(0.90 + aisleM + 0.45);
        this.corridorCombiDoorPivot.rotation.y = p.combi_door_open_frac * (Math.PI * 0.5);

        this.corridorCook0.position.set(mapX(p.cook0_xy_yaw[0]), 0.04, mapZ(p.cook0_xy_yaw[1]));
        this.corridorCook0.rotation.y = p.cook0_xy_yaw[2];
        this.corridorCook1.position.set(mapX(p.cook1_xy_yaw[0]), 0.04, mapZ(p.cook1_xy_yaw[1]));
        this.corridorCook1.rotation.y = p.cook1_xy_yaw[2];
        this.corridorRack.position.set(mapX(p.rack0_xy_yaw[0]), 0.04, mapZ(p.rack0_xy_yaw[1]));
        this.corridorRack.rotation.y = p.rack0_xy_yaw[2];
      }
    }
  }

  private syncCamera(): void {
    const sinP = Math.sin(this.phi);
    this.camera.position.set(
      this.radius * sinP * Math.sin(this.theta),
      0.7 + this.radius * Math.cos(this.phi),
      this.radius * sinP * Math.cos(this.theta),
    );
    this.camera.lookAt(0, 0.55, 0);
  }

  private syncViewportSize(force: boolean): void {
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (!force && Math.abs(w - this.lastCssW) <= 2 && Math.abs(h - this.lastCssH) <= 2) {
      return;
    }
    this.lastCssW = w;
    this.lastCssH = h;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private startLoop(): void {
    if (this.rafId !== null || this.disposed) return;
    const tick = (nowMs: number): void => {
      if (this.disposed) return;
      this.rafId = window.requestAnimationFrame(tick);
      if (!this.paused) {
        const steps = this.scheduler.advanceHostFrame(nowMs, (dt) => {
          this.simAccumVisualS += dt;
        });
        if (steps > 0) {
          this.onStepWorker(steps * 0.35);
        }
      }
      this.renderer.render(this.scene, this.camera);
      this.frameCounter += 1;
    };
    this.rafId = window.requestAnimationFrame(tick);
  }

  private stopLoop(): void {
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stopLoop();
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener("mousedown", this.onMouseDownBound);
    window.removeEventListener("mousemove", this.onMouseMoveBound);
    window.removeEventListener("mouseup", this.onMouseUpBound);
    this.canvas.removeEventListener("wheel", this.onWheelBound);
    this.canvas.removeEventListener("touchstart", this.onTouchStartBound);
    this.canvas.removeEventListener("touchmove", this.onTouchMoveBound);
    this.canvas.removeEventListener("touchend", this.onTouchEndBound);
    this.canvas.removeEventListener("webglcontextlost", this.onContextLostBound);
    this.canvas.removeEventListener("webglcontextrestored", this.onContextRestoredBound);

    const seenGeos = new Set<THREE.BufferGeometry>();
    const seenMats = new Set<THREE.Material>();
    this.scene.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry && !seenGeos.has(m.geometry)) {
        seenGeos.add(m.geometry);
        m.geometry.dispose();
      }
      const mat = m.material;
      if (Array.isArray(mat)) {
        for (const item of mat) {
          if (item && !seenMats.has(item)) {
            seenMats.add(item);
            item.dispose();
          }
        }
      } else if (mat && !seenMats.has(mat)) {
        seenMats.add(mat);
        mat.dispose();
      }
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}
