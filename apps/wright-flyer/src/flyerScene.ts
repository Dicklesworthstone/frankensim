// First Flight scene: the Kitty Hawk (or Huffman Prairie) diorama and the
// parametric 1903 Flyer, drawn from the engine's state. The scene applies; the
// engine decides. Nothing here moves the aircraft, its controls or its
// propellers on its own: with no engine frame the Flyer stands on its dolly.

import * as THREE from "three";
import huffmanGrid from "../../../data/wright-flyer/terrain/huffman-prairie-17x17-v1.json";
import kdhGrid from "../../../data/wright-flyer/terrain/kill-devil-hills-17x17-v1.json";
import { applyPose } from "./airframe/applyPose.ts";
import { buildWrightFlyerAirframe } from "./airframe/parametricAirframe.ts";
import { asBuilt, type Design, DESIGN_1903, looksAlike } from "./design.ts";
import { MACHINES, skidsOnTruckM } from "./airframe/machines.ts";
import { computePose, REFERENCE_DIMS } from "./airframe/pose.ts";
import { FlightAudio } from "./audio.ts";
import {
  BASE_FOV_DEG,
  type CameraShot,
  type CameraState,
  easeCameraToward,
  speedFov,
} from "./camera.ts";
import { flashPulse, releaseKick } from "./ceremony.ts";
import { gust01 } from "./audio.ts";
import { orvilleReachableX, sceneWind } from "./dressing.ts";
import {
  buildDressing,
  buildTakeoffDolly,
  SUN_COLOR,
  SUN_DIRECTION,
  sandTileMaterial,
} from "./dressing3d.ts";
import { PronePilot, WILBUR } from "./people.ts";
import { type FlightView, parkedModel } from "./flightView.ts";
import { type HeroModel, loadHeroAirframe } from "./heroModel.ts";
import type { Launch } from "./kernel/protocol.ts";
import { type PresentationProfile } from "./qos.ts";
import { createPostChain } from "./postfx.ts";
import { horizonHex } from "./sky/atmosphere.ts";
import { bigHillDetail, buildTerrainArrays, duneDetail, heightAt } from "./terrainMesh.ts";

/** Where the scene stands: Kill Devil Hills (1903) or Huffman Prairie (1904). */
export interface SceneSite {
  /** Huffman Prairie is landlocked and its grid is a separate survey. */
  huffman: boolean;
  /** The launch rail as the engine's card declares it [m]; the drawn rail is exactly this long. */
  railLengthM: number;
}

/** Chase (behind the machine), pilot (Wilbur's own eyes), ground (Daniels' tripod), arrival (the opening shot). */
export type CameraMode = "arrival" | "chase" | "pilot" | "ground";

export interface FlyerScene {
  /** Rail head in scene axes [m]. */
  readonly launch: readonly [number, number, number];
  /** The diorama itself, for what the page draws into it. Whoever adds to it takes it out again before `dispose`. */
  readonly stage: { readonly scene: THREE.Scene; readonly camera: THREE.PerspectiveCamera; readonly canvas: HTMLCanvasElement; readonly launch: readonly [number, number, number] };
  /** Draw one frame. `view` is null until the engine's first state arrives: the aircraft of the launch then waits at the rail head, and the scenery takes the launch's mean headwind; afterwards, the wind the engine reports. */
  render(dtS: number, view: FlightView | null, next: Pick<Launch, "design" | "headwindMps">): void;
  /** Resolves once the shaders of the first picture are linked. Drawn earlier, that picture would hold the page still for seconds. */
  prepare(): Promise<void>;
  /** Start over, as a new run does: the dolly is back under the machine, and nothing has been released, landed or flashed. */
  reset(): void;
  /** The flight is over (true) or about to start again (false). Over, the camera settles into a slow look round the machine where it stopped, until the pilot picks a camera. */
  setEnded(ended: boolean): void;
  /** Less motion, for a pilot whose system asks for it: the camera keeps still, and nothing shakes or flashes. */
  setReducedMotion(on: boolean): void;
  /** Toggle the optional Smithsonian 3-D wing scan skin (presentation-only; 1903 Flyer only). */
  setHeroWings(enabled: boolean): void;
  setCamera(mode: CameraMode): void;
  camera(): CameraMode;
  resize(width: number, height: number): void;
  applyQuality(profile: PresentationProfile): void;
  dispose(): void;
}

const RAD_TO_DEG = 180 / Math.PI;
/** Trim propeller speed [rad/s]: engine 1025 rpm through the 23:8 chain (the plume systems' normalisation). */
const TRIM_PROP_OMEGA = ((1025 * (8 / 23)) / 60) * 2 * Math.PI;
// Seated view: wider than the chase view, as a pilot's eye takes in the wing tips.
const PILOT_FOV_DEG = 62;

// ONE soundscape for the whole app: a module-level singleton, so a scene
// rebuilt for a new launch never stacks AudioContexts or event listeners.
// The context starts on the first user gesture; Daniels' flash publishes
// `wf-flash` for the shutter click.
const AUDIO = new FlightAudio({ withOcean: true });
const onFirstGesture = (): void => {
  AUDIO.ensureStarted();
  window.removeEventListener("pointerdown", onFirstGesture);
  window.removeEventListener("keydown", onFirstGesture);
};
window.addEventListener("pointerdown", onFirstGesture);
window.addEventListener("keydown", onFirstGesture);
window.addEventListener("wf-flash", () => AUDIO.shutter());

/** Mute or unmute the soundscape; returns whether sound is on afterwards. */
export function toggleSound(): boolean {
  return !AUDIO.toggleMute();
}

export interface FlyerSceneOptions {
  /** Enable the Smithsonian NASM 3-D wing scan on the 1903 Flyer (default: true unless `?hero=0`). */
  heroWings?: boolean;
}

export function createFlyerScene(
  container: HTMLElement,
  site: SceneSite,
  design: Design,
  options: FlyerSceneOptions = {},
): FlyerScene {
  // Presentation-only mobile/compact sizing (zero physics impact):
  // keeps ordinary phones responsive without waiting 45+ slow frames for QoS demotion.
  const compactDevice =
    (typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches) ||
    Math.min(window.innerWidth, window.innerHeight) <= 500;
  // Logarithmic depth: the diorama spans 0.1 m (cockpit) to 2.6 km (sky dome).
  const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, compactDevice ? 1 : 2));
  renderer.shadowMap.enabled = !compactDevice;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  container.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  // The fog is the sky's own horizon colour: far ground dissolves into what stands above it, with no brighter band between.
  const atmosphereFogHex = horizonHex(SUN_DIRECTION);
  scene.background = new THREE.Color(atmosphereFogHex);
  // Aerial perspective as the coast wears it: haze that thickens with distance and has no near edge, so the far
  // dunes dissolve into the sky band instead of standing against it as a dark cut-out. About 60% by 900 m, 85% by 1.8 km.
  scene.fog = new THREE.FogExp2(atmosphereFogHex, 0.0011);
  // Far plane clears the sky dome (2600 m) and the Atlantic.
  const camera = new THREE.PerspectiveCamera(BASE_FOV_DEG, 1, 0.1, 5000);
  camera.position.set(9, 3.2, 11);
  camera.lookAt(0, 1.2, 0);
  let camState: CameraState = { pos: [9, 3.2, 11], look: [0, 1.2, 0], fovDeg: BASE_FOV_DEG };
  const post = createPostChain(renderer, scene, camera);
  if (compactDevice) {
    post.setPixelRatio(Math.min(window.devicePixelRatio, 1));
    post.setTier(2);
  }

  AUDIO.setSurfEnabled(!site.huffman);
  // The REAL site tile (3DEP grids): heightfield + splat, with a
  // presentation-only relief layer. The launch and camp corridor stays at survey height.
  const siteRelief = (xRel: number, zRel: number): number =>
    site.huffman
      ? duneDetail(xRel, zRel, { amplitudeM: 2.2 })
      : duneDetail(xRel, zRel) + bigHillDetail(xRel, zRel);
  const grid = site.huffman ? huffmanGrid : kdhGrid;
  const terrain = buildTerrainArrays(grid, compactDevice ? 128 : 256, siteRelief);
  const tGeo = new THREE.BufferGeometry();
  tGeo.setAttribute("position", new THREE.BufferAttribute(terrain.positions, 3));
  tGeo.setAttribute("color", new THREE.BufferAttribute(terrain.colors, 3));
  tGeo.setAttribute("uv", new THREE.BufferAttribute(terrain.uvs, 2));
  tGeo.setIndex(new THREE.BufferAttribute(terrain.indices, 1));
  tGeo.computeVertexNormals();
  // The sand takes the shadows: the aircraft, its truck, the camp and the men cast them.
  const sand = new THREE.Mesh(tGeo, sandTileMaterial());
  sand.receiveShadow = true;
  scene.add(sand);
  const launch: [number, number, number] = [terrain.launch[0], terrain.launch[1], terrain.launch[2]];
  // The camera starts behind the rail head, where the chase view sits, so a scene
  // built for a new launch never opens on empty ground far from the aircraft.
  camera.position.set(launch[0] - 11.5, launch[1] + 3.2, launch[2] + 0.001);
  camera.lookAt(launch[0], launch[1] + 1.2, launch[2]);
  camState = { pos: [launch[0] - 11.5, launch[1] + 3.2, launch[2] + 0.001], look: [launch[0], launch[1] + 1.2, launch[2]], fovDeg: BASE_FOV_DEG };

  // ONE sun, along the direction the sky texture paints its disc from. The shadow
  // box covers the launch flat, the rail corridor and the camp.
  const sun = new THREE.DirectionalLight(SUN_COLOR, 2.6);
  sun.position.set(
    launch[0] + SUN_DIRECTION[0] * 160,
    launch[1] + SUN_DIRECTION[1] * 160,
    launch[2] + SUN_DIRECTION[2] * 160,
  );
  sun.target.position.set(launch[0] + 15, launch[1], launch[2]);
  scene.add(sun.target);
  sun.castShadow = true;
  const shadowSize = compactDevice ? 1024 : 2048;
  sun.shadow.mapSize.set(shadowSize, shadowSize);
  sun.shadow.camera.left = -80;
  sun.shadow.camera.right = 110;
  sun.shadow.camera.top = 70;
  sun.shadow.camera.bottom = -60;
  sun.shadow.camera.near = 40;
  sun.shadow.camera.far = 340;
  sun.shadow.bias = -0.00035;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, new THREE.HemisphereLight(0xbcd0e8, 0x8a7d64, 0.85));

  const airframe = buildWrightFlyerAirframe(design);
  scene.add(airframe.group);
  const machine = MACHINES[design.year];
  // The truck stands where the brothers had the centre of gravity, whatever a visitor makes of it.
  const truckAheadM = launch[0] - parkedModel(launch, asBuilt(design.year)).position[0];
  // Smithsonian NASM 3-D scan skin (615 KB Draco glTF, loads in < 1.4 s).
  // Enabled by default on the 1903 Flyer unless `?hero=0` or toggled off in Conditions.
  // The dossier-sourced parametric rig stays authoritative; the scan replaces ONLY the two wing surfaces.
  const canUseHeroScan = looksAlike(design, DESIGN_1903);
  const heroParam = new URLSearchParams(window.location.search).get("hero");
  let heroWanted = options.heroWings ?? (heroParam !== null ? heroParam !== "0" : !compactDevice);
  let mountedHero: HeroModel | null = null;
  let heroRequested = false;
  let disposed = false;
  const applyHeroVisibility = (): void => {
    const show = heroWanted && mountedHero !== null && canUseHeroScan;
    airframe.upperWing.visible = !show;
    airframe.lowerWing.visible = !show;
    if (mountedHero !== null) {
      mountedHero.group.visible = show;
    }
  };
  const ensureHeroLoaded = (): void => {
    if (!canUseHeroScan || !heroWanted || mountedHero !== null || heroRequested) {
      return;
    }
    heroRequested = true;
    void loadHeroAirframe().then(async (hero) => {
      if (hero === null) {
        return;
      }
      if (disposed) {
        // The scene was let go of while the scan loaded: it must not land on a dead airframe.
        hero.dispose();
        return;
      }
      hero.group.visible = false;
      airframe.addWarped(hero.group);
      await post.prepare(!renderer.shadowMap.enabled);
      if (disposed) {
        hero.dispose();
        return;
      }
      mountedHero = hero;
      applyHeroVisibility();
    });
  };
  ensureHeroLoaded();
  // The pilot: the prone Wilbur, hands coupled to the canard deflection the engine applied. His frame is the
  // cradle's: +z towards the nose, +x to his left, the wing's top at y = 0.
  const wilburFig = new PronePilot(WILBUR);
  airframe.cradleGroup.add(wilburFig.group);

  const tileExtent = (grid.grid_n - 1) * grid.spacing_m;
  const half = tileExtent / 2;
  // Grids store ABSOLUTE elevations (KDH ~0 m, Huffman ~242 m); the dome, clouds
  // and sand skirt anchor to the tile's lowest point.
  const baseY = Math.min(...grid.rows_south_to_north.flat());
  const dressing = buildDressing(
    launch,
    site.railLengthM,
    tileExtent,
    !site.huffman, // the Atlantic is a Kill Devil Hills fact
    baseY,
    (xRel: number, zRel: number) =>
      heightAt(grid, launch[0] + xRel + half, -(launch[2] + zRel) + half) - launch[1] + siteRelief(xRel, zRel),
  );
  scene.add(dressing.group);
  // The takeoff dolly rides the rail under the machine until the engine lifts it off,
  // then stays where it was left.
  const dolly = buildTakeoffDolly(skidsOnTruckM(machine));
  dolly.position.set(launch[0], launch[1], launch[2]);
  scene.add(dolly);
  let dollyDropped = false;
  let orvilleReleaseX: number | null = null;
  let orvilleReleaseT: number | null = null;
  let landedX: number | null = null;
  let landedT: number | null = null;
  let elapsedS = 0;
  let propAngleRad = 0;
  // Everything latched to one run. A new run rewinds the engine's clock, so the render lets go of it all then, as `reset` does.
  let lastTimeS = 0;
  let lastYawRad = 0;
  let ended = false;
  /** The next shot is a cut, not an ease: out of the pilot's seat an ease would fly through the wing. */
  let cutNext = false;
  let reducedMotion = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  /** The ended shot's angle about the machine [rad]. */
  let orbitRad = 0;
  /**
   * Two clocks for the dressing. The story is the aircraft's own timeline: the engine's time while a flight runs,
   * and wall time after it ends, so Orville finishes his run to the machine while the camera looks round it. The
   * world is everything else, the sea, the clouds, the birds and the fire: wall time whenever no flight runs.
   * Neither jumps when a flight begins, and both stand still while the engine is paused.
   */
  let storyT = 0;
  let worldT = 0;
  /** The engine's time at the last frame while a flight runs; null otherwise. */
  let lastEngineT: number | null = null;

  // Daniels' bulb: a white punch on the pilot view (the in-scene lamp flashes for the others).
  const flashcard = document.createElement("div");
  flashcard.style.cssText = "position:fixed;inset:0;background:#fff;opacity:0;pointer-events:none;z-index:25";
  container.appendChild(flashcard);
  let lastFlashT: number | null = null;
  const onFlash = (): void => {
    lastFlashT = elapsedS;
  };
  window.addEventListener("wf-flash", onFlash);

  const reset = (): void => {
    dollyDropped = false;
    orvilleReleaseX = null;
    orvilleReleaseT = null;
    landedX = null;
    landedT = null;
    lastFlashT = null;
    dolly.position.set(launch[0], launch[1], launch[2]);
  };

  // Head look in the pilot's seat: pointer lock while seated, the mouse moves the
  // gaze (clamped); ESC releases (browser default).
  let headYawRad = 0;
  // The gaze starts nearly level, a touch down: over the canard and under the upper wing.
  let headPitchRad = -0.06;
  let preset: CameraMode = "arrival";
  const onMouseMove = (e: MouseEvent): void => {
    if (document.pointerLockElement !== renderer.domElement) {
      return;
    }
    headYawRad = Math.max(-1.35, Math.min(1.35, headYawRad - e.movementX * 0.0022));
    headPitchRad = Math.max(-0.5, Math.min(0.6, headPitchRad - e.movementY * 0.0018));
  };
  const canvasClick = (): void => {
    if (preset === "pilot" && document.pointerLockElement !== renderer.domElement) {
      renderer.domElement.requestPointerLock?.();
    }
  };
  window.addEventListener("mousemove", onMouseMove);
  renderer.domElement.addEventListener("click", canvasClick);

  const setCamera = (mode: CameraMode): void => {
    preset = mode;
    // Leaving the seat must release the pointer, or the cursor stays captured.
    if (mode !== "pilot" && document.pointerLockElement === renderer.domElement) {
      document.exitPointerLock?.();
    }
  };

  const tmpQ = new THREE.Quaternion();
  const tmpV = new THREE.Vector3();
  const tmpGaze = new THREE.Vector3();
  const noseV = new THREE.Vector3();
  const pilotShot = (view: FlightView): CameraShot => {
    // Wilbur's own eyes, on the head his body's rig puts where a man lies in the cradle, looking out
    // between the canard's two planes. Eye and gaze ride the airframe, so roll, pitch and yaw all
    // show in the horizon.
    tmpQ.set(view.orientation[0], view.orientation[1], view.orientation[2], view.orientation[3]);
    const eye = wilburFig.eye(tmpV);
    const pitch = headPitchRad;
    const yaw = headYawRad;
    // The model's +x points left, so a positive head yaw looks left.
    const gaze = tmpGaze
      .set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch))
      .applyQuaternion(tmpQ);
    return {
      pos: [eye.x, eye.y, eye.z],
      look: [eye.x + gaze.x * 30, eye.y + gaze.y * 30, eye.z + gaze.z * 30],
    };
  };

  const surfFacing01 = (): number => {
    // The Atlantic lies east (scene +x): the eastward share of the view direction.
    const dx = camState.look[0] - camState.pos[0];
    const dz = camState.look[2] - camState.pos[2];
    const len = Math.hypot(dx, dz);
    return len > 1e-6 ? Math.max(0, dx / len) : 0;
  };

  let drawn = false;
  /** Pictures wait while shaders they need are linked: drawn at once, they would hold the whole page still for as long. */
  let linking = 0;
  const link = async (): Promise<void> => {
    linking += 1;
    await post.prepare(!renderer.shadowMap.enabled);
    linking -= 1;
  };
  // The men's detailed bodies take the place of simple ones when their files have come, and bring shaders of their own.
  const bodiesLinked = Promise.all([wilburFig.ready, dressing.ready]).then(link);
  /** The profile last asked for: one that was overtaken while its shaders were linked is not applied. */
  let quality: PresentationProfile | null = null;
  const setQuality = (profile: PresentationProfile): void => {
    // Presentation only: pixel ratio, particle budget and the shadow map; the
    // physics is the engine's and never changes with it.
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, profile.pixelRatioCap));
    post.setPixelRatio(Math.min(window.devicePixelRatio, profile.pixelRatioCap));
    post.setTier(profile.fieldThrottle);
    const shadows = profile.fieldThrottle < 2;
    if (renderer.shadowMap.enabled !== shadows) {
      renderer.shadowMap.enabled = shadows;
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh && Array.isArray(mesh.material)) {
          mesh.material.forEach((m) => {
            m.needsUpdate = true;
          });
        } else if (mesh.isMesh) {
          (mesh.material as THREE.Material).needsUpdate = true;
        }
      });
    }
    dressing.setParticleLevel(profile.fieldThrottle);
  };

  return {
    launch,
    stage: { scene, camera, canvas: renderer.domElement, launch },
    setCamera,
    camera: (): CameraMode => preset,
    reset,
    setEnded(on: boolean): void {
      if (on === ended) {
        return;
      }
      ended = on;
      // The look begins where the chase camera stood, behind the machine; from the pilot's seat it is a cut.
      orbitRad = lastYawRad + Math.PI;
      cutNext = on && preset === "pilot";
    },
    setReducedMotion(on: boolean): void {
      reducedMotion = on;
    },
    setHeroWings(enabled: boolean): void {
      heroWanted = enabled;
      if (enabled) {
        ensureHeroLoaded();
      }
      applyHeroVisibility();
    },
    render(dtS: number, view: FlightView | null, { design: now, headwindMps }): void {
      drawn = true;
      elapsedS += dtS;
      if (view !== null && !ended && lastEngineT !== null && view.timeS >= lastEngineT) {
        // In flight: both clocks follow the engine.
        storyT += view.timeS - lastEngineT;
        worldT += view.timeS - lastEngineT;
      } else if (view !== null && !ended) {
        // A flight begins: the world keeps wall time, and the story starts over from the engine's first frame, so
        // the dressing sees the clock rewind and starts Orville at the rail head again.
        worldT += dtS;
        storyT = view.timeS;
      } else {
        // Before a flight and after one: both keep wall time.
        worldT += dtS;
        storyT += dtS;
      }
      lastEngineT = view !== null && !ended ? view.timeS : null;
      let aircraftX = 0;
      let cam: CameraShot;
      if (view !== null) {
        if (view.timeS < lastTimeS) {
          reset();
        }
        lastTimeS = view.timeS;
        propAngleRad = (propAngleRad + view.omegaPropRadS * dtS) % (2 * Math.PI);
        airframe.group.position.set(view.position[0], view.position[1], view.position[2]);
        airframe.group.quaternion.set(
          view.orientation[0],
          view.orientation[1],
          view.orientation[2],
          view.orientation[3],
        );
        const pose = computePose(
          {
            canardDeg: view.canardRad * RAD_TO_DEG,
            warpDeg: view.warpRad * RAD_TO_DEG,
            rudderDeg: 0,
            coupled: true,
            propAngleRad,
          },
          REFERENCE_DIMS,
          { warpStopDeg: now.warpStopRad * RAD_TO_DEG, rudderPerWarp: machine.rudder.perWarp },
        );
        applyPose(airframe, pose);
        // Cockpit feel: the pilot's lever mirrors the applied canard.
        airframe.setLeverTilt(pose.canardRad);
        aircraftX = view.position[0] - launch[0];
        // Heading: where the model's nose points in scene axes.
        noseV.set(0, 0, 1).applyQuaternion(airframe.group.quaternion);
        const yaw = Math.atan2(noseV.z, noseV.x);
        lastYawRad = yaw;
        if (ended) {
          // The flight is over: a slow look round the machine where it stopped, it sitting left of the result
          // card on a wide screen and above it on a tall one.
          if (!reducedMotion) {
            orbitRad += 0.05 * dtS;
          }
          const tall = camera.aspect < 1;
          const radius = tall ? 22 : 14;
          const side = tall ? 0 : 4.2;
          cam = {
            pos: [
              view.position[0] + radius * Math.cos(orbitRad),
              view.position[1] + (tall ? 6 : 2.8),
              view.position[2] + radius * Math.sin(orbitRad),
            ],
            look: [
              view.position[0] + side * Math.sin(orbitRad),
              view.position[1] + (tall ? -2.2 : 0.6),
              view.position[2] - side * Math.cos(orbitRad),
            ],
          };
        } else {
          // On a tall screen the chase camera stands further back so the 40 ft span stays in frame.
          const pullback = camera.aspect < 1 ? 1.7 : 1;
          cam =
            preset === "pilot"
              ? pilotShot(view)
              : preset === "chase"
                ? {
                    pos: [
                      view.position[0] - 11.5 * pullback * Math.cos(yaw),
                      view.position[1] + 2.8 * pullback,
                      view.position[2] - 11.5 * pullback * Math.sin(yaw) + 0.001,
                    ],
                    look: [view.position[0], view.position[1] + 1.3, view.position[2]],
                  }
                : preset === "ground"
                  ? {
                      pos: [launch[0] - 6, launch[1] + 1.6, launch[2] + 9],
                      look: [view.position[0], view.position[1] + 0.8, view.position[2]],
                    }
                  : { pos: camState.pos, look: [view.position[0], view.position[1] + 1.0, view.position[2]] };
        }
        camState = cutNext ? { pos: cam.pos, look: cam.look, fovDeg: camState.fovDeg } : easeCameraToward(camState, cam, dtS, preset === "pilot" && !ended ? 14 : 5.5);
        cutNext = false;
        camera.position.set(camState.pos[0], camState.pos[1], camState.pos[2]);
        camera.lookAt(camState.look[0], camState.look[1], camState.look[2]);
        let fov = speedFov(preset === "pilot" && !ended ? PILOT_FOV_DEG : BASE_FOV_DEG, view.airspeedMps);
        // The release's kick, felt only from the seat, and never by a pilot who asks for less motion.
        if (preset === "pilot" && !ended && !reducedMotion) {
          const kick = releaseKick(orvilleReleaseT === null ? null : view.timeS - orvilleReleaseT);
          fov += kick.fovKickDeg;
          if (kick.shakeAmpM > 0) {
            camera.position.y += kick.shakeAmpM * Math.sin(elapsedS * 47);
            camera.position.z += kick.shakeAmpM * 0.6 * Math.sin(elapsedS * 31 + 1.3);
          }
        }
        if (Math.abs(fov - camera.fov) > 0.01) {
          camera.fov = fov;
          camera.updateProjectionMatrix();
        }
        // From his own seat a pilot does not see his head: the camera is inside it, and a hat's
        // lining is no view. He is drawn for every other camera, and again once the flight is over.
        wilburFig.group.visible = preset !== "pilot" || ended;
        wilburFig.setControls(view.canardRad, view.warpRad);
        // Orville holds the wingtip along the rail and lets go at the first off-rail frame.
        if (!view.onRail && orvilleReleaseX === null) {
          orvilleReleaseX = orvilleReachableX(view.timeS, aircraftX);
          orvilleReleaseT = storyT;
          AUDIO.twang();
        }
        if (view.skidInContact && landedX === null) {
          landedX = aircraftX;
          landedT = storyT;
          AUDIO.sandCrunch();
        }
        dressing.animate(storyT, worldT, sceneWind(view.windMps[0], view.windMps[1]), {
          onRail: view.onRail,
          aircraftX,
          aircraftY: view.position[1] - launch[1],
          releaseX: orvilleReleaseX,
          releaseT: orvilleReleaseT,
          landedX,
          landedT,
          machine: {
            x: aircraftX,
            rpm01: Math.min(1, Math.max(0, view.omegaPropRadS / TRIM_PROP_OMEGA)),
            dustT: landedT ?? undefined,
          },
        });
        AUDIO.update({
          propOmegaRadS: view.omegaPropRadS,
          airspeedMps: view.airspeedMps,
          onRail: view.onRail,
          groundSpeedMps: view.onRail ? view.groundSpeedMps : 0,
          nowS: view.timeS,
          gust01: gust01(view.windMps[0], view.windMps[1], headwindMps),
          alphaDeg: (view.alphaRad * 180) / Math.PI,
          surfFacing01: surfFacing01(),
        });
      } else {
        // No engine state yet: the Flyer stands on its dolly at the rail head.
        // A slow orbit of the parked Flyer, opening on its front-left quarter where a biplane shows
        // its two planes, further back and higher on a tall screen.
        const portrait = camera.aspect < 1;
        // Far enough back that the 40 ft span clears the edge of the frame.
        const radius = portrait ? 27 : 19;
        const angle = reducedMotion ? 1.1 : 1.1 + 0.04 * elapsedS;
        cam = {
          pos: [
            launch[0] + radius * Math.cos(angle),
            launch[1] + (portrait ? 8 : 4.4),
            launch[2] + radius * Math.sin(angle),
          ],
          // The welcome card sits on the right of a wide screen and at the foot of a tall one: the parked Flyer is
          // framed left of centre there, and in the upper part of the view here.
          look: [
            launch[0] + 1.5 + (portrait ? 0 : 3.2 * Math.sin(angle)),
            launch[1] + (portrait ? -1.6 : 2.6),
            launch[2] - (portrait ? 0 : 3.2 * Math.cos(angle)),
          ],
        };
        camState = easeCameraToward(camState, cam, dtS);
        camera.position.set(camState.pos[0], camState.pos[1], camState.pos[2]);
        camera.lookAt(camState.look[0], camState.look[1], camState.look[2]);
        const fovIdle = speedFov(BASE_FOV_DEG, headwindMps);
        if (Math.abs(fovIdle - camera.fov) > 0.01) {
          camera.fov = fovIdle;
          camera.updateProjectionMatrix();
        }
        // Where it waits between flights, on its truck at the rail head, whatever the last flight's last frame drew.
        const waiting = parkedModel(launch, now);
        airframe.group.position.set(...waiting.position);
        airframe.group.quaternion.set(...waiting.orientation);
        aircraftX = waiting.position[0] - launch[0];
        airframe.setLeverTilt(0);
        applyPose(
          airframe,
          computePose({ canardDeg: 0, warpDeg: 0, rudderDeg: 0, coupled: true, propAngleRad: 0 }),
        );
        dressing.animate(storyT, worldT, sceneWind(-headwindMps, 0), { onRail: true, aircraftX, aircraftY: waiting.position[1] - launch[1], releaseX: null, releaseT: null });
        AUDIO.update({
          propOmegaRadS: 0,
          airspeedMps: 0,
          onRail: true,
          groundSpeedMps: 0,
          nowS: elapsedS,
          surfFacing01: surfFacing01(),
        });
      }
      // The dolly rides the rail under the machine until it lifts off, then stays
      // where it was left: a real object on the track, never hidden.
      if (view !== null && !view.onRail) {
        dollyDropped = true;
      }
      if (!dollyDropped) {
        dolly.position.x = launch[0] + aircraftX + truckAheadM;
      }
      flashcard.style.opacity = String(
        preset === "pilot" && !ended && !reducedMotion && lastFlashT !== null ? flashPulse(elapsedS - lastFlashT) : 0,
      );
      if (linking === 0) {
        post.render(dtS);
      }
    },
    // A slow network gets the first picture with the simple bodies.
    prepare: () => Promise.race([bodiesLinked, new Promise((resolve) => setTimeout(resolve, 3000)).then(link)]),
    applyQuality(profile: PresentationProfile): void {
      quality = profile;
      const direct = profile.fieldThrottle === 2;
      if (!drawn || direct === !renderer.shadowMap.enabled) {
        setQuality(profile);
        return;
      }
      // Shadows and passes come or go with other shaders: the picture stays as it is until those are linked.
      void post.prepare(direct).then(() => {
        if (!disposed && quality === profile) {
          setQuality(profile);
        }
      });
    },
    resize(width: number, height: number): void {
      renderer.setSize(width, height);
      post.setSize(width, height);
      camera.aspect = width / Math.max(1, height);
      camera.updateProjectionMatrix();
    },
    dispose(): void {
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("wf-flash", onFlash);
      disposed = true;
      mountedHero?.dispose();
      wilburFig.dispose();
      dressing.dispose();
      flashcard.remove();
      post.dispose();
      // Everything built for this scene: the ground, the camp, the people, the airframe, and their textures.
      scene.traverse((obj) => {
        const drawn = obj as THREE.Mesh;
        if (!drawn.isMesh && !(obj as THREE.Sprite).isSprite) {
          return;
        }
        drawn.geometry.dispose();
        const materials = Array.isArray(drawn.material) ? drawn.material : [drawn.material];
        for (const material of materials) {
          for (const value of Object.values(material)) {
            if (value instanceof THREE.Texture) {
              value.dispose();
            }
          }
          material.dispose();
        }
      });
      renderer.dispose();
      container.removeChild(renderer.domElement);
    },
  };
}
