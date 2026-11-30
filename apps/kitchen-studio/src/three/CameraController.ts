import * as THREE from "three";
import { type LoadedKitchenScene } from "./KitchenSceneLoader.ts";

/**
 * Interactive 3D Camera Controller for Commercial Kitchen Studio.
 *
 * Supports:
 * - One-finger / mouse-drag spherical orbit + inertia damping
 * - Absolute two-finger pinch zoom + two-finger pan (touchmove { passive: false }
 *   gated on active gesture so vertical page scrolling is never hijacked)
 * - Double-tap reset to active camera preset
 * - WASD / Arrow walkthrough with room floor & wall bounds clamping
 * - `prefers-reduced-motion` instant transitions
 * - All 6 canonical KM10.7 Camera Presets including live Chef First-Person POV
 *   and 4K Virtual-Frustum Security Cam.
 */

export type CameraPresetId =
  | "isometric"
  | "cookline"
  | "pass"
  | "coldchain"
  | "chef_pov"
  | "security_4k";

export interface CameraPresetSpec {
  readonly id: CameraPresetId;
  readonly label: string;
  readonly shortLabel: string;
  readonly fovDeg: number;
}

export const CAMERA_PRESETS: readonly CameraPresetSpec[] = [
  { id: "isometric", label: "Isometric Overview", shortLabel: "Iso", fovDeg: 42 },
  { id: "cookline", label: "Hot Cookline", shortLabel: "Cookline", fovDeg: 44 },
  { id: "pass", label: "Plating / Expo Pass", shortLabel: "Expo Pass", fovDeg: 42 },
  { id: "coldchain", label: "Walk-In & Cold Chain", shortLabel: "Cold Chain", fovDeg: 45 },
  { id: "chef_pov", label: "Chef First-Person POV", shortLabel: "Chef POV", fovDeg: 68 },
  { id: "security_4k", label: "4K Virtual-Frustum Security Cam", shortLabel: "4K Cam", fovDeg: 76 },
] as const;

export interface CameraBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minZ: number;
  readonly maxZ: number;
  readonly maxY: number;
}

export class CameraController {
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly onPresetChanged?: (preset: CameraPresetId) => void;
  private preset: CameraPresetId;
  private reducedMotion: boolean;
  private bounds: CameraBounds;

  // Spherical orbit target & desired states for damped inertia
  private readonly target: THREE.Vector3;
  private readonly desiredTarget: THREE.Vector3;
  private sphericalRadius: number;
  private desiredRadius: number;
  private sphericalTheta: number;
  private desiredTheta: number;
  private sphericalPhi: number;
  private desiredPhi: number;

  // Gesture state
  private pointerDown: boolean;
  private pointerButton: number;
  private lastPointerX: number;
  private lastPointerY: number;
  private pointerDragDistancePx: number;
  private touchGestureActive: boolean;
  private lastTouchDist: number;
  private lastTouchMidX: number;
  private lastTouchMidY: number;
  private lastTapTimestampMs: number;
  private readonly pressedKeys: Set<string>;

  // Bound event handlers for symmetrical add/removeEventListener cleanup
  private readonly onMouseDownBound: (e: MouseEvent) => void;
  private readonly onMouseMoveBound: (e: MouseEvent) => void;
  private readonly onMouseUpBound: () => void;
  private readonly onWheelBound: (e: WheelEvent) => void;
  private readonly onTouchStartBound: (e: TouchEvent) => void;
  private readonly onTouchMoveBound: (e: TouchEvent) => void;
  private readonly onTouchEndBound: (e: TouchEvent) => void;
  private readonly onKeyDownBound: (e: KeyboardEvent) => void;
  private readonly onKeyUpBound: (e: KeyboardEvent) => void;
  private readonly onContextMenuBound: (e: Event) => void;

  private activeKitchen: LoadedKitchenScene | null;

  constructor(
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
    onPresetChanged?: (preset: CameraPresetId) => void,
  ) {
    this.camera = camera;
    this.domElement = domElement;
    this.onPresetChanged = onPresetChanged;
    this.preset = "isometric";
    this.reducedMotion =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.bounds = { minX: -10, maxX: 10, minZ: -12, maxZ: 12, maxY: 14 };

    this.target = new THREE.Vector3(0, 0.9, 0);
    this.desiredTarget = new THREE.Vector3(0, 0.9, 0);
    this.sphericalRadius = 9.5;
    this.desiredRadius = 9.5;
    this.sphericalTheta = -Math.PI * 0.72;
    this.desiredTheta = -Math.PI * 0.72;
    this.sphericalPhi = 1.02;
    this.desiredPhi = 1.02;

    this.pointerDown = false;
    this.pointerButton = 0;
    this.lastPointerX = 0;
    this.lastPointerY = 0;
    this.pointerDragDistancePx = 0;
    this.touchGestureActive = false;
    this.lastTouchDist = 0;
    this.lastTouchMidX = 0;
    this.lastTouchMidY = 0;
    this.lastTapTimestampMs = -1e9;
    this.pressedKeys = new Set();
    this.activeKitchen = null;

    this.onMouseDownBound = (e) => this.handleMouseDown(e);
    this.onMouseMoveBound = (e) => this.handleMouseMove(e);
    this.onMouseUpBound = () => this.handleMouseUp();
    this.onWheelBound = (e) => this.handleWheel(e);
    this.onTouchStartBound = (e) => this.handleTouchStart(e);
    this.onTouchMoveBound = (e) => this.handleTouchMove(e);
    this.onTouchEndBound = (e) => this.handleTouchEnd(e);
    this.onKeyDownBound = (e) => this.handleKeyDown(e);
    this.onKeyUpBound = (e) => this.handleKeyUp(e);
    this.onContextMenuBound = (e) => e.preventDefault();

    this.domElement.addEventListener("mousedown", this.onMouseDownBound);
    window.addEventListener("mousemove", this.onMouseMoveBound);
    window.addEventListener("mouseup", this.onMouseUpBound);
    this.domElement.addEventListener("wheel", this.onWheelBound, { passive: false });
    this.domElement.addEventListener("touchstart", this.onTouchStartBound, { passive: true });
    this.domElement.addEventListener("touchmove", this.onTouchMoveBound, { passive: false });
    this.domElement.addEventListener("touchend", this.onTouchEndBound, { passive: true });
    this.domElement.addEventListener("contextmenu", this.onContextMenuBound);
    window.addEventListener("keydown", this.onKeyDownBound);
    window.addEventListener("keyup", this.onKeyUpBound);
  }

  getPreset(): CameraPresetId {
    return this.preset;
  }

  wasRecentDrag(): boolean {
    return this.pointerDragDistancePx > 6;
  }

  bindKitchen(kitchen: LoadedKitchenScene, snapImmediate = true): void {
    this.activeKitchen = kitchen;
    const room = kitchen.blueprint.spec;
    this.bounds = {
      minX: -room.width_m * 0.65 - 1.5,
      maxX: room.width_m * 0.65 + 1.5,
      minZ: -room.depth_m * 0.65 - 1.5,
      maxZ: room.depth_m * 0.65 + 1.5,
      maxY: Math.max(room.ceiling_height_m * 3.5, 16),
    };
    this.applyPreset(this.preset, snapImmediate);
  }

  applyPreset(presetId: CameraPresetId, snapImmediate = false): void {
    this.preset = presetId;
    const spec = CAMERA_PRESETS.find((p) => p.id === presetId) ?? CAMERA_PRESETS[0]!;
    this.camera.fov = spec.fovDeg;
    this.camera.updateProjectionMatrix();

    if (!this.activeKitchen || presetId === "chef_pov") {
      return;
    }

    const bp = this.activeKitchen.blueprint;
    const room = bp.spec;
    const span = Math.hypot(room.width_m, room.depth_m);

    if (presetId === "isometric") {
      this.desiredTarget.set(0, 0.9, 0);
      this.desiredRadius = Math.max(6.8, span * 0.88);
      this.desiredTheta = -Math.PI * 0.76; // Looks cleanly from -X, -Z cutaway corner toward cookline
      this.desiredPhi = 0.96;
    } else if (presetId === "cookline") {
      const p = this.activeKitchen.zUpToWorld(bp.hot_zone_center_m);
      this.desiredTarget.set(p.x, 1.05, p.z);
      this.desiredRadius = Math.max(3.2, Math.min(5.2, room.width_m * 0.55));
      this.desiredTheta = -Math.PI * 0.92;
      this.desiredPhi = 1.24;
    } else if (presetId === "pass") {
      const p = this.activeKitchen.zUpToWorld(bp.pass_zone_center_m);
      this.desiredTarget.set(p.x, 1.0, p.z);
      this.desiredRadius = Math.max(3.2, Math.min(4.8, room.width_m * 0.52));
      this.desiredTheta = -Math.PI * 0.65;
      this.desiredPhi = 1.18;
    } else if (presetId === "coldchain") {
      const p = this.activeKitchen.zUpToWorld(bp.cold_zone_center_m);
      this.desiredTarget.set(p.x, 1.15, p.z);
      this.desiredRadius = Math.max(3.8, Math.min(5.8, room.width_m * 0.58));
      this.desiredTheta = -Math.PI * 0.78;
      this.desiredPhi = 1.15;
    } else if (presetId === "security_4k") {
      // High ceiling corner wide-angle virtual-frustum security camera
      this.desiredTarget.set(0.15, 0.85, 0.2);
      this.desiredRadius = Math.max(5.5, span * 0.68);
      this.desiredTheta = -Math.PI * 0.78;
      this.desiredPhi = 1.14;
    }

    if (snapImmediate || this.reducedMotion) {
      this.target.copy(this.desiredTarget);
      this.sphericalRadius = this.desiredRadius;
      this.sphericalTheta = this.desiredTheta;
      this.sphericalPhi = this.desiredPhi;
      this.syncCameraFromSpherical();
    }
  }

  /**
   * Advance damped orbit/walkthrough kinematics or lock smoothly onto a cook's
   * world-space head bone when in `chef_pov` mode.
   */
  update(dtSec: number, povPose?: { position: THREE.Vector3; target: THREE.Vector3 } | null): void {
    if (this.preset === "chef_pov" && povPose) {
      const blend = this.reducedMotion ? 1 : Math.min(1, dtSec * 10);
      this.camera.position.lerp(povPose.position, blend);
      this.target.lerp(povPose.target, blend);
      this.camera.lookAt(this.target);
      return;
    }

    // WASD / Arrow walkthrough translation parallel to floor plane with strict room bounds clamp
    const moveSpeed = 3.2 * Math.min(0.05, dtSec);
    if (this.pressedKeys.size > 0) {
      const forward = new THREE.Vector3();
      this.camera.getWorldDirection(forward);
      forward.y = 0;
      if (forward.lengthSq() > 1e-6) {
        forward.normalize();
      }
      const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

      if (this.pressedKeys.has("KeyW") || this.pressedKeys.has("ArrowUp")) {
        this.desiredTarget.addScaledVector(forward, moveSpeed);
      }
      if (this.pressedKeys.has("KeyS") || this.pressedKeys.has("ArrowDown")) {
        this.desiredTarget.addScaledVector(forward, -moveSpeed);
      }
      if (this.pressedKeys.has("KeyD") || this.pressedKeys.has("ArrowRight")) {
        this.desiredTarget.addScaledVector(right, moveSpeed);
      }
      if (this.pressedKeys.has("KeyA") || this.pressedKeys.has("ArrowLeft")) {
        this.desiredTarget.addScaledVector(right, -moveSpeed);
      }
      this.clampTarget();
    }

    const damp = this.reducedMotion ? 1 : 1 - Math.exp(-9.5 * Math.min(0.05, dtSec));
    this.target.lerp(this.desiredTarget, damp);
    this.sphericalRadius += (this.desiredRadius - this.sphericalRadius) * damp;
    this.sphericalTheta += (this.desiredTheta - this.sphericalTheta) * damp;
    this.sphericalPhi += (this.desiredPhi - this.sphericalPhi) * damp;

    this.syncCameraFromSpherical();
  }

  private syncCameraFromSpherical(): void {
    const sinPhi = Math.sin(this.sphericalPhi);
    const x = this.target.x + this.sphericalRadius * sinPhi * Math.sin(this.sphericalTheta);
    const y = Math.max(0.28, this.target.y + this.sphericalRadius * Math.cos(this.sphericalPhi));
    const z = this.target.z + this.sphericalRadius * sinPhi * Math.cos(this.sphericalTheta);
    this.camera.position.set(x, Math.min(this.bounds.maxY, y), z);
    this.camera.lookAt(this.target);
  }

  private clampTarget(): void {
    this.desiredTarget.x = Math.max(this.bounds.minX, Math.min(this.bounds.maxX, this.desiredTarget.x));
    this.desiredTarget.y = Math.max(0.2, Math.min(2.6, this.desiredTarget.y));
    this.desiredTarget.z = Math.max(this.bounds.minZ, Math.min(this.bounds.maxZ, this.desiredTarget.z));
  }

  private panScreenDelta(dxPx: number, dyPx: number): void {
    const scale = this.desiredRadius * 0.0014;
    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() > 1e-6) {
      forward.normalize();
    }
    const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
    this.desiredTarget.addScaledVector(right, -dxPx * scale);
    this.desiredTarget.addScaledVector(forward, dyPx * scale);
    this.clampTarget();
  }

  private exitChefPov(): void {
    if (this.preset !== "chef_pov") {
      return;
    }
    this.preset = "isometric";
    this.camera.fov = CAMERA_PRESETS[0]!.fovDeg;
    this.camera.updateProjectionMatrix();
    this.onPresetChanged?.("isometric");
  }

  private handleMouseDown(e: MouseEvent): void {
    this.exitChefPov();
    this.pointerDown = true;
    this.pointerButton = e.button;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.pointerDragDistancePx = 0;
  }

  private handleMouseMove(e: MouseEvent): void {
    if (!this.pointerDown) {
      return;
    }
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.pointerDragDistancePx += Math.hypot(dx, dy);

    if (this.pointerButton === 2 || e.shiftKey) {
      this.panScreenDelta(dx, dy);
    } else {
      this.desiredTheta -= dx * 0.0065;
      this.desiredPhi = Math.max(0.18, Math.min(1.48, this.desiredPhi - dy * 0.0055));
    }
  }

  private handleMouseUp(): void {
    this.pointerDown = false;
  }

  private handleWheel(e: WheelEvent): void {
    e.preventDefault();
    this.exitChefPov();
    const zoomFactor = 1 + Math.sign(e.deltaY) * Math.min(0.16, Math.abs(e.deltaY) * 0.0012);
    this.desiredRadius = Math.max(1.8, Math.min(26, this.desiredRadius * zoomFactor));
  }

  private handleTouchStart(e: TouchEvent): void {
    if (e.touches.length === 1) {
      const t0 = e.touches[0]!;
      // Double-tap reset using DOM event timeStamp (zero wall-clock global reads)
      if (e.timeStamp - this.lastTapTimestampMs < 320) {
        this.applyPreset(this.preset, false);
        this.lastTapTimestampMs = -1e9;
        this.touchGestureActive = false;
        return;
      }
      this.lastTapTimestampMs = e.timeStamp;
      this.touchGestureActive = true;
      this.lastPointerX = t0.clientX;
      this.lastPointerY = t0.clientY;
      this.pointerDragDistancePx = 0;
    } else if (e.touches.length === 2) {
      const a = e.touches[0]!;
      const b = e.touches[1]!;
      this.touchGestureActive = true;
      this.lastTouchDist = Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY);
      this.lastTouchMidX = (a.clientX + b.clientX) * 0.5;
      this.lastTouchMidY = (a.clientY + b.clientY) * 0.5;
    }
  }

  private handleTouchMove(e: TouchEvent): void {
    if (!this.touchGestureActive) {
      return;
    }
    if (e.touches.length === 1) {
      const t0 = e.touches[0]!;
      const dx = t0.clientX - this.lastPointerX;
      const dy = t0.clientY - this.lastPointerY;
      // Only claim touchmove when horizontal/orbit intent is clear
      if (Math.hypot(dx, dy) > 2) {
        e.preventDefault();
        this.exitChefPov();
        this.lastPointerX = t0.clientX;
        this.lastPointerY = t0.clientY;
        this.pointerDragDistancePx += Math.hypot(dx, dy);
        this.desiredTheta -= dx * 0.007;
        this.desiredPhi = Math.max(0.18, Math.min(1.48, this.desiredPhi - dy * 0.006));
      }
    } else if (e.touches.length === 2) {
      e.preventDefault();
      this.exitChefPov();
      const a = e.touches[0]!;
      const b = e.touches[1]!;
      const dist = Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY);
      const midX = (a.clientX + b.clientX) * 0.5;
      const midY = (a.clientY + b.clientY) * 0.5;
      if (this.lastTouchDist > 1) {
        const ratio = this.lastTouchDist / Math.max(1, dist);
        this.desiredRadius = Math.max(1.8, Math.min(26, this.desiredRadius * ratio));
      }
      this.panScreenDelta(midX - this.lastTouchMidX, midY - this.lastTouchMidY);
      this.lastTouchDist = dist;
      this.lastTouchMidX = midX;
      this.lastTouchMidY = midY;
    }
  }

  private handleTouchEnd(e: TouchEvent): void {
    if (e.touches.length === 0) {
      this.touchGestureActive = false;
    } else if (e.touches.length === 1) {
      this.lastPointerX = e.touches[0]!.clientX;
      this.lastPointerY = e.touches[0]!.clientY;
    }
  }

  private handleKeyDown(e: KeyboardEvent): void {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
      return;
    }
    if (["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.code)) {
      this.pressedKeys.add(e.code);
    }
  }

  private handleKeyUp(e: KeyboardEvent): void {
    this.pressedKeys.delete(e.code);
  }

  dispose(): void {
    this.domElement.removeEventListener("mousedown", this.onMouseDownBound);
    window.removeEventListener("mousemove", this.onMouseMoveBound);
    window.removeEventListener("mouseup", this.onMouseUpBound);
    this.domElement.removeEventListener("wheel", this.onWheelBound);
    this.domElement.removeEventListener("touchstart", this.onTouchStartBound);
    this.domElement.removeEventListener("touchmove", this.onTouchMoveBound);
    this.domElement.removeEventListener("touchend", this.onTouchEndBound);
    this.domElement.removeEventListener("contextmenu", this.onContextMenuBound);
    window.removeEventListener("keydown", this.onKeyDownBound);
    window.removeEventListener("keyup", this.onKeyUpBound);
  }
}
