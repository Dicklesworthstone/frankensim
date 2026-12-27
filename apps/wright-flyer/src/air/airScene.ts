// Draws what the air worker answers into the diorama: arrows, lines, smoke and the probe. It
// changes frames (north, east, down to the scene's axes) and picks colours; it computes no air.

import * as THREE from "three";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { Design } from "../design.ts";
import { type FlightView, modelOrigin } from "../flightView.ts";
import { ARROW, type AirAnswer, type Seen, type Vec3 } from "./airProtocol.ts";
import { forceColor, momentArc, newtonsPerMetre, share, SPEED_RAMP, speedRange, SPIN_RAMP, spinRange, windPerMetre } from "./airLook.ts";

/** What the drawings need of the diorama. */
export interface Stage {
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly canvas: HTMLCanvasElement;
  /** The rail head in scene axes [m]. */
  readonly launch: readonly [number, number, number];
}

const UP = new THREE.Vector3(0, 1, 0);

/** Arrows as one draw of shafts and one of heads. */
class Arrows {
  readonly object = new THREE.Group();
  private readonly material = new THREE.MeshBasicMaterial();
  private shafts!: THREE.InstancedMesh;
  private heads!: THREE.InstancedMesh;
  private capacity = 0;
  private count = 0;
  private readonly m = new THREE.Matrix4();
  private readonly q = new THREE.Quaternion();
  private readonly dir = new THREE.Vector3();
  private readonly at = new THREE.Vector3();
  private readonly size = new THREE.Vector3();

  begin(most: number): void {
    this.count = 0;
    if (most <= this.capacity) return;
    if (this.capacity > 0) this.dispose();
    this.capacity = Math.max(64, most);
    this.shafts = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 7).translate(0, 0.5, 0), this.material, this.capacity);
    this.heads = new THREE.InstancedMesh(new THREE.ConeGeometry(1, 1, 9).translate(0, 0.5, 0), this.material, this.capacity);
    for (const mesh of [this.shafts, this.heads]) {
      mesh.frustumCulled = false;
      this.object.add(mesh);
    }
  }

  /** An arrow from `from` along `vector`, both in scene metres. */
  add(from: THREE.Vector3, vector: THREE.Vector3, color: THREE.Color, radius: number): void {
    const length = vector.length();
    if (!(length > 0.02)) return;
    const head = Math.min(5.5 * radius, 0.45 * length);
    this.dir.copy(vector).divideScalar(length);
    this.q.setFromUnitVectors(UP, this.dir);
    this.shafts.setMatrixAt(this.count, this.m.compose(from, this.q, this.size.set(radius, length - head, radius)));
    this.at.copy(from).addScaledVector(this.dir, length - head);
    const wide = Math.min(2.4 * radius, 0.6 * head);
    this.heads.setMatrixAt(this.count, this.m.compose(this.at, this.q, this.size.set(wide, head, wide)));
    this.shafts.setColorAt(this.count, color);
    this.heads.setColorAt(this.count, color);
    this.count += 1;
  }

  end(): void {
    if (this.capacity === 0) return;
    for (const mesh of [this.shafts, this.heads]) {
      mesh.count = this.count;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor !== null) mesh.instanceColor.needsUpdate = true;
    }
  }

  dispose(): void {
    if (this.capacity === 0) return;
    for (const mesh of [this.shafts, this.heads]) {
      this.object.remove(mesh);
      mesh.geometry.dispose();
      mesh.dispose();
    }
    this.capacity = 0;
  }
}

/** Straight pieces of line of one width in pixels, each end with its colour. */
class Lines {
  readonly object: LineSegments2;
  private capacity = 0;
  private count = 0;
  private ends = new Float32Array(0);
  private colors = new Float32Array(0);

  constructor(widthPx: number, over = false) {
    const material = new LineMaterial({ linewidth: widthPx, vertexColors: true, depthTest: !over });
    this.object = new LineSegments2(new LineSegmentsGeometry(), material);
    this.object.frustumCulled = false;
    this.object.visible = false;
    if (over) this.object.renderOrder = 1;
  }

  begin(most: number): void {
    this.count = 0;
    if (most <= this.capacity) return;
    this.capacity = Math.max(64, most);
    this.ends = new Float32Array(6 * this.capacity);
    this.colors = new Float32Array(6 * this.capacity);
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(this.ends);
    geometry.setColors(this.colors);
    this.object.geometry.dispose();
    this.object.geometry = geometry;
  }

  add(from: THREE.Vector3, to: THREE.Vector3, colorFrom: THREE.Color, colorTo: THREE.Color): void {
    const at = 6 * this.count;
    from.toArray(this.ends, at);
    to.toArray(this.ends, at + 3);
    colorFrom.toArray(this.colors, at);
    colorTo.toArray(this.colors, at + 3);
    this.count += 1;
  }

  end(): void {
    this.object.visible = this.count > 0;
    if (this.count === 0) return;
    const geometry = this.object.geometry;
    geometry.instanceCount = this.count;
    for (const name of ["instanceStart", "instanceColorStart"]) {
      (geometry.getAttribute(name) as THREE.InterleavedBufferAttribute).data.needsUpdate = true;
    }
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.object.material.dispose();
  }
}

/** A soft round puff. */
function puffTexture(): THREE.DataTexture {
  const n = 32;
  const data = new Uint8Array(4 * n * n);
  for (let y = 0; y < n; y += 1) {
    for (let x = 0; x < n; x += 1) {
      const r = Math.hypot(x - (n - 1) / 2, y - (n - 1) / 2) / (n / 2);
      const a = Math.max(0, 1 - r * r);
      data.set([255, 255, 255, Math.round(255 * a * a)], 4 * (y * n + x));
    }
  }
  const texture = new THREE.DataTexture(data, n, n);
  texture.needsUpdate = true;
  return texture;
}

const SMOKE_COLOR = new THREE.Color("#39424f");
const PROBE_COLOR = new THREE.Color("#ffd75e");
const PROBE_LINE = new THREE.Color("#2b2620");

export class AirScene {
  /** What rides with the drawn aircraft, and what stays in the world. */
  private readonly riding = new THREE.Group();
  private readonly fixed = new THREE.Group();
  private readonly forces = new Arrows();
  private readonly wind = new Arrows();
  private readonly pointer = new Arrows();
  private readonly arc = new Lines(5);
  private readonly streams = new Lines(2.5);
  private readonly wake = new Lines(2.5);
  private readonly bound = new Lines(5, true);
  private readonly drop = new Lines(2);
  private readonly path = new Lines(3);
  private readonly smoke: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private readonly marker: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  private readonly probe = new THREE.Group();
  private stage: Stage | null = null;
  /** The pose the drawings were made at, and the one the aircraft is drawn at now. */
  private readonly made = new THREE.Matrix4();
  private readonly drawn = new THREE.Matrix4();
  /** The drawn model's origin from the centre of gravity, forward, right, down [m]. */
  private origin: Readonly<Vec3> = [0, 0, 0];
  private readonly speedRamp = SPEED_RAMP.map((hex) => new THREE.Color(hex));
  private readonly spinRamp = SPIN_RAMP.map((hex) => new THREE.Color(hex));
  private readonly forceColors = new Map<number, THREE.Color>();

  constructor() {
    const material = new THREE.PointsMaterial({ size: 0.55, map: puffTexture(), transparent: true, depthWrite: false, vertexColors: true });
    this.smoke = new THREE.Points(new THREE.BufferGeometry(), material);
    this.smoke.frustumCulled = false;
    this.smoke.visible = false;
    this.marker = new THREE.Mesh(new THREE.SphereGeometry(0.16, 20, 14), new THREE.MeshBasicMaterial({ color: PROBE_COLOR }));
    this.probe.add(this.marker, this.pointer.object, this.drop.object);
    this.probe.visible = false;
    this.riding.add(this.forces.object, this.arc.object, this.wind.object, this.streams.object, this.wake.object, this.bound.object, this.smoke);
    this.fixed.add(this.path.object);
    for (const group of [this.riding, this.probe]) group.matrixAutoUpdate = false;
  }

  /** Stand in this diorama, and leave the one before. */
  attach(stage: Stage): void {
    this.detach();
    this.stage = stage;
    stage.scene.add(this.riding, this.fixed, this.probe);
  }

  /** Leave the diorama before it is let go of: it disposes of everything it holds. */
  detach(): void {
    this.riding.removeFromParent();
    this.fixed.removeFromParent();
    this.probe.removeFromParent();
    this.stage = null;
  }

  /** Draw an answer. `pose` is the aircraft at the step it answers for; `seen` and `rides` are as asked. */
  draw(answer: AirAnswer, pose: FlightView, seen: Seen | null, rides: boolean): void {
    if (this.stage === null) return;
    poseMatrix(pose, this.made);
    this.riding.visible = true;
    this.fixed.visible = true;
    this.drawForces(answer.forces);
    this.drawWind(answer, seen);
    this.drawStreams(answer);
    this.drawVortices(answer.vortices);
    this.drawSmoke(answer.smoke);
    this.drawTrack(answer.track);
    this.drawProbe(answer, rides);
  }

  /** Clear everything: there is no moment to show. */
  clear(): void {
    this.riding.visible = false;
    this.fixed.visible = false;
    this.probe.visible = false;
  }

  /** Each frame: what was drawn for a step of the engine rides with the aircraft where it is drawn now. */
  follow(view: FlightView, design: Design, rides: boolean): void {
    poseMatrix(view, this.drawn);
    this.origin = modelOrigin(design);
    this.riding.matrix.copy(this.made).invert().premultiply(this.drawn);
    if (rides) this.probe.matrix.copy(this.riding.matrix);
    else this.probe.matrix.identity();
    this.riding.matrixWorldNeedsUpdate = true;
    this.probe.matrixWorldNeedsUpdate = true;
  }

  /** The probe's place on the canvas in CSS pixels, or null when it is not in view. */
  probeOnScreen(): { x: number; y: number } | null {
    if (this.stage === null || !this.probe.visible) return null;
    const { camera, canvas } = this.stage;
    const at = this.marker.position.clone().applyMatrix4(this.probe.matrix).project(camera);
    if (Math.abs(at.z) > 1) return null;
    const box = canvas.getBoundingClientRect();
    return { x: box.left + ((at.x + 1) / 2) * box.width, y: box.top + ((1 - at.y) / 2) * box.height };
  }

  /**
   * Where the probe goes when the pointer is at `x`, `y`: in the plane through it that faces the camera, not under
   * the sand. From the centre of gravity in body axes when it rides along, else in the world.
   */
  probeUnder(x: number, y: number, rides: boolean): Vec3 | null {
    if (this.stage === null) return null;
    const { camera, canvas, launch } = this.stage;
    const box = canvas.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((2 * (x - box.left)) / box.width - 1, 1 - (2 * (y - box.top)) / box.height), camera);
    const now = this.marker.position.clone().applyMatrix4(this.probe.matrix);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), now);
    const to = ray.ray.intersectPlane(plane, new THREE.Vector3());
    if (to === null) return null;
    to.y = Math.max(to.y, launch[1]);
    const world: Vec3 = [to.x - launch[0], to.z - launch[2], launch[1] - to.y];
    return rides ? this.aboard(world) : world;
  }

  /** A place in the world from the centre of gravity of the drawn aircraft: forward, right, down [m]. */
  aboard(world: Vec3): Vec3 {
    const at = this.toScene(world, 0).applyMatrix4(this.drawn.clone().invert());
    // The model's axes: nose +z, up +y, left +x.
    return [this.origin[0] + at.z, -at.x, this.origin[2] - at.y];
  }

  dispose(): void {
    this.detach();
    for (const part of [this.forces, this.wind, this.pointer, this.arc, this.streams, this.wake, this.bound, this.drop, this.path]) part.dispose();
    this.smoke.geometry.dispose();
    this.smoke.material.map?.dispose();
    this.smoke.material.dispose();
    this.marker.geometry.dispose();
    this.marker.material.dispose();
  }

  /** North, east, down in the scene: a place, or with `free` a vector. */
  private toScene(words: ArrayLike<number>, at: number, free = false): THREE.Vector3 {
    const [x, y, z] = free ? [0, 0, 0] : this.stage!.launch;
    return new THREE.Vector3(x + words[at]!, y - words[at + 2]!, z + words[at + 1]!);
  }

  private drawForces(forces: Float64Array | null): void {
    this.forces.begin(forces === null ? 0 : forces.length / 7 + 1);
    this.arc.begin(forces === null ? 0 : 48);
    for (let i = 0; forces !== null && i < forces.length; i += 7) {
      const arrow = forces[i]!;
      let color = this.forceColors.get(arrow);
      if (color === undefined) {
        color = new THREE.Color(forceColor(arrow));
        this.forceColors.set(arrow, color);
      }
      const at = this.toScene(forces, i + 1);
      const force = this.toScene(forces, i + 4, true);
      if (arrow === ARROW.moment) {
        this.drawMoment(at, force, color);
      } else {
        const perMetre = newtonsPerMetre(arrow);
        this.forces.add(at, force.divideScalar(perMetre), color, perMetre === newtonsPerMetre(ARROW.lift) ? 0.035 : 0.075);
      }
    }
    this.forces.end();
    this.arc.end();
  }

  /** A moment as an arc about its axis, the way it turns the aircraft. */
  private drawMoment(at: THREE.Vector3, moment: THREE.Vector3, color: THREE.Color): void {
    const size = moment.length();
    const arc = momentArc(size);
    if (!(arc > 0.05)) return;
    const radius = 1.3;
    const axis = moment.divideScalar(size);
    // Any two directions across the axis; the arc is centred on the one nearest to up, so that it stands in view.
    const across = UP.clone().addScaledVector(axis, -UP.dot(axis));
    if (across.length() < 0.1) across.set(1, 0, 0).addScaledVector(axis, -axis.x);
    across.normalize();
    const along = new THREE.Vector3().crossVectors(axis, across);
    const on = (angle: number): THREE.Vector3 =>
      at.clone().addScaledVector(across, radius * Math.cos(angle)).addScaledVector(along, radius * Math.sin(angle));
    const pieces = 40;
    for (let k = 0; k < pieces; k += 1) this.arc.add(on(-arc / 2 + (arc * k) / pieces), on(-arc / 2 + (arc * (k + 1)) / pieces), color, color);
    const end = on(arc / 2);
    const way = across.clone().multiplyScalar(-Math.sin(arc / 2)).addScaledVector(along, Math.cos(arc / 2));
    this.forces.add(end, way.multiplyScalar(0.45), color, 0.075);
  }

  private drawWind(answer: AirAnswer, seen: Seen | null): void {
    const wind = seen === null ? null : answer.wind;
    this.wind.begin(wind === null ? 0 : wind.at.length / 3);
    if (wind !== null && seen !== null) {
      const range = speedRange(seen, answer.airspeedMps, answer.windMps);
      const color = new THREE.Color();
      for (let i = 0; i < wind.at.length; i += 3) {
        const velocity = this.toScene(wind.velocity, i, true);
        this.ramp(this.speedRamp, share(velocity.length(), range), color);
        this.wind.add(this.toScene(wind.at, i), velocity.divideScalar(windPerMetre(seen)), color, 0.028);
      }
    }
    this.wind.end();
  }

  private drawStreams(answer: AirAnswer): void {
    const lines = answer.streamlines;
    this.streams.begin(lines === null ? 0 : lines.speed.length);
    if (lines !== null) {
      const range = speedRange("aboard", answer.airspeedMps, 0);
      const [a, b] = [new THREE.Color(), new THREE.Color()];
      for (let i = 0; i + 1 < lines.speed.length; i += 1) {
        if ((i + 1) % lines.each === 0) continue;
        this.ramp(this.speedRamp, share(lines.speed[i]!, range), a);
        this.ramp(this.speedRamp, share(lines.speed[i + 1]!, range), b);
        this.streams.add(this.toScene(lines.at, 3 * i), this.toScene(lines.at, 3 * i + 3), a, b);
      }
    }
    this.streams.end();
  }

  private drawVortices(vortices: Float64Array | null): void {
    const count = vortices === null ? 0 : vortices.length / 8;
    this.wake.begin(count);
    this.bound.begin(count);
    if (vortices !== null) {
      const most = spinRange(vortices);
      const color = new THREE.Color();
      for (let i = 0; i < vortices.length; i += 8) {
        this.ramp(this.spinRamp, share(vortices[i + 7]!, [-most, most]), color);
        (vortices[i] === 1 ? this.wake : this.bound).add(this.toScene(vortices, i + 1), this.toScene(vortices, i + 4), color, color);
      }
    }
    this.wake.end();
    this.bound.end();
  }

  private drawSmoke(smoke: AirAnswer["smoke"]): void {
    const count = smoke === null ? 0 : smoke.at.length / 3;
    this.smoke.visible = count > 0;
    if (smoke === null || count === 0) return;
    const { geometry } = this.smoke;
    let position = geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
    if (position === undefined || position.count < count) {
      geometry.dispose();
      const room = Math.max(count, 1024);
      position = new THREE.BufferAttribute(new Float32Array(3 * room), 3);
      geometry.setAttribute("position", position);
      geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(4 * room), 4));
    }
    const color = geometry.getAttribute("color") as THREE.BufferAttribute;
    const rows = count / smoke.seeds;
    for (let i = 0; i < count; i += 1) {
      const at = this.toScene(smoke.at, 3 * i);
      position.setXYZ(i, at.x, at.y, at.z);
      // Older puffs are fainter.
      const age = Math.floor(i / smoke.seeds) / rows;
      color.setXYZW(i, SMOKE_COLOR.r, SMOKE_COLOR.g, SMOKE_COLOR.b, 0.75 * (1 - age) + 0.08);
    }
    position.needsUpdate = true;
    color.needsUpdate = true;
    geometry.setDrawRange(0, count);
  }

  private drawTrack(track: Float64Array | null): void {
    this.path.begin(track === null ? 0 : track.length / 3);
    for (let i = 0; track !== null && i + 3 < track.length; i += 3) {
      this.path.add(this.toScene(track, i), this.toScene(track, i + 3), PROBE_COLOR, PROBE_COLOR);
    }
    this.path.end();
  }

  private drawProbe(answer: AirAnswer, rides: boolean): void {
    const { probe } = answer;
    this.probe.visible = probe !== null;
    this.pointer.begin(1);
    this.drop.begin(1);
    if (probe !== null) {
      const at = this.toScene(probe.at, 0);
      this.marker.position.copy(at);
      const velocity = this.toScene(probe.wind, 0, true).add(this.toScene(probe.wings, 0, true)).add(this.toScene(probe.propellers, 0, true));
      this.pointer.add(at, velocity.divideScalar(windPerMetre("ground")), PROBE_COLOR, 0.05);
      // A plumb line to the sand shows the height.
      this.drop.add(at, new THREE.Vector3(at.x, this.stage!.launch[1], at.z), PROBE_LINE, PROBE_LINE);
      if (!rides) this.probe.matrix.identity();
    }
    this.pointer.end();
    this.drop.end();
  }

  private ramp(colors: readonly THREE.Color[], t: number, out: THREE.Color): THREE.Color {
    const x = t * (colors.length - 1);
    const k = Math.min(colors.length - 2, Math.floor(x));
    return out.copy(colors[k]!).lerp(colors[k + 1]!, x - k);
  }
}

const ONE = new THREE.Vector3(1, 1, 1);

/** The airframe model's pose in the scene. */
function poseMatrix(view: FlightView, out: THREE.Matrix4): THREE.Matrix4 {
  return out.compose(new THREE.Vector3(...view.position), new THREE.Quaternion(...view.orientation), ONE);
}
