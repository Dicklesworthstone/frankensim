// A view is an optical choice. It has no transport and cannot restart audio.
import * as T from "three";
import { instrument } from "./model.ts";
import { v, type V } from "./turning.ts";
import { lighting } from "./light.ts";
import { clamp, smooth } from "./positions.ts";
import { BODY, type Snapshot, type Metal } from "./take.ts";
import { surface } from "./fields.ts";
import { radiation } from "./radiation.ts";
import type { Program } from "./take.ts";

export type Focus = "whole" | "cup" | "grip" | "crook" | "flare" | "stamp" | "medal" | "return" | "long"
  | "lips" | "tongue" | "contact" | "player" | "portrait" | "slideHand" | "pads" | "support"
  | "tendons" | "bone" | "lungs" | "ribs" | "diaphragm" | "polar" | "axial" | "elevated";
type View = { at: V; radius: number; half?: number; yaw: number; pitch: number; roll?: number; extent?: number };
const { cos, sin, tan, PI } = Math;

export function stage(canvas: HTMLCanvasElement, still: HTMLCanvasElement, control: HTMLElement,
                      program: Program, notify: () => void) {
  const { horn, score, book } = program, layout = book.takes.brass.layout;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(26, 1, 1, 8000);
  const model = instrument(horn), { h } = model;
  scene.add(model.root);
  const field = layout ? surface(h, horn, layout) : undefined;
  if (field) { field.root.visible = false; scene.add(field.root); }
  const layers = { show: "outside" as "outside" | "bore" | "bell" | "mouth" | "person" | "breath" | "radiation" | "spectrum",
    rms: false, mode: -1, gain: 500, scale: 500 };
  let shell: ReturnType<typeof radiation> | undefined, frequency = -1;
  function pattern(hz: number) {
    if (!shell) {
      shell = radiation(h.axis, program.beam, program.book.room);
      scene.add(shell.root);
    }
    if (hz !== frequency) { shell.set(hz); frequency = hz; dirty = true; }
    return shell;
  }
  let time = -1, detailed = false, envelope = false;
  let dirty = true, moving = false, previous = 0, width = 0, height = 0, ratio = 0;
  let focus: Focus = "whole", metal: Metal = "brass";
  let yaw = 0, pitch = 0, zoom = 1, touched = false;
  const drift = v(), target = v();
  const wake = () => { dirty = true; notify(); };
  const light = lighting(scene, camera, canvas, still, control, wake);

  // Stage large studies one at a time on a quiet desktop. A request
  // can take over a background import without building the meshes twice.
  const waiting: (() => Promise<void>)[] = [];
  let quiet = () => false;
  function lazy<Item extends { root: T.Group }>(load: () => Promise<() => Item>) {
    let value: Item | undefined, wanted = false, failed = false;
    let work: Promise<void> | undefined;
    let ready: (() => Item) | undefined;
    function build() {
      return work ??= (ready ? Promise.resolve(ready) : load()).then(create => {
        // If playback starts or the lens changes during an import, save
        // the finished geometry for the next visit. The portrait worker
        // in particular should only have to run once.
        ready = create;
        if (!wanted && !quiet()) return;
        value = create();
        ready = undefined;
        value.root.visible = false;
        scene.add(value.root);
        if (wanted) wake();
      }).catch(error => {
        if (!wanted) return;
        failed = true;
        console.error(error);
        const report = document.getElementById("notice");
        if (report) { report.hidden = false; report.textContent = "Could not open this study. Please reload."; }
        wake();
      }).finally(() => { work = undefined; });
    }
    const anticipate = () => value || failed ? Promise.resolve() : build();
    waiting.push(anticipate);
    const show = (needed: boolean) => {
      wanted = needed;
      if (value) value.root.visible = needed;
      else if (needed && !failed) void build();
      return needed ? value : undefined;
    };
    return Object.assign(show, { anticipate, pending: () => !value && !failed });
  }
  // Allow room for the first four positions. For longer throws, pull
  // back in advance and hold the shot through a group of reaches.
  // A visitor can play any position at any time, so keep all seven
  // in frame in the live studio.
  const travel = horn.wrap.travel * 1000, close = Math.min(312, travel);
  const throws: { start: number; end: number; reach: number }[] = [];
  for (const n of score.notes) {
    if (n.metres * 1000 <= close) continue;
    const reach = Math.min(travel, n.metres * 1000 + 18);
    const prev = throws.at(-1);
    if (prev && n.start - prev.end < 8) {
      prev.reach = Math.max(prev.reach, reach);
      prev.end = n.end;
    } else throws.push({ start: n.start, end: n.end, reach });
  }
  const space = (t: number) => {
    for (const shot of throws) {
      const outside = Math.max(shot.start - t, t - shot.end);
      if (outside <= 4) return close + (shot.reach - close) * smooth((4 - outside) / 3);
    }
    return close;
  };
  let reserve = close;
  const top = v(0, cos(1.05), -sin(1.05));
  const person = lazy(() => import("./recitalist.ts").then(m => m.recitalist(h, horn, top)));
  const mouth = lazy(() => import("./mouth.ts").then(m => () => m.embouchure(h, horn)));
  const chest = lazy(() => import("./breathing.ts").then(m => () => m.thorax()));
  function prepare(paused: () => boolean) {
    if (matchMedia("(pointer:coarse), (max-width:760px)").matches) return;
    quiet = () => paused() && !document.hidden && !light.busy;
    const next = () => {
      if (!waiting.length) return;
      const step = () => {
        if (quiet()) void waiting.shift()!().then(next);
        else window.setTimeout(next, 1600);
      };
      if (window.requestIdleCallback) window.requestIdleCallback(step);
      else window.setTimeout(step, 450);
    };
    window.setTimeout(next, 1500);
  }

  function view(): View {
    const x = model.moving.position.x, d = h.bend, side = h.z;
    switch (focus) {
      case "whole": {
        const tilt = clamp(.87 / camera.aspect - .46, -.12, .78);
        return { at: v(327, -d, side / 2), yaw: 2.43, pitch: .53, roll: -.015 - tilt,
          radius: 641, extent: Math.max(reserve, x) };
      }
      case "long": return { at: v(611, -d, side / 2), radius: 180, half: 888, extent: Math.max(reserve, x), yaw: .08, pitch: .39 };
      case "polar": case "elevated": return { at: h.axis, radius: 630, extent: Math.max(reserve, x),
        yaw: focus === "polar" ? .24 : .01, pitch: focus === "polar" ? .37 : 1.52 };
      case "axial": return { at: h.axis, radius: 767, extent: Math.max(reserve, x), yaw: 1.41, pitch: .10 };
      case "grip": return { at: v(h.grip + x, -d, 0), radius: 93, half: 118, yaw: -.41, pitch: .23, roll: -.25 };
      case "cup": return { at: v(26), radius: 38, half: 45, yaw: -.91, pitch: .19, roll: .2 };
      case "crook": return { at: v(h.end + x + 8, -d - 8), radius: 78, half: 76, yaw: .45, pitch: -.28, roll: -.16 };
      case "flare": return { at: v(h.rim - 38, h.y, side), radius: 137, half: 154, yaw: 2.14, pitch: .33, roll: .16 };
      case "stamp": return layers.show === "bell"
        ? { at: v(h.rim - clamp((width - 418) / 5, -18, 38), h.y, side), radius: 137, half: 154, yaw: -.21, pitch: .045 }
        : { at: v(h.rim - 72, h.y, side), radius: 68, half: 93, yaw: PI + .29, pitch: .14, roll: -.18 };
      case "return": return layers.show === "bell"
        ? { at: v(h.rim - h.stem * .485, h.y - 19, side), radius: 192, half: h.stem * .58, yaw: .12, pitch: .025 }
        : { at: v(h.turn + 95, h.y, side / 2), radius: 152, half: 192, yaw: -.44, pitch: -1.05, roll: .38 };
      case "medal": return { at: h.badge, radius: 40, half: 49, yaw: 0, pitch: 1.4 };
      case "lips": return { at: v(-1), radius: 25, half: 24, yaw: -.045, pitch: .032 };
      case "contact": return { at: v(-.6), radius: 6.5, half: 6, yaw: .024, pitch: .018 };
      case "tongue": return { at: v(-28, -3), radius: 44, half: 54, yaw: .012, pitch: -.04 };
      case "player": return { at: v(390, -92, 97), radius: 424, half: 725, yaw: camera.aspect < 1.36 ? 1.11 : .97, pitch: .225,
        extent: travel };
      case "portrait": return { at: v(-12, -26, 19), radius: 240, half: 243, yaw: .76, pitch: .17 };
      case "slideHand": return { at: v(h.grip + x - 8, -43, 15), radius: 84, half: 104, yaw: 1.11, pitch: .26, roll: -.16 };
      case "pads": return { at: v(h.grip + x, -35), radius: 67, half: 91, yaw: 2.81, pitch: .67, roll: -.06 };
      case "support": return { at: v(h.fixed, -d, -26), radius: 121, half: 129, yaw: 2.54, pitch: .91, roll: -2.57 };
      case "tendons":
      case "bone": return { at: v(h.grip + x - 18, -d, 0), radius: 105, half: 113, yaw: .46, pitch: .26 };
      case "lungs": return { at: v(), radius: 223, half: 226, yaw: 1.83, pitch: .02 };
      case "ribs": return { at: v(), radius: 229, half: 219, yaw: 1.19, pitch: .19 };
      case "diaphragm": return { at: v(15, -74), radius: 175, half: 190, yaw: 1.61, pitch: -1.1 };
    }
  }
  // Exact perspective fit for a long, folded tube. Centre the projected
  // silhouette rather than its physical midpoint. Reserve the common
  // strokes so that the camera stands still through the quick turns.
  function fit(extension: number) {
    const aperture = tan(camera.fov * PI / 360);
    const vertical = aperture * clamp(1 - 97 / height, .66, .83), horizontal = aperture * camera.aspect * .91;
    // Keep the aim and the data clear of the angular response chart.
    const polar = layers.show === "radiation";
    const lower = polar && width >= 555 && height >= 343 ? aperture * (1 - 205 / height) : vertical;
    const hx = Math.hypot(horizontal, 1), hy = Math.hypot(vertical, 1), hb = Math.hypot(lower, 1);
    const inverse = camera.quaternion.clone().invert(), q = v();
    let left = -Infinity, right = -Infinity, up = -Infinity, down = -Infinity;
    function include(x: number, y: number, z: number, r: number) {
      q.set(x, y, z).sub(target).applyQuaternion(inverse);
      left = Math.max(left, q.z + (hx * r - q.x) / horizontal);
      right = Math.max(right, q.z + (hx * r + q.x) / horizontal);
      up = Math.max(up, q.z + (hy * r + q.y) / vertical);
      down = Math.max(down, q.z + (hb * r - q.y) / lower);
    }
    include(0, 0, 0, 19);
    if (polar) shell?.bounds(include);
    if (focus === "player") {
      include(-98, 34, -57, 109);
      for (const side of [-1, 1]) include(-34, -220 + side * 172, 371 + side * 99, 105);
    }
    for (let i = 0; i <= 24; i++) {
      const a = PI * i / 24;
      include(h.end + extension + h.bend * sin(a), h.bend * (cos(a) - 1), 0, 15);
      include(h.turn - h.back * sin(a), h.y, h.back * (cos(a) - 1), 12);
      include(h.rim, h.y + 110 * sin(2 * a), h.z + 110 * cos(2 * a), 4);
    }
    const distance = Math.max((left + right) / 2, (up * vertical + down * lower) / (vertical + lower));
    // A side microphone is far off axis. Where there's room, still
    // centre the sound on the bell in a head-on or overhead view.
    const x = focus === "axial" ? clamp(0, right - distance, distance - left) * horizontal
      : (right - left) * horizontal / 2;
    const y = focus === "elevated" ? clamp(0, (up - distance) * vertical, (distance - down) * lower)
      : (up - down) * vertical * lower / (vertical + lower);
    target.add(v(x, y).applyQuaternion(camera.quaternion));
    return distance;
  }
  function aim() {
    const f = view();
    const a = f.yaw + yaw, b = clamp(f.pitch + pitch, -1.555, 1.555);
    const dir = v(sin(a) * cos(b), sin(b), cos(a) * cos(b));
    const standing = focus === "player" || focus === "portrait";
    camera.fov = f.extent != null ? 14 : 26;
    if (standing) dir.applyAxisAngle(v(1), -1.05);
    const radius = Math.max(f.radius, (f.half ?? f.radius) / camera.aspect);
    let distance = radius / (zoom * tan(camera.fov * PI / 360));
    target.copy(f.at).add(drift);
    camera.position.copy(target).addScaledVector(dir, distance);
    if (standing) camera.up.copy(top);
    else camera.up.set(0, 1, 0);
    camera.lookAt(target); camera.rotateZ(f.roll ?? 0);
    if (f.extent != null) {
      target.copy(f.at);
      distance = fit(f.extent) / zoom;
      target.add(drift);
      camera.position.copy(target).addScaledVector(dir, distance);
    }
    camera.near = Math.max(1, distance - 1750); camera.far = distance + 2400;
    camera.updateProjectionMatrix(); camera.updateMatrixWorld();
    light.aim(f.at, radius, dir.clone().add(v(.34, .85, -.42)));
  }
  const project = (p: V) => {
    const q = p.clone().project(camera);
    return { x: width * (1 + q.x) / 2, y: height * (1 - q.y) / 2,
      front: q.z >= -1 && q.z <= 1 && Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1 };
  };
  function reset(place = focus) {
    focus = place;
    yaw = pitch = 0; zoom = 1;
    touched = false; drift.set(0, 0, 0); wake();
  }
  function magnify(factor: number) {
    zoom = clamp(zoom * factor, .45, 10); touched = true; wake();
  }
  function drag(dx: number, dy: number, pan: boolean) {
    if (pan) {
      const scale = 2 * camera.position.distanceTo(target) * tan(camera.fov * PI / 360) / Math.max(1, height);
      drift.add(v(-dx * scale, dy * scale).applyQuaternion(camera.quaternion));
    } else {
      const f = view();
      const roll = f.roll ?? 0;
      yaw -= .007 * (dx * cos(roll) + dy * sin(roll));
      pitch = clamp(pitch + .007 * (dy * cos(roll) - dx * sin(roll)), -1.555 - f.pitch, 1.555 - f.pitch);
    }
    touched = true; wake();
  }
  const fingers = new Map<number, T.Vector2>();
  let entered = -1e5;
  canvas.addEventListener("pointerdown", e => {
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, new T.Vector2(e.clientX, e.clientY));
  });
  canvas.addEventListener("pointermove", e => {
    const finger = fingers.get(e.pointerId);
    if (!finger) return;
    const dx = e.clientX - finger.x, dy = e.clientY - finger.y;
    if (fingers.size === 2) {
      const other = [...fingers.values()].find(p => p !== finger)!;
      const d = finger.distanceTo(other);
      finger.set(e.clientX, e.clientY);
      if (d > 3) magnify(finger.distanceTo(other) / d);
      drag(dx / 2, dy / 2, true);
    } else {
      finger.set(e.clientX, e.clientY);
      drag(dx, dy, e.shiftKey || e.buttons === 2);
    }
  });
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"] as const) {
    canvas.addEventListener(event, e => fingers.delete(e.pointerId));
  }
  canvas.addEventListener("pointerenter", e => { entered = e.timeStamp; });
  canvas.addEventListener("wheel", e => {
    if (!e.ctrlKey && e.timeStamp - entered < 340) { entered = e.timeStamp; return; }
    e.preventDefault(); magnify(Math.exp(-e.deltaY * (e.ctrlKey ? .009 : .0013)));
  }, { passive: false });
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("dblclick", () => reset());
  canvas.addEventListener("keydown", e => {
    const dx = Number(e.key === "ArrowRight") - Number(e.key === "ArrowLeft");
    const dy = Number(e.key === "ArrowDown") - Number(e.key === "ArrowUp");
    if (dx || dy) drag(dx * 15, dy * 15, e.shiftKey);
    else if (e.key === "+" || e.key === "=") magnify(1.18);
    else if (e.key === "-") magnify(1 / 1.18);
    else if (e.key === "Home") reset();
    else return;
    e.preventDefault(); e.stopPropagation();
  });
  new ResizeObserver(wake).observe(canvas);

  function draw(snapshot: Snapshot | undefined, next: Metal, active: boolean, live = false) {
    if (layers.show === "spectrum") return;
    const x = snapshot?.body[BODY.actual] ?? previous;
    if (light.busy) { dirty = true; light.defer(); return; }
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const show = layers.show;
    const room = live ? travel : snapshot ? space(snapshot.time) : reserve;
    // A detail page can replace the preview at exactly the same clock
    // time and slide position, particularly when pausing on a long note.
    if (!(dirty || moving !== active || metal !== next || previous !== x || room !== reserve || width !== w || height !== h ||
      detailed !== !!snapshot?.detail || envelope !== layers.rms ||
      ratio !== devicePixelRatio || (show !== "outside" && time !== snapshot?.time))) return;
    const lips = mouth(show === "mouth"), lungs = chest(show === "breath"), player = person(show === "person");
    // Do not flash a view of the empty instrument through the new
    // camera while its subject or its first physical frame is in flight.
    if (show === "mouth" && !lips || show === "breath" && !lungs || show === "person" && !player ||
      !snapshot && (lips || lungs || player || show === "bore" || show === "bell")) return;
    width = w; height = h; ratio = devicePixelRatio; moving = active; previous = x; metal = next;
    reserve = room;
    camera.aspect = width / height;
    model.pose(x, next);
    time = snapshot?.time ?? -1;
    detailed = !!snapshot?.detail; envelope = layers.rms;
    if (lips && snapshot) lips.pose(snapshot);
    if (lungs && snapshot) lungs.pose(snapshot.body, focus === "ribs");
    if (player && snapshot) player.pose(snapshot.body, focus === "tendons" || focus === "bone" ? focus : "suit");
    const interior = show === "bore" || show === "bell";
    if (shell) shell.root.visible = show === "radiation";
    model.root.visible = !lips && !lungs && (!interior || !field || !snapshot);
    if (field) {
      field.root.visible = !!snapshot && interior;
      if (snapshot && interior) {
        layers.scale = field.display(show, snapshot, layers.rms, layers.mode, layers.gain) ?? layers.gain;
      }
    }
    aim();
    dirty = false;
    light.render(width, height, !active);
  }
  return {
    model, draw, project, magnify, reset, field, layers, wake, pattern, prepare,
    anticipatePlayer: person.anticipate,
    get loading() {
      if (layers.show === "person" && person.pending()) return "Preparing the player…";
      if (layers.show === "mouth" && mouth.pending()) return "Preparing the embouchure…";
      if (layers.show === "breath" && chest.pending()) return "Preparing the chest…";
      return "";
    },
    get focus() { return focus; },
    get moved() { return touched; },
    turn() { yaw += PI; touched = true; wake(); },
  };
}
export type Stage = ReturnType<typeof stage>;
