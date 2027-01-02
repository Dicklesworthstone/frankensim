import * as T from "three";
import { theatre, type Shot } from "./theatre";
import { V, PI, Finishes, axis, mouth, station, sin, cos } from "./craft";
import { Bassoon } from "./bassoon";
import { across, normal, Reed } from "./reed";
import { Air, Hall } from "./air";
import { platform } from "./salon";
import { geometry, type Frame } from "./data";
import type { actor } from "./performer";

export const views = ["Instrument", "Player", "Reed", "Bore", "Flow", "Power", "Spectrum", "Hall"] as const;
export type View = typeof views[number];
export const shots = {
  Instrument: ["Whole", "Tenor", "Boot", "Bell", "Bocal", "Holes"],
  Player: ["Posture", "Left hand", "Right hand", "Lungs", "Mouth"],
  Reed: ["Tip", "Profile", "Binding", "Cycle"],
  Bore: ["Whole", "Turn", "Vents", "Bell", "Holes"],
  Flow: ["Whole", "Turn", "Vents", "Bell", "Holes"],
  Power: [], Spectrum: [], Hall: ["Room", "Stage", "Paths"],
} as const;
export const cycle = (v: View, shot: number) => v === "Reed" && shots.Reed[shot] === "Cycle";
export const diagram = (v: View, shot = 0) => v === "Power" || v === "Spectrum" || cycle(v, shot);

function shot(view: View, preset: number, ratio: number, hole: number): Shot {
  const size = (height: number, width: number) => Math.max(height, width / ratio);
  const name = shots[view][preset];
  const diagonal = (length: number, width: number, tilt = 1.06) => {
    const roll = ratio < 0.88 || (ratio < 1.22 && length > 1000) ? 0.13 : Math.atan(ratio * tilt);
    const h = length * cos(roll) + width * sin(roll);
    const w = length * sin(roll) + width * cos(roll);
    return { height: size(h, w), roll };
  };
  switch (name) {
    case "Holes": {
      // Sight along the rim, so the gap is visible as the pad rises.
      // Bare holes need a steeper angle to see the oblique drilling.
      const h = geometry.holes[hole]!, wood = view === "Instrument", pad = h[6] * 1000;
      const n = axis(h[4]), target = mouth(hole).addScaledVector(n, wood ? (pad ? 2.7 : 0.6) : 8);
      const from = axis(h[4] + (wood ? (hole === 20 ? -0.73 : 0.42) : 1.16));
      // Approach from below on the cups with a roller or touchpiece
      // immediately above. Leave a clear sight line past the bass rods.
      const pitch = [9, 11, 14, 18].includes(hole) ? -5.6 : 5.6;
      from.y = wood ? (pad ? pitch : 0.24) : 0.38;
      const span = wood ? Math.max(23, (pad || h[5] * 1000) * 5.1) : 76;
      return { target, from, height: size(span, span * 1.04) };
    }
    case "Bell": return { target: V(-23, 1158, 0), from: V(0.09, 0.39, 1), ...diagonal(335, 94, 0.68) };
    case "Bocal": return { target: V(124, 869, -40), from: V(0.45, 0.34, 1), height: size(331, 416) };
    case "Boot": return { target: V(4, 145, 1), from: V(0.26, 0.11, 1), ...diagonal(481, 148) };
    case "Tenor": return { target: V(1, 590, 0), from: V(0.56, 0.17, 1), ...diagonal(460, 130) };
    case "Left hand": return { target: V(51, 548, 10), from: V(-0.18, 0.23, 1), height: size(260, 273), roll: 0.34 };
    case "Right hand": return { target: V(-3, 222, 5), from: V(0.17, 0.28, 1), height: size(262, 289), roll: 0.24 };
    case "Lungs": return { target: V(266, 543, -101), from: V(-0.78, 0.22, 0.8), height: size(670, 810) };
    case "Mouth": return { target: station(0).center.addScaledVector(station(0).center.sub(station(5).center).normalize(), 25), from: across.clone().negate(), height: size(126, 183) };
    case "Posture": return { target: V(ratio < 1.2 ? 35 : 97, ratio < 1.2 ? 262 : 299, -54),
      from: V(-0.31, 0.11, 1), height: size(ratio < 1.2 ? 2350 : 2230, 1260) };
    case "Tip":
    case "Profile":
    case "Binding": {
      const back = station(0).center.sub(station(5).center).normalize();
      if (name === "Tip") return {
        target: station(0.1).center, height: size(9.85, 18.75),
        from: back.addScaledVector(across, 0.075).addScaledVector(normal, 0.04),
      };
      return { target: station(name === "Binding" ? 27 : 8).center,
        from: across.clone().addScaledVector(back, 0.29).addScaledVector(normal, 0.15),
        height: name === "Profile" ? size(13, 27) : size(32, 78) };
    }
    case "Turn": return { target: V(0, 56, 0), from: V(-0.18, 0.19, 1), height: size(200, 186) };
    case "Vents": return { target: V(21, 776, -30), from: V(0.13, 0.2, -1), ...diagonal(389, 170) };
    case "Room": return { target: V(450, 1250, 4030), from: V(-1, 0.47, 0.4), height: size(6690, 12400), far: 120 };
    case "Stage": return { target: V(90, 428, 701), from: V(-1, 0.23, -0.46), height: size(2670, 3550), far: 74 };
    case "Paths": return { target: V(470, 1550, 2190), from: V(-1, 0.94, 0.08), height: size(8940, 15100), far: 120 };
    default: return ratio < 1.22
      ? { target: V(24, 530, 0), from: V(0.085, 0.16, 1), ...diagonal(1650, 129) }
      : { target: V(24, 625, 0), from: V(0.28, 0.16, 1), ...diagonal(1445, 129, 1.07) };
  }
}
export function stage(canvas: HTMLCanvasElement, label: HTMLElement, warn: (s: string) => void) {
  let selected: View = "Instrument", preset = 0, inside = false, metal = false;
  let hole = 2;
  const studio = theatre(canvas, label, ratio => shot(selected, preset, ratio, hole));
  const m = new Finishes(), instrument = new Bassoon(m), reed = new Reed(m);
  const air = new Air(), hall = new Hall(), human = new T.Group();
  const recital = new T.Group(), deck = new T.Group();
  recital.add(instrument.group, reed.group, human);
  studio.model.add(recital, air.group, hall.group, deck);
  let dress: ReturnType<typeof actor> | undefined, building = false, posed = false;
  human.visible = false;
  let last: Frame | undefined, dirty = true;
  function preparePlayer() {
    if (building || dress) return;
    building = true;
    import("./performer").then(mod => {
      dress = mod.actor(human);
      dirty = true;
      if (last && (selected === "Player" || selected === "Hall")) update(last);
    }).catch(e => {
      console.error(e); warn("Couldn’t assemble the player. Try reloading the studio.");
    }).finally(() => { building = false; });
  }
  function choose(v: View, k: number, section: boolean, port: number) {
    const refit = v !== selected || k !== preset || port !== hole;
    hole = port;
    selected = v; preset = k; inside = section;
    if (v === "Player" || v === "Hall") preparePlayer();
    canvas.dataset.view = v;
    dirty = true;
    if (refit) studio.reset();
    if (last) update(last);
  }
  function update(s: Frame) {
    if (!dirty && last && last.time === s.time && !!last.body === !!s.body && !!last.tip === !!s.tip &&
        !!last.onset === !!s.onset && last.version === s.version && last.room === s.room && last.live === s.live) return;
    last = s;
    if (diagram(selected, preset)) return;
    if (metal !== (s.version === "gold")) {
      metal = !metal;
      m.apply(instrument.group, metal);
      m.apply(reed.group, metal);
      dirty = true;
    }
    const pipe = selected === "Bore" || selected === "Flow";
    instrument.group.visible = !pipe;
    reed.group.visible = !pipe;
    air.group.visible = pipe;
    hall.group.visible = selected === "Hall";
    studio.room.visible = !hall.group.visible;
    deck.visible = hall.group.visible || (selected === "Player" && !preset);
    if (deck.visible && !deck.children.length) platform(deck);
    recital.rotation.z = deck.visible ? PI / 15 : 0;
    const showPlayer = selected === "Player" || hall.group.visible;
    if (pipe) air.update(s.body, selected === "Bore" ? "pressure" : "flow");
    else {
      instrument.update(s.body);
      reed.update(s);
      if (hall.group.visible) hall.select(s.room, preset === 2 && (!s.live || s.live.stereo));
      if (showPlayer && s.body && dress) {
        dress(s.body, selected === "Player" && (inside || preset > 2));
        posed = true;
      }
    }
    // The grip creates its position and UV buffers on first contact.
    // A seek can finish loading the cast before the first probe packet.
    // Keep its last pose across later network gaps.
    human.visible = showPlayer && posed;
    dirty = false;
    studio.draw();
  }
  return { choose, update, preparePlayer, zoom: studio.zoom, reset: studio.reset, dispose: studio.dispose };
}
