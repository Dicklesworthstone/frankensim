// The two aircraft as the page draws them, and as its outline and its launch truck need them. The engine owns the
// flight (`Flyer` in crates/fs-flyer-wasm/src/system.rs); what it also has, such as the places of the wings, the
// elevator, the propellers and the skids, stands here with the same numbers, and test/machines.test.ts holds the two
// together. No three.js: the headless tests read this file too.
//
// Places come from the three-views reprinted in Deters, Broughton and Selig, "Simulation of 1903 and 1905 Wright
// Flyers", AIAA 2004-0211: metres ahead of the leading edge of the lower wing and above it, with the skids level.

import type { Year } from "../design.ts";

/** A place on the side view: ahead of the leading edge of the lower wing, and above it, with the skids level [m]. */
export type Place = readonly [aheadM: number, aboveM: number];

/** A straight timber on the side view, and how far from the centreline each of its ends stands [m]. */
export type Timber = readonly [from: Place, to: Place, fromAsideM: number, toAsideM: number];

export interface Machine {
  spanM: number;
  chordM: number;
  /** Between the wings [m]. */
  gapM: number;
  /** The rear struts and spar, behind the leading edge, over the chord. */
  rearSparAt: number;
  /** Real outline of the two planes; `at` is their quarter chord, half-way between them. */
  elevator: { spanM: number; chordM: number; gapM: number; at: Place };
  /** `at` is the middle of the twin rudders. */
  rudder: { heightM: number; chordM: number; spacingM: number; at: Place; perWarp: number };
  propeller: { diameterM: number; asideM: number; at: Place };
  /** Angle between the wing chord and the skid runners [rad]. */
  chordToSkidsRad: number;
  /** Centre of gravity behind the leading edge of the lower wing along the chord, and above it square to the chord [m]. */
  cgBehindM: number;
  cgAboveM: number;
  /** The soles of the skids under the centre of gravity, square to the chord, and either side of the centreline [m]. */
  skidDropM: number;
  skidAsideM: number;
  /** With its pilot [kg]. */
  massKg: number;
  /** The skid runner's middle line, from its rear end to the elevator's post. */
  runner: readonly Place[];
  timbers: readonly Timber[];
}

export const MACHINES: Readonly<Record<Year, Machine>> = {
  1903: {
    spanM: 12.29, // Smithsonian NASM A19610048000: 40 ft 4 in
    chordM: 1.981, // 6 ft 6 in
    gapM: 1.89, // 6.2 ft, wright-brothers.org Flyer I
    rearSparAt: 0.635,
    elevator: { spanM: 3.66, chordM: 0.76, gapM: 0.63, at: [2.23, 0.575] }, // 12 ft by 2 ft 6 in
    rudder: { heightM: 2.03, chordM: 0.457, spacingM: 0.44, at: [-3.56, 0.63], perWarp: 2.5 },
    propeller: { diameterM: 2.59, asideM: 1.59, at: [-2.14, 1.02] }, // 8 ft 6 in
    chordToSkidsRad: (4.07 * Math.PI) / 180,
    cgBehindM: 0.594,
    cgAboveM: 0.6,
    skidDropM: 1.04,
    skidAsideM: 0.711, // 4 ft 8 in apart
    massKg: 340.2,
    runner: [[-1.92, -0.46], [1.6, -0.46], [1.94, -0.46], [2.08, -0.41], [2.17, -0.3]],
    timbers: [
      [[2.17, -0.3], [2.17, 0.865], 0.711, 0.711], // the elevator's post
      [[2.17, 0.58], [2.17, 0.58], 0, 0.711],
      [[2.17, 0.58], [-1.2, -0.43], 0.711, 0.711],
      [[0.02, 1.85], [1.97, -0.42], 0.711, 0.711],
      [[0, 0], [0, -0.46], 0.711, 0.711],
      [[-1.26, 0], [-1.26, -0.46], 0.711, 0.711],
      [[-1.26, 0], [-1.75, -0.46], 0.711, 0.711],
      [[-1.97, 1.68], [-3.5, 1.65], 0.711, 0.05], // to the rudders
      [[-1.92, -0.46], [-3.45, -0.43], 0.711, 0.05],
      [[-3.5, 1.65], [-3.5, 1.65], 0, 0.22],
      [[-3.45, -0.43], [-3.45, -0.43], 0, 0.22],
    ],
  },
  1905: {
    spanM: 12.344, // 40.5 ft
    chordM: 1.981,
    gapM: 1.83, // 6 ft, wright-brothers.org Flyer III
    rearSparAt: 0.635,
    elevator: { spanM: 4.755, chordM: 0.945, gapM: 0.9, at: [3.57, 0.91] }, // 15.6 ft by 3.1 ft
    rudder: { heightM: 2.134, chordM: 0.762, spacingM: 0.6, at: [-4.16, 1.04], perWarp: 15 / 8.5 }, // 7 ft by 2.5 ft
    propeller: { diameterM: 2.438, asideM: 1.54, at: [-2.14, 0.9] }, // 8 ft
    chordToSkidsRad: (5.2 * Math.PI) / 180,
    cgBehindM: 0.128 * 1.981,
    cgAboveM: 0.6, // not published: that of 1903
    skidDropM: 1.15,
    skidAsideM: 0.86,
    massKg: 855 * 0.45359237,
    runner: [[-2.2, -0.55], [0.6, -0.55], [0.86, -0.55], [1.85, -0.43], [3.15, -0.1], [3.3, 0], [3.33, 0.14]],
    timbers: [
      [[3.33, 0.14], [3.33, 1.36], 0.86, 0.86], // the elevator's post
      [[3.33, 0.9], [3.33, 0.9], 0, 0.86],
      [[2.84, 0.87], [-0.06, -0.01], 0, 0],
      [[-0.09, 1.75], [3.15, -0.09], 0.86, 0.86],
      [[-0.09, 1.72], [1.85, -0.43], 0.86, 0.86],
      [[-0.09, 0], [-0.09, -0.55], 0.86, 0.86],
      [[-1.25, 0], [-1.25, -0.55], 0.86, 0.86],
      [[-0.06, 0], [0.83, -0.55], 0.86, 0.86],
      [[-1.25, 0], [-0.15, -0.55], 0.86, 0.86],
      [[-1.25, 0], [-1.98, -0.55], 0.86, 0.86],
      [[-1.36, 1.73], [-4.07, 2.1], 0.62, 0.05], // to the rudders
      [[-1.48, 0], [-4.14, 0], 0.62, 0.05],
      [[-4.07, 2.1], [-4.07, 2.1], 0, 0.3],
      [[-4.14, 0], [-4.14, 0], 0, 0.3],
    ],
  },
};

/** A place on the side view, measured along the wing chord and square to it: forwards and downwards [m]. */
export function onChord({ chordToSkidsRad }: Machine, [aheadM, aboveM]: Place): [forwardM: number, belowM: number] {
  const [s, c] = [Math.sin(chordToSkidsRad), Math.cos(chordToSkidsRad)];
  return [aheadM * c + aboveM * s, aheadM * s - aboveM * c];
}

/** The launch truck "held the machine about 8 inches off the ground" (National Park Service, Historical Handbook 34, 1961) [m]. */
const TRUCK_HOLDS_SKIDS_M = 8 * 0.0254;
/** How far the truck gives under a weight, on the engine's four supports of 60 kN/m [m]. */
const truckSagM = ({ massKg }: Machine): number => (massKg * 9.80665) / (4 * 60_000);

/** Height of the skids above the sand while the machine waits on its truck [m]. */
export const skidsOnTruckM = (machine: Machine): number => TRUCK_HOLDS_SKIDS_M - truckSagM(machine);

/** Where the engine's first frame has the centre of gravity above the sand [m] and the nose above the horizon [rad]: on the truck, the skids level. */
export const parked = (machine: Machine, cgForwardM: number): { heightM: number; pitchRad: number } => ({
  heightM: skidsOnTruckM(machine) + machine.skidDropM * Math.cos(machine.chordToSkidsRad) + cgForwardM * Math.sin(machine.chordToSkidsRad),
  pitchRad: machine.chordToSkidsRad,
});
