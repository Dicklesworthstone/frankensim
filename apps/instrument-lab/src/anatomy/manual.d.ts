type KeyTop = { key: number; x: number; z: number; sharp: boolean };
export type ContactGrip = {
  key: number;
  id: number;
  side: number;
  d: number;
  palm: number[];
  land: number[];
  pose: number[];
  isolated?: boolean;
};
export const bones: number[][];
export const spans: number[][];
export function base(palm: number[], d: number, side: number): number[];
type Aim = { at: number; tip: number[]; palm: number[] };
export function carriage(palms: number[][], fingers: ({ land: number[]; data: number[] } | undefined)[],
  travel: { before?: Aim; after?: Aim }[], time: number): number[][];
export function manualKeys(first: number, count: number, left: number, width: number, rise: number): KeyTop[];
export function liveGrip(key: KeyTop, centre: number, held: ContactGrip[], previous: number[][]): ContactGrip;
export function armLayout(palm: number[], side: number, centre: number): {
  wrist: number[]; shoulder: number[]; guide: number[];
};
export function armSection(palm: number[], side: number, centre: number): [number, number];
export function jointPose(palm: number[], tip: number[], d: number, side: number, elastic?: number[]): {
  id: number; d: number; left: boolean; bone: number[];
  joints: number[][]; along: number[]; bend: number[];
  opposed: boolean; shortNail: boolean; slope: number;
  angles: number[]; yaw: number; roll: number; error: number;
};
