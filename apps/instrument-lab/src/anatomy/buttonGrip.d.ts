import type { Group } from 'three';

type Point = [number,number,number];
export type HandPlacement = {
  wrist:Point; shoulder:Point; elbow:Point; origins:Point[]; twists:number[];
};
export type ButtonContact = {
  at:Point; advance:number; stroke:number; force:number; tension:number; resistance:number;
  /** Signed rotation about the longitudinal axis, radians. */
  tilt?:number;
};

export function buttonGrip(palms:HandPlacement[]):(contacts:ButtonContact[])=>{
  poses:{d:number;joints:number[][];error:number;indent:number;pressure:number}[];
  arms:{wrist:import('three').Vector3;elbow:import('three').Vector3;shoulder:import('three').Vector3}[];
};
export function drawButtons(group:Group,palms:HandPlacement[],envelope?:typeof import('./handEnvelope').handEnvelope):(contacts:ButtonContact[],cut:boolean)=>void;
