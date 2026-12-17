export const FLUE_LIMIT: number;
export const FLUE_RESULT: string;
export const REED_RESULT: string;
export const BRIDGE_RESULT: string;
interface TracePlan {rate:number; rows:number; samples:number}
interface WindFrames {
  bytes:Uint8Array;
  header:string;
  rate:number;
  rows:number;
  channels:{name:string; unit:string; scale:number}[];
  data:DataView;
  stride:number;
}
export interface FlueTrace extends WindFrames {kind:'flue'; inlet:number}
export interface ReedTrace extends WindFrames {kind:'reed'}
export type WindTrace = FlueTrace | ReedTrace;
export interface BridgeTrace extends WindFrames {kind:'bridge'}
export type MechanicalTrace = WindTrace | BridgeTrace;
export function bridgeTracePlan(source:string, decimate?:boolean): TracePlan & {kind:'bridge'; outputRate:number};
export function readBridgeTrace(bytes:Uint8Array, plan:ReturnType<typeof bridgeTracePlan>): BridgeTrace;
export function flueTracePlan(source:string, decimate?:boolean): TracePlan & {kind:'flue'};
export function reedTracePlan(source:string, decimate?:boolean): TracePlan & {kind:'reed'};
export function readFlueTrace(bytes:Uint8Array, plan?:ReturnType<typeof flueTracePlan>): FlueTrace;
export function readReedTrace(bytes:Uint8Array, plan:ReturnType<typeof reedTracePlan>): ReedTrace;
export function sourceReadings(trace:MechanicalTrace, receipt:import('./native-wave.mjs').NativePressureReceipt,
  seconds:number): Record<string,number>;
export function sourceChannels(trace:MechanicalTrace): number[];
interface SourceBands {readonly rms:number; readonly high:number | null; readonly highShare:number | null}
export function traceBands(trace:MechanicalTrace, index:number, first:number, upperHz?:number): SourceBands & {upperHz:number};
export function compareSourceAt(a:MechanicalTrace, left:import('./native-wave.mjs').NativePressureReceipt,
  b:MechanicalTrace, right:import('./native-wave.mjs').NativePressureReceipt, seconds:number,
  selection?:number, matchReceiver?:boolean): {upperHz:number; a:SourceBands; b:SourceBands};
export function windWindow(a:MechanicalTrace, b:MechanicalTrace | undefined, channel:number, start:number, end:number): {
  series:{x:number[]; y:number[]; rms:number; sum:number; minimum:number; maximum:number; zero:number; negative:number}[];
  firstDifference:number | null;
};
