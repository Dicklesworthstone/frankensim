export interface MeasuredTract {
  name: string;
  lengthM: number;
  areasM2: number[];
  glottis: {posture:string; lengthM:number; areaM2:number};
}
export function measuredTracts(tsv: string): MeasuredTract[];
export function supportsMeasuredTract(source: string): boolean;
export function applyMeasuredTract(source: string, profile: MeasuredTract,
  pressure: {kind:'existing'|'lung'} | {kind:'mouth'; tauS:number}, includeGlottis:boolean): string;
