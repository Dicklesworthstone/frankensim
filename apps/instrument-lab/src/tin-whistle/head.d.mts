import type {Rim} from "../anatomy/labialSeal.ts";

export function headField(card:string):(x:number,y:number,z:number)=>number;
export function lipBearing(card:string,reference:Float32Array,geometry:Float32Array):Rim;
export function heads(card:string,geometry:Float32Array):Uint8Array;
