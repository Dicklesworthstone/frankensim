import {score,ticksPerSecond as hz,type Note} from "./jig.ts";
import {instrument} from "./take.ts";
import {conduct,playLine} from "./piper.ts";
import {perform} from "./phrasing.ts";

export type Voice=ReturnType<typeof instrument>;
export type Point3=[number,number,number];
export type Programme="jig"|"climb";
export const ratio=2**(-1/12);

// Build a geometrically similar instrument one semitone shorter. Scale every
// physical length, including the bore, flue, drills, labium and wall, but
// never angles, gases, controls or an observer position. Hz is metadata.
export function specimen(text:string, scale=1, shift=false) {
  if(!(scale===1 || scale===ratio)) throw Error("Unknown body");
  const parts=text.split("  (receiver :position");
  if(parts.length!==2)throw Error("Missing free-field receiver");
  let body=parts[0]!;
  if(shift){
    // Lower the entire tapered windway by 148 microns. Borrow the alternative
    // offset already documented in tin-whistle/status.json. The edge stays
    // fixed. Both sides of the head cut and the fluid void must move.
    for(const [from,to,count] of [
      ["4.536mm","4.388mm",2],["3.056mm","2.908mm",2],["3.796mm","3.648mm",3],
      ["0.055mm","0.203mm",1],
    ] as const) {
      if(body.split(from).length!==count+1) throw Error("Unexpected windway");
      body=body.replaceAll(from,to);
    }
  }
  if(scale!==1) body=body.replace(/-?\d+(?:\.\d+)?mm/g,token=>
    (Number(token.slice(0,-2))*scale).toFixed(8)+"mm");
  return body+"  (receiver :position"+parts[1];
}

export function observe(text:string,point:Point3){
  if(!point.every(Number.isFinite) || Math.hypot(...point)>3000) throw Error("Bad observation point");
  return text.replace(/\(receiver :position \([^)]+\)/,
    "(receiver :position ("+point.map(x=>x.toFixed(6)+"mm").join(" ")+")");
}

export const centre:Point3=[-150,410,245];

export function plan(keys:Voice["keys"],programme:Programme,scale=1,articulated=false){
  if(programme==="climb")return climb(keys);
  const notes=score(keys);
  const passing=keys.find(k=>k.name==="C♯6");
  if(!passing)throw Error("Missing all-open C sharp");
  conduct(notes,passing,articulated);
  const controls=articulated?perform(notes,scale):playLine(notes,scale);
  return {notes,controls};
}

// A single eight-second breath. No valve, octave flag or event at the
// register change. Two half-second shoulders let both end states settle.
export function climb(keys:Voice["keys"]) {
  const g=keys.find(k=>k.name==="G5")!;
  const low=170, high=1020;
  const controls=Array.from({length:hz*9},(_,i)=>{
    const t=i/hz;
    const s=Math.min(1,Math.max(0,(t-.55)/3));
    const down=Math.max(0,Math.min(1,(t-4.20)/3));
    const pa=(low+(high-low)*(s-down))*Math.min(1,t/.025,Math.max(0,(8-t)/.08));
    return {mask:g.mask,pa,tongue:0};
  });
  const notes:Note[]=[{start:0,end:8*hz,bar:0,beat:0,part:"Sweep",
    pressure:low,mask:g.mask,name:g.name,gesture:"fixed fingers"}];
  return {notes,controls};
}
