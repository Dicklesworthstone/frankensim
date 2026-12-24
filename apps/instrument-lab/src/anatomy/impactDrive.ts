// Read a prepared movement from fs-biomech/examples/impact_drive.rs.
// The first coordinate is tool travel in mm, the second its speed in m/s.
// A client either asks for a motor effort or finds the effort needed for
// a specified launch. Only the surface solver knows the subsequent impact.
import traces from "../../../../data/anatomy/human/impact_drive.json" with {type:"json"};

export type Drive=Exclude<keyof typeof traces,"effort"|"stepMs"|"hold">;
/** Window long enough for the longest backswing. Shorter ones start at rest. */
export const preparationMs=(traces.rod.at(-1)!.length-1)*traces.stepMs;
type Four=[number,number,number,number];
export type Load={
  travel:number;speed:number;base:number;support:number;
  /** Index and ring speeds beside the leading middle fingertip in m/s. */
  flankSpeed?:[number,number];
  /** Thumb through little finger. On a treadle the first two values give skin and pulp compression. */
  motion:number[];pulls:Four[];
};
export type Launch={kind:Drive;effort:number;durationMs:number;end:Load;at:(beforeMs:number)=>Load};
const unit=(x:number)=>Math.min(1,Math.max(0,x));
const mix=(a:number,b:number,t:number)=>a+(b-a)*t;

/** Linear interpolation between the two solved commands bracketing the
 * request. The inverse uses the very same brackets as the forward map. */
function between<D extends Drive|"hold">(kind:D,target:number,inverse:boolean){
  const table=traces[kind],levels=traces.effort;
  const nominal=table[0]!.length-1;
  const coordinate=(k:number)=>inverse?table[k]![nominal]![kind==="hold"?3:1]!:levels[k]!;
  let i=0;
  while(i+2<levels.length&&coordinate(i+1)<target)i++;
  const f=unit((target-coordinate(i))/(coordinate(i+1)-coordinate(i)));
  const b=table[i+1]!;
  let stop=nominal;
  // Beyond the usual full-effort speed, follow the same command for
  // longer. Locate the launch between solved samples on that swing.
  // A live effort still uses the original, fixed-duration stroke.
  if(inverse&&f===1&&b.length>nominal+1){
    while(stop+2<b.length&&b[stop+1]![1]!<target)stop++;
    const speed=b[stop]![1]!;
    stop+=unit((target-speed)/(b[stop+1]![1]!-speed));
  }
  const a=stop>nominal?b:table[i]!;
  const durationMs=stop*traces.stepMs;
  function at(beforeMs:number):Load{
    const t=Math.max(0,stop-Math.max(0,beforeMs)/traces.stepMs),j=Math.floor(t);
    const c=a[j]!,d=a[j+1]??c,e=b[j]!,g=b[j+1]??e;
    const value=(k:number)=>mix(mix(c[k]!,d[k]!,t-j),mix(e[k]!,g[k]!,t-j),f);
    return{travel:value(0),speed:value(1),base:value(2),support:value(3),
      flankSpeed:kind==="triple"?[value(29),value(30)]:undefined,
      motion:Array.from({length:5},(_,k)=>value(4+k)),
      pulls:Array.from({length:5},(_,k):Four=>{const s=9+k*4;return[value(s),value(s+1),value(s+2),value(s+3)];})};
  }
  return{kind,effort:mix(levels[i]!,levels[i+1]!,f),durationMs,end:at(0),at};
}

export const prepare=(kind:Drive,effort:number)=>between(kind,effort,false);
export const rehearse=(kind:Drive,speed:number)=>between(kind,speed,true);
/** Static metatarsal pose at a given normal reaction, in N. */
export const pressBoard=(forceN:number)=>between("hold",forceN,true).end;
