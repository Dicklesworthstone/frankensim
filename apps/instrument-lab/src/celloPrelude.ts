import type { Hall, Room } from "./hallStage";
import { envelope } from "./celloTrace.ts";
import { digestOf, hex, type Owner } from "./arrivingParts.ts";

// Read the compact performance export from tools/cello_prelude.py.
// The audio stays at 48 kHz. Each probe spans 16 audio frames.
type Note = [startMs:number, endMs:number, string:number, pitch:number, bar:number];
export type Recording = "cello-pair.mp3" | "cello-prelude.mp3" | "cello-centre.flac";
type Header = {
  player?:string; playedStrings?:number[]; fingering?:number[];
  edges?:string; reading?:"recital"; bearing?:[number,number][];
  room?:Hall|Room;
  material?:"wood"|"gold-14k-px0314"; tuning?:number[]; modes?:number; scalePa:number;
  audio?:Partial<Record<Recording,string>>;
  sharedBowOffsetsM?:number[]; sharedBowRollM?:number[];
  count:number; rate:number; notes:Note[]; scales:number[]; bowDistance:number; transfers?:number[];
  /** Metres from the bridge to the hair, every 100 ms. Absent for a bow kept at bowDistance. */
  bowPath?:number[];
  nut?:[number,number,number][];
  spans:[number,number,number][];
};
/** What the page needs of the whole piece before the piece has arrived. */
export type Outline = {
  /** The largest code of each column. */
  peaks:number[];
  /** The largest pull of each string on the bridge, both axes together. */
  resultant:number[];
  /** The waveform of the three microphones: see envelope(). */
  envelope:Int8Array<ArrayBuffer>;
  /** How many probes one part of a hosted take holds. */
  probes?:number;
};
export type Crossing = {ms:number; from:number; to:number; target:number; last:number; edge:number|undefined};
const order = [2,1,0,3];
const open = [36,43,50,57];
const goldOpen = [36,43,50,52];
const names = ["C","D♭","D","E♭","E","F","G♭","G","A♭","A","B♭","B"];
function name(m: number) {
  return names[m%12]! + "₀₁₂₃₄₅₆₇₈₉"[Math.floor(m/12)-1];
}

// Both instruments have exactly the same clock, even if just one of
// the microphones was accidentally copied from the other performance.
export async function verifyRecording(h:Header, file:Recording, bytes:ArrayBuffer) {
  if (!h.material) return; // archived single-instrument takes
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  if (Array.from(digest,x=>x.toString(16).padStart(2,"0")).join("")!==h.audio?.[file])
    throw new Error(file+" belongs to another performance");
}

// BOW1 contains normal-force shares in native C G D A order. Use only
// observed simultaneous contact, even when it outlasts the hand gesture.
// The builder finds the crossings of a hosted take, which needs all of it.
export async function readContacts(buffer:ArrayBuffer,take:Owner,h:ReturnType<typeof decodePrelude>,known?:Crossing[]) {
  if (buffer.byteLength!==36+4*h.count || new DataView(buffer).getUint32(0)!==0x424f5731 ||
      h.sharedBowOffsetsM?.length!==4 || h.sharedBowRollM?.length!==3)
    throw new Error("Invalid bow contact probes");
  if (await digestOf(take)!==hex(new Uint8Array(buffer,4,32))) throw new Error("Contacts belong to another performance");
  const data=new Uint8Array(buffer,36);
  const shares=(sample:number)=>order.map(i=>data[4*sample+i]!/255);
  if(known)return {shares,crossings:known};
  const crossings:Crossing[]=[];
  for (const ms of h.transfers ?? []) {
    // Seek to the most evenly shared sample in each slur. The roll starts
    // before the score mark. Stay with it until the outgoing string is free.
    const pair=h.at(ms*3).stops;
    if(pair.length!==2)throw new Error("Invalid crossing");
    const from=pair[0]!.string, to=pair[1]!.string;
    let best=0, target=0, last=0, bestEdge=0, edge:number|undefined;
    for(let i=Math.max(0,(ms-60)*3);i<(ms+250)*3 && i<h.count;i++){
      const left=data[i*4+order[from]!]!,right=data[i*4+order[to]!]!;
      if(left)last=i;
      else if(i>ms*3)break;
      const overlap=Math.min(left,right);
      if(overlap>best){best=overlap;target=i;}
      // A single edge on the heavier string while both strings bear.
      // Read immutable codes, including outside the current seek window.
      if(overlap>bestEdge && h.oneEdge(i)){
        bestEdge=overlap;
        edge=i;
      }
    }
    if(best)crossings.push({ms,from,to,target,last,edge});
  }
  return {shares,crossings};
}

/** With an outline, the codes of the probes may still be missing. admit()
 * says which have been filled in. */
export function decodePrelude(bytes:ArrayBuffer, windowed=false, known?:Outline) {
  const raw = new DataView(bytes);
  // BWV6 exports tangential reactions and velocities. BWV8 adds the
  // other polarization and independent probes across the bow ribbon.
  // BWV9 also measures how much load the bridge-side strip carries.
  const tag=raw.getUint32(0), split=tag===0x42575639, ribbon=split || tag===0x42575638;
  if (!ribbon && tag!==0x42575636) throw new Error("Invalid Prelude");
  const size = raw.getUint32(4,true);
  const h:Header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,8,size)));
  const offsets=h.sharedBowOffsetsM;
  if((offsets || h.sharedBowRollM) && (offsets?.length!==4 || !offsets.every(Number.isFinite) ||
      h.sharedBowRollM?.length!==3 || !h.sharedBowRollM.every(Number.isFinite)))
    throw new Error("Invalid bow geometry");
  const tuning=h.tuning ?? open;
  const expected=h.material==="gold-14k-px0314" ? goldOpen : open;
  if (tuning.length!==4 || !tuning.every((pitch,i)=>pitch===expected[i]) ||
      (h.material && (!h.tuning || !ribbon || !Number.isFinite(h.scalePa) || h.scalePa<=0)))
    throw new Error("Inconsistent Prelude tuning or pressure scale");
  const base = size+8, ms = h.count/3;
  const offset = base + ms*2;
  const width = split ? 28 : ribbon ? 27 : 14;
  if (h.rate !== 3000 || !Number.isSafeInteger(ms) || offset+h.count*width !== bytes.byteLength ||
      h.scales.length !== width || !h.scales.every(s=>Number.isFinite(s) && s>0) ||
      h.spans.length !== 4 || !h.spans.every(([length,r,station])=>
        length>0 && r>0 && station>0 && station<1) || h.notes.at(-1)?.[4] !== 91 ||
      (ribbon && (h.nut?.length !== 4 || !Array.isArray(h.transfers) ||
        !h.nut.every(row=>row.length===3 && row.every(Number.isFinite)))))
    throw new Error("Incomplete Prelude");
  // Only the microphone overview needs the entire performance. Keep the
  // mechanical probes in their original signed bytes and expand a moving
  // window, with room for both the trailing and centred 24 ms histories.
  const codes=new Int8Array(bytes,offset);
  // Wire changes include every complete lift. Never infer a string from
  // the sheet music: the old one can still be carrying most of the load.
  const bearing=h.bearing;
  if(bearing && (!Array.isArray(bearing) || !bearing.every((row,i)=>
    Array.isArray(row) && row.length===2 && row.every(Number.isInteger) &&
    row[0]>(i ? bearing[i-1]![0] : -1) && row[0]<h.count && row[1]>=0 && row[1]<=4)))
    throw new Error("Invalid ribbon bearing");
  function bearingAt(sample:number) {
    if(!bearing)return 0;
    let lo=0, hi=bearing.length;
    while(lo<hi){
      const mid=(lo+hi)>>1;
      if(bearing[mid]![0]<=sample)lo=mid+1;
      else hi=mid;
    }
    return lo ? bearing[lo-1]![1] : 0;
  }
  const span=windowed ? Math.min(3072,h.count) : h.count;
  const values=h.scales.map((scale,j)=>Float32Array.from({length:256},(_,k)=>{
    const x=(k-128)/127;
    return j===27 ? x : x*Math.abs(x)*scale;
  }));
  const fields=h.scales.map((_,j)=>new Float32Array(j>=7 && j<10 ? h.count : span));
  const peaks=new Map<Float32Array,number>();
  const combined=known?.resultant ?? [0,0,0,0];
  const largest=known?.peaks ?? h.scales.map(()=>0);
  if(largest.length!==width || combined.length!==4)throw new Error("Invalid outline");
  if(split && h.scales[27]!==1)throw new Error("Invalid ribbon load fraction");
  for(let j=0;j<width;j++){
    const data=fields[j]!, table=values[j]!;
    let max=largest[j]!;
    if(!known)for(let i=0,k=j;i<h.count;i++,k+=width){
      const code=codes[k]!;
      if(j===27 && code<0)throw new Error("Invalid ribbon load fraction");
      if(i<data.length)data[i]=table[128+code]!;
      max=Math.max(max,Math.abs(code));
    }
    largest[j]=max;
    peaks.set(data,Math.abs(table[128-max]!) || 1);
  }
  if(ribbon && !known)for(let j=0;j<4;j++){
    let max=0;
    const x=values[3+j]!,y=values[14+j]!;
    for(let k=3+j;k<codes.length;k+=width)
      max=Math.max(max,x[codes[k]!+128]!**2+y[codes[k+11]!+128]!**2);
    combined[j]=Math.sqrt(max);
  }
  let first=0, stale=false;
  // A moment is there once the 24 ms on either side of it are.
  const there=new Set<number>(), probes=known?.probes;
  const part=(sample:number)=>Math.floor(Math.max(0,Math.min(h.count-1,sample))/probes!);
  const here=(sample:number)=>!probes || there.has(part(sample-72)) && there.has(part(sample+72));
  function admit(from:number,to:number){
    for(let j=7;j<10;j++){
      const data=fields[j]!,table=values[j]!;
      for(let i=from,k=from*width+j;i<to;i++,k+=width)data[i]=table[128+codes[k]!]!;
    }
    if(from<first+span && to>first)stale=true;
    if(probes)there.add(from/probes);
  }
  // Where the hair crosses the strings at a moment of the piece.
  const path=h.bowPath;
  if(path && (path.length<h.count/300 || path.some(x=>!(x>0) || x>=.2)))
    throw new Error("Invalid bow contact path");
  function station(sample:number) {
    if(!path)return h.bowDistance;
    const x=Math.max(0,Math.min(path.length-1,sample/300)), i=Math.min(path.length-2,Math.floor(x));
    return path[i]!+(x-i)*(path[i+1]!-path[i]!);
  }
  function inspect(sample:number){
    if(stale || (sample<first+72 && first>0) || (sample>=first+span-72 && first+span<h.count)){
      stale=false;
      first=Math.max(0,Math.min(h.count-span,sample-(span>>1)));
      for(let j=0;j<width;j++){
        if(j>=7 && j<10)continue;
        const data=fields[j]!,table=values[j]!;
        for(let i=0,k=first*width+j;i<span;i++,k+=width)data[i]=table[128+codes[k]!]!;
      }
    }
    return sample-first;
  }
  const positions = fields.slice(7,10);
  // The same outline serves the picture whether the piece is there or not.
  const outline:Outline={peaks:largest,resultant:combined,
    envelope:known?.envelope ?? envelope(codes,h.count,width,[7,8,9])};
  const envelopes=positions.map((_,i)=>{
    const n=outline.envelope.length/3, table=values[7+i]!;
    return Float32Array.from(outline.envelope.subarray(i*n,(i+1)*n),code=>table[128+code]!);
  });
  const strings=(base:number)=>order.map(i=>fields[base+i]!);
  const velocities = strings(10);
  const normalLinks = ribbon ? strings(14) : [];
  const rise = ribbon ? strings(18) : [];
  const bridgeRise = ribbon ? strings(22) : [];
  const bridgeSlip = fields[26];
  const bridgeShare = fields[27];
  function oneEdge(sample:number){
    const i=sample*width;
    return split && !!codes[i+1] && (codes[i+27]===0 || codes[i+27]===127);
  }
  // Archived takes have no native history. Read only their actual
  // decimated contact samples. A detached edge can have nonzero slip.
  function edgeStates(sample:number) {
    const i=sample*width;
    if(!ribbon || !codes[i+1])return 0;
    const near=split && !codes[i+27] ? 0 : codes[i+26] ? 2 : 1;
    const far=split && codes[i+27]===127 ? 0 : codes[i+2] ? 2 : 1;
    return near | (far<<2);
  }
  const load = fields[1]!, slip = fields[2]!;
  const transfers = new Set(ribbon ? h.transfers : []);
  // Written pitches and bar times are common to all editions. Decode
  // stops on the strings this particular hand actually chose.
  if (h.player!==undefined || h.playedStrings || h.fingering) {
    if (!h.player || !/^[a-f0-9]{64}$/.test(h.player) ||
        !Array.isArray(h.playedStrings) || h.playedStrings.length!==h.notes.length ||
        !Array.isArray(h.fingering) || h.fingering.length!==h.notes.length ||
        !h.playedStrings.every((wire,i)=>{
          const f=h.fingering![i]!, steps=h.notes[i]![3]-tuning[wire]!;
          return Number.isInteger(wire) && wire>=0 && wire<4 &&
            Number.isInteger(f) && f>=0 && f<=4 && steps>=0 && steps<=15 && (f===0)===(steps===0);
        }))throw new Error("Inconsistent cello fingering");
  }
  const played=h.playedStrings ? h.notes.map(([a,b,,pitch,bar],i):Note=>
    [a,b,h.playedStrings![i]!,pitch,bar]) : h.notes;
  const groups:Note[][] = [];
  for (const note of played) {
    const last = groups.at(-1);
    if (last && last[0]![0] === note[0]) last.push(note);
    else groups.push([note,...(last?.filter(n=>n[1]>note[0]) ?? [])]);
  }
  function at(sample:number) {
    const t = sample/3;
    let lo=0, hi=groups.length;
    while (hi-lo > 1) {
      const mid = (lo+hi) >> 1;
      if (groups[mid]![0]![0] <= t) lo=mid;
      else hi=mid;
    }
    const notes = groups[lo]!;
    const active = notes.filter(([a,b])=>t>=a && t<b);
    const current = active.reduce((lead,n)=>n[2]>lead[2] ? n : lead,active[0] ?? notes[0]!);
    const next = groups[lo+1];
    // The string index gives the bow plane. Double stops use the plane
    // through both contact points. Carry the bow across during release.
    const plane = (row:Note[]) => row.reduce((total,n)=>total+n[2],0)/row.length;
    let crossing = plane(active.length ? active : notes);
    // A single-stroke transfer starts before the notated change and
    // ends after it. Keep both fingers in view while sharing the load.
    let held=active;
    const step=transfers.has(notes[0]![0]) && t<notes[0]![0]+12 ? lo :
      next && transfers.has(next[0]![0]) && t>=next[0]![0]-24 ? lo+1 : 0;
    if (step) {
      const from=groups[step-1]![0]!, to=groups[step]![0]!;
      const u=(t-to[0]+24)/36;
      crossing=from[2]+(to[2]-from[2])*(.5-.5*Math.cos(Math.PI*u));
      held=[from,to];
    } else if (next && !transfers.has(next[0]![0])) {
      const u = Math.min(1,(next[0]![0]-t)/18);
      crossing += (plane(next)-crossing)*(.5+.5*Math.cos(Math.PI*u));
    }
    // The shared hand coordinate is referenced to the middle of the
    // bridge arc. The scene positions the bow relative to the contact.
    const i=Math.min(2,Math.floor(crossing));
    const bowOffset=offsets ? offsets[i]!+(crossing-i)*(offsets[i+1]!-offsets[i]!) : 0;
    return {
      bar:current[4], string:order[current[2]]!, crossing, bowOffset, station:station(sample),
      label:active.map(n=>n[4]===61 && n[3]===54 ? "F♯₃" : name(n[3])).join("·")
        || (t < h.notes[0]![0] ? name(current[3]) : "—"),
      stops:held.map(n=>({string:order[n[2]]!, ratio:2**((tuning[n[2]]!-n[3])/12)})),
    };
  }
  return {
    ...h, played, ribbon, paired:!!h.audio?.["cello-pair.mp3"], nut:ribbon ? h.nut : undefined,
    stringNames:order.map(i=>name(tuning[i]!)),
    // A stopping pad can span a fifth. CEL1 masks use native order.
    padStrings:(mask:number)=>tuning.filter((_,i)=>mask & (1<<i)).map(name).join(" + "),
    // Undo the independent file scales and use a single 4 Pa full-scale
    // microphone for the material experiment. Preserve legacy playback.
    micGain:h.material ? h.scalePa/4 : 1,
    outline, envelopes, here, admit,
    positions, velocities, normalLinks, rise, bridgeRise, bridgeSlip, bridgeShare, oneEdge, edgeStates, bearingAt, at, inspect,
    peak:(data:Float32Array)=>peaks.get(data)!,
    resultant:order.map(i=>combined[i]!),
    bowStation:(h.spans[0]![0]*h.spans[0]![2]-h.bowDistance)/h.spans[0]![0],
    links:strings(3), traction:fields[0]!, load, slip,
    position:(sample:number)=>raw.getUint16(base+2*Math.floor(sample/3),true)/100000,
    contact:(sample:number)=>{
      const i=sample*width;
      return !codes[i+1] ? "Released" :
        oneEdge(sample) ? "One edge" :
        ribbon && Boolean(codes[i+2])!==Boolean(codes[i+26]) ? "Partial" :
        codes[i+2] ? "Sliding" : "Sticking";
    },
  };
}
export type PerformanceFrame = ReturnType<ReturnType<typeof decodePrelude>["at"]>;

// The high nibble names the most heavily loaded string in C G D A order.
// Compare the native and display clocks at every common sample that has
// arrived, so a shifted export cannot silently contradict the traction probe.
export async function readEdges(bytes:ArrayBuffer, piece:ReturnType<typeof decodePrelude>) {
  if (!piece.edges || bytes.byteLength!==piece.count*16)throw new Error("Incomplete bow history");
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  if (Array.from(digest,x=>x.toString(16).padStart(2,"0")).join("")!==piece.edges)
    throw new Error("Ribbon belongs to another performance");
  const tags=new Uint8Array(bytes);
  for(let i=0;i<tags.length;i++){
    const tag=tags[i]!;
    if(tag && (tag<16 || tag>=80 || !(tag&15) || (tag&3)===3 || (tag&12)===12))
      throw new Error("Invalid bow edge state");
    if(i%16===0 && piece.here(i/16) && ((tag&15)!==piece.edgeStates(i/16) ||
        piece.bearing && tag>>4!==piece.bearingAt(i/16)))
      throw new Error("Ribbon and traction are out of step");
  }
  return tags;
}

export function scoreStrip(notes:Note[], jump:(n:number)=>void) {
  const bars = document.querySelector<HTMLSelectElement>("#bars")!;
  const pitch = document.getElementById("pitch")!, strip = document.getElementById("phrase")!;
  const prev = document.querySelector<HTMLButtonElement>("#prev-bar")!;
  const next = document.querySelector<HTMLButtonElement>("#next-bar")!;
  const measures = Array.from({length:91},(_,i)=>notes.filter(n=>n[4]===i+1));
  for (let i=1; i<=measures.length; i++) bars.add(new Option("Bar "+i,String(i)));
  const go = (index:number)=>jump(3*measures[index]![0]![0]);
  bars.onchange = ()=>go(bars.selectedIndex);
  prev.onclick = ()=>go(bars.selectedIndex-1);
  next.onclick = ()=>go(bars.selectedIndex+1);
  let showing = 0;
  return (state:PerformanceFrame,sample:number) => {
    const row = measures[state.bar-1]!;
    if (showing !== state.bar) {
      showing = state.bar;
      bars.value = String(showing);
      prev.disabled = showing === 1;
      next.disabled = showing === measures.length;
      const start = row[0]![0];
      const length = (measures[showing]?.[0]?.[0] ?? Math.max(...row.map(n=>n[1]))) - start;
      strip.replaceChildren(...row.map(([a,b,,m])=>{
        const mark=document.createElement("span");
        mark.style.left = (a-start)*100/length+"%";
        mark.style.bottom = (m-36)*2.65+"%";
        mark.style.width = "max(2px, calc("+((b-a)*100/length)+"% - 2px))";
        return mark;
      }));
    }
    pitch.textContent = state.label;
    row.forEach(([a,b],i)=>{
      strip.children[i]!.className = sample>=3*b ? "past" : sample>=3*a ? "now" : "";
    });
  };
}
