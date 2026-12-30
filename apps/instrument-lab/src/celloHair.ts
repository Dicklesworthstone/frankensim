import { readEdges, type decodePrelude } from "./celloPrelude";
import { search } from "./arrivingParts";

type Piece = ReturnType<typeof decodePrelude>;
const states = ["Lift","Grip","Slip"];
const inks = ["#46545c","#6ddac1","#ffbf72"];

// Only the hair has native samples. Keep the rest of the studio on the
// preceding 3 kHz observation, with no interpolation across a release.
export function hairScope(seek:(probe:number)=>void, refresh:()=>void) {
  const root=document.getElementById("hair")!;
  const canvas=root.querySelector<HTMLCanvasElement>("#edges")!;
  const ctx=canvas.getContext("2d")!;
  const zoom=root.querySelector<HTMLButtonElement>("#magnify")!;
  const output=root.querySelector("#edge-state")!, clock=root.querySelector("#edge-clock")!;
  const back=root.querySelector<HTMLButtonElement>("#less-hair")!;
  const forward=root.querySelector<HTMLButtonElement>("#more-hair")!;
  const change=root.querySelector<HTMLButtonElement>("#change-hair")!;
  let late:(probe:number)=>Promise<unknown>|undefined=()=>undefined;
  let piece:Piece|undefined, tags:Uint8Array|undefined, probe=0, sub=0, first=0;
  let native=false, loading=false, failed=false;
  let generation=0;
  const stride=()=>native ? 16 : 1;
  const cursor=()=>probe*stride()+sub;
  const width=()=>native ? 192 : 72;
  const at=(i:number)=>native ? tags![i]! : piece!.edgeStates(i);
  const bearing=()=>native ? tags![cursor()]!>>4 : piece?.bearingAt(probe) ?? 0;
  // The strip keeps its last picture while a moment is not here yet, but its
  // buttons already count from there.
  function draw(sample:number,here=true) {
    if(!piece)return;
    if(sample!==probe)sub=0;
    probe=sample;
    const index=cursor(), n=width(), end=piece.count*stride();
    first=Math.max(0,Math.min(index-n/2,end-n));
    if(!here)return;
    const dpr=Math.min(2,devicePixelRatio);
    const w=Math.max(n,Math.round(canvas.clientWidth*dpr)), h=Math.round(canvas.clientHeight*dpr);
    if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h;}
    ctx.clearRect(0,0,w,h);
    const x=(i:number)=>Math.round((i-first)*w/n);
    for(let side=0;side<2;side++){
      const shift=side*2;
      for(let i=first;i<first+n;){
        const state=(at(i)>>shift)&3;
        let next=i+1;
        while(next<first+n && ((at(next)>>shift)&3)===state)next++;
        ctx.fillStyle=inks[state]!;
        ctx.fillRect(x(i),side*h/2+1,x(next)-x(i),h/2-2);
        i=next;
      }
    }
    ctx.fillStyle="#101617";
    ctx.fillRect(x(index),0,x(index+1)-x(index),h);
    ctx.fillStyle="white";
    ctx.fillRect(Math.floor((x(index)+x(index+1)-1)/2),0,Math.max(1,dpr),h);
    const tag=at(index), wire=bearing();
    const name=wire ? ["C","G","D",piece.tuning?.[3]===52 ? "E" : "A"][wire-1]+" · " : "";
    output.textContent=name+states[tag&3]+" / "+states[(tag>>2)&3];
    back.disabled=!index;
    forward.disabled=change.disabled=index===end-1;
    clock.textContent=loading ? "Loading native samples…" : failed ? "History unavailable · 3 kHz · retry 48 kHz" :
      native ? "4 ms · "+(index/48000).toFixed(6)+" s · "+sub+"/16 past probe" :
      "24 ms · 3 kHz · "+(index/3000).toFixed(4)+" s";
  }
  function move(i:number) {
    if(!piece)return;
    const step=stride();
    i=Math.min(piece.count*step-1,Math.max(0,i));
    probe=Math.floor(i/step);
    sub=i%step;
    seek(probe);
  }
  canvas.onclick=e=>{
    const rect=canvas.getBoundingClientRect();
    move(first+Math.min(width()-1,Math.floor((e.clientX-rect.left)*width()/rect.width)));
  };
  back.onclick=()=>move(cursor()-1);
  forward.onclick=()=>move(cursor()+1);
  change.onclick=async()=>{
    const owner=piece!, from=cursor(), step=stride(), end=owner.count*step;
    const still=()=>piece===owner && cursor()===from && stride()===step;
    await late(probe);
    if(!still() || late(probe))return;
    const tag=at(from);
    const i=await search(from+1,end,i=>at(i)!==tag,i=>i%step ? undefined : late(i/step),still);
    if(i!==undefined)move(i);
  };
  return {
    draw,
    tag:()=>{
      const wire=bearing();
      return wire ? wire<<4 | (at(cursor())&15) : undefined;
    },
    reset(){sub=0;},
    /** arriving: undefined for a probe that is here, else settles once it is. */
    attach(next:Piece|undefined,load:()=>Promise<ArrayBuffer>,arriving:typeof late){
      late=arriving;
      const token=++generation;
      piece=next;
      root.hidden=!next;
      tags=undefined;
      sub=0;
      failed=loading=native=zoom.disabled=false;
      zoom.hidden=!next?.edges;
      zoom.setAttribute("aria-pressed","false");
      zoom.onclick=async()=>{
        if(!next || loading)return;
        if(!tags){
          failed=false;
          loading=zoom.disabled=true;
          draw(probe);
          try {
            const bytes=await load();
            if(generation!==token)return;
            const decoded=await readEdges(bytes,next);
            if(generation!==token)return;
            tags=decoded;
          } catch {
            if(generation!==token)return;
            failed=true;
          }
          loading=zoom.disabled=false;
        }
        native=!!tags && !native;
        sub=0;
        zoom.setAttribute("aria-pressed",String(native));
        refresh();
      };
    },
  };
}
