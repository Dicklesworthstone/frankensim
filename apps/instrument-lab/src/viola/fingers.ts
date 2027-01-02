// The newest finger borrows the bow. A controller can keep a key under a
// touch or a typing key. Its bend must change its own stop without taking
// over the shared bow, even when the controller changes strings.
export type Stop={string:number;stop:number};
type Key=Stop&{id:string;pitch:number};
export const OPEN=[48,55,62,69];
export const LIMIT=18;
export const supports=(note:number)=>note>=OPEN[0]! && note<=OPEN[3]!+LIMIT;
export function name(note:number){
  const k=Math.round(note);
  return ["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][k%12]!+(Math.floor(k/12)-1);
}
export function place(note:number,prefer?:number):Stop{
  const pitch=Math.min(87,Math.max(48,note));
  const allowed=(i:number)=>OPEN[i]!<=pitch&&pitch<=OPEN[i]!+LIMIT;
  const string=prefer!==undefined&&allowed(prefer)?prefer:[3,2,1,0].find(allowed)!;
  return {string,stop:pitch-OPEN[string]!};
}
export function fingers(send:(event:object)=>void,bow:(controller:boolean)=>object){
  const held=new Map<string,Key>();
  const top=()=>Array.from(held.values()).at(-1);
  const match=(id:string)=>id.startsWith("midi/");
  const control=()=>bow(match(top()?.id??""));
  function command(h:Key){
    return {type:"note",effort:1,string:h.string,stop:h.stop,solo:true,bow:bow(match(h.id))};
  }
  function press(id:string,k:Stop,pitch=OPEN[k.string]!+k.stop,again?:string){
    const old=top(),h={...k,id,pitch};
    if(again)held.delete(again);
    held.delete(id);
    held.set(id,h);
    send({...command(h),attack:true,restrike:!!again||pitch===old?.pitch});
  }
  function bend(id:string,k:Stop){
    const key=held.get(id);
    if(!key||key.string===k.string&&key.stop===k.stop)return;
    key.string=k.string;key.stop=k.stop;
    if(key===top())send({...command(key),slide:true,motion:true});
  }
  function lift(id:string,interrupted=false,releaseFrames=0){
    const previous=top();
    held.delete(id);
    if(previous?.id!==id)return;
    const next=top();
    send(next?{...command(next),restore:true,interrupted}:
      {type:"note",solo:true,string:previous.string,stop:0,effort:0,interrupted,releaseFrames});
  }
  return {press,bend,lift,top,control,held};
}

// The worklet splits blocks on the exact sample index of a note or rest.
// Durations come from the viola part. No recorded signal is sent to it.
export function study(events:[number,number,number,number][],serial:number){
  const notes=[];
  let end=events[0]?.[0]??0;
  for(const [a,b,string,stop] of events){
    if(a<end||b<=a)throw Error("Expected a single melodic phrase");
    if(a>end)notes.push({midi:0,frames:48*(a-end),string:0,stop:0});
    notes.push({midi:OPEN[string]!+stop,string,stop,frames:48*(b-a),solo:true,effort:1,attack:true});
    end=b;
  }
  return {type:"phrase",notes,serial};
}
