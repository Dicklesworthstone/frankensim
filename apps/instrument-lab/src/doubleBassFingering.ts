import type {Expression,Held} from "./live/monophonicMidi";

export const tuning=[28,35,40,45], last=83;
export type Technique={
  kind:number; pairs:boolean; glide:boolean; rate:number; bow:number;
  weight:number; station:number; vibrato:number; hz:number;
};
export type Stop=[lane:number,fret:number,effort:number];
type Candidate=[lane:number,fret:number];
type Demand={key:Held;at:number;gesture?:Expression};
const clamp=(x:number,a=0,b=1)=>Math.max(a,Math.min(b,x));
const home=[.028,.059,.084,.107],span=[.028,.018,.018,.016];
const position=(f:number)=>1.06*(1-2**(-f/12));
const reach=position(38)-home[3]!-span[3]!;

// Same pad centres, excursions and ordering as the recital. The
// mechanics still has to get the hand there and make the contact.
function playable(a:number,b:number){
  if(!a||!b)return true;
  const x=position(Math.min(a,b)),y=position(Math.max(a,b));
  if(y-x<.0005)return true;
  if(y-x<.007)return false;
  for(let i=0;i<3;i++)for(let j=i+1;j<4;j++){
    const lo=Math.max(0,x-home[i]!-span[i]!,y-home[j]!-span[j]!);
    const hi=Math.min(reach,x-home[i]!+span[i]!,y-home[j]!+span[j]!);
    if(lo<=hi)return true;
  }
  return false;
}

function aim(key:Held):Demand{
  const gesture=key.read?.();
  return {key,at:clamp(key.note+(gesture?.bend??0),tuning[0]!,last),gesture};
}
function choices(n:number,previous?:number):Candidate[]{
  const list:Candidate[]=[];
  tuning.forEach((open,i)=>{
    if(n>=open&&n-open<=38)list.push([i,n-open]);
  });
  // For a bend, stay on this wire as long as there is room. Below an
  // open string the hand must cross onto the next thicker wire.
  return list.sort(([i,a],[j,b])=>i===previous?-1:j===previous?1:a-b);
}
function effort(g?:Expression){
  return g?clamp((g.breath??g.velocity*127/128)*g.expression):.5;
}
function load(g?:Expression){
  return g?clamp((.68+.64*effort(g))*(1+.42*clamp(g.pressure))*(1-.35*clamp(g.soft)),.5,1.5):1;
}

type Plan={
  lead:Held; second?:Held; strings:Stop[]; kind:number; join:boolean; mask:number;
  station:number; draw:[number,number,number]; hz:number; rate:number; key:string;
};
export function plan(keys:Map<string,Held>,t:Technique,before?:Plan):Plan|undefined{
  const order=Array.from(keys.values()),lead=order.pop();
  if(!lead)return;
  const {at,gesture:g}=aim(lead);
  const trem=g?.tremolo;
  const kind=g?.legato?0:trem?5:t.kind;
  const lanes=choices(at,before?.lead===lead?before.strings[0]![0]:undefined);
  let goal=lanes[0]!,other:Stop|undefined,second:Held|undefined;
  // One tangent can bear on a neighbouring pair. If no pair fits,
  // hold earlier keys in reserve and follow the newest until its lift.
  if(t.pairs&&kind!==7){
    partners:for(const lower of order.reverse()){
      if(lead.note===lower.note)continue;
      const b=aim(lower);
      for(const a of lanes)for(const [i,s] of choices(b.at)){
        if(Math.abs(a[0]-i)!==1||!playable(a[1],s))continue;
        goal=a;second=lower;other=[i,s,load(b.gesture)];
        break partners;
      }
    }
  }
  const [lane,fret]=goal,strings:Stop[]=[[lane,fret,load(g)]];
  if(other)strings.push(other);
  const mask=strings.reduce((m,[i])=>m|1<<i,0);
  const ratio=2**(-Math.max(fret,other?.[1]??0)/12);
  const base=t.bow*(kind===7?1.78:1+.51*(1-ratio))*(other?1.19:1);
  const level=effort(g);
  const start=g&&g.breath===undefined?Math.min(.043,base)*clamp(g.expression):0;
  const speed=level<.5?start+2*level*(base-start):base*(.32+1.36*level);
  const vibrato=clamp(t.vibrato+(g?.modulation??0));
  const strong=kind===7?1:lane<2?.59:lane===3&&fret===0?.98:.69+.19*(1-ratio);
  const weight=clamp(strong*t.weight,.5,1.5);
  // The shorter stop limits both the arm and the return leg. Allow
  // 6 mm under the moving pad and 85 mm for the free span. The slider
  // denotes the distance on an open string, then scales with reach.
  const near=.014,open=.102,far=Math.min(open*Math.sqrt(ratio),1.06*ratio-.006-.085);
  const normal=near+(far-near)*clamp((t.station-near)/(open-near));
  const move=clamp(g?.timbre??0,-1,1);
  const station=clamp(normal+Math.abs(move)*((move>0?near:far)-normal),near,far);
  const rate=trem?5+8*clamp((127*trem-1)/126):t.rate;
  const key=[lead.note,second?.note].join("/");
  return {lead,second,strings,mask,kind,key,station,rate,hz:t.hz,join:kind===0,
    draw:[clamp(speed,0,.6),vibrato,weight]};
}

export function decision(p:Plan|undefined,before:Plan|undefined,technique:Technique,
                         pressed=false,release?:number,cancel=false){
  const lift=release===undefined?0:Math.round(1440*(1-clamp(release)));
  if(!p)return {type:"stroke",key:"",mask:0,strings:[],now:cancel,release:lift};
  const {lead,second,...action}=p;
  const held=before?.lead===lead&&before.second===second;
  const same=held&&before.mask===p.mask&&before.kind===p.kind;
  const moved=same&&p.strings.some(([i,f],j)=>i!==before.strings[j]![0]||f!==before.strings[j]![1]);
  const restore=!!before&&!pressed&&!held;
  const repeat=!!before&&pressed&&!same&&p.key===before.key;
  const slide=moved||(!repeat&&technique.glide&&!!before&&before.mask===p.mask&&!same&&p.kind!==7);
  return {...action,type:"stroke",slide,join:!!before&&p.kind!==7&&!repeat&&(slide||p.join),
    adjust:held&&!pressed,control:same&&!moved,restore,repeat,now:cancel&&restore,release:lift};
}
