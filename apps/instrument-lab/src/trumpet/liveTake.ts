// The last seconds of live playing, kept so that the views read them exactly as they read a solved take (take.ts).
// Every number here came out of the running engine (liveWind.ts). Between two of them the curves are joined smoothly.
import type {Bore} from "./model";
import {PAST,PICTURE,PROBES,RATE,SNAP,STILL,DRIVES,LIMBS} from "./livePlayer.ts";
import type {Seen} from "./liveWind";
import {BODY,TIP,type Note,type Source,type Take,type Vibration} from "./take.ts";

/** Seconds that stay, a whole number of pictures. */
export const KEPT=6;
// Slow curves of the body reach `PAST` seconds back from any frame that stays.
const FRAMES=RATE*KEPT,SNAPS=FRAMES/SNAP,PICTURES=Math.ceil((FRAMES+PAST*RATE)/PICTURE)+2;
/** Lips slower than this are at rest: a vibration of the lowest note is 292 frames long. */
const SLOWEST=420;
/** Where the engine keeps what `TIP` names. */
const PROBE:number[]=[];
PROBE[TIP.mouth]=2;PROBE[TIP.cup]=1;PROBE[TIP.out]=3;PROBE[TIP.gap]=4;PROBE[TIP.jet]=5;PROBE[TIP.bell]=0;

/** The engine's nodes to look at, with the names and places the views know: at most about 140, spread evenly over every duct. */
export function placesOf(bore:Bore,ranges:ArrayLike<number>):{nodes:Uint32Array;places:Take["places"]}{
  // Built in this order: the lungs, the airway, the pocket behind the lips, the chain's ducts, then the loops in the order the air
  // meets them, each with the passages of its piston behind it.
  const loop=3+bore.parts.length,each=(ranges.length/2-loop)/bore.loops.length;
  const range=(i:number)=>[ranges[2*i]!,ranges[2*i+1]!] as const,nodes:number[]=[],places:Take["places"]=[];
  const add=(part:string,[from,to]:readonly[number,number],[a,b]:readonly[number,number],apart:number)=>{
    const cells=to-from-1,count=Math.max(1,Math.min(cells,Math.ceil((b-a)/apart)));
    for(let k=0;k<=count;k++){const n=Math.round(cells*k/count);nodes.push(from+n);places.push([part,a+(b-a)*n/cells]);}
  };
  const ends=(s:readonly(readonly[number,number])[])=>[s[0]![0],s.at(-1)![0]] as const;
  bore.parts.forEach((st,i)=>add("chain",range(3+i),ends(st),14));
  [2,1,0].forEach((valve,i)=>add("loop"+(valve+1),range(loop+each*i),ends(bore.loops[valve]!),[16,8,24][valve]!));
  add("tract",range(1),ends(bore.tract),33);
  return{nodes:Uint32Array.from(nodes),places};
}

export class LiveTake implements Source{
  revision=0;
  readonly take:Take;
  private readonly wide:number;private readonly walls:number;private readonly notes:Note[]=[];
  private readonly probes=new Float32Array(FRAMES*PROBES);private readonly air:Int16Array;
  private readonly limbs=new Float32Array(PICTURES*LIMBS);private readonly drives=new Float32Array(PICTURES*DRIVES);
  /** Engine frames held: from `first` up to, not including, `end`. And the pictures of the body, each made at its last frame. */
  private first=0;end=0;private made=0;private from=0;
  private waiting:Seen[]|undefined;
  /** `walls`: how many of the bell's shapes, from the lowest up, the engine solves. The others stay at rest. */
  constructor(places:Take["places"],like:Take,walls:number){
    this.walls=walls;this.wide=places.length+walls;this.air=new Int16Array(SNAPS*this.wide);
    this.take={...like,id:"live",seconds:KEPT,places,reach:places.map(()=>1),score:this.notes};
  }

  /** The earliest frame that has a vibration before it to show. */
  get oldest(){return Math.max(0,Math.min(this.end-1,this.first+4*SLOWEST));}

  /** A note that sounds from engine frame `at` until the next one or `stop`. */
  note(name:string,at:number){this.stop(at);this.notes.push([at/RATE,Infinity,name,"T"]);if(this.notes.length>64)this.notes.shift();}
  stop(at:number){const last=this.notes.at(-1);if(last&&last[1]===Infinity)this.notes[this.notes.length-1]=[last[0],at/RATE,last[2],last[3]];}

  /** While the picture is held still nothing may push out what it shows. The newest pictures wait, as many as a view needs to see that
   *  nothing vibrates: an engine that has gone to sleep meanwhile sends no more. */
  hold(){this.waiting??=[];}
  go(){const seen=this.waiting;this.waiting=undefined;seen?.forEach(s=>this.add(s));}

  add(seen:Seen){
    if(this.waiting){if(this.waiting.push(seen)*PICTURE>STILL)this.waiting.shift();return;}
    const {frame,probes,air,body,drive}=seen;
    if(frame!==this.end||air.length!==PICTURE/SNAP*this.wide){this.first=frame;this.from=this.made;}
    if(air.length!==PICTURE/SNAP*this.wide){this.end=frame+PICTURE;this.first=this.end;return;}
    // The engine works in blocks that divide the shelf, so a picture may run over its end by a block.
    const half=PICTURE/2;
    for(let b=0;b<PICTURE;b+=half){
      this.probes.set(probes.subarray(b*PROBES,(b+half)*PROBES),(frame+b)%FRAMES*PROBES);
      this.air.set(air.subarray(b/SNAP*this.wide,(b+half)/SNAP*this.wide),(frame+b)%FRAMES/SNAP*this.wide);
    }
    this.end=frame+PICTURE;this.first=Math.max(this.first,this.end-FRAMES);
    const row=this.made++%PICTURES;this.limbs.set(body,row*LIMBS);this.drives.set(drive,row*DRIVES);
    // The engine counts the pistons as the air meets them, from the third valve; the views count the fingers from the index.
    for(let i=0,a=BODY.finger,n=(LIMBS-a)/3;i<3;i++)this.limbs.set(body.subarray(a+i*n,a+(i+1)*n),row*LIMBS+a+(2-i)*n);
    this.from=Math.max(this.from,this.made-PICTURES+1);
    this.revision++;
  }

  want(){}wantBody(){}

  /** Rows made once in a picture, joined linearly at a frame. */
  private joined(rows:Float32Array,width:number,frame:number,out:Float32Array<ArrayBuffer>){
    if(this.made<=this.from)return;
    const last=this.made-1,x=Math.max(this.from,Math.min(last,last-(this.end-1-frame)/PICTURE)),a=Math.floor(x),b=Math.min(last,a+1),u=x-a;
    for(let k=0;k<width;k++)out[k]=rows[a%PICTURES*width+k]!*(1-u)+rows[b%PICTURES*width+k]!*u;
    return out;
  }
  controls(frame:number,out=new Float32Array(DRIVES)){return this.joined(this.drives,DRIVES,frame,out);}
  body(frame:number,out=new Float32Array(LIMBS)){return this.joined(this.limbs,LIMBS,frame,out);}
  /** One column of the body from `from` to `to` seconds. Outside what is kept it holds its first and last value. */
  bodyTrace(k:number,from:number,to:number,count=240){
    if(this.made<=this.from)return;
    const last=this.made-1,out=new Float32Array(count);
    for(let i=0;i<count;i++){
      const x=Math.max(this.from,Math.min(last,last-(this.end-1-(from+(to-from)*i/(count-1))*RATE)/PICTURE)),a=Math.floor(x),b=Math.min(last,a+1),u=x-a;
      out[i]=this.limbs[a%PICTURES*LIMBS+k]!*(1-u)+this.limbs[b%PICTURES*LIMBS+k]!*u;
    }
    return out;
  }
  bodyEdge():number|undefined{return;}

  private at(frame:number,probe:number){return this.probes[(frame%FRAMES)*PROBES+probe]!;}
  /** One quantity at the lips over `count` frames ending at `end`. */
  history(field:number,end:number,count:number,out=new Float32Array(count)):Float32Array|undefined{
    end=Math.floor(end);if(end-count+1<this.first||end>=this.end)return;
    for(let j=0;j<count;j++)out[j]=this.at(end-count+1+j,PROBE[field]!);
    return out;
  }

  /** The last whole vibration before a frame, found where the lips open. */
  vibration(frame:number):Vibration|undefined{
    const now=Math.min(Math.floor(frame),this.end-1),back=now-4*SLOWEST;
    if(back<this.first)return;
    const gap=PROBE[TIP.gap]!,openings:number[]=[];
    let hi=-1e9,lo=1e9;
    for(let j=now-SLOWEST;j<=now;j++){const g=this.at(j,gap);hi=Math.max(hi,g);lo=Math.min(lo,g);}
    // Up to four vibrations share their length, which steadies the pitch that is shown.
    if(hi-lo>.03)for(let j=now,mid=.5*(hi+lo);j>back&&openings.length<5;j--){
      const a=this.at(j-1,gap),b=this.at(j,gap);
      if(a<mid&&b>=mid&&(!openings.length||openings.at(-1)!-j>40)){
        if(openings.length&&openings.at(-1)!-j>SLOWEST)break;
        openings.push(j-1+(mid-a)/(b-a));
      }
    }
    const alive=openings.length>1,period=alive?(openings[0]!-openings.at(-1)!)/(openings.length-1):SLOWEST,start=(alive?openings[0]!:now)-period;
    const w=this.wide,places=this.take.places.length,air=this.air;
    let peak=1;
    for(let s=Math.ceil(start/SNAP);s*SNAP<=start+period;s++)for(let k=0;k<places;k++)peak=Math.max(peak,Math.abs(air[s%SNAPS*w+k]!));
    const seen=(phase:number,k:number)=>{
      // A note of the pressure is made at the end of its frames.
      const x=(start+(phase-Math.floor(phase))*period+1)/SNAP-1,i=Math.floor(x),u=x-i,q=(j:number)=>air[(i+j)%SNAPS*w+k]!,a=q(-1),b=q(0),c=q(1),d=(i+3)*SNAP<=this.end?q(2):q(1);
      return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)));
    };
    return{start,period,peak,air:seen,bell:(phase,m)=>m<this.walls?seen(phase,places+m)/1000:0,tip:(phase,field)=>{
      const x=start+(phase-Math.floor(phase))*period,i=Math.floor(x),u=x-i,p=PROBE[field]!;return this.at(i,p)*(1-u)+this.at(Math.min(now,i+1),p)*u;
    }};
  }
}
