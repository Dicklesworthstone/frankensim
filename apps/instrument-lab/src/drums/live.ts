// The set under the visitor's hands. Each piece is solved in its own worker while it is played; all of
// them pass through one gain, so their loudness against each other is the model's own.
import {createLiveMix,KitLane,type KitField,type KitReady,type LiveMix} from "../live/mix";
import {createLiveAudioContext} from "../live/liveAudio";
import {HIHAT_CLOSED_FORCE_N,HIHAT_TRANSITION_SECONDS} from "../live/hiHat";
import {LiveKitMidi} from "../live/kitMidi";
import {listenToMidi} from "../live/midiPorts";
import {stickFactor} from "../midi/drums";
import {RINGS,SPOKES,type DrumSet,type Piece} from "./set";
import {names} from "./plots";
import detail from "./liveDetail.json";
import kettleLow from "../../../../data/instruments/descriptions/drums/kettle-73cm-a2.tsv?raw";
import kettleHigh from "../../../../data/instruments/descriptions/drums/kettle-73cm-d3.tsv?raw";
import macho from "../../../../data/instruments/descriptions/drums/bongo-macho.tsv?raw";
import hembra from "../../../../data/instruments/descriptions/drums/bongo-hembra.tsv?raw";

type KitVoice="kick"|"snare"|"tom-12"|"tom-14"|"hihat"|"crash"|"ride";
type Vessel="kettle-low"|"kettle-high"|"bongo-macho"|"bongo-hembra";
type Voice=KitVoice|Vessel;
export type Station="kit"|"timpani"|"bongos";
export const stations:Record<Station,string>={kit:"Drum kit",timpani:"Timpani",bongos:"Bongos"};
const vessels:Record<Vessel,string>={"kettle-low":kettleLow,"kettle-high":kettleHigh,"bongo-macho":macho,"bongo-hembra":hembra};
/** What the player of the performances sets on a piece: the wires' load on their head [N/m], and the felt beater. */
const cards:Record<KitVoice,{strandLoadPerM?:number;striker?:readonly number[]}>={
  kick:{striker:[.12,1.35e10,2.5,.3,.03]},snare:{strandLoadPerM:.09},"tom-12":{},"tom-14":{},hihat:{},crash:{},ride:{},
};
/** Each piece's grid, clock and air for playing, with one stroke's measured distance from the full solution. */
export type Closeness={scale:number;clockHz:number;airReach:number|null;levelDb:number;cents:number;bandsDb:Record<string,number>;goodToHz:number|null};
export const closeness=(s:Station)=>cast(s).map(p=>({piece:p as Piece,...detail.pieces[p] as Closeness}));
const vessel=(v:Voice):v is Vessel=>v in vessels;
/** A place to play: fractions of the radius, and the speed of a firm stroke there [m/s]. */
export type Pad={key:string;label:string;piece:Voice;u:number;v:number;speed:number};
export const pads:Record<Station,Pad[]>={kit:[
  {key:"b",label:"Kick",piece:"kick",u:0,v:.02,speed:3},
  {key:"s",label:"Snare",piece:"snare",u:.18,v:.1,speed:4.5},
  {key:"d",label:"Snare, near the edge",piece:"snare",u:.72,v:-.1,speed:4},
  {key:"g",label:"Ghost note",piece:"snare",u:.3,v:-.2,speed:1.1},
  {key:"t",label:"Rack tom",piece:"tom-12",u:.3,v:.12,speed:3.5},
  {key:"f",label:"Floor tom",piece:"tom-14",u:.3,v:.12,speed:3.5},
  {key:"h",label:"Hi-hat",piece:"hihat",u:.85,v:0,speed:2.5},
  {key:"c",label:"Crash",piece:"crash",u:.85,v:0,speed:6},
  {key:"r",label:"Ride",piece:"ride",u:.6,v:0,speed:2.5},
  {key:"e",label:"Ride bell",piece:"ride",u:.12,v:0,speed:3},
],timpani:[
  {key:"a",label:"Kettle in A",piece:"kettle-low",u:.12,v:-.71,speed:1.6},
  {key:"d",label:"Kettle in D",piece:"kettle-high",u:.12,v:-.71,speed:1.6},
  {key:"s",label:"A, in the middle",piece:"kettle-low",u:0,v:0,speed:1.6},
  {key:"f",label:"D, in the middle",piece:"kettle-high",u:0,v:0,speed:1.6},
],bongos:[
  {key:"j",label:"Macho, at the edge",piece:"bongo-macho",u:.85,v:0,speed:3.8},
  {key:"k",label:"Macho, inside",piece:"bongo-macho",u:.2,v:.2,speed:1.2},
  {key:"f",label:"Hembra, at the edge",piece:"bongo-hembra",u:.85,v:0,speed:3.8},
  {key:"d",label:"Hembra, inside",piece:"bongo-hembra",u:.2,v:.2,speed:1.2},
]};
/** What the second limb does at each station: a foot on the hi-hat, or a hand resting on the heads [N]. */
export const second:Record<Station,{label:string;force:number;held:boolean}>={
  kit:{label:"Open the hi-hat",force:0,held:false},
  timpani:{label:"Hand on the heads",force:12,held:true},
  bongos:{label:"Hand on the heads",force:5,held:true},
};
/** On a pair of drums, neighbouring MIDI notes play one drum each: odd notes the low one. General MIDI's bongos (60 and 61)
 *  and the notes the kettledrums are tuned to (A and D, in any octave) fall where they belong. */
const deeper:Partial<Record<Station,Vessel>>={timpani:"kettle-low",bongos:"bongo-hembra"};
const cast=(s:Station)=>[...new Set(pads[s].map(p=>p.piece))];
const speeds=Object.fromEntries(Object.values(pads).flat().reverse().map(p=>[p.piece,p.speed])) as Record<Voice,number>;
/** Frames between a command and its sound: the worker's own lead. */
const AHEAD=1024;
/** How long the panel names a piece whose sound had a gap. */
const GAP_SHOWN_MS=8000;
type Lane={lane:KitLane;ready?:KitReady;field?:Float32Array;map?:Int32Array;peak:number;skipped:number;gap:number};
/** Pressures the vessels can be solved in, in atmospheres. */
export const airs=[.1,.2,.35,.5,.7,1,1.5,2,3,4];
export type Hit={piece:Piece;x:number;y:number;v:number;at:number};

export class LiveSet{
  private mix?:LiveMix;
  private context?:AudioContext;
  private master?:GainNode;
  private midi?:ReturnType<typeof listenToMidi>;
  private readonly lanes=new Map<Voice,Lane>();
  private closed=false;
  private pressed:number;
  private readonly voices:Voice[];
  /** The latest strokes, for the drawing. */
  readonly hits:Hit[]=[];
  readonly problems=new Map<Voice,string>();
  private takes=0;
  /** The first half second of the pressure of a piece's latest stroke [FS]. */
  heard?:(piece:Piece,pressure:Float32Array)=>void;
  /** `air` is the pressure [atm] of the gas in and around the vessels. */
  constructor(readonly station:Station,private readonly change:()=>void,private readonly draw:()=>void,private readonly say:(text:string)=>void,readonly air=1){
    this.voices=cast(station);this.pressed=station==="kit"?HIHAT_CLOSED_FORCE_N:0;
  }

  /** The second limb is away from its rest: hi-hat open, or a hand on the heads. */
  get away(){return this.station==="kit"?this.pressed<1:this.pressed>0;}
  get prepared(){return [...this.lanes.values()].filter(l=>l.ready).length;}
  get count(){return this.voices.length;}
  has(piece:Piece){return !!this.lanes.get(piece as Voice)?.ready;}

  /** Call from a gesture. Every piece plays as soon as it is built. */
  async start(volume:number){
    const c=this.context=createLiveAudioContext();
    const out=this.master=c.createGain();out.gain.value=volume;out.connect(c.destination);
    await c.resume();
    const mix=this.mix=await createLiveMix(c,out);
    if(this.closed){mix.dispose();return;}
    this.midi=listenToMidi(()=>{
      const player=new LiveKitMidi({
        // MIDI speaks of a separate snare without wires; this set keeps its wires on.
        strike:(piece,u,v,g)=>{const p:Voice=piece==="snare-off"?"snare":piece;this.strike(p,u,v,g*speeds[p]);},
        pedal:force=>{if(this.station==="kit")this.press(force);},
      });
      player.setChannel(null);
      const low=deeper[this.station];
      if(low)return{accept:m=>{
        if(m.kind!=="noteon"||!m.velocity)return;
        const p=pads[this.station].find(q=>(q.piece===low)===(m.key%2===1))!;
        this.strike(p.piece,p.u,p.v,p.speed*stickFactor(m.velocity));
      },reset:()=>{}};
      return{accept:m=>{if(m.kind==="noteon"||m.kind==="noteoff"||m.kind==="cc")player.receive(m,Math.ceil(c.currentTime*c.sampleRate));},reset:()=>player.reset()};
    },text=>this.say(text));
    await Promise.all(this.voices.map(async piece=>{
      const lane=new KitLane(mix,piece,{aheadFrames:AHEAD,fieldHz:45,bursts:false,
        scales:[detail.pieces[piece].scale],reduction:{slowestClockHz:detail.pieces[piece].clockHz,airReach:detail.pieces[piece].airReach??undefined},
        ...(vessel(piece)?{description:vessels[piece],...(this.air===1?{}:{gasRecord:`293.15 ${101325*this.air} 0`})}:{cards:cards[piece]}),
        ...(piece==="hihat"?{hihatPedal:{initialForceN:HIHAT_CLOSED_FORCE_N}}:{})});
      const l:Lane={lane,peak:.05,skipped:-1,gap:-1e9};this.lanes.set(piece,l);
      lane.onField=(f:KitField)=>{l.field=f.v;for(const x of f.v)l.peak=Math.max(l.peak,Math.abs(x));this.draw();};
      lane.onTake=(_,pressure)=>this.heard?.(piece,pressure);
      lane.onStats=s=>{
        if(s.asleep)l.field=undefined;
        // What counts is sound that was lost, not how fast the solver ran while others were still being built.
        if(l.skipped>=0&&s.skippedFrames>l.skipped){
          l.gap=performance.now();this.change();
          setTimeout(()=>{if(!this.closed)this.change();},GAP_SHOWN_MS+50);
        }
        l.skipped=s.skippedFrames;
      };
      lane.onFailure=e=>{l.ready=undefined;l.field=undefined;this.problems.set(piece,e.message);this.change();};
      try{
        const ready=await lane.ready;
        if(this.closed)return;
        l.ready=ready;l.map=nearest(ready);
        if(vessel(piece)?this.pressed>0:piece==="hihat"&&this.pressed!==HIHAT_CLOSED_FORCE_N)this.press(this.pressed);
      }catch(e){if(!this.closed)this.problems.set(piece,e instanceof Error?e.message:String(e));}
      if(!this.closed)this.change();
    }));
  }
  /** A stroke at (u, v), in fractions of the radius. */
  strike(piece:Piece,u:number,v:number,speed:number){
    const l=this.lanes.get(piece as Voice),r=l?.ready;
    if(!l||!r)return false;
    // A phone call or another program can stop the sound; the next stroke brings it back.
    if(this.context?.state!=="running")void this.context?.resume().catch(()=>{});
    const x=u*r.radius,y=v*r.radius;
    l.lane.strike(x,y,speed,undefined,++this.takes);
    this.hits.push({piece,x,y,v:speed,at:performance.now()});if(this.hits.length>8)this.hits.shift();
    this.change();
    return true;
  }
  firm(piece:Piece){return speeds[piece as Voice]??3;}
  /** The foot's pull on the hi-hat rod, or the weight of a hand laid on every head [N]. */
  press(force:number){
    this.pressed=force;
    for(const [piece,l] of this.lanes)
      if(l.ready&&(piece==="hihat"||vessel(piece)))l.lane.pedal(force,vessel(piece)?.015:HIHAT_TRANSITION_SECONDS);
    this.change();
  }
  toggle(){const s=second[this.station];this.press(this.away?(this.station==="kit"?HIHAT_CLOSED_FORCE_N:0):s.force);}
  set volume(v:number){this.master?.gain.setTargetAtTime(v,this.context!.currentTime,.02);}
  /** Pieces whose sound has just had gaps, because this computer solves them more slowly than they sound. */
  get slow(){const now=performance.now();return [...this.lanes].filter(([,l])=>l.ready&&now-l.gap<GAP_SHOWN_MS).map(([p])=>names[p]);}
  dress(set:DrumSet){
    for(const [piece,l] of this.lanes){
      if(!l.map)continue;
      const field=l.field,map=l.map;
      set.faces[piece].colour(field?Float32Array.from(map,i=>field[i]!):null,2/l.peak);
    }
    if(this.station==="kit")set.openHat(this.away?.022:.002);
  }
  get moving(){return performance.now()-(this.hits[this.hits.length-1]?.at??-1e9)<250||[...this.lanes.values()].some(l=>l.field);}
  dispose(){
    this.closed=true;this.midi?.dispose();
    for(const l of this.lanes.values())l.lane.dispose();
    this.mix?.dispose();void this.context?.close();
  }
}

/** The solver's node nearest to each point of the drawn surface. */
function nearest(r:KitReady){
  const inner=/^(hihat|crash|ride)/.test(r.info.piece)?.0065:0,count=RINGS*SPOKES+(inner?0:1),out=new Int32Array(count),cells=new Map<number,number>();
  const key=(x:number,y:number)=>Math.round(x/r.h)*4096+Math.round(y/r.h);
  for(let i=0;i<r.xy.length/2;i++)cells.set(key(r.xy[2*i]!,r.xy[2*i+1]!),i);
  for(let k=0;k<count;k++){
    const j=Math.floor(k/SPOKES),a=2*Math.PI*(k%SPOKES)/SPOKES;
    const rho=k===RINGS*SPOKES?0:inner?inner+(r.radius-inner)*j/(RINGS-1):r.radius*(j+1)/RINGS,x=rho*Math.cos(a),y=rho*Math.sin(a);
    let best=cells.get(key(x,y))??-1;
    if(best<0){
      let d=Infinity;
      for(let i=0;i<r.xy.length/2;i++){const q=(r.xy[2*i]!-x)**2+(r.xy[2*i+1]!-y)**2;if(q<d){d=q;best=i;}}
    }
    out[k]=best;
  }
  return out;
}
