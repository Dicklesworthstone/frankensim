// The set under the visitor's hands. Each piece is solved in its own worker while it is played; all of
// them pass through one gain per set, so their loudness against each other is the model's own.
import {createLiveMix,KitLane,type KitBurst,type KitField,type KitReady,type KitScoreEvent,type LiveMix} from "../live/mix";
import {createLiveAudioContext,LIVE_BASE_URL} from "../live/liveAudio";
import {HIHAT_CLOSED_FORCE_N,HIHAT_TRANSITION_SECONDS} from "../live/hiHat";
import {midiPermission} from "../live/midiInput";
import {listenToMidi} from "../live/midiPorts";
import {Bearing,bongoStriker,bongoStrikers,driveOf,effort,fingerPair,flankingPads,goingHome,hasHeads,headTensions,heardFromAbove,holdLoad,kettleRange,kitSettings,nearRide,restPosition,secondPad,steadyLimit,strayed,strainerOf,StrokeClock,technique,threeFingers,fingersOnly,wristSeconds,type Attack,type Contact,type Damping,type Drum,type Kettle,type Limb,type Station,type Vessel,type Voice} from "./technique";
import {prepare,type Launch} from "../anatomy/impactDrive";
import {RINGS,SPOKES,type DrumSet,type Piece} from "./set";
import {surfaceMap} from "./surface";
import {watched} from "./trace";
import {running} from "./transport";
import {names} from "./plots";
import detail from "./liveDetail.json";
import sessionKit from "../../../../data/instruments/descriptions/drums/session-kit.tsv?raw";
import sessionGold from "../../../../data/instruments/descriptions/drums/session-kit.gold-14k.tsv?raw";
import kettleLow from "../../../../data/instruments/descriptions/drums/kettle-73cm-a2.tsv?raw";
import kettleHigh from "../../../../data/instruments/descriptions/drums/kettle-73cm-d3.tsv?raw";
import macho from "../../../../data/instruments/descriptions/drums/bongo-macho.tsv?raw";
import hembra from "../../../../data/instruments/descriptions/drums/bongo-hembra.tsv?raw";
import goldLow from "../../../../data/instruments/descriptions/drums/kettle-73cm-a2.gold-14k.tsv?raw";
import goldHigh from "../../../../data/instruments/descriptions/drums/kettle-73cm-d3.gold-14k.tsv?raw";
import goldMacho from "../../../../data/instruments/descriptions/drums/bongo-macho.gold-14k.tsv?raw";
import goldHembra from "../../../../data/instruments/descriptions/drums/bongo-hembra.gold-14k.tsv?raw";

type KitVoice=Exclude<Voice,Vessel>;
export type {Station};
export const stations:Record<Station,string>={kit:"Drum kit",timpani:"Timpani",bongos:"Bongos"};
/** Times the kit's listening level. A firm kick peaks at 14 Pa, a firm kettle stroke at 1 to 4 and an open bongo
 * stroke at 1.6. At one level for all, the two quiet sets would sit 30 dB below full scale. Their hardest single
 * strokes stay below half of it. */
export const levels:Record<Station,number>={kit:1,timpani:5,bongos:15};
const vessels:Record<Vessel,string>={"kettle-low":threeFingers(kettleLow),"kettle-high":threeFingers(kettleHigh),"bongo-macho":macho,"bongo-hembra":hembra};
const goldVessels:Record<Vessel,string>={"kettle-low":threeFingers(goldLow),"kettle-high":threeFingers(goldHigh),"bongo-macho":goldMacho,"bongo-hembra":goldHembra};
const tuning=(decks:typeof vessels)=>kettleRange(decks["kettle-low"],decks["kettle-high"]);
const plasticRange=tuning(vessels),goldRange=tuning(goldVessels);
const kettle=(p:Piece):p is Kettle=>p==="kettle-low"||p==="kettle-high";
// A physical location stays the same when pressure or tension changes the note.
export const liveNames={...names,"kettle-low":"Left kettle","kettle-high":"Right kettle"};
const rests=(decks:typeof vessels)=>Object.fromEntries(Object.entries(decks).map(([piece,deck])=>[piece,restPosition(deck)])) as Record<Vessel,ReturnType<typeof restPosition>>;
export const padPlace=rests(vessels),goldPadPlace=rests(goldVessels);
/** The cards rest the whole hand on a bongo. A visitor can compare it with a thumb, or with two fingers. */
function lighter(decks:typeof vessels){
  const cards={...decks,"bongo-macho":fingersOnly(decks["bongo-macho"],true),"bongo-hembra":fingersOnly(decks["bongo-hembra"],false)};
  return {cards,places:rests(cards)};
}
const fingers=lighter(vessels),goldFingers=lighter(goldVessels);
/** About as far below a firm open stroke as in the performance of the martillo, 4 dB. */
const thumb:Attack={piece:"bongo-macho",u:padPlace["bongo-macho"].u,v:padPlace["bongo-macho"].v,speed:1.4,limb:"thumb"};
/** What the player of the performances sets on each piece, in film and bronze or in gold. */
const kits={film:kitSettings(sessionKit),gold:kitSettings(sessionKit,sessionGold)};
/** The pull on each snare wire [N]. The dial runs over three of the pulls rehearsed for the performance: 3, 5 and 8 N. */
export const strainer={min:3,max:8,...strainerOf(kits.film)};
/** What a coarse grid needs or leaves out beside its clock and its air. */
type Extras={shortWaves?:readonly number[];without?:readonly string[];contactAccuracy?:number;heldClockHz?:number};
type Row={scale:number;clockHz:number;airReach:number|null}&Extras;
/** A piece's row, or the lighter one that plays until the full one is built, and for good under Faster cymbals. */
const rowOf=(p:Piece,light:boolean):Row=>{
  const full=detail.pieces[p] as Row&{light?:Row&{fullRunsAt:number}};
  return light&&full.light||full;
};
const hasLight=(p:Piece)=>"light" in detail.pieces[p];
/** How many times faster than its own sound a full model must run on this device before it may take over. On a Mac
 * kept busy by other work, a ride measured at 2.0 to 2.7 lost under 0.5% of its sound, one at 1.6 lost 0.8% and one at 1.4 1.8%. */
const TAKES_OVER_AT=2;
/** Each piece's grid, clock and air for playing, with one stroke's measured distance from the full solution. */
export type Closeness={scale:number;clockHz:number;airReach:number|null;levelDb:number;cents:number;bandsDb:Record<string,number>;goodToHz:number|null};
export const closeness=(s:Station)=>cast(s).map(p=>({piece:p as Piece,...detail.pieces[p] as Closeness}));
const vessel=(v:Voice):v is Vessel=>v in vessels;
const hatOrRide=(p:string)=>p==="hihat"||p==="ride";
// The same spatial refinement for an isolated strike and a passage.
// Keep the snare's wire settling and enclosed air small enough for one browser.
/** What a finer grid still leaves out. The hi-hat keeps the live number of places where its rims can meet: with the
 * performance's 150 a comparison would take minutes. */
const finerReduction=(p:Piece|"snare-off",shortWaves?:readonly number[])=>p==="hihat"?{slowestClockHz:48000,airReach:undefined,without:(detail.pieces.hihat as Extras).without??[]}:
  heldBeside(p,shortWaves)?{slowestClockHz:48000,airReach:undefined,shortWaves}:undefined;
/** Short waves from a grid finer than the comparison's own, which it therefore cannot carry itself. */
const heldBeside=(p:Piece|"snare-off",shortWaves?:readonly number[])=>shortWaves&&shortWaves[0]!<finerGrid(p)?shortWaves:undefined;
const finerGrid=(p:Piece|"snare-off")=>p==="snare"||p==="snare-off"?4:vessel(p)?1.2:p.startsWith("tom-")?1.4:2;
/** A place to play: fractions of the radius, and the speed of a firm stroke there [m/s]. */
export type Pad=Attack & {key:string;label:string};
export const pads:Record<Station,Pad[]>={kit:[
  {key:"b",label:"Kick",piece:"kick",u:0,v:.02,speed:3},
  {key:"s",label:"Snare",piece:"snare",u:.18,v:.1,speed:4.5},
  {key:"d",label:"Snare, near the edge",piece:"snare",u:.72,v:-.1,speed:4},
  {key:"g",label:"Ghost note",piece:"snare",u:.3,v:-.2,speed:1.1},
  {key:"t",label:"Rack tom",piece:"tom-12",u:.3,v:.12,speed:3.5},
  {key:"f",label:"Floor tom",piece:"tom-14",u:.3,v:.12,speed:3.5},
  {key:"h",label:"Hi-hat",piece:"hihat",u:.85,v:0,speed:2.5},
  {key:"c",label:"Crash",piece:"crash",u:.85,v:0,speed:6},
  {key:"x",label:"Splash",piece:"splash",u:.9,v:.05,speed:4},
  {key:"r",label:"Ride",piece:"ride",...nearRide,speed:2.5},
  {key:"e",label:"Ride bell",piece:"ride",u:.12,v:0,speed:3},
],timpani:[
  {key:"a",label:"Left kettle",piece:"kettle-low",u:.12,v:-.71,speed:1.6},
  {key:"d",label:"Right kettle",piece:"kettle-high",u:.12,v:-.71,speed:1.6},
  {key:"s",label:"Left, in the middle",piece:"kettle-low",u:0,v:0,speed:1.6},
  {key:"f",label:"Right, in the middle",piece:"kettle-high",u:0,v:0,speed:1.6},
],bongos:[
  {key:"j",label:"Macho, at the edge",piece:"bongo-macho",u:.85,v:0,speed:3.8},
  {key:"k",label:"Macho, inside",piece:"bongo-macho",u:.2,v:.2,speed:1.2},
  {key:"a",label:"Thumb",...thumb},
  {key:"s",label:"Fingertips",piece:"bongo-macho",...fingerPair},
  {key:"f",label:"Hembra, open",piece:"bongo-hembra",u:.5,v:0,speed:2.4},
  {key:"d",label:"Hembra, inside",piece:"bongo-hembra",u:.2,v:.2,speed:1.2},
]};
/** What the second limb does at each station: a foot on the hi-hat, or a hand resting on the heads [N]. */
export const second:Record<Station,{label:string;force:number;held:boolean}>={
  kit:{label:"Open the hi-hat",force:0,held:false},
  timpani:{label:"Hand on the heads",force:steadyLimit,held:true},
  bongos:{label:"Hand on the heads",force:steadyLimit,held:true},
};
const cast=(s:Station)=>[...new Set(pads[s].map(p=>p.piece))];
const speeds=Object.fromEntries(Object.values(pads).flat().reverse().map(p=>[p.piece,p.speed])) as Record<Voice,number>;
/** Normal render lead and the most extra lead we allow a slow device.
 * All pieces share it so a chord stays together. */
const AHEAD=1024;
const MAX_AHEAD=2048;
/** What has not come by then does not come: a line can die without a word, and nothing else would say so. */
function within<T>(ms:number,coming:Promise<T>){
  let timer=0;
  return Promise.race([coming,new Promise<never>((_,refuse)=>{
    timer=window.setTimeout(()=>refuse(Error("The drums did not arrive. Look at the connection and try again.")),ms);
  })]).finally(()=>clearTimeout(timer));
}
/** How long the panel names a piece whose sound had a gap. */
const GAP_SHOWN_MS=8000;
// Share the compiled code across stations and rebuilds. Each worker still
// instantiates its own memory and solves its own piece from rest.
let engine:Promise<WebAssembly.Module|undefined>|undefined;
function kitEngine(){
  let quiet=false;
  return engine??=WebAssembly.compileStreaming(watched(`${LIVE_BASE_URL}/kit/engine_bg.wasm`,{},()=>{quiet=true;}))
    .then(module=>structuredClone(module))
    .catch(()=>{
      engine=undefined;
      if(quiet)throw Error("The connection went quiet before the drums had arrived. Try again.");
      return undefined; // worker fetch on older hosts or a wrong MIME type
    });
}
function picture(grid:Parameters<typeof surfaceMap>[0],inner:number,facing=1){
  const map=surfaceMap(grid,inner,RINGS,SPOKES);
  return {map,facing,travel:new Float32Array(map.length),velocity:new Float32Array(map.length)};
}
type Lane={lane:KitLane;
  /** What the mixer calls it, and whether it is the piece's lighter model. */
  name:string;light:boolean;
  /** A lighter model that has been relieved keeps its lane at least until this frame. */
  until?:number;ready?:KitReady;field?:KitField;pending:KitField[];asleep:boolean;rate?:number;
  upper?:ReturnType<typeof picture>;lower?:ReturnType<typeof picture>;peak:number;missed:number;gap:number;clear?:boolean};
/** Pressures the vessels can be solved in, in atmospheres. */
export const airs=[.1,.2,.35,.5,.7,1,1.5,2,3,4];
/** Dry air at the given pressure [atm], or pure helium at one atmosphere. */
export type Atmosphere=number|"helium";
export type Impact={grid:KitReady;burst:KitBurst};
export type GridStrike={samples:Float32Array;points:number;rate:number;peak:number};
/** `known`: the frame that sounded when the stroke was decided. */
export type Hit={piece:Piece;x:number;y:number;v:number;frame:number;known:number;repeat:boolean;limb:Limb;launch:Launch;peakN?:number;command:Contact;striker?:keyof typeof bongoStrikers;
  others?:{piece:Piece;x:number;y:number;v:number;t:number;frame:number}[]};

export class LiveSet{
  private mix?:LiveMix;
  private compiled?:WebAssembly.Module;
  /** End the comparison on show: any, or only one of this piece. */
  clearTrial?:(piece?:Piece)=>void;
  stopGrid?:()=>void;
  clearPhrase?:()=>void;
  private replayStart=0;
  private restoredPedal=-1;
  private context?:AudioContext;
  private master?:GainNode;
  private monitor?:GainNode;
  private stopReplay?:()=>void;
  private midi?:{target:{set:LiveSet;text:string};ports:ReturnType<typeof listenToMidi>};
  private readonly controllers=new Map<string,ReturnType<ReturnType<typeof technique>["input"]>>();
  private permission=0;
  authorized=false;
  private timer=0;
  private ahead=AHEAD;
  private clock=new StrokeClock();
  private gapTimer=0;
  private aheadTimer=0;
  private settleTimer=0;
  /** The look-ahead asked for, and the least this device has needed while nothing was being built. */
  private wanted=AHEAD;
  private least=AHEAD;
  private building=0;
  private struck=-1e9;
  private stalled?:()=>void;
  private scoring=new Set<Voice>();
  private readonly player:ReturnType<typeof technique>;
  private readonly forces=new Map<Voice,Bearing>();
  private readonly wrists=new Map<Voice,Bearing>();
  private readonly lanes=new Map<Voice,Lane>();
  /** Full models still being built, and lighter ones that still ring after theirs took over. */
  private readonly coming=new Map<Voice,KitLane>();
  private readonly leaving=new Map<Voice,Lane>();
  /** Pieces whose lighter model stays because this device is not fast enough for the full one. */
  private readonly stayed=new Set<Voice>();
  private coarse=false;
  private fullRate={snare:false,cymbals:false};
  private closed=false;
  private pressed:number;
  private sweep=false;
  private palm=true;
  private over=false;
  private readonly voices:Voice[];
  /** The latest strokes, for the drawing. */
  readonly hits:Hit[]=[];
  readonly problems=new Map<Voice,string>();
  /** The first half second of the pressure of a piece's latest stroke [FS]. */
  heard?:(hit:Hit,pressure:Float32Array,load:number|undefined,impact?:Impact)=>void;
  constructor(readonly station:Station,private readonly change:()=>void,private readonly draw:()=>void,private readonly say:(text:string)=>void,readonly atmosphere:Atmosphere=1,readonly gold=false){
    if(atmosphere==="helium"&&station!=="timpani")throw new Error("Only the kettles can run in helium at this time step.");
    this.voices=cast(station);this.pressed=station==="kit"?HIHAT_CLOSED_FORCE_N:0;
    this.player=technique(station,{
      available:p=>!this.closed&&this.has(p),firm:p=>this.firm(p),thumb,clock:t=>this.frame(t),
      launch:h=>this.launch(h),load:(p,n,s,f)=>this.load(p,n,s,f),show:say,
    });
  }
  get panel(){return this.player.panel;}
  get canSpread(){return this.station==="bongos"&&this.voices.every(p=>this.lanes.get(p)?.ready?.strikers?.includes("tip"));}
  get three(){return this.sweep;}
  get wholeHand(){return this.palm;}
  set wholeHand(on:boolean){
    if(this.closed||this.station!=="bongos"||this.palm===on)return;
    this.palm=on;
    this.rebuild(this.voices);
  }
  /** Whether each drum is heard from straight above its head instead of from in front. */
  get above(){return this.over;}
  set above(on:boolean){
    if(this.closed||this.station==="kit"||this.over===on)return;
    this.over=on;
    this.rebuild(this.voices);
  }
  get handPlaces(){return this.palm?this.gold?goldPadPlace:padPlace:(this.gold?goldFingers:fingers).places;}
  toggleSweep(){
    if(!this.canSpread)return;
    this.sweep=!this.sweep;
    this.schedule();
    this.change();
  }
  get canCast(){return this.gold||[...this.lanes.values()].some(l=>l.ready?.canCast);}
  get canTune(){return [...this.lanes.values()].some(l=>l.ready?.canTune);}
  private pulls=new Map<Drum,readonly [number,number]>();
  dials(p:Drum){return this.pulls.get(p)??[100,100] as const;}
  tensions(p:Piece,values?:readonly [number,number]){return hasHeads(p)?headTensions(this.gold?kits.gold:kits.film,p,values??this.dials(p)):undefined;}
  tuneHeads(p:Drum,batter:number,other:number){
    const [a,b]=this.dials(p);
    if(this.closed||this.station!=="kit"||a===batter&&b===other)return;
    const values=[batter,other] as const;
    this.tensions(p,values);
    if(batter===100&&other===100)this.pulls.delete(p);
    else this.pulls.set(p,values);
    this.rebuild([p]);
  }
  get lowerHat(){return !!this.lanes.get("hihat")?.lower;}
  get wireRows(){return this.lanes.get("snare")?.ready?.wireRows??0;}
  private preload=strainer.initial;
  /** The strainer's pull on each strand. Its pressure on the head follows from it. */
  get wirePull(){return this.panel.wires?this.preload:0;}
  get wireSetting(){return this.preload;}
  set wirePull(n:number){
    if(this.closed||this.station!=="kit"||!this.panel.wires||this.preload===n)return;
    if(!(n>=strainer.min&&n<=strainer.max))throw Error("Wire pull outside the strainer range.");
    this.preload=n;
    this.rebuild(["snare"]);
  }
  private tuning:Record<Kettle,number>={"kettle-low":0,"kettle-high":100};
  get range(){return this.gold?goldRange:plasticRange;}
  setting(piece:Piece){return kettle(piece)?this.tuning[piece]:undefined;}
  tune(piece:Kettle,percent:number){
    if(this.closed||this.station!=="timpani"||this.tuning[piece]===percent)return;
    this.range.tension(percent);
    this.tuning[piece]=percent;
    this.rebuild([piece]);
  }
  get handModels(){
    const ready=this.lanes.get("bongo-macho")?.ready??this.lanes.get("bongo-hembra")?.ready;
    if(!ready)return "";
    if(!ready.strikers)return "This engine uses the drum’s single contact model for every finger.";
    const grams=(key:keyof typeof bongoStrikers)=>Number((1000*bongoStrikers[key][0]!).toFixed(1));
    const guide=this.canSpread?" Turn on Three fingers for J, K, D, F, direct touches and MIDI 60 or 61. The middle finger lands first, followed by the index and ring. A and S keep their own gestures.":"";
    return `Estimated striking masses are ${grams("index")} g for a flat index finger, ${grams("tip")} g per fingertip and ${grams("thumb")} g for the thumb.${guide}`;
  }
  get medium(){return this.lanes.get("kettle-low")?.ready?.info.gas??this.lanes.get("kettle-high")?.ready?.info.gas;}
  get linked(){return !!this.midi;}
  get soundingFrame(){return this.mix?.frame()??0;}
  /** Future roll strokes are already queued. For a chord, the last
   * gesture at the sounding frame owns both the readout and the plot. */
  get latest(){
    const now=this.soundingFrame;
    let i=this.hits.length-1;
    while(i>=0&&this.hits[i]!.frame>now)i--;
    return this.hits[i];
  }
  /** Read the most recent field audible now. The renderer may still be
   * finishing a frame, and the worker may already have solved the next hit. */
  kinetic(hit:Hit){
    const lane=this.lanes.get(hit.piece);
    if(!lane)return;
    const now=this.soundingFrame;
    let field=lane.field;
    for(const f of lane.pending){if(f.frame>now)break;field=f;}
    if(field&&field.frame>hit.frame)return field.kinetic;
  }
  handAt(piece:Vessel){return this.wrists.get(piece)?.at(this.soundingFrame)??0;}
  loadOn(p:Voice,frame=this.soundingFrame){
    return this.forces.get(p)?.at(frame)??(p==="hihat"?HIHAT_CLOSED_FORCE_N:0);
  }
  /** Permission comes from an explicit MIDI gesture. A previous grant can reconnect silently. */
  autoConnect(){
    if(this.midi){this.say(this.midi.target.text);return;}
    if(typeof navigator.requestMIDIAccess!=="function"){this.say("Unavailable here. Use keys or touch.");return;}
    const id=++this.permission;
    void midiPermission().then(s=>{if(!this.closed&&id===this.permission&&s==="granted"&&!this.midi)this.connect();});
  }
  /** Keep the actual grant and hot-plug listener alive between stations.
   * Held gestures belong to the previous instrument and end with it. */
  inherit(previous:LiveSet){
    // Rebuilding the same drums changes the head or gas, not the hand
    // pressure chosen on the panel. Keys and fingers still release.
    if(this.station==="kit"&&previous.station==="kit"){
      this.panel.wires=previous.panel.wires;
      this.preload=previous.preload;
      this.fullRate={...previous.fullRate};
      this.pulls=new Map(previous.pulls);
      this.press(previous.manual);
    }else if(this.station===previous.station){
      this.tuning={...previous.tuning};
      this.sweep=previous.sweep;
      this.palm=previous.palm;
      this.over=previous.over;
      this.damp(previous.panel.damping);
      if(previous.manual)this.press(previous.manual);
    }
    if(!previous.midi)return;
    this.midi=previous.midi;previous.midi=undefined;
    this.midi.target.set=this;this.authorized=previous.authorized;
  }
  connect(){
    if(this.closed)return;
    ++this.permission;
    if(this.midi){this.midi.ports.dispose();this.midi=undefined;this.authorized=false;this.say("Disconnected");this.change();return;}
    const target={set:this as LiveSet,text:""};
    const ports=listenToMidi((id,name)=>{
      return {reset:()=>{
        const s=target.set;s.controllers.get(id)?.reset();s.controllers.delete(id);s.schedule();
      },accept:(m,t)=>{
        const s=target.set;
        if(s.closed)return;
        let port=s.controllers.get(id);
        if(!port)s.controllers.set(id,port=s.player.input(id,name));
        port.accept(m,t);s.schedule();
      }};
    },(text,denied,ready)=>{
      const s=target.set;if(s.closed)return;
      if(ready)s.authorized=true;
      if(denied){s.midi?.ports.dispose();s.midi=undefined;s.authorized=false;}
      target.text=text;s.say(text);s.change();
    });
    this.midi={target,ports};
    this.change();
  }

  /** The second limb is away from its rest: hi-hat open, or a hand on the heads. */
  get away(){return this.station==="kit"?this.pressed<1:this.player.resting||this.pressed>0;}
  get manual(){return this.pressed;}
  get prepared(){return [...this.lanes.values()].filter(l=>l.ready).length;}
  get count(){return this.voices.length;}
  has(piece:Piece){return !!this.lanes.get(piece as Voice)?.ready;}
  /** Per piece, cumulative time inside render() and lost samples at the mixer.
   * A fast benchmark at startup cannot tell us what happened during a chord. */
  onTiming?:()=>void;
  timing(){
    return this.voices.map(piece=>{
      const lane=this.lanes.get(piece);
      return {piece,rate:lane?.rate,lostMs:lane?.ready?lane.missed/48:undefined};
    });
  }

  /** Call from a gesture. Every piece plays as soon as it is built. */
  async start(volume:number){
    const c=this.context=createLiveAudioContext();
    const out=this.master=c.createGain();out.gain.value=volume*levels[this.station];out.connect(c.destination);
    const arriving=typeof WebAssembly.compileStreaming==="function"?kitEngine():Promise.resolve(undefined);
    const broken=new Promise<never>((_,refuse)=>{arriving.catch(refuse);});
    broken.catch(()=>{});
    await running(c,"Play the drums");
    if(this.closed)return;
    const monitor=this.monitor=c.createGain();monitor.connect(out);
    const mix=this.mix=await Promise.race([within(30000,createLiveMix(c,monitor)),broken]);
    if(this.closed){mix.dispose();return;}
    mix.onStats((_,delivered)=>{
      // Count actual missing samples at the speaker end, including
      // packets the worker sent but that reached the mixer too late.
      let lost=0;
      for(const l of this.lanes.values()){
        const stats=delivered[l.name];
        if(!stats||!l.ready)continue;
        const missed=stats.gapFrames+stats.lateFrames;
        if(missed>l.missed){
          lost=Math.max(lost,missed-l.missed);
          l.gap=performance.now();
        }
        l.missed=missed;
      }
      if(!lost)return;
      this.onTiming?.();
      // Buy just the missed lead, in whole audio quanta. Do not
      // change the grid, integration clock, impact speeds or gain.
      this.lookAhead(Math.min(MAX_AHEAD,this.ahead+128*Math.ceil(lost/128)),!this.building);
      this.change();clearTimeout(this.gapTimer);
      this.gapTimer=window.setTimeout(()=>this.change(),GAP_SHOWN_MS+50);
    });
    await this.prepare(mix,this.voices,arriving);
  }
  /** The strainer selects a different physical assembly. Rebuild only
   * the snare, preserving the other instruments and the pedal load. */
  wires(on:boolean){
    if(this.closed||this.station!=="kit"||this.panel.wires===on)return;
    this.panel.wires=on;
    this.rebuild(["snare"]);
  }
  get fastCymbals(){return this.coarse;}
  set fastCymbals(on:boolean){
    if(this.closed||this.station!=="kit"||this.coarse===on)return;
    this.coarse=on;
    this.rebuild(["hihat","ride"]);
  }
  /** Keep the live meshes and air modes. Only these workers restart. */
  toggleRate(group:"snare"|"cymbals"){
    if(this.closed||this.station!=="kit")return;
    this.fullRate[group]=!this.fullRate[group];
    this.rebuild(group==="snare"?["snare"]:(["hihat","ride"] as const).filter(p=>this.row(p).clockHz<48000));
  }
  /** The model that sounds: the lighter one while the full one is being built, and under Faster cymbals. */
  private isLight(piece:Voice){return this.coarse||!!this.lanes.get(piece)?.light;}
  private row(piece:Voice,light=this.isLight(piece)){return rowOf(piece,light);}
  minimumRate(piece:Voice,light=this.isLight(piece)){
    const full=piece==="snare"?this.fullRate.snare:hatOrRide(piece)&&this.fullRate.cymbals;
    return full?48000:this.row(piece,light).clockHz;
  }
  /** Names of the pieces whose full model is still being built beside a lighter one. */
  get growing(){return [...this.coming.keys()].map(p=>liveNames[p]);}
  get kept(){return [...this.stayed].map(p=>liveNames[p]);}
  solverRate(piece:Voice){return this.lanes.get(piece)?.ready?.info.rate??this.minimumRate(piece);}
  /** Only the visitor can trade spatial detail for speed. Keep the two
   * plates, pedal load, material, time step and common pressure gain. */
  spacing(piece:Voice,light=this.isLight(piece)){
    if(this.coarse&&piece==="hihat")return 6.5;
    return this.row(piece,light).scale;
  }
  private rebuild(pieces:Voice[]){
    this.clearTrial?.();
    this.clearPhrase?.();this.stopReplay?.();this.replayStart=this.soundingFrame;
    const active=pieces.filter(p=>this.lanes.has(p));
    if(!active.length||!this.mix)return;
    for(const piece of active){
      this.coming.get(piece)?.dispose();this.coming.delete(piece);this.stayed.delete(piece);
      this.leaving.get(piece)?.lane.dispose();this.leaving.delete(piece);
      this.lanes.get(piece)!.lane.dispose();
      this.lanes.delete(piece);
      this.scoring.delete(piece);
      this.problems.delete(piece);
    }
    for(let i=this.hits.length-1;i>=0;i--)if(active.includes(this.hits[i]!.piece))this.hits.splice(i,1);
    void this.prepare(this.mix,active).catch(e=>{
      if(this.closed)return;
      for(const p of active)if(!this.lanes.has(p))this.problems.set(p,String(e));
      this.change();
    });
    this.change();this.draw();this.onTiming?.();
  }
  /** A kit piece as the performance's player leaves it, with what the visitor has changed since. */
  private settings(piece:KitVoice,wires:boolean){
    const rows=new Map((this.gold?kits.gold:kits.film).get(piece));
    if(hasHeads(piece))rows.set("heads",this.tensions(piece)!.join());
    if(piece==="snare"){
      rows.set("strand-tension",String(this.preload));
      rows.set("strand-load",String(Number((this.preload*strainer.bed).toPrecision(9))));
      if(!wires)for(const name of ["strand-tension","strand-load","strand-pulls"])rows.delete(name);
    }
    return [...rows].map(row=>row.join("\t")).join("\n");
  }
  private assembly(piece:Voice,wires=this.panel.wires,light=this.isLight(piece)){
    const fill=this.atmosphere;
    const skins=this.palm?this.gold?goldVessels:vessels:(this.gold?goldFingers:fingers).cards;
    const gasRecord=fill==="helium"?"mixture 293.15 101325 mole 1 He 1":fill===1?undefined:`293.15 ${101325*fill} 0`;
    const off=piece==="snare"&&!wires;
    const deck=!vessel(piece)?undefined:kettle(piece)?this.range.deck(piece,this.tuning[piece]):skins[piece];
    // The first nonuniform cavity modes in helium lie above the 900 Hz
    // live air cutoff. Retain the kettle description's full 1400 Hz.
    const {airReach,shortWaves,without,contactAccuracy,heldClockHz}=this.row(piece,light);
    const name=off?"snare-off" as const:piece;
    return {piece:name,scale:this.spacing(piece,light),
      strikers:piece.startsWith("bongo-")?bongoStrikers:undefined,
      reduction:{slowestClockHz:this.minimumRate(piece,light),airReach:fill==="helium"?undefined:airReach??undefined,
        ...(shortWaves&&{shortWaves}),...(without&&{without}),...(contactAccuracy&&{contactAccuracy}),...(heldClockHz&&{heldClockHz})},
      ...(vessel(piece)?{description:this.over?heardFromAbove(deck!):deck,gasRecord}:
        {cards:{settings:this.settings(piece,!off)}})};
  }
  /** Snapshot only commands whose time has come. A change of
   * assembly starts a new window. Future roll strokes may still be cancelled. */
  phrase(){
    const now=this.soundingFrame;
    const heard=this.hits.filter(h=>h.frame>=this.replayStart&&h.frame<=now).slice(-24);
    // Closing the plates can be the last sound or the whole passage.
    // Restoring a held pedal on a new grid is not a new foot gesture.
    const foot=this.forces.get("hihat")?.changes(Math.max(this.replayStart,this.restoredPedal+1),now)??[];
    const last=Math.max(heard.at(-1)?.frame??-1,foot.at(-1)??-1);
    if(last<0)throw Error(this.station==="kit"?"Strike a drum or move the hi-hat pedal first.":"Play a stroke on this setup first.");
    const hits=heard.filter(h=>h.frame>=last-96000);
    const cut=hits.length===24?hits[0]!.frame:last-96000;
    const pedal=foot.find(f=>f>=cut)??Infinity;
    const start=Math.min(hits[0]?.frame??Infinity,pedal),end=last+24000,tracks=[];
    for(const p of this.voices){
      const events:KitScoreEvent[]=[];
      for(const hit of hits)if(hit.piece===p){
        const add=(h:Pick<Hit,"frame"|"x"|"y"|"v">)=>events.push({frame:h.frame-start,x:h.x,y:h.y,speed:h.v,striker:hit.striker});
        add(hit);
        for(const pad of hit.others??[])add(pad);
      }
      const path=this.forces.get(p),until=Math.min(end,now+1);
      if(path)events.push(...(vessel(p)?path.hand(start,until):path.moves(start,until)));
      if(!events.length)continue;
      events.sort((a,b)=>a.frame-b.frame);
      tracks.push({...this.assembly(p),events,
        hihatPedal:p==="hihat"?{initialForceN:this.loadOn(p,start)}:undefined});
    }
    const live={type:"phrase",tracks,frames:end-start,compiled:this.compiled};
    // Every pass uses this snapshot, even if the pedal has since moved.
    // As in compareGrids, omit the live clock and air reductions on finer grids.
    const finer={...live,tracks:tracks.map(t=>({...t,scale:finerGrid(t.piece),reduction:finerReduction(t.piece,t.reduction.shortWaves)}))};
    // Keep the grid and 48 kHz output fixed. Compare either live setting to the other.
    const from=this.minimumRate("hihat"),to=from===48000?24000:48000;
    // The ride needs 48 kHz for its short waves, so only the hi-hat has two rates to compare.
    const turns=(p:string)=>p==="hihat";
    const first=Math.min(pedal,hits.find(h=>turns(h.piece))?.frame??Infinity);
    // With just a foot, the opening can precede the closure by more
    // than the entire analysis window. Measure from the final move.
    const trial=Number.isFinite(first)?{from,to,at:(hits.length?first:last)-start,request:{...live,tracks:tracks.map(t=>
      turns(t.piece)?{...t,reduction:{...t.reduction,slowestClockHz:to}}:t)}}:undefined;
    return {live,finer,trial,count:hits.length};
  }
  solvePhrase(request:ReturnType<LiveSet["phrase"]>["live"|"finer"]){
    const worker=new Worker(`${LIVE_BASE_URL}/kit/worker.js`,{type:"module",name:"kit-replay"});
    try{worker.postMessage(request);return worker;}
    catch(e){worker.terminate();throw e;}
  }
  /** Each pair repeats the same contact from rest. Keep the two live
   * reductions independent when isolating space, time or cavity modes. */
  trials(piece:Voice){
    const live=this.assembly(piece),finer=finerGrid(piece);
    const fullClock={...live,reduction:{...live.reduction,slowestClockHz:48000}};
    // Enclosed air can need a faster clock than the one asked for. That piece cannot step slower, so compare it at twice its own.
    const asked=this.minimumRate(piece),now=this.solverRate(piece),bound=now>asked;
    const even=bound?2*now:48000;
    const steady={...live,reduction:{...live.reduction,slowestClockHz:even}};
    const full={...live,reduction:{...live.reduction,slowestClockHz:even,airReach:undefined}};
    const options:{mode:string;title:string;labels:[string,string];note:string;first:typeof live;alternate?:typeof live;
      /** How long both solves together may take, where two minutes are not enough. */
      minutes?:number}[]=[];
    const {clockHz,shortWaves,heldClockHz,without}=this.row(piece);
    if(live.reduction.airReach!==undefined||asked<48000||heldClockHz)
      options.push({mode:"full",title:"Live vs finer grid",labels:["Live","Finer"],first:live,
        alternate:piece==="hihat"?{...live,scale:finer,reduction:finerReduction(piece)!}:undefined,
        note:piece==="hihat"?"The finer grid also restores the full clock. The rims can meet at the same number of places on both.":
          without?.includes("stretch")?"The finer grid also restores the full clock, the air settings and the stretch that travels through the heads.":
          heldClockHz?"The finer grid also steps as fast as the stiff bell asks. The live one slows the bell’s few fastest shapes instead.":
          "The finer grid also restores the full clock and air settings."});
    // A coarse plate's short waves are held on a grid of their own. The finer grid holds them itself, unless they are too short for it as well.
    const beside=heldBeside(piece,shortWaves);
    options.push({mode:"grid",title:"Grid spacing only",labels:["Current","Finer"],first:{...fullClock,reduction:{...fullClock.reduction,heldClockHz:undefined}},
      alternate:{...fullClock,scale:finer,reduction:{...fullClock.reduction,shortWaves:beside,heldClockHz:undefined}},
      note:beside?"Both grids use the same time step and hold the shortest waves on one more grid, finer than either. Building that twice takes long.":shortWaves?"Both grids use the finer grid’s time step. The current one holds the short waves on a grid of their own.":
        "Both grids use the finer grid’s time step and the same air settings.",
      minutes:beside?8:undefined});
    if(heldClockHz)
      options.push({mode:"clock",title:"Time step only",labels:["Held","Free"],first:live,alternate:{...live,reduction:{...live.reduction,heldClockHz:undefined}},
        note:`The current clock is held at ${heldClockHz/1000} kHz, and the few shapes of the stiff bell that are too fast for it are slowed. The other steps as fast as they ask, on the same grid.`});
    if(clockHz<48000){
      const to=bound?even:asked===48000?clockHz:48000;
      options.push({mode:"clock",title:"Time step only",labels:["Current","Other"],first:live,
        alternate:{...live,reduction:{...live.reduction,slowestClockHz:to}},
        note:`Compare the current clock with a ${to/1000} kHz minimum on the same grid. The solver can step faster for stability.`});
    }
    if(live.reduction.airReach!==undefined)
      options.push({mode:"air",title:"Enclosed air only",labels:["Reduced","Full"],first:steady,alternate:full,
        note:"Include more standing waves inside the drum. Both runs use the current grid and the same time step."});
    if(piece==="snare"){
      const load=this.wireSetting.toFixed(1)+" N";
      options.push({mode:"wires",title:"Snare wires on and off",labels:this.panel.wires?[load,"Wires off"]:["Wires off",load],
        first:live,alternate:this.assembly(piece,!this.panel.wires),
        note:"Keep the heads, grid and time step fixed. The live strainer stays where you set it."});
    }
    return options;
  }
  /** The page owns this short-lived worker so it can interrupt even a
   * synchronous grid build. The live workers keep their instrument states. */
  compare(hit:Hit,load:number,trial:ReturnType<LiveSet["trials"]>[number]){
    const {piece,x,y,v,others,frame}=hit;
    const finer=finerGrid(piece);
    const w=new Worker(`${LIVE_BASE_URL}/kit/worker.js`,{type:"module",name:"compare-grids"});
    try{
      w.postMessage({type:"compare",...trial.first,mode:trial.mode,alternate:trial.alternate,compiled:this.compiled,finer,x,y,v,striker:hit.striker,
        hihatPedal:piece==="hihat"?{initialForceN:load}:undefined,
        hand:vessel(piece)&&load>0?this.forces.get(piece)?.hand(frame,frame):undefined,
        others:others?.map(p=>({x:p.x,y:p.y,speed:p.v,offset:p.frame-frame}))});
      return w;
    }catch(e){w.terminate();throw e;}
  }
  private async prepare(mix:LiveMix,voices:Voice[],arriving=engine){
    this.building++;
    try{await this.assemble(mix,voices,arriving);}
    finally{this.building--;this.settle();}
  }
  private async assemble(mix:LiveMix,voices:Voice[],arriving:typeof engine){
    const compiled=await arriving;
    if(this.closed)return;
    this.compiled=compiled;
    await Promise.all(voices.map(async piece=>{
      const l=this.lane(mix,piece,hasLight(piece)),{lane}=l;this.lanes.set(piece,l);
      try{
        // A slow phone may still bring it, so it is only reported as late.
        const late=window.setTimeout(()=>{
          if(this.closed||this.lanes.get(piece)!==l)return;
          this.problems.set(piece,"Not here after 90 seconds. Look at the connection, or start the drums again.");this.change();
        },90000);
        const ready=await lane.ready.finally(()=>clearTimeout(late));
        if(this.closed||this.lanes.get(piece)!==l)return;
        this.problems.delete(piece);
        this.open(piece,l,ready);
        const force=this.forces.get(piece)?.last;
        if(force){
          this.forces.delete(piece);
          const frame=this.frame();
          this.load(piece,force.to,vessel(piece)?.015:HIHAT_TRANSITION_SECONDS,frame);
          if(piece==="hihat")this.restoredPedal=frame;
        }
        if(this.player.rolling)this.schedule();
      }catch(e){
        if(this.closed||this.lanes.get(piece)!==l)return;
        this.problems.set(piece,e instanceof Error?e.message:String(e));
      }
      if(!this.closed){this.change();this.onTiming?.();}
    }));
    // One at a time, once everything can be played: a build keeps a whole core busy.
    for(const piece of voices)await this.complete(mix,piece);
  }
  /** Build the full model beside the lighter one that plays, and give it every stroke from then on. What the lighter
   * one was struck with rings out. Where the full one cannot be built or would run too slowly, the lighter one plays on. */
  private async complete(mix:LiveMix,piece:Voice){
    const old=this.lanes.get(piece);
    if(!old?.light||!old.ready||this.coarse||this.closed||this.coming.has(piece))return;
    const {light}=detail.pieces[piece] as {light?:{fullRunsAt:number}};
    if(old.ready.realtime!*light!.fullRunsAt<TAKES_OVER_AT){this.stayed.add(piece);this.change();return;}
    const l=this.lane(mix,piece,false);
    this.coming.set(piece,l.lane);this.change();
    try{
      const ready=await l.lane.ready;
      if(this.closed||this.coming.get(piece)!==l.lane)return;
      if(ready.realtime!<TAKES_OVER_AT)throw Error("too slow here");
      this.open(piece,l,ready);
      this.lanes.set(piece,l);
      this.leaving.set(piece,old);old.until=this.frame()+24000;
      if(this.scoring.has(piece)){old.lane.score([],this.frame());this.schedule();}
      this.leave(piece);
      this.clearTrial?.(piece);
    }catch{
      if(this.closed||this.coming.get(piece)!==l.lane)return;
      l.lane.dispose();this.stayed.add(piece);
    }
    if(this.coming.get(piece)===l.lane){this.coming.delete(piece);this.change();this.onTiming?.();}
  }
  /** A lighter model goes once its last stroke has been heard and it is silent. */
  private leave(piece:Voice){
    const old=this.leaving.get(piece);
    if(!old||this.closed)return;
    if(!old.asleep||this.soundingFrame<old.until!){window.setTimeout(()=>this.leave(piece),600);return;}
    this.leaving.delete(piece);old.lane.dispose();
  }
  private open(piece:Voice,l:Lane,ready:KitReady){
    const inner=/^(hihat|crash|splash|ride)/.test(piece)?.0065:0;
    l.upper=picture(ready,inner);
    if(ready.lower)l.lower=picture(ready.lower,inner,ready.lower.facing);
    l.ready=ready;
    // Where a plate is solved at under twice real time its first stroke loses about 20 ms of sound, and the look-ahead
    // then grows to the most allowed. Such a device starts there, so that the first stroke is whole as well.
    if(inner&&(ready.realtime??TAKES_OVER_AT)<TAKES_OVER_AT)this.lookAhead(MAX_AHEAD,true);
    if(this.ahead!==AHEAD)l.lane.ahead(this.ahead);
  }
  /** Every drum looks equally far ahead, so that a chord stays together. */
  private lookAhead(frames:number,stays:boolean){
    if(stays)this.least=Math.max(this.least,frames);
    if(frames<=this.wanted)return;
    this.wanted=frames;this.reach();
  }
  /** The step never falls between two strokes of one chord. */
  private reach(){
    clearTimeout(this.aheadTimer);
    if(this.closed)return;
    const wait=40-(performance.now()-this.struck);
    if(wait>0){this.aheadTimer=window.setTimeout(()=>this.reach(),wait+1);return;}
    this.ahead=this.wanted;
    for(const l of this.lanes.values())if(l.ready)l.lane.ahead(this.ahead);
  }
  /** Sound lost while drums were being built says nothing about playing them: go back once, in a pause. */
  private settle(){
    clearTimeout(this.settleTimer);
    if(this.closed||this.building||this.least>=this.wanted)return;
    if(this.player.rolling||performance.now()-this.struck<1000){this.settleTimer=window.setTimeout(()=>this.settle(),500);return;}
    clearTimeout(this.aheadTimer);
    this.wanted=this.least;
    for(const l of this.lanes.values())if(l.ready)l.lane.ahead(this.least);
    // What is already computed further ahead has to sound first.
    this.settleTimer=window.setTimeout(()=>{
      if(this.wanted!==this.least)return;
      this.ahead=this.least;this.clock=new StrokeClock();
    },60);
  }
  /** One model of a piece in a worker of its own, with everything it reports. */
  private lane(mix:LiveMix,piece:Voice,light:boolean):Lane{
      const {piece:model,scale,...setup}=this.assembly(piece,undefined,light);
      // Two models of one piece can sound at once, so the mixer needs a name for each.
      const name=!light&&hasLight(piece)?model+" in full":model;
      const room:LiveMix=name===model?mix:{...mix,attach:(_,port)=>mix.attach(name,port),dropLane:()=>mix.dropLane(name)};
      const lane=new KitLane(room,model,{compiled:this.compiled,aheadFrames:AHEAD,fieldFrames:1024,displacement:true,waitForInput:true,bursts:true,
        scales:[scale],...setup,
        ...(piece==="hihat"?{hihatPedal:{initialForceN:HIHAT_CLOSED_FORCE_N}}:{})});
      const l:Lane={lane,name,light,pending:[],asleep:true,peak:.05,missed:0,gap:-1e9};
      lane.onField=f=>{
        // Fields can arrive ahead of the sound. Do not show the impact
        // until the audio clock reaches it. Bound the queue in a hidden tab.
        // Keep the next ones due: a moving pedal sends more than are shown.
        if(l.pending.length>=8)l.pending.splice(4,1);
        l.pending.push(f);
        if(f.frame>0)l.asleep=false; // frame zero shows the preload without waking the lane
        if(f.force>0)for(let i=this.hits.length-1;i>=0;i--){
          const hit=this.hits[i]!;
          if(hit.piece===piece&&hit.frame<f.frame){
            hit.peakN=Math.max(hit.peakN??0,f.force);break;
          }
        }
        this.draw();
      };
      let first:KitBurst|undefined;
      lane.onBurst=b=>{first=b;};
      lane.onTake=(frame,pressure,load)=>{
        if(this.closed||this.lanes.get(piece)!==l)return;
        const impact=l.ready&&first?.takeId===frame?{grid:l.ready,burst:first}:undefined;
        first=undefined;
        const hit=this.hits.find(h=>h.piece===piece&&h.frame===frame);
        if(!hit)return;
        this.heard?.(hit,pressure,load,impact);
      };
      lane.onStats=s=>{
        if(s.renderedFrames>0&&s.realtime>0){l.rate=s.realtime;this.onTiming?.();}
        if(s.asleep){l.asleep=true;this.draw();}
      };
      lane.onFailure=e=>{l.ready=undefined;l.field=undefined;l.pending.length=0;l.asleep=true;
        if(this.leaving.get(piece)===l)this.leaving.delete(piece);
        if(this.lanes.get(piece)===l)this.problems.set(piece,e.message);
        this.change();this.draw();};
      return l;
  }
  /** Resolve an event once, on the common 48 kHz clock, before sending it to any worker. */
  private frame(stamp?:number){
    return this.clock.at(this.soundingFrame+this.ahead,performance.now(),stamp);
  }
  /** The shared lane owns the sample clock, including during a long
   * render. Replace just its cancellable score, never the initial
   * impacts, flams, pedal motion or the free decay already in flight. */
  schedule(){
    if(this.closed||(!this.player.rolling&&!this.scoring.size))return;
    clearTimeout(this.timer);this.timer=0;
    const now=this.frame(),scores=new Map<Voice,KitScoreEvent[]>();
    for(let i=this.hits.length-1;i>=0;i--){
      const h=this.hits[i]!;
      if(!h.repeat)continue;
      if(h.frame>=now)this.hits.splice(i,1);
    }
    this.trim();
    for(const hit of this.player.score(now,now+48000)){
      let list=scores.get(hit.piece);
      if(!list)scores.set(hit.piece,list=[]);
      this.launch(hit,list);
    }
    // A release has the same latency as a press. Retain everything
    // already under the hands, including rolls awaiting a worker turn.
    for(const piece of this.scoring)if(!scores.has(piece))this.lanes.get(piece)?.lane.score([],now);
    for(const [piece,events] of scores)this.lanes.get(piece)?.lane.score(events,now);
    this.scoring=new Set(scores.keys());
    this.hits.sort((a,b)=>a.frame-b.frame);
    if(this.player.rolling)this.timer=window.setTimeout(()=>this.schedule(),375);
    this.draw();
  }
  strike(id:string,input:Attack,stamp?:number){
    const ready=this.player.down(id,input,stamp);
    this.schedule();return ready;
  }
  /** Reapply one resolved gesture, including all its fingertips. Its
   * position and effort already include the player's MIDI expression. */
  again(hit:Hit){
    this.launch({...hit.command,frame:this.frame()},undefined,hit.launch.kind==="triple");
    this.draw();
  }
  release(id:string){this.player.up(id);this.schedule();}
  select(stroke:typeof this.player.panel.stroke){this.player.select(stroke);this.schedule();}
  hold(on:boolean){this.player.hold(on);this.change();}
  damp(which:Damping){this.player.damp(which);this.change();}
  private trim(){
    // Never evict a pending hit in order to store an older one.
    const now=this.mix?.frame()??0;
    let past=0;
    while(past<this.hits.length&&this.hits[past]!.frame<=now)past++;
    // A limb's latest stroke says where that limb is.
    const old=this.hits.slice(0,Math.max(0,past-24));
    this.hits.splice(0,old.length,...old.filter((h,i)=>!this.hits.slice(i+1,past).some(o=>o.limb===h.limb)));
  }
  private launch(meant:Contact,score?:KitScoreEvent[],three=this.three){
    const l=this.lanes.get(meant.piece),r=l?.ready;
    if(!l||!r||this.closed)return;
    // What is kept is the stroke as it fell, so that a repeat of it is the same stroke.
    const input=meant.exact&&!score?meant:{...strayed(meant,r.radius,!!score),exact:true};
    const {piece,u,v,limb,frame}=input;
    // A phone call or another program can stop the sound; the next stroke brings it back. Of the
    // strokes made while it stands still only the newest is played, or they would all sound at once.
    const c=this.context;
    if(c&&c.state!=="running"&&!score){
      const when=performance.now();
      this.stalled=()=>{if(performance.now()-when<1000)this.launch({...input,frame:this.frame()},undefined,three);};
      // Not every touch may start the sound, so every stroke asks.
      void c.resume().catch(()=>{}).then(()=>{
        if(c.state!=="running")return;
        const last=this.stalled;this.stalled=undefined;last?.();
      });
      return;
    }
    if(!score){this.struck=performance.now();this.stalled=undefined;}
    const drive=driveOf(piece,limb,input.twoPads);
    const kind=drive==="finger"&&three&&r.strikers?.includes("tip")?"triple":drive;
    const launch=prepare(kind,effort(kind,input.speed));
    const x=u*r.radius,y=v*r.radius,speed=launch.end.speed;
    if(!(speed>0))return;
    this.clearTrial?.();
    this.clearPhrase?.();
    this.stopReplay?.();
    // Replace a score gesture as a unit until its first pad lands. The
    // worker then schedules the others relative to the actual landing.
    const pair=input.twoPads?secondPad(x,y,r.radius,frame):undefined;
    const pads=pair?[{x:pair.x,y:pair.y,offset:pair.frame-frame,speed}]:
      launch.end.flankSpeed?flankingPads(x,y,r.radius,limb,launch.end.flankSpeed):undefined;
    const striker=r.strikers?bongoStriker(kind):undefined;
    if(score)score.push({x,y,speed,frame,takeId:frame,others:pads,striker});
    else l.lane.strike(x,y,speed,frame,frame,pads,striker);
    const others=pads?.map(p=>({piece,x:p.x,y:p.y,v:p.speed,frame:frame+p.offset,t:(frame+p.offset)/48000}));
    this.hits.push({piece,x,y,v:speed,frame,known:score&&input.since||this.soundingFrame,repeat:!!score,limb,launch,others,striker,command:input});
    if(score)return;
    // A second arrival of a flam or double can already be waiting
    // while an earlier strike arrives from another pad.
    this.hits.sort((a,b)=>a.frame-b.frame);this.trim();
    this.change();
  }
  firm(piece:Piece){return speeds[piece as Voice]??3;}
  /** Each force port acts only on its own rod or resting pad. */
  private load(piece:Voice,force:number,ramp:number,frame:number){
    if(this.closed)return;
    let path=this.forces.get(piece);
    if(!path)this.forces.set(piece,path=new Bearing(piece==="hihat"?HIHAT_CLOSED_FORCE_N:0,2048));
    frame=path.set(force,ramp,frame,this.mix?.frame()??0);
    // Use the available lead for the hand's approach. A change of
    // pressure while already seated must not lift the wrist again.
    if(vessel(piece)){
      let wrist=this.wrists.get(piece);
      if(!wrist)this.wrists.set(piece,wrist=new Bearing(0));
      const down=force>0?1:0,now=this.soundingFrame;
      if((wrist.last?.to??0)!==down){
        const start=down?Math.max(now,frame-wristSeconds*48000):frame;
        wrist.set(down,down?Math.min(wristSeconds,(frame-start)/48000+ramp):wristSeconds,start,now);
      }
    }
    const lane=this.lanes.get(piece);
    if(lane?.ready)lane.lane.pedal(force,ramp,frame);
    if(piece==="hihat")this.pressed=force;
    this.change();
  }
  press(force:number){
    if(this.station!=="kit")this.pressed=force;
    this.player.press(force);this.change();
  }
  toggle(){
    if(this.station==="kit")this.press(this.away?HIHAT_CLOSED_FORCE_N:0);
    else this.press(this.away?0:holdLoad(this.station));
  }
  set volume(v:number){this.master?.gain.setTargetAtTime(v*levels[this.station],this.context!.currentTime,.02);}
  /** Replay the measured stroke in isolation. The engine keeps its clock and
   * the live volume still applies. A new strike returns immediately to the kit. */
  replay(samples:Float32Array,done:()=>void){
    const c=this.context,level=this.monitor?.gain,out=this.master;
    if(!c||!level||!out||this.closed||!samples.length){done();return;}
    this.stopReplay?.();
    const source=c.createBufferSource(),fade=c.createGain();
    source.buffer=c.createBuffer(1,samples.length,48000);
    source.buffer.getChannelData(0).set(samples);
    source.connect(fade).connect(out);
    const start=c.currentTime+.005,end=start+source.buffer.duration;
    level.setTargetAtTime(0,c.currentTime,.001);
    fade.gain.setValueAtTime(1,Math.max(start,end-.005));
    fade.gain.linearRampToValueAtTime(0,end);
    const finish=()=>{
      if(this.stopReplay!==stop)return;
      this.stopReplay=undefined;
      level.setTargetAtTime(1,c.currentTime,.001);
      done();
    };
    const stop=()=>{
      if(this.stopReplay!==stop)return;
      const now=c.currentTime;
      fade.gain.cancelScheduledValues(now);
      fade.gain.setTargetAtTime(0,now,.001);
      source.stop(now+.005);
      finish();
    };
    this.stopReplay=stop;
    source.onended=()=>{source.disconnect();fade.disconnect();finish();};
    source.start(start);
    if(c.state!=="running")void c.resume().catch(stop);
  }
  /** Pieces whose sound has just had gaps, because this computer solves them more slowly than they sound. */
  get slow(){const now=performance.now();return [...this.lanes].filter(([,l])=>l.ready&&now-l.gap<GAP_SHOWN_MS).map(([p])=>liveNames[p]);}
  dress(set:DrumSet){
    const frame=this.mix?.frame()??0;
    set.drums.snare.wires!.strands.visible=this.panel.wires;
    for(const [piece,now] of this.lanes){
      const past=this.leaving.get(piece),l=past&&!now.field&&!now.pending.length?past:now;
      const face=set.faces[piece],under=set.lower[piece],{upper,lower}=l;
      const old=l.field;
      while(l.pending.length&&l.pending[0]!.frame<=frame)l.field=l.pending.shift();
      const f=l.field;
      if(!upper||!l.ready||!f){
        if(!l.clear){
          face.move(null,1);face.colour(null,1);under?.move(null,1);under?.colour(null,1);
          if(piece==="snare")set.drums.snare.wires!.set();
          if(piece==="hihat")set.seatHat();
          l.clear=true;
        }
        continue;
      }
      if(f===old)continue;
      l.clear=false;
      const {map,travel,velocity}=upper;
      l.peak=Math.max(l.peak,map.sample(f.v,velocity));
      map.sample(f.displacement,travel);
      face.move(travel,1);
      if(under&&lower&&f.lower){
        // Both meshes point towards the batter. Only the resonant head
        // counts positive travel the other way. Match the recorded view.
        l.peak=Math.max(l.peak,lower.map.sample(f.lower.v,lower.velocity));
        lower.map.sample(f.lower.displacement,lower.travel);
        under.move(lower.travel,lower.facing);
        under.colour(lower.velocity,2*lower.facing/l.peak,true);
      }
      if(piece==="snare")set.drums.snare.wires!.set(f.wires,l.ready.lower?.h,2/l.peak);
      if(piece==="hihat")set.seatHat(travel,!f.lower);
      face.colour(velocity,2/l.peak,true);
    }
  }
  get moving(){
    const frame=this.mix?.frame()??0;
    return frame-(this.hits.at(-1)?.frame??-Infinity)<(goingHome.wait+goingHome.way+.1)*48000||[...this.lanes.values(),...this.leaving.values()].some(l=>!l.asleep||l.pending.length)
      ||[...this.forces.values(),...this.wrists.values()].some(p=>p.last&&frame<=p.last.frame+p.last.span);
  }
  dispose(){
    this.clearTrial?.();
    this.clearPhrase?.();
    this.stopReplay?.();
    this.closed=true;this.onTiming=undefined;clearTimeout(this.timer);clearTimeout(this.gapTimer);clearTimeout(this.aheadTimer);clearTimeout(this.settleTimer);this.midi?.ports.dispose();this.player.reset();
    for(const l of [...this.lanes.values(),...this.leaving.values()])l.lane.dispose();
    for(const lane of this.coming.values())lane.dispose();
    this.mix?.dispose();void this.context?.close();
  }
}
