// A score in the visitor's hands. The only outputs are launches at points on
// moving surfaces and force commands on the rod or on a resting hand.
import {monophonicMidi,type Held,type Expression} from "../live/monophonicMidi.ts";
import {DRUM_MAP,velocityEffort,type PieceId} from "../midi/drums.ts";
import {HIHAT_CLOSED_FORCE_N,HIHAT_TRANSITION_SECONDS} from "../live/hiHat.ts";
import type {Drive} from "../anatomy/impactDrive.ts";
import choice from "../../../../data/instruments/descriptions/drums/controller.json" with {type:"json"};
import links from "../../../../data/anatomy/human/pressing_hand.json" with {type:"json"};

export type Station="kit"|"timpani"|"bongos";
export type Kettle="kettle-low"|"kettle-high";
export type Vessel=Kettle|"bongo-macho"|"bongo-hembra";
export type Voice=Exclude<PieceId,"snare-off">|"splash"|Vessel;
const drums=["kick","snare","tom-12","tom-14"] as const;
export type Drum=typeof drums[number];
export const hasHeads=(piece:Voice):piece is Drum=>(drums as readonly string[]).includes(piece);
/** What the player sets on each piece of the kit before the first stroke: its rows' names and values. */
export type KitSettings=ReadonlyMap<string,ReadonlyMap<string,string>>;
/** Read session-kit.tsv, the file the solved performance is played from. A later file's rows replace an
 * earlier one's, as the gold kit's do. */
export function kitSettings(...files:readonly string[]):KitSettings{
  const kit=new Map<string,Map<string,string>>();
  for(const text of files){
    const [header,...lines]=text.split(/\r?\n/);
    if(header!=="frankensim.kit-settings.v1")throw Error("These kit settings are in another format.");
    const own=new Set<string>();
    for(const line of lines)if(line&&!line.startsWith("#")){
      const [word,piece,name,value,more]=line.split("\t");
      if(word!=="set"||!piece||!name||!value||more!==undefined||own.has(piece+"\t"+name))throw Error(`Not a kit setting: ${line}`);
      own.add(piece+"\t"+name);
      if(!kit.has(piece))kit.set(piece,new Map());
      kit.get(piece)!.set(name,value);
    }
  }
  return kit;
}
/** The two sliders vary the player's own tensions independently. */
export function headTensions(kit:KitSettings,piece:Drum,percent:readonly [number,number]){
  const pulls=kit.get(piece)?.get("heads")?.split(",").map(Number)??[];
  if(pulls.length!==2||!pulls.every(x=>Number.isFinite(x)&&x>0)||!percent.every(x=>x>=50&&x<=200))
    throw Error(`Invalid head tensions for ${piece}.`);
  return [pulls[0]!*(percent[0]/100),pulls[1]!*(percent[1]/100)] as const;
}
/** The strainer's lever pulls the wires, and the bed they cross turns a fixed share of that pull into pressure
 * on the head. Both numbers are the player's: the pull on each strand [N] and the pressure per newton of it [1/m]. */
export function strainerOf(kit:KitSettings){
  const [pull=NaN,load=NaN]=["strand-tension","strand-load"].map(name=>Number(kit.get("snare")?.get(name)));
  if(!(pull>0&&load>0))throw Error("The snare's strainer has no pull or no pressure.");
  return {initial:pull,bed:load/pull};
}
export type Limb="left"|"right"|"thumb"|"foot";
export type Attack={piece:Voice;u:number;v:number;speed:number;limb?:Limb;twoPads?:boolean;
  /** Strike this very place at this very speed: a place pointed at, or a stroke repeated. */
  exact?:boolean};
export type Articulation="single"|"flam"|"double"|"roll";
/** `since`: the frame at which the roll began that this stroke belongs to. */
export type Contact=Attack & {limb:Limb;frame:number;since?:number};
export const driveOf=(piece:string,limb:Limb,twoPads=false):Drive=>limb==="foot"?"pedal":limb==="thumb"?"thumb":twoPads?"pair":
  piece.startsWith("bongo")?"finger":piece.startsWith("kettle")?"covered":"rod";
/** Nobody strikes twice on one spot at one speed. How far a blow strays from what was meant, one standard deviation: a
 * stick's tip 12 mm (read off one professional's captured snare roll, arXiv 2608.19055), a mallet or a hand 4 mm and
 * every speed 4 % (estimates); in a mallet's roll 8 mm and 15 %, which gives the unevenness measured in ten recorded
 * rolls. The solved performances are played with the same numbers. A pedal's beater turns on a hinge: its place stays. */
export function strayed(hit:Contact,radius:number,rolling=false):Contact{
  const drive=driveOf(hit.piece,hit.limb,hit.twoPads),roll=rolling&&drive==="covered";
  const place=drive==="pedal"?0:drive==="rod"?.012:roll?.008:.004,speed=roll?.15:.04;
  // The stroke's own time and drum decide, so a roll that is laid out again lands where it was going to land.
  let seed=Math.imul(hit.frame|0,0x9e3779b1);
  for(const c of hit.piece)seed=Math.imul(seed^c.charCodeAt(0),0x01000193);
  const next=()=>{
    seed=seed+0x6d2b79f5|0;
    let t=Math.imul(seed^seed>>>15,1|seed);
    t=t+Math.imul(t^t>>>7,61|t)^t;
    return((t^t>>>14)>>>0)/2**32;
  };
  const gauss=()=>clamp(Math.sqrt(-2*Math.log(1-next()))*Math.cos(2*Math.PI*next()),-2,2);
  const at=Math.hypot(hit.u,hit.v),du=at?hit.u/at:1,dv=at?hit.v/at:0;
  // Aimed near the rim, a player keeps clear of it.
  const out=gauss()*Math.min(place/radius,Math.max(0,.97-at)/2),across=gauss()*place/radius;
  const u=hit.u+out*du-across*dv,v=hit.v+out*dv+across*du,shrink=.97/Math.max(.97,Math.hypot(u,v));
  return {...hit,u:u*shrink,v:v*shrink,speed:clamp(hit.speed*(1+speed*gauss()),0,12)};
}
export const effort=(drive:Drive,speed:number)=>speed/choice.nominalFullEffort[drive];
// The performance names these after the hands playing the passage.
// A visitor can use the same contact on either hand, including in a roll.
const {right:index,left:tip,thumb}=choice.bongoStrikers;
export const bongoStrikers={index,tip,thumb};
export const bongoStriker=(kind:Drive)=>kind==="finger"?"index":kind==="pair"||kind==="triple"?"tip":kind==="thumb"?"thumb":undefined;

/** The visitor holds a mallet between thumb and index. Seat only the
 * remaining three pads on the vessel's suspension. Keep its supporting
 * hand mass, radial position, height, tuning and all the acoustic rows.
 * Approach both heads from the player's side (negative y). */
export function threeFingers(deck:string){
  const grip=choice.timpaniGrip,{x,y}=restPosition(deck);
  return padRows(deck,new Map([
    ["pad.mass",["","hand supporting the three free fingers"]],
    ["pad.place",["0,"+(-Math.hypot(x,y)),"at the same radius on the player's side"]],
    ["pad.radius",[String(grip.padRadiusM),"three fingertips side by side"]],
    ["pad.contact",[grip.contact.join(","),"three parallel pulp contacts, player in controller.json"]],
  ]));
}
/** Change the resting hand independently of the striking fingers. */
export function fingersOnly(deck:string,small:boolean){
  const hand=choice.bongoFingers;
  return padRows(deck,new Map([
    ["pad.mass",[String(hand.massKg),hand.basis]],
    ["pad.place",[small?hand.machoCentreM.join(","):"",hand.basis]],
    ["pad.radius",[String(hand.radiusM),hand.basis]],
    ["pad.contact",[hand.contact.join(","),hand.law]],
  ]));
}
/** The same drum heard from straight above the middle of its head, as far away as the card's own listener.
 * Only the direction changes. */
export function heardFromAbove(deck:string){
  const row=/^receiver\t([^\t]+)\tm\t/m,at=deck.match(row)?.[1]!.split(",").map(Number);
  if(at?.length!==3||!at.every(Number.isFinite))throw Error("The vessel has no listener.");
  return deck.replace(row,`receiver\t0,0,${Math.hypot(...at).toFixed(4)}\tm\t`);
}
function padRows(deck:string,changes:Map<string,string[]>){
  const rows=deck.split("\n").map(line=>{
    const fields=line.split("\t"),key=fields[0]!,patch=changes.get(key);
    if(!patch)return line;
    changes.delete(key);
    if(patch[0])fields[1]=patch[0];
    fields[4]=patch[1]!;
    return fields.join("\t");
  });
  if(changes.size)throw Error("The vessel is missing "+Array.from(changes.keys()).join(", "));
  return rows.join("\n");
}
/** Move along the tension range given by this film's two descriptions.
 * The scale is linear in N/m. The pitch comes from the pressure trace. */
export function kettleRange(low:string,high:string){
  const row=/^film\.tension\t([^\t]+)\tN\/m\t.*$/m;
  const lo=Number(low.match(row)?.[1]),hi=Number(high.match(row)?.[1]);
  if(!(lo>0&&hi>lo&&Number.isFinite(hi)))throw Error("Missing or reversed kettle tension range.");
  const tension=(percent:number)=>{
    if(!(percent>=0&&percent<=100))throw Error("Tension is outside the kettle’s range.");
    return Math.round(lo+(hi-lo)*percent/100);
  };
  return {tension,deck:(piece:Kettle,percent:number)=>{
    const source=piece==="kettle-low"?low:high;
    const n=tension(percent);
    if(n===Number(source.match(row)![1]))return source;
    return source.replace(row,`film.tension\t${n}\tN/m\tchoice\tvisitor’s setting between ${lo} and ${hi} N/m`);
  }};
}
/** Place a lasting contact where the same solver deck seats the pad. */
export function restPosition(description:string){
  const row=(key:string)=>description.split("\n").find(line=>line.startsWith(key+"\t"))?.split("\t")[1];
  const [x,y]=row("pad.place")?.split(",").map(Number)??[],radius=Number(row("vessel.radius"));
  if(x===undefined||y===undefined||!(Math.hypot(x,y)<radius))throw Error("Resting pad is outside its head.");
  const padRadius=Number(row("pad.radius"));
  if(!(padRadius>0&&padRadius<=radius))throw Error("Invalid resting pad radius.");
  return{x,y,u:x/radius,v:y/radius,padRadius};
}
// Same knuckle offsets as graspingArm, relative to the line through the palm.
const tips=links.slice(1).map(r=>r[7]!+choice.bongoHand.reachFraction*(r[0]!+r[1]!+r[2]!));
const centre=tips.reduce((a,b)=>a+b)/tips.length;
export const flatPalm={width:choice.padSpacingMm,reach:centre,skew:tips[3]!-tips[0]!};
/** Draw the hand within the single loaded disc. These bearings do not
 * apply additional forces. A wide patch seats all four free fingers. */
export function restingHand(x:number,y:number,padRadius:number,left:boolean,head:number){
  const step=choice.padSpacingMm*.001;
  const wide=padRadius>=2*step;
  if(left&&!wide)return{anchor:{x,y},pads:[]};
  const count=wide?4:2;
  const gap=Math.min(step,2*padRadius/count);
  const point=(dx:number,dy:number)=>{
    const a=x+dx,b=y+dy,f=Math.max(1,Math.hypot(a,b)/(.97*head));
    return{x:a/f,y:b/f};
  };
  const pads=Array.from({length:count},(_,i)=>point((left?-1:1)*(i-(count-1)/2)*gap,
    wide?gap+.001*(tips[i]!-centre):0));
  return{anchor:left?point(0,-1.5*gap):{x,y},pads};
}
export const fingerPair={u:-.5,v:0,speed:1.95,limb:"left" as const,twoPads:true};
/** The two bearing centres stay a finger's width apart even when the
 * wheel moves the first to the edge. Turn the second towards the middle. */
export function secondPad(x:number,y:number,radius:number,frame:number){
  const step=choice.padSpacingMm*.001;
  if(Math.hypot(x-step,y)<=.97*radius)x-=step;
  else if(Math.abs(y)>=Math.abs(x))y-=Math.sign(y)*step;
  else x-=Math.sign(x)*step;
  return{x,y,frame:frame+48*choice.padDelayMs};
}
/** Hold the middle pad at the requested point. Lay the other fingers along
 * the tangent, turning inward at the rim to keep the full 18 mm spacing. */
export function flankingPads(x:number,y:number,radius:number,hand:Limb,speeds:readonly [number,number]){
  const step=choice.padSpacingMm*.001,r=Math.hypot(x,y);
  const edge=Math.hypot(r,step)>.97*radius;
  const dx=r<step?1:Math.abs(y)/r,dy=r<step?0:(y>0?-x:x)/r;
  // Point from index to ring in palm order. Both hands reach forward,
  // so at the side of a head the index is nearer the player on either hand.
  const side=hand==="right"?1:-1;
  const direction=dx+side*dy<0?-side:side;
  const inset=edge?step*step/(2*r):0;
  const reach=Math.sqrt(step*step-inset*inset);
  return speeds.map((speed,i)=>{
    const along=reach*direction*(i?1:-1);
    const delayMs=Math.min(choice.padDelayMs,choice.sweepHeightMm[i]!/speed);
    return{x:x+along*dx-(edge?inset*x/r:0),y:y+along*dy-(edge?inset*y/r:0),
      offset:Math.round(48*delayMs),speed};
  });
}
type Stroke={input:Attack;read?:()=>Expression};
type Roll=Stroke & {frame:number;since:number;index:number;interval:number;first:Limb;fromPedal:boolean};
type Actions={
  available:(piece:Voice)=>boolean;
  firm:(piece:Voice)=>number;
  thumb:Attack;
  // Absolute audio frames. An optional DOM timestamp belongs to the incoming event.
  clock:(stamp?:number)=>number;
  launch:(hit:Contact)=>void;
  load:(piece:Voice,force:number,seconds:number,frame:number)=>void;
  show:(text:string)=>void;
};
const clamp=(n:number,a=0,b=1)=>Math.min(b,Math.max(a,n));
const opposite=(side:Limb)=>side==="foot"?"foot":side==="right"?"left":"right";
const rate=48000;
/** Convert DOM event times to one shared 48 kHz timeline. The context
 * clock advances in the steps in which the device takes its sound: 128
 * frames on one, 480 or 960 on another, even between two messages from
 * one pad hit. Keep the offset while it fits within two quanta of the
 * intended lead, counted from the front of the device's step.
 * Re-anchor after a suspension, a change of lead or a late delivery. */
export class StrokeClock{
  private offset=NaN;
  private best=-Infinity;
  private before=-Infinity;
  private since=0;
  private seen=0;
  /** Read the clock. Returns how many frames it stands behind the
   * furthest it has run ahead of the event clock in the last seconds. */
  see(horizon:number,now:number){
    const lead=horizon-now*rate/1000;
    // No device takes 25 ms at a time: the sound stood still.
    if(Math.max(this.best,this.before)-lead>1200)this.best=this.before=lead;
    if(now-this.since>2000&&this.seen>=16){
      this.before=this.best;this.best=lead;this.since=now;this.seen=0;
    }
    this.best=Math.max(this.best,lead);this.seen++;
    return Math.round(Math.max(this.best,this.before)-lead);
  }
  at(horizon:number,now:number,stamp?:number){
    // AudioContext.currentTime is in seconds. Converting it back to
    // samples can leave a boundary just below its integer frame.
    horizon=Math.round(horizon);
    const behind=Math.max(0,this.see(horizon,now)-128);
    const target=horizon+256;
    if(!stamp||!Number.isFinite(stamp)||stamp>now)return target;
    const tick=Math.round(stamp*rate/1000);
    const mapped=tick+this.offset;
    if(mapped>=horizon&&mapped<=target+behind+256)return mapped;
    const frame=target+behind-Math.round(Math.min(5,now-stamp)*rate/1000);
    this.offset=frame-tick;
    return frame;
  }
}
const [low,high]=choice.rollPerSecond as [number,number];
const field=(e?:Expression)=>e?.tremolo ? low+(high-low)*e.tremolo : undefined;
const hat=HIHAT_CLOSED_FORCE_N;
export const steadyLimit=choice.restForceN;
export const handLoad=(s:Station)=>s==="bongos"?choice.thumbForceN:steadyLimit;
export const holdLoad=(s:Station)=>s==="timpani"?choice.timpaniGrip.holdN:handLoad(s);
export const wristSeconds=.001*choice.posture.wristApproachMs;
/** A live hand knows of no stroke to come. It waits this long over its last one, a slow bar, then goes home in this
 * time [s]. */
export const goingHome={wait:4,way:.7};
export type Damping="both"|"left"|"right";
const pairs={bongos:["bongo-macho","bongo-hembra"],timpani:["kettle-high","kettle-low"]} as const;

/** Read the same interrupted linear force commands as ForceActuator,
 * but on the speaker clock. Several CCs can arrive in the time between
 * scheduling a motion and hearing its first sample. */
export class Bearing{
  private readonly ramps:{frame:number;span:number;from:number;to:number}[]=[];
  private readonly rest:number;
  private since=0;
  private readonly remember:number;
  constructor(rest:number,remember=1){this.rest=rest;this.remember=remember;}
  at(frame:number){
    for(let i=this.ramps.length-1;i>=0;i--){
      const r=this.ramps[i]!;
      if(frame>=r.frame)return r.from+(r.to-r.from)*Math.min(1,(frame-r.frame)/r.span);
    }
    return this.rest;
  }
  get last(){return this.ramps.at(-1);}
  /** Starts of changes already heard. An unchanged control is silent. */
  changes(start:number,now:number){
    return this.ramps.filter(r=>r.frame>=start&&r.frame<=now&&r.from!==r.to).map(r=>r.frame);
  }
  /** Commands on a fresh clock. A ramp already moving at the cut
   * continues from at(start) for just its remaining time. */
  moves(start:number,end:number){
    if(start<this.since)throw Error("Too many pressure changes for this replay. Play a shorter passage.");
    const events=[];
    for(const [i,r] of this.ramps.entries()){
      if(r.frame>=end)break;
      if((this.ramps[i+1]?.frame??Infinity)<=start)continue;
      const remaining=r.span-Math.max(0,start-r.frame);
      if(remaining>0)events.push({frame:Math.max(0,r.frame-start),pedalForceN:r.to,transitionSeconds:remaining/rate});
    }
    return events;
  }
  /** A hand presses a pad on the film. Replay its last half second of
   * motion before the first strike too. Reapply an older held load over
   * the wrist approach, without copying any ringing from earlier hits. */
  hand(start:number,end:number){
    const cut=Math.max(0,start-rate/2),initial=this.at(cut);
    const events=this.moves(cut,end);
    if(initial>0)events.unshift({frame:-Math.round(wristSeconds*rate),pedalForceN:initial,transitionSeconds:wristSeconds});
    for(const event of events)event.frame-=start-cut;
    return events;
  }
  set(to:number,seconds:number,frame:number,heard:number){
    // Keep command order across ports even for a late timestamp.
    frame=Math.max(this.last?.frame??0,frame);
    const from=this.at(frame);
    while(this.ramps.length>this.remember&&this.ramps[1]!.frame<=heard){
      this.ramps.shift();this.since=this.ramps[0]!.frame;
    }
    if(this.last?.frame===frame)this.ramps.pop();
    this.ramps.push({frame,span:Math.max(1,seconds*rate),from,to});
    return frame;
  }
}

/** The drummer plays the ride on the side that faces the stool [parts of the radius]. Where the shared score player
 * strikes it, on the far side, the reach would fold the body over the kit. */
export const nearRide={u:-.37,v:-.47};
// The shared score player substitutes a crash for GM 55. The live kit
// has the 8-inch splash itself, at the same fractional strike position.
const kitNote=(note:number)=>note===55?
  {...DRUM_MAP[55]!,piece:"splash" as const,g:1,label:"Splash cymbal"}:
  note===51||note===59?{...DRUM_MAP[note]!,...nearRide}:DRUM_MAP[note];
/** Electronic kits send the hi-hat's edge, closed and open, and the third tom's rim on notes that General MIDI leaves
 * free or gives to small percussion. */
const padNote=(note:number)=>note===22?42:note===26?46:note===58?43:note;

function midiKey(station:Station,note:number,{firm,thumb}:Actions):Attack{
  if(station!=="kit"){
    const piece=pairs[station][note%2]!;
    if(station==="bongos"){
      if(note===62)return thumb;
      if(note===64)return {piece,...fingerPair};
    }
    return {piece,u:station==="bongos"?.76:.12,v:station==="bongos"?-.32:-.71,speed:firm(piece)};
  }
  const {piece:voice,u,v,g}=kitNote(padNote(note))??kitNote(choice.kitKeysFromC[note%12]!)!;
  const piece=voice==="snare-off"?"snare":voice;
  return {piece,u,v,speed:firm(piece)*g};
}

// Position and effort are inputs to the player. Preserve the point selected
// on the mesh unless a gesture actually moves it.
function aim({input,read}:Stroke,limb:Limb,index:number,scale:number,frame:number):Contact{
  const e=read?.(),{piece}=input;
  let {u,v,speed}=input;
  if(e){
    speed*=velocityEffort(127*e.velocity)*e.expression*(e.breath??1)*(1-choice.softReduction*e.soft);
    if(!piece.startsWith("bongo")&&!piece.startsWith("kettle"))speed*=1+.3*clamp(e.pressure);
    if(index%2)speed*=1-.55*e.modulation;
    if(piece!=="kick"&&(e.timbre||e.bend)){
      const a=Math.atan2(v,u)+clamp(e.bend/12,-1,1)*Math.PI/2;
      const r=clamp(Math.hypot(u,v)+e.timbre*.58,.08,.95);
      u=r*Math.cos(a);v=r*Math.sin(a);
    }
  }
  if(piece==="kick"){u=0;v=.02;}
  else if(index&&limb!=="foot")u+=(limb==="left"?-1:1)*choice.handOffsetRadii;
  const shrink=.97/Math.max(.97,Math.hypot(u,v));
  return {piece,u:u*shrink,v:v*shrink,speed:clamp(speed*scale,0,12),limb,frame,twoPads:input.twoPads,...(input.exact&&{exact:true})};
}

export function technique(station:Station,actions:Actions){
  const panel={stroke:"single" as Articulation,rate:12,damping:"both" as Damping,wires:true};
  const rolls=new Map<string,Roll>(),held=new Map<string,Held>();
  const pressure=new Map<Voice,number>(),foot=new Map<string,number>();
  const thumbs=new Set<string>(),lifts=new Map<Voice,number>(),firstHand=new Map<string,Limb>();
  let manual=station==="kit"?hat:0,resting=false;
  let trodden=-Infinity,pace=HIHAT_TRANSITION_SECONDS;
  let lastLeft=-Infinity,lastRight=-Infinity;
  function player(input:Attack,frame:number):Limb{
    if(input.limb)return input.limb;
    if(input.piece==="kick")return "foot";
    const preferLeft=input.piece==="snare"||input.piece==="kettle-low"||input.piece==="crash"||
      (input.piece==="bongo-macho"&&Math.hypot(input.u,input.v)<.5);
    // Search both hands. Charge the remaining recovery time and the
    // cost of letting go of a resting hand. Preserve the usual sticking
    // when a hand has time to return. Simultaneous notes can use both.
    const cost=(left:boolean)=>{
      const last=left?lastLeft:lastRight;
      const rest=station==="kit"?0:pressure.get(pairs[station][left===(station==="bongos")?0:1])??0;
      const across=left?(input.piece==="ride"||input.piece==="tom-14"):(input.piece==="crash");
      const travel=across?.026*clamp(1+(left?input.u:-input.u)+input.v,0,3):0;
      return Math.max(0,.115-(frame-last)/rate)+(left===preferLeft?0:.026)+travel+(rest>0?.043:0);
    };
    return cost(true)<cost(false)?"left":"right";
  }
  function launch(s:Stroke,side:Limb,i:number,k:number,frame:number){
    const hit=aim(s,side,i,k,frame);
    if(hit.speed<=0||!actions.available(hit.piece))return;
    if(side==="right")lastRight=frame;
    else if(side!=="foot")lastLeft=frame;
    actions.launch(hit);
  }
  function start(id:string,s:Stroke,frame:number){
    rolls.delete(id);
    if(!actions.available(s.input.piece))return false;
    const e=s.read?.(),roll=field(e);
    const what=roll?"roll":e?.legato?"double":panel.stroke;
    const first=player(s.input,frame);
    if(s.read)firstHand.set(id,first);
    if(what==="flam"){
      launch(s,opposite(first),1,choice.graceSpeedRatio,frame);
      launch(s,first,0,1,frame+choice.flamLeadMs*48);
    }else{
      launch(s,first,0,1,frame);
      if(what==="double")launch(s,first,1,choice.secondSpeedRatio,frame+choice.doubleGapMs*48);
      if(what==="roll")rolls.set(id,{...s,first,frame,since:frame,index:1,interval:rate/(roll??panel.rate),fromPedal:panel.stroke!=="roll"});
    }
    return true;
  }
  /** Describe the next part of each held roll to the audio worker.
   * Keep fractional frames at the tempo anchor. A new gesture replaces
   * the future strokes only. A late refill never replays a backlog. */
  function score(now:number,until:number){
    const hits:Contact[]=[];
    for(const r of rolls.values()){
      const interval=rate/clamp(field(r.read?.())??panel.rate,low,high);
      const elapsed=Math.max(0,Math.ceil((now-.5-r.frame)/r.interval)-1);
      if(elapsed>0){
        r.frame+=elapsed*r.interval;r.index+=elapsed;
      }
      if(r.interval!==interval){
        // Preserve phase when the player changes speed mid-stroke.
        r.frame=now-Math.max(0,now-r.frame)*interval/r.interval;
        r.interval=interval;
      }
      if(!actions.available(r.input.piece))continue;
      for(let j=0;;j++){
        const frame=Math.round(r.frame+(j+1)*interval);
        if(frame>=until)break;
        const i=r.index+j,hit=aim(r,i%2?opposite(r.first):r.first,i,1,frame);
        if(hit.speed>0&&frame>=now)hits.push({...hit,since:r.since});
      }
    }
    return hits.sort((a,b)=>a.frame-b.frame);
  }

  const midiPad=(key:Held)=>midiKey(station,key.note,actions);
  function loads(frame:number,foot_s=HIHAT_TRANSITION_SECONDS){
    const next=new Map<Voice,number>();
    if(station==="kit")next.set("hihat",Array.from(foot.values()).at(-1)??manual);
    else for(const p of pairs[station]){
      const side=p==="bongo-macho"||p==="kettle-low"?"left":"right";
      const enabled=panel.damping==="both"||panel.damping===side;
      next.set(p,enabled?Math.max(manual,resting?holdLoad(station):0):0);
    }
    if(thumbs.size)next.set("bongo-macho",Math.max(next.get("bongo-macho")??0,handLoad("bongos")));
    for(const key of held.values()){
      const force=station==="bongos"&&key.note===62?1:clamp(key.read!().pressure);
      if(!force)continue;
      const p=midiPad(key).piece;
      if(next.has(p))next.set(p,Math.max(next.get(p)!,force*(station==="kit"?hat:handLoad(station))));
    }
    for(const [p,value] of next){
      if(value===(pressure.get(p)??(station==="kit"?hat:0)))continue;
      const [a,b]=choice.liftMs as [number,number];
      const release=lifts.get(p);
      const lower=station!=="timpani"?choice.bearMs:
        resting&&value===holdLoad(station)?choice.timpaniGrip.settleMs:choice.lowerMs;
      const ramp=p==="hihat"?foot_s:value>(pressure.get(p)??0)?lower/1000:
        release===undefined?.015:(a+(b-a)*release)/1000;
      pressure.set(p,value);
      actions.load(p,value,ramp,frame);
    }
    lifts.clear();
  }

  const midi=monophonicMidi(held,{
    available:()=>true,supports:n=>actions.available(midiKey(station,n,actions).piece),
    outside:(name,n)=>actions.show(name+" · "+n+" · still preparing"),cancelZone:true,omniAccessories:true,
    lifted:(key,release)=>lifts.set(midiPad(key).piece,release),
    changed:(_,_release,_cancel,stamp,pressed)=>{
      const frame=actions.clock(stamp);
      for(const id of firstHand.keys())if(!held.has(id)){
        rolls.delete(id);firstHand.delete(id);
      }
      if(pressed){
        const [id,key]=Array.from(held).at(-1)!;
        const input=midiPad(key);
        // A foot note moves only the lower limb, even with a roll selected.
        if(input.speed)start(id,{input,read:key.read},frame);
        const mapped=station==="kit"?kitNote(key.note):undefined;
        const label=mapped?.piece==="snare-off"?"Timbale → snare · wires "+(panel.wires?"on":"off"):mapped?.label??input.piece;
        actions.show(key.device+" · "+key.note+" → "+label);
      }
      // A separate pedalboard can start and finish a roll while the
      // player is already holding a key. Never repeat its first attack.
      for(const [id,key] of held){
        const first=firstHand.get(id);
        if(!first)continue;
        const speed=field(key.read!()),roll=rolls.get(id);
        if(!speed&&roll?.fromPedal)rolls.delete(id);
        else if(speed&&!roll)rolls.set(id,{input:midiPad(key),read:key.read,first,frame,since:frame,interval:rate/speed,index:1,fromPedal:true});
      }
      loads(frame);
    },
  });
  function input(id:string,name:string){
    const port=midi(id,name),prefix=encodeURIComponent(id)+"/";
    // A dedicated foot controller can be on another device or channel.
    // Retain each source so unplugging it exposes the previous position.
    function pedal(key:string,force:number){foot.delete(key);foot.set(key,force);}
    return {
      accept(m:Parameters<typeof port.accept>[0],stamp:number){
        if(station==="kit"){
          const token=prefix+m.channel;
          if(m.kind==="cc"){
            if([120,121,123].includes(m.controller))foot.delete(token);
          }else if(m.kind==="noteon"&&!foot.size&&[42,44,46].includes(padNote(m.key))&&actions.available("hihat")){
            manual=padNote(m.key)===46?0:hat;
          }
        }
        port.accept(m,stamp);
        if(station==="kit"&&m.kind==="cc"){
          if(m.controller===4||m.controller===36){
            pedal(prefix+m.channel,hat*port.foot(m.channel));
            // A pedal that reports its way is followed at the pace of its reports. The two
            // halves of one fine position come together.
            if(stamp-trodden>2){pace=clamp((stamp-trodden)/1000,.005,HIHAT_TRANSITION_SECONDS);trodden=stamp;}
            loads(actions.clock(stamp),pace);
          }else loads(actions.clock(stamp));
        }
      },
      reset(){
        for(const token of foot.keys())if(token.startsWith(prefix))foot.delete(token);
        port.reset();loads(actions.clock());
      }
    };
  }
  return {panel,input,score,
    select(stroke:Articulation){
      panel.stroke=stroke;
      for(const [id,roll] of rolls){
        roll.fromPedal=stroke!=="roll";
        if(roll.fromPedal&&!field(roll.read?.()))rolls.delete(id);
      }
    },
    down(id:string,input:Attack,stamp?:number){
      const frame=actions.clock(stamp),ok=start(id,{input},frame);
      if(ok&&input.limb==="thumb"&&station==="bongos"){thumbs.add(id);loads(frame);}
      return ok;
    },
    up(id:string){rolls.delete(id);if(thumbs.delete(id))loads(actions.clock());},
    press(force:number){manual=force;foot.clear();loads(actions.clock());},
    hold(on:boolean){resting=on;loads(actions.clock());},
    damp(which:Damping){panel.damping=which;loads(actions.clock());},
    get resting(){return resting;},
    reset(){
      rolls.clear();firstHand.clear();thumbs.clear();midi.clear();foot.clear();lifts.clear();
      manual=station==="kit"?hat:0;resting=false;lastLeft=lastRight=-Infinity;loads(actions.clock());
    },
    get rolling(){return rolls.size>0;},
  };
}
