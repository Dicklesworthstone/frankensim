// Sticks, bare hands and the kick beater. The approach follows the prepared
// movement, the contact follows the surface solve, the return joins the two.
import * as T from "three";
import geometry from "./geometry.json" with {type:"json"};
import {mallet,stick,type DrumSet,type Piece} from "./set";
import {RATE,clamp,type Stroke,type Take} from "./trace";
import {goldPadPlace,padPlace,type LiveSet,type Station} from "./live";
import {pressBoard,rehearse,type Launch,type Load} from "../anatomy/impactDrive";
import {goingHome,driveOf,restingHand,wristSeconds,type Vessel} from "./technique";
import controller from "../../../../data/instruments/descriptions/drums/controller.json" with {type:"json"};

const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),UP=v(0,1,0);
export type Side="left"|"right";
export const sides=["left","right"] as const;
const kettle=(p:Piece)=>p==="kettle-low"||p==="kettle-high",bongo=(p:Piece)=>p==="bongo-macho"||p==="bongo-hembra";
export const stationOf=(p:Piece):Station=>kettle(p)?"timpani":bongo(p)?"bongos":"kit";
/** Half the breadth between the shoulder joints [m]. */
export const BREADTH=.19;
/** Midpoint between the shoulders of the player at a station, from the stage file. */
export const chest=(s:Station)=>v(...geometry.players[s] as [number,number,number]);

type Pad={at:T.Vector3;lift:number};
/** Strikes list pads in time order. A resting hand lists its fingers
 * from index to little, with the thumb or centre as its anchor. */
export type Touch=Pad&{normal:T.Vector3;thumb:boolean;live:boolean;pads:Pad[]};
type Work={load?:Load};
type Damper={at:T.Vector3;normal:T.Vector3;weight:number};
/** What a hand is doing: holding a stick, given by its tip and direction, or on its way between two touches. */
export type Reach=Work & (
  {tool:"stick"|"mallet";tip:T.Vector3;back:T.Vector3;damper?:Damper}|
  {tool:"hand";from:Touch;to:Touch;share:number;up:number;rest?:Touch;weight:number;support:number;spread?:number[]});
type Tip=Pick<Stroke,"piece"|"x"|"y"|"t"|"v">&{n?:number};
/** `known`: when a live stroke was decided [s]; a take's strokes are all known beforehand. */
type Blow=Tip&Pick<Stroke,"limb"|"rim">&{launch:Launch;others?:Tip[];known?:number};
const smooth=(x:number)=>{const u=clamp(x,0,1);return u*u*(3-2*u);};
const mm=.001,posture=controller.posture;
const command=new WeakMap<Stroke,Launch>();
/** The approach of one gesture. Two or three fingertips that land in turn are one sweep of the hand, with its own drive. */
export function rehearsal({first,second,third}:{first:Stroke;second?:Stroke;third?:Stroke}){
  let drive=command.get(first);
  if(!drive){drive=rehearse(third?"triple":second?"pair":driveOf(first.piece,first.limb),first.v);command.set(first,drive);}
  return drive;
}
/** How hard a foot or a hand presses. A force command is a ramp, read between its endpoints on the score clock. The score
 * counts upwards: an open hi-hat's foot has let go, and presses nothing. */
export function bearing(take:Take,piece:Piece,t:number){
  let last=0,from=0,goal=0,duration=0;
  const at=(time:number)=>duration?from+(goal-from)*clamp((time-last)/duration,0,1):goal;
  for(const f of take.meta.forces){
    if(f.t>t)break;
    if(f.piece!==piece)continue;
    from=at(f.t);goal=-f.n;duration=f.ramp;last=f.t;
  }
  return Math.max(0,at(t));
}
/** From the tip to the middle of the hand [m]. On the timpani stick the forefinger lies in the first groove of the
 *  handle, and the other three fingers within 8 mm of the next ones. */
export const GRIP={stick:.275,mallet:.210};
/** The side of a head meets the surface: how far that is from its end, and from its axis [m]. */
const HEAD={stick:[.0064,.0039],mallet:[.0081,.01225]} as const;

/** The lip of a drum's hoop: how far outside the film's edge, and how high above the film [m] (drawn in set.ts); and
 *  the radius of a shaft that lies on it [m]. */
const LIP={out:.0066,up:.0146,shaft:.0071};
/** A stick on its way to the hoop: the direction of the radius it will lie along, how steeply it rises there, and how
 *  much of that is reached. */
type Laid={way:T.Vector3;rise:number;share:number};

/** The way from a tip to the butt of its stick. The arm comes from beside the body, the stick lies across the
 *  palm and points 20 degrees further inwards; the hand keeps its height and the tip rises above it before a stroke. */
function aim(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,arc:number,length:number,laid?:Laid){
  const s=side==="left"?-1:1,shoulder=chest(station).add(v(s*BREADTH,0,0)).sub(tip);
  // Extend the implement in line with the arm for a far reach. A
  // tangent aligned with the shoulder also keeps the butt beside the
  // wrist when the stick reaches across to the far side of a cymbal.
  const [near,far]=posture.extendArmMm as [number,number];
  const reach=smooth((shoulder.length()*1000-near)/(far-near));
  // Turn the forearm across the front of the chest as the right hand
  // reaches for the hats (or the left crosses to the floor tom).
  const [start,end]=posture.crossBodyMm as [number,number];
  const cross=station==="kit"?smooth((s*shoulder.x*1000-start)/(end-start)):0;
  const angle=.35+cross*T.MathUtils.degToRad(posture.crossTurnDeg);
  const back=shoulder.clone().add(v(s*.06,0,.15)).setY(0).normalize().applyAxisAngle(UP,s*angle);
  const toward=shoulder.normalize(),slope=clamp(toward.dot(normal),.18,.60);
  // Two sticks that meet far out would lie side by side, hand in hand: each butt stays a little to its own side.
  toward.applyAxisAngle(UP,s*T.MathUtils.degToRad(posture.extendOutDeg));
  back.lerp(toward.projectOnPlane(normal).normalize(),reach);
  if(laid)back.lerp(laid.way,laid.share);
  back.addScaledVector(normal,-back.dot(normal)).normalize();
  const high=T.MathUtils.lerp(.052,length*slope,reach);
  const hand=laid?T.MathUtils.lerp(high,laid.rise*length,laid.share):high;
  const rise=clamp((hand-arc)/length,-.88,.6);
  return back.multiplyScalar(Math.sqrt(1-rise*rise)).addScaledVector(normal,rise);
}

/** Where a hand waits at each station: the piece, a place in units of its radius, and a height [m]. */
const rests:Record<Station,Record<Side,[Piece,number,number,number]>>={
  kit:{left:["snare",-.23,-.1,.07],right:["snare",.4,-.24,.10]},
  timpani:{left:["kettle-low",.32,-.56,.09],right:["kettle-high",-.32,-.56,.09]},
  bongos:{left:["bongo-macho",-.1,.3,.03],right:["bongo-macho",.5,-.7,.05]},
};

export class Sticks{
  private readonly tools:Record<Side,{stick:T.Group;mallet:T.Group}>;
  private readonly paths:Record<Side|"foot",Blow[]>={left:[],right:[],foot:[]};
  private readonly normal=v();
  private trueScale=false;
  private liveTime?:number;
  /** The hands as last drawn, for the player who holds them. */
  readonly hands:Record<Side,Reach|null>={left:null,right:null};
  station:Station="kit";
  foot?:Load;
  hat?:Load;
  constructor(private readonly set:DrumSet){
    const pair=()=>({stick:stick(set.g,set.m),mallet:mallet(set.g,set.m)});
    this.tools={left:pair(),right:pair()};
    this.show(null,0);
  }
  take(take:Take|null){
    for(const list of Object.values(this.paths))list.length=0;
    this.liveTime=undefined;
    const strokes=take?.meta.strokes??[];
    for(const s of strokes){
      const path=this.paths[s.limb==="thumb"?"left":s.limb];
      const m=take!.motions.get(s.piece)!,gesture=m.gestures[s.n]!,{first,second,third}=gesture;
      // One hand sweep. Each finger keeps its own arrival time and place.
      if(s!==first)continue;
      const fingers=second?(third?[second,third]:[second]):undefined;
      path.push({...s,t:m.starts[s.n]!/RATE,launch:rehearsal(gesture),
        others:fingers?.map(p=>({...p,t:m.starts[p.n]!/RATE}))});
    }
    if(strokes[0])this.station=stationOf(strokes[0].piece);
  }
  /** Where a stroke lands, in the room, `up` metres above the surface. */
  place(s:Pick<Stroke,"piece"|"x"|"y">,up:number,out:T.Vector3){
    const face=this.set.faces[s.piece].mesh;
    face.updateWorldMatrix(true,false);
    this.normal.set(0,1,0).transformDirection(face.matrixWorld);
    const rest=this.set.faces[s.piece].height(Math.hypot(s.x,s.y));
    return face.localToWorld(out.set(s.x,rest,-s.y)).addScaledVector(this.normal,up);
  }
  /** Height above the face [m], finger drive and lateral travel. */
  private height(list:Blow[],t:number,take:Take|null,rest:number){
    let i=-1;
    while(i+1<list.length&&list[i+1]!.t<=t)i++;
    const a=list[i],b=list[i+1];
    const before=b?b.t-t:Infinity,after=a?t-a.t:Infinity;
    const mo=a&&take?.motions.get(a.piece),last=(take?.meta.touch_frames??1)-1;
    const trace=(s:Tip,frame:number)=>s.n===undefined?undefined:mo?.contact(s.n,frame)?.at;
    const final=a?.others?.at(-1)??a;
    const end=(take?last/RATE:.004)+(a&&final?final.t-a.t:0);
    // A live key supplies no advance notice. Use the worker's lead
    // for the last part of the approach, never postpone an impact.
    const gap=a&&b?b.t-a.t-end:1;
    const run=Math.max(.001,Math.min(take&&b?b.launch.durationMs*mm:.022,.52*gap));
    // Lateral travel continues during the descent. Stopping it before
    // the swing would halve the time available to cross a fast fill.
    const start=Math.max(a?a.t+end:-Infinity,b?.known??-Infinity);
    const share=b&&start>-Infinity?smooth((t-start)/clamp(b.t-start,.001,.31)):0;
    const drive=b&&before<=run?b:a??b!;
    const phase=drive===b?before*1000:Math.max(0,after-end)*1000;
    const load=drive.launch.at(phase);
    if(a&&after<=end){
      const frame=Math.round(after*RATE);
      if(!a.others){const y=trace(a,frame)??0;return{a,b,y,arc:y,load,share:0};}
      // The trace follows the latest tip. Each earlier pad leaves its
      // last known depth smoothly to follow the next pad on release.
      const fingers=[a,...a.others],delays=fingers.map(p=>Math.round((p.t-a.t)*RATE));
      const heights:number[]=[];
      for(let j=fingers.length-1;j>=0;j--){
        const p=fingers[j]!,elapsed=frame-delays[j]!;
        const next=delays[j+1];
        if(elapsed<0)heights[j]=-elapsed*p.v/RATE;
        else if(next===undefined||frame<next)heights[j]=trace(p,elapsed)??0;
        else{
          const span=next-delays[j]!,other=heights[j+1]!;
          const start=span>0?trace(p,span-1)??0:other;
          heights[j]=start+(other-start)*smooth((frame-next)/Math.max(span,1));
        }
      }
      const y=heights[0]!;
      return{a,b,y,arc:y,load,share:0,spread:heights.map(z=>z-y)};
    }
    const path=b&&(before<=run?load:b.launch.at(run*1000));
    const lift=b&&path?(b.launch.end.travel-path.travel)*mm:rest;
    const up=b&&path?(b.launch.end.base-path.base)*mm:.28*rest;
    if(b&&before<=run){
      const spread=b.others?[0,...b.others.map(p=>(p.t-b.t)*p.v*smooth(1-before/run))]:undefined;
      return{a,b,y:lift,arc:lift-up,load,share,spread};
    }
    // Leave at the sampled velocity. Use the final valid trace
    // sample, never the first one past the end of the recording.
    const y0=final?trace(final,last)??0:rest;
    const slope=final&&mo?(y0-(trace(final,Math.max(0,last-24))??y0))*RATE/24:final?.v??0;
    const returning=after-end,until=before-run;
    const idle=gap-run>.26||!a||!b;
    const duration=idle?.14:Math.max(mm,gap-run),u=clamp(returning/duration,0,1);
    const peak=idle?rest:lift;
    const y=y0+(peak-y0)*smooth(u)+clamp(slope,-1,6)*duration*u*(1-u)**2;
    const lead=idle?1-smooth(until/.12):smooth(u);
    const high=y+(idle?lead*(lift-rest):0);
    return{a,b,y:high,arc:high-(lead*up+(1-lead)*.28*y),load,share};
  }
  /** Put a stick or a mallet in the room and say where it is held. */
  private wield(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,arc:number,load?:Load,laid?:Laid,damper?:Damper){
    const kind=station==="timpani"?"mallet":"stick",tool=this.tools[side][kind];
    const back=aim(side,station,tip,normal,arc,GRIP[kind],laid);
    if(damper){
      // The shaft lies across the level palm while the outer fingers
      // touch down. It rises very slightly from butt to tip.
      const horizontal=v(side==="left"?-.18:.18,-.03,1).normalize();
      back.lerp(horizontal,damper.weight).normalize();
    }
    const [end,radius]=HEAD[kind],out=normal.clone().addScaledVector(back,-normal.dot(back)).normalize();
    tip.addScaledVector(back,-end).addScaledVector(out,radius);
    tool.position.copy(tip);tool.quaternion.setFromUnitVectors(v(0,0,1),back);tool.visible=true;
    this.hands[side]={tool:kind,tip:tool.position,back,load,damper};
  }
  /** How a stick lies when tip and hoop are struck in one blow. The solve puts the shaft on the hoop along the radius
   *  through its tip. So near the centre that radius may point anywhere, at the player's body too: the shaft then lies
   *  out to its own hand's side, from the same tip over the same hoop. */
  private across(now:Blow,next:Blow,share:number):Laid|undefined{
    const s=now.rim===undefined?next:now;
    if(s.rim===undefined)return;
    const face=this.set.faces[s.piece],hoop=face.radius+LIP.out,hand=s.limb==="left"?-1:1;
    const turn=Math.max(Math.atan2(hand*s.x,-s.y),T.MathUtils.degToRad(posture.rimTurnDeg)),x=hand*Math.sin(turn),y=-Math.cos(turn);
    const way=v(x,0,-y).transformDirection(face.mesh.matrixWorld),inward=s.x*x+s.y*y;
    const run=Math.sqrt(inward*inward+hoop*hoop-s.x*s.x-s.y*s.y)-inward,rise=Math.atan2(LIP.up+LIP.shaft-HEAD.stick[1],run);
    return{way,rise:Math.sin(rise),share:(now.rim===undefined?0:1-share)+(next.rim===undefined?0:share)};
  }
  private pad(p:Pick<Tip,"piece"|"x"|"y">):Pad{
    return{at:this.place(p,0,v()),lift:this.trueScale?this.set.faces[p.piece].lift(p.x,p.y):0};
  }
  private touch(s:Pick<Stroke,"piece"|"x"|"y">&{others?:Tip[]},thumb:boolean):Touch{
    const first=this.pad(s);
    return{...first,normal:this.normal.clone(),thumb,live:this.liveTime!==undefined,pads:s.others?[first,...s.others.map(p=>this.pad(p))]:[first]};
  }
  private clear(){
    for(const side of sides){this.tools[side].stick.visible=this.tools[side].mallet.visible=false;this.hands[side]=null;}
  }
  /** Both the hand and the sound use the launch assigned to this impact. */
  follow(live:LiveSet){
    this.take(null);this.station=live.station;this.trueScale=true;
    // Worklet time stops if the context is interrupted. Keep the
    // approach, second bearing and gaze on that same clock.
    this.liveTime=live.soundingFrame/RATE;
    for(const hit of live.hits){
      this.paths[hit.limb==="thumb"?"left":hit.limb].push({...hit,t:hit.frame/RATE,known:hit.known/RATE});
    }
    this.pose(null,this.liveTime,live);
  }
  show(take:Take|null,sample:number,trueScale=false){
    this.trueScale=trueScale;
    this.pose(take,sample/RATE);
  }
  private pose(take:Take|null,t:number,live?:LiveSet){
    this.clear();
    // A performance can seat its pad elsewhere than the visitor's hand.
    const seat=(piece:Vessel)=>{
      const saved=take?.motions.get(piece)?.head.pad_m;
      if(saved)return {x:saved[0],y:saved[1],padRadius:saved[2]};
      return (live?.handPlaces??(take?.meta.gold?goldPadPlace:padPlace))[piece];
    };
    for(const side of sides){
      const list=this.paths[side];
      const [piece,x,y,wait]=rests[this.station][side],r=this.set.faces[piece].radius;
      const idle={piece,x:x*r,y:y*r,limb:side};
      const h=list.length?this.height(list,t,take,wait):undefined;
      const now=h?.a??h?.b,next=h?.b??h?.a;
      const share=h?.share??0,up=h?.y??wait;
      // Wait for the last pad to lift before the hand returns to rest.
      const last=h?.a?.others?.at(-1)??h?.a,after=t-(last?.t??-1);
      const free=smooth(Math.min(after-(take?take.meta.touch_frames/RATE:.004),(h?.b?.t??Infinity)-t)/wristSeconds);
      if(this.station==="bongos"){
        const skin=side==="left"?"bongo-macho":"bongo-hembra";
        const support=take?supportAt(take,skin,t):smooth(live?.handAt(skin)??0);
        let rest:Touch|undefined;
        if(support>0){
          const {x,y,padRadius}=seat(skin);
          const left=side==="left";
          const {anchor,pads}=restingHand(x,y,padRadius,left,this.set.faces[skin].radius);
          rest=this.touch({piece:skin,...anchor},left);
          if(pads.length)rest.pads=pads.map(p=>this.pad({piece:skin,...p}));
        }
        const from=this.touch(now??idle,now?.limb==="thumb");
        this.hands[side]={tool:"hand",from,to:this.touch(next??idle,next?.limb==="thumb"),share,
          up,load:h?.load,spread:h?.spread,rest,weight:free*support,support};
        continue;
      }
      // A take has an absolute tip trace. A live stroke instead lands on
      // the displaced surface, including a hi-hat held down by the pedal.
      const from=now??idle;
      const contact=live?1-smooth(up/wait):0;
      const heightAt=(s:Pick<Stroke,"piece"|"x"|"y">)=>up+(contact?contact*this.set.faces[s.piece].lift(s.x,s.y):0);
      const tip=this.place(from,heightAt(from),v()),normal=this.normal.clone();
      const go=(to:Pick<Stroke,"piece"|"x"|"y">,share:number)=>{
        const other=this.place(to,heightAt(to),v());
        // From drum to drum the hand goes over the rims, not through them.
        const way=Math.min(tip.distanceTo(other),.4),across=Math.abs(other.x-tip.x);
        const arc=share*(1-share);
        tip.lerp(other,share).y+=way*arc;
        if(this.station==="kit")tip.z-=posture.crossSweep*across*arc;
        normal.lerp(this.normal,share).normalize();
      };
      // A live hand with nothing more to play goes home. It leaves for the next stroke when that is known, from where it is.
      if(live)go(idle,last?smooth((Math.min(t,h?.b?.known??t)-last.t-goingHome.wait)/goingHome.way):1);
      go(next??idle,share);
      let damper;
      if(this.station==="timpani"){
        const head=side==="left"?"kettle-low":"kettle-high";
        const support=take?supportAt(take,head,t):smooth(live?.handAt(head)??0);
        if(support>0&&free>0){
          const point=this.touch({piece:head,...seat(head)},false);
          damper={at:point.at.addScaledVector(point.normal,point.lift),normal:point.normal,weight:free*support};
        }
      }
      this.wield(side,this.station,tip,normal,h?.arc??.72*wait,h?.load,
        now&&next?this.across(now,next,share):undefined,damper);
    }
    const kicks=this.paths.foot;
    this.hat=this.station==="kit"?pressBoard(take?bearing(take,"hihat",t):live?.loadOn("hihat")??0):undefined;
    this.set.footOnHat((this.hat?.travel??0)*mm);
    const kick=kicks.length?this.height(kicks,t,take,.108):undefined;
    this.foot=kick?.load;
    const height=kick?.y??.108;
    const first=kick?.a??kick?.b,second=kick?.b??first;
    const at=first&&second&&kick?this.place(first,0,v()).lerp(this.place(second,0,v()),kick.share):undefined;
    this.set.pedal.swing(height,at);
  }
  /** Point for a close view, between the fingertips and the heel of the palm. */
  centre(side:Side){
    const h=this.hands[side];
    if(!h)return chest(this.station);
    if(h.tool!=="hand")return h.tip.clone().addScaledVector(h.back,GRIP[h.tool]);
    const c=h.from.at.clone().lerp(h.to.at,h.share).addScaledVector(h.from.normal,h.up+.035);
    return (h.rest?c.lerp(h.rest.at.clone().addScaledVector(h.rest.normal,.035),h.weight):c).add(v(0,0,.05));
  }
  /** Where the player looks: the strokes within a second of now, the nearest counting most. */
  gaze(sample:number,out:T.Vector3){
    const t=this.liveTime??sample/RATE,at=v();
    let all=0;
    out.set(0,0,0);
    for(const side of sides){
      const [piece,x,y]=rests[this.station][side],r=this.set.faces[piece].radius;
      out.addScaledVector(this.place({piece,x:x*r,y:y*r},0,at),.075);all+=.075;
    }
    for(const side of sides)for(const s of this.paths[side]){
      const q=(s.t-t-.15)/1.1;
      if(Math.abs(q)>=1)continue;
      const w=(1-q*q)**2;
      out.addScaledVector(this.place(s,0,at),w);all+=w;
    }
    return out.divideScalar(all);
  }
}

/** A thumb can bear down in a few ms. Its wrist must already be
 * there. Approach before a scored onset and lift after release. */
function supportAt(take:Take,piece:Piece,t:number){
  if(bearing(take,piece,t)>0)return 1;
  let distance=Infinity;
  for(const f of take.meta.forces){
    if(f.piece!==piece)continue;
    if(f.t>t){if(f.n)distance=Math.min(distance,f.t-t);break;}
    if(!f.n)distance=t-f.t-f.ramp;
  }
  return smooth(1-distance/wristSeconds);
}
