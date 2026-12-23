// Sticks, bare hands and the kick beater. The approach follows the prepared
// movement, the contact follows the surface solve, the return joins the two.
import * as T from "three";
import geometry from "./geometry.json" with {type:"json"};
import {mallet,stick,type DrumSet,type Piece} from "./set";
import {RATE,clamp,type Stroke,type Take} from "./trace";
import {padPlace,type LiveSet,type Station} from "./live";
import {preparationMs,pressBoard,rehearse,type Launch,type Load} from "../anatomy/impactDrive";
import {driveOf} from "./technique";

const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),UP=v(0,1,0);
export type Side="left"|"right";
export const sides=["left","right"] as const;
const kettle=(p:Piece)=>p==="kettle-low"||p==="kettle-high",bongo=(p:Piece)=>p==="bongo-macho"||p==="bongo-hembra";
export const stationOf=(p:Piece):Station=>kettle(p)?"timpani":bongo(p)?"bongos":"kit";
/** Half the breadth between the shoulder joints [m]. */
export const BREADTH=.19;
/** Midpoint between the shoulders of the player at a station, from the stage file. */
export const chest=(s:Station)=>v(...geometry.players[s] as [number,number,number]);

/** Where one hand meets a surface: the point, the surface's normal, and whether the thumb is what lands. */
export type Touch={at:T.Vector3;normal:T.Vector3;thumb:boolean;pair?:T.Vector3;lift:number};
type Work={load?:Load};
/** What a hand is doing: holding a stick, given by its tip and direction, or on its way between two touches. */
export type Reach=Work & (
  {tool:"stick"|"mallet";tip:T.Vector3;back:T.Vector3;damper?:{at:T.Vector3;weight:number}}|
  {tool:"hand";from:Touch;to:Touch;share:number;up:number;rest?:Touch;weight:number;support:number;spread:number});
type Tip=Pick<Stroke,"piece"|"x"|"y"|"t"|"v">&{n?:number};
type Blow=Tip&Pick<Stroke,"limb"|"rim">&{launch:Launch;pair?:Tip;source?:Stroke};
const smooth=(x:number)=>{const u=clamp(x,0,1);return u*u*(3-2*u);};
const mm=.001;
const command=new WeakMap<Stroke,Launch>();
export function rehearsal(s:Stroke){
  let drive=command.get(s);
  if(!drive){drive=rehearse(driveOf(s.piece,s.limb),s.v);command.set(s,drive);}
  return drive;
}
/** A force command is a ramp. Read between its endpoints on the score clock. */
export function bearing(take:Take,piece:Piece,t:number){
  let last=0,from=0,goal=0,duration=0;
  const at=(time:number)=>duration?from+(goal-from)*clamp((time-last)/duration,0,1):goal;
  for(const f of take.meta.forces){
    if(f.t>t)break;
    if(f.piece!==piece)continue;
    from=at(f.t);goal=Math.abs(f.n);duration=f.ramp;last=f.t;
  }
  return at(t);
}
/** From the tip to the middle of the hand [m]. */
export const GRIP={stick:.275,mallet:.255};
/** The side of a head meets the surface: how far that is from its end, and from its axis [m]. */
const HEAD={stick:[.0055,.0050],mallet:[.0040,.01225]} as const;

/** The lip of a drum's hoop: how far outside the film's edge, and how high above the film [m] (drawn in set.ts); and
 *  the radius of a shaft that lies on it [m]. */
const LIP={out:.0066,up:.0146,shaft:.0071};
/** A stick on its way to the hoop: the direction of the radius it will lie along, how steeply it rises there, and how
 *  much of that is reached. */
type Laid={way:T.Vector3;rise:number;share:number};

/** The way from a tip to the butt of its stick. The arm comes from beside the body, the stick lies across the
 *  palm and points 20 degrees further inwards; the hand keeps its height and the tip rises above it before a stroke. */
function aim(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,arc:number,length:number,laid?:Laid){
  const s=side==="left"?-1:1,back=chest(station).add(v(s*(BREADTH+.06),0,.15)).sub(tip);
  back.y=0;back.normalize().applyAxisAngle(UP,s*.35);
  if(laid)back.lerp(laid.way,laid.share);
  back.addScaledVector(normal,-back.dot(normal)).normalize();
  const hand=laid?.052+(laid.rise*length-.052)*laid.share:.052;
  const rise=clamp((hand-arc)/length,-.88,.6);
  return back.multiplyScalar(Math.sqrt(1-rise*rise)).addScaledVector(normal,rise);
}

/** Where a hand waits at each station: the piece, a place in units of its radius, and a height [m]. */
const rests:Record<Station,Record<Side,[Piece,number,number,number]>>={
  kit:{left:["snare",.1,-.1,.07],right:["hihat",.45,-.45,.08]},
  timpani:{left:["kettle-low",.1,-.70,.09],right:["kettle-high",-.1,-.70,.09]},
  bongos:{left:["bongo-macho",-.1,.3,.03],right:["bongo-macho",.5,-.7,.05]},
};

export class Sticks{
  private readonly tools:Record<Side,{stick:T.Group;mallet:T.Group}>;
  private readonly paths:Record<Side|"foot",Blow[]>={left:[],right:[],foot:[]};
  private readonly normal=v();
  private trueScale=false;
  private strokes:Stroke[]=[];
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
    this.strokes=take?.meta.strokes??[];
    for(const s of this.strokes){
      const path=this.paths[s.limb==="thumb"?"left":s.limb],last=path.at(-1);
      // Two pads of the same hand arrive separately. Keep both points
      // and contact times without sending the whole hand 18 mm in 2 ms.
      if(last&&bongo(s.piece)&&last.piece===s.piece&&last.limb===s.limb&&s.t-last.t<.006&&!last.pair){
        last.pair=s;last.launch=rehearse("pair",last.v);
        if(last.source)command.set(last.source,last.launch);
        command.set(s,last.launch);
        continue;
      }
      path.push({...s,launch:rehearsal(s),source:s});
    }
    if(this.strokes[0])this.station=stationOf(this.strokes[0].piece);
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
    const end=take?last/RATE:.004;
    // A live key supplies no advance notice. Use the worker's lead
    // for the last part of the approach, never postpone an impact.
    const gap=a&&b?b.t-a.t-end:1;
    const run=Math.max(.001,Math.min(take?preparationMs*mm:.022,.52*gap));
    const share=a&&b?smooth((after-end)/clamp(gap-run,.001,.31)):0;
    const drive=b&&before<=run?b:a??b!;
    const phase=drive===b?before*1000:Math.max(0,after-end)*1000;
    const load=drive.launch.at(phase);
    if(a&&after<=end){
      const frame=Math.round(after*RATE),pair=a.pair;
      // The trace switches to the newest tip. Keep the first at its
      // last known depth and join the second on release. Only that
      // short, unobserved part of the first pad's return is inferred.
      const delay=pair?Math.round((pair.t-a.t)*RATE):0;
      const y=trace(a,frame)??0;
      if(!pair||delay<=0)return{a,b,y,arc:y,load,share:0,spread:0};
      if(frame<delay)return{a,b,y,arc:y,load,share:0,spread:(delay-frame)*pair.v/RATE-y};
      const start=trace(a,delay-1)??0,other=trace(pair,frame-delay)??0;
      const first=start+(other-start)*smooth((frame-delay)/Math.max(delay,1));
      return{a,b,y:first,arc:first,load,share:0,spread:other-first};
    }
    const path=b&&(before<=run?load:b.launch.at(run*1000));
    const lift=b&&path?(b.launch.end.travel-path.travel)*mm:rest;
    const up=b&&path?(b.launch.end.base-path.base)*mm:.28*rest;
    if(b&&before<=run){
      const spread=b.pair?(b.pair.t-b.t)*b.pair.v*smooth(1-before/run):0;
      return{a,b,y:lift,arc:lift-up,load,share,spread};
    }
    // Leave at the sampled velocity. Use the final valid trace
    // sample, never the first one past the end of the recording.
    const y0=a?trace(a,last)??0:rest;
    const slope=a&&mo?(y0-(trace(a,Math.max(0,last-24))??y0))*RATE/24:a?.v??0;
    const returning=after-end,until=before-run;
    const idle=gap-run>.26||!a||!b;
    const duration=idle?.14:Math.max(mm,gap-run),u=clamp(returning/duration,0,1);
    const peak=idle?rest:lift;
    const y=y0+(peak-y0)*smooth(u)+clamp(slope,-1,6)*duration*u*(1-u)**2;
    const lead=idle?1-smooth(until/.12):smooth(u);
    const high=y+(idle?lead*(lift-rest):0);
    return{a,b,y:high,arc:high-(lead*up+(1-lead)*.28*y),load,share,spread:0};
  }
  /** Put a stick or a mallet in the room and say where it is held. */
  private wield(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,arc:number,load?:Load,laid?:Laid,damper?:{at:T.Vector3;weight:number}){
    const kind=station==="timpani"?"mallet":"stick",tool=this.tools[side][kind];
    const back=aim(side,station,tip,normal,arc,GRIP[kind],laid);
    if(damper){
      // The shaft lies across the level palm while the outer fingers
      // touch down. It rises very slightly from butt to tip.
      const horizontal=back.clone().setY(0).normalize().setY(-.03).normalize();
      back.lerp(horizontal,damper.weight).normalize();
    }
    const [end,radius]=HEAD[kind],out=normal.clone().addScaledVector(back,-normal.dot(back)).normalize();
    tip.addScaledVector(back,-end).addScaledVector(out,radius);
    tool.position.copy(tip);tool.quaternion.setFromUnitVectors(v(0,0,1),back);tool.visible=true;
    this.hands[side]={tool:kind,tip:tool.position,back,load,damper};
  }
  /** How a stick lies when tip and hoop are struck in one blow: along the radius through its tip, as it was solved. */
  private across(now:Blow,next:Blow,share:number):Laid|undefined{
    const s=now.rim===undefined?next:now;
    if(s.rim===undefined)return;
    const face=this.set.faces[s.piece],r=Math.hypot(s.x,s.y);
    const way=v(s.x,0,-s.y).transformDirection(face.mesh.matrixWorld);
    const run=face.radius+LIP.out-r,rise=Math.atan2(LIP.up+LIP.shaft-HEAD.stick[1],run);
    return{way,rise:Math.sin(rise),share:(now.rim===undefined?0:1-share)+(next.rim===undefined?0:share)};
  }
  private touch(s:Pick<Stroke,"piece"|"x"|"y">&{pair?:Tip},thumb:boolean):Touch{
    const at=this.place(s,0,v());
    const lift=this.trueScale?this.set.faces[s.piece].lift(s.x,s.y):0;
    return{at,normal:this.normal.clone(),thumb,lift,pair:s.pair&&this.place(s.pair,0,v())};
  }
  private clear(){
    for(const side of sides){this.tools[side].stick.visible=this.tools[side].mallet.visible=false;this.hands[side]=null;}
  }
  /** Both the hand and the sound use the launch assigned to this impact. */
  follow(live:LiveSet){
    this.take(null);this.station=live.station;this.trueScale=true;
    for(const hit of live.hits){
      this.paths[hit.limb==="thumb"?"left":hit.limb].push({...hit,t:hit.at/1000});
    }
    this.pose(null,performance.now()/1000,live);
  }
  show(take:Take|null,sample:number,trueScale=false){
    this.trueScale=trueScale;
    this.pose(take,sample/RATE);
  }
  private pose(take:Take|null,t:number,live?:LiveSet){
    this.clear();
    for(const side of sides){
      const list=this.paths[side];
      const [piece,x,y,wait]=rests[this.station][side],r=this.set.faces[piece].radius;
      const idle={piece,x:x*r,y:y*r,limb:side};
      const h=list.length?this.height(list,t,take,wait):undefined;
      const now=h?.a??h?.b,next=h?.b??h?.a;
      const share=h?.share??0,up=h?.y??wait;
      const free=smooth(Math.min(t-(h?.a?.t??-1),(h?.b?.t??Infinity)-t)/.09);
      if(this.station==="bongos"){
        const skin=side==="left"?"bongo-macho":"bongo-hembra";
        const force=take?bearing(take,skin,t):live?.loadOn(skin)??0;
        const rest=force>0?this.touch({piece:skin,...padPlace[skin]},side==="left"):undefined;
        const from=this.touch(now??idle,now?.limb==="thumb");
        this.hands[side]={tool:"hand",from,to:this.touch(next??idle,next?.limb==="thumb"),share,
          up,load:h?.load,spread:h?.spread??0,rest,weight:free*smooth(force/2),support:smooth(force/2)};
        continue;
      }
      // `wield` already seats the outer edge of the head on the contact.
      const tip=this.place(now??idle,up,v()),normal=this.normal.clone(),other=this.place(next??idle,up,v());
      // From drum to drum the hand goes over the rims, not through them.
      const way=Math.min(tip.distanceTo(other),.4);
      tip.lerp(other,share).y+=way*share*(1-share);
      normal.lerp(this.normal,share).normalize();
      let damper;
      if(this.station==="timpani"){
        const head=side==="left"?"kettle-low":"kettle-high";
        const force=take?bearing(take,head,t):live?.loadOn(head)??0;
        if(force>0&&free>0){
          const place=padPlace[head];
          damper={at:this.place({piece:head,...place},0,v()),weight:free*smooth(force/2)};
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
    const t=sample/RATE,at=v();
    let all=.15;
    const [piece,x,y]=rests[this.station].left,r=this.set.faces[piece].radius;
    out.copy(this.place({piece,x:x*r,y:y*r},0,at)).multiplyScalar(all);
    for(const s of this.strokes){
      const q=(s.t-t-.15)/1.1;
      if(s.limb==="foot"||Math.abs(q)>=1)continue;
      const w=(1-q*q)**2;
      out.addScaledVector(this.place(s,0,at),w);all+=w;
    }
    return out.divideScalar(all);
  }
}
