// Sticks, bare hands and the kick pedal's beater. While a tip touches, and for 15 ms after a
// stroke begins, its height is the solver's. Between strokes the path is drawn: it leaves and arrives at
// the solved speeds, and the page says so. Which limb plays each stroke is the declared player's choice.
import * as T from "three";
import geometry from "./geometry.json" with {type:"json"};
import {mallet,stick,type DrumSet,type Piece} from "./set";
import {RATE,clamp,type Motion,type Stroke,type Take} from "./trace";
import type {Hit,Station} from "./live";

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
export type Touch={at:T.Vector3;normal:T.Vector3;thumb:boolean};
/** What a hand is doing: holding a stick, given by its tip and direction, or on its way between two touches. */
export type Reach=
  {tool:"stick"|"mallet";tip:T.Vector3;back:T.Vector3}|
  {tool:"hand";from:Touch;to:Touch;share:number;up:number};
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
function aim(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,height:number,length:number,laid?:Laid){
  const s=side==="left"?-1:1,back=chest(station).add(v(s*(BREADTH+.06),0,.15)).sub(tip);
  back.y=0;back.normalize().applyAxisAngle(UP,s*.35);
  if(laid)back.lerp(laid.way,laid.share);
  back.addScaledVector(normal,-back.dot(normal)).normalize();
  const hand=laid?.052+(laid.rise*length-.052)*laid.share:.052;
  const rise=clamp((hand-.72*height)/length,-.75,.6);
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
  private readonly paths:Record<Side|"foot",Stroke[]>={left:[],right:[],foot:[]};
  private readonly normal=v();
  private readonly played:Partial<Record<Side,{tip:T.Vector3;at:number}>>={};
  private strokes:Stroke[]=[];
  /** The hands as last drawn, for the player who holds them. */
  readonly hands:Record<Side,Reach|null>={left:null,right:null};
  station:Station="kit";
  constructor(private readonly set:DrumSet){
    const pair=()=>({stick:stick(set.g,set.m),mallet:mallet(set.g,set.m)});
    this.tools={left:pair(),right:pair()};
    this.show(null,0);
  }
  take(take:Take|null){
    for(const list of Object.values(this.paths))list.length=0;
    this.strokes=take?.meta.strokes??[];
    for(const s of this.strokes)this.paths[s.limb==="thumb"?"left":s.limb].push(s);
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
  /** Height over the surface at rest [m] of a tip that plays `list`, and how far it is between two strokes. */
  private height(list:Stroke[],t:number,motions:Map<Piece,Motion>){
    let i=-1;
    while(i+1<list.length&&list[i+1]!.t<=t)i++;
    const a=list[i],b=list[i+1];
    const lift=(s:Stroke)=>clamp(.035+.030*s.v,.04,.27);
    const top=Math.min(a?lift(a)*1.1:.3,b?Math.max(lift(b),.05):.3);
    let y=b?Math.min(top,b.v*(b.t-t)):top;
    if(a){
      const solved=motions.get(a.piece)?.contact(a.n,(t-a.t)*RATE);
      const after=t-a.t;
      if(solved&&after<.015)return{a,b,y:solved.at,share:0};
      const edge=motions.get(a.piece)?.contact(a.n,.015*RATE)?.at??0;
      y=Math.min(y,Math.max(edge,0)+Math.max(.6,.45*a.v)*(after-.015));
    }
    // A hand does not stop at a corner: round the top of the path.
    y=y<.6*top?y:.6*top+.4*top*(1-Math.exp(-(y-.6*top)/(.4*top)));
    const gap=a&&b?b.t-a.t:1,share=a&&b?clamp((t-a.t-.015)/Math.max(.03,Math.min(gap-.015,.45)),0,1):0;
    return{a,b,y,share:share*share*(3-2*share)};
  }
  /** Put a stick or a mallet in the room and say where it is held. */
  private wield(side:Side,station:Station,tip:T.Vector3,normal:T.Vector3,up:number,laid?:Laid){
    const kind=station==="timpani"?"mallet":"stick",tool=this.tools[side][kind];
    const back=aim(side,station,tip,normal,up,GRIP[kind],laid);
    const [end,radius]=HEAD[kind],out=normal.clone().addScaledVector(back,-normal.dot(back)).normalize();
    tip.addScaledVector(back,-end).addScaledVector(out,radius);
    tool.position.copy(tip);tool.quaternion.setFromUnitVectors(v(0,0,1),back);tool.visible=true;
    this.hands[side]={tool:kind,tip,back};
  }
  /** How a stick lies when tip and hoop are struck in one blow: along the radius through its tip, as it was solved. */
  private across(now:Stroke,next:Stroke,share:number):Laid|undefined{
    const s=now.rim===undefined?next:now;
    if(s.rim===undefined)return;
    const face=this.set.faces[s.piece],r=Math.hypot(s.x,s.y);
    const way=v(s.x,0,-s.y).transformDirection(face.mesh.matrixWorld);
    const run=face.radius+LIP.out-r,rise=Math.atan2(LIP.up+LIP.shaft-HEAD.stick[1],run);
    return{way,rise:Math.sin(rise),share:(now.rim===undefined?0:1-share)+(next.rim===undefined?0:share)};
  }
  private touch(s:Pick<Stroke,"piece"|"x"|"y">,thumb:boolean):Touch{
    const at=this.place(s,0,v());
    return{at,normal:this.normal.clone(),thumb};
  }
  private clear(){
    for(const side of sides){this.tools[side].stick.visible=this.tools[side].mallet.visible=false;this.hands[side]=null;}
  }
  /** While the visitor plays, each hand falls on the last place it struck and springs back. Drawn, not solved. */
  follow(hits:Hit[],station:Station){
    const now=performance.now();
    if(this.strokes.length)this.take(null);
    this.clear();this.station=station;
    const latest=(test:(h:Hit)=>boolean)=>hits.filter(h=>test(h)&&now-h.at<900).pop();
    const beat=latest(h=>h.piece==="kick");
    this.set.pedal.swing(beat?.6*Math.min(1,(now-beat.at)/160):.6);
    for(const side of sides){
      const left=(h:Hit)=>station==="bongos"?Math.hypot(h.x,h.y)<.5*this.set.faces[h.piece].radius:h.piece==="snare"||h.piece==="kettle-low";
      const h=latest(q=>q.piece!=="kick"&&stationOf(q.piece)===station&&left(q)===(side==="left"));
      const [piece,x,y,wait]=rests[station][side],r=this.set.faces[piece].radius;
      const spot=h??{piece,x:x*r,y:y*r},up=h?clamp(((now-h.at)/1000-.004)*.8*h.v,0,.16):wait;
      if(station==="bongos"){const at=this.touch(spot,false);this.hands[side]={tool:"hand",from:at,to:at,share:0,up};continue;}
      const target=this.place(spot,up+(station==="timpani"?.0198:.0048),v()),before=this.played[side];
      // A hand needs a moment to cross the set, however soon the sound has to start.
      if(before&&now-before.at<400)target.lerp(before.tip,Math.exp((before.at-now)/18));
      this.played[side]={tip:target.clone(),at:now};
      this.wield(side,station,target,this.normal.clone(),up);
    }
  }
  show(take:Take|null,sample:number){
    const t=sample/RATE;
    this.clear();
    if(take)for(const side of sides){
      const list=this.paths[side];
      if(!list.length)continue;
      const h=this.height(list,t,take.motions),now=h.a??h.b!,next=h.b??h.a!;
      if(this.station==="bongos"){
        this.hands[side]={tool:"hand",from:this.touch(now,now.limb==="thumb"),to:this.touch(next,next.limb==="thumb"),share:h.share,up:h.y};
        continue;
      }
      const radius=this.station==="timpani"?.0198:.0048;
      const tip=this.place(now,h.y+radius,v()),normal=this.normal.clone(),other=this.place(next,h.y+radius,v());
      // From drum to drum the hand goes over the rims, not through them.
      const way=Math.min(tip.distanceTo(other),.4);
      tip.lerp(other,h.share).y+=way*h.share*(1-h.share);
      this.wield(side,this.station,tip,normal.lerp(this.normal,h.share).normalize(),h.y,this.across(now,next,h.share));
    }
    const kicks=this.paths.foot;
    // The beater swings on a radius of 0.2 m about the pedal's axle.
    this.set.pedal.swing(take&&kicks.length?clamp(this.height(kicks,t,take.motions).y/.2,-.05,.75):.6);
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
