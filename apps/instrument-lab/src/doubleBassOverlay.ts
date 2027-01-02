import {Vector3 as V} from "three";
import {fit} from "./doubleBassCharts";
import {names,type Frame,type Take} from "./doubleBassRecital";
import type {Stage} from "./doubleBassStage";
import {shift as displaced} from "./doubleBassPlayer";

const light="#fcf1ce",mint="#99f4cf",amber="#ffbe69",ice="#8ce5ff";
type Point={x:number;y:number};
type Axes=(visit:(p:V,axis:V,value:number,focus:boolean)=>void)=>void;
type State={
  view:string;lane:number;marks:boolean;axes:boolean;loads:boolean;
  directions?:Axes;
  point?:{p:V;level:number;distance:number;azimuth:number;holes:boolean};
};

export function overlay(stage:Stage){
  const canvas=document.getElementById("overlay") as HTMLCanvasElement;
  const c=canvas.getContext("2d")!;
  const {model,camera,root}=stage;
  let w=1,h=1;
  const project=(position:V)=>{
    const p=position.clone().applyMatrix4(root.matrixWorld).project(camera);
    if(p.z < -1||p.z > 1)return;
    return {x:.5*(1+p.x)*w,y:.5*(1-p.y)*h};
  };
  function line(a:Point,b:Point,ink:string,weight=1){
    c.strokeStyle=ink;c.lineWidth=weight;
    c.beginPath();c.moveTo(a.x,a.y);c.lineTo(b.x,b.y);c.stroke();
  }
  function circle(p:Point,ink:string,r:number){
    c.beginPath();c.arc(p.x,p.y,r,0,Math.PI*2);
    c.fillStyle=ink;c.fill();
    c.strokeStyle="#071517e0";c.lineWidth=1.6;c.stroke();
  }
  function flag(position:V,text:string,dx:number,dy:number,ink:string,r=3.6){
    const p=project(position);
    if(!p||p.x<0||p.x>w||p.y<0||p.y>h)return;
    const width=Math.ceil(c.measureText(text).width)+17;
    let x=p.x+dx-(dx<0?width:0);
    const y=Math.max(65,Math.min(h-79,p.y+dy));
    x=Math.max(6,Math.min(x,w-width-(y<183?57:6)));
    if(x<0)return;
    const dest={x:(p.x>x+width/2?x+width:x),y};
    line(p,dest,"#071213ac",2.8);line(p,dest,ink,1);
    circle(p,ink,r);
    c.fillStyle="#081414ea";
    c.beginPath();c.roundRect(x,y-12,width,24,5);c.fill();
    c.fillStyle=ink;c.fillText(text,x+8,y+3.8);
  }
  const middle=(key:string)=>{
    const vertices=model.parts.find(p=>p.name===key)!.vertices;
    return vertices.reduce((sum,p)=>sum.add(p),new V()).divideScalar(vertices.length);
  };
  const bar=middle("bass-bar"),post=middle("soundpost");
  const wires=(t:Take,f:Frame,lane:number)=>{
    const p=model.nut[lane]!,q=model.slots[lane]!;
    const length=t.wires[lane]!.length,dist=f.meter[lane*16+12]!;
    const origin=q.clone().lerp(p,dist/length);
    const j=132+lane*6;
    if(f.pose[j]||f.pose[j+1]){
      const wire=displaced(origin.clone(),t,lane,f.pose[j+2]!,f.pose[j+3]!);
      const pad=displaced(origin,t,lane,f.pose[j]!,f.pose[j+1]!);
      const force=Math.hypot(f.pose[j+4]!,f.pose[j+5]!);
      flag(pad,"Pad · "+force.toFixed(2)+" N · 200 Hz",w*.11,-52,amber,5);
      const shift=1000*Math.hypot(f.pose[j+2]!,f.pose[j+3]!);
      flag(wire,names[lane]+" · "+shift.toFixed(1)+" mm",-w*.10,40,mint);
      return;
    }
    // Two Gauss sites, separated along the speaking length. Colour
    // comes from the exact substep even between motion samples.
    for(let k=0;k<2;k++){
      const state=f.bits>>>(4*lane+2*k)&3;
      const colour=["#b2c9c9",mint,amber,"#ff9570"][state]!;
      const label=["Lift","Stick","Slip +","Slip −"][state]!;
      const d=dist+(k?1:-1)*t.ribbon/(2*Math.sqrt(3));
      const site=q.clone().lerp(p,d/length);
      flag(site,(k?"Board":"Bridge")+" · "+label,(k?-1:1)*w*.116,k?-57:49,colour,4.2);
    }
  };
  function loads(t:Take,f:Frame,lane:number){
    // The four grip roll angles are the four axes used to project the
    // bridge modes. Convert the two local forces to shell X,Y, then
    // (X,0,−Y) in the viewer. Draw at the undeformed notch, 18 mm/N.
    for(let i=0;i<4;i++){
      const a=t.cards.grip[6+i]!,x=Math.cos(a),y=Math.sin(a);
      const side=f.meter[64+i]!,normal=f.meter[68+i]!;
      const force=new V(side*x-normal*y,0,-side*y-normal*x);
      const at=model.slots[i]!,p=project(at),q=project(at.clone().addScaledVector(force,.018));
      if(!p||!q)continue;
      const l=Math.hypot(q.x-p.x,q.y-p.y);
      const colour=i===lane?amber:ice;
      if(l>1){
        const dx=(q.x-p.x)/l,dy=(q.y-p.y)/l;
        for(const [ink,d] of [["#061714",4.5],[colour,2.1]] as const){
          line(p,q,ink,d);
          const r=Math.min(9,l*.42);
          for(const s of [1,-1])line(q,{x:q.x-r*(dx+s*dy*.46),y:q.y-r*(dy-s*dx*.46)},ink,d);
        }
      }
      circle(p,colour,i===lane?4:2.7);
      if(i===lane)flag(at,names[i]+" · "+force.length().toFixed(2)+" N",w*(i<2?-.08:.08),-62,colour);
    }
  }
  function strain(directions:Axes){
    // Sample the rendered grid in screen space, always retaining both
    // axes of the selected triangle. Arrowheads converge in compression.
    const seen=new Set<number>();
    directions((point,axis,value,selected)=>{
      const p=project(point),q=project(point.clone().addScaledVector(axis,.001));
      if(!p||!q||Math.abs(value)<.001)return;
      const slot=Math.floor(p.x/28)*65536+Math.floor(p.y/28);
      if(!selected&&seen.has(slot))return;
      seen.add(slot);
      const d=Math.hypot(q.x-p.x,q.y-p.y);
      if(d<.0001)return;
      const x=(q.x-p.x)/d,y=(q.y-p.y)/d;
      const at=(a:number,b=0)=>({x:p.x+a*x-b*y,y:p.y+a*y+b*x});
      const length=selected?19:4+6*Math.tanh(Math.abs(value)/4);
      const ink=selected?light:"#fffa";
      if(selected)line(at(-length),at(length),"#06191b",3);
      line(at(-length),at(length),ink,selected?1.6:1);
      for(const s of [-1,1]){
        const head=value<0?2:length,tail=head-(selected?6:3)*Math.sign(value);
        for(const k of [1,-1])line(at(s*head),at(s*tail,k*(selected?3:2)),ink,selected?1.6:1);
      }
    });
  }
  let data:{body:Take;state:State}|undefined;
  stage.overlay(f=>{
    if(!data)return;
    const {body,state:s}=data;
    const size=fit(c);
    if(!size)return;
    w=size.w;h=size.h;
    c.font=(w<510?"10":"11")+"px Menlo, monospace";
    if(s.view==="bridge"&&s.axes&&s.directions)strain(s.directions);
    if(s.view==="bridge"&&s.loads&&stage.lens==="bridge")loads(body,f,s.lane);
    if(s.view==="cut"&&s.marks&&stage.lens==="cut"){
      flag(bar,"Bass bar",-w*.14,-42,mint);
      flag(post,"Soundpost",w*.13,31,amber);
      for(const [y] of body.blocks)flag(new V(0,y,-.095),y>0?"Neck block":"End block",y>0?w*.15:-w*.15,y>0?35:-46,light);
    }
    if(s.view==="contact"&&s.marks&&["contact","pluck"].includes(stage.lens))wires(body,f,s.lane);
    if(s.view==="air"&&s.point){
      const {p,distance,level,holes,azimuth}=s.point;
      const side=holes?"":azimuth+"° · ";
      const text=side+distance.toFixed(1)+" m · "+(level*1e3).toPrecision(3)+" mPa";
      const right=(project(p)?.x??0)<w*.5;
      flag(p,text,(right?1:-1)*Math.min(w*.09,64),-36,ice);
    }
  });
  return (body:Take,state:State)=>{data={body,state};};
}
