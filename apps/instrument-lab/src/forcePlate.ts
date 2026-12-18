import * as T from "three";
import type { BridgePower } from "./celloAcoustics";

// Read the history directly, including when stepping backwards. No render
// frame history enters the plot or the arrows.
export type ForceSample = {
  at:number; string:number; stringName:string; normal:boolean; traction:Float32Array; slip:Float32Array;
  parallel:Float32Array[]; perpendicular?:Float32Array[]; rate:number;
  bowPeak:number; linkPeak:number; contact:string; levels:number[];
  resultant?:boolean; phase?:boolean;
  power?:BridgePower & {names:string[]};
};

export function phaseWindow(x:Float32Array,y:Float32Array,at:number,rate:number) {
  const start=Math.max(0,at+1-Math.round(rate*.024));
  let spanX=0,spanY=0;
  for(let i=start;i<=at;i++){
    spanX=Math.max(spanX,Math.abs(x[i]!));
    spanY=Math.max(spanY,Math.abs(y[i]!));
  }
  return {start,spanX,spanY};
}

const honey="#ffbd63", jade="#59f4d2", ice="#8fcfff";
const tau=Math.PI*2;

// A signed force/time graph embedded in the instrument frame. The
// near end is the current force, the far end is one trace window old.
// Use the recorded sample clock, including on seek and during slow motion.
export function forceRibbon(parent:T.Group, color:string, rate:number) {
  const count=Math.round(.024*rate);
  const geometry=new T.BufferGeometry(), faces:number[]=[];
  const position=new T.BufferAttribute(new Float32Array(count*4*3),3).setUsage(T.DynamicDrawUsage);
  const colors=new T.BufferAttribute(new Float32Array(count*4*4),4);
  const base=new T.Color(color);
  for(let i=0;i<count;i++){
    const k=4*i, fade=(1-i/count)**.64;
    const light=base.clone().lerp(new T.Color(0xffffff),.55*fade);
    colors.setXYZW(k,base.r,base.g,base.b,.015*fade);
    colors.setXYZW(k+1,base.r,base.g,base.b,.32*fade);
    for(let j=2;j<4;j++)colors.setXYZW(k+j,light.r,light.g,light.b,fade);
    if(i)for(const a of [k,k+2])faces.push(a-4,a-3,a, a,a-3,a+1);
  }
  geometry.setAttribute("position",position);
  geometry.setAttribute("color",colors);
  geometry.setIndex(faces);
  const film=new T.Mesh(geometry,new T.MeshBasicMaterial({
    side:T.DoubleSide,transparent:true,depthWrite:false,depthTest:false,
    vertexColors:true,toneMapped:false,forceSinglePass:true,
  }));
  film.frustumCulled=false;
  film.renderOrder=3;
  film.visible=false;
  parent.add(film);
  const point=new T.Vector3();
  return (values:Float32Array|undefined,at:number,origin:T.Vector3,time:T.Vector3,
    height:T.Vector3,pixel:number,fullScale=0,cross?:{values:Float32Array;axis:T.Vector3})=>{
    film.visible=!!values && at>0;
    if(!film.visible || !values)return;
    const n=Math.min(count,at+1);
    let peak=0;
    for(let i=0;i<n;i++)peak=Math.max(peak,Math.hypot(values[at-i]!,cross?.values[at-i]??0));
    if(!peak){film.visible=false;return;}
    // Limit local magnification to 4x so a decaying response dies
    // away instead of filling the entire diagram until the last sample.
    const scale=Math.max(peak,.25*fullScale);
    film.material.opacity=Math.sqrt(peak/scale);
    const unit=height.clone().normalize().multiplyScalar(pixel*1.15);
    for(let i=0;i<count;i++){
      const j=Math.min(i,n-1);
      point.copy(origin).addScaledVector(time,j/(count-1));
      position.setXYZ(4*i,point.x,point.y,point.z);
      point.addScaledVector(height,values[at-j]!/scale);
      if(cross)point.addScaledVector(cross.axis,cross.values[at-j]!/scale);
      position.setXYZ(4*i+1,point.x,point.y,point.z);
      position.setXYZ(4*i+2,point.x-unit.x,point.y-unit.y,point.z-unit.z);
      position.setXYZ(4*i+3,point.x+unit.x,point.y+unit.y,point.z+unit.z);
    }
    position.needsUpdate=true;
  };
}

function signed(n:number) {
  return (Math.abs(n)<.0005?"":n<0?"−":"+")+Math.abs(n).toFixed(3);
}

export function forcePlate(layer:HTMLCanvasElement, camera:T.PerspectiveCamera) {
  const ctx=layer.getContext("2d")!;
  let w=0,h=0;
  const project=(p:T.Vector3)=>{
    const q=p.clone().project(camera);
    return new T.Vector2((1+q.x)*w*.5,(1-q.y)*h*.5);
  };
  const ring=(p:T.Vector2,r:number)=>{
    ctx.beginPath();ctx.arc(p.x,p.y,r,0,tau);
  };
  function arrow(p:T.Vector3,angle:number,scale:number,color:string) {
    const a=project(p);
    // Local hair tangent in the rotated bow frame. The projection must
    // foreshorten, and reverse when looking through the back of the cello.
    const axis=new T.Vector3(Math.cos(angle),0,-Math.sin(angle));
    const depth=-p.clone().applyMatrix4(camera.matrixWorldInverse).z;
    const distance=depth*.52*scale/camera.projectionMatrix.elements[5]!;
    const v=project(p.clone().addScaledVector(axis,distance)).sub(a);
    const length=v.length(),r=w<475?5:7;
    const glow=ctx.createRadialGradient(a.x,a.y,0,a.x,a.y,6*r);
    glow.addColorStop(0,color+"d5");glow.addColorStop(.32,color+"4f");glow.addColorStop(1,color+"00");
    ctx.fillStyle=glow;ring(a,6*r);ctx.fill();
    ctx.strokeStyle="#071119bc";ctx.lineWidth=4;ring(a,r);ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.stroke();
    ctx.fillStyle="white";ring(a,2.5);ctx.fill();
    ctx.strokeStyle=color+"ad";ctx.lineWidth=1;
    ctx.setLineDash([2,3]);ring(a,r+5);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=color;
    if(length<r+2)return a;
    ctx.save();
    ctx.translate(a.x,a.y);ctx.rotate(Math.atan2(v.y,v.x));
    const size=Math.min(length*.39,13);
    ctx.beginPath();
    ctx.moveTo(r,1.1);ctx.lineTo(length-size,2.1);ctx.lineTo(length-size*1.13,size*.5);
    ctx.lineTo(length,0);ctx.lineTo(length-size*1.13,-size*.5);
    ctx.lineTo(length-size,-2.1);ctx.lineTo(r,-1.1);ctx.closePath();
    ctx.lineWidth=2;ctx.strokeStyle="#08121dc9";ctx.stroke();
    ctx.shadowBlur=9;ctx.shadowColor=color;ctx.fill();
    ctx.restore();
    return a;
  }

  // Each path joins consecutive probe pairs. The crosshairs mark zero
  // and the axis labels give the ± extent of the trailing 24 ms window.
  function portrait(x:Float32Array,y:Float32Array,at:number,ink:string,units:string,
    {start,spanX,spanY}:ReturnType<typeof phaseWindow>){
    const X=(i:number)=>62+58*x[i]!/(spanX||1),Y=(i:number)=>34-30*y[i]!/(spanY||1);
    ctx.strokeStyle=ink+"26";ctx.lineWidth=1;
    for(const t of [0,.25,.5,.75,1]){
      ctx.beginPath();ctx.moveTo(4+t*116,4);ctx.lineTo(4+t*116,64);ctx.stroke();
      ctx.beginPath();ctx.moveTo(4,4+t*60);ctx.lineTo(120,4+t*60);ctx.stroke();
    }
    ctx.strokeStyle=ink+"90";
    ctx.beginPath();ctx.moveTo(62,4);ctx.lineTo(62,64);ctx.moveTo(4,34);ctx.lineTo(120,34);ctx.stroke();
    for(let band=0;band<12;band++){
      const lo=start+Math.floor((at-start)*band/12);
      const hi=start+Math.floor((at-start)*(band+1)/12);
      ctx.globalAlpha=.14+.86*(band+1)/12;
      ctx.beginPath();ctx.moveTo(X(lo),Y(lo));
      for(let i=lo+1;i<=hi;i++)ctx.lineTo(X(i),Y(i));
      ctx.strokeStyle=ink;ctx.lineWidth=1.4;ctx.stroke();
    }
    ctx.globalAlpha=1;
    ctx.beginPath();ctx.arc(X(at),Y(at),3,0,tau);ctx.fillStyle="white";ctx.fill();
    ctx.font='10px "JetBrains Mono", monospace';
    ctx.fillStyle="#c7d1d6";
    ctx.fillText("±"+spanX.toFixed(2)+" N × "+spanY.toFixed(2)+units,2,79,128);
  }

  function leader(p:T.Vector2, left:boolean, title:string, value:string, color:string, trace?:
    {x:Float32Array;y:Float32Array;signal:ForceSample;units:string;label:string}){
    if(p.x<0 || p.y<0 || p.x>w || p.y>h)return;
    const range=w>=605 && trace?.signal.phase && phaseWindow(trace.x,trace.y,trace.signal.at,trace.signal.rate);
    const large=range && range.start<trace.signal.at && (range.spanX>0 || range.spanY>0);
    const width=large?153:109, height=large?155:52;
    const x=left?14:w-width-14, y=left?Math.max(trace ? 35 : 70,h*.07):h-height-66;
    const join=new T.Vector2(x+(left?width:0),y+(left?height-14:14));
    const end=join.clone().sub(p);
    ctx.save();
    if(end.length()>16){
      const b=join.clone();b.x+=left?12:-12;
      const a=p.clone().lerp(b,Math.min(1,14/p.distanceTo(b)));
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.lineTo(join.x,join.y);
      ctx.strokeStyle="#03091266";ctx.lineWidth=2;ctx.stroke();
      ctx.strokeStyle=color+"ac";ctx.lineWidth=1;ctx.stroke();
    }
    ctx.translate(x,y);
    const backing=ctx.createLinearGradient(0,0,width,height);
    backing.addColorStop(0,"#07111ff2");backing.addColorStop(1,"#040c17c7");
    ctx.fillStyle=backing;ctx.beginPath();ctx.roundRect(0,0,width,height,10);ctx.fill();
    ctx.strokeStyle="#c9e7ff26";ctx.lineWidth=1;ctx.stroke();
    ctx.fillStyle=color;ctx.fillRect(0,12,2,26);
    ctx.fillStyle=color;ctx.font='600 11px "Inter Variable", sans-serif';
    ctx.fillText(title,11,18,width-18);
    ctx.fillStyle="white";ctx.font='15px "JetBrains Mono", monospace';
    ctx.fillText(value,10,39,width-16);
    if(large){
      ctx.fillStyle=color;ctx.font='10px "JetBrains Mono", monospace';
      ctx.fillText(trace.label,11,57,width-18);
      ctx.translate(11,61);portrait(trace.x,trace.y,trace.signal.at,color,trace.units,range);
    }
    ctx.restore();
  }
  // The direction of the arrows denotes energy exchange at the notch,
  // not a spatial force. The spark lines share one signed vertical scale.
  function exchange(flow:NonNullable<ForceSample["power"]>,notches:T.Vector3[]){
    const small=w<485, pad=small?5:12, gap=small?3:7;
    const width=(w-2*pad-3*gap)/4,height=small?80:93,y=h-pad-height;
    const amber="#ffbf61",blue="#66daff",ink="#06111d";
    const bound=Math.max(1e-9,...flow.traces.map(row=>Math.max(...row.map(Math.abs))));
    // Keep a stable ordering as the camera rotates. Leads follow the
    // actual projected notch, including from the back of the bridge.
    ctx.save();
    [2,1,0,3].forEach((port,lane)=>{
      const x=pad+lane*(width+gap),mid=x+width/2,point=project(notches[port]!);
      const value=flow.values[port]!,color=value>0?amber:value<0?blue:"#a0afba";
      if(point.x>0 && point.x<w && point.y>0 && point.y<y-8){
        const a=new T.Vector2(mid,y),delta=a.clone().sub(point),length=delta.length();
        ctx.save();ctx.translate(point.x,point.y);ctx.rotate(Math.atan2(delta.y,delta.x));
        ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(length,0);
        ctx.strokeStyle=ink+"bb";ctx.lineWidth=4;ctx.stroke();
        ctx.strokeStyle=color+"c0";ctx.lineWidth=1.3;ctx.stroke();
        const r=4+Math.sqrt(Math.abs(value)/bound)*8;
        ctx.shadowBlur=12;ctx.shadowColor=color;
        ctx.beginPath();ctx.arc(0,0,r,0,tau);ctx.fillStyle=ink;ctx.fill();
        ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();
        ctx.fillStyle=color;ctx.beginPath();ctx.arc(0,0,r*.51,0,tau);ctx.fill();
        if(value && length>32){
          ctx.translate(length*.56,0);ctx.scale(value>0?1:-1,1);
          ctx.beginPath();ctx.moveTo(7,0);ctx.lineTo(-5,5);ctx.lineTo(-2,0);ctx.lineTo(-5,-5);
          ctx.closePath();ctx.fill();
        }
        ctx.restore();
      }
      ctx.save();ctx.translate(x,y);
      ctx.beginPath();ctx.roundRect(0,0,width,height,9);ctx.fillStyle=ink+"f2";ctx.fill();
      ctx.strokeStyle=color+"68";ctx.lineWidth=1;ctx.stroke();
      ctx.textAlign="center";ctx.fillStyle="#f4f0e5";ctx.font='bold 15px Georgia, serif';
      ctx.fillText(flow.names[port]!,width/2,17);
      ctx.font=(small?"11":"13")+'px "JetBrains Mono",monospace';ctx.fillStyle=color;
      const micro=value!==0 && Math.abs(value)<.1;
      const level=(Math.abs(value)*(micro?1000:1)).toFixed(micro?1:2);
      ctx.fillText((Number(level)===0?"":value>0?"+":"−")+level+(micro?" µW":" mW"),width/2,35,width-9);
      const row=flow.traces[port]!,zero=(height+39)/2,scale=(height-46)/2;
      ctx.fillStyle="#9ab5c350";ctx.fillRect(6,zero,width-12,1);
      for(let i=0;i<row.length;i++){
        const sample=row[i]!,amp=sample*scale/bound;
        ctx.fillStyle=sample>0?amber:blue;
        ctx.globalAlpha=.32+.68*i/row.length;
        ctx.fillRect(6+(width-12)*i/row.length,zero,(width-12)/row.length+.45,-amp);
      }
      ctx.restore();
    });
    ctx.restore();
  }
  return (lens:string,probe:ForceSample|undefined,bow:T.Vector3,angle:number,
    notches:T.Vector3[],axes:number[],feet:T.Vector3[],load:number,heat:boolean,lever:number[])=>{
    w=layer.clientWidth;h=layer.clientHeight;
    if(!(w&&h))return;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    if(layer.width!==Math.round(w*dpr)||layer.height!==Math.round(h*dpr)){
      layer.width=Math.round(w*dpr);layer.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    if(!probe || lens==="air" || lens==="spectrum" || layer.hidden)return;
    const {at,string,normal,traction,parallel,perpendicular,slip}=probe;
    if(lens==="power"){
      if(probe.power)exchange(probe.power,notches);
      return;
    }
    if(lens==="inside"){
      const scale=Math.tanh(load/1.4);
      const centre=feet[0]!.clone().lerp(feet[1]!,.5);
      const atAngle=(t:number,r=.125)=>project(new T.Vector3(
        centre.x+r*Math.cos(t),centre.y,centre.z+r*Math.sin(t)));
      // Project a 24 ms torque history into the rocking plane. The
      // ticks outside the ring denote positive torque, inside negative.
      const span=feet[1]!.x-feet[0]!.x;
      const channels=perpendicular ? parallel.concat(perpendicular) : parallel;
      const samples=Math.round(.024*probe.rate);
      const tick=(a:T.Vector2,b:T.Vector2)=>{
        ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      };
      ctx.save();
      ctx.strokeStyle="#d9eeffaa";
      for(let k=0;k<48;k++){
        const t=k*tau/48;
        tick(atAngle(t,.113),atAngle(t,k%4?.116:.122));
      }
      const segments=Math.min(144,samples);
      for(let i=0;i<segments;i++){
        const age=Math.floor(samples*i/segments);
        if(age>at)break;
        const torque=channels.reduce((s,channel,j)=>s-channel[at-age]!*lever[j]!,0);
        const radius=.125+.061*Math.tanh(torque/(span*1.4));
        const t=i*tau/segments;
        ctx.globalAlpha=1-.73*i/segments;
        ctx.strokeStyle=torque>=0?honey:ice;
        ctx.lineWidth=2;
        tick(atAngle(t),atAngle(t,radius));
      }
      ctx.restore();
      // Positive torque about Y carries the +X foot toward −Z.
      ctx.setLineDash([3,4]);ctx.strokeStyle="#e0efffb0";ctx.lineWidth=1;
      ctx.beginPath();
      for(let i=0;i<=64;i++){const p=atAngle(i*tau/64);ctx.lineTo(p.x,p.y)}
      ctx.stroke();ctx.setLineDash([]);
      if(Math.abs(scale)>.005) {
        ctx.save();
        ctx.lineWidth=4;ctx.strokeStyle=scale>0?honey:ice;ctx.beginPath();
        ctx.shadowBlur=10;ctx.shadowColor=ctx.strokeStyle;
        for(let i=0;i<=32;i++){const p=atAngle(-i*scale*Math.PI/32);ctx.lineTo(p.x,p.y)}
        ctx.stroke();
        ctx.fillStyle="white";ring(atAngle(-scale*Math.PI),3.5);ctx.fill();
        ctx.restore();
      }
      arrow(feet[0]!,-Math.PI/2,scale,honey);
      arrow(feet[1]!,-Math.PI/2,-scale,ice);
      return;
    }
    const selected=normal && perpendicular?perpendicular:parallel;
    const pull=traction[at]!, reaction=selected[string]![at]!;
    const combined=probe.resultant && perpendicular && !heat;
    const tangent=parallel[string]![at]!, radial=perpendicular?.[string]?.[at]??0;
    const total=Math.hypot(tangent,radial);
    const slot=notches[string]!,theta=axes[string]!;
    if(combined && total>0){
      // Project the true force parallelogram. Its two sides add in the
      // local string plane before perspective foreshortening.
      const depth=-slot.clone().applyMatrix4(camera.matrixWorldInverse).z;
      const scale=depth*.52/(camera.projectionMatrix.elements[5]!*probe.linkPeak);
      const u=new T.Vector3(Math.cos(theta),0,-Math.sin(theta)).multiplyScalar(tangent*scale);
      const v=new T.Vector3(-Math.sin(theta),0,-Math.cos(theta)).multiplyScalar(radial*scale);
      const points=[slot,slot.clone().add(u),slot.clone().add(u).add(v),slot.clone().add(v)].map(project);
      ctx.save();ctx.beginPath();
      for(const p of points)ctx.lineTo(p.x,p.y);
      ctx.closePath();ctx.fillStyle="#40f9d926";ctx.fill();
      ctx.strokeStyle="#bcfff4cd";ctx.lineWidth=1;ctx.setLineDash([3,3]);ctx.stroke();
      ctx.restore();
    }
    const a=arrow(bow,angle,pull/probe.bowPeak,honey);
    const b=combined ? arrow(slot,theta+Math.atan2(radial,tangent),total/probe.linkPeak,jade)
      :arrow(slot,axes[string+(normal?4:0)]!,reaction/probe.linkPeak,jade);
    if(heat || (w<470 && lens!=="whole"))return;
    leader(a,true,"Bow · "+probe.contact,signed(pull)+" N",honey,lens==="whole"?
      {x:traction,y:slip,signal:probe,units:"m/s",label:"Pull × slip · 24 ms"}:undefined);
    leader(b,false,probe.stringName+" · "+(combined?"Resultant":normal?"Normal":"Reaction"),
      (combined?total.toFixed(3):signed(reaction))+" N",jade,
      lens==="whole" && perpendicular ? {x:parallel[string]!,y:perpendicular[string]!,signal:probe,
        units:"N",label:"Along × normal · 24 ms"} : undefined);
  };
}
