import * as T from "three";

// Read the history directly, including when stepping backwards. No render
// frame history enters the plot or the arrows.
export type ForceSample = {
  at:number; string:number; normal:boolean; traction:Float32Array; slip:Float32Array;
  parallel:Float32Array[]; perpendicular?:Float32Array[]; rate:number;
  bowPeak:number; linkPeak:number; contact:string; levels:number[];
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
const names=["D₃","G₂","C₂","A₃"];
const tau=Math.PI*2;
function signed(n:number) {
  return (Math.abs(n)<.0005?"":n<0?"−":"+")+Math.abs(n).toFixed(3);
}

export function forcePlate(layer:HTMLCanvasElement, camera:T.OrthographicCamera) {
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
    const v=project(p.clone().addScaledVector(axis,camera.top*.49*scale)).sub(a);
    const length=v.length(),r=w<475?5:7;
    const glow=ctx.createRadialGradient(a.x,a.y,0,a.x,a.y,4*r);
    glow.addColorStop(0,color+"a6");glow.addColorStop(1,color+"00");
    ctx.fillStyle=glow;ring(a,4*r);ctx.fill();
    ctx.strokeStyle="#071119bc";ctx.lineWidth=4;ring(a,r);ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.stroke();
    ctx.fillStyle=color;ring(a,2.3);ctx.fill();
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
      ctx.strokeStyle=ink;ctx.lineWidth=1.35;ctx.stroke();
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
    const range=w>=605 && trace && phaseWindow(trace.x,trace.y,trace.signal.at,trace.signal.rate);
    const large=range && range.start<trace.signal.at && (range.spanX>0 || range.spanY>0);
    const width=large?154:109, height=large?163:52;
    const x=left?14:w-width-14, y=left?Math.max(45,h*.15):h-height-63;
    const join=new T.Vector2(x+(left?width:0),y+(left?height-14:14));
    const end=join.clone().sub(p);
    ctx.save();
    if(end.length()>16){
      const b=join.clone();b.x+=left?16:-16;
      const a=p.clone().lerp(b,Math.min(1,9/p.distanceTo(b)));
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.lineTo(join.x,join.y);
      ctx.strokeStyle="#03091299";ctx.lineWidth=2.7;ctx.stroke();
      ctx.strokeStyle=color+"ad";ctx.lineWidth=1;ctx.stroke();
    }
    ctx.translate(x,y);
    ctx.fillStyle="#09121cee";ctx.beginPath();ctx.roundRect(0,0,width,height,8);ctx.fill();
    ctx.strokeStyle=color+"50";ctx.lineWidth=1;ctx.stroke();
    ctx.fillStyle=color;ctx.font='600 11px "Inter Variable", sans-serif';
    ctx.fillText(title,11,18,width-18);
    ctx.fillStyle="white";ctx.font='15px "JetBrains Mono", monospace';
    ctx.fillText(value,10,39,width-16);
    if(large){
      ctx.fillStyle=color;ctx.font='10px "JetBrains Mono", monospace';
      ctx.fillText(trace.label,11,62,width-18);
      ctx.translate(11,68);portrait(trace.x,trace.y,trace.signal.at,color,trace.units,range);
    }
    ctx.restore();
  }
  return (lens:string,probe:ForceSample|undefined,bow:T.Vector3,angle:number,
    notches:T.Vector3[],axes:number[],feet:T.Vector3[],load:number,heat:boolean)=>{
    w=layer.clientWidth;h=layer.clientHeight;
    if(!(w&&h))return;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    if(layer.width!==Math.round(w*dpr)||layer.height!==Math.round(h*dpr)){
      layer.width=Math.round(w*dpr);layer.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    if(!probe || lens==="air" || lens==="spectrum" || layer.hidden)return;
    const {at,string,normal,traction,parallel,perpendicular,slip}=probe;
    if(lens==="inside"){
      const scale=Math.tanh(load/1.4);
      const centre=project(feet[0]!.clone().lerp(feet[1]!,.5));
      const x=project(feet[1]!).sub(centre).multiplyScalar(1.9);
      const z=project(feet[1]!.clone().add(new T.Vector3(0,0,.067))).sub(project(feet[1]!));
      const atAngle=(t:number)=>centre.clone().addScaledVector(x,Math.cos(t)).addScaledVector(z,Math.sin(t));
      // Positive torque about Y carries the +X foot toward −Z.
      ctx.setLineDash([3,4]);ctx.strokeStyle="#e0efffb0";ctx.lineWidth=1;
      ctx.beginPath();
      for(let i=0;i<=64;i++){const p=atAngle(i*tau/64);ctx.lineTo(p.x,p.y)}
      ctx.stroke();ctx.setLineDash([]);
      if(Math.abs(scale)>.005) {
        ctx.lineWidth=3;ctx.strokeStyle=scale>0?honey:ice;ctx.beginPath();
        for(let i=0;i<=32;i++){const p=atAngle(-i*scale*Math.PI/32);ctx.lineTo(p.x,p.y)}
        ctx.stroke();
      }
      arrow(feet[0]!,-Math.PI/2,scale,honey);
      arrow(feet[1]!,-Math.PI/2,-scale,ice);
      return;
    }
    const selected=normal && perpendicular?perpendicular:parallel;
    const pull=traction[at]!, reaction=selected[string]![at]!;
    const a=arrow(bow,angle,pull/probe.bowPeak,honey);
    const b=arrow(notches[string]!,axes[string+(normal?4:0)]!,reaction/probe.linkPeak,jade);
    if(heat || (w<470 && lens!=="whole"))return;
    leader(a,true,"Bow · "+probe.contact,signed(pull)+" N",honey,lens==="whole"?
      {x:traction,y:slip,signal:probe,units:"m/s",label:"Pull × slip · 24 ms"}:undefined);
    leader(b,false,names[string]+" · "+(normal?"Normal":"Reaction"),signed(reaction)+" N",jade,
      lens==="whole" && perpendicular ? {x:parallel[string]!,y:perpendicular[string]!,signal:probe,
        units:"N",label:"Along × normal · 24 ms"} : undefined);
  };
}
