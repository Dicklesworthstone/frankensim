import * as T from "three";
import {palm} from "./celloHands";
import type {Posture} from "./celloAnatomy";

// Two views into the same deformed geometry. An independent camera pair
// keeps the contacts readable while the main view orbits or changes scale.
// One multisampled buffer, no second player, clock or streamed pose.
export function handStudies(canvas:HTMLCanvasElement,scene:T.Scene,group:T.Group){
  const strip=document.createElement("div");
  strip.className="handStudies";
  strip.hidden=true;
  const live=canvas.id==="instrument";
  function panel(label:string,view:number){
    const button=document.createElement("button");
    button.type="button";
    button.title=view===8?"Inspect the bow grip · sum of four finger loads":
      "Inspect the stopping hand · string and finger, from 1 (index) to 4 (little)";
    button.setAttribute("aria-label",button.title);
    button.onclick=()=>{
      const target=live?document.querySelector<HTMLButtonElement>('#angles [data-view="'+view+'"]'):
        document.querySelectorAll<HTMLButtonElement>("#views button")[view+1];
      target?.click();
      target?.focus({preventScroll:true});
    };
    const title=document.createElement("span"),number=document.createElement("b");
    const image=document.createElement("canvas");
    title.append(label,number);
    button.append(image,title);
    strip.append(button);
    return {button,number,image,ctx:image.getContext("2d")!};
  }
  const bow=panel("Bow wrist",8),left=panel("Fingertips",9);
  canvas.parentElement!.append(strip);
  const lens=new T.PerspectiveCamera(25,1,.006,.68);
  let render:T.WebGLRenderer|undefined;
  let last:Posture|undefined,current:Posture|undefined;
  let failed=false;

  function draw(body:Posture|undefined){
    current=body;
    if(!body||failed){
      if(!strip.hidden)strip.hidden=true;
      last=undefined;
      return;
    }
    if(!render){
      const buffer=document.createElement("canvas");
      const context=buffer.getContext("webgl2",{alpha:true,antialias:true});
      if(!context){failed=true;return}
      render=new T.WebGLRenderer({canvas:buffer,context,alpha:true,antialias:true});
      render.toneMapping=T.ACESFilmicToneMapping;
      render.toneMappingExposure=.72;
      buffer.addEventListener("webglcontextrestored",()=>{last=undefined;draw(current)});
    }
    if(strip.hidden)strip.hidden=false;
    const w=bow.image.clientWidth,h=bow.image.clientHeight;
    if(!w||!h)return;
    const density=Math.min(Math.max(1.6,devicePixelRatio),2.5,920/w);
    const cols=Math.round(w*density),rows=Math.round(h*density);
    if(cols!==bow.image.width||rows!==bow.image.height){
      render.setSize(cols,rows,false);
      for(const p of [bow,left]){p.image.width=cols;p.image.height=rows}
      lens.aspect=cols/rows;lens.updateProjectionMatrix();
    }else if(body===last)return;
    last=body;
    const {right,along}=body;
    const V=T.Vector3;
    const camera=(p:typeof bow,centre:T.Vector3,normal:T.Vector3,east:T.Vector3,width:number,height:number)=>{
      const distance=Math.max(width/lens.aspect,height)/(2*Math.tan(lens.fov*Math.PI/360));
      const target=centre.applyMatrix4(group.matrixWorld);
      normal.transformDirection(group.matrixWorld);
      lens.up.crossVectors(normal,east.transformDirection(group.matrixWorld)).normalize();
      lens.position.copy(target).addScaledVector(normal,distance);
      lens.lookAt(target);
      render!.render(scene,lens);
      p.ctx.clearRect(0,0,cols,rows);
      p.ctx.drawImage(render!.domElement,0,0);
    };
    const {dorsal,across,forward}=palm(right);
    const arm=right.wrist.clone().sub(right.elbow).normalize();
    const back=dorsal.clone().projectOnPlane(arm).normalize();
    const centre=right.wrist.clone().addScaledVector(arm,-.040);
    camera(bow,centre,back.lerp(dorsal,.42).addScaledVector(across,-.73),
      arm.clone().lerp(forward,.19).addScaledVector(across,-.18),.207,.086);
    const grip=right.digits.slice(0,4).reduce((sum,d)=>sum+d.probe.force,0);
    bow.number.textContent=grip.toFixed(1)+" N";
    const pads=body.left.digits.slice(0,4);
    const mid=pads[0]!.contact.clone().lerp(pads[3]!.contact,.5).addScaledVector(body.up,.008);
    const extent=pads[0]!.contact.distanceTo(pads[3]!.contact);
    camera(left,mid,new V(-1,-.32,1.15),along.clone().negate().addScaledVector(body.up,.295),
      Math.max(.103,extent+.032),.056);
    const labels:string[]=[];
    for(const [i,pad] of pads.entries()){
      if(!pad.probe.mask||pad.probe.force<=0)continue;
      const notes=[..."GDAE"].filter((_,j)=>pad.probe.mask&(1<<j)).join("");
      labels.push(notes+"·"+(i+1));
      const q=pad.contact.clone().applyMatrix4(group.matrixWorld).project(lens);
      const x=(1+q.x)*cols/2,y=(1-q.y)*rows/2;
      const r=rows*.0074*lens.projectionMatrix.elements[5]/(2*lens.position.distanceTo(
        pad.contact.clone().applyMatrix4(group.matrixWorld)));
      const c=left.ctx;
      c.beginPath();c.arc(x,y,r,0,2*Math.PI);
      c.strokeStyle="#271708df";c.lineWidth=3*density;c.stroke();
      c.strokeStyle="#ffe398";c.lineWidth=1.45*density;c.stroke();
    }
    left.number.textContent=labels.join("  ")||"Free";
  }
  return {draw,layout(side:boolean){strip.classList.toggle("side",side)},dispose(){render?.dispose()}};
}
