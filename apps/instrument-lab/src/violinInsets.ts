import * as T from "three";
import {palm,wristFrame,type Layer} from "./celloHands";
import type {Posture} from "./celloAnatomy";
import {palette} from "./violinReplay";

// Two views into the same deformed geometry. An independent camera pair
// keeps the contacts readable while the main view orbits or changes scale.
// One multisampled buffer, no second player, clock or streamed pose.
export function handStudies(canvas:HTMLCanvasElement,scene:T.Scene,group:T.Group,strings:T.Mesh[][]){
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
  const ink=palette.map(color=>new T.MeshBasicMaterial({color,toneMapped:false}));
  let render:T.WebGLRenderer|undefined;
  let last:Posture|undefined,current:Posture|undefined;
  let layer:Layer="tendons";
  let failed=false;

  function draw(body:Posture|undefined,tissue:Layer=layer,stage?:T.WebGLRenderer){
    if(tissue!==layer){layer=tissue;last=undefined}
    current=body;
    if(!body||failed){
      if(!strip.hidden)strip.hidden=true;
      last=undefined;
      return;
    }
    if(!render&&!stage){
      const buffer=document.createElement("canvas");
      const context=buffer.getContext("webgl2",{alpha:true,antialias:true});
      if(!context){failed=true;return}
      render=new T.WebGLRenderer({canvas:buffer,context,alpha:true,antialias:true});
      render.toneMapping=T.ACESFilmicToneMapping;
      render.toneMappingExposure=.61;
      buffer.addEventListener("webglcontextrestored",()=>{last=undefined;draw(current)});
    }
    if(strip.hidden)strip.hidden=false;
    const w=bow.image.clientWidth,h=bow.image.clientHeight;
    if(!w||!h)return;
    const density=Math.min(Math.max(1.6,devicePixelRatio),2.5,920/w,
      stage?canvas.width/w:Infinity,stage?canvas.height/h:Infinity);
    const cols=Math.round(w*density),rows=Math.round(h*density);
    if(cols!==bow.image.width||rows!==bow.image.height){
      if(!stage)render!.setSize(cols,rows,false);
      for(const p of [bow,left]){p.image.width=cols;p.image.height=rows}
      lens.aspect=cols/rows;
    }else if(body===last)return;
    last=body;
    // Three increments its upload frame AFTER collecting the main
    // draw list, then stamps the shadow casters with that new frame.
    // The first shadowless lens would reuse the previous arm vertices
    // with the new wrist camera. At a seek or return to rest the entire
    // forearm can then be outside the image. Start a fresh upload frame
    // for the shared WebGL renderer before either study reads the pose.
    if(stage?.shadowMap.enabled)stage.info.render.frame++;
    const {right,along}=body;
    const V=T.Vector3;
    const camera=(p:typeof bow,centre:T.Vector3,normal:T.Vector3,east:T.Vector3,width:number,height:number)=>{
      const distance=Math.max(width/lens.aspect,height)/(2*Math.tan(lens.fov*Math.PI/360));
      // Cut a hand-sized slice around the moving joint. The chest can
      // otherwise pass between the wrist lens and the extensor tendons
      // when the frog is close to the player's shoulder.
      lens.near=Math.max(.004,distance-.065);
      lens.far=distance+.095;
      lens.updateProjectionMatrix();
      const target=centre.applyMatrix4(group.matrixWorld);
      normal.transformDirection(group.matrixWorld);
      lens.up.crossVectors(normal,east.transformDirection(group.matrixWorld)).normalize();
      lens.position.copy(target).addScaledVector(normal,distance);
      lens.lookAt(target);
      p.ctx.clearRect(0,0,cols,rows);
      if(stage){
        // Draw into the lower left before the main pass. On a WebGL phone
        // this shares all the original vertex buffers, textures and shaders.
        const viewport=stage.getViewport(new T.Vector4()),ratio=stage.getPixelRatio();
        const exposure=stage.toneMappingExposure,shadows=stage.shadowMap.enabled;
        try{
          stage.setViewport(0,0,cols/ratio,rows/ratio);
          stage.toneMappingExposure=.61;
          stage.shadowMap.enabled=false;
          stage.render(scene,lens);
          p.ctx.drawImage(canvas,0,canvas.height-rows,cols,rows,0,0,cols,rows);
        }finally{
          stage.setViewport(viewport);
          stage.toneMappingExposure=exposure;
          stage.shadowMap.enabled=shadows;
        }
      }else{
        render!.render(scene,lens);
        p.ctx.drawImage(render!.domElement,0,0);
      }
    };
    const {dorsal,across,forward}=palm(right);
    const frame=wristFrame(right);
    const arm=frame.shaft.clone().negate();
    const centre=frame.arm(32,0,4);
    camera(bow,centre,frame.back.clone().lerp(dorsal,.34).addScaledVector(across,-.41),
      arm.lerp(forward,.17).addScaledVector(across,-.09),.168,.083);
    // These leaders project real, moving landmarks. Keep the type
    // steady even as the hand rolls over the bridge between strings.
    if(w>=129 && h>=61){
      function locate(name:string,point:T.Vector3,top:boolean,endSide=top){
        const c=bow.ctx;
        const at=point.applyMatrix4(group.matrixWorld).project(lens);
        const x=(1+at.x)*cols/2,y=(1-at.y)*rows/2;
        const size=Math.min(13,Math.max(w<180?9:10,w*.043))*density;
        c.save();
        c.font="550 "+size+"px system-ui,sans-serif";
        const length=c.measureText(name).width;
        const start=endSide?cols-length-size*.7:size*.7;
        const base=top?size*1.42:rows-size*.64;
        const end=top?base+size*.36:base-size*1.25;
        const elbow=start+(endSide?.68:.36)*length;
        c.lineJoin="round";
        c.beginPath();c.moveTo(x,y);c.lineTo(elbow,end+.32*(y-end));c.lineTo(elbow,end);
        c.strokeStyle="#0a171bbc";c.lineWidth=2.5*density;c.stroke();
        c.strokeStyle="#ffe4ae";c.lineWidth=density;c.stroke();
        c.beginPath();c.arc(x,y,2.3*density,0,2*Math.PI);c.fillStyle="#ffe4ae";c.fill();
        c.strokeStyle="#321b10";c.stroke();
        c.lineWidth=3*density;c.strokeStyle="#071319e0";c.strokeText(name,start,base);
        c.fillStyle="#fff0d1";c.fillText(name,start,base);c.restore();
      }
      if(layer==="tendons"){
        locate("Extensors",frame.arm(98,-13,16),false);
        locate("Retinaculum",frame.roof(-.3),true);
      }else{
        locate("Radius",frame.arm(69,-11,0),false);
        locate("Ulna",frame.arm(27,14,0),true);
      }
      locate("Ligaments",frame.ligament.clone(),false,true);
    }
    const grip=right.digits.slice(0,4).reduce((sum,d)=>sum+d.probe.force,0);
    const bend=Math.round(frame.extension);
    const angle=bend===0?"0°":Math.abs(bend)+"° "+(bend<0?"flex":"ext");
    bow.number.textContent=(w>=214?angle+" · ":"")+grip.toFixed(1)+" N";
    bow.button.title="Inspect the bow grip · wrist "+(bend<0?"flexion":"extension")+" "+
      Math.abs(bend)+"° · sum of four finger loads "+grip.toFixed(1)+" N";
    const pads=body.left.digits.slice(0,4);
    const mid=pads[0]!.contact.clone().lerp(pads[3]!.contact,.5).addScaledVector(body.up,.008);
    const extent=pads[0]!.contact.distanceTo(pads[3]!.contact);
    // Light the wire itself, including its bend beneath the pad. A line
    // painted on the canvas would appear to cut through the fingertip.
    const held=pads.reduce((mask,p)=>p.probe.force>0?mask|p.probe.mask:mask,0);
    const saved=new Map<T.Mesh,T.Mesh["material"]>();
    try{
      strings.forEach((spans,i)=>{
        if(held&(1<<i))for(const span of spans)if(span.visible){
          saved.set(span,span.material);
          span.material=ink[i]!;
        }
      });
      camera(left,mid,new V(-1,-.26,1.01),along.clone().negate().addScaledVector(body.up,.23),
        Math.max(.097,extent+.037),.054);
    }finally{
      for(const [span,material] of saved)span.material=material;
    }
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
      const radius=Math.min(r*.55,8*density);
      const cx=x-.66*r,cy=y-.77*r;
      c.beginPath();c.arc(cx,cy,radius,0,2*Math.PI);
      c.fillStyle="#ffe398";c.fill();
      c.save();
      c.textAlign="center";c.textBaseline="middle";c.fillStyle="#241309";
      c.font="700 "+1.52*radius+"px system-ui,sans-serif";
      c.fillText(String(i+1),cx,cy);c.restore();
    }
    left.number.textContent=labels.join("  ")||"Free";
  }
  return {draw,layout(side:boolean){strip.classList.toggle("side",side)},dispose(){
    ink.forEach(m=>m.dispose());render?.dispose();
  }};
}
