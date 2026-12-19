// Offscreen cover art. Use the studio's actual drillings, mouthpiece and trim.
import * as T from "three";
import {model} from "../src/tin-whistle/model.ts";

function lights(){
  const w=512,h=256,pixels=new Uint16Array(4*w*h);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const u=i/w*Math.PI*2,v=(j/h-.5)*Math.PI;
    const strip=(a,s)=>Math.exp(-(((v-a)/s)**4));
    const glint=strip(.68,.18)*(3+11*Math.cos(u)**2)+strip(.22,.032)*8+strip(1.13,.045)*12;
    const amber=strip(-.47,.145)*4+strip(-1.06,.04)*7;
    const jade=strip(-.81,.073)*.87+strip(.39,.13)*.32;
    const rgb=[.016+glint+amber,.025+glint*.95+amber*.57+jade,.025+glint*.82+amber*.28+jade*.85,1];
    for(let k=0;k<4;k++)pixels[4*(j*w+i)+k]=T.DataUtils.toHalfFloat(rgb[k]);
  }
  const env=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;env.needsUpdate=true;
  return env;
}

function portrait(g,head,row){
  const scene=new T.Scene();
  scene.environment=lights();scene.environmentIntensity=.6;
  const lamp=(x,y,z,color,intensity)=>{
    const light=new T.DirectionalLight(color,intensity);
    light.position.set(x,y,z);scene.add(light);
  };
  lamp(-150,180,80,0xfff3d2,1.25);
  lamp(200,80,-150,0xffae51,5);
  lamp(-160,-80,-100,0x56ffe6,4);
  const subject=model(new Float32Array(g),head,true);
  subject.display("whistle",new Float32Array(row));
  // The inside of the bore is in shadow even in the bright rim light.
  for(const mesh of subject.group.children[0].children){
    if(mesh.material.vertexColors)mesh.material.onBeforeCompile=shader=>{
      shader.fragmentShader=shader.fragmentShader.replace("#include <opaque_fragment>",
        "outgoingLight *= 0.018 + smoothstep(0.0, 0.44, vColor.r);\n#include <opaque_fragment>");
    };
  }
  const pivot=new T.Group();
  scene.add(pivot);pivot.add(subject.group);
  subject.group.position.x=-30;
  pivot.rotation.set(1.48,.94,3.78,"ZYX");
  const camera=new T.PerspectiveCamera(22.1,1200/630,1,2000);
  camera.position.z=243;
  camera.setViewOffset(1200,630,600-887,315-254,1200,630);
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true});
  renderer.setSize(2400,1260);
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=.78;
  renderer.render(scene,camera);
  return renderer.domElement;
}

function background(ctx){
  const glow=(x,y,r,color)=>{
    const grad=ctx.createRadialGradient(x,y,0,x,y,r);
    grad.addColorStop(0,color);grad.addColorStop(1,"transparent");
    ctx.fillStyle=grad;ctx.fillRect(0,0,1200,630);
  };
  ctx.fillStyle="#041619";ctx.fillRect(0,0,1200,630);
  glow(775,145,755,"#116460");glow(980,420,550,"#0c4d4a");glow(1030,129,346,"#d99951");
  glow(0,360,675,"#070e16");
  let seed=119;
  const random=()=>((seed=Math.imul(1664525,seed)+1013904223)>>>0)/4294967296;
  for(let i=0;i<1300;i++){
    const x=410+random()*800,y=random()*630,r=.3+random()**5*1.6;
    ctx.fillStyle=x+y>1230?"#ffd091":"#92ffe3";
    ctx.globalAlpha=random()**2*.52*Math.min(1,(x-410)/230);
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
  }
  ctx.globalAlpha=1;
}

// Consecutive profiles of the 111 axial pressures. Distance runs across
// the plate, and the time axis recedes diagonally. The lines are scaled
// for the cover, so their height is qualitative.
function ridges(ctx,profiles){
  const ink=ctx.createLinearGradient(504,0,1180,0);
  for(const [x,c] of [[0,"#36dec100"],[.26,"#91fff0"],[.52,"#42eecd"],[.8,"#ffcb68"],[1,"#ff9641"]])
    ink.addColorStop(x,c);
  const peak=Math.max(...profiles.flat().map(Math.abs));
  ctx.strokeStyle=ink;
  for(const [j,profile] of profiles.entries()){
    const t=j/(profiles.length-1);
    ctx.beginPath();
    for(const [i,p] of profile.entries()){
      const x=444+i*8+123*t;
      const y=242+198*t-169*p/peak;
      ctx.lineTo(x,y);
    }
    ctx.lineWidth=j%12?1.1:2;
    ctx.globalAlpha=j%12?.41:1;ctx.stroke();
  }
  ctx.globalAlpha=1;
}

window.paint=async({geometry,profiles,row})=>{
  const mesh=await fetch("/mesh",{signal:AbortSignal.timeout(15000)});
  if(!mesh.ok)throw Error("Could not load the whistle mesh");
  const hero=portrait(geometry,await mesh.arrayBuffer(),row);
  const plate=document.createElement("canvas");plate.width=2400;plate.height=1260;
  const ctx=plate.getContext("2d");ctx.scale(2,2);
  background(ctx);ridges(ctx,profiles);
  ctx.shadowColor="#000b";ctx.shadowBlur=52;ctx.shadowOffsetY=29;
  ctx.drawImage(hero,0,0,1200,630);
  ctx.shadowColor="transparent";
  const result=document.createElement("canvas");result.width=1200;result.height=630;
  const down=result.getContext("2d");
  down.imageSmoothingQuality="high";down.drawImage(plate,0,0,1200,630);
  return result.toDataURL();
};
