// The picture: one scene in millimetres, one camera that orbits a named place, and the two renderers of the lab.
// Every moving quantity comes from the solve through `Frame`; the stage itself adds only light and the room behind.
import * as T from "three";
import {recitalRenderer,sample,stillSamples} from "../recitalRenderer";
import {trumpet,mouth,type Bore,type Finish,type Flex,type Trumpet} from "./model";
import {airway,lungs,NAMES,xray,type Lips} from "./anatomy";
import {player,type Player} from "./player";
import {shade} from "./plots";
import {BODY} from "./take";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {PI,sin,cos,max,min,abs,exp,tan,atan2,hypot}=Math;
type GPURenderer=T.WebGLRenderer&{init():Promise<void>;renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;onDeviceLost:(info:{message:string})=>void};
type Factory={createWebGPURendererClass(lib:typeof import("three/webgpu"),options:object):new(o:T.WebGLRendererParameters)=>GPURenderer};
const [load]=Object.values(import.meta.glob<Factory>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

/** What the solve says at one instant. Pressures are Pa at the solver's own nodes. */
export type Frame={
  pistons:readonly[number,number,number];
  /** Bore distance (mm) to pressure, or undefined when no field is shown. */
  field?:{chain:(s:number)=>number;loops:((s:number)=>number)[];scale:number};
  /** The bell's motion, enlarged, or undefined when the metal is drawn at rest. */
  bell?:Flex;
  /** How much of the player is shown: the hands, the whole body closed or opened, the bones of the hands, or the mouth or the chest alone. */
  player?:"none"|"hands"|"body"|"inside"|"bones"|"mouth"|"chest";
  /** The player's body (`BODY` in take.ts) and the lips, needed for the last four. Until the body is there, an opened player stays closed. */
  body?:Float32Array;lips?:Lips;
  /** Width in pixels at the right that a graph covers: the picture is centred in what is left. */
  covered?:number;
  /** The same at the bottom and at the top, on a narrow screen. */
  below?:number;above?:number;
  /** The piece stands still, so there is time for a finer picture. */
  still?:boolean;
};
export type Focus="player"|"inside"|"hands"|"face"|"whole"|"valves"|"bell"|"cup"|"slide"|"mark"|"plate"|"mouth"|"chest"|"bones";

/** Church light for polished metal: tall windows on one side, candles on the other, a dark floor. */
function reflections(){
  const W=1024,H=512,data=new Uint16Array(W*H*4);
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
    const x=i/W,y=j/H,box=(u:number,t:number,w:number,h:number,s=8)=>exp(-((abs((x-u)/w))**s+(abs((y-t)/h))**s));
    let r=.030+.035*y,g=.032+.030*y,b=.040+.024*y;
    // Two broad windows, cool daylight. A tall polished cylinder shows the whole horizon at once: more windows read as flutes.
    for(let k=0;k<2;k++){
      const q=box(.14+.17*k,.60,.042,.18,6);
      r+=2.9*q;g+=3.4*q;b+=4.2*q;
    }
    // One broad soft light over the player and a warm low bank opposite.
    const top=box(.30,.93,.24,.055,6),warm=box(.74,.60,.075,.12,6),low=box(.90,.38,.05,.05,4);
    r+=5.2*top+5.0*warm+2.2*low;g+=5.0*top+3.5*warm+1.3*low;b+=4.7*top+1.9*warm+.5*low;
    // Two dark piers and the dark floor give the metal something to bend.
    const pier=1-.55*(box(.045,.5,.012,.6,6)+box(.56,.5,.03,.6,6)+box(.985,.5,.02,.6,6)),shade=pier*(y<.44?.5+.5*(y/.44)**2:1),k=4*(j*W+i);
    data[k]=T.DataUtils.toHalfFloat(r*shade);data[k+1]=T.DataUtils.toHalfFloat(g*shade);data[k+2]=T.DataUtils.toHalfFloat(b*shade);data[k+3]=T.DataUtils.toHalfFloat(1);
  }
  const t=new T.DataTexture(data,W,H,T.RGBAFormat,T.HalfFloatType);
  t.mapping=T.EquirectangularReflectionMapping;t.magFilter=t.minFilter=T.LinearFilter;t.needsUpdate=true;
  return t;
}

/** Pressure to colour: blue below the room's pressure, sand at it, red above. */
const low=new T.Color(0x1756c9),still=new T.Color(0xefe6d2),high=new T.Color(0xd52a16);
export function tint(p:number,scale:number,out=new T.Color()){
  const u=T.MathUtils.clamp(p/scale,-1,1),k=abs(u)**.72;
  return out.copy(still).lerp(u<0?low:high,k);
}

type View={at:V;r:number;yaw:number;pitch:number;wide?:number};
export async function stage(canvas:HTMLCanvasElement,still:HTMLCanvasElement,status:HTMLElement){
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(30,1,4,6000);
  scene.environment=reflections();scene.environmentIntensity=.92;
  const lamp=(x:number,y:number,z:number,color:number,power:number)=>{
    const l=new T.DirectionalLight(color,power);l.position.set(x,y,z).normalize().multiplyScalar(1200);scene.add(l,l.target);return l;
  };
  const key=lamp(.35,1,-.75,0xfff0dc,2.5);lamp(-.8,.35,.9,0xa9cdf5,1.25);lamp(.9,-.25,.4,0xffb980,.55);
  scene.add(new T.HemisphereLight(0xe9eefc,0x3a2c22,.42));
  key.castShadow=true;key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-330,right:330,bottom:-330,top:330,near:300,far:2600});
  // The edge is drawn with five samples turned at random: any wider and its grain shows where it cuts the lamp's light inside the bell.
  key.shadow.bias=-.0001;key.shadow.normalBias=.35;key.shadow.radius=2.5;
  const webgl=key.shadow,webgpu=key.shadow.clone();

  let fast:T.WebGLRenderer|undefined,native:GPURenderer|undefined,gpu:GPURenderer|undefined,pending:Promise<void>|undefined;
  // `late`: something was asked for while a picture was still being drawn.
  let w=0,h=0,density=0,dirty=true,late=false;
  // A picture that stands still is taken five times, each a fraction of a pixel aside, and `still` shows their mean over the moving picture.
  const mix=still.getContext("2d");
  let exposed=0,timer=0;
  function rest(on:boolean){
    if(!on){clearTimeout(timer);timer=0;}
    else if(mix&&!timer&&exposed<stillSamples)timer=window.setTimeout(expose,exposed?24:120);
  }
  function expose(){
    timer=0;
    const engine=gpu??fast;
    if(!engine||pending||dirty)return;
    const from=engine.domElement,{width,height}=from;
    const add=()=>{
      if(still.width!==width||still.height!==height){still.width=width;still.height=height;}
      if(exposed){mix!.globalCompositeOperation="destination-out";mix!.globalAlpha=1/(exposed+1);mix!.fillRect(0,0,width,height);}
      mix!.globalCompositeOperation=exposed?"lighter":"copy";mix!.globalAlpha=1/(exposed+1);mix!.drawImage(from,0,0);
      still.hidden=false;canvas.dataset.samples=String(++exposed);rest(true);
    };
    sample(camera,width,height,exposed);
    if(gpu){
      const device=gpu;
      // This renderer reads the camera a moment after the call, so the shift is taken back only when the picture is there.
      pending=device.renderAsync(scene,camera).then(()=>{if(device===gpu&&!dirty)add();}).catch(e=>{if(device===gpu)fallback(e);}).finally(()=>{pending=undefined;camera.updateProjectionMatrix();});
    }else{engine.render(scene,camera);camera.updateProjectionMatrix();add();}
  }
  const api=(navigator as Navigator&{gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const studio="FrankenThreeD · WebGPU",quick="WebGL 2 · Fast";
  const choice=recitalRenderer(canvas,status,!!(api&&load),studio);
  function activate(device?:GPURenderer){
    gpu=device;key.shadow=device?webgpu:webgl;
    camera.coordinateSystem=key.shadow.camera.coordinateSystem=device?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix();density=0;dirty=true;rest(false);
  }
  function fallback(error:unknown){
    console.warn("Trumpet: WebGPU unavailable",error);choice.unavailable();
    const failed=native;native=pending=undefined;activate();failed?.dispose();
    if(!fast)status.textContent="3D unavailable · audio and graphs only";
  }
  async function install(){
    if(!api||!load)throw Error("No WebGPU");
    const [adapter,{createWebGPURendererClass},lib]=await Promise.all([api.requestAdapter(),load(),import("three/webgpu")]);
    if(!adapter)throw Error("No WebGPU adapter");
    const GPU=createWebGPURendererClass(lib,{firstAdapter:{gpu:api,adapter},maxDraws:512,visualPreset:"studio",forwardStudio:true,
      visualStaging:"none",autoIbl:"none",skinScattering:true});
    const r=native=new GPU({canvas:choice.film,alpha:true,antialias:true});
    r.toneMapping=T.AgXToneMapping;r.toneMappingExposure=1.15;
    await r.init();
    r.shadowMap.enabled=true;r.shadowMap.type=T.PCFShadowMap;
    r.onDeviceLost=info=>{if(native===r)fallback(info.message);};
    return r;
  }
  try{
    fast=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    fast.toneMapping=T.AgXToneMapping;fast.toneMappingExposure=1.15;
    fast.shadowMap.enabled=true;fast.shadowMap.type=T.PCFShadowMap;
    canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();if(!gpu)status.textContent="Waiting for graphics…";});
    canvas.addEventListener("webglcontextrestored",()=>{dirty=true;});
  }catch{if(!api||!load)return;}
  if(fast){
    activate();
    choice.bind(async on=>{
      try{if(!on)await pending;activate(on?native??await install():undefined);}catch(e){fallback(e);}
    });
  }else{
    try{activate(await install());}catch(e){fallback(e);return;}
  }
  const present=(on:boolean)=>{
    choice.show(on);const label=on?studio:quick;
    if(status.textContent!==label)status.textContent=label;
    canvas.dataset.renderer=label;canvas.dataset.ready??="1";canvas.dataset.samples="1";
    still.hidden=true;
  };

  let head:ReturnType<typeof airway>|undefined,trunk:ReturnType<typeof lungs>|undefined,skeleton:ReturnType<typeof xray>|undefined;
  let horn:Trumpet|undefined,coat:Finish="silver",who:Player|undefined,focus:Focus="whole",zoom=1,yaw=0,pitch=0,open=false,bent=false,shown="",posed="",covered=0,below=0,above=0;
  const target=v(),drift=v();
  const places=():Record<Focus,View>=>{
    const l=horn!.layout,m=mouth();
    return{
      player:{at:v(105,-40,0),r:330,wide:440,yaw:.72,pitch:.06},
      // The head is cut from the player's right. From a little above, neither arm stands before the throat, and the lungs show between the collar bones.
      inside:{at:v(125,-79,0),r:338,wide:385,yaw:2.98,pitch:.2},
      face:{at:mouth().add(v(4,4,0)),r:62,yaw:.35,pitch:.12},
      hands:{at:v(238,40,0),r:150,yaw:2.65,pitch:.42},
      whole:{at:v(l.rim/2+6,28,0),r:112,wide:304,yaw:-.36,pitch:.16},
      valves:{at:v(262,46,-4),r:116,yaw:-.62,pitch:.24},
      bell:{at:v(l.rim-72,55,-21),r:98,yaw:.92,pitch:.12},
      cup:{at:v(22,m.y,m.z),r:34,yaw:-2.05,pitch:.26},
      slide:{at:v(l.slideBow-32,24,4),r:74,yaw:2.72,pitch:.18},
      mark:{at:v(l.rim-76,55,-38),r:62,yaw:.06,pitch:.05},
      plate:{at:v(l.slideBow-60,25,8),r:32,wide:46,yaw:2.86,pitch:.12},
      // From the player's right, so that the breath runs to the right as it does in the flat views.
      mouth:{at:v(-17,-3,-8),r:38,wide:50,yaw:PI,pitch:.05},
      bones:{at:v(212,88,14),r:104,wide:122,yaw:2.42,pitch:.3},
      chest:{at:v(-20,17,0),r:212,yaw:1.98,pitch:.05},
    };
  };
  function reset(next:Focus=focus){
    focus=next;if(!horn)return;
    const p=places()[next];target.copy(p.at);drift.set(0,0,0);zoom=1;yaw=p.yaw;pitch=p.pitch;dirty=true;
  }
  function build(bore:Bore,finish:Finish){
    const kept=horn&&{target:target.clone(),drift:drift.clone(),zoom,yaw,pitch};
    if(horn){scene.remove(horn.root);horn.dispose();}
    if(who){scene.remove(who.root);who.dispose();who=undefined;}
    if(finish!==coat)head?.plate(finish);
    coat=finish;horn=trumpet(bore,finish);horn.cut(open);scene.add(horn.root);shown=posed="";
    if(kept){target.copy(kept.target);drift.copy(kept.drift);({zoom,yaw,pitch}=kept);}else reset();
    dirty=true;
  }

  /** Build the player, the mouth, the chest or the opened player and compile its materials before a view asks for it, one at a call, at moments when the page has nothing else to do. False once nothing is left. */
  function foresee(){
    if(!horn||!fast)return false;
    const next=!who?who=player(horn):!head?head=airway(horn.bore,coat):!trunk?trunk=lungs():undefined;
    if(next){next.root.visible=false;scene.add(next.root);}
    const made=next?.root??who!.open();
    if(!made)return false;
    void fast.compileAsync(made,camera,scene);
    return true;
  }

  // Yaw 0 looks from the player's left, where the maker's mark is, with the bell to the left.
  const aim=()=>{
    if(covered||below||above)camera.setViewOffset(w,h,covered/2,(below-above)/2,w,h);else if(camera.view)camera.clearViewOffset();
    const p=places()[focus],r=p.r/zoom,half=camera.fov*PI/360,need=max(r/sin(Math.atan(tan(half)*(h-below-above)/h)),(p.wide??p.r)/zoom/sin(Math.atan(tan(half)*(w-covered)/h))*.985);
    const d=v(sin(yaw)*cos(pitch),sin(pitch),-cos(yaw)*cos(pitch));
    camera.position.copy(target).add(drift).addScaledVector(d,need);
    camera.near=max(1,need-700);camera.far=need+1800;
    camera.lookAt(target.x+drift.x,target.y+drift.y,target.z+drift.z);camera.updateProjectionMatrix();camera.updateMatrixWorld();
    // The section and the chest are seen from the other side, so their light comes from there.
    const from=focus==="mouth"?v(.45,.8,1):focus==="chest"?v(1,.9,.55):focus==="bones"?v(-.2,1,.8):focus==="inside"?v(.6,.9,.9):v(.35,1,-.75);
    key.target.position.copy(target);key.position.copy(target).add(from.normalize().multiplyScalar(1200));
  };
  const orbit=(dx:number,dy:number)=>{yaw-=dx*.0075;pitch=T.MathUtils.clamp(pitch+dy*.0065,-1.35,1.35);dirty=true;};
  const pan=(dx:number,dy:number)=>{
    const s=2*places()[focus].r/zoom/max(1,h),right=v(1,0,0).applyQuaternion(camera.quaternion),up=v(0,1,0).applyQuaternion(camera.quaternion);
    drift.addScaledVector(right,-dx*s).addScaledVector(up,dy*s);dirty=true;
  };
  const magnify=(by:number)=>{zoom=T.MathUtils.clamp(zoom*by,.5,9);dirty=true;};
  let held:number|undefined,px=0,py=0,pinch=0,byPointer=false,entered=-1e4;
  const touches=new Map<number,{x:number;y:number}>();
  /** The newest finger turns the picture, from where it is now: after a pinch the one that stays goes on without a jump. */
  const follow=()=>{const last=[...touches].at(-1);held=last?.[0];if(last){px=last[1].x;py=last[1].y;}pinch=0;};
  canvas.addEventListener("pointerdown",e=>{canvas.setPointerCapture(e.pointerId);touches.set(e.pointerId,{x:e.clientX,y:e.clientY});byPointer=true;follow();});
  canvas.addEventListener("pointermove",e=>{
    if(!touches.has(e.pointerId))return;
    touches.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(touches.size===2){
      const [a,b]=[...touches.values()] as [{x:number;y:number},{x:number;y:number}],d=hypot(a.x-b.x,a.y-b.y);
      if(pinch)magnify(d/pinch);
      pinch=d;return;
    }
    if(e.pointerId!==held)return;
    const dx=e.clientX-px,dy=e.clientY-py;px=e.clientX;py=e.clientY;
    (e.shiftKey||e.buttons===2?pan:orbit)(dx,dy);
  });
  const drop=(e:PointerEvent)=>{if(touches.delete(e.pointerId))follow();};
  canvas.addEventListener("pointerup",drop);canvas.addEventListener("pointercancel",drop);canvas.addEventListener("lostpointercapture",drop);
  canvas.addEventListener("contextmenu",e=>e.preventDefault());
  canvas.addEventListener("pointerenter",e=>{entered=e.timeStamp;});
  canvas.addEventListener("wheel",e=>{
    // A scroll that only carries the page past the picture goes on until it rests. A trackpad's pinch comes as small steps with Ctrl.
    if(!e.ctrlKey&&e.timeStamp-entered<300){entered=e.timeStamp;return;}
    e.preventDefault();magnify(exp(-e.deltaY*(e.ctrlKey?.01:.0012)));
  },{passive:false});
  // Reached with the Tab key, the picture takes the arrows. After a click on it they still step through the piece.
  canvas.addEventListener("blur",()=>{if(document.activeElement!==canvas)byPointer=false;});
  canvas.addEventListener("keydown",e=>{
    if(byPointer||e.ctrlKey||e.altKey||e.metaKey)return;
    const x=Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft"),y=Number(e.key==="ArrowUp")-Number(e.key==="ArrowDown");
    if(x||y){if(e.shiftKey)pan(16*x,-16*y);else orbit(16*x,16*y);}
    else if(e.key==="+"||e.key==="=")magnify(1.15);
    else if(e.key==="-")magnify(1/1.15);
    else if(e.key==="Home")reset();
    else return;
    e.preventDefault();e.stopPropagation();
  });

  /** What can be shown of the player: without the solved body neither the opened player nor the bones. */
  const seen=({player:asked="none",body}:Pick<Frame,"player"|"body">)=>body?asked:asked==="inside"?"body":asked==="bones"?"hands":asked;
  /** Whether the next picture has to build a part of the player first, which takes a phone a second or two. */
  const lacks=(f:Pick<Frame,"player"|"body">)=>{
    const show=seen(f);
    return!!horn&&(show==="mouth"?!head:show==="chest"?!trunk:show!=="none"&&(!who||(show==="bones"||show==="inside")&&!skeleton||show==="inside"&&!who.names.length));
  };

  const colour=new T.Color();
  function draw(f:Frame,cutaway:boolean){
    const engine=gpu??fast;
    if(!horn||!engine)return;
    late=!!pending;if(late)return;
    const key=f.pistons.map(x=>x.toFixed(4)).join();
    if(key!==shown){horn.press(f.pistons);shown=key;dirty=true;}
    const body=f.body,show=seen(f);
    const alone=show==="mouth"||show==="chest",whole=show==="body"||show==="inside"||show==="hands"?show:undefined,bones=show==="bones"||show==="inside",person=!!whole||bones;
    const pulls=body?[0,1,2].map(i=>({press:body[BODY.finger+6*i+2]!,flexor:body[BODY.finger+6*i+3]!,extensor:body[BODY.finger+6*i+4]!})):[];
    const near=`${show}${bones}${person?key:""}${bones?pulls.map(p=>`${p.press.toFixed(1)},${p.flexor.toFixed(0)},${p.extensor.toFixed(0)}`).join():""}`;
    if(near!==posed){
      if(person&&!who){who=player(horn);scene.add(who.root);}
      if(who){who.root.visible=!!whole;if(whole)who.pose(f.pistons,whole);}
      if(bones&&!skeleton){skeleton=xray();scene.add(skeleton.root);}
      if(skeleton){skeleton.root.visible=bones;if(bones)skeleton.pose(...who!.limbs(f.pistons),pulls,show==="inside");}
      horn.root.visible=!alone;
      posed=near;dirty=true;
    }
    if(show==="inside"&&who!.breathe(body!))dirty=true;
    if(show==="mouth"&&!head){head=airway(horn.bore,coat);scene.add(head.root);dirty=true;}
    if(show==="chest"&&!trunk){trunk=lungs();scene.add(trunk.root);dirty=true;}
    for(const [part,on] of [[head,show==="mouth"&&!!body&&!!f.lips],[trunk,show==="chest"&&!!body]] as const)if(part&&part.root.visible!==on){part.root.visible=on;dirty=true;}
    if(head?.root.visible&&head.pose(body!,f.lips!,(p,out)=>{const [r,g,b]=shade(p,16000);return out.setRGB(r/255,g/255,b/255,T.SRGBColorSpace);}))dirty=true;
    if(trunk?.root.visible&&trunk.pose(body!))dirty=true;
    if((f.covered??0)!==covered||(f.below??0)!==below||(f.above??0)!==above){covered=f.covered??0;below=f.below??0;above=f.above??0;dirty=true;}
    if(cutaway!==open){open=cutaway;horn.cut(open);dirty=true;}
    if(f.bell||bent){horn.flex(f.bell);bent=!!f.bell;dirty=true;}
    if(open&&f.field){
      const {chain,loops,scale}=f.field;
      horn.paint(s=>tint(chain(s),scale,colour),loops.map(p=>(s:number)=>tint(p(s),scale,colour)));dirty=true;
    }
    const resize=canvas.clientWidth!==w||canvas.clientHeight!==h||density!==devicePixelRatio;
    if(!dirty&&!resize){rest(!!f.still);return;}
    dirty=false;rest(false);exposed=0;
    if(resize){
      w=max(1,canvas.clientWidth);h=max(1,canvas.clientHeight);density=devicePixelRatio;
      engine.setDrawingBufferSize(w,h,min(max(density,1.5),2,Math.sqrt(2900000/(w*h))));camera.aspect=w/h;
    }
    aim();
    if(whole==="body")who!.fine(2*tan(camera.fov*PI/360)*camera.position.distanceTo(mouth())/engine.domElement.height);
    if(gpu){
      const device=gpu;
      pending=device.renderAsync(scene,camera).then(()=>{if(device===gpu){present(true);rest(!!f.still);}}).catch(e=>{if(device===gpu)fallback(e);}).finally(()=>{pending=undefined;});
    }else{engine.render(scene,camera);present(false);rest(!!f.still);}
  }
  const project=(p:V)=>{const q=p.clone().project(camera);return{x:(1+q.x)*w/2,y:(1-q.y)*h/2,front:abs(q.z)<=1};};
  /** The named places of the picture of the mouth, the chest or the opened player, where the picture has them now. */
  const names=(of:"mouth"|"chest"|"player")=>{
    if(of==="player"){
      // From the player's left the cut faces away and hides the tongue, and front and back change places.
      const far=cos(yaw)>0;
      return(who?.names??[]).filter(([name])=>!far||name!=="Tongue").map(([name,p,dx,dy])=>[name,p,far?-dx:dx,dy] as [string,V,number,number]);
    }
    const root=(of==="mouth"?head:trunk)?.root;
    return root?.visible?NAMES[of].map(([name,p,dx,dy])=>[name,p.clone().applyMatrix4(root.matrixWorld),dx,dy] as [string,V,number,number]):[];
  };
  return{build,draw,lacks,reset,foresee,project,names,get focus(){return focus;},get layout(){return horn?.layout;},
    /** Round to the other side; the cup is looked into from behind on either side. */turn(){yaw=focus==="cup"?PI-yaw:yaw+PI;dirty=true;},view:()=>({yaw,pitch,zoom,heading:atan2(sin(yaw),cos(yaw))}),
    needsDraw:()=>!!(fast||gpu)&&!pending&&(dirty||late||density!==devicePixelRatio||canvas.clientWidth!==w||canvas.clientHeight!==h)};
}
