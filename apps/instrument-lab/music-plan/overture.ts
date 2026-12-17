import * as T from 'three';
import { createStage, type Stage } from './stage';
import { loadViolin, type Specimen } from './study-specimen';
import { directionalModulus } from './material-lab';

// A guided geometry/architecture portrait. Camera movement and the bronze
// finish are presentation. No displacement or pressure field is fabricated.
const chapters=[
  {name:'The shape',word:'FORM',title:'First, keep the shape.',text:'The arch. The waist. The curve of a scroll. Begin with a real object, then acquire the interiors and dimensions a surface scan cannot supply.',detail:'This CC0 research mesh retains all 127,968 source vertices and 255,952 triangles. The bronze finish is illustrative. Interior thickness and specimen material properties are not inferred.',owner:'fs-io → fs-geom → fs-mesh',work:'M6.3-W1',link:'crates/fs-io/CONTRACT.md',pose:[0,.1,8.3,0,0,0,-.3]},
  {name:'The touch',word:'GESTURE',title:'The player belongs in the model.',text:'A bow grips, slips and grips again. The string answers through a bridge that pushes back. A hand, a shoulder and a chin also change the instrument’s boundaries.',detail:'The plan lifts the piano’s stiff-string core into an exciter-independent owner, then composes bow friction, contact and moving player geometry. The acquired exterior shown here supplies none of those playing inputs.',owner:'grand_piano → fs-string · fs-contact',work:'M1.1-W1c',link:'crates/fs-couple/examples/grand_piano/linear.rs',pose:[.9,-.5,4.7,0,-.45,0,-.16]},
  {name:'The matter',word:'MATTER',title:'Wood has a direction.',text:'Turn the grain and the same shape resists a load differently. A species name is only the beginning: orientation, moisture, joints, varnish and material loss all belong in the physical description.',detail:'The compass below reads the shipped Sitka spruce seed data at 12% moisture. It is a plane-stress material reference, not a co-characterized tensor or a prediction for this museum violin. Source uncertainty is unstated.',owner:'fs-matdb → fs-material → fs-plate',work:'M0.5-W1',link:'data/matdb/seed-v1/spruce-sitka-fpl-gtr282/properties.tsv',pose:[-1.5,-.1,6.3,0,-.35,0,.15]},
  {name:'The exchange',word:'EXCHANGE',title:'Every connection goes both ways.',text:'The string loads the body. The body loads the string. Moving walls drive air, and pressure pushes back. The planned instrument is a network of physical exchanges, with each loss counted once.',detail:'Typed effort/flow ports and energy primitives already exist. The generic coupled instrument graph is planned. A lossless interconnection alone does not establish the passivity of a complete discretized simulation.',owner:'fs-ports · fs-phs · fs-couple · fs-bem',work:'M2.5-W4b',link:'crates/fs-ports/CONTRACT.md',pose:[2,-.2,6.5,0,-.25,0,-.42]},
  {name:'The evidence',word:'EVIDENCE',title:'The recording gets the last word.',text:'A beautiful render cannot settle whether a violin is right. Freeze the physical inputs independently, converge the calculation, then compare held-out notes, gestures and musical phrases.',detail:'The destination is indistinguishable sound under a declared listening and recording protocol. These new instrument targets remain planned; the existing piano and drum demonstrations are available to hear today.',owner:'fs-modalid · fs-psycho · fs-ladder',work:'M-VN-Q5',link:'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md',pose:[-.3,.3,8.6,0,0,0,-.3]},
] as const;

export function mountOverture():void {
  const $=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
  const host=$('overture-canvas'),figure=$('overture-stage'),reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let stage:Stage|null=null,specimen:Specimen|null=null,index=0,survey=false,visible=false,disposed=false,lost=false,raf=0,dirty=true,width=0,height=0;
  let motion:{from:T.Vector3;target:T.Vector3;rotation:number;start:number}|null=null;
  const cleanups:(()=>void)[]=[],destination=new T.Vector3(),lookAt=new T.Vector3();
  const listen=(target:EventTarget,name:string,fn:EventListener)=>{target.addEventListener(name,fn);cleanups.push(()=>target.removeEventListener(name,fn));};
  function request():void {dirty=true;if(visible&&!document.hidden&&!disposed&&!lost&&!raf)raf=requestAnimationFrame(render);}
  function frame(smooth:boolean):void {
    if(!stage)return;const p=chapters[index]!.pose,portrait=host.clientWidth<600;
    destination.set(p[0],p[1],p[2]*(portrait?1.13:1));lookAt.set(p[3],p[4],p[5]);
    if(smooth&&!reduced.matches)motion={from:stage.camera.position.clone(),target:stage.orbit.target.clone(),rotation:specimen?.root.rotation.z??p[6],start:0};
    else {motion=null;stage.camera.position.copy(destination);stage.orbit.target.copy(lookAt);if(specimen)specimen.root.rotation.z=p[6];stage.orbit.update();}
    request();
  }
  function section():void {
    const fraction=Number($<HTMLInputElement>('overture-section').value),ratio=specimen?.survey?.(survey?fraction:null)??0;
    $('overture-section-value').textContent=`${Math.round(fraction*100)}%`;$('overture-section-width').textContent=`${(ratio*100).toFixed(1)}%`;
    $('overture-survey').hidden=!survey;$('overture-contours').setAttribute('aria-pressed',String(survey));figure.dataset.survey=String(survey);
    const data=specimen?.sectionProfile?.();
    if(survey&&data?.length){
      let minX=Infinity,maxX=-Infinity,minZ=Infinity,maxZ=-Infinity;
      for(let i=0;i<data.length;i+=3){minX=Math.min(minX,data[i]!);maxX=Math.max(maxX,data[i]!);minZ=Math.min(minZ,data[i+2]!);maxZ=Math.max(maxZ,data[i+2]!);}
      const scale=230/Math.max(maxX-minX,(maxZ-minZ)*2,1e-12),cx=(minX+maxX)/2,cz=(minZ+maxZ)/2;
      let path='';for(let i=0;i<data.length;i+=6)path+=`M${(150+(data[i]!-cx)*scale).toFixed(2)},${(65-(data[i+2]!-cz)*scale).toFixed(2)}L${(150+(data[i+3]!-cx)*scale).toFixed(2)},${(65-(data[i+5]!-cz)*scale).toFixed(2)}`;
      $('overture-profile-line').setAttribute('d',path);
    }else $('overture-profile-line').setAttribute('d','');
    request();
  }
  function choose(next:number,smooth=true):void {
    index=next;const chapter=chapters[index]!;figure.dataset.chapter=String(index);
    $('overture-word').textContent=chapter.word;$('overture-title').textContent=chapter.title;$('overture-story').textContent=chapter.text;
    $('overture-detail').textContent=chapter.detail;$('overture-owner').textContent=chapter.owner;
    $<HTMLAnchorElement>('overture-work').href=`#work-${chapter.work}`;
    $<HTMLAnchorElement>('overture-source').href=chapter.link.startsWith('COMPREHENSIVE')?'./technical-plan.md':`https://github.com/Dicklesworthstone/frankensim/blob/main/${chapter.link}`;
    $('overture-next').textContent=index<4?`Next: ${chapters[index+1]!.name.toLowerCase()} →`:'Back to the shape ↺';
    $('overture-index').textContent=`0${index+1} / 05`;
    $('overture-chapters').querySelectorAll<HTMLButtonElement>('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    $('overture-grain').hidden=index!==2;$('overture-exchange').hidden=index!==3;
    frame(smooth);request();
  }
  function resize():void {
    const w=host.clientWidth||600,h=host.clientHeight||700;if(Math.abs(w-width)<2&&Math.abs(h-height)<2)return;width=w;height=h;
    if(stage){stage.renderer.setSize(w,h,false);stage.camera.aspect=w/h;stage.camera.updateProjectionMatrix();}frame(false);
  }
  function render(now:number):void {
    raf=0;if(disposed||!visible||document.hidden||lost)return;
    if(motion&&stage){
      motion.start||=now;const t=Math.min(1,(now-motion.start)/850),ease=t*t*(3-2*t);
      stage.camera.position.lerpVectors(motion.from,destination,ease);stage.orbit.target.lerpVectors(motion.target,lookAt,ease);
      if(specimen)specimen.root.rotation.z=T.MathUtils.lerp(motion.rotation,chapters[index]!.pose[6],ease);
      dirty=true;if(t===1)motion=null;
    }
    stage?.orbit.update();
    if(stage&&dirty){stage.renderer.render(stage.scene,stage.camera);host.dataset.rendered='true';if(specimen)figure.dataset.ready='true';dirty=false;}
    if(motion&&!raf)raf=requestAnimationFrame(render);
  }
  try {
    stage=createStage(host,'Real museum violin surface. Enable Orbit for touch rotation. Arrow keys rotate the camera; plus and minus zoom.');
    stage.camera.fov=29;stage.camera.updateProjectionMatrix();stage.renderer.toneMappingExposure=1.18;
    stage.orbit.enabled=matchMedia('(pointer: fine)').matches;stage.canvas.style.touchAction=stage.orbit.enabled?'none':'pan-y';$('overture-orbit').setAttribute('aria-pressed',String(stage.orbit.enabled));stage.orbit.addEventListener('change',request);
    listen(stage.canvas,'pointerdown',()=>{motion=null;});
    listen(stage.canvas,'keydown',event=>{
      if(!stage)return;const e=event as KeyboardEvent,offset=stage.camera.position.clone().sub(stage.orbit.target),s=new T.Spherical().setFromVector3(offset);
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-'].includes(e.key))return;e.preventDefault();motion=null;
      if(e.key==='ArrowLeft')s.theta-=.12;if(e.key==='ArrowRight')s.theta+=.12;if(e.key==='ArrowUp')s.phi=Math.max(.15,s.phi-.12);if(e.key==='ArrowDown')s.phi=Math.min(Math.PI-.15,s.phi+.12);
      if(e.key==='+'||e.key==='=')s.radius=Math.max(2,s.radius*.9);if(e.key==='-')s.radius=Math.min(14,s.radius/ .9);
      stage.camera.position.setFromSpherical(s).add(stage.orbit.target);stage.orbit.update();request();
    });
    listen(stage.canvas,'webglcontextlost',event=>{event.preventDefault();lost=true;motion=null;figure.dataset.ready='lost';for(const id of ['overture-contours','overture-orbit','overture-reset'])$<HTMLButtonElement>(id).disabled=true;$('overture-state').textContent='3D interrupted · reload to restore';});
    void loadViolin().then(result=>{
      if(disposed||lost){result.dispose();return;}specimen=result;stage!.scene.add(result.root);$('overture-state').textContent='REAL MUSEUM GEOMETRY';for(const id of ['overture-contours','overture-orbit','overture-reset'])$<HTMLButtonElement>(id).disabled=false;section();frame(false);request();
    }).catch(()=>{figure.dataset.ready='fallback';$('overture-state').textContent='Portrait view · interactive geometry unavailable';});
  }catch {figure.dataset.ready='fallback';$('overture-state').textContent='Portrait view · 3D unavailable';}
  const observer=new IntersectionObserver(entries=>{visible=entries.some(e=>e.isIntersecting);if(visible)request();else{if(motion)frame(false);if(raf)cancelAnimationFrame(raf);raf=0;}});observer.observe(host);
  const resizer=new ResizeObserver(resize);resizer.observe(host);
  listen($('overture-chapters'),'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-chapter]');if(b)choose(Number(b.dataset.chapter));});
  listen($('overture-next'),'click',()=>{choose((index+1)%5);$('overture-desk').scrollIntoView({block:'start',behavior:reduced.matches?'instant':'smooth'});});
  listen($('overture-begin'),'click',()=>choose(1));
  listen($('overture-orbit'),'click',()=>{if(!stage||lost)return;stage.orbit.enabled=!stage.orbit.enabled;stage.canvas.style.touchAction=stage.orbit.enabled?'none':'pan-y';$('overture-orbit').setAttribute('aria-pressed',String(stage.orbit.enabled));});
  listen($('overture-reset'),'click',()=>frame(true));
  listen($('overture-hide'),'click',()=>{const quiet=figure.classList.toggle('quiet');$('overture-hide').setAttribute('aria-pressed',String(quiet));$('overture-hide').textContent=quiet?'Show labels':'Hide labels';});
  $('overture-expand').hidden=!document.fullscreenEnabled;
  listen($('overture-expand'),'click',()=>{void(document.fullscreenElement===figure?document.exitFullscreen():figure.requestFullscreen()).catch(()=>{$('overture-state').textContent='Full-screen unavailable · use the zoom controls';});});
  listen(document,'fullscreenchange',()=>{const full=document.fullscreenElement===figure;$('overture-expand').setAttribute('aria-pressed',String(full));$('overture-expand').setAttribute('aria-label',full?'Exit the full-screen portrait':'Expand the museum portrait');resize();});
  listen($('overture-contours'),'click',()=>{if(!specimen?.survey||lost)return;survey=!survey;section();});
  listen($('overture-section'),'input',section);
  listen($('overture-angle'),'input',()=>{
    const degrees=Number($<HTMLInputElement>('overture-angle').value),modulus=directionalModulus(degrees*Math.PI/180);
    $('overture-angle-value').textContent=`${degrees}°`;$('overture-modulus').textContent=(modulus/1e9).toFixed(2);$('overture-grain-lines').style.transform=`rotate(${degrees}deg)`;
  });
  listen(document,'visibilitychange',()=>{if(document.hidden){if(motion)frame(false);if(raf)cancelAnimationFrame(raf);raf=0;}else request();});
  listen(reduced,'change',()=>frame(false));
  listen(window,'pagehide',event=>{if((event as PageTransitionEvent).persisted)return;disposed=true;observer.disconnect();resizer.disconnect();cleanups.forEach(fn=>fn());if(raf)cancelAnimationFrame(raf);if(specimen){stage?.scene.remove(specimen.root);specimen.dispose();}stage?.dispose();});
  listen(window,'pageshow',()=>request());
  $('overture-modulus').textContent=(directionalModulus(0)/1e9).toFixed(2);
  choose(0,false);resize();
}
