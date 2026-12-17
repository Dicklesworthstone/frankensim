import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createStage, type Stage } from './stage';
import { buildStudyModel, type StudyModel } from './study-models';
import { computeLesson, defaults, lessonKind, type LessonParams } from './study-physics';
import { familyFor, studies, sourceUrl, type Family } from './studies';
import { instruments, type Instrument } from './content';
import { anatomy, visualReferences } from './study-anatomy';
import { buildModeModel, type ModeModel } from './study-modes';
import { loadSaxophone, loadViolin, specimenSource, violinSource, type Specimen } from './study-specimen';

const escape = (s: string): string => s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
const $ = <E extends HTMLElement = HTMLElement>(id:string):E => document.getElementById(id) as E;
type Chapter = 'physics' | 'materials' | 'build';
export type Studio = { select(instrument: Instrument): void; dispose(): void };

export function mountStudio(): Studio {
  const host=$('studio-canvas'), controlsHost=$('lesson-controls');
  const referenceHome=document.createComment('Reference experiment reading desk');
  document.querySelector('.reference-experiment')!.before(referenceHome);
  let instrument:Instrument, family:Family='reeds', chapter:Chapter='physics';
  let params:LessonParams=defaults(family), lesson=computeLesson(family,params);
  let model:StudyModel|null=null, renderer:T.WebGLRenderer|null=null, orbit:OrbitControls|null=null;
  let scene:T.Scene|null=null, camera:T.PerspectiveCamera|null=null, stage:Stage|null=null;
  let frame=0, playing=false, visible=false, disposed=false, raf=0, exploded=false, cutaway=false, layer='all',viewDirty=true,contextLost=false;
  let lastWidth=0,lastHeight=0;
  let view:'anatomy'|'reference'|'specimen'|'blueprint'='anatomy',spread=0,selectedPart=0,movement=-1;
  let userChoseView=false,cameraView='portrait',cameraMotion:{from:T.Vector3;to:T.Vector3;fromTarget:T.Vector3;toTarget:T.Vector3;start:number}|null=null;
  let modeModel:ModeModel|null=null,specimen:Specimen|null=null,specimenRequest=0;
  const raycaster=new T.Raycaster(),pointer=new T.Vector2();
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  function initialParams(next:Instrument):LessonParams {
    const result=defaults(familyFor(next.id));
    if(next.id==='panpipes')result.closed=true;
    if(next.id==='saxophone'||next.id==='double-reed')result.closed=false;
    return result;
  }
  const cleanups:(()=>void)[]=[];
  const listen=(target:EventTarget,event:string,handler:EventListener):void=>{target.addEventListener(event,handler);cleanups.push(()=>target.removeEventListener(event,handler));};

  function requestFrame():void {
    if(disposed||!visible||document.hidden||raf)return;
    raf=requestAnimationFrame(render);
  }
  function requestRender():void {viewDirty=true;requestFrame();}
  function render():void {
    raf=0;if(disposed||!visible||document.hidden)return;
    if(cameraMotion&&camera&&orbit){
      const t=Math.min(1,(performance.now()-cameraMotion.start)/850),ease=1-Math.pow(1-t,3);
      camera.position.lerpVectors(cameraMotion.from,cameraMotion.to,ease);orbit.target.lerpVectors(cameraMotion.fromTarget,cameraMotion.toTarget,ease);
      if(t===1)cameraMotion=null;viewDirty=true;
    }
    orbit?.update();
    // This is a deterministic presentation-phase replay of an analytic mode,
    // not integration at a fabricated dt or a claim to run audio-rate physics.
    if(playing){frame=(frame+1)%180;params.phase=frame/180;
      const phase=controlsHost.querySelector<HTMLInputElement>('[name="phase"]');if(phase)phase.value=String(params.phase);
    }
    if((viewDirty||(playing&&view==='reference'))&&renderer&&scene&&camera&&!contextLost){
      model?.apply(spread,cutaway,layer,selectedPart);
      if(model)model.root.visible=view==='anatomy';if(modeModel){modeModel.root.visible=view==='reference';if(view==='reference')modeModel.update(lesson,params);}if(specimen)specimen.root.visible=view==='specimen';
      renderer.render(scene,camera);positionPins();viewDirty=false;
    }
    drawLesson();
    if(playing||cameraMotion)requestFrame();
  }
  function stopLoop():void {if(raf)cancelAnimationFrame(raf);raf=0;}
  function drawLesson():void {
    const canvas=$<HTMLCanvasElement>('lesson-curve'),context=canvas.getContext('2d');if(!context)return;
    const w=canvas.clientWidth||550,h=140,ratio=Math.min(devicePixelRatio,2);
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);}
    context.setTransform(ratio,0,0,ratio,0,0);context.clearRect(0,0,w,h);
    context.strokeStyle='#697a5330';context.lineWidth=1;
    for(let i=0;i<=8;i++){const x=16+(w-32)*i/8;context.beginPath();context.moveTo(x,16);context.lineTo(x,h-25);context.stroke();}
    context.strokeStyle='#61714b70';context.beginPath();context.moveTo(16,67);context.lineTo(w-16,67);context.stroke();
    const amplitude=Math.cos(params.phase*Math.PI*2);
    context.beginPath();
    for(let i=0;i<lesson.shape.length;i++){const x=16+(w-32)*i/(lesson.shape.length-1),y=67-lesson.shape[i]!*amplitude*45;if(i===0)context.moveTo(x,y);else context.lineTo(x,y);}
    context.strokeStyle='#8c5733';context.lineWidth=2.4;context.stroke();
    context.lineTo(w-16,67);context.lineTo(16,67);context.closePath();context.fillStyle='#a9773f16';context.fill();
    context.fillStyle='#506241';context.font='10px sans-serif';context.textAlign='left';context.fillText('0',16,h-7);context.textAlign='right';context.fillText(lesson.kind==='membrane'?'rim':'end',w-16,h-7);
    context.textAlign='center';context.fillText(`${lesson.kind==='tube'||lesson.kind==='tract'?'Pressure':'Displacement'} · normalized · slow-motion phase`,w/2,h-7);
  }
  function frameModel():void {
    if(!camera||!orbit)return;
    const wind=['reeds','jets','brass','voice'].includes(family)||view==='specimen';
    const subject=view==='reference'?modeModel?.root:view==='specimen'?specimen?.root:model?.root;
    const bounds=subject?new T.Box3().setFromObject(subject):new T.Box3(new T.Vector3(-2,-1.8,-2),new T.Vector3(2,1.6,2));
    bounds.getCenter(orbit.target);
    if(view==='specimen'&&host.clientWidth>800)orbit.target.x+=.48;
    const direction=view==='reference'?new T.Vector3(.25,.8,1.4).normalize():view==='specimen'&&instrument.id==='violin'?new T.Vector3(.2,.12,1.9).normalize():new T.Vector3(.45,wind ? .6 : 2.6,1.9).normalize();
    const corners:T.Vector3[]=[];
    subject?.updateMatrixWorld(true);
    subject?.traverse(object=>{if(!(object instanceof T.Mesh)||!object.visible)return;object.geometry.computeBoundingBox();const box=object.geometry.boundingBox!;
      for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z])corners.push(new T.Vector3(x,y,z).applyMatrix4(object.matrixWorld));
    });
    if(!corners.length)for(const x of [bounds.min.x,bounds.max.x])for(const y of [bounds.min.y,bounds.max.y])for(const z of [bounds.min.z,bounds.max.z])corners.push(new T.Vector3(x,y,z));
    for(let distance=3;distance<=14;distance*=1.1){
      camera.position.copy(orbit.target).addScaledVector(direction,distance);camera.lookAt(orbit.target);camera.updateMatrixWorld();
      if(corners.every(c=>{const p=c.clone().project(camera!);return Math.abs(p.x)<(host.clientWidth>800&&view==='anatomy'?.66:.86)&&Math.abs(p.y)<.88&&p.z<1;}))break;
    }
    orbit.update();orbit.saveState();
  }
  function inspectCamera(preset:string,animate=true):void {
    if(!camera||!orbit||view==='blueprint')return;
    cameraMotion=null;cameraView=preset;
    const from=camera.position.clone(),fromTarget=orbit.target.clone();frameModel();
    const offset=camera.position.clone().sub(orbit.target),target=orbit.target.clone();
    if(preset==='profile')offset.applyAxisAngle(new T.Vector3(0,1,0),Math.PI*.44);
    if(preset==='detail'){
      offset.multiplyScalar(.49);
      if(view==='specimen'&&instrument.id==='violin')target.y-=.35;
    }
    const to=target.clone().add(offset);
    if(reduced.matches||!animate){camera.position.copy(to);orbit.target.copy(target);orbit.update();}
    else {camera.position.copy(from);orbit.target.copy(fromTarget);cameraMotion={from,to,fromTarget,toTarget:target,start:performance.now()};}
    $('inspection-views').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.camera===preset)));requestRender();
  }
  function resize():void {
    const w=host.clientWidth||600,h=host.clientHeight||520;
    if(Math.abs(w-lastWidth)<2&&Math.abs(h-lastHeight)<2)return;
    lastWidth=w;lastHeight=h;
    if(renderer&&camera){renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();inspectCamera(cameraView,false);requestRender();}
  }
  try {
    stage=createStage(host,'Interactive assembly study. Drag to orbit; pinch to zoom and pan. Arrow keys rotate; plus and minus zoom.');
    renderer=stage.renderer;scene=stage.scene;camera=stage.camera;orbit=stage.orbit;
    const canvas=stage.canvas;
    orbit.saveState();orbit.addEventListener('change',requestRender);
    let downX=0,downY=0;
    listen(canvas,'pointerdown',event=>{cameraMotion=null;const e=event as PointerEvent;downX=e.clientX;downY=e.clientY;});
    listen(canvas,'pointerup',event=>{
      const e=event as PointerEvent;if(view!=='anatomy'||!camera||!model||Math.hypot(e.clientX-downX,e.clientY-downY)>5)return;
      const rect=canvas.getBoundingClientRect();pointer.set((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1);raycaster.setFromCamera(pointer,camera);
      const hits=raycaster.intersectObjects(model.parts.filter(p=>p.group.visible).map(p=>p.group),true).filter(h=>{let o:T.Object3D|null=h.object;while(o){if(!o.visible)return false;o=o.parent;}return true;});
      if(hits[0]){const index=model.parts.findIndex(p=>{let o:T.Object3D|null=hits[0]!.object;while(o){if(o===p.group)return true;o=o.parent;}return false;});if(index>=0)choosePart(index);}
    });
    listen(canvas,'dblclick',()=>{orbit?.reset();requestRender();});
    listen(canvas,'keydown',event=>{
      const e=event as KeyboardEvent;if(!camera||!orbit)return;cameraMotion=null;
      const offset=camera.position.clone().sub(orbit.target),spherical=new T.Spherical().setFromVector3(offset);
      if(e.key==='ArrowLeft')spherical.theta-=.15;else if(e.key==='ArrowRight')spherical.theta+=.15;
      else if(e.key==='ArrowUp')spherical.phi-=.1;else if(e.key==='ArrowDown')spherical.phi+=.1;
      else if(e.key==='+')spherical.radius*=.9;else if(e.key==='-')spherical.radius*=1.1;else return;
      e.preventDefault();spherical.phi=Math.max(.1,Math.min(Math.PI*.9,spherical.phi));spherical.radius=Math.max(1.2,Math.min(14,spherical.radius));
      camera.position.setFromSpherical(spherical).add(orbit.target);orbit.update();requestRender();
    });
    listen(canvas,'webglcontextlost',event=>{event.preventDefault();contextLost=true;playing=false;stopLoop();updatePlay();host.dataset.renderer='lost';$('studio-status').textContent='3D context interrupted. Reload to restore; the explanation and reference controls remain available.';});
    resize();
  } catch {
    renderer?.dispose();renderer?.forceContextLoss();renderer=null;
    host.dataset.renderer='fallback';
    host.innerHTML='<div class="studio-fallback"><span aria-hidden="true">↔</span><b>The physical story is still here.</b><p>This browser could not start 3D. Explore the materials, module chain and ideal reference experiment below.</p></div>';
    $('studio-figure').querySelectorAll<HTMLButtonElement>('.studio-toolbar button,.studio-layers button,.inspection-views button').forEach(button=>button.disabled=true);
  }

  const visibleSurfaces=new Set<Element>();
  const observer=new IntersectionObserver(entries=>{for(const entry of entries){if(entry.isIntersecting)visibleSurfaces.add(entry.target);else visibleSurfaces.delete(entry.target);}visible=visibleSurfaces.size>0;if(visible)requestRender();else stopLoop();});observer.observe(host);observer.observe($('lesson-curve'));
  listen($('studio-figure'),'pointerdown',()=>{userChoseView=true;});
  listen($('studio-figure'),'keydown',()=>{userChoseView=true;});
  const resizer=new ResizeObserver(resize);resizer.observe(host);
  listen(document,'visibilitychange',()=>{if(document.hidden)stopLoop();else requestRender();});
  listen(window,'pagehide',event=>{if((event as PageTransitionEvent).persisted)stopLoop();else dispose();});
  listen(window,'pageshow',requestRender);
  listen(reduced,'change',()=>{playing=false;if(cameraMotion&&camera&&orbit){camera.position.copy(cameraMotion.to);orbit.target.copy(cameraMotion.toTarget);cameraMotion=null;orbit.update();}updatePlay();requestRender();});

  function updatePlay():void {
    const button=$<HTMLButtonElement>('lesson-play');button.textContent=reduced.matches||!renderer||contextLost?'Step phase':playing?'Pause mode':'Animate mode';
    button.setAttribute('aria-pressed',String(playing));
    const input=controlsHost.querySelector<HTMLInputElement>('[name="phase"]');if(input){input.disabled=playing;input.value=String(params.phase);}
  }
  function updateLesson():void {
    lesson=computeLesson(family,params);
    $('lesson-frequency').textContent=`${lesson.frequency.toFixed(1)} Hz`;
    $('lesson-name').textContent=lesson.name;
    $('lesson-equation').innerHTML=lesson.equation.split(/(fₙ|f₀₁|f₁|L|T|μ|c|τ|σ|ρ|E|I|A|β₁)/g).map(term=>{
      const color=term.startsWith('f')?'result':term==='L'?'geometry':/^(T|μ|c|τ|σ|ρ|E|I|A|β₁)$/.test(term)?'medium':'';
      return color?`<span class="equation-${color}">${escape(term)}</span>`:escape(term);
    }).join('');
    $('lesson-boundary').textContent=lesson.boundary;
    $('lesson-secondary').textContent=lesson.secondary.length?`First three resonances: ${lesson.secondary.map(f=>`${Math.round(f)} Hz`).join(' · ')}`:'';
    const input=controlsHost.querySelector<HTMLInputElement>('[name="length"]');
    if(input)$('length-value').textContent=`${(params.length*1000).toFixed(lesson.kind==='membrane'?1:0)} mm`;
    const mode=controlsHost.querySelector<HTMLInputElement>('[name="mode"]');if(mode)$('mode-value').textContent=String(params.mode);
    modeModel?.update(lesson,params);requestRender();
  }
  function lessonControls():void {
    const kind=lessonKind(family),radius=kind==='membrane';
    controlsHost.innerHTML=`${kind==='tract'?'<label for="lesson-vowel">Vowel chart<select id="lesson-vowel" name="vowel"><option value="a">/a/ · 164 mm</option><option value="u">/u/ · 174 mm</option></select></label>':`<label for="lesson-length">${radius?'Head radius':'Reference length'}<output id="length-value" for="lesson-length"></output><input id="lesson-length" name="length" type="range" min="${radius ? .1 : .2}" max="${radius ? .3 : 1}" step=".005" value="${params.length}"></label>`}${kind==='tube'||kind==='string'?`<label for="lesson-mode">Mode order<output id="mode-value" for="lesson-mode">1</output><input id="lesson-mode" name="mode" type="range" min="1" max="4" step="1" value="1"></label>`:''}${kind==='tube'?`<label for="lesson-closed">Tube boundary<select id="lesson-closed" name="closed"><option value="closed" ${params.closed?'selected':''}>Closed → open</option><option value="open" ${!params.closed?'selected':''}>Open → open</option></select></label>`:''}<label for="lesson-phase">Cycle phase<input id="lesson-phase" name="phase" type="range" min="0" max="1" step=".01" value="${params.phase}"></label>`;
    // Admit the actual 177.8 mm head fixture, rather than letting the range
    // element silently round its value to the nearest five millimetres.
    if(radius){const input=controlsHost.querySelector<HTMLInputElement>('[name="length"]')!;input.step='.0001';input.value=String(params.length);}
    updateLesson();updatePlay();
  }
  listen(controlsHost,'input',event=>{
    const input=event.target as HTMLInputElement;
    if(input.name==='vowel'){
      params.vowel=input.value as 'a'|'u';replaceModel();
    }else if(input.name==='closed')params.closed=input.value==='closed';
    else if(input.name==='length')params.length=Number(input.value);
    else if(input.name==='mode')params.mode=Number(input.value);
    else if(input.name==='phase'){params.phase=Number(input.value);frame=Math.round(params.phase*180);}
    updateLesson();
  });
  listen($('lesson-play'),'click',()=>{
    if(reduced.matches||!renderer||contextLost){params.phase=(params.phase+.125)%1;frame=Math.round(params.phase*180);updateLesson();updatePlay();}
    else {playing=!playing;updatePlay();requestRender();}
  });
  function setSpread(value:number):void{spread=value;exploded=spread>0;$<HTMLInputElement>('assembly-spread').value=String(value);$('assembly-value').textContent=`${Math.round(value*100)}%`;$('studio-explode').setAttribute('aria-pressed',String(exploded));model?.apply(spread,cutaway,layer,selectedPart);requestRender();}
  listen($('assembly-spread'),'input',event=>setSpread(Number((event.target as HTMLInputElement).value)));
  listen($('inspection-views'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-camera]');if(button)inspectCamera(button.dataset.camera!);});
  function updateSurvey(enabled:boolean):void {
    const fraction=Number($<HTMLInputElement>('survey-section').value),width=specimen?.survey?.(enabled?fraction:null)??0;
    $('survey-controls').hidden=!enabled;
    $('surface-survey').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String((b.dataset.survey==='contours')===enabled)));
    $('survey-section-value').textContent=`${Math.round(fraction*100)}%`;$('survey-width').textContent=`${(width*100).toFixed(1)}%`;
    requestRender();
  }
  listen($('surface-survey'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-survey]');if(button)updateSurvey(button.dataset.survey==='contours');});
  listen($('survey-section'),'input',()=>updateSurvey(true));
  listen($('studio-explode'),'click',()=>setSpread(exploded?0:1));
  listen($('studio-cutaway'),'click',()=>{cutaway=!cutaway;$('studio-cutaway').setAttribute('aria-pressed',String(cutaway));requestRender();});
  listen($('studio-reset'),'click',()=>{cameraMotion=null;cameraView='portrait';orbit?.reset();exploded=false;cutaway=false;layer='all';playing=false;params=initialParams(instrument);frame=0;updateSurvey(false);
    $('inspection-views').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.camera==='portrait')));
    $('studio-explode').setAttribute('aria-pressed','false');$('studio-cutaway').setAttribute('aria-pressed','false');
    $('studio-layers').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.physicalLayer==='all')));
    selectedPart=0;setSpread(0);replaceModel();lessonControls();renderAnatomy();requestRender();
  });
  listen($('studio-hide'),'click',()=>{const hidden=$('studio-figure').classList.toggle('quiet');$('studio-hide').setAttribute('aria-pressed',String(hidden));$('studio-hide').textContent=hidden?'Show labels':'Hide labels';});
  listen($('studio-layers'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('button');if(!button)return;layer=button.dataset.physicalLayer!;
    $('studio-layers').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));requestRender();
  });
  listen($('instrument-detail'),'click',event=>{
    const tab=(event.target as Element).closest<HTMLButtonElement>('[data-chapter]');if(!tab)return;
    chapter=tab.dataset.chapter as Chapter;renderReading();
  });
  listen($('module-chain'),'click',event=>{
    const tab=(event.target as Element).closest<HTMLButtonElement>('[data-module]');if(!tab)return;
    showModule(Number(tab.dataset.module));
  });
  function positionPins():void{
    if(!camera||!model||view!=='anatomy')return;
    const w=host.clientWidth,h=host.clientHeight,desktop=w>800;
    const svg=$('anatomy-leaders');svg.setAttribute('viewBox',`0 0 ${w} ${h}`);const lines:string[]=[];
    $('anatomy-pins').querySelectorAll<HTMLButtonElement>('button').forEach((button,i)=>{
      const part=model!.parts[i];if(!part)return;
      button.hidden=layer!=='all'&&part.layer!==layer;
      const anchor=(family==='bowed'||family==='plucked')?(i===2?new T.Vector3(0,.4,0):new T.Vector3(i===1?.30:0,.10,0)):null;
      const point=(anchor?part.group.localToWorld(anchor):new T.Box3().setFromObject(part.group).getCenter(new T.Vector3())).project(camera!);
      const ax=(point.x+1)*w/2,ay=(1-point.y)*h/2,side=i%2;
      const x=desktop?(side?w-172:26):18+i*48,y=desktop?100+Math.floor(i/2)*150:h-88;
      button.style.left=`${x}px`;button.style.top=`${y}px`;
      if(desktop&&!button.hidden)lines.push(`<path d="M ${side?x:x+145} ${y+22} H ${side?x-24:x+169} L ${ax} ${ay}"/><circle cx="${ax}" cy="${ay}" r="${selectedPart===i?5:3}"/>`);
    });svg.innerHTML=lines.join('');
  }
  function choosePart(index:number):void{
    selectedPart=index;const part=anatomy[family][index];if(!part)return;
    if(model?.parts[index]?.layer==='air'&&family!=='voice'){cutaway=true;$('studio-cutaway').setAttribute('aria-pressed','true');}
    $('anatomy-pins').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    $('anatomy-reading').innerHTML=`<span class="anatomy-number">${String(index+1).padStart(2,'0')}</span><div><span class="eyebrow">Selected anatomy / ${escape(part.matter)}</span><h4>${escape(part.name)}</h4><p>${escape(part.role)}</p></div><div class="anatomy-port"><span class="eyebrow">The physical interface</span><b>${escape(part.port)}</b><span class="anatomy-owner">${escape(part.owner)}</span><a href="#module-chain">Explore the building blocks ↓</a></div>`;requestRender();
  }
  function renderAnatomy():void{
    $('anatomy-pins').innerHTML=anatomy[family].map((p,i)=>`<button type="button" data-part="${i}" aria-pressed="${i===selectedPart}"><span>${String(i+1).padStart(2,'0')}</span><b>${escape(p.name)}</b><small>${escape(p.matter)}</small></button>`).join('');choosePart(0);
    const source=model?.parts.findIndex(p=>p.layer==='excitation')??0;
    $('note-path').innerHTML=['The gesture','The response','The air','The evidence'].map((name,i)=>`<button type="button" data-movement="${i}" aria-pressed="false"><span>0${i+1}</span><b>${name}</b><i aria-hidden="true">${i<3?'↔':'↗'}</i></button>`).join('');
    $('note-path').dataset.source=String(Math.max(0,source));movement=-1;
    $('journey-reading').innerHTML=`<p>${escape(studies[family].insight)}</p><span>Four connected questions. No one-way shortcuts.</span>`;
  }
  function setView(next:typeof view):void{
    if(view==='reference'&&next!=='reference'){playing=false;updatePlay();}
    cameraMotion=null;view=next;$('studio-figure').dataset.view=view;
    const reference=document.querySelector('.reference-experiment')!;
    if(view==='reference')$('observatory-stage').after(reference);else referenceHome.after(reference);
    document.querySelectorAll<HTMLButtonElement>('[data-observatory]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.observatory===view)));
    $('anatomy-pins').hidden=view!=='anatomy';$('anatomy-leaders').toggleAttribute('hidden',view!=='anatomy');$('mode-key').hidden=view!=='reference';
    $('specimen-desk').hidden=view!=='specimen';$('blueprint-map').hidden=view!=='blueprint';
    $('surface-survey').hidden=view!=='specimen'||instrument.id!=='violin';
    const violin=instrument.id==='violin';
    $('stage-watermark').textContent=view==='reference'?'MOTION':view==='specimen'?'THE OBJECT':view==='blueprint'?'RECIPROCITY':'ANATOMY';
    $('stage-view-label').textContent=view==='reference'?'IDEAL REFERENCE · MAGNIFIED MOTION':view==='specimen'?(violin?'VIRTUAL MUSEUMS OF MAŁOPOLSKA · CC0 MESH':'SMITHSONIAN OPEN ACCESS · EXTERIOR SCAN'):'EXPLANATORY ASSEMBLY';
    $('studio-status').textContent=view==='specimen'?(violin?'CC0 modified museum mesh · illustrative finish · not a qualified acoustic specimen':'Real exterior scan · normalized display scale · not a qualified acoustic specimen'):view==='blueprint'?'Planned physical composition · inspect each owner for its current capability boundary':view==='reference'?'Ideal mathematical reference · motion magnified · not a full instrument simulation':'Explanatory geometry study · not a validated solver mesh';
    $('observatory-description').textContent=view==='blueprint'?'An instrument becomes a connected physical system. Explore the existing owners and the planned work between them.':view==='reference'?'Isolate one physical question. Change its geometry, boundary conditions and mode; watch the mathematical consequence.':view==='specimen'?(violin?'A real museum violin, brought into the light. Inspect its form before exploring the physics it demands.':'Charlie Parker’s alto saxophone. A real museum scan; exterior geometry alone does not qualify an acoustic simulation.'):'Select a part. Follow its material, its physical interface and the code that will give it a voice.';
    $('mode-key-label').textContent=`Normalized ${lesson.kind==='tube'||lesson.kind==='tract'?'pressure':'displacement'} · ideal reference`;
    if(!modeModel&&view==='reference'){modeModel=buildModeModel();modeModel.update(lesson,params);scene?.add(modeModel.root);}
    if(model)model.root.visible=view==='anatomy';if(modeModel)modeModel.root.visible=view==='reference';if(specimen)specimen.root.visible=view==='specimen';
    cameraView='portrait';$('inspection-views').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.camera==='portrait')));frameModel();requestRender();
  }
  listen($('anatomy-pins'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-part]');if(button)choosePart(Number(button.dataset.part));});
  listen(document.querySelector('.observatory-modes')!,'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-observatory]');if(button){userChoseView=true;setView(button.dataset.observatory as typeof view);}});
  listen($('enter-mode'),'click',()=>{setView('reference');$('studio-figure').scrollIntoView({behavior:reduced.matches?'instant':'smooth',block:'start'});});
  listen($('note-path'),'click',event=>{
    const button=(event.target as Element).closest<HTMLButtonElement>('[data-movement]');if(!button)return;movement=Number(button.dataset.movement);setView('anatomy');
    const source=Number($('note-path').dataset.source),body=model?.parts.findIndex(p=>p.layer==='structure')??0,air=model?.parts.findIndex(p=>p.layer==='air')??0;
    layer='all';$('studio-layers').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.physicalLayer==='all')));
    choosePart(movement===0?source:movement===1?Math.max(0,body):Math.max(0,air));
    $('note-path').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===movement)));
    const study=studies[family];
    const titles=['A gesture becomes a force.','The instrument answers back.','The air is an active partner.','A microphone gets the final word.'];
    const texts=[instrument.mechanism,study.physics,study.coupling,'The planned output is pressure at a declared receiver. Freeze geometry, materials and performance independently, then compare held-out notes and phrases with properly recorded real instruments.'];
    $('journey-reading').innerHTML=`<span class="journey-step">0${movement+1}</span><div><h4>${titles[movement]}</h4><p>${escape(texts[movement]!)}</p></div><a href="${movement===3?'#standard':'#module-chain'}">${movement===3?'What earns the claim':'How FrankenSim will build it'} ↗</a>`;
  });
  function showModule(index:number):void {
    const module=studies[family].modules[index]!;
    $('module-chain').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(index===i)));
    $('module-reading').innerHTML=`<div><span class="eyebrow">${escape(module.status??'Existing module · instrument composition still requires validation')}</span><h4>${escape(module.name)}</h4></div><p>${escape(module.role)}</p><a href="${escape(sourceUrl(module.path))}" target="_blank" rel="noopener">Inspect the source <span aria-hidden="true">↗</span></a>`;
    $('blueprint-nodes').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(index===i)));
    $('blueprint-wires').querySelectorAll('path').forEach((p,i)=>p.classList.toggle('selected',index===i));
    $('blueprint-reading').innerHTML=`<span class="blueprint-selected">BUILDING BLOCK ${String(index+1).padStart(2,'0')}</span><h4>${escape(module.name)}</h4><p>${escape(module.role)}</p><span class="blueprint-status">${escape(module.status??'Existing owner · instrument composition pending')}</span><a href="${escape(sourceUrl(module.path))}" target="_blank" rel="noopener">Open the source <span aria-hidden="true">↗</span></a><a href="#work-${escape(studies[family].build[0]!.id)}">Follow the implementation plan <span aria-hidden="true">↘</span></a>`;
  }
  function renderBlueprint():void {
    const modules=studies[family].modules;
    $('blueprint-title').innerHTML=`${escape(instrument.name)}.<br><em>One connected system.</em>`;
    const points=modules.map((_,i)=>{const angle=2*Math.PI*i/modules.length-Math.PI/2;return {x:380+260*Math.cos(angle),y:220+155*Math.sin(angle)};});
    $('blueprint-nodes').innerHTML=modules.map((m,i)=>`<button type="button" data-blueprint="${i}" style="left:${points[i]!.x/7.6}%;top:${points[i]!.y/4.4}%" aria-pressed="${i===0}"><span>0${i+1} / ${m.status?'EVOLVING OWNER':'EXISTING OWNER'}</span><b>${escape(m.name)}</b><small>Inspect the building block ↗</small></button>`).join('');
    $('blueprint-wires').setAttribute('viewBox','0 0 760 440');
    $('blueprint-wires').setAttribute('preserveAspectRatio','none');
    $('blueprint-wires').innerHTML=points.map((p,i)=>`<path class="${i===0?'selected':''}" d="M 380 220 Q ${(380+p.x)/2+(p.y-220)*.15} ${(220+p.y)/2-(p.x-380)*.15} ${p.x} ${p.y}"/><circle cx="${p.x}" cy="${p.y}" r="4"/>`).join('');
  }
  listen($('blueprint-nodes'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-blueprint]');if(button)showModule(Number(button.dataset.blueprint));});
  function renderReading():void {
    const study=studies[family];
    $('instrument-detail').querySelectorAll<HTMLButtonElement>('[data-chapter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.chapter===chapter)));
    const panel=$('study-reading');
    if(chapter==='physics')panel.innerHTML=`<h4>${escape(study.title)}</h4><p>${escape(instrument.mechanism)}</p><p class="coupling-story">${escape(study.coupling)}</p><div class="power-ports"><span class="eyebrow">A shared language: power</span><div><span><b>F</b> × <b>v</b><small>force × velocity</small></span><strong>↔</strong><span><b>p</b> × <b>Q</b><small>pressure × volume flow</small></span></div><p>Both are watts. The planned interconnection preserves exchanged work; structure and air push back on each other.</p></div><div class="study-insight"><span class="eyebrow">The consequence</span><p>${escape(study.insight)}</p></div><p class="study-detail-note">${escape(study.physics)}</p>`;
    else if(chapter==='materials')panel.innerHTML=`<p class="material-intro">${escape(instrument.geometry)}</p>${study.materials.map(m=>`<div class="material-card"><h4>${escape(m.name)}</h4><span>${escape(m.property)}</span><p>${escape(m.why)}</p>${m.pack?`<a href="${escape(sourceUrl(m.pack+'/manifest.tsv'))}" target="_blank" rel="noopener">Inspect source-backed seed data ↗</a>`:''}</div>`).join('')}`;
    else panel.innerHTML=`<p class="build-intro">${escape(instrument.challenge)}</p><ol class="build-steps">${study.build.map((step,i)=>`<li><span>0${i+1}</span><div><h4>${escape(step.title)}</h4><p>${escape(step.text)}</p><a href="#work-${escape(step.id)}">${escape(step.id)} ↗</a></div></li>`).join('')}</ol><p class="study-detail-note">These steps describe planned work, not completed validation.</p>`;
  }
  function replaceModel():void {
    if(model){scene?.remove(model.root);model.dispose();}
    model=renderer?buildStudyModel(family,params.vowel,instrument.id):null;
    if(model){model.apply(spread,cutaway,layer);scene?.add(model.root);}frameModel();requestRender();
  }
  function select(next:Instrument):void {
    instrument=next;family=familyFor(next.id);const study=studies[family];playing=false;frame=0;params=initialParams(next);exploded=false;spread=0;cutaway=false;layer='all';selectedPart=0;userChoseView=false;cameraMotion=null;
    if(specimen){scene?.remove(specimen.root);specimen.dispose();specimen=null;}specimenRequest++;
    updateSurvey(false);
    $<HTMLInputElement>('assembly-spread').value='0';$('assembly-value').textContent='0%';
    $('studio-name').textContent=next.name;$('studio-question').textContent=study.question;
    $('exhibit-family').textContent=next.family;
    $('exhibit-index').textContent=String(instruments.findIndex(i=>i.id===next.id)+1).padStart(2,'0');
    $('studio-geometry').innerHTML=`<p>${escape(study.geometry)}</p><a href="${escape(sourceUrl(study.source[1]))}" target="_blank" rel="noopener">${escape(study.source[0])} ↗</a>`;
    const reference=next.id==='tuba'?['Yamaha · YBB-641 front and tubing reference','https://usa.yamaha.com/products/musical_instruments/winds/tubas/ybb-641/index.html']:next.id==='horn'?['Yamaha · YHR-671 circular wrap and bell reference','https://ca.yamaha.com/en/products/musical_instruments/winds/frenchhorns/yhr-671/index.html']:next.id==='cello'?['Yamaha · VC7SG front and side references','https://ca.yamaha.com/fr/products/musical_instruments/strings/ac_strings/vc7sg/index.html']:visualReferences[family];if(reference)$('studio-geometry').insertAdjacentHTML('beforeend',`<p class="visual-reference">Model silhouette and part placement checked against <a href="${reference[1]}" target="_blank" rel="noopener">${escape(reference[0]!)} ↗</a>. Relative display dimensions remain explanatory; a photograph is not an internal geometry measurement.</p>`);
    if(next.id==='saxophone')$('studio-geometry').insertAdjacentHTML('beforeend','<p class="visual-reference">Saxophone anatomy also follows <a href="https://www.yamaha.com/en/musical_instrument_guide/saxophone/mechanism/" target="_blank" rel="noopener">Yamaha’s neck, cone, bow and bell reference ↗</a>.</p>');
    $('studio-canvas').dataset.family=family;
    $('studio-figure').dataset.family=family;
    $('studio-explode').setAttribute('aria-pressed','false');$('studio-cutaway').setAttribute('aria-pressed','false');
    $('studio-layers').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.physicalLayer==='all')));
    // main.ts owns the instrument heading and its exact register links.
    const links=$('instrument-detail').querySelector('.detail-links');
    const tabs=document.createElement('div');tabs.className='study-tabs';tabs.setAttribute('role','group');tabs.setAttribute('aria-label','Explore the instrument study');
    tabs.innerHTML='<button type="button" data-chapter="physics">The physics</button><button type="button" data-chapter="materials">The materials</button><button type="button" data-chapter="build">Make it real</button>';
    const reading=document.createElement('div');reading.id='study-reading';reading.className='study-reading';reading.setAttribute('aria-live','polite');
    links?.before(tabs,reading);renderReading();
    $('module-chain').innerHTML=study.modules.map((m,i)=>`<button type="button" data-module="${i}" aria-pressed="${i===0}"><span>0${i+1}</span>${escape(m.name)}<span aria-hidden="true">↔</span></button>`).join('');renderBlueprint();showModule(0);
    replaceModel();lessonControls();renderAnatomy();setView('anatomy');
    document.querySelector('[data-observatory="specimen"]')?.remove();
    if((next.id==='saxophone'||next.id==='violin')&&renderer){
      const violin=next.id==='violin';
      const button=document.createElement('button');button.type='button';button.dataset.observatory='specimen';button.disabled=true;button.innerHTML=`<span>00</span> The object <small>Loading the museum ${violin?'mesh':'scan'}…</small>`;document.querySelector('.observatory-modes')!.prepend(button);
      $('specimen-desk').innerHTML=violin?`<span class="eyebrow">Real geometry / CC0</span><h4>Every curve<br>has a consequence.</h4><p>An interwar Polish violin from the Virtual Museums of Małopolska collection. Follow the arching, the waist and the scroll.</p><dl><div><dt>Source mesh</dt><dd>127,968 vertices</dd></div><div><dt>Surface</dt><dd>255,952 triangles</dd></div><div><dt>Display finish</dt><dd>Illustrative bronze</dd></div></dl><a href="${violinSource}" target="_blank" rel="noopener">Meet the museum specimen ↗</a><p class="specimen-limit">The repository’s modified CC0 surface is preserved. Finish and display scale are illustrative. Interior thickness and materials still require acquisition.</p>`:`<span class="eyebrow">Smithsonian / CC0</span><h4>A real instrument.<br>A remarkable history.</h4><p>The alto saxophone owned and played by Charlie Parker. Explore the original Smithsonian exterior scan, with its captured surface textures.</p><a href="${specimenSource}" target="_blank" rel="noopener">Meet the museum specimen ↗</a><p class="specimen-limit">An exterior scan is a beginning. The internal bore, wall thickness and specimen material map remain separate acquisition work.</p>`;
      const request=specimenRequest;
      void (violin?loadViolin():loadSaxophone()).then(loaded=>{if(disposed||request!==specimenRequest){loaded.dispose();return;}specimen=loaded;scene?.add(loaded.root);loaded.root.visible=false;button.disabled=false;button.innerHTML=`<span>00</span> The object <small>${violin?'Museum violin · CC0 mesh':'Charlie Parker’s alto · CC0 scan'}</small>`;button.setAttribute('aria-pressed','false');
        $('studio-geometry').insertAdjacentHTML('beforeend',violin?`<p>Specimen view: Virtual Museums of Małopolska, museum item MT-E/3270, via the CC0 modified mesh in <a href="https://github.com/odedstein/meshes" target="_blank" rel="noopener">odedstein/meshes ↗</a>. All 127,968 vertices and 255,952 triangles are retained. Bronze finish and normalized display scale are illustrative. <a href="${violinSource}" target="_blank" rel="noopener">Museum record ↗</a>. No acquired interior or material map is claimed.</p>`:`<p>Specimen view: Smithsonian Institution, National Museum of African American History and Culture. Alto saxophone owned and played by Charlie Parker. CC0 Open Access; original download geometry and textures, displayed at normalized scale. <a href="${specimenSource}" target="_blank" rel="noopener">Official asset record ↗</a>. This exterior scan has no acquired interior or co-characterized material map.</p>`);
        if(!userChoseView)setView('specimen');
      }).catch(()=>{if(request===specimenRequest){button.disabled=true;button.innerHTML='<span>03</span> Specimen unavailable <small>The anatomy study remains available</small>';}});
    }
  }
  function dispose():void {
    if(disposed)return;disposed=true;playing=false;stopLoop();observer.disconnect();resizer.disconnect();cleanups.forEach(fn=>fn());
    if(model){scene?.remove(model.root);model.dispose();}
    if(modeModel){scene?.remove(modeModel.root);modeModel.dispose();}if(specimen){scene?.remove(specimen.root);specimen.dispose();}
    stage?.dispose();
  }
  return {select,dispose};
}
