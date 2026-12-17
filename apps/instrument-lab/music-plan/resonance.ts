import * as T from 'three';
import { createStage, type Stage } from './stage';
import { buildResonanceModel, type ResonanceModel } from './resonance-model';
import { resonator, excite, evaluateModes, modalEnergy, sonification, type ResonatorKind } from './resonance-physics';

export function mountResonance():void {
  const $=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
  const host=$('resonance-canvas'),art=host.closest('figure')!,reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let kind:ResonatorKind='membrane',size=1,q=300,u=.24,v=.16,time=.008,solo=-1,unfold=true;
  let fixture=resonator(kind),amplitudes=excite(fixture,u,v),positions=new Float64Array(fixture.modes.length),velocities=positions.slice();
  let stage:Stage|null=null,model:ResonanceModel|null=null,visible=false,playing=false,disposed=false,lost=false,raf=0,last=0,dirty=true,lastWidth=0,lastHeight=0;
  let audio:AudioContext|null=null,audioEnabled=false,voice:AudioBufferSourceNode|null=null,audioSerial=0;
  const cleanups:(()=>void)[]=[],raycaster=new T.Raycaster(),pointer=new T.Vector2();
  const listen=(target:EventTarget,name:string,fn:EventListener)=>{target.addEventListener(name,fn);cleanups.push(()=>target.removeEventListener(name,fn));};
  function request():void {dirty=true;if(!disposed&&visible&&!document.hidden&&!raf)raf=requestAnimationFrame(render);}
  function stopAudio():void {audioSerial++;if(voice){voice.stop();voice.disconnect();voice=null;}}
  async function playAudio():Promise<void> {
    if(!audioEnabled||!audio||document.hidden||!visible)return;
    window.dispatchEvent(new CustomEvent('music-plan-audio-claim',{detail:'resonance'}));
    stopAudio();const serial=audioSerial;
    try {
      await audio.resume();if(serial!==audioSerial||!audioEnabled)return;
      const data=sonification(fixture,amplitudes,q,audio.sampleRate,solo),buffer=audio.createBuffer(1,data.length,audio.sampleRate);
      buffer.getChannelData(0).set(data);const next=audio.createBufferSource(),gain=audio.createGain();
      gain.gain.value=.12;next.buffer=buffer;next.connect(gain).connect(audio.destination);voice=next;
      next.onended=()=>{if(voice===next)voice=null;next.disconnect();gain.disconnect();};next.start();
      $('resonance-audio-note').textContent='Sound on · normalized point-velocity / internal-pressure sonification.';
    }catch {audioEnabled=false;$('resonance-audio').setAttribute('aria-pressed','false');$('resonance-audio-note').textContent='Audio could not start. The visual experiment remains available.';}
  }
  function frameCamera():void {
    if(!stage)return;
    const {camera,orbit}=stage;camera.fov=36;camera.aspect=(host.clientWidth||600)/(host.clientHeight||650);camera.updateProjectionMatrix();
    orbit.target.set(0,0,0);
    const direction=new T.Vector3(2.7,unfold?3.8:4.5,6).normalize(),distance=camera.aspect<.75?10.2:8.1;
    camera.position.copy(direction).multiplyScalar(distance);camera.lookAt(orbit.target);orbit.update();orbit.saveState();
  }
  function resize():void {
    const width=host.clientWidth||600,height=host.clientHeight||650;
    if(Math.abs(width-lastWidth)<2&&Math.abs(height-lastHeight)<2)return;lastWidth=width;lastHeight=height;
    stage?.renderer.setSize(width,height,false);frameCamera();request();
  }
  function updateLabels():void {
    $('resonance-name').textContent=fixture.name;$('resonance-description').textContent=fixture.description;
    $('resonance-dimensions').textContent=fixture.dimensions;$('resonance-equation').textContent=fixture.equation;
    $('resonance-boundary').textContent=fixture.boundary;$('resonance-owners').textContent=fixture.owners;
    $<HTMLAnchorElement>('resonance-plan').href=`#work-${fixture.plan}`;
    $('resonance-frequency').textContent=(fixture.modes[solo<0?0:solo]!.frequency).toFixed(1);
    $('resonance-frequency-label').textContent=solo<0?'Hz / first resonance':'Hz / selected resonance';
    $('resonance-labels').hidden=!stage||lost||!unfold;
    $('resonance-magnification').textContent=unfold?'Spatial modes normalized independently · layer separation is for inspection':fixture.quantity==='pressure'?'Pressure chart over a 1D duct · playback 125× slower':`Displacement magnified ${fixture.gain.toLocaleString()}× · playback 125× slower`;
    $('resonance-field-label').textContent=unfold?'Normalized spatial modes\nUnfolded for inspection':fixture.quantity==='pressure'?'Signed internal pressure\nMint − / copper +':'Signed displacement\nMint − / copper +';
    $('resonance-state').textContent=lost?'3D interrupted · reload to restore':unfold?'MODE SHAPES':playing?'SLOW-MOTION RESPONSE':'RESPONSE PAUSED';
    $('resonance-unfold').setAttribute('aria-pressed',String(unfold));$('resonance-mix').setAttribute('aria-pressed',String(solo<0));
    $('resonance-play').textContent=reduced.matches?'Step 1 ms':playing?'Pause the motion':'Replay the strike';$('resonance-play').setAttribute('aria-pressed',String(playing));
    $('resonance-size-value').textContent=`${Math.round(size*100)}%`;$('resonance-loss-value').textContent=`Q ${q}`;
    art.dataset.kind=kind;art.dataset.unfold=String(unfold);
    $('resonance-limit').textContent=`${fixture.modes.length} retained linear modes · authored fixture constants and modal Q, not an acquired specimen. A point impulse (air: initial volume injection) sets the retained-band response. Audio normalizes ${fixture.quantity==='pressure'?'internal pressure':'velocity at the mint pickup'}. No exterior radiation or full instrument sound is predicted. Real geometry, materials, contact, the player and reciprocal air loading remain the work of the plan.`;
  }
  function chooseMode(index:number):void {
    solo=index;
    for(const id of ['resonance-modes','resonance-labels'])$(id).querySelectorAll<HTMLButtonElement>('[data-mode]').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.mode)===solo)));
    updateLabels();request();void playAudio();
  }
  function thumbnails():void {
    const energy=modalEnergy(fixture,amplitudes),total=energy.reduce((a,b)=>a+b,0);
    $('resonance-modes').replaceChildren(...fixture.modes.slice(0,6).map((m,index)=>{
      const button=document.createElement('button');button.type='button';button.dataset.mode=String(index);button.setAttribute('aria-pressed',String(solo===index));
      const canvas=document.createElement('canvas');canvas.width=180;canvas.height=110;canvas.setAttribute('aria-hidden','true');
      const ctx=canvas.getContext('2d')!,image=ctx.createImageData(180,110);
      let peak=0;const values=new Float32Array(180*110);
      for(let y=0;y<110;y++)for(let x=0;x<180;x++){
        const a=kind==='membrane'?(x-90)/48:2*x/179-1,b=kind==='membrane'?(y-55)/48:2*y/109-1;
        const value=kind==='membrane'&&Math.hypot(a,b)>1?NaN:m.shape(a,kind==='string'||kind==='air'?0:b);values[y*180+x]=value;if(Number.isFinite(value))peak=Math.max(peak,Math.abs(value));
      }
      for(let i=0;i<values.length;i++){
        const value=values[i]!;if(!Number.isFinite(value))continue;
        const a=Math.abs(value)/(peak||1),base=value>=0?[231,166,109]:[89,179,162];
        for(let k=0;k<3;k++)image.data[4*i+k]=Math.round(29+(base[k]!-29)*(.2+.8*a));image.data[4*i+3]=255;
      }
      ctx.putImageData(image,0,0);
      const share=total>0?100*energy[index]!/total:0;
      const label=document.createElement('span');label.className='resonance-mode-label';label.textContent=`MODE ${m.label}`;
      const frequency=document.createElement('b');frequency.textContent=`${m.frequency.toFixed(1)} Hz`;
      const contribution=document.createElement('small');contribution.textContent=share<1e-20?'Not excited by this touch':`${share<.1?'< 0.1':share.toFixed(1)}% of initial retained energy`;
      button.append(canvas,label,frequency,contribution);return button;
    }));
    $('resonance-labels').innerHTML=fixture.modes.slice(0,6).map((m,i)=>`<button type="button" data-mode="${i}" aria-label="Isolate mode ${m.label}, ${m.frequency.toFixed(1)} hertz" aria-pressed="${solo===i}"><span>0${i+1}</span></button>`).join('');
  }
  function rebuild():void {
    stopAudio();fixture=resonator(kind,size);amplitudes=excite(fixture,u,v);positions=new Float64Array(fixture.modes.length);velocities=positions.slice();solo=-1;
    if(model){stage?.scene.remove(model.root);model.dispose();}model=stage?buildResonanceModel(fixture):null;if(model)stage!.scene.add(model.root);
    thumbnails();updateLabels();frameCamera();request();
  }
  function strike():void {
    unfold=false;amplitudes=excite(fixture,u,v);time=reduced.matches||lost?.008:0;playing=!reduced.matches&&!lost;last=0;
    thumbnails();updateLabels();frameCamera();request();void playAudio();
  }
  function render(now:number):void {
    raf=0;if(disposed||!visible||document.hidden)return;
    if(playing){if(last)time=Math.min(.06,time+Math.min(now-last,100)/125000);last=now;if(time>=.06){playing=false;updateLabels();}dirty=true;}
    stage?.orbit.update();
    if(dirty){
      evaluateModes(fixture,amplitudes,time,q,positions,velocities,solo);model?.update(positions,solo,unfold,u,v);
      if(stage&&!lost){
        stage.renderer.render(stage.scene,stage.camera);host.dataset.rendered='true';
        $('resonance-labels').hidden=!unfold;
        $('resonance-labels').querySelectorAll<HTMLButtonElement>('button').forEach((button,i)=>{
          button.hidden=solo>=0&&solo!==i;const point=model!.anchors[i]!.getWorldPosition(new T.Vector3()).project(stage!.camera);
          const ax=(point.x+1)*host.clientWidth/2,ay=(1-point.y)*host.clientHeight/2+host.offsetTop;
          // 1D modes share almost the same projected centre. Separate their
          // touch targets into two columns, retaining a leader to each curve.
          const separate=(kind==='string'||kind==='air')&&solo<0;
          const x=separate?host.clientWidth*(i%2?.82:.18):ax,y=separate?host.clientHeight*(.68-Math.floor(i/2)*.17)+host.offsetTop:ay;
          button.style.left=`${x}px`;button.style.top=`${y}px`;
          button.style.setProperty('--leader-length',`${separate?Math.hypot(ax-x,ay-y):0}px`);
          button.style.setProperty('--leader-angle',`${Math.atan2(ay-y,ax-x)}rad`);
        });
      }
      $<HTMLInputElement>('resonance-time').value=(time*1000).toFixed(1);$('resonance-time-value').textContent=`${(time*1000).toFixed(1)} ms`;
      dirty=false;
    }
    if(playing&&!raf)raf=requestAnimationFrame(render);
  }
  try {
    stage=createStage(host,'Interactive reference resonator. Tap to excite it. Space strikes; arrow keys orbit. Enable Orbit for touch rotation.');
    stage.renderer.toneMappingExposure=.8;
    stage.orbit.enabled=false;stage.canvas.style.touchAction='pan-y';stage.orbit.addEventListener('change',request);
    let x=0,y=0;
    listen(stage.canvas,'pointerdown',event=>{const e=event as PointerEvent;x=e.clientX;y=e.clientY;});
    listen(stage.canvas,'pointerup',event=>{
      const e=event as PointerEvent;if(!stage||!model||stage.orbit.enabled||Math.hypot(e.clientX-x,e.clientY-y)>7)return;
      if(!unfold){
        const bounds=stage.canvas.getBoundingClientRect();pointer.set((e.clientX-bounds.left)/bounds.width*2-1,-(e.clientY-bounds.top)/bounds.height*2+1);raycaster.setFromCamera(pointer,stage.camera);
        const hit=raycaster.intersectObject(model.pick,false)[0];if(!hit)return;
        const local=model.pick.worldToLocal(hit.point);u=Math.max(-.97,Math.min(.97,local.x/1.7));
        v=kind==='membrane'?local.z/1.7:kind==='plate'?local.z/(fixture.depth/fixture.width*1.7):0;
        document.querySelectorAll('[data-strike]').forEach(button=>button.setAttribute('aria-pressed','false'));
      }
      $('resonance-families').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.resonator===kind)));strike();
    });
    listen(stage.canvas,'keydown',event=>{
      const e=event as KeyboardEvent;if(e.code==='Space'){e.preventDefault();strike();return;}if(!stage||!e.key.startsWith('Arrow'))return;
      e.preventDefault();const offset=stage.camera.position.clone().sub(stage.orbit.target),s=new T.Spherical().setFromVector3(offset);
      if(e.key==='ArrowLeft')s.theta-=.15;if(e.key==='ArrowRight')s.theta+=.15;if(e.key==='ArrowUp')s.phi=Math.max(.15,s.phi-.12);if(e.key==='ArrowDown')s.phi=Math.min(Math.PI*.85,s.phi+.12);
      stage.camera.position.setFromSpherical(s).add(stage.orbit.target);stage.orbit.update();request();
    });
    listen(stage.canvas,'webglcontextlost',event=>{event.preventDefault();lost=true;playing=false;stopAudio();host.dataset.renderer='lost';$<HTMLButtonElement>('resonance-orbit').disabled=true;updateLabels();});
  }catch {host.dataset.renderer='fallback';host.innerHTML='<div class="resonance-fallback"><b>The shapes are still playable.</b><p>3D is unavailable here. Use the six mode maps, experiment controls and optional sonification below.</p></div>';$<HTMLButtonElement>('resonance-orbit').disabled=true;}
  const observer=new IntersectionObserver(entries=>{visible=entries.some(e=>e.isIntersecting);if(visible){last=0;request();}else {playing=false;last=0;if(raf)cancelAnimationFrame(raf);raf=0;stopAudio();updateLabels();}});observer.observe(host);
  const resizer=new ResizeObserver(resize);resizer.observe(host);
  listen($('resonance-strike'),'click',()=>{strike();if(matchMedia('(max-width:800px)').matches)art.scrollIntoView({block:'start',behavior:reduced.matches?'instant':'smooth'});});
  listen($('resonance-families'),'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-resonator]');if(!b)return;kind=b.dataset.resonator as ResonatorKind;playing=false;time=.008;unfold=true;u=.24;v=.16;rebuild();$('resonance-families').querySelectorAll('button').forEach(button=>button.setAttribute('aria-pressed',String(button===b)));document.querySelectorAll<HTMLButtonElement>('[data-strike]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.strike==='off')));});
  for(const id of ['resonance-modes','resonance-labels'])listen($(id),'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-mode]');if(b)chooseMode(Number(b.dataset.mode));});
  listen($('resonance-mix'),'click',()=>chooseMode(-1));
  listen($('resonance-unfold'),'click',()=>{unfold=!unfold;playing=false;updateLabels();frameCamera();request();});
  listen($('resonance-orbit'),'click',()=>{if(!stage)return;stage.orbit.enabled=!stage.orbit.enabled;stage.canvas.style.touchAction=stage.orbit.enabled?'none':'pan-y';$('resonance-orbit').setAttribute('aria-pressed',String(stage.orbit.enabled));});
  listen($('resonance-clean'),'click',()=>{const quiet=art.classList.toggle('quiet');$('resonance-clean').textContent=quiet?'Show labels':'Hide labels';$('resonance-clean').setAttribute('aria-pressed',String(quiet));});
  listen(document.querySelector('.resonance-source')!,'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-strike]');if(!b)return;const place=b.dataset.strike;u=place==='centre'?0:place==='edge'?.82:.24;v=place==='centre'?0:place==='edge'?.13:.16;document.querySelectorAll('[data-strike]').forEach(button=>button.setAttribute('aria-pressed',String(button===b)));strike();});
  listen($('resonance-size'),'input',event=>{size=Number((event.target as HTMLInputElement).value);playing=false;rebuild();});
  listen($('resonance-loss'),'input',event=>{q=Number((event.target as HTMLInputElement).value);stopAudio();updateLabels();request();});
  listen($('resonance-time'),'input',event=>{time=Number((event.target as HTMLInputElement).value)/1000;playing=false;unfold=false;updateLabels();request();});
  listen($('resonance-play'),'click',()=>{if(reduced.matches){playing=false;unfold=false;time=(time+.001)%.06;updateLabels();request();}else if(playing){playing=false;updateLabels();}else strike();});
  listen($('resonance-audio'),'click',()=>{audioEnabled=!audioEnabled;$('resonance-audio').setAttribute('aria-pressed',String(audioEnabled));if(audioEnabled){audio??=new AudioContext();void playAudio();}else {stopAudio();void audio?.suspend();$('resonance-audio-note').textContent='Sound off · normalized modal sonification.';}});
  function pause():void {playing=false;last=0;stopAudio();if(raf)cancelAnimationFrame(raf);raf=0;updateLabels();}
  listen(window,'music-plan-audio-claim',event=>{if((event as CustomEvent).detail!=='resonance')stopAudio();});
  listen(document,'visibilitychange',()=>{if(document.hidden)pause();else request();});
  listen(window,'popstate',()=>{stopAudio();});listen(reduced,'change',()=>{pause();request();});
  listen(window,'pagehide',event=>{pause();if(!(event as PageTransitionEvent).persisted){disposed=true;observer.disconnect();resizer.disconnect();cleanups.forEach(fn=>fn());if(model){stage?.scene.remove(model.root);model.dispose();}stage?.dispose();void audio?.close();}});
  listen(window,'pageshow',request);
  rebuild();resize();
}
