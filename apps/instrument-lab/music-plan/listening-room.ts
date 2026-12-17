import * as T from 'three';
import {createStage,type Stage} from './stage';
import {decodePressure,pressureMix,pressureRms,fixedPressureGain,type PressureMeta} from './pressure-physics';

const metaUrl=new URL('../public/data/soundboard-modes.json',import.meta.url).href;
const dataUrl=new URL('../public/data/soundboard-modes.i16',import.meta.url).href;
const boardUrl=new URL('../public/data/piano-model.json',import.meta.url).href;
type Board={board_obj:{vertices:number[];groups:Record<string,number[]>}};
type View='score'|'body';

export function mountListeningRoom():void {
  const $=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
  const host=$('listening-canvas'),section=$('listening-room'),blendInput=$<HTMLInputElement>('listening-blend'),timeInput=$<HTMLInputElement>('listening-time');
  let stage:Stage|null=null,meta:PressureMeta|null=null,channels:Float32Array[]=[],mix:Float32Array=new Float32Array(),selected=0,blend=1,time=.15,view:View='score';
  let context:AudioContext|null=null,buffers:AudioBuffer[]=[],sources:AudioBufferSourceNode[]=[],gains:GainNode[]=[],master:GainNode|null=null,startAt=0,playing=false,audioToken=0;
  let visible=false,disposed=false,lost=false,raf=0,dirty=true,width=0,height=0,fixedGain=0,peak=1,curves:T.Line[]=[],sumLine:T.Line|null=null,curtain:T.LineSegments|null=null;
  const score=new T.Group(),body=new T.Group(),cleanup:(()=>void)[]=[],reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const listen=(target:EventTarget,name:string,fn:EventListener)=>{target.addEventListener(name,fn);cleanup.push(()=>target.removeEventListener(name,fn));};
  const normalColor=new T.Color('#557b75'),selectedColor=new T.Color('#bc6a33'),sumColor=new T.Color('#283f35');
  function request():void {dirty=true;if(visible&&!document.hidden&&!disposed&&!raf)raf=requestAnimationFrame(render);}
  function stop():void {
    audioToken++;playing=false;
    for(const source of sources){source.onended=null;try{source.stop();}catch{}source.disconnect();}
    sources=[];gains.forEach(g=>g.disconnect());gains=[];master?.disconnect();master=null;
    $('listening-play').textContent='Play the note';$('listening-play').setAttribute('aria-pressed','false');$('listening-begin').textContent='Listen to A2 ↗';$('listening-audition').textContent='Hear this mixture ↗';$('listening-audition').setAttribute('aria-pressed','false');request();
  }
  function camera():void {
    if(!stage)return;
    if(view==='score'){stage.camera.position.set(5,4.7,6.1);stage.orbit.target.set(0,.15,0);}
    else {stage.camera.position.set(3.3,2.8,3.7);if(host.clientWidth<650)stage.camera.position.multiplyScalar(1.18);stage.orbit.target.set(0,0,0);}
    stage.orbit.update();request();
  }
  function switchView(next:View):void {
    view=next;score.visible=view==='score';body.visible=view==='body';section.dataset.view=view;
    $('listening-count').textContent=view==='score'?'62':'21';
    $('listening-count-label').textContent=view==='score'?'loaded-board modes arriving as one pressure':'material groups: panel, ribs, bridges and cutoff bar';
    if(!lost)$('listening-3d-state').textContent=view==='score'?'THE SOUND AT ONE MICROPHONE':'NATIVE PIANO / SOURCE GEOMETRY';
    $('listening-views').querySelectorAll<HTMLButtonElement>('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.listeningView===view)));
    $('listening-view-note').textContent=view==='score'?'Signed pressure traces at one microphone. Trace spacing is a diagram coordinate, not a physical source position.':'Exported Model D reconstruction: panel, ribs, bridges and cutoff bar. Display finish is illustrative; no displacement field is inferred.';
    stage?.canvas.setAttribute('aria-label',view==='score'?'Three-dimensional pressure score. Time runs along each trace; depth separates archived microphone contributions.':'Exported piano soundboard reconstruction, including its panel, ribs, bridges and cutoff bar. Arrow keys rotate; plus and minus zoom.');
    camera();
  }
  function choose(component:number):void {
    if(!meta)return;selected=component;$<HTMLSelectElement>('listening-component').value=String(selected);
    $('listening-component-name').textContent=meta.frequency_hz[selected]===null?`${meta.total_modes-meta.channels+1} residual modes`:`Mode ${meta.mode_index[selected]!+1} · ${meta.frequency_hz[selected]!.toFixed(2)} Hz`;
    updateMix();
  }
  function updateMix():void {
    if(!meta)return;blend=Number(blendInput.value)/100;mix=pressureMix(channels,selected,blend);
    $('listening-blend-value').textContent=`${Math.round(blend*100)}%`;
    $('listening-rms').textContent=pressureRms(mix).toFixed(3);
    $('listening-composition').textContent=blend===1?`All ${meta.total_modes} loaded-board modes`:
      blend===0?(meta.frequency_hz[selected]===null?'Residual group only':'One modal contribution only'):`Selected contribution + ${Math.round(blend*100)}% of the other channels`;
    $('listening-presets').querySelectorAll<HTMLButtonElement>('button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.blend)===Number(blendInput.value))));
    gains.forEach((gain,i)=>{gain.gain.cancelScheduledValues(context!.currentTime);gain.gain.setTargetAtTime(i===selected?1:blend,context!.currentTime,.008);});
    curves.forEach((curve,i)=>{const material=curve.material as T.LineBasicMaterial;material.color.copy(i===selected?selectedColor:normalColor);material.opacity=i===selected?1:.12+.55*blend;});
    draw();request();
  }
  function draw():void {
    if(!meta)return;
    const frame=Math.min(meta.frames-1,Math.max(0,Math.round(time*meta.sample_rate))),windowStart=Math.min(meta.frames-481,Math.max(0,frame-240));
    curves.forEach((curve,c)=>{
      const position=curve.geometry.getAttribute('position') as T.BufferAttribute,weight=c===selected?1:blend;
      for(let j=0;j<481;j++)position.setXYZ(j,(j/480-.5)*6,channels[c]![windowStart+j]!*weight/peak*1.3,(c/(channels.length-1)-.5)*4.5);
      position.needsUpdate=true;
    });
    if(sumLine){const position=sumLine.geometry.getAttribute('position') as T.BufferAttribute;for(let j=0;j<481;j++)position.setXYZ(j,(j/480-.5)*6,mix[windowStart+j]!/peak*1.3,-3);position.needsUpdate=true;}
    if(curtain){const x=((frame-windowStart)/480-.5)*6,position=curtain.geometry.getAttribute('position') as T.BufferAttribute;position.setXYZ(0,x,-.8,-3.3);position.setXYZ(1,x,1.3,-3.3);position.setXYZ(2,x,-.8,-3.3);position.setXYZ(3,x,-.8,2.6);position.needsUpdate=true;}
    $('listening-clock').textContent=time.toFixed(3);timeInput.value=String(time);
    $('listening-window').textContent=`${(windowStart/meta.sample_rate*1000).toFixed(1)}–${((windowStart+480)/meta.sample_rate*1000).toFixed(1)} ms`;
    $('listening-pressure').textContent=(mix[frame]??0).toFixed(3);
    section.dataset.time=time.toFixed(3);
    const path=$('listening-wave-path');let d='';
    for(let j=0;j<=300;j++){const f=windowStart+Math.round(j/300*480);d+=`${j?'L':'M'}${j},${(45-(mix[f]??0)/peak*35).toFixed(2)}`;}path.setAttribute('d',d);
  }
  function render():void {
    raf=0;if(disposed||!visible||document.hidden)return;
    if(playing&&context&&meta){time=Math.max(0,Math.min(meta.frames/meta.sample_rate,context.currentTime-startAt));draw();dirty=true;if(time>=meta.frames/meta.sample_rate)stop();}
    if(!lost)stage?.orbit.update();if(stage&&!lost&&dirty){stage.renderer.render(stage.scene,stage.camera);host.dataset.rendered='true';dirty=false;}
    if(playing&&!raf)raf=requestAnimationFrame(render);
  }
  async function play():Promise<void> {
    if(!meta||!channels.length||disposed)return;
    if(playing){stop();return;}
    const token=++audioToken;
    try {
      context??=new AudioContext();await context.resume();if(token!==audioToken||disposed||document.hidden||!visible)return;
      if(!buffers.length)buffers=channels.map(values=>{const buffer=context!.createBuffer(1,values.length,meta!.sample_rate);buffer.getChannelData(0).set(values);return buffer;});
      window.dispatchEvent(new CustomEvent('music-plan-audio-claim',{detail:'listening-room'}));
      master=context.createGain();master.gain.value=fixedGain;master.connect(context.destination);startAt=context.currentTime+.025;time=0;
      sources=buffers.map((buffer,i)=>{const source=context!.createBufferSource(),gain=context!.createGain();source.buffer=buffer;gain.gain.value=i===selected?1:blend;source.connect(gain).connect(master!);source.start(startAt);gains.push(gain);return source;});
      sources[0]!.onended=()=>{if(token===audioToken){time=meta!.frames/meta!.sample_rate;stop();draw();}};
      playing=true;$('listening-play').textContent='Stop the note';$('listening-play').setAttribute('aria-pressed','true');$('listening-begin').textContent='Stop the note ■';$('listening-audition').textContent='Stop the note ■';$('listening-audition').setAttribute('aria-pressed','true');$('listening-audio-note').textContent='Native A2 pressure · one fixed playback gain · no loop or autoplay';request();
    }catch {stop();$('listening-audio-note').textContent='Audio could not start. You can still inspect the pressure score and geometry.';}
  }
  function resize():void {const w=host.clientWidth||1000,h=host.clientHeight||600;if(Math.abs(w-width)<2&&Math.abs(h-height)<2)return;width=w;height=h;if(stage){stage.renderer.setSize(w,h,false);stage.camera.aspect=w/h;stage.camera.updateProjectionMatrix();}request();}
  function disposeGroup(group:T.Group):void {group.traverse(object=>{if(object instanceof T.Mesh||object instanceof T.Line){object.geometry.dispose();for(const material of Array.isArray(object.material)?object.material:[object.material])material.dispose();}});group.clear();}
  try {
    stage=createStage(host,'Three-dimensional pressure score. Time runs along each trace; depth separates archived microphone contributions. Use the component selector to highlight a trace.');
    stage.scene.add(score,body);stage.renderer.toneMappingExposure=.86;stage.orbit.enabled=false;stage.canvas.style.touchAction='pan-y';stage.orbit.addEventListener('change',request);
    // The shared floor would cast an arbitrary object shadow under a diagram.
    stage.scene.children.filter(o=>o instanceof T.Mesh&&o.material instanceof T.ShadowMaterial).forEach(o=>o.visible=false);
    listen(stage.canvas,'webglcontextlost',event=>{event.preventDefault();lost=true;stop();$('listening-3d-state').textContent='3D interrupted · audio and controls remain available';});
    listen(stage.canvas,'keydown',event=>{if(!stage)return;const e=event as KeyboardEvent;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-'].includes(e.key))return;e.preventDefault();
      const s=new T.Spherical().setFromVector3(stage.camera.position.clone().sub(stage.orbit.target));if(e.key==='ArrowLeft')s.theta-=.12;if(e.key==='ArrowRight')s.theta+=.12;if(e.key==='ArrowUp')s.phi=Math.max(.2,s.phi-.12);if(e.key==='ArrowDown')s.phi=Math.min(Math.PI-.2,s.phi+.12);if(e.key==='+'||e.key==='=')s.radius=Math.max(2,s.radius*.9);if(e.key==='-')s.radius=Math.min(14,s.radius/.9);stage.camera.position.setFromSpherical(s).add(stage.orbit.target);stage.orbit.update();request();});
  }catch {$('listening-3d-state').textContent='3D unavailable · the waveform and listening experiment remain available';lost=true;}
  async function load():Promise<void> {
    try {
      const [headerResponse,dataResponse,boardResponse]=await Promise.all([fetch(metaUrl),fetch(dataUrl),fetch(boardUrl)]);if(!headerResponse.ok||!dataResponse.ok||!boardResponse.ok)throw new Error('Archive unavailable');
      const info=await headerResponse.json() as PressureMeta,bytes=await dataResponse.arrayBuffer(),model=await boardResponse.json() as Board;if(disposed)return;
      meta=info;channels=decodePressure(meta,bytes);fixedGain=fixedPressureGain(channels);peak=Math.max(...meta.scales_pa);
      const select=$<HTMLSelectElement>('listening-component');select.replaceChildren(...meta.frequency_hz.map((f,i)=>new Option(f===null?`The remaining ${meta!.total_modes-meta!.channels+1} modes`:`Mode ${meta!.mode_index[i]!+1} / ${f.toFixed(2)} Hz`,String(i))));
      for(let c=0;c<meta.channels;c++){const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(new Float32Array(481*3),3));const line=new T.Line(geometry,new T.LineBasicMaterial({color:normalColor,transparent:true,opacity:.6}));line.frustumCulled=false;curves.push(line);score.add(line);}
      const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(new Float32Array(481*3),3));sumLine=new T.Line(geometry,new T.LineBasicMaterial({color:sumColor}));sumLine.frustumCulled=false;score.add(sumLine);
      const cursor=new T.BufferGeometry();cursor.setAttribute('position',new T.BufferAttribute(new Float32Array(12),3));curtain=new T.LineSegments(cursor,new T.LineBasicMaterial({color:'#c18b54',transparent:true,opacity:.55}));curtain.frustumCulled=false;score.add(curtain);
      const positions=new T.Float32BufferAttribute(model.board_obj.vertices,3),bounds=new T.Box3();
      for(const [name,indices] of Object.entries(model.board_obj.groups)){
        const shape=new T.BufferGeometry();shape.setAttribute('position',positions);shape.setIndex(indices);shape.computeVertexNormals();
        const panel=name.includes('panel'),material=new T.MeshPhysicalMaterial({color:panel?'#bd8e50':name.includes('rib')?'#8c6037':'#ac7040',roughness:.56,metalness:.03,clearcoat:.13,side:T.DoubleSide});
        const mesh=new T.Mesh(shape,material);mesh.userData.part=name;body.add(mesh);
      }
      bounds.setFromObject(body);const center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3());body.children.forEach(o=>o.position.sub(center));body.scale.setScalar(3.7/Math.max(size.x,size.y,size.z));body.rotation.set(-Math.PI/2,0,-.24);
      $('listening-geometry-count').textContent=`${model.board_obj.vertices.length/3} exported vertices · ${Object.keys(model.board_obj.groups).length} material groups`;
      $('listening-loading').hidden=true;section.dataset.ready='true';for(const id of ['listening-begin','listening-play','listening-audition','listening-blend','listening-component','listening-time'])$<HTMLButtonElement>(id).disabled=false;
      choose(0);switchView('score');resize();
    }catch {if(disposed)return;$('listening-loading').textContent='The pressure archive could not load. Reload to retry; the native motion archive and full plan remain available below.';section.dataset.ready='error';}
  }
  listen($('listening-begin'),'click',()=>{void play();});listen($('listening-play'),'click',()=>{void play();});
  listen($('listening-audition'),'click',()=>{void play();});
  listen(blendInput,'input',updateMix);listen($('listening-component'),'change',()=>choose(Number($<HTMLSelectElement>('listening-component').value)));
  listen(timeInput,'input',()=>{stop();time=Number(timeInput.value);draw();request();});
  listen($('listening-presets'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-blend]');if(button){blendInput.value=button.dataset.blend!;updateMix();}});
  listen($('listening-views'),'click',event=>{const button=(event.target as Element).closest<HTMLButtonElement>('[data-listening-view]');if(button)switchView(button.dataset.listeningView as View);});
  listen($('listening-orbit'),'click',()=>{if(!stage)return;stage.orbit.enabled=!stage.orbit.enabled;stage.canvas.style.touchAction=stage.orbit.enabled?'none':'pan-y';$('listening-orbit').setAttribute('aria-pressed',String(stage.orbit.enabled));});
  listen($('listening-reset'),'click',camera);
  listen(window,'music-plan-audio-claim',event=>{if((event as CustomEvent).detail!=='listening-room')stop();});
  listen(document,'visibilitychange',()=>{if(document.hidden){stop();if(raf)cancelAnimationFrame(raf);raf=0;}else request();});
  listen(reduced,'change',()=>{stop();request();});
  const observer=new IntersectionObserver(entries=>{visible=entries.some(e=>e.isIntersecting);if(visible)request();else{stop();if(raf)cancelAnimationFrame(raf);raf=0;}});observer.observe(section);
  const resizer=new ResizeObserver(resize);resizer.observe(host);
  listen(window,'pagehide',event=>{stop();if((event as PageTransitionEvent).persisted)return;disposed=true;observer.disconnect();resizer.disconnect();cleanup.forEach(fn=>fn());if(raf)cancelAnimationFrame(raf);stage?.scene.remove(score,body);disposeGroup(score);disposeGroup(body);stage?.dispose();void context?.close();});
  listen(window,'pageshow',request);resize();void load();
}
