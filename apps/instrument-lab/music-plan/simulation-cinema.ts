import * as T from 'three';
import { createStage, type Stage } from './stage';
import { replayDisplacement, type ReplayBody } from './study-physics';

// Reconstructs archived native solver coordinates. The browser does not run
// the solver, infer a missing field, interpolate geometry, or add mesh detail.
const exhibits={
  cymbal:{header:new URL('../public/viz/cymbal-slowmo.json',import.meta.url).href,data:new URL('../public/viz/cymbal-slowmo.bin',import.meta.url).href,
    title:'Metal remembers the strike.',word:'BRONZE',description:'A curved shell moves in three dimensions. Isolate a retained coordinate to see one contribution; put them together to recover the archived motion.',
    owners:'fs-plate → fs-couple → fs-bem',source:'crates/fs-couple/examples/percussion/shell_mesh.rs',work:'M1.2-W1a',
    future:'From cymbal to a bowed body',next:'The same shell and plate building blocks are planned for arched violin plates. Measured wood tensors, joints, soundpost contact and reciprocal string loading still have to be supplied and validated.',
    limit:'Archived modal shell replay. The retained geometry and all 30 coordinates are preserved. Display finish and displacement magnification are illustrative; this is not a new converged or validated cymbal result.'},
  drum:{header:new URL('../public/viz/drum-slowmo.json',import.meta.url).href,data:new URL('../public/viz/drum-slowmo.bin',import.meta.url).href,
    title:'One strike. Two answering skins.',word:'TENSION',description:'The top and bottom heads have different modes. Watch their native coordinates together, or inspect one contribution on the selected head. The gap is their declared 165.1 mm assembly separation.',
    owners:'fs-feec · fs-couple · fs-material',source:'crates/fs-couple/examples/percussion/drum_spec.rs',work:'M1.2-W8',
    future:'From drumhead to a whole orchestra',next:'The plan composes structural motion, contact, interior air and radiation through shared physical interfaces. Material receipts and independently measured assemblies replace instrument-specific constants.',
    limit:'Archived reduced-modal head replay, six upper and three lower coordinates. Faint guides connect exported rim vertices; no shell or cavity pressure field is drawn. The two retained surfaces are preserved; this is not the newer live nonlinear drum engine.'},
} as const;
type Key=keyof typeof exhibits;
type BlobRef={offset:number;length:number;dtype:string};
type Header={frames:number;dt_s:number;bodies:{kind:'head'|'shell';head?:number;modes:number;frequencies_hz:number[];nodes:BlobRef;shapes:BlobRef;tris:BlobRef;q:BlobRef}[]};
type Surface={body:ReplayBody;base:Float32Array;delta:Float32Array;geometry:T.BufferGeometry;mesh:T.Mesh;wire:T.LineSegments;nodes:T.LineSegments};

export function mountCinema():void {
  const $=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
  const host=$('cinema-canvas'),section=$('motion'),reduced=matchMedia('(prefers-reduced-motion: reduce)');
  $('cinema-displacement').setAttribute('aria-live','off');
  const slider=$<HTMLInputElement>('cinema-time'),mode=$<HTMLSelectElement>('cinema-mode');
  const root=new T.Group(),marker=new T.Mesh(new T.SphereGeometry(.026,16,12),new T.MeshBasicMaterial({color:'#fff1c6',depthTest:false}));
  marker.renderOrder=5;root.add(marker);
  let stage:Stage|null=null,surfaces:Surface[]=[],key:Key='cymbal',header:Header|null=null,frame=750,solo=-1,pickedBody=0,pickedNode=0;
  let assembly:T.LineSegments|null=null;
  let scale=1,span=.3,raf=0,visible=false,disposed=false,lost=false,playing=false,dirty=true,lastTime=0,loadToken=0,w=0,h=0;
  let pointer:{x:number;y:number}|null=null,trace=new Float32Array(),tracePeak=1,tracePath='',opened=false;
  const cleanups:(()=>void)[]=[],cache=new Map<Key,{header:Header;bodies:ReplayBody[]}>();
  const up=new T.Color('#be813b'),down=new T.Color('#367875'),rest=new T.Color('#745532'),color=new T.Color(),point=new T.Vector3();
  const listen=(target:EventTarget,name:string,fn:EventListener)=>{target.addEventListener(name,fn);cleanups.push(()=>target.removeEventListener(name,fn));};
  function request():void {dirty=true;if(visible&&!document.hidden&&!disposed&&!lost&&!raf)raf=requestAnimationFrame(render);}
  function pause():void {playing=false;lastTime=0;$('cinema-play').textContent='Replay slowly';$('cinema-play').setAttribute('aria-pressed','false');}
  function clear():void {if(assembly){root.remove(assembly);assembly.geometry.dispose();(assembly.material as T.Material).dispose();assembly=null;}for(const s of surfaces){root.remove(s.mesh,s.wire,s.nodes);s.geometry.dispose();s.wire.geometry.dispose();s.nodes.geometry.dispose();(s.mesh.material as T.Material).dispose();(s.wire.material as T.Material).dispose();(s.nodes.material as T.Material).dispose();}surfaces=[];}
  function camera():void {
    if(!stage)return;const mobile=host.clientWidth<700;
    stage.camera.position.set(1.8,2.9,4.6);stage.camera.position.multiplyScalar((mobile?1.05:1)*(key==='drum'?1.18:1));
    stage.orbit.target.set(0,0,0);stage.orbit.update();request();
  }
  function resize():void {const nw=host.clientWidth||900,nh=host.clientHeight||600;if(Math.abs(nw-w)<2&&Math.abs(nh-h)<2)return;w=nw;h=nh;if(stage){stage.renderer.setSize(w,h,false);stage.camera.aspect=w/h;stage.camera.updateProjectionMatrix();}request();}
  function modalSelection():number {return pickedBody;}
  function modes():void {
    const selected=surfaces[modalSelection()];mode.replaceChildren(new Option('All retained coordinates','-1'));
    if(selected?.body.kind==='shell')mode.add(new Option('Bending only / omit rigid motion','-2'));
    selected?.body.frequencies_hz.forEach((f,i)=>mode.add(new Option(`${i+1} / ${f===0?'rigid coordinate':`${f.toFixed(2)} Hz`}`,String(i))));
    mode.value=String(solo);$('cinema-mode-label').textContent=key==='drum'?(pickedBody===0?'Upper head contribution':'Lower head contribution'):'Shell contribution';
    $('cinema-heads').hidden=key!=='drum';$('cinema-heads').querySelectorAll<HTMLButtonElement>('button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.head)===pickedBody)));
  }
  function makeTrace():void {
    if(!header||!surfaces[pickedBody])return;
    const b=surfaces[pickedBody]!.body,components=b.kind==='head'?1:3,offset=(pickedNode*b.modes)*components;
    trace=new Float32Array(header.frames);tracePeak=0;
    for(let f=0;f<header.frames;f++){
      let value=0;for(let k=0;k<b.modes;k++)if((solo<0||k===solo)&&!(solo===-2&&b.frequencies_hz[k]===0))value+=b.shapes[offset+k*components+(components-1)]!*b.q[f*b.modes+k]!*(components===1?-1:1);
      trace[f]=value;tracePeak=Math.max(tracePeak,Math.abs(value));
    }
    tracePath='';
    // Preserve min/max in each chart pixel bucket, including short transients.
    for(let bucket=0;bucket<600;bucket++){
      const from=Math.floor(bucket*trace.length/600),to=Math.max(from+1,Math.floor((bucket+1)*trace.length/600));
      let min=Infinity,max=-Infinity;for(let f=from;f<to;f++){min=Math.min(min,trace[f]!);max=Math.max(max,trace[f]!);}
      tracePath+=`M${bucket+1},${(52-min/Math.max(tracePeak,1e-15)*43).toFixed(2)}V${(52-max/Math.max(tracePeak,1e-15)*43).toFixed(2)}`;
    }
    $('cinema-trace-path').setAttribute('d',tracePath);$('cinema-trace-peak').textContent=`±${(tracePeak*1e6).toPrecision(3)} µm`;
    $('cinema-point').textContent=`${key==='drum'?(pickedBody===0?'Upper head':'Lower head'):'Shell'} / vertex ${pickedNode+1}`;
  }
  function update():void {
    if(!header)return;
    for(let i=0;i<surfaces.length;i++){
      const s=surfaces[i]!,selected=i===pickedBody;replayDisplacement(s.body,frame,s.delta,selected?solo:-1);
      const positions=s.geometry.getAttribute('position') as T.BufferAttribute,colors=s.geometry.getAttribute('color') as T.BufferAttribute;
      for(let v=0;v<s.base.length/3;v++){
        for(let axis=0;axis<3;axis++)(positions.array as Float32Array)[v*3+axis]=s.base[v*3+axis]!+s.delta[v*3+axis]!*scale;
        const signed=s.delta[v*3+2]!*scale/(span*.12);color.copy(rest).lerp(signed>=0?up:down,Math.min(1,Math.abs(signed)));
        colors.setXYZ(v,color.r,color.g,color.b);
      }
      positions.needsUpdate=colors.needsUpdate=true;s.geometry.computeVertexNormals();s.geometry.computeBoundingSphere();
      // The wire overlay shares these exact positions; no invented tessellation.
      const wire=s.wire.geometry.getAttribute('position') as T.BufferAttribute,idx=s.body.tris;
      for(let f=0;f<idx.length;f+=3)for(let edge=0;edge<3;edge++)for(let end=0;end<2;end++){
        const vertex=idx[f+(edge+end)%3]!;for(let axis=0;axis<3;axis++)(wire.array as Float32Array)[f*6+edge*6+end*3+axis]=(positions.array as Float32Array)[vertex*3+axis]!;
      }wire.needsUpdate=true;
      // Zero signed-Z contours of the retained piecewise-linear displacement.
      // These are not an eigenmode's nodal lines unless one mode is isolated.
      const nodal=s.nodes.geometry.getAttribute('position') as T.BufferAttribute;let segments=0;
      for(let f=0;f<idx.length;f+=3){
        const hits:number[]=[];
        for(let edge=0;edge<3;edge++){
          const a=idx[f+edge]!,b=idx[f+(edge+1)%3]!,za=s.delta[a*3+2]!,zb=s.delta[b*3+2]!;
          if((za<0&&zb>=0)||(zb<0&&za>=0)){
            const t=za/(za-zb);for(let axis=0;axis<3;axis++)hits.push((positions.array as Float32Array)[a*3+axis]!+t*((positions.array as Float32Array)[b*3+axis]!-(positions.array as Float32Array)[a*3+axis]!));
          }
        }
        if(hits.length===6){(nodal.array as Float32Array).set(hits,segments*6);segments++;}
      }
      nodal.needsUpdate=true;s.nodes.geometry.setDrawRange(0,segments*2);
    }
    const selected=surfaces[pickedBody]!;point.fromBufferAttribute(selected.geometry.getAttribute('position'),pickedNode);marker.position.copy(point);
    slider.value=String(frame);$('cinema-clock').textContent=(frame*header.dt_s*1000).toFixed(2);$('cinema-frame').textContent=`STATE ${String(frame+1).padStart(4,'0')} / ${header.frames.toLocaleString('en-US')}`;
    $('cinema-displacement').textContent=`${((trace[frame]??0)*1e6).toFixed(2)} µm`;
    $('cinema-trace-cursor').setAttribute('x1',String(1+frame/(header.frames-1)*600));$('cinema-trace-cursor').setAttribute('x2',String(1+frame/(header.frames-1)*600));
    section.dataset.frame=String(frame);request();
  }
  function render(now:number):void {
    raf=0;if(disposed||lost||!visible||document.hidden)return;
    if(playing&&header){
      if(lastTime){const advance=(now-lastTime)/8000*(header.frames-1);frame=Math.min(header.frames-1,frame+advance);}
      lastTime=now;const exact=Math.round(frame),fractional=frame;frame=exact;update();frame=fractional;
      if(frame>=header.frames-1){frame=header.frames-1;pause();}
    }
    stage?.orbit.update();if(stage&&dirty){stage.renderer.render(stage.scene,stage.camera);dirty=false;host.dataset.rendered='true';}
    if(playing&&!raf)raf=requestAnimationFrame(render);
  }
  async function load(next:Key):Promise<void> {
    const token=++loadToken;pause();key=next;solo=next==='cymbal'?-2:-1;header=null;marker.visible=false;host.dataset.ready='loading';
    $('cinema-heads').hidden=true;$('cinema-clock').textContent='—';$('cinema-frame').textContent='OPENING NATIVE STATES';$('cinema-displacement').textContent='— µm';$('cinema-trace-path').setAttribute('d','');$('cinema-trace-peak').textContent='';$('cinema-point').textContent='Opening the surface';
    $('cinema-loading').hidden=false;$('cinema-loading').textContent='Opening the native solver archive…';
    for(const id of ['cinema-play','cinema-time','cinema-mode','cinema-view','cinema-orbit','cinema-wire','cinema-probe'])$<HTMLButtonElement>(id).disabled=true;
    section.querySelectorAll<HTMLButtonElement>('[data-cinema]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.cinema===key)));
    const entry=exhibits[key];$('cinema-title').textContent=entry.title;$('cinema-description').textContent=entry.description;$('cinema-ghost').textContent=entry.word;
    $('cinema-owners').textContent=entry.owners;$('cinema-future-title').textContent=entry.future;$('cinema-future').textContent=entry.next;$('cinema-limit').textContent=entry.limit;
    $<HTMLAnchorElement>('cinema-source').href=`https://github.com/Dicklesworthstone/frankensim/blob/main/${entry.source}`;$<HTMLAnchorElement>('cinema-work').href=`#work-${entry.work}`;
    try {
      if(!cache.has(next)){
        const [json,binary]=await Promise.all([fetch(entry.header),fetch(entry.data)]);if(!json.ok||!binary.ok)throw new Error('Archive unavailable');
        const meta=await json.json() as Header,buffer=await binary.arrayBuffer();
        const bodies=meta.bodies.map(b=>({kind:b.kind,head:b.head,modes:b.modes,frequencies_hz:b.frequencies_hz,
          nodes:new Float32Array(buffer,b.nodes.offset,b.nodes.length),shapes:new Float32Array(buffer,b.shapes.offset,b.shapes.length),tris:new Uint32Array(buffer,b.tris.offset,b.tris.length),q:new Float32Array(buffer,b.q.offset,b.q.length)}));
        cache.set(next,{header:meta,bodies});
      }
      if(disposed||lost||token!==loadToken)return;clear();const cached=cache.get(next)!;header=cached.header;
      span=0;let displacementBound=0;
      for(const body of cached.bodies){
        const components=body.kind==='head'?1:3,nodes=body.nodes.length/(body.kind==='head'?2:3),base=new Float32Array(nodes*3),delta=base.slice(),qMax=new Float32Array(body.modes);
        for(let f=0;f<header.frames;f++)for(let k=0;k<body.modes;k++)qMax[k]=Math.max(qMax[k]!,Math.abs(body.q[f*body.modes+k]!));
        for(let v=0;v<nodes;v++){
          base[v*3]=body.nodes[v*(components===1?2:3)]!;base[v*3+1]=body.nodes[v*(components===1?2:3)+1]!;base[v*3+2]=components===1?(body.head===0?.1651/2:-.1651/2):body.nodes[v*3+2]!;
          span=Math.max(span,Math.hypot(base[v*3]!,base[v*3+1]!));
          for(let axis=0;axis<components;axis++){
            let bound=0;for(let k=0;k<body.modes;k++)bound+=Math.abs(body.shapes[(v*body.modes+k)*components+axis]!)*qMax[k]!;
            displacementBound=Math.max(displacementBound,bound);
          }
        }
        const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(base.slice(),3));geometry.setAttribute('color',new T.BufferAttribute(new Float32Array(base.length),3));geometry.setIndex(new T.BufferAttribute(body.tris,1));
        const mesh=new T.Mesh(geometry,new T.MeshPhysicalMaterial({vertexColors:true,side:T.DoubleSide,roughness:.43,metalness:body.kind==='shell'?.62:.15,clearcoat:.25}));mesh.castShadow=mesh.receiveShadow=true;root.add(mesh);
        const wireGeometry=new T.BufferGeometry();wireGeometry.setAttribute('position',new T.BufferAttribute(new Float32Array(body.tris.length*6),3));
        const wire=new T.LineSegments(wireGeometry,new T.LineBasicMaterial({color:'#f1d5a4',transparent:true,opacity:.13,depthWrite:false}));wire.frustumCulled=false;wire.visible=$('cinema-wire').getAttribute('aria-pressed')==='true';root.add(wire);
        const nodalGeometry=new T.BufferGeometry();nodalGeometry.setAttribute('position',new T.BufferAttribute(new Float32Array(body.tris.length*2),3));
        const contour=new T.LineSegments(nodalGeometry,new T.LineBasicMaterial({color:'#fff1c9',transparent:true,opacity:.8,depthTest:false,depthWrite:false}));contour.frustumCulled=false;contour.renderOrder=4;root.add(contour);
        surfaces.push({body,base,delta,geometry,mesh,wire,nodes:contour});
      }
      if(next==='drum'&&surfaces.length===2){
        // Assembly guides use the exported boundary edges and matching XY
        // vertices, not an invented shell surface or a visual pressure field.
        const upper=surfaces[0]!,lower=surfaces[1]!,edges=new Map<string,{a:number;b:number;count:number}>(),lines:number[]=[],rim=new Set<number>();
        for(let f=0;f<upper.body.tris.length;f+=3)for(let e=0;e<3;e++){
          const a=upper.body.tris[f+e]!,b=upper.body.tris[f+(e+1)%3]!,id=a<b?`${a}:${b}`:`${b}:${a}`,edge=edges.get(id);
          if(edge)edge.count++;else edges.set(id,{a,b,count:1});
        }
        for(const edge of edges.values())if(edge.count===1){
          rim.add(edge.a);rim.add(edge.b);
          for(const surface of [upper,lower])for(const v of [edge.a,edge.b])lines.push(surface.base[v*3]!,surface.base[v*3+1]!,surface.base[v*3+2]!);
        }
        let ordinal=0;for(const v of rim){if(ordinal++%3)continue;const x=upper.base[v*3]!,y=upper.base[v*3+1]!;
          for(let u=0;u<lower.base.length/3;u++)if(lower.base[u*3]===x&&lower.base[u*3+1]===y){lines.push(x,y,upper.base[v*3+2]!,x,y,lower.base[u*3+2]!);break;}
        }
        const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.Float32BufferAttribute(lines,3));assembly=new T.LineSegments(geometry,new T.LineBasicMaterial({color:'#c1c9a6',transparent:true,opacity:.22,depthWrite:false}));root.add(assembly);
      }
      scale=span*.4/Math.max(displacementBound,1e-15);root.scale.setScalar(1.6/span);root.rotation.x=-Math.PI/2;
      // A useful initial tracked node away from the fixed rim and centre hole.
      pickedBody=0;let distance=Infinity;const base=surfaces[0]!.base;
      for(let v=0;v<base.length/3;v++){const d=(base[v*3]!-span*.58)**2+(base[v*3+1]!-span*.15)**2;if(d<distance){distance=d;pickedNode=v;}}
      frame=750;slider.max=String(header.frames-1);marker.visible=true;marker.scale.setScalar(span*.015/.026);
      $('cinema-scale').textContent=`Motion ×${scale.toPrecision(3)}`;$('cinema-duration').textContent=`${((header.frames-1)*header.dt_s*1000).toFixed(2)} ms of native motion`;
      $('cinema-count').textContent=`${cached.bodies.reduce((n,b)=>n+b.nodes.length/(b.kind==='head'?2:3),0)} vertices · ${cached.bodies.reduce((n,b)=>n+b.tris.length/3,0)} triangles`;
      for(const id of ['cinema-play','cinema-time','cinema-mode','cinema-view','cinema-orbit','cinema-wire','cinema-probe'])$<HTMLButtonElement>(id).disabled=false;
      $('cinema-loading').hidden=true;host.dataset.ready=key;modes();makeTrace();camera();update();
      if(!opened&&!reduced.matches)play();opened=true;
    }catch {if(token!==loadToken||disposed)return;clear();$('cinema-loading').textContent='The archive could not open. Choose an instrument above to retry; the full research plan remains available below.';host.dataset.ready='error';}
  }
  try {
    stage=createStage(host,'Archived FrankenSim solver motion. Use the time slider to inspect an exact state. Arrow keys rotate; plus and minus zoom.');
    stage.scene.add(root);stage.camera.fov=33;stage.camera.updateProjectionMatrix();stage.renderer.toneMappingExposure=.85;
    stage.orbit.enablePan=false;stage.orbit.enabled=false;stage.canvas.style.touchAction='pan-y';stage.orbit.addEventListener('change',request);
    listen(stage.canvas,'pointerdown',event=>{const e=event as PointerEvent;pointer={x:e.clientX,y:e.clientY};});
    listen(stage.canvas,'pointerup',event=>{
      if(!stage||!header||!pointer)return;const e=event as PointerEvent,start=pointer;pointer=null;if(Math.hypot(e.clientX-start.x,e.clientY-start.y)>7)return;
      const rect=stage.canvas.getBoundingClientRect(),ray=new T.Raycaster();ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),stage.camera);
      const hit=ray.intersectObjects(surfaces.map(s=>s.mesh))[0];if(!hit?.face)return;
      const body=surfaces.findIndex(s=>s.mesh===hit.object),s=surfaces[body]!,local=root.worldToLocal(hit.point.clone());let best=Infinity,node=0;
      for(const v of [hit.face.a,hit.face.b,hit.face.c]){point.fromBufferAttribute(s.geometry.getAttribute('position'),v);const d=point.distanceToSquared(local);if(d<best){best=d;node=v;}}
      pause();frame=Math.round(frame);if(body!==pickedBody)solo=-1;pickedBody=body;pickedNode=node;modes();makeTrace();update();
    });
    listen(stage.canvas,'keydown',event=>{
      if(!stage)return;const e=event as KeyboardEvent;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-'].includes(e.key))return;e.preventDefault();
      const spherical=new T.Spherical().setFromVector3(stage.camera.position.clone().sub(stage.orbit.target));
      if(e.key==='ArrowLeft')spherical.theta-=.12;if(e.key==='ArrowRight')spherical.theta+=.12;if(e.key==='ArrowUp')spherical.phi=Math.max(.15,spherical.phi-.12);if(e.key==='ArrowDown')spherical.phi=Math.min(Math.PI-.15,spherical.phi+.12);
      if(e.key==='+'||e.key==='=')spherical.radius=Math.max(2,spherical.radius*.9);if(e.key==='-')spherical.radius=Math.min(14,spherical.radius/.9);
      stage.camera.position.setFromSpherical(spherical).add(stage.orbit.target);stage.orbit.update();request();
    });
    listen(stage.canvas,'webglcontextlost',event=>{event.preventDefault();lost=true;pause();for(const id of ['cinema-play','cinema-time','cinema-mode','cinema-view','cinema-orbit','cinema-wire','cinema-probe'])$<HTMLButtonElement>(id).disabled=true;$('cinema-loading').hidden=false;$('cinema-loading').textContent='3D interrupted. Reload to restore the native replay.';});
  }catch {$('cinema-loading').textContent='3D is unavailable here. Explore the acquired geometry and complete technical plan below.';lost=true;}
  listen($('cinema-exhibits'),'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-cinema]');if(b&&!lost)void load(b.dataset.cinema as Key);});
  listen(slider,'input',()=>{pause();frame=Number(slider.value);update();});
  listen(mode,'change',()=>{pause();frame=Math.round(frame);solo=Number(mode.value);makeTrace();update();});
  function play():void {if(!header||lost||disposed)return;if(frame>=header.frames-1)frame=0;playing=true;lastTime=0;$('cinema-play').textContent='Pause the replay';$('cinema-play').setAttribute('aria-pressed','true');request();}
  listen($('cinema-play'),'click',()=>{if(playing)pause();else play();});
  listen($('cinema-begin'),'click',play);
  listen($('cinema-probe'),'click',()=>{if(!surfaces.length)return;pause();frame=Math.round(frame);pickedNode=(pickedNode+1)%(surfaces[pickedBody]!.base.length/3);makeTrace();update();});
  listen($('cinema-heads'),'click',event=>{const b=(event.target as Element).closest<HTMLButtonElement>('[data-head]');if(!b||!header||lost)return;pause();frame=Math.round(frame);pickedBody=Number(b.dataset.head);pickedNode=Math.min(pickedNode,surfaces[pickedBody]!.base.length/3-1);solo=-1;modes();makeTrace();update();});
  listen($('cinema-wire'),'click',()=>{const enabled=$('cinema-wire').getAttribute('aria-pressed')!=='true';$('cinema-wire').setAttribute('aria-pressed',String(enabled));surfaces.forEach(s=>s.wire.visible=enabled);request();});
  listen($('cinema-orbit'),'click',()=>{if(!stage)return;stage.orbit.enabled=!stage.orbit.enabled;stage.canvas.style.touchAction=stage.orbit.enabled?'none':'pan-y';$('cinema-orbit').setAttribute('aria-pressed',String(stage.orbit.enabled));});
  listen($('cinema-view'),'click',camera);
  listen(reduced,'change',()=>{pause();request();});
  listen(document,'visibilitychange',()=>{if(document.hidden){pause();if(raf)cancelAnimationFrame(raf);raf=0;}else request();});
  const observer=new IntersectionObserver(entries=>{visible=entries.some(e=>e.isIntersecting);if(visible)request();else{pause();if(raf)cancelAnimationFrame(raf);raf=0;}});observer.observe(host);
  const resizer=new ResizeObserver(resize);resizer.observe(host);
  listen(window,'pagehide',event=>{if((event as PageTransitionEvent).persisted)return;disposed=true;loadToken++;observer.disconnect();resizer.disconnect();cleanups.forEach(fn=>fn());if(raf)cancelAnimationFrame(raf);clear();marker.geometry.dispose();(marker.material as T.Material).dispose();stage?.scene.remove(root);stage?.dispose();cache.clear();});
  listen(window,'pageshow',request);
  resize();if(!lost)void load('cymbal');
}
