import './flute.css';
import { performanceFor, type Exposure, type Take } from './fluteTrace';
import { stage } from './fluteStage';

const el=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
const play=el<HTMLButtonElement>('play');
const seek=el<HTMLInputElement>('seek');
const buttons=(selector:string)=>[...document.querySelectorAll<HTMLButtonElement>(selector+' button')];
const clock=(s:number)=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
const note=(n:number)=>['C','C♯','D','D♯','E','F','F♯','G','G♯','A','B♭','B'][n%12]+String(Math.floor(n/12)-1);
const read=(id:string,n:number,unit:string,digits=0)=>{
  el(id).innerHTML=n.toFixed(digits)+' <small>'+unit+'</small>';
};
function chart(id:string){
  const c=el<HTMLCanvasElement>(id);
  const scale=window.devicePixelRatio;
  const w=c.clientWidth,h=c.clientHeight;
  if(c.width!==Math.round(w*scale)||c.height!==Math.round(h*scale)){
    c.width=Math.round(w*scale);
    c.height=Math.round(h*scale);
  }
  const ctx=c.getContext('2d')!;
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
function graph(f:Exposure,mode:number,meta:Take['meta']){
  const {ctx,w,h}=chart('trace');
  const keys=mode===1, lip=mode===2;
  const series=keys?f.flow.slice(2):lip?f.eta:f.rms;
  const scale=keys?.0005:lip?.001:500;
  const peak=Math.max(...series.map(Math.abs));
  const cap=Math.max(1,Math.ceil(peak/scale))*scale;
  el('plot-title').textContent=keys?'Vent flow · RMS':lip?'Jet deflection · 8.33 ms':'Bore pressure · RMS';
  el('plot-max').textContent=keys?'0 – '+Math.round(cap*1e6)+' mL/s':lip?'±'+Math.round(cap*1000)+' mm':'0 – '+Math.round(cap)+' Pa';
  const baseline=lip?h/2:h-2;
  ctx.fillStyle='#d2f2f026';ctx.fillRect(0,baseline,w,1);
  ctx.fillStyle='#91c0bd66';
  if(!keys&&!lip)for(const [x] of meta.holes) ctx.fillRect(x!/meta.length*w,baseline-6,1,6);
  ctx.beginPath();
  ctx.strokeStyle='#8bdeca';ctx.lineWidth=1.55;
  if(keys){
    series.forEach((value,i)=>{
      const x=(i+.5)*w/series.length;
      ctx.fillStyle='#91c0bd33';ctx.fillRect(x-3,0,6,h);
      ctx.fillStyle='#8bdeca';ctx.fillRect(x-3,h,6,-h*value/cap);
      ctx.fillStyle='#edc386';ctx.fillRect(x-5,h-2-(h-3)*f.keys[i]!,10,2);
    });
  }else{
    series.forEach((value,i)=>ctx.lineTo(i*w/(series.length-1),baseline-(baseline-2)*value/cap));
    ctx.stroke();
    if(!lip){
      ctx.lineTo(w,h);ctx.lineTo(0,h);
      const fog=ctx.createLinearGradient(0,0,0,h);
      fog.addColorStop(0,'#89decc88');fog.addColorStop(1,'#89decc0a');
      ctx.fillStyle=fog;ctx.fill();
    }
  }
  el('r-label').textContent=lip?'Lip to edge':keys?'Open keys':'Peak bore RMS';
  if(lip) read('maximum',f.reach*1000,'mm',2);
  else if(keys) read('maximum',f.keys.reduce((v,x)=>v+x,0),'of 16',1);
  else read('maximum',Math.max(...f.rms),'Pa');
}

async function start(){
  let take=await performanceFor('warm');
  const warm=take;
  const {meta}=warm, duration=warm.audio.duration;
  seek.max=String(duration);
  el('duration').textContent=clock(duration);
  let mode=0;
  const show=buttons('#views'), gases=buttons('#gas');
  const status=el('status');
  const setGas=()=>{
    el('medium').textContent=(take.meta.cold?'Dry':'Humid')+' · '+Math.sqrt(take.meta.gas[1]!/take.meta.gas[0]!).toFixed(1)+' m/s sound speed';
    gases.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number(take.meta.cold))));
    status.textContent='Simulated · '+take.meta.room+' room · '+take.meta.pcm.slice(0,10);
  };
  let draw:Awaited<ReturnType<typeof stage>>|undefined;
  let previous=-1;
  const sync=(reset=false)=>{
    const time=take.audio.currentTime;
    const frame=take.frame(time);
    if(!reset&&previous===frame.index)return;
    previous=frame.index;
    seek.value=String(time);
    el('clock').textContent=clock(time);
    draw?.(frame,mode,reset);
    read('breath',frame.pressure,'Pa');
    read('speed',frame.speed,'m/s',1);
    graph(frame,mode,meta);
    const {ctx,w,h}=chart('notes');
    const px=w/duration;
    let pitch='—',bar=1;
    for(const [a,b,m,k] of meta.notes){
      const here=a<=1000*time&&1000*time<b;
      ctx.fillStyle=here?'#fff0cc':a<1000*time?'#efc586':'#78a1a5';
      ctx.fillRect(a*px/1000,4+(93-m)*(h-10)/31,Math.max(1,(b-a)*px/1000-.35),2.6);
      if(here){pitch=note(m);bar=k;}
      else if(b<=1000*time)bar=k;
    }
    el('pitch').textContent=pitch;
    el('bar').textContent='Bar '+bar;
  };
  let tick=0;
  function state(){
    cancelAnimationFrame(tick);
    const playing=!take.audio.paused;
    el('icon').setAttribute('d',playing?'M5 4H10V20H5ZM14 4H19V20H14Z':'M6 3L21 12 6 21Z');
    play.setAttribute('aria-label',playing?'Pause':'Play');
    const update=()=>{sync();if(!take.audio.paused) tick=requestAnimationFrame(update);};
    update();
  }
  const watch=(t:Take)=>{
    t.audio.onpause=t.audio.onplay=t.audio.onended=state;
    t.audio.onseeked=()=>sync();
  };
  watch(warm);
  setGas();
  const toggle=()=>{
    if(take.audio.paused) void take.audio.play().catch(e=>status.textContent=String(e));
    else take.audio.pause();
  };
  play.onclick=toggle;
  play.disabled=false;
  document.addEventListener('keydown',e=>{
    if(e.code==='Space'&&e.target===document.body&&!document.querySelector('dialog')!.open){
      e.preventDefault();toggle();
    }
  });
  seek.oninput=()=>{take.audio.currentTime=seek.valueAsNumber;sync();};
  buttons('nav').forEach(b=>b.onclick=()=>{
    const [a,bound]=meta.notes.find(r=>r[3]===Number(b.dataset.at))!;
    take.audio.currentTime=(take.audio.paused?(a+bound)/2:a)/1000;
    sync();
  });
  for(const direction of [-1,1]){
    el(direction<0?'prev':'next').onclick=()=>{
      take.audio.pause();
      const now=take.audio.currentTime*1000;
      const i=direction>0?meta.notes.findIndex(r=>r[0]>now):meta.notes.findIndex(r=>r[1]>now);
      const next=(i===-1?meta.notes.length:i)-(direction<0?1:0);
      const [a,b]=meta.notes[Math.min(meta.notes.length-1,Math.max(0,next))]!;
      take.audio.currentTime=(a+b)/2000;
      sync();
    };
  }
  const captions=['','Gold marks show key opening. Green bars show air flow.',
    'Gold marks the lip slot. The ribbon sketches its path to the simulated range at the edge.',
    'Pressure envelope · radius grows with √RMS. Spikes show aperture flow.'];
  show.forEach((b,i)=>b.onclick=()=>{
    mode=i;
    show.forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));
    el('view-caption').textContent=captions[i]!;
    sync(true);
  });
  el('home').onclick=()=>sync(true);
  window.addEventListener('resize',()=>sync(true));
  sync(true);
  gases[1]!.disabled=true;
  void performanceFor('cold').then(cold=>{
    if(cold.meta.controls!==meta.controls||cold.meta.room!==meta.room||
       JSON.stringify([cold.meta.notes,cold.meta.bore,cold.meta.holes])!==JSON.stringify([meta.notes,meta.bore,meta.holes]))
      throw Error('Comparison must use identical gestures and instrument');
    watch(cold);
    gases[1]!.disabled=false;
    gases.forEach((b,i)=>b.onclick=()=>{
      const next=i?cold:warm;
      if(take===next)return;
      const playing=!take.audio.paused;
      take.audio.pause();
      next.audio.currentTime=take.audio.currentTime;
      take=next;
      setGas();sync(true);
      if(playing)toggle();
    });
  }).catch(e=>status.textContent=String(e));
  draw=await stage(el('stage'),meta,take.frame(take.audio.currentTime));
  sync(true);
}
el('about').onclick=()=>document.querySelector('dialog')!.showModal();
start().catch(e=>{el('scene-error').textContent=String(e);el('status').textContent='Load interrupted';});
