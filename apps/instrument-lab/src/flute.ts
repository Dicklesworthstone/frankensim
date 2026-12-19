import './flute.css';
import { performanceFor, count, rate, type Take, type Lens, type Gas } from './fluteTrace';
import { el, note, staff, staffIndex, scope, work, waveform, ladder, radiation, spectrum, feedback, position } from './flutePlots';
import { stage } from './fluteStage';
const button=(id:string)=>el<HTMLButtonElement>(id);
const buttons=(s:string)=>Array.from(document.querySelectorAll<HTMLButtonElement>(s+' button'));
const press=(b:HTMLElement,v:boolean)=>b.setAttribute('aria-pressed',String(v));
const group=(id:string,n:number)=>buttons('#'+id).forEach((b,j)=>press(b,n===j));
const clock=(s:number)=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
const signed=(v:number,d=1)=>(v>0?'+':'')+v.toFixed(d);
const play=button('play'),status=el('status'),bar=el<HTMLSelectElement>('bar');
const seek=el<HTMLInputElement>('seek'),instant=el<HTMLInputElement>('instant');
const probe=el<HTMLSelectElement>('probe');
const err=(e:unknown)=>{el('scene-error').textContent=String(e);status.textContent='Playback interrupted';};
const names=['D♯ trill','D trill','C♯ vent','C','B','B♭','A','G♯','G','F♯','F','E','D♯','D','C♯','C'];

async function start(){
  const warm=await performanceFor('warm');
  let take=warm, sound=await warm.microphone(0), mic=0;
  const takes=new Map<Gas,Take>([['warm',warm]]);
  let draw:Awaited<ReturnType<typeof stage>>|undefined,view=0,vent=6,automatic=true;
  let lens:Lens|undefined, zoom=0,step=288,slow=false,hover=-1,solo=-1;
  let point:number|undefined;
  let cursor=1.36,pristine=true,epoch=0,tick=0,last=0,prior=-1;
  let context:AudioContext|undefined,source:AudioBufferSourceNode|undefined;
  let anchor=0,looping=false,loopA=0,loopB=0,until=0,ear=0;
  let passage=1.36,edition:Gas='warm',profiles:number[][]|undefined;
  const events=warm.meta.notes;
  const bars=events.map(([, , ,k],i)=>k!==events[i-1]?.[3]?i:-1).filter(i=>i>=0);
  let concert=false;
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  // Bar and pass determine the edit. The source clock drives every
  // camera position, including seeks and a return through a repeat.
  const scenes:[number,number,string,string,number?,number?][]=[
    [1,0,'A single breath','Bach lets one flute suggest several voices by leaping between registers.'],
    [4,1,'The left hand','A pad lifts and the wave finds a shorter way out.',.242,.394],
    [7,2,'The far edge','The lips aim a narrow sheet of air. The trace follows its deflection at the edge.'],
    [9,1,'Two hands','Follow the right hand down the tube as Bach descends to low D.',.31,.505],
    [12,3,'Two lengths','Low D uses almost the whole bore. The next high G leaves the foot nearly still.'],
    [15,0,'The bass returns','Listen for the line below the broken chords.'],
    [17,1,'The first cadence','The long E leaves the fingers still as the air continues to pulse.',.475,.33],
    [20,0,'The return','The opening comes back with lighter touches of the tongue.'],
    [23,3,'Pressure nodes','Each narrow waist marks a place where the pressure changes very little.'],
    [26,1,'Cross fingerings','For the highest notes the player closes some holes beyond the first open one.',.408,.255],
    [30,2,'The tongue','A break in the stream separates two notes. A continuous stream binds them.'],
    [33,0,'A second route','The running line approaches the cadence again. This time it carries on.'],
    [38,1,'The second ending','Follow the sudden drop from the high notes to the low E.',.281,.508],
    [41,3,'The air column','Pressure moves inside the flute. The spikes show flow out of the openings.'],
    [45,0,'An answering line','Listen for the lower voice as it interrupts the rising figures.'],
    [48,1,'The right hand','The pads seal their chimneys one by one. Look for the dark ring of air under each cup.',.52,.38],
    [51,2,'The returning wave','The bore pushes back on the jet. The edge turns that motion into another pressure pulse.'],
    [54,3,'Another register','Watch for a second bulge of pressure as the melody leaps upward.'],
    [57,1,'The descent','The lower register brings the foot joint back into play.',.27,.54],
    [61,0,'The last ascent','The player keeps the air moving as the arpeggios climb.'],
    [65,3,'High A','Count the pressure lobes that survive as the last note fades.'],
  ];
  function direct(t:number){
    const onset=(j:number)=>j===0?0:j>=scenes.length?sound.duration:
      events[bars[scenes[j]![0]-1]!]![0]/1000;
    let i=0;
    while(i+1<scenes.length&&t>=onset(i+1))i++;
    const [,angle,title,caption,from=0,to=0]=scenes[i]!;
    const u=(t-onset(i))/(onset(i+1)-onset(i));
    el('bill').style.display=i===0?'block':'none';
    el('scene-title').textContent=title;
    el('scene-caption').textContent=caption;
    el('legend').textContent=angle===3?'RMS pressure · 0 to 400 Pa':'';
    return {angle,from,to,phase:motion.matches?.5:u*u*(3-2*u)};
  }
  const options=bars.map((index,j)=>{
    const k=events[index]![3];
    return new Option('Bar '+k+(j>=19&&k<=18?' · II':''),String(index));
  });
  function locate(t:number){
    let a=0,b=events.length;
    while(a+1<b){const m=(a+b)>>1;if(events[m]![0]<=t*1000)a=m;else b=m;}
    return a;
  }
  function measure(t:number){
    const n=locate(t);
    let j=bars.length-1;
    while(j>0&&bars[j]!>n)j--;
    return [bars[j]!,bars[j+1]??events.length] as const;
  }
  function time(){
    if(!source||!context)return cursor;
    let s=context.currentTime-anchor;
    if(looping&&s>=loopB)s=loopA+(s-loopB)%(loopB-loopA);
    return Math.max(0,Math.min(s,until||sound.duration));
  }
  function pause(){
    cursor=time();
    if(source){source.onended=null;source.stop();source.disconnect();source=undefined;}
    until=0;
    slow=false;
    cancelAnimationFrame(tick);
  }
  function describe(){
    const {meta:m}=take, study=m.study;
    seek.max=String(sound.duration);
    el('duration').textContent=clock(sound.duration);
    el('study').hidden=!study;
    el('experiment-name').textContent=study?'Return to Bach':'One fingering, two notes';
    el('medium').textContent=(m.cold?'Dry air':study?'Fixed keys':'Humid air')+' · '+Math.sqrt(m.gas[1]!/m.gas[0]!).toFixed(1)+' m/s sound speed';
    el('gas').hidden=study;
    button('concert').hidden=study;
    group('gas',m.cold?1:0);
    el('loop').querySelector('span')!.textContent=study?'Loop test':'Loop bar';
    bar.replaceChildren(...(study?[new Option('Fixed A','0')]:options));
    bar.disabled=study;
    buttons('#angles').forEach(b=>press(b,Number(b.dataset.m)===mic));
    status.textContent='Simulated · '+m.room+' · '+m.mics[mic]!.pcm.slice(0,10);
    button('channel').hidden=mic!==0;
    button('channel').textContent=ear?'R':'L';
    waveform(sound.getChannelData(mic?0:ear),m.fullScale);
  }
  const keys=names.map((name,i)=>{
    const b=document.createElement('button');
    b.title=(i+1)+' · '+name;
    b.setAttribute('aria-label','Inspect '+b.title);
    b.onclick=()=>selectVent(i);
    el('pads').append(b);
    return b;
  });
  function selectVent(i:number){
    if(i<0||i>=16)return;
    vent=i;automatic=false;
    if(view===4)solo=i+2;
    else if(view!==3)view=1;
    probe.selectedIndex=3;
    refresh(true);
  }
  function refresh(reset=false,scale=1){
    cancelAnimationFrame(tick);
    const run=!!source;
    play.querySelector('span')!.textContent=run?'Pause':'Play';
    play.setAttribute('aria-label',run?'Pause':'Play');
    el('icon').setAttribute('d',run?'M5 4H10V20H5ZM14 4H19V20H14Z':'M6 3L21 12 6 21Z');
    press(button('loop'),looping);
    press(button('slow'),slow);
    button('slow').textContent=slow?'Freeze':'Slow motion';
    group('zoom',zoom);group('views',view);
    document.querySelector<HTMLElement>('.micro')!.hidden=!lens;
    el('hint').hidden=!!zoom;
    el('hint').textContent=view===6?'Point to a harmonic':view===3?'Rotate to inspect the nodes':
      view===2?'Drag to orbit the lip plate':'Drag to rotate · Click a key';
    for(const id of ['stage','camera','overlay','renderer'])el(id).hidden=view>3;
    el('physics').hidden=view<4;
    el('feedback').hidden=view!==0;
    el('solo').hidden=view!==4;
    el('pin').hidden=view!==4||point===undefined;
    el('solo').textContent=solo<0?'All openings':solo===0?'Mouth only':'Vent '+(solo-1);
    el('legend').textContent=[
      '', '', '',
      lens?'Blue  −420 Pa     ·     Amber  +420 Pa':'RMS pressure   0 — 400 Pa    ·    Spikes show flow',
      'Direct pressure   −0.6 to +0.6 Pa   ·   Grey precedes capture',
      'Positive bore power enters the tube','−77 to −10 dBFS  ·  Hann window',
    ][view]!;
    el('caption').textContent=[
      'Air enters at the gold lip plate. Follow the vent carrying the most flow. Click a key or one of the sixteen bars to inspect it. Choose Mid-note to step into a single cycle.',
      'These cups pivot with the pad commands. A wide opening need not carry much flow. Compare the green trace with the height of the selected vent bar. Click another cup to move closer.',
      lens?'Follow the disturbance through thirteen stations. The gold wedge splits the jet. The percentage integrates the velocity profile above the edge. Changes in that split drive the pressure pulse.':
        'The lip slot sends air towards the sharp edge. The ribbon spans the deflections recorded over 8.33 ms. Choose Slow motion to follow a single disturbance along the jet.',
      lens?'Blue marks rarefaction and amber marks compression. Where the colour reverses, look for a narrow waist that stays put as air moves. Count these pressure nodes at each 700 Pa hold.':
        take.meta.study?'White follows the current pressure envelope. Compare the gold and green curves at the two holds. The second has a new waist near 160 mm. Click the chart to measure a vent.':
        'The shape expands with the square root of RMS pressure over 8.33 ms. Narrow waists mark pressure nodes. Select a vent on the plot to read its pressure.',
      'Click the map to move the crosshair. Opposite pressures cancel. Isolate the mouth or select a vent below. The map shows the direct wave. The microphones also hear the walls.',
      'Amber shows what the jet supplies. Green is the power delivered to the bore. The riser and radiation load can give energy back. Flow separation always removes it. The bars average this capture.',
      'Each bright ridge is a frequency reaching the selected microphone. Follow the lowest ridge and its multiples. Point to measure a frequency. Click the plot to seek.',
    ][view]!;
    prior=-1;last=performance.now();
    update(last,reset,scale);
  }
  function update(now:number,reset=false,scale=1){
    if(slow||source)tick=requestAnimationFrame(n=>update(n));
    if(slow&&lens){
      const advance=Math.floor((now-last)*.096);
      step=(step+advance)%count;
      last+=advance/.096;
    }
    const m=take.meta;
    const s=lens?(lens.startMs/1000+step/rate):time();
    const id=lens?step:Math.floor(120*s);
    if(prior===id)return;
    prior=id;
    let f=take.frame(s);
    if(lens)f=lens.inspect(f,step,m);
    const [from,end]=measure(s);
    const n=locate(s);
    const [a,b,key,k]=events[n]!;
    if(!m.study){
      bar.value=String(from);
      staff(events.slice(from,end),s*1000,n-from);
      el('pitch').textContent=s*1000>=a&&s*1000<b?note(key):'—';
    }else{
      const line=m.pitch![Math.min(129,Math.floor(s*10))]!;
      el('pitch').textContent=line?line+' Hz':'—';
      ladder(m,s);
      const {label,w,h}=shortStaff();
      label('A fingering   ·   '+(s<6.45?'upward':'downward')+' sweep',w/2,h/2);
    }
    seek.value=String(s);el('needle').style.left=(100*s/sound.duration)+'%';
    el('clock').textContent=clock(s);
    instant.value=String(step);el('ms').textContent=(step/24).toFixed(2)+' ms';
    if(automatic&&view===0){
      const peak=Math.max(...f.flow.slice(2).map(Math.abs));
      if(peak>1e-6)vent=f.flow.slice(2).findIndex(v=>Math.abs(v)===peak);
    }
    keys.forEach((button,j)=>{
      button.classList.toggle('selected',vent===j);
      button.style.setProperty('--level',(100*f.keys[j]!)+'%');
    });
    el('vent-info').textContent=names[vent]+' · '+Math.round(100*f.keys[vent]!)+'%';
    el('breath').innerHTML=Math.round(f.pressure)+' <small>Pa</small>';
    el('speed').innerHTML=f.speed.toFixed(1)+' <small>m/s</small>';
    if(concert)el('supply').textContent='Bar '+k+'  ·  '+Math.round(f.pressure)+' Pa  ·  '+f.speed.toFixed(1)+' m/s';
    el('scale').textContent=lens?'24 ms  ·  probe '+(step+1)+' / 576':'Player & sound  ·  8.33 ms';
    const eta=lens?lens.channels[45]!:f.eta;
    const sample=lens?2*step:Math.min(399,Math.max(0,Math.floor(48000*s)-400*f.index));
    const j=lens?step:Math.floor(sample/5);
    if(view===0)feedback(f,lens,j);
    el('excursion').textContent=signed(1000*eta[j]!,2)+' mm';
    scope('jet',eta,j,.00135);
    const choice=probe.selectedIndex;
    const pressure=choice===2;
    const port=choice===3;
    const pos=Math.round(m.holes[vent]![0]!/m.length*32);
    const track=lens?lens.channels[[51,69,pos,53+vent][choice]!]!:
      [f.q,f.drive,f.wave,f.flow.slice(2)][choice]!;
    const ix=lens?step:pressure?Math.round(m.holes[vent]![0]!/m.length*m.cells):port?vent:j;
    const pa=choice===1||pressure;
    const spatial=!lens&&(pressure||port);
    el('flow').textContent=(spatial?(port?'RMS ':'@'+Math.round(ix*m.length*1000/m.cells)+' mm '):'')+
      signed(track[ix]!*(pa?1:1e6),0)+(pa?' Pa':' mL/s');
    scope('response',track,ix,[.00047,210,620,.0004][choice]!);
    const pcm=sound.getChannelData(mic?0:ear);
    const first=lens?lens.startMs*48:f.index*400;
    const audio=pcm.subarray(first,first+(lens?1152:400));
    el('pressure').textContent=signed((audio[sample]??0)*1000*m.fullScale,0)+' mPa';
    scope('sound',audio,sample,.4);
    const shot=concert?direct(s):undefined;
    draw?.(f,shot?.angle??view,vent,reset,scale,m.study?profiles:undefined,shot);
    if(view===4&&lens)radiation(lens,step,m,m.mics[mic]!.angles,mic?0:ear,solo,point);
    if(view===5&&lens)work(lens,step);
    if(view===6)spectrum(pcm,s,hover);
  }
  function shortStaff(){
    const node=el<HTMLCanvasElement>('staff'),w=node.clientWidth,h=node.clientHeight;
    node.width=w*2;node.height=h*2;
    const c=node.getContext('2d')!;c.scale(2,2);c.font='12px Inter';c.textAlign='center';c.fillStyle='#80dfcf';
    return {w,h,label:(s:string,x:number,y:number)=>c.fillText(s,x,y,w)};
  }
  function ready(){
    context??=new AudioContext({sampleRate:48000});
    if(context.state!=='running')void context.resume().catch(err);
  }
  function run(stop=0){
    ready();
    if(pristine){cursor=0;pristine=false;}
    if(cursor>=sound.duration-.002)cursor=0;
    const node=context!.createBufferSource();
    node.buffer=sound;
    if(looping){
      const [lo,hi]=measure(cursor);
      loopA=take.meta.study?0:events[lo]![0]/1000;
      loopB=take.meta.study?sound.duration:(events[hi]?.[0]??sound.duration*1000)/1000;
      node.loop=true;node.loopStart=loopA;node.loopEnd=loopB;
      if(cursor>=loopB)cursor=loopA;
    }
    node.connect(context!.destination);
    node.onended=()=>{if(source===node){pause();cursor=stop?stop-1/48000:sound.duration;refresh();}};
    source=node;
    const when=context!.currentTime;
    anchor=when-cursor;
    until=stop;
    if(stop)node.start(when,cursor,stop-cursor);
    else node.start(when,cursor);
  }
  function live(){
    if(lens)cursor=lens.startMs/1000+step/rate;
    lens=undefined;zoom=0;
    if(view===4||view===5)view=3;
  }
  function go(s:number,hear:boolean,stop=0){
    epoch++;pause();live();pristine=false;
    cursor=Math.max(0,Math.min(s,sound.duration));
    if(hear)run(stop);
    refresh();
  }
  async function inspect(z:number,animate:boolean,offset=288){
    const token=++epoch;
    pause();
    if(!z){live();refresh();return;}
    pristine=false;
    const index=take.meta.study?Math.min(129,Math.floor(cursor*10)):locate(cursor)*2+z-1;
    const packet=await take.microscope(index);
    if(token!==epoch)return;
    lens=packet;zoom=z;step=offset;slow=animate;refresh();
  }
  async function switchTo(gas:Gas,m:number,s?:number,hear=false){
    const token=++epoch;
    const running=!!source||hear,mode=zoom,instant=step,animate=slow,stop=until;
    if(running)ready();
    const next=takes.get(gas)??await performanceFor(gas);
    if(gas==='cold'&&(next.meta.controls!==warm.meta.controls||
       JSON.stringify(next.meta.notes)!==JSON.stringify(warm.meta.notes)))throw Error('Different gestures');
    if(next.meta.room!==warm.meta.room||JSON.stringify([next.meta.holes,next.meta.bore])!==
       JSON.stringify([warm.meta.holes,warm.meta.bore]))throw Error('Different instrument or room');
    takes.set(gas,next);
    const track=await next.microphone(m);
    if(token!==epoch)return;
    pause();
    const change=next.meta.study!==take.meta.study;
    if(change){
      if(next.meta.study){passage=cursor;edition=take.gas;}
      if(next.meta.study)profiles=[next.frame(2.6).rms,next.frame(10.2).rms];
      looping=false;view=next.meta.study?3:0;
      live();cursor=next.meta.study?(running?0:2.6):passage;pristine=false;
    }
    sound=track;take=next;mic=m;
    if(s!==undefined)cursor=s;
    describe();
    if(mode&&!change){await inspect(mode,animate,instant);return;}
    if(running)run(!change&&stop>cursor?stop:0);
    refresh(change);
  }
  function choose(v:number){
    view=v;
    if(v===0)automatic=true;
    if(v===1)automatic=false;
    if((v===4||v===5)&&!lens){
      void inspect(2,true).catch(err);
    }else refresh(true);
  }
  play.onclick=()=>{
    epoch++;
    if(source)pause();else{live();run();}
    refresh();
  };
  button('loop').onclick=()=>{
    // Read the old clock before switching the wrapping rule.
    const resume=!!source;
    if(resume)pause();
    looping=!looping;
    if(resume)run();
    refresh();
  };
  seek.oninput=()=>go(seek.valueAsNumber,!!source);
  bar.onchange=()=>go(events[Number(bar.value)]![0]/1000,!!source);
  const fraction=(e:MouseEvent)=>e.offsetX/(e.currentTarget as HTMLElement).clientWidth;
  el('staff').onclick=e=>{
    if(take.meta.study)return;
    const [a,b]=measure(time());
    const w=el('staff').clientWidth;
    const selected=a+staffIndex(events.slice(a,b),e.offsetX,w);
    const [start,end]=events[selected]!;
    const z=zoom,v=view;
    go((start+end)/2000,false);
    if(z){view=v;void inspect(z,false).catch(err);}
  };
  for(const sign of [-1,1]){
    button(sign<0?'prev':'next').onclick=()=>{
      const i=Math.max(0,Math.min(events.length-1,locate(time())+sign));
      const [a,b]=events[i]!;
      const mode=zoom,oldView=view;
      const s=take.meta.study?time()+sign*.1:(a+b)/2000;
      go(s,false);
      if(mode){view=oldView;void inspect(mode,false).catch(err);}
    };
    button(sign<0?'back':'forward').onclick=()=>{
      slow=false;step=Math.max(0,Math.min(count-1,step+sign));refresh();
    };
  }
  buttons('#views').forEach((b,i)=>b.onclick=()=>choose(i));
  buttons('#zoom').forEach((b,i)=>b.onclick=()=>void inspect(i,false).catch(err));
  button('slow').onclick=()=>{
    if(!lens)void inspect(2,true).catch(err);
    else{slow=!slow;refresh();}
  };
  instant.oninput=()=>{step=instant.valueAsNumber;slow=false;refresh();};
  button('solo').onclick=()=>{solo=solo<0?0:solo===0?vent+2:-1;refresh();};
  button('pin').onclick=()=>{point=undefined;refresh();};
  probe.onchange=()=>refresh();
  el('stage').addEventListener('inspect',e=>selectVent((e as CustomEvent<number>).detail));
  el('home').onclick=()=>refresh(true);
  el('feedback').onclick=()=>{
    view=2;
    if(lens){slow=true;refresh(true);}
    else void inspect(2,true).catch(err);
  };
  button('wide').onclick=()=>{
    press(button('wide'),document.body.classList.toggle('wide'));
    describe();refresh(true);
    el('views').scrollIntoView({block:'start'});
  };
  button('concert').onclick=()=>{
    if(take.meta.study)return;
    concert=document.body.classList.toggle('concert');
    const toggle=button('concert');
    press(toggle,concert);
    toggle.textContent=concert?'Exit concert':'Concert view';
    if(concert){
      epoch++;live();view=0;
      if(!source)run();
    }else el('bill').style.removeProperty('display');
    describe();
    refresh(true);
    toggle.blur();
  };
  el('closer').onclick=()=>refresh(false,.78);
  el('further').onclick=()=>refresh(false,1.28);
  const field=el('physics');
  field.onpointermove=e=>{if(view===6){hover=e.offsetY;prior=-1;if(!source&&!slow)refresh();}};
  field.onpointerleave=()=>{hover=-1;if(view===6)refresh();};
  field.onclick=e=>{
    if(view===4){point=position(e);refresh();return;}
    if(view===6)go(time()+((e.offsetX-42)/(field.clientWidth-56)-.5)*3,!!source);
  };
  buttons('#gas').forEach((b,i)=>b.onclick=()=>void switchTo(i?'cold':'warm',mic).catch(err));
  buttons('#angles').forEach(b=>b.onclick=()=>void switchTo(take.gas,Number(b.dataset.m)).catch(err));
  button('channel').onclick=()=>{ear=1-ear;describe();refresh();};
  button('experiment').onclick=()=>void switchTo(take.meta.study?edition:'study',mic).catch(err);
  el('ladder').onclick=e=>go(13*(e.offsetX-35)/(el('ladder').clientWidth-46),!!source);
  button('rising').onclick=()=>{looping=false;go(1.9,true,3.4);};
  button('falling').onclick=()=>{looping=false;go(9.5,true,11);};
  button('sweep').onclick=()=>{looping=false;go(0,true);};
  buttons('nav').forEach(b=>b.onclick=()=>{
    const jump=async()=>{
      if(take.meta.study)await switchTo(edition,mic);
      const n=events.findIndex(e=>e[3]===Number(b.dataset.at))+Number(b.dataset.index??0);
      const [a,end]=events[n]!;
      go((a+end)/2000,false);
      vent=6;automatic=false;
      choose(Number(b.dataset.view));
      if(view===2)await inspect(1,true);
      if(view===1)probe.selectedIndex=3;
      refresh();
      el('shell').scrollIntoView({block:'start',behavior:'smooth'});
    };
    void jump().catch(err);
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&concert){button('concert').click();return;}
    if(document.querySelector('dialog')!.open||e.target!==document.body)return;
    if(e.code==='Space'){e.preventDefault();play.click();}
    if(e.key==='ArrowRight')button(lens?'forward':'next').click();
    if(e.key==='ArrowLeft')button(lens?'back':'prev').click();
  });
  window.addEventListener('resize',()=>{describe();refresh(true);});
  describe();refresh();
  play.disabled=false;
  button('experiment').disabled=false;
  void performanceFor('study').then(s=>{
    takes.set('study',s);
    for(const [id,j] of [['rising',26],['falling',102]] as const)
      button(id).querySelector('b')!.textContent=s.meta.pitch![j]+' Hz';
  }).catch(err);
  draw=await stage(el('stage'),warm.meta,warm.frame(cursor));
  button('concert').disabled=false;
  refresh(true);
}
el('about').onclick=()=>document.querySelector('dialog')!.showModal();
start().catch(err);
