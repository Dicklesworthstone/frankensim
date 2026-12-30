import './flute.css';
import { openPerformance, saveTransfer } from './openPerformance';
import { handView } from './fluteControls';
import { performanceFor, recordingFile, cache, editionFor, compatible, count, rate, exposureAt, studySlot, partFrames, type Take, type Lens, type Gas, type Edition } from './fluteTrace';
import { el, note, staff, staffIndex, scope, work, waveform, ladder, radiation, spectrum, feedback, position, walls } from './flutePlots';
import { hasHands, handTrace } from './fluteTrace';
import { travelling, wavePoint, playerRoll, soundField, stillArriving } from './flutePlots';
import { arrived, arrivingFlac, held as clockHeld, here, known, soon, voice, whole, type Voice } from './arrivingSound';
import { playAsMusic } from './live/liveAudio';
const button=(id:string)=>el<HTMLButtonElement>(id);
const buttons=(s:string)=>Array.from(document.querySelectorAll<HTMLButtonElement>(s+' button'));
const press=(b:HTMLElement,v:boolean)=>b.setAttribute('aria-pressed',String(v));
const group=(id:string,n:number)=>buttons('#'+id).forEach((b,j)=>press(b,n===j));
const clock=(s:number)=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
const signed=(v:number,d=1)=>(v>0?'+':'')+v.toFixed(d);
const play=button('play'),status=el('status'),bar=el<HTMLSelectElement>('bar');
const seek=el<HTMLInputElement>('seek'),instant=el<HTMLInputElement>('instant');
const probe=el<HTMLSelectElement>('probe');
const err=(e:unknown)=>{el('scene-error').textContent=String(e);};
const names=['D♯ trill','D trill','C♯ vent','C','B','B♭','A','G♯','G','F♯','F','E','D♯','D','C♯','C'];
// Both can be used while they arrive. A recording that breaks off or fails
// its digest leaves the cache, and the next press of Play fetches it again.
// One that nobody wants any more stops downloading.
const recording=cache(2,async(key:string,drop,signal)=>{
  const [id,m]=key.split(' ');
  const {file,mic}=await recordingFile(id as Edition,Number(m),signal);
  const sound=await arrivingFlac(file,mic.audio);
  whole(sound)?.catch(drop);
  if(sound.sampleRate!==48000||sound.numberOfChannels!==mic.angles.length)
    throw Error('Incorrect decoded sound dimensions');
  return sound;
});
async function listen(id:Edition,m:number,seconds:number,inUse?:string){
  const [take,sound]=await Promise.all([
    performanceFor(id).then(async take=>{await take.load(seconds);return take;}),
    recording(id+' '+m,inUse)]);
  if(sound.length!==take.meta.samples)throw Error('Wrong duration');
  return {take,sound};
}

async function start(){
  await openPerformance('Flute · Allemande',
    'Follow the jet of air across the lip plate and watch the player shape each phrase of Bach’s solo.', '48');
  const params=new URLSearchParams(location.search);
  const frame=params.has('embed')?window.frameElement as HTMLIFrameElement|null:null;
  function fitFrame(){
    if(!frame)return;
    const root=frame.ownerDocument.documentElement;
    // The explorer reserves space for two sticky bars. Use the same
    // clearance as a section jump so both concert controls stay visible.
    const section=frame.closest('.fsec');
    const top=(parseFloat(parent.getComputedStyle(root).scrollPaddingTop)||0)+
      (section?parseFloat(parent.getComputedStyle(section).scrollMarginTop)||0:0);
    const height=concert?Math.max(340,root.clientHeight-Math.ceil(top)):
      Math.ceil(document.querySelector('main')!.getBoundingClientRect().height);
    if(height>0&&frame.style.height!==height+'px')frame.style.height=height+'px';
  }
  const initial=params.has('gold')?'gold':'warm';
  const graphics=import('./fluteStage');
  const scene=Promise.all([graphics,performanceFor(initial)])
    .then(async([{stage},t])=>{await t.load(1.36);return stage(el('stage'),t.meta,t.frame(1.36));})
    .catch(e=>{
      console.warn('Flute view',e);
      err('3D unavailable. You can still play the recording and inspect the graphs.');
    });
  let {take,sound}=await listen(initial,0,1.36);
  // The last exposure whose fields were there. The page keeps it while the
  // fields of another moment arrive.
  let held=take.frame(1.36);
  const warm=take.meta;
  let mic=0;
  const inUse=()=>take.id+' '+mic;
  // The version the visitor asked for last. It can still be on its way.
  let wanted={gas:take.gas,m:mic,gold:take.gold},choice=0;
  const material=button('material'),large=button('strongest');
  let other:Take|undefined;
  const otherId=()=>editionFor(take.gas,!take.gold);
  async function companion(preheat:boolean){
    const active=take,id=otherId(),angle=mic;
    const pair=await performanceFor(id);
    if(active!==take||mic!==angle)return;
    compatible(active.meta,pair.meta);
    other=pair;
    if(view===7)refresh();
    if(preheat&&wanted.gas===take.gas&&wanted.m===mic)await recording(id+' '+angle,inUse());
  }
  let draw:Awaited<typeof scene>|undefined,view=0,vent=6,automatic=true;
  let station=12;
  let focus=0,airflow=true;
  let posture:Awaited<ReturnType<typeof handTrace>>|undefined;
  let loadingHands=false;
  const handError='Player motion unavailable. Select a player view to retry.';
  const gesture=el<HTMLInputElement>('gesture-step');
  const release=button('release');
  let centreMs=NaN,returnTo:number|undefined;
  const grip=handView(async()=>{
    if(el('scene-error').textContent===handError)el('scene-error').textContent='';
    refresh();
    if(posture||loadingHands||!grip.active)return;
    const controls=el('hand-view');
    controls.setAttribute('aria-busy','true');
    loadingHands=true;
    try{
      posture=await handTrace(warm.samples);
    }catch{
      if(grip.active)el('scene-error').textContent=handError;
      grip.clear();
    }finally{
      controls.removeAttribute('aria-busy');
      loadingHands=false;
    }
    if(grip.active)refresh(true);
  });
  let cutJet=true,cutBore=true,relief=true,compareCovers=false;
  let lens:Lens|undefined, zoom=0,step=count/2,phase=3,slow=false,hover=-1,solo=-1;
  const jetMode=()=>view===2&&!!lens;
  const probeIndex=()=>jetMode()?4*step+phase:step;
  function setProbe(index:number){
    const p=Math.min(count*(jetMode()?4:1)-1,Math.max(0,index));
    step=jetMode()?p>>2:p;
    phase=jetMode()?p%4:3;
  }
  let point:number|undefined;
  let cursor=1.36,pristine=true,epoch=0,capturing=-1,tick=0,last=0,prior=-1;
  let context:AudioContext|undefined,source:Voice|undefined;
  let anchor=0,begun=0,looping=false,loopA=0,loopB=0,until=0,ear=0;
  // lost: the recording broke off. lacks: the picture waits for its sound.
  // moving: the timer of a seek bar that has not come to rest.
  let lost=false,lacks=false,moving=0;
  let passage=1.36,edition:Gas='warm',profiles:number[][]|undefined;
  const events=warm.notes;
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
    [23,3,'Pressure nodes','Each dark band marks a place where the pressure changes very little.'],
    [26,1,'Cross fingerings','For the highest notes the player closes some holes beyond the first open one.',.408,.255],
    [30,2,'The tongue','A break in the stream separates two notes. A continuous stream binds them.'],
    [33,0,'A second route','The running line approaches the cadence again. This time it carries on.'],
    [38,1,'The second ending','Follow the sudden drop from the high notes to the low E.',.281,.508],
    [41,3,'The air column','Listen for the change of register. The mint stems show how much air oscillates at each opening.'],
    [45,0,'An answering line','Listen for the lower voice as it interrupts the rising figures.'],
    [48,1,'The right hand','The pads seal their chimneys one by one. Look for the dark ring of air under each cup.',.52,.38],
    [51,2,'The returning wave','The bore pushes back on the jet. The edge turns that motion into another pressure pulse.'],
    [54,3,'Another register','Watch for a second bright band of pressure as the melody leaps upward.'],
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
    el('legend').textContent=angle===3?'RMS pressure · 0 to 400 Pa · height ×3':'';
    return {angle,from,to,phase:motion.matches?.5:u*u*(3-2*u)};
  }
  const options=bars.map((index,j)=>{
    const k=events[index]![3];
    return new Option('Bar '+k+(j>=19&&k<=18?' · II':''),String(index));
  });
  function locate(t:number){
    let a=0,b=events.length;
    while(a+1<b){const m=(a+b)>>1;if(events[m]![0]/1000<=t)a=m;else b=m;}
    return a;
  }
  function measure(t:number){
    const n=locate(t);
    let j=bars.length-1;
    while(j>0&&bars[j]!>n)j--;
    return [bars[j]!,bars[j+1]??events.length] as const;
  }
  function time(at=context?.currentTime){
    if(!source||!context)return cursor;
    let s=Math.max(begun,at!-anchor);
    if(looping&&s>=loopB)s=loopA+(s-loopB)%(loopB-loopA);
    return Math.max(0,Math.min(s,until||sound.duration));
  }
  // A version on its way waits for the sound at one place. This wakes it when
  // the visitor has left that place.
  let moved=()=>{};
  function pause(){
    cursor=time();
    moved();
    if(source){source.onended=null;source.stop();source.disconnect();source=undefined;}
    until=0;
    returnTo=undefined;
    slow=false;
    cancelAnimationFrame(tick);
  }
  const playhead=()=>lens?lens.startMs/1000+step/rate:time();
  function describe(){
    const {meta:m}=take, study=m.study;
    const {gold}=take;
    document.documentElement.dataset.material=gold?'gold':'silver';
    press(material,gold);
    material.querySelector('.assay')!.textContent=gold?'Ag':'14K';
    el('stock').textContent=gold?'14K yellow gold':'Silver';
    el('assay-data').textContent='·  '+Math.round(m.metal.blankKg*1000)+' g tube blank  ·  '+(m.metal.young*1e-9).toFixed(1)+' GPa';
    el('assay-note').textContent=gold?'Same air and fingering. Elastic properties estimated. Key travel stays fixed.':
      'Same player, same air. Compare the tube and key covers under pressure.';
    if(study)for(const [id,i] of [['rising',26],['falling',102]] as const)
      button(id).querySelector('b')!.textContent=m.pitch![i]+' Hz';
    seek.max=String(sound.duration);
    el('duration').textContent=clock(sound.duration);
    el('study').hidden=!study;
    buttons('#views')[9]!.hidden=study;
    el('experiment-name').textContent=study?'Return to Bach':'One fingering, two notes';
    el('medium').textContent=(m.cold?'Dry air':study?'Fixed keys':'Humid air')+' · '+Math.sqrt(m.gas[1]!/m.gas[0]!).toFixed(1)+' m/s sound speed';
    el('gas').hidden=study;
    button('concert').hidden=study;
    const [,attack,mid]=buttons('#zoom');
    attack!.hidden=study;
    mid!.textContent=study?'Capture':'Mid-note';
    button('prev').setAttribute('aria-label',study?'Previous capture':'Previous note');
    button('next').setAttribute('aria-label',study?'Next capture':'Next note');
    group('gas',m.cold?1:0);
    const loopName=study?'Loop test':'Loop bar';
    el('loop').querySelector('span')!.textContent=loopName;
    el('loop').setAttribute('aria-label',loopName);
    bar.replaceChildren(...(study?[new Option('Fixed A','0')]:options));
    bar.disabled=study;
    buttons('#angles').forEach(b=>press(b,Number(b.dataset.m)===mic));
    credit();
    preparing();
    button('channel').hidden=sound.numberOfChannels===1;
    button('channel').textContent=ear?'R':'L';
    line();
  }
  // Marks the choice that is still on its way.
  function preparing(){
    const {gas,m,gold}=wanted,study=gas==='study',swaps=gold!==take.gold;
    const mark=(b:HTMLElement,v:boolean)=>v?b.setAttribute('aria-busy','true'):b.removeAttribute('aria-busy');
    mark(material,swaps);
    el('material-name').textContent=swaps?(gold?'Preparing 14K gold…':'Preparing silver…'):
      gold?'Return to the silver flute':'What if the entire flute were made of 14K gold?';
    material.setAttribute('aria-label',el('material-name').textContent!);
    buttons('#gas').forEach((b,i)=>mark(b,!study&&gas!==take.gas&&i===(gas==='cold'?1:0)));
    buttons('#angles').forEach(b=>mark(b,m!==mic&&Number(b.dataset.m)===m));
    mark(button('experiment'),study!==take.meta.study);
  }
  // What the visitor has to know about the sound stands beside Play and in
  // the footer for as long as it is true.
  let notice='',opening=0;
  const opens='Opening recording…';
  const broken='The recording did not arrive whole. Press Play to try again.';
  function say(text=''){
    if(text===notice)return;
    notice=text;
    el('notice').textContent=text;
    credit();
  }
  const credit=()=>{status.textContent=notice||'Simulated · '+(mic===3?'direct stereo':take.meta.room)+' · '+take.meta.mics[mic]!.pcm.slice(0,10);};
  const absent=(e:unknown)=>{
    console.warn('Flute version',e);
    say(lost?broken:'The other version did not arrive. Try again.');
  };
  // How much of the recording the line shows.
  let drawn=0;
  const line=()=>{
    drawn=known(sound);
    waveform(sound,sound.numberOfChannels===1?0:ear,take.meta.fullScale);
  };
  // The audio clock stands still while a jump or a loop waits for its part of
  // the recording, and when a call or another app takes the sound away.
  function awaitSound(){
    const still=!!source&&context!.state!=='running';
    if(still&&!clockHeld(context!)){
      pause();refresh();
      say('The sound was interrupted. Press Play to go on.');
    }else if(still)say(opens);
    else if(notice===opens&&!opening)say();
  }
  function follow(track:AudioBuffer){
    lost=false;
    if(notice===broken)say();
    whole(track)?.catch(e=>{
      if(sound!==track)return;
      console.warn('Flute recording',e);
      lost=true;
      if(source)pause();
      refresh();
      say(broken);
    });
  }
  async function reopen(stop:number){
    const token=epoch;
    opening++;say(opens);
    const there=await switchTo(wanted.gas).finally(()=>{opening--;});
    // Another choice can have taken over. A capture keeps the music stopped.
    if(there&&!source&&!lens&&capturing<0){run(token===epoch?stop:0);refresh();}
    else if(notice===opens&&!opening&&!source)say(lost?broken:'');
  }
  // The line of the recording grows while it arrives, and a paused picture
  // gets the sound it lacks.
  setInterval(()=>{
    if(known(sound)===drawn)return;
    line();
    if(lacks&&!source&&!slow)refresh();
  },400);
  const missing='Some of the fields did not arrive. Trying again…';
  function told(from:Take,e?:unknown){
    if(e)console.warn('Flute fields',e);
    if((from===take||from===other)&&!source&&!slow)refresh();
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
    cancelCapture();
    vent=i;automatic=false;
    if(view===4)solo=i+2;
    else if(view!==3&&view!==7)view=1;
    probe.selectedIndex=view===3?2:3;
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
    el('probes').hidden=!lens;
    button('split-next').hidden=!jetMode();
    button('split-next').disabled=!lens?.crossings.length;
    button('split-next').textContent=lens?.crossings.length?'Next split':'No split';
    instant.max=String(count*(jetMode()?4:1)-1);
    el('zoom').hidden=button('slow').hidden=view===7||view===9;
    button('repeat').hidden=button('inhale').hidden=view!==9;
    large.hidden=view!==7;
    if(view===7){
      large.disabled=take.peak(vent)===null;
      large.textContent=large.disabled?'Cover stays open':'Find peak flexure';
    }
    el('hint').hidden=!!zoom;
    el('hint').textContent=view===9?'Click the line to seek':view===8?'Click to probe the bore':
      view===7?'Click a cover to select it':view===6?'Point to a harmonic':view===5?'Follow the white line':
      view===4?(relief?'Drag to rotate · Click to probe':'Click to probe'):view===3?'Rotate to inspect the nodes':
      view===2?'Drag to orbit the lip plate':'Drag to rotate · Click a key';
    const plates=view===7&&compareCovers&&!!other;
    const scene3d=view<4||view===4&&relief||plates;
    if(plates)el('hint').textContent='Drag to rotate · Choose a vent below';
    for(const id of ['stage','camera','overlay','renderer'])el(id).hidden=!scene3d;
    el('physics').hidden=scene3d;
    grip.show(view<2&&!take.meta.study&&!concert&&hasHands());
    const showing=grip.active&&!!posture;
    const area=showing?grip.region:undefined;
    const lungs=area==='lungs';
    button('stroke').hidden=!area;
    button('stroke').textContent=lungs?'Next breath':'Next stroke';
    release.hidden=!area||lungs||!!lens;
    button('hear-note').hidden=(!lens&&!area)||take.meta.study;
    button('hear-note').textContent=area?(lungs?'Hear breath':'Hear stroke'):'Hear note';
    el('gesture').hidden=!area||!!lens;
    if(area){
      const span=lungs?650:90;
      gesture.min=String(-span);gesture.max=String(span);
      if(!lens)el('zoom').hidden=button('slow').hidden=true;
      el('hint').hidden=true;
    }
    el('feedback').hidden=view!==0||focus!==0||showing;
    el('angles3d').hidden=view!==0||showing;
    el('air').hidden=showing||view!==0&&view!==1;
    el('section').hidden=(view<2||view>4)&&view!==7;
    el('section').textContent=view===7?(compareCovers?'Wall traces':'3D covers'):
      view===4?(relief?'Flat map':'3D pressure'):view===2?(cutJet?'Show lip plate':'Cut through jet'):(cutBore?'Pressure envelope':'Cut through bore');
    group('angles3d',focus);
    press(button('air'),airflow);
    el('solo').hidden=view!==4;
    el('pin').hidden=view!==4||point===undefined;
    el('solo').textContent=solo<0?'All openings':solo===0?'Mouth only':'Vent '+(solo-1);
    el('legend').textContent=[
      '', '', '',
      (lens?'Blue  −420 Pa   ·   Amber  +420 Pa':'RMS pressure   0 — 400 Pa')+(cutBore?'   ·   Height ×3':'   ·   Spikes show flow'),
      'Direct pressure   ±0.6 Pa   ·   '+(lens?'Grey precedes capture':'30 maps/s'),
      'Positive bore power enters the tube','',
      '1 nm is one billionth of a metre',
      '', '',
    ][view]!;
    el('caption').textContent=area==='mouth'?
      'Next stroke stops at peak tongue force. Choose Release to catch the first flow at the lips. Slide back a millisecond and compare the two pressures.':
      area==='lips'?'Next stroke finds the tongue seal. Choose Release to see the jet restart, then slide forward to follow it across the lip plate.':
      lungs?'Next breath finds the strongest inward flow. Slide back to the last note and follow the diaphragm down as the two lungs fill.':
      showing?(grip.cut?
      'The red flexor brightens under tension. The light bands guide it around the joints. Tap a fingertip to follow its load as the key moves.':
      'Tap a fingertip to read its force. The pad flattens against the key before the spring gives way. Use Slow motion to catch the finger pulling away.'): [
      !airflow?'Orbit the flute or select a close-up. Turn on Airflow to trace the pressure inside and see which openings carry the sound.':
      'The contour traces pressure along the bore. '+(lens?'Mint arrows point out and blue arrows point in.':'Mint stems show flow at the mouth, foot and vents. Both readings are RMS over 8.33 ms. Choose Slow motion for direction.'),
      'These cups pivot with the pad commands. A wide opening need not carry much flow. Select Vent flow and compare the green trace with the height of the selected vent bar. Click another cup to move closer.',
      lens?'Next split stops as the centre of the jet crosses the knife. Step back once to see which side it came from. The jet moves every 5.21 µs. The other probes describe the enclosing audio sample.':
        'The lip slot sends air towards the sharp edge. The ribbon spans the deflections recorded over 8.33 ms. Choose Slow motion to follow a single disturbance along the jet.',
      cutBore&&lens?'Amber marks compression and blue marks rarefaction. Follow the white arrows through a pressure node. Click a vent to read velocity and instantaneous power at the nearest station. Positive power travels toward the foot.':
      cutBore&&!take.meta.study?'The dark bands are pressure nodes. Compare them with the open cups and the mint flow markers. Choose Slow motion to see which way the air moves through a node.':
      lens?'Blue marks rarefaction and amber marks compression. Where the colour reverses, look for a narrow waist that stays put as air moves.'+(take.meta.study?' Count these pressure nodes at each 700 Pa hold.':''):
        take.meta.study?'White follows the current pressure envelope. Compare the gold and green curves at the two holds. The second has a new waist near 160 mm. Click the chart to measure a vent.':
        'The shape expands with the square root of RMS pressure over 8.33 ms. Narrow waists mark pressure nodes. Select a vent to compare RMS pressure here with the signed sample on the probe.',
      relief?'Height shows direct pressure on a horizontal plane. Click a peak or trough. The blue and amber bars add the negative and positive contributions at that point. Look for a quiet spot where two large contributions cancel.':
        'Click the map to move the crosshair. Opposite pressures cancel. Isolate the mouth or select a vent below. Choose Direct to hear the stereo pair without room reflections.',
      'Amber shows what the jet supplies. Green is the power delivered to the bore. The riser and radiation load can give energy back. Flow separation always removes it. '+(lens?'The bars average this capture.':'The bars follow the white line.'),
      'Each bright ridge is a frequency reaching the microphone. Follow the lowest ridge and its multiples. Click to seek. The colour spans −77 to −10 dBFS in a 2,048-sample Hann window.',
      large.disabled?'The vent stays open, so the air inside never presses on this cover. Try cover 4 to find a bend.':
      plates?'The rims stay fixed. Each centre moves three times as far as the mean bend on Wall traces. Find peak flexure to compare the two metals at one instant. The dashed line shows the resting diameter.':
        'At the line, compare the two tube walls. Below, a closed cover bends like a tiny drumhead. Choose a pair and find its strongest bend. The curves and bars are sampled at 120 Hz.',
      lens?'Time runs down both maps. Amber marks compression and blue marks rarefaction. The arrows follow air velocity. Click a stripe to stop at that place and instant.':
        'Time runs down the maps. Amber travels towards the foot, blue towards the lips. Brightness shows RMS pressure over 8.33 ms. Click to follow a position. Choose Slow motion to see individual waves.',
      'Follow a blue slur. The fingers change notes while the air keeps moving. A tongue stroke dips the pressure. A mint peak shows an intake of breath.',
    ][view]!;
    prior=-1;last=performance.now();
    update(last,reset,scale);
  }
  function update(now:number,reset=false,scale=1){
    if(slow||source)tick=requestAnimationFrame(n=>update(n));
    if(slow&&lens){
      const speed=jetMode()?4:1;
      const advance=Math.floor((now-last)*.192*speed);
      setProbe((probeIndex()+advance)%(count*speed));
      last+=advance/(.192*speed);
    }
    const m=take.meta;
    const s=playhead();
    const id=lens?probeIndex():exposureAt(s);
    if(prior===id||(!lens&&view===4&&!concert&&Math.floor(prior/4)===Math.floor(id/4)))return;
    prior=id;
    const [from,end]=measure(s);
    const n=locate(s);
    // Fetch the fields of this moment and of the next ones. The player's roll
    // starts at the bar line. A loop comes back to its start.
    // While the seek bar moves, only the place where it stops counts.
    const soonest=source&&looping?loopA:view===9?Math.min(s,events[from]![0]/1000):s;
    const pair=view===7?other:undefined,shown=take;
    if(!moving){
      take.supply(soonest,s+(source?12:5),e=>told(shown,e));
      pair?.supply(s,s+(source?12:0),e=>told(pair,e));
    }
    const there=take.has(s)&&(!pair||pair.has(s));
    const box=el('scene-error');
    if(!there&&(take.failing(s)||pair?.failing(s)))box.textContent=missing;
    else if(box.textContent===missing)box.textContent='';
    if(there)held=take.frame(s);
    let f:typeof held=held;
    if(lens)f=lens.inspect(f,step,m,jetMode()?phase:3);
    const [a,b,key,k]=events[n]!;
    if(!m.study){
      bar.value=String(from);
      staff(events.slice(from,end),s*1000,n-from);
      el('pitch').textContent=s>=a/1000&&s<b/1000?note(key,k):'—';
    }else{
      const line=m.pitch![studySlot(s)]!;
      el('pitch').textContent=line?line+' Hz':'—';
      ladder(m,s);
      const {label,w,h}=shortStaff();
      label('A fingering   ·   '+(s<11?(s<6.45?'upward':'downward')+' sweep':
        (1000*f.reach).toFixed(2)+' mm flight'),w/2,h/2);
    }
    seek.value=String(s);el('needle').style.left=(100*s/sound.duration)+'%';
    el('clock').textContent=clock(s);
    instant.value=String(probeIndex());
    el('ms').textContent=jetMode()?(id/192).toFixed(3)+' ms':(step/48).toFixed(2)+' ms';
    const region=grip.region;
    const sampleAt=lens?lens.startMs*48+step:region?Math.round(s*rate):f.index*400;
    const hands=grip.active&&posture?{state:posture(sampleAt),cut:grip.cut,region}:undefined;
    if(region&&hands&&!lens){
      // The body is recorded every millisecond. Between exposures keep
      // the slot and the jet inlet on that clock, even at a silent seal.
      const p=hands.state;
      f={...f,pressure:p[51]!,speed:Math.sqrt(2*p[51]!/m.gas[0]!),height:p[52]!,
        reach:p[66]!,span:p[67]!,offset:p[68]!};
      // The transport follows the sound during a short audition. Keep
      // the millisecond ruler pinned to the selected gesture throughout.
      const ms=Math.round(1000*(returnTo??s));
      if((source&&returnTo===undefined)||!Number.isFinite(centreMs)||Math.abs(ms-centreMs)>Number(gesture.max))centreMs=ms;
      gesture.value=String(ms-centreMs);
      el('gesture-ms').textContent=signed(ms-centreMs,0)+' ms';
      const opening=posture!.releases.get(centreMs);
      release.disabled=opening===undefined||!!source;
      release.textContent=opening!==undefined&&ms>=opening?'Contact':'Release';
    }
    if(automatic&&view===0&&!concert&&!hands){
      const peak=Math.max(...f.flow.slice(2).map(Math.abs));
      if(peak>1e-6)vent=f.flow.slice(2).findIndex(v=>Math.abs(v)===peak);
    }
    const shot=concert?direct(s):undefined;
    const channel=sound.numberOfChannels===1?0:ear;
    const map=view===4&&!concert?soundField(lens??take,lens?step:f.index,m,m.mics[mic]!.angles,channel,solo,point):undefined;
    let covers;
    if(view===7&&compareCovers&&other){
      const ag=take.gold?other:take,au=take.gold?take:other;
      covers={radius:m.holes[vent]![1]!,silver:ag.shell(f.index)[33+vent]!,gold:au.shell(f.index)[33+vent]!};
    }
    draw?.(f,shot?.angle??view,vent,reset,scale,m.study?profiles:undefined,shot,m.metal.card,focus,airflow&&!hands,
      view===2?cutJet:cutBore,!!source||slow,relief?map:undefined,covers,hands);
    if(concert){
      el('supply').textContent='Bar '+k+'  ·  '+(there?Math.round(f.pressure)+' Pa  ·  '+f.speed.toFixed(1)+' m/s':'still arriving');
      lacks=false;
      return;
    }
    keys.forEach((button,j)=>{
      button.classList.toggle('selected',vent===j);
      button.style.setProperty('--level',(100*f.keys[j]!)+'%');
    });
    el('vent-info').textContent=names[vent]+' · '+Math.round(100*f.keys[vent]!)+'%';
    el('air-pressure').textContent=String(Math.round(f.pressure));
    el('jet-speed').textContent=f.speed.toFixed(1);
    el('scale').textContent=!there?'This moment is still arriving':jetMode()?'Jet 192 kHz  ·  tick '+(id+1)+' / '+count*4:
      lens?'24 ms  ·  probe '+(step+1)+' / '+count:'Player & sound  ·  8.33 ms';
    const eta=lens?(jetMode()?lens.edge:lens.channels[45]!):f.eta;
    const first=lens?lens.startMs*48:Math.min(id*400,sound.length-400);
    const sample=lens?step:Math.min(399,Math.max(0,Math.floor(48000*s+1e-6)-first));
    const j=lens?step:Math.max(0,Math.min(79,Math.floor((first+sample-f.index*400)/5)));
    if(view===0&&focus===0&&!hands)feedback(f,lens,j);
    const jetIndex=jetMode()?id:j;
    el('excursion').textContent=signed(1000*eta[jetIndex]!,jetMode()?3:2)+' mm';
    scope('jet',eta,jetIndex,.00135);
    const choice=probe.selectedIndex;
    const pressure=choice===2;
    const port=choice===3;
    const pos=Math.round(m.holes[vent]![0]!/m.length*32);
    const track=lens?lens.channels[[51,69,pos,53+vent][choice]!]!:
      [f.q,f.drive,f.wave,f.flow.slice(2)][choice]!;
    const ix=lens?step:pressure?Math.round(m.holes[vent]![0]!/m.length*m.cells):port?vent:j;
    const pa=choice===1||pressure;
    const spatial=!lens&&(pressure||port);
    const mm=pressure?Math.round((lens?pos/32:ix/m.cells)*m.length*1000):0;
    el('flow').textContent=(pressure?'@'+mm+' mm ':spatial?'RMS ':'')+
      signed(track[ix]!*(pa?1:1e6),0)+(pa?' Pa':' mL/s');
    scope('response',track,ix,[.00055,225,900,.0004][choice]!);
    const audio=lens?closeAudio:liveAudio;
    const heard=here(sound,(first+audio.length)/rate);
    if(heard)sound.copyFromChannel(audio,channel,first);
    el('pressure').textContent=heard?signed((audio[sample]??0)*1000*m.fullScale,0)+' mPa':'arriving';
    scope('sound',heard?audio:[],sample,.4);
    // The spectrum shows a second and a half on both sides.
    lacks=!here(sound,s+(view===6?1.6:.05));
    if(view===6)spectrum(sound,channel,s,hover);
    else if(!there&&view!==9&&!el('physics').hidden)stillArriving();
    else if(map&&!relief)radiation(map,m);
    else if(view===5)work(lens??take.timeline(f.index),lens?step:f.index);
    else if(view===7&&!covers)walls(take,other,f.index,vent);
    else if(view===8)travelling(m,f,lens??take,lens?step:f.index,station,take.gold);
    if(view===9){
      playerRoll(take,s,from,end,n);
      button('repeat').disabled=k>18;
      button('repeat').textContent=from>=bars[19]!&&k<=18?'Hear first pass':'Hear repeat';
    }
  }
  const liveAudio=new Float32Array(400),closeAudio=new Float32Array(1152);
  function shortStaff(){
    const node=el<HTMLCanvasElement>('staff'),w=node.clientWidth,h=node.clientHeight;
    if(node.width!==w*2||node.height!==h*2){node.width=w*2;node.height=h*2;}
    const c=node.getContext('2d')!;c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,w,h);c.font='12px Inter';c.textAlign='center';c.fillStyle='#80dfcf';
    return {w,h,label:(s:string,x:number,y:number)=>c.fillText(s,x,y,w)};
  }
  function ready(){
    if(!context){
      playAsMusic();
      context=new AudioContext({sampleRate:48000});context.onstatechange=awaitSound;
    }
    if(context.state!=='running')void context.resume().catch(err);
  }
  function finished(stop:number){
    const end=returnTo??(stop?stop-1/rate:sound.duration);
    pause();cursor=end;
  }
  function run(stop=0,replace=false){
    ready();
    if(!replace)frame?.dispatchEvent(new Event('studio-play'));
    if(lost){void reopen(stop).catch(absent);return;}
    const old=replace?source:undefined;
    const when=soon(context!);
    if(old){
      // Schedule the outgoing and incoming nodes at one audio sample.
      // No crossfade, gain change or pause for waveform/layout work.
      cursor=time(when);
      old.onended=()=>old.disconnect();
      old.stop(when);
      if(cursor>=(stop||sound.duration)){
        source=undefined;finished(stop);
        return;
      }
    }
    if(pristine){cursor=0;pristine=false;}
    if(!old&&cursor>=sound.duration-.002)cursor=0;
    const node=voice(context!,sound);
    if(looping){
      const [lo,hi]=measure(cursor);
      loopA=take.meta.study?0:events[lo]![0]/1000;
      loopB=take.meta.study?sound.duration:(events[hi]?.[0]??sound.duration*1000)/1000;
      node.loop=true;node.loopStart=loopA;node.loopEnd=loopB;
      if(cursor>=loopB)cursor=loopA;
    }
    node.connect(context!.destination);
    node.onended=()=>{if(source===node){finished(stop);refresh();}};
    source=node;
    // Until then the clock shows the place where the sound begins.
    begun=cursor;
    anchor=when-cursor;
    until=stop;
    if(stop)node.start(when,cursor,stop-cursor);
    else node.start(when,cursor);
    say(clockHeld(context!)?opens:'');
  }
  function live(){
    if(lens)cursor=playhead();
    lens=undefined;zoom=0;slow=false;
  }
  function go(s:number,hear:boolean,stop=0,centre=NaN,back?:number){
    epoch++;pause();live();pristine=false;
    centreMs=centre;returnTo=back;
    cursor=Math.max(0,Math.min(s,sound.duration));
    if(hear)run(stop);
    refresh();
  }
  function cancelCapture(){
    if(capturing===epoch)epoch++;
  }
  const captureIndex=(z:number)=>take.meta.study?studySlot(cursor):locate(cursor)*2+z-1;
  async function inspect(z:number,animate:boolean){
    const token=++epoch;
    if(!z){live();refresh();return;}
    pause();
    pristine=false;
    // Keep a usable paused view until the capture arrives. A later view
    // selection supersedes this request without cancelling a metal swap.
    capturing=token;
    refresh();
    try{
      // Another metal or air can take over meanwhile. Show its own capture.
      let packet:Lens,from:Take;
      do{
        from=take;
        packet=await from.microscope(captureIndex(z));
        await from.load(packet.startMs/1000+count/2/rate);
        if(token!==epoch)return;
      }while(from!==take);
      el('scene-error').textContent='';
      lens=packet;zoom=z;step=count/2;phase=3;slow=animate;
      refresh();
    }catch(e){if(token===epoch)throw e;}
    finally{if(capturing===token)capturing=-1;}
  }
  // The last choice wins, whatever the transport does until it is there.
  async function switchTo(gas:Gas,m=wanted.m,gold=wanted.gold){
    const token=++choice;
    if(gas==='study'&&wanted.gas!=='study')edition=wanted.gas;
    wanted={gas,m,gold};
    if(!opening)say();
    preparing();
    try{return await arrive(token);}
    catch(e){
      if(token!==choice)return false;
      wanted={gas:take.gas,m:mic,gold:take.gold};
      preparing();
      throw e;
    }
  }
  async function arrive(token:number){
    const {gas,m,gold}=wanted;
    const study=gas==='study',change=study!==take.meta.study;
    const place=()=>!change?playhead():study?2.6:passage;
    const loaded=await listen(editionFor(gas,gold),m,place(),inUse());
    if(token!==choice)return false;
    const {take:next,sound:track}=loaded;
    compatible(warm,next.meta);
    compatible(take.meta,next.meta);
    // The study compares its two holds.
    if(study)await Promise.all([next.load(2.6),next.load(10.2)]);
    // Keep the old edition playing, or its capture on screen, until the new
    // audio, fields AND microscope window are there for this place. The
    // visitor can move meanwhile. Commit on one clock tick.
    let packet:Lens|undefined,at=-1;
    for(;;){
      if(token!==choice)return false;
      const s=place(),coming=source&&!change?arrived(track,looping?loopB:s+3):undefined;
      const index=lens&&!change?captureIndex(zoom):-1,window=index<0||index===at;
      if(!coming&&next.has(s)&&window)break;
      const ready=Promise.all([coming,next.load(s),window?undefined:next.microscope(index).then(
        p=>{packet=p;at=index;},e=>{if(lens)throw e;})]);
      await Promise.race([ready,new Promise<void>(resolve=>{moved=resolve;})]);
    }
    const running=!!source,stop=until,animate=slow;
    if(change||!running)pause();
    const previous=take;
    if(change){
      // A capture on its way belongs to the old performance.
      epoch++;
      if(next.meta.study)passage=playhead();
      looping=false;view=next.meta.study?3:0;
      live();cursor=next.meta.study?(running?0:2.6):passage;pristine=false;
    }
    if(next.meta.study)profiles=[next.frame(2.6).rms,next.frame(10.2).rms];
    if(next.gas!==take.gas)other=undefined;
    else if(take.gold!==gold)other=take;
    sound=track;take=next;mic=m;
    follow(track);
    if(packet&&lens){lens=packet;slow=animate;}
    held=take.frame(place());
    if(previous.gold!==gold){
      if(gold)params.set('gold','1');else params.delete('gold');
      if(location.protocol!=='file:')history.replaceState(null,'',location.pathname+'?'+params+location.hash);
    }
    el('scene-error').textContent='';
    if(running)run(change?0:stop,!change);
    describe();
    refresh(change);
    if(view===7&&!other)void companion(false).catch(err);
    return true;
  }
  function choose(v:number){
    // A view is a reader of the transport. Only explicit inspection
    // controls may leave the audio clock for a 24 ms capture.
    cancelCapture();
    if((v===6||v===7||v===9)&&lens)live();
    if(v===7&&take.peak(vent)===null)vent=3;
    view=v;
    if(view===7&&!other)void companion(false).catch(err);
    if(v===0){automatic=true;focus=0;}
    if(v===1)automatic=false;
    refresh(true);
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
  seek.oninput=()=>{
    clearTimeout(moving);
    moving=window.setTimeout(()=>{moving=0;if(!source&&!slow)refresh();},200);
    go(seek.valueAsNumber,!!source);
  };
  bar.onchange=()=>go(events[Number(bar.value)]![0]/1000,!!source);
  el('staff').onclick=e=>{
    if(take.meta.study)return;
    const [a,b]=measure(time());
    const w=el('staff').clientWidth;
    const selected=a+staffIndex(events.slice(a,b),e.offsetX,w);
    const [start,end]=events[selected]!;
    const z=zoom;
    go((start+end)/2000,false);
    if(z)void inspect(z,false).catch(err);
  };
  for(const sign of [-1,1]){
    button(sign<0?'prev':'next').onclick=()=>{
      const i=Math.max(0,Math.min(events.length-1,locate(time())+sign));
      const [a,b]=events[i]!;
      const mode=zoom;
      const s=take.meta.study?studySlot(time(),sign)/10:(a+b)/2000;
      go(s,false);
      if(mode)void inspect(mode,false).catch(err);
    };
    button(sign<0?'back':'forward').onclick=()=>{
      slow=false;setProbe(probeIndex()+sign);refresh();
    };
  }
  buttons('#views').forEach((b,i)=>b.onclick=()=>choose(i));
  buttons('#angles3d').forEach((b,i)=>b.onclick=()=>{focus=i;refresh(true);});
  button('air').onclick=()=>{airflow=!airflow;refresh();};
  button('section').onclick=()=>{
    if(view===2)cutJet=!cutJet;
    if(view===3)cutBore=!cutBore;
    if(view===4)relief=!relief;
    if(view===7)compareCovers=!compareCovers;
    refresh(true);
  };
  buttons('#zoom').forEach((b,i)=>b.onclick=()=>void inspect(i,false).catch(err));
  button('slow').onclick=()=>{
    if(!lens)void inspect(2,true).catch(err);
    else{slow=!slow;refresh();}
  };
  instant.oninput=()=>{setProbe(instant.valueAsNumber);slow=false;refresh();};
  gesture.oninput=()=>go((centreMs+gesture.valueAsNumber)/1000,false,0,centreMs);
  release.onclick=()=>{
    const opening=posture?.releases.get(centreMs);
    if(opening===undefined)return;
    go((Math.round(playhead()*1000)>=opening?centreMs:opening)/1000,false,0,centreMs);
  };
  button('stroke').onclick=()=>{
    if(!posture)return;
    const times=grip.region==='lungs'?posture.intakes:posture.closures;
    if(!times.length)return;
    const here=(returnTo??playhead())*1000;
    const after=times.includes(centreMs)&&!lens?Math.max(here,centreMs):here;
    const next=times.find(t=>t>after+.5)??times[0]!;
    go(next/1000,false,0,next);
  };
  button('split-next').onclick=()=>{
    if(!jetMode()||!lens?.crossings.length)return;
    slow=false;
    setProbe(lens.crossings.find(t=>t>probeIndex())??lens.crossings[0]!);
    refresh();
  };
  button('hear-note').onclick=()=>{
    looping=false;
    if(grip.region&&posture){
      const here=returnTo??playhead(),lungs=grip.region==='lungs';
      const ms=lens||!Number.isFinite(centreMs)?Math.round(here*1000):centreMs;
      const centre=ms/1000;
      go(centre-(lungs?.75:.14),true,Math.min(sound.duration,centre+(lungs?.82:.36)),ms,here);
      return;
    }
    const [a,b]=events[locate(playhead())]!;
    go(Math.max(0,a/1000-.06),true,b/1000+.12);
  };
  button('solo').onclick=()=>{solo=solo<0?0:solo===0?vent+2:-1;refresh();};
  button('pin').onclick=()=>{point=undefined;refresh();};
  probe.onchange=()=>refresh();
  el('stage').addEventListener('inspect',e=>selectVent((e as CustomEvent<number>).detail));
  el('stage').addEventListener('listen-at',e=>{point=(e as CustomEvent<number>).detail;refresh();});
  el('home').onclick=()=>refresh(true);
  el('feedback').onclick=()=>{
    if(source){choose(2);return;}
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
    fitFrame();
    if(concert)frame?.scrollIntoView({block:'end'});
    describe();
    refresh(true);
    toggle.blur();
  };
  el('closer').onclick=()=>refresh(false,.78);
  el('further').onclick=()=>refresh(false,1.28);
  const field=el('physics');
  button('repeat').onclick=()=>{
    const [from]=measure(time());
    const j=bars.indexOf(from);
    if(events[from]![3]>18)return;
    go(events[bars[j>=19?j-19:j+19]!]![0]/1000,true);
  };
  button('inhale').onclick=()=>{
    const breaths=events.filter((row,i)=>events[i+1]&&events[i+1]![0]>row[1]);
    const next=breaths.find(row=>row[1]>time()*1000+820)??breaths[0]!;
    looping=false;
    go(next[1]/1000-.8,true);
  };
  field.onpointermove=e=>{if(view===6){hover=e.offsetY;prior=-1;if(!source&&!slow)refresh();}};
  field.onpointerleave=()=>{hover=-1;if(view===6)refresh();};
  field.onclick=e=>{
    if(view===8){
      const pick=wavePoint(field.clientWidth,field.clientHeight,e.offsetX,e.offsetY);
      station=pick.station;
      if(lens&&pick.step!==null){slow=false;step=pick.step;}
      refresh();return;
    }
    if(view===9){
      const [from,end]=measure(time()),a=events[from]![0],b=events[end]?.[0]??events[end-1]![1];
      const l=field.clientWidth>560?40:17;
      const part=Math.min(.99999,Math.max(0,(e.offsetX-l)/(field.clientWidth-2*l)));
      go((a+(b-a)*part)/1000,!!source);return;
    }
    if(view===4){point=position(e);refresh();return;}
    if(view===7){selectVent(Math.floor((e.offsetX-28)*16/(field.clientWidth-48)));return;}
    if(view===6)go(playhead()+((e.offsetX-42)/(field.clientWidth-56)-.5)*3,!!source);
  };
  buttons('#gas').forEach((b,i)=>b.onclick=()=>void switchTo(i?'cold':'warm').catch(absent));
  buttons('#angles').forEach(b=>b.onclick=()=>void switchTo(wanted.gas,Number(b.dataset.m)).catch(absent));
  button('channel').onclick=()=>{ear=1-ear;describe();refresh();};
  button('experiment').onclick=()=>void switchTo(wanted.gas==='study'?edition:'study').catch(absent);
  button('compare').onclick=()=>{choose(7);el('shell').scrollIntoView({block:'start'});};
  large.onclick=()=>{
    const t=take.peak(vent);
    if(t!==null)go(t,false);
  };
  material.onclick=()=>void switchTo(wanted.gas,wanted.m,!wanted.gold).catch(absent);
  el('ladder').onclick=e=>go(sound.duration*(e.offsetX-35)/(el('ladder').clientWidth-46),!!source);
  button('retreat').onclick=()=>{looping=false;go(10.4,true,13.5);};
  button('rising').onclick=()=>{looping=false;go(1.9,true,3.4);};
  button('falling').onclick=()=>{looping=false;go(9.5,true,11);};
  button('sweep').onclick=()=>{looping=false;go(0,true);};
  buttons('nav').forEach(b=>b.onclick=()=>{
    const jump=async()=>{
      if((take.meta.study||wanted.gas==='study')&&!await switchTo(edition))return;
      const n=events.findIndex(e=>e[3]===Number(b.dataset.at))+Number(b.dataset.index??0);
      const [a,end]=events[n]!;
      go('onset' in b.dataset?a/1000:(a+end)/2000,!!source);
      const target=Number(b.dataset.view);
      vent=target===7?3:b.dataset.at==='19'&&target===1?8:6;
      automatic=false;
      if(target===7)compareCovers=true;
      if(target===2)cutJet=true;
      if(target===3)cutBore=true;
      if(target===4)relief=true;
      choose(target);
      if(!source&&'split' in b.dataset){
        await inspect(2,false);
        if(view===2&&lens)button('split-next').click();
      }else if(!source&&target===2)void inspect(1,true).catch(err);
      if(!source&&'slow' in b.dataset)void inspect(2,true).catch(err);
      if(target===1)probe.selectedIndex=3;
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
  if(frame){
    document.documentElement.classList.add('embedded');
    new ResizeObserver(fitFrame).observe(document.querySelector('main')!);
    frame.addEventListener('studio-pause',()=>{
      if(source){pause();refresh();}
    });
  }
  window.addEventListener('resize',()=>{describe();refresh(true);});
  describe();refresh();
  play.disabled=false;
  button('experiment').disabled=false;
  button('concert').disabled=material.disabled=button('compare').disabled=false;
  follow(sound);
  draw=await scene;
  refresh(true);
  // Once its own recording is there, a desktop fetches the other metal's and
  // the rest of the fields, so that a switch or a jump finds them.
  if(!saveTransfer)void (async()=>{
    const opened=take;
    await whole(sound);
    await companion(true);
    for(let s=0;s<sound.duration&&take===opened;s+=partFrames/opened.meta.hz)await opened.load(s);
  })().catch(()=>{});
}
el('about').onclick=()=>document.querySelector('dialog')!.showModal();
start().catch(e=>{err(e);status.textContent=play.disabled?'Performance unavailable':'Scene unavailable';});
