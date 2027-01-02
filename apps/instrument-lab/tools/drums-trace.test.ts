import {test} from "bun:test";
import assert from "node:assert/strict";
import {Color,Group,InstancedMesh,Mesh,MeshBasicMaterial,PerspectiveCamera,Quaternion,Vector3 as V} from "three";
import {PadPlane,balance,layFingers,leanFor,playingArm} from "../src/anatomy/strikingHand";
import adult from "../../../data/anatomy/human/arm.json";
import {Motion,patternPeak,patterns,RATE,type Meta,type Stroke,type Take} from "../src/drums/trace";
import {RINGS,SPOKES,buildSet,type DrumSet} from "../src/drums/set";
import {Lingering,airTones,skinTones,tonesOver} from "../src/drums/air";
import {Sticks,rehearsal} from "../src/drums/sticks";
import {Player} from "../src/drums/player";
import {rehearse} from "../src/anatomy/impactDrive";
import {goingHome,driveOf} from "../src/drums/technique";
import controller from "../../../data/instruments/descriptions/drums/controller.json";
import geometry from "../src/drums/geometry.json";
import {compareLoads,matchedBands,mismatch,toneOf} from "../src/drums/tone";
import {between,brightness,peaks,transform} from "../src/drums/plots";
import {LiveSet,padPlace,pads,type Hit} from "../src/drums/live";

test("faster cymbals widens only the hat's grid and preserves the playing controls",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  const grids=()=>Object.fromEntries(kit.timing().map(({piece})=>[piece,kit.spacing(piece)]));
  const before=grids();
  kit.wires(false);kit.press(12);
  kit.fastCymbals=true;
  assert.deepEqual(grids(),{...before,hihat:6.5});
  assert.ok(kit.spacing("hihat")>before.hihat!);
  assert.equal(kit.minimumRate("ride"),48000,"the lighter ride is lighter by its held waves alone");
  kit.fastCymbals=false;
  assert.deepEqual(grids(),before);
  assert.equal(kit.panel.wires,false);
  assert.equal(kit.manual,12);
});

test("kit tuning changes one head, survives snare and metal switches, and clears at the original settings",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  // The four drums as the performance's player tunes them (session-kit.tsv).
  for(const [p,...pulls] of [["kick",1160,2100],["snare",3820,3700],["tom-12",1886,1848],["tom-14",1116,1396]] as const)
    assert.deepEqual(kit.tensions(p),pulls);
  kit.tuneHeads("snare",120,100);kit.wires(false);
  assert.throws(()=>kit.tuneHeads("snare",99,NaN),/tensions/);
  const heavy=new LiveSet("kit",noop,noop,noop,1,true);
  heavy.inherit(kit);
  // A gold head weighs ten times as much and has its own tensions; the player's turn of the rods is kept.
  assert.deepEqual(heavy.tensions("snare"),[25945*1.2,30600]);
  assert.deepEqual(heavy.dials("tom-12"),[100,100]);
  assert.equal(heavy.tensions("ride"),undefined);
  heavy.hits.push({piece:"snare",x:0,y:.02,v:3,frame:0} as Hit);
  const off=heavy.phrase().live.tracks[0]!;
  assert.equal(off.piece,"snare-off");
  assert.deepEqual(heavy.phrase().finer.tracks[0],{...off,scale:4,reduction:undefined});
  const read=(set:LiveSet)=>new Map(set.phrase().live.tracks[0]!.cards!.settings.split("\n").map(row=>row.split("\t") as [string,string]));
  const bare=read(heavy);
  assert.equal(bare.get("heads"),heavy.tensions("snare")!.join());
  assert.equal(bare.get("solid"),"8e10,0.35,13600,0.001");
  assert.deepEqual([bare.has("strand-tension"),bare.has("strand-load"),bare.get("stretch")],[false,false,"local"]);
  heavy.tuneHeads("snare",100,100);heavy.wires(true);heavy.wirePull=8;
  const wired=read(heavy);
  assert.deepEqual(["heads","strand-tension","strand-load","frame"].map(k=>wired.get(k)),["25945,30600","8","0.36","4.5,0.14,15,0.15"]);
  assert.deepEqual(kit.dials("snare"),[120,100]);
});

test("the resting hand displayed on either bongo matches the deck sent for replay",()=>{
  const noop=()=>{},light=new LiveSet("bongos",noop,noop,noop);
  const gold=new LiveSet("bongos",noop,noop,noop,2,true);
  gold.inherit(light);
  for(const rig of [light,gold]){
    assert.ok(rig.wholeHand);
    for(const piece of ["bongo-macho","bongo-hembra"] as const)
      rig.hits.push({piece,x:0,y:0,v:1,frame:0} as Hit);
    for(const track of rig.phrase().live.tracks){
      const p=rig.handPlaces[track.piece as "bongo-macho"|"bongo-hembra"];
      assert.equal(p.padRadius,.05);
      assert.deepEqual(/^pad\.place\t([^\t]+)/m.exec(track.description!)![1]!.split(",").map(Number),[p.x,p.y]);
      assert.match(track.description!,/^pad.mass\t0.15\t/m);
      assert.match(track.description!,/^pad.contact\t1.73e8,2.368,1.5\t/m);
    }
    const whole=new Map(rig.phrase().live.tracks.map(t=>[t.piece,t.description!]));
    rig.wholeHand=false;
    assert.equal(rig.handPlaces["bongo-macho"].padRadius,.022);
    // The button has to change what is solved, and nothing but the hand.
    const other=(deck:string)=>deck.split("\n").filter(row=>!/^pad\.(mass|place|radius|contact)\t/.test(row));
    for(const {piece,description} of rig.phrase().live.tracks){
      assert.match(description!,/^pad.mass\t0.06\t/m);
      assert.match(description!,/^pad.radius\t0.022\t/m);
      assert.deepEqual(other(description!),other(whole.get(piece)!));
    }
  }
});

test("bongo sweeps require both engines, survive a rebuild and repeat all three bearings as one stroke",()=>{
  const noop=()=>{},set=new LiveSet("bongos",noop,noop,noop);
  const piece="bongo-macho",ready={radius:.08763,strikers:["index","tip","thumb"]};
  let now=0;
  const lane={strike:noop,pedal:noop};
  const lanes=new Map([[piece,{ready,lane}]]);
  Object.assign(set,{lanes,mix:{frame:()=>now}});
  set.toggleSweep();
  assert.equal(set.three,false);
  lanes.set("bongo-hembra",{ready:{...ready,radius:.10541},lane});
  set.toggleSweep();
  const heavy=new LiveSet("bongos",noop,noop,noop,1,true);
  heavy.inherit(set);
  assert.ok(heavy.three);
  const press=(key:string)=>{
    assert.ok(set.strike(key,pads.bongos.find(p=>p.key===key)!));
    now+=2400;
    set.release(key);
    return set.latest!;
  };
  const h=press("j"),phrase=set.phrase();
  assert.equal(h.striker,"tip");
  assert.equal(phrase.count,1);
  const events=phrase.live.tracks[0]!.events;
  assert.deepEqual(phrase.finer.tracks[0],{...phrase.live.tracks[0],scale:1.2,reduction:undefined});
  assert.deepEqual(events.map(e=>e.frame),[0,2,5]);
  assert.deepEqual(events.map(e=>"speed" in e&&e.speed),[h.v,...h.launch.end.flankSpeed!]);
  assert.equal(press("s").launch.kind,"pair");
  assert.equal(press("a").launch.kind,"thumb");
  assert.equal(press("d").launch.kind,"triple");
  set.toggleSweep();
  assert.equal(press("j").launch.kind,"finger");
  set.again(h);now+=2400;
  assert.equal(mismatch({hit:h,load:0},{hit:set.latest!,load:0}),"");
  assert.equal(set.three,false);
});

test("a foot alone can close the hi-hat, even after the last stick's replay would have ended",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  let now=0;
  Object.assign(kit,{mix:{frame:()=>now}});
  kit.press(0);
  assert.throws(()=>kit.phrase(),/pedal/);
  now=33850;kit.press(80);
  assert.equal(kit.phrase().live.frames,24000,"ignore the queued closure");
  now=43850;
  const {live,finer,trial,count}=kit.phrase(),hat=live.tracks[0]!;
  assert.equal(count,0);
  assert.equal(live.tracks.length,1);
  assert.equal(live.frames,33850+24000);
  assert.equal(hat.hihatPedal!.initialForceN,80);
  assert.deepEqual(hat.events.map(e=>[e.frame,"pedalForceN" in e&&e.pedalForceN]),[[0,0],[33850,80]]);
  assert.equal(trial!.at,33850,"measure the closing motion");
  assert.deepEqual(trial!.request.tracks[0]!.events,hat.events);
  assert.deepEqual(finer.tracks[0]!.events,hat.events);
  kit.hits.push({piece:"snare",frame:2550,x:0,y:0,v:3} as Hit);
  assert.deepEqual(kit.phrase().live.tracks.find(t=>t.piece==="hihat"),hat);
  now=140000;kit.press(0);now+=8000;
  assert.equal(kit.phrase().count,0);
  assert.equal(kit.phrase().live.frames,24000);
});

test("a shorter cymbal time step keeps the heard attacks, grids and initial pedal pressure",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  kit.fastCymbals=true;
  Object.defineProperty(kit,"soundingFrame",{value:900});
  const hit=(piece:Hit["piece"],frame:number)=>({piece,frame,x:.04,y:0,v:2} as Hit);
  kit.hits.push(hit("snare",100),hit("crash",210),hit("splash",280),hit("hihat",950));
  assert.equal(kit.phrase().trial,undefined,"a queued hi-hat must not offer a trial");
  kit.hits.splice(3,0,hit("hihat",495),hit("ride",800));
  const {live,finer,trial,count}=kit.phrase();
  assert.equal(count,5);
  assert.equal(trial!.at,395);
  assert.deepEqual(live.tracks.map(t=>t.reduction.slowestClockHz),[16000,24000,48000,48000,48000]);
  assert.equal(live.tracks[1]!.hihatPedal!.initialForceN,80);
  assert.deepEqual(finer,{...live,tracks:live.tracks.map(t=>({...t,scale:t.piece==="snare"?4:2,
    reduction:t.piece==="hihat"?{slowestClockHz:48000,airReach:undefined,without:["rim-places","air-loss","sweeps"]}:undefined}))});
  assert.deepEqual(trial!.request,{...live,tracks:live.tracks.map(t=>
    t.piece==="snare"?t:{...t,reduction:{...t.reduction,slowestClockHz:48000}})});
});

test("full-rate snare and cymbals switch independently and can compare in reverse",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  kit.fastCymbals=true;kit.wirePull=4;kit.press(12);
  for(const piece of ["kick","snare","ride","hihat"] as const)
    kit.hits.push({piece,frame:0,x:.04,y:0,v:2} as Hit);
  const initial=kit.phrase().live;
  kit.toggleRate("snare");
  const snare=kit.phrase().live;
  assert.deepEqual(snare.tracks,initial.tracks.map(t=>t.piece==="snare"?
    {...t,reduction:{...t.reduction,slowestClockHz:48000}}:t));
  kit.toggleRate("cymbals");
  const {trial,live}=kit.phrase();
  assert.deepEqual(live.tracks.map(t=>t.reduction.slowestClockHz),[12000,48000,48000,48000]);
  assert.deepEqual([trial!.from,trial!.to],[48000,24000]);
  assert.deepEqual(trial!.request,snare);
  const other=new LiveSet("kit",noop,noop,noop,1,true);
  other.inherit(kit);other.wires(false);
  assert.equal(other.minimumRate("snare"),48000);
  assert.equal(other.minimumRate("ride"),48000);
  other.toggleRate("snare");assert.equal(other.minimumRate("snare"),16000);
  assert.equal(kit.minimumRate("snare"),48000);
  const a={wire:.16,hz:16000},b={...a,hz:48000};
  const prior=(next:typeof a)=>compareLoads([a],next,t=>t.wire,undefined,undefined,t=>t.hz);
  assert.equal(prior(b),a);assert.equal(prior({...b,wire:0}),undefined);
});

test("the full ride keeps its waves to 19 kHz at its own rate, and faster cymbals plays the lighter one",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop);
  const ride=()=>{
    kit.hits.splice(0,kit.hits.length,{piece:"ride",frame:0,x:.04,y:0,v:2} as Hit);
    const {live,trial}=kit.phrase(),track=live.tracks.find(t=>t.piece==="ride")!;
    return {trial,scale:track.scale,reduction:track.reduction as {shortWaves?:readonly number[];without?:readonly string[]},
      settings:"cards" in track?track.cards!.settings:""};
  };
  const full=ride();
  assert.deepEqual([full.scale,kit.minimumRate("ride"),full.reduction.shortWaves],[8,48000,[1.3,19000]]);
  assert.match(full.settings,/^wave-speed\tsheet$/m);
  assert.equal(full.reduction.without,undefined);
  assert.equal(full.trial,undefined,"half the rate cannot hold waves of 19 kHz, so there is nothing to compare");
  kit.fastCymbals=true;
  const light=ride();
  assert.deepEqual([light.scale,kit.minimumRate("ride"),light.reduction.shortWaves],[8,48000,[2,9000]]);
  assert.match(light.settings,/^wave-speed\tsheet$/m);
  assert.equal(light.reduction.without,undefined);
  assert.equal(light.trial,undefined,"the lighter ride runs at 48 kHz as well");
});

test("omitting cymbal peak searches leaves every plotted bin unchanged",()=>{
  const pulse=new Float32Array(RATE/2);
  pulse[3250]=1;pulse[3276]=-.7;
  const full=toneOf(pulse,200,16000,240);
  assert.ok(full.peaks.length);
  assert.deepEqual(toneOf(pulse,200,16000,240,RATE,false),{...full,peaks:[]});
});

test("the attack window keeps pressure power ratios, the centroid and the independent view transform",()=>{
  const samples=Float32Array.from({length:RATE/2},(_,i)=>i>=RATE/4?5:
    [300,2100,6000].reduce((p,hz,k)=>p+(3-k)*Math.cos(2*Math.PI*hz*i/RATE),0));
  const original=transform(samples),b=brightness(samples)!;
  assert.ok(Math.abs(b.centroid-(300*9+2100*4+6000)/14)<.01);
  assert.ok(Math.abs(b.above1-500/14)<.001&&Math.abs(b.above4-100/14)<.001);
  assert.equal(brightness(new Float32Array(RATE/4)),undefined);
  assert.deepEqual(transform(samples),original);
});

test("the pedal comparison holds the strike fixed as the foot load changes",()=>{
  const hit={x:.15,y:0,v:2.5,limb:"right",frame:0},open={load:0,hit},closed={load:80,hit},moving={load:undefined,hit};
  const past=[open];
  assert.equal(compareLoads(past,moving,t=>t.load),undefined);
  assert.equal(compareLoads(past,closed,t=>t.load),open);
  assert.equal(compareLoads(past,closed,t=>t.load),open);
  assert.equal(compareLoads(past,open,t=>t.load),closed);
  assert.equal(mismatch(closed,open,"pedal"),"");
  assert.ok(mismatch(closed,{...open,hit:{...hit,v:1}},"pedal"));
});

test("a repeat after changing the strainer keeps the other strike, including wires off",()=>{
  const on={load:0,wire:5},tight={load:0,wire:8},off={load:0,wire:0},past=[on];
  for(const now of [tight,tight])assert.equal(compareLoads(past,now,t=>t.wire),on);
  assert.equal(compareLoads(past,off,t=>t.wire),tight);
  assert.equal(compareLoads(past,tight,t=>t.wire),off);
  assert.deepEqual(past,[tight,off]);
});

test("the live comparison skips failing bass bands and preserves holes between matching octaves",()=>{
  assert.equal(matchedBands({125:6.5,250:7.3,500:-2.1,1000:.5,2000:-1.5,4000:-5.7}),"500–2000");
  assert.equal(matchedBands({63:-4,125:4,250:5.4,500:1,1000:2,4000:-2}),"63–125, 500–1000, 4000");
  assert.equal(matchedBands({250:-4.1}),"—");
});

test("angular patterns keep rotated lobes, radial nodes and the centre",()=>{
  const field=new Float32Array(RINGS*SPOKES+1);
  const part=(m:number,i:number)=>Math.cos(2*Math.PI*m*i/SPOKES-.83*m)*(Math.floor(i/SPOKES)-6);
  for(let i=0;i<field.length-1;i++)field[i]=part(0,i)+part(1,i)+part(2,i)+part(3,i);
  field[field.length-1]=5;
  for(const p of patterns){
    const out=field.slice();p.isolate(out);
    for(let i=0;i<out.length-1;i++)assert.ok(Math.abs(out[i]!-part(p.order,i))<1e-5);
    assert.equal(out[out.length-1],p.order?0:5);
  }
});

test("the motion peak follows the selected pattern at the picture clock",()=>{
  const points=RINGS*SPOKES+1,pictures=400,angle=.4;
  const shapes=Int16Array.from({length:2*points},(_,i)=>{
    const j=i%points,m=i<points?1:2;
    return j===points-1?0:Math.round(10000*Math.cos(m*(2*Math.PI*j/SPOKES-angle)));
  });
  const motion=Int16Array.from({length:2*pictures},(_,i)=>
    Math.round((i%2?300:2000)*Math.cos(2*Math.PI*(i%2?207:116)*Math.floor(i/2)/1200)));
  const m={shapes,motion,meta:{picture_frames:40},head:{rank:2,points,pictures,surfaces:["film"],scale:{shapes:[1,1],motion:[1,1]}}} as Motion;
  const hit={t:.02,x:Math.cos(angle),y:Math.sin(angle)} as Stroke;
  for(const [i,hz] of [[1,116],[2,207]] as const){
    assert.ok(Math.abs(patternPeak(m,hit,patterns[i]!)!-hz)<.1);
  }
  motion.fill(0);
  assert.equal(patternPeak(m,hit,patterns[1]!),undefined);
});

// Two independent shapes. Each moves exactly one point of the surface.
function trace(strokes=[{n:0,t:200/RATE},{n:1,t:240/RATE}] as Stroke[],surfaces=["film"]){
  const values:number[]=[];
  const block=(a:number[])=>{const start=2*values.length;values.push(...a);return [start,a.length,1,0];};
  const shapes=block([1,0,0,1]),motion=block(Array.from({length:180},(_,i)=>i%2?i*i:-i));
  const close=block([1,9,2,7,3,5,4,3, 9,1,5,3,1,5,-3,7]);
  const touch=block([0,0,7,1,7,3,2,4, 1,7,2,9,6,8,0,1]),empty=block([]);
  const head={piece:strokes[0]!.piece,rank:2,points:2/surfaces.length,surfaces,pictures:90,air:{rank:0,waves:[]},
    at:{shapes,motion,close,touch,slow:empty,airShapes:empty,airMotion:empty,airClose:empty},
    scale:{shapes:[1,1],motion:[1,1],close:[1,1],touch:[.5,1]}} as Meta["pieces"][number];
  const meta={picture_frames:48,samples:4320,close_up_frames:4,touch_frames:4} as Meta;
  return new Motion(head,Int16Array.from(values),meta,strokes);
}

test("The struck hi-hat is the top shell whichever probe was packed first",()=>{
  const hits=[{n:0,t:200/RATE,piece:"hihat"},{n:1,t:240/RATE,piece:"hihat"}] as Stroke[];
  const bottom="hi-hat bottom 14",top="hi-hat top 14";
  for(const names of [[bottom,top],[top,bottom]]){
    const m=trace(hits,names),i=names.indexOf(top);
    assert.deepEqual(m.displacement(200).map(s=>s[0]),i?[9,1]:[1,9]);
    assert.equal(m.velocity(241)[0]![0],(i?2:-4)*RATE);
    assert.ok(m.shape(i)[0]![0]!>0);
  }
});

test("the spectrum names separate partials, the strongest first, and not the shoulders of one line",()=>{
  // Three tones, and beside the loudest two more 3 % away and 12 dB down, as a room leaves them.
  const tones=[[200,.1],[300,.4],[1000,1],[1030,.25],[970,.25]] as const;
  const bins=transform(Float32Array.from({length:16384},(_,i)=>tones.reduce((sum,[hz,pa],k)=>sum+pa*Math.sin(2*Math.PI*hz*i/RATE+k),0)));
  const found=peaks(bins,4).filter(p=>p.pa>.01);
  assert.deepEqual(found.map(p=>Math.round(p.hz)),[1000,300,200]);
  for(const [i,pa] of [1,.4,.1].entries())assert.ok(Math.abs(20*Math.log10(found[i]!.pa/pa))<1.5,`${found[i]!.hz} Hz reads ${found[i]!.pa} Pa`);
  // Two humps a third of an octave apart are one line when the dip between them is 3 dB, and two when it is 9 dB.
  for(const [dip,lines] of [[.7,1],[.3,2]] as const){
    const humps=new Float32Array(8192).fill(1e-4);
    for(let j=60;j<=120;j++)humps[j]=j<=80?.5+.5*(j-60)/20:j<=90?1-(1-dip)*(j-80)/10:j<=100?dip+(.9-dip)*(j-90)/10:.9*(1-(j-100)/21);
    assert.equal(peaks(humps,4).filter(p=>p.pa>.01).length,lines);
    // The drawn curve passes through the bins.
    for(const j of [61,80,90,100])assert.ok(Math.abs(between(humps,j*RATE/16384)-20*Math.log10(humps[j]!+1e-9))<1e-6);
  }
});

test("Isolating one shape also isolates its velocity about the held position",()=>{
  const m=trace(),sample=2028;
  const a=m.displacement(sample-24,1,1)[0]![1]!,b=m.displacement(sample+24,1,1)[0]![1]!;
  const v=m.velocity(sample,1)[0]!;
  assert.equal(v[0],0);
  assert.ok(Math.abs(v[1]!-(b-a)*1000)<.1);
  assert.deepEqual([...m.velocity(241)[0]!],[-4*RATE,2*RATE]);
  // At 216 the forward endpoint is exactly the next strike, in its own close-up.
  assert.equal(m.velocity(216)[0]![0],(9-(-8))*1000);
});

test("Show peak selects the first maximum in the right strike, ignoring the position column",()=>{
  const m=trace();
  assert.equal(m.peakFrame(0),201);assert.equal(m.peakForce(0),3.5);
  assert.equal(m.peakFrame(1),242);assert.equal(m.peakForce(1),3);
});

test("Staggered fingertips share a force graph and peak but keep both landing samples",()=>{
  const first={n:0,t:200/RATE,limb:"left",piece:"bongo-macho"} as Stroke;
  const second={...first,n:1,t:202/RATE};
  const m=trace([first,second]);
  assert.deepEqual(m.impact(1,201),{first,second,start:200,force:3.5,peak:3.5,peakFrame:201});
  assert.deepEqual(m.impact(0,202),m.impact(1,202));
  assert.equal(m.last(201),0);assert.equal(m.last(202),1);
  assert.equal(trace([first,{...second,limb:"right"}]).impact(1,202).start,202);
  assert.equal(trace([first,{...second,t:240/RATE}]).impact(1,240).start,240);
});

test("Three fingers make one gesture even if the middle one arrives first",()=>{
  const first={n:0,t:200/RATE,limb:"left",piece:"bongo-macho",x:-.047} as Stroke;
  const second={...first,n:1,t:202/RATE,x:-.029},third={...first,n:2,t:203/RATE,x:-.065};
  const m=trace([first,second,third]);
  assert.deepEqual(m.impact(2,201),{first,second,third,start:200,force:3.5,peak:3.5,peakFrame:201});
  assert.equal(m.gestures[0],m.gestures[2]);
  assert.equal(m.last(202),1);assert.equal(m.last(203),2);
  assert.equal(trace([first,second,{...third,t:204/RATE}]).impact(2,204).start,204);
  assert.equal(trace([first,second,{...third,limb:"thumb"}]).impact(2,203).start,203);
});

test("Leaning for a far strike keeps both arm lengths and the hip pivot",()=>{
  const hip=new V(0,0,0),shoulder=new V(190,510,0),wrist=new V(480,290,-635);
  const turn=leanFor(hip,shoulder,wrist,525,Math.PI/3);
  const socket=shoulder.clone().applyQuaternion(turn);
  assert.ok(Math.abs(socket.distanceTo(wrist)-525)<1e-8);
  assert.ok(Math.abs(socket.distanceTo(hip)-shoulder.distanceTo(hip))<1e-8);
  const arm=playingArm(wrist,socket,new Quaternion(),new V(430,0,80),.65);
  assert.ok(arm.shoulder.equals(socket));
  assert.ok(Math.abs(arm.elbow.distanceTo(wrist)-adult.forearm_fraction*adult.stature_mm)<1e-7);
  assert.ok(Math.abs(arm.elbow.distanceTo(socket)-adult.upper_arm_fraction*adult.stature_mm)<1e-7);
});

test("Both landing pads and an opposed thumb meet the moving surface",()=>{
  const a=new V(-16,10,-3),b=new V(2,10,-4),thumb=new V(26,-49,-.5),down=new V(0,0,-1);
  const plane=PadPlane.through(down,a,[b,thumb],7);
  for(const p of [a,b,thumb])assert.ok(Math.abs(plane.distance(p))<1e-9);
  assert.ok(plane.distance(new V(0,0,4))>0);
  const line=PadPlane.through(down,a,[b,b.clone()],7);
  assert.ok(Math.abs(line.distance(b))<1e-9);
  assert.equal(line.down.y,0);
});

/** What the page builds, without a browser: prints are painted on a canvas that keeps nothing. */
function bare<Made>(make:()=>Made){
  const pixels=(w:number,h:number)=>({width:w,height:h,data:new Uint8ClampedArray(4*w*h)});
  const brush=new Proxy({} as Record<string|symbol,unknown>,{get:(own,name)=>name in own?own[name]
    :name==="getImageData"?(_x:number,_y:number,w:number,h:number)=>pixels(w,h):name==="createImageData"?pixels
    :()=>({addColorStop(){},width:1})});
  const world=globalThis as {document?:unknown},usual=world.document;
  world.document={createElement:()=>({width:1,height:1,getContext:()=>brush})};
  try{return make();}finally{world.document=usual;}
}
const bareSet=()=>bare(()=>buildSet(new Group()));

test("an enlarged film stays on its shell at the edge, and a free cymbal's rim still moves",()=>{
  const set=bareSet(),lifted=(f:typeof set.faces.snare)=>{
    const p=f.mesh.geometry.getAttribute("position"),before=Float32Array.from(p.array);
    f.move(new Float32Array(p.count).fill(.001),60);
    const by=(ring:number)=>p.getY(ring*SPOKES+5)-before[3*(ring*SPOKES+5)+1]!;
    return [by(RINGS-2),by(RINGS-1)];
  };
  for(const [piece,face] of Object.entries(set.faces)){
    const [inside,edge]=lifted(face);
    assert.ok(Math.abs(inside!-.06)<1e-6,`${piece} moves inside its edge`);
    assert.ok(Math.abs(edge!-(face.inner?.06:0))<1e-6,`${piece}: its edge moved ${edge} m`);
  }
});

test("a kettle damper follows the packed contact on its moving film, falling back for older takes",()=>{
  const noop=()=>{},m=new MeshBasicMaterial(),face={radius:.365,mesh:new Group(),height:()=>0,lift:(x:number)=>x*.01};
  const hands=new Sticks({g:new Group(),m:{hickory:m,leather:m},faces:{snare:face,"kettle-low":face,"kettle-high":face},
    pedal:{swing:noop},footOnHat:noop} as unknown as DrumSet);
  const piece="kettle-low",head={pad_m:[.21,-.15,.035]} as Meta["pieces"][number];
  const take={motions:new Map([[piece,{head}]]),meta:{touch_frames:4,forces:[{piece,t:0,n:-5,ramp:.1}]}} as unknown as Take;
  hands.station="timpani";
  const contact=()=>{
    hands.show(take,RATE,true);
    const hand=hands.hands.left;
    assert.ok(hand?.tool==="mallet"&&hand.damper);
    return hand.damper.at;
  };
  assert.ok(contact().distanceTo(new V(.21,.0021,.15))<1e-10);
  head.pad_m=undefined;
  const {x,y}=padPlace[piece];
  assert.ok(contact().distanceTo(new V(x,x*.01,-y))<1e-10);
});

test("Damping lays three fingers on the tilted skin while thumb and index hold the mallet",()=>{
  const hand=balance(7),down=new V(.02,-.05,-1).normalize();
  const {grasp}=layFingers(hand,false,1,down);
  assert.equal(hand.shaft,grasp.shaft);
  for(const [i,r] of grasp.rays.entries()){
    const before=hand.rays[i]!;
    if(i<2)assert.equal(r,before);
    else assert.ok(Math.abs(grasp.solid!.distance(r.joints[3])-r.pad)<1e-6);
    for(let j=1;j<4;j++){
      const distance=(p:typeof r)=>p.joints[j]!.distanceTo(p.joints[j-1]!);
      assert.ok(Math.abs(distance(r)-distance(before))<1e-6);
    }
  }
});

test("a colour's strength fades while a take plays, and a stopped picture shows its own moment",()=>{
  const l=new Lingering(1),at=(ms:number,x:number,playing=true)=>{l.begin(playing,ms);return l.share(0,x);};
  assert.ok(Math.abs(at(1000,.8)-.8)<1e-6);
  // The sign is this moment's; the strength is what is left of the last picture's.
  assert.ok(Math.abs(at(1050,-.1)+.8/Math.E)<1e-6);
  assert.ok(Math.abs(at(1066,3)-1)<1e-6);
  assert.ok(Math.abs(at(1082,.1,false)-.1)<1e-6);
  // Opposite pressures of one size are equally far from white, and rest is white itself.
  const rest=airTones.of(0),far=(x:number)=>{const c=airTones.of(x);return Math.hypot(c.r-rest.r,c.g-rest.g,c.b-rest.b);};
  assert.equal(far(0),0);
  assert.ok(far(.01)>0&&far(.1)>far(.01)&&far(1)>far(.1)&&far(-1)>far(-.1));
});

test("metal at rest keeps its own colour, and moving metal shows the legend's blue and orange, never a green",()=>{
  for(const hex of [0xf6b23c,0xffcf62,0xd3a058,0xe9bd72]){
    const own=new Color(hex),tone=tonesOver(own);
    assert.deepEqual(tone(0).toArray(),[1,1,1]);
    // A strength is |share|**.7: from .28 on the metal's colour has given way.
    for(const share of [-1,-.5,-.3,.3,.5,1]){
      const seen=tone(share).clone().multiply(own),due=skinTones.of(share);
      for(const k of ["r","g","b"] as const)assert.ok(Math.abs(seen[k]-due[k])<1e-6,`${hex.toString(16)} at ${share}`);
    }
    for(let share=0;share<=1;share+=.01){
      const {r,g,b}=tone(-share).clone().multiply(own);
      assert.ok(g<1.2*Math.max(r,b),`${hex.toString(16)} moving away at ${share}: ${r}, ${g}, ${b}`);
    }
  }
  // Film has no colour to give way.
  assert.equal(tonesOver(new Color(0xffffff)),skinTones.of);
});

test("fingertips that land in turn are one sweep of the hand, also for whoever asks before the first picture",()=>{
  const pad=(n:number)=>({n,piece:"bongo-macho",limb:"right",x:0,y:0,t:n*.002,v:2.34}) as unknown as Stroke;
  const [first,second,third]=[pad(0),pad(1),pad(2)];
  assert.equal(rehearsal({first:pad(0)}).kind,"finger");
  assert.equal(rehearsal({first:pad(0),second}).kind,"pair");
  const swept=rehearsal({first,second,third});
  assert.equal(swept.kind,"triple");
  assert.ok(Math.abs(swept.end.speed-2.34)<.01,`${swept.end.speed} m/s`);
  assert.equal(rehearsal({first,second,third}),swept);
});

/** Points of the seated player that lie inside a drum's shell and hoops, for each drum round the legs. */
function pointsInside(set:DrumSet,root:Group){
  const found:Record<string,number>={snare:0,kick:0,"tom-12":0,"tom-14":0},p=new V();
  const drums=(Object.keys(found) as ("snare"|"kick"|"tom-12"|"tom-14")[]).map(name=>{
    const mesh=set.faces[name].mesh;
    mesh.updateWorldMatrix(true,false);
    return{name,down:mesh.matrixWorld.clone().invert(),radius:set.faces[name].radius,depth:geometry.drums[name].depth};
  });
  root.updateMatrixWorld(true);
  root.traverse(o=>{
    for(let g:typeof o|null=o;g;g=g.parent)if(!g.visible)return;
    if(!(o instanceof Mesh)||o instanceof InstancedMesh)return;
    const at=o.geometry.getAttribute("position"),used=new Set<number>(),{start,count}=o.geometry.drawRange;
    for(let i=start;i<Math.min(start+count,o.geometry.index?.count??at.count);i++)used.add(o.geometry.index?o.geometry.index.getX(i):i);
    for(const i of used){
      const world=p.fromBufferAttribute(at,i).applyMatrix4(o.matrixWorld).clone();
      for(const d of drums){
        p.copy(world).applyMatrix4(d.down);
        if(Math.hypot(p.x,p.z)<d.radius&&p.y<-.002&&p.y>-d.depth)found[d.name]!++;
      }
    }
  });
  return found;
}

test("the seated drummer's legs pass beside every drum",()=>{
  const camera=new PerspectiveCamera(),{posture}=controller,now={...posture};
  camera.position.set(3,2,-4);camera.updateMatrixWorld();
  const seat=()=>bare(()=>{
    const scene=new Group(),set=buildSet(scene),sticks=new Sticks(set);
    new Player().show(set,sticks,0,camera,{detail:"figure",layer:"skin"});
    return pointsInside(set,scene.getObjectByName("Player") as Group);
  });
  assert.deepEqual(seat(),{snare:0,kick:0,"tom-12":0,"tom-14":0});
  // The seat of the page until 1 January 2027: the left thigh ran through the snare drum.
  try{
    Object.assign(posture,{trunkLeanDeg:{...now.trunkLeanDeg,kit:8},kitSeatOffsetMm:[60,0,-110],kneeOutDeg:[14,14]});
    assert.ok(seat().snare>50);
  }finally{Object.assign(posture,now);}
});

test("a rimshot's shaft lies on the hoop, out to the side of the hand that holds it",()=>{
  const set=bareSet(),sticks=new Sticks(set),face=set.faces.snare;
  type Shaft={way:V;rise:number};
  const across=(now:object)=>(sticks as unknown as {across(now:object,next:object,share:number):Shaft}).across(now,now,0);
  face.mesh.updateWorldMatrix(true,false);
  const level=new Quaternion().setFromRotationMatrix(face.mesh.matrixWorld).invert();
  // Tips as a player lands them: a few centimetres from the centre on any side, also right on it.
  for(const [x,y] of [[-.047,-.051],[.0046,-.0188],[.0054,-.0287],[-.001,-.0203],[-.0384,-.0006],[.03,.02],[0,0]] as const)for(const limb of ["left","right"] as const){
    const hand=limb==="left"?-1:1,{way,rise}=across({piece:"snare",x:-hand*x,y,limb,rim:0});
    const flat=way.clone().applyQuaternion(level);
    assert.ok(Math.abs(flat.y)<1e-9);
    assert.ok(Math.atan2(hand*flat.x,flat.z)>controller.posture.rimTurnDeg*Math.PI/180-1e-9,`${limb} ${x} ${y}`);
    // Where the shaft's axis has climbed to the hoop's lip plus its own radius, it is over the lip.
    const run=(.0146+.0071-.0039)/Math.tan(Math.asin(rise));
    assert.ok(Math.abs(Math.hypot(-hand*x+run*flat.x,-y+run*flat.z)-face.radius-.0066)<1e-6,`${limb} ${x} ${y}`);
  }
});

test("two sticks that roll at one far place keep their hands apart",()=>{
  const set=bareSet(),sticks=new Sticks(set),r=set.faces.ride.radius,{posture}=controller,now=posture.extendOutDeg;
  const hits=Array.from({length:6},(_,k)=>{
    const limb=k%2?"left" as const:"right" as const;
    return {piece:"ride" as const,x:.6*r,y:0,v:2.5,frame:Math.round((.5+.12*k)*RATE),known:Math.round((.45+.12*k)*RATE),repeat:false,limb,launch:rehearse(driveOf("ride",limb),2.5)};
  });
  /** The least distance between the middles of the two hands while both play [m]. */
  const closest=()=>{
    let least=Infinity;
    for(let t=.62;t<1.1;t+=.01){
      const frame=Math.round(t*RATE);
      sticks.follow({station:"kit",soundingFrame:frame,hits:hits.filter(h=>h.frame-frame<.05*RATE),handPlaces:{},handAt:()=>0,loadOn:()=>0} as unknown as LiveSet);
      least=Math.min(least,sticks.centre("left").distanceTo(sticks.centre("right")));
    }
    return least;
  };
  try{
    const apart=closest();
    posture.extendOutDeg=0;
    const before=closest();
    // A closed hand is about 95 mm broad.
    assert.ok(apart>.14&&before<.095,`${apart} ${before}`);
  }finally{posture.extendOutDeg=now;}
});

test("a live hand with nothing more to play goes home, and stays over the last stroke until then",()=>{
  const set=bareSet(),sticks=new Sticks(set),r=set.faces.ride.radius;
  const at=(t:number,strokes:number[])=>{
    const hits=strokes.map(s=>({piece:"ride" as const,x:-.37*r,y:-.47*r,v:2.5,frame:Math.round(s*RATE),known:Math.round((s-.027)*RATE),repeat:false,limb:"right" as const,launch:rehearse(driveOf("ride","right"),2.5)}));
    sticks.follow({station:"kit",soundingFrame:Math.round(t*RATE),hits,handPlaces:{},handAt:()=>0,loadOn:()=>0} as unknown as LiveSet);
    return sticks.hands.right!.tip.clone();
  };
  const home=at(0,[]),over=at(2,[1]);
  assert.ok(over.distanceTo(home)>.5,"the ride is far from the snare");
  assert.ok(at(1+goingHome.wait,[1]).distanceTo(over)<1e-6);
  assert.ok(at(1.01+goingHome.wait+goingHome.way,[1]).distanceTo(home)<1e-3);
  // No jump on the way, and a stroke that is already known keeps the hand where it is needed.
  let last=over;
  for(let t=1+goingHome.wait;t<1+goingHome.wait+goingHome.way;t+=1/60){const now=at(t,[1]);assert.ok(now.distanceTo(last)<.06,`${t}`);last=now;}
  // One stroke in a slow bar: the hand stays for the next one.
  for(const t of [3.5,4.4,4.98])assert.ok(at(t,t<4.973?[1]:[1,5]).distanceTo(over)<.12,`${t}`);
  // From home it sets off when the stroke is known, and is there when it lands.
  const late=2+goingHome.wait+goingHome.way;
  assert.ok(at(late-.0269,[1,late]).distanceTo(home)<.1); // the lift before the blow
  const half=at(late-.0135,[1,late]);
  assert.ok(half.distanceTo(home)>.2&&half.distanceTo(over)>.2);
  assert.ok(at(late,[1,late]).distanceTo(over)<.12);
});

test("the second hand of a roll uses the time it has to come from home",()=>{
  const set=bareSet(),sticks=new Sticks(set),r=set.faces.ride.radius,start=1,gap=1/12;
  const blow=(t:number,limb:"left"|"right")=>({piece:"ride" as const,x:-.37*r,y:-.47*r,v:2.5,frame:Math.round(t*RATE),known:start*RATE,repeat:true,limb,launch:rehearse(driveOf("ride",limb),2.5)});
  const hits=[blow(start,"right"),blow(start+gap,"left"),blow(start+2*gap,"right")];
  const at=(t:number)=>{
    sticks.follow({station:"kit",soundingFrame:Math.round(t*RATE),hits,handPlaces:{},handAt:()=>0,loadOn:()=>0} as unknown as LiveSet);
    return sticks.hands.left!.tip.clone();
  };
  const way=at(start).distanceTo(at(start+gap));
  assert.ok(way>.5);
  let last=at(start-.02);
  for(let t=start-.02;t<start+gap;t+=1/240){const now=at(t);assert.ok(now.distanceTo(last)<.15*way,`${t}`);last=now;}
});

test("the page draws until the hands are home, and a fast pedal leaves the other hands' last strokes",()=>{
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop),open=kit as unknown as {mix:{frame():number};trim():void};
  let now=0;
  open.mix={frame:()=>now};
  const hit=(piece:Hit["piece"],limb:Hit["limb"],frame:number)=>({piece,limb,frame,known:frame,x:0,y:0,v:2} as Hit);
  kit.hits.push(hit("ride","right",100),...Array.from({length:40},(_,i)=>hit("kick","foot",200+100*i)));
  const last=kit.hits.at(-1)!.frame;
  now=last+(goingHome.wait+goingHome.way)*RATE;
  assert.ok(kit.moving);
  now+=.2*RATE;
  assert.ok(!kit.moving);
  open.trim();
  assert.equal(kit.hits.length,25);
  assert.equal(kit.hits[0]!.piece,"ride");
  assert.deepEqual(kit.hits.slice(1).map(h=>h.frame),Array.from({length:24},(_,i)=>200+100*(i+16)));
  const ride=pads.kit.find(p=>p.key==="r")!;
  assert.ok(ride.v<-.3&&ride.u<0,"the ride's key strikes the side that faces the stool");
});

/** A kit without sound or workers, on a clock that the test moves. */
function still(){
  const noop=()=>{},kit=new LiveSet("kit",noop,noop,noop),world=globalThis as unknown as Record<string,unknown>;
  const usual={window:world.window,clearTimeout:world.clearTimeout};
  let now=10000,next=1;
  const timers=new Map<number,{at:number;run:()=>void}>(),asked:number[]=[],struck:{x:number;frame:number}[]=[];
  world.window={setTimeout:(run:()=>void,ms:number)=>{timers.set(next,{at:now+ms,run});return next++;}};
  world.clearTimeout=(id:number)=>{timers.delete(id);};
  performance.now=()=>now;
  const open=kit as unknown as {mix:{frame():number};lanes:Map<string,unknown>;ahead:number;context:{state:string;resume():Promise<void>};
    frame(t?:number):number;launch(c:object):void;lookAhead(n:number,stays:boolean):void;settle():void};
  open.mix={frame:()=>Math.round(now*48)};
  open.lanes.set("snare",{ready:{radius:.17},lane:{ahead:(n:number)=>asked.push(n),strike:(x:number,_y:number,_v:number,frame:number)=>struck.push({x,frame})}});
  return {kit,open,asked,struck,
    strike:(u:number)=>open.launch({piece:"snare",u,v:0,speed:3,limb:"right",exact:true,frame:open.frame(now)}),
    wait(ms:number){
      const end=now+ms;
      for(;;){
        const due=[...timers].filter(([,t])=>t.at<=end).sort((a,b)=>a[1].at-b[1].at)[0];
        if(!due)break;
        timers.delete(due[0]);now=Math.max(now,due[1].at);due[1].run();
      }
      now=end;
    },
    done(){
      delete (performance as unknown as {now?:unknown}).now;
      world.clearTimeout=usual.clearTimeout;
      if(usual.window===undefined)delete world.window;else world.window=usual.window;
    }};
}

test("a longer look-ahead waits for the end of a chord, and one that only a build needed goes back in a pause",()=>{
  const s=still();
  try{
    s.strike(.1);
    s.open.lookAhead(2048,false);
    s.wait(.4);s.strike(.2);
    assert.ok(Math.abs(s.struck[1]!.frame-s.struck[0]!.frame)<48,"the chord stays together");
    assert.equal(s.open.ahead,1024);
    s.wait(45);
    assert.equal(s.open.ahead,2048);
    assert.deepEqual(s.asked,[2048]);
    s.open.settle();
    s.wait(600);
    assert.equal(s.open.ahead,2048,"not while somebody plays");
    s.wait(1100);
    assert.equal(s.open.ahead,1024);
    assert.deepEqual(s.asked,[2048,1024]);
    // What a device needs while nothing is built stays.
    s.open.lookAhead(1536,true);s.open.lookAhead(2048,false);s.open.settle();s.wait(3000);
    assert.equal(s.open.ahead,1536);
    s.open.settle();s.wait(3000);
    assert.equal(s.open.ahead,1536);
    // Sound lost while it goes back: the drums work as far ahead as the strokes are placed.
    s.open.lookAhead(2048,false);s.wait(50);s.open.settle();s.wait(30);
    assert.equal(s.asked.at(-1),1536);
    s.open.lookAhead(2048,true);s.wait(100);
    assert.equal(s.open.ahead,2048);
    assert.equal(s.asked.at(-1),2048);
  }finally{s.done();}
});

test("of the strokes made while the sound stands still only the newest is played",async()=>{
  const s=still();
  try{
    let go=()=>{};
    s.open.context={state:"suspended",resume:()=>new Promise<void>(done=>{go=done;})};
    let asks=0;
    s.open.context.resume=()=>{asks++;return new Promise<void>(done=>{go=done;});};
    for(const u of [.1,.2,.3,.4]){s.strike(u);s.wait(150);}
    assert.equal(asks,4,"every stroke asks for the sound");
    assert.equal(s.struck.length,0);
    s.open.context.state="running";go();
    for(let i=0;i<4;i++)await Promise.resolve();
    assert.equal(s.struck.length,1);
    assert.ok(Math.abs(s.struck[0]!.x-.4*.17)<1e-9);
    s.strike(.5);
    assert.equal(s.struck.length,2);
    // Nobody waits for a stroke made long before.
    s.open.context.state="interrupted";s.strike(.6);s.wait(5000);
    s.open.context.state="running";go();
    for(let i=0;i<4;i++)await Promise.resolve();
    assert.equal(s.struck.length,2);
  }finally{s.done();}
});
