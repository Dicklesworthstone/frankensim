// Run with FLUTE_WASM pointing at the keyboard build.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { Flutist, LiveVoice, packetSize } from '../src/flutePlayer.mjs';
import { fluteExpression, tongueRelease } from '../src/fluteMidi.ts';
import { decodeMidiExpression } from '../src/live/midiInput.ts';
import { monophonicMidi } from '../src/live/monophonicMidi.ts';

const card=JSON.parse(execFileSync('python3',[fileURLToPath(new URL('../tools/flute_live.py',import.meta.url))]));
const module=new WebAssembly.Module(readFileSync(process.env.FLUTE_WASM||
  new URL('../../../crates/fs-jet-column-live/target/wasm32-unknown-unknown/release/fs_jet_column_live.wasm',import.meta.url)));
const voice=()=>new Flutist(module,card);

// A recital directory retains the solved 1 ms physical commands. This
// exercises both Wasm builds without replaying an audio file or requiring
// the archived control model to implement today's keyboard gestures.
if(process.env.FLUTE_REFERENCE_WASM && process.env.FLUTE_RECITAL){
  test('G5. Replay the complete archived performance through both engines',()=>{
    const read=name=>readFileSync(join(process.env.FLUTE_RECITAL,name));
    const [device,sheet]=['device.txt','sheet.txt'].map(name=>read(name).toString().trim().split(/\s+/).map(Number));
    const data=read('controls.f32');
    const control=new Float32Array(data.buffer,data.byteOffset,data.length/4);
    assert.ok(device.length===203||device.length===205);
    assert.equal(sheet.length,5);
    assert.ok(data.length>84 && data.length%84===0);
    const reference=new WebAssembly.Module(readFileSync(process.env.FLUTE_REFERENCE_WASM));
    function bind(binary){
      const x=new WebAssembly.Instance(binary).exports;
      new Float64Array(x.memory.buffer,x.buffer(0),208).set([...device.slice(0,203),...sheet]);
      if(device.length===205){
        assert.ok(x.buffer(14));
        new Float64Array(x.memory.buffer,x.buffer(14),2).set(device.slice(203));
      }
      assert.ok(x.live_noise() && x.setup());
      const bits=(which,n)=>new Uint32Array(x.memory.buffer,x.buffer(which),n);
      return {x,input:new Float64Array(x.memory.buffer,x.buffer(1),128*21),
        stereo:bits(2,256),flow:bits(4,128),fields:bits(3,160)};
    }
    const a=bind(reference),b=bind(module),frames=(control.length/21-1)*48;
    for(let start=0;start<frames;start+=128){
      const n=Math.min(128,frames-start);
      for(let i=0;i<n;i++){
        const t=start+i,row=Math.floor(t/48)*21,alpha=t%48/48;
        for(let j=0;j<21;j++){
          const x=control[row+j];
          a.input[i*21+j]=x+alpha*(control[row+j+21]-x);
        }
      }
      b.input.set(a.input);
      assert.ok(a.x.render(n,1) && b.x.render(n,1));
      assert.deepEqual(a.stereo.subarray(0,2*n),b.stereo.subarray(0,2*n),'pressure at '+start);
      assert.deepEqual(a.flow.subarray(0,n),b.flow.subarray(0,n),'inlet at '+start);
      assert.deepEqual(a.fields,b.fields,'probe at '+start);
    }
    console.log(frames,'matching stereo frames and inlet flows');
  });
}

test('G5. A quick tap speaks and releases, independent of block boundaries and probes',()=>{
  function tap(size,observe){
    const p=voice(), out=new Float32Array(48000);
    p.gesture(69,1,.5);
    p.gesture(0,1,.5);
    for(let i=0;i<out.length/2;i+=size){
      const n=Math.min(size,out.length/2-i);
      p.render(n,observe);
      out.set(p.audio.subarray(0,n*2),i*2);
    }
    assert.equal(p.next[0],0);
    assert.ok(Math.max(...out.slice(3000,12000))>.01);
    assert.ok(out.slice(-2048).every(x=>Math.abs(x)<.0001));
    return out;
  }
  assert.deepEqual(tap(128,false),tap(79,true));
});

test('G3. A new key can interrupt an audible intake without truncating the flow',()=>{
  const p=voice();
  let breathed=0,radiated=0,spent=0;
  let peak=0,jump=0,last=0;
  for(let ms=0;ms<3200;ms++){
    if(ms===0)p.gesture(69,1,.5);
    if(ms===1790||ms===2760)p.gesture(0,1,.5);
    if(ms===1920){
      assert.ok(p.oral[6]>.001&&p.oral[5]>0);
      p.gesture(72,1,.5);
    }
    p.render(48,false);
    const [,jet,,,,,incoming,outgoing]=p.oral;
    assert.equal(jet*incoming,0);
    breathed+=incoming/1000;
    spent+=outgoing/1000;
    for(let j=0;j<48;j++){
      radiated-=p.inspired[j]/48000;
      const sample=p.audio[2*j];
      if(ms>=1920&&ms<1940)jump=Math.max(jump,Math.abs(sample-last));
      if(ms>=2010&&ms<2110)peak=Math.max(peak,Math.abs(sample));
      last=sample;
    }
  }
  // Closing a 2.7 L/s intake in a single knot made a 0.18 FS click.
  assert.ok(jump<.01&&peak>.01,{jump,peak});
  assert.ok(breathed>.00025&&Math.abs(radiated/breathed-1)<.02);
  assert.ok(Math.abs(p.reserve+breathed-spent-p.oral[8])<1e-8);
  assert.ok(!p.refill&&p.oral[5]<.0001&&p.oral[8]>p.reserve-.0001);
});

test('G5. The last live exposure belongs to the final audio block, even between probe ticks',()=>{
  const live=new LiveVoice(module,card),reference=voice(),packet=new Float32Array(packetSize);
  // Release A4 so the decay ends five blocks after a regular exposure.
  for(let i=0;i<180;i++){
    if(i===0||i===62){
      const key=i===0?69:0;
      live.play({key,breath:1,vibrato:.5});
      reference.gesture(key,1,.5);
    }
    reference.render(128,true);
    live.fill(packet);
    assert.deepEqual(packet.subarray(0,256),reference.audio);
    const idle=packet[950]===1;
    assert.equal(packet[949],i%6===0||idle?reference.time:0);
    if(packet[949])assert.deepEqual(packet.subarray(789,949),reference.probes,'probes at block '+i);
    if(packet[949]){
      assert.deepEqual(packet.subarray(951,960),new Float32Array(reference.x.memory.buffer,reference.x.buffer(7),9));
      assert.deepEqual(packet.subarray(960,1010),new Float32Array(reference.x.memory.buffer,reference.x.buffer(8),50));
      assert.deepEqual(packet.subarray(1010,1026),reference.oral);
      assert.deepEqual(packet.subarray(1026),new Float32Array(reference.x.memory.buffer,reference.x.buffer(15),3));
      assert.equal(packet[951],Math.fround(packet[967]+packet[1007])); // both thumb levers
      assert.equal(packet[952],packet[962]);
    }
    if(idle){
      assert.equal(i%6,5);
      return;
    }
  }
  assert.fail('voice never reached idle');
});

test('G3. A long refill keeps the display clock and publishes the final jaw position',()=>{
  const live=new LiveVoice(module,card),packet=new Float32Array(packetSize);
  live.play({key:69,breath:1,vibrato:.5});
  let extra=0;
  for(let i=0;i<3100;i++){
    if(i===1500)live.play({key:0,breath:1,vibrato:.5});
    live.fill(packet);
    if(live.refill&&live.remaining<0){
      extra++;
      assert.equal(packet[949],i%6===0?live.time:0);
    }
    if(packet[950]){
      assert.ok(extra>0);
      assert.equal(packet[949],live.time);
      assert.equal(packet[1015],live.oral[5]);
      assert.ok(packet[1015]<.0001);
      return;
    }
  }
  assert.fail('chest did not refill');
});

test('G2/G3. A long slur takes a breath, then plays only the fingering still held',()=>{
  for(const change of ['hold','move','release','cut']){
    // Begin a quarter litre above resting volume to reach the end
    // of a breath quickly. Both lungs still solve every sample.
    const body=card.body.slice();
    body[1]=body[2]+.00025;
    const p=new LiveVoice(module,{...card,body});
    const play=(key,air=1)=>p.play({key,air,breath:1,vibrato:.4,articulation:'legato'});
    play(69);
    let drawn=0,spent=0,changed=false,pressed=false;
    const end=new Float32Array(4800);
    for(let ms=0;ms<2300;ms++){
      p.render(48,false);
      const [,jet,,,contact,,inflow,outflow]=p.oral;
      drawn+=inflow/1000;
      spent+=outflow/1000;
      assert.equal(jet*inflow,0);
      if(!changed&&inflow>.001){
        assert.ok(spent>=.00025&&p.down);
        changed=true;
        if(change==='move')play(72);
        if(change==='release')play(0);
        if(change==='cut')play(69,0);
      }
      if(changed&&contact>0)pressed=true;
      if(ms>=2200)for(let j=0;j<48;j++)end[(ms-2200)*48+j]=p.audio[2*j];
    }
    assert.ok(changed&&drawn>.00012);
    assert.ok(Math.abs(body[1]+drawn-spent-p.oral[8])<1e-8);
    if(change==='hold'||change==='move'){
      assert.ok(pressed,'the fresh attack needs tongue contact');
      const hz=frequency(end);
      assert.ok(Math.abs(hz-(change==='move'?523:440))<12,change+' at '+hz);
    }else{
      assert.equal(p.down,change==='cut');
      assert.equal(p.oral[1],0);
      assert.ok(end.every(x=>Math.abs(x)<.0001));
      if(change==='cut'){
        play(69);
        for(let i=0;i<200;i++)p.render(48,false);
        assert.ok(p.oral[1]>0&&Math.max(...p.audio)>.01);
      }
    }
  }
});

test('G3. A trill reversal preserves momentum and the ring finger reloads its key',()=>{
  const p=voice();
  p.gesture(66,1,.5);
  for(let i=0;i<180;i++)p.render(48,false);
  const loads=new Float32Array(p.x.memory.buffer,p.x.buffer(7),9);
  assert.ok(loads[7]>0);
  p.gesture(67,1,.5,true);
  for(let i=0;i<12;i++)p.render(48,false);
  const opening=p.next[16];
  assert.ok(opening>0&&opening<1);
  assert.equal(loads[7],0);
  p.gesture(66,1,.5,true);
  p.render(48,false);
  assert.ok(p.next[16]>opening);
  for(let i=0;i<75;i++)p.render(48,false);
  assert.equal(p.next[16],0);
  assert.ok(loads[7]>0);
});

// First substantial autocorrelation peak of the microphone pressure.
// The expected note does not define the search range or select a harmonic.
function frequency(p,refine=false){
  function correlation(lag){
    let ab=0,aa=0,bb=0;
    for(let i=0;i<p.length-211;i++){
      ab+=p[i]*p[i+lag];aa+=p[i]**2;bb+=p[i+lag]**2;
    }
    return ab/Math.sqrt(aa*bb);
  }
  let best=0,period=0;
  for(let lag=21;lag<=210;lag++){
    const c=correlation(lag);
    if(c>best){best=c;period=lag;}
    else if(best>.85)break;
  }
  assert.ok(best>.85,'weak or absent tone');
  if(refine){
    // A flute inflection is often smaller than a sample of lag.
    const a=correlation(period-1),b=correlation(period+1);
    period+=.5*(b-a)/(2*best-a-b);
  }
  return 48000/period;
}

test('G2. Light and firm MIDI strikes and both bend limits at the receiver',()=>{
  for(const key of [63,69,81,86]){
    function hear(velocity,wheel){
      const held=new Map(),p=new LiveVoice(module,card);
      const port=monophonicMidi(held,{
        available:()=>true,supports:()=>true,outside:assert.fail,changed:()=>{},
      })('a','MPE');
      // An MPE controller sends a note's pressure ahead of it.
      port.accept(decodeMidiExpression([0xd1,0]),0);
      port.accept(decodeMidiExpression([0x91,key,velocity]),0);
      port.accept(decodeMidiExpression([0xe1,wheel&127,wheel>>7]),0);
      const {level,...expression}=fluteExpression([...held.values()][0].read());
      p.play({key,breath:level/100,...expression});
      const signal=new Float32Array(72*128);
      for(let block=0;block<240;block++){
        p.render(128,false);
        if(block>=168)for(let j=0;j<128;j++)signal[128*(block-168)+j]=p.audio[j*2];
      }
      const cents=1200*Math.log2(frequency(signal,true)/440)-100*(key-69);
      assert.ok(Math.abs(cents)<50,'key '+key+' velocity '+velocity+' bent to '+cents);
      return {cents,power:signal.reduce((s,a)=>s+a*a,0)};
    }
    const soft=hear(1,8192),hard=hear(127,8192);
    assert.ok(10*Math.log10(hard.power/soft.power)>7,'MIDI dynamics at '+key);
    const down=hear(1,0),up=hear(1,16383);
    assert.ok(down.cents<soft.cents&&soft.cents<up.cents&&up.cents-down.cents>2,
      'wheel on '+key+' gave '+[down.cents,soft.cents,up.cents]);
  }
});

test('G2. All 38 fingerings speak in their intended register on a continuous scale',()=>{
  const p=voice(), left=new Float32Array(118*128);
  for(let key=59;key<=96;key++){
    p.gesture(key,1,.55);
    for(let i=0;i<118;i++){
      p.render(128,i%6===0);
      for(let j=0;j<128;j++)left[i*128+j]=p.audio[j*2];
    }
    assert.ok(left.every(x=>Math.abs(x)<1));
    assert.deepEqual([...p.next.subarray(5)],card.positions[key-card.first].pads,'settled fingering '+key);
    // Half a sample at the upper end can exceed 30 cents.
    const hz=frequency(left.subarray(3900),true);
    assert.ok(Math.abs(1200*Math.log2(hz/440)-100*(key-69))<50,key+' at '+hz+' Hz');
  }
});

test('G3. Trills and the B foot move a finger between levers without moving its knuckle',async()=>{
  const {fluteModel,placement}=await import('../src/fluteModel.ts');
  const {buttonGrip}=await import('../src/anatomy/buttonGrip.js');
  const p=new LiveVoice(module,card),packet=new Float32Array(packetSize);
  const model=fluteModel(card.geometry),fit=buttonGrip(placement);
  let bases;
  for(const [key,axis,stop] of [[59,2,3],[60,2,2],[61,2,1],[94,0,1],[95,1,1],[96,2,4]]){
    p.play({key,breath:1,vibrato:0});
    let sealed=false,crossed=false;
    for(let i=0;i<64;i++){
      p.fill(packet);
      if(!packet[949])continue;
      const state=packet.subarray(960,1026),travel=packet.subarray(1026);
      if(state[54]>0)sealed=true;
      if(travel[axis]%1){
        assert.equal(state[5*(6+axis)+2],0,'finger is unloaded during the crossing');
        // An already lifted finger can start moving during the
        // last few ms of the old note. Once seated the blade stays put.
        if(sealed){
          crossed=true;
          assert.equal(state[51],0,'premature release during the crossing');
        }
      }
      const f={keys:packet.subarray(773,789),reach:packet[769],span:packet[771],
        height:packet[770],offset:packet[772],speed:0,wave:packet.subarray(789,918),
        jet:packet.subarray(918,931),flow:packet.subarray(931,949)};
      model.update(f,1,false,false,{state,travel,cut:false});
      const {poses}=fit(model.contacts(state));
      const knuckles=poses.map(p=>p.joints[0]);
      bases??=knuckles;
      assert.deepEqual(knuckles,bases);
      assert.ok(poses[7+axis].error<.001);
    }
    assert.ok(crossed,'missing movement on '+key);
    assert.equal(p.travel[axis],stop);
    assert.ok(p.posture[5*(6+axis)+2]>0,'missing fingertip contact on '+key);
    assert.deepEqual([...p.next.subarray(5)],card.positions[key-card.first].pads);
  }
});

test('G2/G3. Overlapping steps keep the jet flowing and capture both registers',()=>{
  const p=voice(), left=new Float32Array(69*128);
  for(const key of [69,71,73,74,76,81,79,77,76,74,72,69,65,64]){
    const connected=p.down;
    p.gesture(key,1,.5,true);
    for(let i=0;i<69;i++){
      p.render(128,false);
      for(let j=0;j<128;j++){
        if(connected&&p.input[j*21]===0)assert.fail('air stopped entering '+key);
        left[i*128+j]=p.audio[j*2];
      }
    }
    const hz=frequency(left.subarray(4080));
    assert.ok(Math.abs(1200*Math.log2(hz/440)-100*(key-69))<50,key+' at '+hz+' Hz');
  }
  p.gesture(0,1,.5);
  p.gesture(64,1,.5,true);
  for(let i=0;i<3;i++)p.render(128,false);
  assert.equal(p.next[0],0,'repeated E should re-tongue');
});

test('G2/G3. Legato carries a turn between taps, Tongued separates overlapping fingers',()=>{
  for(const articulation of ['legato','tongued']){
    const p=new LiveVoice(module,card);
    const press=key=>p.play({key,breath:1,vibrato:.5,overlap:articulation==='tongued',articulation});
    const packet=new Float32Array(packetSize),left=new Float32Array(72*128);
    for(const key of [81,80,81,84,81,76]){
      const entering=p.down;
      if(entering&&articulation==='legato'){
        press(0);
        for(let i=0;i<12;i++)p.fill(packet); // 32 ms with no finger held
      }
      press(key);
      let minimum=Infinity;
      for(let i=0;i<72;i++){
        p.fill(packet);
        for(let j=0;j<128;j++){
          minimum=Math.min(minimum,p.input[21*j]);
          left[128*i+j]=packet[2*j];
        }
      }
      if(entering)assert.equal(minimum>0,articulation==='legato',articulation+' into '+key);
      const hz=frequency(left.subarray(4080));
      assert.ok(Math.abs(1200*Math.log2(hz/440)-100*(key-69))<50,key+' at '+hz+' Hz');
    }
    press(0);
    for(let i=0;i<150;i++)p.fill(packet);
    assert.ok(p.resting);
    assert.equal(p.next[0],0);
  }
});

test('G3. The legato window neither swallows repetitions nor turns rests into slurs',()=>{
  for(const [key,gap,connected] of [[71,60,true],[71,61,false],[69,25,false],[81,20,false]]){
    const p=voice();
    const play=k=>p.gesture(k,1,.5,false,'legato');
    const hold=ms=>{for(let i=0;i<ms;i++)p.render(48,false);};
    play(69);hold(155);play(0);hold(15);
    p.gesture(0,.95,.3,false,'legato'); // slider move, not another release
    hold(gap-15);play(key);hold(8);
    assert.equal(p.next[0]>0,connected,'A4 to '+key+' after '+gap+' ms');
    if(connected)assert.equal(p.airAge,155+gap+8);
  }
});

test('G3. A second note-on tongues the held pitch, a breath update does not',()=>{
  const voice=new LiveVoice(module,card);
  const stroke={key:69,breath:1,vibrato:.3,articulation:'legato'};
  voice.play(stroke);
  for(let i=0;i<150;i++)voice.render(48,false);
  voice.play({...stroke,breath:.9});
  for(let i=0;i<10;i++){
    voice.render(48,false);
    assert.ok(voice.next[0]>0);
  }
  voice.play({...stroke,restrike:true});
  for(let i=0;i<8;i++)voice.render(48,false);
  assert.equal(voice.next[0],0);
  assert.ok(voice.oral[0]>0&&voice.oral[4]>0,'blade closes under a sustained blow');
  for(let i=0;i<20;i++)voice.render(48,false);
  assert.ok(voice.next[0]>0);
  assert.equal(voice.oral[4],0);
  assert.equal(voice.airAge,188);
});

test('G3. A da brushes the air path and a ta seals it on the same fingering',()=>{
  for(const brush of [1,0]){
    const p=new LiveVoice(module,card);
    const a={key:69,breath:1,vibrato:0};
    p.play(a);
    for(let i=0;i<120;i++)p.render(128,false);
    const full=p.oral[1];
    p.play({...a,brush,restrike:true});
    let minimum=full,sealed=0;
    for(let ms=0;ms<42;ms++){
      p.render(48,false);
      minimum=Math.min(minimum,p.oral[1]);
      if(p.oral[4]>0)sealed++;
      assert.ok(p.oral[0]>0,'air supply continues under the tongue');
    }
    assert.ok(p.oral[1]>.85*full);
    if(brush)assert.ok(!sealed&&minimum>0&&minimum<.35*full);
    else assert.ok(sealed>=10&&minimum===0);
  }
});

test('G3. The tongue stops and restarts a continuous breath without a second key strike',()=>{
  const p=new LiveVoice(module,card);
  const key={key:69,breath:1,vibrato:0,articulation:'legato'};
  const hold=ms=>{for(let i=0;i<ms;i++)p.render(48,false);};
  p.play(key);
  hold(320);
  const pads=p.next.slice(5);
  p.play({...key,tongue:'ta'});
  hold(40);
  assert.ok(p.oral[4]>0&&p.oral[0]>0);
  assert.equal(p.oral[1],0);
  const lung=p.oral[8];
  p.play({...key,tongue:'ta',breath:.92});
  hold(100);
  assert.equal(p.oral[8],lung);
  assert.deepEqual(p.next.slice(5),pads);
  p.play(key);
  hold(35);
  assert.ok(p.oral[1]>0&&p.oral[8]<lung);
  assert.equal(p.airAge,495);
  // A fleeting gesture can arrive entirely between audio blocks.
  for(const tongue of ['da','ta']){
    p.play({...key,tongue});
    p.play(key);
    hold(16);
    assert.equal(p.oral[4]>0,tongue==='ta');
    assert.equal(p.oral[1]===0,tongue==='ta');
    assert.ok(p.oral[1]<.35*p.oral[0]);
    hold(42);
    assert.ok(p.oral[1]>.85*p.oral[0]);
  }
});

test('G3. A stopped note cannot lend a stale tongue seal to a fresh da',()=>{
  const p=new LiveVoice(module,card);
  const key={key:69,breath:1,vibrato:0};
  p.play({...key,tongue:'ta'});
  for(let ms=0;ms<180;ms++)p.render(48,false);
  p.play({...key,key:0,tongue:'ta'});
  for(let ms=0;ms<300;ms++){
    p.render(48,false);
    assert.equal(p.oral[1],0,'no chirp on key-up under the tongue');
  }
  p.play({...key,tongue:'da'});
  for(let ms=0;ms<110;ms++)p.render(48,false);
  assert.equal(p.oral[4],0);
  assert.ok(p.oral[1]>0&&p.oral[1]<.35*p.oral[0]);
});

test('G2. A brush between stops keeps the foot, middle and high fingerings in register',()=>{
  for(const [key,breath] of [[59,1],[62,1.1],[76,1.1],[90,.86],[94,.86],[96,.86]]){
    const p=new LiveVoice(module,card),note={key,breath,vibrato:.5};
    const play=(ms,tongue)=>{
      p.play({...note,tongue});
      const air=new Float32Array(48*ms);
      for(let i=0;i<ms;i++){
        p.render(48,false);
        air.set(p.inlet.subarray(0,48),48*i);
      }
      return air;
    };
    play(330);
    const target=440*2**((key-69)/12);
    for(const [ms,tongue] of [[135,'ta'],[85,'da'],[24,'ta']]){
      play(ms,tongue);
      assert.equal(p.oral[4]>0,tongue==='ta');
      const y=play(255);
      for(const [a,b] of [[54,125],[146,233]]){
        const hz=frequency(y.subarray(48*a,48*b));
        assert.ok(Math.abs(hz/target-1)<.04,`key ${key} after ${tongue} at ${a} ms, ${hz} Hz`);
      }
    }
  }
});

test('G3. CC 92 repeats the tongue, with member, zone and accessory ownership',()=>{
  const held=new Map(),p=new LiveVoice(module,card);
  const attach=monophonicMidi(held,{omniAccessories:true,available:()=>true,
    supports:()=>true,outside:assert.fail,changed:()=>{}});
  const keys=attach('keys','Keys'), pedal=attach('foot','Foot');
  const send=(port,...bytes)=>port.accept(decodeMidiExpression(bytes),0);
  const update=()=>{
    const {level,...expression}=fluteExpression([...held.values()].at(-1).read());
    p.play({key:69,breath:level/100,...expression});
    return expression.strokeRate;
  };
  send(keys,0x91,69,92);
  send(keys,0xb2,92,127);
  assert.equal(update(),0);
  send(keys,0xb0,92,42);
  const group=update();
  assert.ok(group>3&&group<4);
  send(keys,0xb1,92,60);
  assert.ok(update()>group);
  send(pedal,0xbf,92,127);
  assert.equal(update(),8);
  let count=0,closed=false;
  for(let i=0;i<980;i++){
    if(i===405)update();
    p.render(48,false);
    if(i>80&&!closed&&p.oral[4]>0)count++;
    closed=p.oral[4]>0;
  }
  assert.equal(count,7);
  assert.equal(p.airAge,980);
  pedal.reset();
  send(keys,0xb1,121,0);
  assert.equal(update(),group);
  send(keys,0xb0,92,0);
  assert.equal(update(),0);
  for(let i=0;i<300;i++){
    p.render(48,false);
    assert.equal(p.oral[4],0);
  }
});

test('G3. Repeated stops on high C admit full pressure, bend and slide together',()=>{
  const p=new LiveVoice(module,card);
  p.play({key:96,breath:1.1,vibrato:1,bend:1,roll:1,strokeRate:8});
  // Start the count on the first flow, after the finger has crossed
  // the rollers. Its travel time is part of the physical attack.
  let first,flow=0;
  const seals=[];
  for(let ms=0;ms<(first??120)+420;ms++){
    p.render(48,false);
    assert.ok(p.oral[0]>=0&&p.oral[0]<=2500);
    if(first===undefined&&p.oral[1]>0)first=ms;
    if(p.oral[4]>0){
      assert.equal(p.oral[1],0);
      if(flow>0)seals.push(ms);
      flow=0;
    }else flow+=p.oral[1];
  }
  assert.ok(first<=120);
  assert.equal(seals.length,3);
  for(let i=0;i<3;i++)assert.ok(Math.abs(seals[i]-first-125*(i+1))<=8);
  assert.ok(flow>0);
});

test('G3. MPE shapes a held jet, including a breath cut and a half-pedal release',()=>{
  const held=new Map(),v=new LiveVoice(module,card);
  let lift;
  const attach=monophonicMidi(held,{
    available:()=>true,supports:n=>n>=card.first&&n<card.first+card.positions.length,outside:assert.fail,
    omniAccessories:true,
    changed:(_,velocity)=>{lift=velocity;},
  });
  const send=port=>(...data)=>port.accept(decodeMidiExpression(data),0);
  const key=send(attach('a','Keys')),pedal=send(attach('b','Breath'));
  const controls=()=>fluteExpression([...held.values()].at(-1).read());
  function blow(){
    const {level,...expression}=controls();
    v.play({key:69,breath:level/100,...expression});
    for(let i=0;i<90;i++)v.render(128,false);
    assert.ok(v.audio.every(Number.isFinite));
    return [...v.next];
  }
  key(0xd1,0);key(0x91,69,64);
  const start=blow(),neutral=controls();
  key(0xd2,127);key(0xb2,74,127);key(0xe2,127,127);
  assert.deepEqual(controls(),neutral,'another member cannot move these lips');
  key(0xe1,0,96);key(0xb1,74,127);
  const bent=blow();
  assert.ok(bent[1]<start[1]&&bent[4]>start[4]);
  assert.deepEqual(bent.slice(5),start.slice(5),'fingering stays put');
  key(0xa1,69,127);
  assert.ok(blow()[0]>bent[0]);
  key(0xb1,121,0);
  assert.deepEqual(controls(),neutral);
  // A breath box and pedal on independent channels. The wheel and
  // per-note pressure still belong to the playing keyboard.
  pedal(0xbf,68,127);pedal(0xef,127,127);
  assert.ok([...held.values()].at(-1).read().legato);
  assert.equal(controls().bend,0);
  pedal(0xbf,2,0);
  assert.equal(blow()[0],0);
  pedal(0xbf,2,64);pedal(0xbf,34,96);
  assert.equal(controls().level,86+24*(64*128+96)/16383);
  const steady=controls().level;
  pedal(0xb9,11,80);pedal(0xb9,43,45);
  assert.equal(controls().level,steady-16*(1-(80*128+45)/16383));
  pedal(0xb9,121,0);
  assert.equal(controls().level,steady);
  assert.ok(blow()[0]>0&&v.audio.some(x=>Math.abs(x)>.001));
  assert.equal(v.airAge,5*240,'expression did not re-tongue the note');
  pedal(0xb0,64,127);key(0x81,69,127);
  assert.equal(held.size,1);
  pedal(0xb0,64,32);
  assert.equal(held.size,0);
  assert.equal(tongueRelease(lift),24+20*64/127);
});

test('G3. Re-tonguing during a key exchange keeps the fingers moving',()=>{
  const a=voice(), b=voice();
  for(const p of [a,b]){
    p.gesture(66,1,.5);
    for(let i=0;i<50;i++)p.render(128,false);
    p.gesture(67,1,.5,true);
    for(let i=0;i<5;i++)p.render(128,false);
    assert.ok(p.next[13]>0&&p.next[13]<1);
  }
  b.gesture(0,1,.5);
  b.gesture(67,1,.5);
  for(let i=0;i<24;i++){
    a.render(48,false);
    b.render(48,true);
    assert.deepEqual(a.next.subarray(5),b.next.subarray(5));
    assert.equal(b.next[13],b.next[16],'right ring clutch');
    if(i===6)assert.ok(a.next[0]>0&&b.next[0]===0);
  }
  assert.equal(b.next[13],1);
  assert.ok(b.next[0]>0);
});

test('G3. Sliding on to A leaves the F sharp to G clutch in flight',()=>{
  const a=voice(), b=voice();
  for(const p of [a,b]){
    p.gesture(66,1,.5);
    for(let i=0;i<60;i++)p.render(128,false);
    p.gesture(67,1,.5,true);
    for(let i=0;i<12;i++)p.render(48,false);
  }
  b.gesture(69,1,.5,true);
  for(let i=0;i<32;i++){
    a.render(48,false);
    b.render(48,false);
    assert.equal(b.next[13],a.next[13]);
    assert.equal(b.next[16],a.next[16]);
  }
  // The left ring spring needs 22.2 ms for its effective travel.
  // It is still returning after 32 ms including the unloading delay.
  assert.ok(b.next[11]>.9&&b.next[11]<1);
  b.render(96,false);
  assert.deepEqual([...b.next.subarray(5)],card.positions[69-card.first].pads);
});

test('G2. Low D survives a second tap under the tongue and interrupted slides',()=>{
  for(const [upper,via,ms] of [[74,62,2],[86,64,35],[81,65,75],[75,63,75]]){
    const p=voice();
    p.gesture(upper,1,.5);
    for(let i=0;i<202;i++)p.render(48,false);
    p.gesture(via,1,.5,true);
    for(let i=0;i<ms;i++)p.render(48,false);
    if(via===62)p.gesture(0,1,.5);
    p.gesture(62,1,.5,true);
    const left=new Float32Array(48*90), air=left.slice();
    for(let i=0;i<210;i++){
      p.render(48,false);
      if(i<120)continue;
      const offset=(i-120)*48;
      air.set(p.inlet.subarray(0,48),offset);
      for(let j=0;j<48;j++)left[offset+j]=p.audio[2*j];
    }
    for(const signal of [left,air])assert.ok(Math.abs(frequency(signal)-293.66)<10,
      `D4 after ${upper} via ${via} for ${ms} ms`);
  }
});

test('G2. Soft climbs clear the lower resonance while the keys change',()=>{
  for(const [from,to,start] of [[62,75,80],[66,76,150],[69,76,150],[64,77,150]]){
    const p=voice(),left=new Float32Array(4800),air=left.slice(),attack=left.slice();
    p.gesture(from,.86,.5);
    for(let i=0;i<78;i++)p.render(128,false);
    p.gesture(to,.86,.5,true);
    for(let i=0;i<start+100;i++){
      p.render(48,false);
      if(i>=65&&i<165)attack.set(p.inlet.subarray(0,48),(i-65)*48);
      if(i<start)continue;
      const offset=(i-start)*48;
      air.set(p.inlet.subarray(0,48),offset);
      for(let j=0;j<48;j++)left[offset+j]=p.audio[2*j];
    }
    const hz=440*2**((to-69)/12);
    for(const signal of [left,air,attack])assert.ok(Math.abs(frequency(signal)-hz)<15,
      `soft climb from ${from} to ${to}`);
  }
});

test('G2. G5 catches the upper mode off both C and vented D',()=>{
  for(const [mode,level] of [['tongued',.9],['auto',.95],['legato',1.05]]){
    const p=voice(),air=new Float32Array(220*48);
    const press=key=>p.gesture(key,level,.5,mode!=='legato',mode);
    for(const key of [72,79,74,79,72,79,74,79]){
      press(key);
      for(let ms=0;ms<220;ms++){
        if(ms===195&&mode==='legato')press(0);
        p.render(48,false);
        air.set(p.inlet.subarray(0,48),ms*48);
      }
      if(key!==79)continue;
      for(const [a,b] of [[65,105],[124,192]]){
        const hz=frequency(air.subarray(a*48,b*48));
        assert.ok(Math.abs(hz-784)<20,`${mode} at ${a} ms got ${hz} Hz`);
      }
    }
  }
});

test('G2. The long tube is seated on an isolated low E flat or E',()=>{
  for(const key of [63,64])for(const level of [.86,1,1.1]){
    const p=voice(),air=new Float32Array(4800);
    p.gesture(key,level,.5);
    for(let ms=0;ms<170;ms++){
      p.render(48,false);
      if(ms>=70)air.set(p.inlet.subarray(0,48),(ms-70)*48);
    }
    const target=440*2**((key-69)/12);
    assert.ok(Math.abs(frequency(air)-target)<10,`${key} at ${level}`);
  }
});

test('G2. Wide descents settle in the bass register at the mouth and receiver',()=>{
  for(const [top,bass,level=1] of [[74,64],[86,63],[87,62,1.1],[94,62,1.1]]){
    const p=voice();
    p.gesture(top,level,.5);
    for(let i=0;i<202;i++)p.render(48,false);
    p.gesture(bass,level,.5,true);
    for(let i=0;i<150;i++)p.render(48,false);
    const left=new Float32Array(48*100), air=left.slice();
    for(let i=0;i<100;i++){
      p.render(48,false);
      air.set(p.inlet.subarray(0,48),48*i);
      for(let j=0;j<48;j++)left[48*i+j]=p.audio[2*j];
    }
    const hz=440*2**((bass-69)/12);
    for(const signal of [left,air])assert.ok(Math.abs(frequency(signal)-hz)<10,
      `descent from ${top} to ${bass}`);
  }
});

test('G2. A falling third or fourth in the top octave leaves the old note behind',()=>{
  for(const [top,low] of [[93,88],[93,89],[93,90],[92,87],[91,87]])
    for(const [mode,level,hold] of [['auto',1,350],['legato',1.05,150],['tongued',.93,1300]]){
      const p=voice(),air=new Float32Array(100*48);
      p.gesture(top,level,0,false,mode);
      for(let ms=0;ms<hold;ms++)p.render(48,false);
      p.gesture(low,level,0,true,mode);
      for(let ms=0;ms<300;ms++){
        p.render(48,false);
        if(ms>=200)air.set(p.inlet.subarray(0,48),(ms-200)*48);
      }
      const hz=frequency(air),cents=1200*Math.log2(hz/440)-100*(low-69);
      assert.ok(Math.abs(cents)<60,`${mode} ${top} to ${low}: ${hz} Hz`);
    }
});

test('G2. A short D4 tap after D5 has time to sound after the tongue opens',()=>{
  const p=voice();
  p.gesture(74,1,.5);
  for(let i=0;i<78;i++)p.render(128,false);
  p.gesture(62,1,.5);
  p.gesture(0,1,.5);
  const left=new Float32Array(48*48);
  for(let i=0;i<192;i++){
    p.render(48,false);
    if(i>=144)for(let j=0;j<48;j++)left[(i-144)*48+j]=p.audio[2*j];
  }
  assert.ok(Math.abs(frequency(left)-293.66)<10);
  assert.ok(Math.max(...left)>.008);
  assert.equal(p.next[0],0);
});

test('G2. A5 to low D settles at the mouth and receiver in a running phrase',()=>{
  const p=voice(), air=new Float32Array(90*128), left=air.slice();
  let prior;
  for(const key of [69,69,80,76,74,72,74,71,72,76,80,81,62]){
    if(key===prior)p.gesture(0,1,.5);
    p.gesture(key,1,.5,true);
    for(let i=0;i<90;i++){
      p.render(128,false);
      air.set(p.inlet,i*128);
      for(let j=0;j<128;j++)left[i*128+j]=p.audio[2*j];
    }
    prior=key;
  }
  for(const signal of [air,left]){
    const hz=frequency(signal.subarray(48*120));
    assert.ok(Math.abs(hz-293.66)<10,'low D at '+hz+' Hz');
  }
  // A prominent fourth-mode whistle used to last for about 80 ms.
  // Compare its band to the low D in the *same* attack.
  function power(hz){
    let re=0,im=0;
    for(let i=0;i<48*40;i++){
      const v=left[i+48*40]*Math.sin(Math.PI*i/(48*40))**2;
      const phase=2*Math.PI*hz*i/48000;
      re+=v*Math.cos(phase);
      im+=v*Math.sin(phase);
    }
    return re*re+im*im;
  }
  for(let hz=1150;hz<=1250;hz+=10)assert.ok(power(hz)<16*power(294));
});
