import {readFileSync} from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import {gestures,instrument,oral,perimeter,probes,tipPeak,travel as reedTravel} from "../src/clarinet/toscaLive.worklet.js";
import adult from "../../../data/anatomy/human/airway.json" with {type:"json"};
import {warm, seats, support, score, width, rate, frames, controls} from "../tools/tosca.mjs";
import {liveScore} from "../tools/tosca-build.mjs";
import {Group,Vector3} from "three";
import {grasp,indexBanks,indexRoll,radii,registerTouch,ringFace,thumbRoll,tissue} from "../src/clarinet/toscaHand.ts";
import {MotionCapture} from "../src/clarinet/motionCapture.ts";
import {toscaMidi} from "../src/clarinet/toscaMidi.ts";
import {decodeMidiExpression} from "../src/live/midiInput.ts";

function midiPlayer(){
  const held=new Map(),changes=[],outside=[];
  const byMidi=new Map([[69,2],[70,3]]);
  const player=toscaMidi(held,byMidi,{
    ready:()=>true,changed:(...args)=>changes.push(args),outside:(...args)=>outside.push(args)
  });
  const input=name=>{
    const port=player.attach(name,name);
    return Object.assign((...bytes)=>port.accept(decodeMidiExpression(bytes),0),{reset:port.reset});
  };
  const current=()=>Array.from(held.values()).at(-1);
  return {held,byMidi,changes,outside,input,current,clear:player.clear,shape:()=>player.shape(current(),.75)};
}

test("G3 · MIDI expression before and during a note shapes the player's air and lip",()=>{
  const {input,changes,shape,outside,clear}=midiPlayer(),keys=input("Keys");
  keys(0xd1,127);keys(0xe1,0,65); // +1/64 of a 48 semitone member range
  keys(0x91,69,1);
  const grip=.75*(.9+.2/127);
  const key={grip,velocity:1/127,legato:false,source:"Keys · Ch 2"};
  assert.deepEqual(shape(),{breath:2407,trim:-11.25,waver:0,...key});
  keys(0xa1,69,0);keys(0xb1,74,96);
  assert.equal(shape().breath,2107);
  assert.equal(shape().trim,-3.75);
  keys(0xb1,101,0);keys(0xb1,100,0);keys(0xb1,6,2);keys(0xb1,38,50);
  assert.equal(shape().trim,7.5-15*2.5/64);
  keys(0xb0,2,64);keys(0xb0,34,127);keys(0xb0,1,32);keys(0xb0,33,1);
  assert.equal(shape().breath,2100+Math.round(900*8319/16383));
  assert.equal(shape().waver,4097/16383);
  keys(0xb1,11,63);keys(0xb1,43,0);
  assert.equal(shape().breath,2100+Math.round(900*8064/16383));
  keys(0xb1,121,0);keys(0xb0,121,0);
  assert.deepEqual(shape(),{breath:2107,trim:0,waver:0,...key});
  keys(0x91,69,127);
  assert.ok(changes.at(-1)[0]);assert.equal(shape().breath,3000);
  keys(0x91,90,127);assert.deepEqual(outside,[["Keys",90]]);
  keys(0xb0,101,0);keys(0xb0,100,6);keys(0xb0,6,1); // only channel 2 in zone
  keys(0xb0,2,0);keys(0x92,70,127);
  assert.equal(shape().breath,3000);
  keys(0xb2,123,0);assert.equal(shape().breath,2100);
  clear();keys(0xd1,127);keys(0x91,70,1);
  assert.equal(shape().breath,2400,"pre-note pressure after Escape reaches the new finger");
});

test("G3 · a second input supplies air and pedals without stealing the keyboard",()=>{
  const {input,current,shape,changes,held}=midiPlayer(),keys=input("Keys"),box=input("Pedals");
  held.set("KeyA",{note:66});
  box(0xbf,2,127);keys(0x90,69,1);
  assert.equal(shape().breath,3000);
  box(0xbf,67,127);assert.equal(shape().breath,2550);
  box(0xbf,66,127);keys(0x90,70,10);keys(0x90,69,0);keys(0x80,70,99);
  assert.equal(current().note,69,"only the key down at sostenuto-on was caught");
  box(0xbf,64,127);box(0xbf,66,0);assert.equal(current().note,69);
  box.reset();assert.equal(current().note,66);
  keys(0x90,69,1);assert.equal(shape().breath,2107);
  keys(0xb0,64,32);keys(0x80,69,127);
  assert.deepEqual(changes.at(-1),[false,1-64/127,false]);
  keys(0x90,69,1);keys(0xb0,64,64);keys(0x90,69,0);
  assert.equal(current().note,69);keys(0xb0,121,0);assert.equal(current().note,66);
  keys(0x90,69,1);keys(0xb0,120,0);assert.equal(current().note,66);
});

test("G3 · legato, air takeover and re-strikes stay with the correct MIDI player",()=>{
  const {input,shape,current,changes,clear}=midiPlayer(),keys=input("Keys"),box=input("Box");
  keys(0x91,69,76);
  current().manual=2275;
  keys(0xb2,2,10);
  assert.equal(shape().breath,2275,"another member cannot cancel the slider");
  box(0xbf,11,127);box(0xbf,68,127);box(0xef,127,127);
  assert.equal(shape().breath,3000);
  assert.equal(shape().trim,0,"a pedalboard cannot bend the playing key");
  assert.ok(shape().legato);
  assert.equal(changes.at(-1)[2],false);
  box(0x9f,69,103);
  assert.equal(changes.at(-1)[2],true,"a new strike on the same pitch");
  box(0x8f,69,64);
  assert.equal(changes.at(-1)[2],false,"return to the earlier key");
  assert.equal(shape().legato,false,"a second keyboard has its own pedal");
  assert.equal(shape().breath,2639);
  keys(0xb0,68,127);assert.ok(shape().legato);
  keys(0xb0,121,0);assert.equal(shape().legato,false);
  keys(0xb1,64,127);keys(0x81,69,32);clear();
  keys(0xb1,64,0);assert.equal(current(),undefined);
});

test("G3 · the live player carries D into E without changing the concert reading",()=>{
  const concert=controls(score,240),live=liveScore(240);
  const at=(line,ms)=>line.findLast(e=>e.at<=ms*48);
  // Leave time to breathe between the two Gs, but use a short tongue
  // contact on the way into E. Keep pressure behind the stroke.
  assert.equal(at(live,17500).p,0);
  assert.ok(at(concert,19650).tongue>0);
  assert.equal(at(live,19650).tongue,0);
  assert.ok(at(live,19802).tongue>0);
  assert.equal(at(live,19810).tongue,0);
  assert.ok(live.filter(e=>e.at>=19420*48&&e.at<=19810*48).every(e=>e.p>0&&e.q>0));
  // The lip yields with the later crescendo into A. Both settings
  // are at the minimum opening during the earlier high tongue posture.
  assert.ok(at(live,23050).p>at(live,22600).p);
  assert.ok(at(live,23050).a>at(concert,23050).a);
  assert.equal(at(live,23050).b,at(live,23075).a);
  // The later G has two swells on one breath, without another tonguing
  // between them. Leave room for the following intake.
  const tied=live.filter(e=>e.at>=42800*48 && e.at<=45800*48);
  assert.ok(tied.every(e=>e.p>0 && e.q>0 && !e.inhale));
  assert.ok(at(live,43450).p>at(live,45750).p && at(live,45750).p>at(live,45000).p);
  assert.ok(tied.every(e=>e.tongue===0) && at(concert,43764).tongue>0);
  assert.ok(live.find(e=>e.at>45800*48 && e.inhale).inhale>=rate/4);
  assert.deepEqual(controls(score,240),concert);
});

function handFixture(fine){
  const group=new Group(),skin=tissue(group,fine),player=new Float32Array(267);
  // Millimetres in the specimen frame, including the side and low keys.
  const sets=[
    [[162,5,24],[195,5,25],[218,4,21],[247,32,17],[149,-2,-28]],
    [[273,5,25],[300,5,25],[322,5,25],[342,-24,24],[258,-3,-31]]
  ];
  const pose=(move,flanks,thumb)=>sets.map((set,i)=>grasp(i===0,0,set.map(([x,y,z],j)=>{
    if(thumb && i===0 && j===4)return thumb;
    const center=new Vector3(x,y,z);
    if(move&&j===0)center.set(...(i===0?[145,30,17]:[269,-30,17]));
    if(move&&j===1)center.z+=11;
    return {id:j,center,normal:new Vector3(0,center.y,center.z).normalize(),depth:7,bulge:.1,
      flanks:j===0?flanks?.[i]:undefined};
  }),player));
  return {group,skin,pose};
}

for(const fine of [false,true])test("G3 · bends preserve knuckles, bone lengths and joined skin · "+(fine?"desktop":"touch"),()=>{
  const {group,skin,pose}=handFixture(fine);
  const old=pose(false),next=pose(true);
  for(const [i,palm] of next.entries())for(const [j,d] of palm.digits.entries()){
    const prev=old[i].digits[j].bones;
    assert.ok(prev[0].equals(d.bones[0]));
    assert.ok(d.bones[3].distanceTo(d.touch.center)<.001);
    for(let k=1;k<4;k++)assert.ok(Math.abs(d.bones[k].distanceTo(d.bones[k-1])-prev[k].distanceTo(prev[k-1]))<1e-6);
  }
  old.forEach(skin.hand);skin.update(true);
  const [body,nails]=group.children.map(m=>m.geometry);
  const before=nails.attributes.position.array.slice();
  skin.update(false);
  next.forEach(skin.hand);skin.update(true);
  assert.notDeepEqual(before,nails.attributes.position.array);
  for(const g of [body,nails])for(const attr of ["position","normal"])
    assert.ok(g.attributes[attr].array.every(Number.isFinite));
  // A chain that reaches the key can still leave its skin suspended
  // after subdivision. Test the final vertex stream inside each seat.
  const point=new Vector3(),pos=body.attributes.position;
  for(const {digits} of next)for(const {touch} of digits){
    let gap=Infinity;
    for(let i=0;i<pos.count;i++){
      point.fromBufferAttribute(pos,i).sub(touch.center);
      const height=point.dot(touch.normal);
      if(Math.abs(height)<12 && point.lengthSq()-height*height<16)
        gap=Math.min(gap,height+touch.depth);
    }
    assert.ok(Math.abs(gap)<.05,`pad ${touch.id} gap ${gap} mm`);
  }
  // Independent lateral and radial fits. Inspect the skin after both
  // operations on opposite flanks, including the mirrored hand.
  const rolled=pose(false,[{minus:6.5,plus:14,shift:-4},{minus:14,plus:6.5,shift:4}]);
  rolled.forEach(skin.hand);skin.update(true);
  for(const [i,palm] of rolled.entries()){
    const {touch}=palm.digits[0];
    let side=Infinity,ring=Infinity;
    for(let j=0;j<pos.count;j++){
      point.fromBufferAttribute(pos,j).sub(touch.center);
      if(point.lengthSq()>144)continue;
      if(point.y**2+point.z**2<16)side=Math.min(side,6.5-(i===0?-1:1)*point.x);
      const h=point.dot(touch.normal);
      if(point.lengthSq()-h*h<16)ring=Math.min(ring,h+touch.depth);
    }
    assert.ok(Math.abs(side)<.05 && Math.abs(ring)<.05,`index gaps ${side}, ${ring} mm`);
  }
});

const wasm=new WebAssembly.Module(readFileSync(process.env.TOSCA_PLAYER_WASM??new URL("../src/clarinet/wind-grip.wasm",import.meta.url)));
const notes=Array.from(seats.keys(),k=>score.find(n=>n.concert===k)).concat(
  JSON.parse(readFileSync(new URL("../src/clarinet/toscaKeys.json",import.meta.url),"utf8")));
const make=()=>instrument({wasm,flags:warm,notes,seats:Object.fromEntries(seats),support});
const page=new Float32Array(512+probes);

test("G3 · velocity changes thumb landing even at identical controller breath",()=>{
  function touch(velocity){
    const {input,shape,byMidi,current}=midiPlayer(),keys=input("Keys");
    keys(0xb0,2,42);keys(0x90,69,velocity);
    const {grip,breath}=shape(),voice=make(),frame=new Float32Array(128+probes);
    voice.play({grip});voice.play({note:byMidi.get(current().note),breath});
    for(let i=0;i<10;i++)voice.render(frame,128);
    const contact=frame[128+width+1];
    for(let i=10;i<40;i++)voice.render(frame,128);
    assert.equal(frame[128+183],0,"both presses seat the thumb");
    return {breath,contact,force:frame[128+width+1]};
  }
  const light=touch(1),strong=touch(127);
  assert.equal(light.breath,strong.breath);
  assert.ok(light.contact===0 && strong.contact>0 && strong.force>light.force);
});

test("G0 · the hand is clear of its seats before the first block",()=>{
  const api=new WebAssembly.Instance(wasm,{}).exports;
  assert.ok(api.wind_init(warm,.5));
  const pointer=api.wind_player(.75);
  assert.ok(pointer);
  const hand=new Float32Array(api.memory.buffer,pointer,reedTravel-width);
  for(let i=0;i<12;i++){
    const gap=i<7?.0058:.0014;
    assert.equal(hand[i*12],Math.fround(-gap));
    assert.equal(hand[145+i*10],Math.fround(gap));
    const column=perimeter-width+i*24;
    assert.equal(hand[column+2],Math.fround(gap+.00018));
    assert.equal(hand[column+14],Math.fround(gap-.00018));
  }
});

test("G3 · the eight measured columns reproduce the live gap and layer compression at first load",()=>{
  const voice=make(),history=new MotionCapture(width),block=new Float32Array(128+probes);
  voice.play({note:2,breath:2400});
  for(let i=1;i<=110;i++){
    if(i===72)voice.play({note:2,breath:2400,touch:true});
    voice.render(block,128);
    const row=block.slice(128);
    row[probes-4]=i*128/rate;history.push(row);
    for(let digit=0;digit<12;digit++){
      const body=width+12*digit,edge=width+144+10*digit;
      const mean=[0,0,0];
      for(let j=0;j<24;j++)mean[j%3]+=row[perimeter+24*digit+j]/8;
      assert.ok(Math.abs(mean[0]+row[body+7]-.0045)<1e-8);
      assert.ok(Math.abs(mean[1]+row[body+6]-.0015)<1e-8);
      assert.ok(Math.abs(mean[2]-row[edge+1])<1e-8);
    }
  }
  const {rows,onset}=history.loading(0);
  assert.equal(rows.length,onset+53);
  assert.ok(rows[onset-1][width+1]<=.001 && rows[onset][width+1]>.001);
  const seated=row=>Array.from({length:8},(_,i)=>row[perimeter+3*i+2]).filter(g=>g<1e-14).length;
  assert.equal(seated(rows[0]),0);
  assert.ok(seated(rows[onset])>0 && seated(rows[onset])<8);
  assert.equal(seated(rows.at(-1)),8);
  assert.ok(history.snapshot().at(-1).at(-4)>rows.at(-1).at(-4));
  const later=rows.at(-1).slice();
  later[probes-4]+=1;
  history.push(later.slice());
  assert.equal(history.loading(0).rows,rows,"a silent pause retains the last landing");
  later[probes-4]+=1;
  later[probes-1]++;
  history.push(later);
  assert.equal(history.loading(0),undefined,"a different run starts a new history");
});

test("G3 · a repeated tongue stroke survives a missed display refresh exactly once",()=>{
  const voice=make(),history=new MotionCapture(width),block=new Float32Array(128+probes);
  const pose=i=>{
    voice.render(block,128);
    const row=block.slice(128);
    row[probes-4]=i*128/rate;history.push(row);return row;
  };
  voice.play({note:2,breath:2400});
  for(let i=1;i<50;i++)pose(i);
  const a=pose(50);
  voice.play({note:2,breath:2400,touch:true});
  const stroke=Array.from({length:8},(_,i)=>pose(51+i)),b=stroke.at(-1);
  const tip=width+274,peak=stroke.reduce((p,q)=>q[tip]>p[tip]?q:p);
  assert.ok(a[tip]===0 && b[tip]===0 && peak[tip]>.1);
  const {rows,onset}=history.tongue;
  assert.ok(rows[onset-1][tipPeak]<=.001 && rows[onset][tipPeak]>.001);
  assert.ok(rows.includes(peak));
  assert.equal(history.crossing(a,b),peak);
  assert.equal(history.crossing(b,pose(59)),history.at(1));
  assert.equal(history.crossing(a,pose(90)),history.at(1),"ignore stale contact after a stall");
  assert.equal(history.tongue.rows,rows,"the last tongue stroke survives a pause");
  pose(1);
  assert.equal(history.tongue,undefined,"a new audio clock starts a fresh capture");
});

test("G3/G5 · articulation changes reed contact on one breath, including a separate staccato stop",()=>{
  const memory=new SharedArrayBuffer(8192),writer=gestures(memory),reader=gestures(memory);
  function phrase(articulation,velocity,ending=articulation){
    const voice=make(),buffered=make(),a=new Float32Array(128+probes),b=a.slice();
    const move=(note,touch=false,breath=2400)=>{
      const cue={note,breath,touch,velocity,articulation};
      voice.play(cue);assert.ok(writer.send(cue));reader.drain(buffered);
    };
    function play(count){
      let peak=0,pressure=Infinity,contact=0;
      const audio=new Float32Array(count*128);
      for(let i=0;i<count;i++){
        voice.render(a,128);buffered.render(b,128);
        assert.deepEqual(a,b);
        assert.ok(a[128+tipPeak]>=a[128+width+274]);
        const samples=a[128+tipPeak+1];
        assert.ok(Number.isInteger(samples) && samples>=0 && samples<=128);
        assert.equal(samples>0,a[128+tipPeak]>0);
        contact+=samples;
        peak=Math.max(peak,a[128+tipPeak]);
        pressure=Math.min(pressure,a[128]);
        audio.set(a.subarray(0,128),128*i);
      }
      return {peak,pressure,audio,contact};
    }
    move(5);play(65);
    move(6);
    const joined=play(65);
    assert.ok(joined.pressure>2000,"no breath between C sharp and D");
    assert.ok(Math.abs(strongest(joined.audio.subarray(3200))-587)<10);
    move(6,false,2500);
    assert.equal(play(15).peak,0,"a pressure change never retongues");
    move(6,true,2500);
    const repeat=play(56);
    assert.ok(repeat.peak>.001 && repeat.pressure>2000);
    if(ending!==articulation){
      articulation=ending;
      move(6,false,2500);
      assert.equal(play(20).peak,0,"changing the ending cannot add another onset");
    }
    move(-1);
    const stop=play(36);
    assert.ok(stop.pressure<1);
    return {attack:joined.peak,repeat:repeat.peak,stop:stop.peak,contact:joined.contact};
  }
  const slur=phrase("legato",.5),soft=phrase("portato",.15),firm=phrase("portato",.85);
  const short=phrase("staccato",.5);
  assert.equal(slur.attack,0);
  assert.ok(soft.contact>0 && firm.contact>0 && short.contact>Math.max(soft.contact,firm.contact));
  assert.ok(soft.attack>.001 && soft.attack<firm.attack && firm.attack<short.attack);
  assert.ok(soft.repeat<firm.repeat && firm.repeat<short.repeat);
  assert.equal(slur.stop,0);assert.equal(soft.stop,0);assert.equal(firm.stop,0);
  assert.ok(short.stop>.05,"the tongue returns to damp the release");
  assert.equal(phrase("staccato",.5,"legato").stop,0);
  assert.ok(phrase("legato",.5,"staccato").stop>.05);
});

async function scene(t){
  // Load the real scene through the same raw geometry imports as the page.
  const {createServer}=await import("vite");
  const server=await createServer({root:import.meta.dirname+"/..",configFile:false,appType:"custom",
    server:{middlewareMode:true,hmr:false,ws:false,watch:null},optimizeDeps:{noDiscovery:true}});
  t.after(()=>server.close());
  const {readGeometry}=await server.ssrLoadModule("/src/clarinet/engine.ts");
  const api=new WebAssembly.Instance(wasm,{}).exports;
  api.wind_init(warm,.5);
  return {server,p:readGeometry(api,warm)};
}

test("G3 · fingertips clear the moving front rings and reach the wire under load",async t=>{
  const {server,p}=await scene(t);
  const {instrument:body}=await server.ssrLoadModule("/src/clarinet/instrument.ts");
  const {performer}=await server.ssrLoadModule("/src/clarinet/toscaGrip.ts");
  const model=body(p),draw=performer(model,p),skin=model.group.getObjectByName("Hand skin");
  const voice=make(),block=new Float32Array(128+probes),row=block.subarray(128);
  const player=row.subarray(width),q=new Vector3(),loaded=new Set();
  let raised=false,shared=false;
  // G4 releases the entire bridge. D5 lifts only the right ring finger.
  for(const note of ["D3","G4","A4","D5","D3"]){
    voice.play({note:notes.findIndex(n=>n.concert===note),breath:2400});
    for(let i=0;i<36;i++){
      voice.render(block,128);
      model.apply(row,"keys",6);
      for(const mode of [1,2]){
        draw(row,"keys",mode,"full");
        for(const [digit,id] of [[1,16],[2,14],[4,8],[5,6],[6,5]]){
          const pad=model.group.getObjectByName("Ring cushion "+digit);
          assert.equal(pad.visible,mode===2);
          const pos=(mode===1?skin:pad).geometry.attributes.position;
          const {center,axis}=ringFace(model.touches.get(id)),wire=p.holes[id-1].radius*1000+1.35;
          let gap=Infinity;
          for(let j=0;j<pos.count;j++){
            if(Math.abs(pos.getX(j)-center.x)>wire+2)continue;
            q.fromBufferAttribute(pos,j).sub(center);
            const h=q.dot(axis),r=Math.sqrt(Math.max(0,q.lengthSq()-h*h));
            gap=Math.min(gap,Math.hypot(r-wire,h)-1.04);
          }
          assert.ok(gap>-.001,`${note} hole ${id} wire crossed by ${-gap} mm`);
          if(player[12*digit+1]>.03){
            loaded.add(id);
            assert.ok(gap<.2,`${note} hole ${id} loaded across ${gap} mm`);
          }
          if(id===5 && player[205]>.005){
            const rise=center.distanceTo(model.centers[4])-1.5;
            raised ||= rise>1;
            shared ||= rise<.01 && gap>1;
          }
        }
      }
    }
  }
  assert.equal(loaded.size,5);
  assert.ok(raised && shared,"finger can lift with the ring or leave it held down by the bridge");
});

test("G3 · partial seals keep the open sectors on the bell side in skin and exposed pulp",async t=>{
  const {server,p}=await scene(t);
  const {instrument:body}=await server.ssrLoadModule("/src/clarinet/instrument.ts");
  const {performer}=await server.ssrLoadModule("/src/clarinet/toscaGrip.ts");
  const model=body(p),draw=performer(model,p),q=new Vector3();
  const voice=make(),block=new Float32Array(128+probes),row=block.subarray(128);
  voice.play({grip:.13});voice.play({note:2,breath:2400});
  const seen=new Set();
  for(let i=0;i<30;i++){
    voice.render(block,128);
    model.apply(row,"keys",6);
    // Opposite hands, a bridged ring and the bare left ring-finger hole.
    for(const [digit,id] of [[1,16],[3,11],[6,5]]){
      const k=perimeter+digit*24;
      if(seen.has(id)||row[k+2]<.00017||row[k+14]>1e-14)continue;
      const center=model.centers[id-1],n=center.clone().setX(0).normalize();
      const rim=p.holes[id-1].radius*1000+(id===11?0:1.35);
      for(const mode of [1,2]){
        draw(row,"keys",mode,"full");
        const pos=model.group.getObjectByName(mode===1?"Hand skin":"Ring cushion "+digit).geometry.attributes.position;
        let open=Infinity,shut=Infinity;
        for(let j=0;j<pos.count;j++){
          q.fromBufferAttribute(pos,j).sub(center);
          const z=q.dot(n),r=Math.hypot(q.x,q.z*n.y-q.y*n.z);
          if(z< -1||Math.abs(r-rim)>1.2)continue;
          const gap=z-(id===11?-.12:2.54);
          if(q.x>.6*r)open=Math.min(open,gap);
          if(q.x<-.6*r)shut=Math.min(shut,gap);
        }
        assert.ok(open<.5 && open>shut+.045 && shut>=-.001,
          `hole ${id}, mode ${mode}, bell / barrel gaps ${open}, ${shut} mm`);
      }
      seen.add(id);
    }
  }
  assert.deepEqual(seen,new Set([16,11,5]));
});

test("G3 · the bite stays seated as the jaw pivots and lip corners open",async t=>{
  const {server,p}=await scene(t);
  const {airwayAnatomy,reedBack}=await server.ssrLoadModule("/src/clarinet/airwayAnatomy.ts");
  const {beakHeight}=await server.ssrLoadModule("/src/clarinet/instrument.ts");
  const group=new Group(),draw=airwayAnatomy(group,0,p);
  const voice=make(),block=new Float32Array(128+probes),row=block.subarray(128);
  const min=(name,f)=>{
    const mesh=group.getObjectByName(name),pos=mesh.geometry.attributes.position,q=new Vector3();
    let value=Infinity;
    for(let i=0;i<pos.count;i++){
      q.fromBufferAttribute(pos,i).applyMatrix4(mesh.matrixWorld);
      value=Math.min(value,f(q.x,q.y,q.z));
    }
    return value;
  };
  voice.play({note:2,breath:2400});
  for(const lipTrim of [-30,30]){
    voice.play({lipTrim});
    for(let i=0;i<40;i++)voice.render(block,128);
    for(const intake of [0,.003,0]){
      row[row.length-3]=intake;draw(row,false);group.updateMatrixWorld(true);
      const hinge=new Vector3(9-1000*adult.mandible_lever_m,-22,0);
      const mandible=group.getObjectByName("Mandible");
      assert.ok(mandible.localToWorld(hinge.clone()).distanceTo(hinge)<1e-6);
      assert.equal(mandible.rotation.z,row[oral+1]);
      for(let j=0;j<2;j++){
        assert.ok(row[oral+6+j]>0,"the lip bears on its incisor");
        assert.ok(Math.abs(row[oral+2+j]-505.5*row[oral+4+j])<1e-6,"normal lip compliance");
      }
      // Outside the beak radius the lips meet one another.
      for(const name of ["Upper incisor","Upper lip"]){
        const clearance=min(name,(x,y,z)=>Math.abs(z)<=6.7+6.4*x/43?y-beakHeight(p,x,z):Infinity);
        assert.ok(Math.abs(clearance)<.001,`${name} clearance ${clearance} mm`);
      }
      assert.ok(Math.abs(min("Rolled lip",(x,y,z)=>Math.abs(z)<6?reedBack(row,p,x,z)-y:Infinity))<.001);
      const side=sign=>(x,y,z)=>z < -14 && x>13 && x<17?sign*y:Infinity;
      const gap=min("Upper lip",side(1))+min("Rolled lip",side(-1));
      assert.ok(intake?gap>4 && gap<=5:Math.abs(gap)<.001,`corner gap ${gap} mm`);
    }
  }
  voice.play({note:2,touch:true,velocity:.8,articulation:"staccato",breath:2400});
  let touching=false,released=false;
  for(let i=0;i<46;i++){
    voice.render(block,128);
    if(touching && row[oral]<.001)continue;
    draw(row,false);group.updateMatrixWorld(true);
    const gap=min("Tongue",(x,y,z)=>x>=0 && Math.abs(z)<=1.1?reedBack(row,p,x)-y:Infinity);
    assert.ok(Math.abs(gap-1000*row[oral])<.001,`tongue gap ${gap} mm vs ${1000*row[oral]}`);
    if(row[width+274]>0)touching=true;
    if(touching && row[oral]>.001){released=true;break;}
  }
  assert.ok(touching && released,"the tongue meets the blade and withdraws again");
});

for(const fine of [false,true])test("G3 · thumb seats independently on hole 18 and the register key · "+(fine?"desktop":"touch"),()=>{
  const {group,skin,pose}=handFixture(fine);
  const voice=make(),block=new Float32Array(128+probes);
  const row=block.subarray(128),player=row.subarray(width);
  const hole=new Vector3(149.3,-1.27131,-18.18061),out=hole.clone().setX(0).normalize();
  const q=new Vector3(),pos=group.children[0].geometry.attributes.position;
  const arm=new Group(),x=new Vector3(1,0,0),angle=3.21140575;
  arm.position.set(hole.x,20*Math.sin(2.55),20*Math.cos(2.55));
  const point=hole.clone().addScaledVector(out,1.5).sub(arm.position).applyAxisAngle(x,angle);
  const turn=z=>Math.asin(z/point.length());
  let previous;
  for(const [note,seal,vent] of [["D3",true,false],["G#4",false,true],["A4",true,true],["E4",false,false]]){
    voice.play({note:notes.findIndex(n=>n.concert===note),breath:2400});
    let touch,button;
    for(let i=0;i<40;i++){
      voice.render(block,128);
      button=registerTouch(0,row[189]);
      arm.rotation.x=-angle+turn(point.z+3.9*row[183])-turn(point.z);
      const face=ringFace({arm,point});
      touch=thumbRoll(hole,button,3.9,player,face);
      touch.columns=row.subarray(perimeter,perimeter+24);
      if(previous)assert.ok(previous.distanceTo(touch.center)<2,"thumb jumped in a single 128-frame block");
      previous=touch.center;
      if(i<16){
        pose(false,undefined,touch).forEach(skin.hand);skin.update(true);
        // The high edge moves farther than the centre as the ring opens.
        for(let j=0;j<pos.count;j++){
          q.fromBufferAttribute(pos,j).sub(face.center);
          const z=q.dot(face.axis),r=Math.sqrt(Math.max(0,q.lengthSq()-z*z));
          assert.ok((r-5.25)**2+z*z>1.039**2,"thumb crossed the moving wire");
        }
      }
    }
    assert.equal(player[1]>.5,seal);
    assert.equal(player[109]>.5,vent);
    const palms=pose(false,undefined,touch);
    assert.ok(palms[0].digits[4].bones[3].distanceTo(touch.center)<.001);
    palms.forEach(skin.hand);skin.update(true);
    // Inspect final subdivided skin against the closed crest plane and
    // elliptical key. An unloaded surface must retain its free gap.
    let ring=Infinity,key=Infinity;
    for(let j=0;j<pos.count;j++){
      q.fromBufferAttribute(pos,j).sub(hole);
      const h=q.dot(out);
      if(h>0 && q.lengthSq()-h*h<3.9**2)ring=Math.min(ring,h-2.54);
      q.fromBufferAttribute(pos,j).sub(button);
      const r2=(q.x/5)**2+((q.y*out.z-q.z*out.y)/4.1)**2;
      if(r2<=1)key=Math.min(key,q.dot(out)-2.2*Math.sqrt(1-r2));
    }
    assert.ok(Math.abs(ring-player[145]*1000)<.1,`${note} hole gap ${ring} mm`);
    assert.ok(Math.abs(key-player[235]*1000)<.2,`${note} button gap ${key} mm`);
  }
});

test("G3 · index rolls reach both flanks without jumping across the linkage",()=>{
  const voice=make(),block=new Float32Array(128+probes);
  const row=block.subarray(128),lifts=row.subarray(166,190),player=row.subarray(width);
  const previous=[0,0],loaded=new Set();
  let overlap=false;
  for(const concert of ["A4","F#4","G4","G#4","A4","D4","E4"]){
    voice.play({note:notes.findIndex(n=>n.concert===concert),breath:2400});
    for(let frame=0;frame<40;frame++){
      voice.render(block,128);
      for(const [i,bank] of indexBanks.entries()){
        const {shift,minus,plus}=indexRoll(bank,player,lifts);
        const k=bank.roll*12,key=player[k+8];
        assert.ok(Math.abs(shift-previous[i])<2.2,"one quantum cannot skip a whole key stroke");
        previous[i]=shift;
        if(player[k+1]>.03 && player[bank.digit*12+1]>.03)overlap=true;
        if(frame!==39 || player[k+1]<.5)continue;
        const clearance=key===bank.minus?minus:plus;
        const squeeze=(player[k+6]+player[k+7])*1000;
        assert.ok(Math.abs(radii[0]-clearance-squeeze)<.01,"side squeeze follows the active key");
        assert.ok((key===bank.minus?plus:minus)>radii[0]);
        loaded.add(key);
      }
    }
  }
  assert.ok(overlap,"the ring and side lever can both carry force during a roll");
  assert.deepEqual(loaded,new Set([12,17,20,21]));
});

test("G5 · ordered gestures cross the shared bank without dropping a release",()=>{
  const memory=new SharedArrayBuffer(8192),producer=gestures(memory),consumer=gestures(memory);
  const live=make(),direct=make(),a=page.slice(),b=page.slice();
  for(let i=0;i<24;i++){
    const moves=[{grip:.75},{lipTrim:-1.5},{waver:true},{note:2,breath:2400,touch:true},
      {waver:false},{note:-1,breath:2400,touch:false}];
    for(const move of moves){assert.ok(producer.send(move));direct.play(move);}
    consumer.drain(live);
    live.render(a.buffer);direct.render(b.buffer);
    assert.deepEqual(a,b);
  }
  for(let i=0;i<65;i++)live.render(a.buffer);
  assert.ok(!live.active());
});

test("G3/G5 · graded vibrato and key-up speed reach the same player on both audio paths",()=>{
  const memory=new SharedArrayBuffer(8192),producer=gestures(memory),consumer=gestures(memory);
  const direct=make(),buffered=make(),quick=make(),a=page.slice(),b=page.slice(),c=page.slice();
  for(let i=0;i<35;i++){
    if(i===0||i===25){
      const moves=i?[{note:-1,breath:2400,touch:false,release:.25}]
        :[{waver:.4},{note:2,breath:2400,touch:false}];
      for(const move of moves){
        direct.play(move);assert.ok(producer.send(move));
        quick.play(i?{...move,release:1}:move);
      }
      consumer.drain(buffered);
    }
    direct.render(a);buffered.render(b);quick.render(c);
    assert.deepEqual(a,b);
    if(i<25)assert.deepEqual(a,c);
    if(i===29)assert.ok(direct.active() && quick.active() && a[512+width+268]>c[512+width+268],
      "the slower release still supplies more mean flow after twenty quanta");
  }
});

test("G3/G5 · buffered playback retains the actual approach, compression and release at 375 Hz",()=>{
  const a=make(),b=make(),history=new MotionCapture(width);
  const block=new Float32Array(256+probes),batch=new Float32Array(1024+4*probes);
  let first=0,peak=0,moving=0,contact=0,previous,air,start,early;
  for(let i=0;i<36;i++){
    if(i===0||i===16)for(const voice of [a,b])voice.play({note:i?0:2,breath:2400});
    a.render(batch,512,true);
    for(let j=0;j<4;j++){
      b.render(block,128,true);
      const pose=batch.slice(1024+j*probes,1024+(j+1)*probes);
      assert.deepEqual(pose,block.subarray(256));
      assert.ok(pose[reedTravel]<=pose[2] && pose[2]<=pose[reedTravel+1]);
      if(i===13)assert.ok(pose[reedTravel+1]-pose[reedTravel]>1e-4,"the reed swings between poses");
      const t=(4*i+j+1)*128/rate;
      pose[probes-4]=t;
      history.push(pose);
      if(!early && history.ready)early=history.snapshot();
      if(i===0 && j===0)start=pose;
      if((i===4 || i===20) && j===0){
        const before=i===4?start:history.at(t-.05);
        const travel=history.crossing(before,pose);
        const gap=width+155; // left index free clearance, after tissue unloading
        assert.ok(Math.abs(before[gap]-pose[gap])>.005);
        assert.ok(travel[gap]>.001 && travel[gap]<.005);
        assert.equal(history.at(travel.at(-4)),travel,"show a real intermediate pose");
        assert.equal(history.crossing(previous,pose),pose,"keep small movements on time");
      }
      if(previous)assert.equal(history.at(t-.0001),previous);
      const x=pose[width+12];
      if(i<10 && previous){
        const d=Math.abs(x-previous[width+12]);
        assert.ok(d<.0016,"index jumped over an intermediate position");
        if(d>.0001)moving++;
      }
      if(!air)air=pose[width+267];
      if(pose[width+13]>0 && !first)first=t;
      assert.ok(Math.abs(pose[oral+8]+pose[oral+9]-pose[width+267])<1e-9);
      assert.ok(pose[oral+8]>0 && pose[oral+9]>0 && pose[oral+10]>pose[0]);
      assert.ok(pose[oral]>=0 && pose[width+274]>=0);
      if(pose[width+274]>0){
        assert.equal(pose[oral],0,"the tip has reached the moving reed");
        contact++;
      }
      peak=Math.max(peak,pose[width+13]);
      previous=pose;
    }
  }
  assert.ok(first>.020 && first<.05 && moving>=10 && peak>.5);
  assert.equal(history.crossing(start,previous),previous,"no backlog after a stalled display");
  assert.ok(contact>0 && previous[width+274]===0 && previous[width+267]<air);
  const spent=previous[width+267];
  assert.ok(previous[width+271]<.1 && previous[width+268]>0);
  b.play({note:-1,breath:2400,touch:false});
  for(let i=0;i<180;i++)b.render(block,128,true);
  assert.ok(block[256+width+267]>spent && block[256+width+267]<=air);
  assert.ok(block[256+width+271]>previous[width+271]);
  assert.ok(!b.active() && b.needsRender(),"quiet recovery outlasts the audible release");
  for(let i=0;i<750 && b.needsRender();i++)b.render(block,128,true);
  assert.ok(!b.needsRender() && block[256+width+267]>=.004999 && block[256+width+267]<=air);
  assert.ok(early.length>=54 && !history.recording,"first touch keeps its follow-through");
  assert.ok(early.at(-1).at(-4)<.2,"later strokes do not move the replay window");
  const clip=history.snapshot();
  assert.ok(clip.length>60);
  for(let i=1;i<clip.length;i++)assert.ok(Math.abs(clip[i].at(-4)-clip[i-1].at(-4)-128/rate)<1e-6);
});

test("G3/G5 · only the two microphones hear the intake between Gs",()=>{
  const full=liveScore(240),breaths=full.filter(e=>e.inhale);
  assert.equal(breaths.length,5);
  for(const e of breaths){
    assert.equal(full.findLast(ev=>ev.at===e.at),e);
    assert.ok(full.filter(v=>v.at>=e.at&&v.at<e.at+e.inhale).every(v=>!v.p&&!v.q));
    assert.ok(full.some(v=>v.at===e.at+e.inhale && v.q>0));
  }
  const from=rate*17,events=full.filter(e=>e.at>=from).map(e=>({...e,at:e.at-from}));
  const player=enabled=>{
    const voice=instrument({wasm,flags:warm,notes,seats:Object.fromEntries(seats),support,
      events:enabled?events:events.map(e=>({...e,inhale:0})),total:frames-from});
    voice.play({perform:1});
    return voice;
  };
  const a=player(true),b=player(false);
  const block=new Float32Array(256+probes),batch=new Float32Array(1024+probes);
  const heard=[false,false];
  const intake=events.find(e=>e.inhale);
  let drawn=0;
  for(let j=0;j<rate;j+=512){
    b.render(batch,512,true);
    for(let k=0;k<512;k+=128){
      a.render(block,128,true);
      drawn+=block.at(-3)*128/rate;
      for(let ch=0;ch<2;ch++)for(let i=0;i<128;i++){
        if(block[ch*128+i]!==batch[ch*512+k+i]){
          const t=j+k+i;
          assert.ok(t>=intake.at && t<intake.at+intake.inhale+rate*.032);
          heard[ch]=true;
        }
      }
    }
    // The lungs recover, but every original acoustic, hand and jaw
    // coordinate, and the tongue kinematics, must agree exactly.
    assert.deepEqual(block.subarray(256,256+width+267),batch.subarray(1024,1024+width+267));
    assert.deepEqual(block.subarray(256+width+272,256+oral+8),batch.subarray(1024+width+272,1024+oral+8));
    assert.deepEqual(block.subarray(256+tipPeak,-3),batch.subarray(1024+tipPeak,-3));
  }
  assert.deepEqual(heard,[true,true]);
  assert.ok(drawn>0 && drawn<0.001);
  assert.ok(block[256+width+267]>batch[1024+width+267]);
  for(const lung of [oral+8,oral+9])assert.ok(block[256+lung]>batch[1024+lung]);
  a.play({perform:2});
  for(let j=0;j<intake.at+intake.inhale/2;j+=128)a.render(block,128,true);
  assert.ok(block.at(-3)>0);
  a.play({note:0,breath:2400});
  a.render(block,128,true);
  assert.equal(block.at(-3),0);
  assert.ok(!a.performing());
});
const hz=[370,392,440,466,494,554,587,659,698,740,784,880];

// G2. Search across registers, including the very first part of the sound.
// No score data or frequencies are passed to the engine.
function strongest(x){
  let best=0,peak=0;
  for(let f=140;f<=980;f+=4){
    const c=2*Math.cos(2*Math.PI*f/rate);
    let a=0,b=0;
    for(let i=0;i<x.length;i++){
      const t=x[i]*(1-Math.cos(2*Math.PI*i/x.length))+c*a-b;
      b=a;a=t;
    }
    const power=a*a+b*b-c*a*b;
    if(power>peak){peak=power;best=f;}
  }
  return best;
}
test("G3/G5 · breath messages preserve the voicing of a sustained register leap",()=>{
  const a=make(),b=make(),x=new Float32Array(128+probes),y=x.slice();
  const note=concert=>notes.findIndex(n=>n.concert===concert);
  const advance=n=>{for(let i=0;i<n;i++){a.render(x,128);b.render(y,128);}};
  for(const pitch of ["D3","D5"]){
    for(const v of [a,b])v.play({note:note(pitch),breath:2400});
    advance(110);
  }
  b.play({note:note("D5"),breath:2400});
  advance(62);
  assert.deepEqual(y,x,"same effort must be inaudible");
  b.play({note:note("D5"),breath:2500});
  advance(62);
  assert.ok(y[128]>x[128]);
  assert.equal(y[128+240],x[128+240],"tract shape");
});

test("G2 · each live fingering speaks from rest and through a connected scale",()=>{
  for(const slur of [false,true]){
    let voice=make();
    for(const [note,target] of hz.entries()){
      if(!slur)voice=make();
      voice.play({note,breath:2400});
      const samples=new Float32Array(512*30);
      for(let i=0;i<samples.length;i+=512){
        assert.equal(voice.render(page.buffer),false);
        samples.set(page.subarray(0,512),i);
      }
      assert.ok(samples.every(s=>Math.abs(s)<1));
      for(const x of [samples.subarray(1300,5000),samples.subarray(5300)]){
        const measured=strongest(x);
        assert.ok(Math.abs(measured-target)<10,notes[note].concert+" sounded at "+measured);
      }
    }
    voice.play({note:-1});
    let count=0;
    while(voice.active() && count++<50)voice.render(page.buffer);
    assert.ok(!voice.active());
    assert.ok(page.subarray(0,512).every(x=>Math.abs(x)<1e-5));
  }
});

test("G2 · D3 to B♭5 and register jumps through the live two-mic path",()=>{
  const voice=make(),room=voice.room();
  const chart=new WebAssembly.Instance(wasm,{}).exports;
  assert.ok(chart.wind_init(warm,.5));
  assert.ok(room.length>2*rate/10 && room.every(Number.isFinite));
  assert.notDeepEqual(room.subarray(0,room.length/2),room.subarray(room.length/2));
  const block=new Float32Array(2*256+probes),audio=new Float32Array(256*36);
  const pitches="C C# D D# E F F# G G# A A# B".split(" ");
  let previous="rest";
  for(const midi of [...Array.from({length:33},(_,i)=>50+i),57,79,59,73,62,73,69,81,50]){
    const concert=pitches[midi%12]+(Math.floor(midi/12)-1);
    const note=notes.findIndex(n=>n.concert===concert);
    assert.ok(note>=0,concert);
    voice.play({note,breath:3000});
    for(let i=0;i<audio.length;i+=256){
      assert.equal(voice.render(block.buffer,256,true),false);
      audio.set(block.subarray(0,256),i);
    }
    assert.ok(block.every(Number.isFinite));
    assert.ok(block.subarray(256,512).some(s=>s!==0));
    // All 24 mechanisms must actually reach the requested fingering.
    const {index,vent}=notes[note];
    const mask=chart.wind_fingering(index)|(vent?1<<(vent-1):0);
    for(let i=0;i<24;i++)assert.ok(Math.abs(block[512+166+i]-((mask>>i)&1))<1e-5,
      concert+" did not seat or lift hole "+(i+1));
    const hz=strongest(audio.subarray(4800));
    assert.ok(Math.abs(hz-440*2**((midi-69)/12))<12,previous+" → "+concert+" sounded at "+hz);
    previous=concert;
  }
});

test("G2 · a leap from the low register settles on the pitch of the same key from rest",()=>{
  const at=concert=>notes.findIndex(n=>n.concert===concert),block=new Float32Array(128+probes);
  const sound=(voice,blocks)=>{
    const out=new Float32Array(128*blocks);
    for(let i=0;i<out.length;i+=128){voice.render(block,128);out.set(block.subarray(0,128),i);}
    return out;
  };
  for(const [low,top,breath,hold] of [["D3","F5",2100,45],["G#3","G#5",2400,130],["A3","A5",3000,375],["D4","A#5",2700,45]]){
    const rest=make(),leap=make();
    rest.play({note:at(top),breath});
    const pitch=strongest(sound(rest,190).subarray(-9600));
    leap.play({note:at(low),breath});sound(leap,hold);
    leap.play({note:at(top),breath});
    const measured=strongest(sound(leap,112).subarray(-9600));
    assert.ok(Math.abs(measured-pitch)<5,`${low} to ${top}: ${measured} Hz, ${pitch} from rest`);
  }
});

test("G3 · thumb rolls, compression and loss of seal under reduced effort",()=>{
  const voice=make(),frame=new Float32Array(128+probes);
  const row=frame.subarray(128),hand=row.subarray(width);
  const play=n=>{for(let i=0;i<n;i++)voice.render(frame,128);};
  voice.play({note:2,breath:2400}); // A4, all closed except the register vent
  play(1);
  assert.equal(hand[1],0);
  assert.equal(row[183],1);
  play(1);
  // The old thumb was already half way through a stroke in 5.3 ms.
  // Recruitment now precedes the crossing, followed by actual loading.
  assert.ok(row[183]===1 && row[189]===0 && hand[1]===0);
  play(6);
  assert.ok(row[183]>0 && row[183]<1 && row[189]>0 && row[189]<1);
  assert.notEqual(row[183],row[166]);
  play(20);
  assert.equal(row[183],0);
  assert.equal(row[189],1);
  assert.ok(hand[9*12+1]>0 && hand[1]>.3 && hand[1]<2);
  assert.ok(hand[2]>hand[1] && hand[6]>0 && hand[7]>hand[6]);
  assert.ok(Math.abs(hand[0]-hand[6]-hand[7])<1e-6);
  const rim=hand.subarray(146,154);
  assert.ok(hand[144]>0 && hand[145]===0);
  assert.ok(Math.abs(rim.reduce((s,x)=>s+x,0)-hand[1])<1e-6);
  assert.ok(rim[4]>rim[0] && rim[0]>0);
  assert.ok(row[422]>0 && row[423]>.0004 && row[423]<.00065);
  voice.play({grip:0});
  play(30);
  assert.equal(hand[1],0);
  assert.equal(hand[7],0);
  assert.ok(hand[144]===0 && hand[145]>0 && rim.every(f=>f===0));
  assert.ok(row[183]>0 && row[166]===1 && row[189]===0);
  voice.play({grip:.75});
  play(30);
  assert.ok(row[183]===0 && row[166]===0 && row[189]===1);
  const normal=row[422];
  voice.play({lipTrim:30});
  play(43);
  assert.ok(row[423]>.00047 && row[422]<normal);
  voice.play({lipTrim:-30});
  play(43);
  assert.ok(row[423]<.00043 && row[422]>normal);
  assert.ok(row[183]===0 && row[166]===0 && row[189]===1);
});

test("G3 · the duplicate paddles carry a slur across the low keys on one breath",()=>{
  for(const run of [["A4","B4","C#5"],["A4","A#4","B4","C#5"]]){
    const voice=make(),frame=new Float32Array(128+probes),row=frame.subarray(128);
    for(const [i,pitch] of run.entries()){
      voice.play({note:notes.findIndex(n=>n.concert===pitch),breath:2400,articulation:"legato"});
      const id={A4:1,"A#4":3,B4:2,"C#5":4}[pitch];
      const active=width+12*(i%2?7:8),free=width+12*(i%2?8:7);
      for(let j=0;j<50;j++){
        voice.render(frame,128);
        if(i)assert.ok(row[0]>2300 && row[tipPeak]===0,"the tongue must not patch a hand transfer");
        // Both arms of the crow's foot drive F/C even in partial travel.
        assert.ok(row[168]<=row[166]+1e-6 && row[168]<=1-row[167]+1e-6);
      }
      assert.equal(row[active+8],id);
      assert.ok(row[active+1]>.1 && !row[free+1]);
      if(id<=2)assert.equal(row[168],0,"F/C seats without a second finger");
    }
  }
});

test("G3 · one little finger must unload and cross before pressing its next paddle",()=>{
  const voice=make(),frame=new Float32Array(128+probes);
  const little=frame.subarray(128+width+8*12);
  let previous=1;
  // The two simultaneous touches of B3 occupy both hands. The right
  // finger really has to travel even with the duplicate low levers.
  for(const [concert,id] of [["D3",1],["B3",7],["F#3",4],["B3",7],["D3",1]]){
    voice.play({note:notes.findIndex(n=>n.concert===concert),breath:2400});
    let crossed=false;
    // Allow an unload, a 24 ms lateral stroke and a fresh press.
    for(let i=0;i<45;i++){
      voice.render(frame,128);
      if(little[10]>0 && little[10]<1){
        assert.equal(little[9],previous);
        assert.equal(little[8],id);
        assert.equal(little[1],0);
        crossed=true;
      }
      if(previous!==id && i<10)assert.equal(little[8],previous);
    }
    assert.equal(crossed,previous!==id);
    assert.ok(little[8]===id && little[10]===1 && little[1]>0);
    previous=id;
  }
});

test("G3 · a free finger prepares each low lever before the other hand lets go",()=>{
  const api=new WebAssembly.Instance(wasm,{}).exports;
  assert.ok(api.wind_init(warm,.5));
  assert.equal(api.wind_reach(2,1),0,"no player yet");
  assert.ok(api.wind_player(.75));
  for(const [l,r] of [[1,1],[7,4],[4,10],[0,3],[1,0]])assert.equal(api.wind_reach(l,r),0);
  const events=liveScore(api.wind_release_frames(),api.wind_fingering);
  let poised=[2,1],ready=[0,0],held=[],changes=0;
  for(const [i,e] of events.entries()){
    if(events[i+1]?.at===e.at)continue;
    const mask=(api.wind_fingering(e.index)|(e.open??0))&~e.close;
    const next=[1,2,3,4,7,10].filter(k=>(mask^5)&(1<<(k-1)));
    if(next[0]<3 && next.includes(3))next.splice(next.indexOf(3),1);
    const prior=poised;
    if(e.reach){
      const targets=[e.reach&15,e.reach>>4];
      assert.ok(api.wind_reach(...targets));
      for(let side=0;side<2;side++)if(poised[side]!==targets[side]){
        assert.ok(!next.includes(targets[side]),"no instantaneous landing");
        assert.ok(ready[side]<=e.at,"no redirection mid-flight");
        ready[side]=e.at+66*48;
        changes++;
      }
      poised=targets;
    }
    for(const key of next){
      const side=poised.indexOf(key);
      assert.ok(side>=0 && ready[side]<=e.at);
      if(held.includes(key))assert.equal(side,prior.indexOf(key),"keep a loaded finger in place");
      else assert.ok(!held.includes(prior[side]),"alternate hands");
    }
    held=next;
  }
  assert.ok(changes>1 && api.wind_reach(0,0));
});

// A phrase beginning on a 25 ms knot inherits the planned places
// under the two little fingers. The tube and the hand start at rest.
function livePhrase(ms){
  const api=new WebAssembly.Instance(wasm,{}).exports;
  assert.ok(api.wind_init(warm,.5));
  const events=liveScore(api.wind_release_frames());
  const start=ms*48;
  const phrase=events.filter(e=>e.at>=start).map(e=>({...e,at:e.at-start}));
  phrase.findLast(e=>e.at===0).reach=events.findLast(e=>e.at<=start && e.reach).reach;
  const voice=instrument({wasm,flags:warm,notes,seats:Object.fromEntries(seats),support,
    events:phrase,total:frames-start});
  voice.play({perform:1});
  return voice;
}

test("G2 · the high A speaks through the right index roll and middle ring",()=>{
  const voice=livePhrase(21200),chunk=new Float32Array(128+probes);
  const hand=chunk.subarray(128+width),tone=new Float32Array(64*128);
  // Approach from G. The covered ring also closes the bridge, even
  // though the command leaves that outlet open.
  for(let i=0;i<345;i++)voice.render(chunk,128);
  for(let i=0;i<64;i++){
    voice.render(chunk,128);
    assert.ok(hand[5*12+1]>0 && hand[11*12+1]>0);
    assert.equal(chunk[128+166+5],0);
    assert.equal(chunk[128+166+8],0);
    assert.equal(chunk[128+166+11],1);
    tone.set(chunk.subarray(0,128),128*i);
  }
  assert.ok(Math.abs(strongest(tone)-880)<12);
});

test("G3 · live score crosses a block boundary, lands, yields and hands back to the player",()=>{
  const voice=livePhrase(2000);
  const chunk=new Float32Array(128+probes),hand=chunk.subarray(128+width);
  let peak=0,motion=0;
  for(let i=0;i<540;i++){
    assert.equal(voice.render(chunk,128),false);
    assert.equal(chunk.at(-2),128*(i+1));
    assert.equal(chunk.at(-1),1);
    peak=Math.max(peak,hand[13]);
    motion=Math.max(motion,Math.abs(hand[265]));
    assert.ok(chunk.every(Number.isFinite));
  }
  assert.ok(peak>hand[13] && hand[13]>0 && motion>1e-6);
  assert.ok(chunk.subarray(0,128).some(x=>Math.abs(x)>.001));
  // G2 · two little fingers hold one quiet C sharp. Keep the side
  // vent open while the opposite hand seats F/C. Test the heard pitch.
  const tone=new Float32Array(64*128);
  for(let i=0;i<64;i++){
    voice.render(chunk,128);
    assert.ok(hand[85]>.1 && hand[97]>.1);
    assert.equal(chunk[128+168],0);
    assert.equal(chunk[128+169],1);
    tone.set(chunk.subarray(0,128),128*i);
  }
  assert.ok(Math.abs(strongest(tone)-554)<6);
  voice.play({note:2,breath:2400});
  for(let i=0;i<40;i++)voice.render(chunk,128);
  assert.equal(chunk.at(-2),-1);
  assert.equal(chunk[128+189],1);
  voice.play({perform:2});
  voice.render(chunk,128);
  assert.equal(chunk.at(-2),128);
  assert.equal(chunk.at(-1),2);
  voice.play({note:-1});
  for(let i=0;i<200 && voice.active();i++)voice.render(chunk,128);
  assert.ok(!voice.active() && hand[13]===0);
});

test("G3 · quicker alternation raises the free right fingers before the next landing",()=>{
  // Same held notes, pressure and grip. Compare the clearance of each
  // arriving fingertip over the previous inter-onset interval.
  const frame=new Float32Array(128+probes),hand=frame.subarray(128+width);
  function scale(ms){
    const v=make(),landings=[],loaded=[false,false,false];
    let previous=[0,0,0],tick=0;
    for(const [i,concert] of ["C4","A#3","A3","G3","F3"].entries()){
      v.play({note:notes.findIndex(n=>n.concert===concert),breath:2400});
      const heights=[0,0,0];
      const end=Math.round((i+1)*ms*rate/128000);
      for(;tick<end;tick++){
        v.render(frame,128);
        for(let j=0;j<3;j++){
          const k=(4+j)*12;
          heights[j]=Math.max(heights[j],-hand[k]);
          if(hand[k+1]>0 && !loaded[j] && i>0)landings.push(previous[j]);
          loaded[j]=hand[k+1]>0;
        }
      }
      previous=heights;
    }
    assert.equal(landings.length,3);
    return landings;
  }
  const slow=scale(441),mid=scale(250),quick=scale(150);
  for(let i=0;i<3;i++)assert.ok(slow[i]<mid[i] && mid[i]<quick[i]);
});

test("G3 · a quick tap speaks and buffered and direct synthesis are sample-identical",()=>{
  const a=make(),b=make(),chunk=new Float32Array(256+probes),stereo=new Float32Array(1024+probes);
  for(const voice of [a,b]){
    voice.play({note:0,breath:2400});
    voice.play({note:-1});
  }
  let peak=0;
  for(let k=0;k<52 && a.active();k++){
    a.render(stereo.buffer,512,true);
    for(let i=0;i<512;i+=128){
      b.render(chunk,128,true,i===384);
      assert.deepEqual(stereo.subarray(i,i+128),chunk.subarray(0,128));
      assert.deepEqual(stereo.subarray(512+i,640+i),chunk.subarray(128,256));
    }
    assert.deepEqual(stereo.subarray(1024),chunk.subarray(256));
    for(const value of stereo.subarray(0,512))peak=Math.max(peak,Math.abs(value));
  }
  assert.ok(peak>.005 && !a.active() && !b.active());
});
