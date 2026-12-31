// node apps/instrument-lab/tests/guitar-play.mjs assembly.json guitar.wasm
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Group,MeshStandardMaterial,Raycaster,Triangle,Vector3} from "three";
import {Guitar,STRIDE,FINGERS,HARMONICS,PIN,STOP,RATE,INTERVAL,SURFACE,TIP,STUDIO,HALL,SWEEP,COVER,PALM,PULL,SHIFT,instrument,order,plants,rests,liveAssembly,replayAssembly,cards,variants,baseName,onset,LIFT} from "../src/guitar-engine.js";
import {at,moment,solvePage,peakTouch,copyTraces,traceAt,contactHistory,PACKET,ROW_AT} from "../src/guitar-pages.js";
import {vibratingWire} from "../src/guitar-luthier.js";
import {bridgePower,wristLoads} from "../src/guitar-plots.js";
import {flexorTravel} from "../src/anatomy/wrist.js";
import {grasp,motion,pickingStudy} from "../src/guitar-technique.js";
import {movements} from "../src/guitar-movement.js";
import {fingerAt,rightAt} from "../src/guitar-gesture.js";
import {makeHands,playerArms} from "../src/guitar-hands.js";
import {articulate,contact,wireY,wireZ,neckBack,crownZ,spanAt} from "../src/guitar-posture.js";
import {Session} from "../src/guitar-session.js";
import {MidiPlayer} from "../src/guitar-midi.js";
import {decodeMidiExpression} from "../src/live/midiInput.ts";

const a=JSON.parse(readFileSync(process.argv[2]));
const module=new WebAssembly.Module(readFileSync(process.argv[3]));
const {digits}=a.player;

test("G2. The drawn seats and fret clearances agree with the six-string setup",()=>{
  for(const width of [a,a.ten]){
    for(const model of [width.wood,width.gold]){
      model.wires.forEach((w,i)=>{
        const underside=x=>wireZ(w,x,0)-500*w[7];
        assert.equal(w[0],.652);
        assert.equal(spanAt(12,w),.327);
        const octave=-327;
        const at12=underside(octave)-crownZ(octave);
        assert.ok(Math.abs(at12-(i<6?2.6-.12*i:2.6))<1e-6);
        if(!i)assert.ok(Math.abs(underside(0)-8)<1e-6);
        const [,seat]=width.insert.crest.find(([y])=>Math.abs(y-width.stations[i])<1e-9);
        assert.ok(Math.abs(1000*seat-underside(0))<1e-6);
      });
    }
  }
});

test("G5. Every live worklet receives the full concert card and the active hand geometry",()=>{
  for(const variant of variants){
    const model=instrument(a,variant),build=baseName(variant);
    const sent=structuredClone(liveAssembly(model,build));
    const live=new Session(module,sent,build);
    assert.deepEqual(cards(sent,build,true),cards(model,build,true),variant);
    assert.deepEqual(live.models,model.player.digits);
    assert.equal(live.plan.approach,model.player.approach);
    assert.deepEqual(live.wires,(build==="gold"?model.gold:model.wood).concert);
  }
});

function keyboard(variant){
  const model=instrument(a,variant),build=variant.replace("ten-","");
  const live=new Session(module,liveAssembly(model,build),build),commands=[],reports=[],attacks=[];
  const player=new MidiPlayer(model,build,e=>{
    commands.push(e);live.command(e);
  },s=>reports.push(s),()=>({depth:1.4,point:110}));
  const port=id=>{
    const device=player.attach(id,id);
    return {send:(...bytes)=>device.accept(decodeMidiExpression(Uint8Array.from(bytes)),0),reset:device.reset};
  };
  const advance=(n,inspect)=>live.render(n,(t,r,count)=>{
    if(inspect)inspect(t,r,count);
    for(let i=0;i<count;i++)for(let s=0;s<model.player.tuning.length;s++){
      if(r[i*STRIDE+31+10*s])attacks.push(model.player.tuning[s]+r[i*STRIDE+STOP+s]);
    }
  });
  return {live,commands,player,port,reports,attacks,advance};
}

test("G3/G5. A light touch selects a family of waves without fretting or changing the nail",()=>{
  const model=instrument(a,"ten-wood"),poseAt=movements(model);
  for(const [cc,n,note] of [[1,2,57],[43,3,64],[85,4,69]]){
    const {player,port,live,advance,attacks}=keyboard("ten-wood");
    port("foot").send(176,81,cc);
    port("keys").send(145,note,78);
    player.flush();
    const {s,partial}=player.voices[0];
    assert.equal(s,1);
    assert.equal(partial,n);
    const touch=live.queue.find(e=>e.op==="touch");
    const centre=model.wood.concert[s][0]*(1-1/n);
    assert.ok(Math.abs(touch.params[8]-centre)<1e-12);
    advance(touch.time);
    const free=new Guitar(module,model,"wood",true),held=new Guitar(module,model,"wood",true);
    free.seek(live.now,live.guitar.save());
    const attack=live.queue.find(e=>e.op==="pluck");
    free.solve(attack.time-live.now,()=>{});
    assert.ok(free.b.box_touch(s,0,...attack.params));
    advance(attack.time-live.now+1344);
    live.render(1,(t,row)=>{
      const section=live.guitar.section;
      const finger=poseAt({t,row,section,card:model.wood,manual:true,plan:live.plan,build:"wood"}).poses[2];
      assert.ok(finger.active&&finger.pressure>0);
      assert.ok(Math.abs(finger.target[0]+1000*centre)<.001);
      assert.equal(row[STOP+s],0);
    },(_,n,b)=>b.box_section(0));
    const start=live.now;
    held.seek(start,live.guitar.save());
    const sound=new Float32Array(14400);
    advance(sound.length,(t,row,count)=>{
      for(let j=0;j<count;j++)sound[t-start+j]=row[j*STRIDE+HALL];
    });
    assert.deepEqual(attacks,[45]);
    const ratio=bank=>{
      const energy=[0,0];
      bank.solve(live.now-bank.sample,(t,r,count)=>{
        if(bank===held)for(let j=0;j<count;j++)assert.equal(r[j*STRIDE+HALL],sound[t-start+j]);
        if(t<live.now-4200)return;
        assert.equal(r[STOP+s],0);
        assert.equal(r[FINGERS+2*TIP+11],0);
        for(let j=1;j<=12;j++)for(const k of [0,HARMONICS])
          energy[j%n?0:1]+=(j*bank.section[2*s*HARMONICS+k+j-1])**2;
      },()=>0);
      return energy[1]/energy[0];
    };
    const ringing=ratio(held);
    assert.ok(ringing>1&&ringing>4*ratio(free),"partial "+n+" dominates after lift");
    assert.deepEqual(held.save(),live.guitar.save());
  }
});

test("G3. Harmonic reach, early panic, repeated key and a return to normal stops",()=>{
  const {player,port,live,advance,attacks,reports}=keyboard("ten-wood");
  const {send,reset}=port("keys");
  send(176,81,42);
  send(144,61,98);
  assert.match(reports.at(-1),/harmonic keys/);
  const play=()=>{send(144,57,97);player.flush();};
  play();advance(83);reset();advance(8200);
  assert.deepEqual(attacks,[]);
  send(176,81,42);
  play();advance(5200);play();advance(10000);
  assert.deepEqual(attacks,[45,45]);
  send(176,121,0);
  send(144,65,75);player.flush();advance(15000);
  assert.equal(attacks.at(-1),65);
  assert.equal(live.node,null);
});

test("G3. MIDI release velocity unloads one finger while its neighbour holds",()=>{
  const lastContact=[];
  for(const velocity of [0,127]){
    const {player,port,live,advance,attacks}=keyboard("ten-wood");
    const keys=port("keys"),pedal=port("floor");
    keys.send(144,57,90);keys.send(144,60,82);player.flush();advance(9000);
    const {s,stop:[f,d]}=player.voices.find(v=>v.note===60);
    const other=player.voices.find(v=>v.note===57);
    assert.ok(f&&other.f);
    pedal.send(176,64,127);keys.send(128,60,velocity);advance(6000);
    assert.equal(live.digits[s],d);
    pedal.send(176,64,0);
    const start=live.now;
    let last=0,rising=0;
    advance(6600,(t,row,n)=>{
      for(let j=0;j<n;j++){
        const i=j*STRIDE,k=i+FINGERS+TIP*d;
        if(row[k+7]>0)last=t+j-start;
        if(row[k+11]===8)rising++;
        assert.equal(row[i+STOP+other.s],other.f);
      }
    });
    assert.ok(last>0&&rising>0);
    lastContact.push(last);
    assert.equal(live.digits[s],0);
    assert.equal(live.guitar.row[STOP+s],0);
    assert.equal(live.plan.change.to.targets[d],undefined);
    keys.send(144,60,82);player.flush();advance(11000);
    assert.deepEqual(attacks.sort(),[57,60,60]);
    keys.send(176,120,0);advance(6000);
    assert.ok(live.digits.every(d=>d===0));
    for(const wire of [s,other.s])assert.equal(live.guitar.row[STOP+wire],0);
  }
  assert.ok(lastContact[0]>lastContact[1]);
});

test("G3. Muting the ports mid-hammer releases both stops and the opposing thumb",()=>{
  const {live,player,port,advance,attacks}=keyboard("ten-wood"),keys=port("keys");
  keys.send(176,68,127);
  keys.send(144,60,82);player.flush();advance(9400);
  keys.send(144,62,90);player.flush();advance(110);
  assert.ok(live.anchor);
  keys.reset();live.command({hush:true},live.now+151);
  advance(15000);
  assert.deepEqual(attacks,[60]);
  assert.ok(!live.anchor&&live.digits.every(d=>!d));
  for(let i=0;i<5;i++)assert.equal(live.guitar.row[FINGERS+i*TIP+7],0);
  assert.equal(live.guitar.row[STOP+4],0);
});

test("G3. CC 68 returns a trill to the loaded finger, with just one nail release",()=>{
  for(const variant of ["wood","bridge","gold","ten-wood","ten-bridge","ten-gold"]){
    const {live,player,port,advance,attacks}=keyboard(variant);
    const {send}=port("keys");
    send(176,68,127);
    send(144,60,75);player.flush();advance(10000);
    const s=player.voices[0].s,lower=live.digits[s];
    assert.equal(s,4);
    const frets=[],touches=new Set();
    let together=0,draws=0;
    const state=new Array(5),pressure=new Array(5);
    function inspect(t,r,count){
      for(let j=0;j<count;j++){
        const k=j*STRIDE,h=r[k+STOP+s];
        if(h!==frets.at(-1))frets.push(h);
        let load=0;
        for(let d=1;d<=4;d++){
          const p=k+FINGERS+d*TIP;
          if(state[d]===4&&r[p+11]===5){
            // The first rolling sample still has zero motor travel.
            // A change of support law here used to drop a newton.
            assert.ok(Math.abs(pressure[d]-r[p+7])<.01,variant+" pressure step");
            draws++;
          }
          state[d]=r[p+11];pressure[d]=r[p+7];
          if(d!==lower&&r[p+7]>0)load+=r[p+7];
          if(d!==lower)touches.add(r[p+11]);
        }
        if(load>0&&r[k+FINGERS+lower*TIP+7]>0)together++;
      }
    }
    for(const velocity of [32,115]){
      send(144,62,velocity);player.flush();advance(7500,inspect);
      send(128,62,75);advance(7500,inspect);
      assert.equal(live.digits[s],lower);
    }
    send(128,60,90);advance(5000);
    assert.deepEqual(frets,[1,3,1,3,1],variant);
    assert.deepEqual(attacks,[60],variant);
    assert.equal(draws,2,variant);
    assert.ok(touches.has(3)&&touches.has(5)&&together>0,variant);
    assert.equal(player.voices.length,0);
  }
});

function hammerHistory(mode){
  // Retain identical motor commands at the join. Only the ringing
  // string and body distinguish an open E from a silent preparation.
  const {live,player,port,advance,attacks}=keyboard("ten-wood");
  const {send}=port("keys");
  send(176,68,127);
  send(144,64,92);player.flush();
  if(mode==="rest")live.queue=live.queue.filter(e=>e.op!=="pluck");
  const sound=new Float32Array(31200),frets=[];
  const play=n=>advance(n,(t,row,count)=>{
    for(let j=0;j<count;j++){
      sound[t+j]=row[j*STRIDE+STUDIO];
      const fret=row[j*STRIDE+STOP+5];
      if(fret!==frets.at(-1))frets.push(fret);
    }
  });
  play(9000);
  send(144,66,89);player.flush();
  const {onset}=live.plan.slur;
  play(onset-live.now);
  if(mode==="reset"||mode==="resume"){
    const fresh=new Session(module,instrument(a,"ten-wood"),"wood");
    if(mode==="resume")fresh.guitar.seek(onset,live.guitar.save());
    // The silent control has no stored motion. Give it the same time
    // origin as the other cases, including the reflected-path grid.
    else fresh.render(onset,(_,row,n)=>{
      for(let j=0;j<n;j++)assert.equal(row[j*STRIDE+STUDIO],0);
    });
    live.guitar=fresh.guitar;
  }

  play(10800);
  send(128,66,80);
  if(mode==="resume"){
    // Resume while the fingertip is still drawing the string sideways.
    play(live.plan.slur.onset+72-live.now);
    const fresh=new Session(module,instrument(a,"ten-wood"),"wood");
    fresh.guitar.seek(live.now,live.guitar.save());
    live.guitar=fresh.guitar;
  }
  play(sound.length-live.now);
  assert.deepEqual(frets,[0,2,0]);
  assert.deepEqual(attacks,mode==="rest"?[]:[64]);
  return {sound,onset};
}

test("G3/G5. A hammer and return retain the ringing E through exact continuation",()=>{
  const {sound,onset}=hammerHistory("ring");
  const rest=hammerHistory("rest").sound;
  const reset=hammerHistory("reset").sound;
  assert.deepEqual(sound,hammerHistory("resume").sound);
  // Compare well beyond a 20 ms splice. A crossfade onto a cold
  // hammer has no remaining history in this interval.
  const later=wave=>wave.subarray(onset+960,onset+9600);
  assert.deepEqual(later(reset),later(rest));
  const isolated=later(rest),carried=later(sound);
  const square=carried.reduce((sum,x,i)=>sum+(x-isolated[i])**2,0);
  assert.ok(square>1e-6*carried.length,"lost the incoming vibration");
});

test("G3. Legato respects key-up order, controller isolation and a panic between fingers",()=>{
  const {live,player,port,advance,attacks,commands}=keyboard("ten-wood");
  const key=port("keys"),pedal=port("floor");
  key.send(176,68,127);
  key.send(144,60,84);player.flush();advance(11000);
  key.send(144,62,86);key.send(128,60,38); // overlap inside the chord window
  advance(8000);
  assert.equal(live.guitar.row[STOP+4],3);
  pedal.send(176,64,127);key.send(128,62,24);
  assert.equal(player.voices.length,1);
  pedal.reset();advance(5000);
  assert.equal(player.voices.length,0);
  assert.deepEqual(attacks,[60]);
  key.send(144,60,77);player.flush();advance(9000);
  key.send(144,62,90);player.flush();
  const change=live.plan.slur;
  assert.ok(change.rising&&change.onset>live.now);
  key.send(176,120,0);advance(9000);
  assert.equal(live.plan.slur,null);
  assert.equal(live.queue.length,0);
  assert.equal(player.voices.length,0);
  key.send(176,121,0);
  const mark=commands.length;
  key.send(144,60,76);player.flush();advance(9000);
  key.send(144,62,55);player.flush();advance(9000);
  assert.ok(!commands.slice(mark).some(e=>e.join));
  assert.deepEqual(attacks.slice(-2),[60,62]);
});

test("G3. Pedalboard slurs and soft strokes cross ports, keyboard pedals stay local",()=>{
  const {player,port,commands,advance,attacks}=keyboard("ten-wood");
  const one=port("keys"),two=port("keys2"),pedal=port("pedals");
  two.send(144,38,88);player.flush();advance(6300);
  two.send(176,64,127);two.send(128,38,0);
  const normal=commands.find(e=>e.move).move.depth;
  pedal.send(176,67,127);pedal.send(176,68,127);
  one.send(145,60,88);player.flush();advance(7900);
  assert.ok(commands.findLast(e=>e.move).move.depth<normal);
  one.send(145,62,90);player.flush();advance(6600);
  assert.ok(commands.some(e=>e.join?.rising));
  assert.deepEqual(attacks,[38,60]);
  one.send(129,60,40);one.send(129,62,40);
  assert.deepEqual(player.voices.map(v=>v.note),[38]);
  two.send(176,64,0);assert.equal(player.voices.length,0);
});

test("G3/G5. A rest stroke catches the ringing neighbour after the nail escapes",()=>{
  const play=(cc,block)=>{
    const {live,port,player,advance,attacks,commands}=keyboard("ten-wood");
    const keys=port("keys"),foot=port("foot");
    keys.send(144,59,88);player.flush();advance(11022);
    foot.send(176,80,cc);keys.send(144,64,90);
    foot.send(176,121,0);player.flush(); // a pending attack keeps its gesture
    const move=commands.findLast(e=>e.move).move;
    assert.equal(move.rest?.s,cc>=64?4:undefined);
    let release=0,touch=0,peak=0,energy=0;
    const samples=[];
    for(let i=0;i<14500;i+=block)advance(Math.min(block,14500-i),(t,r,n)=>{
      for(let j=0;j<n;j++){
        const k=j*STRIDE,p=k+FINGERS+8*TIP;
        samples.push(r[k+HALL]);
        if(r[k+31+50])release=t+j;
        if(r[p+11]===9&&r[p+7]>0){
          touch||=t+j;
          peak=Math.max(peak,r[p+7]);
          assert.ok(r[k+22+40+2]>=r[p+7]-1e-6);
        }
        if(t+j>21000)energy+=r[k+22+40+7];
      }
    });
    assert.deepEqual(attacks,[59,64]);
    assert.ok(release>11022);
    if(cc>=64){
      assert.ok(touch>release&&peak>0);
      assert.equal(live.plan.fingers[3].off-live.plan.fingers[3].on,125*48);
    }else assert.equal(touch,0);
    keys.send(144,64,90);player.flush();
    assert.equal(commands.findLast(e=>e.move).move.rest,undefined);
    keys.reset();foot.reset();
    return {samples:Float32Array.from(samples),energy};
  };
  const free=play(63,109),rest=play(127,109);
  assert.ok(rest.energy<free.energy*.5);
  assert.deepEqual(play(127,14500),rest);
});

test("G3/G5. CC83 changes the free stroke and the resulting string load at fixed depth",()=>{
  const play=(value,block)=>{
    const {commands,player,port,advance,attacks}=keyboard("ten-wood");
    const pedal=port("floor"),keys=port("keys");
    pedal.send(176,83,value);
    keys.send(145,45,90);
    // Latch at note-on, before the chord aggregation window closes.
    pedal.send(176,83,0);
    player.flush();
    const {params}=commands.find(e=>e.move).move;
    let escape=0,load=0,thumb=0;
    const samples=[];
    for(let i=0;i<7200;i+=block)advance(Math.min(block,7200-i),(t,r,n)=>{
      for(let j=0;j<n;j++){
        const k=j*STRIDE;
        if(r[k+41])escape=t+j;
        load=Math.max(load,r[k+34]);
        if(r[k+34]>0){
          const sample=r.subarray(k,k+STRIDE);
          const {rows,total}=wristLoads(sample);
          assert.equal(rows[0][1],0);
          assert.equal(total,sample[FINGERS+5*TIP+3]);
          thumb=Math.max(thumb,total);
        }
        samples.push(r[k+HALL]);
      }
    });
    assert.deepEqual(attacks,[45]);
    assert.ok(escape&&load&&thumb);
    return {escape,load,depth:params[6],angle:params[7],samples};
  };
  const down=play(1,127),across=play(127,127);
  assert.equal(down.depth,across.depth);
  assert.equal(down.angle,17*Math.PI/180);
  assert.equal(across.angle,73*Math.PI/180);
  assert.notEqual(down.load,across.load);
  assert.notEqual(down.escape,across.escape);
  assert.notDeepEqual(down.samples,across.samples);
  assert.deepEqual(play(127,7200),across);
});

test("G3/G5. A moving CC83 pedal changes the next tremolo stroke and resets on unplug",()=>{
  const {player,port,commands}=keyboard("ten-wood");
  const pedal=port("floor"),keys=port("keys");
  keys.send(176,92,95);keys.send(145,64,88);player.flush();
  const cycle=()=>commands.findLast(e=>e.cycle).cycle.moves.map(m=>m.params[7]);
  const original=cycle();
  pedal.send(176,83,64);
  assert.deepEqual(cycle(),Array(3).fill(-Math.PI/4));
  pedal.reset();
  assert.deepEqual(cycle(),original);
  keys.reset();
});

test("G3/G5. Staccato brings the same thumb back after separation and drains the held A",()=>{
  const play=(cc,block)=>{
    const {live,port,player,advance,attacks}=keyboard("ten-wood");
    const keys=port("keys"),foot=port("foot");
    foot.send(176,82,cc);
    keys.send(145,45,90);foot.send(176,121,0);player.flush();
    let off=0,touch=0,energy=0;
    const samples=[];
    for(let i=0;i<19800;i+=block)advance(Math.min(block,19800-i),(t,r,n)=>{
      for(let j=0;j<n;j++){
        const k=j*STRIDE,p=k+FINGERS+5*TIP;
        samples.push(r[k+HALL]);
        if(r[k+41])off=t+j;
        if(r[p+11]===9&&r[p+7]>0){
          touch||=t+j;
          assert.ok(r[k+34]>=r[p+7]-1e-6);
        }
        if(t+j>17000)energy+=r[k+39];
      }
    });
    assert.deepEqual(attacks,[45]);
    assert.ok(off>0);
    if(cc>=64){
      const pad=live.plan.fingers[0];
      assert.equal(pad.s,1);
      assert.equal(pad.start-off,(cc===64?50:240)*48);
      assert.ok(touch>pad.on&&touch<pad.off);
    }else assert.equal(touch,0);
    return {samples:Float32Array.from(samples),energy};
  };
  const free=play(63,113),early=play(64,113),late=play(127,113);
  for(const take of [early,late]){
    assert.deepEqual(take.samples.slice(0,2400),free.samples.slice(0,2400));
    assert.ok(take.energy<free.energy*.5,[free.energy,take.energy].join(" / "));
  }
  assert.deepEqual(play(64,19800),early);
});

test("G3. A pending staccato yields to the next bass, key-up and unplug",()=>{
  for(const action of ["bass","up","unplug"]){
    const {live,port,player,advance,attacks}=keyboard("wood");
    const keys=port("keys");
    keys.send(176,82,127);keys.send(144,45,88);player.flush();
    advance(7800);
    assert.ok(live.queue.some(e=>e.op==="return"));
    if(action==="bass"){
      keys.send(176,82,0);keys.send(144,50,78);player.flush();
    }else if(action==="up")keys.send(128,45,40);
    else keys.reset();
    advance(18200,(t,r,n)=>{
      for(let j=0;j<n;j++)assert.notEqual(r[j*STRIDE+FINGERS+5*TIP+11],9,action);
    });
    assert.equal(attacks.at(-1),action==="bass"?50:45);
  }
});

test("G3. The thumb crosses from VII to VI and yields to the next attack or mute",()=>{
  const {live,advance,attacks}=keyboard("ten-gold"),{digits}=instrument(a,"ten-gold").player;
  const shape=grasp(digits,"Open",0,6,live.wires);
  const play=s=>live.command({shape,move:motion(digits,shape,s,110,1.4,0,1,live.wires,undefined,85)});
  play(6);advance(3200);
  const pad=live.plan.fingers[0];
  assert.equal(pad.s,0);assert.ok(pad.plant&&pad.on<live.now&&pad.off>live.now);
  play(0);
  assert.ok(live.queue.find(e=>e.op==="pluck").time>=pad.off);
  advance(5300);assert.equal(attacks.length,2);
  live.command({hush:true});advance(4000);
  assert.ok(!live.plan.fingers[0].plant);
  assert.equal(live.queue.length,0);
  assert.equal(attacks.length,2);
});

test("G3. Changing the D minor picking pattern moves the same fingers onto different strings",()=>{
  const ten=instrument(a,"ten-wood");
  for(const repeat of [false,true]){
    const live=new Session(module,liveAssembly(ten,"wood"),"wood");
    const shape=grasp(ten.player.digits,"Dm",0,0,live.wires);
    const cycle=pickingStudy(ten.player.digits,shape,110,1.4,live.wires,repeat);
    cycle.id=repeat?42:41;
    live.command({shape});
    live.command({move:cycle.moves[0]});
    live.command({cycle});
    const escapes=[];
    const until=end=>{
      while(live.now<end)live.render(Math.min(128,end-live.now),(t,row,n)=>{
        for(let j=0;j<n;j++)for(let s=0;s<10;s++){
          if(row[j*STRIDE+31+10*s])escapes.push([s,live.last[s].params[0]]);
        }
      });
    };
    until(2*RATE+800);
    assert.ok(live.cycle.prepared);
    assert.equal(live.plan.repeat.id,cycle.id);
    assert.equal(live.plan.repeat.s,5);
    assert.equal(live.plan.repeat.d,repeat?1:3);
    live.command({hush:true});
    until(2*RATE+12000);
    assert.equal(live.cycle,null);
    const upper=repeat?[[5,3],[5,2],[5,1]]:[[3,1],[4,2],[5,3]];
    assert.deepEqual(escapes,[0,1,2,1].flatMap(s=>[[s,0],...upper]));
  }
});

test("G3/G5. Tremolo rotates three real nails over the bass and cancels the reach on key-up",()=>{
  const run=block=>{
    const {live,player,port,advance,attacks}=keyboard("ten-wood");
    const keys=port("keyboard"),foot=port("pedals");
    foot.send(176,92,127);
    keys.send(144,38,74);keys.send(145,64,85);player.flush();
    const load=new Set(),line=[],samples=[];
    const inspect=(t,row,n)=>{
      for(let i=0;i<n;i++){
        const k=i*STRIDE;
        samples.push(row[k+HALL]);
        for(let d=1;d<=3;d++)if(row[k+FINGERS+(5+d)*TIP+7]>0)load.add(d);
        if(row[k+31+5*10])line.push([t+i,live.last[5].params[0]]);
      }
    };
    for(let i=0;i<23111;i+=block)advance(Math.min(block,23111-i),inspect);
    assert.deepEqual([...load],[3,2,1]);
    assert.deepEqual(line.slice(0,5).map(p=>p[1]),[3,2,1,3,2]);
    assert.equal(attacks.filter(n=>n===38).length,1);
    if(!live.cycle.prepared)advance(live.cycle.due-live.now-1500,inspect);
    assert.ok(live.cycle.prepared);
    const n=attacks.length;
    foot.send(176,64,127);keys.send(129,64,0);advance(8700);
    assert.equal(live.cycle,null);
    assert.equal(attacks.length,n);
    foot.reset();keys.reset();advance(5000);
    assert.equal(live.queue.length,0);
    return {line,samples:new Float32Array(samples)};
  };
  assert.deepEqual(run(113),run(23111));
});

test("G3. Expression during tremolo keeps the pulse, a pedal reset ends it, mute keeps the MPE zone",()=>{
  const {player,port,live,advance,attacks,commands}=keyboard("bridge");
  const keys=port("keyboard"),foot=port("pedals");
  // Lower zone with one member. Channel 3 stays outside the zone.
  keys.send(176,101,0);keys.send(176,100,6);keys.send(176,6,1);
  foot.send(176,92,115);keys.send(145,60,81);player.flush();
  const first=live.cycle.moves[0].depth;
  for(let i=0;i<80;i++){
    foot.send(176,11,127-i);
    keys.send(209,i);
    advance(256);
  }
  assert.ok(live.cycle.moves[0].depth<first);
  assert.ok(attacks.length>=4);
  foot.send(176,1,127);assert.equal(commands.at(-1).pull.rock,.00165);
  foot.send(176,121,0);assert.equal(live.cycle,null);
  advance(1400);
  const count=attacks.length;
  advance(9500);assert.equal(attacks.length,count);
  player.silence();live.command({hush:true});advance(6000);
  assert.equal(player.voices.length,0);
  keys.send(146,60,82);player.flush();keys.send(226,0,66);
  assert.equal(commands.at(-1).pull.bend,2**(.0625/6)-1);
});

test("G3. A second key before the hand arrives gets a nail instead of a phantom slur",()=>{
  const {live,player,port,advance,attacks}=keyboard("ten-wood");
  const {send}=port("keys");
  send(176,68,127);
  send(144,60,98);player.flush();advance(128);
  send(144,62,95);player.flush();advance(9000);
  assert.equal(live.plan.slur,null);
  assert.deepEqual(attacks,[62]);
  // Returning to C this time needs a fresh lower stop. The D finger
  // waits for it at the third fret, then rolls off the string.
  const old=live.digits[4];
  send(128,62,43);
  const {onset,rising}=live.plan.slur;
  assert.equal(rising,false);
  const after=live.plan.change.to.targets;
  assert.ok(after[old]&&after[live.digits[4]]);
  advance(onset-live.now);
  assert.equal(live.guitar.row[STOP+4],3);
  advance(4500);
  assert.equal(live.guitar.row[STOP+4],1);
  assert.deepEqual(attacks,[62]);
});

test("G3. MIDI grips sound their intended frets even at the top of a bent gold string",()=>{
  for(const variant of ["wood","bridge","gold","ten-wood","ten-bridge","ten-gold"]){
    const {player,port,advance,attacks,reports,live}=keyboard(variant),{send,reset}=port("keys");
    send(0x90,77,102);
    assert.match(reports.at(-1),/outside/);
    send(0xe0,127,127);
    for(const n of [67,71,76])send(0x90,n,94);
    player.flush();advance(14000);
    assert.deepEqual(attacks.sort(),[67,71,76],variant);
    reset();advance(12000);
    assert.equal(live.pulls.size,0);
    assert.equal(live.queue.length,0);
  }
});

test("G3. Reversing a whole-step bend during descent seats the high E before the nail arrives",()=>{
  for(const variant of ["wood","bridge","gold","ten-wood","ten-bridge","ten-gold"]){
    const {player,port,advance,attacks,live}=keyboard(variant),{send}=port("keys");
    send(0xe0,0,0);send(0x90,76,100);player.flush();
    advance(live.plan.change.on+245);
    send(0xe0,127,127);advance(11000);
    assert.deepEqual(attacks,[76],variant);
  }
});

test("G3. A 70 ms scale preserves each departing stroke without banking future notes",()=>{
  const scale=[47,48,50,52,53,55,57,59,60,62,64,65,67,69,71,72,74,76];
  for(const variant of ["wood","ten-wood","ten-gold"]){
    const {player,port,advance,attacks,live}=keyboard(variant),{send}=port("keys");
    for(const n of scale){
      send(0x90,n,80);player.flush();advance(3310);
      send(0x80,n,85);advance(50);
    }
    advance(3360);
    assert.deepEqual(attacks,scale,variant);
    assert.ok(!live.queue.some(e=>e.op==="pluck"));
  }
});

test("G3. Replacing a pending grip keeps the current stroke and discards just the abandoned reach",()=>{
  const {player,port,advance,attacks,live}=keyboard("wood"),{send}=port("keys");
  for(const n of [60,62,64]){
    send(0x90,n,96);player.flush();
    advance(n===60?live.ready-200:50);
    send(0x80,n,42);
  }
  advance(16000);
  assert.deepEqual(attacks,[60,64]);
});

test("G3. Scheduling a mute leaves the intervening hand frame intact",()=>{
  const {player,port,advance,attacks,live}=keyboard("wood"),{send}=port("keys");
  send(0x90,60,110);player.flush();advance(496);
  const hand=()=>live.plan.fingers.map((track,d)=>fingerAt(track,512,d));
  const prior=hand();
  assert.ok(prior.some(tip=>tip.every(Number.isFinite)));
  live.command({hush:true},live.now+151);
  assert.deepEqual(hand(),prior);
  advance(6000);assert.deepEqual(attacks,[]);
});

test("G3. A new MIDI key cannot move the previous fingertip mid-release",()=>{
  const {player,port,live,advance}=keyboard("ten-wood"),{send}=port("keys");
  const model=instrument(a,"ten-wood"),poseAt=movements(model);
  const sample=()=>{
    let poses;
    live.render(1,(t,row)=>{
      poses=poseAt({t,row,section:live.guitar.section,card:model.wood,
        manual:true,plan:structuredClone(live.plan),build:"wood"}).poses;
    },(_,n,b)=>b.box_section(n-1));
    return poses;
  };
  for(const note of [60,61,60,62]){
    send(144,note,99);player.flush();advance(8640);
    send(128,note,note%2?127:0);advance(note===62?3359:3360);
  }
  const prior=sample();
  send(144,63,99);player.flush();
  for(const p of sample())continuous(prior[p.id],p);
});

test("G3/G5. Paired controllers, pressure and MPE bends reach the hand and survive a string checkpoint",()=>{
  const {player,port,live,advance,attacks,commands}=keyboard("ten-wood");
  const {send,reset}=port("keys");
  send(0xb1,11,64);send(0xb1,43,91);
  send(0xd1,0); // An MPE controller sends a note's pressure ahead of it.
  send(0x91,60,100);send(0xb1,74,127);player.flush();
  const {move}=commands.at(-1);
  assert.equal(move.x,110-47.5-6);
  const strength=100/127*((64*128+91)/16383);
  assert.ok(Math.abs(move.depth-1.4*(.38+1.03*Math.sqrt(strength)))<1e-12);
  advance(9500);
  send(0xd1,87);send(0xe1,0,66); // 256/8192 of the default 48 semitones.
  const {pull}=commands.at(-1);
  assert.equal(pull.bend,2**(1.5/6)-1);
  assert.equal(pull.squeeze,.00065*(87/127));
  send(0xb1,101,0);send(0xb1,100,0);send(0xb1,6,2);
  assert.equal(commands.at(-1).pull.bend,2**(.0625/6)-1);
  send(0x92,64,80);player.flush();
  assert.deepEqual(commands.at(-3).keep,[move.s]);
  advance(13000);
  assert.deepEqual(attacks,[60,64]);
  const g=live.guitar,other=new Guitar(module,instrument(a,"ten-wood"),"wood",true);
  other.seek(live.now,g.save());
  assert.ok(g.b.box_render(128)&&other.b.box_render(128));
  assert.deepEqual(other.row,g.row);
  reset();
});

test("G3/G5. The mod wheel rolls a stopping finger and the loaded grip survives seeking",()=>{
  const {player,port,advance,commands,live}=keyboard("ten-wood");
  const {send}=port("keys");
  send(0x90,60,94);player.flush();
  advance(10000);
  send(0xb0,1,127);
  const {s,vibrato,rock}=commands.at(-1).pull;
  assert.ok(rock>0&&vibrato===0);
  let lo=0,hi=0,before=0,after=0;
  advance(13711,(_,row,n)=>{
    for(let j=0;j<n;j++){
      const x=row[j*STRIDE+SHIFT+s],force=row[j*STRIDE+PULL+s];
      if(x<lo){lo=x;before=force;}
      if(x>hi){hi=x;after=force;}
    }
  });
  assert.ok(lo<-.001&&hi>.001&&after>before);
  const bank=live.guitar,copy=new Guitar(module,instrument(a,"ten-wood"),"wood",true);
  assert.equal(bank.b.box_glide(s,NaN,20),0);
  assert.equal(bank.b.box_glide(s,.0004,0),0);
  assert.equal(bank.b.box_glide(s,.0004,500),1);
  copy.seek(live.now,bank.save());
  for(let j=0;j<5;j++){
    assert.ok(bank.b.box_render(128)&&copy.b.box_render(128));
    assert.deepEqual(bank.row,copy.row);
  }
  send(0xb0,1,0);advance(4800);
  assert.equal(live.pulls.size,0);
});

test("G3/G5. Unloading the short guide finger sends a lengthwise wave through IV",()=>{
  const part=instrument(a,"ten-wood");
  const bar=part.player.bars.findIndex(([,take,n])=>take==="B1"&&n===9);
  const [,,f,off,,,,,,seat]=part.player.events.find(e=>e[8]===bar&&e[1]===2&&e[2]===4);
  const [on,,,,digit]=part.player.seats[seat];
  const s=2,[length,,mu]=part.wood.wires[s];
  assert.ok(Math.abs(Math.sqrt(part.wood.axial[s]/mu)/(2*.65)-1070)<1e-7);
  assert.ok(Math.sqrt(part.wood.axial[s]/mu)/(2*length)<1070);
  // Gauge and line mass independently constrain the winding pitch.
  const d=part.wood.wires[s][7],pitch=part.wood.winding[s];
  const wrap=Math.hypot(Math.PI*(d-pitch),pitch);
  const core=Math.PI*(d/2-pitch)**2;
  assert.ok(Math.abs((1150*core+8900*Math.PI*(pitch/2)**2*wrap/pitch)/mu-1)<1e-7);
  assert.ok(part.gold.winding.every(x=>x===0));
  // Isolate the commands to the stopping hand. No nail or other
  // vibrating string is needed to make the support feel the release.
  function hand(roll,model=part){
    const g=new Guitar(module,model,"wood");
    g.events=g.events.filter(([t,c,i])=>i===s&&t>=on&&t<=off+480&&(c===2||c===1||roll&&c===9))
      .map(([t,...args])=>[t-on,...args]);
    return g;
  }
  const drag=hand(true),copy=hand(true),still=hand(false);
  const plain=hand(true,{...part,wood:{...part.wood,winding:part.wood.winding.map(()=>0)}});
  const until=off-on-317;
  for(const g of [drag,still,plain])g.solve(until,()=>{});
  copy.seek(until,drag.save());
  const rise=g=>{
    const force=[],load=[];
    let held;
    g.solve(1400,(t,r,n)=>{
      for(let i=0;i<n;i++){
        const j=i*STRIDE;
        if(t+i===off-on-1){
          assert.equal(r[j+STOP+s],f);
          held=r[j+FINGERS+digit*TIP+7];
        }
        if(t+i>=off-on){
          force.push(r[j+PULL+s]);
          load.push(r[j+FINGERS+digit*TIP+7]);
        }
      }
    });
    assert.ok(Math.abs(held-load[0])<.01,"support changed at quiet lift");
    assert.ok(load[0]>load[120]&&load[120]>0);
    assert.equal(load[480],0);
    return force;
  };
  const a1=rise(drag),a2=rise(copy),quiet=rise(still);
  assert.deepEqual(a1,a2);
  const range=x=>Math.max(...x)-Math.min(...x);
  assert.ok(range(a1)>range(quiet));
  const step=x=>Math.max(...x.slice(1).map((v,i)=>Math.abs(v-x[i])));
  assert.ok(step(a1)>step(rise(plain)));
  const lifting=hand(true),resume=hand(true);
  lifting.solve(off-on+96,()=>{});
  resume.seek(lifting.sample,lifting.save());
  for(const g of [lifting,resume])g.solve(512,()=>{});
  assert.deepEqual(resume.save(),lifting.save());
});

test("G3. Pedalboard, selective hold, rapid key-up, panic and unplug share one bank",()=>{
  const {player,port,advance,commands,attacks}=keyboard("wood");
  const keys=port("keys"),pedal=port("pedal");
  keys.send(0x90,50,91);pedal.send(0xb0,66,127);
  keys.send(0x90,55,91);keys.send(0x80,55,127);
  keys.send(0x90,50,0);
  assert.deepEqual(player.voices.map(v=>v.note),[50]);
  advance(13000);
  assert.deepEqual(attacks.sort(),[50,55]);
  pedal.send(0xb0,64,127);pedal.send(0xb0,66,0);
  assert.equal(player.voices.length,1);
  pedal.send(0xb0,64,48);
  assert.equal(player.voices.length,0);
  assert.ok(commands.at(-1).dwell>RATE*.042);
  pedal.send(0xb0,64,127);
  keys.send(0x90,59,91);keys.send(0x80,59,96);
  keys.send(0xb0,120,0);
  assert.ok(commands.at(-1).hard);
  assert.equal(player.voices.length,0);
  keys.send(0x90,64,91);keys.send(0x80,64,96);
  pedal.reset();
  assert.equal(player.voices.length,0);
  keys.send(0x90,38,127);keys.reset();player.flush();
  assert.equal(player.voices.length,0);
});

test("G1/G3. Score and hand playing retension the same wires at the same sample rate",()=>{
  for(const count of [6,10])for(const name of ["wood","bridge","gold"]){
    const instrumentCard=instrument(a,count===10?"ten-"+name:name);
    const score=new Guitar(module,instrumentCard,name);
    const manual=new Session(module,instrumentCard,name);
    const wires=bank=>new Float64Array(bank.b.memory.buffer,bank.b.box_card(),10*count);
    const play=wires(manual.guitar),take=wires(score);
    assert.equal(instrumentCard.rate,RATE);
    for(const [s,n] of instrumentCard.player.tuning.entries()){
      const ratio=2**((n-69)/12-(name==="gold"?1:0));
      for(const [source,pitch] of [[play,440],[take,444]]){
        const [l,t,mu,ei]=source.subarray(10*s);
        const hz=Math.sqrt((t+ei*(Math.PI/l)**2)/mu)/(2*l);
        assert.ok(Math.abs(hz-ratio*pitch)<1e-8);
      }
      for(let j=0;j<10;j++)if(j!==1)
        assert.equal(play[10*s+j],take[10*s+j]);
    }
  }
});

test("G3. The saddle keeps bearing the opening chord as each string seats",()=>{
  const model=instrument(a,"ten-wood"),bank=new Guitar(module,model,"wood");
  const before=new Float64Array(bank.count),seated=new Set();
  bank.solve(model.player.events[0][0]+RATE/16,(_,row,n)=>{
    for(let j=0;j<n;j++)for(let s=0;s<bank.count;s++){
      const k=j*STRIDE,f=row[k+STOP+s],force=row[k+22+s*10+5];
      if(f&&!seated.has(s)){
        // The new pinned basis has no linear ramp. Dropping that
        // reaction would unload the bridge in a single sample.
        const [scale,tension,,,,,,,nut,saddle]=model.wood.wires[s];
        const reaction=tension/scale*(saddle*(scale/(.002+.65*2**(-f/12))-1)+nut);
        assert.ok(before[s]<-0.5*reaction);
        assert.ok(Math.abs(force-before[s])<0.1*reaction);
        seated.add(s);
      }
      before[s]=force;
    }
  });
  assert.equal(seated.size,3);
});

test("G3. The D string touches the fourth crown on its way to the fifth",()=>{
  const model=instrument(a,"ten-wood"),bank=new Guitar(module,model,"wood");
  const [on,,s]=model.player.seats.find(([,,wire,f])=>wire===2&&f===5);
  const [length,,,,,,,,nut,saddle]=model.wood.wires[s];
  // The fourth crown is fixed relative to the nut. The sine basis
  // starts at the compensated saddle and spans the entire open line.
  const x=1-.65*(1-2**(-4/12))/length;
  let nearest=Infinity;
  bank.solve(on,()=>{});
  for(let j=0;j<RATE*.025;j++){
    bank.solve(1,()=>{},()=>0);
    if(bank.row[STOP+s])break;
    // Reconstruct the underside from the exported displacements, m.
    let gap=saddle*(1-x)+(nut+bank.section[PIN+s])*x;
    for(let k=0;k<HARMONICS;k++){
      gap+=Math.sin(Math.PI*x*(k+1))*bank.section[2*HARMONICS*s+k];
    }
    nearest=Math.min(nearest,gap);
  }
  assert.ok(Math.abs(nearest)<1e-8,`closest gap ${nearest} m`);
  assert.equal(bank.row[STOP+s],5);
});

test("G1. Expansion lowers the mean pressure and the air field varies across the top",()=>{
  // Restrict the volume observation to the coordinates exported in each
  // row. This leaves the full mechanical system and its excitation intact.
  const wood=structuredClone(a.wood);
  const {air,modes}=wood;
  assert.equal(air.length,16);
  for(const shape of air)assert.equal(shape.length,a.vertices.length);
  for(const m of modes.slice(16))m[m.length-2]=0;
  const bank=new Guitar(module,{...a,wood},"wood");
  const mean=modes.slice(0,16).map(m=>-m.at(-2)*m[0]);
  // At the lowest air resonance the entire face shares the sign
  // of the bulk compression, regardless of the eigenvector sign.
  assert.ok(air[0].every(x=>x*mean[0]>0));
  bank.solve(a.player.events[0][0],()=>{});
  let peak=0,spread=0;
  bank.solve(4800,(_,r,n)=>{
    for(let i=0;i<n;i++){
      const k=STRIDE*i;
      const sum=f=>mean.reduce((v,x,j)=>v+r[k+6+j]*f(x,j),0);
      const pressure=sum(x=>x);
      assert.ok(Math.abs(r[k+3]-pressure)<1e-5);
      peak=Math.max(peak,Math.abs(pressure));
      spread=Math.max(spread,Math.abs(sum((_,j)=>air[j][0]-air[j][a.outline.length>>1])));
    }
  });
  assert.ok(peak>0.1&&spread>0.01);
});

test("G3. A hammer against a departing stop keeps its support until contact",()=>{
  const src=a.ten,full=new Guitar(module,src,"wood"),p=src.player;
  // Last ascent of two 6-7-6-7 figures. Keep the first attack and
  // pull-off so both hammers encounter a vibrating string.
  for(const i of [595,950]){
    const [at,s,f]=p.events[i],[on,off,,,d]=p.seats[p.events[i-1][9]];
    const events=full.events.filter(([t,c,k])=>k===s&&c!==6&&t>=on&&t<=off);
    const [hit,lift]=events.slice(-2);
    assert.equal(hit[1],4);
    assert.deepEqual(lift,[off,1,s,[d]]);
    assert.ok(off-hit[0]>=hit[3][7]*RATE);
    const run=early=>{
      const commands=events.map(([t,c,k,x])=>[(early&&t===off?at:t)-on,c,k,x]);
      const bank=new Guitar(module,{...src,commands},"wood");
      let seated,peak=0;
      bank.solve(at-on+624,(start,row,n)=>{
        for(let j=0;j<n;j++){
          const t=on+start+j-at;
          if(t<0)continue;
          if(row[j*STRIDE+STOP+s]===f)seated??=t;
          peak=Math.max(peak,row[j*STRIDE+29+10*s]);
        }
      });
      assert.ok(seated<624&&peak>0);
      return {seated,peak};
    };
    const normal=run(false),interrupted=run(true);
    assert.equal(interrupted.seated,normal.seated);
    assert.ok(interrupted.peak<1.1*normal.peak,"lift drove the hammer into the string");
  }
});

test("G3/G5. The opening F sharp lifts into a ringing A without a damper at the nail",()=>{
  const part=instrument(a,"ten-wood"),p=part.player;
  const bank=new Guitar(module,part,"wood");
  const turns=p.bars.flatMap(([,section,j],b)=>section[0]==="A"&&(j===1||j===3)?[b]:[]);
  assert.equal(turns.length,4);
  for(const bar of turns){
    const notes=p.events.filter(e=>e[8]===bar&&e[2]===7);
    const top=notes.find(e=>e[1]===4),bass=notes.find(e=>e[1]===2);
    assert.ok(bass[3]-top[3]>.10*RATE);
    for(const e of [top,bass])assert.ok(!bank.events.some(([t,c,s])=>c===0&&s===e[1]&&t===e[3]));
  }
  const top=p.events.find(e=>e[8]===0&&e[1]===4&&e[2]===7);
  const [lift,,,args]=bank.events.find(([t,c,s])=>c===1&&s===4&&t>top[0]);
  const mid=lift+Math.floor(args[1]/2);
  bank.solve(lift-1,()=>{});
  bank.solve(1,()=>{});
  const energy=bank.row[22+40+7];
  bank.solve(mid-lift,()=>{});
  const copy=new Guitar(module,part,"wood");
  copy.seek(mid,bank.save());
  for(const g of [bank,copy]){
    g.solve(top[3]+2400-mid,()=>{});
    assert.equal(g.row[STOP+4],0);
    assert.equal(g.row[STOP+2],7);
    assert.ok(g.row[22+40+7]<energy/100);
    assert.ok(g.row[22+20+7]>g.row[22+40+7]);
  }
  assert.deepEqual(copy.save(),bank.save());
});

test("G3. The opening D stays planted under a hammer, a pull and a second nail stroke",()=>{
  const part=instrument(a,"ten-wood");
  const notes=part.player.events.filter(e=>e[8]===0&&e[1]===4).slice(0,4);
  const [first,high,second,third]=notes;
  assert.deepEqual(notes.map(e=>[e[2],e[10]]),[[3,0],[5,1],[3,-1],[3,0]]);
  const digit=part.player.seats[first[9]][4];
  assert.equal(first[9],second[9]);
  assert.equal(second[9],third[9]);
  for(const [p,q] of [[first,high],[high,second],[second,third]])assert.equal(p[3],q[0]);
  function play(wood){
    const g=new Guitar(module,{...part,wood},"wood");
    let travel=0,attacks=0;
    const crowns=[];
    g.solve(third[0]+1200,(t,r,n)=>{
      for(let j=0;j<n;j++){
        const b=j*STRIDE;
        if(t+j<first[0]-480)continue;
        const fret=r[b+STOP+4];
        if(crowns.at(-1)!==fret)crowns.push(fret);
        travel=Math.max(travel,Math.abs(r[b+FINGERS+digit*TIP+10]));
        if(r[b+22+40+9])attacks++;
      }
    });
    assert.deepEqual(crowns,[3,5,3]);
    assert.equal(attacks,2);
    return travel;
  }
  assert.ok(play(part.wood)>0);
  assert.equal(play({...part.wood,torsion:Array(10).fill(0)}),0);
});

test("G3. A climbing turn sounds four notes from one nail and two separate left hand attacks",()=>{
  const part=instrument(a,"ten-wood"),{player}=part;
  // Isolate the C sharp–D turn in A16, starting before the lower finger seats.
  const turn=player.events.filter(e=>e[8]===15).slice(4,8);
  const [first,high,,last]=turn,s=first[1],start=player.seats[first[9]][0]-1;
  const commands=new Guitar(module,part,"wood").events.filter(([t,,i])=>i===s&&t>=start&&t<last[3]);
  const tap=FINGERS+TIP*player.seats[high[9]][4];
  const bank=new Guitar(module,{...part,commands},"wood");
  bank.seek(start,bank.save());
  const loads=[0,0],crowns=[];
  let releases=0;
  bank.solve(last[3]-start,(t,row,n)=>{
    for(let j=0;j<n;j++){
      const k=j*STRIDE,fret=row[k+STOP+s];
      if(fret&&crowns.at(-1)!==fret)crowns.push(fret);
      if(row[k+31+10*s])releases++;
      const i=Number(t+j>=onset(last));
      loads[i]=Math.max(loads[i],row[k+tap+7]);
    }
  });
  assert.equal(releases,1);
  assert.deepEqual(crowns,[2,3,2,3]);
  assert.ok(loads.every(n=>n>0));
});

test("G3/G5. The opening rest stroke catches D after E escapes and survives a seek under load",()=>{
  const m=instrument(a,"ten-wood"),{player}=m;
  const across=rests(player,false,m.wood.wires);
  assert.equal(across.length,16);
  const {e,on,off,s}=across[0],id=5+e[6],k=FINGERS+id*TIP;
  assert.equal(s,4);
  assert.equal(e[1],5);
  const b=new Guitar(module,m,"wood");
  const free=new Guitar(module,{...m,player:{...player,rests:[]}},"wood");
  let release;
  b.solve(on,(t,r,n)=>{
    for(let j=0;j<n;j++)if(r[j*STRIDE+22+10*e[1]+9])release=t+j;
  });
  assert.ok(release>onset(e)&&release<on);
  free.seek(on,b.save());
  b.solve(1200,()=>{});
  const again=new Guitar(module,m,"wood");
  again.seek(b.sample,b.save());
  for(const bank of [b,again])bank.solve(1,()=>{},()=>0);
  assert.deepEqual(b.section,again.section);
  const pad=movements(m)({t:on+1200,row:b.row,section:b.section,build:"wood",card:m.wood}).poses[id];
  assert.equal(b.row[k+11],9);
  assert.ok(pad.active&&pad.s===s&&pad.pressure>0&&pad.indent>0);
  assert.ok(b.section[SURFACE+id*TIP+3]<-1);
  for(const bank of [b,again,free]){
    bank.solve(off-bank.sample,(_,r,n)=>{
      for(let j=0;j<n;j++)assert.equal(r[j*STRIDE+22+10*s+9],0);
    });
    bank.solve(1,()=>{},()=>0);
  }
  assert.deepEqual(b.save(),again.save());
  assert.ok(b.row[22+10*s+7]<free.row[22+10*s+7]/2);
});

test("G3/G5. Returning the ring finger quiets the open B without another nail stroke",()=>{
  const m=instrument(a,"ten-wood"),{player}=m;
  const returns=plants(player).filter(p=>p.e[6]===3);
  assert.equal(returns.length,6);
  const {e,on,off}=returns[0],s=e[1],id=e[6]+5;
  assert.deepEqual(e.slice(1,3),[4,0]);
  const hand=FINGERS+id*TIP,wire=22+s*10;
  const g=new Guitar(module,m,"wood");
  g.solve(on,()=>{});
  // Keep the upper note through the answering A in the control.
  const ring=structuredClone(m);
  const [index]=ring.player.plants.shift();
  ring.player.events[index][3]=player.events.find(n=>n[1]===s&&n[0]>off)[0];
  const free=new Guitar(module,ring,"wood");
  free.seek(on,g.save());
  const loaded=on+1200;
  let first=0;
  g.solve(loaded-on,(t,r,n)=>{
    for(let j=0;j<n;j++){
      const a=j*STRIDE;
      if(!first&&r[a+hand+7]>0)first=t+j;
      assert.equal(r[a+wire+9],0);
    }
  });
  assert.ok(first>on&&first<loaded);
  const replay=new Guitar(module,m,"wood");
  replay.seek(loaded,g.save());
  g.solve(1,()=>{},()=>0);
  const frame={t:loaded,section:g.section,row:g.row,build:"wood",card:m.wood};
  const pad=movements(m)(frame).poses[id];
  assert.equal(g.row[hand+11],9);
  assert.ok(pad.active&&pad.s===s&&pad.pressure>0&&pad.indent>0);
  assert.ok(g.row[wire+2]>=pad.pressure&&g.row[wire+4]===0);
  const end=off+480;
  for(const b of [g,replay,free])b.solve(end-b.sample,(_,r,n)=>{
    for(let j=0;j<n;j++)assert.equal(r[j*STRIDE+wire+9],0);
  });
  assert.deepEqual(g.save(),replay.save());
  for(const b of [g,free])b.solve(1,()=>{},()=>0);
  assert.equal(g.section[SURFACE+id*TIP],0);
  assert.ok(g.row[wire+7]<free.row[wire+7]/10);
});

test("G3. The thumb takes back the answering bass before it has to play again",()=>{
  for(const name of ["wood","ten-wood"]){
    const part=instrument(a,name),{player}=part;
    const basses=plants(player).filter(p=>p.e[6]===0);
    assert.equal(basses.length,12);
    const bank=new Guitar(module,part,"wood");
    for(const {e,off,on} of basses){
      const next=player.events.find(n=>n[0]>e[0]&&!n[7]&&n[6]===0);
      assert.ok(off<onset(next));
      assert.ok(!bank.events.some(([t,c,s])=>!c&&t>=on&&t<off&&s===e[1]));
    }
    // Isolate the actual open A commands in bar 19. The control
    // receives just the nail stroke. No other fingers or palm.
    const {e,off}=basses[1],s=e[1],wire=22+10*s;
    assert.deepEqual(e.slice(1,3),[1,0]);
    const commands=bank.events.filter(([t,,i])=>i===s&&t>=onset(e)&&t<off);
    assert.deepEqual(commands.map(c=>c[1]),[5,10]);
    function ring(events){
      const g=new Guitar(module,{...part,commands:events},"wood");
      g.seek(onset(e),g.save());
      let pressure=0,escapes=0;
      g.solve(off-g.sample,(_,row,n)=>{
        for(let i=0;i<n*STRIDE;i+=STRIDE){
          const k=i+FINGERS+5*TIP;
          if(row[k+11]===9)pressure=Math.max(pressure,row[k+7]);
          if(row[i+wire+9])escapes++;
        }
      });
      assert.equal(escapes,1);
      g.solve(1,()=>{});
      return {pressure,energy:g.row[wire+7]};
    }
    const held=ring(commands),open=ring(commands.slice(0,1));
    assert.ok(held.pressure>0&&open.pressure===0);
    assert.ok(held.energy<open.energy/2);
  }
});

test("G3/G5. A receiver delay translates its whole wavefront and leaves the mechanics alone",()=>{
  // Shift both parts of the direct pressure path, including the early
  // onset terms. Leave the other two seats and the walls untouched.
  const delta=29,wood=structuredClone(a.wood);
  const {rays,taps}=wood.arrivals;
  rays[1][0]+=delta;
  for(const tap of taps.slice(480,960))tap[0]+=delta;
  const original=new Guitar(module,a,"wood");
  const shifted=new Guitar(module,{...a,wood},"wood");
  const onset=a.player.events[0][0]-RATE/10;
  const n=RATE/4;
  const trace=(g,step)=>{
    const rows=new Float32Array(5*n);
    g.solve(onset,()=>{});
    for(let j=0;j<n;j+=step)g.solve(Math.min(step,n-j),(t,r,m)=>{
      for(let k=0;k<m;k++)for(const [c,ch] of [0,1,2,3,STUDIO].entries())
        rows[c*n+t+k-onset]=r[k*STRIDE+ch];
    });
    return Array.from({length:5},(_,i)=>rows.subarray(i*n,i*n+n));
  };
  const x=trace(original,n),y=trace(shifted,83);
  for(const i of [0,2,3])assert.deepEqual(x[i],y[i]);
  assert.ok(x[1].some(p=>Math.abs(p)>.001));
  assert.deepEqual(x[1].subarray(0,n-delta),y[1].subarray(delta));
  assert.ok(x[4].some((p,i)=>Math.abs(p-x[1][i])>.001));
  for(let i=0;i<n;i++)assert.ok(Math.abs((x[4][i]-x[1][i])-(y[4][i]-y[1][i]))<2e-7);
});

test("G2. First three six-string poles lie within 10% of the measured Esteso resonances",()=>{
  const table=new URL("../../../data/instruments/geometry/guitar-esteso-1964-zimmer2024/signature-modes.tsv",import.meta.url);
  const measured=readFileSync(table,"utf8").trim().split("\n").slice(2,5);
  assert.equal(measured.length,3);
  for(const [i,row] of measured.entries()){
    const [name,hz]=row.split("\t"),pole=a.wood.modes[i][0]/(2*Math.PI);
    assert.ok(Math.abs(pole/Number(hz)-1)<.1,`${name} measured ${hz}, simulated ${pole} Hz`);
  }
});

test("G3. The middle knuckle clears the open courses during both wide G grips",()=>{
  for(const build of ["wood","ten-wood"]){
    const model=instrument(a,build),poseAt=movements(model);
    const {wires}=model.wood;
    for(const strain of ["B1","B2"]){
      // Begin with the first finger landing for bar 33, after the slurs.
      const [start]=model.player.bars.find(([,name,bar])=>name===strain&&bar===33);
      const [on,off]=model.player.seats.find(([a,b,s])=>a<start&&b>start&&s===0);
      const bank=new Guitar(module,model,"wood"),t=off-144;
      bank.seek(on,bank.save());
      bank.solve(t-on,()=>{});
      bank.solve(1,()=>{},()=>0);
      const row=bank.row.subarray(0,STRIDE);
      const {poses}=poseAt({t,card:model.wood,build:"wood",section:bank.section,row});
      assert.equal(poses[2].s,5);
      assert.equal(poses[4].s,0);
      const [x,y,z]=poses[2].joints[2];
      for(const s of [3,4]){
        const wire=wires[s];
        assert.equal(row[STOP+s],0);
        const gap=Math.hypot(y-wireY(s,x,wires.length),z-wireZ(wire,x,0))-500*wire[7];
        assert.ok(gap>8,`string ${6-s} has only ${gap} mm to the joint centre`);
      }
    }
  }
});

test("G3. The fourth finger finishes lifting before the leap to the bass in B6",()=>{
  const distance=(p,q)=>Math.hypot(...p.map((v,i)=>v-q[i]));
  for(const build of ["wood","ten-wood"]){
    const model=instrument(a,build),poseAt=movements(model);
    for(const strain of ["B1","B2"]){
      const [start]=model.player.bars.find(([,name,bar])=>name===strain&&bar===6);
      const [,off]=model.player.seats.find(([on,,s,f,d])=>on>start&&s===2&&f===7&&d===4);
      const bank=new Guitar(module,model,"wood");
      bank.seek(start,bank.save());
      let last;
      for(let t=off-720;t<=off+720;t+=48){
        bank.solve(t-bank.sample,()=>{});
        bank.solve(1,()=>{},()=>0);
        const row=bank.row.subarray(0,STRIDE);
        const {poses:p}=poseAt({t,card:model.wood,build:"wood",section:bank.section,row});
        assert.ok(distance(p[2].joints[2],p[3].joints[3])>13,"ring pad crosses the middle finger");
        const tip=p[4].joints[3];
        assert.equal(p[4].active,t<off+480);
        if(last)assert.ok(distance(last,tip)<2,"little finger jumps at "+t/RATE);
        last=tip;
      }
    }
  }
});

test("G1. Finger deflection under load agrees with kinematics, including thumb opposition",()=>{
  const bank=new Guitar(module,a,"wood");
  const poseAt=movements(a);
  const used=new Set();
  const b=a.player.events[0][0];
  bank.solve(b-1000,()=>{});
  for(let index=0;index<100;index++){
    bank.solve(44,()=>{});
    const t=bank.sample;
    // A score event can split the block. Retrieve the exact last sample.
    bank.solve(1,()=>{},()=>0);
    const row=bank.row.subarray(0,STRIDE);
    const hands=poseAt({t,card:a.wood,build:"wood",section:bank.section,row});
    for(const p of hands.poses){
      for(let i=0;i<3;i++){
        const length=Math.hypot(...p.joints[i+1].map((x,j)=>x-p.joints[i][j]));
        assert.ok(Math.abs(length-digits[p.d][i]*1000)<1e-7);
      }
      if(!p.active)continue;
      if(p.id===0){
        const load=hands.poses.slice(1,5).reduce((sum,d)=>sum+d.pressure,0);
        const vertical=p.pressure/Math.hypot(1,row[p.k+10]);
        assert.ok(Math.abs(load-vertical)<1e-5 && p.indent>0);
        used.add(0);
        continue;
      }
      const event=p.left?
        a.player.seats.find(([start,end,s,,d])=>s===p.s&&d===p.d&&start<=t&&end>t):
        a.player.events.find(([when,s,,,,,d])=>s===p.s&&d===p.d&&Math.abs(when-t)<750);
      assert.ok(event);
      const mount=contact(a.player,event[0],event,p.left,false,a.wood.wires);
      const u=mount.joints[0],v=mount.joints[3];
      // Symmetric perturbation of the actual articulated links,
      // independent of the Rust Jacobian used at this contact.
      const tip=h=>articulate(u,v,p.d,p.left,p.bone,mount.roll,
        p.flexion.map(x=>x*h)).joints[3];
      const hi=tip(.001),lo=tip(-.001);
      for(let axis=0;axis<2;axis++){
        const actual=(hi[2-axis]-lo[2-axis])/2;
        assert.ok(Math.abs(actual-row[p.k+8+axis])<1e-7);
      }
      used.add(p.id);
    }
  }
  assert.ok(used.has(0)&&used.has(5)&&[...used].some(i=>i>0&&i<5)&&[...used].some(i=>i>5));
});

function checkArms(arms){
  for(const {wrist,elbow,shoulder} of arms){
    assert.ok(Math.abs(wrist.distanceTo(elbow)-277.89)<1e-6);
    assert.ok(Math.abs(shoulder.distanceTo(elbow)-304.44)<1e-6);
  }
  assert.ok(arms[0].elbow.z<arms[0].wrist.z);
  assert.ok(arms[1].elbow.y<arms[1].wrist.y);
}

test("G0/G5. Each hand has a continuous skin and seeking through the cutaway preserves contact",()=>{
  const ten=instrument(a,"ten-wood"),root=new Group();
  const draw=makeHands(root,ten),b=new Guitar(module,ten,"wood");
  const t=ten.player.events[0][0]+114;
  b.solve(t,()=>{});
  b.solve(1,()=>{},()=>0);
  const frame={t,card:ten.wood,build:"wood",section:b.section.slice(),row:b.row.slice(0,STRIDE),showHands:true,cut:false};
  const {poses,arms}=draw(frame);
  checkArms(arms);
  assert.ok(poses[0].active&&poses[0].pressure>0);
  const skin=root.children[0].children[0].geometry;
  // The first grip leaves space around the left index. Check the two
  // distinct widths through the actual skin, in mm. Offset slightly
  // off a mesh vertex to keep a grazing ray off a shared edge.
  const index=poses[1],side=new Vector3(...index.bend).cross(new Vector3(...index.along)).normalize();
  const breadth=j=>{
    const centre=new Vector3(...index.joints[j]).addScaledVector(new Vector3(...index.bend),.01);
    const sideHit=dir=>new Raycaster(centre,side.clone().multiplyScalar(dir))
      .intersectObject(root.children[0].children[0],false)[0].distance;
    return sideHit(1)+sideHit(-1);
  };
  assert.ok(Math.abs(breadth(1)-18.8*23/20.1)<.05);
  assert.ok(Math.abs(breadth(2)-18.8)<.05);
  const edges=new Set(),indices=skin.index.array;
  for(let i=0;i<indices.length;i++){
    const x=indices[i],y=indices[i%3===2?i-2:i+1];
    const key=x*skin.attributes.position.count+y;
    if(!edges.delete(y*skin.attributes.position.count+x)){
      assert.ok(!edges.has(key));
      edges.add(key);
    }
  }
  // All unmatched edges must form two rings, one inside each cuff.
  const n=skin.attributes.position.count,arcs=new Map();
  const original=skin.attributes.position.array.slice();
  const [cmc,mcp,,tip]=poses[0].joints;
  assert.ok(mcp[0]<cmc[0],"thumb metacarpal crossed towards the little finger");
  // The old pad flattened against a plane only at its end. Check
  // even the flesh behind the distal joint on this loaded grip.
  let nearest=Infinity;
  for(let i=0;i<original.length;i+=3){
    const x=original[i],y=original[i+1],z=original[i+2];
    if(z<0&&Math.hypot(x-tip[0],y-tip[1])<24)
      nearest=Math.min(nearest,neckBack(x,y,10).height-z);
  }
  assert.ok(Math.abs(nearest)<.001,"thumb to neck gap (mm) "+nearest);
  for(const e of edges)arcs.set(Math.floor(e/n),e%n);
  assert.equal(arcs.size,edges.size);
  let rings=0;
  while(arcs.size){
    const start=arcs.keys().next().value;
    let at=start;
    do{
      const next=arcs.get(at);
      assert.ok(arcs.delete(at));
      at=next;
    }while(at!==start);
    rings++;
  }
  assert.equal(rings,2);
  // In a close-up the sleeve must end before it crosses the view of
  // the opposing pad. The cuff, joint paths and skin stay in place.
  const sleeve=root.children[0].children.find(o=>o.material.transparent);
  const visibleCloth=()=>{
    const rgba=sleeve.geometry.attributes.color;
    let total=0;
    for(let i=0;i<rgba.count;i++)total+=rgba.getW(i);
    return total;
  };
  const long=visibleCloth();
  draw({...frame,trimSleeves:true});
  assert.ok(visibleCloth()>0&&visibleCloth()<long);
  assert.equal(skin.attributes.position.array.findIndex((x,i)=>x!==original[i]),-1);
  draw(frame);
  assert.equal(visibleCloth(),long);
  const recital=draw({...frame,view:"whole"});
  checkArms(recital.arms);
  const [study,concert]=root.children;
  assert.ok(concert.visible&&!study.visible);
  assert.deepEqual(concert.children[0].geometry.attributes.position.array,original);
  for(const obj of concert.children)if(obj.visible)
    assert.ok(obj.geometry.attributes.position.array.every(Number.isFinite));
  draw({...frame,showHands:false});
  assert.ok(!study.visible&&!concert.visible);
  draw(frame);
  assert.ok(study.visible&&!concert.visible);
  const [on]=ten.player.covers.at(-1);
  b.seek(on,new Guitar(module,ten,"wood").save());
  b.solve(2400,()=>{});b.solve(1,()=>{},()=>0);
  const rest={...frame,t:on+2400,row:b.row,section:b.section,cut:true};
  const closing=draw(rest);
  assert.equal(closing.palm.u,1);
  checkArms(closing.arms);
  const tissue=study.getObjectByName("Forearm and carpal tunnel").geometry;
  const {position,color}=tissue.attributes,tri=tissue.index.array;
  const v=new Vector3(),face=new Triangle();
  const near=centre=>{
    for(let j=0;j<tri.length;j+=3){
      const i=tri[j],k=tri[j+1],l=tri[j+2];
      if(Math.min(color.getW(i),color.getW(k),color.getW(l))<.9)continue;
      face.setFromAttributeAndIndices(position,i,k,l);
      if(face.closestPointToPoint(centre,v).distanceTo(centre)<2)return true;
    }
    return false;
  };
  // Locate the labels on the deformed mesh. In particular the two
  // retaining bands must be on opposite faces at the same sample.
  const flexors=closing.carpus.landmarks(true),extensors=closing.carpus.landmarks(false);
  assert.ok([...flexors,...extensors].every(near));
  // G1. A single distal rotation pulls only the deep flexor. Give
  // the same card a known proximal rotation under contact and verify
  // the marked tendon tracks its actual excursion along the forearm.
  const middle=closing.poses[7],straight={...middle,angles:[0,0,0],flexion:[0,0,.5]};
  assert.equal(flexorTravel(straight,true),0);
  assert.ok(Math.abs(flexorTravel(straight,false)-500*middle.bone[8])<1e-9);
  straight.flexion=[0,.5,0];
  assert.ok(Math.abs(flexorTravel(straight,true)-500*middle.bone[10])<1e-9);
  for(const [i,slip] of closing.carpus.slips.entries()){
    const finger=closing.poses[5+i];
    assert.equal(slip.travel,flexorTravel(finger,i!==0));
    assert.equal(slip.load,Math.max(0,i?finger.shallow:finger.deep));
    const along=slip.marker.clone().sub(closing.arms[1].wrist).dot(closing.carpus.proximal);
    assert.ok(Math.abs(along-23-slip.travel)<1e-7);
    assert.ok(closing.carpus.landmarks(true,i).every(near));
  }
  assert.ok(extensors[2].clone().sub(flexors[2]).dot(closing.carpus.dorsal)>20);
  // Uncover the deep row at the same sample. The thumb has one
  // long flexor. The other four cursors follow a different tendon.
  const before=color.array.slice(),coords=position.array.slice();
  const deep=draw({...rest,deepLayer:true});
  assert.deepEqual(position.array,coords);
  assert.ok(color.array.some((x,j)=>j%4===3&&x===0&&before[j]===1));
  for(const [i,slip] of deep.carpus.slips.entries()){
    const finger=closing.poses[5+i];
    assert.equal(slip.travel,flexorTravel(finger,false));
    assert.equal(slip.load,Math.max(0,finger.deep));
    assert.equal(slip.marker.equals(closing.carpus.slips[i].marker),i===0);
    assert.ok(deep.carpus.landmarks(true,i).every(near));
  }
  draw(rest);
  assert.deepEqual(color.array,before);
  for(let i=0;i<2;i++){
    assert.ok(near(closing.arms[i].elbow));
    assert.ok(arms[i].shoulder.equals(closing.arms[i].shoulder));
    assert.ok(arms[i].elbow.distanceTo(closing.arms[i].elbow)>1);
  }
  for(const obj of root.children[0].children)if(obj.visible)
    assert.ok(obj.geometry.attributes.position.array.every(Number.isFinite));
  const layers=()=>root.children[0].children.filter(o=>o.visible).length;
  const anatomy=layers();
  draw({...rest,bones:true});
  assert.ok(layers()<anatomy);
  draw(rest);
  assert.equal(layers(),anatomy);
  draw({...rest,cut:false});
  draw(frame);
  const mismatch=skin.attributes.position.array.findIndex((x,i)=>x!==original[i]);
  assert.equal(mismatch,-1,"skin coordinate changed after seek at "+mismatch);
  const surface=root.children[2];
  const simultaneous=draw({...frame,view:"whole",study:true,cut:true});
  assert.ok(surface.visible&&study.visible&&!concert.visible);
  assert.ok(study.children.every(m=>m.layers.mask===2));
  assert.ok(surface.children.every(m=>m.layers.mask===4));
  // A change in grip must update both sets of nail plates together.
  assert.equal(surface.children[1].geometry,study.children[1].geometry);
  assert.ok(surface.children[1].geometry.attributes.position.count>0);
  assert.deepEqual(surface.children[0].geometry.attributes.position.array,original);
  assert.equal(simultaneous.poses[0].pressure,poses[0].pressure);
  draw(frame);
  assert.ok(!surface.visible&&study.children.every(m=>m.layers.mask===1));
});

test("G1. Integrating a wire section over the fingertip recovers the measured deflection",()=>{
  const b=new Guitar(module,a,"wood");
  const [t,s,,,,,digit]=a.player.events[0];
  b.solve(t-150,()=>{});
  b.solve(1,()=>{},()=>0);
  const x=b.section[SURFACE+(5+digit)*TIP+1];
  assert.ok(x>.01);
  const length=.002+.65*2**(-b.row[STOP+s]/12);
  // The section stores the sine series relative to the two supports.
  // Its mean over the contact also includes the straight line from
  // the saddle to the displaced wire at the loaded fret.
  const left=a.player.seats[a.player.events[0][9]][4];
  const y=b.row[FINGERS+left*TIP+10];
  assert.ok(Math.abs(y*x/length)>1e-8);
  for(let axis=0;axis<2;axis++){
    let sum=axis===1?y*x/length:0;
    for(let i=0;i<HARMONICS;i++){
      const k=(i+1)*Math.PI/length;
      const half=.00115*k;
      sum+=b.section[(s*2+axis)*HARMONICS+i]*Math.sin(k*x)*Math.sin(half)/half;
    }
    assert.ok(Math.abs(sum)>1e-6);
    assert.ok(Math.abs(sum-b.row[22+10*s+axis])<1e-8);
  }
});

// At 48 kHz even a fast 2.88 m/s stroke moves only 60 micrometres.
function continuous(before,after){
  after.joints.forEach((p,i)=>{
    const gap=Math.hypot(...p.map((x,j)=>x-before.joints[i][j]));
    assert.ok(gap<.06,`digit ${after.id}, joint ${i} jumped ${gap} mm`);
  });
}

test("G3. The pad approaches a ringing D and low G clears the shift to II",()=>{
  for(const model of [a,a.ten]){
    const bank=new Guitar(module,model,"wood"),poseAt=movements(model);
    const {player}=model,first=player.seats[0][0];
    const read=id=>{
      const t=bank.sample;
      bank.solve(1,()=>{},()=>0);
      return poseAt({t,card:model.wood,build:"wood",row:bank.row,section:bank.section}).poses[id];
    };
    bank.seek(first,bank.save());
    const third=player.events.filter(e=>e[1]===4&&e[2]===3&&e[8]===0)[2],id=5+third[6];
    bank.solve(onset(third)-1-first,()=>{});
    const before=read(id),after=read(id);
    assert.ok(!before.active&&after.active);
    assert.ok(player.approach>0&&Math.abs(bank.section[SURFACE+id*TIP+4]+player.approach)<1e-8);
    continuous(before,after);
    const bar=player.bars.findIndex(([,s,n])=>s==="A2"&&n===14);
    const g=player.events.find(e=>e[8]===bar&&e[1]===0&&e[2]===5);
    const [on,off,,,d]=player.seats[g[9]];
    bank.seek(on,new Guitar(module,model,"wood").save());
    // The last lift step releases the pin before the row is sampled.
    bank.solve(off+LIFT-on-2,()=>{});
    const held=read(d),lifted=read(d);
    assert.ok(held.active&&!lifted.active&&held.reach<held.open);
    continuous(held,lifted);
  }
});

test("G3. An incoming hammer and a departing pull-off meet the loaded wire continuously",()=>{
  const ten=instrument(a,"ten-wood"),bank=new Guitar(module,ten,"wood"),poseAt=movements(ten);
  const events=ten.player.events;
  const i=events.findIndex((e,i)=>e[10]>0&&events[i+1][10]<0);
  const lower=events.slice(0,i).findLast(e=>e[1]===events[i][1]);
  const [on]=ten.player.seats[lower[9]],id=ten.player.seats[events[i][9]][4];
  bank.seek(on,bank.save());
  for(const n of [i,i+1]){
    const t=events[n][0];
    bank.solve(t-480-bank.sample,()=>{});
    let prior,found=false;
    while(bank.sample<t+240){
      bank.solve(1,()=>{},()=>0);
      const pose=poseAt({t:bank.sample-1,row:bank.row,section:bank.section,card:ten.wood,build:"wood"}).poses[id];
      if(prior&&pose.active!==prior.active){
        assert.equal(pose.active,n===i);
        continuous(prior,pose);
        found=true;
        break;
      }
      prior=pose;
    }
    assert.ok(found);
  }
});

test("G3/G5. A loaded nail carries twist through a seek and clears the round wire",()=>{
  const ten=instrument(a,"ten-wood"),{player}=ten;
  const [t,s,,,,,d]=player.events[0],p=SURFACE+(5+d)*TIP,k=22+10*s;
  const diameter=ten.wood.wires[s][7];
  const [length,overlap,,thickness]=player.digits[d].slice(12);
  const attack=friction=>{
    const g=new Guitar(module,{...ten,player:{...player,nailFriction:friction}},"wood");
    g.seek(t-2080,g.save());
    g.solve(1960,()=>{});
    const at=g.sample,saved=g.save();
    function play(){
      const samples=[];
      for(let j=0;j<500;j++){
        g.solve(1,()=>{},()=>0);
        const r=g.row,b=g.section,bend=r[k+4];
        const retreat=.6*bend*bend/(length-thickness/2);
        assert.ok(Math.abs(r[k+3]-(b[p+9]-overlap+retreat-diameter/2))<1e-8);
        samples.push([r[k+2],bend,b[p+11],r[HALL]]);
        if(r[k+9])return samples;
      }
      assert.fail("Wire never cleared the tip");
    }
    const heard=play();
    const poseAt=movements(ten);
    const finger=()=>poseAt({t:g.sample-1,row:g.row,section:g.section,card:ten.wood,build:"wood"}).poses[5+d];
    const loaded=finger(),edge=g.sample,cp=g.save();
    const depart=()=>{
      g.solve(1,()=>{},()=>0);
      return finger();
    };
    const free=depart();
    assert.ok(loaded.active&&!free.active);
    continuous(loaded,free);
    // The released nail keeps the bend and velocity it had under
    // load. Eliminate velocity from implicit Euler for the first step.
    const [,,width,h,E]=player.digits[d].slice(12);
    const span=length-h/2,stiffness=E*width*h**3/(4*span**3);
    const mass=33/140*span*width*h*player.nailDensity;
    const next=(2*heard.at(-1)[1]-heard.at(-2)[1])/(1+stiffness/(mass*RATE**2));
    assert.ok(Math.abs(next)>.00001&&Math.abs(free.nailBend-1000*next)<1e-6);
    assert.ok(free.nailEdge.weight>.999);
    g.seek(edge,cp);
    const repeated=depart();
    assert.deepEqual(repeated.joints,free.joints);
    assert.equal(repeated.nailBend,free.nailBend);
    assert.deepEqual(repeated.nailEdge,free.nailEdge);
    g.seek(at,saved);
    assert.deepEqual(play(),heard);
    assert.ok(heard[0][0]>0&&heard[0][1]>0);
    assert.equal(heard.at(-1)[0],0);
    return heard;
  };
  const polished=attack(player.nailFriction),smooth=attack(0);
  assert.ok(smooth.every(r=>r[2]===0));
  assert.ok(polished.some(r=>Math.abs(r[2])>1e-6));
  assert.notEqual(polished.length,smooth.length);
});

test("G3/G5. A moving string returns to the same span and relief after an open-string seek",()=>{
  const ten=instrument(a,"ten-wood"),root=new Group();
  const [t,s,f]=ten.player.events[0],b=new Guitar(module,ten,"wood");
  const draw=vibratingWire(root,ten,s,new MeshStandardMaterial());
  const geo=root.children[0].geometry,attr=geo.attributes;
  const frame=()=>({card:ten.wood,row:b.row.slice(0,STRIDE),section:b.section.slice()});
  b.solve(1,()=>{},()=>0);
  const open=frame();
  draw(open);
  const start=geo.drawRange.start;
  assert.ok(start>0);
  b.solve(t-1,()=>{});b.solve(1,()=>{},()=>0);
  const held=frame();
  assert.equal(held.row[STOP+s],f);
  draw(held);
  assert.equal(geo.drawRange.start,0);
  const atFret=geo.index.getX(start);
  assert.equal(attr.position.getX(atFret),Math.fround(ten.saddle-.002-.65*2**(-f/12)));
  const {section:bearing,row}=held;
  const finger=[1,2,3,4].find(i=>bearing[SURFACE+i*TIP]===s+1&&bearing[SURFACE+i*TIP+2]===f);
  const p=SURFACE+finger*TIP,wire=ten.wood.wires[s];
  const x=spanAt(f,wire)+bearing[p+1]+row[SHIFT+s];
  assert.ok(bearing[p+8]<0);
  // An entire ring, including both sides of the wire, lies under the
  // pad at the measured sag, even when it falls between grid points.
  const z=[];
  for(let j=0;j<atFret;j++)if(Math.abs(attr.position.getX(j)-(ten.saddle-x))<1e-7)
    z.push(attr.position.getZ(j));
  assert.ok(z.length>1);
  const centre=(Math.min(...z)+Math.max(...z))/2;
  assert.ok(Math.abs(centre-(crownZ(-1000*x)*.001+wire[7]/2+bearing[p+8]))<1e-8);
  const expected=[attr.position,attr.normal,attr.uv].map(a=>a.array.slice());
  draw({...held,field:true});
  assert.notDeepEqual(attr.position.array,expected[0]);
  draw(open);draw(held);
  [attr.position,attr.normal,attr.uv].forEach((a,i)=>assert.deepEqual(a.array,expected[i]));
});

test("G1. The signed saddle power integrates all samples across a page boundary",()=>{
  const ten=instrument(a,"ten-wood"),b=new Guitar(module,ten,"wood");
  const next=(Math.floor(ten.player.events[0][0]/RATE)+1)*RATE,t=next+35;
  b.solve(next-RATE,()=>{});
  const prev=solvePage(b,RATE),cur=solvePage(b,36);
  const sample=(i,ch)=>at(i<next?prev:cur,i,ch);
  const d={card:ten.wood,t,average:5,at:sample},plot=bridgePower(d);
  assert.ok(plot.values.some(x=>x>0)&&plot.values.some(x=>x<0));
  for(const [i,s] of order(10).entries())for(const j of [0,95]){
    let sum=0;
    const end=t-48*(95-j);
    for(let u=end-239;u<=end;u++)sum+=sample(u,30+10*s);
    const mw=1000*sum/240;
    assert.ok(Math.abs(plot.traces[i][j]-mw)<1e-6*Math.max(1,Math.abs(mw)));
  }
  assert.equal(bridgePower({...d,at:(i,ch)=>i===next-1?NaN:sample(i,ch)}),null);
});

test("G3. Tablature finds the picking nail, hammer and departing finger in the opening D E D",async()=>{
  for(const version of ["wood","ten-wood"]){
    const card=instrument(a,version),bank=new Guitar(module,card,"wood");
    const {player}=card,start=2*RATE;
    bank.solve(start,()=>{});
    const page=solvePage(bank,RATE);
    const request=index=>index===2?page:null;
    for(const [i,digit] of [[0,7],[3,4],[4,4]]){
      const e=player.events[i];
      const touch=await peakTouch(bank,request,player,i);
      assert.equal(touch.digit,digit);
      assert.ok(touch.load>0&&touch.sample>=onset(e));
      assert.equal(touch.first,touch.start+touch.curve.findIndex(v=>v>0));
      assert.equal(touch.curve[touch.sample-touch.start],Math.fround(touch.load));
      assert.equal(Math.max(...touch.curve),Math.fround(touch.load));
      if(e[10]<=0)assert.ok(touch.sample<e[0]);
      const row=moment(bank,page,touch.sample,false).row;
      assert.equal(row[e[10]?FINGERS+TIP*digit+7:24+10*e[1]],touch.load);
      if(!e[10]){
        assert.equal(row[31+10*e[1]],0);
        assert.ok(touch.escape>touch.sample);
        assert.equal(at(page,touch.escape,31+10*e[1]),1);
        assert.ok(touch.load>at(page,e[0],24+10*e[1]));
      }
    }
  }
});

test("G5. Seek during contact, including a random single sample and the first release",()=>{
  const b=new Guitar(module,a,"wood"),direct=new Guitar(module,a,"wood");
  const base=Math.floor(a.player.events[0][0]/RATE)*RATE;
  b.solve(base,()=>{});
  direct.seek(base,b.save());
  const page=solvePage(b,RATE);
  let release;
  const samples=new Float32Array(STRIDE*RATE);
  direct.solve(RATE,(t,r,n)=>{
    samples.set(r.subarray(0,n*STRIDE),(t-base)*STRIDE);
    for(let j=0;j<n;j++)for(let s=0;s<6;s++)if(r[j*STRIDE+31+10*s])release??=t+j;
  });
  assert.ok(release);
  // Split the same attack across two worklet callbacks with the escape
  // on the join. Both parts can start inside their source block.
  const packet=new Float32Array(ROW_AT);
  const pos=release-base,first=117;
  copyTraces(packet,0,samples,pos-first,first);
  copyTraces(packet,first,samples,pos,PACKET-first);
  for(let j=0;j<PACKET;j++){
    const start=(pos-first+j)*STRIDE;
    for(const ch of [0,1,2,3,4,STUDIO,HALL])assert.equal(traceAt(packet,j,ch),samples[start+ch]);
    for(let s=0;s<10;s++)for(const probe of [2,5,6,8,9]){
      const ch=22+s*10+probe;
      assert.equal(traceAt(packet,j,ch),samples[start+ch]);
    }
  }
  assert.ok(Number.isNaN(traceAt(packet,first,FINGERS)));
  // G0. Let one frame pass after the first escape. The nail pulse must
  // survive in a peak bin on both packet and score paths, without
  // reading the upcoming thumb stroke. Sum before finding the peak.
  const end=PACKET-1;
  const curves=contactHistory((i,c)=>{
    assert.ok(i<=end);
    return i<0?NaN:traceAt(packet,i,c);
  },end);
  const score=contactHistory((i,c)=>at(page,i,c),release-first+end);
  for(let bin=0;bin<Math.floor(PACKET/48);bin++){
    const peak=[0,0,0];
    for(let i=end-bin*48;i>end-bin*48-48;i--){
      const start=(pos-first+i)*STRIDE;
      const frame=samples.subarray(start,start+STRIDE);
      let left=0,right=0;
      for(let d=1;d<5;d++)left+=frame[FINGERS+TIP*d+7];
      for(let s=0;s<6;s++)right+=frame[24+10*s];
      [left,wristLoads(frame).total,right].forEach((x,j)=>peak[j]=Math.max(peak[j],Math.fround(x)));
    }
    for(let j=0;j<3;j++){
      assert.equal(curves[j].at(-bin-1),peak[j]);
      assert.equal(score[j].at(-bin-1),peak[j]);
    }
  }
  assert.ok(Number.isNaN(curves[2][0]));
  assert.ok(curves[2].some(f=>f>0));
  assert.deepEqual(b.save(),direct.save());
  for(const t of [base+3,base+12561,release-1,release,release+1,base+RATE-1]){
    const k=(t-base)*STRIDE;
    assert.deepEqual(moment(b,page,t,false).row,samples.subarray(k,k+STRIDE));
    assert.equal(at(page,t,STUDIO),samples[k+STUDIO]);
  }
});

function strum(name,chunk){
  const b=new Session(module,a,name);
  const heard=[],edges=[],force=[];
  let active=0;
  for(const [chord,direction] of [["G",1],["G",-1],["C",1],["D",-1]]){
    const shape=grasp(digits,chord);
    const move=motion(digits,shape,5,105,1.4,direction,.91);
    b.command({shape,move},b.now+93);
    const end=b.now+6743;
    while(b.now<end)b.render(Math.min(chunk,end-b.now),(t,row,n)=>{
      for(let j=0;j<n;j++){
        const k=j*STRIDE;
        heard.push(row[k+STUDIO]);
        if(!row[k+SWEEP+1])continue;
        const s=row[k+SWEEP+2],wire=k+22+10*s;
        if(row[wire+2]>0)active++;
        if(row[wire+9]){
          edges.push(s);
          assert.equal(row[k+STOP+s],shape.frets[s]);
          assert.ok(row[wire+7]>0);
          force.push(active);
          active=0;
        }
      }
    });
  }
  assert.deepEqual(edges,[0,1,2,3,4,5,5,4,3,2,1,0,1,2,3,4,5,5,4,3,2,1,0]);
  assert.ok(force.every(n=>n>0)&&new Set(force).size>3);
  return Float32Array.from(heard);
}

test("G5. A page asked for before its checkpoint arrives is solved from it once it does",async()=>{
  const model=instrument(a,"wood"),b=new Guitar(module,model,"wood"),size=b.state.byteLength;
  const states=new Uint8Array(3*size);
  for(let i=0;i<3;i++){
    states.set(new Uint8Array(b.save().buffer),i*size);
    if(i<2)b.solve(INTERVAL,()=>{});
  }
  const pages=[],scope=[globalThis.self,globalThis.postMessage];
  try{
    globalThis.self={};globalThis.postMessage=m=>pages.push(m);
    await import("../src/guitar-worker.js");
    const tell=m=>globalThis.self.onmessage({data:{generation:7,...m}});
    // Reuse the exact motor angles from the machine that saved the
    // checkpoint. Even a page without a local score must match.
    const commands=JSON.parse(JSON.stringify(b.events));
    const player={...model.player,events:[],seats:[],plants:[],rests:[]};
    tell({module,assembly:{...model,player,commands},name:"wood"});
    tell({index:2});tell({index:0});
    assert.equal(pages.length,0);
    // Network pieces end anywhere, also inside a number.
    tell({piece:states.slice(0,size+5)});
    assert.deepEqual(pages.map(p=>[p.index,p.error]),[[0,undefined]]);
    tell({piece:states.slice(size+5,3*size-1)});
    assert.equal(pages.length,1);
    tell({piece:states.slice(3*size-1)});
    assert.deepEqual(pages.map(p=>[p.index,p.error]),[[0,undefined],[2,undefined]]);
    assert.deepEqual(pages[1].result.traces,solvePage(b,INTERVAL).traces);
    // Seek past an absent group. The high-water mark alone cannot
    // distinguish the gap from a completed, silent checkpoint.
    const score=replayAssembly({...model,player,commands},"wood");
    const replay=new Guitar(module,score,"wood");
    const sent=structuredClone(score,{transfer:[score.wood.packed.buffer]});
    assert.equal(score.wood.packed.byteLength,0);
    assert.deepEqual(cards(sent,"wood"),cards(model,"wood"));
    // The local replay still owns its WASM state after the transfer.
    // Find the first simultaneous motor command, even on an exact seek.
    const at=commands.find((e,i)=>i&&e[0]===commands[i-1][0])[0];
    const initial=new Float64Array(states.buffer,0,b.state.length);
    for(const t of [at-1,at,at+1,player.samples]){
      replay.seek(t,initial);
      const first=commands.findIndex(e=>e[0]>=t);
      assert.equal(replay.cursor,first<0?commands.length:first);
    }
    tell({module,assembly:sent,name:"wood",generation:8});
    const latest=m=>tell({...m,generation:8});
    latest({index:1});latest({index:2});
    latest({first:2,piece:states.subarray(2*size)});
    assert.equal(pages.length,3);
    assert.equal(pages[2].index,2);
    assert.deepEqual(pages[2].result.traces,pages[1].result.traces);
    tell({first:0,piece:states.slice(0,2*size)});
    assert.equal(pages.length,3);
    latest({first:0,piece:states.slice(0,2*size)});
    assert.equal(pages.length,4);
    assert.equal(pages[3].index,1);
    const fresh=new Guitar(module,model,"wood");
    fresh.solve(INTERVAL,()=>{});
    assert.deepEqual(pages[3].result.traces,solvePage(fresh,INTERVAL).traces);
  }finally{[globalThis.self,globalThis.postMessage]=scope;}
});

test("G3. The palm stops the open D more completely between nodes than at the sixth partial node",()=>{
  for(const model of [a,instrument(a,"ten-wood")]){
    const {player}=model;
    const [close]=player.bars.find(([,section,,kind])=>section==="A1"&&kind==="close");
    const [on]=player.covers.find(([t])=>t>=close);
    const attack=player.events.findLast(e=>e[0]<on)[0];
    function ripple(covers){
      const b=new Guitar(module,{...model,player:{...player,covers}},"wood");
      b.seek(attack-2400,b.save());
      b.solve(on+RATE/4-b.sample,()=>{});
      // Remove the static saddle reaction to the weight of the hand.
      let sum=0,squares=0;
      const samples=RATE/8;
      b.solve(samples,(_,row,n)=>{
        for(let j=0;j<n;j++){
          const load=row[j*STRIDE+22+5];
          sum+=load;
          squares+=load*load;
        }
      });
      return squares-sum*sum/samples;
    }
    const node=model.wood.wires[0][0]*1000/6;
    const station=node-.12*wireY(0,-node,model.wood.wires.length);
    const control=player.covers.map(c=>c[0]===on?[on,c[1],station,c[3]]:c);
    assert.ok(ripple(player.covers)<ripple(control)/2);
  }
});

test("G3/G5. The closing wrist yields to the fan, replays under load and holds without radiating DC",()=>{
  const ten=instrument(a,"ten-wood");
  const bank=new Guitar(module,ten,"wood"),replay=new Guitar(module,ten,"wood");
  const free=new Guitar(module,ten,"wood");
  free.events=free.events.filter(e=>e[1]!==7); // same wrist, no opposing contacts
  const [on]=ten.player.covers.at(-1);
  const [x,y]=bank.events.find(e=>e[0]===on&&e[1]===8)[3];
  // Begin at rest just before the last grip, including both attacks.
  bank.seek(ten.player.seats.at(-2)[0]-2400,bank.save());
  free.seek(bank.sample,bank.save());
  bank.solve(on+56*48-bank.sample,()=>{});
  const step=b=>b.solve(1,()=>{},()=>0);
  step(bank);
  assert.ok(bank.section[PALM]>0);
  const loads=bank.row.subarray(COVER,COVER+bank.count);
  assert.ok(loads.some(f=>f>0)&&loads.some(f=>f===0));
  replay.seek(bank.sample,bank.save());
  const t=on+100*48;
  bank.solve(t-bank.sample,()=>{});
  replay.solve(t-replay.sample,()=>{});
  free.solve(t-free.sample,()=>{});
  step(bank);step(replay);step(free);
  assert.deepEqual(bank.save(),replay.save());
  assert.deepEqual(bank.section,replay.section);
  assert.deepEqual(bank.row.subarray(0,STRIDE),replay.row.subarray(0,STRIDE));
  assert.ok(bank.section[PALM]>free.section[PALM]);
  const grip=movements(ten)({t,card:ten.wood,build:"wood",section:bank.section,row:bank.row});
  const {palm}=grip;
  const {wrist,shoulder}=playerArms(grip)[1];
  const arm=wrist.clone().sub(shoulder);
  assert.ok(Math.abs(arm.z-1000*x-palm.gap)<1e-6);
  assert.ok(Math.abs(Math.hypot(arm.x,arm.y)-1000*y)<1e-6);
  assert.ok(palm.gap>0&&palm.gap<1);
  for(const [s,c] of palm.contacts.entries()){
    assert.ok(c.load>0&&c.indent>0);
    assert.equal(c.load,loads[s]);
    assert.ok(Math.abs(c.y-wireY(s,c.x,bank.count))<1e-6);
  }
  // Pressure may ring out. A held static deflection cannot radiate.
  let peak=0;
  bank.solve(ten.player.samples-bank.sample,(start,r,n)=>{
    for(let j=Math.max(0,ten.player.samples-RATE/2-start);j<n;j++){
      const k=j*STRIDE;
      for(const c of [0,1,2,STUDIO,HALL])peak=Math.max(peak,Math.abs(r[k+c]));
      assert.ok(r[k+COVER]>0);
    }
  });
  assert.ok(peak<.001,"residual pressure "+peak+" Pa");
});
test("G3/G5. One loaded digit crosses a moving chord in either direction at any block size",()=>{
  const take=strum("wood",128);
  assert.deepEqual(take,strum("wood",53));
  assert.deepEqual(take,strum("wood",83));
  assert.deepEqual(take,strum("wood",1));
  assert.notDeepEqual(take,strum("gold",128));
});

test("G3. Live reaches keep bone lengths and follow queued releases across the fingerboard",()=>{
  for(const version of ["wood","ten-wood"]){
    const model=instrument(a,version),{wires}=model.wood;
    const live=new Session(module,model,"wood"),poseAt=movements(model);
    const gap=(p,q)=>Math.hypot(...p.map((v,i)=>v-q[i]));
    const edges=[];
    let previous;
    function advance(ms){
      const end=live.now+ms*48;
      while(live.now<end){
        const next=live.now+96;
        live.render(96,(start,r,n)=>{
          for(let i=0;i<n;i++)for(let s=0;s<wires.length;s++)
            if(r[i*STRIDE+31+10*s])edges.push([s,start+i]);
          if(start+n!==next)return;
          const row=r.subarray((n-1)*STRIDE,n*STRIDE);
          const grip=poseAt({t:next-1,row,section:live.guitar.section,
            manual:true,plan:live.plan,card:model.wood,build:"wood"});
          const {poses}=grip;
          checkArms(playerArms(grip));
          for(const {id,d,joints} of poses)for(let i=1;i<=3;i++){
            assert.ok(Math.abs(gap(joints[i-1],joints[i])-1000*digits[d][i-1])<1e-6);
            if(previous)assert.ok(gap(joints[i],previous[id].joints[i])<9,
              version+" digit "+id+" skipped at "+next);
          }
          previous=poses;
        },(_,n,b)=>b.box_section(n-1));
      }
    }
    const play=(name,s,fret=0,dir=0)=>{
      const shape=grasp(digits,name,fret,s,wires);
      live.command({shape,move:motion(digits,shape,s,110,1.4,dir,1,wires)});
    };
    live.render(0,()=>assert.fail("Advanced an empty block"));
    advance(20); // include the idle posture before the first reach
    for(const f of [1,12,6]){play("Open",2,f);advance(300);}
    play("Em",2);advance(250);
    const held=previous.slice(1,5).filter(p=>p.active);
    assert.equal(held.length,3);
    for(const [i,p] of held.entries()){
      const [x,y]=live.plan.change.to.targets[p.d];
      assert.ok(Math.hypot(p.target[0]-x,p.target[1]-y)<.1);
      if(i)assert.ok(gap(p.joints[3],held[i-1].joints[3])>13);
    }
    play("A7",2);advance(250);
    edges.length=0;
    for(const s of [0,3,4,5])play("D",s);
    advance(250);
    assert.deepEqual(edges.map(([s])=>s).sort(),[0,3,4,5]);
    edges.length=0;
    const low=wires.length===10?[9,8,7,6,0]:[0,1,2];
    for(const s of low)play("Open",s);
    play("Open",0,0,1);
    advance(560);
    assert.deepEqual(edges.map(([s])=>s),low.concat(order(wires.length)));
    assert.equal(live.plan.arm.off,edges.at(-1)[1]);
    assert.equal(live.plan.fingers[0].off,edges.at(-1)[1]);
    play("Open",5,0,-1);advance(60);
    const home=live.plan.arm.home;
    const before=rightAt(live.plan,live.now);
    live.command({hush:true});
    assert.deepEqual(rightAt(live.plan,live.now),before);
    advance(200);
    assert.deepEqual(rightAt(live.plan,live.now),home);
    assert.ok(!live.playing.some(Boolean));
  }
});

test("G0/G3. Replanting on a returning wire starts unloaded",()=>{
  const model=instrument(a,"ten-gold"),{wires}=model.gold;
  const s=1;
  const shape=grasp(digits,"Open",7,s,wires);
  let nearest=0;
  // The edge and the height of the break both shift the phase of
  // the return. Include approaches 41.5 and 42 ms after the stroke.
  for(const interval of [2100,1920,1992,2016]){
    const live=new Session(module,model,"gold");
    for(const depth of [2.1,.4,1.4]){
      const move=motion(digits,shape,s,175,depth,0,1,wires);
      live.command({shape,move});
      const {time}=live.queue.find(e=>e.op==="pluck");
      let releases=0;
      live.render(time-live.now+interval,(t,r,n)=>{
        const k=22+10*s;
        if(t===time){
          const angle=move.params[7];
          const x=-r[k]*Math.cos(angle)+r[k+1]*Math.sin(angle);
          nearest=Math.min(nearest,x);
          assert.equal(r[k+2],0,"initial force on the moving wire");
        }
        for(let i=0;i<n;i++)releases+=r[i*STRIDE+k+9];
      });
      assert.equal(releases,1);
    }
  }
  assert.ok(nearest<-.002,"exercise a return through the nominal stroke origin");
});

test("G3. Both hands can reach every attack and sustain the descending triads",()=>{
  for(const {player,wood} of [a,a.ten]){
    const w=wood.wires;
    for(const e of player.events){
      if(e[7])continue;
      for(const near of [false,true])
        assert.ok(contact(player,e[0],e,false,near,w).error<.01,"missed stroke at "+e[0]/RATE);
    }
    for(const seat of player.seats){
      for(let t=seat[0];t<seat[1];t+=player.wrist.step/2)
        assert.ok(contact(player,t,seat,true,false,w).error<.01,"missed stop at "+t/RATE);
    }
    const grips=player.bars.flatMap(([,section,bar],idx)=>
      section.startsWith("B")&&(bar===6||bar===8)?[idx]:[]);
    assert.equal(grips.length,4);
    for(const idx of grips){
      const line=player.events.filter(e=>e[8]===idx);
      const t=line[4][0];
      const chord=line.slice(1,4);
      assert.deepEqual(chord.map(e=>player.tuning[e[1]]+e[2]),[69,64,60]);
      assert.ok(chord.every(e=>e[3]>t&&player.seats[e[9]][1]>t),"treble cut off before A");
    }
  }
});

test("G0/G3. The extended register is reachable, re-entrant and coupled even when unplayed",()=>{
  const ten=instrument(a,"ten-wood"),w=ten.wood.wires;
  const lanes=order(w.length);
  assert.deepEqual(lanes.map(i=>ten.player.tuning[i]),[42,44,46,36,38,45,50,55,59,64]);
  for(const s of lanes){
    assert.ok(Math.abs(ten.stations[s]*1000-wireY(s,0,10))<1e-9);
    for(const f of [1,5,12]){
      const shape=grasp(digits,"Open",f,s,w);
      assert.equal(shape.frets[s],f);
      motion(digits,shape,s,55,1.4,0,1,w);
    }
  }
  const b=new Session(module,ten,"wood");
  const shape=grasp(digits,"Open",0,5,w);
  b.command({shape,move:motion(digits,shape,0,120,1.4,0,1,w)});
  b.render(8720,()=>{});
  b.render(1,(_t,row)=>{
    for(const s of [6,7,8,9])assert.ok(row[29+10*s]>0);
  });
  for(const direction of [1,-1]){
    b.command({move:motion(digits,shape,0,90,1.4,direction,1,w)});
    const edges=[];
    b.render(8531,(_t,row,n)=>{
      for(let j=0;j<n;j++)for(const s of lanes)if(row[j*STRIDE+31+10*s])edges.push(s);
    });
    assert.deepEqual(edges,direction===1?lanes:lanes.slice().reverse());
  }
});
