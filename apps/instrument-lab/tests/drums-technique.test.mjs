import test from "node:test";
import assert from "node:assert/strict";
import {decodeMidiExpression} from "../src/live/midiInput.ts";
import {readFileSync} from "node:fs";
import {Bearing,driveOf,effort,flankingPads,headTensions,heardFromAbove,kettleRange,kitSettings,restingHand,strainerOf,restPosition,secondPad,StrokeClock,strayed,technique,threeFingers} from "../src/drums/technique.ts";
import {stickFactor} from "../src/midi/drums.ts";
import {compareHeads,compareLoads,mismatch} from "../src/drums/tone.ts";
import {alongWire,surfaceMap,wireRow} from "../src/drums/surface.ts";
import geometry from "../src/drums/geometry.json" with {type:"json"};
const macho=restPosition(readFileSync(new URL("../../../data/instruments/descriptions/drums/bongo-macho.tsv",import.meta.url),"utf8"));
import {prepare,pressBoard,rehearse,preparationMs} from "../src/anatomy/impactDrive.ts";

test("the page reads the session kit as the performance's player does, and the gold kit over it",()=>{
  const file=name=>readFileSync(new URL(`../../../data/instruments/descriptions/drums/session-kit${name}.tsv`,import.meta.url),"utf8");
  const plain=file(""),metal=file(".gold-14k"),film=kitSettings(plain),gold=kitSettings(plain,metal);
  const rows=text=>text.split("\n").filter(row=>row.startsWith("set\t"));
  assert.equal([...film.values()].reduce((n,piece)=>n+piece.size,0),rows(plain).length);
  for(const part of ["kick","snare","tom-12","tom-14","hihat","crash","ride","splash"]){
    assert.equal(film.get(part)?.get("solid"),undefined);
    assert.equal(gold.get(part).get("solid"),"8e10,0.35,13600,0.001");
  }
  for(const drum of ["kick","snare","tom-12","tom-14"]){
    const [a,b]=headTensions(film,drum,[100,100]),[c,d]=headTensions(gold,drum,[100,100]);
    assert.ok(c>5*a&&d>5*b);
    // Everything but the metal, its tuning and what a metal shell takes out of the air inside stays.
    for(const [name,value] of film.get(drum))if(name!=="heads")
      assert.equal(gold.get(drum).get(name),name==="wall-absorbs"?"0,0,0,0,0,0":value);
  }
  assert.deepEqual(headTensions(film,"snare",[50,200]),[1910,7400]);
  const {initial,bed}=strainerOf(film);
  assert.equal(initial,5);assert.ok(Math.abs(bed-.045)<1e-12);
  assert.throws(()=>headTensions(film,"snare",[49,100]),/tensions/);
  assert.throws(()=>headTensions(kitSettings(metal.replace("heads\t25945,30600","heads\t25945")),"snare",[100,100]),/tensions/);
  assert.throws(()=>kitSettings(plain.replace(".v1",".v2")),/format/);
  assert.throws(()=>kitSettings(plain+"set\tsnare\theads\n"),/Not a kit setting/);
  assert.throws(()=>kitSettings(plain+"set\tsnare\theads\t1,2\n"),/Not a kit setting/);
});

test("kit comparisons change only one of load and metal",()=>{
  const past=[],ordinary={gold:false,load:80},open={gold:true,load:0},shut={gold:true,load:80};
  const add=t=>compareLoads(past,t,v=>v.load,v=>v.gold);
  assert.equal(add(ordinary),undefined);
  assert.equal(add(open),undefined);
  assert.equal(add(shut),open);
  assert.equal(add(ordinary),shut);
  assert.equal(add(ordinary),shut);
  assert.equal(add(shut),ordinary);
});

test("a tuning comparison holds the other head, strainer and material fixed",()=>{
  const a={gold:false,wire:5,pair:[1600,2200]},b={...a,pair:[1600,2500]};
  const read=t=>compareLoads([a],t,n=>n.wire,n=>n.gold,n=>n.pair);
  assert.equal(read(b),a);
  for(const changed of [{gold:true},{wire:0},{pair:[1100,2500]}])assert.equal(read({...b,...changed}),undefined);
});

test("The blue trace changes either the head or its atmosphere, never both",()=>{
  const past=[],film={gold:false,atmosphere:1},metal={gold:true,atmosphere:1};
  const light={gold:true,atmosphere:"helium"},plastic={gold:false,atmosphere:"helium"};
  assert.equal(compareHeads([film],metal),film);
  assert.equal(compareHeads(past,film),undefined);
  assert.equal(compareHeads(past,light),undefined);
  assert.equal(compareHeads(past,plastic),light);
  assert.equal(compareHeads(past,light),plastic);
  // Back to air after helium keeps the same head, even if an older
  // recording in air on a different head is also available.
  assert.equal(compareHeads(past,metal),light);
  assert.equal(compareHeads(past,light),metal);
  assert.equal(compareHeads(past,{gold:true,atmosphere:4}),metal);
  assert.equal(compareHeads(past,film),metal);
  assert.equal(compareHeads(past,plastic),film);
  assert.equal(compareHeads(past,film),plastic);
  assert.equal(compareHeads(past,film),plastic);
  assert.equal(past.length,4);
});

test("only the damper changes in a whole-hand comparison",()=>{
  const a={gold:false,atmosphere:1,wholeHand:false},b={...a,wholeHand:true};
  assert.equal(compareHeads([a],b),a);
  for(const changed of [{gold:true},{atmosphere:2},{setting:50}])
    assert.equal(compareHeads([a],{...b,...changed}),undefined);
});

test("from straight above, a drum is heard at the same distance and nothing else on its card changes",()=>{
  for(const name of ["bongo-macho","bongo-hembra","kettle-73cm-a2","kettle-73cm-d3"])for(const metal of ["",".gold-14k"]){
    const card=readFileSync(new URL(`../../../data/instruments/descriptions/drums/${name}${metal}.tsv`,import.meta.url),"utf8");
    const a=card.split("\n"),b=heardFromAbove(card).split("\n"),changed=a.flatMap((row,i)=>row===b[i]?[]:[i]);
    assert.equal(a.length,b.length);
    assert.equal(changed.length,1,name+metal);
    const [was,is]=[a,b].map(rows=>rows[changed[0]].split("\t")),place=row=>row[1].split(",").map(Number);
    assert.equal(was[0],"receiver");
    assert.deepEqual(is.toSpliced(1,1),was.toSpliced(1,1));
    assert.deepEqual(place(is).slice(0,2),[0,0]);
    assert.ok(Math.hypot(place(was)[0],place(was)[1])>.2,"the card's own listener stands to one side");
    assert.ok(Math.abs(place(is)[2]-Math.hypot(...place(was)))<1e-4);
    assert.throws(()=>heardFromAbove(card.replace(/^receiver/m,"# receiver")),/no listener/);
  }
});

test("only the listening place changes in a comparison from above",()=>{
  const front={gold:false,atmosphere:1,wholeHand:true,setting:0,above:false},over={...front,above:true},past=[front];
  assert.equal(compareHeads(past,over),front);
  assert.equal(compareHeads(past,over),front);
  assert.equal(compareHeads(past,front),over);
  for(const changed of [{gold:true},{atmosphere:2},{setting:50},{wholeHand:false}])
    assert.equal(compareHeads([front],{...over,...changed}),undefined);
});

test("retuning changes only the chosen kettle’s tension and respects the material",()=>{
  const deck=name=>readFileSync(new URL(`../../../data/instruments/descriptions/drums/kettle-73cm-${name}.tsv`,import.meta.url),"utf8");
  const rest=card=>card.split("\n").filter(row=>!row.startsWith("film.tension\t"));
  for(const [suffix,lo,hi] of [["",2668,4873],[".gold-14k",13320,23650]]){
    const left=deck("a2"+suffix),right=deck("d3"+suffix),range=kettleRange(left,right);
    assert.equal(range.deck("kettle-low",0),left);assert.equal(range.deck("kettle-high",100),right);
    assert.equal(range.tension(50),Math.round((lo+hi)/2));
    assert.deepEqual(rest(range.deck("kettle-high",50)),rest(right));
    assert.ok(range.deck("kettle-low",100).includes(`film.tension\t${hi}\tN/m\tchoice`));
    assert.throws(()=>range.deck("kettle-high",101));
  }
});

test("the tension comparison keeps one gas and material fixed across repeated blows",()=>{
  const first={gold:false,atmosphere:1,setting:0},middle={...first,setting:50},past=[first];
  assert.equal(compareHeads(past,middle),first);
  assert.equal(compareHeads(past,middle),first);
  const higher={...middle,setting:100,gold:true};
  assert.equal(compareHeads(past,higher),undefined);
  assert.equal(compareHeads(past,{...middle,setting:75,atmosphere:"helium"}),undefined);
  // Both higher and middle differ in one control. Use the more recent blow.
  assert.equal(compareHeads(past,{...middle,gold:true}),higher);
  assert.equal(compareHeads([middle],{...middle,gold:true}),middle);
});

test("blue requires the same contact and steady load, even for the same pad",()=>{
  const index={x:.028,y:-.03,v:2.6,frame:14},ring={x:-.008,y:-.03,v:2.4,frame:29};
  const hit={x:.01,y:-.03,v:2.5,limb:"left",frame:0,others:[index,ring]},a={hit,load:3.5};
  const later=hit.others.map(p=>({...p,frame:10000+p.frame}));
  assert.equal(mismatch(a,{hit:{...hit,frame:10000,others:later},load:3.5}),"");
  for(const delta of [{x:-.01},{y:0},{v:2.8},{limb:"thumb"},{others:undefined},{others:[index]},
    {others:[{...index,x:.027},ring]},{others:[index,{...ring,v:2.5}]},{others:[index,{...ring,frame:30}]}]){
    assert.match(mismatch(a,{...a,hit:{...hit,...delta}}),/earlier strike/);
  }
  assert.match(mismatch(a,{...a,load:0}),/pressure changed/);
  assert.match(mismatch({...a,load:undefined},{...a,load:undefined}),/pressure moved/);
});

test("three fingers keep their individual speeds, palm order and spacing right up to the rim",()=>{
  const launch=prepare("triple",effort("triple",3.8)),speeds=launch.end.flankSpeed;
  assert.equal(new Set([launch.end.speed,...speeds]).size,3);
  const inverse=rehearse("triple",launch.end.speed).end.flankSpeed;
  assert.ok(speeds.every((v,i)=>Math.abs(v-inverse[i])<1e-12));
  const offsets=v=>flankingPads(0,0,.08763,"left",v).map(p=>p.offset);
  assert.deepEqual(offsets([1,1.2]),[10,16]);
  assert.deepEqual(offsets([.001,.002]),[96,96]);
  for(const radius of [.08763,.10541])for(const hand of ["left","right"]){
    for(const [u,v] of [[0,0],[.85,0],[.76,-.32],[-.97,0],[0,.97],[0,-.97]]){
      const x=u*radius,y=v*radius,pads=flankingPads(x,y,radius,hand,speeds);
      assert.deepEqual(pads.map(p=>p.speed),speeds);
      assert.deepEqual(pads.map(p=>p.offset),[2,5]);
      for(const p of pads){
        assert.ok(Math.hypot(p.x,p.y)<=.97*radius+1e-12);
        assert.ok(Math.abs(Math.hypot(p.x-x,p.y-y)-.018)<1e-12);
      }
      const [index,ring]=pads;
      if(u===0)assert.equal(index.x<ring.x,hand==="right");
      else assert.ok(index.y<ring.y);
    }
  }
});

test("Snare coils share the nearest row and bend between the nodes, pinned one cell beyond each end",()=>{
  const h=.02,bend=Float32Array.of(1,4,-2);
  assert.deepEqual([-.01,.002,.01,.012].map(y=>wireRow(y,h)),[-1,0,1,1]);
  assert.deepEqual([-.04,-.01,0,.01,.04].map(x=>alongWire(bend,x,h)),[0,2.5,4,1,0]);
});

test("Live probes resolve a sloping field and distinguish a held rim from a free edge",()=>{
  const xy=[],plane=[];
  for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++){
    xy.push(x,y);plane.push(2*x-y);
  }
  const grid={xy:new Float32Array(xy),radius:2,h:1};
  const held=surfaceMap(grid,0,2,8),out=new Float32Array(held.length);
  held.sample(new Float32Array(plane),out);
  for(let i=0;i<8;i++){
    const theta=i*Math.PI/4;
    assert.ok(Math.abs(out[i]-(2*Math.cos(theta)-Math.sin(theta)))<1e-6);
  }
  assert.equal(out[8],0);assert.equal(out.at(-1),0);
  const free=surfaceMap(grid,.5,2,8),disc=new Float32Array(free.length);
  free.sample(new Float32Array(9).fill(-2),disc);
  assert.ok(disc.every(v=>v===-2));
  // A plate that tilts stays flat out to its edge, a whole cell beyond its last points.
  free.sample(new Float32Array(plane),disc);
  for(let i=0;i<16;i++){
    const r=i<8?.5:2,theta=i*Math.PI/4;
    assert.ok(Math.abs(disc[i]-r*(2*Math.cos(theta)-Math.sin(theta)))<1e-6);
  }
});

test("A cymbal bent along two lines is drawn within a tenth of its travel from 68 points",()=>{
  const radius=.229,h=.048,xy=[],field=[];
  const bend=(x,y)=>(x*x-y*y)/radius**2;
  for(let i=-4;i<=4;i++)for(let j=-4;j<=4;j++)if((i||j)&&Math.hypot(i*h,j*h)<radius-.25*h){xy.push(i*h,j*h);field.push(bend(i*h,j*h));}
  const map=surfaceMap({xy:new Float32Array(xy),radius,h},.0065,24,72),out=new Float32Array(map.length);
  assert.ok(Math.abs(map.sample(new Float32Array(field),out)-1)<.1);
  for(let k=0;k<out.length;k++){
    const r=.0065+(radius-.0065)*Math.floor(k/72)/23,theta=2*Math.PI*(k%72)/72;
    assert.ok(Math.abs(out[k]-bend(r*Math.cos(theta),r*Math.sin(theta)))<.1);
  }
});

test("The hand and pedal share a reversible map between motor commands and launch speeds",()=>{
  for(const kind of ["rod","covered","finger","pair","thumb","pedal"]){
    let last=-1;
    for(const effort of [0,.027,.08,.19,.355,.4,.5,.81,1]){
      const drive=prepare(kind,effort);
      assert.ok(drive.end.speed>last);
      last=drive.end.speed;
      assert.ok(Math.abs(rehearse(kind,last).effort-effort)<1e-10);
      assert.deepEqual(drive.at(-1),drive.end);
      assert.equal(drive.at(preparationMs).travel,0);
      assert.ok(drive.at(13.75).travel<=drive.end.travel);
    }
    assert.equal(rehearse(kind,100).effort,1);
  }
  const single=prepare("finger",.8).end,pair=prepare("pair",.8).end;
  assert.ok(pair.motion[2]>single.motion[2]&&pair.pulls[2][0]>single.pulls[2][0]);
  assert.ok(prepare("thumb",.8).end.motion[0]>pair.motion[0]);
  assert.ok(prepare("rod",.8).end.pulls[4].some(n=>n>0));
  const half=pressBoard(40),firm=pressBoard(80);
  assert.ok(Math.abs(half.support-40)<1e-7);
  assert.ok(firm.motion[1]>half.motion[1]&&half.motion[1]>0);
  assert.ok(Math.abs(firm.base-firm.travel-firm.motion[0]-firm.motion[1])<.001);
});

test("Fast accents draw from the longer swing, without changing a live stroke or a ghost",()=>{
  const full=prepare("rod",1),ghost=rehearse("rod",.247);
  assert.equal(full.durationMs,52);
  assert.equal(ghost.durationMs,full.durationMs);
  assert.ok(Math.abs(ghost.end.speed-.247)<1e-9);
  const fast=rehearse("rod",10.393);
  assert.equal(fast.effort,1);
  assert.ok(fast.durationMs>full.durationMs&&fast.durationMs<preparationMs);
  assert.ok(Math.abs(fast.end.speed-10.393)<1e-9);
  assert.deepEqual(fast.at(fast.durationMs-full.durationMs),full.end);
  assert.equal(fast.at(preparationMs).travel,0);
  assert.equal(rehearse("rod",100).durationMs,preparationMs);
});

function player(station="kit"){
  const hits=[],loads=[],info=[];
  const p=technique(station,{
    thumb:{piece:"bongo-macho",u:macho.u,v:macho.v,speed:2.35,limb:"thumb"},
    available:()=>true,firm:()=>4,clock:t=>t===undefined?0:Math.round(t*48),
    launch:h=>hits.push(h),load:(piece,n,s,frame)=>loads.push({piece,n,s,frame}),show:s=>info.push(s)
  });
  const port=(id)=>{
    const d=p.input(id,"Pads");
    return Object.assign((...packet)=>{
      const m=decodeMidiExpression(packet);
      if(m)d.accept(m,8.125);
    },{reset:d.reset});
  };
  return {hits,loads,info,p,port,m:port("1")};
}

test("The outer cymbals and the low bongo have a near hand when both hands are free",()=>{
  const kit=player();
  kit.m(0x99,49,76);kit.m(0x99,51,76);
  assert.deepEqual(kit.hits.map(h=>h.limb),["left","right"]);
  const bongo=player("bongos");
  bongo.p.down("d",{piece:"bongo-hembra",u:.2,v:.2,speed:1.2});
  assert.equal(bongo.hits[0].limb,"right");
});

test("Both ride notes land on the side of the cymbal that faces the stool, and the bell stays the bell",()=>{
  const {hits,m}=player(),[x,,z]=geometry.places.ride,[seatX,,seatZ]=geometry.players.kit;
  for(const note of [51,59,53])m(0x99,note,100);
  assert.deepEqual(hits.map(h=>h.piece),["ride","ride","ride"]);
  for(const h of hits.slice(0,2)){
    // Seen from above, +v on a struck face points away from the players.
    assert.ok(h.u*(seatX-x)-h.v*(seatZ-z)>0,"towards the stool");
    assert.ok(Math.hypot(h.u,h.v)>2*Math.hypot(hits[2].u,hits[2].v),"well outside the bell");
  }
});

test("GM 55 plays the splash independently of both crashes",()=>{
  const {hits,info,m}=player();
  m(0x99,55,100);
  assert.equal(hits[0].piece,"splash");
  assert.equal(hits[0].limb,"right");
  assert.equal(hits[0].speed,4);
  assert.match(info.at(-1),/55 → Splash cymbal$/);
  m(0x99,49,100);m(0x99,57,100);
  assert.deepEqual(hits.slice(1).map(h=>h.piece),["crash","crash"]);
});

test("Every live snare velocity makes a different launch, including the quietest ghost notes",()=>{
  const {hits,m}=player();
  let last=0;
  for(let n=1;n<=127;n++){
    m(0x99,38,n);m(0x99,38,0);
    const hit=hits.at(-1),speed=prepare("rod",effort("rod",hit.speed)).end.speed;
    assert.ok(speed>last);
    if(n>20)assert.equal(hit.speed,4*stickFactor(n));
    last=speed;
  }
  assert.equal(hits.length,127);
  assert.equal(stickFactor(1),.25);
});

test("A MIDI chord survives an audio quantum and a staggered hit keeps its delay",()=>{
  const clock=new StrokeClock();
  const first=clock.at(1023.9999999999999,100.1,100);
  assert.equal(first,1275);
  assert.equal(clock.at(1152,101.3,100),first);
  assert.equal(clock.at(1152,101.6,101),first+48);
  assert.equal(clock.at(1152,102.9,102.5),first+120);
  // An interrupted context stays put while DOM time continues.
  assert.equal(clock.at(1152,90100,90100),1152+256);
  assert.equal(clock.at(8192,90101,90000),8192+16);
  assert.equal(clock.at(8192,90102),8192+256);
  assert.equal(clock.at(236543.99999999997,90103),236800);
});

test("One action at an exact frame or a pair of distinct impacts",()=>{
  const {hits,p}=player();
  const stroke={piece:"snare",u:.25,v:.1,speed:4};
  p.panel.stroke="flam";p.down("key",stroke,1.25);p.up("key");
  assert.deepEqual(hits.map(h=>h.frame),[60,1596]);
  assert.notEqual(hits[0].limb,hits[1].limb);
  assert.ok(hits[0].speed<hits[1].speed);
  p.panel.stroke="double";p.down("key",stroke,390);
  assert.equal(hits[2].limb,hits[3].limb);
  assert.equal(hits[3].frame-hits[2].frame,3072);
  assert.notEqual(hits[2].u,hits[3].u);
});

test("A roll changes hands and effort, stays on the sample clock and never replays a backlog",()=>{
  const {m,hits,p}=player("timpani");
  m(0xb0,92,127);m(0x91,50,100);m(0xb1,1,127);
  const end=Math.round(390+40*48000/17)+1;
  hits.push(...p.score(390,48000),...p.score(48000,end));
  assert.equal(hits.length,41);
  assert.equal(hits[0].piece,"kettle-high");
  assert.ok(hits[1].speed<hits[0].speed);
  for(let i=1;i<hits.length;i++){
    assert.equal(hits[i].frame,Math.round(390+i*48000/17));
    assert.notEqual(hits[i].limb,hits[i-1].limb);
  }
  const after=p.score(490000,492000);
  assert.ok(after.length<=1&&after.every(h=>h.frame>=490000));
  m(0x91,50,0);assert.equal(p.rolling,false);
});

test("the replay cut continues an interrupted pedal ramp and excludes the next command",()=>{
  const path=new Bearing(80,2048);
  path.set(0,.02,1000,0);
  path.set(70,.01,1480,1250);
  path.set(0,.02,2000,1960);
  const cut=new Bearing(path.at(1240));
  const moves=path.moves(1240,2000);
  assert.equal(moves.length,2);
  for(const e of moves)cut.set(e.pedalForceN,e.transitionSeconds,e.frame,0);
  for(const f of [1240,1360,1480,1720,1960,1999])assert.equal(cut.at(f-1240),path.at(f));
});

test("a held hand and a release already moving at the first stroke survive the replay cut",()=>{
  const path=new Bearing(0,2048);
  path.set(7,.004,80,0);
  path.set(0,.015,49800,49750);
  path.set(4,.004,52600,52300);
  const cut=new Bearing(0);
  const events=path.hand(50000,52600);
  assert.equal(events.length,2);
  assert.ok(events[0].frame < -24000);
  assert.equal(events[1].frame,-200);
  const first=events[0].frame;
  for(const e of events)cut.set(e.pedalForceN,e.transitionSeconds,e.frame-first,0);
  for(const f of [26000,49800,50000,50520,52599])assert.equal(cut.at(f-50000-first),path.at(f));
});

test("A new force command cannot move a hand or pedal before the sound reaches it",()=>{
  const path=new Bearing(80);
  path.set(0,.02,1000,0);
  path.set(70,.01,1480,640);
  assert.equal(path.at(960),80);
  assert.equal(path.at(1240),60);
  assert.equal(path.at(1480),40);
  assert.equal(path.at(1720),55);
  assert.equal(path.set(10,.01,1470,700),1480);
  assert.equal(path.at(1720),25);
  path.set(60,.01,1960,1600);
  assert.equal(path.at(1720),25);
  assert.equal(path.at(2440),60);
});

test("General MIDI foot and continuous position on a separate controller, including unplug",()=>{
  const {m,hits,loads,port,info,p}=player();
  m(0x99,46,110);m(0x99,44,110);
  assert.equal(hits.length,1);assert.equal(hits[0].piece,"hihat");
  assert.deepEqual(loads.map(x=>x.n),[0,80]);
  const foot=port("2");foot(0xb2,4,37);m(0x99,42,110);
  assert.ok(Math.abs(loads.at(-1).n-80*37/127)<1e-12);
  foot.reset();assert.equal(loads.at(-1).n,80);
  m(0x99,60,80);m(0x99,53,80);m(0x99,72,80);
  assert.deepEqual(hits.slice(-3).map(h=>h.piece),["tom-12","ride","kick"]);
  assert.match(info.at(-3),/Bongo → rack tom/);
  m(0x99,65,80);assert.match(info.at(-1),/wires on/);
  p.panel.wires=false;
  m(0x99,66,80);assert.match(info.at(-1),/wires off/);
  assert.equal(hits.at(-1).piece,"snare");
});

test("An electronic kit's hi-hat edge and third tom's rim play the hi-hat and the floor tom",()=>{
  const {m,hits,loads}=player();
  m(0x99,26,110);assert.equal(hits.at(-1).piece,"hihat");assert.equal(loads.at(-1).n,0);
  m(0x99,22,110);assert.equal(hits.at(-1).piece,"hihat");assert.equal(loads.at(-1).n,80);
  m(0x99,58,90);assert.equal(hits.at(-1).piece,"tom-14");
  m(0x99,46,110);assert.equal(loads.at(-1).n,0);
});

test("A thumb and two fingertips speak separately. Both fingertip centres stay on the head",()=>{
  const {m,hits}=player("bongos");
  m(0x99,62,100);m(0x99,64,100);
  assert.equal(driveOf(hits[0].piece,hits[0].limb),"thumb");
  assert.deepEqual([hits[0].u,hits[0].v],[macho.u,macho.v]);
  assert.equal(hits[1].limb,"left");assert.ok(hits[1].twoPads);
  const r=.0876;
  for(const [x,y] of [[r*hits[1].u,r*hits[1].v],[0,-.97*r],[.97*r,0],[-.63*r,-.72*r]]){
    const pad=secondPad(x,y,r,53);
    assert.equal(pad.frame,149);
    assert.ok(Math.abs(Math.hypot(pad.x-x,pad.y-y)-.018)<1e-10);
    assert.ok(Math.hypot(pad.x,pad.y)<r);
  }
});

test("The foot pedal keeps both bytes on its own channel and returns to coarse travel on reset",()=>{
  const {m,loads}=player();
  m(0xb3,4,49);m(0xb3,36,126);
  assert.ok(Math.abs(loads.at(-1).n/80-(49*128+126)/16383)<1e-12);
  m(0xb3,4,50);
  assert.ok(Math.abs(loads.at(-1).n/80-50*128/16383)<1e-12);
  m(0xb3,121,0);m(0xb3,4,50);
  assert.ok(Math.abs(loads.at(-1).n/80-50/127)<1e-12);
});

test("An accessory can start and end rolls under a held key, including unplug",()=>{
  const {m,p,port,hits}=player();
  const pedal=port("other");
  m(0x91,38,78);pedal(0xb5,92,127);hits.push(...p.score(390,3215));
  assert.equal(hits.length,2);
  assert.notEqual(hits[0].limb,hits[1].limb);
  pedal(0xb5,92,0);assert.ok(!p.rolling);
  pedal(0xb5,92,90);assert.ok(p.rolling);
  pedal.reset();assert.ok(!p.rolling);
});

test("Rolling across overlapping refills keeps sample phase. A pattern change releases only the panel roll",()=>{
  const {m,p}=player();
  p.select("roll");p.panel.rate=13.5;
  m(0x99,38,95);
  const first=p.score(390,48390),refill=p.score(18390,66390);
  assert.deepEqual(refill.filter(h=>h.frame<48390),first.filter(h=>h.frame>=18390));
  const next=refill.at(-1).frame;
  assert.equal(p.score(next,next+1).length,1);
  assert.deepEqual(p.score(next+1,next+2),[]);
  p.select("double");assert.equal(p.rolling,false);
  m(0xb9,92,75);assert.equal(p.rolling,true);
  p.select("flam");assert.equal(p.rolling,true);
  m(0xb9,92,0);assert.equal(p.rolling,false);
  m(0x99,38,0);
  assert.deepEqual(p.score(next,next+48000),[]);
});

test("The resting hands return to slider pressure after the last hold, including changes under the hand",()=>{
  const {p,loads}=player("timpani");
  p.press(2.4);p.hold(true);p.press(3.1);p.hold(false);
  assert.deepEqual(loads.map(l=>l.n),[2.4,2.4,5,5,3.1,3.1]);
  assert.equal(loads[2].s,.125);
  p.hold(true);p.reset();assert.equal(p.resting,false);
  assert.deepEqual(loads.slice(-2).map(l=>l.n),[0,0]);
});

test("Damp one drum while the other rings. A note can still place its own hand",()=>{
  for(const [station,left,right] of [["timpani","kettle-low","kettle-high"],["bongos","bongo-macho","bongo-hembra"]]){
    const {p,m,loads}=player(station);
    p.damp("left");p.hold(true);
    assert.deepEqual(loads.map(l=>l.piece),[left]);
    p.damp("right");
    assert.equal(loads.findLast(l=>l.piece===left).n,0);
    assert.ok(loads.findLast(l=>l.piece===right).n>0);
    const key=station==="timpani"?61:60;
    m(0x91,key,90);m(0xa1,key,127);
    assert.equal(loads.at(-1).piece,left);
    p.hold(false);
    assert.deepEqual([loads.at(-1).piece,loads.at(-1).n],[right,0]);
    m(0x81,key,75);
    assert.deepEqual([loads.at(-1).piece,loads.at(-1).n],[left,0]);
  }
});

test("bongo damping keeps the thumb and free fingers on the card’s loaded area",()=>{
  assert.equal(restingHand(macho.x,macho.y,.022,true,.08763).pads.length,0);
  assert.equal(restingHand(-.055,0,.022,false,.10541).pads.length,2);
  for(const left of [true,false]){
    const radius=left?.08763:.10541,x=left?-.01:-.055,y=left?-.035:0;
    const {anchor,pads}=restingHand(x,y,.05,left,radius);
    assert.equal(pads.length,4);
    assert.equal(pads[0].x>pads[3].x,left);
    for(const p of [anchor,...pads]){
      assert.ok(Math.hypot(p.x-x,p.y-y)<.05);
      assert.ok(Math.hypot(p.x,p.y)<radius);
    }
  }
});

test("The three fingers free of the fulcrum change the contact patch only",()=>{
  for(const note of ["a2","d3"]){
    const raw=readFileSync(new URL(`../../../data/instruments/descriptions/drums/kettle-73cm-${note}.tsv`,import.meta.url),"utf8");
    const grip=threeFingers(raw);
    const ordinary=(s)=>s.split("\n").filter(l=>!/^pad\.(mass|radius|contact|place)\t/.test(l));
    const {x,y}=restPosition(raw),near=restPosition(grip);
    assert.equal(near.x,0);
    assert.equal(near.y,-Math.hypot(x,y));
    assert.deepEqual(ordinary(grip),ordinary(raw));
    assert.match(grip,/^pad.mass\t0.12\t/m);
    assert.match(grip,/^pad.radius\t0.02625\t/m);
    assert.match(grip,/^pad.contact\t168000000,2.862,1.5\t/m);
  }
});

test("An earlier thumb release lifts independently. A second contact can keep it seated",()=>{
  const {m,p,loads}=player("bongos");
  m(0x90,62,90);m(0x90,64,70);
  assert.equal(loads.length,1);
  assert.equal(loads[0].n,7);
  m(0x80,62,127);
  assert.deepEqual(loads.at(-1),{piece:"bongo-macho",n:0,s:.008,frame:390});
  p.down("a",{piece:"bongo-macho",limb:"thumb",u:-.2,v:0,speed:2});
  m(0x90,62,90);m(0x80,62,0);assert.equal(loads.at(-1).n,7);
  p.up("a");assert.equal(loads.at(-1).n,0);
  p.press(9);loads.length=0;
  p.down("a",{piece:"bongo-macho",limb:"thumb",u:-.2,v:0,speed:2});
  p.up("a");
  assert.deepEqual(loads,[],"the thumb must not lift a firmer resting hand");
});

test("A kick pedal cannot wander around the head or turn into a hand",()=>{
  const {hits,p}=player();
  p.panel.stroke="flam";p.down("toe",{piece:"kick",u:-.4,v:-.84,speed:2});
  assert.deepEqual(hits.map(h=>[h.limb,h.u,h.v]),[["foot",0,.02],["foot",0,.02]]);
});

test("no two strokes of one key are alike, none leaves the drum, and the same stroke falls the same way twice",()=>{
  const spread=(hit,radius,rolling)=>{
    const all=Array.from({length:4000},(_,i)=>strayed({...hit,frame:4801*i},radius,rolling));
    const sd=f=>{const x=all.map(f),m=x.reduce((a,b)=>a+b)/x.length;return Math.sqrt(x.reduce((a,b)=>a+(b-m)**2,0)/x.length);};
    for(const h of all)assert.ok(Math.hypot(h.u,h.v)<=.97+1e-12&&h.speed>0&&h.speed<=12);
    return {x:1000*radius*sd(h=>h.u),y:1000*radius*sd(h=>h.v),speed:sd(h=>h.speed/hit.speed),all};
  };
  // A normal scatter held at two standard deviations keeps 96 % of its width.
  const near=(a,b)=>assert.ok(Math.abs(a/b-1)<.05,`${a} against ${b}`);
  const snare={piece:"snare",u:.18,v:.1,speed:4.5,limb:"left"},s=spread(snare,.1703);
  near(s.x,.96*12);near(s.y,.96*12);near(s.speed,.96*.04);
  const edge=spread({piece:"splash",u:.9,v:0,speed:4,limb:"right"},.1016);
  assert.ok(edge.x<5&&edge.y>10,"near the rim a stick strays along it");
  const kick=spread({piece:"kick",u:0,v:.02,speed:3,limb:"foot"},.221);
  assert.ok(kick.x<1e-9&&kick.y<1e-9);near(kick.speed,.96*.04);
  const mallet=spread({piece:"kettle-low",u:.12,v:-.71,speed:1.6,limb:"left"},.357,true);
  near(mallet.x,.96*8);near(mallet.speed,.96*.15);
  assert.deepEqual(strayed({...snare,frame:77},.1703),strayed({...snare,frame:77},.1703));
  assert.notDeepEqual(s.all[1],s.all[2]);
  const {hits,p}=player();
  p.down("pointer",{...snare,exact:true});p.down("key",snare);
  assert.deepEqual(hits.map(h=>h.exact),[true,undefined],"a place pointed at is kept");
});

test("Member pressure places a hand only on the intended skin. A release lifts it",()=>{
  const {m,loads,hits}=player("bongos");
  m(0xd1,64);m(0x91,60,100);m(0x92,61,100);
  assert.deepEqual(hits.map(h=>h.piece),["bongo-macho","bongo-hembra"]);
  assert.deepEqual(loads.map(x=>x.piece),["bongo-macho"]);
  m(0xa2,61,127);assert.equal(loads.at(-1).n,7);
  m(0x82,61,127);
  assert.deepEqual(loads.at(-1),{piece:"bongo-hembra",n:0,s:.008,frame:390});
  m(0x81,60,1);assert.ok(loads.at(-1).s>.034);
});

test("Sostenuto captures only held rolls. Reset and disconnect leave the other port playing",()=>{
  const {m,p,port,hits}=player("bongos"),other=port("1/extra");
  p.panel.stroke="roll";
  m(0x91,60,75);m(0xb0,66,127);m(0x92,61,90);m(0x81,60,64);m(0x82,61,64);
  hits.push(...p.score(390,4391));assert.equal(hits.length,3);assert.equal(hits.at(-1).piece,"bongo-macho");
  other(0x92,61,70);m(0xb0,123,0);m.reset();
  hits.push(...p.score(390,4391));assert.equal(hits.length,5);assert.equal(hits.at(-1).piece,"bongo-hembra");
  other(0xb0,64,127);other(0x92,61,0);assert.ok(p.rolling);
  other(0xb0,121,0);assert.ok(!p.rolling);
});

test("MPE manager, member RPN, 14-bit expression, timbre, soft pedal and channel reset",()=>{
  const {m,hits}=player();
  m(0x91,38,100);
  m(0xb0,101,0);m(0xb0,100,6);m(0xb0,6,1);
  m(0xb1,101,0);m(0xb1,100,0);m(0xb1,6,6);
  m(0xe1,0,96);m(0xb1,74,126);m(0xb0,67,64);
  m(0xb1,11,48);m(0xb1,43,112);m(0x91,38,100);
  const [base,changed]=hits;
  const angle=h=>Math.atan2(h.v,h.u);
  assert.ok(Math.abs(angle(changed)-angle(base)-Math.PI/8)<1e-10);
  assert.ok(Math.hypot(changed.u,changed.v)>.8);
  assert.ok(Math.abs(changed.speed/base.speed-(48*128+112)/16383*(1-.55*64/127))<1e-8);
  m(0xb0,121,0);m(0xb1,121,0);m(0x91,38,100);
  assert.equal(hits[2].speed,base.speed);assert.equal(hits[2].u,base.u);
  m(0xb1,2,60);m(0x91,38,100);assert.ok(hits[3].speed<base.speed/2);
});

test("Strokes keep the hand's rhythm on a device that takes its sound in large steps",()=>{
  for(const step of [128,480,512,960]){
    const clock=new StrokeClock();
    const sounding=ms=>Math.ceil((Math.floor(ms*48/step)+1)*step/128)*128;
    let last,worst=0,most=0;
    for(let i=0;i<400;i++){
      // Two hands together, 90 to 127 ms after the pair before, each read 0.5 to 2.5 ms after it happened.
      const t=1000+i*107+i*i%19,now=t+.5+i*7%21/10;
      const first=clock.at(sounding(now)+1024,now,t),second=clock.at(sounding(now+.4)+1024,now+.4,t+.3);
      assert.ok(first>=sounding(now)+1024);
      const from=first/48-t;
      if(i>20){
        worst=Math.max(worst,Math.abs(from-last),Math.abs(second/48-t-.3-from));
        most=Math.max(most,first-sounding(now)-1024);
      }
      last=from;
    }
    assert.ok(worst<.1,`${step} frames: ${worst} ms`);
    assert.ok(most<=step+512,`${step} frames: ${most} frames of lead`);
  }
});

test("The hi-hat's force keeps up with a pedal that reports its way, and a switch keeps its own time",()=>{
  for(const every of [1,2,5,10]){
    const path=new Bearing(80,2048);
    const p=technique("kit",{thumb:{piece:"bongo-macho",u:0,v:0,speed:2,limb:"thumb"},available:()=>true,firm:()=>4,
      clock:t=>Math.round((t??0)*48),launch:()=>{},load:(_,n,s,frame)=>path.set(n,s,frame,0),show:()=>{}});
    const pedal=p.input("1","Pads");
    const send=(ms,share)=>pedal.accept(decodeMidiExpression([0xb0,4,Math.round(127*share)]),ms);
    send(0,.5);send(500,1);
    const top=path.at(900*48);
    // The foot rises in 60 ms, rests, and comes down in 40.
    for(let t=0;t<=60;t+=every)send(1000+t,1-t/60);
    assert.ok(path.at(1075*48)<.02*top,`${every} ms: ${path.at(1075*48)} N are left`);
    for(let t=0;t<=40;t+=every)send(1500+t,t/40);
    assert.ok(path.at(1555*48)>.98*top,`${every} ms: ${path.at(1555*48)} N`);
    // One report alone is a switch.
    send(3000,0);
    assert.ok(path.at(3060*48)>.4*top);
    assert.equal(path.at(3121*48),0);
  }
});
