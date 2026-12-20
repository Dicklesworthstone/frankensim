import assert from "node:assert/strict";
import test from "node:test";
import { ambient, controls, frames, hash, solid, thin, gold, rate, score, signature, solve, warm, width } from "../tools/tosca.mjs";
import { bounds, packets, sharePage, verify } from "../tools/tosca-build.mjs";
import clarinet from "../cloudflare/clarinet.mjs";

test("Only standalone live play opts into shared audio memory",async()=>{
  const url="https://frankensim.org/clarinet/";
  const env={ASSETS:{fetch:async()=>new Response("player",{headers:{"etag":"v1"}})}};
  for(const query of ["","?play&embed","?play&audio=buffered","?play"]){
    const response=await clarinet.fetch(new Request(url+query),env);
    const isolated=query.includes("play")&&!query.includes("embed");
    assert.equal(response.headers.get("Cross-Origin-Opener-Policy"),isolated?"same-origin":null);
    assert.equal(response.headers.get("Cross-Origin-Embedder-Policy"),isolated?"require-corp":null);
    assert.equal(response.headers.get("etag"),"v1");
    assert.equal(await response.text(),"player");
  }
});

test("Explorer opens the current Tosca player and keeps old asset URLs working",()=>{
  const studio="https://frankensim.org/instrument-tests/clarinet/";
  for(const page of ["?embed","index.html?play&embed",""]){
    const response=clarinet.fetch(new Request(studio+page));
    assert.equal(response.status,307);
    assert.equal(response.headers.get("location"),"https://frankensim.org/clarinet/"+page.replace("index.html",""));
  }
  const asset=new Request(studio+"assets/tosca.js");
  assert.equal(clarinet.fetch(asset,{EXPLORER:{fetch:r=>r}}),asset);
});

test("Tosca share links resolve to the player and both illustrated previews",()=>{
  const url="https://frankensim.org/clarinet/";
  const alias=clarinet.fetch(new Request(url.slice(0,-1)+"?utm_source=concert"));
  assert.equal(alias.headers.get("location"),url+"?utm_source=concert");
  const files=new Map();
  const head=sharePage("<head></head>",(name,data)=>files.set(name,data));
  assert.ok(head.includes(`<link rel="canonical" href="${url}">`));
  assert.ok(head.includes(`property="og:url" content="${url}"`));
  assert.ok(head.includes('name="twitter:card" content="summary_large_image"'));
  assert.equal(files.size,2);
  for(const [tag,height] of [["og:image",630],["twitter:image",600]]){
    const src=head.match(new RegExp(`"${tag}" content="([^"]+)"`))[1];
    const png=files.get(src.slice(url.length));
    assert.equal(png.readUInt32BE(16),1200);
    assert.equal(png.readUInt32BE(20),height);
    assert.ok(src.startsWith(url) && src.endsWith(hash(png).slice(0,12)+".png"));
  }
});

function run(flags,notes=score,sealed=false,alloyControl=false) {
  const length=rate*4, signal=new Float32Array(length);
  let attack;
  solve({flags,length,notes,sealed,alloyControl,observe(t,row){
    signal.set(row.subarray(0,128),t);
    if(t===Math.floor(3.32*rate/128)*128)
      attack=row.slice(128,128+width*16);
  }});
  return {signal,attack};
}

// Estimate period in the radiated signal without a note-dependent lag
// window. Require the first strong recurrence, including short octaves.
function hz(a) {
  const corr=[];
  for(let lag=0;lag<361;lag++){
    let ab=0,aa=0,bb=0;
    for(let k=361;k<a.length;k++){
      const x=a[k],y=a[k-lag];
      ab+=x*y;aa+=x*x;bb+=y*y;
    }
    corr.push(aa*bb>0 ? ab/Math.sqrt(aa*bb):0);
  }
  for(let j=22;j<360;j++)
    if(corr[j]>.93 && corr[j]>corr[j-1] && corr[j]>=corr[j+1]){
      const d=(corr[j+1]-corr[j-1])/(2*(2*corr[j]-corr[j+1]-corr[j-1]));
      return rate/(j+d);
    }
  return 0;
}

test("G1/G3/G5 · opening fifth, two pasts, gas perturbation and bit replay",()=>{
  const a=run(warm), b=run(ambient);
  assert.equal(hash(a.signal),hash(run(warm).signal));
  const other=run(warm,[{...score[0],index:score[9].index},...score.slice(1)]);
  assert.notEqual(hash(other.attack),hash(a.attack));
  const first=s=>hz(s.signal.subarray(2.6*rate,3*rate));
  const second=s=>hz(s.signal.subarray(3.6*rate,4*rate));
  // The opening fifth should speak in tune without using a target to
  // select a correlation peak. A register-only check let C# run sharp.
  for(const [actual,expected] of [[first(a),369.994],[second(a),554.365]])
    assert.ok(Math.abs(1200*Math.log2(actual/expected))<12,String(actual));
  assert.ok(Math.abs(second(other)-second(a))<1);
  const blocked=run(warm,score,true);
  assert.equal(hash(a.signal.subarray(0,3308*48)),hash(blocked.signal.subarray(0,3308*48)));
  const ratio=second(a)/second(blocked);
  assert.ok(ratio>2.9 && ratio<3.1,String(ratio));
  const change=1200*Math.log2(first(b)/first(a));
  assert.ok(change < -5 && change > -35,String(change));
  assert.equal(hz(new Float32Array(2048)),0);
  assert.ok(hz(Float32Array.from({length:2048},(_,j)=>Math.sin(j*740*2*Math.PI/rate)))>730);
});

test("G5 · exposing every reed sample preserves audio, port flows and the 6 kHz probes",()=>{
  const length=rate*3, lines=[], side=128+16*width;
  // Retain the active part, including a 40 Hz control crossing a block.
  solve({length,observe(t,row){if(t>=2*rate)lines.push(row.slice());}});
  let changed=0,last=0;
  solve({length,sample(f,row){
    if(f<2*rate)return;
    const line=lines[Math.floor((f-2*rate)/128)],i=f%128;
    assert.equal(row[0],line[i]);
    for(const ch of [0,1,2,29,30,31,32,33,34,35])
      assert.equal(row[side+128*ch],line[side+128*ch+i]);
    for(let j=0;j<26;j++)
      assert.equal(row[side+384+j],line[side+384+26*i+j]);
    if(i%8===0){
      const k=128+(i/8)*width;
      assert.deepEqual(row.subarray(128,128+width),line.subarray(k,k+width));
    }else if(last!==row[130])changed++;
    last=row[130];
  }});
  assert.ok(changed>20000);
});

test("G0 · tied B flat, breath, grace notes and tongue release keep their clock",()=>{
  assert.equal(score.length,75);
  const events=controls(score,240);
  const at=ms=>events.filter(e=>e.at<=ms*48).at(-1);
  assert.equal(at(16900).tongue,0);
  assert.equal(at(17500).p,0);
  assert.ok(at(17924).tongue>0);
  assert.equal(at(17925).tongue,0);
  assert.deepEqual(score.slice(24,27).map(n=>n.concert),["G5","A5","G5"]);
  assert.equal(at(23575).index,score[25].index);
  assert.equal(at(82400).q,0);
  // Tongue events split sample spans. Neither the ramp endpoints nor
  // the pre-attack movement of the jaw should jump across those splits.
  assert.equal(at(3300).index,score[0].index);
  assert.equal(at(3300).b,at(3325).a);
  assert.equal(at(3320).a,at(3300).a);
  assert.equal(at(3320).b,at(3300).b);
  // Let written F go, then play the four notes under the rubato
  // slur with no fresh contact after the initial G.
  assert.equal(at(5474).tongue,.010);
  assert.ok(events.filter(e=>e.at>=5490*48 && e.at<7998*48)
    .every(e=>e.tongue===0 && e.p>1620));
  for(const [start,end] of [[3295,4230],[8000,10555]]){
    assert.equal(at(start-1).tract,1024);
    assert.equal(at(start).tract,1072);
    assert.equal(at(end-1).tract,1072);
    assert.equal(at(end).tract,1024);
  }
  // Hold support right up to the register change. During the tied G
  // the jaw must relax as the pressure falls, without a fresh attack.
  assert.ok(at(3300).a<.00048 && at(3350).a-at(3300).a>.00010);
  assert.ok(at(16900).p<at(16000).p && at(16900).a>at(16000).a);
  assert.equal(at(40684).tongue,0);
  assert.ok(at(40685).tongue>0);
  assert.equal(at(40702).tongue,.010);
  assert.equal(at(40720).tongue,0);
  assert.equal(score[0].frame,2510*48);
  for(const t of [18380,63345,68760]){
    assert.equal(at(t-50).tract,2064);
    assert.equal(at(t+120).tract,1024);
  }
  assert.equal(at(68743).close,0);
  assert.equal(at(68744).close,0b10010100);
  assert.equal(at(68755).close,0);
  assert.equal(score[47].attack,"tie");
  assert.equal(score[47].index,score[46].index);
  assert.deepEqual(score.slice(48,51).map(n=>n.attack),["breath","tenuto","tenuto"]);
  assert.ok(events.filter(e=>e.at>=45350*48&&e.at<45930*48)
    .every(e=>e.tongue===0&&e.p>1620&&e.index===score[47].index));
  assert.equal(at(46200).p,0);
  // The two brushes after the fresh breath differ in strength.
  assert.ok(at(47053).tongue>at(47584).tongue);
  for(const t of [47065,47595]){
    assert.ok(at(t-12).tongue>.005 && at(t-12).tongue<.009);
    assert.equal(at(t).tongue,0);
  }
  for(const attack of [19810,46560,54890]){
    assert.equal(at(attack-181).tract,1024);
    assert.equal(at(attack-180).tract,2048);
    assert.ok(at(attack-91).tongue>0);
    assert.equal(at(attack-90).tongue,0);
    assert.equal(at(attack-41).tract,2048);
    assert.equal(at(attack-40).tract,1024);
  }
  for(const [i,e] of events.entries()){
    assert.ok(e.a>=.0004 && e.b>=.0004 && e.a<=.00065 && e.b<=.00065);
    if(!i)continue;
    const prev=events[i-1];
    if(Math.floor(e.at/1200)===Math.floor(prev.at/1200)){
      assert.equal(e.a,prev.a);
      assert.equal(e.b,prev.b);
    }else assert.equal(e.a,prev.b);
  }
});

test("G3 · refuse a different room parent, air card or probe clock",()=>{
  const take={flags:warm,signature,frames,rate};
  const room={room:"salon",channels:2,parent:"one"};
  verify(take,warm,room,"one");
  assert.throws(()=>verify(take,warm,{...room,channels:1},"one"));
  assert.throws(()=>verify(take,warm,room,"two"));
  assert.throws(()=>verify(take,ambient,room,"one"));
  for(const change of [{rate:44100},{frames:frames-1},{signature:"old"}])
    assert.throws(()=>verify({...take,...change},warm,room,"one"));
});

test("G0 · radiation packet preserves the padded history and observer delay",()=>{
  const ports=new Float32Array(51*25),incident=new Float32Array(51);
  ports[23]=1;ports[49*25+23]=-2;incident[50]=3;
  const data=packets(ports,incident,[0,1]);
  const masks=new Uint32Array(data.buffer);
  assert.equal(masks[0],1<<23);
  assert.equal(data[334],0);assert.equal(data[335],1);assert.equal(data[384],-2);
  assert.equal(masks[385],(1<<23)|(1<<25));
  assert.equal(data.at(-1),3);
  assert.throws(()=>packets(ports,incident,[2]),/Missing/);
});

test("G3/G5 · 14K at three gauges, old voice control and receiver",()=>{
  const a=run(warm),b=run(warm,score,false,true);
  assert.equal(hash(a.signal),hash(b.signal));
  assert.equal(hash(a.attack),hash(b.attack));
  const recut=run(gold),foil=run(thin),uncut=run(solid);
  const second=s=>hz(s.signal.subarray(3.6*rate,4*rate));
  assert.ok(Math.abs(second(recut)-554.365)<16);
  // The new tongue posture lets the recut solid blade reach the
  // upper register, still flat. It falls back at 9.5 s (tosca_take.py).
  assert.ok(Math.abs(second(foil)-526)<3, String(second(foil)));
  assert.notEqual(hash(recut.signal),hash(foil.signal));
  assert.notEqual(hash(recut.signal),hash(a.signal));
  const energy=s=>s.signal.subarray(2.5*rate).reduce((n,x)=>n+x*x,0);
  assert.ok(energy(uncut)>0 && energy(uncut)<energy(recut)*.001);
  assert.throws(()=>solve({flags:2**30,length:128}),/layout mismatch/);
});

test("G0 · refuse ambiguous material words, empty scores and partial blocks before solving",()=>{
  for(const flags of [NaN,-1,2**32+warm,warm+.5])
    assert.throws(()=>solve({flags,length:128}),/32-bit/);
  for(const length of [NaN,0,-128,129,frames+128])
    assert.throws(()=>solve({length}),/whole 128-frame blocks/);
  assert.throws(()=>solve({notes:[],length:128}),/Empty score/);
  let blocks=0;
  solve({length:128,observe:()=>blocks++});
  assert.equal(blocks,1);
});

test("G0 · integer audio boundaries, overlapping review windows",()=>{
  let i=0,count=0;
  while(i<frames){
    const b=bounds(i);
    assert.equal(b.start,i);
    assert.ok(b.end>i && b.end<=frames);
    assert.equal(b.from%240,0);
    assert.equal(b.to%8,0);
    assert.ok(b.from<=Math.max(0,i-rate/2-4096));
    assert.ok(b.to>=Math.min(frames,b.end+rate/2));
    assert.equal(b.begin,Math.max(0,i/1000-119));
    count+=b.end-i;
    i=b.end;
  }
  assert.equal(count,3955200);
});
