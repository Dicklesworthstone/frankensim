import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// Exercise the exact file the browser loads, without a mock audio processor.
const binary = new WebAssembly.Module(readFileSync(new URL("../src/clarinet/wind.wasm", import.meta.url)));
const stride = 495;
function setup(flags = 1) {
  const api = new WebAssembly.Instance(binary, {}).exports;
  const view = (p, n) => new Float32Array(api.memory.buffer, p, n);
  const ptr = api.wind_init(flags, .5);
  assert.ok(ptr);
  assert.equal(ptr, api.wind_geometry());
  const header = view(ptr, 10);
  const body=flags&(1<<28)?30:((flags>>>23)&3)===1?50:88;
  const sections=body+(flags&1)+((flags&262144)?(flags&(1<<25)?5:6):0);
  assert.deepEqual([...header.slice(0, 8)], [19, 48000, 128, 8, stride, 152, 24, sections]);
  const blade = view(ptr + 40 + 16 * (sections + 24), 2 + 136 * 13).slice();
  function play(pressure, tongue = 0) {
    const offset = api.wind_block(api.wind_fingering(3), pressure, .0005, tongue);
    assert.ok(offset);
    return view(offset, 128 + stride * 16);
  }
  return {api, blade, play};
}
const row = (block, i = 15) => block.subarray(128 + i * stride, 128 + (i + 1) * stride);

test("G3 · the moving stand preserves the other receivers, source and probe timing", () => {
  const a=setup(111452176).api,b=setup(111452176).api;
  const pose=[0,.45,0,.45,0,.45,0,.45];
  assert.equal(a.wind_stand(...pose,1200),0);
  assert.equal(a.wind_stand(...pose.slice(0,6),0,.31),0);
  assert.equal(a.wind_stand(...pose.slice(0,6),NaN,.45),0);
  assert.equal(a.wind_stand(...pose.slice(0,6),0,.65),0);
  const data=128+stride*16,stand=data+34*128;
  // Before the reed starts only the breath sounds. Its high frequencies
  // are where the movable receiver's cubic interpolation is weakest.
  let breath=0,air=0,diff=0,power=0,change=0;
  for(let k=0;k<300;k++){
    if(k===0)assert.ok(a.wind_stand(...pose,0));
    if(k===285)assert.ok(a.wind_stand(0,.45,0,.45,.02,.43,.04,.41));
    const play=api=>new Float32Array(api.memory.buffer,api.wind_block(api.wind_fingering(3),1850,.0004,0),stand+256);
    const x=play(a),y=play(b);
    assert.deepEqual(x.subarray(0,128),y.subarray(0,128));
    assert.deepEqual(x.subarray(data,stand),y.subarray(data,stand));
    for(let j=0;j<16;j++)assert.deepEqual(row(x,j).subarray(0,493),row(y,j).subarray(0,493));
    for(let j=0;j<128;j++){
      assert.equal(y[stand+j],y[data+j]);
      assert.equal(y[stand+128+j],y[data+256+j]);
      const d=(x[stand+j]-x[data+j])**2;
      if(k<45){breath+=d;air+=x[data+j]**2;}
      else if(k>=285)change+=d;
      else if(k>=240){diff+=d;power+=x[data+j]**2;}
    }
  }
  assert.ok(air>0 && breath/air<2e-4,`breath ${breath/air}`);
  assert.ok(power>0 && diff/power<1e-6 && change>diff,`note ${diff/power}`);
});

test("G1/G3 · moving pressure and lip are invariant to packet splits, including contact and a knee", () => {
  const a=setup(111452176).api, b=setup(111452176).api;
  assert.equal(a.wind_release_frames(),240);
  assert.equal(b.wind_span(0,129,0,0,0,1200,0,400,.0004,.0005),0);
  assert.equal(b.wind_span(0,128,0,0,1100,1200,0,400,.0004,.0005),0);
  assert.equal(b.wind_span(0,128,0,0,0,1200,0,NaN,.0004,.0005),0);
  const step=(api,t,cuts)=>{
    let pos=0;
    const pressure=[0,1400,2300,3000],lip=[.0004,.00047,.00039,.00043];
    const times=[t,...cuts,1200,1781,2400,2503,t+128].filter(x=>x>=t&&x<=t+128).sort((a,b)=>a-b);
    for(let j=1;j<times.length;j++) {
      const n=times[j-1],k=Math.floor(n/1200);
      if(times[j]===n)continue;
      if(n%1200===0)assert.ok(api.wind_stand(.01*k,.45,.01*(k+1),.45,.01*(k+2),.45,.01*(k+3),.45));
      pos=api.wind_span(n-t,times[j]-t,api.wind_fingering(n<2503?3:7),n<1781 ? .2 : 0,n%1200,1200,
        pressure[k],pressure[k+1],lip[k],lip[k+1]);
      assert.ok(pos);
    }
    return new Float32Array(api.memory.buffer,pos,37*128+16*stride);
  };
  for(let t=0;t<3500;t+=128) {
    const one=step(a,t,[]),many=step(b,t,[t+1,t+27,t+93]);
    assert.deepEqual(one,many);
    if(t===0) assert.equal(row(one,0)[0],Math.fround(1400*2.5/3600));
    if(t===1920) {
      assert.ok(row(one,12)[10]<0); // 2016, still in contact
      assert.equal(Math.abs(row(one,13)[10]),0); // 2024, released
    }
  }
});

test("G3 · full-rate pressure taps follow the bore and barrel pull", () => {
  for(const flags of [0, 262144, 262145, 8388608 | 262145, (1<<25)|1, (5<<23)|262144]) {
    const {api,play}=setup(flags);
    const h=new Float32Array(api.memory.buffer,api.wind_geometry(),10);
    const fourC=flags&(1<<25);
    const entry=new Float32Array(api.memory.buffer,api.wind_geometry()+40,4);
    const span=fourC?.038:.0446;
    const tip=(flags&262144)?.030:.030*entry[1]/span;
    const barrel=(fourC?.0897:.0896)+((flags&1)?.00279:0)-.01805+.0205-((flags&262144)?0:span-entry[1]);
    const start=128*(6+26)+16*stride;
    for(let i=0;i<40;i++)play(1800);
    const output=play(1800);
    const taps=new Float32Array(output.buffer,output.byteOffset+4*start,3*128);
    for(let i=0;i<16;i++) {
      const s=row(output,i);
      for(const [j,x] of [tip,barrel].entries()) {
        const u=x*152/h[8],k=Math.floor(u),a=u-k;
        const expected=(1-a)*s[13+k]+a*s[14+k];
        assert.ok(Math.abs(taps[j*128+8*i]-expected)<.003);
      }
      assert.equal(taps[256+8*i],s[214]);
    }
    for(let j=0;j<3;j++)assert.ok(new Set(taps.subarray(j*128,(j+1)*128)).size>120);
  }
});

test("G0 · physical geometry, quiet rest and rejected commands", () => {
  const {api, blade, play} = setup();
  assert.equal(api.wind_init(0, NaN), 0);
  assert.equal(api.wind_init(1024 | 16, .5), 0);
  assert.equal(api.wind_fingering(33), -1); // JavaScript reads i32 as signed.
  assert.equal(new Set(Array.from({length:33},(_,i)=>api.wind_fingering(i))).size,33);
  assert.equal(api.wind_block(1 << 24, 1800, .0004, 0), 0);
  assert.equal(api.wind_voice(1), 0);
  assert.ok(Math.abs(blade[0] - 80.75e-6) < 1e-8);
  assert.ok(Math.abs(blade[1] - .84854) < .0001);
  assert.ok(Math.abs(blade[4] - .00115) < 1e-9 && blade[5] === 1);
  assert.ok(Math.abs(blade.at(-13) - .0675) < 1e-8 && blade.at(-10) === 0);
  // At zero drive and constant rest gap, lifting keys cannot invent air motion.
  const p = api.wind_block(api.wind_fingering(3), 0, .0004, 0);
  const silent = new Float32Array(api.memory.buffer, p, 128);
  assert.ok(silent.every(x => x === 0));
  const active = row(play(1800));
  assert.ok(active[166] > 0 && active[166] < 1 && active[167] === 0);
});

test("G0/G3 · the alternate hole survey moves the vent, changes the sound and preserves the chart", () => {
  const a=setup(2408448), b=setup(2408448|8388608);
  const ptr=b.api.wind_geometry();
  const sections=new Float32Array(b.api.memory.buffer,ptr,10)[7];
  const vent=new Float32Array(b.api.memory.buffer,ptr+40+16*(sections+23),4);
  assert.deepEqual([...vent],[.1565,.0015,.0125,.00753].map(Math.fround));
  for(let i=0;i<33;i++)assert.equal(a.api.wind_fingering(i),b.api.wind_fingering(i));
  let dry,other;
  for(let i=0;i<105;i++) {
    dry=a.play(2575,i<13?.2:0).subarray(0,128);
    other=b.play(2575,i<13?.2:0).subarray(0,128);
  }
  assert.ok(other.every(Number.isFinite) && other.some(x=>Math.abs(x)>.001));
  assert.notDeepEqual(dry,other);
});

test("G0/G3 · measured cutting patterns load closed cavities and open vents at fixed fingering", () => {
  function branch(body) {
    const {api}=setup(2408449|(body<<23));
    const ptr=api.wind_geometry(), sections=95;
    const raw=new Float32Array(api.memory.buffer,ptr+40+16*sections,24*4).slice();
    const keys=new Float32Array(api.memory.buffer,ptr+40+16*(sections+24)+4*(2+136*13),5*24+4);
    const cuts=keys.slice(3*24+4);
    assert.equal(keys[46],Math.fround(body ? .0045 : .00425));
    assert.equal(cuts[1],Math.fround(.0044*[0,0,.375,.5][body]));
    assert.equal(cuts[31],Math.fround(body ? .0044 : 0)); // left index
    assert.equal(cuts[47],0); // metal register tube
    const peaks=[0,api.wind_fingering(5)].map(mask=>{
      const address=api.wind_pulse(mask,true);
      assert.ok(address);
      return new Float32Array(api.memory.buffer,address,1024).slice();
    });
    return {raw,peaks,api};
  }
  const a=branch(0), b=branch(2), c=branch(3);
  for(const other of [b,c]) {
    assert.deepEqual(a.raw,other.raw);
    for(let i=0;i<2;i++) {
      const r=other.peaks[i];
      assert.ok(r.every(Number.isFinite));
      assert.deepEqual(r.slice(0,32),a.peaks[i].slice(0,32));
      assert.ok(r.some((x,j)=>Math.abs(x-a.peaks[i][j])>100));
    }
  }
  assert.notDeepEqual(b.peaks,c.peaks);
  assert.equal(a.api.wind_init(1<<26,.5),0);
  assert.equal(a.api.wind_init(1<<28,.5),0);
  for(const [mask,original] of [[2,b],[3,c]]) {
    const {api}=setup(2408449|(mask<<23)|(1<<28));
    const ptr=api.wind_geometry();
    const [span]=new Float32Array(api.memory.buffer,ptr+40+16*(37+24)+4*(2+136*13+74),1);
    assert.equal(span,Math.fround(.0299));
    const p=api.wind_pulse(0,true);
    assert.ok(p);
    const impulse=new Float32Array(api.memory.buffer,p,1024);
    assert.ok(impulse.every(Number.isFinite));
    assert.ok(impulse.some((v,k)=>Math.abs(v-original.peaks[0][k])>100));
  }
});

test("G0 · the lip gesture reaches each spring or beam preload limit without extrapolation", () => {
  for (const [reed, minimum] of [[0,.00016],[16384,.00016],[8192,.00025],[24576,.00025],[67117056,.00030],
      [(1<<25)|8192,.000325],[(1<<25)|24576,.000325],[(1<<25)|67117056,.0004]]) {
    const {api} = setup(reed);
    const at = (gap) => api.wind_block(0, 2400, gap, 0);
    assert.equal(api.wind_minimum_rest(), minimum);
    assert.equal(at(minimum - 1e-9), 0);
    assert.ok(at(minimum));
    assert.equal(at(.000650001), 0);
    assert.ok(at(.00065));
  }
});

test("G1/G3 · moving the lip changes the load and free length at fixed tip gap", () => {
  const forward=1<<27, fourC=(1<<25)|67117056;
  // Independent dense curvature matrix solution, 34 sections at 1 mm.
  // The experimental .40 N was a different apparatus, not a target.
  for(const [location,force,start,floor] of [[0,5.3982,9,.0004],[forward,1.7756,7.5,.0003]]) {
    const {api}=setup(fourC|location|4194304);
    assert.equal(api.wind_minimum_rest(),floor);
    const pads=api.wind_fingering(3);
    const base=api.wind_geometry();
    const n=new Float32Array(api.memory.buffer,base,10)[7];
    const patch=new Float32Array(api.memory.buffer,base+40+16*(n+24)+4*(2+136*13+124),2);
    assert.ok(Math.abs(1000*patch[0]-start)<1e-6 && Math.abs(1000*patch[1]-start-5)<1e-6);
    const ptr=api.wind_block(pads,0,.0004,0);
    assert.ok(ptr);
    const s=row(new Float32Array(api.memory.buffer,ptr,128+16*stride));
    assert.ok(Math.abs(s[422]-force)<.0001);
    assert.equal(s[423],s[2]);
    assert.equal(s[4],0);
    let area=0;
    const y=k=>Math.max(0,s[333+k]);
    for(let k=3;k<Math.floor(start);k++)area+=(y(k)+y(k+1))*.5;
    if(start===7.5)area+=(3*y(7)+y(8))/8;
    assert.ok(Math.abs(s[421]-area/(start-3))<1e-10);
    assert.equal(api.wind_init(forward,.5),0);
  }
});

test("G2/G3 · the vent suppresses the first impedance peak without disturbing the player", () => {
  const {api,play}=setup(8|262144);
  const other=setup(8|262144);
  assert.equal(api.wind_pulse(0,false),0);
  function impedance(mask) {
    const x=new Float32Array(32768);
    for(let n=0;n<x.length;n+=1024) {
      const ptr=api.wind_pulse(mask,n===0);
      assert.ok(ptr);
      x.set(new Float32Array(api.memory.buffer,ptr,1024),n);
      assert.deepEqual(play(1800),other.play(1800));
    }
    // Direct quadrature, independent of the browser FFT.
    return hz=>{
      let re=0,im=0;
      for(let k=0;k<x.length;k++) {
        const phase=2*Math.PI*k*hz/144000;
        re+=x[k]*Math.cos(phase);
        im-=x[k]*Math.sin(phase);
      }
      return Math.hypot(re,im);
    };
  }
  const closed=impedance(0);
  assert.equal(api.wind_pulse(1,false),0);
  const vented=impedance(1<<23);
  assert.ok(closed(149.5)>10*closed(300));
  assert.ok(vented(149.5)<.2*closed(149.5));
  assert.ok(vented(446)>5*vented(149.5));
});

test("G3 · exterior feedback changes the bore only with multiple open chimneys", () => {
  const reference = 1 | 16384 | 32768 | 262144;
  const plain = setup(reference).api, coupled = setup(reference | 2097152).api;
  function response(api, mask) {
    const p = api.wind_pulse(mask, true);
    assert.ok(p);
    return new Float32Array(api.memory.buffer, p, 1024).slice();
  }
  for (const mask of [0, 1, 1 << 23])
    assert.deepEqual(response(plain, mask), response(coupled, mask));
  const mask = plain.wind_fingering(9);
  const a = response(plain, mask), b = response(coupled, mask);
  assert.deepEqual(a.slice(0, 64), b.slice(0, 64));
  assert.ok(a.some((v,i)=>Math.abs(v-b[i]) > 100));
  assert.ok(b.every(Number.isFinite));
});

test("G3 · bore air reverses during compression on the lowest fingering", () => {
  const {api}=setup(49153);
  let forward=false, reverse=false;
  for(let b=0;b<141;b++) {
    const ptr=api.wind_block(0,2575,.0004,b<13?.2:0);
    assert.ok(ptr);
    if(b<100)continue;
    const data=new Float32Array(api.memory.buffer,ptr,128+16*stride);
    for(let n=0;n<16;n++) {
      const s=row(data,n);
      if((s[13+76]+s[13+77])/2>100){
        forward ||= s[401+9]>1e-5;
        reverse ||= s[401+9]<-1e-5;
      }
    }
  }
  assert.ok(forward && reverse);
});

test("G3 · changing disk clearance only loads open padded chimneys", () => {
  const {api}=setup();
  assert.equal(api.wind_init(3<<16,.5),0);
  function gaps(flag) {
    const ptr=api.wind_init(49153|flag,.5);
    const h=new Float32Array(api.memory.buffer,ptr+40+16*(89+24)+4*(2+136*13),49);
    assert.ok(Math.abs(h[46]-.00425)<1e-9);
    assert.ok(Math.abs(h[47] - (flag === 65536 ? .001 : .00135)) < 1e-9);
    const pcm=[];
    for(let i=0;i<72;i++) {
      const p=api.wind_block(i<48?0:1,2575,.0004,0);
      assert.ok(p);
      pcm.push(...new Float32Array(api.memory.buffer,p,128));
    }
    assert.ok(pcm.every(Number.isFinite));
    return pcm;
  }
  const low=gaps(65536), high=gaps(131072);
  assert.deepEqual(low.slice(0,48*128),high.slice(0,48*128));
  assert.ok(low.slice(48*128).some((x,i)=>Math.abs(x-high[i+48*128])>.001));
});

test("G3 · tongue loading damps an ongoing tone and releases it at fixed breath", () => {
  function touch(flags) {
    const {play, blade} = setup(flags);
    let during = 0, after = 0;
    for (let i = 0; i < 300; i++) {
      const block = play(1800, i < 13 || (i >= 200 && i < 213) ? .2 : 0);
      for (let j = 0; j < 16; j++) {
        const s = row(block, j);
        assert.equal(s[12], block[8 * j]);
        assert.ok(Math.abs(s[6] + blade[0] * (s[214] - s[1])) < 1e-6);
        assert.ok(Math.abs(s[5] + blade[0] * s[3]) < 1e-10);
        if (i >= 209 && i < 213) {
          assert.ok(Math.abs(s[10] + .2 * blade[1]) < 1e-6);
          assert.equal(s[331] > 10e-6, flags === 1);
          during += s[1] ** 2;
        } else if (i >= 270) {
          assert.ok(s[10] === 0 && s[331] < 5e-6 && s[0] === 1800);
          after += s[1] ** 2;
        }
      }
    }
    assert.ok(after / (16 * 30) > 100 ** 2);
    return during;
  }
  assert.ok(touch(1) < .1 * touch(4097));
});

test("G3 · voicing changes the upstream load without restarting the reed", () => {
  const {api, play} = setup();
  for (let i = 0; i < 70; i++) play(1800, i < 13 ? .2 : 0);
  for (const [code, id, count] of [[16, 2, 40], [1024, 4, 44], [48, 0, 0]]) {
    assert.ok(api.wind_voice(code));
    for (let i = 0; i < 15; i++) {
      const s = row(play(1800));
      assert.ok(s[0] === 1800 && s[10] === 0);
      if (i === 6) assert.ok(s[241] >= .5 && s[241] < .8);
      if (i === 14) {
        assert.deepEqual([...s.slice(240, 243)], [id, 1, count]);
        assert.ok(s.slice(243, 243 + count).every(x => x > 0));
        assert.ok(s.slice(287 + count, 331).every(x => x === 0));
      }
    }
  }
});

test("G0/G3 · the airway probe follows the 12 scans and disconnects the lung at a load change", () => {
  const rows=readFileSync(new URL("../../../data/instruments/descriptions/players/kaburagi2021-saxophonists-tract-area-functions.tsv",import.meta.url),"utf8").split("\n");
  const lengths=rows.find(s=>s.startsWith("# tract_length_cm")).split("\t").slice(1).map(Number);
  const scans=rows.filter(s=>/^\d/.test(s)).map(s=>s.split("\t").slice(1).map(Number));
  const codes=[1056,1072,2064,0,16,32,2080,2096,3072,3088,3104,3120];
  const extended=1<<29;
  for (const tree of [0,extended]) {
    const {api,play}=setup(1|tree);
    for (const code of [...codes,2048,1024,48]) {
      assert.ok(api.wind_voice(code));
      for (let i=0;i<14;i++) play(1800);
      const s=row(play(1800));
      assert.ok(s.every(Number.isFinite));
      assert.equal(s[241],1);
      const j=codes.indexOf(code);
      if(j>=0) {
        assert.equal(s[424],Math.fround(lengths[j]/100));
        assert.equal(s[425],Math.fround((j<6?22:24)/1e6));
        assert.deepEqual([...s.slice(243,283)],scans.map(r=>Math.fround(r[j]*1e-4)));
        assert.ok(s[426]!==0);
      }
      if(j>=0&&tree) {
        const n=s[428];
        assert.ok(s[427]>.25 && s[427]<.30 && n>48 && n<=64);
        assert.ok(s.slice(429,429+n).some(x=>x!==0));
        assert.ok(s.slice(429+n,493).every(x=>x===0));
      } else assert.ok(s.slice(427,493).every(x=>x===0));
      if(code===48)assert.ok(s.slice(424,493).every(x=>x===0));
      assert.deepEqual([...s.slice(493)],[0,Math.fround(.45)]);
    }
  }
  for(const code of [0,16,1024,2048,48]) {
    const a=setup(code),b=setup(code|extended);
    for(let i=0;i<45;i++){ a.play(1800); b.play(1800); }
    const dry=v=>v.play(1800).slice(0,128);
    if(code===0||code===16)assert.notDeepEqual(dry(a),dry(b));
    else assert.deepEqual(dry(a),dry(b));
  }
});

test("G0 · the beam exposes tip-first clearances and unilateral seat loads", () => {
  const {api, play} = setup(8193);
  assert.equal(api.wind_init(8195, .5), 0);
  assert.equal(api.wind_init(8193 | 512, .5), 0);
  let min = Infinity, max = -Infinity, seated = false;
  for (let i = 0; i < 72; i++) {
    const block = play(2600, i < 13 ? .2 : 0);
    for (let j = 0; j < 16; j++) {
      const s = row(block, j);
      assert.equal(s[332], 34);
      assert.equal(s[333], s[2]);
      assert.ok(s.slice(333).every(Number.isFinite));
      assert.ok(s.slice(367,401).every(x => x >= 0));
      seated ||= s.slice(367,401).some(x => x > 0);
      min = Math.min(min, s[2]);
      max = Math.max(max, s[2]);
    }
  }
  assert.ok(seated && max - min > .0001);
});

test("G0/G3 · both side passages follow the bending reed, including closure", () => {
  const base = 8193 | 32768;
  const sealed = setup(base), moving = setup(base | 4194304);
  let flowing = false, shut = false;
  for (let n = 0; n < 60; n++) {
    const tongue = n < 13 ? .2 : 0;
    const a = row(sealed.play(2575, tongue));
    assert.equal(a[420], 0);
    assert.equal(a[421], -1);
    const block = moving.play(2575, tongue);
    for (let j = 0; j < 16; j++) {
      const s = row(block, j);
      const gaps = Array.from(s.slice(336,342), g => Math.max(g,0));
      let integral = 0;
      for (let k = 0; k < 4; k++) integral += (gaps[k]+gaps[k+1])/2;
      integral += (3*gaps[4]+gaps[5])/8;
      assert.ok(Math.abs(s[421]-integral/4.5) < 1e-10);
      if (s[421] === 0) {
        assert.equal(s[420], 0);
        shut = true;
      }
      flowing ||= s[420] > 1e-5 && s[4] > s[420];
    }
  }
  assert.ok(flowing && shut);
});

test("G3 · Rico uses its fitted rectangular blade both on screen and in motion", () => {
  const {api,blade,play}=setup(24577);
  assert.equal(api.wind_init(24577|2,.5),0);
  assert.equal(api.wind_init(24577|512,.5),0);
  const wet=setup(8193);
  assert.notEqual(blade[0],wet.blade[0]);
  assert.ok(Math.abs(blade[3]-.0065)<1e-9);
  assert.ok(Math.abs(blade[6]-.000095)<1e-6 && blade[6]===blade[14]);
  assert.ok(Math.abs(blade[6+68*13]-.0022633)<1e-9);
  const rico=row(play(1800)),v12=row(wet.play(1800));
  assert.equal(rico[332],34);
  assert.ok(rico[331]>0 && rico[331]<v12[331]);
  assert.notEqual(rico[333],v12[333]);
});

test("G3 · room microphones share the direct arrival and hear distinct reflections", () => {
  const {api} = setup(16385);
  const ptr = api.wind_stereo();
  assert.ok(ptr && ptr === api.wind_stereo());
  const [length, rt60] = new Float32Array(api.memory.buffer, ptr, 2);
  assert.ok(rt60 > .3 && rt60 < .4 && length > rt60 * 48000);
  const pair = new Float32Array(api.memory.buffer, ptr + 8, length * 2);
  const [l, r] = [pair.subarray(0, length), pair.subarray(length)];
  const arrival = l.findIndex(x => Math.abs(x) > 1e-4);
  assert.ok(arrival > 200 && arrival < 220);
  assert.ok(pair.every(Number.isFinite));
  assert.deepEqual(l.slice(0, arrival + 5), r.slice(0, arrival + 5));
  assert.ok(l.some((x, i) => Math.abs(x - r[i]) > .001));
});

test("G3 · an opening tone hole radiates at both receivers with its own delay", () => {
  const {api}=setup(1|16384|32768);
  const tail = 128 + 16 * stride;
  const first=[Infinity,Infinity];
  let bellPeak=0;
  for(let block=0;block<110;block++) {
    const offset=api.wind_block(api.wind_fingering(block<90?0:3),2575,.0004,block<13?.2:0);
    assert.ok(offset);
    const s=new Float32Array(api.memory.buffer,offset,tail+384);
    for (let i=0;i<128;i++) {
      for (let j=0;j<2;j++) {
        const total=s[(j===0?0:tail)+i],bell=s[tail+128*(j+1)+i];
        if(block<90) assert.equal(total,bell);
        if(Math.abs(total-bell)>1e-6) first[j]=Math.min(first[j],128*(block-90)+i);
        bellPeak=Math.max(bellPeak,Math.abs(bell));
      }
    }
  }
  assert.ok(bellPeak>.01);
  assert.ok(first[1]>0 && first[1]<first[0] && first[0]<200, String(first));
});

test("G3 · moving the spot mic preserves the source and recovers each reference track",()=>{
  const {api}=setup(2408449), control=setup(2408449).api;
  const side=128+16*stride, spot=side+29*128;
  for (const [x,z] of [[NaN,.4],[0,.37],[-.65,.11],[1.01,0],[0,Infinity]]) {
    assert.equal(api.wind_spot(x,z),0);
  }
  let difference=0;
  for(let i=0;i<120;i++) {
    if(i===60)assert.equal(api.wind_spot(0,.45),1);
    if(i===90)assert.equal(api.wind_spot(.5,0),1);
    const run=s=>new Float32Array(s.memory.buffer,s.wind_block(s.wind_fingering(3),2575,.0004,i<13?.2:0),spot+256);
    const s=run(api), ref=run(control);
    assert.deepEqual(s.subarray(0,spot),ref.subarray(0,spot));
    if(i<60)for(let j=0;j<128;j++)difference+=Math.abs(s[spot+j]-s[j]);
    if(i<64 || (i>=90&&i<94))continue;
    const total=i<90?side:0, bell=i<90?side+256:side+128;
    assert.deepEqual(s.subarray(spot,spot+128),s.subarray(total,total+128));
    assert.deepEqual(s.subarray(spot+128),s.subarray(bell,bell+128));
  }
  assert.ok(difference>1);
});

test("G3 · the two map pins recover the signed low-band pressure from the outgoing flows",()=>{
  const {api}=setup(311297|2097152);
  const width=26, count=384*width, tail=128+16*stride;
  assert.equal(api.wind_field(),0);
  const ptr=api.wind_sources();
  assert.ok(ptr);
  const mapInput=new Float32Array(api.memory.buffer,ptr,count);
  const history=new Float32Array((384+12)*width);
  const mics=[new Float32Array(128*110),new Float32Array(128*110)];
  const plane=201*86;
  const residual=[0,0],power=[0,0];
  // 1.4 kHz Blackman-windowed sinc, applied independently to the PCM.
  const lp=Array.from({length:97},(_,i)=>{
    const x=(i-48)*Math.PI*2*1400/48000,t=i*Math.PI/48;
    return (x?Math.sin(x)/x:1)*(.42-.5*Math.cos(t)+.08*Math.cos(2*t));
  });
  const dc=lp.reduce((a,b)=>a+b,0);
  for(let block=0;block<110;block++){
    const offset=api.wind_block(api.wind_fingering(block<64?0:3),2575,.0004,block<13?.2:0);
    assert.ok(offset);
    const b=new Float32Array(api.memory.buffer,offset,tail+(3+width)*128);
    mics[0].set(b.subarray(0,128),128*block);
    mics[1].set(b.subarray(tail,tail+128),128*block);
    history.copyWithin(0,128*width);
    history.set(b.subarray(tail+384),268*width);
    if(block<4)continue;
    mapInput.set(history.subarray(0,count));
    const field=new Float32Array(api.memory.buffer,api.wind_field(),2*plane);
    // Twelve samples of look-ahead for the 10-sample audio decimator delay.
    const t=128*block+127-12-49+10;
    for(const [ch,pin] of [60*201+150,15*201+100].entries()){
      if(block<64)assert.equal(field[pin],0);
      const target=lp.reduce((p,w,j)=>p+w*mics[ch][t+j-48]/dc,0);
      power[ch]+=target*target;
      residual[ch]+=(field[pin]+field[pin+plane]-target)**2;
    }
  }
  power.forEach((v,i)=>assert.ok(v>0 && Math.sqrt(residual[i]/v)<.03));
});
