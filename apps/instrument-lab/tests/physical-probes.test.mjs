import test from "node:test";
import assert from "node:assert/strict";
import { pressureGrid } from "../src/acousticProbes.ts";
import { portWork } from "../src/plateMotion.ts";
import { closedOpenModes, hann, realSpectrum, pressureLines, peakFrequency } from "../src/pressureSpectrum.ts";

test("G1. A vented process line has an odd quarter-wave pressure profile", () => {
  const length=3.4, speed=340, harmonic=5, rate=800, n=256;
  const frequency=harmonic*speed/(4*length);
  const profile=Float32Array.from({length:21},(_,j)=>4*Math.cos(2*Math.PI*frequency*j*length/20/speed));
  const amplitudes=closedOpenModes(profile.length,7).project(profile);
  for (let m=0;m<amplitudes.length;m++) assert.ok(Math.abs(amplitudes[m]-(m===2 ? 4 : 0))<1e-6);
  const monitor=Float32Array.from({length:n},(_,i)=>2*Math.sin(2*Math.PI*frequency*i/rate));
  const pressure=pressureLines(n,80,2)(monitor);
  assert.ok(Math.abs(peakFrequency(pressure,rate/n,1,78,.01)-frequency)<1e-6);
  assert.equal(pressure[40],4);
});

test("G1/G5. A triggered transient agrees with a direct DFT at every requested bin", () => {
  const n=64, weights=hann(n,true);
  const v=Float32Array.from({length:50},(_,k)=>k<10 ? 0 : Math.exp((10-k)/11)*Math.sin(k));
  for (const recurrence of [false,true]) {
    const sample=realSpectrum(weights,{recurrence});
    for (const [offset,count] of [[-15,7],[0,33],[3,17],[-15,7]]) {
      const {re,im}=sample(v,offset,count);
      for (let k=0;k<count;k++) {
        let x=0,y=0;
        for (let j=0;j<n;j++) {
          const angle=2*Math.PI*j*k/n, u=weights[j]*(v[j+offset]??0);
          x+=u*Math.cos(angle);
          y-=u*Math.sin(angle);
        }
        assert.ok(Math.hypot(x-re[k],y-im[k])<1e-12);
      }
    }
  }
  assert.throws(()=>realSpectrum(new Float64Array(50)),RangeError);
});

test("G1. A pressure survey around a blower retains flight time from the measured arc", () => {
  const pulse=new Float32Array(80);
  pulse[0]=2;
  const air={rate:8000,speed:320,count:80,radius:.8,angles:[-60,0,60],positions:[],
    rays:[new Float32Array(80),pulse,new Float32Array(80)],plug:pulse,openings:[[0,0,0,1]]};
  const at=pressureGrid(air,[1.6],[0,Math.PI/6]);
  assert.deepEqual([...at(19,false,false)],[0,0]);
  assert.deepEqual([...at(20,false,false)],[1,.5]);
  assert.equal(at(40,false,true)[0],1.25);
  assert.ok(Math.abs(at(27,true,false)[0]-1/Math.sqrt(8))<1e-7);
  assert.equal(at.rebind({...air,radius:.9}),false);
  assert.equal(at.rebind({...air,sampleStride:2}),false);
  assert.throws(()=>pressureGrid(air,[0],[0]),RangeError);
});

test("G3. Regeneration at a drive port reduces net work regardless of seek order", () => {
  const relay=portWork(new Float32Array([6,-2,0,0,-1,2]),[2,0,1],.0025,2);
  assert.equal(relay(1,2).total,12.5);
  assert.equal(relay(0,2).work,10);
  assert.deepEqual(relay(1,2).values,[1000,3000,-1500]);
  assert.equal(relay(0,1).net,4000);
});
