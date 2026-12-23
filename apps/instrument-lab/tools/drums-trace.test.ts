import {test} from "bun:test";
import assert from "node:assert/strict";
import {Motion,RATE,type Meta,type Stroke} from "../src/drums/trace";

// Two independent shapes. Each moves exactly one point of the surface.
function trace(){
  const values:number[]=[];
  const block=(a:number[])=>{const start=2*values.length;values.push(...a);return [start,a.length,1,0];};
  const shapes=block([1,0,0,1]),motion=block(Array.from({length:180},(_,i)=>i%2?i*i:-i));
  const close=block([1,9,2,7,3,5,4,3, 9,1,5,3,1,5,-3,7]);
  const touch=block([0,0,7,1,7,3,2,4, 1,7,2,9,6,8,0,1]),empty=block([]);
  const head={rank:2,points:2,surfaces:["film"],pictures:90,air:{rank:0,waves:[]},
    at:{shapes,motion,close,touch,slow:empty,airShapes:empty,airMotion:empty,airClose:empty},
    scale:{shapes:[1,1],motion:[1,1],close:[1,1],touch:[.5,1]}} as Meta["pieces"][number];
  const meta={picture_frames:48,samples:4320,close_up_frames:4,touch_frames:4} as Meta;
  const strokes=[{t:200/RATE},{t:240/RATE}] as Stroke[];
  return new Motion(head,Int16Array.from(values),meta,strokes);
}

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
