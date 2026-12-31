import {expect,test} from "bun:test";
import {controller,fingering,gesture} from "../src/tin-whistle/controller";
import type {Held} from "../src/live/monophonicMidi";
import {decodeMidiExpression} from "../src/live/midiInput";

// G3. Assert the gestures the player receives. whistle-playable.mjs drives
// these through the browser and measures the actual jet and microphone.
function setup(){
  const legato:boolean[]=[];
  const held=new Map<string,Held>(),released:number[]=[];
  let air:number|undefined,cuts=0;
  const ports=controller(held,false,{
    available:()=>true,white:()=>false,outside:()=>{throw Error("Unexpected key");},
    change(pressed,velocity){
      if(pressed)legato.push(!!Array.from(held.values()).at(-1)?.read?.().legato);
      if(velocity!==undefined)released.push(velocity);
    },
    breath(value){air=value;},wheel(){cuts++;},
  });
  function attach(port:string){
    const input=ports(port,port);
    return {reset:input.reset,send(...data:number[]){input.accept(decodeMidiExpression(data)!,0);}};
  }
  const move=(k:Held)=>gesture(k.read!(),fingering(k.note,false)!);
  return {held,released,legato,attach,roll:()=>Array.from(held.values(),k=>move(k).roll),
    effort:()=>Array.from(held.values(),k=>move(k).effort),air:()=>air,cuts:()=>cuts};
}

test("CC92 from a separate controller leaves the wheel available for one cut",()=>{
  const p=setup(),a=p.attach("Keys"),b=p.attach("Feet");
  a.send(0x91,79,65);
  const depth=()=>Array.from(p.held.values())[0]!.read!().tremolo??0;
  b.send(0xb5,92,80);expect(depth()).toBe(80/127);
  a.send(0xb1,1,90);expect(p.cuts()).toBe(1);
  a.send(0xb1,92,120);expect(depth()).toBe(120/127);
  a.send(0xb1,121,0);expect(depth()).toBe(80/127);
  b.reset();expect(depth()).toBe(0);
  expect(p.cuts()).toBe(1);
});

test("an expression pedal on another channel works until its input becomes a second keyboard",()=>{
  const p=setup(),a=p.attach("Keys"),b=p.attach("Feet");
  a.send(0x91,79,65);
  const base=p.effort()[0]!;
  b.send(0xb5,11,0);expect(p.effort()).toEqual([0]);
  b.send(0xb5,11,75);expect(p.effort()[0]).toBeGreaterThan(0);
  expect(p.effort()[0]).toBeLessThan(base);
  b.send(0x95,74,65);expect(p.effort()[0]).toBe(base);
  b.send(0xb5,64,127);a.send(0x81,79,15);
  expect(p.held.size).toBe(1);
  b.reset();expect(p.held.size).toBe(0);
});

test("CC68 joins repeated notes on the member or manager, never a second keyboard",()=>{
  const p=setup(),a=p.attach("A"),b=p.attach("B");
  a.send(0x91,79,65);a.send(0xb0,68,64);a.send(0x91,79,65);
  b.send(0x91,79,65);
  a.send(0xb0,68,63);a.send(0xb1,68,127);
  a.send(0x91,79,65);a.send(0x92,79,65);
  a.send(0xb1,121,0);a.send(0x91,79,65);
  a.send(0xb1,68,127);a.reset();a.send(0x91,79,65);
  expect(p.legato).toEqual([false,true,false,true,false,false,false]);
});

test("all chromatic keys, CC74, pitch wheel and expression affect their own grip",()=>{
  const names="D5 E♭5 E5 F5 F♯5 G5 A♭5 A5 B♭5 B5 C6 C♯6 D6 E♭6 E6 F6 F♯6 G6 A♭6 A6 B♭6 B6 C7 C♯7 D7".split(" ");
  for(const eb of [false,true]){
    expect(names.map((_,i)=>fingering(74+i+Number(eb),eb))).toEqual(names);
    for(let i=0;i<128;i++)expect(names).toContain(fingering(i,eb)!);
  }
  const p=setup(),a=p.attach("MPE");
  a.send(0x91,75,100);a.send(0x92,78,40);
  a.send(0xb1,74,127);expect(p.roll()).toEqual([1,0]);
  a.send(0xe2,0,0);expect(p.roll()[1]).toBeCloseTo(-1);
  a.send(0xb1,11,0);expect(p.effort()[0]).toBe(0);
  a.send(0xb1,121,0);expect(p.roll()[0]).toBe(0);expect(p.effort()[0]).toBeGreaterThan(0);
});

test("D and E flat retain concert and compact fingering, white keys keep both registers",()=>{
  const fingers=["D5","E5","F♯5","G5","A5","B5","C♯6","D6","E6","F♯6","G6","A6","B6"];
  const scale=[0,2,4,5,7,9,11,12,14,16,17,19,21];
  for(const eb of [true,false])for(const root of [48,72]){
    expect(scale.map(n=>fingering(root+2+Number(eb)+n,eb))).toEqual(fingers);
    expect(scale.map(n=>fingering(root+n,eb,true))).toEqual(fingers);
    expect(fingering(root+1,eb,true)).toBeUndefined();
  }
  expect(fingering(38,false)).toBe("D5");
  expect(fingering(107,false)).toBe("B6");
  expect(fingering(129,false)).toBeUndefined();
});

test("two pedal catches survive independent reset, half pedal shortens the release stroke",()=>{
  const p=setup(),a=p.attach("Keys"),b=p.attach("Feet");
  a.send(0x91,79,66);a.send(0xb0,66,127);b.send(0xb5,66,127);
  a.send(0x81,79,80);a.send(0x92,81,71);a.send(0x92,81,0);
  expect(p.held.size).toBe(1);
  a.send(0xb0,121,0);expect(p.held.size).toBe(1);
  b.send(0xb5,64,34);b.send(0xb5,66,0);
  expect(p.held.size).toBe(0);
  expect(p.released.at(-1)).toBeCloseTo(80/127*(1-68/127),8);
  a.send(0x91,55,80);b.send(0xb0,64,127);a.send(0x81,55,90);
  b.reset();expect(p.held.size).toBe(0);
});

test("14-bit breath follows the last strip until its channel resets or its port disconnects",()=>{
  const p=setup(),a=p.attach("Wind"),b=p.attach("Strip");
  a.send(0xb2,2,50);a.send(0xb2,34,117);b.send(0xb5,2,0);
  expect(p.air()).toBe(0);
  b.send(0xb0,121,0);expect(p.air()).toBe(0);
  b.reset();expect(p.air()).toBe((50*128+117)/16383);
  a.send(0xb2,121,0);expect(p.air()).toBeUndefined();
});

test("MPE pressure, RPN bend range and expression stay local, reusing a channel clears poly pressure",()=>{
  const p=setup(),a=p.attach("A"),b=p.attach("B");
  // An MPE controller sends a note's pressure ahead of it.
  a.send(0xd1,0);a.send(0x91,79,70);b.send(0x91,79,70);
  const base=p.effort()[0]!;
  a.send(0xd1,100);a.send(0xa1,79,0);expect(p.effort()).toEqual([base,base]);
  a.send(0x91,79,70);expect(p.effort()[1]).toBeGreaterThan(base);
  a.send(0xd1,0);a.send(0xe1,0,80);const wide=p.effort()[1]!;
  a.send(0xb1,101,0);a.send(0xb1,100,0);a.send(0xb1,6,2);
  expect(p.effort()[1]).toBeLessThan(wide);
  a.send(0xb1,11,0);expect(p.effort()[1]).toBeLessThan(base);
  expect(p.effort()[0]).toBe(base);
  a.send(0xb1,1,80);a.send(0xb1,1,100);expect(p.cuts()).toBe(1);
  a.send(0xb0,120,0);expect(p.effort()).toEqual([base]);
  b.reset();expect(p.held.size).toBe(0);
});
