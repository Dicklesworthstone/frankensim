import {monophonicMidi,type Held,type Expression} from "../live/monophonicMidi.ts";
import chart from "../../../../data/instruments/descriptions/tin-whistle/live.json" with {type:"json"};

// Keep both existing two-octave layouts. Outside them, fold by octaves,
// never to a neighbouring pitch. A white-key layout is an explicit choice.
export function fingering(note:number,eb:boolean,white=false) {
  if(!Number.isInteger(note)||note<0||note>127)return;
  let index=note-(white?72:74+Number(eb));
  if(index<0)index+=24;
  if(index<0)index=(12+index%12)%12;
  if(white){
    const step=[0,-1,2,-1,4,5,-1,7,-1,9,-1,11][index%12]!;
    if(step<0)return;
    index=12*Math.floor(index/12)+step;
  }
  // The top of the compact layout overlaps the bottom of concert
  // pitch. Give the concert key priority and retain the upper tonic.
  if(index>24)index-=12*Math.ceil((index-24)/12);
  return midiName(74+index);
}

export function midiName(note:number){
  return ["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][note%12]!+(Math.floor(note/12)-1);
}

// Uncalibrated player map. Velocity also drives the attack speed in
// the worklet. Bend moves both the breath and the rolling finger.
export function gesture(x:Expression,grip:string){
  const bend=Math.tanh(x.bend/2);
  const v=chart.midi.velocity,soft=v.grips.includes(grip)?v.supported:v.gentle;
  const strength=1+(2*x.velocity-1)*(x.velocity<.5?1-soft:v.firm-1);
  const effort=strength*(1+.09*x.pressure+.09*bend)*
    (.8+.2*x.expression)*Math.min(1,8*x.expression)*(1-.12*x.soft);
  // CC74 is centred on 64, leaving 63 steps of lift and 64 of travel
  // towards the rim. The shared gesture is measured in 64ths.
  const slide=x.timbre>0?x.timbre*64/63:x.timbre;
  return {effort,roll:Math.max(-1,Math.min(1,bend+slide))};
}

type Sink={
  available:()=>boolean;
  white:()=>boolean;
  outside:(device:string,note:number)=>void;
  change:(pressed:boolean,release?:number)=>void;
  breath:(value?:number)=>void;
  wheel:()=>void;
};

// One key stack for every input, including pointers and typing. A MIDI
// release can uncover a manual fingering without a second tongue stroke.
export function controller(held:Map<string,Held>,eb:boolean,sink:Sink){
  let previous:Held|undefined,wheel=0;
  return monophonicMidi(held,{
    available:sink.available,
    supports:note=>!!fingering(note,eb,sink.white()),
    outside:sink.outside,
    omniAccessories:true,
    lastBreath:sink.breath,
    cancelZone:true,
    changed(_attack,release,_cancel,_time,pressed){
      const current=Array.from(held.values()).at(-1);
      const value=current?.read?.().modulation??0;
      if(current===previous&&wheel<.5&&value>=.5)sink.wheel();
      previous=current;
      wheel=value;
      sink.change(!!pressed,release);
    }
  });
}
