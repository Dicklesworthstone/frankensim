import {MidiGestures} from "../live/midiGestures.ts";
import type {MidiExpressionMessage} from "../live/midiInput.ts";

// MIDI pitches select a fingering on the fitted whistle. A compact keyboard
// can play the same two rows two octaves lower. Leave accidentals unmapped.
const keys=["D5","","E5","","F♯5","G5","","A5","","B5","","C♯6","D6","","E6","","F♯6","G6","","A6","","B6"];
export function fingering(note:number,eb:boolean) {
  const index=note-74-Number(eb);
  return keys[index<0?index+24:index] || undefined;
}

const rest=()=>({pressure:0,timbre:.5,bend:0,expression:1,soft:0,sustain:0,sostenuto:0,modulation:0});
type Key={channel:number;note:number;velocity:number;pressure?:number;released?:number;caught:boolean};
type Sink={
  press:(id:string,key:string,velocity:number,effort:()=>number)=>void;
  release:(id:string,velocity:number)=>void;
  update:()=>void;
  breath:(value?:number)=>void;
  cut:(id:string)=>void;
};

/** Uncalibrated expressive map. Only the player's effort, articulation,
 * finger lift and release change. The bore and the jet choose the mode. */
export function controller(port:string,eb:boolean,sink:Sink){
  const channels=Array.from({length:16},rest),down=new Map<string,Key>();
  const id=(channel:number,note:number)=>"midi:"+port+":"+channel+":"+note;
  const controls=(k:Key)=>{
    const ch=k.channel,m=gestures.manager(ch);
    return m===ch?[channels[ch]!]:[channels[ch]!,channels[m]!];
  };
  function pressure(k:Key){
    let value=.94+.12*k.velocity;
    for(const c of controls(k)){
      const after=c===channels[k.channel]?k.pressure??c.pressure:c.pressure;
      value*=(1+.09*after+.06*(c.timbre-.5)+.09*Math.tanh(c.bend/2))*(.8+.2*c.expression)*(1-.12*c.soft);
    }
    return value;
  }
  function lift(token:string,k:Key){
    if(k.released===undefined||k.caught||controls(k).some(c=>c.sustain>=.5))return;
    const half=Math.max(...controls(k).map(c=>c.sustain));
    down.delete(token);
    sink.release(token,k.released*(1-2*half));
  }
  function clear(channel?:number){
    for(const [token,k] of down)if(channel===undefined||k.channel===channel||gestures.manager(k.channel)===channel){
      down.delete(token);
      sink.release(token,1);
    }
  }
  const gestures=new MidiGestures(g=>{
    const ch=g.channel,c=channels[ch]!;
    if(g.kind==="press"){
      const name=fingering(g.note,eb);
      if(!name)return;
      const token=id(ch,g.note),k={channel:ch,note:g.note,velocity:g.velocity,caught:false};
      down.set(token,k);
      sink.press(token,name,g.velocity,()=>pressure(k));
    }else if(g.kind==="release"){
      const token=id(ch,g.note),k=down.get(token);
      if(k){k.released=g.velocity;lift(token,k);}
    }else if(g.kind==="pedal"){
      const previous=c[g.pedal];
      c[g.pedal]=g.value;
      for(const [token,k] of down)if(controls(k).includes(c)){
        if(g.pedal==="sostenuto"&&g.value!==previous)k.caught=g.value===1&&k.released===undefined;
        lift(token,k);
      }
    }else if(g.kind==="control"){
      if(g.control==="breath")sink.breath(g.value);
      else {
        if(g.control==="modulation"&&g.value>=.5&&c.modulation<.5)
          for(const [token,k] of down)if(controls(k).includes(c))sink.cut(token);
        c[g.control]=g.value;
      }
    }else if(g.kind==="bend")c.bend=g.semitones;
    else if(g.kind==="timbre")c.timbre=g.value;
    else if(g.note===null)c.pressure=g.value;
    else {
      const k=down.get(id(ch,g.note));
      if(k)k.pressure=g.value;
    }
    sink.update();
  });
  return {
    accept(message:MidiExpressionMessage,time:number){
      if(message.kind==="cc"){
        const ch=message.channel;
        if(message.controller===120||message.controller===123)clear(ch);
        if(message.controller===121){
          for(const k of down.values())if(k.channel===ch)k.pressure=undefined;
          // The decoder emits pedal-up events. Preserve the old pedal
          // positions until those events have released sostenuto catches.
          Object.assign(channels[ch]!,{timbre:.5,expression:1,modulation:0});
          sink.breath();
        }
      }
      gestures.accept(message,time);
    },
    reset(){
      clear();
      gestures.reset();
      for(const c of channels)Object.assign(c,rest());
      sink.breath();
    }
  };
}
