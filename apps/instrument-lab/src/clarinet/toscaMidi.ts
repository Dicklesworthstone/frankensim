import { MidiGestures } from "../live/midiGestures.ts";
import type { MidiExpressionMessage } from "../live/midiInput.ts";

// Performance choices for the 4C player, in performer.md. The voice still
// receives only fingering, effort, rest opening and articulation gestures.
const neutral=()=>({
  bend:0, pressure:0, timbre:0, modulation:0, soft:0, sustain:0, sostenuto:0,
  air:undefined as number|undefined
});
type Controls=ReturnType<typeof neutral>;
type Port={name:string; channels:Controls[]; gestures:MidiGestures; keyboard:boolean};
type Key={port:Port; channel:number; velocity:number; up?:number; pressure?:number;
  caught:Set<Controls>; manual?:number};
export type HeldNote={i:number; midi?:Key};
type Sink={
  ready:()=>boolean;
  changed:(attack:boolean,release?:number)=>void;
  outside:(name:string,note:number)=>void;
};

/** Keyboard, pointer and controller notes share one last-note priority order.
 * Keep independent channel histories, including messages sent before note-on. */
export function toscaMidi(held:Map<string,HeldNote>,byMidi:Map<number,number>,sink:Sink){
  const ports=new Set<Port>();
  function controls(key:Key){
    const {port,channel}=key,manager=port.gestures.manager(channel);
    const group:[Controls,...Controls[]]=[port.channels[channel]!];
    if(manager!==channel)group.push(port.channels[manager]!);
    return group;
  }
  // A separate breath box or pedalboard need never send a key. Once an
  // input plays notes, keep its controllers local to its own keyboard.
  function auxiliary(key:Key){
    const group:Controls[]=[];
    for(const port of ports)if(port!==key.port && !port.keyboard)group.push(...port.channels);
    return group;
  }
  function shape(key:Key,baseGrip:number){
    const own=controls(key);
    const remote=auxiliary(key);
    const air=own.find(c=>c.air!==undefined)?.air??remote.find(c=>c.air!==undefined)?.air;
    const soft=Math.max(...own.concat(remote).map(c=>c.soft));
    const pressure=(key.pressure??own[0].pressure)+(own[1]?.pressure??0);
    const effort=key.manual??2100+900*(air??key.velocity);
    const breath=Math.max(2100,Math.min(3000,Math.round(effort+300*pressure-450*soft)));
    const trim=own.reduce((x,c)=>x+15*c.timbre-15*c.bend,0);
    const waver=Math.max(...own.map(c=>c.modulation));
    // Even with a separate air supply, how hard a key is struck affects
    // flexor drive. The hand still determines when the rim takes load.
    const grip=Math.min(1,baseGrip*(.9+.2*key.velocity));
    return {breath,trim,waver,grip,source:key.port.name+" · Ch "+(key.channel+1)};
  }
  function attach(id:string,name:string){
    const channels=Array.from({length:16},neutral);
    const token=(ch:number,note:number)=>"midi/"+encodeURIComponent(id)+"/"+ch+"/"+note;
    let attack=false;
    const gestures=new MidiGestures(g=>{
      const ch=g.channel,c=channels[ch]!;
      if(g.kind==="press"){
        const i=byMidi.get(g.note)!;
        port.keyboard=true;
        const key=token(ch,g.note);
        attack=held.has(key);
        held.delete(key);
        held.set(key,{i,midi:{port,channel:ch,velocity:g.velocity,caught:new Set()}});
      }else if(g.kind==="release"){
        const key=held.get(token(ch,g.note))?.midi;
        if(key)key.up=g.velocity;
      }else if(g.kind==="control"){
        if(g.control==="modulation")c.modulation=g.value;
        else{
          c.air=g.value;
          for(const {midi:k} of held.values())if(k && (controls(k).includes(c)||auxiliary(k).includes(c)))k.manual=undefined;
        }
      }else if(g.kind==="pedal"){
        if(g.pedal==="sostenuto" && c.sostenuto!==g.value){
          for(const {midi:k} of held.values())if(k){
            if(!g.value)k.caught.delete(c);
            else if(k.up===undefined && (controls(k).includes(c)||auxiliary(k).includes(c)))k.caught.add(c);
          }
        }
        c[g.pedal]=g.value;
      }else if(g.kind==="bend")c.bend=g.semitones;
      else if(g.kind==="timbre")c.timbre=(g.value*127-64)/64;
      else if(g.note===null)c.pressure=g.value;
      else{
        const key=held.get(token(ch,g.note))?.midi;
        if(key)key.pressure=g.value;
      }
    });
    const port:Port={name,channels,gestures,keyboard:false};
    function active(){return Array.from(held.values()).at(-1)?.midi;}
    // Process one whole message before handing the voice back. A pedal
    // release can drop several held notes without sounding each in turn.
    function settle(before:Key|undefined){
      let release:number|undefined;
      for(const [id,{midi:k}] of held){
        if(!k || k.up===undefined)continue;
        const group=controls(k).concat(auxiliary(k));
        const sustain=Math.max(...group.map(c=>c.sustain));
        if(sustain>=.5 || group.some(c=>k.caught.has(c)))continue;
        if(k===before)release=k.up*(1-2*sustain);
        held.delete(id);
      }
      if(before||active())sink.changed(attack,release);
    }
    return {
      accept(message:MidiExpressionMessage,time:number){
        if(message.kind==="noteon"){
          if(!sink.ready())return;
          if(!byMidi.has(message.key)){sink.outside(name,message.key);return;}
        }
        ports.add(port);
        const before=active();
        attack=false;
        if(message.kind==="cc"){
          const ch=message.channel;
          for(const [id,{midi:k}] of held)if(k?.port===port && k.channel===ch){
            if(message.controller===120 || message.controller===123)held.delete(id);
            if(message.controller===121){k.pressure=k.manual=undefined;}
          }
          if(message.controller===121){
            // The decoder sends pedal-up below. Keep its previous state
            // until then so a sostenuto capture is actually released.
            Object.assign(channels[ch]!,{air:undefined,timbre:0,modulation:0});
          }
        }
        gestures.accept(message,time);
        settle(before);
      },
      reset(){
        const before=active();
        ports.delete(port);
        for(const [id,{midi:k}] of held)if(k){
          if(k.port===port)held.delete(id);
          else for(const c of channels)k.caught.delete(c);
        }
        gestures.reset();
        for(const c of channels)Object.assign(c,neutral());
        port.keyboard=attack=false;
        settle(before);
      }
    };
  }
  function clear(){
    // Escape, focus loss and switching to the score also end the notes
    // tracked by MPE. Keep the negotiated zone and pitch bend ranges.
    held.clear();
    for(const port of ports)for(const channel of port.channels.keys()){
      port.gestures.accept({kind:"cc",channel,controller:123,value:0});
    }
  }
  return {attach,shape,clear};
}
