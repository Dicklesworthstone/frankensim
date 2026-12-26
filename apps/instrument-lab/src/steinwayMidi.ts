// One physical keyboard, with independent channel and pedal ownership
// per input. A recital never starts a second audio graph on a MIDI event.
import {listenToMidi} from "./live/midiPorts";
import {midiPermission} from "./live/midiInput";
import {MidiGestures} from "./live/midiGestures";
import {midiVelocityToMS} from "./live/pianoClient";
import {keyName} from "./steinwayTrace";

type Keys={
  press:(id:string,key:number,silent:boolean,speed:number,legato:boolean)=>void;
  release:(id:string,velocity?:number)=>void;
  pedal:(id:string,pedal:"sustain"|"middle"|"soft",value:number)=>void;
  off:(prefix:string)=>void;
  state:(message:string,active:boolean)=>void;
  monitor:(message:string)=>void;
};
const percent=(x:number)=>Math.round(100*x)+"%";
export type PianoInput=ReturnType<typeof pianoInput>;

export function pianoInput(invite:()=>void){
  let keys:Keys|undefined,ports:ReturnType<typeof listenToMidi>|undefined;
  const available=typeof navigator.requestMIDIAccess==="function";
  let status=available?"Use all channels and pedals":"Web MIDI unavailable here. Play with keys or touch.";
  let closed=false,requested=false,serial=0;
  function device(_id:string,name:string){
    const prefix="midi/"+(++serial)+"/";
    const expression=new Map<number,number>();
    const gestures=new MidiGestures(g=>{
      if(g.kind==="control"&&g.control==="expression")expression.set(g.channel,g.value);
      if(!keys||document.hidden){
        if(g.kind==="press"&&!document.hidden)invite();
        return;
      }
      const ch=prefix+g.channel+"/";
      const show=(text:string)=>keys?.monitor(name+" · Ch "+(g.channel+1)+" · "+text);
      const note="note" in g&&g.note!==null?keyName(g.note)+" ":"";
      switch(g.kind){
        case "press":{
          if(g.note<21||g.note>108){show(note+"outside A0–C8");break;}
          // CC 11 changes the next stroke, never a ringing wire. Member
          // channels inherit the expression of their MPE zone manager.
          const manager=gestures.manager(g.channel);
          const strength=(expression.get(g.channel)??1)*(manager===g.channel?1:expression.get(manager)??1);
          const speed=midiVelocityToMS(g.velocity*127)*strength;
          const legato=gestures.legato(g.channel);
          keys.press(ch+g.note,g.note,speed===0,speed,legato);
          show(note+(speed===0?"silent":(legato?"legato ":"touch ")+speed.toFixed(2)+" m/s"));
          break;
        }
        case "release":
          keys.release(ch+g.note,Math.round(g.velocity*127));
          show(note+"release "+Math.round(g.velocity*127));
          break;
        case "pedal":
          keys.pedal(ch+g.pedal,g.pedal==="sostenuto"?"middle":g.pedal,g.value);
          show(g.pedal+" "+percent(g.value));
          break;
        case "control":
          show(g.control+" "+percent(g.value));
          break;
        case "pressure":case "timbre":show(note+g.kind+" "+percent(g.value));break;
        case "bend":show(note+"bend "+g.semitones.toFixed(2)+" st · fixed strings");break;
      }
    });
    return {
      accept(message:Parameters<MidiGestures["accept"]>[0],time:number){
        if(message.kind==="cc"){
          if(message.controller===120)keys?.off(prefix+message.channel+"/");
          if(message.controller===121)expression.delete(message.channel);
        }
        gestures.accept(message,time);
        if(message.kind==="cc"&&message.controller===68&&!document.hidden)
          keys?.monitor(name+" · Ch "+(message.channel+1)+" · Legato "+(gestures.legato(message.channel)?"on":"off"));
      },
      reset(){
        gestures.reset();expression.clear();
        keys?.off(prefix);
      }
    };
  }
  function disconnect(){
    ports?.dispose();ports=undefined;
    status="MIDI disconnected";
    keys?.state(status,false);
  }
  function connect(){
    if(closed||ports||!available)return;
    requested=true;
    ports=listenToMidi(device,(message,denied=false)=>{
      status=message;
      if(denied){ports?.dispose();ports=undefined;}
      keys?.state(status,!denied);
    });
  }
  // Browsers without a permission query still get the explicit button.
  // A late answer must not undo a visitor's disconnect.
  void midiPermission().then(state=>{
    if(!requested&&state==="granted")connect();
  });
  return {
    available,
    toggle(){if(ports)disconnect();else connect();},
    bind(next?:Keys){
      keys=next;
      if(next)next.state(status,!!ports);
    },
    reset(){ports?.reset();},
    dispose(){closed=true;keys=undefined;disconnect();}
  };
}
