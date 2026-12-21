import {monophonicMidi,type Held} from "../live/monophonicMidi.ts";

export type HeldNote=Held & {manual?:number};
type Sink={
  ready:()=>boolean;
  changed:(attack:boolean,release?:number,pressed?:boolean)=>void;
  outside:(name:string,note:number)=>void;
};

// Player choices for the 4C setup, in performer.md. The shared reader
// owns note priority, pedals, MPE zones and controller histories.
export function toscaMidi(held:Map<string,HeldNote>,byMidi:Map<number,number>,sink:Sink){
  const attach=monophonicMidi(held,{
    available:sink.ready,
    supports:note=>byMidi.has(note),
    outside:sink.outside,
    changed:(attack,release,_cancel,_time,pressed)=>sink.changed(attack,release,pressed),
    omniAccessories:true,
    expressionAsBreath:true,
    breathChanged(key:HeldNote){key.manual=undefined;}
  });
  function shape(key:HeldNote,baseGrip:number){
    const {breath:air,velocity,pressure,soft,bend,timbre,modulation,legato}=key.read!();
    const effort=key.manual??2100+900*(air??velocity);
    const breath=Math.max(2100,Math.min(3000,Math.round(effort+300*pressure-450*soft)));
    // Even with a breath box, strike velocity affects flexor drive and
    // tongue effort. The solve determines when either surface takes load.
    return {breath,trim:15*(timbre-bend),waver:modulation,velocity,legato:!!legato,
      grip:Math.min(1,baseGrip*(.9+.2*velocity)),source:key.device};
  }
  return {attach,shape,clear:attach.clear};
}
