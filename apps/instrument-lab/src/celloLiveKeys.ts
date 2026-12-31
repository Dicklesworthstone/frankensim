import { MidiGestures } from "./live/midiGestures.ts";
import type { MidiExpressionMessage } from "./live/midiInput.ts";

// The player commands a finger position and a draw. The cable and its
// supports determine what pitches and overtones reach the listener.
export const reach = 13;
export type Articulation = "auto" | "detache" | "martele" | "staccato" | "portato" | "tremolo" | "spiccato" | "pizzicato";
export const pitchName = (key:number) =>
  ["C","D♭","D","E♭","E","F","G♭","G","A♭","A","B♭","B"][key%12]!+Math.floor(key/12-1);
const clamp = (v:number, lo=0, hi=1) => Math.max(lo, Math.min(hi, v));
export type Bow = {
  speed:number; force:number; vibrato:number; station:number; finger:number;
  articulation:Articulation; rate:number;
};
export type Voice = {
  id:number; source?:number; wire:number; stop:number; speed:number; load:number;
  vibrato:number; station:number; articulation:Articulation; rate:number;
};
export type Request = {
  voices:Voice[]; solo:boolean; finger:number; release:number[];
  cancel?:number[];
};
export type Key = {
  id:number; note:number; velocity:number; wire:number; fixed?:number;
  touch?:number; midi?:Strike; articulation:Articulation;
};
const rest = () => ({
  bend:0, pressure:0, timbre:0, modulation:0, expression:1, breath:1,
  sustain:0, sostenuto:0, soft:0
});
type Channel = ReturnType<typeof rest>;
type Port = {channels:Channel[]; gestures:MidiGestures; keyboard:boolean; base:number};
type Strike = {
  port:Port; channel:number; captured:Set<Channel>; poly?:number; lifted?:number;
};

export class CelloKeys {
  readonly held = new Map<string, Key>();
  private readonly ports = new Set<Port>();
  private serial = 0;
  private nextPort = 0;
  readonly bow:Bow;
  readonly tuning:number[];
  solo = true;
  private readonly changed:(request:Request, time:number)=>void;

  constructor(tuning:number[], bow:Bow, changed:(request:Request, time:number)=>void) {
    this.tuning = tuning;
    this.bow = bow;
    this.changed = changed;
  }

  // In the metal tuning the two upper open wires are just a tone
  // apart. Play that register stopped, so the pad also bears on
  // twist. Climb D until the little finger reaches past the heel
  // (about 300 mm from the nut on the 690 mm scale), then cross to E.
  // Explicit fingerboard touches and the written score keep their wire.
  fingering(pitch:number) {
    const choices = [3,2,1,0].filter(i => pitch >= this.tuning[i]! && pitch <= this.tuning[i]!+reach);
    const d=this.tuning[2]!;
    if (this.tuning[3]!-d===2 && pitch>=d && pitch-d<=10) {
      const preferred=pitch===d ? 1 : 2;
      const i=choices.indexOf(preferred);
      if (i>0) choices.unshift(...choices.splice(i,1));
    }
    return choices;
  }

  private choose(pitch:number, lower=false) {
    const choices = this.fingering(pitch);
    if (lower) choices.reverse();
    if (!this.solo) {
      const busy = new Set([...this.held.values()].map(k => k.wire));
      const free = choices.find(i => !busy.has(i));
      if (free !== undefined) return free;
    }
    return choices[0];
  }

  private add(token:string, note:number, velocity:number, lower:boolean, fixed?:number, midi?:Strike) {
    this.held.delete(token);
    const wire = fixed ?? this.choose(note, lower);
    if (wire === undefined) return false;
    // Sample the pedal at Note On. Like sustain, CC 68 may come from
    // a separate pedalboard, the member channel or the MPE zone manager.
    const slur = midi && [...this.ports].some(p =>
      (p===midi.port || !p.keyboard) && p.gestures.legato(midi.channel));
    // A plucking hand has no bow on the string to slur with.
    const plucked = this.bow.articulation === "pizzicato";
    const articulation = plucked ? "pizzicato" : slur ? "auto"
      : midi && this.tremolo(midi) ? "tremolo" : this.bow.articulation;
    this.held.set(token, {id:++this.serial, note, velocity, wire, fixed, midi, articulation});
    return true;
  }

  press(token:string, note:number, time:number, fixed?:number, lower=false, touch?:number) {
    if (!this.add(token,note,.75,lower,fixed)) return;
    this.held.get(token)!.touch = touch;
    this.send(time);
  }

  slide(token:string, note:number, time:number, touch?:number) {
    const k = this.held.get(token);
    if (!k) return;
    k.note = note;
    k.touch = touch;
    this.send(time);
  }

  lift(token:string, time:number, cancel=false) {
    const key=this.held.get(token);
    if (!key) return;
    this.held.delete(token);
    this.send(time,cancel ? [key.id] : undefined);
  }

  clear(time=0) {
    this.held.clear();
    // Stop and a change of instrument lift the hands and the two pedals
    // that hold notes. The other controls stay where they stand. A device
    // sends one only when it moves, and its MPE setup perhaps only at
    // power-on.
    for (const {gestures,channels} of this.ports) channels.forEach((_,channel)=>{
      for (const controller of [123,64,66])
        gestures.accept({kind:"cc",channel,controller,value:0},time);
    });
    this.send(time);
  }

  private group({port,channel}:Strike) {
    const result:Channel[] = [];
    // A pedalboard can accompany a keyboard. Two keyboards retain
    // independent pedals, channel expression and MPE zone settings.
    for (const p of this.ports) if (p === port || !p.keyboard) {
      result.push(p.channels[channel]!);
      const manager = p.gestures.manager(channel);
      if (manager !== channel) result.push(p.channels[manager]!);
    }
    return result;
  }

  private tremolo({port,channel}:Strike) {
    let amount = 0;
    for (const p of this.ports) if (p === port || !p.keyboard)
      amount = Math.max(amount,p.gestures.tremolo(channel));
    return amount;
  }

  private voice(k:Key):Voice {
    const b = this.bow;
    let pitch = k.note, speed = b.speed, load = 1+(k.touch ?? 0)*.44;
    let vibrato = b.vibrato, station = b.station;
    const amount = k.midi && this.tremolo(k.midi);
    if (k.midi) {
      const m = k.midi;
      // Save the full slider setting for a hard strike. Ease the
      // bow on a quiet attack without changing the receiver gain.
      speed *= .2+.8*k.velocity;
      load *= .75+.25*k.velocity;
      for (const c of this.group(m)) {
        // A separate pedalboard or breath controller can accompany a
        // keyboard. A bend, pressure or CC 74 before the first Note On
        // belongs to that input alone, even while another one is playing.
        if (m.port.channels.includes(c)) {
          pitch += c.bend;
          const pressure = c === m.port.channels[m.channel] ? m.poly ?? c.pressure : c.pressure;
          load *= 1+.5*pressure;
          station -= 22*c.timbre;
        }
        speed *= c.breath*c.expression;
        vibrato += c.modulation;
        load *= 1-.35*c.soft;
      }
    }
    pitch = clamp(pitch, this.tuning[0]!, this.tuning[3]!+reach);
    // Keep a held note on its wire through overlap. Change string only
    // when the player has bent beyond the available length.
    if (k.fixed === undefined && (pitch<this.tuning[k.wire]! || pitch>this.tuning[k.wire]!+reach))
      k.wire = this.choose(pitch) ?? k.wire;
    return {id:k.id, source:k.midi ? k.midi.port.base+k.midi.channel : k.id,
            wire:k.wire, stop:clamp(pitch-this.tuning[k.wire]!,0,reach),
            speed:clamp(speed,0,.6), load:clamp(load*b.force,.5,1.5), vibrato:clamp(vibrato),
            station:clamp(station,43,88), articulation:k.articulation,
            rate:amount ? 5+8*(127*amount-1)/126 : b.rate};
  }

  send(time:number, cancel?:number[]) {
    const release = [0,0,0,0];
    const voices = new Map<number,Voice>();
    for (const [token,k] of this.held) {
      const m = k.midi;
      if (m?.lifted !== undefined) {
        const group = this.group(m);
        const travel = Math.max(0,...group.map(c=>c.sustain));
        if (travel<.5 && !group.some(c=>m.captured.has(c))) {
          // Release velocity and shallow pedal travel delay the lift of
          // the hand. The remaining vibration decays in the instrument.
          release[k.wire] = Math.round(48*(24*(1-m.lifted)+100*travel));
          this.held.delete(token);
          continue;
        }
      }
      const v = this.voice(k);
      if (this.solo) voices.clear();
      voices.set(v.wire,v);
    }
    this.changed({voices:[...voices.values()], solo:this.solo, finger:this.bow.finger,
                  release,cancel}, time);
  }

  // One decoder per port. Do not let a disconnect or an All Sound Off
  // leave a pedal-held key behind or cancel a key on another device.
  // `stroke` takes the keys of the octave below the lowest string, which
  // plays nothing, and names the bow stroke that key has chosen.
  input(id:string, device:string, ready:()=>boolean, show:(text:string)=>void,
      stroke?:(key:number)=>string|undefined) {
    const prefix = "m/"+encodeURIComponent(id)+"/";
    const channels = Array.from({length:16},rest);
    let poly = false;
    const gestures = new MidiGestures(g=>{
      const c = channels[g.channel]!;
      const token = prefix+g.channel+"/"+("note" in g ? g.note : "");
      switch (g.kind) {
        case "press": {
          port.keyboard = true;
          const key = g.note-this.tuning[0]!+12;
          const chosen = key>=0 && key<12 ? stroke?.(key) : undefined;
          if (chosen) {
            show(device+" · Ch "+(g.channel+1)+" · "+chosen);
            break;
          }
          const ok = this.add(token,g.note,g.velocity,false,undefined,
            {port,channel:g.channel,captured:new Set()});
          show(device+" · Ch "+(g.channel+1)+(ok ? "" : " · "+pitchName(g.note)+
            " is outside "+pitchName(this.tuning[0]!)+" to "+pitchName(this.tuning[3]!+reach)));
          break;
        }
        case "release": {
          const m = this.held.get(token)?.midi;
          if (m) m.lifted = g.velocity;
          break;
        }
        case "pressure": {
          const m = this.held.get(token)?.midi;
          if (!poly) c.pressure = g.value;
          else if (m) m.poly = g.value;
          break;
        }
        case "bend": c.bend = g.semitones; break;
        case "timbre": c.timbre = (127*g.value-64)/64; break;
        case "control": c[g.control] = g.value; break;
        case "pedal":
          if (g.pedal==="sostenuto" && g.value!==c.sostenuto) {
            for (const {midi:m} of this.held.values()) if (m) {
              if (!g.value) m.captured.delete(c);
              else if (m.lifted===undefined && this.group(m).includes(c)) m.captured.add(c);
            }
          }
          c[g.pedal] = g.value;
      }
    });
    // A negative source identifies a MIDI input and channel, even
    // after Note Off while its short tap is still seating in the worklet.
    this.nextPort-=16;
    const port:Port = {channels,gestures,keyboard:false,base:this.nextPort};
    const sources = channels.map((_,i)=>port.base+i);
    return {
      accept:(message:MidiExpressionMessage, time:number)=>{
        if (message.kind==="noteon" && !ready()) {
          show(device+" · Turn the sound on first.");
          return;
        }
        this.ports.add(port);
        const ch = message.channel;
        const cancel = message.kind==="cc" && (message.controller===120 || message.controller===123);
        if (message.kind==="cc" && (cancel || message.controller===121)) {
          const c = channels[ch]!;
          for (const [token,{midi:m}] of this.held) if (m) {
            m.captured.delete(c);
            if (m.port===port && (m.channel===ch || gestures.manager(m.channel)===ch)) {
              if (cancel) this.held.delete(token);
              else if (m.channel===ch) m.poly = undefined;
            }
          }
          if (!cancel) Object.assign(c,rest());
        }
        poly = message.kind==="polypressure";
        gestures.accept(message,time);
        this.send(time,cancel ? sources.filter((_,i)=>i===ch || gestures.manager(i)===ch) : undefined);
      },
      reset:()=>{
        this.ports.delete(port);
        for (const [token,{midi:m}] of this.held) if (m) {
          if (m.port===port) this.held.delete(token);
          else for (const c of channels) m.captured.delete(c);
        }
        gestures.reset();
        for (const c of channels) Object.assign(c,rest());
        port.keyboard = false;
        this.send(0,sources);
      }
    };
  }
}
