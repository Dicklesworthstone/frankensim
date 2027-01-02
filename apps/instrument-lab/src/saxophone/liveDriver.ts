import type {Kind} from "./take";
import type {Expression} from "../live/monophonicMidi";

// These are the player's targets for an unprepared attack. Pa, µm and
// lip-support travel. Both reeds get the same player. No pitch or audio
// leaves this table. The chosen key stops come from the geometry card.
const posture=[
  [1600,610,.04],[1550,610,.04],[1550,560,.04],[1630,594,.14],
  [1550,560,.04],[1500,609,.02],[1550,610,.04],[1420,617,.02],
  [1480,614,.04],[1440,620,.02],[1440,618,.01],[1460,594,.08],
  [1520,594,.09],[1630,582,.12],[1620,589,.09],[1750,573,.21],
  [1840,580,.04],[1980,565,.15],[2080,552,.19],[2180,531,.25],
  [2260,516,.32],[2140,544,.22],[2100,554,.18],[2220,566,.38],
  [2250,555,.42],[2360,537,.50],[2350,539,.49],[2420,522,.56],
  [2490,508,.91],[2630,485,1.05],[2790,451,1.27],[3300,414,1.61],[4550,433,2.45],
] as const;

// RH ring finger, low spatulas and extension cups. Fraction of travel
// on the first open tone hole for the bottom hand's half-shaded notes.
const covered:Record<number,[number,number]>={57:[23,.4],58:[22,.22],60:[20,.45],62:[18,.32]};

export type Touch=Expression & {note:number;air:number;jaw:number;vibrato:number};
export type Act={time:number;next?:Touch;strike?:boolean;repeat?:boolean;release?:number;cancel?:boolean};
export type Wind={
  memory:WebAssembly.Memory;
  valve_init:(foil:number)=>number;
  valve_paths:(frames:number)=>number;
  valve_listen:()=>number;
  valve_gesture:(mask:number,pa:number,opening:number,load:number,tongue:number,tract:number,
    force:number,shade:number,lift:number)=>number;
  valve_span:(samples:number,field:number)=>number;
  valve_rest:(frames:number)=>number;
};
export const quantum=128,state=330,extra=quantum+state,stride=34,ears=extra+quantum*stride;
export const packet=ears+2*quantum;

const clamp=(x:number,a=0,b=1)=>Math.max(a,Math.min(b,x));
const ms=(n:number)=>Math.round(n*48);

export class Driver{
  private readonly wind:Wind;
  private readonly kind:Kind;
  private readonly chart:Map<number,number>;
  private readonly pending:Array<Act&{at:number}>=[];
  private origin=0;
  private lift=0;
  private until=0;
  private on=false;
  private key?:Touch;
  private released=0;
  private leave=0;
  private frames=0;
  private since=0;
  private readonly response:number;
  constructor(wind:Wind,kind:Kind,chart:Map<number,number>,paths?:ArrayBuffer){
    this.wind=wind;this.kind=kind;this.chart=chart;
    const pointer=wind.valve_init(Number(kind==="gold"));
    const header=new Float32Array(wind.memory.buffer,pointer,8);
    if(!pointer||[48000,128,152,3,24,330,9,25].some((n,i)=>n!==header[i]))
      throw Error("Unexpected live solver. Reload the studio.");
    this.response=paths?paths.byteLength/(4*2*25):0;
    if(paths){
      if(!Number.isInteger(this.response))throw Error("Incomplete stereo paths.");
      const target=wind.valve_paths(this.response);
      if(!target)throw Error("Unexpected response length.");
      new Uint8Array(wind.memory.buffer,target,paths.byteLength).set(new Uint8Array(paths));
      if(!wind.valve_listen())throw Error("Invalid stereo paths.");
    }
  }
  get active(){return this.pending.length>0||this.on||this.frames<this.until;}
  get note(){return this.on?this.key?.note:undefined;}
  // Browser input and audio have different clocks. Keep the intervals
  // within a burst, but never accumulate a debt of delayed gestures.
  input(e:Act){
    if(e.cancel||this.pending.length>=64){
      this.pending.length=0;
      if(this.on&&!e.next){this.change(e);return;}
    }
    if(!this.active){
      if(!e.next)return;
      if(this.frames>0&&!this.wind.valve_rest(clamp(ms(e.time-this.origin)-this.frames,0,48000*60)))
        throw Error("The airway is still in motion.");
      this.origin=e.time-this.frames/48;
    }
    const due=ms(e.time-this.origin);
    if(Math.abs(due-this.frames)>ms(14))this.origin=e.time-this.frames/48;
    const at=Math.max(this.pending.at(-1)?.at??0,this.frames,ms(e.time-this.origin));
    const last=this.pending.at(-1);
    if(last&&at===last.at&&!e.strike&&last.next&&last.next.note===e.next?.note)last.next=e.next;
    else this.pending.push({...e,at});
  }
  private change(e:Act){
    const prev=this.key,next=e.next,f=this.frames;
    if(!next){
      if(!this.on)return;
      this.on=false;this.released=f;
      this.leave=f+ms(168-24*clamp(e.release??.45));
      this.until=f+ms(390)+this.response;
      return;
    }
    const start=!this.on||!prev,repeat=!!e.repeat||!!e.strike&&prev?.note===next.note;
    if(start||repeat||prev.note!==next.note){
      const m=next.note;
      const cross=prev&&((prev.note<72)!==(m<72));
      const wide=prev&&Math.abs(prev.note-m)>8;
      const cold=!prev||start&&f-this.released>ms(95);
      const high=m>84;
      // Stop the leaf under the tongue while changing register. Fingers
      // stay down between neighbouring slurred notes on one breath.
      const ordinary=cold?m===88?38:Math.max(17,posture[m-56]![0]/90,high?(m-84)*10+9:0)
        :repeat?15:start?12:cross||wide?next.legato?5:14:0;
      // On a detached palm F♯, voicing and the final vent need time
      // to separate. An adjacent slur can stay in the upper mode.
      const palm=m===88&&(start||repeat||prev.note<84)?32:0;
      // The stroke of the large bell pads outlasts the change of
      // register. Allow the breath to fall as well after a palm note.
      const leavingPalm=m<=72&&prev&&prev.note>=85;
      const bell=leavingPalm&&(start||m<62||m===72)?45:m<62&&cross?25:0;
      const prep=Math.max(ordinary,palm,bell);
      this.lift=f+ms(prep);
      this.since=f;
    }
    this.on=true;this.key=next;
  }
  private command(){
    const k=this.key!,f=this.frames;
    const wheel=clamp(k.bend,56-k.note,88-k.note);
    const m=k.note+Math.round(wheel),left=wheel-Math.round(wheel);
    const [pa,gap,support]=posture[m-56]!;
    const age=(f-this.since)/48000;
    const loud=clamp(k.velocity+.14*k.pressure-.30*k.soft,0,1);
    const extent=clamp(k.vibrato+k.modulation);
    const wave=extent*Math.sin(age*2*Math.PI*5.35)*clamp((age-.055)/.145);
    const beat=(k.tremolo??0)*Math.sin(age*2*Math.PI*6);
    // Palm F♯. Lead the last finger by tonguing at the F fingering.
    // The upper mode catches before the extra palm vent opens.
    const palm=m===88&&this.lift>this.since+ms(20);
    const lead=palm&&f<this.lift+ms(22);
    const pressure=Math.min(5000,(lead?4800:pa)*(1+(m<69?.19:m>86?.105:.27)*(loud-.62)+.059*wave+.088*beat)
      *clamp(k.air,.75,1.2)*Math.pow(clamp(k.expression),.39)*Math.pow(clamp(k.breath??1),.37));
    const turn=clamp(k.jaw+.36*k.timbre,-1,1);
    const opening=clamp((lead?436:gap)+13*(loud-.62)-34*turn-19*wave-73*left,370,647);
    const load=clamp((lead?2.49:support)+.13*turn+.075*wave+.34*left,0,2.5);
    let mask=this.chart.get(palm&&f<this.lift+ms(11)?87:m)!;
    if(this.kind==="shut")mask&=~9;
    const tongue=this.on?f<this.lift||pressure<75: f<this.leave;
    const [port,lift]=covered[m]??[24,1];
    if(!this.wind.valve_gesture(mask,this.on?pressure:0,opening*1e-6,load,
      tongue?(m>85?.329:.258):0,m<72?0:m<79?1:2,.25+.53*loud,port,lift))
      throw Error("The player could not make that gesture.");
  }
  // Copy each subspan at its own offset. The final state corresponds to
  // the last integrated sample, even for a release in the middle.
  render(out:Float32Array,field:boolean){
    let i=0;
    while(i<quantum){
      let left=quantum-i;
      while(this.pending.length){
        const p=this.pending[0]!;
        // Keep even a very short tap audible. A new, different press can
        // still interrupt it. A returning older key waits for the tap.
        const held=this.on&&!p.cancel&&(!p.strike&&this.key?.note!==p.next?.note||p.repeat);
        // Never let the minimum duration of a tap queue up a run of
        // old releases behind the fingers. Honour the next attack at
        // its own sample, even when a release precedes it in the queue.
        let due=p.at;
        if(held){
          const attack=this.pending.find(e=>e.strike);
          due=Math.max(due,Math.min(this.lift+ms(32),attack?.at??Infinity));
        }
        if(due>this.frames){left=Math.min(left,due-this.frames);break;}
        this.pending.shift();this.change(p);
      }
      const boundary=this.on?this.lift:this.leave;
      if(boundary>this.frames)left=Math.min(left,boundary-this.frames);
      this.command();
      const ptr=this.wind.valve_span(left,Number(field));
      if(!ptr)throw Error("The live air column stopped.");
      const a=new Float32Array(this.wind.memory.buffer,ptr,this.response?packet:ears);
      out.set(a.subarray(0,left),i);
      out.set(a.subarray(quantum,extra),quantum);
      out.set(a.subarray(extra,extra+stride*left),extra+stride*i);
      if(this.response){
        out.set(a.subarray(ears,ears+left),ears+i);
        out.set(a.subarray(ears+quantum,ears+quantum+left),ears+quantum+i);
      }
      this.frames+=left;i+=left;
    }
  }
}
