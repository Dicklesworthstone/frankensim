import url from "./wind.wasm?url";
import source from "./voice.worklet.js?raw";
import chartText from "../../../../data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/fingerings.tsv?raw";
import extraText from "../../../../data/instruments/descriptions/clarinet/performances/chromatic-fingerings.tsv?raw";

export const notes = [chartText,extraText].flatMap(text=>text.trim().split(/\r?\n/).slice(2)).map((line,index) => {
  const [, written, concert, register] = line.split("\t");
  const name = (n: string) => n.replace("A#", "B♭").replace("D#", "E♭").replace("G#", "A♭").replace("C#","D♭").replace("#","♯");
  // Order labels chromatically. No frequency is sent to the synthesizer.
  const order=12*Number(concert!.at(-1))+"C D EF G A B".indexOf(concert![0]!)+Number(concert!.includes("#"));
  return { index, order, written:name(written!), concert:name(concert!), register };
});

interface Voice {
  memory: WebAssembly.Memory;
  wind_init(flags:number,distance:number):number;
  wind_minimum_rest():number;
  wind_stereo():number;
  wind_fingering(index:number):number;
  wind_block(keys:number, pressure:number, opening:number, tongue:number):number;
  wind_pulse(keys:number,reset:boolean):number;
  wind_sources():number;
  wind_field():number;
  wind_spot(x:number,z:number):number;
}

export interface Player { flags:number; pressure:number; opening:number; follow:boolean }
export interface Gesture {
  frame:number; index:number; slur?:boolean; scale?:number; invert?:number;
  curve?:[number,number][]; staccato?:boolean;
}
export interface Breath {
  axial:number[]; // Stationary stand, metres in the moving frame at 40 Hz
  front:number[];
  pressure:number[]; // Pa at 40 Hz
  lip:number[]; // Estimated rest-gap increments, µm at 40 Hz
  contacts:[number,number][]; // [on,off) in audio frames
}
// Independent source for listening and display. No reference samples enter the worklet,
// the instrument, its probe history or the WAV path.
interface Reference {
  url:string;
  frames:number;
  start?:number;
  source?:AudioBufferSourceNode;
}
export interface Geometry {
  /** Owned copy of the full solver geometry. Wasm growth can detach prior views. */
  layout:Float32Array;
  length:number; barrel:number;
  mouthpiece:string;
  bladeFinish:"cane"|"coated"|"polymer";
  lipStart:number; lipEnd:number;
  minimumRest:number; gestureFloor:number;
  mouthpieceLength:number; barrelSpan:number; socket:number;
  reedArea:number; tongueProjection:number;
  blade:{ x:number; radius:number; lay:number; mode:number; thickness:Float32Array }[];
  pieces:{ x0:number; x1:number; r0:number; r1:number }[];
  rim:number;
  holes:{ x:number; radius:number; chimney:number; bore:number; pad:number; rise:number;
    azimuth:number; inlet:number; cut:number }[];
}

export const RATE = 48000, STRIDE = 8, BLOCK = 128, NODES = 153, HOLES = 24;
export const START = 13, KEYS = START + NODES, FLOW = KEYS + HOLES;
export const MOUTH = FLOW + HOLES, CHIMNEY = MOUTH + 2, AIRWAY = CHIMNEY + HOLES;
export const REED_MASS = AIRWAY + 3 + 44*2, BLADE=REED_MASS+1;
export const CONTACT=BLADE+1+34, AXIAL=CONTACT+34, STATIONS=(NODES-1)/8;
export const RAIL=AXIAL+STATIONS, LIP=RAIL+2, THROAT=LIP+2, LOWER=THROAT+5, POSE=LOWER+64, WIDTH=POSE+2;

// The surface is sampled every half millimetre, the beam at 1 mm.
// Single-mode variants move the tip opening along the unit-tip mode.
export function gapAt(s:Float32Array, p:Geometry, i:number) {
  if(!s[BLADE]) return Math.max(0,s[2]!)*p.blade[i]!.mode;
  const j=Math.floor(i/2);
  if(j>=34) return 0;
  const a=s[BLADE+1+j]!,b=j===33?0:s[BLADE+2+j]!;
  return Math.max(0,i%2?(a+b)/2:a);
}
export const TOUCH = Math.round(0.035 * RATE / BLOCK);
export const CAPTURE = 256;
export const WINDOW = 768; // 16 ms of the unscaled 48 kHz receiver
export const SPECTRUM = 4096;
export type Spectrum = { sound: Float64Array; bore?: Float64Array };

function hann(i:number,n:number) {
  return 2*(1-Math.cos(2*Math.PI*i/(n-1)))/(n-1);
}
const receiverWindow=Float64Array.from({length:SPECTRUM},(_,i)=>hann(i,SPECTRUM));

// Radix-2 transform for the two display traces. A pulse has unit spectrum.
// For the receiver use the one-sided peak amplitude of a Hann-windowed tone.
export function magnitude(samples:Float32Array,window:boolean) {
  const n=samples.length, re=new Float64Array(n), im=new Float64Array(n);
  const weights=window && n===SPECTRUM ? receiverWindow : undefined;
  for(let i=0,j=0;i<n;i++) {
    const h=weights?.[i] ?? (window ? hann(i,n) : 1);
    re[j]=h*samples[i]!;
    let bit=n>>1;
    while(j&bit){j^=bit;bit>>=1;}
    j^=bit;
  }
  for(let m=1;m<n;m*=2) {
    const step=-Math.PI/m, c=Math.cos(step), s=Math.sin(step);
    for(let base=0;base<n;base+=2*m) {
      let a=1,b=0;
      for(let k=base;k<base+m;k++) {
        const l=k+m,x=a*re[l]!-b*im[l]!,y=b*re[l]!+a*im[l]!;
        re[l]=re[k]!-x; im[l]=im[k]!-y;
        re[k]=re[k]!+x; im[k]=im[k]!+y;
        const next=a*c-b*s; b=b*c+a*s; a=next;
      }
    }
  }
  const result=new Float64Array(Math.ceil(4000*n/(window?RATE:3*RATE))+1);
  for(let i=0;i<result.length;i++)result[i]=Math.hypot(re[i]!,im[i]!);
  if(window)result[0]=result[0]!/2;
  return result;
}
export interface Capture { trace:Float32Array[]; sound:Float32Array[]; sources:Float32Array; release?:number }
export type Outlet = "sum"|"bell"|"holes";
const SOURCES=HOLES+2, LOOKBACK=3*BLOCK, PCM_END=4*BLOCK+BLOCK/STRIDE*WIDTH;
const SPOT=PCM_END+BLOCK*SOURCES;
export const TAPS=SPOT+2*BLOCK;
export const STAND=TAPS+3*BLOCK;
// Axis, side, spot and stand, then their individual bell pressures.
export const SIDE=PCM_END-3*BLOCK;
const offsets=[0,SIDE,SPOT,STAND,PCM_END-2*BLOCK,PCM_END-BLOCK,SPOT+BLOCK,STAND+BLOCK];
const receivers=offsets.length/2;
export const GRID=201, ROWS=86;
const TAKE = RATE*16;
const tracks=(n:number)=>offsets.map(()=>new Float32Array(n));
// No gain normalisation when isolating.
function pressureAt(track:Float32Array[],mic:number,path:Outlet,i:number) {
  const all=track[mic]![i]!, bell=track[mic+receivers]![i]!;
  return path==="sum"?all:path==="bell"?bell:all-bell;
}

// Audio and UI share the AudioContext frame number. A slower display can
// miss intermediate samples, but it never integrates its own reed state.
export class History {
  private readonly data = new Float32Array(4096 * WIDTH);
  private readonly idle = new Float32Array(WIDTH);
  private readonly sound = tracks(4096 * STRIDE);
  private readonly flows=new Float32Array(SOURCES*4096*STRIDE);
  private first = 0;
  private end = 0;
  private pcm?:Float32Array[];
  private recorded = 0;
  private last?:Float32Array;
  private contactEnd?:number;
  articulation?:Capture;
  lastSound = 0;
  get count() { return this.recorded; }

  // Old samples still belong to the WAV, but their station positions,
  // blade forces and contact history belong to the previous instrument.
  resetProbes() {
    this.first=this.end;
    this.contactEnd=undefined;
    this.articulation=undefined;
  }

  insert(frame:number, block:Float32Array, save:boolean) {
    // A stopped worklet skips quanta after the column has rung down. Preserve
    // that rest in a performance exported after the next attack.
    if (save && this.pcm && frame>this.end) {
      const gap=Math.min(frame-this.end,TAKE);
      const i=this.recorded%TAKE;
      for (const channel of this.pcm) {
        channel.fill(0,i,i+gap);
        if (i+gap>channel.length) channel.fill(0,0,i+gap-channel.length);
      }
      this.recorded+=gap;
    }
    this.last=undefined;
    if (frame !== this.end) {
      this.first = frame;
      this.contactEnd=undefined;
    }
    const index = (frame / STRIDE % 4096) * WIDTH;
    this.data.set(block.subarray(BLOCK,PCM_END-3*BLOCK), index);
    this.flows.set(block.subarray(PCM_END,SPOT),(frame%(4096*STRIDE))*SOURCES);
    if(save) this.pcm??=tracks(TAKE);
    for (const [i,buffer] of this.sound.entries()) {
      const start=offsets[i]!;
      const channel=block.subarray(start,start+BLOCK);
      buffer.set(channel,frame%buffer.length);
      if(save) this.pcm![i]!.set(channel,this.recorded%TAKE);
    }
    this.end = frame + BLOCK;
    this.first = Math.max(this.first, this.end - 4096 * STRIDE);
    // Even a display that misses an entire 35 ms articulation can examine
    // the actual transition. Record the last loaded sample and 16 ms of
    // free motion. Contact is a force observation, not a score timestamp.
    for(let j=0;j<BLOCK/STRIDE;j++) {
      if(block[BLOCK+j*WIDTH+10]!<0) this.contactEnd=frame+j*STRIDE;
    }
    if(this.contactEnd!==undefined && this.end>this.contactEnd+WINDOW) {
      this.articulation=this.capture(this.contactEnd+WINDOW);
      this.articulation.release=CAPTURE-WINDOW/STRIDE;
      this.contactEnd=undefined;
    }
    if (save) {
      this.recorded += BLOCK;
      this.lastSound = performance.now();
    }
  }

  at(frame:number) {
    if(this.first===this.end)return this.idle;
    const ptr = Math.floor(Math.max(this.first, Math.min(frame, this.end - STRIDE)) / STRIDE) % 4096 * WIDTH;
    if(this.last?.byteOffset===ptr*4) return this.last;
    return this.last=this.data.subarray(ptr, ptr + WIDTH);
  }

  waveform(frame:number,n:number,mic:number,path:Outlet) {
    const last=Math.floor(Math.min(this.end-STRIDE,frame)/STRIDE)*STRIDE;
    const data=new Float32Array(n);
    for(let i=0;i<n;i++) {
      const j=last-n+1+i;
      if(j>=this.first) data[i]=pressureAt(this.sound,mic,path,j%(4096*STRIDE));
    }
    return data;
  }

  sources(frame:number,out:Float32Array) {
    const last=Math.floor(Math.min(this.end-STRIDE,frame)/STRIDE)*STRIDE;
    const count=Math.max(0,Math.min(last-this.first+1,out.length/SOURCES))*SOURCES;
    const start=((last+1)*SOURCES-count)%this.flows.length;
    const run=Math.min(count,this.flows.length-start);
    out.fill(0,0,out.length-count);
    if(!count)return;
    out.set(this.flows.subarray(start,start+run),out.length-count);
    if(run<count)out.set(this.flows.subarray(0,count-run),out.length-count+run);
  }

  capture(frame:number):Capture {
    const last=Math.floor(Math.min(this.end-STRIDE,frame)/STRIDE)*STRIDE;
    const sources=new Float32Array((LOOKBACK+(CAPTURE-1)*STRIDE)*SOURCES);
    this.sources(last,sources);
    return {
      sources,
      trace:Array.from({length: CAPTURE}, (_,i) => this.at(last - (CAPTURE-1-i) * STRIDE).slice()),
      sound:this.sound.map((_,i)=>this.waveform(last,SPECTRUM+(CAPTURE-1)*STRIDE,i%receivers,i<receivers?"sum":"bell")),
    };
  }

  // Stroboscope. Find a repeating period in the last 32 ms of simulated
  // pressure. Return one actual probe instant, never a blend of states.
  // A noisy attack or a register jump should stay on the live clock.
  cycle(frame:number,turn:number,preview?:Capture) {
    const last=preview?CAPTURE-1:Math.floor(Math.min(this.end-STRIDE,frame)/STRIDE);
    if(!preview && (last-191)*STRIDE<this.first)return;
    const x=new Float64Array(192);
    let mean=0;
    for(let i=0;i<x.length;i++) {
      x[i]=preview?preview.trace[last-i]![1]!:this.data[((last-i)%4096)*WIDTH+1]!;
      mean+=x[i]!/x.length;
    }
    for(let i=0;i<x.length;i++)x[i]=x[i]!-mean;
    // Normalised autocorrelation. Use the first strong peak, so the
    // slightly better match at twice the period doesn't halve the sweep.
    let a=1,b=1,lag=0;
    for(let k=1;k<=64;k++) {
      let energy=0,dot=0;
      for(let i=0;i<128;i++) {
        const u=x[i]!,v=x[i+k]!;
        dot+=u*v;energy+=u*u+v*v;
      }
      if(energy<128*8**2)return;
      const c=2*dot/energy;
      if(k>=4 && b>.8 && b>a && b>=c) {
        lag=k-1+.5*(a-c)/(a-2*b+c);
        break;
      }
      a=b;b=c;
    }
    if(!lag)return;
    // Estimate phase over complete recent cycles. Samples run backwards,
    // so the positive sine projection gives the current cosine phase.
    const w=2*Math.PI/lag, n=Math.round(Math.ceil(72/lag)*lag);
    let re=0,im=0;
    for(let i=0;i<n;i++) {
      re+=x[i]!*Math.cos(i*w);im+=x[i]!*Math.sin(i*w);
    }
    if(2*Math.hypot(re,im)/n<8)return;
    const angle=Math.atan2(im,re)-turn*2*Math.PI;
    let age=0,best=Infinity;
    for(let i=0;i<Math.min(120,4*lag);i++) {
      const error=Math.abs(Math.sin(.5*(angle-i*w)));
      if(error<best-1e-6){age=i;best=error;}
    }
    const phase=(Math.atan2(im,re)-age*w)/(2*Math.PI);
    return {frame:(last-age)*STRIDE,degrees:Math.round((phase-Math.floor(phase))*360)%360};
  }

  // In a register transition, two simultaneous bore modes can make a
  // period finder report a low common subharmonic that isn't sounding.
  // Read the strongest actual lines in a 64 ms Hann window instead.
  pitch(frame:number) {
    const n=384, rate=RATE/STRIDE, step=rate/(4*n);
    frame=Math.min(this.end-STRIDE,frame);
    if(frame-this.first < (n-1)*STRIDE) return "— Hz";
    const a = new Float64Array(n);
    let mean = 0;
    for (let i=0; i<n; i++) { a[i] = this.at(frame-i*STRIDE)[1]!; mean += a[i]!/n; }
    if (a.every(x => Math.abs(x-mean) < 8)) return "— Hz";
    for(let i=0;i<n;i++) a[i]=(a[i]!-mean)*.5*(1-Math.cos(2*Math.PI*i/(n-1)));
    const peaks:{hz:number,amp:number}[]=[];
    let left=0,mid=0;
    // Goertzel bins, fourfold oversampling and a parabolic peak estimate.
    for(let j=18;j<=512;j++) {
      const c=2*Math.cos(2*Math.PI*j*step/rate);
      let p=0,q=0;
      for(let i=0;i<n;i++) { const v=a[i]!+c*p-q; q=p;p=v; }
      const right=4*Math.sqrt(Math.max(0,p*p+q*q-c*p*q))/(n-1);
      if(j>19 && mid>8 && mid>left && mid>=right) {
        const offset=.5*(left-right)/(left-2*mid+right);
        peaks.push({hz:(j-1+offset)*step,amp:mid});
      }
      left=mid; mid=right;
    }
    peaks.sort((a,b)=>b.amp-a.amp);
    const first=peaks[0];
    if(!first)return "— Hz";
    // A second line must be within 10 dB and clear of a harmonic by
    // at least the Hann main lobe's half-width.
    const other=peaks.find(({hz,amp})=>{
      const lo=Math.min(hz,first.hz),hi=Math.max(hz,first.hz);
      return amp*amp*10>=first.amp*first.amp && Math.abs(hi-lo*Math.round(hi/lo))>2*rate/n;
    });
    return other?Math.round(first.hz)+" + "+Math.round(other.hz)+" Hz":first.hz.toFixed(1)+" Hz";
  }

  recording(mic:number,path:Outlet) {
    const count = Math.min(this.recorded, TAKE);
    const samples=new Float32Array(count);
    for(let i=0;i<count;i++) samples[i]=pressureAt(this.pcm!,mic,path,(this.recorded-count+i)%TAKE)/20;
    return samples;
  }
}

function wav(left:Float32Array, right?:Float32Array) {
    // Keep the common pressure scale, including for quiet off-axis and
    // room takes. A peak of 0.1 Pa has just 164 positive codes at 16 bits.
    const channels=right?2:1, step=3*channels, size=step*left.length;
    const bytes = new ArrayBuffer(44 + size + (size & 1)); // RIFF word alignment
    const view = new DataView(bytes);
    const word = (i:number,x:number) => view.setUint16(i,x,true);
    const long = (i:number,x:number) => view.setUint32(i,x,true);
    const tag = (i:number,s:string) => new Uint8Array(bytes,i,s.length).set(new TextEncoder().encode(s));
    tag(0,"RIFF"); long(4,bytes.byteLength-8); tag(8,"WAVEfmt "); long(16,16);
    word(20,1); word(22,channels); long(24,RATE); long(28,RATE*step); word(32,step); word(34,24);
    tag(36,"data"); long(40,size);
    const pcm=(offset:number,sample:number)=>{
      const value=Math.min(8388607,Math.max(-8388608,Math.round(sample*8388608)));
      word(offset,value);
      view.setUint8(offset+2,value>>16);
    };
    for (let i=0; i<left.length; i++) {
      pcm(44+step*i,left[i]!);
      if(right) pcm(47+step*i,right[i]!);
    }
    return new Blob([bytes],{type:"audio/wav"});
}

// Study pages need only the geometry. Avoid allocating the live player's
// rolling recording and worklet buffers to inspect an offline take.
export function readGeometry(s:Pick<Voice,"memory"|"wind_init"|"wind_minimum_rest">,flags:number,extra=0):Geometry {
  const offset=s.wind_init(flags, 0.5);
  const hdr=new Float32Array(s.memory.buffer,offset,10);
  if (!offset || ![19,RATE,BLOCK,STRIDE,WIDTH,NODES-1,HOLES].every((x,i)=>hdr[i]===x))
    throw Error("Unexpected wind geometry");
  // The slider has 10 µm steps. Keep the preview, live player and
  // slider on the first admitted step when a different facing is fitted.
  const gestureFloor=s.wind_minimum_rest();
  const minimumRest=Math.max(30,Math.ceil(gestureFloor*1e5-1e-9))/100;
  const sections=hdr[7]!;
  const end=10+(sections+HOLES)*4, keyStart=end+2+136*13;
  const layout=new Float32Array(s.memory.buffer,offset,keyStart+5*HOLES+6+extra).slice();
  const data=layout.subarray(10,end),surface=layout.subarray(end,keyStart),keys=layout.subarray(keyStart);
  return {
    layout,
    length:hdr[8]!, barrel:hdr[9]!,
    mouthpiece:flags&(1<<25)?"4C":"M30",
    bladeFinish:flags&(1<<26)?"polymer":(flags&24576)===24576?"coated":"cane",
    lipStart:keys[5*HOLES+4]!,lipEnd:keys[5*HOLES+5]!,
    minimumRest,gestureFloor,
    mouthpieceLength:keys[3*HOLES+1]!, barrelSpan:keys[3*HOLES+2]!, socket:keys[3*HOLES+3]!,
    reedArea:surface[0]!, tongueProjection:surface[1]!,
    blade:Array.from({length:136},(_,i)=>{
      const a=2+13*i;
      return {x:surface[a]!,radius:surface[a+1]!,lay:surface[a+2]!,mode:surface[a+3]!,
        thickness:surface.subarray(a+4,a+13)};
    }),
    pieces:Array.from({length:sections},(_,i)=>({
      x0:data[4*i]!, x1:data[4*i+1]!, r0:data[4*i+2]!, r1:data[4*i+3]!,
    })),
    rim:keys[2*HOLES]!,
    holes:Array.from({length:HOLES},(_,j)=>{
      const i=sections+j;
      return {x:data[4*i]!,radius:data[4*i+1]!,chimney:data[4*i+2]!,bore:data[4*i+3]!,
        pad:keys[j*2]!,rise:keys[j*2+1]!,azimuth:keys[2*HOLES+1+j]!,
        inlet:keys[3*HOLES+4+2*j]!,cut:keys[3*HOLES+5+2*j]!};
    }),
  };
}

export class Engine {
  private preview:Voice;
  private scan?:{mask:number;result?:Float64Array};
  private context?: AudioContext;
  private node?: AudioWorkletNode;
  private ready?: Promise<void>;
  private impulse?:AudioBuffer;
  private dry?:GainNode;
  private side?:GainNode;
  private spot?:GainNode;
  private camera?:GainNode;
  private point:[number,number]=[.35,.35];
  private stereo?:GainNode;
  private model?:GainNode;
  private stand?:GainNode;
  private reference?:Reference;
  private useStand=false;
  private readonly decoded=new Map<string,Promise<AudioBuffer>>();
  private monitor?:GainNode;
  private gain=1;
  private inRoom=false;
  private mic=0;
  private outlet:Outlet="sum";
  private serial=0;
  private pendingRelease=0;
  private current:Player = { flags:1, pressure:1800, opening:0.0004, follow:true };
  readonly history = new History();
  played = (_index:number, _at:number) => {};
  observed?: (packet:Float32Array)=>void;
  failed = (_error:unknown) => {};
  unavailable = () => {};

  private constructor(private module: WebAssembly.Module) {
    this.preview = new WebAssembly.Instance(module,{}).exports as unknown as Voice;
  }

  static async load() {
    const res=await fetch(url);
    if (!res.ok) throw Error("Missing wind.wasm");
    return new Engine(await WebAssembly.compile(await res.arrayBuffer()));
  }

  configure(player:Player): Geometry {
    this.cancelScan();
    if(player.flags!==this.current.flags)this.history.resetProbes();
    const model=readGeometry(this.preview,player.flags);
    this.current={...player,opening:Math.max(player.opening,model.minimumRest/1000)};
    this.node?.port.postMessage({ type:"player", ...this.current });
    return model;
  }

  demo(index:number) {
    const s=this.preview;
    const preview=new History();
    s.wind_init(this.current.flags,0.5);
    s.wind_spot(...this.point);
    for (let i=0;i<100;i++) {
      const offset=s.wind_block(s.wind_fingering(index),this.current.pressure,this.current.opening,i<TOUCH?0.2:0);
      if (!offset) throw Error("The preview gesture was refused.");
      preview.insert(i*BLOCK,new Float32Array(s.memory.buffer,offset,STAND+2*BLOCK),false);
    }
    return { capture:preview.capture(Infinity), release:preview.articulation!, pitch:preview.pitch(100*BLOCK-STRIDE) };
  }

  player(p:Player) {
    this.current=p;
    this.node?.port.postMessage({ type:"player", ...p });
  }

  fingering(index:number) { return this.preview.wind_fingering(index); }

  frame() {
    const ctx=this.context;
    if (!ctx) return 0;
    return ((ctx.getOutputTimestamp?.().contextTime || ctx.currentTime)*RATE);
  }

  // Only the axial receiver feeds the room. The four dry receivers run
  // concurrently, so changing position never interrupts the source.
  private club(ctx:BaseAudioContext) {
    if(!this.impulse) {
      const s=this.preview, ptr=s.wind_stereo();
      if(!ptr) throw Error("Could not prepare the listening room.");
      const n=new Float32Array(s.memory.buffer,ptr,2)[0]!;
      const impulse=ctx.createBuffer(2,n,RATE);
      for(let ch=0;ch<2;ch++)
        impulse.copyToChannel(new Float32Array(s.memory.buffer,ptr+8+4*n*ch,n),ch);
      this.impulse=impulse;
    }
    const room=ctx.createConvolver();
    room.normalize=false;
    room.buffer=this.impulse;
    return room;
  }

  isolate(outlet:Outlet) {
    this.outlet=outlet;
    this.node?.port.postMessage({type:"isolate",outlet});
  }

  waveform(frame:number,capture?:Capture,count=WINDOW) {
    const mic=this.mic;
    if(!capture) return this.history.waveform(frame,count,mic,this.outlet);
    const start=frame+SPECTRUM-count;
    return Float32Array.from({length:count},(_,i)=>pressureAt(capture.sound,mic,this.outlet,start+i));
  }

  cancelScan() { this.scan=undefined; }

  field(frame:number,capture?:Capture) {
    const s=this.preview, address=s.wind_sources();
    if(!address)throw Error("Missing outlet data");
    const input=new Float32Array(s.memory.buffer,address,LOOKBACK*SOURCES);
    if(capture)input.set(capture.sources.subarray(frame*SOURCES,(frame+LOOKBACK)*SOURCES));
    else this.history.sources(frame,input);
    const ptr=s.wind_field();
    if(!ptr)throw Error("Invalid sound field");
    return new Float32Array(s.memory.buffer,ptr,2*GRID*ROWS);
  }

  spectrum(s:Float32Array,frame:number,capture?:Capture):Spectrum {
    const sound=magnitude(this.waveform(frame,capture,SPECTRUM),true);
    let mask=0;
    for(let i=0;i<HOLES;i++){
      const lift=s[KEYS+i]!;
      if(lift>0 && lift<1) {this.cancelScan();return {sound};}
      if(lift===1)mask|=1<<i;
    }
    if(this.scan?.mask!==mask) {
      const scan:{mask:number;result?:Float64Array}={mask};
      this.scan=scan;
      const response=new Float32Array(32768), api=this.preview;
      let at=0;
      // Yield between short reads from the silent column. A fingering or
      // setup change invalidates the pending result before it can be drawn.
      const advance=()=>{
        if(this.scan!==scan)return;
        const ptr=api.wind_pulse(mask,!at);
        if(!ptr)return;
        response.set(new Float32Array(api.memory.buffer,ptr,1024),at);
        at+=1024;
        if(at===response.length)scan.result=magnitude(response,false);
        else window.setTimeout(advance,0);
      };
      advance();
    }
    return {sound,bore:this.scan.result};
  }

  move(x:number,z:number) {
    if(!this.preview.wind_spot(x,z))return false;
    this.point=[x,z];
    this.node?.port.postMessage({type:"spot",point:this.point});
    return true;
  }

  listen(position:string) {
    this.inRoom=position==="room";
    this.mic=position==="camera"?3:position==="spot"?2:position==="side"?1:0;
    const t=this.context?.currentTime??0;
    this.dry?.gain.setTargetAtTime(this.inRoom||this.mic?0:1,t,0.008);
    this.side?.gain.setTargetAtTime(this.mic===1?1:0,t,0.008);
    this.spot?.gain.setTargetAtTime(this.mic===2?1:0,t,0.008);
    this.camera?.gain.setTargetAtTime(this.mic===3?1:0,t,0.008);
    this.stereo?.gain.setTargetAtTime(this.inRoom?1:0,t,0.008);
  }

  level(db:number) {
    this.gain=10**(db/20);
    this.monitor?.gain.setTargetAtTime(this.gain,this.monitor.context.currentTime,.008);
  }

  hearRecording(on:boolean) {
    this.useStand=on;
    if(this.reference)this.routeListener();
  }

  private routeListener() {
    if(!this.context || !this.model || !this.stand)return;
    const t=this.context.currentTime;
    const real=this.useStand && !!this.reference;
    this.model.gain.setTargetAtTime(real?0:1,t,.004);
    this.stand.gain.setTargetAtTime(real?1:0,t,.004);
    if(real)void this.cue(this.reference!);
  }

  // Listening and the observation chart can request the same clip together.
  // Keep a single decode and let later plays retry a failed request.
  standBuffer(url:string,frames:number) {
    let pending=this.decoded.get(url);
    if(!pending) {
      const ctx=this.context!;
      pending=fetch(url).then(async response=>{
        if(!response.ok)throw Error("Missing recording");
        const buffer=await ctx.decodeAudioData(await response.arrayBuffer());
        if(buffer.numberOfChannels!==1 || buffer.sampleRate!==RATE || Math.abs(buffer.length-frames)>1)
          throw Error("Recording and gesture have different clocks");
        return buffer;
      });
      this.decoded.set(url,pending);
      pending.catch(()=>this.decoded.delete(url));
    }
    return pending;
  }

  private async cue(ref:Reference) {
    if(ref.source || ref.start===undefined)return;
    const ctx=this.context!;
    try {
      const buffer=await this.standBuffer(ref.url,ref.frames);
      if(ref!==this.reference || ref.source || !this.useStand)return;
      // Join the running gesture on the AudioContext clock. Account for
      // the callback delivery delay and any time spent decoding the clip.
      const when=Math.max(ctx.currentTime,ref.start);
      if(when-ref.start>=buffer.duration)return;
      const source=ctx.createBufferSource();
      source.buffer=buffer;
      source.connect(this.stand!);
      source.start(when,when-ref.start);
      ref.source=source;
    } catch {
      if(ref===this.reference && this.useStand) {
        this.hearRecording(false);
        this.unavailable();
      }
    }
  }

  private endReference() {
    // The column keeps ringing for the WAV. If listening to the laboratory
    // take, silence its mic and leave the model muted until the next play.
    const t=this.context?.currentTime??0;
    this.stand?.gain.setTargetAtTime(0,t,.003);
    this.reference?.source?.stop(t+.020);
    this.reference=undefined;
  }

  async recording() {
    const pcm=this.history.recording(this.mic,this.outlet);
    if(!this.inRoom || !this.impulse) return wav(pcm);
    // Apply the selected space to the whole take including its decay.
    const ctx=new OfflineAudioContext(2,pcm.length+this.impulse.length-1,RATE);
    const source=ctx.createBufferSource();
    source.buffer=ctx.createBuffer(1,pcm.length,RATE);
    source.buffer.copyToChannel(pcm,0);
    source.connect(this.club(ctx)).connect(ctx.destination);
    source.start();
    const result=await ctx.startRendering();
    return wav(result.getChannelData(0),result.getChannelData(1));
  }

  private async connect(ctx:AudioContext) {
    if (!ctx.audioWorklet) throw Error("AudioWorklet requires a secure page or localhost.");
    // A bundled file opened directly has an opaque origin. Its blob:null
    // URLs cannot reliably cross into the browser's AudioWorklet scope.
    if (location.protocol==="file:") {
      await ctx.audioWorklet.addModule("data:text/javascript;charset=utf-8,"+encodeURIComponent(source));
    } else {
      const blob=URL.createObjectURL(new Blob([source],{type:"application/javascript"}));
      try { await ctx.audioWorklet.addModule(blob); } finally { URL.revokeObjectURL(blob); }
    }
    const node=new AudioWorkletNode(ctx,"frankensim-clarinet",{
      numberOfInputs:0,numberOfOutputs:4,outputChannelCount:[1,1,1,1],
      processorOptions:{module:this.module,touch:TOUCH*BLOCK,outlet:this.outlet,point:this.point,...this.current},
    });
    node.onprocessorerror=()=>{
      node.disconnect();
      void ctx.close();
      this.context=undefined;
      this.ready=undefined; this.node=undefined;
      this.failed(Error("Audio stopped. Reset the player and try again."));
    };
    node.port.onmessage=({data})=>{
      if (data.type==="frame") {
        this.history.insert(data.at,data.packet,true);
        this.observed?.(data.packet);
        // Worklet messages already queued at a setup change can arrive late.
        if(data.flags!==this.current.flags)this.history.resetProbes();
      }
      else if (data.type==="played" && data.serial===this.serial) {
        if(this.reference && this.reference.start===undefined) {
          this.reference.start=data.clock/RATE;
          if(this.useStand)void this.cue(this.reference);
        }
        this.played(data.index,data.at);
      }
    };
    this.dry=ctx.createGain();
    this.side=ctx.createGain();
    this.spot=ctx.createGain();
    this.camera=ctx.createGain();
    this.stereo=ctx.createGain();
    this.dry.gain.value=this.inRoom||this.mic?0:1;
    this.side.gain.value=this.mic===1?1:0;
    this.spot.gain.value=this.mic===2?1:0;
    this.camera.gain.value=this.mic===3?1:0;
    this.stereo.gain.value=this.inRoom?1:0;
    this.monitor=ctx.createGain();
    this.monitor.gain.value=this.gain;
    this.model=ctx.createGain();
    this.stand=ctx.createGain();
    this.stand.gain.value=0;
    node.connect(this.dry).connect(this.model);
    node.connect(this.side,1).connect(this.model);
    node.connect(this.spot,2).connect(this.model);
    node.connect(this.camera,3).connect(this.model);
    node.connect(this.club(ctx)).connect(this.stereo).connect(this.model);
    this.model.connect(this.monitor);
    this.stand.connect(this.monitor);
    this.monitor.connect(ctx.destination);
    this.node=node;
  }

  async start(sequence:Gesture[], take?:Breath, recording?:string) {
    const token=++this.serial;
    if(this.reference)this.endReference();
    const ctx=this.context ??= new AudioContext({sampleRate:RATE,latencyHint:"interactive"});
    this.ready ??= this.connect(ctx);
    try {
      await Promise.all([ctx.resume(),this.ready]);
    } catch(error) {
      if (token!==this.serial) return;
      this.node?.disconnect();
      void ctx.close();
      this.context=undefined;
      this.ready=undefined;
      this.node=undefined;
      throw error;
    }
    if (token!==this.serial) return;
    if(recording && take) {
      this.reference={url:recording,frames:(take.pressure.length-1)*RATE/40};
    }
    this.routeListener();
    const events=sequence.map(note=>({
      ...note, pads:note.index<0 ? 0 : this.fingering(note.index)^(note.invert??0), scale:note.scale??1,
    }));
    this.node!.port.postMessage({type:"play",serial:token,events,take});
    if(this.pendingRelease===token) this.release();
  }

  release() {
    this.pendingRelease=this.serial;
    this.node?.port.postMessage({type:"release",serial:this.serial});
  }
  tongue() { this.node?.port.postMessage({ type:"tongue" }); }
  reset() {
    this.stop();
    this.history.resetProbes();
    this.node?.port.postMessage({type:"reset",...this.current});
  }
  stop() {
    ++this.serial;
    this.node?.port.postMessage({type:"stop"});
    if(this.reference)this.endReference();
  }
}
