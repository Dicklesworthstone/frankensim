// Sound from an engine's Worker to the sound thread through shared memory, for one writer and one reader.
// In WebKit a message between these two waits for the page's own thread, and a 3D view keeps that busy for longer than a live
// queue lasts. Shared memory needs a page that is served with `Cross-Origin-Opener-Policy: same-origin` and
// `Cross-Origin-Embedder-Policy: require-corp`; without it the engines use the messages of sink-worklet.js.
//
// The counts of frames run on past 2^31 and are only ever compared by their difference.

/** Odd while the reader changes the three after it. */
const TURN=0,READ=1,FRAME=2,LATE=3,WRITTEN=4,STATE=5,HEAD=8;
/** Frames in the ring, a power of two: 171 ms at 48 kHz. */
const FRAMES=8192;
const HOLD=0,PLAY=1,DRAIN=2,CLOSED=3;

/** A second plane, when requested, shares the first plane's sample clock. */
export const ringMemory=(channels:1|2=1)=>new SharedArrayBuffer(4*(HEAD+FRAMES*channels));
/** End the reader for good. */
export const closeRing=(memory:SharedArrayBuffer)=>{Atomics.store(new Int32Array(memory,0,HEAD),STATE,CLOSED);};

export class RingWriter{
  private readonly head:Int32Array;private readonly samples:Float32Array;
  private base=0;
  constructor(memory:SharedArrayBuffer){this.head=new Int32Array(memory,0,HEAD);this.samples=new Float32Array(memory,4*HEAD);}
  /** Count from here. The reader is silent until `play`, so that a queue can be filled first. */
  hold(){Atomics.store(this.head,STATE,HOLD);Atomics.store(this.head,LATE,0);this.base=Atomics.load(this.head,WRITTEN);}
  play(){Atomics.store(this.head,STATE,PLAY);}
  /** Play what is left. Silence after it is no fault. */
  drain(){Atomics.store(this.head,STATE,DRAIN);}
  write(sound:Float32Array,second?:Float32Array){
    if((this.samples.length===2*FRAMES)!==!!second||second&&second.length!==sound.length)throw Error("Shared audio channel mismatch");
    const at=Atomics.load(this.head,WRITTEN);
    for(let i=0;i<sound.length;i++)this.samples[at+i&FRAMES-1]=sound[i]!;
    if(second)for(let i=0;i<sound.length;i++)this.samples[FRAMES+(at+i&FRAMES-1)]=second[i]!;
    Atomics.store(this.head,WRITTEN,at+sound.length|0);
  }
  /** `waiting`: frames not played yet. `played`: frames played since `hold`, the last of them just before the context's frame `at`.
   *  `late`: blocks since `hold` for which there was not enough. */
  look(){
    for(;;){
      const turn=Atomics.load(this.head,TURN);if(turn&1)continue;
      const read=Atomics.load(this.head,READ),at=Atomics.load(this.head,FRAME),late=Atomics.load(this.head,LATE);
      if(Atomics.load(this.head,TURN)===turn)return{waiting:Atomics.load(this.head,WRITTEN)-read|0,played:Math.max(0,read-this.base|0),at,late};
    }
  }
  /** When the reader takes its next block, or `ms` later. A Worker's timers are too uneven for a short queue. It counts from now and
   *  not from the last `look`: an engine slower than its sound would else go on without a pause, and never hear of a key let go. */
  next(ms:number):Promise<unknown>{
    const wait=(Atomics as {waitAsync?:(a:Int32Array,i:number,v:number,ms:number)=>{value:unknown}}).waitAsync?.(this.head,TURN,Atomics.load(this.head,TURN),ms);
    return wait?Promise.resolve(wait.value):new Promise(done=>setTimeout(done));
  }
}

export class RingReader{
  private readonly head:Int32Array;private readonly samples:Float32Array;
  constructor(memory:SharedArrayBuffer){this.head=new Int32Array(memory,0,HEAD);this.samples=new Float32Array(memory,4*HEAD);}
  /** Fill `out`, which sounds from the context's frame `frame` on. False when the ring is closed. */
  pull(out:Float32Array,frame:number,second?:Float32Array){
    const state=Atomics.load(this.head,STATE);if(state===CLOSED)return false;
    const read=Atomics.load(this.head,READ),n=state===HOLD?0:Math.min(out.length,Atomics.load(this.head,WRITTEN)-read|0);
    for(let i=0;i<n;i++)out[i]=this.samples[read+i&FRAMES-1]!;
    out.fill(0,n);
    if(second){
      for(let i=0;i<n;i++)second[i]=this.samples[FRAMES+(read+i&FRAMES-1)]!;
      second.fill(0,n);
    }
    Atomics.add(this.head,TURN,1);
    Atomics.store(this.head,READ,read+n|0);Atomics.store(this.head,FRAME,frame+out.length|0);
    if(state===PLAY&&n<out.length)Atomics.add(this.head,LATE,1);
    Atomics.add(this.head,TURN,1);Atomics.notify(this.head,TURN);
    return true;
  }
}
