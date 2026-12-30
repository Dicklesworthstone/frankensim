import { supply } from "./arrivingParts.ts";

// A long recording that sounds while it is still arriving. It is hosted as
// parts of equal duration, each a lossless file of its own. A part is decoded
// when its turn comes, so no device ever holds the whole recording decoded.
//
// An <audio> element could stream one file. But an element that feeds an audio
// graph is not to be trusted with a jump: WebKit let the old place sound on for
// a second and then stayed 1.04 s behind the element's own clock (macOS 27,
// December 2026). Here every sample has its place on the clock of the graph.

// WebKit can interpolate a source that does not start on a whole sample, and
// so all pieces start on multiples of 1/128 s, which floating point holds
// exactly. At 48 kHz that is 375 samples.
const tick=1/128;
// Two parts of five seconds outlast a timer that a hidden page slows down.
const ahead=8;

/** A recording of `length` samples per channel. Each part holds `size` of them
 * and the first one of the next part, for playing slower than recorded. */
export interface Tape {
  readonly length:number;
  readonly rate:number;
  readonly size:number;
  /** Have the sound from this sample on ready, should it be wanted. */
  cue(sample:number):void;
  /** Undefined if this sample and the next two seconds are here. Else they are
   * fetched, and the promise settles once they are or once another place is
   * wanted. Impatient callers hear of their next failure. */
  late(sample:number,patient?:boolean):Promise<unknown>|undefined;
  /** Fetch no more: another recording plays. */
  rest():void;
  /** Fetch the parts from here on. The last wish counts. */
  want(from:number,to:number):void;
  /** The decoded part, as soon as it is here. Undefined if another place was
   * wanted meanwhile. */
  part(context:BaseAudioContext,part:number):Promise<AudioBuffer|undefined>;
}

/** load() fetches the file of one part. changed() hears of a failure, after
 * which the part is asked for again. */
export function tape(length:number,rate:number,size:number,
  load:(part:number,urgent:boolean,signal:AbortSignal)=>Promise<ArrayBuffer>,changed:(error?:unknown)=>void):Tape{
  const count=Math.ceil(length/size), files=new Array<ArrayBuffer>(count);
  if(!Number.isInteger(size/(tick*rate)))throw new Error("Parts must begin on the clock's ticks");
  const parts=supply(count,async(i,...how)=>{files[i]=await load(i,...how);},(_,error)=>changed(error));
  const holds=(sample:number)=>Math.max(0,Math.min(count-1,Math.floor(sample/size)));
  // The parts that sound now and next. The oldest makes room.
  const decoded=new Map<number,Promise<AudioBuffer>>();
  return {
    length,rate,size,want:parts.want,
    cue(sample){parts.want(holds(sample),Math.min(count-1,holds(sample)+1));},
    late(sample,patient){
      const now=parts.late(holds(sample),patient), soon=parts.late(holds(sample+2*rate),patient);
      return now || soon ? Promise.all([now,soon]) : undefined;
    },
    rest:parts.rest,
    async part(context,i){
      await parts.late(i);
      if(!files[i])return;
      let sound=decoded.get(i);
      if(!sound){
        const samples=Math.min(size+1,length-i*size);
        // Decoding takes the bytes away from the copy that it gets.
        sound=context.decodeAudioData(files[i]!.slice(0)).then(buffer=>{
          // Some decoders leave its padding on an MP3, which a part never is.
          if(buffer.sampleRate!==rate || Math.abs(buffer.length-samples)>.08*rate)
            throw new Error("Unexpected length of sound");
          return buffer;
        });
        sound.catch(()=>decoded.delete(i));
        decoded.set(i,sound);
        if(decoded.size>3)decoded.delete(decoded.keys().next().value!);
      }
      return sound;
    },
  };
}

export interface Reel {
  loop:boolean;
  /** The sample that sounds at this time of the context. While a part is
   * late, it stands still. Before anything sounds, it is where to begin. */
  at(time:number):number;
  /** For how many seconds nothing has been there to play. */
  dry(time:number):number;
  /** Go on with another recording of the same performance, at the very sample
   * where this one leaves off. Its part should be decoded before. */
  pass(to:AudioNode,tape:Tape):Reel;
  stop():void;
}

/** Play from this sample on, joining part to part on the context's clock. Parts
 * are asked for `reach` seconds ahead. The end of the recording calls ended(). */
export function reel(context:AudioContext,to:AudioNode,tape:Tape,{from,start=0,speed=1,loop=false,before,reach,ended,failed}:{
  from:number;start?:number;speed?:number;loop?:boolean;
  /** What at() says until this reel is heard. */
  before?:(time:number)=>number;
  reach():number;ended():void;failed(error:unknown):void;
}):Reel{
  const {length,rate,size}=tape, count=Math.ceil(length/size), grid=tick*rate;
  // Pieces on the clock, in order. A turn counts parts on through every loop.
  type Piece={turn:number;frame:number;frames:number;when:number;until:number;node:AudioBufferSourceNode};
  const pieces:Piece[]=[];
  // It sounds from the tick before the sample that was asked for.
  const place=Math.min(length-1,Math.max(0,from)), begin=Math.floor(place/grid)*grid;
  const pressed=context.currentTime, first=Math.floor(begin/size);
  let turn=first, offset=begin%size, when=start;
  let limit=loop ? Infinity : count, busy=false, over=false;
  // Cutting into sounding music clicks. This gate opens and closes in the time
  // of a tick or two.
  const gate=context.createGain();
  gate.connect(to);
  // The end of what stands on the clock, once the gate is to close there.
  let closing=0;

  function schedule(buffer:AudioBuffer){
    const frame=turn%count*size+offset, frames=Math.min(size-offset,length-frame);
    const due=when;
    // Late, first, or behind an end that is no multiple of a tick.
    when=Math.ceil(Math.max(when,context.currentTime+.02)/tick)*tick;
    const late=when>due+tick;
    if(closing===due && !late)gate.gain.cancelScheduledValues(due-tick);
    if(pieces.length ? late : begin){
      gate.gain.setValueAtTime(0,when);
      gate.gain.linearRampToValueAtTime(1,when+tick);
    }
    const node=context.createBufferSource(), piece:Piece={turn,frame,frames,when,until:when+frames/rate/speed,node};
    node.buffer=buffer;
    node.playbackRate.value=speed;
    node.connect(gate);
    node.onended=()=>{
      node.disconnect();
      if(!over && piece.turn+1===limit)finish();
    };
    node.start(when,offset/rate,frames/rate);
    // The latency of a loudspeaker lets a listener hear what is past here.
    while(pieces.length>1 && pieces[1]!.when<context.currentTime-2)pieces.shift();
    pieces.push(piece);
    when=piece.until;
    offset=0;
    turn++;
  }
  async function pump(){
    if(busy || over)return;
    busy=true;
    try{
      while(!over && turn<limit && when<context.currentTime+ahead){
        const next=turn, last=next%count+Math.max(1,Math.ceil(reach()*rate/size));
        tape.want(next%count,limit===Infinity ? last : Math.min(count-1,last));
        const buffer=await tape.part(context,next%count);
        // Leaving a loop can call a part off that was still being decoded.
        if(buffer && !over && turn===next && turn<limit)schedule(buffer);
      }
    }catch(error){
      if(!over){
        close(context.currentTime);
        failed(error);
      }
    }finally{busy=false;}
  }
  /** What follows is not here half a second before it is due. */
  function brace(){
    const last=pieces.at(-1);
    if(!last || last.turn+1===limit || closing===last.until || last.until>context.currentTime+.5)return;
    closing=last.until;
    gate.gain.setTargetAtTime(0,Math.max(context.currentTime,closing-tick),tick/4);
  }
  function finish(){
    over=true;
    clearInterval(timer);
    gate.disconnect();
    ended();
  }
  /** Fall silent from this time on. */
  function close(time:number){
    over=true;
    clearInterval(timer);
    const last=sounding(time);
    for(const piece of pieces)if(piece.when>time)drop(piece);
    if(!last || last.until<=context.currentTime){
      gate.disconnect();
      return;
    }
    gate.gain.cancelScheduledValues(time);
    gate.gain.setTargetAtTime(0,time,tick/4);
    last.node.onended=()=>{
      last.node.disconnect();
      gate.disconnect();
    };
    last.node.stop(time+2*tick);
  }
  const timer=setInterval(()=>{
    // As above, a listener hears what is past here. Then the last reel can go.
    if(pieces[0] && pieces[0].when<context.currentTime-2)before=undefined;
    brace();
    void pump();
  },250);
  void pump();

  const sounding=(time:number)=>pieces.filter(p=>p.when<=time).at(-1);
  function drop({node}:Piece){
    node.onended=null;
    node.stop();
    node.disconnect();
  }
  return {
    get loop(){return limit===Infinity;},
    set loop(on){
      if(on===(limit===Infinity))return;
      if(on){
        limit=Infinity;
        void pump();
        return;
      }
      // Stop at the next end. Call off what stands on the clock behind it.
      const now=sounding(context.currentTime) ?? pieces[0];
      limit=(Math.floor((now?.turn ?? turn)/count)+1)*count;
      while(pieces.length && pieces.at(-1)!.turn>=limit)drop(pieces.pop()!);
      if(turn>limit){
        turn=limit;
        when=pieces.at(-1)?.until ?? 0;
      }
      // Nothing is left to sound if the start was still on its way.
      if(turn===limit && when<=context.currentTime)finish();
    },
    at(time){
      const piece=sounding(time);
      if(!piece)return before?.(time) ?? place;
      const now=piece.frame+Math.min(piece.frames,Math.max(0,time-piece.when)*rate*speed);
      return piece.turn===first ? Math.max(place,now) : now;
    },
    dry:time=>Math.max(0,time-(pieces.at(-1)?.until ?? pressed)),
    pass(to,tape){
      const time=Math.ceil((context.currentTime+.05)/tick)*tick;
      const next=reel(context,to,tape,{from:this.at(time),start:time,speed,loop:limit===Infinity,
        before:now=>this.at(Math.min(now,time)),reach,ended,failed});
      close(time);
      return next;
    },
    stop(){if(!over)close(context.currentTime);},
  };
}
