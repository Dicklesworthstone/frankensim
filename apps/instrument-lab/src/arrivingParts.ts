// A long record that is used while it is still arriving. It is hosted as parts
// of equal duration and read from a buffer that has room for all of them.

/** A record is known by its bytes or by their SHA-256. */
export type Owner=ArrayBuffer|string;
const digests=new WeakMap<ArrayBuffer,Promise<string>>();
export const hex=(bytes:ArrayBuffer|Uint8Array)=>
  Array.from(new Uint8Array(bytes),x=>x.toString(16).padStart(2,"0")).join("");
export function digestOf(owner:Owner){
  if(typeof owner==="string")return owner;
  let digest=digests.get(owner);
  if(!digest){
    digest=crypto.subtle.digest("SHA-256",owner).then(hex);
    digests.set(owner,digest);
  }
  return digest;
}

/** A new upload replaces every file of a page that is still open. */
export const outdated=(error:unknown)=>[404,409].includes((error as Error)?.cause as number);

type Wish={
  priority?:RequestPriority;
  /** For how many milliseconds the line may be silent. */
  silence?:number;
  signal?:AbortSignal;
  cache?:RequestCache;
};
/** Fetch a file. A slow line may take its time, but one that falls silent is
 * given up. */
export async function fetched(url:string,{silence=30000,signal,...how}:Wish={}){
  const controller=new AbortController(), leave=()=>controller.abort();
  let timer:ReturnType<typeof setTimeout>|undefined;
  const listen=()=>{
    clearTimeout(timer);
    timer=setTimeout(leave,silence);
  };
  signal?.addEventListener("abort",leave);
  if(signal?.aborted)leave();
  listen();
  try{
    const response=await fetch(url,{...how,signal:controller.signal});
    if(!response.ok)throw new Error("Missing "+url,{cause:response.status});
    const reader=response.body!.getReader(), pieces:Uint8Array[]=[];
    for(;;){
      const {done,value}=await reader.read();
      if(done)break;
      listen();
      pieces.push(value);
    }
    const bytes=new Uint8Array(pieces.reduce((n,p)=>n+p.length,0));
    let at=0;
    for(const piece of pieces){bytes.set(piece,at);at+=piece.length;}
    return bytes.buffer;
  }finally{
    clearTimeout(timer);
    signal?.removeEventListener("abort",leave);
  }
}
/** Fetch a file whose name ends in the first 20 hex digits of its SHA-256. The
 * browser may have kept a damaged copy. It is replaced once. */
export async function named(url:string,wish:Wish={}):Promise<ArrayBuffer>{
  const bytes=await fetched(url,wish);
  if(url.includes("-"+(await digestOf(bytes)).slice(0,20)+"."))return bytes;
  if(wish.cache==="reload")throw new Error("Damaged "+url);
  return named(url,{...wish,cache:"reload"});
}
/** Somebody waits for an urgent part. It is asked for again before long. */
export const haste=(urgent:boolean,signal:AbortSignal):Wish=>
  urgent ? {priority:"high",silence:10000,signal} : {priority:"low",signal};
export async function gunzip(bytes:ArrayBuffer){
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** The one file that everything else waits for. While the line is broken a
 * patient caller waits too, and changed() hears of every failure. */
export function arrival(url:string,patient:boolean,changed:(error?:unknown)=>void){
  return new Promise<ArrayBuffer>((done,fail)=>{
    const one=supply(1,async(_,...how)=>{done(await named(url,haste(...how)));},(_,error)=>{
      changed(error);
      if(!error || patient && !outdated(error))return;
      fail(error);
      one.rest();
    });
    void one.late(0);
  });
}

/** Rows of bytes, or of little-endian 16-bit numbers when wide, compress much
 * better column by column, each value as its difference from the row before.
 * All low bytes of a wide column come before its high bytes. */
export function fold(rows:Uint8Array,width:number,wide=false){
  const size=wide ? 2 : 1, count=rows.length/(width*size);
  if(!Number.isInteger(count))throw new Error("Incomplete rows");
  const out=new Uint8Array(rows.length);
  for(let j=0,at=0;j<width;j++,at+=count*size){
    let last=0;
    for(let i=0,k=j*size;i<count;i++,k+=width*size){
      const x=wide ? rows[k]!|rows[k+1]!<<8 : rows[k]!, step=x-last;
      out[at+i]=step;
      if(wide)out[at+count+i]=step>>8;
      last=x;
    }
  }
  return out;
}
/** Undo fold(), writing into the rows' places in the record. */
export function unfold(folded:Uint8Array,rows:Uint8Array,width:number,wide=false){
  const size=wide ? 2 : 1, count=rows.length/(width*size);
  if(folded.length!==rows.length || !Number.isInteger(count))throw new Error("Incomplete rows");
  for(let j=0,at=0;j<width;j++,at+=count*size){
    let x=0;
    for(let i=0,k=j*size;i<count;i++,k+=width*size){
      x+=folded[at+i]!;
      if(wide)x+=folded[at+count+i]!<<8;
      rows[k]=x;
      if(wide)rows[k+1]=x>>8;
    }
  }
}

/** The first index from here on that passes the test, or the end. late() tells
 * what must still arrive. Undefined if still() fails after such a wait. */
export async function search(from:number,end:number,test:(i:number)=>boolean,
  late:(i:number)=>Promise<unknown>|undefined,still:()=>boolean){
  for(let i=from;i<end;i++){
    let wait:Promise<unknown>|undefined;
    while(wait=late(i)){
      await wait;
      if(!still())return;
    }
    if(test(i))return i;
  }
  return end;
}

/** Keep the parts coming that are needed next. load(part) fetches one and puts
 * it in its place, unless its signal calls it off. changed(part) hears of each
 * arrival, or of a failure. Twice as many lanes are open to what somebody
 * waits for and the first two wanted. */
export function supply(count:number,load:(part:number,urgent:boolean,signal:AbortSignal)=>Promise<void>,
  changed:(part:number,error?:unknown)=>void,lanes=2){
  const there=new Array<boolean>(count).fill(false), running=new Map<number,AbortController>();
  // What somebody waits for, the newest last. The impatient hear of a failure.
  const waiting=new Map<number,{task:Promise<void>;done:()=>void;hasty:((error:unknown)=>void)[]}>();
  const gone=new Set<number>();
  let first=0,last=-1,failures=0;
  let timer:ReturnType<typeof setTimeout>|undefined, moved:ReturnType<typeof setTimeout>|undefined;
  function next(){
    if(timer!==undefined)return;
    for(const part of [...waiting.keys()].reverse())start(part,true);
    for(let i=first;i<=last;i++)start(i%count,i<first+2);
  }
  function rested(){
    clearTimeout(timer);
    timer=undefined;
  }
  // Whoever waited has gone to another place, or asks again.
  function leave(){
    rested();
    for(const {done} of waiting.values())done();
    waiting.clear();
    gone.clear();
  }
  function drop(useless:(part:number)=>boolean){
    for(const [part,call] of running)if(useless(part)){
      running.delete(part);
      call.abort();
    }
  }
  function start(part:number,urgent:boolean){
    if(there[part] || gone.has(part) || running.has(part) || running.size>=(urgent ? 2*lanes : lanes))return;
    const call=new AbortController();
    running.set(part,call);
    load(part,urgent,call.signal).then(()=>{
      if(running.get(part)===call)running.delete(part);
      there[part]=true;
      failures=0;
      waiting.get(part)?.done();
      waiting.delete(part);
      changed(part);
      next();
    },error=>{
      if(call.signal.aborted)return;
      running.delete(part);
      for(const fail of waiting.get(part)?.hasty.splice(0) ?? [])fail(error);
      changed(part,error);
      // A file that is gone stays gone. Only another wish asks for it again.
      if(outdated(error)){
        gone.add(part);
        return;
      }
      // Leave a broken line some time, but never so much that a listener
      // whose line is back would still be waiting for the picture. All that
      // fails together counts once.
      timer??=setTimeout(()=>{rested();next();},Math.min(8000,500*2**failures++));
    });
  }
  // A browser hears first that the line is back.
  globalThis.addEventListener?.("online",()=>{
    rested();
    next();
  });
  return {
    /** Ask for these parts in this order. Past the end it goes on from the
     * start. A new wish replaces the last one, so that dragging through a
     * record does not queue everything it passes. */
    want(from:number,to:number){
      to=Math.min(to,from+count-1);
      if(from===first && to===last)return;
      const jump=from!==first && from!==(first+1)%count;
      if(from!==first)leave();
      first=from;
      last=to;
      // The lanes belong to the new place, on a slow line above all. Dragging
      // passes many places. Only the one where it rests calls the others off.
      if(jump){
        clearTimeout(moved);
        moved=setTimeout(()=>{
          drop(part=>!waiting.has(part) && (part-first+count)%count>Math.min(last-first,2*lanes-1));
          next();
        },150);
      }
      next();
    },
    /** Fetch no more, for nobody. */
    rest(){
      leave();
      clearTimeout(moved);
      drop(()=>true);
      first=0;
      last=-1;
    },
    /** Undefined for a part that is here. Else it is fetched first, wanted or
     * not. Settles once it is here, or once a wish for another place has
     * replaced this one. Impatient callers hear of its next failure. */
    late(part:number,patient=true){
      if(there[part])return;
      let wait=waiting.get(part);
      if(!wait){
        let done=()=>{};
        wait={task:new Promise<void>(resolve=>{done=resolve;}),done:()=>done(),hasty:[]};
      }
      const {task,hasty}=wait;
      waiting.delete(part);
      waiting.set(part,wait);
      gone.delete(part);
      if(!patient)rested();
      next();
      return patient ? task : Promise.race([task,new Promise<never>((_,fail)=>{hasty.push(fail);})]);
    },
  };
}
