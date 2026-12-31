import { decodePrelude, readContacts, readEdges, type Crossing, type Outline } from "./celloPrelude.ts";
import { readPlayer } from "./celloPlayer.ts";
import { arrival, fold, gunzip, haste, named, supply, unfold } from "./arrivingParts.ts";

// How a take is hosted. The opening holds what every moment needs: the facts
// and the score, the path of the bow, the outline of the whole waveform and
// the hands' card. Each part holds five seconds of the probes and the hands.
// pack() runs in the builder and open() in the page. What open() puts together
// is, byte for byte, the file of the solver.
const probes=15000, probeRate=3000;
/** The sound has parts of its own, equally long. */
export const soundRate=48000, soundPart=5*soundRate;
const cardOf=(file:Uint8Array)=>8+new DataView(file.buffer,file.byteOffset).getUint32(4,true);
const cat=(...parts:Uint8Array[])=>{
  const out=new Uint8Array(parts.reduce((n,p)=>n+p.length,0));
  let at=0;
  for(const part of parts){out.set(part,at);at+=part.length;}
  return out;
};
type Facts={
  take:number; hands:number; contacts:number; card:number; handCard:number;
  count:number; width:number; peaks:number[]; resultant:number[]; crossings?:Crossing[];
};
// The hands move at 200 Hz in rows of 112 numbers. A row between two parts is
// in both, because the page draws a moment from the rows on either side of it.
const handRow=224, handRows=probes/probeRate*200;
function places({count,width,card,handCard,hands}:Facts,take:Uint8Array,player:Uint8Array|undefined,part:number){
  const from=part*probes, to=Math.min(count,from+probes), codes=card+2*count/3;
  const row=handCard+part*handRows*handRow;
  return {from,to,codes:take.subarray(codes+from*width,codes+to*width),
    motion:player?.subarray(row,Math.min(hands,row+(handRows+1)*handRow))};
}

type Bytes=Uint8Array<ArrayBuffer>;
/** Read a whole take with every check of the page, then take it apart. */
export async function pack(take:Bytes,digest:string,{player,edges,contacts}:{player?:Bytes;edges?:Bytes;contacts?:Bytes}){
  const piece=decodePrelude(take.slice().buffer,true), {outline}=piece;
  if(player)await readPlayer(player.slice().buffer,piece);
  if(edges)await readEdges(edges.slice().buffer,piece);
  const card=cardOf(take), handCard=player ? cardOf(player) : 0;
  const facts:Facts={take:take.length,hands:player?.length ?? 0,contacts:contacts?.length ?? 0,card,handCard,
    count:piece.count,width:piece.scales.length,peaks:outline.peaks,resultant:outline.resultant,
    crossings:contacts && (await readContacts(contacts.slice().buffer,digest,piece)).crossings};
  const said=new TextEncoder().encode(JSON.stringify(facts)), size=new Uint8Array(4);
  new DataView(size.buffer).setUint32(0,said.length,true);
  const opening=cat(size,said,take.subarray(0,card),fold(take.subarray(card,card+2*facts.count/3),1,true),
    new Uint8Array(outline.envelope.buffer),player?.subarray(0,handCard) ?? new Uint8Array(),contacts ?? new Uint8Array());
  const parts=Array.from({length:Math.ceil(facts.count/probes)},(_,i)=>{
    const {codes,motion}=places(facts,take,player,i);
    return cat(fold(codes,facts.width),motion ? fold(motion,handRow/2,true) : new Uint8Array());
  });
  return {opening,parts};
}

/** The buffers have their full size from the start. put() fills in one part. */
export function unpack(opening:Uint8Array){
  const size=new DataView(opening.buffer,opening.byteOffset).getUint32(0,true);
  let at=4;
  const read=(n:number)=>{
    if(at+n>opening.length)throw new Error("Incomplete opening");
    return opening.subarray(at,at+=n);
  };
  const facts:Facts=JSON.parse(new TextDecoder().decode(read(size)));
  const take=new Uint8Array(facts.take), player=facts.hands ? new Uint8Array(facts.hands) : undefined;
  const path=2*facts.count/3;
  take.set(read(facts.card));
  unfold(read(path),take.subarray(facts.card,facts.card+path),1,true);
  const envelope=new Int8Array(read(envelopeBytes));
  player?.set(read(facts.handCard));
  const contacts=facts.contacts ? read(facts.contacts).slice().buffer : undefined;
  if(at!==opening.length)throw new Error("Oversize opening");
  const outline:Outline={peaks:facts.peaks,resultant:facts.resultant,envelope,probes};
  return {take:take.buffer,player:player?.buffer,contacts,crossings:facts.crossings,outline,
    put(part:number,bytes:Uint8Array){
      const {from,to,codes,motion}=places(facts,take,player,part);
      if(bytes.length!==codes.length+(motion?.length ?? 0))throw new Error("Incomplete part");
      unfold(bytes.subarray(0,codes.length),codes,facts.width);
      if(motion)unfold(bytes.subarray(codes.length),motion,handRow/2,true);
      return [from,to] as const;
    }};
}
const envelopeBytes=3*2*4096;

/** Open a hosted take. Its parts follow as the page asks for them. Only the
 * patient wait for a broken line. */
export async function open(opening:string,parts:string[],patient:boolean,changed:(error?:unknown)=>void){
  const {put,...files}=unpack(await gunzip(await arrival(opening,patient,changed)));
  const piece=decodePrelude(files.take,true,files.outline);
  if(parts.length!==Math.ceil(piece.count/probes))throw new Error("Incomplete performance");
  const coming=supply(parts.length,async(i,urgent,signal)=>{
    const [from,to]=put(i,await gunzip(await named(parts[i]!,haste(urgent,signal))));
    piece.admit(from,to);
  },(_,error)=>changed(error));
  const part=(probe:number)=>Math.max(0,Math.min(parts.length-1,Math.floor(probe/probes)));
  return {...files,piece,
    /** Fetch from this moment on, as many seconds ahead as given. */
    follow(probe:number,seconds:number,round=false){
      const first=part(probe-72), last=part(probe)+Math.ceil(seconds*probeRate/probes);
      coming.want(first,round ? last : Math.min(parts.length-1,last));
    },
    /** Fetch this moment first. Settles once the page can draw it. Without
     * patience the next failure is thrown, and nothing more is fetched. */
    async arrive(probe:number,patient=true){
      this.follow(probe,5);
      try { await this.late(probe,patient); }
      catch(error){
        coming.rest();
        throw error;
      }
    },
    /** Undefined when the page can draw this moment. Else it is fetched. */
    late(probe:number,patient=true):Promise<unknown>|undefined {
      const before=coming.late(part(probe-72),patient), after=coming.late(part(probe+72),patient);
      return before || after ? Promise.all([before,after]) : undefined;
    },
    /** Fetch no more: another take is on show. */
    rest:coming.rest,
  };
}
