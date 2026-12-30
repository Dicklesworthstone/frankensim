// CEL1, tools/cello_player.py. Metres, radians, newtons and milliseconds.
// The hands have their own sampling rate but share the audio's origin.
import { digestOf } from "./arrivingParts.ts";
type Triple=[number,number,number];
type Card={
  duration:number; step:number; stride:number;
  origin:Triple; basis:Triple[]; knuckles:Triple[];
  bones:[number,number,number,number][];
  grasp:[number,number][]; levers:number[]; support:[number,number][];
  // Station on the middle phalanx, pulp depth, stick centre height,
  // stick radius and unloaded contact angle. A zero pair selects the
  // distal pad. Earlier takes without a contact table use four tips.
  contact?:[number,number,number,number,number][];
  thumbAt?:number;
};
export type Digit={
  angles:Triple;
  depth:number;
  force:number;
  pulls:[number,number,number,number];
  yaw:number;
  travel:number;
  mask:number;
};
export type Gesture={
  card:Card; frog:Triple; angle:number; lift:number; side:number; station:number; roll:number;
  pressure:number; intention:number;
  left:Digit[]; right:Digit[];
};

/** digest: that of a file whose rows are still arriving. The build checked it. */
export async function readPlayer(bytes:ArrayBuffer, owner:{player?:string;count:number}, digest?:string){
  const view=new DataView(bytes);
  if(!owner.player || bytes.byteLength<8 || view.getUint32(0)!==0x43454c31)
    throw new Error("Missing CEL1 hand motion");
  if((digest ?? await digestOf(bytes))!==owner.player)
    throw new Error("Hands belong to another performance");
  const base=8+view.getUint32(4,true);
  if(base>bytes.byteLength)throw new Error("Truncated hand card");
  const card:Card=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,8,base-8)));
  const {duration,step,stride}=card;
  const end=Math.ceil(duration/step);
  const row=(r:number[],n:number)=>Array.isArray(r) && r.length===n && r.every(Number.isFinite);
  const matrix=(a:number[][],n:number,m:number)=>Array.isArray(a) && a.length===n && a.every(r=>row(r,m));
  if(step!==5 || stride!==112 || duration!==owner.count/3 || !Number.isSafeInteger(duration) ||
     duration<1 || base+2*stride*(end+1)!==bytes.byteLength ||
     !row(card.origin,3) || !matrix(card.basis,3,3) || !matrix(card.knuckles,4,3) ||
     !matrix(card.bones,5,4) || !card.bones.every(b=>b.every(x=>x>.001 && x<.1)) ||
     !matrix(card.grasp,4,2) || !row(card.levers,4) || !matrix(card.support,2,2) ||
     (card.contact!==undefined && (!matrix(card.contact,4,5) || !Number.isFinite(card.thumbAt) ||
       card.contact.some(([s,h,,r],i)=>r<=0 || r>.01 ||
         ((s!==0||h!==0)&&(s<=0||s>card.bones[i]![1]||h<=0||h>card.bones[i]![3]))))))
    throw new Error("Invalid anatomy or performance clock");
  function at(ms:number):Gesture {
    if(!Number.isFinite(ms))throw new RangeError("Invalid hand time");
    const t=Math.max(0,Math.min(duration,ms));
    const a=Math.min(end-1,Math.floor(t/step)), b=a+1;
    const u=(t-step*a)/(Math.min(duration,step*b)-step*a);
    const code=(i:number,j:number)=>view.getInt16(base+2*(i*stride+j),true);
    const value=(j:number,scale:number)=>(code(a,j)*(1-u)+code(b,j)*u)/scale;
    const digit=(j:number,stop=false):Digit=>{
      const force=value(j+4,1e3), travel=stop ? value(j+10,1e6) : 0;
      // Use the nearest assignment. Only borrow the other endpoint
      // while an interpolated load or displacement still needs it.
      let mask=stop ? code(u<.5 ? a : b,j+11) : 0;
      if(stop && !mask && u>0 && u<1 && (force>0 || travel>0))
        mask=code(u<.5 ? b : a,j+11);
      return {
        angles:[value(j,1e4),value(j+1,1e4),value(j+2,1e4)],
        depth:value(j+3,1e6), force,
        pulls:[value(j+5,100),value(j+6,100),value(j+7,100),value(j+8,100)],
        yaw:stop ? value(j+9,1e4) : 0,
        travel,mask,
      };
    };
    return {
      card, frog:[value(0,5e4),value(1,5e4),value(2,5e4)],
      angle:value(3,1e4),lift:value(4,1e6),side:value(5,1e5),
      station:value(6,5e4),roll:value(7,1e6),pressure:value(8,1e3),intention:value(9,1e3),
      left:[digit(10,true),digit(22,true),digit(34,true),digit(46,true),digit(94)],
      right:[digit(58),digit(67),digit(76),digit(85),digit(103)]
    };
  }
  return {card,at};
}
export type Player = Awaited<ReturnType<typeof readPlayer>>;
