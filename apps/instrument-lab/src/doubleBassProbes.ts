import {findAt,Pages,unpack,type Take,type Frame} from "./doubleBassRecital";

type Probe="power"|"load"|"detail"|"plates"|"motion"|"bridge"|"flex"|"radiation"|"air";
const entry=new Map<string,Pages<Float32Array>>();
const waiting=new Set<string>();
const failed=new Set<string>();

// Visual fields may arrive well after a seek. No asynchronous callback
// writes to the scene. Paint only the page covering the current sample.
export class Probes{
  missing=false;
  error=false;
  constructor(private paint:()=>void,private warn:(e:unknown)=>void){}
  begin(){this.missing=this.error=false;}
  retry(){failed.clear();}
  read(t:Take,k:Probe,i:number,optional=false){
    const url=t.files[k]?.[i];
    if(!url)return;
    const n=k==="flex"?t.modes:k==="motion"?t.fields!.hz.length:
      k==="air"?t.fields!.angles.length+1:0;
    const id=k+n;
    if(!entry.has(id)){
      entry.set(id,new Pages(k==="detail"?5:k==="bridge"||k==="plates"||k==="radiation"?2:4,async name=>{
        const buf=await unpack(name);
        if(!n)return new Float32Array(buf);
        const units=new Float32Array(buf,0,n),codes=new Int16Array(buf,4*n);
        const frames=codes.length/n;
        if(!Number.isInteger(frames))throw Error("Incomplete modal page");
        const data=new Float32Array(codes.length);
        for(let j=0;j<n;j++){
          const scale=units[j]!;
          for(let s=0;s<frames;s++){
            const code=codes[j*frames+s]!;
            data[s*n+j]=scale*code*Math.abs(code);
          }
        }
        return data;
      }));
    }
    const cache=entry.get(id)!;
    const data=cache.get(url);
    if(data)return data;
    if(!optional)this.missing=true;
    if(failed.has(url)){if(!optional)this.error=true;return;}
    if(!waiting.has(url)){
      waiting.add(url);
      void cache.load(url).catch(e=>{failed.add(url);this.warn(e);})
        .finally(()=>{waiting.delete(url);this.paint();});
    }
  }
  page(t:Take,f:Frame,k:Probe,playing:boolean){
    if(playing&&f.step>96000*(t.page-2))this.read(t,k,f.page+1,true);
    return this.read(t,k,f.page);
  }
  contact(t:Take,f:Frame,playing:boolean){
    const tiles=t.fields!.tiles,tick=f.page*t.page*96000+f.step;
    const index=findAt(tiles,tick,row=>row[0]),range=tiles[index];
    if(range&&range[0]<=tick&&tick<range[1]){
      const detail=this.read(t,"detail",index);
      const earlier=tiles[index-1],later=tiles[index+1];
      const left=earlier?.[1]===range[0]&&tick-range[0]<1152?this.read(t,"detail",index-1,true):null;
      const right=later?.[0]===range[1]&&range[1]-tick<=1152?this.read(t,"detail",index+1,true):null;
      if(detail)return trace(96000,tick-range[0],80,detail,left,right);
    }
    const a=this.page(t,f,"load",playing);
    if(!a)return;
    const left=f.step<1152?this.read(t,"load",f.page-1,true):null;
    const right=t.page*96000-f.step<=1152?this.read(t,"load",f.page+1,true):null;
    return trace(1000,Math.floor(f.step/96),80,a,left,right);
  }
}

// Channel-major continuous traces. At the ends of a detail window
// the absent samples are gaps, never held or interpolated contact states.
export function trace(rate:number,cursor:number,width:number,data:Float32Array,
  left?:Float32Array|null,right?:Float32Array|null){
  const n=data.length/width;
  const first=-(left?.length??0)/width-cursor,end=n+(right?.length??0)/width-cursor;
  function at(c:number,offset=0){
    const i=cursor+offset;
    if(i<0)return left&&i>=-left.length/width?left[(c+1)*(left.length/width)+i]!:NaN;
    if(i>=n)return right&&i-n<right.length/width?right[c*(right.length/width)+i-n]!:NaN;
    return data[c*n+i]!;
  }
  return {at,rate,cursor,first,end};
}
export type Trace=ReturnType<typeof trace>;
