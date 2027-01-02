import {quantum,state,extra,stride,ears} from "./liveDriver";
import {SR,type Kind} from "./take";

export type Block={data:Float32Array;frame:number;field:boolean;note?:number;final:boolean;
  missed:number;cost:number};

// A three-second moving history. The plots use absolute sample numbers
// from the receiver, including rests, not requestAnimationFrame time.
function ring(rows:number,cols:number){
  const data=new Float32Array(rows*cols);
  return {
    data,rows,first:-rows,
    sample(k:number,i:number){return data[(i<0?i+rows:i%rows)*cols+k]!;},
    gap(after:number,until:number){
      const count=until-after;
      if(count<=0)return;
      if(count>=rows){data.fill(0);return;}
      const a=after%rows,b=a+count;
      data.fill(0,a*cols,Math.min(b,rows)*cols);
      if(b>rows)data.fill(0,0,(b-rows)*cols);
    },
    seal(end:number){this.first=end-rows;},
  };
}

export class Stream{
  kind:Kind;
  row=new Float32Array(state);
  note?:number;
  readonly tip=ring(1024,9);
  readonly air=ring(384,25);
  readonly breath=ring(375,1);
  private readonly pressure=ring(SR*3,1);
  private readonly mirror=new Float32Array(this.pressure.rows*2);
  frame=0;
  missed=0;
  idle=true;
  constructor(kind:Kind,readonly stereo=false){
    this.kind=kind;
    this.row[321]=this.row[84]=.00060;
    for(let i=3;i<this.tip.data.length;i+=9)this.tip.data[i]=this.row[321]!;
  }
  get time(){return (this.frame-1)/SR;}
  get audio(){
    const first=this.frame%this.pressure.rows;
    return this.mirror.subarray(first,first+this.pressure.rows);
  }
  append(block:Block){
    const {frame:end,data}=block;
    const start=end-quantum;
    this.idle=block.final;this.missed=block.missed;
    this.note=block.note;
    this.row.set(data.subarray(quantum,extra));
    const {air,tip,breath,pressure}=this;
    const b=Math.floor(end/3);
    if(start!==this.frame||!block.field)
      air.gap(Math.floor(this.frame/3),block.field?Math.ceil(start/3):Math.ceil(end/3));
    tip.gap(this.frame,start);
    breath.gap(Math.floor(this.frame/384),Math.floor(start/384));
    const j=Math.floor((end-1)/384);
    breath.data[j%breath.rows]=this.row[320]!;
    breath.seal(j+1);
    if(start>this.frame){
      pressure.gap(this.frame,start);
      this.mirror.set(pressure.data);this.mirror.set(pressure.data,pressure.rows);
    }
    for(let i=0;i<quantum;i++){
      const f=start+i,pos=f%pressure.rows,k=extra+i*stride;
      const sample=data[(this.stereo?ears:0)+i]!/5;
      this.mirror[pos]=this.mirror[pressure.rows+pos]=pressure.data[pos]=sample;
      const q=f%tip.rows*9;
      for(let n=0;n<9;n++)tip.data[q+n]=data[k+n]!;
      if(block.field){
        // Match the recital's rectangular 16 kHz aperture. A group of
        // three can straddle the 128-sample packet boundary.
        const u=Math.floor(f/3)%air.rows*25;
        for(let n=0;n<25;n++){
          const previous=f%3?air.data[u+n]!:0;
          air.data[u+n]=previous+data[k+9+n]!/3;
        }
      }
    }
    this.frame=end;
    tip.seal(end);air.seal(b);
  }
}
