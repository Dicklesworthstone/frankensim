import {clamp,gold,milk,mint,muted,paper,trace} from "./observatory.ts";
import type {Trial} from "./rehearsal.ts";
import {columns} from "./take.ts";
import type {Inset} from "./recitalStage.ts";

export type Pair=[Trial,Trial];
export const hzText=(v:number)=>v?Math.round(v)+" Hz":"—";

// The two runs never share a field, even where their controls coincide.
// Both RMS curves use the same scale and the same 16 field samples per
// command. Keep the abscissa on the actual projected tube.
export function compareBores(pair:Pair,k:number,length:number,col?:number):Inset{
  return (c,point,w,h,_view,_row,home)=>{
    if(!home)return;
    const base=h*.91;
    const x=(i:number)=>point(length*i/110,0)[0];
    c.beginPath();c.moveTo(x(0),base);c.lineTo(x(110),base);
    c.strokeStyle=muted+"7e";c.lineWidth=1;c.stroke();
    let peak=1;
    for(const trial of pair)for(let i=0;i<111;i++)peak=Math.max(peak,trial.rms[k*111+i]!);
    // Share the scale. Expand it above 1 kPa and print the new ceiling.
    const scale=Math.max(1000,peak);
    for(const [j,trial] of pair.entries()){
      const color=j?mint:gold;
      c.beginPath();c.moveTo(x(0),base);
      for(let i=0;i<111;i++)c.lineTo(x(i),base-h*.25*trial.rms[k*111+i]!/scale);
      c.lineTo(x(110),base);c.fillStyle=color+"26";c.fill();
      c.strokeStyle=color;c.lineWidth=j?1.6:3.2;c.stroke();
    }
    c.textAlign="center";c.fillStyle=muted;c.font="10px 'JetBrains Mono',monospace";
    c.fillText("0 – "+Math.ceil(scale)+" Pa RMS · 2.67 ms",w/2,h-6);
    if(col!==undefined&&col>=16&&col<=126){
      const at=x(col-16);
      c.beginPath();c.moveTo(at,h*.43);c.lineTo(at,base);
      c.strokeStyle=milk;c.lineWidth=1.4;c.stroke();
      c.beginPath();c.arc(at,h*.5,3,0,2*Math.PI);c.fillStyle=milk;c.fill();
    }
  };
}

const left=77,right=11;
export function breathPlot(canvas:HTMLCanvasElement){
  const layer=document.createElement("canvas");
  let lo=0,hi=0,valid=false;
  function index(clientX:number){
    const u=clamp((clientX-canvas.getBoundingClientRect().left-left)/(canvas.clientWidth-left-right));
    return Math.round(128*(lo+u*(hi-lo)));
  }
  function draw(pair:Pair,j:number,zoom:boolean){
    const p=paper(canvas),{w,h,c,label,line,dot}=p;
    if(w<=left+right||h<100)return;
    const a=pair[0],k=Math.floor(j/128);
    const begin=zoom?a.start/128:0,end=zoom?begin+a.detail.length/(128*columns):a.inputs.length/2-1;
    const x=(t:number)=>left+(w-left-right)*(t-begin)/(end-begin);
    const step=(h-27)/4;
    const y=(i:number,v:number)=>3+step*(i+.96-.84*clamp(v));
    const names=["Target","Inlet","Jet","Mic"];
    const scales=[100,1800,50,2500];
    const units=["%","Pa","m/s","Hz"];
    function value(t:Trial,i:number,s:number){
      if(i===0)return t.inputs[Math.floor(s/128)*2+1]!*100;
      if(i===3)return t.frequencies[Math.floor(s/128)]!||NaN;
      const f=s-t.start;
      const col=i===1?0:2;
      return f>=0&&f*columns<t.detail.length?t.detail[f*columns+col]!:t.rows[Math.floor(s/8)*columns+col]!;
    }
    if(!valid||layer.width!==canvas.width||layer.height!==canvas.height||begin!==lo||end!==hi){
      lo=begin;hi=end;
      const marker=x(a.release);
      const first=a.start/128,last=first+a.detail.length/(128*columns);
      c.fillStyle="#11353e";c.fillRect(x(first),2,x(last)-x(first),h-25);
      line(marker,2,marker,h-23,muted);
      for(let i=0;i<4;i++){
        const base=y(i,0);
        line(left,base,w-right,base);
        label(names[i]!,7,step*i+11,milk);
        label(scales[i]+" "+units[i],w-right,step*i+10,muted,"right",9);
        for(const [branch,t] of pair.entries()){
          const interval=i===0||i===3?128:zoom?1:8;
          const n=(end-begin)*128/interval;
          // A discrete valve request stays fixed for 128 samples.
          const step=i===0?2:1;
          trace(p,n*step+1,m=>{
            const s=begin*128+Math.floor(m/step)*interval;
            return [x((s+(m%step)*interval)/128),y(i,value(t,i,s)/scales[i]!)];
          },branch?mint:gold,branch?1.35:3.1);
        }
      }
      label(zoom?"−64 ms":"0",left,h-11);
      label(zoom?"Centre":Math.round(a.release/.375)+" ms",marker,h-11,milk,"center");
      label(zoom?"+64 ms":Math.round(end/.375)+" ms",w-right,h-11,muted,"right");
      layer.width=canvas.width;layer.height=canvas.height;
      layer.getContext("2d")!.drawImage(canvas,0,0);valid=true;
    }else c.drawImage(layer,0,0,w,h);
    const cursor=x(j/128);
    if(cursor<=w-right&&cursor>=left)line(cursor,2,cursor,h-22,milk);
    for(let i=0;i<4;i++)for(const [branch,t] of pair.entries()){
      const color=branch?mint:gold,v=value(t,i,j);
      const text=Number.isFinite(v)?v.toFixed(i===2?1:0):"—";
      label((branch?"B ":"A ")+text,7,step*i+step*(branch?.85:.57),color);
      if(Number.isFinite(v)&&k>=begin&&j<=end*128)dot(cursor,y(i,v/scales[i]!),branch?2.4:3.8,color);
    }
  }
  return {index,draw,clear(){valid=false;paper(canvas);}};
}
