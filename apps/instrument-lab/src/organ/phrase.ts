import {keyPipe,type Take} from "./take";
import {bankOf,pitch} from "./study";
import {colours} from "./stage";

export function phrase(follow:(index:number,t:number)=>void) {
  const canvas=document.querySelector<HTMLCanvasElement>("#detail")!;
  const ctx=canvas.getContext("2d")!;
  const measure=document.getElementById("measure")!;
  const keys=["Right","Left","Pedal"];
  let hits:{i:number;t:number;x:number;y:number;w:number}[]=[];
  canvas.onclick=e=>{
    const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    const hit=hits.find(a=>x>=a.x&&x<=a.x+a.w&&Math.abs(y-a.y)<10);
    if(hit)follow(hit.i,hit.t);
  };
  let prev=-1;
  return (take:Take,t:number)=>{
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const now=Math.floor(t*take.rate);
    if(prev===now&&canvas.width===w*2)return;
    prev=now;
    if(canvas.width!==w*2||canvas.height!==h*2){canvas.width=w*2;canvas.height=h*2;}
    ctx.setTransform(2,0,0,2,0,0);
    ctx.fillStyle="#08131b";ctx.fillRect(0,0,w,h);
    const start=w<500?54:78,lane=(h-22)/3;
    const span=w<500?3:6,head=start+(w-start)*.29;
    const at=(f:number)=>head+(w-start)*(f-now)/(take.rate*span);
    let bar=0;
    ctx.font="11px Jet";ctx.fillStyle="#97b5c8";
    for(const [i,a] of take.bars.entries()){
      if(now>=a)bar=i+1;
      const x=at(a);
      if(x<start||x>w)continue;
      ctx.fillText(String(i+1),x+4,15);
      ctx.fillRect(x,21,1,h-21);
    }
    measure.textContent="Bar "+bar+" · "+span+" seconds";
    ctx.strokeStyle="#293c45";
    for(let j=0;j<3;j++){
      const y=22+j*lane;
      ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();
      ctx.fillStyle=colours[j]!;ctx.fillText(keys[j]!,8,y+lane/2+3);
    }
    hits=[];
    ctx.save();
    ctx.beginPath();ctx.rect(start,20,w-start,h-20);ctx.clip();
    take.keys.forEach((key,i)=>{
      const d=bankOf(key);
      if(d>2)return;
      const e=take.events[keyPipe(key)]!;
      for(let j=0;j<e.length;j+=2){
        const on=e[j]!,off=e[j+1]!,x=at(on),end=at(off);
        if(end<start||x>w)continue;
        const frac=(+key%128-[60,53,36][d]!)/[24,26,26][d]!;
        const y=22+(d+1)*lane-10-frac*(lane-20);
        const pressed=on<=now&&now<off;
        const width=Math.max(1.5,end-x);
        const pipe=d===2&&j>=take.events[key]!.length?take.keys.indexOf(keyPipe(key)):i;
        hits.push({i:pipe,t:on/take.rate,x,y,w:width});
        ctx.globalAlpha=pressed?1:now>=off?.42:.77;
        ctx.fillStyle=colours[d]!;ctx.beginPath();ctx.roundRect(x,y-7,width,14,3);ctx.fill();
        ctx.fillStyle="#0a1720";
        if(width>26)ctx.fillText(pitch(key),x+4,y+4);
      }
    });
    ctx.restore();
    ctx.fillStyle="#fff4cf";ctx.fillRect(head,5,1.75,h-5);
  };
}
