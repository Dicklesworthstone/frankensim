import {type Recording} from "./studyArchive.ts";
import {paper,gold,mint,milk,muted,clamp} from "./observatory.ts";
import type {Note} from "./jig.ts";
const height:Record<string,number>={"F♯5":0,G5:1,A5:2,B5:3,D6:5,E6:6,"F♯6":7,G6:8,A6:9,B6:10};
export function scoreView(a:Recording,wave:HTMLCanvasElement,roll:HTMLCanvasElement){
  const bars=a.notes.filter(n=>n.beat===0);
  let peaks=new Float32Array(0);
  function draw(t:number,note:Note,ear:number){
    const {w,h,c,line,label}=paper(wave);
    const sweep=a.id==="sweep";
    const bands=Math.floor(w/2);
    if(peaks.length!==bands){
      peaks=new Float32Array(bands);
      for(let i=0;i<bands;i++){
        let amp=0;
        for(let j=Math.floor(i*a.n/bands);j<(i+1)*a.n/bands;j++)amp=Math.max(amp,a.summary[8*j+7]!);
        peaks[i]=clamp(amp*1.3,.025,1);
      }
    }
    c.fillStyle=gold;
    const split=Math.ceil(bands*t/a.duration);
    for(let i=0;i<bands;i++){
      const y=peaks[i]!*(h-8)/2;
      if(i===split)c.fillStyle="#88b6b3";
      c.fillRect(i*2,h/2-y,1.35,2*y);
    }
    for(let i=1;i<bars.length;i+=8){
      const x=bars[i]!.start*w/a.n;
      line(x,0,x,h,"#08151bcc",2);
      if(w>510)label(bars[i]!.part[0]+(i>32?"₂":"₁")+(i%16===9?"′":""),x+4,6,milk);
    }
    line(t/a.duration*w,0,t/a.duration*w,h,milk,2);
    const p=paper(roll),span=sweep?a.n:p.w<280?360:900;
    const from=clamp(t*375-span*.32,0,a.n-span);
    const x=(i:number)=>p.w*(i-from)/span;
    if(sweep){
      for(let j=0;j<p.w;j++){
        const i=Math.floor(j*a.n/p.w),y=p.h*a.summary[i*8]!/1100;
        p.line(j,p.h,j,p.h-y,i<1450?gold:mint);
      }
    }else for(const n of a.notes){
      const left=x(n.start),right=x(n.end);
      if(right<0||left>p.w)continue;
      if(n.beat===0||n.beat===3)p.line(left,0,left,p.h,n.beat?"#fff1":"#fff3");
      const active=n===note&&t*375<n.end;
      const color=active?gold:n.gesture==="slur"?"#749696":mint;
      const y=p.h-7-(height[n.name]??0)*(p.h-14)/10;
      p.c.shadowBlur=active?8:0;p.c.shadowColor=gold;
      p.line(left+2,y,Math.max(left+2,right-3),y,color,active?4:3);
      p.c.shadowBlur=0;
      if(n.beat===0&&n.bar&&p.w>480)p.label(String(n.bar),left+3,n.name.endsWith("6")?p.h-6:6,muted,"left",9);
    }
    p.line(x(t*375),0,x(t*375),p.h,milk);
    roll.title=sweep?"Applied pressure over nine seconds":"D fingerings · "+(ear<0?"near microphone":ear>=3?"1 m":"hall");
    return (fraction:number)=>{
      const index=from+fraction*span;
      return sweep?index/375:((a.notes.find(n=>n.end>index)??a.notes.at(-1)!).start/375);
    };
  }
  // The requested cursor can lead the last drawn frame by a network
  // round trip. Address controls from the audio clock even while seeking.
  function barAt(t:number){
    const sample=Math.round(t*48000);
    let lo=0,hi=bars.length;
    while(lo+1<hi){
      const mid=(lo+hi)>>>1;
      if(bars[mid]!.start*128<=sample)lo=mid;else hi=mid;
    }
    return lo;
  }
  return {draw,bars,barAt};
}
