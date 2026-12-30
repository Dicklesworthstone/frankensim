import {wind,type performanceData} from "./take";
import {bankOf, names, pitch, powerAt, type Display} from "./controls";
import {here,known} from "../arrivingSound";

type Data=Awaited<ReturnType<typeof performanceData>>;
type Sample=(frame:number)=>number;
const tones=["#6edcca","#f4bd77","#c0afff"];
const digits=(v:number)=>Math.abs(v)<.00005?"0":Math.abs(v)>99?v.toFixed(0):
  Math.abs(v)>1?v.toFixed(2):v.toFixed(3);
const el=(id:string)=>document.getElementById(id)!;

export function readings(jump:(v:number)=>void,shift:(v:number)=>void,wake:()=>void) {
  const graphs=Array.from(document.querySelectorAll<HTMLDivElement>(".plots>div")).map((div,j)=>{
    const canvas=div.querySelector("canvas")!, ink=canvas.getContext("2d")!;
    const label=div.querySelector("span")!,out=div.querySelector("output")!;
    const colour=tones[j]!;
    out.style.color=colour;
    let lo=new Float64Array(0),hi=new Float64Array(0);
    return (title:string,unit:string,sample:Sample|Float32Array,start:number,end:number,point:number,
            onClick:(f:number)=>void,zero=false,sharedScale?:number,tint=colour,
            other?:{sample:Sample;tint:string})=>{
      const w=canvas.clientWidth,h=canvas.clientHeight;
      if(!w||!h)return;
      if(canvas.width!==2*w||canvas.height!==2*h){canvas.width=w*2;canvas.height=h*2;}
      ink.setTransform(2,0,0,2,0,0);
      canvas.onclick=e=>{
        const u=(e.clientX-canvas.getBoundingClientRect().left)/w;
        onClick(Math.max(start,Math.min(end-1,Math.round(start+u*(end-start)))));
      };
      const count=end-start;
      // A microphone sample that has not arrived is NaN, and a path skips it.
      const val=typeof sample==="function"?sample(point):2*(sample[point]??(end>sample.length?NaN:0));
      out.style.color=tint;
      out.textContent=Number.isNaN(val)?"arriving":digits(val)+" "+unit;
      if(label.textContent!==title){
        label.textContent=title;
        canvas.setAttribute("aria-label",title+" history in "+unit);
      }
      // Preserve both extrema when a pixel spans many acoustic samples.
      let scale=sharedScale??1e-7;
      if(lo.length!==w){lo=new Float64Array(w);hi=new Float64Array(w);}
      for(let i=0;i<w;i++){
        const a=Math.floor(i*count/w),b=Math.max(a+1,Math.floor((i+1)*count/w));
        let low=Infinity,high=-Infinity;
        if(typeof sample==="function"){
          for(let k=a;k<b;k++){
            const v=sample(start+k);
            low=Math.min(low,v);high=Math.max(high,v);
          }
        }else{
          // Read the 96,000 microphone samples directly, in pascals.
          for(let k=a;k<b&&start+k<sample.length;k++){
            const v=2*sample[start+k]!;
            low=Math.min(low,v);high=Math.max(high,v);
          }
          if(low>high){lo[i]=hi[i]=NaN;continue;}
        }
        lo[i]=low;hi[i]=high;
        scale=Math.max(scale,Math.abs(high),Math.abs(low));
      }
      const axis=zero?h-5:h/2,amp=axis-6;
      ink.clearRect(0,0,w,h);
      ink.fillStyle="#85b1ce25";
      ink.fillRect(0,axis,w,1);
      for(let i=1;i<8;i++)ink.fillRect(w*i/8,4,.8,h-7);
      if(other){
        // The wall comparison covers only 1,152 samples. Trace each
        // one on the same clock and radius scale as the active metal.
        for(let f=start;f<end;f++)scale=Math.max(scale,Math.abs(other.sample(f)));
        ink.strokeStyle=other.tint;ink.lineWidth=1.2;
        ink.setLineDash([4,2]);ink.beginPath();
        for(let f=start;f<end;f++)ink.lineTo((f-start)*w/count,axis-amp*other.sample(f)/scale);
        ink.stroke();ink.setLineDash([]);
      }
      ink.strokeStyle=tint;ink.lineWidth=1.3;
      ink.beginPath();
      for(let j=0;j<w;j++){
        ink.lineTo(j,axis-amp*lo[j]!/scale);
        ink.lineTo(j,axis-amp*hi[j]!/scale);
      }
      ink.stroke();
      const x=(point-start)*w/count;
      ink.fillStyle="#ffffe6";ink.fillRect(x,0,1,h);
      ink.beginPath();ink.arc(x,axis-amp*val/scale,3,0,2*Math.PI);ink.fill();
      const caption=scale>1e-7?(zero?"":"±")+digits(scale):"0";
      ink.font="10px Jet";ink.fillStyle="#09131bdb";ink.fillRect(0,0,caption.length*6.5+6,14);
      ink.fillStyle="#a8bec9";ink.fillText(caption,2,10);
    };
  });
  let previous="";
  const observer=new ResizeObserver(()=>{previous="";wake();});
  observer.observe(el("traceHead").parentElement!);
  let visible=true;
  new IntersectionObserver(([entry])=>{
    visible=!!entry?.isIntersecting;previous="";wake();
  },{rootMargin:"100px"}).observe(el("traceHead").parentElement!);
  let source:WeakRef<AudioBuffer>|undefined;
  const powers=Array<ReturnType<typeof powerAt>>(200);
  let powerTake:Data["take"]|undefined,powerPipe=-1,powerEnd=0;
  return (data:Data,seconds:number,i:number,buffer:AudioBuffer,advancing:boolean,supply:boolean,m?:Display)=>{
    // Skip offscreen animation, but keep the paused plots and their
    // accessible outputs on the same sample as the inspector.
    if(!visible&&advancing)return;
    const index=Math.floor(seconds*100+1e-9);
    const pair=m&&!m.live?m.episode.counterpart:undefined;
    const microphone=buffer.getChannelData(0).subarray(0,known(buffer));
    const stamp=[i,supply,m?.lens,m?.live,m?.layer,m?.frame??index,pair===null?-1:pair?.length,
      here(buffer,seconds+2)].join("-");
    const changed=source?.deref()!==buffer;
    if(stamp===previous&&!changed)return;
    if(changed)source=new WeakRef(buffer);
    previous=stamp;
    const key=data.take.keys[i]!;
    el("traceHead").textContent=names[bankOf(key)]+" · "+pitch(key);
    if(supply){
      const {voices}=wind(data);
      const start=Math.max(0,Math.min(data.take.count/480-200,index-140));
      const max=Math.max(...voices.map(row=>Math.max(...row.subarray(start,start+200))));
      el("traceHead").textContent="Wind across the instrument";
      el("period").textContent="2 s · 100 Hz";
      voices.forEach((row,d)=>graphs[d]!(["Right hand","Left hand","Pedal"][d]!,"L/s",
        k=>row[k]!,start,start+200,index,k=>jump(k/100),true,max,tones[(d+2)%3]!));
      el("readHelp").textContent="Each part sums the jets of all its ranks on the same scale. Power at the feet is pressure times flow, summed over the pipes. These readings use the rounded 10 ms probes, even when listening to one stop. Tap a trace to seek.";
    }else if(m?.live){
      const {episode:ep,companion}=m;
      const start=Math.max(0,Math.min(data.take.count/480-199,index-140));
      const draw=(j:number,label:string,unit:string,sample:Sample)=>
        graphs[j]!(label,unit,sample,start,start+200,index,k=>jump(k/100));
      el("period").textContent="2 s · 100 Hz";
      if(m.lens==="jet"){
        const lip=ep.take.bank[key]![0][5];
        draw(0,"Jet past lip","mm",k=>1000*(ep.read(33,k)-lip));
        draw(1,"Jet flow","L/s",k=>1000*ep.read(2,k));
        draw(2,"Mouth pressure","Pa",k=>ep.read(8,k));
      }else if(m.lens==="work"){
        // All three plots read the same immutable probes. Keep one window
        // of triples and fill only the new ticks during forward playback.
        const end=start+powers.length;
        const reuse=powerTake===ep.take&&powerPipe===ep.i&&end>=powerEnd;
        for(let k=reuse?Math.max(start,powerEnd):start;k<end;k++)
          powers[k%powers.length]=powerAt(ep,k);
        powerTake=ep.take;powerPipe=ep.i;powerEnd=end;
        const power=(k:number)=>k>=start&&k<end?powers[k%powers.length]!:powerAt(ep,k);
        draw(0,"Jet drive","mW",k=>1000*power(k).jet);
        draw(1,"Vortex loss","mW",k=>1000*power(k).loss);
        draw(2,"Into bore","mW",k=>1000*power(k).bore);
      }else if(m.lens==="bore"){
        draw(0,"Mouth","Pa",k=>ep.read(8,k));
        draw(1,"Mid-bore","Pa",k=>ep.read(16,k));
        if(companion)draw(2,pitch(companion.key)+" mid-bore","Pa",k=>companion.read(16,k));
        else draw(2,"Far end","Pa",k=>ep.read(24,k));
      }else{
        draw(0,"Mouth flow","L/s",k=>1000*ep.read(3,k));
        draw(1,"End flow","L/s",k=>1000*ep.read(4,k));
        const near=Math.min(start*480,buffer.length-96000);
        graphs[2]!(buffer.numberOfChannels===1?"Microphone":"Left microphone","Pa",
          microphone,near,near+96000,Math.round(seconds*48000),k=>jump(k/48000));
        el("period").textContent="2 s · 100 Hz / mic 48 kHz";
      }
      el("readHelp").textContent="Each trace has its own scale. The pipe snapshots are 10 ms apart and miss faster oscillations. Tap to seek or pause and inspect an attack to see individual cycles.";
    }else if(m){
      const {episode:ep,frame,lens}=m;
      const col=(j:number,mult=1)=>(f:number)=>ep.at(f,j)*mult;
      const span=Math.min(ep.b-ep.a,1152);
      const a=Math.max(ep.a,Math.min(ep.b-span,frame-Math.round(span*.68)));
      const draw=(j:number,label:string,unit:string,sample:Sample)=>
        graphs[j]!(label,unit,sample,a,a+span,frame,shift);
      el("period").textContent="24 ms · 48 kHz";
      let help="";
      if(lens==="work"&&m.layer===4){
        let limit=1e-7;
        for(let f=a;f<a+span;f++)limit=Math.max(limit,Math.abs(ep.at(f,7))*1000,Math.abs(ep.at(f,11))*1000);
        graphs[0]!("Dipole drive","mW",col(7,1000),a,a+span,frame,shift,false,limit);
        graphs[1]!("Turbulent drive","mW",col(11,1000),a,a+span,frame,shift,false,limit);
        draw(2,"Into the bore","mW",col(8,-1000));
        help="The first two plots share a scale. Both forces act on the air at the mouth. The third plot has its own scale and shows what reaches the bore. The direct sound from the edge travels separately.";
      }else if(lens==="work") {
        draw(0,"Dipole drive","mW",col(7,1000));
        draw(1,"Into the bore","mW",col(8,-1000));
        draw(2,"Vortex dissipation","mW",col(9,-1000));
        help="The jet supplies work in pulses. Some returns from the bore, some is lost at the mouth. The vortex loss is plotted as a positive cost.";
      }else if(lens==="bore"&&m.layer===3&&ep.take.sheet){
        const radius=ep.take.bank[ep.key]![0][1];
        draw(0,"Pressure at centre","Pa",col(21));
        const gold=ep.take.stock==="gold";
        const reference=pair?(f:number)=>pair[f-ep.a]!*1e9:undefined;
        graphs[1]!(gold?"14K gold wall":"Tin wall","nm",col(79,1e9),a,a+span,frame,shift,
          false,undefined,gold?"#f4bd77":"#9cdeff",reference?{sample:reference,tint:gold?"#9cdeff":"#f4bd77"}:undefined);
        draw(2,"Hoop stress","kPa",col(79,ep.take.sheet.young/radius/1000));
        help=reference?"The dashed "+(gold?"tin":"14K gold")+" trace reads "+digits(reference(frame))+
          " nm at the same instant. Both show the change in radius halfway up this pipe. ":
          pair===null?"Could not verify the other wall trace. ":"Loading the other metal’s wall trace. ";
        help+="Pressure and stress follow the solid line. Hoop stress is Young’s modulus times the change in radius divided by the resting radius.";
      }else if(lens==="jet"){
        const edge=ep.take.bank[ep.key]![0][5];
        draw(0,"Sheet minus lip","mm",f=>1000*(ep.at(f,70)-edge));
        draw(1,"Jet entering bore","L/s",col(5,1000));
        draw(2,"Mouth pressure","Pa",col(13));
        help="At a crossing the centre of the sheet passes the lip. Compare this with the split of jet flow and the returning pressure.";
      }else{
        draw(0,"Mouth flow","L/s",col(3,1000));
        draw(1,"Mid-bore pressure","Pa",col(21));
        draw(2,ep.take.capped.includes(ep.key)?"At the stopper":"End flow",
          ep.take.capped.includes(ep.key)?"Pa":"L/s",ep.take.capped.includes(ep.key)?col(29):col(4,1000));
        help="Find a pressure crest, then compare the signs of the flows. Both flows count outward. At a rigid stopper the flow must vanish, so the last panel shows pressure.";
      }
      el("readHelp").textContent=help+" Tap any trace to freeze the same sample in all views.";
    }else{
      const f=Math.round(seconds*48000),near=Math.max(0,Math.min(data.take.count-96000,f-67200));
      const start=Math.floor(near/480);
      const row=(j:number)=>(k:number)=>data.read(i,j,k-1);
      const go=(k:number)=>jump(k/100);
      graphs[0]!("Foot pressure","Pa",row(0),start,start+200,index,go,true);
      graphs[1]!("Mid-bore RMS","Pa",row(7),start,start+200,index,go,true);
      graphs[2]!(buffer.numberOfChannels===1?"Microphone":"Left microphone","Pa",
        microphone,near,near+96000,f,k=>jump(k/48000));
      el("period").textContent="2 s · "+(seconds-near/48000).toFixed(2)+" s from left";
      el("readHelp").textContent="Wind and bore pressure belong to this pipe only. The microphone hears the selected registration after propagation. Each trace uses its own scale. Tap a trace to seek.";
    }
  };
}
