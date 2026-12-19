import {blue,clamp,gold,milk,mint,muted,paper,rose,trace} from "./observatory.ts";
import {crossing} from "./microscope.ts";
import type {Recording} from "./studyArchive.ts";
import type {Lens} from "./lessons.ts";

export type Overlays=ReturnType<typeof overlays>;
export function overlays(){
  return {pulse:true,flows:true,echoes:true,nodes:false,width:true,forces:true,net:true,
    envelope:true,history:true,relief:true,mesh:false,phase:false,paths:true,partials:false};
}
export const seatNames=["Head side","Broadside","Foot side"];
export function inspector(options:Overlays,redraw:()=>void,position:(view:number)=>void,
    seek:(index:number,play:boolean)=>void,seat:(ear:number)=>void,reset:()=>void){
  const get=(id:string)=>document.getElementById(id)!;
  const tools=get("tools"),events=get("events"),bench=get("bench-readout");
  const canvas=get("history") as HTMLCanvasElement;
  const headline=get("finding"),caption=get("evidence");
  let pose=0,lens:Lens="whistle",sample=0,record:Recording|undefined;
  let seats:HTMLButtonElement[]=[],centre=0,span=0;
  function button(host:HTMLElement,name:string,action:()=>void){
    const b=document.createElement("button");
    b.textContent=name;b.type="button";b.onclick=action;host.append(b);
    return b;
  }
  function toggle(key:keyof Overlays,label:string){
    const b=button(tools,label,()=>{
      options[key]=!options[key];
      b.setAttribute("aria-pressed",String(options[key]));
      reset();redraw();
    });
    b.setAttribute("aria-pressed",String(options[key]));
  }
  function fly(i:number){
    pose=i;position(i);
    for(const b of tools.querySelectorAll("button[data-pose]"))
      b.setAttribute("aria-pressed",String(Number((b as HTMLElement).dataset.pose)===i));
  }
  let revision=0;
  async function mark(direction:number){
    const a=record,start=sample;if(!a)return;
    const token=++revision;
    headline.textContent="Finding the crossing…";
    try{
      const point=await a.nextCrossing(start,direction);
      if(revision!==token||document.body.hasAttribute("data-solving"))return;
      if(point>=0)seek(point,false);
      else headline.textContent="No crossing nearby · try a sounding note";
    }catch{
      if(revision===token)headline.textContent="Could not read the next second. Try again.";
    }
  }
  function show(next:Lens){
    revision++;
    lens=next;tools.replaceChildren();events.replaceChildren();seats=[];record=undefined;
    document.body.dataset.lens=lens;
    bench.hidden=!(lens==="edge"||lens==="work"||lens==="column"||lens==="sweep");
    if(lens==="whistle"||lens==="spectrum"){
      for(const [i,title] of ["Whole","Mouthpiece","Upper hand","Foot"].entries()){
        const b=button(tools,title,()=>fly(i));
        b.dataset.pose=String(i);b.setAttribute("aria-pressed",String(i===pose));
      }
      fly(0);
      toggle("pulse","Pressure");toggle("flows","Flow");
      if(lens==="spectrum")toggle("partials","Harmonics");
    }
    if(lens==="edge"||lens==="work"){
      toggle("echoes","Trail");toggle("nodes","Jet points");toggle("width","Jet width");
      toggle("forces","Forces");toggle("net","Resultant");toggle("phase","Phase");
      button(events,"‹ Last crossing",()=>mark(-1));
      button(events,"Next crossing ›",()=>mark(1));
      button(events,"Hear approach",()=>seek(Math.max(0,sample-18000),true));
    }
    if(lens==="column"||lens==="sweep"){
      toggle("envelope","RMS");toggle("mesh","111 stations");
      toggle("history","Pressure history");toggle("flows","Flow");
      toggle("relief","4 ms relief");
    }
    if(lens==="space"){
      for(const [i,title] of seatNames.entries())seats.push(button(tools,title,()=>seat(i+3)));
      toggle("paths","Waves");
    }
    if(lens==="holes"){
      toggle("flows","Flow");toggle("pulse","Pressure");
      button(tools,"Next finger change",()=>{
        const a=record;if(!a)return;
        let i=Math.floor(sample/128)+1;
        for(;i<a.n;i++){
          let moving=false;
          for(let h=1;h<=6;h++){
            if((a.summary[i*8+h]!>.5)!==(a.summary[i*8+h-8]!>.5))moving=true;
          }
          if(moving){seek(i*128,false);return;}
        }
      });
    }
  }
  canvas.onclick=e=>{
    if(!record||!span)return;
    const x=(e.clientX-canvas.getBoundingClientRect().left-16)/(canvas.clientWidth-32);
    if(lens==="column"||lens==="sweep"){
      const t=(e.clientY-canvas.getBoundingClientRect().top-10)/(canvas.clientHeight-30);
      seek(clamp(centre+Math.round((t-1)*span)*8,0,record.count-1),false);
    }else if(!options.phase){
      const i=centre+Math.round((x-.5)*span);
      if(record.instant(i))seek(i,false);
    }
  };
  // Cache a small field raster. The axes are distance along the tube
  // and elapsed time. Each pixel is a measured signed pressure.
  const tile=document.createElement("canvas");
  tile.width=111;tile.height=96;
  const texture=tile.getContext("2d")!,pixels=texture.createImageData(111,96);
  function draw(a:Recording,j:number,row:Float32Array,ear:number,probe:number,fine:boolean){
    if(a!==record||j!==sample||!fine)revision++;
    sample=j;record=a;centre=j;span=0;
    seats.forEach((b,i)=>b.setAttribute("aria-pressed",String(ear===i+3)));
    if(lens==="column"||lens==="sweep"){
      bench.hidden=!options.history;if(bench.hidden)return;
      const {w,h,c,label,line}=paper(canvas);
      const at=Math.floor(j/8);span=95;
      for(let y=0;y<96;y++){
        const r=at+y<95?undefined:a.sample(at+y-95);
        for(let i=0;i<=110;i++){
          const p=r?r[16+i]!/1000:0,idx=4*(y*111+i);
          const u=Math.sqrt(clamp(Math.abs(p)));
          pixels.data[idx]=12+(p>0?242:65)*u;
          pixels.data[idx+1]=27+(p>0?146:150)*u;
          pixels.data[idx+2]=36+(p>0?18:219)*u;
          pixels.data[idx+3]=255;
        }
      }
      texture.putImageData(pixels,0,0);
      c.imageSmoothingEnabled=false;
      c.drawImage(tile,16,10,w-32,h-30);
      const x=16+(w-32)*(probe+.5)/111;
      line(x,10,x,h-20,milk);
      label("Window",16,h-9);label("Foot",w-16,h-9,muted,"right");
      label("−15.83 ms ↓ now",w/2,h-9,mint,"center");
      const k=Math.floor(at/16),rms=a.rms(k,probe);
      let peak=0;
      for(let i=0;i<111;i++)peak=Math.max(peak,a.rms(k,i));
      headline.textContent="Station "+(probe+1)+" · "+Math.round(rms)+" Pa RMS";
      caption.textContent=peak>0?"Here the pressure swing is "+Math.round(100*rms/peak)+"% of the largest in the bore. Follow the dark vertical bands to find nodes. Click a row to go back in time.":"The column is at rest.";
      return;
    }
    if(lens!=="edge"&&lens!=="work")return;
    const {w,h,line,label,dot}=paper(canvas),edge=a.g[26]!;
    const spacing=fine?1:8,at=(index:number)=>fine?a.instant(index):a.sample(index/8);
    const half=fine?96:12;
    const tip=(r:Float32Array)=>(r[7]!-edge)*1000;
    for(const b of events.querySelectorAll("button"))b.disabled=!fine;
    const y=(d:number)=>h*.46-clamp(d,-3,3)*h*.112;
    const x=(i:number)=>16+(w-32)*i/(2*half);
    line(16,y(0),w-16,y(0),"#91c9dca6");
    if(options.phase){
      const flow=(r:Float32Array)=>w*(.5+clamp(r[6]!*1e6/2400,-.45,.45));
      line(w/2,8,w/2,h-21);
      trace({w,h,line,label,dot,c:canvas.getContext("2d")!},2*half+1,i=>{
        const r=at(j+(i-2*half)*spacing);return r?[flow(r),y(tip(r))]:[NaN,NaN];
      },mint);
      dot(flow(row),y(tip(row)),4,gold);
      label("Window flow →",w/2,h-10,mint,"center");
    }else{
      span=half*2*spacing;
      line(w/2,8,w/2,h-18,milk);
      for(let i=1;i<=2*half;i++){
        const k=j+(i-half)*spacing;
        if(k<spacing||k>=a.count)continue;
        const p=at(k-spacing),r=at(k);
        if(!p||!r)continue;
        line(x(i-1),y(tip(p)),x(i),y(tip(r)),tip(r)<0?blue:gold,1.8);
        if((tip(p)>=0)!==(tip(r)>=0))dot(x(i),y(0),2.7,mint);
      }
      dot(w/2,y(tip(row)),3.6,milk);
      label("−2 ms",16,h-10);label("+2 ms",w-16,h-10,muted,"right");
      label(fine?"48 kHz · click to step":"Pause for 48 kHz",w/2,h-10,mint,"center");
    }
    label("Above",18,7,gold);label("Below",18,h-19,blue);
    const prev=fine?crossing(a.instant,edge,j+1,-1,a.count):-1;
    headline.textContent=prev>=0&&j-prev<144?
      "Crossed "+Math.round((j-prev)*1e6/48000)+" µs ago":fine?"Inspect the splitter":"Jet against the blade";
    // Apply the same splitter law as jet_edge.rs to the two exported
    // floats. It estimates the fraction entering the pipe before feedback.
    const split=row[5]!>1e-7&&row[165]!>0?
      Math.round(50*(1-Math.tanh((row[7]!-edge)/row[165]!)))+"% enters the bore. ":"No jet. ";
    caption.textContent="Centre line "+Math.abs(tip(row)).toFixed(3)+" mm "+(tip(row)<0?"below":"above")+
      " the lip. "+split+"Net force "+(1000*row[14]!).toFixed(2)+" mN. "+(options.phase?
        "The loop pairs flow and displacement at the same instant.":"Mint marks the first reading on the new side.");
  }
  return {show,draw,fly};
}
