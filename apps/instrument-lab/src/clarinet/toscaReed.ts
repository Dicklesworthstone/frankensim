import type {Geometry} from "./engine";
import {clamp,plot} from "./toscaPlots";

type Capture = {captures:number[];exposure:number;strip:number};
type BufferPage = {audio:AudioBuffer;start:number};
type Bank = {
  config:Capture;
  decode:(id:string)=>Promise<Float32Array>;
  page:(air:number,mic:string,sample:number)=>Promise<BufferPage>;
  context:()=>AudioContext;
};
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const amber="#ffd494", pink="#ff7f95", blue="#83e4e4", paper="#f7f0dc";
const labels=["First breath","F♯ held","The break","High A","Second F♯","After the breath","Under the tongue","C♯ in A","Final ascent","Last B"];
const finishes=["Forestone · warm","Forestone · dry","Sealed vent","14K · hollow","14K · full thickness","14K · thin"];
const qty=(x:number,d=1)=>x.toFixed(d).replace(/^-/,"−");
const step=1/48000;

// One signed Euler–Bernoulli strain estimate per axial station, using
// centreline thickness. Mirror the ghost at the held end as in the beam.
// No second difference at the free tip. Do not invent a tip stress.
function bending(raw:Float32Array,offset:number,p:Geometry,i:number){
  const y=(j:number)=>j===34?0:p.blade[j*2]!.lay-raw[offset+14+j]!;
  const lap=i===34?2*y(33):y(i-1)-2*y(i)+y(i+1);
  return .5*p.blade[2*i]!.thickness[0]!*lap/1e-6;
}

export function microscopeBench(bank:Bank) {
  const {captures,exposure,strip}=bank.config;
  const dialog=el<HTMLDialogElement>("scope"), events=el<HTMLSelectElement>("event");
  const slider=el<HTMLInputElement>("substep"), canvas=el<HTMLCanvasElement>("reedCanvas");
  const tint=el<HTMLSelectElement>("paintReed"), story=el("scopeStory"), drift=el("drift");
  const hear=el<HTMLButtonElement>("approach"), next=el<HTMLButtonElement>("touchDown");
  const release=el<HTMLButtonElement>("liftOff");
  const contextTrace=el("contextTrace"), cursor=contextTrace.querySelector("i")!;
  const starts:number[]=[], ends:number[]=[];
  let n=0, id=0, material=0, station=0, tight=0, layout:Geometry, keys:string[]=[], mic="";
  let cells=true, playing=false, clock=0, ticket=0, listenId=0, render=0;
  let raw:Float32Array|undefined, sound:AudioBufferSourceNode|undefined;
  let left=0, span=0, top=0, floor=0;
  const at=(i:number,j:number)=>raw![i*strip+j]!;
  slider.max=String(exposure-1);
  captures.forEach((f,i)=>events.add(new Option(labels[i]+" · "+qty((f+exposure/2)*step,2)+" s")));
  function stop(){
    listenId++;
    cursor.hidden=true;
    if(sound){sound.onended=null;sound.stop();sound.disconnect();sound=undefined;}
    hear.textContent="▶ Hear the phrase";
  }
  function halt(){
    playing=false;
    cancelAnimationFrame(render);
    drift.textContent="Run 1/400×";
  }
  function close(){
    ticket++;stop();halt();raw=undefined;
  }
  dialog.onclose=close;
  el("leaveScope").onclick=()=>dialog.close();
  function paint(){
    if(!raw||!dialog.open)return;
    const {w,h,g}=plot("reedCanvas"), small=w<625;
    const pos=id*strip, get=(j:number)=>raw![pos+j]!;
    const time=(captures[n]!+id)*step, ix=tint.selectedIndex;
    const text=(s:string,x:number,y:number,color=paper,size=11,align:CanvasTextAlign="left",max=w)=>{
      g.font=size+"px Jet,monospace";g.textAlign=align;g.fillStyle=color;g.fillText(s,x,y,max);
    };
    const line=(x:number,y:number,u:number,v:number,c:string,d=1)=>{
      g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.lineWidth=d;g.strokeStyle=c;g.stroke();
    };
    const dot=(x:number,y:number,r:number,c:string)=>{
      g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();
    };
    const phase=small?0:w*.29, cw=w-phase;
    const z=cw*.105, dz=Math.min(36,h*.08), unit=h*.072;
    left=18;span=cw-z-42;top=h*.32;floor=h*.73;
    const x=(i:number,a=0)=>left+(span*i/34)+(a+1)*z/2;
    const rail=(i:number,a=0)=>top+layout.blade[2*i]!.lay*1000*unit-a*dz;
    const gap=(i:number)=>i===34?0:get(14+i);
    const face=(i:number,a=0)=>rail(i,a)-gap(i)*1000*unit*4;
    const back=(i:number,a=0)=>face(i,a)-layout.blade[2*i]!.thickness[Math.round(Math.abs(a)*8)]!*1000*unit;
    const bg=g.createRadialGradient(cw*.52,top,0,cw*.52,top,cw*.7);
    bg.addColorStop(0,"#34303c");bg.addColorStop(1,"#101219");g.fillStyle=bg;g.fillRect(0,0,w,h);
    text("TIP",left,19,amber);text("CLAMP",cw-15,19,amber,11,"right");
    const msg=["−0.2%    strain    +0.2%","0   reaction   0.5 N","0    gap    400 µm"][ix]!;
    text(msg,cw/2,19,paper,11,"center",cw*.59);
    const ramp=g.createLinearGradient(cw*.29,0,cw*.71,0);
    ramp.addColorStop(0,ix===0?"#49d5ff":"#343a4a");ramp.addColorStop(.5,"#cec3ae");ramp.addColorStop(1,ix===1?pink:"#ff943d");
    g.fillStyle=ramp;g.fillRect(cw*.29,25,cw*.42,3);
    // A ruled surface through the 34 solved transverse sections. The
    // nine half-width thickness readings supply both sides of the vamp.
    const quad=(i:number,a:number,b:number,lo:typeof rail,hi:typeof rail,c:string)=>{
      g.beginPath();g.moveTo(x(i,a),lo(i,a));g.lineTo(x(i+1,a),lo(i+1,a));
      g.lineTo(x(i+1,b),hi(i+1,b));g.lineTo(x(i,b),hi(i,b));g.closePath();
      g.fillStyle=g.strokeStyle=c;g.lineWidth=.7;g.fill();g.stroke();
    };
    const wall=(i:number,a=0)=>rail(i,a)+unit*.68;
    for(let i=0;i<34;i++){
      quad(i,-1,1,rail,rail,"#584e4a");
      quad(i,-1,-1,rail,wall,"#2d2830");
      line(x(i,-1),rail(i,-1),x(i+1,-1),rail(i+1,-1),amber);
    }
    for(let i=33;i>=0;i--){
      const strain=bending(raw,pos,layout,i+1), react=get(48+i);
      const s=ix===0?strain/.002:ix===1?react/.5:gap(i)/.0004;
      const a=clamp(Math.abs(s),0,1);
      for(let k=7;k>=-8;k--){
        const light=ix===0?75-17*a:28+40*a;
        const hue=ix===0?(s>0?27:194):ix===1?348:184;
        const lum=light+11*Math.cos(k*.44)-2*Math.abs(k);
        quad(i,k/8,(k+1)/8,back,back,`hsl(${hue},${17+73*a}%,${lum}%)`);
      }
      quad(i,-1,-1,back,face,material>=3?"#ac7542":"#86735a");
      if(cells||i===station)line(x(i,-1),back(i,-1),x(i,1),back(i,1),i===station?paper:"#11162862",i===station?2:1);
      if(react>0){
        const u=x(i,-1),v=rail(i,-1);
        line(u,v,u,v+Math.sqrt(react)*unit*1.65,pink,2.6);
        dot(u,v,2,pink);
      }
    }
    const px=x(station,-1),py=face(station,-1);
    line(px,py,px,top+h*.184,blue);dot(px,py,3.5,blue);
    const ind=station===0?"Tip":station+" mm";
    const local=station===0?"free end":qty(1e6*bending(raw,pos,layout,station),0)+" µε";
    text(ind+"   "+qty(gap(station)*1e6)+" µm   "+qty(get(48+station)*1000)+" mN   "+local,cw*.5,h*.54,blue,small?11:13,"center",cw-20);
    text("Gap ×4   ·   thickness ×1   ·   loads ∝ √F",cw*.5,h*.54+18,"#c5b9b1",10,"center",cw-20);
    const a=get(48)>0;
    slider.setAttribute("aria-valuetext",qty(time,6)+" seconds, tip "+(a?"in contact":"free")+
      ", gap "+qty(get(2)*1e6,2)+" micrometres, reaction "+qty(1000*get(48))+" millinewtons");
    text(a?"TIP CONTACT":"TIP FREE",16,h*.65,a?pink:blue,small?11:13);
    text("Tongue "+qty(-1000*get(10))+" mN    Jet "+qty(1e6*get(4))+" mL/s",cw-14,h*.65,amber,small?10:12,"right",cw*.63);
    if(!small){
      const mid=cw+phase/2,r=Math.min(phase*.39,h*.215),base=h*.32;
      text("JET / PRESSURE DROP",mid,19,blue,11,"center",phase-10);
      for(let i=0;i<=4;i++){
        const k=-r+2*r*i/4;
        line(mid+k,base-r,mid+k,base+r,"#ffffff1a");
        line(mid-r,base+k,mid+r,base+k,"#ffffff1a");
      }
      const X=(i:number)=>mid-r+2*r*clamp((at(i,13)-at(i,1)+1000)/7000,0,1);
      const Y=(i:number)=>base+r-2*r*clamp((at(i,4)*1e6+60)/460,0,1);
      for(let i=Math.max(1,id-360);i<=id;i++){
        g.globalAlpha=.95-(id-i)/410;
        line(X(i-1),Y(i-1),X(i),Y(i),at(i,48)>0?pink:blue,1.7);
      }
      g.globalAlpha=1;dot(X(id),Y(id),3.5,amber);
      text("−1 → 6 kPa",mid,base+r+16,paper,10,"center");
      text("−60 → 400 mL/s ↑",mid,base+r+32,paper,10,"center");
      text("Δp  "+qty((get(13)-get(1))/1000,3)+" kPa",mid,h*.65,amber,12,"center");
    }
    // Every sample contributes. An isolated one-sample impact remains
    // visible even where the history has several samples per pixel.
    const X=(i:number)=>16+(w-32)*i/(exposure-1);
    const base=h-26;
    for(const i of starts)line(X(i),floor,X(i),base,"#ff899455",1.5);
    line(left,base,w-15,base,"#bbb7b780");
    for(const [j,scale,c] of [[2,.00065,blue],[10,.2,amber]] as const){
      g.beginPath();
      for(let i=0;i<exposure;i++)g.lineTo(X(i),base-(base-floor)*clamp((j===10?-1:1)*at(i,j)/scale,-.05,1));
      g.strokeStyle=c;g.lineWidth=1;g.stroke();
    }
    line(X(id),floor-4,X(id),base+4,paper,1.6);
    text("Gap 650 µm",16,h-8,blue,10);text("Tongue 200 mN",w/2,h-8,amber,10,"center");
    text("90 ms →",w-16,h-8,paper,10,"right");
    slider.valueAsNumber=id;
    el("frameRead").textContent=qty(time,6)+" s   ·   #"+(captures[n]!+id);
  }
  function land(i:number){halt();id=clamp(i,0,exposure-1);paint();}
  function tick(){
    if(!playing||!dialog.open)return;
    const k=Math.floor((performance.now()-clock)*.12)%exposure;
    if(k!==id){id=k;paint();}
    render=requestAnimationFrame(tick);
  }
  async function show(){
    const mine=++ticket;
    stop();halt();n=events.selectedIndex;raw=undefined;
    contextTrace.hidden=true;
    canvas.style.visibility="hidden";
    story.textContent="Reading this 90 ms capture…";
    slider.disabled=hear.disabled=next.disabled=release.disabled=true;
    try{
      const data=await bank.decode(keys[n]!);
      if(ticket!==mine)return;
      if(data.length!==strip*exposure||strip!==82)throw Error("Wrong reed capture");
      raw=data;
      starts.length=ends.length=tight=0;
      for(let i=0;i<exposure;i++){
        if(at(i,2)<at(tight,2))tight=i;
        if(at(i,48)>0){
          if(i && at(i-1,48)===0)starts.push(i);
          if(i+1<exposure && at(i+1,48)===0)ends.push(i);
        }
      }
      canvas.style.visibility="visible";
      slider.disabled=hear.disabled=false;
      next.disabled=!starts.length;release.disabled=!ends.length;
      const count=starts.length;
      story.textContent=(count?count+(count===1?" strike":" strikes")+" at the tip. ":at(0,48)>0?"The tip starts in contact. ":material===0?"No tip strike here. Try High A or Final ascent. ":"No tip strike in this capture. ")+
        "Minimum tip gap "+qty(at(tight,2)*1e6,2)+" µm. Blue shows the gap and amber the tongue load below.";
      land(ends.find(i=>i>=exposure/2)??ends[0]??tight);
    }catch(e){if(ticket===mine)story.textContent="Could not open this capture. Select another event and retry. "+String(e);}
  }
  const advance=(list:number[])=>{if(list.length)land(list.find(i=>i>id)??list[0]!);};
  next.onclick=()=>advance(starts);
  release.onclick=()=>advance(ends);
  el("pin").onclick=()=>land(tight);
  el("more").onclick=()=>land(id+1);el("less").onclick=()=>land(id-1);
  el("grid").onclick=()=>{cells=!cells;el("grid").setAttribute("aria-pressed",String(cells));paint();};
  tint.onchange=paint;
  drift.onclick=()=>{
    if(playing){halt();return;}
    if(!raw)return;
    playing=true;clock=performance.now()-id/.12;
    drift.textContent="Freeze";tick();
  };
  canvas.onpointerdown=e=>{
    if(!raw)return;
    const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    if(y>=floor-10)land(Math.round((x-16)/(r.width-32)*(exposure-1)));
    else{
      station=clamp(Math.round((x-left-(r.width>625?r.width*.71:r.width)*.0525)*34/span),0,33);
      paint();
    }
  };
  events.onchange=()=>void show();
  slider.oninput=()=>land(slider.valueAsNumber);
  // Draw once per audition from the actual microphone, on the same
  // square-root scale for every material. Only the playhead moves.
  function phrase(page:BufferPage,offset:number,duration:number){
    contextTrace.hidden=false;
    const {w,h,g}=plot("phraseTrace"), signal=page.audio.getChannelData(0);
    const lo=Math.round(offset/step),count=Math.round(duration/step);
    const start=captures[n]!-page.start-lo,end=start+exposure;
    g.fillStyle="#ffca8028";g.fillRect(w*start/count,0,w*exposure/count,h);
    for(let x=0;x<w;x++){
      const i=Math.floor(x*count/w),limit=Math.floor((x+1)*count/w);
      let peak=0;
      for(let j=i;j<limit;j++)peak=Math.max(peak,Math.abs(signal[lo+j]!));
      const bar=Math.max(1,h*Math.sqrt(peak));
      g.fillStyle=i<end&&limit>start?amber:blue;
      g.fillRect(x,(h-bar)/2,1,bar);
    }
  }
  hear.onclick=async()=>{
    if(sound||hear.textContent==="Loading…"){stop();return;}
    const mine=++listenId, ctx=bank.context(), centre=captures[n]!+exposure/2;
    hear.textContent="Loading…";
    try{
      const page=await bank.page(material,mic,centre);
      if(mine!==listenId)return;
      const offset=Math.max(0,(centre-page.start)*step-1.1);
      const duration=Math.min(1.95,page.audio.duration-offset);
      phrase(page,offset,duration);
      const start=ctx.currentTime;
      sound=ctx.createBufferSource();sound.buffer=page.audio;sound.connect(ctx.destination);
      sound.onended=()=>{sound?.disconnect();sound=undefined;cursor.hidden=true;hear.textContent="▶ Hear the phrase";};
      sound.start(start,offset,duration);
      cursor.hidden=false;
      const follow=()=>{
        if(mine!==listenId||!sound)return;
        cursor.style.left=100*clamp((ctx.currentTime-start)/duration,0,1)+"%";
        requestAnimationFrame(follow);
      };
      follow();
      hear.textContent="Stop listening";
    }catch(e){if(mine===listenId){stop();story.textContent="Phrase unavailable. "+String(e);}}
  };
  new ResizeObserver(paint).observe(canvas);
  return {
    open(profile:Geometry,reels:string[],air:number,channel:string,frame:number){
      layout=profile;keys=reels;material=air;mic=channel;
      el("scopeCard").textContent=finishes[air]+"   /   48 kHz";
      events.selectedIndex=frame===0?0:captures.reduce((j,f,i)=>
        Math.abs(frame-f-exposure/2)<Math.abs(frame-captures[j]!-exposure/2)?i:j,0);
      dialog.showModal();
      dialog.scrollIntoView({block:"center"});
      void show();
    },
    suspend(){if(dialog.open){halt();stop();}},
  };
}
