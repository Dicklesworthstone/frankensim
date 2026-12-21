import {blue,clamp,gold,milk,mint,muted,paper,rose} from "./observatory.ts";

// Two seconds of the player's 6 kHz probes. Keep all contacts between
// paints. The microphone column is the peak over the same eight samples.
const frames=12000,channels=11,header=1336;
const labels=["Inlet","Slot","L1","L2","L3","R1","R2","R3","Mic"];

export function liveArticulation(canvas:HTMLCanvasElement,resume:HTMLButtonElement){
  const ring=new Float32Array(frames*channels);
  let head=0,held:Float32Array|undefined,origin=0,cursor=frames-1;
  let pinnedAt=-1,paintWidth=0,paintHeight=0;
  function ingest(packet:Float32Array){
    const n=packet[1334]!,skip=packet[1335]!;
    if(packet.length!==header+128*channels||!Number.isInteger(n)||n<1||n>128||
        !Number.isInteger(skip)||skip<0||skip>frames)throw Error("Bad articulation trace");
    if(skip){
      // After the solver sleeps there are no observations. Don't draw
      // an invented breath, contact or pressure across that interval.
      ring.fill(NaN,head*channels,Math.min(frames,head+skip)*channels);
      if(head+skip>frames)ring.fill(NaN,0,(head+skip-frames)*channels);
      head=(head+skip)%frames;
    }
    const split=header+Math.min(n,frames-head)*channels;
    ring.set(packet.subarray(header,split),head*channels);
    if(head+n>frames)ring.set(packet.subarray(split,header+n*channels));
    head=(head+n)%frames;
  }

  function follow(){
    held=undefined;
    pinnedAt=-1;
    cursor=frames-1;
    resume.hidden=true;
  }
  function reset(){
    head=0;
    ring.fill(NaN);
    follow();
  }
  reset();
  function pin(i:number){
    if(!held){held=ring.slice();origin=head;}
    cursor=clamp(Math.round(i),0,frames-1);
    resume.hidden=false;
    draw();
  }
  function point(e:PointerEvent){
    const {left,width}=canvas.getBoundingClientRect();
    pin((e.clientX-left-45)/(width-113)*(frames-1));
  }
  canvas.onpointerdown=e=>{
    if(e.button!==0)return;
    canvas.setPointerCapture(e.pointerId);
    point(e);
  };
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))point(e);};
  canvas.onkeydown=e=>{
    const step=e.shiftKey?60:1;
    if(e.key==="ArrowRight")pin(cursor+step);
    else if(e.key==="ArrowLeft")pin(cursor-step);
    else if(e.key==="Home")pin(0);
    else if(e.key==="End"){follow();draw();}
    else return;
    e.preventDefault();e.stopPropagation();
  };
  resume.onclick=()=>{follow();draw();};

  function draw(){
    if(canvas.hidden||!canvas.clientWidth)return;
    resume.hidden=!held;
    // The other meters keep running while the reader examines one row.
    if(held&&pinnedAt===cursor&&paintWidth===canvas.clientWidth&&paintHeight===canvas.clientHeight)return;
    const {w,h,c,line,label}=paper(canvas);
    pinnedAt=held?cursor:-1;
    paintWidth=w;paintHeight=h;
    const a=held??ring,zero=held?origin:head;
    const at=(i:number)=>((zero+i)%frames)*channels;
    const sample=at(cursor),known=Number.isFinite(a[sample]);
    const x0=45,width=Math.max(1,w-113),height=(h-46)/9;
    const time=(-(frames-1-cursor)/6).toFixed(2)+" ms";
    const air=a[sample+10]!,load=a[sample+9]!;
    const info=!known?(held?"No samples":"Play a note"):
      air>0?"In "+Math.round(air)+" mL/s":load>0?"Tongue "+Math.round(load*1000)+" mN":"Tongue free";
    const title=held?time+" · "+info:info+" · Tap to inspect";
    label(title,10,13,milk,"left",w<340?9:w<420?10:12);
    for(let i=0;i<=4;i++){
      const x=x0+i*width/4;
      line(x,25,x,h-20);
      if(w>=350||!(i%2))label(i===4?(held?"0":"Now"):(.5*i-2)+"s",x,h-10);
    }
    for(const [k,name] of labels.entries()){
      const v=a[sample+k]!,scale=k===0?2000:k===1?110:k===8?2.5:1;
      const value=!known?"—":k===0?Math.round(v)+" Pa":k===1?v.toFixed(1)+" mm²":
        k===8?v.toFixed(2)+" Pa":Math.round(100*v)+"%";
      const bottom=25+height*(k+1),y=bottom-height/2;
      const color=k===0?blue:k===1?rose:k===8?milk:k<5?gold:mint;
      label(name,8,y,color);label(value,w-5,y,muted,"right");
      line(x0,bottom,x0+width,bottom);
      // Never lose a brief seal or a pressure peak to horizontal
      // subsampling. The cursor always reads one actual 6 kHz row.
      c.fillStyle=color;
      for(let x=0;x<width;x++){
        const first=Math.floor(x*frames/width),end=Math.floor((x+1)*frames/width);
        let lo=Infinity,hi=-Infinity;
        for(let i=first;i<end;i++){
          const u=a[at(i)+k]!;
          if(u<lo)lo=u;
          if(u>hi)hi=u;
        }
        if(hi<lo)continue;
        // Pressure has a much wider range than the aperture fractions.
        // The two pressure plots use fixed square-root axes. Readouts
        // retain the measured values in pascals.
        const fraction=clamp((k===1?lo:hi)/scale);
        const level=(k===0||k===8?Math.sqrt(fraction):fraction)*(height-2);
        if(k===8)c.fillRect(x0+x,y-level/2,1,level);
        else if(k===1&&lo===0)c.fillRect(x0+x,bottom-2,1,2);
        else c.fillRect(x0+x,bottom-level,1,level);
      }
    }
    if(held){
      const x=x0+width*cursor/(frames-1);
      line(x,24,x,h-19,milk,1.4);
    }
    canvas.setAttribute("aria-valuenow",String(cursor));
    canvas.setAttribute("aria-valuetext",title+(known?" · "+Math.round(a[sample]!)+" Pa":""));
  }
  return {draw,ingest,reset};
}
