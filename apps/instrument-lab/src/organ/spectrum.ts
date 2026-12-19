import {note} from "./study";

// Same 85.33 ms centred Hann analysis as the cello, here on the actual
// 48 kHz microphone channels. One-sided peak Pa for a bin-centred sinusoid.
// No processing node or live audio clock is involved in a measurement.
const N=4096, hop=1440, rows=100, bins=384, hz=48000/N;
const cosine=Float64Array.from({length:N},(_,i)=>Math.cos(2*Math.PI*i/N));
const sine=cosine.map((_,i)=>-Math.sin(2*Math.PI*i/N));
const windowPa=cosine.map(x=>(1-x)*4/N); // .5 Hann · 2 Pa full scale · 4/N
const reverse=new Uint16Array(N);
for(let i=1;i<N;i++)reverse[i]=(reverse[i>>1]!>>1)|((i&1)*N/2);
const db=(x:number)=>20*Math.log10(Math.max(1.e-6,x));
// Only the result escapes this synchronous transform. Bit reversal writes
// every real slot, so only the imaginary part needs clearing between calls.
const re=new Float64Array(N),im=new Float64Array(N);
export function pressureBands(input:Float32Array,frame:number) {
  im.fill(0);
  for(let i=0;i<N;i++)re[reverse[i]!]=(input[frame+i-N/2]??0)*windowPa[i]!;
  // Each doubling of the butterfly width halves the exact phase step N/n.
  for(let n=2,stride=N>>1;n<=N;n*=2,stride>>=1){
    const half=n>>1;
    for(let a=0;a<N;a+=n)for(let j=a,phase=0;j<a+half;j++,phase+=stride){
      const k=j+half;
      const real=re[k]!*cosine[phase]!-im[k]!*sine[phase]!;
      const imag=re[k]!*sine[phase]!+im[k]!*cosine[phase]!;
      re[k]=re[j]!-real;im[k]=im[j]!-imag;
      re[j]=re[j]!+real;im[j]=im[j]!+imag;
    }
  }
  const result=new Float32Array(bins+1);
  for(let i=1;i<=bins;i++)result[i]=Math.sqrt(re[i]!**2+im[i]!**2);
  return result;
}

export function waterfall(canvas:HTMLCanvasElement,seek:(sec:number)=>void){
  const pen=canvas.getContext("2d")!;
  const image=document.createElement("canvas");
  image.height=rows;
  const plot=image.getContext("2d")!;
  let history:ImageData|undefined,previous=-Infinity;
  let bin=new Float32Array(0);
  let buffer:WeakRef<AudioBuffer>|undefined,last=-1,lo=0,hi=0;
  const ramp=[[7,17,29],[17,43,76],[13,115,145],[94,215,192],[255,185,88],[255,244,206]];
  const palette=Array.from({length:256},(_,i)=>{
    const u=i*(ramp.length-1)/256,k=Math.floor(u);
    return ramp[k]!.map((c,j)=>c+(ramp[k+1]![j]!-c)*(u-k));
  });
  canvas.onclick=e=>{
    const r=canvas.getBoundingClientRect(),y=e.clientY-r.top;
    if(y>=lo&&y<hi){
      const row=Math.floor(rows*(y-lo)/(hi-lo));
      // Revisit the actual FFT centre. The top row starts on a hop
      // boundary, which can precede the live transport by up to 30 ms.
      seek(Math.max(0,previous-row)*hop/48000);
    }
  };
  let comparison:WeakRef<AudioBuffer>|undefined;
  return (sound:AudioBuffer,t:number,other?:AudioBuffer,cold=false)=>{
    const frame=Math.round(48000*t),w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    if((comparison!==undefined)!==!!other||comparison?.deref()!==other){comparison=other&&new WeakRef(other);last=-1;}
    if(buffer?.deref()!==sound){buffer=new WeakRef(sound);previous=-Infinity;last=-1;}
    if(frame===last&&canvas.width===w*2&&canvas.height===h*2)return;
    last=frame;
    if(canvas.width!==w*2||canvas.height!==h*2){canvas.width=w*2;canvas.height=h*2;}
    const channels=Array.from({length:sound.numberOfChannels},(_,i)=>sound.getChannelData(i));
    const left=48,right=w-18,span=right-left,ceiling=54;
    lo=Math.round(h*.56);hi=h-33;
    const x=(f:number)=>left+span*Math.log2(f/62.5)/6;
    const height=(amp:number)=>Math.max(0,Math.min(1,(db(amp)+82)/82));
    const y=(amp:number)=>lo-(lo-ceiling)*height(amp);
    pen.setTransform(2,0,0,2,0,0);
    pen.fillStyle="#08151e";pen.fillRect(0,0,w,h);
    const width=Math.floor(span);
    if(!history||image.width!==width){
      image.width=width;
      history=plot.createImageData(width,rows);
      bin=Float32Array.from({length:width},(_,i)=>62.5*2**(i*6/span)/hz);
      previous=-Infinity;
    }
    const data=history;
    const anchor=Math.floor(frame/hop);
    // Row j measures hop anchor-j. On rewind, shift the overlap up and
    // clear the exposed tail so rows before the recording stay blank.
    const delta=anchor-previous,added=Math.min(rows,Math.abs(delta));
    const first=delta<0?rows-added:0;
    if(added===rows)data.data.fill(0);
    else if(delta<0){
      data.data.copyWithin(0,4*width*added);
      data.data.fill(0,4*width*first);
    }else if(added)data.data.copyWithin(4*width*added,0);
    for(let j=first;j<first+added;j++){
      const k=anchor-j;
      if(k<0)break;
      const trace=channels.map(c=>pressureBands(c,k*hop));
      const a=trace[0]!,b=trace[1]??a;
      for(let i=0;i<width;i++){
        const f=bin[i]!,u=Math.floor(f);
        const p0=Math.max(a[u]!,b[u]!),p1=Math.max(a[u+1]!,b[u+1]!);
        const color=palette[Math.floor(255*height(p0+(f-u)*(p1-p0)))]!;
        const base=4*(j*width+i);
        for(let k=0;k<3;k++)data.data[base+k]=color[k]!;
        data.data[base+3]=255;
      }
    }
    if(added)plot.putImageData(data,0,0);
    previous=anchor;
    pen.drawImage(image,left,lo,span,hi-lo);
    pen.font="11px Jet";pen.lineWidth=1;
    function line(a:number,b:number,c:number,d:number){
      pen.strokeStyle="#a5cddd32";pen.beginPath();pen.moveTo(a,b);pen.lineTo(c,d);pen.stroke();
    }
    pen.fillStyle="#afc8d1";pen.textAlign="center";
    for(const f of [62.5,125,250,500,1000,2000,4000]){
      line(x(f),ceiling,x(f),hi);
      pen.fillText(f>=1000?f/1000+"k":String(f),x(f),hi+18);
    }
    pen.textAlign="right";
    for(const d of [0,-20,-40,-60,-80]){
      const z=y(10**(d/20));line(left,z,right,z);pen.fillText(String(d),left-8,z+3);
    }
    for(const dt of [1,2,3]){
      const z=lo+(hi-lo)*dt/3;line(left,z,right,z);pen.fillText("−"+dt+"s",left-8,z+3);
    }
    pen.fillText("Hz",left-20,hi+18);
    const traces=channels.map(c=>pressureBands(c,frame));
    const peaks:number[]=[];
    const strongest=traces[0]!.map((a,i)=>Math.max(a,traces[1]?.[i]??0));
    for(let i=6;i<=Math.floor(4000/hz);i++){
      if(strongest[i]!>.0008&&strongest[i]!>strongest[i-1]!&&strongest[i]!>strongest[i+1]!)peaks.push(i);
    }
    pen.textAlign="left";
    if(other){
      const a=pressureBands(other.getChannelData(0),frame);
      const b=pressureBands(other.getChannelData(1),frame);
      pen.save();
      pen.strokeStyle=pen.fillStyle="#ffc66f";
      pen.fillText("– – "+(cold?"20":"0")+" °C · stronger channel",left,41);
      pen.setLineDash([4,3]);pen.lineWidth=1.5;pen.beginPath();
      for(let i=6;i<=Math.floor(4000/hz);i++)pen.lineTo(x(i*hz),y(Math.max(a[i]!,b[i]!)));
      pen.stroke();pen.restore();
    }
    traces.forEach((a,d)=>{
      const color=d?"#c2a8ff":"#62edd6";
      pen.strokeStyle=pen.fillStyle=color;
      pen.fillText(channels.length===1?"Mono":d?"Right":"Left",left+d*46,22);
      pen.lineWidth=1.4;pen.beginPath();
      for(let i=6;i<=Math.floor(4000/hz);i++)pen.lineTo(x(i*hz),y(a[i]!));
      pen.stroke();
    });
    pen.textAlign="right";pen.fillStyle="#a5cddd";
    pen.fillText("dB re 1 Pa · 85 ms",right,22);
    const labels:number[]=[];
    pen.font="600 12px system-ui";pen.fillStyle="#ffd387";pen.textAlign="center";
    for(const i of peaks.sort((a,b)=>strongest[b]!-strongest[a]!)){
      const b=db(strongest[i]!),a=db(strongest[i-1]!),c=db(strongest[i+1]!);
      const f=hz*(i+.5*(c-a)/(2*b-a-c));
      const u=Math.max(left+30,Math.min(right-40,x(f)));
      if(labels.some(l=>Math.abs(l-u)<93))continue;
      labels.push(u);
      const z=y(strongest[i]!);
      pen.beginPath();pen.arc(x(i*hz),z,3,0,2*Math.PI);pen.fill();
      pen.fillText(note(Math.round(69+12*Math.log2(f/440)))+" · "+Math.round(f)+" Hz",u,z-12);
      if(labels.length===4)break;
    }
  };
}
