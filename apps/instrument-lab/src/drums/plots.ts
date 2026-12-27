// Flat drawings beside the 3D view. Each reads the take; none of them keeps time or makes sound.
import {RATE,clamp,type Limb,type Motion,type Stroke} from "./trace";
import type {Transport} from "./transport";
import type {Piece} from "./set";
import type {Hit,Impact} from "./live";

export const byId=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
export function write(id:string,text:string){const e=byId(id);if(e.textContent!==text)e.textContent=text;}
export const names:Record<Piece,string>={
  kick:"Kick",snare:"Snare","tom-12":"Rack tom","tom-14":"Floor tom",hihat:"Hi-hat",splash:"Splash",crash:"Crash",ride:"Ride",
  "kettle-low":"Kettle in A","kettle-high":"Kettle in D","bongo-macho":"Macho","bongo-hembra":"Hembra"};
const honey="#edc28a",ice="#91d7d5",rose="#e58f86",ivory="#fff7e6",muted="#97a8ae",line="#2b373d";
export const tint:Record<Limb,string>={left:ice,right:honey,foot:rose,thumb:"#b7a6e6"};

export function surface(id:string){
  const canvas=byId<HTMLCanvasElement>(id),w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2),c=canvas.getContext("2d")!;
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);}
  c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);c.font="11px ui-monospace,monospace";c.textAlign="left";c.textBaseline="alphabetic";
  return {c,w,h};
}
export const clock=(sample:number)=>{const t=Math.floor(sample/RATE);return Math.floor(t/60)+":"+String(t%60).padStart(2,"0");};
const rule=(c:CanvasRenderingContext2D,x:number,y:number,u:number,w:number,color:string,width=1)=>{c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(u,w);c.stroke();};
/** A quantity with a prefix the eye can read. */
export function unit(x:number,u:string){
  const a=Math.abs(x);
  if(!a)return "0 "+u;
  const [f,p]=a>=1000?[1e-3,"k"]:a>=1?[1,""]:a>=1e-3?[1e3,"m"]:a>=1e-6?[1e6,"µ"]:[1e9,"n"],y=x*f;
  if(Math.abs(y)<.005)return "0 "+u;
  return (Math.abs(y)>=100?y.toFixed(0):Math.abs(y)>=10?y.toFixed(1):y.toFixed(2))+" "+p+u;
}

/** One scale for the whole impact. Each dot is a solved node, seen from
 * the player's side of the struck face. Bars show peaks, not impulses. */
export function impactPlot(canvas:HTMLCanvasElement,{grid,burst}:Impact,hit:Hit){
  const {xy,radius,h}=grid,{count,v,forceN,kineticJ,stepMs}=burst,n=xy.length/2;
  const c=canvas.getContext("2d")!,scale=65/radius,bar=158/count;
  const maxJ=Math.max(...kineticJ)||1;
  const end=(i:number)=>155+(i+1)*bar,energy=(i:number)=>149-42*kineticJ[i]!/maxJ;
  let top=0,peak=0;
  for(const x of v)top=Math.max(top,Math.abs(x));
  for(let i=1;i<count;i++)if(forceN[i]!>forceN[peak]!)peak=i;
  const draw=(k:number)=>{
    c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,320,176);
    c.beginPath();c.arc(70,72,65,0,2*Math.PI);c.fillStyle="#0c1115";c.fill();c.strokeStyle=muted;c.stroke();
    for(let i=0;i<n;i++){
      const value=v[k*n+i]!;
      c.fillStyle=value<0?"#64bff1":"#ffa951";
      c.globalAlpha=.09+.91*Math.sqrt(Math.abs(value)/(top||1));
      c.beginPath();c.arc(70+scale*xy[2*i]!,72-scale*xy[2*i+1]!,.46*h*scale,0,2*Math.PI);c.fill();
    }
    c.globalAlpha=1;
    for(const p of [hit,...hit.others??[]]){
      if(p.frame-hit.frame>=(k+1)*stepMs*RATE/1000)continue;
      c.beginPath();c.arc(70+p.x*scale,72-p.y*scale,4,0,2*Math.PI);
      c.strokeStyle=ivory;c.lineWidth=1.5;c.stroke();
    }
    const time=`${((k+1)*stepMs).toFixed(2)} ms`,force=`Force ${unit(forceN[k]!,"N")}`,motion=`Kinetic ${unit(kineticJ[k]!,"J")}`;
    c.font="15px ui-monospace,monospace";c.fillStyle=ivory;
    c.fillText(time,37,162);c.fillText(force,155,19,162);c.fillText(motion,155,96,162);
    rule(c,155,70,313,70,muted);
    for(let j=0;j<count;j++){
      c.fillStyle=j===k?ivory:honey;
      c.fillRect(155+j*bar,70,bar-1,-42*forceN[j]!/(forceN[peak]||1));
    }
    // Each sample belongs at the right edge of its force interval.
    // The piece may already be ringing at the start of this stroke.
    rule(c,155,149,313,149,muted);
    for(let j=1;j<count;j++)rule(c,end(j-1),energy(j-1),end(j),energy(j),ice,1.8);
    rule(c,end(k),25,end(k),74,ivory);
    rule(c,end(k),104,end(k),153,ivory);
    c.beginPath();c.arc(end(k),energy(k),3.5,0,2*Math.PI);c.fillStyle=ivory;c.fill();
    c.font="13px ui-monospace,monospace";c.fillStyle=muted;
    c.fillText("0",155,169);c.fillText(`${count*stepMs} ms`,282,169);
    return `${time} · ${force} · ${motion}`;
  };
  return {peak,draw};
}

export function waveform(t:Transport,sample:number){
  const {c,w,h}=surface("wave"),e=t.take.meta.envelope,at=sample/t.end*w;
  if(t.loop){c.fillStyle="#c1974736";c.fillRect(t.loop.from/t.end*w,0,(t.loop.to-t.loop.from)/t.end*w,h);}
  for(let x=0;x<w;x+=3){
    let m=0;
    for(let i=Math.floor(x/w*e.length);i<Math.max(Math.floor(x/w*e.length)+1,(x+3)/w*e.length);i++)m=Math.max(m,e[i]??0);
    const r=Math.max(.03,Math.sqrt(m))*h*.47;
    c.fillStyle=x<=at?honey:"#667579";c.fillRect(x,h/2-r,2,2*r);
  }
  rule(c,at,1,at,h-1,ivory,2);
}

let marks:{x:number;y:number;s:Stroke}[]=[];
export function choose(e:MouseEvent){
  let best=16,out:Stroke|undefined;
  for(const m of marks){const d=Math.hypot(m.x-e.offsetX,m.y-e.offsetY);if(d<best){best=d;out=m.s;}}
  return out;
}
/** Every stroke of the take: a row per piece, its size from the solved peak force. */
export function score(t:Transport,sample:number,chosen?:Stroke){
  const {c,w,h}=surface("roll"),meta=t.take.meta;
  const rows=meta.pieces.map(p=>p.piece),gut=Math.max(w<520?62:92,14+Math.max(...rows.map(p=>c.measureText(names[p]).width))),past=1.4*RATE,future=3.4*RATE,px=(w-gut)/(past+future),x=(s:number)=>gut+(s-sample+past)*px;
  const y=(p:Piece)=>14+(rows.indexOf(p)+.5)*(h-20)/rows.length;
  c.save();c.beginPath();c.rect(gut,0,w-gut,h);c.clip();
  for(const p of rows)rule(c,gut,y(p),w,y(p),line);
  if(t.loop){c.fillStyle="#c1974720";c.fillRect(x(t.loop.from),0,(t.loop.to-t.loop.from)*px,h);}
  for(const f of meta.forces){
    const a=x(f.t*RATE);
    if(a<gut-40||a>w)continue;
    const next=meta.forces.find(g=>g.t>f.t&&g.piece===f.piece);
    if(f.n<0){c.fillStyle="#91d7d52e";c.fillRect(a,y(f.piece)-5,((next?next.t*RATE:t.end)-f.t*RATE)*px,10);}
  }
  marks=[];
  const hardest=new Map<Piece,number>();
  for(const s of meta.strokes)hardest.set(s.piece,Math.max(hardest.get(s.piece)??0,s.peak_n));
  for(const s of meta.strokes){
    const a=x(s.t*RATE);
    if(a<gut-10||a>w+10)continue;
    const r=2.5+6.5*Math.sqrt(s.peak_n/hardest.get(s.piece)!);
    c.globalAlpha=t.silent.has(s.piece)?.25:s.t*RATE<=sample?1:.62;
    c.fillStyle=s===chosen?ivory:tint[s.limb];
    c.beginPath();c.arc(a,y(s.piece),r,0,7);c.fill();marks.push({x:a,y:y(s.piece),s});
  }
  c.globalAlpha=1;c.restore();
  c.fillStyle=muted;c.textBaseline="middle";
  for(const p of rows)c.fillText(names[p],0,y(p));
  rule(c,x(sample),6,x(sample),h,ivory);
}

type Series={value:(i:number)=>number;color:string;label:string};
export function graph(id:string,count:number,series:Series[],unitName:string,at:number,labels:[string,string],zero=true,say=(x:number)=>unit(x,unitName)){
  const {c,w,h}=surface(id);
  let lo=zero?0:Infinity,hi=zero?0:-Infinity;
  const values=series.map(s=>Float64Array.from({length:count},(_,i)=>s.value(i)));
  for(const a of values)for(const x of a){lo=Math.min(lo,x);hi=Math.max(hi,x);}
  const silent=hi-lo<1e-15; // a line at rest has no scale to name
  if(silent)hi=lo+1;
  const top=14,bottom=h-15,y=(x:number)=>bottom-(x-lo)/(hi-lo)*(bottom-top);
  if(zero)rule(c,0,y(0),w,y(0),line);
  values.forEach((a,k)=>{
    c.strokeStyle=series[k]!.color;c.lineWidth=1.6;c.beginPath();
    a.forEach((v,i)=>{const X=i/(count-1)*w;if(i)c.lineTo(X,y(v));else c.moveTo(X,y(v));});
    c.stroke();
  });
  if(at>=0&&at<=1){rule(c,at*w,top-4,at*w,bottom,ivory);}
  c.fillStyle=muted;if(!silent)c.fillText(say(hi),2,10);
  if(lo<0){c.textAlign="right";c.fillText(say(lo),w-2,10);c.textAlign="left";}
  c.fillText(labels[0],2,h-3);c.textAlign="right";c.fillText(labels[1],w-2,h-3);c.textAlign="left";
}
/** The force of one stroke, sample by sample: the event every drum sound begins with. */
export function strikePlot(m:Motion,s:Stroke,sample:number){
  const from=-24,count=Math.round(Math.max(3,Math.min(15.4,s.contact_ms*1.5+1))*48),start=m.starts[s.n]!;
  graph("plot",count,[{value:i=>m.contact(s.n,i+from)?.force??0,color:honey,label:"force"}],"N",(sample-start-from)/(count-1),[(from/48).toFixed(1)+" ms",((count+from)/48).toFixed(1)+" ms"]);
  return{from:start+from,count};
}
/** A 1 kHz reading around now. */
export function readingPlot(m:Motion,column:number|number[],unitName:string,sample:number,seconds=.4){
  const cols=Array.isArray(column)?column:[column],n=Math.round(seconds*1000),from=Math.round(sample/48-n*.3);
  const data=cols.map(k=>m.column(k,from,new Float32Array(n))),colors=[honey,ice,rose,"#bda5f0"];
  graph("plot",n,data.map((d,i)=>({value:j=>d[j]!,color:colors[i]!,label:""})),unitName,.3,[(-.3*seconds*1000).toFixed(0)+" ms",(.7*seconds*1000).toFixed(0)+" ms"]);
  return{from:from*48,count:n*48};
}

/** The air under the middle of the skin, four points to the millisecond. */
export function underPlot(m:Motion,sample:number,seconds=.12){
  const n=Math.round(seconds*4000),from=Math.max(0,Math.round(sample-.3*seconds*RATE)),ms=(i:number)=>((from+i*12-sample)/48).toFixed(0)+" ms";
  graph("plot",n,[{value:i=>m.under(from+i*12),color:honey,label:""}],"Pa",(sample-from)/(n*12),[ms(0),ms(n)]);
  return{from,count:n*12};
}

// A Hann-windowed pressure spectrum of what sounds: peak amplitudes in Pa. It feeds nothing back.
function workspace(N:number){
  const cos=Float64Array.from({length:N/2},(_,i)=>Math.cos(2*Math.PI*i/N)),sin=Float64Array.from({length:N/2},(_,i)=>-Math.sin(2*Math.PI*i/N));
  return {N,re:new Float64Array(N),im:new Float64Array(N),cos,sin};
}
const N=16384,view=workspace(N);
function fourier(a:Float32Array,{N,re,im,cos,sin}:typeof view,width:number,period:number){
  im.fill(0);
  for(let i=0,j=0;i<N;i++){
    re[j]=i<width?a[i]!*(.5-.5*Math.cos(2*Math.PI*i/period)):0;
    let b=N>>1;while(b&&(j&b)){j^=b;b>>=1;}j^=b;
  }
  for(let n=2;n<=N;n*=2)for(let s=0;s<N;s+=n)for(let k=0;k<n/2;k++){
    const i=s+k,j=i+n/2,t=k*N/n,x=cos[t]!*re[j]!-sin[t]!*im[j]!,y=sin[t]!*re[j]!+cos[t]!*im[j]!;
    re[j]=re[i]!-x;im[j]=im[i]!-y;re[i]=re[i]!+x;im[i]=im[i]!+y;
  }
}
export function transform(a:Float32Array){
  fourier(a,view,N,N);
  return Float32Array.from({length:N/2},(_,j)=>j?4*Math.hypot(view.re[j]!,view.im[j]!)/N:0);
}
/** Same window and bins as kitgrade.shares. The two percentages refer
 * to power above 30 Hz. The centroid uses all bins, including DC. */
let trial:typeof view|undefined;
export function brightness(pressure:Float32Array){
  const width=Math.min(pressure.length,RATE/4);
  if(width<3)return;
  const w=trial??=workspace(1<<17);
  fourier(pressure,w,width,width-1);
  let all=0,moment=0,audible=0,high=0,top=0;
  for(let j=0;j<=w.N/2;j++){
    const hz=j*RATE/w.N,p=w.re[j]!**2+w.im[j]!**2;
    all+=p;moment+=hz*p;
    if(hz>30)audible+=p;
    if(hz>1000)high+=p;
    if(hz>4000)top+=p;
  }
  if(audible>0)return {centroid:moment/all,above1:100*high/audible,above4:100*top/audible};
}
/** Partials of the spectrum from 30 Hz up, strongest first, with their frequencies placed between the bins.
 * The level falls by at least 6 dB on the way from a partial to any stronger one: what falls less is its shoulder.
 * They lie a sixth of an octave apart or more. The room breaks the broad line of a short stroke into closer ones. */
export function peaks(bins:Float32Array,count=8){
  const out:{hz:number;pa:number}[]=[],tops:number[]=[];
  for(let j=Math.ceil(30*N/RATE);j<bins.length-1;j++)if(bins[j]!>bins[j-1]!&&bins[j]!>=bins[j+1]!)tops.push(j);
  tops.sort((a,b)=>bins[b]!-bins[a]!);
  const apart=(j:number,way:number)=>{
    let low=bins[j]!;
    for(let i=j+way;i>0&&i<bins.length&&bins[i]!<=bins[j]!;i+=way){low=Math.min(low,bins[i]!);if(low<=bins[j]!/2)return true;}
    return false;
  };
  for(const j of tops){
    if(out.length===count)break;
    if(out.some(q=>Math.abs(Math.log2(j*RATE/N/q.hz))<1/6)||!apart(j,-1)||!apart(j,1))continue;
    const [a,b,c]=[bins[j-1]!,bins[j]!,bins[j+1]!].map(q=>Math.log(q+1e-12)) as [number,number,number];
    out.push({hz:(j+.5*(a-c)/(a-2*b+c))*RATE/N,pa:bins[j]!});
  }
  return out;
}
/** Level [dB re 1 Pa] at any frequency: the bins, and a smooth curve through the four nearest between two of them. */
export function between(bins:Float32Array,hz:number){
  const at=hz*N/RATE,j=Math.floor(at),u=at-j,db=(i:number)=>20*Math.log10((bins[i]??0)+1e-9);
  const [a,b,c,d]=[db(j-1),db(j),db(j+1),db(j+2)] as [number,number,number,number];
  return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)));
}
/** Pressure [Pa] at the left point of the pair, of the pieces that sound now. */
function heard(t:Transport,from:number,length:number){
  const a=new Float32Array(length),pa=t.take.meta.full_scale_pa[t.place]!;
  for(const [p,b] of t.sounds){
    if(t.silent.has(p))continue;
    const s=b.getChannelData(0);
    for(let i=0;i<length&&from+i<s.length;i++)a[i]=a[i]!+s[from+i]!*pa;
  }
  return a;
}
export const fades=[honey,ice,rose,"#bda5f0"];
const wide=2880,hann=Float64Array.from({length:wide},(_,i)=>.5-.5*Math.cos(2*Math.PI*(i+.5)/wide));
/** How the strongest peaks fade: the level of each in a 60 ms window that slides on by 20 ms. */
export function fadePlot(t:Transport,sample:number,top:{hz:number}[],seconds=.8){
  const hop=960,count=Math.round(seconds*RATE/hop)+1,a=heard(t,Math.round(sample),wide+count*hop);
  const levels=top.map(({hz})=>Float64Array.from({length:count},(_,n)=>{
    let x=0,y=0;
    for(let i=0;i<wide;i++){const v=hann[i]!*a[n*hop+i]!,q=2*Math.PI*hz*i/RATE;x+=v*Math.cos(q);y+=v*Math.sin(q);}
    return Math.max(-90,20*Math.log10(4*Math.hypot(x,y)/wide+1e-9));
  }));
  graph("plot",count,levels.map((l,i)=>({value:n=>l[n]!,color:fades[i]!,label:""})),"dB",-1,["now",`+${(seconds*1000).toFixed(0)} ms`],false,x=>x.toFixed(0)+" dB");
}
export function spectrum(t:Transport,sample:number){
  const a=heard(t,Math.round(sample),N);
  const {c,w,h}=surface("spectrum"),bins=transform(a),lo=30,hi=16000,x=(f:number)=>44+(w-60)*Math.log(f/lo)/Math.log(hi/lo),y=(db:number)=>h-34-(h-100)*clamp((db+90)/100,0,1);
  for(const f of [50,100,200,500,1000,2000,5000,10000]){rule(c,x(f),60,x(f),h-34,line);c.fillStyle=muted;c.textAlign="center";c.fillText(f>=1000?f/1000+"k":String(f),x(f),h-18);}
  c.textAlign="left";
  for(let d=-80;d<=0;d+=20){const q=y(d);rule(c,44,q,w-16,q,line);c.fillText(String(d),8,q+4);}
  c.strokeStyle=honey;c.lineWidth=1.5;c.beginPath();
  const curve:number[]=[];
  for(let X=44;X<w-16;X++){
    // Where several bins share a pixel, it shows the strongest.
    const f=lo*(hi/lo)**((X-44)/(w-60)),g=lo*(hi/lo)**((X-43)/(w-60));
    let m=between(bins,f);
    for(let j=Math.ceil(f*N/RATE);j<g*N/RATE;j++)m=Math.max(m,20*Math.log10((bins[j]??0)+1e-9));
    curve[X]=y(m);
    if(X===44)c.moveTo(X,curve[X]!);else c.lineTo(X,curve[X]!);
  }
  c.stroke();
  const top=peaks(bins,6).filter(p=>p.pa>0),faded=top.slice(0,fades.length).sort((a,b)=>a.hz-b.hz),placed:[number,number][]=[];
  c.textAlign="center";
  // The strongest partial takes its place first. A number stands clear of the curve under its whole width,
  // in the colour of the line that shows how it fades.
  for(const p of top){
    const text=p.hz.toFixed(p.hz<300?1:0),X=x(p.hz),half=c.measureText(text).width/2+2;
    if(placed.some(([q,r])=>Math.abs(q-X)<half+r))continue;placed.push([X,half]);
    let Y=h;for(let i=Math.round(X-half);i<=X+half;i++)Y=Math.min(Y,curve[i]??h);
    c.fillStyle=fades[faded.indexOf(p)]??ivory;c.fillText(text,X,Y-8);
  }
  c.textAlign="left";
  return top;
}
