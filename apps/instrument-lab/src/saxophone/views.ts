import * as T from "three";
import {pressureLines,peakFrequency} from "../pressureSpectrum";
import {axis,radius,ports,length,tau,clamp} from "./card";
import {page,read,SR,duration,type Take,type Page,type Trace} from "./take";
import type {Stream} from "./stream";
import {context} from "./charts";
import type {stage} from "./stage";

export type View="portrait"|"player"|"reed"|"bore"|"air"|"spectrum";
type Model=ReturnType<typeof stage>;
type Pen=CanvasRenderingContext2D;
const aqua="#89e6d1",gold="#f9cd87",paper="#f9f3e6",muted="#b0c4c5",grid="#d3ffed24";
function text(g:Pen,x:number,y:number,s:string,color=muted,size=11,align:CanvasTextAlign="left"){
  g.font=size>=19?"400 "+size+"px Fraunces,Georgia,serif":size+"px Jet,monospace";
  g.textAlign=align;g.fillStyle=color;g.fillText(s,x,y);
}
function rule(g:Pen,color:string,...points:number[]){
  g.strokeStyle=color;g.lineWidth=1;g.beginPath();
  for(let i=0;i<points.length;i+=2)g.lineTo(points[i]!,points[i+1]!);
  g.stroke();
}
function title(g:Pen,w:number,h:number,name:string,right:string,sub:string){
  const fs=Math.min(w/20,h/14,27);
  text(g,12,fs+16,name,paper,fs);
  text(g,w-12,fs+14,right,gold,w>470?12:10,"right");
  text(g,12,fs+38,sub,muted,w>430?11:9);
}

function valve(g:Pen,w:number,h:number,row:Float32Array,p:Trace|undefined,t:number,goldBody:boolean){
  const travel=1000*row[321]!,tongue=-row[325]!,lay=row[326]!,gap=Math.max(0,travel);
  const contact=tongue>.001?"Tongue contact":lay>.001?"On the lay":"Open";
  title(g,w,h,"Reed contact",contact,"Longitudinal section  /  gap enlarged 12×");
  const mouth=w*.37,tip=w*.26,table=w*.87,y=h*.36,scale=Math.min(h/390,w/510);
  const mx=gap*12*(table-tip)/24;
  const body=g.createLinearGradient(0,y-h*.15,0,y);
  body.addColorStop(0,goldBody?"#f4c379":"#647376");body.addColorStop(.5,goldBody?"#8a5328":"#18252d");
  body.addColorStop(1,goldBody?"#e6ab58":"#253338");
  g.fillStyle=body;g.strokeStyle=goldBody?gold:muted;g.lineWidth=1.2;
  g.beginPath();g.moveTo(tip,y);
  g.bezierCurveTo(tip-4,y-h*.027,table*.78,y-h*.17,table,y-h*.165);
  g.lineTo(table,y-h*.127);
  g.quadraticCurveTo(mouth*1.5,y-h*.11,tip+16*scale,y);
  g.closePath();g.fill();g.stroke();
  g.fillStyle=body;g.beginPath();g.moveTo(w*.58,y);g.lineTo(table,y);
  g.lineTo(table,y-h*.034);g.quadraticCurveTo(w*.61,y-h*.036,w*.58,y);g.fill();g.stroke();
  const d=(x:number)=>{const u=clamp((table-x)/(table-tip));return y+mx*u*u*(3-u)*.5;};
  g.fillStyle=goldBody?"#ffd579":"#dbad6d";
  g.beginPath();g.moveTo(tip,d(tip));
  for(let i=0;i<=60;i++){
    const x=tip+(table-tip)*i/60;
    g.lineTo(x,d(x));
  }
  for(let i=60;i>=0;i--){
    const x=tip+(table-tip)*i/60;
    g.lineTo(x,d(x)+scale*(2.4+i*.145));
  }
  g.closePath();g.fill();g.strokeStyle="#ffe1a0";g.stroke();
  const retreat=clamp(row[70]!*1000/1.6);
  const u=tip-(tongue>.001?0:Math.max(8,retreat*45*scale)),v=d(tip)+7*scale;
  const tissue=g.createLinearGradient(0,v-34,0,v+41);
  tissue.addColorStop(0,"#e39788");tissue.addColorStop(1,"#853b4399");g.fillStyle=tissue;g.beginPath();
  g.moveTo(w*.02,v+22*scale);g.bezierCurveTo(u*.66,v-12*scale,u,v-24*scale,u,v);
  g.bezierCurveTo(u,v+26*scale,w*.11,v+39*scale,w*.02,v+47*scale);g.fill();
  const lip=w*.63;
  g.fillStyle=tissue;g.beginPath();g.moveTo(lip-62*scale,d(lip)+64*scale);
  g.bezierCurveTo(lip-35*scale,d(lip)-11*scale,lip+21*scale,d(lip)-12*scale,lip+34*scale,d(lip)+49*scale);
  g.lineTo(lip+19*scale,d(lip)+63*scale);g.fill();
  const flow=row[323]!;
  if(gap>0&&Math.abs(flow)>1e-7){
    g.save();g.setLineDash([6,6]);
    for(let i=0;i<3;i++){
      g.strokeStyle=aqua;g.lineWidth=.8+clamp(Math.abs(flow)/.000125);
      g.lineDashOffset=-Math.sign(flow)*t*128;g.beginPath();
      g.moveTo(w*.05,y-13+8*i);
      g.bezierCurveTo(tip,y,tip-8,y+mx*.18,tip+8,y+mx*(.24+i*.15));
      g.bezierCurveTo(w*.39,y+8,w*.47,y-40*scale,table,y-(19+i*11)*scale);g.stroke();
    }
    g.restore();
  }
  const fs=w<430?9:11;
  text(g,tip,y-24*scale,gap.toFixed(3)+" mm",aqua,fs,"right");
  text(g,table-6,y-h*.18,"Bore →",aqua,fs,"right");
  text(g,lip+2,d(lip)+41*scale,"Lip",paper,fs,"center");
  text(g,tip-10,v+30*scale,"Tongue",paper,fs,"right");
  text(g,table,y+29*scale,goldBody?"Foil":"Cane",gold,fs,"right");
  const y0=h*.62,y1=h*.87;
  text(g,12,y0-8,"Clearance",gold,fs);
  text(g,w*.5,y0-8,"Jet  "+(flow*1e6).toFixed(1)+" mL/s",aqua,fs,"center");
  text(g,w-12,y0-8,"Tip "+(lay*1000).toFixed(1)+" mN",paper,fs,"right");
  for(let k=0;k<=4;k++)rule(g,grid,12,y0+(y1-y0)*k/4,w-12,y0+(y1-y0)*k/4);
  if(!p){text(g,w/2,(y0+y1)/2,"Loading valve samples…",muted,11,"center");return;}
  const sample=Math.round(t*SR);
  const lo=clamp(sample-288,p.first,p.first+p.rows-577);
  const x=(i:number)=>12+(w-24)*i/576;
  for(const [col,color,unit] of [[3,gold,.0007],[5,aqua,.00023]] as const){
    g.beginPath();g.lineWidth=1.35;g.strokeStyle=color;
    for(let i=0;i<577;i++)g.lineTo(x(i),y1-(y1-y0)*clamp(read(p,col,lo+i)/unit,-.18,1));
    g.stroke();
  }
  rule(g,"#f2eadaaa",x(sample-lo),y0,x(sample-lo),y1+7);
  text(g,12,h-13,"12 ms  ·  576 samples",muted,fs);
  text(g,w-12,h-13,"Frame "+sample.toLocaleString(),paper,fs,"right");
}

function column(model:Model){
  const positions:number[]=[],colors=new Float32Array(305*32*3),faces:number[]=[];
  for(let i=0;i<=304;i++){
    const s=i/304*length,f=axis(s),r=radius(s);
    for(let j=0;j<32;j++){
      const a=j*tau/32,p=f.point(a,r);
      positions.push(...p.toArray());
      const k=i*32+j,l=i*32+(j+1)%32;
      if(i)faces.push(k-32,l-32,l,k-32,l,k);
    }
  }
  const geo=new T.BufferGeometry(),shade=new T.BufferAttribute(colors,3);
  geo.setAttribute("position",new T.Float32BufferAttribute(positions,3));geo.setAttribute("color",shade);
  geo.setIndex(faces);
  const mesh=new T.Mesh(geo,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false}));
  model.model.group.add(mesh);mesh.visible=false;
  const low=new T.Color("#267dc9"),high=new T.Color("#f79f44"),zero=new T.Color("#20585e");
  const pole=new T.Color(),c=new T.Color(),leaf=new T.Color("#fff8d7");
  return (row:Float32Array,active:boolean)=>{
    if(mesh.visible!==active){
      mesh.visible=active;
      for(const o of [model.model.hardware,model.model.body,model.model.bill])o.visible=!active;
      model.refresh();
    }
    if(!active)return;
    for(let i=0;i<=304;i++){
      const k=Math.min(75,i>>2),f=i/4-k;
      const p=row[k+89]!*(1-f)+row[k+90]!*f;
      const z=Math.log1p(Math.abs(p)/30)/Math.log1p(3000/30);
      pole.copy(zero).lerp(p<0?low:high,clamp(z)).lerp(leaf,clamp((z-.8)*2));
      for(let j=0;j<32;j++){
        const a=tau*j/32;
        c.copy(pole).multiplyScalar(.34+.66*Math.abs(Math.sin(a+.4)));
        if(i%4===0)c.multiplyScalar(.81);
        shade.setXYZ(i*32+j,c.r,c.g,c.b);
      }
    }
    shade.needsUpdate=true;
  };
}

function bore(g:Pen,w:number,h:number,r:Float32Array,model:Model){
  const x=w>485?12:4;
  text(g,x,29,"Bore pressure",paper,Math.min(23,w*.049));
  const key=g.createLinearGradient(x,0,x+108,0);
  key.addColorStop(0,"#479fed");key.addColorStop(.5,"#285d5b");key.addColorStop(1,"#ffb04d");
  g.fillStyle=key;g.fillRect(x,44,108,4);
  text(g,x,66,"−3    0    3 kPa",muted,10);
  for(const id of [0,3,8,13,18,23,24]){
    const p=ports[id],s=p?.s??length,op=p?r[id]!:1,q=model.project(axis(s).o);
    if(q.y<16||q.y>h-22)continue;
    const left=id===0||id===8||id===13||id===18;
    const side=left?-1:1,dy=left?11:-11;
    const x=q.x+Math.min(107,w*.191)*side;
    g.fillStyle=op>.05?aqua:"#efca91";g.beginPath();g.arc(q.x,q.y,3,0,tau);g.fill();
    rule(g,"#cffbff6a",q.x,q.y,x,q.y+dy);
    text(g,x+4*side,q.y+dy,(p?.label??"Bell"),op>.05?aqua:gold,11,left?"right":"left");
    text(g,x+4*side,q.y+dy+15,r[89+Math.round(s*76/length)]!.toFixed(0)+" Pa",muted,10,left?"right":"left");
  }
  text(g,10,h-12,"77 sections  /  8 ms snapshots",muted,w<420?9:11);
}

// Direct monopole component in the plane through the bow, with the same
// array coordinates as the room integrator. Near each mouth the point
// approximation is masked. Delays and solid angle are static in this view.
function radiation(){
  const w=208,h=202,grid=document.createElement("canvas");grid.width=w;grid.height=h;
  const ctx=grid.getContext("2d")!,img=ctx.createImageData(w,h);
  const sources=[...ports.map(p=>p.rim),axis(length).o,axis(0).o];
  const count=w*h,delay=new Uint8Array(count*26),weight=new Float32Array(count*26);
  const fraction=new Float32Array(count*26);
  const left=-874,top=721,step=9.5;
  for(let i=0;i<count;i++){
    const x=left+step*(i%w),y=top-step*Math.floor(i/w);
    for(let j=0;j<26;j++){
      const q=sources[j]!,d=Math.hypot(x-q.x,y-q.y,q.z)*.001;
      const k=26*i+j;
      const samples=d*16000/344;
      delay[k]=Math.floor(samples);fraction[k]=samples-delay[k]!;
      weight[k]=1.19/(2*tau*Math.max(.046,d));
    }
  }
  const trace=new Float32Array(26*127);
  return function draw(g:Pen,W:number,H:number,t:number,p:Trace){
    const live="sample" in p,n=live?25:26;
    const index=live?p.first+p.rows-2:96+Math.min(SR*duration/3-1,Math.floor(t*16000));
    for(let j=0;j<n;j++){
      for(let q=0;q<127;q++){
        const value=read(p,j,index-q+1)-read(p,j,index-q-1);
        trace[127*j+q]=value*8000;
      }
    }
    for(let i=0;i<count;i++){
      let pressure=0;
      for(let j=0;j<n;j++){
        const k=26*i+j,m=127*j+delay[k]!,a=trace[m]!;
        pressure+=weight[k]!*(a+fraction[k]!*(trace[m+1]!-a));
      }
      const hot=pressure>0;
      const z=clamp(Math.log1p(Math.abs(pressure)*9)/3);
      img.data[4*i]=12+z*(hot?241:41);
      img.data[4*i+1]=27+z*(hot?156:164);
      img.data[4*i+2]=30+z*(hot?56:196);
      img.data[4*i+3]=255;
    }
    ctx.putImageData(img,0,0);
    const d=Math.min(W-24,(H-118)*w/h),r=d/w,a=(W-d)*.5,b=80;
    title(g,W,H,"In the air","16 kHz","Direct sound  /  "+n+" outlets  /  mid-plane");
    g.drawImage(grid,a,b,d,h*r);
    g.save();g.translate(a-left*r/step,b+top*r/step);g.scale(r/step,-r/step);
    g.beginPath();
    for(let i=0;i<=120;i++){
      const {o}=axis(i*length/120);g.lineTo(o.x,o.y);
    }
    g.lineWidth=5;g.strokeStyle="#fdf6e1a1";g.stroke();
    for(const q of sources.slice(0,n)){
      g.fillStyle="#fff2c7";g.beginPath();g.arc(q.x,q.y,7,0,tau);g.fill();
    }
    g.restore();
    rule(g,paper,a+10,b+h*r-16,a+10+r*500/step,b+h*r-16);
    text(g,a+10,b+h*r-23,"0.5 m",paper);
    text(g,a,b+h*r+23,"Rarefaction",aqua);
    text(g,a+d,b+h*r+23,"Compression",gold,11,"right");
  };
}

function spectrum(){
  const size=2048,stride=384,width=304,height=280;
  const lines=pressureLines(size,520,5*32768/32767);
  const sheet=document.createElement("canvas");sheet.width=width;sheet.height=height;
  const brush=sheet.getContext("2d")!,image=brush.createImageData(width,height);
  let source:AudioBuffer|Stream|undefined;
  const colors=[[9,23,29],[17,49,62],[28,97,115],[80,180,161],[236,183,93],[255,241,196]];
  const palette=Array.from({length:256},(_,j)=>{
    const f=j/51,k=Math.min(4,Math.floor(f));
    return colors[k]!.map((a,i)=>a+(colors[k+1]![i]!-a)*(f-k));
  });
  const cache=new Map<number,Uint8ClampedArray>();
  return function draw(g:Pen,w:number,h:number,t:number,audio:AudioBuffer|Stream){
    if(source!==audio){cache.clear();source=audio;}
    const live="frame" in audio;
    const rate=live?SR:audio.sampleRate,y=live?audio.audio:audio.getChannelData(0),bin=rate/size;
    const baseFrame=live?audio.frame-y.length:0;
    const mid=live?Math.floor((audio.frame-size/2)/stride):Math.round(t*rate/stride);
    const first=mid-(live?width-1:width/2);
    const col=(n:number)=>lines(y,n-size/2-baseFrame);
    const low=120,high=10000;
    const freq=(v:number)=>low*(high/low)**v;
    const sample=(s:Float32Array,hz:number)=>{
      const k=hz/bin,i=Math.floor(k);return (s[i]??0)*(1+i-k)+(s[i+1]??0)*(k-i);
    };
    for(const k of cache.keys())if(k<first||k>=first+width)cache.delete(k);
    for(let i=0;i<width;i++){
      const k=i+first;
      let stripe=cache.get(k);
      if(!stripe){
        const s=col(k*stride);
        stripe=new Uint8ClampedArray(4*height);
        for(let j=0;j<height;j++){
          const pa=sample(s,freq(1-j/height)),scale=clamp(1+Math.log10(1e-7+pa)/4);
          const color=palette[Math.floor(255*scale)]!;
          stripe[4*j]=color[0]!;stripe[4*j+1]=color[1]!;stripe[4*j+2]=color[2]!;stripe[4*j+3]=255;
        }
        cache.set(k,stripe);
      }
      for(let j=0;j<height;j++){
        const u=(j*width+i)*4;
        image.data[u]=stripe[4*j]!;image.data[u+1]=stripe[4*j+1]!;
        image.data[u+2]=stripe[4*j+2]!;image.data[u+3]=255;
      }
    }
    brush.putImageData(image,0,0);
    const s=col(live?audio.frame-size/2:Math.round(t*rate)),peak=peakFrequency(s,bin,6,Math.floor(high/bin),.0004);
    title(g,w,h,"Spectrum",peak?peak.toFixed(1)+" Hz":"Rest",(live?"Direct":"Left microphone")+"  /  strongest peak  /  2,048 samples");
    const x=48,ww=w-64,base=h*.68,top=80,hh=base-top;
    g.drawImage(sheet,x,top,ww,hh);
    for(const f of [150,300,600,1200,2400,4800,9600]){
      const y=base-hh*Math.log(f/low)/Math.log(high/low);
      text(g,x-6,y+3,f>=1000?(f/1000)+"k":String(f),muted,10,"right");rule(g,grid,x,y,x+ww,y);
    }
    const marker=x+ww*(live?1:.5);
    rule(g,"#fff8d9ab",marker,top,marker,base);
    text(g,x,base+20,"−"+((mid-first)*stride/rate).toFixed(2)+" s");
    text(g,marker,base+20,"Now",gold,11,live?"right":"center");
    if(!live)text(g,x+ww,base+20,"Future",muted,11,"right");
    g.beginPath();
    const y0=h-23,y1=base+34;
    for(let i=0;i<ww;i++){
      const db=clamp(1+Math.log10(1e-7+sample(s,freq(i/ww)))/4);
      g.lineTo(x+i,y0-db*(y0-y1));
    }
    g.strokeStyle=gold;g.lineWidth=1.35;g.stroke();
    text(g,x-7,y1+4,"1 Pa",muted,10,"right");text(g,x-7,y0,"−80 dB",muted,10,"right");
    text(g,x,h-5,"120 Hz",muted,10);text(g,x+ww,h-5,"10 kHz",muted,10,"right");
  };
}

export function fields(model:Model,canvas:HTMLCanvasElement,wake:()=>void,error:(e:unknown)=>void){
  const color=column(model);
  let panel:ReturnType<typeof spectrum>|undefined,plot:ReturnType<typeof radiation>|undefined;
  let current="",air:Page|undefined,last="",probes=0;
  function draw(view:View,row:Float32Array,t:number,data:Take|Stream,tip:Trace|undefined,buffer?:AudioBuffer){
    color(row,view==="bore");
    const planes=view==="reed"||view==="air"||view==="spectrum";
    if(last!==view){
      document.querySelector("main")!.dataset.view=view;
      model.model.group.visible=!planes;
      model.refresh();last=view;
    }
    if(view==="portrait"||view==="player")return;
    const {g,w,h}=context(canvas);
    if(view==="reed"){
      if(tip)valve(g,w,h,row,tip,t,("kind" in data?data.kind:data.manifest.kind)==="gold");
      else text(g,w/2,h/2,"Loading reed samples…",muted,11,"center");
    }
    if(view==="bore")bore(g,w,h,row,model);
    if(view==="spectrum")(panel??=spectrum())(g,w,h,t,"kind" in data?data:buffer!);
    if(view==="air"){
      if("kind" in data){(plot??=radiation())(g,w,h,t,data.air);return;}
      const i=clamp(Math.floor(t),0,duration-1),id=data.manifest.kind+i;
      if(id!==current){
        const version=++probes;
        current=id;air=undefined;
        void page(data.manifest.air,i).then(next=>{
          if(probes===version){air=next;wake();}
        },e=>{if(probes===version)error(e);});
      }
      if(air)(plot??=radiation())(g,w,h,t,air);
      else text(g,w/2,h/2,"Loading outlet flows…",muted,11,"center");
    }
  }
  return draw;
}
