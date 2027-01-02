import * as T from "three";
import {pressureLines,peakFrequency} from "../pressureSpectrum";
import {axis,radius,ports,length,tau,clamp,deflection,skew,slit,width} from "./card";
import {read,SR,duration,samples,type Take,type Trace} from "./take";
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

// A micrometre of difference across the width is hard to see in the
// perspective view. Read the open interval against millimetre ticks.
export function aperture(canvas:HTMLCanvasElement,gap:number){
  const {g,w,h}=context(canvas),open=slit(gap).span/width;
  const x=Math.max(24,(w-348)/2),r=w-x,y=h-(h<380?44:54),join=r-(r-x)*open;
  g.fillStyle="#061519e6";g.beginPath();g.roundRect(x-12,y-21,r-x+24,49,10);g.fill();
  const um=(d:number)=>Math.max(0,1000*d).toFixed(0)+" µm";
  text(g,x,y-4,um(gap-skew),gap>skew?aqua:gold);
  text(g,w/2,y-4,(100*open).toFixed(0)+"% open",paper,11,"center");
  text(g,r,y-4,um(gap+skew),gap>-skew?aqua:gold,11,"right");
  g.fillStyle=gold;g.fillRect(x,y+5,join-x,4);
  g.fillStyle=aqua;g.fillRect(join,y+5,r-join,4);
  for(let k=0;k<=width;k++){
    const u=x+(r-x)*k/width;
    rule(g,k%5?muted:paper,u,y+12,u,y+(k%5?15:19));
  }
  if(open>0&&open<1){
    g.fillStyle=paper;g.beginPath();g.arc(join,y+7,4,0,tau);g.fill();
  }
}

function valve(g:Pen,w:number,h:number,row:Float32Array,p:Trace,t:number,goldBody:boolean,mode:number){
  const travel=1000*row[321]!,tongue=-row[325]!,lay=row[326]!,gap=Math.max(0,travel);
  const contact=tongue>.001?"Tongue contact":lay>.001?"On the lay":"Open";
  const mouth=w*.37,tip=w*.26,table=w*.87,y=h*.34+(h<330?9:0),scale=Math.min(h/452,w/520);
  // Keep the vertical magnification fixed as the blade moves.
  const gain=Math.max(1,Math.min(12,Math.floor(.11*h*24/(.8*(table-tip)))));
  title(g,w,h,"Reed contact",contact,(h<360?"":"Longitudinal section  /  ")+"Gap enlarged "+gain+"×");
  const mx=gap*gain*(table-tip)/24;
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
  const d=(x:number)=>y+mx*deflection(clamp((table-x)/(table-tip)));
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
  const fs=w<430||h<325?9:11;
  text(g,tip,y-24*scale,gap.toFixed(3)+" mm",aqua,fs,"right");
  if(h>340)text(g,table-6,y-h*.18,"Bore →",aqua,fs,"right");
  text(g,lip+2,d(lip)+41*scale,"Lip",paper,fs,"center");
  text(g,tip-10,v+30*scale,"Tongue",paper,fs,"right");
  text(g,table,y+29*scale,goldBody?"Foil":"Cane",gold,fs,"right");
  const y0=h*.625+6,y1=h-30;
  const sample=clamp(Math.round(t*SR),p.first,p.first+p.rows-1);
  const lo=clamp(sample-288,p.first,p.first+p.rows-577);
  const x=(i:number)=>12+(w-24)*i/576;
  const marker=(a:number,b:number)=>{
    g.beginPath();g.arc(a,b,3.5,0,tau);g.fillStyle=paper;g.fill();
    g.strokeStyle="#08232b";g.lineWidth=1;g.stroke();
  };
  if(mode===1){
    // Phase portrait of the pressure difference acting on the same leaf.
    const delta=(i:number)=>read(p,1,i)-read(p,0,i);
    const X=(i:number)=>35+(w-70)*clamp((delta(i)+2000)/12000);
    const Y=(i:number)=>y1-(y1-y0)*clamp((read(p,3,i)+.0001)/.0009);
    text(g,12,y0-8,"Gap (mm)",gold,fs);
    text(g,w-12,y0-8,"Mouth − bore  "+(delta(sample)/1000).toFixed(2)+" kPa",aqua,fs,"right");
    for(let j=0;j<5;j++){
      const at=35+j*(w-70)/4;
      rule(g,grid,at,y0,at,y1);
      rule(g,grid,30,y0+(y1-y0)*j/4,w-30,y0+(y1-y0)*j/4);
    }
    const zero=35+(w-70)/6;
    rule(g,"#d0f3ef70",zero,y0,zero,y1);
    rule(g,"#efcca466",31,y1-(y1-y0)/9,w-31,y1-(y1-y0)/9);
    text(g,5,y0+4,"0.8",muted,9);
    text(g,5,y1-(y1-y0)/9+3,"0",muted,9);
    text(g,35,h-12,"−2",muted,fs);
    text(g,w-35,h-12,"+10",muted,fs,"right");
    text(g,w/2,h-12,"Pressure drop (kPa)",muted,fs,"center");
    // Each coloured stroke is half a millisecond. Dim the future.
    for(let j=0;j<576;j+=24){
      g.beginPath();
      g.lineWidth=1.45;g.strokeStyle=lo+j<sample?gold:aqua;
      g.globalAlpha=lo+j<sample ? .34+.66*clamp(1-(sample-lo-j)/384):.28;
      for(let i=lo+j;i<=lo+j+24;i++)g.lineTo(X(i),Y(i));
      g.stroke();
    }
    g.globalAlpha=1;marker(X(sample),Y(sample));return;
  }
  const contacts=mode===2;
  text(g,12,y0-8,contacts?"Tongue "+(tongue*1000).toFixed(0)+" mN":"Gap",gold,fs);
  text(g,w-12,y0-8,contacts?"Facing "+(lay*1000).toFixed(1)+" mN":"Jet "+(flow*1e6).toFixed(1)+" mL/s",aqua,fs,"right");
  for(let k=0;k<=4;k++)rule(g,grid,12,y0+(y1-y0)*k/4,w-12,y0+(y1-y0)*k/4);
  const series=contacts?[[7,gold,-.55],[8,aqua,.20]] as const:[[3,gold,.00076],[5,aqua,.00016]] as const;
  for(const [col,color,unit] of series){
    const Y=(i:number)=>y1-(y1-y0)*clamp(read(p,col,i)/unit,-.16,1);
    g.beginPath();g.lineWidth=1.4;g.strokeStyle=color;
    for(let i=0;i<=576;i++)g.lineTo(x(i),Y(lo+i));
    g.stroke();
    marker(x(sample-lo),Y(sample));
  }
  rule(g,"#f2eadaaa",x(sample-lo),y0,x(sample-lo),y1+5);
  text(g,12,h-7,contacts?"550 / 200 mN":"0.76 mm / 160 mL/s",muted,fs);
  text(g,w-12,h-7,"12 ms · #"+sample.toLocaleString(),paper,fs,"right");
}


const quantities=[
  {title:"Bore pressure",unit:"Pa",limit:3000,scale:1,places:0},
  {title:"Axial flow",unit:"mL/s",limit:500,scale:1e6,places:1},
  {title:"Acoustic power",unit:"mW",limit:250,scale:1000,places:1},
  {title:"Wall motion",unit:"nm",limit:2,scale:1e9,places:3},
];
// Nodal pressures straddle each of the 76 exported sections. Sample
// both on the same snapshot for the pressure × volume-flow estimate.
function measure(row:Float32Array,mode:number,values:Float32Array){
  const scale=quantities[mode]!.scale;
  for(let i=0;i<values.length;i++){
    const j=Math.min(i,75),q=row[166+j]!;
    const a=mode===0?row[89+i]!:mode===1?q:
      mode===2?q*(row[89+j]!+row[90+j]!)*.5:row[242+j]!;
    values[i]=scale*a;
  }
}
function magnitude(x:number,limit:number){
  return clamp(Math.log1p(Math.abs(x)*100/limit)/Math.log(101));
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
  const lighting=Array.from({length:32},(_,i)=>.34+.66*Math.abs(Math.sin(tau*i/32+.4)));
  return (values:Float32Array,active:boolean,mode:number)=>{
    if(mesh.visible!==active){
      mesh.visible=active;
      for(const o of [model.model.hardware,model.model.body,model.model.bill])o.visible=!active;
      model.refresh();
    }
    if(!active)return;
    const {limit}=quantities[mode]!;
    for(let i=0;i<=304;i++){
      const station=clamp(i/4-(mode ? .5 : 0),0,76);
      const k=Math.min(75,Math.floor(station)),f=station-k;
      const p=values[k]!*(1-f)+values[k+1]!*f;
      const z=magnitude(p,limit);
      pole.copy(zero).lerp(p<0?low:high,z).lerp(leaf,clamp((z-.8)*2));
      for(let j=0;j<32;j++){
        c.copy(pole).multiplyScalar(lighting[j]!);
        if(i%4===(mode?2:0))c.multiplyScalar(.81);
        shade.setXYZ(i*32+j,c.r,c.g,c.b);
      }
    }
    shade.needsUpdate=true;
  };
}

function arrow(g:Pen,x:number,y:number,u:number,v:number,px:number,color:string){
  const d=Math.hypot(u,v);
  if(d<.1||px<3)return;
  u/=d;v/=d;
  const a=x+px*u,b=y+px*v,h=Math.min(4,px*.39);
  g.strokeStyle=color;g.lineWidth=1.4;g.beginPath();g.moveTo(x,y);g.lineTo(a,b);
  g.lineTo(a-h*(u+.7*v),b-h*(v-.7*u));g.moveTo(a,b);
  g.lineTo(a-h*(u-.7*v),b-h*(v+.7*u));g.stroke();
}

const stations=Array.from({length:76},(_,i)=>{
  const s=(i+.5)*length/76,f=axis(s);
  return {f,edges:[f.point(0),f.point(Math.PI)]};
});
// Six milliseconds around the selected section. The centre point is
// the same sample shown in the 3D bore and in the reed contact view.
function history(g:Pen,x:number,y:number,width:number,page:Trace,mode:number,i:number,t:number){
  const at=clamp(Math.round(t*SR),0,samples-1);
  const {limit,scale}=quantities[mode]!;
  const ordinate=(frame:number)=>{
    const p=read(page,i,frame),q=mode===1||mode===2?read(page,77+i,frame):0;
    const a=scale*(mode===0?p:mode===1?q:
      mode===2?q*(p+read(page,i+1,frame))*.5:read(page,153+i,frame));
    return y-13*Math.sign(a)*magnitude(a,limit);
  };
  const cursor=x+width/2;
  rule(g,grid,x,y,x+width,y);
  rule(g,"#fff3beaa",cursor,y-15,cursor,y+15);
  g.strokeStyle=aqua;g.lineWidth=1.3;g.beginPath();
  for(let j=-144;j<=144;j++)if(at+j>=0&&at+j<samples)g.lineTo(cursor+width*j/288,ordinate(at+j));
  g.stroke();
  g.fillStyle=paper;g.beginPath();g.arc(cursor,ordinate(at),2.6,0,tau);g.fill();
}

function bore(g:Pen,w:number,h:number,r:Float32Array,model:Model,mode:number,values:Float32Array,
  live:boolean,station:HTMLInputElement,t:number,profile?:Trace|null){
  const {unit,title,limit,places}=quantities[mode]!;
  const x=w>485?12:5,small=w<430||h<340,fs=small?9:11;
  text(g,x,24,title,paper,Math.min(23,w*.045));
  const key=g.createLinearGradient(x,0,x+106,0);
  key.addColorStop(0,"#479fed");key.addColorStop(.5,"#285d5b");key.addColorStop(1,"#ffb04d");
  g.fillStyle=key;g.fillRect(x,34,106,4);
  const extent=mode?String(limit):"3";
  text(g,x,53,"−"+extent+"   0   +"+extent+" "+(mode?unit:"kPa"),muted,10);
  const plotH=small?31:49,base=h-plotH-19;
  const count=mode?76:77;
  if(station.max!==String(count-1))station.max=String(count-1);
  const index=station.valueAsNumber,u=(index+(mode ? .5 : 0))/76;
  const a=values[index]!,distance=(u*length).toFixed(1)+" mm";
  const reading=(Math.abs(a)<.5*10**-places?0:a).toFixed(places)+" "+unit;
  const label=distance+" · "+reading;
  station.setAttribute("aria-valuetext",label+(profile?" · 48 kHz":live?" · live":" · 8 ms snapshots"));
  station.setAttribute("aria-busy",String(profile===null));
  const width=small?Math.min(116,.39*w):152;
  g.fillStyle="#061418be";g.beginPath();g.roundRect(w-2*x-width,3,width+2*x,profile?58:26,6);g.fill();
  text(g,w-x,20,label,gold,fs,"right");
  if(profile)history(g,w-x-width,42,width,profile,mode,index,t);
  if(mode){
    g.save();g.shadowColor="#021c23";g.shadowBlur=2;
    let ax=-90,ay=-90;
    for(const [i,{f,edges}] of stations.entries()){
      const q=model.project(f.o),m=values[i]!,sign=Math.sign(m),n=magnitude(m,limit);
      if(q.y>base||q.y<8||q.z>1||Math.hypot(q.x-ax,q.y-ay)<(small?17:24)||n<.06)continue;
      ax=q.x;ay=q.y;
      const color=m>0?"#fff2ac":"#a7f5ff";
      if(mode===3){
        for(const edge of edges){
          const v=model.project(edge),dx=v.x-q.x,dy=v.y-q.y,d=Math.hypot(dx,dy);
          if(d<.1)continue;
          const len=(small?17:33)*n;
          const start=m<0?len/d:0;
          arrow(g,v.x+start*dx,v.y+start*dy,dx*sign,dy*sign,len,color);
        }
      }else{
        const p=model.project(f.o.clone().addScaledVector(f.t,5));
        arrow(g,q.x,q.y,(p.x-q.x)*sign,(p.y-q.y)*sign,(small?14:21)*n,color);
      }
    }
    g.restore();
  }
  // Keep the labels clear of each other even in the bow close-up.
  const used:number[][]=[[],[]];
  for(const id of [24,0,3,13,18,8,23]){
    const p=ports[id],s=p?.s??length,open=!p||r[id]!>.05,q=model.project(axis(s).o);
    if(q.z>1||q.x<2||q.x>w-2||q.y<8||q.y>base-6)continue;
    const left=q.x>w*.64||q.x>w*.36&&[0,8,13,18].includes(id);
    const side=left?-1:1,dy=left?10:-10,label=Math.min(small?66:88,w*.23);
    const end=clamp(q.x+Math.min(103,w*.145)*side,label,w-label);
    const y=clamp(q.y+dy,14,base-21),taken=used[left?0:1]!;
    g.fillStyle=open?aqua:gold;g.beginPath();g.arc(q.x,q.y,2.6,0,tau);g.fill();
    if(taken.some(t=>Math.abs(t-y)<(small?29:35))||Math.abs(end-q.x)<12||y<70)continue;
    taken.push(y);
    rule(g,"#cffbff88",q.x,q.y,end,y);
    const i=mode?Math.min(75,Math.floor(s*76/length)):Math.round(s*76/length);
    const v=values[i]!;
    const value=(Math.abs(v)<.5*10**-places?0:v).toFixed(places);
    text(g,end+4*side,y,p?.label??"Bell",open?aqua:gold,fs,left?"right":"left");
    text(g,end+4*side,y+fs+3,value+" "+unit,muted,fs,left?"right":"left");
  }
  // Ring on the drawn tube and the corresponding cursor on the
  // straightened length plot follow the same draggable pressure tap.
  const pos=model.project(axis(u*length).o);
  if(pos.z<=1&&pos.y>7&&pos.y<base-8){
    g.beginPath();g.arc(pos.x,pos.y,small?6:8,0,tau);
    g.strokeStyle="#031616";g.lineWidth=3;g.stroke();
    g.strokeStyle=paper;g.lineWidth=1.7;g.stroke();
  }
  const left=12,right=w-12,zero=base+plotH*.5;
  g.fillStyle="#061418c7";g.fillRect(left,base,right-left,plotH);
  rule(g,grid,left,zero,right,zero);
  let peak=0;
  for(let i=0;i<count;i++){
    const a=values[i]!;
    if(Math.abs(a)>Math.abs(peak))peak=a;
    const pos=left+(right-left)*(i+(mode ? .5 : 0))/76;
    const y=zero-Math.sign(a)*magnitude(a,limit)*plotH*.46;
    rule(g,a<0?"#6bc5ff":"#fcc281",pos,zero,pos,y);
    g.fillStyle=a<0?"#93d9ff":"#ffdfac";g.fillRect(pos-1,y-1,2,2);
  }
  const cx=left+u*(right-left);
  rule(g,paper,cx,base,cx,base+plotH);
  g.fillStyle=paper;g.beginPath();g.moveTo(cx-5,base-2);g.lineTo(cx+5,base-2);g.lineTo(cx,base+5);g.fill();
  text(g,left,h-5,"Reed",muted,fs);
  text(g,right,h-5,"Bell",muted,fs,"right");
  const time=live?"live":profile?"48 kHz · 6 ms":profile===null?"8 ms · loading":"8 ms";
  text(g,w/2,h-5,count+" pts · "+time+" · peak "+peak.toFixed(places)+" "+unit,paper,fs,"center");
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
  return function draw(g:Pen,W:number,H:number,t:number,p:Trace,mode:number){
    const live="sample" in p,n=live?25:26;
    const first=mode===2?24:mode===3?25:0;
    const end=mode===1?24:mode===2?25:n;
    // A separate, labelled colour scale reveals a much weaker source.
    // This has no connection to the receiver or either audio path.
    const unit=mode===3?1000:1;
    const index=live?p.first+p.rows-2:Math.min(SR*duration/3-1,Math.floor(t*16000));
    for(let j=first;j<end;j++){
      for(let q=0;q<127;q++){
        const value=read(p,j,index-q+1)-read(p,j,index-q-1);
        trace[127*j+q]=value*8000;
      }
    }
    for(let i=0;i<count;i++){
      let pressure=0;
      for(let j=first;j<end;j++){
        const k=26*i+j,m=127*j+delay[k]!,a=trace[m]!;
        pressure+=weight[k]!*(a+fraction[k]!*(trace[m+1]!-a));
      }
      const hot=pressure>0;
      const z=clamp(Math.log1p(Math.abs(pressure)*unit*10)/Math.log(21));
      img.data[4*i]=12+z*(hot?241:41);
      img.data[4*i+1]=27+z*(hot?156:164);
      img.data[4*i+2]=30+z*(hot?56:196);
      img.data[4*i+3]=255;
    }
    ctx.putImageData(img,0,0);
    const b=H<390?58:77;
    const d=Math.min(W-24,(H-b-28)*w/h),r=d/w,a=(W-d)*.5;
    const label=[n+" outlets","24 tone holes","Bell alone","Intake"][mode]!;
    const range=mode===3?"±2 mPa":"±2 Pa";
    title(g,W,H,"In the air",range,label+"  /  mid-plane  /  16 kHz");
    g.drawImage(grid,a,b,d,h*r);
    g.save();g.translate(a-left*r/step,b+top*r/step);g.scale(r/step,-r/step);
    g.beginPath();
    for(let i=0;i<=120;i++){
      const {o}=axis(i*length/120);g.lineTo(o.x,o.y);
    }
    g.lineWidth=1/r*step;g.strokeStyle="#fdf6e1aa";g.stroke();
    for(let j=first;j<end;j++){
      const q=sources[j]!;
      const size=Math.min(1,Math.abs(trace[127*j]!)*unit/.8);
      g.fillStyle=trace[127*j]!>0?"#ffce78":"#96eeff";
      g.beginPath();g.arc(q.x,q.y,(1.5+size*3)*step/r,0,tau);g.fill();
      if(j>=24){g.lineWidth=step/r;g.strokeStyle=paper;g.stroke();}
    }
    g.restore();
    rule(g,paper,a+10,b+h*r-16,a+10+r*500/step,b+h*r-16);
    text(g,a+10,b+h*r-23,"0.5 m",paper);
    text(g,a,b+h*r+20,"Rarefaction",aqua,d<210?9:11);
    text(g,a+d,b+h*r+20,"Compression",gold,d<210?9:11,"right");
  };
}

const bands=[
  [120,10000,150,300,600,1200,2400,4800,9600],
  [120,700,150,200,300,400,500,600],
  [620,2500,700,900,1200,1600,2000,2400],
  [2100,10000,2400,3200,4800,6400,9600],
] as const;
function spectrum(){
  const size=2048,stride=384,width=304,height=280;
  const lines=pressureLines(size,520,5*32768/32767);
  const sheet=document.createElement("canvas");sheet.width=width;sheet.height=height;
  const brush=sheet.getContext("2d")!,image=brush.createImageData(width,height);
  let source:AudioBuffer|Stream|undefined,band=-1;
  const colors=[[9,23,29],[17,49,62],[28,97,115],[80,180,161],[236,183,93],[255,241,196]];
  const palette=Array.from({length:256},(_,j)=>{
    const f=j/51,k=Math.min(4,Math.floor(f));
    return colors[k]!.map((a,i)=>a+(colors[k+1]![i]!-a)*(f-k));
  });
  const cache=new Map<number,Uint8ClampedArray>();
  return function draw(g:Pen,w:number,h:number,t:number,audio:AudioBuffer|Stream,mode:number,cursor:number|undefined){
    if(source!==audio||band!==mode){cache.clear();source=audio;band=mode;}
    const live="frame" in audio;
    const rate=live?SR:audio.sampleRate,y=live?audio.audio:audio.getChannelData(0),bin=rate/size;
    const baseFrame=live?audio.frame-y.length:0;
    const mid=live?Math.floor((audio.frame-size/2)/stride):Math.round(t*rate/stride);
    const first=mid-(live?width-1:width/2);
    const col=(n:number)=>lines(y,n-size/2-baseFrame);
    const [low,high,...ticks]=bands[mode]!;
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
    const s=col(live?audio.frame-size/2:Math.round(t*rate));
    const peak=peakFrequency(s,bin,Math.ceil(low/bin),Math.floor(high/bin),.0004);
    const pick=cursor===undefined?peak:freq(cursor);
    const value=pick?sample(s,pick):0;
    const legend=cursor===undefined?"Peak":"Probe";
    const sub=(live&&!audio.stereo?"Direct":"Left mic")+"  /  "+legend+"  /  "+(value*1000).toFixed(2)+" mPa";
    title(g,w,h,"Spectrum",pick?pick.toFixed(1)+" Hz":"Rest",sub);
    const x=48,ww=w-64,base=h*.68,top=h<390?63:80,hh=base-top;
    g.drawImage(sheet,x,top,ww,hh);
    let prev=Infinity;
    for(const f of ticks){
      const y=base-hh*Math.log(f/low)/Math.log(high/low);
      if(prev-y<12)continue;
      prev=y;
      text(g,x-6,y+3,f>=1000?(f/1000)+"k":String(f),muted,10,"right");rule(g,grid,x,y,x+ww,y);
    }
    const marker=x+ww*(live?1:.5);
    rule(g,"#fff8d9ab",marker,top,marker,base);
    text(g,x,base+20,"−"+((mid-first)*stride/rate).toFixed(2)+" s");
    text(g,marker,base+20,"Now",gold,11,live?"right":"center");
    if(!live)text(g,x+ww,base+20,"Future",muted,11,"right");
    g.beginPath();
    const y0=h-23,y1=base+(h<340?26:34);
    for(let i=0;i<ww;i++){
      const db=clamp(1+Math.log10(1e-7+sample(s,freq(i/ww)))/4);
      g.lineTo(x+i,y0-db*(y0-y1));
    }
    g.strokeStyle=gold;g.lineWidth=1.35;g.stroke();
    text(g,x-7,y1+4,"1 Pa",muted,10,"right");text(g,x-7,y0,"−80 dB",muted,10,"right");
    const hz=(f:number)=>f>=1000?(f/1000)+" kHz":f+" Hz";
    text(g,x,h-5,hz(low),muted,10);text(g,x+ww,h-5,hz(high),muted,10,"right");
    if(pick){
      const v=clamp(Math.log(pick/low)/Math.log(high/low)),cx=x+ww*v;
      const cy=y0-clamp(1+Math.log10(1e-7+value)/4)*(y0-y1);
      g.fillStyle=paper;g.beginPath();g.arc(cx,cy,3.5,0,tau);g.fill();
      if(cursor!==undefined){
        rule(g,"#adffe8bf",cx,y1,cx,y0);
        rule(g,"#adffe8bf",x,base-v*hh,x+ww,base-v*hh);
      }
    }
  };
}

export function fields(model:Model,canvas:HTMLCanvasElement,wake:()=>void){
  const color=column(model);
  const layers=document.getElementById("layers")!;
  const selector=document.getElementById("meter") as HTMLSelectElement;
  const variable=document.getElementById("variable")!;
  const wall=selector.options[3]!;
  const station=document.getElementById("station") as HTMLInputElement;
  station.oninput=wake;
  const values=new Float32Array(77);
  const active={portrait:0,player:0,reed:0,bore:0,air:0,spectrum:0};
  let cursor:number|undefined;
  selector.onchange=wake;
  function probe(e:PointerEvent){
    const box=canvas.getBoundingClientRect();
    const x=e.clientX-box.x,y=e.clientY-box.y;
    const top=box.height<390?63:80,bottom=box.height*.68;
    if(x<48||x>box.width-16||y<top)cursor=undefined;
    else cursor=clamp(y>bottom?(x-48)/(box.width-64):(bottom-y)/(bottom-top));
    wake();
  }
  canvas.onpointerdown=e=>{
    if(e.isPrimary){canvas.setPointerCapture(e.pointerId);probe(e);}
  };
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))probe(e);};
  function controls(view:View,live:boolean){
    wall.disabled=live;
    if(live&&wall.selected)selector.selectedIndex=0;
    variable.hidden=station.hidden=view!=="bore";
    const labels=view==="reed"?["Gap & jet","Pressure loop","Contact"]:
      view==="air"?["All outlets","Holes","Bell",...(live?[]:["Breath"])]:
      view==="spectrum"?["Full","Low","Middle","High"]:[];
    layers.hidden=!labels.length;
    cursor=undefined;
    if(active[view]>=labels.length)active[view]=0;
    layers.replaceChildren(...labels.map((label,i)=>{
      const button=document.createElement("button");
      button.textContent=label;
      button.setAttribute("aria-pressed",String(active[view]===i));
      button.onclick=()=>{
        active[view]=i;cursor=undefined;
        for(const b of layers.children)b.setAttribute("aria-pressed",String(b===button));
        wake();
      };
      return button;
    }));
  }
  let panel:ReturnType<typeof spectrum>|undefined,plot:ReturnType<typeof radiation>|undefined;
  let last="";
  function prepare(view:View,row:Float32Array,live:boolean){
    const planes=view==="reed"||view==="air"||view==="spectrum";
    const id=view+String(live);
    if(last!==id){
      document.querySelector("main")!.dataset.view=view;
      model.model.group.visible=!planes;
      controls(view,live);
      model.refresh();last=id;
    }
    if(view==="bore")measure(row,selector.selectedIndex,values);
    color(values,view==="bore",selector.selectedIndex);
  }
  function draw(view:View,row:Float32Array,t:number,data:Take|Stream,tip?:Trace,air?:Trace,
    buffer?:AudioBuffer,profile?:Trace|null){
    if(view==="portrait"||view==="player")return;
    const {g,w,h}=context(canvas);
    if(view==="reed"){
      if(tip)valve(g,w,h,row,tip,t,("kind" in data?data.kind:data.manifest.kind)==="gold",active.reed);
      else text(g,w/2,h/2,"Loading reed samples…",muted,11,"center");
    }
    if(view==="bore")bore(g,w,h,row,model,selector.selectedIndex,values,"kind" in data,station,t,profile);
    if(view==="spectrum"&&("kind" in data||buffer))
      (panel??=spectrum())(g,w,h,t,"kind" in data?data:buffer!,active.spectrum,cursor);
    if(view==="air"){
      if(air)(plot??=radiation())(g,w,h,t,air,active.air);
      else text(g,w/2,h/2,"Loading outlet flows…",muted,11,"center");
    }
  }
  function hint(){
    return [
      "Drag along the strip to move the probe. Blue marks rarefaction, amber compression.",
      "The arrows follow the air. Amber flows toward the bell.",
      "Pressure × flow. Blue carries energy back toward the reed.",
      "Radial motion in nanometres. Amber points outwards.",
    ][selector.selectedIndex]!;
  }
  return {prepare,draw,hint,active};
}
