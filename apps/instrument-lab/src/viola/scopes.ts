import {brush} from "./score";
import {clamp,colors,names,positions,type Archive,type Frame} from "./replay";

export const edge=(code:number)=>["air","stick","slip"][code&3]??"—";
const gold="#ffbf70",ink="#f7efdc",faint="#98b0b3",rule="#33484a",teal="#68dfc6",violet="#bfa6ff";
function panel(canvas:HTMLCanvasElement){
  const {c,w,h}=brush(canvas);
  const small=w<550;
  function text(x:number,y:number,s:string,color=faint,size=small?10:12,side:CanvasTextAlign="left"){
    c.fillStyle=color;c.textAlign=side;
    c.font=size+'px "JetBrains Mono",monospace';c.fillText(s,x,y);
  }
  function line(x1:number,y1:number,x2:number,y2:number,color=rule,width=1){
    c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.strokeStyle=color;c.lineWidth=width;c.stroke();
  }
  function draw(x:number,y:number,width:number,height:number,n:number,
                at:(i:number)=>number|undefined,color:string,weight=1.35){
    c.save();
    c.beginPath();c.rect(x,y,width,height);c.clip();
    c.lineWidth=weight;c.strokeStyle=color;c.beginPath();
    let pen=false;
    for(let i=0;i<n;i++){
      const a=at(i);
      if(a===undefined){pen=false;continue}
      const u=x+width*i/(n-1),v=y+height*(.5-a*.5);
      if(pen)c.lineTo(u,v);else c.moveTo(u,v);
      pen=true;
    }
    c.stroke();c.restore();
  }
  return {c,w,h,small,text,line,draw};
}
export function scope(canvas:HTMLCanvasElement,store:Archive,sample:number,span:number){
  const {take:m}=store,{c,w,h,text,line,draw,small}=panel(canvas);
  const tr=store.trace(sample);
  if(!tr)return;
  const a=Math.round(span*.001*m.rate),start=sample-Math.floor(a/2);
  const width=w-44,x=22,mid=h*.28;
  const byte=tr.code(sample),k=(byte>>4)-1;
  text(x,26,"BOW CONTACT",ink);
  text(w-104,26,k<0?"Lifted":names(m)[k]+" · "+edge(byte)+" / "+edge(byte>>2),gold,small?10:14,"right");
  const bar=(top:number,low:boolean)=>{
    for(let i=0,j=0;i<a;i=j){
      const tag=store.trace(start+i)?.code(start+i)??0;
      const state=(low?tag:tag>>2)&3;
      j=i+1;
      while(j<a&&(store.trace(start+j)?.code(start+j)??0)===tag)j++;
      c.fillStyle=state===1?teal:state===2?gold:"#233335";
      c.fillRect(x+width*i/a,top,width*(j-i)/a+.35,12);
    }
  };
  text(x,50,"Bridge edge",teal);bar(57,true);
  text(x,88,"Fingerboard edge",gold);bar(94,false);
  const upper=Math.max(140,mid),lane=(h-upper-40)/3;
  const list=[
    {name:"Sliding speed",units:"m/s",ids:[2,3],min:.1},
    {name:"Traction",units:"N",ids:[0],min:.1},
    {name:"Normal load",units:"N",ids:[13,14,15,16],min:.3}
  ];
  const n=Math.floor(a/m.step)+1;
  list.forEach(({ids,name,units,min},j)=>{
    const y=upper+j*lane,begin=start-start%m.step;
    let peak=min;
    for(const channel of ids)for(let i=0;i<n;i++){
      const at=begin+i*m.step;
      peak=Math.max(peak,Math.abs(store.trace(at)?.at(at,channel)??0));
    }
    text(x,y,name,ink);text(w-x,y,"±"+peak.toFixed(2)+" "+units,faint,11,"right");
    line(x,y+lane*.45,w-x,y+lane*.45);
    ids.forEach((channel,i)=>draw(x,y+4,width,lane*.9-8,n,index=>{
      const at=begin+index*m.step;
      const v=store.trace(at)?.at(at,channel);
      return v===undefined?undefined:v/peak;
    },j===2?colors[i]!:j===1?violet:i?gold:teal));
  });
  line(w/2,40,w/2,h-28,"#fff9dd99");
  text(x,h-13,"−"+span/2+" ms");
  text(w-x,h-13,"+"+span/2+" ms",faint,11,"right");
  text(w/2,h-13,"#"+sample,ink,11,"center");
}

export function hall(canvas:HTMLCanvasElement,store:Archive,frame:Frame,seat:number,ear:(n:number)=>void){
  const {take:m}=store,{c,w,h,text,line,draw,small}=panel(canvas);
  const {room:[width,depth,height],platform,source,seats}=m.room;
  const k=Math.min((w*(small?.49:.47)-12)/width,(h-105)/depth);
  const x=(w*.5-width*k)/2,y=(h-depth*k)/2;
  const u=(a:number)=>x+k*a,v=(b:number)=>y+k*b;
  c.fillStyle="#132527";c.fillRect(x,y,k*width,k*depth);
  c.lineWidth=1.4;c.strokeStyle="#485f62";c.strokeRect(x,y,k*width,k*depth);
  c.fillStyle="#90613770";
  c.fillRect(u(platform[0]),v(platform[2]),k*(platform[1]-platform[0]),k*(platform[3]-platform[2]));
  for(let d=7;d<30;d+=1.25){
    const inset=d>20?1:2;
    line(u(inset),v(d),u(width*.46),v(d),"#6f878033",2);
    line(u(width*.54),v(d),u(width-inset),v(d),"#6f878033",2);
  }
  text(x,y-20,"MECHANICS HALL",ink);
  const p=u(source[0]),q=v(source[1]);
  c.beginPath();c.arc(p,q,5,0,Math.PI*2);c.fillStyle=gold;c.fill();
  const targets=seats.slice(0,m.mics.length).map(([a,b,z],i)=>{
    const px=u(a),py=v(b);
    const color=i===seat?teal:"#b4b6c9";
    line(p,q,px,py,i===seat?"#87f4e1af":"#6b838649");
    c.beginPath();c.arc(px,py,i===seat?6:4,0,Math.PI*2);c.fillStyle=color;c.fill();
    c.beginPath();c.arc(px,py,10,0,Math.PI*2);c.strokeStyle=color;c.stroke();
    text(px,py+24,["Pair","Stalls","Gallery"][i]!,color,11,"center");
    return {px,py,z};
  });
  text(x,v(depth)+24,[width,depth,height].map(n=>n.toFixed(1)).join("×")+" m",faint,small?9:11);
  const mx=w*.538,right=w*.449-14;
  const row=frame.row,sample=Math.round(frame.ms*m.rate/1000);
  text(mx,y-20,"PRESSURE  /  50 ms",ink);
  const lane=depth*k/3;
  for(const [i,{z}] of targets.entries()){
    const py=y+lane*i,channel=i===0?0:i+1;
    const color=i===seat?teal:"#c3cbea";
    text(mx,py+16,positions[i]!,color,small?10:13);
    const rms=row[20+channel]!;
    text(mx,py+35,(1000*rms).toFixed(2)+" mPa  ·  "+z.toFixed(1)+" m ↑",faint,small?9:11);
    line(mx,py+21+lane*.5,mx+right,py+21+lane*.5);
    draw(mx,py+40,right,lane-42,300,j=>{
      const t=sample+(j-150)*m.step;
      const val=store.trace(t)?.at(t,17+channel);
      return val===undefined?undefined:Math.asinh(val/.003)/5;
    },color,1.1);
  }
  text(mx,v(depth)+24,small?"Tap to listen":"Select a seat to listen",gold);
  canvas.onclick=e=>{
    const r=canvas.getBoundingClientRect(),a=e.clientX-r.left,b=e.clientY-r.top;
    const index=targets.findIndex(({px,py})=>Math.hypot(a-px,b-py)<26);
    if(index>=0)ear(index);
    else if(a>mx&&b>=y&&b<y+lane*targets.length)ear(Math.floor((b-y)/lane));
  };
}

const palette=[[7,18,25],[18,48,64],[34,99,107],[92,201,168],[248,201,112],[254,244,212]];
const paint=Array.from({length:256},(_,j)=>{
  const z=clamp(j/150,0,.999)*(palette.length-1),a=Math.floor(z);
  return palette[a]!.map((x,i)=>Math.round(x+(palette[a+1]![i]!-x)*(z-a)));
});
export function sonogram(){
  const cache=document.createElement("canvas");
  cache.width=301;cache.height=310;
  const plot=cache.getContext("2d")!,pixels=plot.createImageData(cache.width,cache.height);
  let last=-1,oldSeat=-1,oldTake:Archive|undefined,got=0,oldBand=0;
  return function spectrum(canvas:HTMLCanvasElement,store:Archive,t:number,seat:number,max:number){
    const {c,w,h,text,line,small}=panel(canvas),frame=Math.floor(t*50);
    const bin=store.take.rate/8192;
    const sx=small?40:54,ex=w-20,sy=49,ey=h*.68;
    const width=ex-sx,height=ey-sy;
    const low=90,log=Math.log2(max/low);
    const b=(f:number)=>Math.log2(f/low)/log;
    const band=(v:number)=>Math.round(low*2**(log*v)/bin);
    const bins=Array.from({length:301},(_,i)=>store.spectrum((frame+i-150)/50,seat));
    const count=bins.filter(Boolean).length;
    if(frame!==last||oldSeat!==seat||oldTake!==store||count!==got||oldBand!==max){
      let k=0;
      for(let j=0;j<cache.height;j++){
        const a=band(1-(j+1)/cache.height),z=Math.max(a+1,band(1-j/cache.height));
        for(const slice of bins){
          let value=0;
          if(slice)for(let i=a;i<z;i++)value=Math.max(value,slice[i]??0);
          const p=paint[value]!;
          pixels.data[k++]=p[0]!;pixels.data[k++]=p[1]!;pixels.data[k++]=p[2]!;pixels.data[k++]=255;
        }
      }
      plot.putImageData(pixels,0,0);last=frame;oldSeat=seat;oldTake=store;got=count;oldBand=max;
    }
    text(sx,28,small?"SPECTRUM":"SPECTRUM   /   6 SECONDS",ink);
    if(w>340)text(ex-102,28,"Hann · 85.3 ms",faint,small?10:12,"right");
    c.drawImage(cache,sx,sy,width,height);
    for(const f of [100,200,400,800,1600,3200,6400,10000])if(f<max){
      const y=ey-height*b(f);
      line(sx,y,ex,y,"#dffffc17");text(sx-6,y+4,String(f),faint,10,"right");
    }
    line(sx+width/2,sy-3,sx+width/2,ey+3,"#fff");
    text(sx,ey+17,"−3 s");text(ex,ey+17,"+3 s",faint,10,"right");
    text(sx+width/2,ey+17,"Now",gold,11,"center");
    const current=bins[150];
    if(!current)return;
    const base=h-26,top=ey+32,range=base-top;
    for(let j=0;j<=2;j++){
      const y=base-j*range/2;
      text(sx-6,y+3,String(40*j),faint,10,"right");line(sx,y,ex,y);
    }
    c.fillStyle="#f5b46e";
    for(let i=1;i<Math.min(max/bin,1024);i++){
      const amp=current[i]!/160;
      c.fillRect(sx+width*i*bin/max,base,Math.max(1,width*bin/max-.4),-range*amp);
    }
    text(sx,base+17,"dB re 20 µPa");text(ex,base+17,max+" Hz",faint,11,"right");
  };
}
