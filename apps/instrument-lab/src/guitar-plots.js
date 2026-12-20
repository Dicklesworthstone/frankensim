// Read-only instruments. A trace and its cursor use the same sample clock
// as the sound. A missing page is a gap, never a zero in a measured line.
import {RATE} from "./guitar-engine.js";
const amber="#ffca80",teal="#8ddccc",ink="#111917",paper="#efe6d1",faint="#92a39a";
const {PI,cos,sin,abs,min,max,log10}=Math;
const mono='"JetBrains Mono",monospace';
const $=s=>document.getElementById(s);

function panel(canvas){
  const c=canvas.getContext("2d");
  const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(2.25,devicePixelRatio||1);
  if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){
    canvas.width=Math.round(w*r);canvas.height=Math.round(h*r);
  }
  c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);
  c.font="11px "+mono;c.lineCap="round";c.lineJoin="round";c.textBaseline="middle";
  return [c,w,h];
}
function line(c,x,y,endX,endY,color,width=1){
  c.beginPath();c.lineWidth=width;c.strokeStyle=color;
  c.moveTo(x,y);c.lineTo(endX,endY);c.stroke();
}
function print(c,t,x,y,color=faint,align="left"){
  c.fillStyle=color;c.textAlign=align;c.fillText(t,x,y);
}
function path(c,n,point,colour,width=1.4) {
  c.beginPath();let pen=false;
  for(let i=0;i<=n;i++){
    const [x,y]=point(i);
    if(!Number.isFinite(y)||!Number.isFinite(x)){pen=false;continue;}
    if(pen)c.lineTo(x,y);else c.moveTo(x,y);
    pen=true;
  }
  c.strokeStyle=colour;c.lineWidth=width;c.stroke();
}

export function score(canvas,{events,samples,bars,tuning}){
  const [c,w,h]=panel(canvas);
  const X=t=>w*t/samples;
  for(const [start,part,j] of bars){
    if(j!==1)continue;
    const x=X(start);
    line(c,x,1,x,h-1,"#ffffff36");
    c.font="10px "+mono;print(c,part,x+4,6,teal);
  }
  for(const [t,s,f,e,,,,slur] of events){
    const y=h-5-(tuning[s]+f-38)*(h-18)/39;
    line(c,X(t),y,max(X(t)+.5,X(e)),y,s<3?"#98d9cc88":slur?"#e9b67570":"#f9cc8fb5",1.5);
  }
}

function release(canvas,d){
  const [c,w,h]=panel(canvas);
  const k=22+10*d.s;
  // In the rotated coordinate frame of the nail, normal travel is down.
  // Positive slip advances toward its free edge. All lengths below in mm.
  const e=d.hands[d.s], age=d.t-e[0]+550;
  const angle=e[6]===0?.68:-.90;
  const v=1000*(cos(angle)*d.row[k]+sin(angle)*d.row[k+1]);
  const y=1000*(cos(angle)*d.row[k+1]-sin(angle)*d.row[k]);
  const contact=d.row[k+2],bend=d.row[k+4]*1000,edge=d.row[k+3]*1000;
  const touching=contact>0;
  const departed=d.row[k+9]===1;
  const atNail=!e[7]&&age>=0&&age<750&&(touching||departed||edge!==0);
  const scale=min((w-74)/12.5,(h-115)/4.6);
  const x0=(w-9*scale)/2-0.33*scale, base=h*.44;
  const X=mm=>x0+scale*mm, Y=mm=>base+scale*mm;
  for(let i=0;i<=9;i++){
    const x=X(i);
    line(c,x,Y(-1.05),x,Y(2.27),"#deebcd12");
    if(!(i%3)){print(c,i===9?"9 mm":""+i,x,Y(-1.05)-10,faint,"center");}
  }
  for(let i=-1;i<=2;i++)line(c,X(-.25),Y(i),X(9.4),Y(i),"#deebcd14");
  line(c,X(0),Y(0),X(10),Y(0),"#e3dec044");
  if(atNail){
    const x=8+y+3*max(0,age/600-.64);
    const travel=e[4]*(1-cos(PI*min(1,age/600)))/2;
    const deflection=z=>z<=x ?
      bend*z*z*(3*x-z)/(2*x*x*x) : bend*(1+1.5*(z-x)/x);
    const nail=z=>{
      // First-order inextensibility of the beam, accounting for
      // the lost projected length from the small-slope elastica.
      const b=min(1,z/x);
      const shortening=1.125*bend*bend/x*(4*b**3/3-b**4+b**5/5)+max(z-x,0)*1.125*(bend/x)**2;
      return [X(z-shortening),Y(travel-deflection(z)-.275)];
    };
    path(c,112,i=>nail(9*i/112),"#b89674",.55*scale);
    path(c,112,i=>nail(9*i/112),"#fae4be",.44*scale);
    const end=nail(9);
    line(c,end[0],end[1]-.36*scale,end[0],end[1]+.34*scale,amber,1.6);
    c.fillStyle="#b9956b";c.fillRect(x0-.43*scale,Y(travel-.86),.42*scale,.99*scale);
    const radius=500*d.card.wires[d.s][7]*scale;
    const centerX=X(x),centerY=Y(v)+radius;
    c.fillStyle=departed?amber:teal;
    c.beginPath();c.arc(centerX,centerY,radius,0,PI*2);c.fill();
    if(touching){
      const reach=min(contact*scale*1.4,h*.15);
      const y1=centerY+radius+4;
      line(c,centerX,y1,centerX,y1+reach,teal,2);
      for(const dir of [-1,1])line(c,centerX,y1+reach,centerX+dir*4,y1+reach-5,teal,2);
    }
    print(c,"Bend "+bend.toFixed(3)+" mm",18,h-47,paper);
    print(c,"Edge "+(edge>=0?"+":"")+edge.toFixed(4)+" mm",w-18,h-47,teal,"right");
  } else {
    c.font="15px "+mono;
    print(c,e[7]?"Left-hand slur":"String in free flight",w*.5,h*.49,teal,"center");
    c.font="11px "+mono;
    if(!d.manual)print(c,"Catch a release to see contact",w*.5,h*.49+26,faint,"center");
  }
  print(c,departed?"EDGE CLEARED":touching?"IN CONTACT":atNail?"APPROACH":"FREE",18,48,departed?amber:teal);
}

// Hann-window spectrum on the selected acoustic channel. Pressure
// amplitudes relative to 1 Pa. No values feed back into the sound.
const bins=4096;
const real=new Float64Array(bins),imag=new Float64Array(bins),windowFn=real.map((_,i)=>.5-.5*cos(i*2*PI/bins));
function transform(at,t,ear){
  imag.fill(0);
  for(let i=0;i<bins;i++){
    const p=at(t-bins+1+i,ear);
    if(!Number.isFinite(p))return false;
    real[i]=p*windowFn[i];
  }
  let j=0;
  for(let i=1;i<bins;i++){
    let bit=bins>>1;
    for(;j&bit;bit>>=1)j^=bit;
    j^=bit;
    if(i<j)[real[j],real[i]]=[real[i],real[j]];
  }
  for(let step=1;step<bins;step*=2){
    for(let k=0;k<step;k++){
      const c=cos(PI*k/step),s=-sin(PI*k/step);
      for(let i=k;i<bins;i+=step*2){
        const j=i+step;
        const x=real[j]*c-imag[j]*s,y=real[j]*s+imag[j]*c;
        real[j]=real[i]-x;imag[j]=imag[i]-y;
        real[i]+=x;imag[i]+=y;
      }
    }
  }
  return true;
}
function spectrum(canvas,d){
  const [c,w,h]=panel(canvas);
  const x=f=>44+(w-66)*Math.log(f/40)/Math.log(150);
  const y=db=>h-55-(h-124)*(1+db/100);
  const power=i=>20*log10(max(1e-12,Math.hypot(real[i],imag[i])*4/bins));
  for(const f of [50,100,200,500,1000,2000,5000]){
    line(c,x(f),y(0),x(f),y(-100),"#fffedf1c");
    print(c,f>=1e3?f/1e3+"k":String(f),x(f),y(-100)+16,faint,"center");
  }
  for(let db=-100;db<=0;db+=20){
    print(c,db,34,y(db),faint,"right");
    line(c,44,y(db),w-21,y(db),"#fffedf22");
  }
  const ready=transform(d.at,d.t,d.ear);
  if(!ready){print(c,"Gathering 85 ms of pressure…",w/2,h/2,teal,"center");return;}
  const peaks=[];
  const X=i=>x(i*RATE/bins);
  const Y=i=>y(max(-100,power(i)));
  const last=Math.floor(6000*bins/RATE);
  const gradient=c.createLinearGradient(0,y(0),0,y(-100));
  gradient.addColorStop(0,"#ffbd698c");gradient.addColorStop(1,"#52bdb709");
  path(c,last-4,i=>[X(i+4),Y(i+4)],amber);
  c.lineTo(X(last),y(-100));c.lineTo(X(4),y(-100));c.fillStyle=gradient;c.fill();
  for(let i=4;i<last;i++){
    if(power(i)>-75&&power(i)>power(i-1)&&power(i)>power(i+1))peaks.push(i);
  }
  const placed=[];
  for(const i of peaks.sort((a,b)=>power(b)-power(a))){
    if(placed.some(j=>abs(X(j)-X(i))<53))continue;
    placed.push(i);
    print(c,Math.round(i*RATE/bins)+" Hz",max(69,min(w-38,X(i))),Y(i)-14,teal,"center");
    if(placed.length===5)break;
  }
}

export function probes(d){
  const [c,w,h]=panel($("trace"));
  const k=22+d.s*10,mid=h/2;
  const label=(name,val,axis,last)=>{
    $("quantity").textContent=name;$("value").textContent=val;
    $("axis").textContent=axis;$("end").textContent=last;
  };
  if(d.view==="whole"){
    for(let i=0;i<6;i++){
      const energy=d.row[22+i*10+7]*1e6;
      const x=(i+.5)*w/6;
      c.fillStyle=i===d.s?amber:teal;
      const height=min(h-20,Math.log1p(energy)/Math.log(1001)*(h-20));
      c.fillRect(x-w/18,h-height-19,w/9,height);
      print(c,String(6-i),x,h-9,i===d.s?amber:faint,"center");
    }
    label("String energy",(d.row[k+7]*1e6).toFixed(2)+" µJ","Bass · log(1 + µJ)","Treble");
    return;
  }
  if(d.view==="modes"){
    let peak=0;
    const values=d.card.modes.slice(0,16).map(([w],i)=>abs(w*d.row[6+i])**2/2);
    for(const f of values)peak=max(peak,f);
    for(let i=0;i<16;i++){
      const height=peak>0?Math.sqrt(values[i]/peak)*(h-24):0;
      c.fillStyle=d.mode===i?amber:teal;
      c.fillRect(i*w/16+2,h-20-height,w/16-4,height);
      print(c,i+1,(i+.5)*w/16,h-9,d.mode===i?amber:faint,"center");
    }
    label("Potential energy",(1e6*values[d.mode]).toFixed(3)+" µJ","√E · relative","Mode");
    return;
  }
  let first,last,ch,format,name,axis,other;
  if(d.view==="release"){
    release($("plot"),d);
    ch=k+2;name="Nail force";format=p=>p.toFixed(4)+" N";
    first=d.manual?d.t-960:d.hands[d.s][0]-580;
    last=d.manual?d.t:first+960;axis="20 ms window";
  } else if(d.view==="plate"||d.view==="inside"){
    first=d.t-960;last=d.t;
    if(d.view==="plate"){
      name="Power to saddle";ch=k+8;format=p=>(1000*p).toFixed(2)+" mW";axis="−20 ms · signed";
    } else {
      name="Bridge load";ch=k+5;other=k+6;format=p=>p.toFixed(3)+" N";axis="Normal / lateral";
    }
  } else if(d.view==="air"){
    name="Cavity pressure";ch=3;format=p=>p.toFixed(3)+" Pa";axis="Air speed at hole";
    first=d.t-1440;last=d.t;
    label(name,format(d.row[ch]),axis,d.row[4].toFixed(3)+" m/s");
    line(c,w/2,0,w/2,h,"#ffffff30");line(c,0,mid,w,mid,"#ffffff30");
    path(c,720,i=>{
      const t=first+i*2;
      return [w/2+w*.45*Math.tanh(d.at(t,4)*3),mid-h*.45*Math.tanh(d.at(t,3)/6)];
    },teal);
    return;
  } else {
    spectrum($("plot"),d);
    first=d.t-720;last=d.t;name="At listener";ch=d.ear;
    format=p=>p.toFixed(4)+" Pa";axis="−15 ms";
  }
  let maxAbs=.0001;
  for(let i=first;i<=last;i++){
    const p=d.at(i,ch);
    if(Number.isFinite(p))maxAbs=max(maxAbs,abs(p));
    if(other)maxAbs=max(maxAbs,abs(d.at(i,other))||0);
  }
  const X=t=>w*(t-first)/(last-first), Y=p=>mid-.44*h*p/maxAbs;
  line(c,0,mid,w,mid,"#ffffff38");
  if(other)path(c,last-first,i=>[X(i+first),Y(d.at(i+first,other))],teal);
  path(c,last-first,i=>[X(i+first),Y(d.at(i+first,ch))],amber);
  if(d.t>=first&&d.t<=last)line(c,X(d.t),0,X(d.t),h,paper,1.6);
  label(name,format(d.row[ch]),axis,"±"+format(maxAbs));
}
