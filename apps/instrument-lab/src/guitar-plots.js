// Read-only instruments. A trace and its cursor use the same sample clock
// as the sound. A missing page is a gap, never a zero in a measured line.
import {RATE,FINGERS,TIP,SURFACE,PIN,LEAD,STOP,COVER,HARMONICS,STUDIO,HALL,stringName,order} from "./guitar-engine.js";
import {spanAt} from "./guitar-posture.js";
import {portWork} from "./plateMotion.ts";
const amber="#ffca80",teal="#8ddccc",ink="#111917",paper="#efe6d1",faint="#92a39a";
const {PI,cos,sin,abs,min,max,log10}=Math;
const mono='"JetBrains Mono",monospace';
const $=s=>document.getElementById(s);

// Measurements made after the browser lays out a score stay valid
// until the next resize. Reading clientWidth between note and force
// updates would synchronously lay out the whole page several times.
const sizes=new WeakMap();
export function watchPlots(redraw){
  const observer=new ResizeObserver(entries=>{
    for(const {target,contentRect:r} of entries){
      if(r.width&&r.height)sizes.set(target,[Math.round(r.width),Math.round(r.height)]);
      else sizes.delete(target);
    }
    redraw();
  });
  for(const canvas of document.querySelectorAll("#staff,#trace,#plot,#studies canvas"))observer.observe(canvas);
}
function panel(canvas){
  const c=canvas.getContext("2d");
  const [w,h]=sizes.get(canvas)??[canvas.clientWidth,canvas.clientHeight];
  const r=Math.min(2.25,devicePixelRatio||1);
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
    const y=h-5-(tuning[s]+f-36)*(h-18)/41;
    line(c,X(t),y,max(X(t)+.5,X(e)),y,s>=6?teal:s<3?"#98d9cc88":slur?"#e9b67570":"#f9cc8fb5",1.5);
  }
}

// The score clock is the horizontal axis. Holds are the written
// durations. The separate energy readout shows what actually rings.
export function tablature(canvas,player,t,s,open,first,chosen=-1){
  const [c,w,h]=panel(canvas),n=player.tuning.length;
  const spacing=h/n,start=30,cursor=start+.28*(w-start);
  const left=cursor-start,right=w-cursor,step=max(210,(w-start)/1.12)/RATE;
  const X=time=>cursor+(time-t)*step;
  const Y=wire=>(stringName(wire)-.5)*spacing;
  c.font="10px "+mono;
  for(let i=0;i<n;i++){
    const y=Y(i);
    print(c,open[i],0,y,i===s?amber:faint);
    line(c,start,y,w,y,i===s?"#ffca805e":i>=6?"#defee91c":"#defee934");
  }
  c.save();
  c.beginPath();c.rect(start,0,w-start,h);c.clip();
  for(const [when] of player.bars)if(X(when)>=start&&X(when)<w)
    line(c,X(when),0,X(when),h,"#e9c79355");
  line(c,cursor,0,cursor,h,paper,1.2);
  const hits=[];
  c.font="bold 11px "+mono;
  // Include already sounding notes even if the onset has scrolled away.
  for(let i=first;i<player.events.length;i++){
    const e=player.events[i],[when,wire,fret,off]=e,change=e[10];
    if((when-t)*step>right+10)break;
    if((off-t)*step< -left-10)continue;
    const x=X(when),y=Y(wire),end=X(off),hue=change?teal:amber;
    const active=i===chosen||when<=t&&t<off;
    c.globalAlpha=off<t?.48:1;
    line(c,x,y,end,y,hue,active?2.6:1.2);
    if(x<start-8)continue;
    const radius=fret>9?8:5.5;
    c.fillStyle=active?hue:ink;
    c.beginPath();c.roundRect(x-radius,y-5.6,radius*2,11.2,3);c.fill();
    print(c,String(fret),x,y,active?ink:hue,"center");
    hits.push({x,y,i});
  }
  c.restore();
  return hits;
}

// Pressing left or flying free. Show both travelling coordinates
// on the actual speaking span while no nail is at the selected wire.
function flight(c,w,h,d,pad){
  const fret=d.row[STOP+d.s];
  const length=1000*spanAt(fret,d.card.wires[d.s]);
  const a=2*HARMONICS*d.s;
  const start=36,end=w-36;
  const x=i=>start+i/192*(end-start);
  const mid=h*.49;
  let maxMm=.02;
  const curves=[];
  for(let lane=0;lane<2;lane++){
    const values=new Float64Array(193);
    // Modes are relative to the moving line between the supports.
    // Include its rise as the fingertip lifts off the crown.
    if(!lane)values[192]=1000*d.section[PIN+d.s];
    maxMm=max(maxMm,abs(values[192]));
    for(let i=1;i<192;i++){
      values[i]=values[192]*i/192;
      for(let j=0;j<HARMONICS;j++)
        values[i]+=1000*d.section[a+lane*HARMONICS+j]*sin((j+1)*PI*i/192);
      maxMm=max(maxMm,abs(values[i]));
    }
    curves.push(values);
  }
  for(let i=0;i<=8;i++)line(c,x(i*24),mid-h*.25,x(i*24),mid+h*.25,"#deebcd14");
  line(c,start,mid,end,mid,"#ffffff40");
  for(let lane=0;lane<2;lane++)
    path(c,192,i=>[x(i),mid-.238*h*curves[lane][i]/maxMm],lane?teal:amber,2);
  if(pad){
    const x=start+1000*pad.station/length*(end-start);
    line(c,x,mid-h*.24,x,mid+h*.24,"#f7bc766e",2);
  }
  print(c,pad?(pad.node?"NODE":"SOFT PAD")+" · "+pad.load.toFixed(2)+" N":d.hands[d.s][7]?"LEFT-HAND SLUR":"NAIL CLEAR",18,48,amber);
  print(c,length.toFixed(1)+" mm",w-18,48,paper,"right");
  print(c,"Saddle",start,mid+h*.29);
  print(c,fret?"Fret "+fret:"Nut",end,mid+h*.29,faint,"right");
  print(c,"Normal",18,h-49,amber);print(c,"Lateral",88,h-49,teal);
  print(c,"±"+maxMm.toFixed(3)+" mm",w-18,h-49,paper,"right");
}

// The sample contains the actual contact coordinates in the frame of
// the nail. Horizontal distance is projected length. Normal motion is
// down. The bending mode ends at the centre of the rounded edge.
function release(canvas,d){
  const [c,w,h]=panel(canvas);
  const k=22+10*d.s,b=d.section;
  // Keep the landmark after the fingertip lifts. Each loop of the
  // trace above comes from the full-span coefficients at this sample.
  if(d.partial){
    const p=SURFACE+2*TIP,f=FINGERS+2*TIP;
    const touching=b[p]===d.s+1&&d.row[f+11]===10;
    return flight(c,w,h,d,{node:true,load:touching?d.row[f+7]:0,
      station:touching?b[p+1]:d.card.wires[d.s][0]*(1-1/d.partial)});
  }
  let id=5;
  while(id<10&&b[SURFACE+id*TIP]!==d.s+1)id++;
  if(id===10)return flight(c,w,h,d);
  const p=SURFACE+id*TIP,card=d.player.digits[id-5];
  if(d.row[FINGERS+id*TIP+11]===9)
    return flight(c,w,h,d,{station:b[p+1],load:d.row[FINGERS+id*TIP+7]});
  const L=1000*card[12],overlap=1000*card[13],thick=1000*card[15];
  const force=d.row[k+2],edge=1000*d.row[k+3],bend=1000*d.row[k+4];
  const finger=FINGERS+id*TIP;
  const offset=1000*b[p+9],shank=1000*b[p+10];
  const x=L-overlap+offset,v=1000*b[p+8];
  const escaped=d.row[k+9]===1;
  const half=thick*.5,span=L-half;
  const radius=500*d.card.wires[d.s][7];
  const left=min(-.7,x-1),right=max(L+2.25,x+radius+1.3);
  const high=min(-1.6,shank-thick-max(0,bend)-.48,v-1.1);
  const low=max(3.5,shank-min(0,bend)+.48,v+2*radius+1.15);
  const scale=min((w-44)/(right-left),(h-152)/(low-high));
  const X=q=>w*.5+(q-(left+right)*.5)*scale,Y=q=>(h+12)*.5+(q-(low+high)*.5)*scale;
  for(let i=Math.ceil(left);i<=Math.floor(right);i++){
    line(c,X(i),Y(high),X(i),Y(low),"#deebcd14");
    if(i>=0&&i<=L&&i%2===0)print(c,i+"",X(i),Y(high)-9,faint,"center");
  }
  for(let i=Math.ceil(high);i<low;i++)line(c,X(left),Y(i),X(right),Y(i),i?"#deebcd18":"#deebcd48");
  const overhang=X(L);
  c.setLineDash([3,4]);line(c,overhang,Y(high),overhang,Y(low),"#f7bc766e");
  c.setLineDash([]);
  const matrix=c.createLinearGradient(X(-.57),0,X(0),0);
  matrix.addColorStop(0,"#9a5043");matrix.addColorStop(1,"#f7b382");
  c.fillStyle=matrix;c.fillRect(X(-.58),Y(shank-thick-.24),.64*scale,scale*(thick+.5));
  // Offset both surfaces along the local normal. Foreshortening is
  // the integral of half the squared slope in the strip solve.
  const fibre=(u,side)=>{
    const slope=1.5*bend/span*u*(2-u),along=1-.5*slope*slope;
    const t=side*half/Math.hypot(slope,along);
    const lost=1.125*bend*bend/span*u**3*(4/3-u+u*u/5);
    c.lineTo(X(span*u-lost+t*slope),Y(shank-half-.5*bend*u*u*(3-u)+t*along));
  };
  c.beginPath();
  for(let j=0;j<=64;j++)fibre(j/64,1);
  const slope=1.5*bend/span,angle=Math.atan2(1-.5*slope*slope,slope);
  c.arc(X(span-.6*bend*bend/span),Y(shank-half-bend),half*scale,angle,angle-PI,true);
  for(let j=64;j>=0;j--)fibre(j/64,-1);
  c.closePath();
  const keratin=c.createLinearGradient(X(0),0,X(L),0);
  keratin.addColorStop(0,"#d59b73");keratin.addColorStop(.7,"#edc49a");keratin.addColorStop(1,"#ffefcb");
  c.fillStyle=keratin;c.fill();
  c.strokeStyle="#f6e6bb";c.lineWidth=1;c.stroke();
  const cx=X(x),cy=Y(v+radius),r=radius*scale;
  const metal=c.createRadialGradient(cx-r*.36,cy-r*.48,.05,cx,cy,r);
  metal.addColorStop(0,"#fef7d7");metal.addColorStop(.45,escaped?amber:teal);metal.addColorStop(1,escaped?"#875938":"#2d6a69");
  c.fillStyle=metal;c.beginPath();c.arc(cx,cy,r,0,2*PI);c.fill();
  const twist=1000*b[p+11]/radius;
  line(c,cx,cy,cx+.88*r*sin(twist),cy-.88*r*cos(twist),ink,1.8);
  if(force>0){
    // Rotate the wire load back into the digit frame, including any
    // force still carried by the soft pad.
    const a=sin(b[p+3]),g=cos(b[p+3]),z=b[p+6],y=b[p+7];
    const dx=(-abs(a)*z-Math.sign(a)*g*y)/force,dy=(-g*z+a*y)/force;
    const reach=r+4+min(.93*scale,scale*force*.84);
    const tx=cx+dx*reach,ty=cy+dy*reach,head=min(5,(reach-r)*.5);
    line(c,cx+dx*(r+1),cy+dy*(r+1),tx,ty,teal,2);
    for(const dir of [-1,1])line(c,tx,ty,tx-head*(dx+dir*.7*dy),ty-head*(dy-dir*.7*dx),teal,2);
  }
  print(c,escaped?"EDGE CLEARED":force>0?d.row[finger+7]>0?"PULP ENGAGED":"ON THE NAIL":"UNLOADED",18,48,escaped?amber:teal);
  print(c,"pima·"[id-5]+" · Twist "+(twist*180/PI).toFixed(2)+"°",w-18,48,paper,"right");
  print(c,"Bend "+bend.toFixed(3)+" mm",18,h-49,paper);
  print(c,"Edge "+(edge>=0?"+":"")+edge.toFixed(4)+" mm",w-18,h-49,teal,"right");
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
// Arrival marks are for rays from the saddle. A surface extends either
// side of that origin, so each wavefront actually spans several samples.
function arrivals(c,w,h,d){
  const room=d.ear===STUDIO||d.ear===HALL;
  const rays=d.card.arrivals.rays;
  const direct=rays[room?1:d.ear][0],y=h-36;
  const x=t=>44+(w-65)*t/(.06*RATE);
  const ms=t=>(1000*t/RATE).toFixed(1);
  line(c,44,y,w-21,y,"#fffedf44");
  line(c,x(direct),y-7,x(direct),y+7,teal,3);
  print(c,"Direct "+ms(direct)+" ms",44,h-14,teal);
  let end="No reflections";
  if(room){
    const start=d.ear===HALL?24:0;
    let first=Infinity,last=0;
    for(let j=start;j<start+24;j++){
      const t=d.card.arrivals.early[j];
      first=min(first,t);last=max(last,t);
      line(c,x(t),y-4,x(t),y+4,amber,1.5);
    }
    end=(w<315?"Early ":"Early paths ")+ms(first)+"–"+ms(last)+" ms";
  }
  print(c,end,w-21,h-14,room?amber:faint,"right");
}
export const bandHz=u=>40*150**u;
function spectrum(canvas,d){
  const [c,w,h]=panel(canvas);
  arrivals(c,w,h,d);
  const x=f=>44+(w-66)*Math.log(f/40)/Math.log(150);
  const y=db=>h-83-(h-152)*(1+db/100);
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
  const cursor=x(d.band),tint=d.isolate?teal:paper;
  line(c,cursor,y(0)-2,cursor,y(-100),tint,1);
  if(d.isolate){
    // The monitor has Q=4. Mark its approximate half-power width.
    const a=max(44,x(d.band*.883)),b=min(w-22,x(d.band*1.133));
    c.fillStyle="#8ddccc21";
    c.fillRect(a,y(0),b-a,y(-100)-y(0));
  }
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
    const at=max(69,min(w-38,X(i)));
    if(placed.some(p=>abs(p-at)<54))continue;
    placed.push(at);
    print(c,Math.round(i*RATE/bins)+" Hz",at,Y(i)-14,teal,"center");
    if(placed.length===5)break;
  }
}

// Integrate signed F·v over 1 ms before plotting. Each window ends at
// the selected sample, including between packet or checkpoint boundaries.
const historyMs=96;
export function bridgePower(d){
  const n=d.card.wires.length,count=historyMs+d.average-1;
  const watts=new Float32Array(n*count),samples=RATE/1000;
  for(let i=0,t=d.t+1-count*samples;i<count;i++,t+=samples){
    for(let s=0;s<n;s++){
      let value=0;
      for(let j=0;j<samples;j++)value+=d.at(t+j,30+10*s);
      if(!Number.isFinite(value))return null;
      watts[i*n+s]=value/samples;
    }
  }
  return portWork(watts,order(n),.001,historyMs)(count-1,d.average);
}
function powerFlow(canvas,d){
  const [c,w,h]=panel(canvas),data=bridgePower(d);
  if(!data){print(c,"Gathering bridge loads…",w/2,h/2,teal,"center");return;}
  const n=data.values.length,spacing=(h-94)/n;
  const left=36,right=w-70,step=(right-left)/historyMs;
  print(c,"↑ To top",left,47,amber);
  print(c,"↓ To string",left+76,47,teal);
  print(c,"mW",w-14,47,paper,"right");
  const fmt=p=>abs(p)<.005&&p!==0?(p>0?"<0.005":">−0.005"):(p>0?"+":"")+p.toFixed(abs(p)>=10?1:2);
  for(const [i,s] of order(n).entries()){
    const row=data.traces[i],y=60+(i+.5)*spacing;
    const scale=.42*spacing/max(.001,...row.map(abs));
    if(s===d.s){
      c.fillStyle="#f9cc8f10";c.fillRect(0,y-spacing/2,w,spacing);
    }
    print(c,stringName(s),left-10,y,s===d.s?paper:faint,"right");
    line(c,left,y,right,y,"#fffedf30");
    for(let j=0;j<row.length;j++){
      c.fillStyle=row[j]>0?amber:teal;
      c.fillRect(left+j*step,y,step,-scale*row[j]);
    }
    const p=data.values[i];
    print(c,fmt(p),w-14,y,p>0?amber:p<0?teal:faint,"right");
  }
  print(c,"−96 ms",left,h-16);
  print(c,"Now",right,h-16,faint,"right");
  print(c,"Σ "+fmt(data.net),w-14,h-16,paper,"right");
}

// One long thumb flexor, two long flexors for each other digit. The thumb
// card has zero moment arms for the second path. Its resting tension
// in the common four-path solver is not a load in the carpal tunnel.
export function contactTrace(canvas,curve){
  const [c,w,h]=panel(canvas);
  let peak=0;
  for(const force of curve)if(Number.isFinite(force))peak=max(peak,force);
  const end=curve.length-1,scale=(h-4)/max(.1,peak);
  const point=i=>[1+(w-2)*i/end,h-2-curve[i]*scale];
  path(c,end,point,"#0b1414af",3);
  path(c,end,point,peak>0?amber:teal,1.25);
  return peak;
}

export function wristLoads(row){
  const rows=[];
  let total=0;
  for(let digit=5;digit<10;digit++){
    const k=FINGERS+TIP*digit;
    const deep=row[k+3],shallow=digit===5?0:row[k+4];
    rows.push([deep,shallow,1000*row[k+5]]);
    total+=deep+shallow;
  }
  return {rows,total};
}

export function probes(d){
  const [c,w,h]=panel($("trace"));
  const k=22+d.s*10,mid=h/2;
  const label=(name,val,axis,last)=>{
    for(const [id,text] of [["quantity",name],["value",val],["axis",axis],["end",last]]){
      const node=$(id);
      if(node.textContent!==text)node.textContent=text;
    }
  };
  if(d.study&&d.enlarged==="wrist"){
    const {rows,total}=d.wrist;
    const digits=["Thumb","Index","Middle","Ring","Little"];
    const columns=["Deep","Surface","Ligament"];
    const inks=["#ff8870",teal,amber];
    const step=(w-58)/3,dy=h/6;
    c.font=(dy<16?"10px ":"11px ")+mono;
    for(let j=0;j<3;j++){
      const x=58+step*(j+1)-1;
      print(c,columns[j],x,dy*.5,inks[j],"right");
      for(let i=0;i<5;i++){
        const val=rows[i][j],y=dy*(i+1.5);
        if(!j)print(c,digits[i],0,y,rows[i][0]+rows[i][1]>0?paper:faint);
        const absent=!i&&j===1;
        print(c,absent?"–":val.toFixed(2),x,y,val?inks[j]:faint,"right");
      }
    }
    label("Long flexors",total.toFixed(2)+" N","Tendons · N","Ligaments · mN·m");
    return;
  }
  if(d.study&&d.touch){
    const {curve,start,first,escape,load,digit,i}=d.touch;
    const peak=Math.max(...curve);
    const end=escape??(start+curve.length-1);
    const lo=Math.max(start,first-48),hi=Math.min(end+48,start+curve.length-1);
    const x=t=>5+(w-10)*(t-lo)/Math.max(1,hi-lo);
    const y=f=>h-8-(h-28)*f/peak;
    const mode=d.player.events[i][10];
    const state=mode>0?"Hammer-on":mode<0?"Pull-off":d.t>=escape?"Released":
      load>0?d.row[FINGERS+digit*TIP+7]>0?"Fingertip":"Nail":"Approach";
    line(c,5,y(0),w-5,y(0),"#ffffff30");
    path(c,hi-lo,j=>[x(lo+j),y(curve[lo+j-start])],teal);
    if(escape)line(c,x(escape),18,x(escape),h-4,faint);
    print(c,"Peak "+peak.toFixed(2)+" N",5,10,paper);
    if(escape)print(c,"Escape",w-5,10,faint,"right");
    if(d.t>=lo&&d.t<=hi){
      line(c,x(d.t),18,x(d.t),h-4,amber);
      c.fillStyle=amber;c.beginPath();c.arc(x(d.t),y(load),3.3,0,2*PI);c.fill();
    }
    const ms=(d.t-first)*1000/RATE;
    label(state,load.toFixed(3)+" N",mode<0?"From pull":"From contact",(ms>0?"+":"")+ms.toFixed(2)+" ms");
    return;
  }
  if(d.view==="hands"&&d.decay){
    // A common linear scale in microjoules keeps the quiet tail quiet.
    const {peak,curves}=d.decay;
    const x=t=>2+t*(w-4),y=e=>h-3-(h-29)*e/max(.01,peak);
    for(let j=0;j<=4;j++)line(c,x(j/4),22,x(j/4),h-3,"#ffffff19");
    if(d.decay.touch!=null)line(c,x(d.decay.touch),22,x(d.decay.touch),h-3,paper);
    curves.forEach((row,i)=>{
      const hue=i?amber:teal;
      print(c,i?"Short":"Long",i?w:0,11,hue,i?"right":"left");
      path(c,row.length-1,j=>[x(row[j][0]),y(row[j][1])],hue,2);
    });
    if(d.decay.touch!=null)print(c,"Touch "+Math.round(1000*d.decay.touch)+" ms",w/2,11,paper,"center");
    label("A string · peak",peak.toFixed(1)+" µJ","Nail release","1 second");
    return;
  }
  if(d.view==="hands"&&!d.palm){
    const j=FINGERS+TIP*d.digit,thumb=d.digit===0;
    const active=thumb?d.row[j+7]>0:d.section[SURFACE+TIP*d.digit]>0;
    const rows=[
      [d.digit%5===0?"Long flexor":"Deep flexor",d.row[j+3]," N",18,"#ff8870"],
      thumb?["Hand load",d.row[j+7]/Math.hypot(1,d.row[j+10])," N",14,teal]:
        [d.digit===5?"No second path":"Superficial",d.row[j+4]," N",18,teal],
      ["Ligament",d.row[j+5]*1000," mNm",22,"#e9c793"],
      ["Pad squash",d.row[j+6]*1000," mm",3,amber]
    ];
    for(const [i,[key,value,unit,limit,hue]] of rows.entries()){
      const y=(i+.5)*h/4,x=min(w*.4,109),end=w-80;
      print(c,key,0,y,faint);
      line(c,x,y,end,y,"#ffffff19",4);
      if((active||thumb)&&value>0)line(c,x,y,x+(end-x)*min(1,value/limit),y,hue,4);
      print(c,(active||thumb)&&(i!==1||d.digit!==5)?value.toFixed(2)+unit:"–",w,y,hue,"right");
    }
    label(thumb?"Thumb force":"Pulp force",active?d.row[j+7].toFixed(3)+" N":"No contact","Sample "+d.t.toLocaleString("en-US"),
      thumb?"Neck support":active?"String "+stringName(d.section[SURFACE+TIP*d.digit]-1):"Free flight");
    return;
  }
  if(d.view==="whole"||d.palm){
    const strings=order(d.card.wires.length);
    const width=w/strings.length;
    let sum=0;
    for(const [column,i] of strings.entries()){
      const energy=d.row[22+i*10+7]*1e6;
      const force=d.row[COVER+i];
      sum+=force;
      const x=(column+.5)*width;
      c.fillStyle=i===d.s?amber:teal;
      const height=min(1,d.palm?force:Math.log1p(energy)/Math.log(1001))*(h-20);
      c.fillRect(x-width/3,h-height-19,2*width/3,height);
      print(c,String(stringName(i)),x,h-9,i===d.s?amber:faint,"center");
    }
    if(d.palm)label("String "+stringName(d.s)+" · palm",d.row[COVER+d.s].toFixed(3)+" N",
      "0 – 1 N","Total "+sum.toFixed(2)+" N");
    else label("String energy",(d.row[k+7]*1e6).toFixed(2)+" µJ","Bass · log(1 + µJ)","Treble");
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
    ch=k+2;name="Contact force";format=p=>p.toFixed(4)+" N";
    if(d.partial){ch=FINGERS+2*TIP+7;name="Middle pad";}
    const view=d.hands[d.s][0]-LEAD;
    const window=d.manual||d.t>view+1410||d.t<view||d.hands[d.s][7];
    first=window?d.t-1439:view-48;
    last=first+1439;axis="30 ms window";
  } else if(d.view==="plate"||d.view==="inside"){
    first=d.t-960;last=d.t;
    if(d.view==="plate"){
      if(d.power)powerFlow($("plot"),d);
      name="Power to saddle";ch=k+8;format=p=>(1000*p).toFixed(2)+" mW";axis="−20 ms · signed";
    } else if(d.orbit){
      const y=k+5,x=k+6;
      let peak=.001;
      for(let t=first;t<=last;t++)peak=max(peak,abs(d.at(t,x))||0,abs(d.at(t,y))||0);
      const m=.45*min(w,h)/peak;
      const pos=t=>[w/2+m*d.at(t,x),mid-m*d.at(t,y)];
      line(c,w/2,0,w/2,h,"#ffffff30");line(c,0,mid,w,mid,"#ffffff30");
      path(c,last-first,i=>pos(first+i),teal);
      const [cx,cy]=pos(last);
      c.fillStyle=amber;c.beginPath();c.arc(cx,cy,3,0,2*PI);c.fill();
      label("Transverse",Math.hypot(d.row[x],d.row[y]).toFixed(3)+" N","−20 ms","±"+peak.toFixed(3)+" N");
      return;
    } else {
      name="Bridge load";ch=k+5;other=k+6;format=p=>p.toFixed(3)+" N";axis="Normal / lateral";
    }
  } else if(d.view==="air"){
    name="Mean pressure";ch=3;format=p=>p.toFixed(3)+" Pa";axis="Air speed at hole";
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
    // Compare the same frame at the centre microphone in free space.
    if(ch!==1)other=1;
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
