// The flat pictures. Each reads the solved take through take.ts and draws it to scale where a scale is named.
import {radiusAt,smoothRadius,type Bore} from "./model.ts";
import {DRIVE,TIP,nameOf,type Bell,type Take,type Vibration} from "./take.ts";
import {at,harmonic,size,splitWaves,type Complex} from "../ductWaves.ts";

const {PI,abs,cos,exp,hypot,log10,max,min,round,sin,sqrt}=Math,TAU=2*PI;
export const ink={text:"#f3ead8",dim:"#b8ab97",faint:"rgba(243,234,216,.16)",hair:"rgba(243,234,216,.08)",brass:"#f0c36a",high:"#ff7d5e",low:"#62adff",
  flow:"#ffd98f",ghost:"#a99cc4",flesh:"#c4776d",fleshDark:"#8f4a48",tooth:"#efe6d6",metal:"#cfd5de"};
/** The metal of the trumpet that is heard: its colour as a line, and across a polished round wall from edge to edge. */
const SHEEN={silver:{line:"#cfd5de",wall:["#8d95a3","#eef1f5","#9ba3b1","#dfe3ea","#6b7280"]},gold:{line:"#f2b84b",wall:["#a8742a","#ffe6a6","#c08a34","#f9d27c","#80551c"]}};
let sheen=SHEEN.silver;
export function plate(metal:keyof typeof SHEEN){sheen=SHEEN[metal];ink.metal=sheen.line;}
const SANS="'Inter Variable',sans-serif",MONO="'JetBrains Mono',monospace";
/** Below this height, CSS px, a picture stands above the keys of the playable trumpet, and its plots keep small margins. */
const SHORT=360;
/** Below this one the page fills a phone that lies on its side. There is room for one plot, and the smaller ones are left out. */
export const SLIM=290;
type C=CanvasRenderingContext2D;

export function pen(canvas:HTMLCanvasElement):[C,number,number]{
  const w=canvas.clientWidth,h=canvas.clientHeight,k=min(2,devicePixelRatio||1);
  if(canvas.width!==round(w*k)||canvas.height!==round(h*k)){canvas.width=round(w*k);canvas.height=round(h*k);}
  const c=canvas.getContext("2d")!;c.setTransform(k,0,0,k,0,0);c.clearRect(0,0,w,h);c.lineJoin=c.lineCap="round";
  return[c,w,h];
}
const text=(c:C,s:string,x:number,y:number,color=ink.dim,size=11,align:CanvasTextAlign="left",font=SANS)=>{
  c.fillStyle=color;c.font=`${size}px ${font}`;c.textAlign=align;c.textBaseline="middle";c.fillText(s,x,y);
};
const line=(c:C,color:string,width:number,draw:()=>void,dash:number[]=[])=>{c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();draw();c.stroke();c.setLineDash([]);};
const mixed=(a:readonly number[],b:readonly number[],u:number)=>a.map((x,i)=>x+(b[i]!-x)*u) as [number,number,number];
const LOW=[56,132,228] as const,MID=[43,36,46] as const,HIGH=[255,104,72] as const,PALE_LOW=[176,216,255] as const,PALE_HIGH=[255,214,186] as const;
/** Signed pressure to a colour on the dark stage: dark at the room's pressure, blue below it, red above it. */
export function shade(p:number,scale:number):[number,number,number]{
  const u=max(-1,min(1,p/scale)),k=abs(u)**.8,a=u<0?LOW:HIGH,b=u<0?PALE_LOW:PALE_HIGH;
  return k<.7?mixed(MID,a,k/.7):mixed(a,b,(k-.7)/.3);
}
const css=(q:readonly number[],alpha=1)=>`rgba(${round(q[0]!)},${round(q[1]!)},${round(q[2]!)},${alpha})`;
export const kpa=(p:number)=>(p<0?"−":"")+(abs(p)/1000).toFixed(abs(p)<9950?2:1)+" kPa";
/** Nearest note of equal temperament at A4 = 440 Hz, and how far off it is. */
export function pitchName(hz:number){
  const m=69+12*Math.log2(hz/440),n=round(m);
  return{name:nameOf(n),cents:round(100*(m-n))};
}

// --- The lips in section ------------------------------------------------------------------------------------------------------
export type Lips={out:number;gap:number;mouth:number;cup:number;jet:number;tongue:number};
/** The described wall of each device, joined without the kinks of its cones. */
const walls=new WeakMap<Bore,(x:number)=>number>();
/** The cut through both lips and the cup, to scale. Lengths in mm, the breath runs to the right. */
export function lipSection(c:C,bore:Bore,q:Lips,box:{x:number;y:number;w:number;h:number},reach:number,arrows=true){
  const k=box.h/(2*reach),x0=box.x+box.w*(reach>6?.40:.42),y0=box.y+box.h/2,X=(x:number)=>x0+k*x,Y=(y:number)=>y0-k*y;
  c.save();c.beginPath();c.rect(box.x,box.y,box.w,box.h);c.clip();
  // The air of the cup and, over it, the air of the mouth, tinted by their pressure on one scale. They meet where the solve has them
  // meet, in the slit between the lips' edges; everywhere else the border runs inside the lips, which are drawn over it.
  const scale=16000,gap=max(0,q.gap);
  const right=(box.x+box.w-x0)/k,inner=walls.get(bore)??smoothRadius(bore.chain);walls.set(bore,inner);
  c.fillStyle=css(shade(q.cup,scale));c.fillRect(X(-1),Y(10.9),1.5*k,21.8*k);c.beginPath();
  for(let x=0;x<=right+1;x+=.25)c.lineTo(X(x),Y(inner(x)));for(let x=right+1;x>=0;x-=.25)c.lineTo(X(x),Y(-inner(x)));c.closePath();c.fill();
  c.fillStyle=css(shade(q.mouth,scale));c.beginPath();c.moveTo(box.x,box.y);
  for(const [x,y] of [[-1.7,30],[-1.7,7.5],[q.out,gap+1],[q.out,-gap-1],[-1.7,-7.5],[-1.7,-30]] as const)c.lineTo(X(x),Y(y));
  c.lineTo(box.x,box.y+box.h);c.closePath();c.fill();
  // The mouthpiece's wall round the cup.
  const metal=c.createLinearGradient(0,Y(reach),0,Y(-reach));
  sheen.wall.forEach((q,i)=>metal.addColorStop([0,.22,.5,.8,1][i]!,q));
  for(const s of [1,-1]){
    c.beginPath();c.moveTo(X(0),Y(s*inner(0)));
    for(let x=0;x<=right+1;x+=.25)c.lineTo(X(x),Y(s*inner(x)));
    const outer=(x:number)=>13.6-5.9*(1-exp(-max(0,x-3)/6.5));
    for(let x=right+1;x>=1.5;x-=.25)c.lineTo(X(x),Y(s*outer(x)));
    c.quadraticCurveTo(X(-.5),Y(s*13.6),X(-.5),Y(s*11));c.quadraticCurveTo(X(-.5),Y(s*8.6),X(0),Y(s*inner(0)));
    c.closePath();c.fillStyle=metal;c.fill();line(c,"rgba(20,16,24,.55)",1,()=>{c.moveTo(X(0),Y(s*inner(0)));for(let x=0;x<=right+1;x+=.25)c.lineTo(X(x),Y(s*inner(x)));});
  }
  // The jet: as wide as the slit, as bright as the flow.
  if(gap>.004&&q.jet>1){
    const far=X(q.out+min(right,13)),g=c.createLinearGradient(X(q.out),0,far,0),a=min(1,q.jet/420);
    g.addColorStop(0,`rgba(255,224,160,${.95*a})`);g.addColorStop(1,"rgba(255,224,160,0)");
    c.fillStyle=g;c.beginPath();c.moveTo(X(q.out),Y(gap));c.lineTo(far,Y(gap+.9));c.lineTo(far,Y(-gap-.9));c.lineTo(X(q.out),Y(-gap));c.closePath();c.fill();
  }
  // Tongue: its tip leaves the back of the teeth as the player lets the air go.
  const lift=max(0,min(1,q.tongue)),ty=-4.4*lift+1.1,tip=-6.4-2.2*lift;
  c.beginPath();c.moveTo(X(-40),Y(-3.5));c.bezierCurveTo(X(-22),Y(ty+4.6),X(tip-5),Y(ty+3.2),X(tip),Y(ty+.6));c.bezierCurveTo(X(tip+1.1),Y(ty-.6),X(tip-1.5),Y(ty-3.4),X(tip-7),Y(-10));c.lineTo(X(-40),Y(-24));c.closePath();
  c.fillStyle="#a9565b";c.fill();line(c,"#d58a86",1.2,()=>{c.moveTo(X(-40),Y(-3.5));c.bezierCurveTo(X(-22),Y(ty+4.6),X(tip-5),Y(ty+3.2),X(tip),Y(ty+.6));});
  for(const s of [1,-1]){
    // Front teeth behind the lips; the jaw holds the lower ones a little back.
    const b=s>0?-3.6:-4.1,edge=s>0?3.1:3.5;
    c.beginPath();c.moveTo(X(b-2.6),Y(s*30));c.lineTo(X(b-2.4),Y(s*(edge+3)));c.quadraticCurveTo(X(b-1.2),Y(s*edge),X(b-.4),Y(s*edge));c.quadraticCurveTo(X(b+.2),Y(s*(edge+2)),X(b),Y(s*30));c.closePath();
    c.fillStyle=ink.tooth;c.fill();line(c,"rgba(60,40,40,.4)",1,()=>{c.moveTo(X(b-2.6),Y(s*30));c.lineTo(X(b-2.4),Y(s*(edge+3)));c.quadraticCurveTo(X(b-1.2),Y(s*edge),X(b-.4),Y(s*edge));});
    // One lip: its edge is the solved point, the rest is drawn round it.
    const e=q.out,g=s*max(q.gap,-.15);
    const skin=()=>{
      c.moveTo(X(-3.3),Y(s*30));c.lineTo(X(-3.35),Y(s*7.5));c.bezierCurveTo(X(-3.5),Y(s*4.6),X(e-2.7),Y(g+s*1.9),X(e-1.35),Y(g+s*.55));
      c.quadraticCurveTo(X(e-.8),Y(g),X(e),Y(g));c.quadraticCurveTo(X(e+.75),Y(g),X(e+1.2),Y(g+s*.95));
      c.bezierCurveTo(X(e+1.89),Y(g+s*2.4),X(1.7),Y(s*6.2),X(-.1),Y(s*8.3));c.lineTo(X(-.55),Y(s*11));c.lineTo(X(1.2),Y(s*15.5));c.lineTo(X(1.2),Y(s*30));c.closePath();
    };
    const flesh=c.createLinearGradient(X(-3.5),0,X(2.6),0);flesh.addColorStop(0,"#a4585a");flesh.addColorStop(.5,ink.flesh);flesh.addColorStop(1,"#e0a08f");
    c.beginPath();skin();c.fillStyle=flesh;c.fill();line(c,"rgba(255,214,196,.55)",1,skin);
    // The ring muscle that sets the lip's stiffness, cut across.
    c.save();c.beginPath();skin();c.clip();c.beginPath();c.ellipse(X(.35*e-1),Y(g+s*3.3),k*1.0,k*2.1,0,0,TAU);c.fillStyle="rgba(122,38,44,.72)";c.fill();
    for(let j=0;j<7;j++)line(c,"rgba(240,170,150,.32)",.8,()=>{const u=-.75+.25*j;c.moveTo(X(.35*e-1+u),Y(g+s*(3.3-1.9*sqrt(1-u*u))));c.lineTo(X(.35*e-1+u),Y(g+s*(3.3+1.9*sqrt(1-u*u))));});
    c.restore();
    if(arrows){
      // Push of the pressure difference on this lip: as wide as the card says, 4 mm from edge to hinge.
      const force=(q.mouth-q.cup)*.5*2e-3*bore.slit.free*4e-3,len=max(-46,min(46,force*130));
      if(abs(len)>3){
        const ax=X(e+1.9),ay=Y(g+s*2.6);
        line(c,ink.brass,2.4,()=>{c.moveTo(ax,ay);c.lineTo(ax+len,ay-s*.45*len);});
        const n=hypot(1,.45),ux=Math.sign(len)/n,uy=-s*.45*Math.sign(len)/n,bx=ax+len,by=ay-s*.45*len;
        c.beginPath();c.moveTo(bx+7*ux,by+7*uy);c.lineTo(bx-4*uy,by+4*ux);c.lineTo(bx+4*uy,by-4*ux);c.closePath();c.fillStyle=ink.brass;c.fill();
      }
    }
  }
  c.restore();
  return{X,Y,k};
}

/** `rest`: values that its scale always holds, so that what is left at rest is not drawn as large as a note. */
export type Trace={name:string;unit:string;color:string;data:Float32Array;fill?:boolean;digits:number;rest:readonly[number,number]};
/** A number that rounds to nothing has no sign. */
const fixed=(v:number,digits:number)=>v.toFixed(digits).replace(/^-(?=0(\.0*)?$)/,"");
export const listed=(names:string[])=>[names.slice(0,-1).join(", "),names.at(-1)].filter(Boolean).join(" and ");
/** Small multiples over the same stretch of time, the cursor at the right-hand end. */
export function traces(c:C,box:{x:number;y:number;w:number;h:number},rows:Trace[],ms:number){
  const each=box.h/rows.length;
  rows.forEach((r,i)=>{
    const top=box.y+i*each+15,h=each-22;let [lo,hi]=r.rest;
    for(const v of r.data){if(v>hi)hi=v;if(v<lo)lo=v;}
    const Y=(v:number)=>top+h*(1-(v-lo)/(hi-lo)),X=(j:number)=>box.x+box.w*j/(r.data.length-1);
    line(c,ink.faint,1,()=>{c.moveTo(box.x,Y(0));c.lineTo(box.x+box.w,Y(0));});
    const path=()=>{for(let j=0;j<r.data.length;j++){const x=X(j),y=Y(r.data[j]!);if(j)c.lineTo(x,y);else c.moveTo(x,y);}};
    if(r.fill){c.beginPath();path();c.lineTo(box.x+box.w,Y(0));c.lineTo(box.x,Y(0));c.closePath();c.globalAlpha=.22;c.fillStyle=r.color;c.fill();c.globalAlpha=1;}
    line(c,r.color,1.8,path);
    const now=r.data.at(-1)!;c.beginPath();c.arc(box.x+box.w,Y(now),3.2,0,TAU);c.fillStyle=ink.text;c.fill();
    text(c,r.name,box.x,top-8,ink.dim,11);text(c,`${fixed(now,r.digits)} ${r.unit}`,box.x+box.w,top-8,ink.text,11,"right",MONO);
  });
  text(c,`${ms.toFixed(1)} ms`,box.x,box.y+box.h+4,ink.dim,10,"left",MONO);
}

/** `low`: the foot of the scale, where a quantity can be negative. */
export type Course={name:string;unit:string;digits:number;top:number;low?:number;lines:{color:string;data:Float32Array;label?:string}[]};
/** Slow quantities of the player's body from `from` to `to` seconds beside the cursor. Each row keeps one scale for the whole piece.
 *  Every picture here that is flat hands back what it shows in words, for who does not see it. */
export function courses(c:C,box:{x:number;y:number;w:number;h:number},all:Course[],from:number,to:number){
  // Where the rows would come too low to read, the last ones are left out.
  const rows=all.slice(0,max(1,Math.floor((box.h-16)/46))),each=(box.h-16)/rows.length,share=-from/(to-from),mid=box.x+box.w*share;
  rows.forEach((r,i)=>{
    const top=box.y+i*each+18,h=each-32,low=r.low??0,free=(v:number)=>top+h*(1-(v-low)/(r.top-low)),Y=(v:number)=>max(top-.03*h,min(top+1.02*h,free(v)));
    line(c,ink.faint,1,()=>{c.moveTo(box.x,Y(0));c.lineTo(box.x+box.w,Y(0));});
    const main=r.lines[0]!,n=main.data.length,here=round((n-1)*share);
    // A curve that leaves the scale runs out of its box. Held at the edge it would look like a value.
    c.save();c.beginPath();c.rect(box.x-2,top-.03*h,box.w+4,1.03*h+2);c.clip();
    for(const [j,q] of r.lines.entries())line(c,q.color,j?1.4:2,()=>q.data.forEach((v,k)=>{const x=box.x+box.w*k/(n-1);if(k)c.lineTo(x,free(v));else c.moveTo(x,free(v));}));
    c.restore();
    r.lines.forEach(q=>{
      const now=q.data[here]!;c.beginPath();c.arc(mid,Y(now),3,0,TAU);c.fillStyle=q.color;c.fill();
    });
    // Its name then says how far it goes.
    const most=r.lines.reduce((a,q)=>q.data.reduce((p,v)=>max(p,v),a),0);
    text(c,most>1.02*r.top?`${r.name}, up to ${Number(most.toPrecision(2))}`:r.name,box.x,top-10,ink.dim,11);
    let x=box.x+box.w;
    for(const q of [...r.lines].reverse()){
      const s=(q.label?q.label+" ":"")+fixed(q.data[here]!,r.digits)+(q===r.lines.at(-1)?" "+r.unit:"");
      text(c,s,x,top-10,r.lines.length>1?q.color:ink.text,11,"right",MONO);x-=c.measureText(s).width+9;
    }
  });
  line(c,"rgba(243,234,216,.34)",1,()=>{c.moveTo(mid,box.y+16);c.lineTo(mid,box.y+box.h-16);});
  const y=box.y+box.h-4,s=(x:number)=>x>=1?`${x} s`:`${round(1000*x)} ms`;
  text(c,"−"+s(-from),box.x,y,ink.dim,10,"left",MONO);text(c,"now",mid,y,ink.dim,10,to?"center":"right",MONO);
  if(to)text(c,"+"+s(to),box.x+box.w,y,ink.dim,10,"right",MONO);
  return()=>all.map(r=>`${r.name} ${r.lines.map(q=>fixed(q.data[round((q.data.length-1)*share)]!,r.digits)).join(", ")} ${r.unit}`).join("; ")+".";
}

// --- The unrolled tube --------------------------------------------------------------------------------------------------------
export type Route={x:number;radius:number;place:number;loop:number}[];
/** The way the air takes now, from the lips to the rim: the stored places in order with the loops of the pressed valves let in.
 *  `behind`: 4 cm past the last valve, wherever the loops have moved it. */
export function route(take:Take,bore:Bore,down:readonly[number,number,number]):{path:Route;length:number;behind:number;loops:{valve:number;from:number;to:number}[]}{
  const path:Route=[],loops:{valve:number;from:number;to:number}[]=[];
  let shift=0,cut=0;
  const chain=take.places.map(([n,x],i)=>({n,x,i})).filter(p=>p.n==="chain");
  for(const p of chain){
    // The air meets the third valve first and the first valve last.
    while(cut<3&&p.x>bore.cuts[cut]!){
      const valve=3-cut;
      if(down[valve-1]!>.5){
        const st=bore.loops[valve-1]!,from=bore.cuts[cut]!+shift,long=st.at(-1)![0]-st[0]![0];
        take.places.forEach(([n,x],i)=>{if(n==="loop"+valve)path.push({x:from+x-st[0]![0],radius:radiusAt(st,x),place:i,loop:valve});});
        loops.push({valve,from,to:from+long});shift+=long;
      }
      cut++;
    }
    path.push({x:p.x+shift,radius:radiusAt(bore.chain,p.x),place:p.i,loop:0});
  }
  return{path,length:bore.total+shift,behind:bore.cuts[2]!+shift+40,loops};
}

const TUBE_AIR={density:1.17,speed:347.5}; // the warm air of the solved tube, on average
/** The wave that runs to the bell and the one that comes back, harmonic by harmonic. The stored places are up to 21 mm apart, which
 *  carries this reading to 5 kHz. `kept`: how much of each harmonic's wave the flare sends back, seen where the bell begins to open
 *  and read from its own stretch of tube, where the pressure is low enough for the air to add up evenly; steady to 3 kHz. */
export function bothWays(r:ReturnType<typeof route>,v:Vibration,hz:number){
  const x=r.path.map(p=>p.x/1000),area=r.path.map(p=>PI*(p.radius/1000)**2),out:Complex[][]=[],back:Complex[][]=[],kept:number[]=[];
  const from=r.path.findIndex(p=>p.x>r.length-420),mouth=r.path.findIndex(p=>p.x>r.length-330)-from;
  for(let n=1;n<12&&n*hz<5000;n++){
    const p=r.path.map(q=>harmonic(Array.from({length:24},(_,j)=>v.air(j/24,q.place)),n)),s=splitWaves(x,area,p,n*hz,TUBE_AIR);
    out.push(s.out);back.push(s.back);
    if(n*hz<3000){const b=splitWaves(x.slice(from),area.slice(from),p.slice(from),n*hz,TUBE_AIR);kept.push(size(b.back[mouth]!)/max(1e-9,size(b.out[mouth]!)));}
  }
  const sum=(z:Complex[][],i:number,phase:number)=>z.reduce((a,q,n)=>a+at(q[i]!,n+1,phase),0);
  return{kept,out:(i:number,phase:number)=>sum(out,i,phase),back:(i:number,phase:number)=>sum(back,i,phase)};
}
/** Pressure along the whole tube, with the range it covers during one vibration, and its course in time at three places. With `ways`
 *  the two waves stand in the place of the range, and what the bell sends back in the place of the courses. `ghost` is the same
 *  vibration of another take, and `versus` says which. */
export function tubeView(c:C,w:number,h:number,r:ReturnType<typeof route>,v:Vibration,phase:number,ghost?:Vibration,versus="",ways?:ReturnType<typeof bothWays>){
  const narrow=w<640,low=h<SHORT,slim=h<SLIM,m={l:narrow?18:34,r:narrow?16:34,t:slim?46:low?58:92},small=slim?0:low?80:narrow?96:min(150,.27*h),W=w-m.l-m.r;
  const X=(x:number)=>m.l+W*x/r.length,tubeH=slim?20:low?34:min(narrow?46:78,.17*h),ty=m.t+tubeH/2;
  // Tube: radius drawn eight tenths of the strip at the rim. Colour is the pressure now.
  const fat=(radius:number)=>max(3.2,tubeH/2*sqrt(radius/61.5));
  // One scale for the tube alone: the breath behind the lips is several times stronger.
  const steps=24,hi=r.path.map(p=>{let q=-1e9;for(let i=0;i<steps;i++)q=max(q,v.air(i/steps,p.place));return q;}),lo=r.path.map(p=>{let q=1e9;for(let i=0;i<steps;i++)q=min(q,v.air(i/steps,p.place));return q;});
  const scale=max(1500,...hi,...lo.map(q=>-q)),wash=c.createLinearGradient(m.l,0,w-m.r,0);
  for(const p of r.path)wash.addColorStop(max(0,min(1,p.x/r.length)),css(shade(v.air(phase,p.place),.62*scale)));
  c.beginPath();r.path.forEach((p,i)=>i?c.lineTo(X(p.x),ty-fat(p.radius)):c.moveTo(X(p.x),ty-fat(p.radius)));
  for(let i=r.path.length-1;i>=0;i--)c.lineTo(X(r.path[i]!.x),ty+fat(r.path[i]!.radius));
  c.closePath();c.fillStyle=wash;c.fill();
  for(const s of [1,-1])line(c,ink.metal,1.6,()=>r.path.forEach((p,i)=>{const y=ty+s*fat(p.radius);if(i)c.lineTo(X(p.x),y);else c.moveTo(X(p.x),y);}));
  // Where neighbouring names would run into each other, the first keeps its word and the others are numbers.
  const mids=r.loops.map(l=>X(.5*(l.from+l.to))),crowded=mids.some((x,i)=>i>0&&x-mids[i-1]!<46);
  r.loops.forEach((l,i)=>{
    line(c,ink.brass,2,()=>{c.moveTo(X(l.from),ty-tubeH/2-5);c.lineTo(X(l.to),ty-tubeH/2-5);});
    text(c,crowded&&i?String(l.valve):`Valve ${l.valve}`,mids[i]!,ty-tubeH/2-14,ink.brass,11,"center");
  });
  text(c,"Lips",m.l,ty+tubeH/2+12,ink.dim,11);text(c,`Bell rim, ${(r.length/1000).toFixed(2)} m`,w-m.r,ty+tubeH/2+12,ink.dim,11,"right");
  // Pressure against distance.
  const keyed=!!ways||!!ghost,room=slim?keyed?26:12:low?keyed?44:28:narrow?ways&&ghost?58:44:58;
  const top=ty+tubeH/2+(slim?20:low?24:narrow?26:34),bottom=h-small-room,H=max(48,bottom-top),y0=top+H/2,Y=(p:number)=>y0-H/2*max(-1.05,min(1.05,p/scale));
  for(const u of [1,.5,0,-.5,-1])line(c,u?ink.hair:ink.faint,1,()=>{c.moveTo(m.l,Y(u*scale));c.lineTo(w-m.r,Y(u*scale));});
  if(!ways){c.beginPath();r.path.forEach((p,i)=>i?c.lineTo(X(p.x),Y(hi[i]!)):c.moveTo(X(p.x),Y(hi[i]!)));for(let i=r.path.length-1;i>=0;i--)c.lineTo(X(r.path[i]!.x),Y(lo[i]!));c.closePath();c.fillStyle="rgba(240,195,106,.11)";c.fill();}
  else for(const [q,color] of [[ways.back,ink.low],[ways.out,ink.brass]] as const)line(c,color,1.8,()=>r.path.forEach((p,i)=>{const y=Y(q(i,phase));if(i)c.lineTo(X(p.x),y);else c.moveTo(X(p.x),y);}));
  if(ghost)line(c,ink.ghost,1.5,()=>r.path.forEach((p,i)=>{const y=Y(ghost.air(phase,p.place));if(i)c.lineTo(X(p.x),y);else c.moveTo(X(p.x),y);}),[5,5]);
  line(c,ink.text,2.2,()=>r.path.forEach((p,i)=>{const y=Y(v.air(phase,p.place));if(i)c.lineTo(X(p.x),y);else c.moveTo(X(p.x),y);}));
  text(c,`+${(scale/1000).toFixed(1)} kPa`,w-m.r,Y(scale)+9,ink.dim,10,"right",MONO);text(c,`−${(scale/1000).toFixed(1)}`,w-m.r,Y(-scale)-9,ink.dim,10,"right",MONO);
  // Under the plot: what is shaded and what each line is, on a second row where the first is full.
  let under=Y(-scale)+12,start=m.l;
  if(!ways&&!narrow&&!low){const s="Shaded: everywhere the pressure goes in one vibration";text(c,s,start,under,ink.dim,11);start+=c.measureText(s).width+22;}
  const key:{name:string;color:string;dash?:number[]}[]=[...(ways?[{name:"Pressure",color:ink.text},{name:"To the bell",color:ink.brass},{name:"Back to the lips",color:ink.low}]:[]),
    ...(ghost?[{name:"With "+versus,color:ink.ghost,dash:[5,4]}]:[])];
  for(const s of key){
    c.font=`11px ${SANS}`;const wide=c.measureText(s.name).width+34;
    if(start>m.l&&start+wide-14>w-m.r){start=m.l;under+=14;}
    line(c,s.color,s.dash?1.5:2.4,()=>{c.moveTo(start,under);c.lineTo(start+14,under);},s.dash);text(c,s.name,start+20,under,s.color,11);start+=wide;
  }
  const told=()=>`In one vibration the pressure goes from ${kpa(min(...lo))} to ${kpa(max(...hi))} along ${(r.length/1000).toFixed(2)} m of tube.${
    ways?` The bell sends back ${ways.kept.map(k=>round(100*min(1,k))).join(", ")} percent of harmonics 1 to ${ways.kept.length}.`:""}`;
  if(slim)return told;
  if(ways){
    const n=ways.kept.length,base=h-28,tall=small-58,step=min(116,W/n);
    text(c,narrow?"Sent back by the bell":"How much of each harmonic the bell sends back",m.l,h-small-8,ink.text,narrow?11:12);
    ways.kept.forEach((k,i)=>{
      const x=m.l+i*step,u=min(1,k);
      c.fillStyle="rgba(240,195,106,.16)";c.fillRect(x,base-tall,step-8,tall);c.fillStyle=ink.low;c.fillRect(x,base-tall*u,step-8,tall*u);
      text(c,`${round(100*u)}${narrow?"":" %"}`,x+(step-8)/2,base-tall-9,ink.text,10,"center",MONO);text(c,String(i+1),x+(step-8)/2,base+11,ink.dim,10,"center",MONO);
    });
    return told;
  }
  // The same vibration in time, at the cup, after the valves and at the bell.
  const spots=[["In the cup",4],["After the valves",r.behind],["Bell throat",r.length-130]] as const,gapX=narrow?14:30,sw=(W-2*gapX)/3,sy=h-small-14;
  spots.forEach(([name,x],i)=>{
    const q=r.path.reduce((a,b)=>abs(b.x-x)<abs(a.x-x)?b:a),left=m.l+i*(sw+gapX),N=120;let peak=20;
    for(let j=0;j<N;j++)peak=max(peak,abs(v.air(j/N,q.place)),ghost?abs(ghost.air(j/N,q.place)):0);
    // How long the steepest front would take for the whole swing, ms.
    const front=(k:Vibration)=>{let most=1e-9,hi=-1e9,lo=1e9;for(let j=0;j<24;j++){const p=k.air(j/24,q.place);most=max(most,k.air((j+1)/24,q.place)-p);hi=max(hi,p);lo=min(lo,p);}return(hi-lo)/most*k.period/24/48;};
    const sy0=sy+(narrow?25:18)+(small-30)/2,SY=(p:number)=>sy0-(small-34)/2*p/peak,SX=(u:number)=>left+sw*u;
    line(c,ink.faint,1,()=>{c.moveTo(left,sy0);c.lineTo(left+sw,sy0);});
    const curve=(k:Vibration)=>()=>{for(let j=0;j<=N;j++){const y=SY(k.air(j/N,q.place));if(j)c.lineTo(SX(j/N),y);else c.moveTo(SX(0),y);}};
    if(ghost)line(c,ink.ghost,1.4,curve(ghost),[4,4]);
    line(c,ink.high,1.9,curve(v));
    c.beginPath();c.arc(SX(phase-Math.floor(phase)),SY(v.air(phase,q.place)),3.2,0,TAU);c.fillStyle=ink.text;c.fill();
    text(c,name,left,sy+4,ink.text,narrow?10:12);
    if(v.peak<150)return;
    text(c,`front ${front(v).toFixed(2)} ms`,left+sw,narrow?sy+17:sy+4,ink.dim,10,"right",MONO);
    if(ghost&&!narrow)text(c,`${front(ghost).toFixed(2)} ms`,left+sw,sy+18,ink.ghost,10,"right",MONO);
  });
  return told;
}

// --- Air in front of the bell -------------------------------------------------------------------------------------------------
export type Lobes={f:number[];angle:number[];lobe:number[][]};
const RHO=1.2041,SOUND=343.23;
/** Harmonics of the flow at the rim, m³/s: [cosine, sine] of each, from one stored vibration. */
export function bellHarmonics(v:Vibration,take:Take){
  const n=take.phases,out:[number,number][]=[],flow=Float64Array.from({length:n},(_,j)=>v.tip(j/n,TIP.bell)*1e-6*2/n);
  if(turns.length!==n)turns=Array.from({length:n},(_,j)=>[cos(TAU*j/n),sin(TAU*j/n)]);
  for(let k=1;k<n/2;k++){let a=0,b=0;for(let j=0;j<n;j++){const q=flow[j]!,t=turns[k*j%n]!;a+=q*t[0];b+=q*t[1];}out.push([a,b]);}
  return out;
}
/** Cosine and sine of each stored phase of a vibration. */
let turns:(readonly[number,number])[]=[];
function lobeAt(l:Lobes,f:number){
  let i=1;while(i<l.f.length-1&&l.f[i]!<f)i++;
  const u=max(0,min(1,(f-l.f[i-1]!)/(l.f[i]!-l.f[i-1]!)));
  return l.lobe.map(r=>r[i-1]!*(1-u)+r[i]!*u);
}
/** Sound power that leaves the bell, W, summed over directions. */
export function radiated(v:Vibration,take:Take,l:Lobes){
  const f0=take.rate/v.period,H=bellHarmonics(v,take),da=PI/l.angle.length;let W=0;
  H.forEach(([a,b],i)=>{
    const w=TAU*f0*(i+1),q2=.5*(a*a+b*b)*w*w,d=lobeAt(l,f0*(i+1));
    l.angle.forEach((t,j)=>{W+=(RHO/(4*PI))**2*q2*d[j]!**2/(RHO*SOUND)*TAU*sin(t)*da;});
  });
  return W;
}
/** What stays from picture to picture at one size: for every point of the picture its place in the table of distances and directions, and how far on towards the next direction it lies. */
let screen:{w:number;h:number;image:ImageData;canvas:HTMLCanvasElement;at:Uint32Array;on:Float32Array;table:Float32Array;wave:Float64Array;reach:number}|undefined;
/** The colours of `shade` from full suction to full pressure in even steps, three bytes each. */
const STEPS=16384;let tones:Uint8ClampedArray|undefined;
function toned(){
  if(!tones){tones=new Uint8ClampedArray(3*(2*STEPS+1));for(let i=0;i<=2*STEPS;i++)tones.set(shade(i/STEPS-1,1),3*i);}
  return tones;
}
/** The pressure field in the plane of the bell's axis. The bell's own size is to scale. */
export function airView(c:C,w:number,h:number,v:Vibration,take:Take,l:Lobes,bore:Bore,phase:number,seats:{name:string;r:number;angle:number;on:boolean}[]){
  // Wide enough for the seat straight ahead and for one behind the bell. The field is the same all round the axis, so the bell stands high where that brings the seat beside it into the picture.
  const reach=4.5,back=max(.55,...seats.map(z=>.25-z.r*cos(z.angle))),k=w/(reach+back),deep=1.7,x0=back*k,y0=max(min(112,h*.4),min(h*.54,h-48-deep*k)),B=2,sw=Math.ceil(w/B),sh=Math.ceil(h/B);
  const far=hypot(reach,(h-y0)/k)+.1,R=Math.ceil(225*far),A=l.angle.length;
  if(!screen||screen.w!==w||screen.h!==h||screen.reach!==k||screen.table.length!==A*R){
    const canvas=document.createElement("canvas");canvas.width=sw;canvas.height=sh;
    const image=new ImageData(sw,sh),at=new Uint32Array(sw*sh),on=new Float32Array(sw*sh);
    for(let j=0;j<sh;j++)for(let i=0;i<sw;i++){
      const x=(B*(i+.5)-x0)/k,y=(B*(j+.5)-y0)/k,q=min(R-1,round(hypot(x,y)/far*R)),t=max(0,min(A-1.001,Math.atan2(abs(y),x)/PI*A-.5)),z=t|0,m=j*sw+i;
      at[m]=z*R+q;on[m]=t-z;image.data[4*m+3]=235*min(1,q/R*far/.14);
    }
    screen={w,h,image,canvas,at,on,table:new Float32Array(A*R),wave:new Float64Array(R),reach:k};
  }
  const s=screen,{at,on,table,wave}=s,f0=take.rate/v.period,H=bellHarmonics(v,take);table.fill(0);
  // Pressure times distance, so that a wave keeps its colour as it spreads.
  H.forEach(([a,b],i)=>{
    const n=i+1,om=TAU*f0*n,d=lobeAt(l,f0*n),g=RHO/(4*PI)*om;
    if(hypot(a,b)*g<1e-5)return;
    // The wave of one harmonic at one moment, from the bell outwards: from each distance to the next its phase turns by the same angle.
    const turn=om*far/(R*SOUND),ct=cos(turn),st=sin(turn);let C=g*cos(TAU*n*phase),S=g*sin(TAU*n*phase);
    for(let q=0;q<R;q++){wave[q]=b*C-a*S;const next=C*ct+S*st;S=S*ct-C*st;C=next;}
    for(let z=0,m=0;z<A;z++){const e=d[z]!;for(let q=0;q<R;q++)table[m++]!+=wave[q]!*e;}
  });
  let top=0;for(let q=0;q<R;q++)top=max(top,abs(table[q]!));
  const D=s.image.data,colour=toned(),steps=STEPS/max(.35,top*.8);
  for(let i=0,j=0;i<at.length;i++,j+=4){
    const m=at[i]!,u=on[i]!,p=(table[m]!*(1-u)+table[m+R]!*u)*steps,q=3*((p<-STEPS?0:p>STEPS?2*STEPS:p+STEPS+.5)|0);
    D[j]=colour[q]!;D[j+1]=colour[q+1]!;D[j+2]=colour[q+2]!;
  }
  s.canvas.getContext("2d")!.putImageData(s.image,0,0);
  c.imageSmoothingEnabled=true;c.imageSmoothingQuality="high";c.drawImage(s.canvas,0,0,w,h);
  // The bell in section, to scale.
  const L=bore.total,draw=(sgn:number)=>{for(let x=L-520;x<=L;x+=4){const px=x0+(x-L)/1000*k,py=y0-sgn*radiusAt(bore.chain,x)/1000*k;if(x===L-520)c.moveTo(px,py);else c.lineTo(px,py);}};
  c.beginPath();draw(1);for(let x=L;x>=L-520;x-=4)c.lineTo(x0+(x-L)/1000*k,y0+radiusAt(bore.chain,x)/1000*k);c.closePath();c.fillStyle="#241c28";c.fill();
  for(const g of [1,-1])line(c,ink.metal,3,()=>draw(g));
  // A seat too far to be shown stands at the edge, in its direction from the bell, with an arrow and its name beside it.
  const spots=seats.map(z=>{
    const C=cos(z.angle),S=sin(z.angle),r=min(z.r,(w-24-x0)/max(C*k,1e-6),(h-18-y0)/max(S*k,1e-6)),out=z.r>r*1.02,x=x0+r*C*k,y=y0+r*S*k,below=out&&S>.7,right=!below&&x+60>w,left=!below&&x<48;
    return{on:z.on,name:z.name+(below?" ↓":out?" →":""),x,y,below,right,left};
  });
  c.font=`12px ${SANS}`;
  const named:{from:number;to:number;y:number}[]=[];
  for(const z of spots.sort((a,b)=>Number(a.below)-Number(b.below))){
    // A name at the lower edge stands beside its place. Where it would cover another place or name there, it stands above, as high as it must.
    const {x,y,right,left}=z,wide=c.measureText(z.name).width,free=(from:number,q:number)=>
      !spots.some(o=>o!==z&&o.x+8>from&&o.x-8<from+wide&&abs(o.y-q)<13)&&!named.some(o=>o.to>from&&o.from<from+wide&&abs(o.y-q)<13);
    const below=z.below&&free(x+13,y+4);let up=y-13;
    if(z.below&&!below)while(up>20&&!free(x-wide/2,up))up-=14;
    const from=below?x+13:right?x+8-wide:left?x-6:x-wide/2;named.push({from,to:from+wide,y:below?y+4:up});
    c.beginPath();c.arc(x,y,6,0,TAU);c.fillStyle=z.on?ink.brass:"#17121acc";c.fill();line(c,ink.brass,1.6,()=>c.arc(x,y,6,0,TAU));
    c.shadowColor="#120d15";c.shadowBlur=5;text(c,z.name,below?x+13:right?x+8:left?x-6:x,below?y+4:up,ink.text,12,below||left?"left":right?"right":"center");c.shadowBlur=0;
  }
  const ruler=.5*k;line(c,ink.text,1.5,()=>{c.moveTo(w-24-ruler,h-22);c.lineTo(w-24,h-22);});text(c,"50 cm",w-24-ruler/2,h-33,ink.text,11,"center");
  return()=>`The note leaves the bell at ${f0.toFixed(0)} Hz. One metre away, where it is loudest, the pressure swings by ${Number(top.toPrecision(2))} Pa.`;
}

// --- Resonances ---------------------------------------------------------------------------------------------------------------
export type Slots={from_:number;step:number;z:Record<string,number[]>};
/** Resonances of the tube for a fingering: frequency and height. */
export function peaks(s:Slots,key:string){
  const z=s.z[key]!,out:{hz:number;z:number}[]=[];
  for(let i=1;i<z.length-1;i++)if(z[i]!>z[i-1]!&&z[i]!>=z[i+1]!&&z[i]!>4){
    const a=z[i-1]!,b=z[i]!,d=z[i+1]!,u=.5*(a-d)/(a-2*b+d);out.push({hz:s.from_+s.step*(i+u),z:b-.25*(a-d)*u});
  }
  return out;
}
/** First step of the ladder for a fingering, Hz: B flat 2, lowered 2, 1 and 3 semitones by the three valves. */
const ladder=(key:string)=>116.541*2**(-[...key].reduce((a,k)=>a+[0,2,1,3][Number(k)]!,0)/12);
/** The resonance that a sounding pitch stands on: within a semitone, or none while the lips are on their way from one to another. */
export function under(P:{hz:number;z:number}[],hz:number){
  const p=P.reduce((a,b)=>abs(Math.log(b.hz/hz))<abs(Math.log(a.hz/hz))?b:a);
  return abs(Math.log2(p.hz/hz))<1/12?p:undefined;
}
export const rungOf=(hz:number,key:string)=>max(1,round(hz/ladder(key)));
export function slotView(c:C,w:number,h:number,s:Slots,key:string,v:Vibration|undefined,take:Take,own:number,sounding:boolean){
  const slim=h<SLIM,m={l:w<640?16:86,r:w<640?16:36,t:slim?58:h<SHORT?74:112,b:slim?50:66},top=1500,Z=s.z[key]!,most=150;
  if(w>=640){text(c,"Rung",m.l-18,h-m.b+33,ink.dim,11,"right");if(!slim)text(c,"Cents off",m.l-18,h-m.b+48,ink.dim,11,"right");}
  const X=(f:number)=>m.l+(w-m.l-m.r)*(f-60)/(top-60),Y=(z:number)=>h-m.b-(h-m.b-m.t)*z/most;
  for(const f of [200,400,600,800,1000,1200,1400]){line(c,ink.hair,1,()=>{c.moveTo(X(f),m.t);c.lineTo(X(f),h-m.b);});text(c,f+(f===1400?" Hz":""),X(f),h-m.b+16,ink.dim,11,"center");}
  const P=peaks(s,key),f0=v&&sounding?take.rate/v.period:0;
  // Harmonics of what sounds now, each as tall as the resonance it stands on.
  if(v&&f0){
    const amps:number[]=[];let big=0;
    for(let n=1;n<=9;n++){let a=0,b=0;for(let j=0;j<24;j++){const p=v.tip(j/24,TIP.cup);a+=p*cos(TAU*n*j/24);b+=p*sin(TAU*n*j/24);}amps.push(hypot(a,b));big=max(big,amps.at(-1)!);}
    amps.forEach((a,i)=>{const f=f0*(i+1);if(f>top||!big)return;line(c,ink.high,i?3.5:6,()=>{c.moveTo(X(f),h-m.b);c.lineTo(X(f),h-m.b-(h-m.b-m.t)*.94*a/big);});});
  }
  c.beginPath();c.moveTo(X(60),Y(0));Z.forEach((z,i)=>{const f=s.from_+i*s.step;if(f<=top)c.lineTo(X(f),Y(z));});c.lineTo(X(top),Y(0));c.closePath();c.fillStyle="rgba(240,195,106,.10)";c.fill();
  line(c,ink.brass,2,()=>Z.forEach((z,i)=>{const f=s.from_+i*s.step;if(f>top)return;if(i)c.lineTo(X(f),Y(z));else c.moveTo(X(f),Y(z));}));
  const near=f0?under(P,f0):undefined;
  P.forEach((p,i)=>{
    if(p.hz>top||(w<640&&i>7))return;
    // Its place on the ladder of a B-flat tube names a rung; the lowest resonance stands far below its place and keeps its own name.
    const on=p===near,n=rungOf(p.hz,key),rung=n*ladder(key),off=round(1200*Math.log2(p.hz/rung));
    c.shadowColor="#120d15";c.shadowBlur=6;text(c,pitchName(n>1?rung:p.hz).name,X(p.hz),Y(p.z)-13,on?ink.text:ink.dim,on?16:12,"center");
    text(c,String(n),X(p.hz),h-m.b+33,on?ink.brass:ink.dim,on?14:11,"center",MONO);c.shadowBlur=0;
    if(n>1&&w>=640&&!slim)text(c,(off<0?"−":"+")+abs(off),X(p.hz),h-m.b+48,on?ink.text:ink.dim,10,"center",MONO);
  });
  if(sounding&&own>60&&own<top){
    const x=X(own),y=m.t-(slim?24:10);line(c,ink.low,1.6,()=>{c.moveTo(x,y+8);c.lineTo(x,h-m.b);},[3,5]);
    text(c,"the lips alone",x+(own>1000?-6:6),y,ink.low,11,own>1000?"right":"left");
  }
  return()=>`The tube answers at ${listed(P.filter(p=>p.hz<=top).map(p=>p.hz.toFixed(0)))} Hz.${near?` The note, ${f0.toFixed(0)} Hz, stands on rung ${rungOf(near.hz,key)}.`:""}`;
}

// --- Colour of the sound ------------------------------------------------------------------------------------------------------
function levels(v:Vibration,take:Take,field:number,l?:Lobes){
  const n=take.phases,f0=take.rate/v.period,out:number[]=[];
  for(let k=1;k<n/2;k++){
    let a=0,b=0;for(let j=0;j<n;j++){const p=v.tip(j/n,field);a+=p*cos(TAU*k*j/n);b+=p*sin(TAU*k*j/n);}
    out.push(hypot(a,b)*(l?k*lobeAt(l,k*f0)[0]!:1));
  }
  return out;
}
/** One note of a recorded trumpet, blown at two strengths: decibels under its strongest harmonic, and null where a harmonic is lost in the noise. */
export type Recorded={mf:(number|null)[];ff:(number|null)[]};
export function colourView(c:C,w:number,h:number,v:Vibration,take:Take,l:Lobes,sounding:boolean,ghost?:Vibration,versus="",real?:Recorded){
  const m={l:w<640?34:58,r:w<640?14:40,t:h<SHORT?64:118,b:52},rows=[levels(v,take,TIP.cup),levels(v,take,TIP.bell,l)],f0=take.rate/v.period,n=rows[0]!.length;
  // The key stands to the right of the pitch, and what does not fit there goes on lines below. The room for the pitch is that of its longest form, so that the plot stands still.
  const names=[{color:ink.low,name:"In the cup"},{color:ink.high,name:"In front of the bell"},...(ghost?[{color:ink.ghost,name:"Bell: "+versus}]:[]),...(real?[{color:ink.brass,name:"Real trumpet"}]:[])];
  c.font=`11px ${SANS}`;const wide=(s:{name:string})=>c.measureText(s.name).width+32,key:(typeof names)[]=[[]];
  let room=w-m.l-m.r-c.measureText("Harmonics of 0000 Hz").width;
  for(const s of names){if(wide(s)>room&&key.at(-1)!.length){key.push([]);room=w-m.l-m.r;}key.at(-1)!.push(s);room-=wide(s);}
  const foot=18*(key.length-1);m.b+=foot;
  const X=(k:number)=>m.l+(w-m.l-m.r)*(k+.5)/n,Y=(d:number)=>m.t+(h-m.b-m.t)*max(0,min(1,-d/60)),db=(r:number[])=>{const top=max(...r,1e-30);return r.map(x=>20*log10(max(x,1e-30)/top));};
  for(const d of [0,-20,-40,-60]){line(c,ink.hair,1,()=>{c.moveTo(m.l,Y(d));c.lineTo(w-m.r,Y(d));});text(c,d?`−${-d}`:"0 dB",m.l-8,Y(d),ink.dim,10,"right",MONO);}
  const sets=rows.map((r,i)=>({d:db(r),color:names[i]!.color}));
  // In a rest there is no strongest harmonic to measure from, so no bars are drawn.
  if(ghost&&sounding)line(c,ink.ghost,1.8,()=>db(levels(ghost,take,TIP.bell,l)).forEach((d,k)=>k?c.lineTo(X(k)+5,Y(d)):c.moveTo(X(k)+5,Y(d))),[5,5]);
  if(sounding)sets.forEach((s,i)=>{
    const dx=i?5:-5;s.d.forEach((d,k)=>line(c,s.color,w<640?4:7,()=>{c.moveTo(X(k)+dx,h-m.b);c.lineTo(X(k)+dx,Y(d));}));
  });
  // From the softer blow to the louder one: how far each harmonic of the real note reaches.
  if(real)for(let k=0;k<n;k++){
    const a=real.mf[k],b=real.ff[k];if(a==null||b==null)continue;
    const x=X(k)+5,r=w<640?5:8,top=Y(max(a,b)),low=Y(min(a,b));
    c.fillStyle="rgba(240,195,106,.34)";c.fillRect(x-r,top,2*r,low-top);
    for(const y of [top,low])line(c,ink.brass,2,()=>{c.moveTo(x-r,y);c.lineTo(x+r,y);});
  }
  if(real&&sounding&&!real.mf.length)text(c,"The recorded notes run from C4 to B5",w-m.r,m.t-14,ink.brass,11,"right");
  for(let k=0;k<n;k++)if(w>=640||k%2===0)text(c,String(k+1),X(k),h-m.b+15,ink.dim,11,"center",MONO);
  text(c,sounding?`Harmonics of ${f0.toFixed(0)} Hz`:"No note sounds",m.l,h-14-foot,ink.dim,11);
  key.forEach((part,i)=>{
    const y=h-14-foot+18*i;let x=w-m.r;
    for(const s of [...part].reverse()){text(c,s.name,x,y,ink.text,11,"right");c.fillStyle=s.color;c.fillRect(x-wide(s)+16,y-4,9,9);x-=wide(s);}
  });
  const list=(d:number[])=>d.slice(0,10).map(x=>round(-x)).join(", ");
  return()=>sounding?`Harmonics 1 to 10 of ${f0.toFixed(0)} Hz in front of the bell, in decibels under the strongest: ${list(sets[1]!.d)}.${
    ghost?` With ${versus}: ${list(db(levels(ghost,take,TIP.bell,l)))}.`:""}`:"No note sounds.";
}

// --- The metal of the bell ----------------------------------------------------------------------------------------------------
export type Wall={take:Take;v:Vibration;name:string;color:string};
/** How many times too large the motion of the metal is drawn. The same for every metal, so that two can be compared by eye. */
export const SWELL=2000;
/** The bell's outline and mode shapes at places close enough for a smooth line: the solver's places, joined. */
const fine=new WeakMap<Bell,{from:number[];radius:number[];modes:{along:number[];out:number[]}[]}>();
function fineBell(bore:Bore,bell:Bell){
  const have=fine.get(bell);if(have)return have;
  const wall=smoothRadius(bore.chain),d=bell.from_rim,last=d.length-1,spots:number[]=[];
  for(let i=0;i<last;i++)for(let j=0;j<4;j++)spots.push(i+j/4);
  spots.push(last);
  const at=(a:number[])=>spots.map(s=>{const i=min(last-1,s|0);return a[i]!+(a[i+1]!-a[i]!)*(s-i);}),from=at(d);
  const made={from,radius:from.map(x=>wall(bore.total-x)),modes:bell.modes.map(e=>({along:at(e.along),out:at(e.out)}))};
  fine.set(bell,made);return made;
}
const rimAt=(q:Wall,phase:number)=>q.take.bell.modes.reduce((a,_,m)=>a+q.v.bell(phase,m),0);
/** The solved motion of the bell: its section, the rim in time, and the rim's motion at each harmonic beside the metal's own rings. */
export function wallView(c:C,w:number,h:number,bore:Bore,q:Wall,phase:number,sounding:boolean,ghost?:Wall){
  // On a phone on its side the metal stands beside its harmonics, everywhere else above them.
  const slim=h<SLIM,narrow=w<700&&!slim,short=h<SHORT,edge=slim?.45*w:0,low=slim?h-28:(narrow?.34:short?.42:.3)*h,foot=slim?h-4:h-low,side=slim?w-edge:narrow?0:min(330,.3*w),bell=q.take.bell,L=bore.total,reach=bell.from_rim[0]!;
  // Section, to scale, with the motion enlarged.
  const m={l:narrow?20:slim?24:40,r:narrow?34:slim?20:54,t:short?44:112},W=w-side-m.l-m.r,H=foot-m.t-18,k=min(W/(reach+14),H/134),x1=m.l+W,y0=m.t+H/2,big=SWELL/1000*k;
  const {from,radius,modes}=fineBell(bore,bell),shape=(p:number)=>{
    const a=modes.map((_,j)=>q.v.bell(p,j));
    return radius.map((r,i)=>{let along=0,out=0;modes.forEach((e,j)=>{along+=a[j]!*e.along[i]!;out+=a[j]!*e.out[i]!;});return[x1-from[i]!*k+along*big,r*k+out*big] as const;});
  };
  const outline=(p:readonly (readonly [number,number])[],s:number)=>()=>p.forEach(([x,r],i)=>i?c.lineTo(x,y0-s*r):c.moveTo(x,y0-s*r));
  const still=radius.map((r,i)=>[x1-from[i]!*k,r*k] as const),now=shape(phase);
  c.beginPath();outline(now,1)();for(let i=now.length-1;i>=0;i--)c.lineTo(now[i]![0],y0+now[i]![1]);c.closePath();c.fillStyle="#241c28";c.fill();
  for(let j=0;j<24;j++){const p=shape(j/24);for(const s of [1,-1])line(c,css(hex(q.color),.1),2,outline(p,s));}
  for(const s of [1,-1]){line(c,ink.faint,1.2,outline(still,s),[4,5]);line(c,q.color,narrow?2.6:3.6,outline(now,s));}
  for(const d of bell.braces){
    const x=x1-d*k,r=radiusAt(bore.chain,L-d)*k;
    c.beginPath();c.moveTo(x,y0+r+5);c.lineTo(x-7,y0+r+17);c.lineTo(x+7,y0+r+17);c.closePath();c.fillStyle=ink.dim;c.fill();
    if(!narrow)text(c,"brace",x,y0+r+28,ink.dim,11,"center");
  }
  const peak=(g:Wall)=>{let a=0;for(let j=0;j<24;j++)a=max(a,abs(rimAt(g,j/24)));return a;},mine=peak(q),theirs=ghost?peak(ghost):0;
  text(c,`Motion drawn ${SWELL.toLocaleString("en-US")} times too large`,m.l,foot-(narrow?28:8),ink.dim,11);
  // The rim over two vibrations.
  const box=narrow||slim?undefined:{x:w-side+18,y:m.t+26,w:side-44,h:min(170,H-(short?60:100))},most=max(1,mine,theirs)*1.08;
  if(box){
    const N=160,mid=box.y+box.h/2,X=(u:number)=>box.x+box.w*u,Y=(a:number)=>mid-box.h/2*a/most,course=(g:Wall)=>()=>{for(let j=0;j<=N;j++){const y=Y(rimAt(g,phase+2*(j/N-1)));if(j)c.lineTo(X(j/N),y);else c.moveTo(X(0),y);}};
    text(c,"Rim, forward and back",box.x,box.y-14,ink.text,12);text(c,`±${mine.toFixed(mine<1?2:1)} µm`,box.x+box.w,box.y-14,ink.text,12,"right",MONO);
    line(c,ink.faint,1,()=>{c.moveTo(box.x,mid);c.lineTo(box.x+box.w,mid);});
    if(ghost)line(c,ghost.color,1.5,course(ghost),[5,4]);
    line(c,q.color,2,course(q));
    let y=box.y+box.h+22;
    for(const g of ghost?[q,ghost]:[q]){
      c.fillStyle=g.color;c.fillRect(box.x,y-4,10,8);text(c,g.name,box.x+18,y,ink.text,12);
      text(c,`${g.take.bell.grams.toFixed(0)} g`,box.x+box.w,y,ink.dim,11,"right",MONO);y+=20;
    }
  }
  // Each harmonic of the note, as far as it moves the rim. Triangles mark where the metal rings by itself.
  const f0=q.take.rate/q.v.period,top=4400,base=h-34,crown=h-low+30,from0=edge+m.l+34,X=(f:number)=>from0+(w-from0-(narrow?16:40))*f/top,Y=(a:number)=>base-(base-crown)*max(0,min(1,(log10(max(a,1e-9))+3)/4.1));
  for(const [a,name] of [[10,"10 µm"],[1,"1"],[.1,"0.1"],[.01,"0.01"]] as const){line(c,ink.hair,1,()=>{c.moveTo(from0,Y(a));c.lineTo(X(top),Y(a));});text(c,name,from0-6,Y(a),ink.dim,10,"right",MONO);}
  for(let f=1000;f<=4000;f+=1000)text(c,f+(f===4000?" Hz":""),X(f),base+15,ink.dim,11,"center");
  const sticks=(g:Wall,dx:number,width:number)=>{
    const f=g.take.rate/g.v.period;
    for(let n=1;n<12&&n*f<=top;n++){
      let a=0,b=0;for(let j=0;j<24;j++){const r=rimAt(g,j/24)/12;a+=r*cos(TAU*n*j/24);b+=r*sin(TAU*n*j/24);}
      const s=hypot(a,b);if(s>1e-3)line(c,g.color,width,()=>{c.moveTo(X(n*f)+dx,base);c.lineTo(X(n*f)+dx,Y(s));});
    }
  };
  if(ghost)sticks(ghost,4,2.5);sticks(q,ghost?-3:0,narrow?4:6);
  for(const g of ghost?[ghost,q]:[q])for(const e of g.take.bell.modes)if(e.hz<top){
    const x=X(e.hz);c.beginPath();c.moveTo(x,crown-8);c.lineTo(x-6,crown-19);c.lineTo(x+6,crown-19);c.closePath();
    // A name stands on the side where the other metal has no triangle.
    const left=e.hz>.75*top||!!ghost?.take.bell.modes.some(o=>o.hz>e.hz&&X(o.hz)-x<90);
    if(g===q){c.fillStyle=g.color;c.fill();if(!narrow&&!slim||e===g.take.bell.modes[0]&&!left)text(c,`rings at ${e.hz.toFixed(0)} Hz`,x+(left?-11:11),crown-15,ink.text,11,left?"right":"left");}else line(c,g.color,1.5,()=>{c.moveTo(x,crown-8);c.lineTo(x-6,crown-19);c.lineTo(x+6,crown-19);c.closePath();});
  }
  text(c,sounding?`How far the rim moves at the harmonics of ${f0.toFixed(0)} Hz`:"No note sounds",narrow?m.l:X(top),h-low-8,ink.dim,11,narrow?"left":"right");
  const far=(a:number)=>a.toFixed(a<1?2:1);
  return()=>sounding?`At ${f0.toFixed(0)} Hz the rim moves ${far(mine)} micrometres each way${ghost?`, and ${far(theirs)} with ${ghost.name}`:""}. By itself this metal rings at ${
    listed(bell.modes.filter(e=>e.hz<top).map(e=>e.hz.toFixed(0)))} Hz.`:"No note sounds.";
}
const hex=(s:string)=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16));

// --- Where the breath goes ----------------------------------------------------------------------------------------------------
/** Watts over one vibration. The tube gets what the jet carries and what the lips push into the cup as they swing: width x (arm x velocity) of the pair, as in flap_valve.rs. */
export function budget(v:Vibration,take:Take,l:Lobes,lungs:number,{flaps:{width,hinge:[x,y]}}:Bore){
  const n=take.phases,swing=n*take.rate/v.period/12;let flow=0,lip=0,tube=0;
  const arm=(j:number)=>[v.tip(j/n,TIP.out)-x,v.tip(j/n,TIP.gap)-y] as const;
  for(let j=0;j<n;j++){
    const u=v.tip(j/n,TIP.jet)*1e-6/n,[px,py]=arm(j),[a,b,c,d]=[arm(j-2),arm(j-1),arm(j+1),arm(j+2)];
    const speed=(k:0|1)=>swing*(8*(c![k]-b![k])-d![k]+a![k]),push=1e-9*width*(px*speed(1)-py*speed(0))/n;
    flow+=u;lip+=u*v.tip(j/n,TIP.mouth);tube+=(u+push)*v.tip(j/n,TIP.cup);
  }
  const sound=radiated(v,take,l);
  return{flow,breath:lungs*flow,mouth:lip,tube:max(0,tube),sound};
}
/** Two digits, because the pressures stored with a finished take are rounded to about half a percent. */
const two=(x:number)=>x>=99.5?String(Number(x.toPrecision(2))):x.toPrecision(2);
const watts=(p:number)=>p>=1?`${two(p)} W`:p>=1e-3?`${two(1000*p)} mW`:`${two(1e6*p)} µW`;
export function powerView(c:C,w:number,h:number,b:ReturnType<typeof budget>|undefined,drive:Float32Array,past:Float32Array){
  const narrow=w<640,slim=h<SLIM,m={l:narrow?16:44,r:narrow?16:44,t:h>=SHORT?112:slim?54:narrow?46:56},y1=slim?h-8:h-26,H=slim?0:min(78,h*.2);
  let told=()=>"No breath is moving.";
  if(b&&b.breath>1e-3){
    const names=["Breath from the lungs","Reaches the lips","Goes into the tube","Leaves as sound"],values=[b.breath,b.mouth,b.tube,b.sound],colors=[ink.low,ink.flesh,ink.brass,ink.high];
    const each=min(58,(y1-H-(slim?0:24)-m.t)/4),bar=max(3,each-27),W=w-m.l-m.r;
    values.forEach((p,i)=>{
      const y=m.t+i*each,len=max(1.5,min(W,W*p/b.breath));
      c.fillStyle=ink.hair;c.fillRect(m.l,y+17,W,bar);c.fillStyle=colors[i]!;c.fillRect(m.l,y+17,len,bar);
      text(c,names[i]!,m.l,y+7,ink.text,12);text(c,`${watts(p)}  ·  ${two(100*p/b.breath)} %`,w-m.r,y+7,ink.text,12,"right",MONO);
    });
    told=()=>names.map((s,i)=>`${s} ${watts(values[i]!)}, ${two(100*values[i]!/values[0]!)} percent`).join("; ")+".";
  }else text(c,"No breath is moving",m.l,m.t+20,ink.dim,13);
  if(slim)return told;
  // Lung pressure over the last seconds.
  const most=max(4000,...past);
  line(c,ink.faint,1,()=>{c.moveTo(m.l,y1);c.lineTo(w-m.r,y1);});
  c.beginPath();c.moveTo(m.l,y1);past.forEach((p,i)=>c.lineTo(m.l+(w-m.l-m.r)*i/(past.length-1),y1-H*max(0,p)/most));c.lineTo(w-m.r,y1);c.closePath();c.fillStyle="rgba(98,173,255,.25)";c.fill();
  line(c,ink.low,1.8,()=>past.forEach((p,i)=>{const x=m.l+(w-m.l-m.r)*i/(past.length-1),y=y1-H*max(0,p)/most;if(i)c.lineTo(x,y);else c.moveTo(x,y);}));
  text(c,"Pressure in the lungs, last 4 s",m.l,y1-H-12,ink.dim,11);text(c,kpa(drive[DRIVE.lungs]!),w-m.r,y1-H-12,ink.text,11,"right",MONO);
  return told;
}

// --- The piece ----------------------------------------------------------------------------------------------------------------
const STEP:Record<string,number>={C:0,D:2,E:4,F:5,G:7,A:9,B:11};
export const midi=(name:string)=>{const q=/^([A-G])(b|#)?(\d)/.exec(name)!;return 12*(Number(q[3])+1)+STEP[q[1]!]!+(q[2]==="b"?-1:q[2]==="#"?1:0);};
export const pretty=(name:string)=>name.replace("'","").replace("b","♭").replace("#","♯");
export function rollView(c:C,w:number,h:number,take:Take,t:number,phrases:readonly Phrase[],light:{line:string;now:string;past:string;next:string;text:string}){
  const X=(s:number)=>w*s/take.seconds,lo=63,hi=81,Y=(n:number)=>h-9-(h-20)*(n-lo)/(hi-lo);
  for(const p of phrases)line(c,light.line,1,()=>{c.moveTo(X(p.at),4);c.lineTo(X(p.at),h-4);});
  for(const [a,b,name] of take.score){
    const on=t>=a&&t<b,y=Y(midi(name));c.fillStyle=on?light.now:b<=t?light.past:light.next;
    c.beginPath();c.roundRect(X(a),y-(on?4:2.5),max(2,X(b)-X(a)),on?8:5,2.5);c.fill();
  }
  // The longest rest, named inside itself: on two lines where one would run over the notes beside it.
  let rest=[0,0];take.score.forEach(([,b],i)=>{const next=take.score[i+1]?.[0]??b;if(next-b>rest[1]!-rest[0]!)rest=[b,next];});
  const mid=X((rest[0]!+rest[1]!)/2),words=X(rest[1]!-rest[0]!)<72?["organ","alone"]:["organ alone"];
  words.forEach((s,i)=>text(c,s,mid,h/2+13*(i-(words.length-1)/2),light.text,11,"center"));
  line(c,light.now,1.6,()=>{c.moveTo(X(t),2);c.lineTo(X(t),h-2);});
}
export type Phrase={at:number;end:number;name:string};
