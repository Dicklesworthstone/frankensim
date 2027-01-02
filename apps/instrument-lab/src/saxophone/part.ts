import {clamp,nameOf,writtenName,score,type Event} from "./card";
import {context} from "./charts";
import {duration,figureAt,figures} from "./take";

// A listening part, without an inferred metre. Keep notes fixed on the
// page while playing. Hit testing uses the exact centres just drawn.
type Head={event:Event;x:number;y:number;step:number;sign:string;space:number};
const gold="#ffd185",paper="#f6f1de",aqua="#82deca";
// Use the same engraved outlines as oboeScore.ts, in tenths of a space.
const signs:Record<string,Path2D>={
  clef:new Path2D("M1 9 C-12 5 -8 -10 2 -10 C22 -10 18 15 -1 15 C-14 15 -19 6 -19 -2 C-19 -17 6 -26 6 -38 C6 -44 -6 -36 -5 -23 L3 21 C5 36 -11 34 -12 26 C-13 18 -3 18 -3 24 Q-3 29 -9 28 C-7 32 3 32 1 21 L-7 -22 C-10 -36 -5 -44 2 -48 C16 -33 4 -24 -5 -15 C-23 1 -14 14 -1 13 C12 12 14 -4 2 -4 C-5 -4 -8 4 1 8 Z"),
  "♯":new Path2D("M-3 -12H-1.8V14H-3Z M2 -14H3.2V12H2Z M-5.5 -4L5.5 -8V-4.5L-5.5 -.5Z M-5.5 4.5L5.5 .5V4L-5.5 8Z"),
  "♭":new Path2D("M-3 -17H-1.6V-2C6 -10 12 0 -3 7Z M-1.6 4.5Q6 -1 -1.6 -1.2Z"),
  "♮":new Path2D("M-3.5 -13H-2V-4L3.5 -6V13H2V4L-3.5 6Z M-2 -1V3L2 1V-3Z"),
};
function pitch(n:Event,shift:number){
  const midi=n.midi+shift,name=shift?writtenName(n.midi):nameOf(n.midi);
  // Treble clef. Step zero is E4, the bottom line.
  const step=(Math.floor(midi/12)-5)*7+"CDEFGAB".indexOf(name[0]!)-2;
  return {event:n,step,sign:name.slice(1,-1),x:0,y:0,space:0};
}
const parts=[0,2].map(shift=>score.map(n=>pitch(n,shift)));

export function part(canvas:HTMLCanvasElement,t:number,written:boolean,loop:number[]|null){
  const {g,w,h}=context(canvas);
  if(!w||!h)return [];
  const line=(x:number,y:number,b:number,z:number,colour:string,size=1)=>{
    g.beginPath();g.moveTo(x,y);g.lineTo(b,z);g.strokeStyle=colour;g.lineWidth=size;g.stroke();
  };
  const figure=figureAt(t);
  const count=w<605?1:w<1030?2:3;
  const first=Math.floor(figures.indexOf(figure)/count)*count;
  const page=figures.slice(first,first+count);
  const heads=parts[+written]!.filter(p=>p.event.group>=page[0]!.group&&p.event.group<=page.at(-1)!.group);
  const top=Math.max(6.02,...heads.map(n=>n.step/2+1.74));
  const bottom=Math.max(2.38,...heads.map(n=>1.18-n.step/2));
  const space=Math.min(11.5,(h-17)/(top+bottom),w/(4.8+2.5*page.length+heads.length*2.85));
  const low=(h-17+space*(top-bottom))/2;
  const pitchY=(step:number)=>low-step*space/2;
  const x0=4.3*space;
  const glyph=(symbol:string,x:number,y:number,tone:string)=>{
    g.save();g.translate(x,y);g.scale(space/10,space/10);
    g.fillStyle=tone;g.fill(signs[symbol]!,symbol==="♮"||symbol==="♭"?"evenodd":"nonzero");g.restore();
  };
  for(let j=0;j<=8;j+=2)line(0,pitchY(j),w,pitchY(j),"#7d9fa170",.8);
  g.lineJoin="round";g.lineCap="round";
  glyph("clef",space*2.23,pitchY(2),"#c4d6d1");

  // Reserve room for an accidental on the narrowest phone. Divide
  // the rest by time, shortening the long waits for the other part.
  const delta=(j:number)=>{
    const n=heads[j]!.event,next=heads[j+1]?.event;
    return next&&next.group===n.group?next.start-n.start:n.end-n.start+.07;
  };
  const weights=heads.map((_,i)=>clamp(delta(i),.06,.65));
  const unit=Math.max(0,w-x0-space*(2.5*page.length+2.85*heads.length+.5))/weights.reduce((a,b)=>a+b,0);
  let left=x0;
  for(const [i,p] of heads.entries()){
    const n=p.event;
    if(heads[i-1]?.event.group!==n.group){
      const here=n.group===figure.group;
      g.fillStyle=here?aqua:"#89a4a7";g.font="500 "+clamp(1.4*space,9,12)+"px Jet, monospace";
      g.textAlign="center";g.textBaseline="middle";
      g.fillText(n.group,left+space,Math.max(6,pitchY(8)-space*1.13));
      line(left+space,pitchY(8),left+space,low,here?"#73cbb699":"#77949669");
      left+=2.5*space;
    }
    p.x=left+space*1.79;p.y=pitchY(p.step);
    p.space=2.85*space+unit*weights[i]!;
    left+=p.space;
  }
  const changes=new Map<number,string>();
  for(const [i,p] of heads.entries()){
    const {x,y,step,sign,event:n}=p,prev=heads[i-1];
    const sounding=n.start<=t&&t<n.end;
    const tone=sounding?gold:t>=n.end?"#9bb7b9":paper;
    if(sounding){
      g.fillStyle="#ffc26229";g.beginPath();g.roundRect(x-1.12*space,0,2.24*space,h-16,4);g.fill();
    }
    for(let j=10;j<=step;j+=2)line(x-space,pitchY(j),x+space,pitchY(j),tone,.82);
    for(let j=-2;j>=step;j-=2)line(x-space,pitchY(j),x+space,pitchY(j),tone,.82);
    if(prev?.event.group!==n.group)changes.clear();
    if(sign!==(changes.get(step)??""))glyph(sign||"♮",x-space*1.32,y,tone);
    changes.set(step,sign);
    // The line extending from the head gives the fraction held.
    const span=(p.space-2.32*space)*clamp((n.end-n.start)/delta(i));
    if(span>1)line(x+space*.5,y,x+space*.5+span,y,sounding?gold:"#82decaa6",1.9);
    g.fillStyle=tone;
    g.beginPath();
    if(n.stroke==="slap"){
      g.moveTo(x-space*.76,y);g.lineTo(x,y-space*.56);g.lineTo(x+space*.76,y);g.lineTo(x,y+space*.56);
    }else g.ellipse(x,y,.72*space,.47*space,-.38,0,Math.PI*2);
    g.fill();
    if(n.stroke==="dot"){
      g.beginPath();g.arc(x,y+(step>4?1:-1)*(step%2?1:1.5)*space,.18*space,0,Math.PI*2);g.fill();
    }
  }
  // One tapered arc for the whole connected run. Clear the most
  // distant note, including when the run changes direction.
  for(let i=0;i<heads.length;i++){
    const a=heads[i]!,enter=i===0&&a.event.stroke==="slur";
    let high=a.step,deep=a.step;
    while(heads[i+1]?.event.stroke==="slur"){
      const p=heads[++i]!;
      high=Math.max(high,p.step);deep=Math.min(deep,p.step);
    }
    const b=heads[i]!,leave=i===heads.length-1&&score[b.event.index+1]?.stroke==="slur";
    if(a===b&&!enter&&!leave)continue;
    const side=high+deep>9?1:-1;
    const ax=enter?x0:a.x,bx=leave?w-1:b.x,dx=bx-ax;
    const ay=a.y+side*space,by=b.y+side*space;
    const edge=pitchY(side>0?deep:high)+side*space*1.82;
    const curve=clamp(edge,1,h-17);
    g.beginPath();g.moveTo(ax,ay);
    g.bezierCurveTo(ax+.14*dx,curve,bx-.14*dx,curve,bx,by);
    const inside=curve-side*space*.18;
    g.bezierCurveTo(bx-.14*dx,inside,ax+.14*dx,inside,ax,ay);
    g.fillStyle=t>=a.event.start&&t<b.event.end?gold:paper;g.fill();
  }
  const u=w/duration;
  line(0,h-6,w,h-6,"#87c7c635");
  if(loop)line(loop[0]!*u,h-6,loop[1]!*u,h-6,"#fbd48530",8);
  for(const n of score)line(n.start*u,h-6,n.end*u,h-6,n.start<=t?gold:"#82c2bcaa",3);
  return heads;
}

export function nearest(notes:Head[],x:number){
  let target:Head|undefined;
  for(const n of notes)if(!target||Math.abs(x-n.x)<Math.abs(x-target.x))target=n;
  return target?.event;
}
