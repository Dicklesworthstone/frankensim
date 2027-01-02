import {type Frame,type Archive,headAt,colors,names,clamp,accidentals} from "./replay";
import {type Look,type View,type Statistics} from "./stage";
import {brush,byId,button,pressed} from "./score";
import {edge} from "./scopes";

export const initial=():Look=>({focus:"full",layer:"skin",mode:-1,gain:250,wire:true,markers:false,arrows:false});
export const captions:Record<View,[string,string]>={
  body:["The bow drives four strings","Drag to orbit. Zoom with the wheel or pinch. Select Contact to follow the hair and the fingers."],
  player:["Two hands, one bow","Follow a finger as its pad meets a string. Switch layers to see the bones and tendons behind the movement."],
  modes:["The plates in motion","Amber moves out. Green moves in. Colour shows normal velocity from the first twelve modes. Magnification applies to motion alone."],
  bridge:["Where the feet rock","Tap a triangle to follow its principal strain. Amber stretches, green compresses. Display magnification leaves the strain unchanged."],
  inside:["Under the spruce","The bass bar spreads the load along the top. The soundpost links the treble side to the maple back. The top has been lifted for this view."],
  strings:["Stick, release, catch","Green means sticking and gold means sliding. The two edges of the ribbon can let go at different instants."],
  air:["From the stage to your seat","Tap a seat to listen there. The three traces use the same scale, compressed near the peaks to reveal quiet sound."],
  spectrum:["What reaches the listener","Bright ridges are strong partials in the recorded pressure. The lower plot shows the same instant on a linear frequency axis."]
};
export function dashboard(state:()=>{view:View;look:Look;arc:Archive;span:number;band:number},
                           change:()=>void,choose:(field:"band"|"span",value:number)=>void){
  const options=byId("options"),plots=byId("instruments"),legend=byId("legend");
  const label=byId("label"),pitch=byId("pitch"),contact=byId("contact");
  plots.innerHTML='<div id="headline"></div><canvas id="strip"></canvas><div id="numbers"></div><div id="context"></div>';
  const strip=byId<HTMLCanvasElement>("strip");
  const values=Array.from({length:4},()=>{
    const item=document.createElement("div");
    const title=document.createElement("small"),value=document.createElement("b"),unit=document.createElement("i");
    item.append(title,value,unit);byId("numbers").append(item);
    return (s:string,x:string,u:string)=>{title.textContent=s;value.textContent=x;unit.textContent=u};
  });
  function choices(){
    const {view,look,arc:{take:m},band,span}=state();
    options.replaceChildren();
    const menu=(label:string,pairs:[string,string][],current:string,on:(v:string)=>void)=>{
      const el=document.createElement("select");
      el.setAttribute("aria-label",label);
      for(const [key,name] of pairs)el.add(new Option(name,key));
      el.value=current;
      el.onchange=()=>{on(el.value);change()};
      options.append(el);
    };
    function toggle(name:string,key:"markers"|"wire"|"arrows"){
      const b=document.createElement("button");
      b.textContent=name;
      pressed(b,look[key]);
      b.onclick=()=>{look[key]=!look[key];pressed(b,look[key]);change()};
      options.append(b);
    }
    const focus=(pairs:[string,string][])=>menu("Camera",pairs,look.focus,k=>{look.focus=k});
    if(view==="body"){
      focus([["full","Whole viola"],["belly","Body"],["bow","Bow & bridge"],["neck","Fingerboard"],["scroll","Scroll"],["tail","Tailpiece"],["back","Maple back"]]);
      toggle("Contact","markers");
    }else if(view==="player"){
      focus([["full","Player"],["left","Stopping hand"],["right","Bow hand"]]);
      menu("Anatomy",[["skin","Skin"],["tendons","Tendons"],["bones","Bones"]],look.layer,k=>{look.layer=k as Look["layer"]});
      toggle("Contact","markers");
    }else if(view==="inside"){
      focus([["full","Open body"],["post","Soundpost"],["bar","Bass bar"]]);
    }else if(view==="modes"||view==="bridge"){
      menu("Mode",[["-1","12 modes"],...m.frequencies.slice(0,12).map((f,i):[string,string]=>[String(i),
        (i+1)+" · "+f.toFixed(1)+" Hz"])],String(look.mode),k=>{look.mode=Number(k)});
      menu("Motion magnification",[0,1,50,250,750,1500].map(x=>[String(x),x?x+"×":"Fixed"]),String(look.gain),k=>{look.gain=Number(k)});
      toggle("Mesh","wire");
      if(view==="modes")toggle("Vectors","arrows");
    }else if(view==="strings"){
      menu("Contact interval",[2,6,12,24,48].map(ms=>[String(ms),ms+" ms"]),String(span),k=>choose("span",Number(k)));
    }else if(view==="spectrum"){
      menu("Spectrum band",[1500,3000,6000,12000].map(f=>[String(f),"To "+f/1000+" kHz"]),String(band),k=>choose("band",Number(k)));
    }
    const [title,description]=captions[view];
    byId("headline").textContent=title;
    legend.textContent=description;
    strip.setAttribute("aria-label",view==="player"?"Fingertip pressure":"String loads and signed bridge power");
  }
  function meters(frame:Frame,view:View,arc:Archive){
    const {w,h,c}=brush(strip),m=arc.take,r=frame.row;
    const family=view==="player",lanes=family?["1","2","3","4"]:names(m);
    const right=w-67;
    c.font='11px "JetBrains Mono", monospace';c.textBaseline="middle";
    c.fillStyle="#91aaae";
    c.fillText(family?"Left hand · pad force":"Bow load",0,9);
    c.textAlign="right";c.fillText(family?"N":"Bridge · mW",w-1,9);
    const step=(h-20)/4;
    for(let i=0;i<4;i++){
      const force=family?frame.gesture.left[i]!.force:r[i+6]!;
      const yy=21+(i+.5)*step;
      const shade=colors[i]!;
      c.textAlign="left";c.fillStyle=shade;c.font='600 14px Inter,sans-serif';
      c.fillText(lanes[i]!,0,yy);
      c.fillStyle="#283838";c.fillRect(23,yy-3,right-23,6);
      c.fillStyle=shade;c.fillRect(23,yy-3,(right-23)*clamp(force/(family?4:2.3),0,1),6);
      const n=family?force:1000*r[10+i]!;
      c.textAlign="right";c.font='12px "JetBrains Mono",monospace';
      c.fillStyle=Math.abs(n)<.005?"#7d9396":shade;
      c.fillText(n<-.005?"−"+Math.abs(n).toFixed(2):Math.abs(n).toFixed(2),w-1,yy);
    }
  }
  function update(frame:Frame,sample:number,seat:number,stats:Statistics={}){
    const {arc,view,look}=state(),m=arc.take;
    const t=sample/m.rate,r=frame.row,head=m.heads[headAt(m,t)]!;
    const strings=names(m);
    const held=!!head[7]&&head[8]>frame.ms;
    const next=held?head:m.heads.find(h=>h[0]>frame.ms&&h[7]);
    const waiting=next&&next[0]-frame.ms<1500;
    label.textContent="Bar "+head[1]+(held?"":waiting?" · next":" · viola");
    pitch.textContent=held?accidentals(head[7]):waiting?accidentals(next![7]):"Rest";
    const force=r.slice(6,10).reduce((s,y)=>s+y,0);
    const sounding=held?head:waiting?next:undefined;
    contact.textContent=sounding?sounding[9].map(i=>strings[i]!).join(" + ")+" "+(sounding[9].length>1?"strings":"string"):"Bow lifted";
    if(sounding)contact.style.color=colors[sounding[9][0]!]!;else contact.style.color="";
    meters(frame,view,arc);
    const pressure=r[20+(seat?seat+1:0)]!;
    const weight=Math.max(...r.slice(6,10));
    const power=(1000*r.slice(10,14).reduce((a,b)=>a+b,0)).toFixed(2);
    const tag=arc.trace(sample)?.code(sample)??0;
    const band=arc.spectrum(t,seat);
    const n=band?.indexOf(Math.max(...band))??0;
    const mode=look.mode;
    const flow=(v:number[])=>v.reduce((a,x,i)=>a+(mode===-1||mode===i?1e6*x*r[36+i]!:0),0);
    const holes=m.volume.holes;
    const data:[string,string,string][]=[
      ["Bow speed",Math.abs(r[1]!).toFixed(2),"m/s"],
      ["Load",force.toFixed(2),"N"],
      ["Rosin ΔT",Math.max(...r.slice(14,18)).toFixed(1),"°C"],
      ["Pressure",(1000*pressure).toFixed(2),"mPa"]
    ];
    let detail="Pressure at the left capsule of the main pair. Levels are 10 ms RMS.";
    if(seat)detail="Pressure at the selected seat, measured over 10 ms.";
    if(view==="player"){
      data[1]=["Grip load",frame.gesture.pressure.toFixed(2),"N"];
      data[2]=["Hand position",(frame.gesture.station*1000).toFixed(0),"mm"];
      data[3]=["Bow travel",(r[0]!*1000).toFixed(0),"mm"];
      detail="Hand position is measured from the nut. Bow travel is measured from the frog.";
    }else if(view==="modes"){
      data[0]=["Peak speed",((stats.velocity??0)*1000).toFixed(1),"mm/s"];
      data[1]=["Into the body",power,"mW"];
      data[2]=["Top flow",flow(m.volume.top).toFixed(1),"mL/s"];
      data[3]=["Back flow",flow(m.volume.back).toFixed(1),"mL/s"];
      detail=mode<0?"The twelve lowest resonances are shown. All "+m.frequencies.length+" modes contribute to the sound.":
        "Mode "+(mode+1)+" · "+m.frequencies[mode]!.toFixed(2)+" Hz. Only this mode is drawn. The sound keeps the whole ensemble of modes.";
    }else if(view==="inside"||view==="air"){
      data[0]=["Bass f-hole",flow(holes[0]!.flow).toFixed(1),"mL/s"];
      data[1]=["Treble f-hole",flow(holes[1]!.flow).toFixed(1),"mL/s"];
      data[2]=["Through wood",(flow(m.volume.top)+flow(m.volume.back)+flow(m.volume.rib)).toFixed(1),"mL/s"];
      detail="Signed volume rates from the first twelve modes. Positive flow leaves the body.";
    }else if(view==="bridge"){
      const f=stats.strain;
      data[0]=[f?.locked?"Pinned triangle":"Peak triangle",String((f?.id??0)+1),""];
      data[1]=["Principal I",(f?.value??0).toFixed(2),"µε"];
      data[2]=["Principal II",(f?.other??0).toFixed(2),"µε"];
      data[3]=["Into body",power,"mW"];
      detail="Strain is a change of length per unit length in the bridge plane. One microstrain is a part per million.";
    }else if(view==="strings"){
      const tr=arc.trace(sample);
      data[0]=["Bridge edge",edge(tag),""];
      data[1]=["Other edge",edge(tag>>2),""];
      data[3]=["Traction",(tr?.at(sample,0)??0).toFixed(3),"N"];
      detail="The edge flags are saved every 10.42 µs on the most loaded string. Force and speed are sampled at 6 kHz.";
    }else if(view==="spectrum"){
      data[0]=["Strongest bin",band?.[n]?(n*m.rate/8192).toFixed(0):"—","Hz"];
      data[1]=["Peak",band?.[n]?(band[n]!/2).toFixed(1):"—","dB"];
      detail="Each column uses 8,192 pressure samples, 20 ms apart. Horizontal spacing in the history is time, vertical spacing is pitch.";
    }
    data.forEach((a,i)=>values[i]!(...a));
    if(held&&head[10])detail="Printed "+accidentals(head[10])+" · played an octave higher, following the reference.";
    else if(!held&&!waiting&&next&&weight<.0001)detail="The viola rests. Its next entry is in bar "+next[1]+".";
    byId("context").textContent=detail;
  }
  return {update,choices};
}
