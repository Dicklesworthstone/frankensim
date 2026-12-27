import type {Recording} from "./studyArchive.ts";
import type {Region} from "../windAnatomy.ts";
import {contactDiagram,contactForce,digitAt,digitName,jointAngles} from "../windContacts.ts";
import {paper,mint,gold,rose,muted} from "./observatory.ts";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};

const views:Record<Region,[string,string,string]>={
  player:["Overview","One moving air path","Follow the air from the chest to the whistle. Try Next intake, then look inside the mouth. The whistle can ring while the player draws breath."],
  grip:["Hands","Closing a hole","Both thumbs support the tube. The right little finger steadies it as the other fingers lift. Pick a digit to see when its pad meets the rim."],
  joints:["Tendons","A pair of pulls","Coral flexors curl the finger. Mint extensors straighten it. Gold ligaments restrain the joints. The angle readings run from knuckle to fingertip."],
  pad:["Pad","A seal in twelve parts","Each arc is a point around the rim. The last gap can still pass air after the first arc lights up. Step forward from contact to see the pad flatten."],
  balance:["Balance","Who carries the weight?","Look under the tube. The thumbs counter the closing fingers. The lips share the weight, especially with the heavy gold head. A fixed support absorbs brief imbalances."],
  mouth:["Mouth","The start of a note","The tongue presses against the ridge behind the incisors. Pressure can build behind it. Step through the release and watch air reach the windway."],
  seal:["Lips","A seal with two openings","The lips stay against the beak. As the jaw drops, air enters at the corners. The area below combines both openings."],
  chest:["Lungs","Where the air goes","The diaphragm descends as the lungs fill. Recoil helps drive the next note. Volumes count air above the residual volume, with 5 L available at full inspiration."],
};
const get=(id:string)=>document.getElementById(id)!;
const write=(node:Element,s:string)=>{if(node.textContent!==s)node.textContent=s;};
export function playerLesson(refresh:()=>void,seek:(t:number)=>void){
  let region:Region="player",hole=4,record:Recording|undefined,frame=0;
  const panel=get("physiology"),actions=get("actions"),tools=get("tools");
  const diagram=get("diagram") as HTMLCanvasElement;
  const cells=Array.from({length:6},()=>{
    const name=document.createElement("span"),amount=document.createElement("output");
    panel.append(name,amount);
    return (title:string,value:string)=>{write(name,title);write(amount,value);};
  });
  const fingers=()=>region==="grip"||region==="pad"||region==="joints";
  const track=()=>region==="mouth"?1:fingers()?1+hole:0;
  function controls(a:Recording){
    record=a;
    const [,title,detail]=views[region];
    write(get("lesson"),title);write(get("explain"),detail);
    write(get("span"),"Probes · 6 kHz");
    actions.replaceChildren();tools.replaceChildren();
    function add(parent:HTMLElement,s:string,f:()=>void,active?:boolean){
      const b=document.createElement("button");
      b.type="button";b.textContent=s;b.onclick=f;
      if(active!==undefined)b.setAttribute("aria-pressed",String(active));
      parent.append(b);
      return b;
    }
    for(const key of Object.keys(views) as Region[]){
      const b=add(tools,views[key][0],()=>{region=key;controls(a);refresh();},region===key);
      b.dataset.region=key;
    }
    if(fingers())for(let i=1;i<=6;i++){
      const b=add(actions,(i<=3?"L":"R")+(1+(i-1)%3),()=>{hole=i;controls(a);refresh();},hole===i);
      b.dataset.finger=String(i);
    }
    const stops=region==="balance"?a.events.slice(2).flat().sort((x,y)=>x-y):a.events[track()]!;
    if(stops.some(k=>k>0)){
      const move=add(actions,fingers()?"Next contact":region==="balance"?"Next grip change":region==="mouth"?"Next tongue contact":"Next intake",()=>{
        const next=stops.find(k=>k>frame)??stops.find(k=>k>0);
        if(next!==undefined)seek(next/6000);
      });
      move.id="body-moment";
    }
  }
  type Signal=[string,(p:Float32Array)=>number,number,string,string];
  function chart(signals:Signal[],half:number){
    const {w,h,c,line,label,dot}=paper(diagram);
    const count=Math.max(48,Math.round(w*.8)),dy=h/signals.length;
    for(const [j,[name,getValue,max,unit,colour]] of signals.entries()){
      const top=dy*j,bottom=top+dy-15,mid=bottom-(dy-42)*.5;
      const value=getValue(record!.player(frame)!.pose);
      label(name,1,top+11,colour,"left",11);
      label(unit==="N"&&max>0?contactForce(value):value.toFixed(max>50?0:2)+" "+unit,w-1,top+11,colour,"right",11);
      line(0,bottom,w,bottom);
      if(max<0)line(0,mid,w,mid,muted+"55");
      const scale=(v:number)=>max<0?mid+(dy-42)*.5*v/max:bottom-(dy-42)*v/max;
      c.save();c.beginPath();c.rect(0,top+21,w,dy-33);c.clip();
      c.beginPath();
      let pen=false;
      for(let i=0;i<=count;i++){
        const k=frame+Math.round(half*(i/count*2-1));
        const p=k>=0&&k<record!.n*16?record!.player(k)?.pose:undefined;
        if(!p){pen=false;continue;}
        const y=scale(getValue(p));
        if(pen)c.lineTo(w*i/count,y);else c.moveTo(w*i/count,y);
        pen=true;
      }
      c.lineWidth=1.45;c.strokeStyle=colour;c.stroke();c.restore();
      line(w/2,top+22,w/2,bottom,colour+"a4");dot(w/2,scale(value),3,colour);
    }
    label("−"+Math.round(half/6)+" ms",1,h-5);label("Now",w/2,h-5,muted,"center");
    label("+"+Math.round(half/6)+" ms",w-1,h-5,muted,"right");
  }
  function draw(k:number){
    frame=k;
    const state=record!.player(frame);
    if(!state)return;
    const {rig,pose:p}=state;
    const digit=digitAt[hole-1]!,at=8*digit;
    const reading=(i:number,unit:string,digits=2)=>p[i]!.toFixed(digits)+" "+unit;
    const value=(i:number,n:string,v:string)=>cells[i]!(n,v);
    if(fingers()){
      const pressed=p[at+3]!;
      write(get("context"),digitName(digit,rig)+" · "+(pressed>0?"touching":"clear"));
      const cover=p[at+2]!;
      if(region==="pad")contactDiagram(diagram,p[at+1]!,cover,pressed,false,p[99+2*digit]!);
      else chart([["Flexor",b=>b[at+4]!,24,"N",rose],["Extensor",b=>b[at+5]!,16,"N",mint],
        ["Rim force",b=>b[at+3]!,1.6,"N",gold]],600);
      value(0,"MCP · PIP · DIP",jointAngles(rig,digit,p).join("° · ")+"°");
      value(1,"Flexor · extensor",p[at+4]!.toFixed(2)+" · "+reading(at+5,"N"));
      value(2,"Passive torque",reading(at+6,"mN·m"));
      value(3,"Compression",reading(at+1,"mm"));
      value(4,"Rim load",contactForce(pressed));
      value(5,"Rim · vent",Math.round(12*cover)+"/12 · "+Math.round(100*p[144-hole]!)+"% open");
    }else if(region==="balance"){
      const {grams,balance}=record!.source.wall;
      let down=0;
      for(let i=1;i<=8;i++)down+=p[8*i+3]!;
      const jaw=p[82]!-p[90]!;
      write(get("context"),grams.toFixed(1)+" g · centre "+balance.toFixed(1)+" mm from the window");
      chart([["Left thumb",b=>b[3]!,6,"N",mint],["Right thumb",b=>b[75]!,8,"N",gold],
        ["Lips · net lift",b=>b[82]!-b[90]!,-1.1,"N",rose]],1200);
      value(0,"Left thumb",reading(3,"N"));
      value(1,"Right thumb",reading(75,"N"));
      value(2,"Fingers down",down.toFixed(2)+" N");
      value(3,"Lips · net lift",jaw.toFixed(2)+" N");
      value(4,"Left pad",reading(1,"mm"));
      value(5,"Right pad",reading(73,"mm"));
    }else if(region==="mouth"||region==="seal"){
      // The chest can apply suction before the lip corners admit air.
      // Use the same 1 mL/s display resolution as the lung view.
      write(get("context"),p[86]!>0?"Blade touching palate":p[96]!>1?"Drawing breath":"Tongue clear");
      // The blade follows the jaw down on an intake, reaching over 15 mm.
      if(region==="mouth")chart([["Blade gap",b=>b[83]!/(1000*adult.tongue_width_m),16,"mm",rose],
        ["Behind tongue",b=>b[92]!,1900,"Pa",gold],["At windway",b=>b[134]!,1900,"Pa",mint]],420);
      else chart([["Upper lip",b=>b[90]!,1.4,"N",rose],["Lower lip",b=>b[82]!,1.4,"N",gold],
        ["Corners",b=>b[87]!,255,"mm²",mint]],960);
      value(0,"Jaw opening",(9+1000*adult.mandible_lever_m*Math.sin(p[84]!)).toFixed(1)+" mm");
      value(1,"Blade elevation",reading(91,"mm"));
      value(2,"Palate load",contactForce(p[86]!));
      value(3,"Upper · lower lip",p[90]!.toFixed(2)+" · "+reading(82,"N"));
      value(4,"Corner area",p[87]!>0&&p[87]!<.1?"<0.1 mm²":reading(87,"mm²",1));
      value(5,"Intake",p[96]!>0&&p[96]!<1?"<1 mL/s":reading(96,"mL/s",0));
    }else{
      const total=(p[128]!+p[129]!)/1000;
      write(get("context"),(p[96]!>1?"In":p[93]!>1?"Out":"Rest")+" · "+total.toFixed(2)+" L available");
      chart([["Air remaining",b=>(b[128]!+b[129]!)/1000,5,"L",gold],
        ["Draw in",b=>b[96]!/1000,10,"L/s",mint],["Into pipe",b=>b[93]!,650,"mL/s",rose]],3000);
      value(0,"Left · right",p[128]!.toFixed(0)+" · "+reading(129,"mL",0));
      value(1,"Diaphragm travel",reading(133,"mm",1));
      value(2,"Recoil pressure",reading(131,"Pa",0));
      value(3,"Muscle pressure",reading(132,"Pa",0));
      value(4,"Mouth suction",reading(95,"Pa",0));
      value(5,"Windway drive",reading(134,"Pa",0));
    }
  }
  return {controls,draw,view:()=>({region,hole}),select(name:string){
    if(Object.hasOwn(views,name))region=name as Region;
  }};
}
