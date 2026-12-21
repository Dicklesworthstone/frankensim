import {ticksPerSecond as hz,type Command,type Note} from "./jig.ts";
import {mouthPressure} from "../windBoundary.ts";
export {mouthPressure};

// Finger motor commands lead the written gesture by 13 1/3 ms. Use
// the same lead in the workshop. Actual contact still depends on load.
export const fingerLead=5;

// These are eight individually conducted strains. Each number is one bar
// in the 375 Hz native player clock. Expansion at the end of a sentence
// borrows time from the run before it. No microtiming randomisation.
const pulse=[
 [326,317,320,329,316,315,313,330],
 [315,314,326,321,316,312,317,336],
 [324,333,307,311,319,322,316,327],
 [316,321,311,315,317,328,312,344],
 [320,313,313,322,319,316,311,328],
 [322,314,317,324,319,314,315,333],
 [323,330,310,311,312,323,314,328],
 [320,331,306,311,319,332,330,373],
];
// Delay of each new downbeat relative to the undivided conducting
// plan, read in phrases against the recorded pulse. The last double
// bar belongs to our ending. We don't chase the next tune in the set.
const returnAt=[
   0, 8,14,18,24,29,34,35,
  41,42,37,37,35,33,36,33,
  26,20,16,25,34,39,43,40,
  42,40,51,50,52,59,55,60,
  38,43,49,42,42,52,54,52,
  66,68,68,76,67,75,73,80,
  81,69,72,75,80,83,74,70,
  77,64,60,67,76,88,82,80,0
];
const groups=[
  [1.16,.78,1.06,1.09,.83,1.08],
  [1.04,.88,1.08,1.14,.85,1.01],
  [1.24,.84,.92,1.01,.92,1.07],
  [1.12,.95,.93,1.17,.76,1.07],
  [1.08,.85,1.07,1.25,.89,.86],
];
export function variation(notes:Note[]){
  // Repeated E, a turned descent in the second half and the octave
  // displaced return to D are heard differently on the two circuits.
  const sample=(name:string)=>({...notes.find(n=>n.name===name)!});
  for(const n of [...notes]){
    const {beat:j,bar:b}=n;
    const change=(key:string)=>{
      const {name,mask,pressure}=sample(key);
      Object.assign(n,{name,mask,pressure});
    };
    const split=(beat:number,key:string)=>notes.splice(notes.indexOf(n)+1,0,
      {...sample(key),bar:b,beat,part:n.part});
    if(n.name==="E6" && j===3 && b!==22)split(4,"E6");
    if((b===17||b===45)&&j===0){ split(2,"G6"); split(1,"D6"); }
    if([13,25].includes(b)&&[1,2].includes(j))notes.splice(notes.indexOf(n),1);
    if(b===57&&j===1)change("D6");
    if((b===20||b===52)&&j===4)change("F♯6");
    if([11,35].includes(b)&&j===4)change("B5");
    if(b===36&&j===2)change("G5");
    if(b===44&&j===2)change("A5");
    // The quiet downbeat below G has a prominent third harmonic. Both
    // returns go through low F sharp before the three separate As.
    if((b===12||b===44)&&j===0)change("F♯5");
    if(b===64&&j===3)split(5,"B5");
  }
}

export function conduct(notes:Note[],passing:{name:string;mask:number;pressurePa:number},articulated=false){
  variation(notes);
  notes[0]!.end=64;
  notes[1]!.start=512;
  notes[1]!.end=627;
  let at=697;
  for(let b=1;b<=64;b++){
    const bar=notes.filter(n=>n.bar===b);
    const len=pulse[(b-1)>>3]![(b-1)%8]!+returnAt[b]!-returnAt[b-1]!;
    const lead=bar[0]!.name;
    // The first G of the reply and the returning D pull against one
    // another. Give the return room, stealing from its pickup. Keep a
    // long third under the turn up to high B.
    const durations=b===57?[.65,1.10,1.21,1.07,.92,1.05]:
      b===37?[.58,1.29,1.13,1.03,.91,1.06]:
      b===17?[.81,.81,1.32,1.15,.83,1.08]:
      b===45?[.62,1.34,1.13,1.03,.74,1.14]:
      b===52?[1,.88,1.08,.64,1.4,1]:
      bar.at(-2)?.name==="B5"&&bar.at(-1)?.name==="D6" ?
      [1.13,.85,1.04,1.03,.99,.96]
      :lead==="B6" ? [1.22,.63,1.29,.96,.87,1.03]
      :lead==="B5"&&bar[1]?.name==="E6" ? [.92,.94,1.06,1.19,.72,1.17]
      :lead==="B5"&&bar[1]?.name==="G5" ? [1.06,.83,1.14,1.16,.78,1.03]
      :lead==="G6"&&bar[1]?.beat===3 ? [1,1,.95,1.03,.91,1.11]
      :groups[(b+Math.floor(b/8))%5]!;
    const sum=(j:number)=>durations.slice(0,j).reduce((a,c)=>a+c,0);
    const beat=(j:number)=>at+Math.round(sum(j)*len/sum(6));
    for(const [j,n] of bar.entries()){
      n.start=beat(n.beat);
      n.end=beat(bar[j+1]?.beat??6);
    }
    // The low F sharp sounds through the turn. Catch a little air on
    // its release before the G. The long catches in the high
    // reply come *after* A, before the first B, even on the repeat.
    if([8,16,24,32,40,48,56,64].includes(b))bar[2]!.end-=b<32?9:12;
    if(b===18)bar[1]!.end=at+246;
    if(b===26||b===58)bar[1]!.end=bar[2]!.start-(b===26?72:66);
    if(b===12||b===44){
      bar[0]!.end=at+(b===12?44:49);
      bar[1]!.start=at+(b===12?61:65);
    }
    if(articulated){
      // Keep the low F sharp, then take a quick catch before the answer.
      // Release the long A on the return as well as the first time through.
      if(b%8===0&&b!==64 || b===12 || b===44){
        const j=b%8===0?2:0;
        bar[j]!.end-=b%8===0?18:13;
        bar[j+1]!.start+=5;
      }
      if(b===50)bar[1]!.end-=69;
      // Two short Gs frame a catch on the returns. The intervening
      // weak D in the room dies away instead of taking a fresh attack.
      if(b===9||b===33||b===41){
        const g=bar[0]!;
        const answer=at+(b===33?102:97);
        notes.splice(notes.indexOf(g)+1,0,{...g,beat:2,start:answer});
        g.end=at+(b===41?27:33);
      }
      // The first high reply rises a further step above B. The same
      // open fingering as the low passing C sharp needs much more air.
      if(b===18){
        const g=bar[0]!;
        notes.splice(notes.indexOf(g)+1,0,{...g,beat:2,start:at+107,
          name:"C♯7",mask:passing.mask,pressure:1370});
        g.end=at+107;
      }
    }
    // A second flick up from F sharp, only on the return.
    if(b===52){
      const f=bar[4]!,g=bar[3]!;
      notes.splice(notes.indexOf(f)+1,0,{...g,beat:4.5,start:f.start+29,end:f.end});
      f.end=f.start+29;
    }
    // The lifted B needs its own breath support, even in a short turn.
    if(lead==="B6"){
      const g=bar[2]!,a=bar[3]!;
      const width=b===29||b===61?26:b===19||b===51?19:22;
      a.start+=b===29||b===61?15:b===19||b===51?5:8;
      g.end=a.start-width;
      notes.splice(notes.indexOf(a),0,{...bar[0]!,beat:2.625,start:g.end,end:a.start});
    }
    // A sounding, all-open C sharp on the approach to vented D.
    // Split the quaver so the fingering, score and pitch check agree.
    const penultimate=bar.at(-2)!;
    if(penultimate.name==="B5"&&bar.at(-1)!.name==="D6"){
      const mid=Math.round((penultimate.start+penultimate.end)/2);
      notes.splice(notes.indexOf(penultimate)+1,0,{...penultimate,
        beat:4.5,start:mid,name:passing.name,mask:passing.mask,pressure:passing.pressurePa});
      penultimate.end=mid;
    }
    at+=len;
  }
}

// A letter names the ornament in each bar, a dot leaves the written
// shape alone. A second player could read this set differently. No
// pressure, formant or waveform is transcribed from the reference.
// d = dip to vented D, a = flash A on the way down to D,
// e = reach across two fingers in the E pair,
// l = low cut into the response.
const ornaments=[
  ".el..el.", "de...el.", "a.....e.", "a.....e.",
  "d.l...l.", "de...el.", "a.....e.", "a.....e.",
];
function grace(n:Note,marks:Uint8Array){
  if(!n.bar)return;
  const {bar,beat,start,end,name}=n;
  const figure=ornaments[(bar-1)>>3]![(bar-1)%8]!;
  const dur=end-start;
  // In a triple, lift a finger during the handover, never mid-vowel.
  function move(at:number,width:number,mask:number){
    if(at<start||at+width>end)throw Error("Grace outside note");
    marks.fill(mask,at,at+width);
    n.gesture="turn";
  }
  if(figure==="d"&&beat===0&&name==="G6"&&dur>110){
    marks.fill(n.mask,start+4,end-3);
    move(start+Math.round(.24*dur),25,32);
  }
  // Lift the last finger on the low replies. The cut is on the
  // approach to B and resolves down, unlike a strike from below.
  if(name==="B5"&&beat===0&&[3,7,11,15,24,32,35,39,43,47,56,64].includes(bar))
    move(start,bar===64?9:bar===32||bar===47?17:14,63);
  if(figure==="a"&&name==="F♯6"&&beat===4)move(end-15,10,15);
  if(figure==="e"&&name==="E6"&&beat===1)move(end-8,6,7);
  if(figure==="l"&&name==="G5"&&beat===1)move(end-10,6,15);
}

// Each half-strain is conducted in two gestures, with its own pickup,
// crest and landing. Multipliers act on respiratory effort, before the
// two muscle states or the tongue. A value of 1 is the player's centre.
// Bar 1 asks, 5 answers. The long A before the run gathers momentum on
// the way to the repeat but lets go of it on the return.
const dynamics=[
  [1.07,.91,1.13,.92,1.16],
  [1.04,1.08,.90,1.14,.95],
  [1.12,.94,.85,1.10,.96],
  [.94,1.11,.92,1.04,1.14],
  [1.03,.87,1.10,.98,.93],
  [1.10,.92,1.09,.89,1.08],
  [1.14,.87,1.09,1.03,.90],
  [.93,1.14,.93,1.13,.84],
];
function lean(n:Note,u:number){
  if(!n.bar)return 1;
  const points=dynamics[(n.bar-1)>>3]!;
  const pos=((n.bar-1)%8+(n.beat+u*(n.end-n.start)/53.33)/6)/2;
  const i=Math.min(3,Math.floor(pos)),f=Math.min(1,pos-i);
  const effort=points[i]!+(points[i+1]!-points[i]!)*f*f*(3-2*f);
  const low=n.name.endsWith("5");
  // The low response takes weight over the pads, the high answering
  // figure is allowed to relax. Leave the octave entrance supported.
  const accent=n.beat%3===0;
  if(!low){
    // A fast reduction in support over the exposed A lets the lower
    // mode take over. Give the high group its weight on the *way up*.
    const rise=Math.sin(Math.PI*Math.min(1,2*u));
    return 1+Math.max(0,effort-1)*rise+(accent?.10:.025)*rise;
  }
  return effort*(accent?1.26:1.15)*
    (1+(accent?.18:.11)*Math.sin(u*Math.PI*2)-.10*Math.sin(u*Math.PI*.5));
}

export function playLine(notes:Note[],scale:number,articulated=false):Command[]{
  const end=notes.at(-1)!.end+hz;
  const target=new Float64Array(end);
  const throat=new Float64Array(end).fill(110);
  const inspiration=new Float64Array(end);
  const masks=new Uint8Array(end);
  const moves=[-1,1,0,-2,0,1];
  function flick(first:number,last:number,bit:number,opening:boolean){
    for(let k=first;k<last;k++) masks[k]=opening?masks[k]!|bit:masks[k]!&~bit;
  }
  for(const [i,n] of notes.entries()){
    const {start:s,end:e,bar:b,beat:j,mask:m}=n;
    const dur=e-s,prev=notes[i-1],next=notes[i+1];
    const repeated=prev?.name===n.name && s===prev.end;
    const highCut=n.name==="C♯7";
    const octave=highCut||(n.name.endsWith("6")&&n.name!=="C♯6");
    const down=j===0||j===3;
    const peak=n.name==="B6";
    const long=dur>120;
    const roll=long && n.name==="G6";
    const first=!prev || prev.end!==s;
    const again=(b-1)%16>=8;
    const answer=n.name==="B5" && j===0;
    const phraseStart=j===0 && b%4===1;
    const pick=(b*7+Math.floor(b/8)*3+j)%5;
    const finger=1<<Math.floor(Math.log2(m));
    const cut=m+1;
    const tap=again&&answer&&next?.name==="E6" || (j===3 && n.name==="A6" && long);
    const attack=first || down && !repeated && (!octave || phraseStart);
    // Repeated attacks carry the written cut sign until a strike is resolved.
    // The studio resolves the actual cut or strike from the moving valve.
    n.gesture=roll?"roll":repeated?"cut":tap?"strike":first?"breath":attack?"tongue":"slur";
    masks.fill(m,s,e);
    // The chord of the hand is not a rigid key. Leave small time
    // differences between fingers on the larger changes.
    if(!first && prev){
      for(let p=0;p<6;p++){
        const bit=1<<p;
        if(!((prev.mask^m)&bit))continue;
        const shift=moves[p]!;
        if(shift>0)flick(s,s+shift,bit,!!(prev.mask&bit));
        if(shift<0)flick(s+shift,s,bit,!!(m&bit));
      }
    }
    if(peak && repeated){
      // Return through A under the tongue, as on the first high B.
      // Closing a hole farther down leaves a forked fingering that
      // catches in the lower register on the second attack.
      flick(s-2,s+6,16,false);
      n.gesture="strike";
    } else if(roll){
      const top=s+Math.round(dur*(b===1?.40:again?.35:.27));
      const hit=s+Math.round(dur*(b>32?.73:.64));
      flick(top,top+(b===1?15:9+pick),cut,true);
      flick(hit,hit+5+(b%3),finger,false);
      if(b===1||b===5)flick(s,s+(b===1?25:18),finger,false);
    } else if(repeated){
      // A strike separates the last two notes of a three-note group.
      if(n.name==="E6"&&j===4)flick(s-7,s+(again?5:4),6,true);
      else if(notes[i-2]?.name===n.name)flick(s-1,s+6,finger,false);
      else flick(s-2,s+5+(pick%3),cut,true);
    } else if(tap) {
      const k=s+Math.round(dur*(long?.46:.23));
      flick(k,k+6+pick%3,finger,false);
    }
    if(n.name==="G6"&&j===0&&next?.name==="E6"&&!long){
      flick(s+7,s+14,cut,true);
      n.gesture="cut";
    }
    grace(n,masks);
    if(next?.name==="C♯7"){
      flick(s+44,s+55,8,true);
      n.gesture="cut";
    }
    if(highCut){
      // Lift the ring, middle, then index in succession. A single
      // three-finger lift can leave the column in its lower mode.
      masks.fill(15,s-7,s-3);
      masks.fill(31,s-3,s);
      masks.fill(m,s,s+2);
    }
    if(first&&peak){
      // Rebuild pressure behind the tongue. Leave the A fingering
      // under the attack and lift into B 16 ms after release. A bare
      // cold start on B lets the lower mode catch during the ramp.
      target.fill(n.pressure*1.2,s-(articulated?10:18),s);
      throat.fill(6,s-18,s);
      // Let the mandible come back up before pressing against the blade.
      if(articulated)throat.fill(0,s-19,s-3);
      masks.fill(15,s-18,s+6);
    }
    if(articulated&&peak&&j!==2.625){
      // Leave the first entrance plain. On the return the index rises
      // with the middle finger, then lands first. Cut both repeated Bs
      // from above, after the middle finger has struck through A.
      if(b===51)masks.fill(63,s-1,s+16);
      if(b===26)masks.fill(63,s+2,s+9);
      if(repeated)masks.fill(63,s+4,s+(b===27?19:17));
    }
    // Keep the air up at the approach to B. Lean into G, let the
    // unaccented answers fall away, then press into the next downbeat.
    const rise=first?1.23:peak?1.12:down?1.135:1.026;
    const support=octave?(n.name==="D6"?1.02:1.015):down?1.24:1.09;
    const strength=1+(.042*Math.sin(Math.PI*((b+3)%4+j/6)/4))+(b>32?.012:0);
    const lengthen=n.bar===64 && !next;
    for(let k=s;k<e;k++){
      const u=(k-s)/dur;
      const drive=(1+(rise-1)*Math.exp(-5*u))*(1-(long?.105:.045)*u);
      const wave=long?.036*Math.sin(Math.PI*2*(k-s)/hz*4.6)*Math.sin(u*Math.PI):0;
      const tail=lengthen?Math.min(1,(e-k)/18):(!next||next.start!==e)?Math.min(1,(e-k)/10):1;
      // After the initial push the jet can stay in the upper register
      // at a pressure that cannot start it there. Relax on the way down.
      const upper=octave&&n.name!=="D6";
      const settle=upper?1-(long?.155:.09)*Math.min(1,u*1.6):1;
      target[k]=n.pressure*support*strength*(drive+wave)*tail*settle*lean(n,u);
      if(b===0)target[k]=target[k]!*(i===0?1.28:1.15);
      // Keep supporting the all-open crest and the repeated E through
      // the two-finger cut. Otherwise the column can fall an octave.
      const sustain=highCut||(articulated&&repeated&&n.name==="E6"&&j===4);
      if(b>0 && upper && !long && j!==0 && !peak && !sustain)
        target[k]=target[k]!*(1-.125*Math.sin(Math.PI*u));
      // On an upward fourth, several pads must land while the register
      // changes. Support the beginning of E even if the end has a turn.
      if(articulated&&prev?.name==="B5"&&n.name==="E6")
        target[k]=target[k]!*(1+.145*Math.exp(-3*u));
      if(next?.name==="C♯7"&&e-k<=20)
        target[k]=next.pressure*(1+.1*(1-(e-k)/20));
      // Slur the first three notes of the high descent. Separate the
      // answering three with one tongue stroke, then run through the
      // bar line. A lift into the second E is entirely in the fingers.
      if(!first&&attack&&k-s<4)throat[k]=8+6*(k-s)**2;
      if(next&&e===next.start&&!lengthen){
        const last=e-k;
        const highRun=n.part.startsWith("B")&&octave;
        const joint=next.name===n.name||next.beat===2.625?0:roll?8:j===2&&octave?(n.gesture==="turn"?4:11):
          j===5&&next.name==="G6"?(highRun?7:14):
          j===5&&next.name==="B5"?9:
          j===3&&b%2===1&&!highRun?6:0;
        if(joint&&last<=joint&&!repeated){
          const spring=next.name==="A6"||next.name==="G6";
          throat[k]=last<=(spring?4:1)?82:last===joint?13:highRun&&!roll?4:0;
          if(spring&&last<=9)target[k]=next.pressure*1.13;
        }
        if(peak&&j===0&&last<=5)throat[k]=12+3*last;
        if(highRun&&j===3&&!long&&last<=7)throat[k]=last<=2?24:4;
        if(j===3&&n.name==="A6"&&long&&u>.58&&u<.66)throat[k]=5;
      }
    }
    if(peak&&next?.name===n.name){
      // Let the tongue go before the index lifts. Keeping a little
      // space under the blade leaves room to deepen this in the lab.
      if(articulated)throat.fill(2,e-(b===26?23:21),e-5);
      else throat.fill(4,e-(b===26?14:13),e);
    }
    if(highCut||(articulated&&peak&&j===0&&(b===19||b===51))){
      // End the crest with the tongue and set the pads down under cover.
      // Release into A before the following slurred descent.
      throat.fill(0,e-(highCut?16:b===19?21:23),e-5);
      throat.fill(110,e-5,e);
      masks.fill(15,e-(highCut?10:6),e);
    }
    if(e<(next?.start??end)){
      masks.fill(m,e,next?.start??end);
      throat.fill(0,e,next?.start??end);
      if(articulated&&next&&next.start-e>=30){
        // Draw through the corners. Leave room for the tongue to prepare
        // the high attack. The first audible intake follows the long decay.
        const firstCall=i===0;
        // The closing tail of the note rings while the jaw starts down.
        // Start that movement a little earlier on the wider windway.
        // Both the lip corners and the tongue slot restrict a catch.
        // Let the A ring while the player starts to draw. Start earlier
        // on the wider D, which spends more air for the same phrase.
        const from=firstCall?355:e-(b===0?(scale===1?6:1):scale===1?10:4);
        const to=next.start-(firstCall?34:b===0?5:next.name==="B6"?13:2);
        // A slow intake between the calls, then shorter catches. The
        // quick breaths reach full effort before the jaw finishes opening.
        // Just sip after low F sharp when the next G or A offers a
        // longer draw soon after. Spend less on the short
        // A answers. Save the strongest efforts for the long runs.
        const sip=b===8||b===16||b===32||b===40||b===48;
        const suction=firstCall?1180:b===0||sip?1350:b===12||b===44?1800:
          b===9||b===41?2300:3000;
        for(let k=from;k<to;k++){
          const u=(k-from+.5)/(to-from);
          const attack=b===0?5:next.name==="B6"?5:4;
          inspiration[k]=suction*(firstCall?Math.sin(Math.PI*u)**2:
            Math.min(1,(k-from+1)/attack,(to-k)/(attack+1)));
          throat[k]=110;
        }
      }
    }
  }
  // Advance the respiratory effort with a two-pole muscle response.
  // The player anticipates interval changes. No pole processes sound.
  const commands:Command[]=[];
  let muscle=0,pressure=0;
  for(let i=0;i<end;i++){
    const request=target[Math.min(i+5,end-1)]!;
    muscle+=(request-muscle)*(1-Math.exp(-1/(hz*.008)));
    pressure+=(muscle-pressure)*(1-Math.exp(-1/(hz*.006)));
    if(articulated){
      // Lead finger activation by 13 ms and tongue elevation by 2.7 ms.
      // Send the intended tongue stroke. The body solves the actual gap.
      const mask=masks[Math.min(end-1,i+fingerLead)]!;
      const draw=inspiration[i]!;
      // The high entrance prepares the tongue after the score loop has
      // written its preceding rest. Finish drawing before closing it.
      const tongue=draw&&inspiration[i+1]?0:1-throat[Math.min(end-1,i+1)]!/110;
      commands.push({mask,pa:draw?-draw:pressure,tongue});
      continue;
    }
    // The slow drive cannot follow a tongue stroke. Resolve a short
    // constriction on the device's independent articulation valve. Share
    // the pressure drop between that valve and respiratory support, never
    // apply the same throttling twice. The actuator retains 15% at closure.
    const area=throat[i]!,slot=11.84*scale**2;
    const head=mouthPressure(pressure,110,slot,1.132);
    const mouth=mouthPressure(pressure,area,slot,1.132);
    const tongue=head>0?Math.min(1,(1-mouth/head)/.85):0;
    commands.push({mask:masks[i]!,pa:mouth/(1-.85*tongue),tongue});
  }
  return commands;
}
