import {ticksPerSecond as hz,type Command,type Note} from "./jig.ts";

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
  59,58,55,61,67,59,58,65,
  66,52,56,57,62,65,57,53,
  60,49,42,47,52,61,56,52,0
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
    if(n.name==="E6" && j===3 && ![22,38,46].includes(b))split(4,"E6");
    if(b===17 && j===0){ split(2,"G6"); split(1,"D6"); }
    if(b===25 && j===1)change("G6");
    if((b===20 || b===52)&&j===4)change("F♯6");
    if(b===35&&j===5)change("G5");
    if(b===13&&j===1)change("G6");
    if(b===12&&j===4)change("A5");
  }
}

export function conduct(notes:Note[]){
  variation(notes);
  notes[0]!.end=60;
  notes[1]!.start=490;
  notes[1]!.end=607;
  let at=697;
  for(let b=1;b<=64;b++){
    const bar=notes.filter(n=>n.bar===b);
    const len=pulse[(b-1)>>3]![(b-1)%8]!+returnAt[b]!-returnAt[b-1]!;
    const lead=bar[0]!.name;
    // The first G of the reply and the returning D pull against one
    // another. Give the return room, stealing from its pickup. Keep a
    // long third under the turn up to high B.
    const durations=lead==="B6" ? [1.14,.83,1.11,.96,.87,1.09]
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
    // Breathe across the approach to the low F sharp, or recover after
    // the final G. Shortening either side leaves at least 24 ticks.
    {
      const low=bar.find(n=>n.name==="F♯5");
      if(low && b!==64){
        const before=bar[bar.indexOf(low)-1]!;
        before.end-=Math.min(16,before.end-before.start-24);
        low.start+=Math.min(16,low.end-low.start-25);
      }
      if([4,11,35,43].includes(b)){
        const a=b===4?bar[1]!:bar.at(-1)!;
        a.end-=Math.min(26,a.end-a.start-24);
      }
    }
    at+=len;
  }
}

// Quasi-steady series throttles. The windway is represented here only
// to calculate the split in pressure between the upstream constriction
// and the device. The actual windway momentum is integrated by fs-aeroac.
// No signal from the listener or pitch estimate is fed to the player.
export function mouthPressure(head:number,areaMm2:number,slotMm2:number,rho:number){
  if(!(areaMm2>0 && head>0))return 0;
  // Use the same hydraulic diameter, Reynolds number and developing
  // loss as JetEdgeExciter. Supplied slot is the *actual* exit area.
  const scale=Math.sqrt(slotMm2/(8*1.48));
  const length=.02455*scale,h=.00174*scale,w=.008*scale;
  const dh=2*w*h/(w+h),nu=1.655e-5;
  let u=Math.sqrt(2*head/(rho*1.25));
  const loss=.5*rho*(slotMm2/(.68*areaMm2))**2;
  for(let j=0;j<3;j++){
    const visc=12*rho*nu*length/(h*h)*(1+.044*Math.sqrt(u*dh*dh/(nu*length)));
    u=2*head/(visc+Math.sqrt(visc*visc+4*(loss+.625*rho)*head));
  }
  return Math.max(0,head-loss*u*u);
}

// A letter names the ornament in each bar, a dot leaves the written
// shape alone. A second player could read this set differently. No
// pressure, formant or waveform is transcribed from the reference.
// d = rock down to F sharp, a = flash A on the way down to D,
// e = reach across two fingers in the E pair, r = rebound to A,
// b = cross the high G through B, l = low cut into the response.
const ornaments=[
  ".el..el.", "de..rel.", "a.b.b.e.", "a.b.b.e.",
  "d.l.r.l.", "de..del.", "a...b.e.", "r.b.b.e.",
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
    // Rock one step down and return on the same stream of air.
    marks.fill(n.mask,start+4,end-3);
    move(start+Math.round(.26*dur),bar===45?32:18,3);
  }
  if(figure==="a"&&name==="F♯6"&&beat===4)move(end-15,10,15);
  if(figure==="e"&&name==="E6"&&beat===1)move(end-8,6,7);
  if(figure==="l"&&name==="G5"&&beat===1)move(end-10,6,15);
  if(figure==="b"&&name==="G6"&&beat===2)move(end-18,14,31);
  if(figure==="r"&&name==="G6"&&beat===0)move(end-14,9,15);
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

export function playLine(notes:Note[],scale:number):Command[]{
  const end=notes.at(-1)!.end+hz;
  const target=new Float64Array(end);
  const throat=new Float64Array(end).fill(110);
  const masks=new Uint8Array(end);
  const moves=[-1,1,0,-2,0,1];
  function flick(first:number,last:number,bit:number,opening:boolean){
    for(let k=first;k<last;k++) masks[k]=opening?masks[k]!|bit:masks[k]!&~bit;
  }
  for(const [i,n] of notes.entries()){
    const {start:s,end:e,bar:b,beat:j,mask:m}=n;
    const dur=e-s,prev=notes[i-1],next=notes[i+1];
    const repeated=prev?.name===n.name && s===prev.end;
    const octave=n.name.endsWith("6");
    const down=j===0||j===3;
    const peak=n.name==="B6";
    const long=dur>120;
    const roll=long && n.name==="G6";
    const first=!prev || prev.end!==s;
    const again=(b-1)%16>=8;
    const answer=n.name==="B5" && j===0;
    const phraseStart=j===0 && b%4===1;
    const separation=!next || e!==next.start || next.beat===0 && next.name!=="B6";
    const pick=(b*7+Math.floor(b/8)*3+j)%5;
    const finger=1<<Math.floor(Math.log2(m));
    const cut=m+1;
    const tap=again&&answer || (j===3 && n.name==="A6" && long);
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
      // There is no adjacent stable upper note for this cut. Cover the
      // left ring finger for the break and keep the column oscillating.
      flick(s-2,s+5,8,false);
      n.gesture="strike";
    } else if(roll){
      const top=s+Math.round(dur*(again?.35:.27));
      const hit=s+Math.round(dur*(b>32?.73:.64));
      flick(top,top+6+pick,cut,true);
      flick(hit,hit+5+(b%3),finger,false);
    } else if(repeated){
      // A strike separates the last two notes of a three-note group.
      if(notes[i-2]?.name===n.name)flick(s-1,s+6,finger,false);
      else flick(s-2,s+5+(pick%3),cut,true);
    } else if(tap) {
      const k=s+Math.round(dur*(long?.46:.23));
      flick(k,k+6+pick%3,finger,false);
    }
    if(n.name==="G6"&&j===2&&next?.name==="A6"&&[21,27,29,53,61].includes(b)){
      flick(e-16,e-4,24,true);
      n.gesture="turn";
    }
    if(n.name==="G6"&&j===0&&next?.name==="E6"&&!long){
      flick(s+7,s+14,cut,true);
      n.gesture="cut";
    }
    if(peak && b%8===5){
      flick(s+16,s+21,finger,false);
      n.gesture="strike";
    }
    grace(n,masks);
    // Keep the air up at the approach to B. Lean into G, let the
    // unaccented answers fall away, then press into the next downbeat.
    const rise=first?1.23:peak?1.12:down?1.135:1.026;
    const support=octave?(n.name==="D6"?1.02:1.015):1.30;
    const strength=1+(.042*Math.sin(Math.PI*((b+3)%4+j/6)/4))+(b>32?.012:0);
    const breath=first||!next||e!==next.start;
    const lengthen=n.bar===64 && !next;
    for(let k=s;k<e;k++){
      const u=(k-s)/dur;
      const drive=(1+(rise-1)*Math.exp(-5*u))*(1-(long?.105:.045)*u);
      const wave=long?.036*Math.sin(Math.PI*2*(k-s)/hz*4.6)*Math.sin(u*Math.PI):0;
      const tail=lengthen?Math.min(1,(e-k)/86):(!next||next.start!==e)?Math.min(1,(e-k)/10):1;
      // After the initial push the jet can stay in the upper register
      // at a pressure that cannot start it there. Relax on the way down.
      const upper=octave&&n.name!=="D6";
      const settle=upper?1-(long?.155:.09)*Math.min(1,u*1.6):1;
      target[k]=n.pressure*support*strength*(drive+wave)*tail*settle*lean(n,u);
      if(b===0)target[k]=target[k]!*(i===0?1.28:1.15);
      if(b>0 && upper && !long && j!==0 && !peak)
        target[k]=target[k]!*(1-.125*Math.sin(Math.PI*u));
      if(attack&&k-s<5&&!first)throat[k]=6+(k-s)**2*3;
      if(separation && !breath && e-k<=10+pick && !lengthen){
        const f=(e-k)/(10+pick);
        throat[k]=4+106*f**3;
      }
      if(j===2&&k>e-7&&octave&&b%4!==3)throat[k]=11+(e-k)**2*1.6;
      {
        // A short silence answers a long G. Lean out of the second group
        // in the upper strain, almost close the tongue, then let it spring.
        const off=long&&octave&&j===0 ? (again?14:21)
          : b%8===1&&j===5?21 : b%4===2&&j===5?13
          : peak && b%8===3 ? 12 : 0;
        const breakHere=!(peak || next?.name==="A6" || n.name==="D6" || next?.name==="B6");
        if(e-k<=off && breakHere)throat[k]=e-k<off-3?0:18;
        if(next?.name==="A6" && j===0 && long && e-k<=17){
          throat[k]=e-k<5?85:3;
          if(e-k<10)target[k]=next.pressure*1.12;
        }
        if(next && octave && j===2 && b%4!==3 && e-k<11)
          throat[k]=e-k<3?36:4;
        if(j===3&&n.name==="A6"&&long&&u>.58&&u<.68)throat[k]=5;
        if(peak && j===0 && e-k<=8)throat[k]=6;
        if(j===2&&b%4===3&&octave&&e-k<=8)throat[k]=3;
        if(next && next.start===e){
          const last=e-k;
          const joint=j===5?13:j===2?10:long?15:0;
          const spring=next.name==="B6"||next.name==="A6"||next.name==="G6";
          if(joint&&last<=joint && !repeated){
            throat[k]=last<=(spring?5:2)?82:last>=joint-1?13:0;
            if(spring && last<=10)target[k]=next.pressure*1.13;
          }
          if(octave && !long && j===0&&b%4!==0 && last<=10){
            throat[k]=last<4?70:0;
            if(last<=7)target[k]=next.pressure*1.14;
          }
          if(j===3 && b%2===1 && !long && last<=8)throat[k]=last<2?30:0;
        }
      }
    }
    // Keep the breath under the finger in a repeated high B. Closing
    // both the tongue and the valve here can start the low register.
    if(peak&&next?.name===n.name)throat.fill(110,e-16,e);
    if(e<(next?.start??end)){
      masks.fill(m,e,next?.start??end);
      throat.fill(0,e,next?.start??end);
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
