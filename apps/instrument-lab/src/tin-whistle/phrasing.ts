// The performed double jig. These are a player's decisions, in ticks of
// the same 375 Hz clock as the piper. The bore, grip, breath and tongue
// keep their state through every figure, including the silent ones.
import {ticksPerSecond,type Command,type Note} from "./jig.ts";
import {fingerLead,playLine} from "./piper.ts";

// Bar, tongue lead into the low B, displacement of B and of its answer.
// Inside the bar the tongue ends D. Across a bar line the fingers lead.
const answers=[
  [2,14,0,-2],[3,15,-7,-5],[6,15,-3,-4],[7,15,0,0],
  [10,12,3,0],[11,15,-6,-5],[14,12,0,0],[15,16,-3,-3],
  [23,12,2,0],[31,15,2,0],[34,14,-2,-3],[35,15,2,0],
  [38,12,3,0],[39,16,5,0],[42,16,0,0],[43,16,0,0],
  [46,13,3,0],[47,16,-1,0],[55,13,3,0],[63,14,-9,-7],
] as const;

// B up to E within a measure.
// Bar, delay after B in player ticks, light tongue before landing.
const leaps=[
  [2,8,true],[6,0,true],[10,6,true],[14,4,true],[23,4,true],[31,12,true],
  [34,5,false],[38,9,true],[42,4,false],[46,10,false],[55,8,false],[63,0,false],
] as const;

// Displacements of A G b A G F♯ after the upper B. The little b is a
// real sounding note. Leave space for the first A, especially after the
// double attack. The response after the little b is a single slur.
const runs=[
  [19,-6,0,7,5,4,2],[21,4,8,8,6,9,8],[27,-3,7,4,5,6,8],[29,7,12,12,9,14,12],
  [51,-9,0,2,-1,-5,-5],[53,-2,5,6,4,4,1],[59,-4,8,5,4,7,5],[61,5,10,5,5,3,0],
] as const;

// Between the runs, flick up to A, lean on E and F♯, then let go of
// the quick second F♯ to draw breath. Keep the extra flick in bar 52.
// Bar, flick, E F♯ G F♯ A offsets, length of the second F♯.
const bridges=[
  [20,5,2,4,10,-6,8,30],[28,8,11,10,10,-11,11,26],
  [52,-1,0,0,1,-1,-1,22],[60,4,2,3,10,-7,11,24],
] as const;

function phrase(notes:Note[]){
  // The first call has to speak from rest. The second is a pickup.
  notes[0]!.end=64;
  notes[0]!.pressure*=1.2;
  notes[1]!.end=620;
  function shift(bar:number,beat:number,by:number){
    const i=notes.findIndex(n=>n.bar===bar&&n.beat===beat);
    const n=notes[i]!,p=notes[i-1]!;
    if(n.start===p.end)p.end+=by;
    n.start+=by;
  }
  // The low G overlaps the ringing upper E in the recording. On the
  // returns the upper E actually repeats. Keep air moving across the
  // octave drop, using the stronger G of a short, connected reply.
  const g=notes.find(n=>n.name==="G5")!;
  for(const [bar,e,middle,d] of [
    [1,14,11,16],[5,0,1,1],[9,3,4,0],[13,6,2,3],[22,9,9,9],[30,15,13,13],
    [33,3,5,0],[37,7,9,6],[41,4,9,0],[45,5,9,7],[54,8,10,13],[62,2,0,0],
  ] as const){
    const i=notes.findIndex(n=>n.bar===bar&&n.beat===3);
    const first=notes[i]!;
    if(bar===22){
      const start=first.start+Math.round(.53*(first.end-first.start));
      notes.splice(i+1,0,{...first,beat:4,start});
      first.end=start;
    }
    if([1,5,13,22,30,54,62].includes(bar))
      Object.assign(notes[i+1]!,{name:g.name,mask:g.mask,pressure:1.75*g.pressure});
    shift(bar,3,e);shift(bar,4,middle);shift(bar,5,d);
  }
  // Two sounding Gs with a catch between them. The much fainter D
  // audible during the catch belongs to the preceding phrase.
  for(const [bar,release,attack] of [
    [9,30,99],[17,27,94],[33,33,102],[37,38,107],
    [41,28,96],[45,36,109],[57,27,95],
  ] as const){
    const i=notes.findIndex(n=>n.bar===bar),first=notes[i]!;
    if(notes[i+1]!.name==="D6")notes.splice(i+1,1);
    first.end=first.start+release;
    notes[i+1]!.start=first.start+attack;
  }
  for(const [bar,,b,last] of answers){shift(bar,4,b);shift(bar,5,last);}
  for(const [bar,delay] of leaps)shift(bar,1,delay);
  for(const j of [1,2,3]){shift(12,j,-5);shift(44,j,-3);}
  // Stay on B a little longer before the G cut on the return.
  shift(43,1,12);
  // Keep blowing through the low replies. Let the last pad land later
  // on the longer Gs and take the catch under the dying F sharp.
  // Bar, delay of the change from G, extra time before lifting off.
  for(const [bar,delay,hold] of [
    [8,9,25],[12,3,19],[16,0,21],[24,5,21],[32,5,27],
    [40,10,27],[44,7,20],[48,2,21],[56,6,23],
  ] as const){
    shift(bar,bar%8===0?2:0,delay);
    notes.find(n=>n.bar===bar&&n.name==="F♯5")!.end+=hold;
  }
  for(const [bar,,e,f,g,second,a,length] of bridges){
    shift(bar,1,e);shift(bar,2,f);shift(bar,3,g);shift(bar,4,second);shift(bar,5,a);
    const i=notes.findIndex(n=>n.bar===bar&&n.beat===4),tap=notes[i]!;
    tap.end=tap.start+length;
    if(bar===52)Object.assign(notes[i+1]!,{start:tap.end,end:tap.end+12});
  }
  for(const [bar,...times] of runs)
    [1,2,2.625,3,4,5].forEach((beat,i)=>shift(bar,beat,times[i]!));
}

// A rounded jaw stroke for small catches. The four deep draws just
// before high B retain the piper's quicker reversal. Driving every
// catch that way leaves no inspiratory reserve by the second circuit.
const draws:Record<number,[number,number]>={
  0:[2150,7],1:[1700,2],9:[2250,2],17:[2150,3],33:[2500,1],
  37:[1800,4],41:[1800,5],45:[1800,4],57:[2250,3],
};

function breathe(notes:Note[],c:Command[],scale:number){
  for(let i=0;i<c.length;i++)if(c[i]!.pa<0){
    let j=i;
    while(j<c.length&&c[j]!.pa<0)j++;
    const next=notes.find(n=>n.start>i)!;
    if(next.name!=="B6"){
      const [peak,power]=draws[next.bar]??[2320,2];
      for(let k=i;k<j;k++)c[k]!.pa=-peak*Math.sin(Math.PI*(k-i+.5)/(j-i))**power;
    }
    i=j;
  }
  // The short catches after low F♯ begin under the release. Allow the
  // wider D windway a longer draw. Leave the last cadence unbroken.
  for(const [i,n] of notes.entries())if(n.name==="F♯5"&&n.bar!==64){
    const start=n.end-(scale===1?10:4),end=notes[i+1]!.start-2;
    const peak=[8,16,40,48].includes(n.bar)?1750:n.bar%8===0?2450:1900;
    const accent=1.1;
    for(let k=n.start;k<start;k++)c[k]!.pa*=1+(accent-1)*Math.min(1,(k-n.start)/6,(start-k)/6);
    for(let k=start;k<end;k++){
      const u=(k-start+.5)/(end-start);
      c[k]!.pa=-peak*Math.sin(Math.PI*u)**2;
      c[k]!.tongue=0;
    }
  }
}

// The masks are motor demands, in order from the foot (bit 0) to the
// head (bit 5). The hand can start a second action while the first pad
// is still moving. Only the tissue solve knows when an opening seals.
export function perform(notes:Note[],scale:number):Command[]{
  phrase(notes);
  // Carry the high A a little farther before drawing breath for the fork.
  at(26,3).end+=6;
  const c=playLine(notes,scale,true);
  breathe(notes,c,scale);
  function at(bar:number,beat=0){
    return notes.find(n=>n.bar===bar&&n.beat===beat)!;
  }
  function tongue(start:number,end:number,closure=1){
    for(let i=start;i<end;i++)c[i]!.tongue=closure;
  }
  function grip(start:number,end:number,mask:number){
    for(let i=start;i<end;i++)c[i]!.mask=mask;
  }
  // Hold the blade against the ridge for the first 13 ms. Give the
  // first call its weight at the front and sustain the release.
  const end=notes[0]!.end;
  tongue(0,5);
  tongue(end-4,end);
  for(let k=0;k<end;k++){
    const age=Math.min(1,Math.max(0,(k-8)/42));
    c[k]!.pa*=.97+.5*(1+Math.cos(Math.PI*age))*(1.45-.97);
  }
  // Cross the bar line without a tongue. Let the ring finger of the
  // lower hand lift first, briefly exposing E before the B.
  for(const [b,width,delay] of [
    [2,7,5],[6,4,0],[10,5,1],[14,5,0],[23,0,0],[31,0,0],
    [34,6,2],[38,6,4],[42,6,0],[46,4,4],[55,0,0],[63,5,0],
  ] as const){
    const n=at(b),s=n.start;
    tongue(s-13,s+8,0);
    const lift=s-fingerLead-Math.floor(width/2)+delay;
    grip(lift,lift+width,1);
    if(n.gesture==="strike")grip(s+4,s+24,n.mask);
    n.gesture=width?"turn":"slur";
  }
  // Bring E into the upper register while four fingers come down.
  // In a slur give the breath more weight. Otherwise touch the ridge
  // briefly before the pads arrive, then let the pressure fall away.
  for(const [bar,,touch] of leaps){
    const e=at(bar,1),s=e.start;
    if(touch){
      tongue(s-6,s-2);
      e.gesture="tongue";
    }
    for(let j=-3;j<22;j++)
      c[s+j]!.pa*=1+(touch?.10:.18)*Math.min(1,(j+3)/6,(22-j)/12);
  }
  for(const [b,width] of answers){
    const n=at(b,4),s=n.start;
    tongue(s-width+1,s-1);
    c[s-width]!.tongue=.91;
    c[s-1]!.tongue=.15;
    n.gesture="tongue";
  }
  // After the A flick let the index lift into vented D while the two
  // right fingers are landing. Support the change without a new attack.
  for(const [b,push,lead] of [[17,.34,4],[25,.18,1],[49,.24,3],[57,.30,3]] as const){
    const s=at(b,5).start;
    for(let i=s-6-lead;i<s-4;i++)c[i]!.mask=c[i+lead]!.mask;
    if(b===57)grip(s-12,s-7,32);
    for(let j=-3;j<38;j++)c[s+j]!.pa*=1+push*Math.min(1,(j+3)/10,(38-j)/22);
  }
  for(const [b,width] of [[18,16],[25,16],[26,17],[33,15],[50,18],[58,16]] as const){
    const s=at(b).start;
    tongue(s-width,s-4);
  }
  // Separate the high A from the long roll on G. Let the blade
  // start a fraction earlier before the short ascent to C.
  for(const [b,release] of [[26,5],[50,5],[58,4]] as const){
    const a=at(b,3);
    tongue(a.start-(b===26?17:16),a.start-release);
    tongue(a.start-release,a.start,0);
    a.gesture="tongue";
  }
  // The first ascent reaches a forked C natural before the high B.
  // Use the B pickup's breath and recover its grip under the tongue.
  // Keep the middle finger down as the index lifts. On the return
  // (bar 58) leave both the written B and its original stroke intact.
  const pickup=at(26,5);
  pickup.name="C7";
  pickup.mask=47;
  grip(pickup.start+1,pickup.end-29,pickup.mask);
  // Press into the fork while the middle finger stays down. Resume
  // the B fingering before the separate tongue and finger strokes.
  for(let k=pickup.start+7;k<pickup.end-19;k++)
    c[k]!.pa*=1+.15*Math.min(1,(k-pickup.start-7)/11,(pickup.end-19-k)/7);
  // Repeated low Gs take a cut through A. The second circuit holds
  // the finger up longer. The three As use the tongue, then a lift of
  // the left index over a still covered middle finger.
  for(const [b,offset,width] of [
    [3,0,12],[7,6,12],[11,4,13],[15,4,13],[35,3,12],[39,10,14],[43,9,16],[47,11,16],
  ] as const){
    const n=at(b,2),lift=n.start+offset-6;
    grip(n.start-8,lift,n.mask);
    grip(lift,lift+width,15);
  }
  for(const [b,delay,width] of [[12,-2,16],[44,6,15]] as const){
    const middle=at(b,2),last=at(b,3),s=middle.start;
    grip(s-13,s+10,middle.mask);
    // Let the tongue come off just after the beat on the return.
    if(b===44)tongue(s-12,s+1);
    else tongue(s-13,s-3);
    middle.gesture="tongue";
    const lift=last.start-fingerLead+delay;
    grip(last.start-11,last.start+10,last.mask);
    grip(lift,lift+width,47);
  }
  for(const [b,offset] of bridges){
    const s=at(b).start,mark=at(b,3);
    grip(s-1,s+25,7);
    grip(s+offset,s+offset+(b===52?14:16),15);
    tongue(mark.start-16,mark.start-2);
    tongue(mark.start-2,mark.start,0);
    mark.gesture="tongue";
  }
  for(const [b] of runs){
    const first=at(b),a=at(b,1),g=at(b,2),turn=at(b,2.625),last=at(b,3);
    if(b===21){
      // Let the A run over the bar line. Keep the middle finger down
      // until the last instant of the slur up to B.
      const s=first.start;
      tongue(s-1,s+3,0);
      grip(s-5,s-1,15);
      first.gesture="slur";
    }
    if(b!==27&&b!==59){
      // Three separately spoken notes. Allow a lighter blade on the
      // first A and in the descending answers. After the two decorated
      // pickups, slur the descent so both finger strokes are audible.
      tongue(a.start-24,a.start,0);
      if(b===19||b===53)tongue(a.start-(b===19?10:9),a.start-4);
      else tongue(a.start-(b===51?17:14),a.start-3);
      if(b===21||b===53||b===61){
        tongue(g.start-14,g.start,0);
        tongue(g.start-8,g.start-4);
      }else tongue(g.start-14,g.start-3);
      a.gesture=g.gesture="tongue";
    }
    // Over a slurred G, release into the little B as soon as the
    // middle finger has begun to lift, on both circuits.
    tongue(turn.start-(b===29?15:14),turn.start-([19,27,29,59].includes(b)?3:2));
    turn.gesture="tongue";
    tongue(last.end-8,last.end,0);
    const peak=first.start+19,release=.88;
    for(let k=peak;k<first.end;k++)c[k]!.pa*=1-(1-release)*(k-peak)/(first.end-peak);
  }
  // Keep the last fingering through the atrium decay. A one-second
  // release leaves reflected pressure above 20 µPa on both capsules.
  // Continue stepping the same airway and bore with no new effort.
  const last=c.at(-1)!;
  for(let i=0;i<.6*ticksPerSecond;i++)c.push({...last,pa:0});
  return c;
}
