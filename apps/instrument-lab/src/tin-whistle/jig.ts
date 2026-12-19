// Traditional double jig in G, 6/8. See data/instruments/phrases/maid-on-the-green.md.
// One character = one written quaver. '-' holds the preceding note. The lower
// octave is uppercase. The lift on repeated notes belongs to the player.
export const strains = {
  A: ["g--e-d", "BeedBA", "BGGdBG", "BAGABd", "g--e-d", "BeedBA", "BGGdBA", "AGFGBd"],
  A2:["g--e-d", "BeedBA", "BGGdGG", "BAAABd", "gdge-d", "BeedBA", "BGGdBA", "AGFGBd"],
  B: ["g--afd", "g--a--", "bagagf", "gefgga", "bagagf", "g--e-d", "BeedBA", "BGFGBd"],
  B2:["gfgafd", "g--a-b", "bagagf", "gefgfa", "bagagf", "g--e-d", "BeedBA", "BGFGBd"],
};
const labels: Record<string,string> = {
  F:"F♯5", G:"G5", A:"A5", B:"B5", d:"D6", e:"E6", f:"F♯6", g:"G6", a:"A6", b:"B6",
};
export const rate = 48000;
export const tick = 128;
export const ticksPerSecond = rate / tick;
// One actuator tick is 8/3 ms. Choose an integral meter in this clock,
// so no event has to wait for the next packet. 160 ticks per dotted crotchet.
export type Note = {
  start:number; end:number; name:string; mask:number; pressure:number; bar:number;
  beat:number; part:string; gesture:string; downbeat?:number;
};
type Key = {name:string; mask:number; pressurePa:number};
export function score(keys:Key[]) {
  const notes: Note[] = [];
  let time = 0;
  function add(letter:string, length:number, bar:number, beat:number, part:string) {
    const key = keys.find(p=>p.name===labels[letter]);
    if (!key) throw Error("No fingering for " + letter);
    notes.push({start:time, end:time+length, name:labels[letter]!, pressure:key.pressurePa,
      mask:key.mask, bar, beat, part, gesture:"slur"});
    time+=length;
  }
  // A call and a breath, then the pickup.
  add("d",92,0,0,"Call");
  time+=456;
  add("d",132,0,3,"Call");
  let bar = 0;
  for (const [section, strain] of ["A","A2","B","B2","A2","A","B","B2"].entries()) {
    for (const line of strains[strain as keyof typeof strains]) {
      bar++;
      const music = bar===64 ? "BGFG--" : line;
      if (music.length!==6) throw Error("Incomplete 6/8 bar");
      // Lean on each downbeat and borrow from the middle of each group.
      const lean = [1,-2,0,3,1,0,-2,2][(bar-1)%8]!;
      const lift = bar>32 ? 2 : 0;
      // Let the start of a descending run hang, then hurry the turn.
      // Give the long roll room before the E.
      const run=music.startsWith("bag");
      const shift=run ? (section%2?9:6) : music.startsWith("g--")?6:0;
      const durations = [59+lean+shift,47-lean,54,57-lift,48-shift,55+lift];
      for (let j=0;j<6;j++) {
        const duration = durations[j]!;
        if (music[j]==="-") {
          notes.at(-1)!.end+=duration;
          time+=duration;
        } else add(music[j]!,duration,bar,j,strain[0]!+(1+Math.floor(section/4)));
      }
    }
  }
  return notes;
}

export type Command = {mask:number; pa:number; tongue:number};
export function player(notes: Note[]) {
  const commands:Command[] = [];
  for (const [i,n] of notes.entries()) {
    const previous=notes[i-1];
    const length=n.end-n.start;
    const breath = i===0 || n.start!==previous?.end;
    const roll = length>=150 && n.name==="G6";
    const cut = !breath && previous.name===n.name;
    const accent = n.beat===0 || n.beat===3;
    const articulate = accent && n.name.endsWith("5") && !cut;
    const separate = n.bar>0 && !roll && notes[i+1]?.beat===0 && notes[i+1]!.name!=="B6";
    // A low answer often starts with a tap on the last uncovered hole.
    // Vary the pickup into the return, leaving quick descending runs clean.
    const tap = n.name==="B5" && n.beat===0 && (n.bar%4===3 || n.bar>32);
    n.gesture=roll?"roll":cut?"cut":tap?"tap":breath?"breath":articulate?"tongue":"slur";
    for(let t=0;t<length;t++) {
      let mask=n.mask;
      const lift = n.mask+1; // adjacent closed finger, low six bits open successively
      const stroke = n.bar>32 ? 8 : 6;
      if ((roll && t>=50 && t<50+stroke) || (cut && t<stroke)) mask |= lift;
      if (roll && t>=106 && t<106+stroke) mask &= ~4;
      if (tap && t>=12 && t<19) mask &= ~16;
      const tongue = separate && t>=length-7 ? .94 : articulate && t<5 ? .85 :
        n.beat===2 && n.part.startsWith("B") && t>=length-6 ? .68 : 0;
      // A four-bar pressure arch through each question and answer. Allow
      // 32 ticks for air at cadences, keeping the run into high B connected.
      const phrase=((n.bar-1)%4+(n.beat+t/length)/6)/4;
      const arch=n.bar ? Math.sin(Math.PI*phrase) : 0;
      const cadence=n.bar>0 && n.beat===5 &&
        (n.part.startsWith("A") ? n.bar%8===4 : n.bar%8===0);
      const release=i===notes.length-1 || i===0;
      const tail=release ? Math.min(1,(length-t)/(i===0?12:64)) : 1;
      const support=1+.075*arch+(accent?.05:.01)*(1-t/length)
        + (n.name.endsWith("5")?.17:0) + (breath?.32*Math.max(0,1-t/38):0);
      const pa=cadence && t>=length-32 ? 0 : n.pressure*support*tail;
      commands[n.start+t]={mask,pa,tongue};
    }
  }
  const silence={mask:0,pa:0,tongue:0};
  const end=notes.at(-1)!.end+ticksPerSecond;
  return Array.from({length:end},(_,i)=>commands[i]??silence);
}
