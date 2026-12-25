import edition from "../../../data/instruments/phrases/bwv1013.tsv?raw";
import "./oboeScore.css";

type Note = readonly [frame: number, length: number, midi: number, bar: number, dance: number, joined: boolean];
type Pen = CanvasRenderingContext2D;
const RATE = 48_000;
const INK = "#f6efdf", WARM = "#ffc264", TEAL = "#78dfce";
const HEIGHT = 136, TOP = 62, MIDDLE = TOP + 20, BOTTOM = TOP + 40;
const dances = ["", "I. Allemande", "II. Corrente", "III. Sarabande", "IV. Bourrée Angloise"];
const meters = [0, 4, 3, 3, 2];
const secondSection = [0, 80, 66, 48, 40];

// Mutopia 1528, bwv1013.ly. The TSV merges ties and stores semitones,
// so restore the seven splits, enharmonic exceptions and editorial signs.
function split(dance: number, start: number, length: number) {
  if (length === 1.25) return [1, .25];
  if (dance === 2 && start === 124) return [.5, .25];
  if (dance === 3 && [33, 117, 123].includes(start)) return [1, .5];
  return [length];
}
const caution = [
  [], [95.25, 99.75, 129], [14.75, 15, 39, 68.5, 71.5, 133.25, 169, 173, 177.25], [], [30, 92.25, 125, 127],
];
function spelling(dance: number, start: number, midi: number) {
  const name = dance === 1 && start === 166.75 ? "E♭"
    : (dance === 1 && start === 63) || (dance === 2 && start === 55) ? "A♯"
    : ["C","C♯","D","D♯","E","F","F♯","G","G♯","A","B♭","B"][midi % 12]!;
  const octave = Math.floor(midi / 12) - 1;
  const degree = (octave - 4) * 7 + "CDEFGAB".indexOf(name[0]!) - 2; // E4 = 0
  return { pitch: name + octave, degree, alteration: name.slice(1) };
}

type Head = {
  index: number; from: number; to: number; pitch: string; beat: number;
  x: number; y: number; duration: number; flags: number; accidental: string; courtesy: boolean; ornament: string;
  slur: boolean; tie: boolean; breath: boolean; section: boolean; stem: number; tip: number;
  beam?: Path2D; arc?: Path2D;
};
type System = { heads: Head[]; bars: { x: number; bar: number; section: boolean }[]; end: number };

// Beaming and spacing follow the edition. The oboe reading changes
// four octaves and exchanges F and G in the Bourrée echo.
function engrave(notes: readonly Note[]) {
  const rows = edition.trim().split(/\r?\n/).filter(r => /^\d/.test(r))
    .map(r => r.split("\t").map(Number) as [number, number, number, number, number, number])
    .filter(([d, bar]) => d !== 1 || bar !== 19);
  if (rows.length !== notes.length) throw Error("BWV 1013 performance length differs from the score");
  const systems: System[] = meters.map(() => ({ heads: [], bars: [], end: 0 }));
  const accidentals = new Map<number, string>();
  rows.forEach(([dance, bar, start, length, midi, slur], i) => {
    const n = notes[i]!, prev = notes[i-1];
    const bass = n[2] === midi - 12 && ((dance === 2 && (start === 42.25 || start === 44.25))
      || (dance === 4 && start === 99.5));
    const upper = dance === 2 && start === 43.5 && midi === 68 && n[2] === 80;
    const echo = dance === 4 && bar === 10 && (
      (start === 18.75 && midi === 77 && n[2] === 79) ||
      (start === 20.25 && midi === 79 && n[2] === 77));
    if ((!bass && !upper && !echo && n[2] !== midi) || n[3] !== bar || n[4] !== dance || n[1] <= 0 || (prev && n[0] <= prev[0]))
      throw Error("BWV 1013 performance differs at note " + (i+1));
    const system = systems[dance]!;
    const { pitch, degree, alteration } = spelling(dance, start, n[2]);
    const pickup = dance === 2 || dance === 4 ? .5 : 0;
    const beat = start - (bar-1) * meters[dance]! - pickup;
    const breath = !!prev && dance === prev[4] && n[0] - (prev[0] + prev[1]) > RATE * .12;
    // The recital omits repeats. Keep the section divisions, including
    // the two mid-bar pickups, without directing the reader back to A.
    const section = start === secondSection[dance];
    const newBar = !system.heads.length || bar !== prev?.[3];
    if (newBar) accidentals.clear();
    if (newBar || section) {
      if (section) system.end += 5;
      system.bars.push({ x: system.end, bar:newBar ? bar : 0, section });
      system.end += dance === 1 && !system.heads.length ? 44 : 18;
    }
    const courtesy = caution[dance]!.includes(start);
    const accidental = (accidentals.get(degree) ?? "") !== alteration || courtesy
      ? alteration || "♮" : "";
    accidentals.set(degree, alteration);
    let offset = 0;
    for (const duration of split(dance, start, length)) {
      const tie = offset > 0;
      const flags = duration >= 1 ? 0 : duration >= .5 ? 1 : duration >= .25 ? 2 : 3;
      if (!tie && accidental) system.end += courtesy ? 17 : 9;
      if (Number.isInteger(beat + offset) && beat + offset > 0) system.end += 4;
      const ornament = notes[i+1]?.[4] !== dance ? "fermata"
        : dance === 2 && [9.5, 27.5].includes(start) ? "tr"
        : dance === 3 && [16, 22, 106].includes(start) ? "prall" : "";
      system.heads.push({
        index:i, pitch, x:system.end, y:BOTTOM-5*degree, duration, flags,
        from:n[0] + n[1]*offset/length, to:n[0] + n[1]*(offset+duration)/length,
        beat:beat+offset, accidental:tie ? "" : accidental, slur:!!slur && !tie,
        tie, section, ornament, courtesy, breath:breath && !tie, stem:0, tip:0,
      });
      system.end += 15 + 22 * Math.sqrt(duration);
      offset += duration;
    }
  });
  systems.forEach(s => groupRhythms(s.heads, notes));
  return systems;
}

// Beam by beat, connecting consecutive plain eighth-note pairs except
// the two passages explicitly bracketed in pairs in the Sarabande.
// Stem direction follows the farthest note from the middle line.
// Limit the slope on leaps and leave room for secondary beams.
function groupRhythms(heads: Head[], notes: readonly Note[]) {
  for (let a = 0; a < heads.length;) {
    const first = heads[a]!;
    const [, , , bar, dance] = notes[first.index]!;
    let b = a+1;
    while (first.flags && heads[b]?.flags && !heads[b]!.section && notes[heads[b]!.index]![3] === bar &&
      Math.floor(heads[b]!.beat) === Math.floor(first.beat)) b++;
    const pair = (i:number) => heads[i]?.duration===.5 && heads[i+1]?.duration===.5 &&
      !heads[i+1]!.section && notes[heads[i+1]!.index]![3]===bar;
    if (b===a+2 && pair(a) && !(dance===3 && (bar===21 || bar===22))) {
      while (pair(b) && !heads[b]!.section) b+=2;
    }
    const group = heads.slice(a,b), last = heads[b-1]!;
    const ys = group.map(h => h.y);
    const dir = Math.max(...ys) + Math.min(...ys) <= 2*MIDDLE ? 1 : -1;
    const rise = Math.max(-8,Math.min(8,(last.y-first.y)*.32));
    const slope = rise / Math.max(1,last.x-first.x);
    const base = Math.min((dir > 0 ? HEIGHT - 5 : -5) - Math.max(0,dir*rise),
      Math.max(dir*MIDDLE, ...group.map(h =>
        dir*(h.y-slope*(h.x-first.x)) + (b-a===1 ? 33 : 23 + 4*h.flags))));
    for (const h of group) {
      h.stem = h.x - dir*5.9;
      h.tip = dir*base + slope*(h.x-first.x);
    }
    if (b > a+1) {
      const beam = new Path2D();
      first.beam = beam;
      for (const [k,h] of group.entries()) {
        for (let level=1; level<=h.flags; level++) {
          const next = group[k+1];
          const across = next && next.flags >= level;
          if (!across && (group[k-1]?.flags ?? 0) >= level) continue;
          // A single subdivision hooks towards the inside of its beat.
          const dx = across ? next.stem-h.stem : (k < group.length/2 ? 9 : -9);
          const y = h.tip-dir*(level-1)*7;
          beam.moveTo(h.stem,y);
          beam.lineTo(h.stem+dx,y+dx*slope);
          beam.lineTo(h.stem+dx,y+dx*slope-dir*4.5);
          beam.lineTo(h.stem,y-dir*4.5);
          beam.closePath();
        }
      }
      for (const h of group) h.flags=0;
    }
    a=b;
  }
  for (let i=1; i<heads.length; i++) {
    const h=heads[i]!, left=heads[i-1]!;
    if (!h.slur && !h.tie) continue;
    let end=i;
    if (h.slur) while (heads[end+1]?.slur) end++;
    const right=heads[end]!;
    const dir=left.stem<left.x ? -1 : 1;
    const x=left.x+3, y=left.y+dir*8;
    const x2=right.x-((right.stem<right.x)===(dir>0) ? 9 : 3);
    const y2=right.y+dir*(right.accidental ? 17 : 8);
    const arc=new Path2D(), lift=dir*(h.tie ? 7 : 16);
    arc.moveTo(x,y);
    arc.bezierCurveTo(x+7,y+lift,x2-7,y2+lift,x2,y2);
    arc.bezierCurveTo(x2-7,y2+lift-dir*2.4,x+7,y+lift-dir*2.4,x,y);
    left.arc=arc;
    i=end;
  }
}

// Shapes in staff units (10 px per space), independent of installed music fonts.
const shapes: Record<string,Path2D> = {
  common:new Path2D("M9 2 C8 12 -10 15 -10 0 C-10 -14 8 -13 8 -5 C8 0 1 0 1 -4 C1 -6 3 -7 5 -7 C1 -11 -4 -8 -4 0 C-4 14 6 9 8 2Z"),
  parentheses:new Path2D("M-5 -13 Q-14 0 -5 13 Q-10 0 -5 -13 Z M5 -13 Q14 0 5 13 Q10 0 5 -13 Z"),
  clef:new Path2D("M1 9 C-12 5 -8 -10 2 -10 C22 -10 18 15 -1 15 C-14 15 -19 6 -19 -2 C-19 -17 6 -26 6 -38 C6 -44 -6 -36 -5 -23 L3 21 C5 36 -11 34 -12 26 C-13 18 -3 18 -3 24 Q-3 29 -9 28 C-7 32 3 32 1 21 L-7 -22 C-10 -36 -5 -44 2 -48 C16 -33 4 -24 -5 -15 C-23 1 -14 14 -1 13 C12 12 14 -4 2 -4 C-5 -4 -8 4 1 8 Z"),
  "♯":new Path2D("M-3 -12H-1.8V14H-3Z M2 -14H3.2V12H2Z M-5.5 -4L5.5 -8V-4.5L-5.5 -.5Z M-5.5 4.5L5.5 .5V4L-5.5 8Z"),
  "♭":new Path2D("M-3 -17H-1.6V-2C6 -10 12 0 -3 7Z M-1.6 4.5Q6 -1 -1.6 -1.2Z"),
  "♮":new Path2D("M-3.5 -13H-2V-4L3.5 -6V13H2V4L-3.5 6Z M-2 -1V3L2 1V-3Z"),
  flag:new Path2D("M0 0 C0 9 14 12 8 25 C11 11 3 12 0 8Z"),
  rest:new Path2D("M-5 -9 C-11 -14 -3 -18 -2 -12 Q0 -11 5 -15 L-2 13H-4L0 0 Q-4 6 -8 1 C-12 -4 -4 -7 -4 -1 Q-1 0 1 -3 L3 -11 Q0 -7 -5 -9Z"),
  fermata:new Path2D("M-10 0C-8 -14 8 -14 10 0Q0 -14 -10 0 M-2 -2A2 2 0 1 0 2 -2A2 2 0 1 0 -2 -2"),
  prall:new Path2D("M-11 0L-7 -5L-1 0L2 -4L8 1L11 -2L7 5L1 0L-2 4L-8 -1L-11 2Z"),
};

function mark(c: Pen, key: string, x: number, y: number, flip = 1) {
  c.save();
  c.translate(x,y);
  c.scale(1,flip);
  c.fill(shapes[key]!, key==="♯" || key==="clef" ? "nonzero" : "evenodd");
  c.restore();
}

function drawHead(c: Pen, h: Head, color: string) {
  const {x,y,duration,stem,tip} = h;
  c.fillStyle=INK;
  if (h.beam) c.fill(h.beam);
  if (h.arc) c.fill(h.arc);
  for (let line=TOP-10; line>=y; line-=10) c.fillRect(x-10,line-.7,20,1.4);
  for (let line=BOTTOM+10; line<=y; line+=10) c.fillRect(x-10,line-.7,20,1.4);
  if (h.breath) {
    c.fillStyle=TEAL;
    c.font="italic bold 25px Georgia,serif";
    c.fillText(",",x-(h.accidental ? 23 : 14),31);
  }
  c.fillStyle=color;
  if (h.accidental) {
    const sign=x-(h.courtesy ? 19 : 15);
    if (h.courtesy) mark(c,"parentheses",sign,y);
    mark(c,h.accidental,sign,y);
  }
  const dir = stem < x ? 1 : -1;
  c.fillRect(stem-.7,tip,1.4,y+dir-tip);
  for (let j=0; j<h.flags; j++) mark(c,"flag",stem,tip-dir*j*7,-dir);
  c.beginPath();
  c.ellipse(x,y,6.9,4.6,-.38,0,2*Math.PI);
  if (duration>=2) c.ellipse(x,y,5.7,2.3,-.53,0,2*Math.PI);
  c.fill("evenodd");
  if ([.75,1.5,3].includes(duration)) {
    c.beginPath();
    c.arc(x+12,(BOTTOM-y)%10 ? y : y-5,1.8,0,2*Math.PI);
    c.fill();
  }
  if (h.ornament) {
    const over=Math.min(TOP-8,y-8,tip-5);
    if (h.ornament==="tr") {
      c.font="italic bold 18px Georgia,serif";
      c.fillText("tr",x,over);
    } else mark(c,h.ornament,x,Math.max(11,over-2));
  }
}

function staff(c: Pen, w: number, dance: number, offset: number, system: System, position: number,
               current: Head | undefined, hover: Head | undefined, opening: boolean) {
  const {heads,bars,end}=system;
  const right=w-offset;
  c.save();
  c.translate(offset,0);
  if (current || opening) {
    const x=opening ? 16 : position;
    const fade=c.createLinearGradient(x-32,0,x+1,0);
    fade.addColorStop(0,"#ffcb7500");
    fade.addColorStop(1,"#ffcb752d");
    c.fillStyle=fade;
    c.fillRect(x-32,5,33,HEIGHT-10);
    c.fillStyle="#ffcb7580";
    c.fillRect(x,5,1,HEIGHT-10);
    c.fillStyle=WARM;
    c.beginPath();
    c.moveTo(x-4,HEIGHT-1);
    c.lineTo(x+5,HEIGHT-1);
    c.lineTo(x+.5,HEIGHT-7);
    c.fill();
    if (current) {
      c.fillStyle="#ffc26438";
      c.beginPath();
      c.ellipse(current.x,current.y,11,8,-.38,0,2*Math.PI);
      c.fill();
    }
  }
  if (hover && hover!==current) {
    c.fillStyle="#78dfce28";
    c.beginPath();
    c.roundRect(hover.x-11,5,22,HEIGHT-10,7);
    c.fill();
  }
  c.textAlign="center";
  c.font="italic 14px Georgia,serif";
  for (const bar of bars) {
    if (bar.x < -offset || bar.x > right) continue;
    c.fillStyle="#c3c1b5";
    if (bar.section) c.fillRect(bar.x-5.6,TOP,1.2,40);
    c.fillRect(bar.x-.6,TOP,1.2,40);
    if (bar.bar && bar.x+offset>78 && bar.x<right-10) c.fillText(String(bar.bar),bar.x,18);
  }
  if (dance===1) {
    c.fillStyle=opening ? WARM : INK;
    mark(c,"rest",16,MIDDLE);
  }
  if (end<right) {
    c.fillStyle=INK;
    c.fillRect(end-7,TOP,1.5,40);
    c.fillRect(end-3,TOP,5,40);
  }
  for (const h of heads) {
    if (h.x < -offset-260) continue;
    if (h.x > right+24) break;
    drawHead(c,h,h===current ? WARM : h===hover ? TEAL : INK);
  }
  c.restore();

  // Feather just the cropped edges. The clef and metre stay on the desk.
  c.save();
  const mask=c.createLinearGradient(0,0,w,0);
  mask.addColorStop(0,"transparent");
  mask.addColorStop(64/w,"transparent");
  mask.addColorStop(80/w,INK);
  mask.addColorStop(1-15/w,INK);
  mask.addColorStop(1,"transparent");
  c.globalCompositeOperation="destination-in";
  c.fillStyle=mask;
  c.fillRect(0,0,w,HEIGHT);
  c.restore();
  c.save();
  c.globalCompositeOperation="destination-over";
  c.fillStyle="#919692";
  for(let y=TOP; y<=BOTTOM; y+=10) c.fillRect(2,y-.45,w-4,.9);
  c.restore();
  c.fillStyle=INK;
  c.textAlign="center";
  mark(c,"clef",25,BOTTOM-10);
  if (dance===1) mark(c,"common",53,MIDDLE);
  else {
    c.font="900 26px Georgia,serif";
    c.fillText(String(meters[dance]),52,TOP+19);
    c.fillText("4",52,TOP+39);
  }
}

// A monotone cubic passes through every onset at its scheduled frame.
// Harmonic-mean tangents keep the scroll speed continuous at a breath or leap.
function position(heads: Head[], index: number, frame: number) {
  const left=heads[index]!, right=heads[index+1];
  if (!right || frame<=left.from) return left.x;
  const span=right.from-left.from, t=(frame-left.from)/span;
  const rate=(a:Head,b:Head)=>(b.x-a.x)/(b.from-a.from);
  const v=rate(left,right), prev=heads[index-1], next=heads[index+2];
  const before=prev ? 2/(1/v + 1/rate(prev,left)) : 0;
  const after=next ? 2/(1/v + 1/rate(right,next)) : 0;
  return left.x + span*t*(t*(3-2*t)*v + (1-t)*((1-t)*before-t*after));
}

function clock(frame: number) {
  const s=Math.floor(frame/RATE);
  return Math.floor(s/60)+":"+String(s%60).padStart(2,"0");
}
function barName(bar: number) { return bar ? "Bar "+bar : "Pickup"; }
const rhythm: Record<number,string> = {
  .125:"32nd", .25:"16th", .5:"Eighth", .75:"Dotted eighth", 1:"Quarter",
  1.5:"Dotted quarter", 2:"Half", 3:"Dotted half",
};
const marks: Record<string,string> = {
  tr:"Trill mark", prall:"Upper mordent", fermata:"Fermata",
};

export function createScore(host: HTMLElement, notes: readonly Note[], seek: (seconds:number)=>void,
  joined: (i:number)=>boolean|undefined) {
  let systems=engrave(notes);
  const pages = new Map([[notes, systems]]);
  function follow(next: readonly Note[]) {
    if (next === notes) return;
    notes = next;
    systems = pages.get(next) ?? engrave(next);
    pages.set(next, systems);
    down = target = undefined;
  }
  const strip=document.createElement("div");
  strip.className="oboe-score";
  const line=document.createElement("div");
  const span=(name:string)=>{
    const s=document.createElement("span");
    s.className=name;
    line.append(s);
    return s;
  };
  const title=span("dance"), where=span("location"), pitch=span("written"),
    detail=span("articulation"), sign=span("mark"), hint=span("jump");
  const canvas=document.createElement("canvas");
  const c=canvas.getContext("2d")!;
  canvas.tabIndex=0;
  canvas.setAttribute("role","slider");
  canvas.setAttribute("aria-label","Written score. Select a note or use the arrow keys to play from it. Page up or down moves by bar.");
  canvas.setAttribute("aria-valuemin","1");
  canvas.setAttribute("aria-valuemax",String(notes.length));
  strip.append(line,canvas);
  host.replaceChildren(strip);
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  let seconds=0, pointer=-1, cursor=0, target: Head | undefined, down: Head | undefined;
  const set=(el:HTMLElement,value:string)=>{ if (el.textContent!==value) el.textContent=value; };

  function draw(t:number) {
    seconds=t;
    const ratio=Math.min(devicePixelRatio,3), height=canvas.clientHeight, width=canvas.clientWidth;
    const scale=height/HEIGHT;
    const w=width/scale;
    if (!height || w<100) return;
    const bw=Math.round(width*ratio), bh=Math.round(height*ratio);
    if (canvas.width!==bw || canvas.height!==bh) {canvas.width=bw; canvas.height=bh;}
    c.setTransform(bw/w,0,0,bh/HEIGHT,0,0);
    c.clearRect(0,0,w,HEIGHT);
    const frame=Math.floor(t*RATE+1e-7);
    let dance=1;
    // Show the next pickup during the recital's 400 ms lead-in.
    while (dance<4 && frame>=systems[dance]!.heads.at(-1)!.to &&
      systems[dance+1]!.heads[0]!.from-frame<=.4*RATE) dance++;
    const system=systems[dance]!, {heads,end}=system;
    let lo=0, hi=heads.length;
    while (lo+1<hi) {
      const mid=(lo+hi)>>1;
      if (heads[mid]!.from<=frame) lo=mid;
      else hi=mid;
    }
    const h=heads[lo]!, next=heads[hi];
    const active=frame>=h.from && frame<h.to;
    const opening=dance===1 && frame<h.from;
    cursor=h.index;
    const n=notes[cursor]!;
    const x=reduced.matches ? h.x : position(heads,lo,frame);
    const room=w-84;
    const left=reduced.matches ? Math.floor(h.x/(.7*room))*.7*room-room*.14 : x-room*.30;
    const offset=84 - Math.max(0,Math.min(end-room+24,left));
    target=undefined;
    if (pointer/scale>=76 && pointer/scale<w-8) {
      const local=pointer/scale-offset;
      for (const head of heads) {
        if (head.x>local+32 || head.x+offset>w-8) break;
        if (head.x+offset<76) continue;
        if (Math.abs(head.x-local)<(target ? Math.abs(target.x-local) : 32)) target=head;
      }
    }
    staff(c,w,dance,offset,system,x,active?h:undefined,target,opening);
    set(title,dances[dance]!);
    const beat=1+Math.floor(h.beat + Math.max(0,Math.min(.99999,(frame-h.from)/(h.to-h.from)))*h.duration);
    set(where,barName(n[3])+(n[3] ? "  ·  Beat "+beat : ""));
    set(pitch,active ? h.pitch : opening ? "Rest" : frame<h.from ? "Ready" : !next ? "Release" : next.breath ? "Breath" : "Rest");
    pitch.classList.toggle("note-name", active);
    const stroke=h.tie ? "Tied" : h.slur ? "Printed slur" : (joined(h.index) ?? n[5]) ? "Joined" : "Tongued";
    set(detail,active ? rhythm[h.duration]+"  ·  "+stroke : opening ? "16th" : "");
    set(sign,active ? dance===1 && n[3]===20 ? "Second ending" : marks[h.ornament] ?? "" : "");
    const valueHint=target && width>365 ? rhythm[target.duration]+"  ·  " : "";
    const barHint=target && width>1000 ? barName(notes[target.index]![3])+"  ·  " : "";
    set(hint,target ? "▶  "+barHint+target.pitch+"  ·  "+valueHint+clock(notes[target.index]![0]) : "Play from any note");
    canvas.style.cursor=target ? "pointer" : "default";
    const value=String(cursor+1);
    if (canvas.getAttribute("aria-valuenow")!==value) canvas.setAttribute("aria-valuenow",value);
    const label=[title,where,pitch,detail,sign].map(s=>s.textContent).filter(Boolean).join(" ");
    if (canvas.getAttribute("aria-valuetext")!==label) canvas.setAttribute("aria-valuetext",label);
  }

  function point(event:MouseEvent) {
    pointer=event.clientX-canvas.getBoundingClientRect().left;
    draw(seconds);
  }
  canvas.onpointermove=point;
  canvas.onpointerdown=e=>{point(e);down=target;};
  canvas.onpointercancel=()=>{down=undefined;pointer=-1;draw(seconds);};
  canvas.onpointerleave=()=>{pointer=-1;draw(seconds);};
  function jump(index:number) {
    pointer=-1;
    down=undefined;
    seek(notes[Math.max(0,Math.min(notes.length-1,index))]![0]/RATE);
  }
  canvas.onclick=e=>{
    if (!down) point(e);
    const chosen=down ?? target;
    if (chosen) jump(chosen.index);
  };
  canvas.onkeydown=e=>{
    const step:Record<string,number>={ArrowLeft:cursor-1,ArrowRight:cursor+1,ArrowUp:cursor+1,
      ArrowDown:cursor-1, Home:0,End:notes.length-1,Enter:cursor};
    let index=step[e.key];
    if (e.key==="PageUp" || e.key==="PageDown") {
      index=cursor;
      const currentBar=notes[cursor]![3];
      const delta=e.key==="PageUp" ? -1 : 1;
      while (notes[index]?.[3]===currentBar) index+=delta;
      while (index>0 && notes[index-1]?.[3]===notes[index]?.[3]) index--;
    }
    if (index===undefined) return;
    e.preventDefault();
    jump(index);
  };
  new ResizeObserver(()=>{requestAnimationFrame(()=>draw(seconds))}).observe(canvas);
  draw(0);
  return {draw, follow};
}
