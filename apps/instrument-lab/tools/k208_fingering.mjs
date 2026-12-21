// Choose a sequence of hand positions for the two voices of K.208.
// The player is inferred. Neither hands nor loads are read from audio.
import { Vector3 } from "three";
import { armPose } from "../src/anatomy/arm.js";
import { armLayout, armSection, base, bones, jointPose, landing, manualKeys, separated, spans, inward, outward, rad } from "../src/anatomy/manual.js";
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};

const square = x => x*x;
const distance = (a,b) => Math.hypot(...a.map((x,i) => x-b[i]));

function assign(block, side, palm) {
  const pads = new Map();
  let options = [{cost:0, placements:[], last:[]}];
  for (const e of block) {
    if (!pads.has(e.key)) pads.set(e.key, bones.map((_,d) => landing(palm,side,e.surface,d)).filter(Boolean));
    const next = [];
    for (const spot of pads.get(e.key)) {
      const {d,tip} = spot;
      for (const option of options) {
        const old = option.last[d];
        if (old && e.on-old.end < .005+distance(old.tip,tip)/1500) continue;
        if (option.last.some((other,j) => other && other.end>e.on &&
          !separated(palm,side,d,tip,j,other.tip))) continue;
        const prev = option.placements.at(-1);
        const repeat = option.placements.findLast(q => q.key===e.key);
        let cost = option.cost + spot.cost;
        if (prev) {
          const step = (e.key-prev.key)*side;
          if ((d-prev.d)*step<0) cost += 1.1;
          if (step && prev.d===d) cost += 3;
          if (step && Math.abs(step)<=2) cost += .2*square(Math.abs(d-prev.d)-1);
        }
        if (repeat && repeat.d!==d) cost += .85;
        const pose = {...spot,key:e.key,start:e.on,end:e.end,event:e};
        const last = option.last.slice();
        last[d] = pose;
        next.push({cost, placements:[...option.placements,pose],last});
      }
    }
    if (!next.length) return;
    next.sort((a,b)=>a.cost-b.cost);
    options = next.slice(0,8);
  }
  return options;
}

export function positions(block, side) {
  const xs = block.map(e=>e.surface.x);
  const lo = Math.max(...xs) - (side>0 ? 97 : 120);
  const hi = Math.min(...xs) + (side>0 ? 120 : 97);
  const alternatives = [];
  for (let x = Math.ceil(lo/6)*6; x <= hi; x+=6)
    for (const y of [-26,-14,-2,10,22])
      for (const z of [52,43,60]) {
        const palm = [x,y,z];
        for (const a of assign(block,side,palm)??[]) {
          alternatives.push({ palm, placements:a.placements,
            cost:a.cost + .25*square((y+16)/24) + .26*square((z-51)/11) });
        }
      }
  return alternatives;
}

function transition(prior, pose, side, start) {
  const shift = distance(prior.palm,pose.palm);
  const begin = Math.max(prior.finish,start-.32);
  // For a cubic stop-to-stop slide the maxima are 1.5 D/T and
  // 6 D/T². Reserve time for both. The short transfer off a held
  // note can break the acceleration budget even at a low peak speed.
  const travel = Math.max(1.5*shift/1450, Math.sqrt(6*shift/20000));
  if (start-begin<travel) return;
  let cost = 0, depart = begin, lifts;
  for (const old of prior.held) {
    let end = old.end;
    if (old.end>begin) {
      // A depressed finger is an anchor. Move only within its reachable
      // set, or defer the translation until that particular finger lifts.
      const origin = base(pose.palm,old.d,side);
      const [x,y,z] = old.tip.map((u,i)=>u-origin[i]);
      const [lo,hi] = spans[old.d];
      const a = Math.atan2(side*x,y);
      if (Math.hypot(x,y,z-9)>=hi || Math.hypot(x,y,z+4)<=lo ||
          a<inward[old.d]*rad || a>outward[old.d]*rad) {
        end = Math.min(end,start-Math.max(.035,travel));
        depart = Math.max(depart,end);
      }
    }
    for (const next of pose.placements) {
      if (old.d===next.d) {
        end = Math.min(end,next.start-.005-distance(old.tip,next.tip)/1500);
        if (old.key!==next.key) cost+=.85;
      } else {
        // Changing finger order also displaces the incoming pad by
        // the width of the old finger. Reserve its flight time.
        const over = Math.max(0,(old.tip[0]-next.tip[0])*side*Math.sign(next.d-old.d));
        const gap = Math.max(.024,.006+(19+over)/1300);
        if (end>next.start-gap &&
            !separated(pose.palm,side,next.d,next.tip,old.d,old.tip)) end = next.start-gap;
      }
    }
    if (end < old.end) {
      // Hand the note to the falling damper a little earlier when
      // walking an octave or exchanging inner voices. Keep the attack.
      if (old.end-end>.145 || end<old.start+old.event.rise+.024) return;
      (lifts??=new Map()).set(old,end);
      cost += 3+square((old.end-end)/.023);
    }
  }
  if (depart>=start) return;
  const speed = 1.5*shift/(start-depart);
  if (start-depart+1e-10<travel) return;
  const old = prior.placements.at(-1), next = pose.placements[0];
  const step = (next.key-old.key)*side;
  if ((next.d-old.d)*step<0) cost += .7;
  if (step && Math.abs(step)<=2) cost+=.6*square(Math.abs(next.d-old.d)-1);
  return { prior, depart, lifts, cost:prior.cost+cost+square(speed/650)+square(shift/48) };
}

function phrase(events, side) {
  // Group the fingers of a rolled chord. Keep overlapping holds from
  // the preceding group in the search until each can actually lift.
  const groups = [];
  for (const e of events) {
    if (!groups.length || e.on >= groups.at(-1).at(-1).on+.083) groups.push([]);
    groups.at(-1).push(e);
  }
  let path = [];
  for (const group of groups) {
    const options = positions(group,side);
    if (!options.length) throw Error("Unreachable grip "+JSON.stringify(group.map(e=>[e.on,e.key,e.end])));
    const start = group[0].on, finish = Math.max(...group.map(q=>q.on+q.rise));
    const states = [];
    for (const pose of options) {
      let best;
      if (!path.length) best = {cost:0,depart:0};
      for (const prior of path) {
        if (best && prior.cost>=best.cost) break;
        const candidate = transition(prior,pose,side,start);
        if (candidate && (!best || candidate.cost<best.cost)) best=candidate;
      }
      if (best) {
        const held = (best.prior?.held??[]).filter(e=>e.end>finish-.15 && !best.lifts?.has(e));
        for (const q of pose.placements) held.push(q);
        states.push({...pose,...best,held,group,start,finish,cost:best.cost+pose.cost});
      }
    }
    if (!states.length) throw Error("Unreachable change at "+start+" to "+group.map(e=>e.key)+
      " from "+[...new Set(path.map(s=>s.held.filter(q=>q.end>start).map(q=>q.key+"/"+q.d).join(",")))]);
    states.sort((a,b)=>a.cost-b.cost);
    // Retain alternatives across digits. Otherwise 100 small shifts of
    // a thumb can evict the only index that leaves room for the descent.
    const counts = new Map();
    path = [];
    for (const state of states) {
      const code = state.placements.reduce((id,p)=>6*id+p.d,0);
      const n = counts.get(code)??0;
      if (n >= 32) continue;
      counts.set(code,n+1);
      path.push(state);
      if (path.length===144) break;
    }
  }
  for (let s=path[0]; s; s=s.prior) {
    if (s.lifts) for (const [q,end] of s.lifts) q.event.off = end-.023;
    s.group.forEach((e,i)=>{
      const {d,tip} = s.placements[i];
      const {angles,yaw,roll,error} = jointPose(s.palm,tip,d,side);
      if (error>.001) throw Error("Finger outside range at "+e.on);
      Object.assign(e,{finger:d, palm:s.palm, land:tip, pose:[...angles,yaw,roll],
        arrival:s.start, depart:s.depart});
    });
  }
}

// Reconstruct each complete transfer using the same three-dimensional
// elbow branch as the viewer. Test reach and rates including the curved
// part of the path. These are study-player limits, not observations.
function checkTransfer(events, centre) {
  const hands = [];
  const report = { moves:0, speed:0, acceleration:0, shoulder:0, elbow:0, wrist:0, pad:0 };
  for (const hand of [1,0]) {
    const side=hand?-1:1;
    const fingers=[];
    const line=events.filter(e=>e.hand===hand);
    hands.push(line);
    let prior=line[0];
    for (const e of line) {
      const previous=fingers[e.finger];
      if (previous) {
        const dt=e.on-previous.off-.023;
        if (dt<=0) throw Error("Occupied finger at "+e.on);
        report.pad=Math.max(report.pad,.0015*distance(previous.land,e.land)/dt);
      }
      fingers[e.finger]=e;
      const d=.001*distance(e.palm,prior.palm);
      if (d===0) continue;
      const dt=e.arrival-e.depart;
      report.moves++;
      report.speed=Math.max(report.speed,1.5*d/dt);
      report.acceleration=Math.max(report.acceleration,6*d/(dt*dt));
      let a,b;
      for(let j=0;j<=12;j++){
        const f=j/12, s=f*f*(3-2*f);
        const palm=prior.palm.map((x,i)=>x+s*(e.palm[i]-x));
        const arm=armLayout(palm,side,centre);
        const {wrist,elbow,shoulder}=armPose(...[arm.wrist,arm.shoulder,arm.guide].map(v=>new Vector3(...v)));
        const u=elbow.clone().sub(shoulder), v=wrist.clone().sub(elbow);
        if (a) {
          report.shoulder=Math.max(report.shoulder,12*u.angleTo(a)/dt);
          report.elbow=Math.max(report.elbow,12*Math.abs(u.angleTo(v)-a.angleTo(b))/dt);
          report.wrist=Math.max(report.wrist,12*v.angleTo(b)/dt);
        }
        a=u; b=v;
      }
      prior=e;
    }
  }
  // Both wrists can visit the middle of the manual, at different
  // times. Each cubic is monotone between consecutive knots in the
  // union of their departure and arrival times. Bound each such
  // interval by the closest endpoints of the two traversed ranges.
  const knots=[...new Set(events.flatMap(e=>[e.depart,e.arrival]))].sort((a,b)=>a-b);
  const tracks=hands.map(line=>{
    let next=0;
    return knots.map(time=>{
      while (next<line.length && line[next].arrival<=time) next++;
      const a=line[next-1]??line[0], b=line[next];
      if (!b || time<=b.depart) return a.palm[0];
      const f=(time-b.depart)/(b.arrival-b.depart);
      return a.palm[0]+f*f*(3-2*f)*(b.palm[0]-a.palm[0]);
    });
  });
  const [left,right]=tracks;
  report.palmClearance=Math.min(...knots.slice(1).map((_,i)=>
    Math.min(right[i],right[i+1])-Math.max(left[i],left[i+1])));
  if (!(report.speed<=1.45 && report.acceleration<=20.00001 && report.pad<=2.25 &&
      report.shoulder<=5 && report.elbow<=8 && report.wrist<=9 && report.palmClearance>=100))
    throw Error("Transfer limits exceeded "+JSON.stringify(report));
  return report;
}

export function fingering({card,events}) {
  const count = card.last_key-card.first_key+1;
  const keys = manualKeys(card.first_key,count,42.5,1000*(count+5)*card.pitch_m-85,9.82);
  for (const e of events) {
    e.surface = keys[e.key-card.first_key];
    e.end = e.off+.023;
  }
  // A neighbour on a raised slip needs room for the shaft of the
  // finger as well as the pad. Use the free side of the broad key
  // head. The offset leaves at least 7 mm to the outer edge.
  for (const e of events) {
    if (e.surface.sharp) continue;
    const nearby = new Set(events.filter(b => b.hand === e.hand && b.surface.sharp &&
      Math.abs(b.surface.x-e.surface.x) < 15 && b.on < e.end+.025 && e.on < b.end+.025)
      .map(b => Math.sign(e.surface.x-b.surface.x)));
    if (nearby.size) e.surface = { ...e.surface,
      x: e.surface.x + (nearby.size === 1 ? 4*[...nearby][0] : 0), near: true };
  }
  for (const hand of [0,1]) phrase(events.filter(e=>e.hand===hand),hand?-1:1);
  const reach=checkTransfer(events,500*(count+5)*card.pitch_m);
  const plan=events.map(({finger,palm,land,pose,arrival,depart,off})=>({finger,palm,land,pose,arrival,depart,off}));
  return { bones, reach, plan };
}

function supports({card, events}) {
  const centre = 500*(card.last_key-card.first_key+6)*card.pitch_m;
  const height = adult.stature_mm/1000;
  // Estimated adult, 70 kg. Plagenhoef et al. (1983), hand 0.65%.
  return {
    arm: [height*adult.upper_arm_fraction, height*adult.forearm_fraction, 70*.0065],
    sections: events.map(e => armSection(e.palm,e.hand?-1:1,centre)),
  };
}

if (import.meta.main && process.argv[2] === "--bones") {
  process.stdout.write(JSON.stringify(bones));
} else if (import.meta.main) {
  let text = "";
  for await (const chunk of process.stdin) text += chunk;
  const prepare = process.argv[2] === "--supports" ? supports : fingering;
  process.stdout.write(JSON.stringify(prepare(JSON.parse(text))));
}
