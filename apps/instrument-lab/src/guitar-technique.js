// Drop D, low to high. A stop gives fret, finger, inset behind the crown
// (mm). An x on the chart excludes that string from the sweep.
import {articulate,knuckle,boardPoint,wireY,wireZ,brace,thumbBehind,spanLimits,homeWrist,nextWire,landing} from "./guitar-posture.js";
import {RATE,stroke} from "./guitar-engine.js";

export const grips={
  Open:[0,0,0,0,0,0],
  D:[0,0,0,[2,1,14],[3,3,6],[2,2,4]],
  Dm:[0,0,0,[2,2,5],[3,3,6],[1,1,5]],
  G:[[5,3,15],[5,4,4],0,0,0,[3,1,5]],
  // The three bass stops share one fret in drop D. Use the narrower
  // last three fingers and keep the entire grip in the bearing region.
  Em:[[2,2,23],[2,3,12],[2,4,2.5],0,0,0],
  A7:[-1,0,[2,1,15],0,[2,2,4],0],
  Am:[-1,0,[2,2,15],[2,3,4],[1,1,6],0],
  C:[-1,[3,3,6],[2,2,6],0,[1,1,5],0],
};

// A natural harmonic is a request to touch the first node from the
// nut. The scale includes saddle compensation. A nearby fret is just
// a landmark. Its crown never becomes the end of the vibrating span.
export const nodes={
  2:{mark:"XII",interval:12},
  3:{mark:"VII",interval:19},
  4:{mark:"V",interval:24},
};
export function harmonic(digits,name,partial,s,wires,previous){
  if(!nodes[partial]||!wires[s])throw Error("Unknown harmonic position");
  const shape=Array(wires.length).fill(0);
  shape[s]=[0,2,1000*wires[s][0]*(1-1/partial)];
  const grip=fingering(digits,name,shape,wires,previous);
  const [seat]=grip.seats,d=seat[4];
  const p=articulate(knuckle(grip.wrist,true,d),boardPoint(seat,wires),d,true,digits[d]);
  if(p.error>.02)throw Error("Hand span exceeded");
  // Give a slower wire more time under the pad. Between two 50 ms
  // reaches allow twelve round trips, limited by the player's dwell.
  const [length,tension,density]=wires[s];
  const duration=Math.min(.30,.10+12*2*length*Math.sqrt(density/tension));
  grip.touch={s,partial,params:[d,...p.angles,p.yaw,1,.0014,duration,seat[5]/1000,0,p.roll]};
  return grip;
}

// Solve the small set of hand shapes once per change. The palm must
// approach from the treble side while every occupied digit can reach.
export function grasp(digits,name,fret=0,string=5,wires){
  const shape=grips[name].slice();
  const count=wires?.length??shape.length;
  while(shape.length<count)shape.push(name==="Open"?0:-1);
  if(string<0||string>=count)throw Error("String outside fingerboard");
  if(name==="Open"&&fret)shape[string]=[fret,2,6];
  return fingering(digits,name,shape,wires);
}

export function fingering(digits,name,shape,wires,previous,origin){
  const count=shape.length;
  const frets=shape.map(f=>typeof f==="number"?f:f[0]);
  const seats=[];
  shape.forEach((stop,s)=>{
    if(Array.isArray(stop))seats.push([0,Infinity,s,...stop]);
  });
  // During a transfer the palm must reach both stops at once.
  if(origin)seats.push(origin);
  const middle=wireY(2.5,-585,count);
  // An open note does not require the palm to travel back to the nut.
  let wrist=previous??homeWrist(count),best=Infinity;
  if(seats.length){
    const targets=seats.map(e=>boardPoint(e,wires));
    const [folded,outstretched]=spanLimits(0,digits[0],true);
    const center=targets.reduce((sum,p,i)=>sum+p[0]-[0,-29,-9,10,28][seats[i][4]],0)/seats.length;
    // Only evaluate the full IK at the winning palm.
    for(let u=-3;u<=3;u++)for(let j=-6;j<=6;j++)for(let v=40;v<=77+middle;v+=3){
      const path=[center+j*3,v,104,middle-25,u*.165];
      // The opposing thumb needs room to flex around the heel. Reserve
      // travel for pulp deformation when the chord takes a load.
      const {tip}=thumbBehind(path,count);
      const cmc=knuckle(path,true,0);
      const reach=Math.hypot(...tip.map((y,k)=>y-cmc[k]));
      if(reach<folded+1||reach>outstretched-1000*digits[0][17])continue;
      let cost=j*j+u*u+Math.max(0,40+middle-v)**2*4;
      if(previous)cost+=(path[0]-previous[0])**2+(path[1]-previous[1])**2;
      for(let i=0;i<targets.length;i++){
        const d=seats[i][4],base=knuckle(path,true,d);
        const [x,y,z]=base.map((t,k)=>t-targets[i][k]);
        const r=Math.hypot(x,y,z);
        const l=1000*(digits[d][0]+digits[d][1]+digits[d][2]);
        const stretch=Math.max(0,r-.93*l,.53*l-r);
        cost+=stretch**2*500+x*x*.45+(r-.68*l)**2;
      }
      if(cost<best){best=cost;wrist=path;}
    }
    if(!Number.isFinite(best))throw Error("Unsupported chord shape");
  }
  if(origin)seats.pop();
  const stops=seats.filter(seat=>seat[3]>0).map(seat=>{
    const [,,s,f,d,inset]=seat;
    const pose=articulate(knuckle(wrist,true,d),boardPoint(seat,wires),d,true,digits[d]);
    if(pose.error>.02)throw Error("Hand span exceeded");
    return [s,d,...pose.angles,pose.yaw,1.68,.0025,0,inset/1000,f,pose.roll];
  });
  const first=name==="Open"&&count>6?count-1:frets[0]<0?1:0;
  return {id:[name,...shape].join("/"),name,frets,first,seats,stops,wrist,support:brace(digits,wrist,count)};
}

// A left-hand change has to be reachable while the former stop is
// still bearing on the same string. Leave all other fingers in place.
export function link(digits,grip,s,f,wires){
  if(grip.touch)return null;
  const before=grip.frets[s];
  if(before<0||f<0||f>12||f===before)return null;
  const shape=grip.frets.slice(),origin=grip.seats.find(q=>q[2]===s);
  for(const [,,wire,fret,d,inset] of grip.seats)shape[wire]=[fret,d,inset];
  const under=grip.anchor?.[2]===s&&grip.anchor[3]===f?grip.anchor:null;
  const places=[];
  if(under)places.push(under[4]);
  else if(f===0)places.push(0);
  else{
    // Nearer the nut the same interval will need a larger spread.
    const [x,y]=boardPoint([0,0,s,f,0,5],wires);
    for(let d=1;d<=4;d++){
      if(grip.seats.every(seat=>{
        const [u,v]=boardPoint(seat,wires),dx=x-u,k=d-seat[4];
        return k&&Math.hypot(dx,y-v)>=13.4&&dx*Math.sign(k)>=-5&&Math.abs(dx)<=[0,53,83,115][Math.abs(k)];
      }))places.push(d);
    }
    const pivot=origin?.[4]??Math.min(2,f);
    places.sort((a,b)=>Math.abs(a-pivot)-Math.abs(b-pivot));
  }
  for(const d of places){
    shape[s]=d?[f,d,under?.[5]??5]:0;
    try{
      const next=fingering(digits,grip.name,shape,wires,grip.wrist,origin);
      if(origin){
        const digit=origin[4],base=knuckle(next.wrist,true,digit);
        if(articulate(base,boardPoint(origin,wires),digit,true,digits[digit]).error>.02)continue;
      }
      if(origin&&f>before)next.anchor=origin;
      return {shape:next,join:{s,from:grip.id,origin,rising:f>before}};
    }catch(e){
      if(!/span exceeded|Unsupported chord shape|thumb out of reach/.test(e.message))throw e;
    }
  }
  return null;
}

// A single palm carries p-i-m-a. The slider places the hand, leaving
// room between the four nails. The thumb moves with the wrist to the
// extended register. In a brush the whole palm crosses the strings.
export function motion(digits,grip,s,centre,depth,direction=0,speed=1,wires,finger,restMs=0,returnMs=0,angle=0){
  const brush=direction!==0;
  const d=brush?(direction===1?0:1):finger??(s>=6?0:Math.max(0,s-2));
  // Translate the group at the saddle. Clamping an individual nail
  // here would close the gap between the middle and ring fingers.
  // On higher harmonics bring the hand towards the bridge. The
  // distance available before the first node shrinks as 1 / partial.
  const scale=grip.touch?.s===s?2/grip.touch.partial:1;
  const anchor=scale===1?Math.max(34,centre):34+scale*Math.max(0,centre-34);
  const x=brush?centre:Math.min(199,anchor+[34,8,-6,-21][d]);
  const y=brush?0:wireY(s,-x,wires?.length);
  const wrist=grip.wrist.slice();
  wrist[2]=brush?x-(d?12:43):anchor-6;
  const home=wireY(2.5,-anchor,wires?.length)-25;
  wrist[3]=brush?(d?-28:-14):s<6?home:Math.min(home,y+6);
  const z=wires&&!brush?wireZ(wires[s],-x,grip.frets[s]):11;
  const pose=articulate(knuckle(wrist,false,d),[-x,y,z],d,false,digits[d]);
  if(pose.error>.02)throw Error("Hand span exceeded");
  const params=stroke(pose);
  if(brush){
    params[5]=1.37;params[6]=depth/1000;params[7]=direction*.57;
    const first=direction===1?grip.first:5,last=direction===1?5:grip.first;
    return {wrist,d,x,depth,direction,home:[anchor-6,home],params:[
      first,last,speed,...params,x/1000,pose.roll
    ]};
  }
  params[6]*=depth/1000;
  // Degrees away from the top normal. p travels against i-m-a.
  // A landing on the next string below determines its own direction.
  if(angle)params[7]=(d?-1:1)*angle*Math.PI/180;
  const move={wrist,d,x,depth,s,direction,params:[...params,x/1000,grip.frets[s],pose.roll]};
  if(grip.touch?.s===s)move.touch=grip.touch;
  if(returnMs&&!move.touch){
    // Use the original hand position and come back normal to the
    // wire. As in apoyando, ask for one sixth of a pad of indentation.
    move.rest={s,after:Math.round(returnMs*RATE/1000),
      params:[...params.slice(0,5),1,digits[d][17]/6,.085,x/1000,grip.frets[s],pose.roll,0]};
  }else if(restMs){
    const neighbour=nextWire(s,d,wires.length);
    if(neighbour!=null){
      const f=Math.max(0,grip.frets[neighbour]);
      const rest=landing(digits,wires,d,neighbour,f,x,knuckle(wrist,false,d),restMs/1000);
      if(rest){
        // Aim across the strings. At full depth the motor's drop
        // normal to the pad is recovered by climbing the nail margin.
        // Actual wire direction and separation come from contact.
        move.params[7]=(d?-1:1)*Math.atan2(params[6],digits[d][13]);
        move.rest=rest;
      }
    }
  }
  return move;
}

// One treble voice alternates ring, middle and index. The thumb
// remains available for the bass. Keep each finger's own line of pull,
// nail and station, even on the same string at the same hand position.
export function tremolo(digits,grip,s,centre,depth,wires,hz,angle=0){
  if(!hz||s<3||s>5||grip.touch)return null;
  const moves=[3,2,1].map(d=>motion(digits,grip,s,centre,depth,0,1,wires,d,0,0,angle));
  return {s,moves,period:Math.round(RATE/Math.min(13,Math.max(5,hz)))};
}

// A pair of right-hand studies over one D minor grip. The same thumb
// line and pulse accompany both figures. Send intentions to the live
// rotation queue. It has to reach, load and clear each wire in turn.
export function pickingStudy(digits,grip,centre,depth,wires,repeat){
  const stroke=(s,d,weight)=>motion(digits,grip,s,centre,depth*weight,0,1,wires,d);
  const moves=[];
  for(const bass of [0,1,2,1]){
    moves.push(stroke(bass,0,bass===0?.84:.74));
    if(repeat)moves.push(stroke(5,3,1),stroke(5,2,.96),stroke(5,1,.93));
    else moves.push(stroke(3,1,.87),stroke(4,2,.92),stroke(5,3,1));
  }
  return {s:moves[0].s,moves,period:RATE/8};
}
