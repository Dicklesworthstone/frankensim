// Motor paths between contacts, in the saddle frame (mm). The solver
// owns every touch. Free fingers anticipate the next one, or come back to
// a relaxed arch. Time is random access in either direction.
import {LEAD,HAMMER_LEAD,LIFT,TIP,SURFACE,FINGERS,STOP,SWEEP,PALM,COVER,SHIFT,HARMONICS,PIN,DEPARTURE,RECOIL,stroke,draw,plants,rests,approach} from "./guitar-engine.js";
import {articulate,contact,wristAt,knuckle,wireY,wireZ,crownZ,boardPoint,nailPoint,thumbBehind,restingTip,palmMount,heel,rollWindow,spanAt,homeWrist} from "./guitar-posture.js";
import {leftAt,rightAt,fingerAt,RECOVERY} from "./guitar-gesture.js";

const {min,max,sin,cos,abs,hypot}=Math;
const clamp=(q,l=0,h=1)=>min(h,max(l,q));
const ease=t=>(t=clamp(t),t*t*t*(10+t*(-15+6*t)));
const mix=(p,q,u)=>p.map((v,i)=>v+u*(q[i]-v));
export const pluckingWrist=[7,-82,0]; // relative to the middle/ring MCP pair, mm

function pair(list,t){
  let lo=0,hi=list.length;
  while(lo<hi){
    const m=(lo+hi)>>>1;
    if(list[m].on<=t)lo=m+1;else hi=m;
  }
  return [lo?list[lo-1]:undefined,lo<list.length?list[lo]:undefined];
}

function flight(t,rest,prev,next,mcp,open,left,d) {
  // Longer rests return to the natural arch of the hand. Short gaps
  // use one lift, translation and descent, with zero endpoint velocities.
  const dt=prev?t-prev.off:Infinity, until=next?next.on-t:Infinity;
  const time=left?5450:d?5140:5750;
  if(next&&until<=0)return next.start.slice();
  // Carry the pad directly across after the measured separation.
  // There is no outward curl until the neighbouring wire is free.
  if(next?.across&&prev&&dt>0)return mix(prev.end,next.start,ease(dt/(dt+until)));
  let target;
  if(prev&&dt<=0)target=prev.end.slice();
  else if(dt+until<time*1.31){
    const u=dt/(dt+until);
    target=mix(prev.end,next.start,ease(u));
    const up=16*(u*(1-u))**2;
    target[2]+=up*min(left?13:17,(dt+until)*.0035);
  }else{
    const a=prev?ease(1-dt/time):0;
    const b=next?ease(1-until/time):0;
    target=rest.slice();
    if(prev&&a>0)target=mix(target,prev.end,a);
    if(next&&b>0)target=mix(target,next.start,b);
  }
  if(prev&&dt>0&&!left&&prev.dir){
    // Carry the nail past the wire and then uncurl. The player does
    // not brake to a stop over the point at which the nail let go.
    // An adjacent note shortens both the excursion and the recovery.
    const span=min(time,dt+until);
    const u=clamp(dt/span),follow=6.75*u*(1-u)**2;
    // Already curled over a bass string, the index has little motion
    // left across it. A long thumb stroke has the opposite constraint.
    const room=d?target[1]-mcp[1]-11:open-hypot(...mcp.map((v,j)=>v-target[j]));
    const throwMm=follow*min(d?14:9,span*.004,.68*max(0,room));
    // Free stroke. Flex up towards the palm to clear the next string.
    target[1]+=prev.dir*throwMm*(.55+.45*ease(u*3));
    target[2]+=follow*(d?13.5:10);
  }else if(prev&&dt>0&&left){
    // Clear the wire before following the wrist down the neck.
    const u=clamp(dt/min(time,dt+until));
    target[2]+=min(4.6,.002*(dt+until))*ease(dt/820)*(1-ease(u));
  }
  // Approach a moving string from above. Allow the fretting hand to
  // lower the action under the nail during its last few centimetres.
  if(next&&!left&&dt>0&&until<.34*time){
    const span=min(.34*time,dt+until),u=until/span;
    target[2]+=16*(u*(1-u))**2*min(3.8,.0015*(dt+until));
  }
  const gap=hypot(...target.map((x,i)=>x-mcp[i]));
  return gap>open-.1?mix(mcp,target,(open-.1)/gap):target;
}

function sequence(player,wires,near){
  const tracks=Array.from({length:10},()=>[]);
  const hammers=new Set(),drawn=new Map(),last=[];
  const departure=new Map();
  for(const [s,points] of player.rock??[]){
    for(const [t,mm] of points)if(mm)departure.set(s+":"+t,mm);
  }
  for(const e of player.events){
    const [t,s,, ,depth,,d,,,,change]=e;
    if(change>0)hammers.add(e[9]);
    if(change<0)drawn.set(last[s],depth);
    last[s]=e[9];
    if(change)continue;
    const start=nailPoint(e,near,wires);
    const dir=d===0?1:-1;
    const end=start.slice();
    // At the free edge continue along the same normal and tangent as
    // the stroke. During contact the sampled solver position takes over.
    const arm=stroke(contact(player,t,e,false,near,wires),near,e[11]);
    const travel=depth*arm[6],angle=arm[7],overlap=player.digits[d][13]*1000;
    approach(start,angle,player.approach);
    end[1]+=travel*sin(angle)+dir*overlap*cos(angle);
    end[2]+=overlap*abs(sin(angle))-travel*cos(angle);
    tracks[5+d].push({on:t-LEAD,off:t-96,start,end,dir,s,angle});
  }
  for(const {e,s,on,off,params} of rests(player,near,wires)){
    const d=e[6],angle=params[11],x=-1000*params[8];
    const start=[x,wireY(s,x,wires.length),wireZ(wires[s],x,params[9])];
    approach(start,angle,.0035);
    tracks[5+d].push({on,off,start,end:start,dir:0,s,angle,across:true});
  }
  for(const {e,on,off} of plants(player)){
    const start=nailPoint(e,near,wires);
    start[2]+=3.5; // clearance of the unloaded pad in the contact solver
    tracks[5+e[6]].push({on,off,start,end:start,dir:0,s:e[1]});
  }
  // StringPort::place ends a quiet lift early on a substitution. A
  // pull-off has its own path along the wire and no return of the pin.
  const placements=new Set(player.seats.map(([on,,s],i)=>s+":"+(on-(hammers.has(i)?HAMMER_LEAD:0))));
  const supports=wires.map(()=>[]);
  player.seats.forEach((seat,i)=>{
    const [on,off,s,f,d]=seat;
    const wire=wires[s];
    const x=-1000*spanAt(f,wire);
    const inset=min(seat[5],.68*(1000*spanAt(f-1,wire)+x));
    const end=boardPoint([on,off,s,f,d,inset],wires),start=end.slice();
    // Approach the grip that will be in place at landing. Following
    // today's sounding length in mid-flight makes a free finger jump
    // as soon as a different finger releases on the same string.
    const arrival=on-(hammers.has(i)?HAMMER_LEAD:0);
    supports[s]=supports[s].filter(p=>p.off>=arrival);
    const held=supports[s].reduce((f,p)=>max(f,p.f),0);
    start[2]+=max(0,wireZ(wire,x,held)-crownZ(x)-wire[7]*500);
    let release=off;
    if(drawn.has(i))end[1]+=1000*draw(d,drawn.get(i));
    else if(!placements.has(s+":"+off)){
      // A gradual lift begins earlier. The pad reaches the unloaded
      // line at the same time, 10 ms after the end mark.
      release+=LIFT;
      end[2]=start[2];
      end[0]-=departure.get(s+":"+release)??0;
    }
    supports[s].push({off:release,f});
    tracks[d].push({on:arrival,off:release,start,end,s});
  });
  for(const list of tracks)list.sort((a,b)=>a.on-b.on);
  return tracks;
}

function playingTip(frame,s,left,p,departed=false){
  const {section:b,row:r,card}=frame;
  const wire=card.wires[s], f=b[p+2];
  const support=departed?b[p+6]:r[STOP+s];
  const roll=left&&f?1000*(departed?support:support===f?r[SHIFT+s]:0):0;
  const x=-1000*b[p+1]-(left&&f?1000*spanAt(f,wire):0)-roll;
  let y=wireY(s,x,card.wires.length),z;
  const u=b[p+4]*1000,v=b[p+5]*1000;
  if(left&&!f){
    z=wireZ(wire,x,0)+500*wire[7]-u;
  }else if(left){
    z=crownZ(x)+wire[7]*1000+u;
    y+=v;
  }else{
    const theta=b[p+3],a=sin(theta),c=cos(theta);
    z=wireZ(wire,x,support)-u*c+v*abs(a);
    y+=u*a+v*Math.sign(a)*c;
  }
  return [x,y,z];
}

// The stroke station describes the motion of a pad at the wire axis.
// The free nail margin is ahead along the tangent and recessed from
// the pad by 0.45 mm (Finger::strike). Carry the slant through escape.
function margin(frame,id,s,model,rebound,next){
  const {section,row,t,card}=frame;
  const edge=(wire,angle,bend)=>{
    const a=sin(angle),c=cos(angle),radius=500*card.wires[wire][7];
    const back=.45+radius+bend;
    const lap=1000*model[13]-.6*bend*bend/(1000*(model[12]-.5*model[15]));
    const normal=[0,-a,c],tangent=[0,-Math.sign(a)*c,-abs(a)];
    return {offset:normal.map((x,i)=>x*back+tangent[i]*lap),normal,tangent,radius};
  };
  if(s>=0){
    const angle=section[SURFACE+id*TIP+3];
    if(angle)return {...edge(s,angle,1000*row[22+s*10+4]),weight:1};
    return;
  }
  const q=DEPARTURE+(id-1)*TIP,prior=section[q+4];
  const outgoing=prior?rebound:0;
  const incoming=next?.angle&&next.on>t?ease(1-(next.on-t)/min(1800,next.on-(next.startTime??-Infinity))):0;
  if(!outgoing&&!incoming)return;
  const a=outgoing?edge(section[q+1]-1,prior,1000*section[RECOIL+id-5]):null;
  const b=incoming?edge(next.s,next.angle,0):null;
  const weight=outgoing+(1-outgoing)*incoming;
  if(!a||!b)return {...(a||b),weight};
  return {offset:mix(a.offset,b.offset,incoming),normal:mix(a.normal,b.normal,incoming),
    tangent:mix(a.tangent,b.tangent,incoming),radius:a.radius+(b.radius-a.radius)*incoming,weight};
}

// Roll the whole metacarpal frame, including the flexion planes. The
// fingers open within this frame so phalanx lengths never interpolate.
// Only the approach and departure are free flight. While the edge is
// down, its height comes from the contact solver at this sample.
function rollHand(player,{t,section,row,card},near,goals){
  const window=rollWindow;
  const rest=player.covers.find(([on,n])=>t>on-window&&t<on+n+window);
  if(!rest)return null;
  const [on,n,station,,clearance]=rest;
  // Leave room for the previous nail to clear before rotating the hand.
  const prev=player.events.findLast(e=>!e[10]&&e[0]<on);
  const turn=prev?clamp(on-prev[0]-LEAD,1,window):window;
  const u=ease(1+min((t-on)/turn,(on+n-t)/window));
  if(!u)return null;
  const gap=1000*section[PALM];
  const count=player.tuning.length,mount=palmMount(station,near,card.wires,clearance);
  const {edge}=mount;
  const base=goals[9].base;
  const origin=mix(base,mount.origin(gap),u);
  origin[2]+=4*u*(1-u)*13;
  const rotate=mount.rotation(u);
  const point=p=>rotate(p.map((a,j)=>a-base[j])).map((a,j)=>origin[j]+a);
  const reach=[[-44,54,-42],[-4,76,-33],[-3,79,-36],[-2,76,-25],[1.2,75.9,-.5]];
  for(const g of goals.slice(5)){
    const target=g.base.map((a,j)=>a+reach[g.d][j]);
    g.target=mix(g.target,target,u);
  }
  const wrist=rotate(mix(pluckingWrist,heel,u));
  const loads=row.subarray(COVER,COVER+count);
  // Upper surface of each displaced wire at its crossing. The tissue
  // follows the wire where loaded, leaving clearances elsewhere.
  const contacts=card.wires.map((wire,s)=>{
    const [at,y,skin]=mount.cross(s);
    const f=row[STOP+s],a=at/(1000*spanAt(f,wire));
    let dz=section[PIN+s]*a;
    for(let j=0;j<HARMONICS;j++)
      dz+=section[2*HARMONICS*s+j]*sin(Math.PI*(j+1)*a);
    const top=wireZ(wire,-at,f)+500*wire[7]+1000*dz;
    return {y,x:-at,z:skin+gap,indent:max(0,top-skin-gap),load:loads[s]};
  });
  return {u,edge,point,rotate,wrist,gap,contacts,origin};
}

function clearNeighbours(goals){
  // Only a free finger can yield its path. Retain a minimum arch and
  // enough space between relaxed digits for the intermediate phalanges.
  // A planted string is a constraint, so distribute correction to the
  // other digits. This is a kinematic controller, not a skin force.
  for(let pass=0;pass<6;pass++){
    let changed=false;
    for(const d of [1,2,3,6,7,8]){
      const a=goals[d],b=goals[d+1];
      if(!a.free&&!b.free)continue;
      const x=a.target,y=b.target;
      // The plucking hand changes station between strokes. Clear the
      // returning nail with the side of the next finger as it curls.
      const crossing=ease((x[1]-y[1]-20)/18);
      const arch=min(1,abs(x[2]-y[2])/25);
      const width=a.left?13.2+4*min(1,a.free+b.free)-4*arch*arch+10*crossing:15.2;
      const delta=width+x[0]-y[0];
      if(delta<.02)continue;
      changed=true;
      const mobility=a.free+b.free;
      const scale=delta*(.24+.76*min(1,mobility))/max(1,mobility);
      x[0]-=a.free*scale;
      y[0]+=b.free*scale;
    }
    if(!changed)break;
  }
  for(let d=2;d<=3;d++){
    if(goals[d].active||goals[d].fixed)continue;
    const a=goals[d-1].target,b=goals[d+1].target;
    const space=b[0]-a[0];
    // Respect a live reach already arcing over the board. Only the
    // freely curling part of that motion can make extra room.
    const u=ease((65-space)/47)*ease((goals[d].target[2]-10)/17)*(goals[d].manual?goals[d].free:1);
    if(u>0){
      const p=goals[d].target;
      p[0]+=.80*u*((a[0]+b[0])/2-p[0]);
      // Curl toward the palm as the two neighbours close around the
      // lifted pad. Above a narrow stop it must also clear their DIPs.
      p[1]+=8*u*ease((42-space)/25);
      p[2]+=u*max(0,(d===2?43:40)-p[2]);
    }
  }
  // When two free pads would cross during a substitution, keep one
  // just behind the other. Leave an occupied tip exactly where it was.
  for(let d=1;d<4;d++){
    const a=goals[d],b=goals[d+1];
    const x=a.target,y=b.target;
    const gap=hypot(...x.map((t,k)=>t-y[k]));
    if(gap>=14)continue;
    const delta=(14-gap)/max(1,a.free+b.free);
    x[0]-=a.free*delta;
    y[0]+=b.free*delta;
  }
  for(let d=1;d<=4;d++){
    const {active,base,target,model,free}=goals[d];
    if(active)continue;
    const reach=hypot(...base.map((u,i)=>u-target[i]));
    const open=(model[0]+model[1]+model[2])*1000;
    // Make room for flexion in flight, without shortening a nearly
    // straight reach abruptly on the first sample off the wire.
    const limit=open*(1-.055*free);
    if(reach>limit){
      const dx=target[0]-base[0],dz=target[2]-base[2];
      target[1]=base[1]-Math.sqrt(max(1,limit**2-dx*dx-dz*dz));
    }
  }
}

// At a substitution the tips may clear while a bent finger still
// crowds its neighbour. Roll a free flexion plane about the MCP–tip
// line. The derivative of each joint is (joint − MCP) × axis, so the
// rotation preserves link lengths, fingertip paths and loaded grips.
function spread(poses,goals){
  // Limit the assisted turn to 12 degrees. A 3 mm/rad regularizer
  // suppresses large rotations near full extension.
  function rotate(p,delta){
    if(!delta)return;
    const roll=p.roll+clamp(delta,-.21,.21);
    Object.assign(p,articulate(p.joints[0],p.target,p.d,true,p.bone,roll,p.flexion));
  }
  function lever(p,j,x,y,z){
    if(j===3)return 0;
    const [a,b,c]=p.along,[u,v,w]=p.joints[j].map((q,k)=>q-p.joints[0][k]);
    return (v*c-w*b)*x+(w*a-u*c)*y+(u*b-v*a)*z;
  }
  for(let d=1;d<4;d++){
    const p=poses[d],q=poses[d+1],f=goals[d].free,g=goals[d+1].free;
    if(!f&&!g)continue;
    let left=0,right=0;
    for(let j=1;j<4;j++)for(let k=1;k<4;k++){
      const a=p.joints[j],b=q.joints[k];
      const x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2],r=hypot(x,y,z);
      if(r>=15||!r)continue;
      const u=lever(p,j,x,y,z)/r,v=-lever(q,k,x,y,z)/r;
      const turn=(15-r)/(9+f*u*u+g*v*v);
      left+=f*u*turn;
      right+=g*v*turn;
    }
    rotate(p,left);
    rotate(q,right);
  }
}

export function movements(assembly){
  const {player}=assembly;
  const full=sequence(player,assembly.wood.wires,false);
  const near=sequence(player,assembly.wood.wires,true);
  const gold=sequence(player,assembly.gold.wires,false);
  return frame=>{
    const {t,row,section,manual,plan}=frame;
    const close=!manual&&frame.build==="bridge";
    const tracks=close?near:frame.build==="gold"?gold:full;
    const hold=manual&&plan?.change?leftAt(plan.change,t,section):null;
    const wrist=manual?(hold?.wrist||plan?.wrist||homeWrist(frame.card.wires.length)).slice():wristAt(player,t);
    if(manual&&plan){
      const y=row[SWEEP+1]?1000*row[SWEEP]:undefined;
      [wrist[2],wrist[3]]=rightAt(plan,t,y);
    }
    const poses=[],goals=[];
    for(let i=0;i<10;i++){
      const d=i%5,left=i<5,model=player.digits[d];
      const base=knuckle(wrist,left,d,close);
      const p=SURFACE+i*TIP,k=FINGERS+i*TIP,s=section[p]-1;
      const active=i===0?row[k+7]>0:s>=0;
      // Age, motor frame and deflections at the last loaded sample
      // survive a seek. Carry them through the start of free flight.
      const q=DEPARTURE+(i-1)*TIP,age=section[q],last=section[q+1]-1;
      const departed=i&&!active&&last>=0&&age>0&&age<7200;
      let target,free=0,rebound=0,upcoming;
      if(left&&!d){
        // Inverse support. The deformed pad stays on the neck. Its
        // unloaded surface extends beyond that contact by the indentation.
        const {tip,slope}=thumbBehind(wrist,assembly.wood.wires.length);
        const dz=1000*row[k+6]/hypot(1,slope);
        target=[tip[0],tip[1]-slope*dz,tip[2]+dz];
      }
      else if(active)target=playingTip(frame,s,left,p);
      else if(manual&&plan){
        if(left){
          target=hold?.targets[d]?.slice()||restingTip(base,d,true);
          free=hold?.mobile?.[d]??(hold?.targets[d]?0:1);
        }else{
          const [x,y,z]=fingerAt(plan.fingers[d],t,d);
          target=[x-wrist[2],y+wrist[3],z];
          const track=plan.fingers[d];
          if(track?.angle)upcoming={...track,startTime:track.start};
        }
        if(departed){
          const next=left?plan.change?.on:plan.fingers[d]?.on;
          const window=next>t-age?min(RECOVERY,next-(t-age)):RECOVERY;
          rebound=1-ease(age/window);
          if(rebound){
            const end=playingTip(frame,last,left,q+1,true);
            // Decay the discrepancy at departure. Mixing the whole
            // trajectory back to this point delays the start of the
            // reach and makes the pad race to catch the moving hand.
            const at=t-age;
            let predicted;
            if(left&&plan.change){
              const grip=leftAt(plan.change,at);
              predicted=grip.targets[d]||restingTip(knuckle(grip.wrist,true,d),d,true);
            }else if(!left){
              const [r,v]=rightAt(plan,at),[x,y,z]=fingerAt(plan.fingers[d],at,d);
              predicted=[x-r,y+v,z];
            }
            target=target.map((x,j)=>x+rebound*(end[j]-(predicted??target)[j]));
          }
          free*=1-rebound;
        }
      }
      else{
        const rest=restingTip(base,d,left);
        const open=(model[0]+model[1]+model[2])*1000;
        let [prev,next]=manual?[]:pair(tracks[i],t);
        upcoming=next;
        if(departed&&prev?.s===last&&t-age>=prev.on){
          prev={...prev,end:playingTip(frame,last,left,q+1,true),off:t-age};
          if(next?.across)upcoming={...next,startTime:prev.off};
          rebound=1-ease(age/min(RECOVERY,next?next.on-prev.off:RECOVERY));
        }
        target=flight(t,rest,prev,next,base,open,left,d);
        const u=clamp(min(prev?t-prev.off:Infinity,next?next.on-t:Infinity)/(left?1440:1900));
        free=left?u*u*(3-2*u):ease(u);
      }
      goals.push({active,s,k,i,d,left,model,target,base,free,rebound,q,manual,upcoming,fixed:manual&&left&&!free});
    }
    clearNeighbours(goals);
    const palm=manual?null:rollHand(player,frame,close,goals);
    for(const {active,s,k,i,d,left,model,target,base,rebound,q,upcoming} of goals){
      const elastic=active?row.subarray(k,k+3):
        rebound?[section[q+8]*rebound,section[q+9]*rebound,section[q+10]*rebound]:null;
      const pose=articulate(base,target,d,left,model,undefined,i===0?null:elastic);
      pose.target=target;
      if(palm&&!left){
        pose.joints=pose.joints.map(palm.point);
        pose.target=palm.point(target);
        pose.along=palm.rotate(pose.along);
        pose.bend=palm.rotate(pose.bend);
      }
      pose.s=s;
      pose.k=k;
      pose.id=i;
      if(!i)pose.slope=thumbBehind(wrist,assembly.wood.wires.length).slope;
      pose.active=active;
      pose.pressure=active?row[k+7]:0;
      // The opposing pad can still be recovering at zero external load.
      pose.indent=1000*(active||!i?row[k+6]:rebound?section[q+11]*rebound:0);
      pose.flexion=elastic;
      pose.bone=model;
      if(!left){
        pose.nailEdge=margin(frame,i,s,model,rebound,upcoming);
        if(manual&&plan&&pose.nailEdge){
          let track=plan.fingers[d];
          const sample=active?t:rebound?t-section[q]:upcoming?.on;
          while(track?.previous&&sample<track.start)track=track.previous;
          pose.nailEdge.brush=track?.brush;
        }
        pose.nailBend=1000*(active?row[22+s*10+4]:section[RECOIL+d]);
      }
      poses.push(pose);
    }
    spread(poses,goals);
    return {wrist,poses,palm};
  };
}
