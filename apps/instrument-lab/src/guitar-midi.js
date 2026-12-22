// One fretting hand and one shared bridge, even with several controllers.
// The controls below are player assumptions. See guitar-k146.md.
import {MidiGestures} from "./live/midiGestures.ts";
import {fingering,harmonic,nodes,link,motion,tremolo} from "./guitar-technique.js";
import {knuckle,spanAt} from "./guitar-posture.js";
import {RATE,LIFT,stringName} from "./guitar-engine.js";

const {max,min,abs}=Math;
const clamp=(n,lo,hi)=>min(hi,max(lo,n));
const lane=s=>s<6?s:5-s;

// Leave occupied stops under their original fingers. A new grip may use
// four stopped notes plus open courses. Keep the hand in first through
// twelfth position, the same range as the solo fret control.
function arrange(player,wires,held,proposed,previous){
  if(held.length+proposed.length>wires.length)return null;
  // A natural harmonic is a solo grip. The key names the intended
  // sounding note. Keep the wire open even while the pad bears on it.
  if(held.some(v=>v.partial))return null;
  if(proposed.some(v=>v.partial)){
    if(held.length||proposed.length!==1)return null;
    const [v]=proposed;
    const s=player.tuning.indexOf(v.note-nodes[v.partial].interval);
    const shape=harmonic(player.digits,"MIDI",v.partial,s,wires,previous?.wrist);
    Object.assign(v,{s,f:0,stop:0});
    return shape;
  }
  const taken=new Set(held.map(v=>v.s)),options=[];
  const places=proposed.map(v=>player.tuning.flatMap((open,s)=>{
    const f=v.note-open;
    return f<0||f>12||taken.has(s)?[]:[{s,f,v}];
  }));
  if(places.some(a=>!a.length))return null;
  const chosen=held.map(v=>({s:v.s,f:v.f,stop:v.stop}));
  function search(i){
    const fretted=chosen.filter(p=>p.f);
    if(fretted.length>4||fretted.some(p=>fretted.some(q=>abs(p.f-q.f)>3)))return;
    if(i<places.length){
      for(const p of places[i]){
        if(taken.has(p.s))continue;
        taken.add(p.s);chosen.push(p);
        search(i+1);
        chosen.pop();taken.delete(p.s);
      }
      return;
    }
    const stops=chosen.filter(p=>p.f).sort((a,b)=>a.f-b.f||lane(a.s)-lane(b.s));
    if(stops.length>4)return;
    const lo=stops[0]?.f??0,hi=stops.at(-1)?.f??0;
    // Fingers advance along the neck. Stagger adjacent fingertips on
    // the same fret instead of putting their centres one string apart.
    const shape=Array(wires.length).fill(0);
    function assign(k,last,cost){
      if(k===stops.length){
        options.push({shape:shape.slice(),notes:chosen.slice(held.length),cost});
        return;
      }
      const {s,f,stop}=stops[k];
      const next=stops[k+1],prev=stops[k-1];
      const close=p=>p&&p.f===f&&abs(lane(p.s)-lane(s))===1;
      // A fret space shrinks from 36 to 19 mm. Approaching its far
      // end loses leverage to the previous crown, especially on gold.
      const near=3,far=12;
      const stagger=mm=>mm>8?near:far;
      const inset=stop?.[2]??(close(next)&&next.stop?stagger(next.stop[2]):
        close(prev)?stagger(shape[prev.s][2]):close(next)?far:near);
      if(close(prev)&&abs(shape[prev.s][2]-inset)<9)return;
      for(let d=last+1;d<=5-stops.length+k;d++){
        if(stop&&stop[1]!==d)continue;
        shape[s]=[f,d,inset];
        if(previous&&stops.length===1&&!held.length){
          // Within a line, prefer the finger already over the new fret.
          // Charge travel in knuckle spacings. Give the two middle
          // fingers a small preference at equal reach.
          const x=knuckle(previous.wrist,true,d)[0];
          const distance=abs(x+1000*spanAt(f,wires[s])+inset);
          assign(k+1,d,cost+distance/19+.5*abs(d-2.5));
        }else{
          const reach=abs(d-(lo<=3?min(4,f):min(4,f-lo+2)));
          assign(k+1,d,cost+reach+.5*abs(f-lo-(d-1)));
        }
      }
    }
    assign(0,0,hi+3*(hi-lo)+stops.length*3+chosen.filter(p=>p.s>=6).length);
  }
  search(0);
  for(const option of options.sort((a,b)=>a.cost-b.cost)){
    try{
      const shape=fingering(player.digits,"MIDI",option.shape,wires,previous?.wrist);
      for(const {s,f,v} of option.notes)Object.assign(v,{s,f,stop:option.shape[s]});
      return previous?.id===shape.id?previous:shape;
    }catch(e){
      if(!/span exceeded|Unsupported chord shape|thumb out of reach/.test(e.message))throw e;
    }
  }
  return null;
}

function defaults(){
  return {pressure:0,bend:0,timbre:.5,modulation:0,breath:1,expression:1,soft:0,sustain:0,sostenuto:0};
}

function controls(v){
  const {channel,device}=v;
  const local=device.channels[channel],manager=device.gestures.manager(channel);
  const global=manager===channel?defaults():device.channels[manager];
  const pressure=max(global.pressure,v.pressure??local.pressure);
  const timbre=clamp(global.timbre+(v.timbre??local.timbre)-.5,0,1);
  const bend=clamp(global.bend+local.bend,-2,2);
  const modulation=max(global.modulation,local.modulation);
  const strength=v.velocity*local.breath*global.breath*local.expression*global.expression;
  return {pressure,timbre,bend,modulation,strength,soft:max(local.soft,global.soft)};
}

function pull(v,{pressure,bend,modulation}){
  // An ideal tension lever, limited to one whole step of travel.
  // A bending-stiff wire will deviate from the ideal string ratio.
  // The wheel rocks a loaded stopping finger. An open wire has no
  // finger behind a fret, so its modulation still uses the tensioner.
  return {s:v.s,bend:2**(bend/6)-1,vibrato:v.f?0:.013*modulation,
    rock:v.f?.00165*modulation:0,squeeze:v.f?.00065*pressure:0};
}

export class MidiPlayer {
  constructor(assembly,build,send,report,settings){
    this.player=assembly.player;
    this.wires=(build==="gold"?assembly.gold:assembly.wood).concert;
    this.build=build;
    this.send=send;
    this.report=report;
    this.settings=settings;
    this.voices=[];
    this.pending=[];
    this.pedals=new Set();
    this.ports=new Set();
  }

  attach(id,name){
    const device={id,name,channels:Array.from({length:16},defaults),keyboard:false};
    const gestures=device.gestures=new MidiGestures(g=>this.gesture(device,g));
    return {
      accept:(m,t)=>{
        this.ports.add(device);
        const c=m.channel;
        if(m.kind==="cc"&&[120,123].includes(m.controller)){
          // A panic must also catch pedal-held notes, which the input
          // decoder has already seen released.
          this.stop(device,c);
        }
        if(m.kind==="cc"&&m.controller===121){
          const wasMoving=device.channels[c].modulation;
          Object.assign(device.channels[c],defaults());
          if(wasMoving&&!device.keyboard)this.reposition();
          for(const v of this.keys())if(v.device===device&&v.channel===c){
            delete v.pressure;delete v.timbre;
          }
        }
        gestures.accept(m,t);
        if(m.kind!=="noteon")this.refresh();
      },
      reset:()=>{
        this.stop(device);
        this.ports.delete(device);
        if(!device.keyboard&&device.channels.some(c=>c.modulation))this.reposition();
        gestures.reset();
        for(const state of device.channels){
          this.pedals.delete(state);
          for(const v of this.keys())v.caught.delete(state);
          Object.assign(state,defaults());
        }
        this.liftPedals();
        this.refresh();
      }
    };
  }

  silence(){
    // A keyboard may send its MPE setup only once, at power-on.
    // Clear keys and pedals without disconnecting the zone manager.
    clearTimeout(this.timer);this.timer=null;
    for(const port of this.ports)this.stop(port);
    for(const p of this.ports)for(const [channel,state] of p.channels.entries()){
      Object.assign(state,defaults());
      for(const controller of [123,121])p.gestures.accept({kind:"cc",channel,controller,value:0});
    }
    this.repeating=null;
  }
  stop(device,channel){
    const match=v=>v.device===device&&(channel==null||v.channel===channel||
      device.gestures.manager(v.channel)===channel);
    this.pending=this.pending.filter(v=>!match(v));
    for(const v of this.voices.slice())if(match(v))this.end(v,true);
  }

  applies(v,p){
    return (!p.port?.keyboard||p.port===v.device)&&
      (p.channel===v.channel||p.channel===v.device.gestures.manager(v.channel));
  }
  sustain(v){
    let value=0;
    for(const p of this.pedals)if(this.applies(v,p))value=max(value,p.sustain);
    return value;
  }
  liftPedals(){
    for(const v of this.voices.slice()){
      if(!v.released||this.sustain(v)>=.5)continue;
      if([...v.caught].some(p=>this.applies(v,p)&&this.pedals.has(p)&&p.sostenuto))continue;
      this.end(v);
    }
  }
  end(v,hard=false){
    const back=v.under?.at(-1);
    if(!hard&&back&&this.connect(v,back,true))return;
    this.voices.splice(this.voices.indexOf(v),1);
    const dwell=hard?0:Math.round(RATE*(.042*(1-v.off)+.18*this.sustain(v)));
    // Let a gentle release travel through the full return stroke.
    // Even a fast bass release needs time to leave the string.
    const slow=this.player.lifts?.[v.s]??LIFT;
    const lift=v.f?Math.max(LIFT,Math.round(slow*(1-.36*v.off))):0;
    this.send({up:v.s,dwell,hard,lift});
  }

  *keys(){
    for(const v of this.voices){
      yield v;
      if(v.under)yield* v.under;
    }
    yield* this.pending;
  }
  // An input which sends only controls can accompany a separate
  // keyboard. Once it sends notes its pedals belong to its own keys.
  *controllers(v){
    for(const port of this.ports)if(port===v.device||!port.keyboard)yield port;
  }
  expression(v){
    const c=controls(v);
    for(const p of this.controllers(v))if(p!==v.device){
      for(const i of new Set([v.channel,p.gestures.manager(v.channel)])){
        const other=p.channels[i];
        c.soft=max(c.soft,other.soft);
        c.modulation=max(c.modulation,other.modulation);
        c.strength*=other.breath*other.expression;
      }
    }
    return c;
  }
  reposition(){
    for(const v of this.voices)this.send({pull:pull(v,this.expression(v))});
  }
  position(v){
    const {point,depth}=this.settings(),c=this.expression(v);
    const mm=clamp(point+95*(.5-c.timbre)+18*c.soft,55,175);
    const weight=clamp(depth*(.38+1.03*Math.sqrt(c.strength)+.1*c.pressure)*(1-.42*c.soft),.4,2.1);
    return [mm*(this.build==="bridge"?.51:1),weight];
  }
  stroke(v,grip){
    return motion(this.player.digits,grip,v.s,...this.position(v),0,1,this.wires,undefined,v.restMs,v.returnMs,v.angle);
  }
  inclination(device,channel){
    const value=max(...[...this.controllers({device})].map(p=>p.gestures.general(channel,83)));
    return value?17+Math.round(56*(127*value-1)/126):this.settings().angle??0;
  }
  refresh(){
    // The upper line gets the three rotating fingers. Sustain holds
    // the string after key-up without asking for any more strokes.
    let lead,hz;
    for(const v of this.voices){
      if(v.released||v.partial||v.s<3||v.s>5||v.under?.length||lead&&v.note<=lead.note)continue;
      let amount=0;
      for(const p of this.controllers(v))amount=max(amount,p.gestures.tremolo(v.channel));
      const rate=amount?5+8*amount:this.settings().hz;
      if(rate){lead=v;hz=rate;}
    }
    if(!lead){
      if(this.repeating)this.send({cycle:null});
      this.repeating=null;
      return;
    }
    const [mm,depth]=this.position(lead),p=this.repeating;
    const angle=this.inclination(lead.device,lead.channel);
    if(p?.lead===lead&&p.hz===hz&&p.mm===mm&&p.depth===depth&&p.angle===angle)return;
    this.repeating={lead,hz,mm,depth,angle};
    this.send({cycle:tremolo(this.player.digits,this.grip,lead.s,mm,depth,this.wires,hz,angle)});
  }
  // A pressed key can give the string back to one underneath it.
  // The stack belongs to a single source, channel and course.
  connect(old,v,back=false){
    if(old.partial||v.partial)return false;
    const s=old.s,f=v.note-this.player.tuning[s];
    const step=link(this.player.digits,this.grip,s,f,this.wires);
    if(!step)return false;
    const {shape}=step;
    const seat=shape.seats.find(q=>q[2]===s);
    Object.assign(v,{s,f,stop:seat?seat.slice(3):0});
    const down=old.under??[];
    v.under=back?down.slice(0,-1):[...down.filter(q=>q.note!==v.note),old];
    delete old.under;
    const held=this.voices.filter(q=>q!==old);
    this.voices=held.concat(v);
    this.grip=shape;
    this.send({...step,keep:held.map(q=>q.s),move:this.stroke(v,shape)});
    this.send({pull:pull(v,this.expression(v))});
    this.refresh();
    // The worklet decides whether this overlap can be played as a slur.
    this.report(v.device.name+" · S"+stringName(s)+" f"+f);
    return true;
  }

  gesture(device,g){
    const {channel,note,kind}=g;
    const local=device.channels[channel];
    const same=v=>v.channel===channel&&v.device===device;
    const matches=v=>same(v)&&v.note===note;
    if(kind==="press"){
      if(!device.keyboard){
        device.keyboard=true;
        this.liftPedals();
        if(device.channels.some(c=>c.modulation))this.reposition();
        this.refresh();
      }
      const legato=this.settings().legato||[...this.controllers({device})].some(p=>p.gestures.legato(channel));
      const amount=max(...[...this.controllers({device})].map(p=>p.gestures.general(channel,80)));
      const restMs=amount>=.5?55+Math.round(70*(amount*127-64)/63):this.settings().restMs;
      const cc=Math.round(127*max(...[...this.controllers({device})].map(p=>p.gestures.general(channel,81))));
      const partial=cc?(cc<=42?2:cc<=84?3:4):this.settings().partial;
      const gate=Math.round(127*max(...[...this.controllers({device})].map(p=>p.gestures.general(channel,82))));
      const returnMs=gate>=64?50+Math.round(190*(gate-64)/63):this.settings().returnMs;
      const angle=this.inclination(device,channel);
      const v={device,channel,note,velocity:g.velocity,off:0,caught:new Set(),legato,restMs,partial,returnMs,angle};
      if(partial&&!this.player.tuning.includes(note-nodes[partial].interval)){
        const keys=this.player.tuning.map(n=>n+nodes[partial].interval).sort((a,b)=>a-b);
        this.report(device.name+" · "+nodes[partial].mark+" harmonic keys "+keys.join(", "));
        return;
      }
      if(!partial&&!this.player.tuning.some(open=>note>=open&&note<=open+12)){
        this.report(device.name+" · Note "+note+" is outside the first twelve frets.");
        return;
      }
      if(this.pending.some(matches))this.flush();
      this.pending.push(v);
      // A short window lets a chord arrive in either wire order.
      this.timer??=setTimeout(()=>this.flush(),8);
      return;
    }
    if(kind==="release"){
      // A player can release the first key during the chord window.
      // Account for the overlap before giving up the sounding string.
      if(this.pending.some(v=>matches(v)||v.legato&&same(v)))this.flush();
      for(const v of this.voices)if(v.under&&same(v)){
        v.under=v.under.filter(q=>q.note!==note);
      }
      const v=this.voices.find(matches);
      if(v){v.released=true;v.off=g.velocity;this.liftPedals();}
      return;
    }
    if(kind==="pedal"&&g.pedal!=="soft"){
      if(g.pedal==="sostenuto"){
        this.flush();
        for(const v of this.voices){
          if(!g.value)v.caught.delete(local);
          else if(!local.sostenuto&&!v.released&&this.applies(v,{channel,port:device}))v.caught.add(local);
        }
      }
      local.channel=channel;local.port=device;local[g.pedal]=g.value;
      if(local.sustain||local.sostenuto)this.pedals.add(local);
      else this.pedals.delete(local);
      this.liftPedals();
      return;
    }
    const key=g.control??g.pedal??kind;
    const value=g.semitones??g.value;
    if(note==null||kind==="bend")local[key]=value;
    if(!device.keyboard&&key==="modulation"){this.reposition();return;}
    for(const v of this.keys()){
      if(v.device!==device)continue;
      if(note!=null){
        if(!matches(v))continue;
        if(kind!=="bend")v[key]=value;
      }else if(!this.applies(v,g))continue;
      if(this.voices.includes(v)&&["bend","pressure","modulation"].includes(key))this.send({pull:pull(v,this.expression(v))});
    }
  }

  flush(){
    clearTimeout(this.timer);this.timer=null;
    if(!this.pending.length)return;
    const count=this.pending.length,next=this.pending.splice(0).slice(0,this.wires.length);
    if(count===1&&next[0].legato){
      const v=next[0];
      const old=this.voices.findLast(o=>!o.released&&o.channel===v.channel&&o.device===v.device);
      if(old&&this.connect(old,v))return;
    }
    let grip,held;
    // Keep notes held by a finger ahead of those held by a pedal. If a
    // grip is impossible, free the oldest course before refusing a key.
    while(next.length){
      // After dropping a key from an impossible chord, try keeping
      // the older notes again. They need not all be lifted.
      held=this.voices.filter(v=>!next.some(n=>n.device===v.device&&n.channel===v.channel&&n.note===v.note));
      while(!(grip=arrange(this.player,this.wires,held,next,this.grip))&&held.length){
        const i=held.findIndex(v=>v.released);
        held.splice(max(i,0),1);
      }
      if(grip)break;
      next.pop();
    }
    if(!grip){
      this.report("No free string within reach.");
      return;
    }
    for(const v of this.voices)if(!held.includes(v)&&!next.some(n=>n.s===v.s))this.send({up:v.s,hard:true});
    this.send({shape:grip,keep:held.map(v=>v.s)});
    this.grip=grip;
    this.voices=held.concat(next);
    for(const v of next){
      this.send({pull:pull(v,this.expression(v))});
      this.send({move:this.stroke(v,grip)});
    }
    this.refresh();
    const sources=[...new Set(next.map(v=>v.device.name))];
    const missed=count-next.length;
    this.report(sources.join(" + ")+" · "+next.map(v=>"S"+stringName(v.s)+
      (v.partial?" harmonic "+nodes[v.partial].mark:" f"+v.f)).join("   ")+
      (missed?" · "+missed+" beyond this grip":""));
  }
}
