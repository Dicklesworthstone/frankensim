const strokes={auto:0,detache:1,martele:2,staccato:3,portato:4,tremolo:5,spiccato:6,pizzicato:7}
const tail=6*48000
// A shared physical ribbon and one hand. There is one persistent
// instrument per AudioContext. The eight outputs are forces in newtons.
class CelloProcessor extends AudioWorkletProcessor {
  constructor({processorOptions:{module,card,grip,effusivity,guides}}) {
    super()
    if (sampleRate!==48000) throw Error("The receiver needs a 48 kHz clock")
    const v=this.v=new WebAssembly.Instance(module).exports
    if (card.byteLength>v.capacity()) throw Error("Mechanical assembly too large")
    new Uint8Array(v.memory.buffer,v.card(),card.byteLength).set(new Uint8Array(card))
    const ok=effusivity===undefined ? v.init(card.byteLength)
      : guides?.length===4 && v.init_rolling(card.byteLength,effusivity,...guides)
    if (!ok || !v.twist_cycles()) throw Error("Unresolved mechanical assembly")
    v.musician(1)
    // 38 values of the hand, then six of the bow it holds, 27 of the
    // finger that plucks and its distance from the bridge.
    if (grip.byteLength!==576) throw Error("Invalid grip card")
    new Uint8Array(v.memory.buffer,v.card(),304).set(new Uint8Array(grip,0,304))
    if (!v.grasp(304,0) || !v.suspension(...new Float64Array(grip,304,6))) throw Error("Unresolved grip")
    new Uint8Array(v.memory.buffer,v.card(),216).set(new Uint8Array(grip,352,216))
    if (!v.pluck_with(216,new Float64Array(grip,568,1)[0])) throw Error("Unresolved finger")
    v.pad_twist(true)
    // After a pause let the hand settle on the strings without
    // stopping them against the fingerboard. Leave the room ringing.
    // A finger holds its stop while the bow lifts, then eases off. In a
    // line it rides on its string for 85 ms at .42 of its load, as in the
    // recital, so the open string does not sound behind the next note.
    if (!v.ring_down(tail) || !v.rest_after(28800,.25) || !v.let_go(7920,9120) ||
        !v.trail(.42,4080)) throw Error("Unresolved release")
    this.output=new Float32Array(v.memory.buffer,v.buffer(),8*135)
    this.pose=new Float32Array(v.memory.buffer,v.pose(),48)
    this.limbs=new Float32Array(v.memory.buffer,v.limbs(),68)
    this.finger=new Float32Array(v.memory.buffer,v.pluck(),24)
    this.pull=new Float32Array(8)
    this.packet=new Float32Array(180)
    this.loads=new Float64Array(8)
    // The C and G strings of the wooden cello lose the largest share of
    // their wave in each period. Drawn light, fast and close to the bridge
    // they slip twice in it (Schelleng 1973). The player takes them farther
    // from the bridge, heavier and slower, in these shares of the draw asked
    // for. Chosen on the solver alone. The gold strings do not need it.
    this.low=guides ? [] : [{place:1.35,weight:1.5,speed:.6},{place:1.15,weight:1.25,speed:.8}]
    this.active=[null,null,null,null]
    this.desired=[null,null,null,null]
    this.earliest=new Float64Array(4)
    this.preparation=new Uint16Array(4)
    this.retake=[null,null,null,null]
    this.release=new Float64Array(4).fill(-1)
    this.waiting=this.running=this.until=this.meter=this.phase=0
    this.due=Infinity
    this.queue=[]
    this.playing=false
    this.port.postMessage({bones:new Float64Array(v.memory.buffer,v.bones(),12).slice()})
    this.port.onmessage=({data:m})=>{
      if (m instanceof Float32Array) { this.packet=m; return }
      if (m.type==="close") { this.closed=true; return }
      if (m.type==="adjust") {
        if (this.playing) {
          const edit=v=>{
            v.speed=m.bow.speed
            v.load=m.bow.force
            v.station=m.bow.station
            v.vibrato=m.bow.vibrato
            v.rate=m.bow.rate
          }
          for (const e of this.queue) if (e.request) {
            e.request.finger=m.bow.finger
            e.request.voices.forEach(edit)
            for (const v of e.request.voices) v.articulation=m.bow.articulation
          }
          for (const v of this.desired) if (v) edit(v)
          this.v.musician(m.bow.finger)
          this.sync(currentFrame)
        }
        return
      }
      if (m.type==="stop" || m.type==="phrase" || this.playing) {
        this.queue.length=0
        this.playing=false
        this.queue.push({frame:currentFrame,reset:true})
      }
      if (m.type==="phrase") {
        this.playing=true
        const begin=Math.max(currentFrame,m.frame)
        for (const e of m.events) this.queue.push({...e,frame:begin+e.frame})
      } else if (m.type==="gesture") {
        // Preserve device order when the host delivers several gestures
        // in the same quantum. Only a global stop clears queued taps.
        m.frame=Math.max(currentFrame,m.frame,this.queue.at(-1)?.frame??0)
        this.queue.push(m)
      }
    }
    this.port.postMessage("ready")
  }

  lift(i,now) {
    this.v.note(i,0,0,false)
    this.retake[i]=null
    this.running&=~(1<<i)
    this.waiting&=~(1<<i)
    this.active[i]=null
    this.release[i]=-1
    this.until=now+tail
  }

  event(m,now) {
    this.meter=0
    this.desired.fill(null)
    if (m.reset) {
      for (let i=0;i<4;i++) if (this.active[i]) this.lift(i,now)
      this.due=Infinity
      return
    }
    if (m.step!==undefined) {
      if (m.step<0) this.playing=false
      this.port.postMessage({step:m.step})
    }
    const r=m.request
    const modeChanged=this.solo!==r.solo
    this.solo=r.solo
    this.v.musician(r.finger)
    for (const voice of r.voices) this.desired[voice.wire]=voice
    for (let i=0;i<4;i++) {
      const previous=this.active[i]
      if (!previous) continue
      const next=this.solo?r.voices[0]:this.desired[i]
      // Store one repeated tap while the first pad is still landing.
      // A different pitch, Stop or a disconnect can still interrupt it.
      const tap=this.retake[i]
      if (!r.detached && !modeChanged && !r.cancel?.includes(previous.source)) {
        if (next && next.wire===i && next.stop===previous.stop &&
            next.id>previous.id && this.release[i]>=0 && now<this.earliest[i]) {
          this.retake[i]={voice:next,lift:-1}
          this.release[i]=now
          continue
        }
        if (tap && !next && !r.cancel?.includes(tap.voice.source)) {
          if (tap.lift<0) tap.lift=now+r.release[i]
          this.desired[i]=tap.voice
          continue
        }
      }
      this.retake[i]=null
      // A fresh strike interrupts immediately. A tap returning to an
      // older held note must first have time to move and seat the pad.
      if (r.cancel?.includes(previous.source) || r.detached || modeChanged ||
          (next && next.id>=previous.id) || r.voices.some(v=>v.id===previous.id)) {
        this.release[i]=-1
      } else if (this.release[i]<0) {
        this.release[i]=now+r.release[i]
      }
    }
    this.sync(now,!!r.detached,modeChanged)
  }

  sync(now,detached=false,modeChanged=false) {
    this.due=Infinity
    // A pitch change can carry the same alternating arm motion.
    // A stopped stroke needs a fresh draw.
    const joined=!detached && !modeChanged && this.running!==0 &&
      ![strokes.martele,strokes.staccato,strokes.spiccato,strokes.pizzicato].includes(this.stroke)
    for (let i=0;i<4;i++) {
      const a=this.active[i]
      if (!a) continue
      if (this.release[i]>=0) {
        const t=Math.max(this.release[i],this.earliest[i])
        if (t>now) {
          this.due=Math.min(this.due,t)
          if (this.solo) return
          continue
        }
        this.release[i]=-1
      }
      if (!this.desired[i]) this.lift(i,now)
    }
    let speed=0, vibrato=0, station=0, rate=0, n=0
    for (let i=0;i<4;i++) {
      const a=this.active[i]
      const v=this.release[i]>=0?a:this.desired[i]
      if (!v) continue
      // Lifting a second key from the same stop is no new attack. The note
      // goes on under the key that is still down.
      const slide=a?.id===v.id || (!!a && a.stop===v.stop && v.id<a.id)
      if (!slide || v.stop!==a.stop || modeChanged) {
        // An overlapping strike on the same stop needs a real retake,
        // even if the connected mode is selected.
        const repeated=a && a.id!==v.id && a.stop===v.stop
        const kind=strokes[v.articulation] || (repeated && this.solo ? strokes.detache : 0)
        const slur=this.solo && joined && a?.stop!==v.stop &&
          (!kind || (this.stroke===strokes.tremolo && kind===strokes.tremolo))
        if (!slide && (!slur || (this.stroke===strokes.tremolo && !kind))) {
          this.preparation[i]=this.v.articulation(kind)
          this.stroke=kind
        } else if (slur) this.preparation[i]=0
        if (this.solo) this.v.melody(i,v.stop,slide,slide || slur)
        else this.v.note(i,v.stop,1,slide)
        if (!slide) {
          this.waiting|=1<<i
          // From the end of the bow the hand needs .5 s to the string
          // that it plucks.
          this.earliest[i]=now+(kind===strokes.pizzicato ? 38400 : 19200)
          const tap=this.retake[i]
          this.retake[i]=null
          if (tap && tap.lift>=0) {
            this.desired[i]=null
            this.release[i]=tap.lift
            this.due=Math.min(this.due,this.earliest[i])
          }
        }
        this.running|=1<<i
        this.meter=0
      }
      this.active[i]=v
      const low=this.stroke===strokes.pizzicato ? undefined : this.low[i]
      this.v.bearing(i,low ? Math.min(1.5,v.load*low.weight) : v.load)
      speed+=low ? v.speed*low.speed : v.speed
      vibrato+=v.vibrato
      station+=low ? Math.min(88,v.station*low.place) : v.station
      rate+=v.rate??9
      n++
    }
    if (n) {
      this.v.station(station/(1000*n))
      this.v.tremolo_rate(rate/n)
      this.v.draw(Math.min(.6,speed/n),vibrato/n,1)
    }
  }

  process(_,outputs) {
    if (this.closed) return false
    const frames=outputs[0][0].length
    if (!frames) return true
    this.loads.fill(0)
    let moved=false
    for (let offset=0;offset<frames;) {
      const now=currentFrame+offset
      while (this.queue.length && this.queue[0].frame<=now) this.event(this.queue.shift(),now)
      if (this.due<=now) this.sync(now)
      const next=this.queue[0]?.frame??Infinity
      let size=Math.min(128,frames-offset,next-now,this.due-now)
      if (!this.running && now>=this.until) { offset+=size; continue }
      if (!this.running) size=Math.min(size,this.until-now)
      // The hand takes a step every four output samples. Start the tap
      // timer on actual contact even when the host quantum is irregular.
      // A host block or an event can split this interval anywhere. End
      // the slice just after the sample that actually advanced the hand.
      if (this.waiting) size=Math.min(size,1+((4-this.phase)&3))
      if (!this.v.render(size)) { this.port.postMessage("fault"); return false }
      this.phase=(!this.running && now+size===this.until) ? 0 : (this.phase+size)&3
      if (this.stroke===strokes.pizzicato) {
        // The finger is on a string for some hundredths of a second.
        // Keep its strongest pull until the next packet.
        this.v.pluck()
        for (let i=0;i<4;i++) {
          const f=this.finger[6*i+4], g=this.finger[6*i+5]
          if (Math.hypot(f,g)>Math.hypot(this.pull[2*i],this.pull[2*i+1])) {
            this.pull[2*i]=f
            this.pull[2*i+1]=g
          }
        }
      }
      moved=true
      for (let i=0;i<8;i++) {
        const out=outputs[i][0]
        for (let j=0;j<size;j++) out[offset+j]=this.output[i*135+j]
        this.loads[i]+=size*this.output[(4+(i>>1))*135+128+(i&1)]
      }
      offset+=size
      if (this.waiting && this.phase===1) {
        const seated=this.waiting&this.v.landed()
        for (let i=0;i<4;i++) if (this.waiting&(1<<i)) {
          if (seated&(1<<i)) {
            this.earliest[i]=now+size+2880+this.preparation[i]
            if (this.release[i]>=0) this.due=Math.min(this.due,this.earliest[i])
          } else if (now+size>=this.earliest[i]) {
            // An unplayable stretch must not force four-frame blocks forever.
            this.waiting&=~(1<<i)
          }
        }
        this.waiting&=~seated
      }
    }
    if (moved && this.packet && (this.meter-=frames)<=0) {
      const p=this.packet
      for (let i=0;i<4;i++) for (let j=0;j<7;j++) p[7*i+j]=this.output[i*135+128+j]
      this.v.pose()
      p.set(this.pose,28)
      for (let i=0;i<8;i++) p[76+i]=this.loads[i]/frames
      this.v.limbs()
      p.set(this.limbs,84)
      p[152]=this.v.clearance()
      p[153]=this.v.inclination()
      p[154]=this.v.tip_flex()
      p[155]=this.v.crossing_m()
      this.v.pluck()
      p.set(this.finger,156)
      for (let i=0;i<4;i++) p.set(this.pull.subarray(2*i,2*i+2),160+6*i)
      this.pull.fill(0)
      this.port.postMessage(p,[p.buffer])
      this.packet=null
      this.meter=1600
    }
    if (moved && !this.running && currentFrame+frames>=this.until) this.port.postMessage("sleep")
    return true
  }
}
registerProcessor("castelbarco",CelloProcessor)
