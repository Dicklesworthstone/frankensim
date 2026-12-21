// A single persistent 96 kHz instrument. No fetching or per-note audio buffers.
// Post the solved state at 30 Hz. Keep one packet in flight at a time.
class MovingContactProcessor extends AudioWorkletProcessor {
  constructor({processorOptions: {module,card,ringFrames=0,grip}}){
    super()
    if(sampleRate!==48000)throw Error('Use a 48 kHz audio context')
    const v=this.v=new WebAssembly.Instance(module).exports
    if(card.byteLength>v.capacity())throw Error('Mechanical assembly too large')
    new Uint8Array(v.memory.buffer,v.card(),card.byteLength).set(card)
    if(!v.init(card.byteLength))throw Error('Mechanical assembly rejected')
    if(grip){
      new Float64Array(v.memory.buffer,v.card(),grip.length).set(grip)
      if(!v.grasp(grip.length*8,1)||!v.anticipate_grip())throw Error('Invalid bow hold')
    }
    if(ringFrames&&!v.ring_down(ringFrames))throw Error('Invalid free decay budget')
    this.ringFrames=ringFrames||96000
    this.output=new Float32Array(v.memory.buffer,v.buffer(),1080)
    this.pose=new Float32Array(v.memory.buffer,v.pose(),48)
    this.limbs=new Float32Array(v.memory.buffer,v.limbs(),68)
    this.packet=new Float32Array(152)
    this.human=false
    this.stroke='legato'
    this.waiting=0
    this.preparation=new Uint32Array(4)
    this.countdown=0
    this.running=0
    this.clock=0
    this.release=0
    this.phrase=null
    this.earliest=new Float64Array(4)
    this.returnTo=[null,null,null,null]
    this.port.onmessage=({data:m})=>{
      if(m instanceof Float32Array){this.packet=m;return}
      if(m.type==='player'){
        this.human=m.firmness>0
        v.musician(m.firmness)
      }
      if(m.type==='controls'){
        const pending=this.release&&this.returnTo[31-Math.clz32(this.release)]
        if(pending?.solo)pending.bow=m
        else this.controls(m)
      }
      if(m.type==='stop'||m.type==='phrase'){
        for(let i=0;i<4;i++)if(this.running&(1<<i))this.lift(i)
        this.phrase=m.type==='phrase'?m:null
        this.step=0
        this.next=this.clock
      }
      if(m.type==='note'){
        // In Melody the key underneath can be on another string. The
        // pending release belongs to the sounding tap, even if its
        // eventual destination is released again before that tap ends.
        // If the returning key bends while the tap is still landing, move
        // the queued finger. Its bow command belongs to that same instant.
        if(m.solo&&m.motion&&this.release)m.restore=true
        const i=m.solo&&this.running&&(m.restore||!m.effort)?31-Math.clz32(this.running):m.string
        const bit=1<<i
        if(!m.effort&&m.releaseFrames)this.earliest[i]=Math.max(this.earliest[i],this.clock+m.releaseFrames)
        // Release and return-to-held-key can both arrive before a tap's
        // first sample. A fresh attack still takes the string immediately.
        if(!m.interrupted&&(this.running&bit)&&(!m.effort||m.restore)&&this.clock<this.earliest[i]){
          this.returnTo[i]=m.effort?m:null
          this.release|=bit
        }else if(m.effort)this.play(m)
        else if(this.running&bit)this.lift(i)
        this.countdown=0
      }
    }
    this.until=0
    this.port.postMessage('ready')
  }
  controls(m){
    if(m.stroke)this.stroke=m.stroke
    if(this.human&&m.speed!==undefined)this.v.draw(m.speed,m.vibrato,m.pressure)
    else this.v.controls(m.level,m.vibrato,m.pressure)
    // Metres from the bridge. Zero lets the arm choose from the load.
    if(m.station!==undefined)this.v.station(m.station)
  }
  play(m){
    if(m.bow)this.controls(m.bow)
    const i=m.string,bit=1<<i
    // The articulation belongs to a strike, not to every pitch-wheel
    // packet, slide or return to the key below a trill.
    const fresh=!m.motion&&!m.restore&&(m.restrike||m.attack||!m.slide)
    const kind=m.solo&&this.human&&fresh?(
      this.stroke==='martele'?2:this.stroke==='staccato'?3:this.stroke==='detache'||m.restrike?1:0):0
    const join=this.running&&(m.motion||m.restore||!this.release)
    // Do the handover on one audio tick. A release from a short tap
    // must never turn the next melody note into a double stop.
    if(m.solo)for(let j=0;j<4;j++)if(j!==i&&(this.running&(1<<j)))this.lift(j)
    const slide=m.slide&&!kind&&!m.restrike
    if(fresh||!(this.running&bit))this.preparation[i]=this.v.articulation(kind)
    if(m.solo&&this.human)this.v.melody(i,m.stop,slide,!kind&&join)
    else this.v.note(i,m.stop,m.effort,slide)
    if(m.interrupted){
      this.waiting&=~bit
      this.earliest[i]=this.clock
    }else if(!(this.running&bit)||fresh){
      // Time a short tap from contact. Bound the wait if an incoming
      // chord supersedes the note while the hand is still shifting.
      if(this.human)this.waiting|=bit
      this.earliest[i]=this.clock+(this.human?19200:2880)
    }
    this.running|=bit
    this.release&=~bit
    this.returnTo[i]=null
  }
  lift(i){
    this.v.note(i,0,0,false)
    this.running&=~(1<<i)
    this.waiting&=~(1<<i)
    this.release&=~(1<<i)
    this.returnTo[i]=null
    this.until=this.clock+this.ringFrames
  }
  process(_,outputs){
    if(!this.phrase&&!this.running && this.clock>=this.until)return true
    const n=outputs[0][0].length
    if(!n)return true
    let near=0,far=0,touched=0
    for(let offset=0;offset<n;){
      // Split at score events, including both edges of a short rest
      // inside the same host quantum. Pose comes from the last segment.
      while(this.phrase&&this.clock>=this.next){
        const index=this.step++,event=this.phrase.notes[index]
        this.port.postMessage({type:'phraseStep',serial:this.phrase.serial,index})
        if(event?.midi)this.play(event)
        else for(let i=0;i<4;i++)if(this.running&(1<<i))this.lift(i)
        if(event)this.next+=event.frames
        else this.phrase=null
        this.countdown=0
      }
      if(this.release)for(let i=0;i<4;i++){
        if((this.release&(1<<i))&&this.clock>=this.earliest[i]){
          if(this.returnTo[i])this.play(this.returnTo[i])
          else this.lift(i)
        }
      }
      let block=Math.min(n-offset,128)
      // Inspect contact on the same 128-frame clock, even when the host
      // cuts a buffer short. A key-up on the first block gets the same dwell.
      if(this.waiting)block=Math.min(block,128-this.clock%128)
      if(this.phrase)block=Math.min(block,this.next-this.clock)
      if(this.release)for(let i=0;i<4;i++){
        if(this.release&(1<<i))block=Math.min(block,this.earliest[i]-this.clock)
      }
      this.clock+=block
      if(!this.v.render(block)){
        this.port.postMessage('fault')
        return false
      }
      // The solver reports segment means. Integrate them over the
      // whole host block so even a final lift keeps its preceding load.
      if(this.packet)for(let i=0;i<4;i++){
        const j=135*(4+i)+128,a=this.output[j],b=this.output[j+1]
        near+=a*block
        far+=b*block
        if(a>0||b>0)touched|=1<<i
      }
      if(this.waiting&&this.clock%128===0){
        const landed=this.waiting&this.v.landed()
        for(let i=0;i<4;i++)if(landed&(1<<i))this.earliest[i]=this.clock+this.preparation[i]+2880
        this.waiting&=~landed
      }
      for(let i=0;i<8;i++){
        const dst=outputs[i][0]
        for(let j=0;j<block;j++)dst[offset+j]=this.output[135*i+j]
      }
      offset+=block
    }
    this.countdown-=n
    if(this.packet && this.countdown<=0){
      for(let i=0;i<4;i++){
        for(let j=0;j<7;j++)this.packet[7*i+j]=this.output[i*135+128+j]
      }
      this.v.pose()
      this.packet.set(this.pose,28)
      this.packet[76]=near/n
      this.packet[77]=far/n
      this.packet[78]=touched
      this.v.limbs()
      this.packet.set(this.limbs,84)
      this.port.postMessage(this.packet,[this.packet.buffer])
      this.packet=null
      this.countdown=1600
    }
    // Always notify the display, even if the last probe is still in flight.
    if(!this.running && this.clock>=this.until)this.port.postMessage('sleep')
    return true
  }
}
registerProcessor('moving-contact',MovingContactProcessor)
