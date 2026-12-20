// Keep the solver off the real-time thread. A packet travels directly
// from the wind worker to the speaker, then on to the scope once heard.
class DudukOutput extends AudioWorkletProcessor {
  constructor({processorOptions:{frames,ring,stride}}){
    super()
    this.frames=frames
    this.pending=[]
    this.gaps=0
    this.clear()
    if(ring){
      this.filled=new Int32Array(ring,0,1)
      this.slots=[]
      this.front=0
      for(let offset=4;offset<ring.byteLength;offset+=4*stride)
        this.slots.push(new Float32Array(ring,offset,stride))
    }
    this.port.onmessage=({data:feed})=>{
      this.feed=feed
      feed.onmessage=({data})=>{
        if(data.reset||data.ready){
          this.clear()
          this.generation=data.generation
          if(data.ready)this.port.postMessage(data,[data.pose.buffer])
        }else this.accept(data)
      }
    }
  }
  accept(data){
    this.pending.push(data)
    if(this.pending.length>=4||data.tail)this.playing=true
  }
  receive(){
    // Advance the ring only after copying. A reset can leave older
    // packets in flight, and a current packet can beat the ready event.
    while(this.pending.length<4&&Atomics.load(this.filled,0)){
      const slot=this.slots[this.front]
      if(slot[0]>this.generation)break
      if(slot[0]===this.generation)
        this.accept({out:slot.slice(3),elapsed:slot[1],tail:!!slot[2]})
      this.front=(this.front+1)%this.slots.length
      Atomics.sub(this.filled,0,1)
      Atomics.notify(this.filled,0,1)
    }
  }
  clear(){
    this.pending.length=0
    this.cursor=0
    this.playing=false
  }
  process(_,outputs){
    const channel=outputs[0][0]
    if(this.filled&&this.generation)this.receive()
    let write=0
    while(write<channel.length&&this.playing){
      const packet=this.pending[0]
      if(!packet){
        this.gaps++
        this.playing=false
        break
      }
      const n=Math.min(this.frames-this.cursor,channel.length-write)
      for(let i=0;i<n;i++)channel[write++]=packet.out[this.cursor++]
      if(this.cursor===this.frames){
        this.pending.shift()
        this.cursor=0
        if(packet.tail&&!this.pending.length)this.playing=false
        if(!this.filled)this.feed.postMessage(packet.generation)
        packet.gaps=this.gaps
        this.port.postMessage(packet,[packet.out.buffer])
      }
    }
    return true
  }
}
registerProcessor('duduk-output',DudukOutput)
