// Only the gesture clock, routing and probe transport live here. Each
// mechanical step and both hands belong to fs-sliding-spans.
class RecitalDesk extends AudioWorkletProcessor {
  constructor({processorOptions:{module,card,setup,call,damp=false,log=false}}) {
    super()
    if(sampleRate!==48000)throw Error("Use 48 kHz")
    const v=this.v=new WebAssembly.Instance(module).exports
    if(card.byteLength>v.capacity())throw Error("Unresolved assembly")
    new Uint8Array(v.memory.buffer,v.card(),card.byteLength).set(card)
    for(const [op,...a] of setup){
      let ok=false
      switch(op){
        case "mount":ok=a[0]?v.init_coated(card.byteLength,a[0]):v.init(card.byteLength);break
        case "hand":v.musician(a[0]);ok=v.recruit();break
        case "digit":case "grip":{
          const x=a.shift()
          new Float64Array(v.memory.buffer,v.card(),a.length).set(a)
          ok=op==="grip"?v.grasp(8*a.length,x)&&v.anticipate_grip():v.pluck_with(8*a.length,x)
          break
        }
        case "twist":v.pad_twist(a[0]);ok=true;break
        case "cycles":ok=v.twist_cycles();break
        case "travel":ok=v.travel(...a);break
        case "follow":ok=v.follow();break
        case "rest":
          this.ring=12*sampleRate
          ok=v.ring_down(this.ring)&&v.rest_after(damp?7680:a[0],a[1])&&v.let_go(damp?1920:a[2],a[3])
          break
        case "trail":ok=v.trail(...a);break
      }
      if(!ok)throw Error("Refused "+op)
    }
    this.out=new Float32Array(v.memory.buffer,v.buffer(),8*135)
    this.pose=new Float32Array(v.memory.buffer,v.pose(),48)
    this.limbs=new Float32Array(v.memory.buffer,v.limbs(),84)
    this.pad=new Float32Array(v.memory.buffer,v.pluck(),24)
    this.meter=new Float32Array(v.memory.buffer,v.gauges(),81)
    this.packet=new Float32Array(240)
    this.queue=[]
    this.call=call
    this.clock=0
    this.sleep=0
    this.next=Infinity
    this.due=0
    this.down=0
    this.wait=0
    this.defer=null
    this.after=0
    this.resume=0
    this.key=""
    this.closed=false
    this.port.onmessage=({data:g})=>{
      if(g instanceof Float32Array){this.packet=g;return}
      if(g.type==="close"){this.closed=true;return}
      if(g.type==="end-log"){log=false;return}
      if(log)this.port.postMessage({received:currentFrame,event:g})
      if(g.type==="panic"||g.type==="call"||g.type==="test"||g.now){
        this.queue.length=0
        this.resume=0
      }
      if(this.queue.length>=192){
        this.queue.length=0
        this.resume=0
        this.port.postMessage("overload")
        this.queue.push({type:"panic",at:0})
        return
      }
      this.queue.push(g)
    }
    this.port.postMessage("ready")
  }
  lift(i){
    this.v.note(i,0,0,false)
    this.down&=~(1<<i)
    if(!this.down)this.sleep=this.clock+this.ring
  }
  clear(){
    for(let i=0;i<4;i++)if(this.down&(1<<i))this.lift(i)
    this.next=Infinity
    this.wait=0
    this.defer=null
    this.after=0
    this.key=""
  }
  play(g){
    const v=this.v
    if(g.type==="panic"||g.type==="call"||g.type==="test"){
      this.clear()
      if(g.type!=="panic"){
        if(this.clock>=this.sleep && !v.pre_roll())return false
        // One free E, identical pad trajectory and lift in both trials.
        this.line=g.type==="call"?this.call:[
          [0,"attack",7],[0,"draw",.422,0,1,.104],[0,"stop",0,0,0,0],
          [16800,"lift",0],[240000,"end"]]
        this.sleep=this.clock+this.ring
        this.origin=this.clock
        this.index=0
        this.next=this.origin+this.line[0][0]
      }
      return true
    }
    if(this.next!==Infinity)this.clear()
    if((g.control||g.adjust)&&this.defer){
      // Even a bend across strings can belong to the key underneath
      // a grace note. Change its destination, keeping its timing.
      const later=this.defer
      if(g.key===later.key){
        if(later.mask!==g.mask||later.kind!==g.kind)later.join=later.slide=false
        Object.assign(later,{draw:g.draw,strings:g.strings,kind:g.kind,
          station:g.station,rate:g.rate,hz:g.hz,mask:g.mask})
      }
      return true
    }
    if((!g.strings.length||g.restore)&&!g.now){
      // Release is measured from actual contact, including on quick
      // taps and before resuming the key underneath a grace note.
      this.defer=g
      this.release=this.clock+(g.release??0)
      return true
    }
    this.defer=null
    const mask=g.mask
    if(g.control&&g.key!==this.key)return true
    for(let i=0;i<4;i++)if((this.down&~mask)&(1<<i))this.lift(i)
    if(!mask){this.clear();return true}
    if(!v.draw(...g.draw)||!v.station(g.station)||!v.rock(.0049,g.hz)||!v.tremolo_rate(g.rate))return false
    for(const [i,,effort] of g.strings)if(!v.bearing(i,effort))return false
    if(g.control)return true
    const preparation=v.articulation(g.kind)
    if(preparation<0)return false
    if(!v.aim(-1))return false
    for(const [i,stop] of g.strings)v.melody(i,stop,g.slide,g.join)
    this.down=mask
    this.key=g.key
    if(!g.slide||g.restore){
      this.wait=mask
      this.preparation=preparation
      this.after=this.clock+24000
    }
    return true
  }
  score([,op,...a]){
    const v=this.v
    switch(op){
      case "stop":this.down|=1<<a[0];v.melody(...a);return true
      case "lift":this.lift(a[0]);return true
      case "attack":return v.articulation(a[0])>=0
      case "rate":return v.tremolo_rate(a[0])
      case "lean":return v.bearing(...a)
      case "draw":return v.draw(...a)&&v.station(a[3])
      case "end":this.clear();this.port.postMessage("ended");return true
      case "retake":case "station":case "aim":case "rock":case "approach":case "brush":return v[op](...a)
      default:return false
    }
  }
  publish(){
    if(!this.packet)return
    const v=this.v,p=this.packet
    v.pose();v.limbs();v.pluck();v.gauges()
    p.set(this.pose);p.set(this.limbs,48);p.set(this.pad,132);p.set(this.meter,156)
    p[237]=this.clock%4800000
    p[238]=v.landed()
    p[239]=v.transfer_fraction()
    this.port.postMessage(p,[p.buffer])
    this.packet=null
    this.due=this.clock+800
  }
  fault(){
    this.port.postMessage("fault")
    return false
  }
  process(_,outputs){
    if(this.closed)return false
    const n=outputs[0][0].length
    for(let offset=0;offset<n;){
      const now=currentFrame+offset
      // On a re-strike let the previous finger sound first. A new key
      // or a cancel can interrupt a pending return immediately.
      while(this.queue.length && this.queue[0].at<=now&&this.clock>=this.resume){
        const g=this.queue[0]
        if(!g.control&&!g.adjust&&!g.now&&g.type==="stroke"&&g.mask&&g.key===this.key&&
           (this.defer||g.repeat)){
          if(this.clock<this.after)break
          this.clear()
          // Unload before the wrist asks for the return stroke.
          this.resume=this.clock+1344
          break
        }
        if(!this.play(this.queue.shift()))return this.fault()
      }
      while(this.next<=this.clock){
        if(!this.score(this.line[this.index++]))return this.fault()
        if(this.next!==Infinity)this.next=this.origin+this.line[this.index][0]
      }
      const finish=Math.max(this.after,this.release)
      if(this.defer&&this.clock>=finish){
        if(!this.play({...this.defer,now:true}))return this.fault()
      }
      let size=Math.min(128,n-offset,this.next-this.clock)
      if(this.queue.length){
        const at=this.queue[0].at-now
        const due=this.resume>this.clock?this.resume:this.after
        size=Math.min(size,at>0?at:due-this.clock)
      }
      if(this.defer)size=Math.min(size,finish-this.clock)
      if(this.wait)size=Math.min(size,128-this.clock%128)
      if(!this.down&&this.clock>=this.sleep){
        if(!this.queue.length)return true
        offset+=size
        continue
      }
      if(!this.down)size=Math.min(size,this.sleep-this.clock)
      if(!(size>0)||!this.v.render(size))return this.fault()
      for(let i=0;i<8;i++){
        const row=outputs[i][0]
        for(let j=0;j<size;j++)row[offset+j]=this.out[135*i+j]
      }
      offset+=size
      this.clock+=size
      if(this.wait&&this.clock%128===0){
        this.wait&=~this.v.landed()
        if(!this.wait)this.after=this.clock+this.preparation+3792
      }
      if(!this.down&&this.clock>=this.sleep)this.port.postMessage("sleep")
      else if(this.clock>=this.due)this.publish()
    }
    return true
  }
}
registerProcessor("tensioned-spans",RecitalDesk)

// Keep the stereo words after the eight pressure convolutions. Only
// inserted when recording from rest. Allocate on the main thread.
class FrontPair extends AudioWorkletProcessor {
  constructor(){
    super()
    this.count=0
    this.port.onmessage=({data})=>{
      if(data==="save")this.finish()
      else{
        this.samples=data
        this.start=currentFrame
        this.port.postMessage("armed")
      }
    }
  }
  finish(){
    const samples=this.samples
    if(!samples)return
    this.samples=null
    this.port.postMessage({samples,count:this.count,start:this.start},[samples.buffer])
  }
  process([input],[output]){
    for(let c=0;c<2;c++)if(input[c])output[c].set(input[c])
    const b=this.samples
    if(b){
      if(!this.count)this.start=currentFrame
      for(let k=0;k<output[0].length&&this.count<b.length;k++){
        b[this.count++]=output[0][k]
        b[this.count++]=output[1][k]
      }
      if(this.count===b.length)this.finish()
    }
    return true
  }
}
registerProcessor("front-pair",FrontPair)
