// Player intentions on the 48 kHz clock. Joint, reed, tongue and cheek
// motion all remain in the same wind player used by the recital.
export type Gesture={
  key:number,mask:number,pressure:number,push:number,lip:number,gap:number,shade:number,bridle:number,
  tongue:number,modulation:number,repeat:boolean,releaseFrames:number,slur:boolean,refill:boolean
}
export type Solver={
  memory:WebAssembly.Memory
  duduk_open():number
  duduk_bridle(freeGap:number):number
  duduk_rest(seconds:number):number
  duduk_play(mask:number,pressure:number,opening:number,support:number,tongue:number,shade:number):number
  duduk_span(start:number,end:number,mask:number,pressure:number,opening:number,support:number,
    tongue:number,shade:number,cheeks:number,seal:number,inhale:number):number
}

const ms=48
function ease(x:number){
  const u=Math.max(0,Math.min(1,x))
  return u*u*(3-2*u)
}
const loading=(r:number)=>(1+1.915*r)/(1-.3*r)

export class Articulation {
  private queue:{at:number,goal:Gesture}[]=[]
  private origin=0
  private frame=0
  private now?:Gesture
  private from?:Gesture
  private moved=0
  private began=0
  private tongueUntil=0
  private retouch=-Infinity
  private contact=0
  private lastAir=0
  private releaseAt=-Infinity
  private stopAt=0
  private refillAt=-Infinity
  private holdUntil=0
  private rest=0
  get active(){return !!this.queue.length||this.frame<this.stopAt}

  enqueue(goal:Gesture,time:number){
    // Keep relative timestamps even when several MIDI edges arrive in
    // one task. After a pause or a late event, resume at the first frame
    // still writable. Never catch up by playing seconds of stale input.
    const input=Math.round(time*ms)
    const offset=input-this.origin-this.frame
    // Silence after the solved release tail still counts toward the
    // next breath. Buffered frames already include their own intake.
    if(!this.active&&this.now?.key===-1&&offset>0)this.rest=Math.min(8,offset/48000)
    if(!this.active||offset<0||offset>250*ms)this.origin=input-this.frame
    const previous=this.queue.at(-1)
    const at=Math.max(input-this.origin,previous?.at??this.frame)
    if(previous?.goal.key===goal.key&&!goal.repeat&&!goal.refill){
      // Merge simultaneous controllers without moving a later pressure
      // change back to the start of a note or erasing a waiting stroke.
      if(goal.key<0||at===previous.at){
        previous.goal={...goal,repeat:previous.goal.repeat,refill:previous.goal.refill,
          releaseFrames:previous.goal.releaseFrames}
        return
      }
    }
    // Under a flood of controllers discard an intermediate value first.
    // Keep the initial pressure, all note edges and the newest change.
    if(this.queue.length>=64){
      const i=this.queue.findIndex(({goal:g},j,q)=>j>0&&!g.repeat&&!g.refill&&g.key===q[j-1]!.goal.key)
      if(i>0)this.queue.splice(i,1)
      else this.queue.shift()
    }
    this.queue.push({at,goal})
  }

  private apply(s:Solver,next:Gesture){
    const old=this.now
    if(old?.bridle!==next.bridle&&!s.duduk_bridle(next.bridle))throw Error('Bridle outside the trial range')
    if(next.key<0){
      if(old?.key!==-1){
        this.releaseAt=this.frame
        this.stopAt=this.frame+304*ms
        this.tongueUntil=0
        this.retouch=-Infinity
        this.refillAt=-Infinity
      }else this.stopAt=Math.max(this.stopAt,this.frame+180*ms)
    }else if(old?.key!==next.key||next.repeat){
      const fresh=!old||old.key<0&&(!this.lastAir||this.frame-this.releaseAt>=80*ms)
      if(fresh){
        this.began=this.frame
        this.refillAt=-Infinity
      }
      this.from=fresh?undefined:old.key<0?
        {...old,pressure:this.lastAir*Math.max(0,1-(this.frame-this.releaseAt)/old.releaseFrames)}:old
      this.moved=this.frame
      // An overlap rolls the fingers in one breath. Retouch a sounding
      // reed much more lightly than at the start of a new breath.
      if(fresh||next.repeat||old?.key===-1||!next.slur){
        this.retouch=fresh?-Infinity:this.frame
        this.contact=next.tongue*(fresh?.77:.32)
        this.tongueUntil=this.frame+Math.round(ms*((fresh?12:22)+80*(next.tongue-.305)))
      }
      this.holdUntil=this.frame+ms*(fresh?186:next.repeat||old.key<0?82:40)
      this.stopAt=Infinity
    }
    if(next.refill&&next.key>=0&&this.frame-this.refillAt>=1250*ms)this.refillAt=this.frame
    this.now=next
  }

  // A contact can begin or end part way through a speaker quantum.
  block(s:Solver){
    let ptr=0
    if(this.rest){
      if(!s.duduk_rest(this.rest))throw Error('Unable to take a quiet breath')
      this.rest=0
    }
    for(let start=0;start<128;){
      let edge=Infinity
      while(this.queue.length){
        const {at,goal}=this.queue[0]!
        // Give a released tap time to speak. An overlapping fingering
        // may move sooner. Expression remains responsive during either.
        const same=this.now?.key===goal.key&&!goal.repeat
        let earliest=same?0:goal.key<0?this.holdUntil:Math.min(this.holdUntil,this.moved+ms*(goal.repeat?78:31))
        if(goal.key<0&&earliest>this.frame){
          // If another finger has already struck, end a short tap at
          // the next attack. Don't insert a full cold start between
          // rapid detached notes or propagate its delay down the line.
          const next=this.queue[1]
          if(next&&next.goal.key>=0)
            earliest=Math.min(earliest,Math.max(next.at,this.moved+78*ms))
        }
        edge=Math.max(at,earliest)
        if(edge>this.frame)break
        this.queue.shift()
        this.apply(s,goal)
        edge=Infinity
      }
      const g=this.now!
      const time=this.frame
      const age=(time-this.began)/ms
      const travel=ease((time-this.moved)/(43*ms))
      const f=this.from??g
      const gap=f.gap+(g.gap-f.gap)*travel
      const lip=f.lip+(g.lip-f.lip)*travel
      const breath=f.pressure+(g.pressure-f.pressure)*travel
      const phase=2*Math.PI*4.8*age/1000
      const sway=g.modulation*Math.sin(phase)
      const roll=Math.max(0,Math.min(1,lip+.081*sway))
      const change=loading(lip)/loading(roll)
      const jaw=gap*(1-.025*sway)*change**.76
      let tongue=time<this.tongueUntil?this.contact:0
      const stop=g.key<0
      const fall=stop?Math.max(0,1-(time-this.releaseAt)/g.releaseFrames):1
      let air=stop?this.lastAir*fall:breath*(1+g.push*ease((168-age)/104))*(1+.015*sway)*change**(-.24)
      // Across a repeated note, lighten the breath as the tip lands
      // and follow through as it lifts. These are muscle and pressure
      // commands only. Contact and the resulting dip can vary by note.
      const stroke=(time-this.retouch)/ms,after=(time-this.tongueUntil)/ms
      if(stroke<160){
        tongue*=ease((stroke+2)/8)*ease(-after/8)
        air*=1-.066*ease(stroke/14)*ease(1-after/26)+.03*ease(after/20)*ease((101-after)/67)
      }
      if(!stop)this.lastAir=air
      // Prepare the cheeks, isolate the oral duct, then inhale through
      // the nose. The reservoir decides whether there is enough air.
      const dt=(time-this.refillAt)/ms
      const charge=.74*ease(age/680)
      const cheeks=fall*(charge+(1-charge)*ease(dt/370)*ease((1210-dt)/460))
      const seal=ease((dt-390)/65)*ease((900-dt)/120)
      const nose=ease((dt-455)/48)*ease((780-dt)/48)
      if(tongue)edge=Math.min(edge,this.tongueUntil)
      if(stop&&time<this.releaseAt+g.releaseFrames)edge=Math.min(edge,this.releaseAt+g.releaseFrames)
      const end=Math.min(128,start+edge-time)
      ptr=s.duduk_span(start,end,g.mask,air,jaw,roll,tongue,g.shade,cheeks,seal,nose)
      if(!ptr)throw Error('Wind solver refused this gesture')
      this.frame+=end-start
      start=end
    }
    return ptr
  }
}
