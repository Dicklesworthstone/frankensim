// The hands, lips and tongue move in continuous time. The 1 ms knots
// are interpolated across render calls, including partial quanta.
const ease = x => x <= 0 ? 0 : x >= 1 ? 1 : x*x*(3-2*x);
const mix = (a,b,t) => a+(b-a)*t;

export class Flutist {
  constructor(module, card) {
    const x=this.x=new WebAssembly.Instance(module).exports;
    new Float64Array(x.memory.buffer,x.buffer(0),208).set(card.device);
    if(!x.setup()) throw Error('Flute geometry refused');
    this.input=new Float64Array(x.memory.buffer,x.buffer(1),128*21);
    this.audio=new Float32Array(x.memory.buffer,x.buffer(2),128*2);
    this.probes=new Float32Array(x.memory.buffer,x.buffer(3),160);
    this.inlet=new Float32Array(x.memory.buffer,x.buffer(4),128);
    this.positions=card.positions;
    this.travel=card.travel;
    this.drives=card.drives;
    this.key=69;
    this.down=false;
    this.releasePending=false;
    this.time=0;
    this.age=1000;
    this.airAge=0;
    this.level=this.breath=1;
    this.vibrato=this.depth=.5;
    const p=this.positions[this.key-62];
    this.next=new Float64Array([...p.attack,...p.pads]);
    this.next[0]=0;
    this.prev=this.next.slice();
    this.from=this.next.slice();
    this.padStart=this.next.slice(5);
    this.padAge=Infinity;
  }

  gesture(key,breath,vibrato,overlap=false) {
    this.breath=breath;
    this.depth=vibrato;
    // A tap can begin and end inside one audio quantum. Let the tube
    // speak before closing the tongue, unless another key takes over.
    if(!key){
      this.releasePending=this.down;
      return;
    }
    if(this.down&&key===this.key&&!this.releasePending)return;
    // Overlapping fingers share a breath. Give wide leaps and the
    // lowest D a fresh launch to keep the previous mode from ringing on.
    this.slur=overlap&&this.down&&!this.releasePending&&this.next[0]>0&&
      key!==62&&Math.abs(this.key-key)<=5;
    if(key!==this.key){
      this.stroke=this.drives[this.key-62][key-62];
      for(let j=0;j<16;j++)this.padStart[j]=this.next[j+5];
      this.padAge=0;
    }
    // The tongue can interrupt a sustained air supply without resetting
    // the embouchure or the phase of the player's diaphragm.
    this.repeat=key===this.key&&this.next[0]>0;
    if(!this.slur&&!this.repeat)this.airAge=0;
    this.releasePending=false;
    this.from.set(this.next);
    this.age=0;
    this.down=true;
    const blowing=this.from[0]>0;
    this.leap=blowing&&Math.abs(this.key-key)>5;
    this.land=key===62&&!this.repeat&&(!blowing||this.key-key>=9);
    this.octave=this.land&&blowing&&(this.key===74||this.key===75);
    this.rise=blowing&&this.key<74&&key>=76;
    this.lead=this.repeat?7:blowing?13:0;
    if(this.land)this.lead=this.octave?50:blowing?40:22;
    this.key=key;
  }

  knot(){
    // On a low D landing the tongue may still be closed for the
    // first 50 ms. Count the minimum tap from when it opens.
    if(this.releasePending&&this.age>=96+(this.land?this.lead:0)){
      this.releasePending=false;
      this.down=false;
      this.from.set(this.next);
      this.age=0;
    }
    const u=this.next, t=++this.age;
    this.prev.set(u);
    this.level+=.055*(this.breath-this.level);
    this.vibrato+=.04*(this.depth-this.vibrato);
    if(!this.down){
      u[0]=this.from[0]*(1-ease(t/44));
      return;
    }
    const p=this.positions[this.key-62], a=t-this.lead;
    // Delay vibrato until the note speaks. This modulates muscle pressure
    // and lip position only. The pitch of the column is never prescribed.
    const air=++this.airAge;
    const phase=air*.00535+.085*Math.sin(.004*air);
    const pulse=this.vibrato*ease((air-140)/230)*Math.sin(Math.PI*2*phase);
    // Start from the actual cup opening, including interrupted slides.
    // A repeated tongue stroke never restarts a moving key.
    if(this.padAge<this.travel[0].length-1){
      const tick=++this.padAge;
      for(let j=0;j<16;j++){
        const path=this.travel[this.stroke[j]];
        u[5+j]=mix(this.padStart[j],p.pads[j],path[tick]);
      }
    }
    if(this.land){
      // Close the long tube under the tongue. Clear it with the lips
      // still forward, then increase the supply and reach together.
      // Coming off the octave, allow the ringing second mode to decay
      // and retard the jet a little more before drawing the lips back.
      const set=ease(t/this.lead), settle=ease((a-15)/85);
      const level=this.level, relax=ease((a-18)/68);
      u[0]=a<0?this.from[0]*(1-ease(t/7)):
        mix(p.attack[0]*.64**2,p.sustain[0]*.95**2,settle)*
          (level*(1-.04*relax))**2*ease(a)*(1+.058*pulse);
      const distance=mix(p.attack[1]*(this.octave ? .72 : .64),p.sustain[1],settle);
      u[1]=mix(this.from[1],Math.min(.009874,level*distance*(1+.015*relax)*(1-.009*pulse)),set);
      u[2]=mix(this.from[2],level*mix(p.attack[2]*1.1,p.sustain[2]*.86,settle),set);
      u[3]=mix(this.from[3],level*mix(p.attack[3]*1.25,p.sustain[3],settle),set);
      u[4]=mix(this.from[4],level*p.sustain[4]*.7*settle,set);
      return;
    }
    // Support a wide leap gently while the previous mode decays.
    // Scale lip reach and speed together so the flight phase is retained.
    const body=this.repeat?1:ease((a-15)/78);
    const support=this.leap
      ? mix(this.level,Math.min(this.level,.9),ease(t/8)*ease((125-t)/90))
      : this.level;
    const reach=support*(1-.009*pulse);
    const pressure=mix(p.attack[0],p.sustain[0],body)*support**2*(1+.058*pulse);
    const move=ease(t/(this.lead+6));
    for(let j=1;j<5;j++){
      let d=mix(p.attack[j],p.sustain[j],body)*reach;
      if(j===1)d=Math.min(d,.009874);
      if(j===4)d+=.000055*pulse;
      u[j]=mix(this.from[j],d,move);
    }
    if(this.slur){
      u[0]=mix(this.from[0],pressure,ease(t/16));
      return;
    }
    // Across the break, leave the low-speed regime promptly and
    // support the upper mode until the column takes over.
    const attack=this.rise?ease((a-2)/6)*(1+.18*ease(1-a/64)):ease((a-2)/(this.repeat?10:13));
    u[0]=a<0 ? this.from[0]*(1-ease(t/7)) : pressure*attack;
    // Centre the jet on the edge as the tongue lifts, then return to
    // the sustained angle. A fresh air column has little initial motion.
    if(a>0&&!this.repeat)u[4]*=1-.7*ease(a/7)*ease(1-a/72);
    if(this.key===62&&a>0){
      u[0]*=(.86+.09*ease((a-50)/100))**2;
      u[2]*=1-.14*ease(a/16);
      u[4]*=1-.3*ease(a/16);
    }
  }

  render(frames,observe){
    for(let i=0;i<frames;i++){
      const sub=this.time++%48;
      if(!sub)this.knot();
      for(let j=0;j<21;j++)this.input[i*21+j]=mix(this.prev[j],this.next[j],sub/48);
    }
    if(!this.x.render(frames,Number(observe)))throw Error('Invalid flute pressure');
  }
}

// Both transports run exactly the same voice, including its free decay.
// A packet carries stereo, four room sends and an occasional exposure.
export class LiveVoice extends Flutist {
  constructor(module,card){
    super(module,card);
    this.sources=new Float32Array(this.x.memory.buffer,this.x.buffer(5),512);
    this.controls=this.input.subarray(127*21);
    this.resting=true;
    this.remaining=0;
    this.block=0;
  }
  play({key,breath,vibrato,overlap}){
    this.gesture(key,breath,vibrato,overlap);
    if(key){
      this.resting=false;
      this.remaining=128*94;
    }
  }
  fill(packet){
    // The last decay block publishes an exposure even between regular ticks.
    // Request its probes before rendering so they match the packet timestamp.
    // Take two extra snapshots per visual frame during short key strokes.
    const block=this.block++;
    const moving=this.padAge<this.travel[0].length-1;
    const inspect=block%(moving?2:6)===0||this.remaining<=128;
    this.render(128,inspect);
    packet.set(this.audio);
    packet.set(this.sources,256);
    if(!this.down){
      this.remaining-=128;
      this.resting=this.remaining<=0;
    }
    if(inspect){
      packet.set(this.controls,768);
      packet.set(this.probes,789);
      packet[949]=this.time;
    }else packet[949]=0;
    packet[950]=Number(this.resting);
  }
}
