// The worklet only schedules player gestures. All motion and the sound at
// the microphone come from a single live Rust instance on this audio clock.
class Clarinet extends AudioWorkletProcessor {
  constructor({ processorOptions: options }) {
    super();
    this.engine = new WebAssembly.Instance(options.module, {}).exports;
    this.touch = options.touch;
    this.point = options.point;
    this.outlet = this.previous = options.outlet;
    this.flags = -1;
    this.setup(options);
    this.events = [];
    this.release = 0;
    this.attack = 0;
    this.gate = false;
    this.stopped = false;
    this.port.onmessage = ({ data: event }) => {
      switch (event.type) {
        case "stop":
          this.events.length = 0;
          this.off();
          break;
        case "tongue":
          if (this.gate) this.attack = this.frame + this.touch;
          break;
        case "release":
          // A tap can finish before the AudioContext has even resumed. Keep
          // the attack on the audio clock, then release after 150 ms at most.
          if (event.serial === this.serial)
            this.events.push({frame:0.15 * sampleRate, index:-1});
          break;
        case "reset":
          this.events.length=0;
          this.off();
          this.flags=-1;
          this.setup(event);
          break;
        case "end":
          this.stopped = true;
          break;
        case "player":
          this.setup(event);
          break;
        case "spot":
          if (this.engine.wind_spot(...event.point)) this.point = event.point;
          break;
        case "isolate":
          this.outlet = event.outlet;
          break;
        case "play":
          // Lab gestures are independent trials. Clear residual motion,
          // noise state and key travel even if the settings did not change.
          // Manual legato still carries all of these across note changes.
          if (event.take && this.buffer) {
            this.setup(this, true);
            this.nextFrame = undefined;
          }
          this.events = event.events;
          this.take = event.take;
          this.start = this.frame;
          if(this.take)this.aim(0);
          this.serial = event.serial;
          break;
      }
    };
  }

  // Some devices can advance the context clock by more than one quantum
  // between callbacks. A played phrase counts actual integrated samples.
  // Only an idle instrument can insert elapsed silence into a recording.
  get frame() { return this.nextFrame ?? currentFrame; }

  setup({ flags, opening, pressure, follow }, fresh = false) {
    this.follow=follow;
    this.opening = opening;
    this.pressure = pressure;
    if (flags === this.flags && !fresh) return;
    const shape = 3072 | 48;
    if (!fresh && this.flags >= 0 && !((this.flags ^ flags) & ~shape) && this.gate) {
      if (!this.engine.wind_voice(flags & shape)) throw Error("Unknown voicing.");
      this.flags = flags;
      return;
    }
    const offset = this.engine.wind_init(flags, 0.5);
    if (!offset) throw Error("The instrument rejected this setup.");
    const layout = new Float32Array(this.engine.memory.buffer, offset, 10);
    if (sampleRate !== layout[1] || layout[2] !== 128 || layout[0] !== 19)
      throw Error("This instrument requires 128-frame blocks at 48 kHz.");
    this.flags = flags;
    this.minimumRest = this.engine.wind_minimum_rest();
    this.unload = this.engine.wind_release_frames();
    this.lastOpening = undefined;
    this.sideStart = layout[2] + layout[2] / layout[3] * layout[4];
    this.spotStart = this.sideStart + (3 + layout[6] + 2) * layout[2];
    // Two spot tracks, then mouthpiece, barrel and upstream pressure.
    this.standStart = this.spotStart + 5 * layout[2];
    this.count = this.standStart + 2 * layout[2];
    this.engine.wind_spot(...this.point);
    this.buffer = undefined;
    this.release = 0;
    if(!fresh && this.take)this.aim(this.frame-this.start);
    if (this.gate && !this.take && !this.curve) this.attack = this.frame + this.touch;
  }

  // Prepare the angular filters on the play message, before rendering.
  // Subsequent knots only update the fixed-size flight-time coefficients.
  aim(frame) {
    const x=this.take.axial,z=this.take.front,period=sampleRate/40;
    const last=x.length-1,i=Math.min(Math.floor(frame/period),last);
    const prev=Math.max(i-1,0),j=Math.min(i+1,last),next=Math.min(j+1,last);
    if(!this.engine.wind_stand(x[prev],z[prev],x[i],z[i],x[j],z[j],x[next],z[next],frame%period))
      throw Error("Invalid camera trajectory.");
  }

  off() {
    if (this.gate) this.release = this.frame + 1.2 * sampleRate;
    this.gate = false;
    this.attack = 0;
    this.curve = undefined;
    this.take = undefined;
  }

  // The sensor knots, key changes and tongue contacts are on the same
  // sample clock. Split a packet at each boundary. Keep the original
  // endpoints so splitting never changes the pressure or lip trajectory.
  phrase(at) {
    const take=this.take, p=take.pressure, y=take.lip;
    const period=sampleRate/40;
    const elapsed=at-this.start;
    let offset=0, start=0;
    while (start<128) {
      const frame=elapsed+start;
      const i=Math.floor(frame/period), phase=frame-i*period;
      let end=Math.min(128,start+period-phase);
      let pads=this.pads;
      // A key can change inside this packet. The UI consumes its event
      // through the normal notification path on the next callback.
      for(let k=0;k<this.events.length;k++) {
        const e=this.events[k];
        if(e.index<0) break;
        if(e.frame>frame) { end=Math.min(end,e.frame-elapsed); break; }
        pads=e.pads;
      }
      let tongue=at+start<this.attack;
      if(tongue) end=Math.min(end,this.attack-at);
      for(let k=0;k<take.contacts.length;k++) {
        const pair=take.contacts[k];
        if(pair[0]>frame) { end=Math.min(end,pair[0]-elapsed); break; }
        // The trace marks the last instant of contact. The force ramp
        // must finish there. A brief contact has a triangular force.
        const lift=Math.max(Math.floor((pair[0]+pair[1])/2),pair[1]-this.unload);
        if(lift>frame) { tongue=true; end=Math.min(end,lift-elapsed); break; }
      }
      // Hold the final knot for the short remainder after the excerpt.
      const j=Math.min(i+1,p.length-1);
      if(frame>0 && phase===0)this.aim(frame);
      const a=this.opening+(this.follow?y[i]*1e-6:0);
      const b=this.opening+(this.follow?y[j]*1e-6:0);
      offset=this.engine.wind_span(start,end,pads,tongue ? .2 : 0,phase,period,p[i],p[j],a,b);
      if(!offset) return 0;
      const gap=a+(b-a)*(phase+end-start)/period;
      this.lastOpening=Math.min(.00065,Math.max(this.minimumRest,gap));
      start=end;
    }
    return offset;
  }

  process(_, outputs) {
    if (this.stopped) return false;
    const dest = outputs[0][0];
    const at = this.frame;
    if (dest.length !== 128) throw Error("Unexpected audio quantum.");
    const message = this.events[0];
    if (message && at - this.start >= message.frame) {
      this.events.shift();
      if (message.index < 0) this.off();
      else {
        this.pads = message.pads;
        this.startScale = message.scale;
        this.phaseStart = at;
        this.curve = message.curve;
        this.staccato = message.staccato;
        this.interval = 0;
        this.attack = this.take || this.curve || (this.gate && message.slur) ? 0 : at + this.touch;
        this.gate = true;
      }
      this.port.postMessage({ type: "played", serial: this.serial, index: message.index, at, clock: currentFrame });
    }
    if (!this.gate && at >= this.release) {
      this.nextFrame=undefined;
      return true;
    }
    // The study supplies breath control points. Ease from one to the next
    // in score time while the reed and the column remain free to respond.
    const next = this.events[0];
    let scale = this.startScale;
    let tongue = at < this.attack;
    if (this.curve && this.gate) {
      const curve = this.curve;
      const t = curve[0][0] + 1000 * (at - this.phaseStart) / sampleRate;
      while (this.interval+2 < curve.length && curve[this.interval+1][0] < t) this.interval++;
      const [a,pa] = curve[this.interval];
      const [b,pb] = curve[this.interval+1];
      // At a setting of 3.2 kPa preserve the read pressures. The player's
      // breath slider scales the complete gesture, including its accent.
      scale = (pa + (pb-pa)*(t-a)/(b-a)) / 3.2;
      tongue ||= (t>=-40 && t< -5) || (this.staccato && t>=100 && t<150);
    } else if (!this.take && next && next.index >= 0) {
      const u = (at - this.phaseStart) / (this.start + next.frame - this.phaseStart);
      scale += (next.scale - scale) * u * u * (3 - 2 * u);
    }
    let offset;
    if (this.take) {
      offset=this.phrase(at);
    } else {
      const pressure = this.gate ? this.pressure * scale : 0;
      const opening = this.gate ? this.opening : (this.lastOpening ?? this.opening);
      this.lastOpening = opening;
      offset = this.engine.wind_block(this.pads, pressure,opening,tongue ? 0.2 : 0);
    }
    if (!offset) throw Error("Reed solver refused an audio block.");
    if (!this.buffer || this.buffer.byteOffset !== offset || this.buffer.buffer !== this.engine.memory.buffer)
      this.buffer = new Float32Array(this.engine.memory.buffer, offset, this.count);
    // Same 20 Pa full scale on all outputs. Keep raw Pa for the recording.
    const side = outputs[1][0];
    const spot = outputs[2][0];
    const camera = outputs[3][0];
    // Fade a change of observer over one block. The physical outlets and
    // the recorded channels continue to run unchanged.
    const w = this.outlet === "bell" ? 0 : 1;
    const b = this.outlet === "sum" ? 0 : this.outlet === "holes" ? -1 : 1;
    const w0 = this.previous === "bell" ? 0 : 1;
    const b0 = this.previous === "sum" ? 0 : this.previous === "holes" ? -1 : 1;
    for (let i = 0; i < 128; i++) {
      const j = this.sideStart + i, t = (i + 1) / 128;
      const sum = w0 + t * (w - w0), bell = b0 + t * (b - b0);
      dest[i] = (sum * this.buffer[i] + bell * this.buffer[j + 128]) / 20;
      side[i] = (sum * this.buffer[j] + bell * this.buffer[j + 256]) / 20;
      const k = this.spotStart + i;
      spot[i] = (sum * this.buffer[k] + bell * this.buffer[k + 128]) / 20;
      const a = this.standStart + i;
      camera[i] = (sum * this.buffer[a] + bell * this.buffer[a + 128]) / 20;
    }
    this.previous = this.outlet;
    const packet = this.buffer.slice();
    this.port.postMessage({ type: "frame", flags: this.flags, at, packet }, [packet.buffer]);
    this.nextFrame=at+128;
    return true;
  }
}
registerProcessor("frankensim-clarinet", Clarinet);
