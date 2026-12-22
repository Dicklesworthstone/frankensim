// A single continuous fsim device, including through legato and release.
// Times below are in 48 kHz frames. The 128-frame ABI is only a buffer.
const q = 128, restFrames = 28*q;
class WhistlePlayer extends AudioWorkletProcessor {
  constructor({processorOptions: {module, card, edge, turbulence, fullScale, body, history}}) {
    super();
    if (sampleRate !== 48000) throw Error("This device requires 48 kHz");
    let supply;
    if (body) {
      const p = this.player = new WebAssembly.Instance(body.module, {}).exports;
      if (!p.body_init(...body.args) || !p.body_command(0,0,0))
        throw Error("Player cannot reach the holes");
      this.motion = new Float32Array(p.memory.buffer,p.body_pose()+15*144*4,144);
      if (history) this.poses = new Float32Array(p.memory.buffer,p.body_pose(),16*144);
      // The air column calls this once per frame before it reads the six
      // apertures. It still exchanges the actual jet flow with the lungs.
      supply = {player:{
        body_advance:() => { this.move(1); return p.body_advance(); },
        body_port:p.body_port,body_exchange:p.body_exchange
      }};
    }
    const d = this.device = new WebAssembly.Instance(module,supply).exports;
    const ptr = d.device_alloc(card.length);
    if (!ptr || !card.length) throw Error("Device refused description size");
    new Uint8Array(d.memory.buffer, ptr, card.length).set(card);
    const base = d.device_load_fsim(card.length, 0, body ? 6 : 0);
    if (!base || ![2,48000,128,8,166,110,24,6].every((x,i) =>
      new Float32Array(d.memory.buffer,base,8)[i] === x)) throw Error("Wrong whistle ABI");
    // A message can land inside device_step_block. Do not re-enter its
    // borrowed engine to read a preset from the supply callback.
    this.keys = Array.from({length:d.device_preset_count()},(_,i)=>({
      mask:d.device_preset_mask(i),pa:d.device_preset_drive(i)
    }));
    this.edge = edge;
    this.turbulence = turbulence;
    this.fullScale = fullScale;
    this.view = new Float32Array(d.memory.buffer);
    this.packet = new Float32Array(this.poses ? 1336+128*11 : 1024+166+(body?144:0));
    this.skipped = 0;
    this.frame = typeof currentFrame === "number" ? currentFrame : 0;
    this.pending = [];
    this.available = 0;
    this.skip = 0;
    this.phase = 0;
    this.offset = 0;
    this.inhale = this.rest = this.cursor = this.mask = 0;
    this.strokes = null;
    this.shade = 0;
    this.land = false;
    this.support = this.push = 0;
    this.flick = new Float64Array(6);
    this.vibrato = this.pulse = 0;
    this.pad = -1;
    this.breath = 1;
    this.level = 0;
    this.rise = this.fall = this.rate(3);
    this.catchRequested = this.releasing = this.accent = false;
    this.minimum = this.lead = this.aim = this.age = this.tail = 0;
    this.ornament = "roll";
    this.tongue = this.cut = this.tap = this.roll = this.cran = 0;
    this.ended = false;
    this.port.onmessage = ({data}) => {
      if (!data || typeof data.type !== "string") return;
      if (data.type === "end") { this.ended = true; return; }
      const frame = data.frame ?? this.frame;
      if (!Number.isSafeInteger(frame) || frame < 0) return;
      if (this.pending.length >= 256 || data.type === "silence") {
        // A lost note-off must never strand the player. Keep the release
        // in the solver, including the outgoing waves in the pipe.
        this.pending.length = 0;
        this.minimum = this.cut = this.tap = this.roll = this.cran = this.tongue = this.inhale = 0;
        this.catchRequested = false;
        this.releasing = !!this.aim;
        this.fall = this.rate(2);
        if (data.type === "silence") return;
      }
      let i = this.pending.length;
      while (i && this.pending[i-1].frame > frame) i--;
      this.pending.splice(i,0,{frame,data});
    };
  }
  rate(ticks) { return -Math.expm1(-(this.player ? 1 : q)/(q*ticks)); }
  command(data) {
    const t = data.type;
    if (t === "on" || t === "breath") {
      if (t === "on" && (!Number.isInteger(data.index) || !this.keys[data.index])) return;
      if (data.drive !== undefined && (!Number.isInteger(data.drive) || !this.keys[data.drive])) return;
      if (data.strokes !== undefined) {
        if (!Array.isArray(data.strokes) || data.strokes.length !== 6) return;
        for (const x of data.strokes) if (!Number.isFinite(x) || x<0 || x>1) return;
      }
      if (data.vibrato !== undefined &&
          (!Number.isFinite(data.vibrato) || data.vibrato < 0 || data.vibrato > 1)) return;
      if (data.value !== undefined) {
        if (!Number.isFinite(data.value) || data.value < 0 || data.value > 1.2) return;
        this.breath = data.value;
      }
      if (t === "on" || data.strokes) {
        this.strokes = data.strokes ?? null;
        this.pad = this.strokes && Number.isInteger(data.pad) && data.pad >= 0 && data.pad < 6 ? data.pad : -1;
        this.land = data.land === true;
        this.support = Number.isFinite(data.support) && data.support>0 && data.support<=.2 ? data.support : 0;
        this.shade = 0;
        if (this.strokes) for (let i=0; i<6; i++) {
          const x = this.strokes[i];
          if (x > 0 && x < 1) { this.shade = 1<<i; break; }
        }
      }
      this.vibrato = data.vibrato ?? (t === "on" ? 0 : this.vibrato);
    }
    const velocity = Number.isFinite(data.velocity) && data.velocity >= 0 && data.velocity <= 1 ? data.velocity : .5;
    if (t === "inhale" && this.player && !this.inhale) {
      if (this.releasing) this.catchRequested = true;
      else if (!this.aim) {
        this.inhale = this.intakeLength = 150*q;
        this.tail = 240*q;
      }
    } else if (t === "off") {
      if (this.aim) {
        this.releasing = true;
        this.fall = this.rate(5-4*velocity);
      }
    } else if (t === "tongue" && this.aim) {
      this.syllable(data.attack);
    } else if ((t === "cut" || t === "tap" || t === "roll") && this.aim) {
      this.cran = t === "roll" && this.ornament === "cran" ? 62*q : 0;
      // On the forked top note a full lift can lose the register.
      // End this flick as the pad starts to clear the rim.
      const width = this.ornament === "flick" ? 5 : this.mask === 15 ? 7 : 10;
      this.cut = this.cran || t === "tap" ? 0 : width*q;
      this.tap = t === "tap" ? 9*q : 0;
      this.roll = !this.cran && t === "roll" ? 36*q : 0;
    } else if (t === "on") {
      const previous = this.rest >= restFrames || (this.releasing && data.attack !== "link") ? 0 : this.aim;
      const tied = data.attack === "link" && previous && data.index === this.index;
      this.index = data.index;
      this.ornament = data.ornament ?? "roll";
      this.mask = this.keys[data.index].mask;
      this.rise = this.rate(4-2*velocity);
      this.aim = this.keys[data.drive ?? data.index].pa;
      if (tied) {
        this.releasing = this.catchRequested = false;
        return;
      }
      this.prepare(previous,data.attack);
    }
  }
  syllable(attack) {
    this.tongue = (attack === "soft" ? 8 : attack === "tongue" ? 11 : 7)*q;
    this.closure = attack === "soft" ? .96 : 1;
  }
  prepare(previous,attack) {
    if (this.breath) this.rest = this.inhale = 0;
    this.catchRequested = this.releasing = false;
    this.age = this.cut = this.tap = this.roll = this.cran = 0;
    const separate = !previous || attack === "tongue" || attack === "soft";
    const high = this.aim >= 1000;
    const leap = this.player && previous && 2*previous < this.aim;
    // Cross the lower mode promptly even for a soft destination. Let
    // the support settle back to the requested effort on the new note.
    // Keep the A grip while pressure builds into the open high notes.
    const overblow = leap && this.aim >= 440;
    if (overblow) this.rise = Math.max(this.rise,this.rate(2.75));
    this.accent = (high && separate) || overblow;
    // Seat the middle finger before feathering it on the way up into
    // B flat. Lifting directly to the half-hole can hold the low mode.
    const openHigh = (this.mask & 31) === 31 && high && (leap || this.accent);
    const feather = this.mask === 15 && high && leap;
    this.lead = this.player ? (openHigh ? 9 : feather ? 2 : 0)*q
      : this.accent && this.mask === 31 ? 21*q : 0;
    if (this.player && (attack === "tongue" || attack === "soft")) this.syllable(attack);
    else {
      this.tongue = !separate ? 0 : (this.accent ? 7 : this.player ? 6 : 3)*q;
      this.closure = this.accent || this.player ? 1 : .9;
    }
    // A leaking pad can dissipate a soft attack before the column
    // speaks. Land on the foot shade as the tongue lets go, or support
    // the breath briefly. Leave a slur alone.
    if (!previous && this.shade && this.land) this.cut = this.tongue;
    this.push = previous ? 0 : this.support;
    // Even an instantaneous tap has room for a stroke and 48 ms of
    // blowing. A new key can always interrupt it.
    this.minimum = Math.max((this.lead ? 34 : 24)*q,this.tongue+18*q);
  }
  move(dt) {
    while (this.pending.length && this.pending[0].frame <= this.frame)
      this.command(this.pending.shift().data);
    this.frame += dt;
    // Wind controllers can stop and start blowing on the same key.
    if (this.player && this.aim && !this.releasing) {
      if (this.breath === 0) {
        if (this.rest < restFrames && ++this.rest === restFrames &&
            !this.inhale && this.motion[128]+this.motion[129] < 4750)
          this.inhale = this.intakeLength = 412*q;
      } else if (this.rest >= restFrames) this.prepare(0);
      else this.rest = 0;
    }
    // A short tap gets one attack. Another key always wins.
    if (this.releasing && this.age >= this.minimum) {
      this.releasing = false;
      this.aim = this.lead = this.tongue = this.cut = this.rest = this.tap = this.roll = this.cran = 0;
      const low = this.player && this.motion[128]+this.motion[129] < 3500;
      this.tail = (low || this.inhale ? 520 : 240)*q;
      if (!this.inhale && (low || this.catchRequested)) {
        this.intakeLength = (low ? 412 : 150)*q;
        this.inhale = restFrames + this.intakeLength;
      }
      this.catchRequested = false;
    }
    // Support a high attack then let it settle. A gentler jet needs a
    // brief push under the tongue to start, particularly with cold air.
    const age = this.age/q, attack = this.player && this.aim<120 ? .50 : .18;
    const settle = this.accent || this.push ? Math.max(0,Math.min(1,(40-age)/24)) : 0;
    const lift = this.accent ? .28*settle :
      age < 90 ? attack*Math.exp(-age/18) : 0;
    // On a sustained note ask for a 64 ms descent, a brief dwell
    // and a 64 ms return. Only muscle commands change. Let the pad,
    // vent loading and pressure determine what the microphone hears.
    let flex = 0;
    if (this.player && this.vibrato && this.aim && this.breath && !this.releasing &&
        this.age >= 64*q && !(this.tongue || this.cut || this.tap || this.roll || this.cran)) {
      const x = Math.max(0,Math.min(1,this.pulse/(24*q),(55*q-this.pulse)/(24*q)));
      flex = x*x*(3-2*x);
      if (++this.pulse === 75*q) this.pulse = 0;
    } else this.pulse = 0;
    let effort = this.aim*this.breath*(1+lift)*(1+this.push*settle);
    if (flex && this.pad < 0) effort *= 1-.08*this.vibrato*flex;
    this.level += (effort-this.level)*(this.aim?this.rise:this.fall);
    let mask = this.age < this.lead ? 15 : this.mask;
    let stroke = this.strokes;
    if (this.age < this.lead) stroke = null;
    if (this.cran || this.cut || this.tap) {
      let bit, lift = true;
      if (this.cran) {
        // R1, R2, R3. Leave real returns to D between the cuts.
        const t = 62*q-this.cran;
        bit = t < 8*q ? 4 : t < 22*q ? 0 : t < 30*q ? 2 : t < 53*q ? 0 : 1;
        this.cran -= dt;
      } else if (this.ornament === "cran") {
        bit = this.cut ? 2 : 1;
      } else if (this.ornament === "pats") {
        // No closed finger to lift. Strike with L2 then L1.
        bit = this.cut ? 16 : 32;
        lift = false;
      } else if (stroke && this.shade) {
        bit = this.shade;
        lift = !!this.cut;
      } else if ((this.cut && mask !== 63) || mask === 0) {
        // Skip over the lowest seated finger on E, F sharp and A.
        bit = mask === 1 ? 4 : mask === 3 ? 8 : mask === 15 ? 32 : (mask+1)&~mask;
      } else {
        bit = 1 << (31-Math.clz32(mask));
        lift = false;
      }
      if (bit && stroke) {
        this.flick.set(stroke);
        this.flick[31-Math.clz32(bit)] = Number(lift);
        stroke = this.flick;
      } else if (bit) mask = lift ? mask | bit : mask & ~bit;
      if (this.cut) this.cut -= dt;
      if (this.tap) this.tap -= dt;
    }
    if (this.roll && (this.roll -= dt) === 0) this.tap = 9*q;
    const valve = this.tongue ? this.closure : 0;
    if (this.tongue) this.tongue -= dt;
    this.age += dt;
    if (!this.aim && this.tail) this.tail -= dt;
    if (this.player) {
      let effort = this.level;
      if (this.inhale) {
        const n = this.inhale--;
        const draw = Math.min(1,(this.intakeLength+1-n)/(24*q),n/(24*q));
        if (draw>0) effort = -1250*draw;
        if (this.motion[128]+this.motion[129] >= 4750 && n > 24*q)
          this.inhale = Math.max(0,Math.ceil(24*q*draw)-1);
      }
      // The shared posture changes every 12 audio samples. The other
      // 11 frames use the interpolated pressures and vent clearances.
      // Keep the muscle phase across buffers (128 isn't divisible by 12).
      if (this.phase++ !== 0) {
        if (this.phase === 12) this.phase = 0;
        return;
      }
      if (flex && this.pad >= 0 && stroke) {
        // Take up the free travel above the rim before shading it.
        const travel = .46*Math.min(1,5*this.vibrato)+.23*this.vibrato;
        this.flick.set(stroke);
        this.flick[this.pad] *= 1-travel*flex;
        stroke = this.flick;
      }
      const s = stroke;
      const valid = s
        ? this.player.body_gesture(s[0],s[1],s[2],s[3],s[4],s[5],effort,valve)
        : this.player.body_command(mask,effort,valve);
      if (!valid) throw Error("Unplayable gesture");
    } else {
      this.valve = valve;
      this.grip = mask;
    }
  }
  render() {
    if (!this.player) this.move(q);
    const ptr = this.device.device_step_block(this.player ? this.mask : this.grip,
      this.level,this.edge,this.player ? 0 : this.valve,0,this.turbulence);
    if (!ptr || this.view.buffer !== this.device.memory.buffer) throw Error("Air column stopped");
    this.offset = ptr / 4;
    this.available = q;
    if (this.poses) {
      // Preserve brief contacts even when the screen misses a paint.
      // The trace uses measured ports, never target fingerings.
      for (let i=0; i<16; i++) {
        const m=i*144, k=1336+11*(this.cursor/8+i), p=this.poses;
        this.packet[k]=p[m+134]; // actual inlet pressure
        this.packet[k+1]=p[m+83]; // tongue slot area
        for (let j=0; j<6; j++) this.packet[k+2+j]=p[m+143-j];
        let peak=0;
        for (let j=0; j<8; j++) peak=Math.max(peak,Math.abs(this.view[this.offset+8*i+j]));
        this.packet[k+8]=peak;
        this.packet[k+9]=p[m+86]; // tongue contact force
        this.packet[k+10]=p[m+96]; // intake
      }
    }
  }
  process(_,outputs) {
    if (this.ended) return false;
    const out = outputs[0][0];
    if (!out.length) return true;
    // The context clock sometimes advances while a callback is pending.
    // Do not consume a breath or an ornament for time we didn't integrate.
    if (typeof currentFrame === "number") this.frame = Math.max(this.frame,currentFrame);
    let j = 0;
    while (j < out.length) {
      if (!this.available) {
        // Skip whole silent quanta. If an onset falls inside one, step
        // through its quiet prefix too. Keep the callback grid aligned.
        if (this.skip || (!this.aim && !this.tail && (!this.pending.length || this.pending[0].frame >= this.frame+q))) {
          if (!this.skip) this.skip = q;
          const idle = Math.min(this.skip,out.length-j);
          this.skip -= idle;
          this.skipped = Math.min(96000,this.skipped+idle);
          this.frame += idle;
          out.fill(0,j,j+idle);
          j += idle;
          continue;
        }
        this.render();
      }
      const n = Math.min(out.length-j,this.available);
      for (let i=0; i<n; i++) {
        const p = this.view[this.offset+q-this.available+i];
        if (!(Math.abs(p)<this.fullScale)) throw Error("Pressure outside listening range");
        out[j+i] = p/this.fullScale;
        this.packet[this.cursor+i] = p;
      }
      this.available -= n;
      this.cursor += n;
      j += n;
      if (!this.available && (this.cursor === 1024 || (!this.aim && !this.tail))) {
        // Last simultaneous 6 kHz field and pose, at sample 120.
        for(let i=0; i<166; i++)this.packet[1024+i]=this.view[this.offset+q+15*166+i];
        if (this.player) this.packet.set(this.motion,1190);
        if (this.poses) {
          this.packet[1334]=this.cursor/8;
          this.packet[1335]=this.skipped/8;
          this.skipped=0;
        }
        if (this.cursor<1024) this.packet.fill(0,this.cursor,1024);
        this.port.postMessage(this.packet);
        this.cursor = 0;
      }
    }
    return true;
  }
}
registerProcessor("whistle-player",WhistlePlayer);
