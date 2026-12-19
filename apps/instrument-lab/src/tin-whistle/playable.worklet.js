// A single continuous fsim device, including through legato and release.
// Commands change the fingers and respiratory effort, never the oscillator.
class WhistlePlayer extends AudioWorkletProcessor {
  constructor({processorOptions: {module, card, edge, turbulence, fullScale}}) {
    super();
    if (sampleRate !== 48000) throw Error("This device requires 48 kHz");
    const d = this.device = new WebAssembly.Instance(module, {}).exports;
    const ptr = d.device_alloc(card.length);
    new Uint8Array(d.memory.buffer, ptr, card.length).set(card);
    const base = d.device_load_fsim(card.length, 0);
    if (!base || ![2,48000,128,8,166,110,24,6].every((x,i) =>
      new Float32Array(d.memory.buffer,base,8)[i] === x)) throw Error("Wrong whistle ABI");

    this.edge = edge;
    this.turbulence = turbulence;
    this.fullScale = fullScale;
    this.view = new Float32Array(d.memory.buffer);
    this.packet = new Float32Array(1024+166);
    this.cursor = 0;
    this.mask = 0;
    this.breath = 1;
    this.level = 0;
    this.minimum = 0;
    this.releasing = false;
    this.accent = false;
    this.lead = 0;
    this.aim = 0;
    this.age = 0;
    this.tail = 0;
    this.tongue = 0;
    this.cut = 0;
    this.ended = false;
    this.port.onmessage = ({data}) => {
      if (data.type === "end") { this.ended = true; return; }
      if (data.type === "breath") {
        if (data.value >= .8 && data.value <= 1.2) this.breath = data.value;
      } else if (data.type === "off") {
        // A tap may arrive and finish before the audio thread wakes up.
        // Let the fingers and jet speak once. Another key always wins.
        if (this.aim) this.releasing = true;
      } else if (data.type === "tongue" && this.aim) {
        this.tongue = 7;
      } else if (data.type === "cut" && this.aim) {
        this.cut = 9;
      } else if (data.type === "on") {
        const i = data.index;
        if (!Number.isInteger(i) || i < 0 || i >= d.device_preset_count()) return;
        const attack = !this.aim || this.releasing;
        this.mask = d.device_preset_mask(i);
        this.aim = d.device_preset_drive(i);
        this.age = 0;
        this.cut = 0;
        this.accent = attack && this.aim >= 1000;
        this.lead = this.accent && this.mask===31 ? 21 : 0;
        this.tongue = !attack ? 0 : this.accent ? 7 : 3;
        this.minimum = this.lead ? 34 : 24;
        this.releasing = false;
      }
    };
  }
  process(_,outputs) {
    if (this.ended) return false;
    const out = outputs[0][0];
    if (out.length !== 128) throw Error("Unexpected render quantum");
    if (!this.aim && this.tail === 0) return true;
    if (this.releasing && this.age >= this.minimum) {
      this.releasing = false;
      this.aim = this.lead = this.tongue = this.cut = 0;
      this.tail = 240;
    }
    // About 8 ms for the player to build pressure. Support a high attack
    // then let it settle. The valve, jet and column keep their own state.
    const lift = this.accent ? .28*Math.max(0,Math.min(1,(40-this.age)/24)) :
      this.age < 90 ? .18*Math.exp(-this.age/18) : 0;
    this.level += (this.aim*this.breath*(1+lift)-this.level)*(1-Math.exp(-1/3));
    // The jig player's high B also starts with the A fingering.
    // Lift only after the higher mode starts, never seed the oscillation.
    let mask = this.age<this.lead ? this.mask>>1 : this.mask;
    if (this.cut) {
      // Lift the next closed finger. At the top of the scale strike instead.
      // Vented D has just the hole nearest the head open. Close that vent.
      mask = mask === 32 ? 0 : mask >= 31 ? mask & ~8 : mask | (mask+1);
      this.cut--;
    }
    const valve = this.tongue ? (this.accent ? 1 : .9) : 0;
    if (this.tongue) this.tongue--;
    this.age++;
    const ptr = this.device.device_step_block(mask,this.level,this.edge,valve,0,this.turbulence);
    if (!ptr || this.view.buffer !== this.device.memory.buffer) throw Error("Air column stopped");
    const offset = ptr / 4;
    for (let i=0; i<128; i++) {
      const p = this.view[offset+i];
      if (!(Math.abs(p)<this.fullScale)) throw Error("Pressure outside listening range");
      out[i] = p/this.fullScale;
      this.packet[this.cursor+i] = p;
    }
    this.cursor += 128;
    if (!this.aim) this.tail--;
    if (this.cursor === 1024 || (!this.aim && !this.tail)) {
      // Copy the last simultaneous 6 kHz field, not a reconstruction
      // from the audible waveform. postMessage clones this reusable array.
      for (let i=0; i<166; i++) this.packet[1024+i] = this.view[offset+128+15*166+i];
      if (this.cursor<1024) this.packet.fill(0,this.cursor,1024);
      this.port.postMessage(this.packet);
      this.cursor = 0;
    }
    return true;
  }
}
registerProcessor("whistle-player",WhistlePlayer);
