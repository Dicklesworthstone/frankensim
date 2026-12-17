// The archive is channel-major, signed little-endian PCM scaled in pascals.
// It contains 31 explicit loaded-board pressure contributions and one residual
// group. These are microphone signals, never soundboard displacement shapes.
export type PressureMeta = {
  sample_rate:number; frames:number; channels:number; scales_pa:number[];
  frequency_hz:(number|null)[]; mode_index:number[]; total_modes:number;
};
export function decodePressure(meta:PressureMeta,bytes:ArrayBuffer):Float32Array[] {
  if(bytes.byteLength!==meta.frames*meta.channels*2||meta.scales_pa.length!==meta.channels)throw new RangeError('Pressure archive shape');
  const view=new DataView(bytes);
  return Array.from({length:meta.channels},(_,channel)=>Float32Array.from({length:meta.frames},(_,frame)=>
    view.getInt16((channel*meta.frames+frame)*2,true)*meta.scales_pa[channel]!/32767));
}
export function pressureMix(channels:Float32Array[],selected:number,blend:number):Float32Array {
  const out=new Float32Array(channels[0]!.length);
  for(let f=0;f<out.length;f++){
    let sum=0;for(let c=0;c<channels.length;c++)sum+=channels[c]![f]!*(c===selected?1:blend);
    out[f]=sum;
  }
  return out;
}
export function pressureRms(values:Float32Array):number {
  let squares=0;for(const value of values)squares+=value*value;return Math.sqrt(squares/values.length);
}
export function fixedPressureGain(channels:Float32Array[]):number {
  // A single gain for every mixture. The triangle-inequality envelope covers
  // any subset or convex blend without a limiter or per-selection normalization.
  let bound=0;
  for(let f=0;f<channels[0]!.length;f++){
    let sum=0;for(const channel of channels)sum+=Math.abs(channel[f]!);bound=Math.max(bound,sum);
  }
  return bound>0?.4/bound:0;
}
