/** Analysis of uniformly spaced pressure measurements, independent of source.
 * The static explorer uses the same transform for its pressure maps.
 */
import { hann, realSpectrum } from "../../instrument-explorer/js/real-spectrum.js";
export { hann, realSpectrum };

/** Non-DC, one-sided peak Pa of each line. The periodic Hann has coherent
 * gain 1/2. The symmetric display keeps the conventional N denominator
 * (gain (N-1)/(2N)), so a steady line reads (N-1)/N of that calibration.
 * Return independent arrays so a scrolling view can retain past columns. */
export function pressureLines(size:number, bins:number, paPerUnit=1, symmetric=false) {
  if (!(bins <= size/2 && Number.isFinite(paPerUnit) && paPerUnit > 0)) {
    throw new RangeError("Invalid receiver range or sensitivity");
  }
  const transform=realSpectrum(hann(size,symmetric));
  const scale=4*paPerUnit/size;
  return (samples:Float32Array, start=0) => {
    const {re,im}=transform(samples,start,bins);
    const lines=new Float32Array(bins);
    for (let i=1;i<bins;i++) lines[i]=scale*Math.sqrt(re[i]!**2+im[i]!**2);
    return lines;
  };
}

/** Peak of a parabolic fit to log pressure using the two neighbouring bins. */
export function peakFrequency(amps:Float32Array, binHz:number, first:number, last:number, floorPa:number) {
  let k=Math.max(1,first);
  const end=Math.min(last,amps.length-2);
  if (k>end) return 0;
  for (let j=k+1;j<=end;j++) if (amps[j]!>amps[k]!) k=j;
  if (amps[k]!<floorPa) return 0;
  const log=(j:number)=>Math.log(Math.max(1e-10,amps[j]!));
  const curve=2*log(k)-log(k-1)-log(k+1);
  const adjust=curve>0 ? Math.max(-.5,Math.min(.5,(log(k+1)-log(k-1))/(2*curve))) : 0;
  return (k+adjust)*binHz;
}

/** Pressure in a uniform duct, rigid at x=0, pressure release at x=L.
 * Trapezoidal projection including both end points. Every cosine has
 * squared norm (points - 1)/2 on this grid. */
export function closedOpenModes(points:number, modes:number) {
  if (!Number.isInteger(points) || !Number.isInteger(modes) || modes<1 || modes>=points) {
    throw new RangeError("A duct mode needs distinct spatial samples");
  }
  const last=points-1;
  const shapes=Array.from({length:modes},(_,i)=>
    Float64Array.from({length:points},(_,j)=>Math.cos((2*i+1)*Math.PI*j/(2*last))));
  function project(p:Float32Array) {
    if (p.length!==points) throw new RangeError("Incomplete pressure profile");
    return shapes.map(shape=>{
      let sum=0;
      for(let j=0;j<points;j++) sum+=p[j]!*shape[j]!*(j===0 || j===last ? .5 : 1);
      return sum/(last/2);
    });
  }
  return {shapes, project};
}
