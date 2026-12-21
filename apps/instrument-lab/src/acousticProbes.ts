/** Acoustic observations in a polar section. Lengths in m, pressure in Pa,
 * propagation speed in m/s, receiver angles in radians. */
type AngularSurvey = {
  rays:Float32Array[]; angles:number[]; plug:Float32Array; openings:number[][];
  sampleStride?:number; radius?:number;
};
type PairedDisks = {gap:number; direct:Float32Array; disc:Float32Array};
type Probes = {rate:number; count:number; speed:number; positions:Float32Array[]; first?:number};
export type Air = Probes & (PairedDisks | AngularSurvey);

// Directions in the measured arc are degrees. Each ray includes flight time
// to that arc, so only propagate the difference in radius. Spherical spreading
// is a far-field approximation. The apertures share a volume-flow source,
// with records [x, depth behind centre, elevation, signed area fraction].
function shellGrid(air:Probes & AngularSurvey, radii:number[], angles:number[]) {
  const stride=air.sampleStride ?? 1, reference=air.radius ?? 1;
  const rate=air.rate/stride, width=Math.max(1,Math.round(.001*rate));
  if (!Number.isSafeInteger(stride) || stride<1 || !(reference>0 && Number.isFinite(reference)) ||
      air.angles.length<2 || air.rays.length!==air.angles.length ||
      air.angles.some((v,i)=>!Number.isFinite(v) || (i>0 && v<=air.angles[i-1]!)) ||
      air.openings.some(p=>p.length!==4 || !p.every(Number.isFinite))) {
    throw new RangeError("Invalid angular pressure survey");
  }
  const output=new Float32Array(radii.length*angles.length);
  // Geometry and travel times persist across time slices. Keep channels
  // by index so the grid never pins a previous page of measured pressure.
  const taps=radii.flatMap(r=>angles.map(t=>{
    const degrees=Math.max(air.angles[0]!,Math.min(air.angles.at(-1)!,t*180/Math.PI));
    const j=Math.max(1,air.angles.findIndex(a=>a>=degrees));
    const u=(degrees-air.angles[j-1]!)/(air.angles[j]!-air.angles[j-1]!);
    const delay=(r-reference)*rate/air.speed;
    const direct=[{channel:j-1,delay,gain:(1-u)*reference/r},
      {channel:j,delay,gain:u*reference/r}];
    const holes=air.openings.map(p=>{
      const distance=Math.hypot(r*Math.sin(t)-p[0]!,r*Math.cos(t)+p[1]!,p[2]!);
      if (!(distance>0)) throw new RangeError("Receiver coincides with an aperture");
      return {channel:air.rays.length,delay:distance*rate/air.speed,gain:p[3]!/distance};
    });
    return {direct,holes};
  }));
  const geometry=(a:Probes & AngularSurvey)=>JSON.stringify(
    [a.rate,a.speed,a.angles,a.openings,a.sampleStride ?? 1,a.radius ?? 1,a.rays.length]);
  const key=geometry(air);
  let channels=[...air.rays,air.plug];
  function sample(index:number,rms:boolean,isolated:boolean){
    for (let i=0;i<output.length;i++) {
      const paths=isolated ? taps[i]!.holes : taps[i]!.direct;
      let result=0;
      for (let j=0;j<(rms ? width : 1);j++) {
        let p=0;
        for (const path of paths) {
          const at=index/stride-j-path.delay, k=Math.floor(at), f=at-k;
          const signal=channels[path.channel]!;
          p+=path.gain*((1-f)*(signal[k] ?? 0)+f*(signal[k+1] ?? 0));
        }
        result+=rms ? p*p : p;
      }
      output[i]=rms ? Math.sqrt(result/width) : result;
    }
    return output;
  }
  return Object.assign(sample,{rebind(next:Air){
    if(!("rays" in next) || geometry(next)!==key)return false;
    channels=[...next.rays,next.plug];
    return true;
  }});
}

// One path from the compact source and six equal-weight area samples
// per circular patch. Opposite sides use mirrored samples so their
// antisymmetric pressure cancels exactly on the centre line.
const azimuths=6;
export function paths(air:Probes & PairedDisks, radius:number, angle:number) {
  const x=radius*Math.sin(angle), z=radius*Math.cos(angle);
  const terms = [{distance:radius, weight:1/radius}];
  const r=air.gap/2;
  for (let k=0;k<azimuths;k++) {
    const phi=(k+.5)*Math.PI/(azimuths/2);
    const dx=r+r*Math.cos(phi)/Math.SQRT2, y=r*Math.sin(phi)/Math.SQRT2;
    for (const sign of [-1,1]) {
      const distance=Math.hypot(x-sign*dx,y,z);
      terms.push({distance,weight:sign/(azimuths*distance)});
    }
  }
  return terms.map(({distance,weight})=>{
    const exact=distance*air.rate/air.speed;
    if (!(distance>0 && exact<0x80000000)) throw new RangeError("Invalid propagation distance");
    const delay=Math.floor(exact);
    return {delay,a:weight*(1-(exact-delay)),b:weight*(exact-delay)};
  });
}

// Cache two fractional-delay weights for every path through a polar grid.
// A signed snapshot uses one time sample. While listening use 1 ms RMS
// to keep rapid sign reversals from flashing across the screen.
type PressureGrid = ((index:number,rms:boolean,isolated:boolean)=>Float32Array) & {
  rebind?:(next:Air)=>boolean;
};
export function pressureGrid(air:Air, radii:number[], angles:number[]):PressureGrid {
  if (!(air.rate>0 && air.speed>0 && Number.isFinite(air.rate) && Number.isFinite(air.speed)) ||
      !angles.every(Number.isFinite) || radii.some(r=>!(r>0 && Number.isFinite(r)))) {
    throw new RangeError("Invalid propagation range, medium or sampling clock");
  }
  if ("rays" in air) return shellGrid(air,radii,angles);
  const n=radii.length*angles.length;
  const stride=1+2*azimuths;
  const offsets=new Int32Array(n*stride);
  const a=new Float32Array(n*stride), b=new Float32Array(n*stride);
  const field=new Float32Array(n);
  let j=0;
  for (const radius of radii) for (const angle of angles) {
    for (const tap of paths(air,radius,angle)) {
      offsets[j]=tap.delay;
      a[j]=tap.a;
      b[j++]=tap.b;
    }
  }
  return (index:number,rms:boolean,rocking:boolean) => {
    const width=rms ? Math.max(1,Math.round(.001*air.rate)) : 1;
    const {direct,disc}=air;
    for (let i=0,k=0;i<n;i++,k+=stride) {
      let result=0;
      for (let t=index;t>index-width;t--) {
        const p=t-offsets[k]!;
        let sum=rocking || p<0 ? 0 : (direct[p] ?? 0)*a[k]!+(direct[p-1] ?? 0)*b[k]!;
        for (let q=k+1;q<k+stride;q++) {
          const at=t-offsets[q]!;
          if (at>=0) sum+=(disc[at] ?? 0)*a[q]!+(disc[at-1] ?? 0)*b[q]!;
        }
        result+=rms ? sum*sum : sum;
      }
      field[i]=rms ? Math.sqrt(result/width) : result;
    }
    return field;
  };
}
