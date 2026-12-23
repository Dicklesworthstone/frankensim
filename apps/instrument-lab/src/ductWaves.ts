// The two waves that make up a steady sound in a duct: one running away from the source, one coming back. For any duct whose
// pressure is known at a row of places: an exhaust, a ventilation shaft, a horn.
//
// Two balances hold in a stretch of air. What enters it either leaves it or compresses it, so the flow U at every place follows
// from the flow at the first by adding up. And the difference of pressure across the stretch is what speeds that flow up and
// down, so every stretch tells the flow at the first place once more; the answers are averaged, each by how well its stretch can
// tell. At each place the pressure is then out + back, and the flow (out - back) S / (rho c): what two microphones in the duct
// would be used to find. Losses at the wall are left out of this reading.
export type Complex=readonly [re:number,im:number];
export type Air={density:number;speed:number};
export type Waves={out:Complex[];back:Complex[];flow:Complex[]};

/** Part `n` of one period sampled evenly: x(t) = sum of re(z exp(+2 pi i n t)), t in periods. */
export function harmonic(samples:ArrayLike<number>,n:number):Complex{
  const N=samples.length;let re=0,im=0;
  for(let j=0;j<N;j++){const a=2*Math.PI*n*j/N;re+=samples[j]!*Math.cos(a);im-=samples[j]!*Math.sin(a);}
  return[2*re/N,2*im/N];
}

/** `x` in m from the source, `area` in m2, `p` in Pa, `hz` the frequency; flow in m3/s, away from the source. Neighbouring places
 *  must be less than half a wavelength apart. */
export function splitWaves(x:readonly number[],area:readonly number[],p:readonly Complex[],hz:number,air:Air):Waves{
  const k=2*Math.PI*hz/air.speed,rc=air.density*air.speed,n=x.length,qr=[0],qi=[0];
  let ur=0,ui=0,sum=0;
  for(let i=1;i<n;i++){
    // The pressure and the flow between two places are those of a wave of this frequency through both.
    const half=k*(x[i]!-x[i-1]!)/2;
    if(half>=Math.PI/2)throw Error("Places are half a wavelength apart or more");
    const t=Math.tan(half),a=area[i-1]!,b=area[i]!,[ar,ai]=p[i-1]!,[br,bi]=p[i]!;
    qr.push(qr[i-1]!+t/rc*(a*ai+b*bi));qi.push(qi[i-1]!-t/rc*(a*ar+b*br));
    if(!half)continue;
    const z=rc*t/Math.sqrt(a*b),w=z*z;
    ur+=w*(-(bi-ai)/z-qr[i-1]!-qr[i]!)/2;ui+=w*((br-ar)/z-qi[i-1]!-qi[i]!)/2;sum+=w;
  }
  ur/=sum;ui/=sum;
  const out:Complex[]=[],back:Complex[]=[],flow:Complex[]=[];
  for(let i=0;i<n;i++){
    const z=rc/area[i]!,[pr,pi]=p[i]!,r=ur+qr[i]!,m=ui+qi[i]!;
    out.push([(pr+z*r)/2,(pi+z*m)/2]);back.push([(pr-z*r)/2,(pi-z*m)/2]);flow.push([r,m]);
  }
  return{out,back,flow};
}
export const size=([re,im]:Complex)=>Math.hypot(re,im);
/** The value of a part at a moment of its period, 0 to 1. */
export const at=([re,im]:Complex,n:number,phase:number)=>re*Math.cos(2*Math.PI*n*phase)-im*Math.sin(2*Math.PI*n*phase);
