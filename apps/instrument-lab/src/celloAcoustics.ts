/** Spatial interpolation and frequency analysis for tools/cello_fields.py.
 * No simulation state advances in the viewer. Time is always a probe index.
 */
type Shell = {
  rays:Float32Array[]; angles:number[]; plug:Float32Array; openings:number[][];
};
type Stroke = {gap:number; direct:Float32Array; disc:Float32Array};
type Probes = {rate:number; count:number; speed:number; positions:Float32Array[]; first?:number};
export type Air = Probes & (Stroke | Shell);

// PWR1 stores the mean watts over each 48-sample interval. One watt
// sustained for one millisecond contributes one millijoule of work.
export async function readPower(buffer:ArrayBuffer,take:ArrayBuffer,ms:number){
  const header=36;
  if(!Number.isSafeInteger(ms) || ms<=0 || buffer.byteLength!==header+16*ms ||
     new DataView(buffer).getUint32(0)!==0x50575231)throw new Error("Invalid bridge power");
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",take));
  const stored=new Uint8Array(buffer,4,32);
  if(digest.some((b,i)=>b!==stored[i]))throw new Error("Bridge power belongs to another performance");
  const watts=new Float32Array(buffer,header);
  // C G D A in the solver, D G C A in the scene. Prefix work makes
  // the result independent of frame rate, loop count and seek history.
  const work=[2,1,0,3].map(port=>{
    const row=new Float64Array(ms+1);
    for(let j=0;j<ms;j++)row[j+1]=row[j]!+watts[4*j+port]!;
    if(!Number.isFinite(row[ms]))throw new Error("Nonfinite bridge work");
    return row;
  });
  const sum=(end:number)=>work.reduce((total,row)=>total+row[end]!,0);
  return (at:number,windowMs:number)=>{
    const end=Math.min(ms,1+Math.floor(at/3));
    const traces=work.map(row=>Float32Array.from({length:144},(_,i)=>{
      const stop=end-143+i;
      if(stop<=0)return 0;
      const start=Math.max(0,stop-windowMs);
      return 1000*(row[stop]!-row[start]!)/(stop-start);
    }));
    const values=traces.map(row=>row.at(-1)!);
    return {traces,values,net:values.reduce((a,b)=>a+b,0),work:sum(end),total:sum(ms)};
  };
}

export type BridgePower=ReturnType<Awaited<ReturnType<typeof readPower>>>;

// RMS of linear stress b·F is sqrt(bᵀ E[FFᵀ] b). Retain cross terms:
// equal and opposite forces can cancel even when both strings are loud.
export function secondMoment(links:Float32Array[], start:number, n:number) {
  const size=links.length;
  const result=new Float64Array(size*size);
  for (let i=0;i<size;i++) for (let j=0;j<=i;j++) {
    const a=links[i]!, b=links[j]!;
    let sum=0;
    for (let k=start;k<start+n;k++) sum+=a[k]!*b[k]!;
    result[size*i+j]=result[size*j+i]=sum/n;
  }
  return result;
}

export function alongGrain(basis:Float32Array, offset:number, links:number[], moment?:Float64Array) {
  let total=0;
  const size=moment ? Math.sqrt(moment.length) : links.length;
  for (let i=0;i<size;i++) {
    const a=basis[offset+i]!;
    if (moment) {
      for (let j=0;j<size;j++) total+=a*basis[offset+j]!*moment[size*i+j]!;
    } else total-=a*links[i]!; // reaction on string -> force on bridge
  }
  return moment ? Math.sqrt(Math.max(0,total)) : total;
}

export type PlateModes = {
  sizes:number[]; hz:number[]; rate:number; count:number; shapes:Float32Array; codes:Int8Array;
};

export async function readModes(buffer:ArrayBuffer,take:ArrayBuffer,seconds:number):Promise<PlateModes>{
  const view=new DataView(buffer);
  const start=8+view.getUint32(4,true);
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,start-8)));
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",take));
  if(Array.from(digest,v=>v.toString(16).padStart(2,"0")).join("")!==meta.take)
    throw new Error("The plates belong to another performance");
  const {sizes,hz,rate,count}=meta;
  const nodes=sizes[0]+sizes[1];
  if(view.getUint32(0)!==0x504c5631 || start%4 || sizes.length!==2 ||
    sizes[0]!==3143 || sizes[1]!==3112 || hz.length!==16 ||
    !hz.every((f:number)=>f>0 && f<rate/2) || rate!==1500 || count!==Math.ceil(seconds*rate-1e-6) ||
    buffer.byteLength!==start+hz.length*(count+nodes*4))throw new Error("Invalid plate motion");
  const shapes=new Float32Array(buffer,start,nodes*hz.length);
  if(!shapes.every(Number.isFinite))throw new Error("Invalid shell projection");
  return {sizes,hz,rate,count,shapes,codes:new Int8Array(buffer,start+shapes.byteLength)};
}

// G3. Sum modal velocities before squaring. Opposite phase can cancel
// even where either mode by itself has a large antinode.
export function plateVelocity(m:PlateModes,time:number,rms:boolean,solo:number,out:Float32Array){
  const n=m.hz.length;
  const frames=rms ? Math.min(m.count,Math.round(m.rate*.024)) : 1;
  const start=Math.max(0,Math.min(m.count-frames,Math.round(time*m.rate)-Math.floor(frames/2)));
  const q=new Float64Array(frames*n);
  for(let i=0;i<q.length;i++){
    const code=m.codes[start*n+i]!;
    q[i]=code*Math.abs(code);
  }
  const first=solo<0?0:solo,end=solo<0?n:solo+1;
  for(let k=0;k<out.length;k++){
    let total=0;
    for(let i=0;i<frames;i++){
      let v=0;
      for(let j=first;j<end;j++)v+=m.shapes[k*n+j]!*q[i*n+j]!;
      total+=rms ? v*v : v;
    }
    out[k]=rms ? Math.sqrt(total/frames) : total;
  }
}

const fingerprints=new WeakMap<ArrayBuffer,Promise<ArrayBuffer>>();
export async function readAir(buffer:ArrayBuffer, take:ArrayBuffer, seconds:number, first=0):Promise<Air> {
  const view = new DataView(buffer);
  const size = view.getUint32(4,true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,size)));
  const {rate,count,gap,speed,scales} = meta;
  let hash=fingerprints.get(take);
  if(!hash){
    hash=crypto.subtle.digest("SHA-256",take);
    fingerprints.set(take,hash);
  }
  const digest = new Uint8Array(await hash);
  if (Array.from(digest, v=>v.toString(16).padStart(2,"0")).join("") !== meta.take)
    throw new Error("The air field belongs to another performance");
  const shell = view.getUint32(0)===0x41434633;
  if ((!shell && view.getUint32(0)!==0x41434632) || rate !== 12000 || count!==Math.round(seconds*rate) ||
      (meta.first ?? 0)!==first ||
      !(speed>300 && speed<360) || scales.length!==(shell ? 11 : 5) ||
      !scales.every((s:number)=>s>0 && Number.isFinite(s)) || buffer.byteLength!==8+size+count*(shell ? 7 : 5))
    throw new Error("Inconsistent acoustic probes");
  const codes = new Int8Array(buffer,8+size);
  function unpack(k:number) {
    const data = new Float32Array(shell && k<8 ? count/2 : count);
    for (let i=0;i<data.length;i++) {
      const row=shell ? (k<8 ? 14*i : 14*(i>>1)+3*(i&1)) : 5*i;
      const x = codes[row+k]!/127;
      data[i] = x*Math.abs(x)*scales[k];
    }
    return data;
  }
  if (shell) {
    const {angles,openings}=meta;
    if (count%2 || angles?.length!==7 || !angles.every((v:number,i:number)=>
        Number.isFinite(v) && (i===0 || v>angles[i-1])) || angles[0]>-74 || angles[6]<74 ||
        openings?.length!==2 || !openings.every((p:number[])=>p.length===4 && p.every(Number.isFinite) &&
          Math.abs(p[1]!)<.1 && p[3]!>0 && p[3]!<1))
      throw new Error("Inconsistent shell field");
    return {rate,count,speed,angles,openings,first,rays:[0,1,2,3,4,5,6].map(unpack),
      plug:unpack(7),positions:[8,9,10].map(unpack)};
  }
  if (!(gap>0 && gap<.1)) throw new Error("Inconsistent bridge spacing");
  return {rate,count,gap,speed,direct:unpack(0),disc:unpack(1),positions:[2,3,4].map(unpack)};
}

// The seven direct observations already include the different delays of
// thousands of moving surface points. Interpolate on the one-metre arc and
// extrapolate radially with spherical spreading. Near the wood this is
// illustrative. For isolated aperture flow use the two area centroids.
function shellGrid(air:Probes & Shell, radii:number[], angles:number[]) {
  const rate=air.rate/2;
  const output=new Float32Array(radii.length*angles.length);
  // Geometry and travel times persist across time slices. Keep channels
  // by index so the grid never pins a previous page of measured pressure.
  const taps=radii.flatMap(r=>angles.map(t=>{
    const degrees=Math.max(air.angles[0]!,Math.min(air.angles[6]!,t*180/Math.PI));
    const j=Math.max(1,air.angles.findIndex(a=>a>=degrees));
    const u=(degrees-air.angles[j-1]!)/(air.angles[j]!-air.angles[j-1]!);
    const direct=[{channel:j-1,delay:(r-1)*rate/air.speed,gain:(1-u)/r},
      {channel:j,delay:(r-1)*rate/air.speed,gain:u/r}];
    const holes=air.openings.map(p=>{
      const distance=Math.hypot(r*Math.sin(t)-p[0]!,r*Math.cos(t)+p[1]!,p[2]!);
      return {channel:7,delay:distance*rate/air.speed,gain:p[3]!/distance};
    });
    return {direct,holes};
  }));
  const geometry=(a:Probes & Shell)=>JSON.stringify([a.rate,a.speed,a.angles,a.openings]);
  const key=geometry(air);
  let channels=[...air.rays,air.plug];
  function sample(index:number,rms:boolean,isolated:boolean){
    for (let i=0;i<output.length;i++) {
      const paths=isolated ? taps[i]!.holes : taps[i]!.direct;
      let result=0;
      for (let j=0;j<(rms ? 6 : 1);j++) {
        let p=0;
        for (const path of paths) {
          const at=index/2-j-path.delay, k=Math.floor(at), f=at-k;
          const signal=channels[path.channel]!;
          p+=path.gain*((1-f)*(signal[k] ?? 0)+f*(signal[k+1] ?? 0));
        }
        result+=rms ? p*p : p;
      }
      output[i]=rms ? Math.sqrt(result/6) : result;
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
export function paths(air:Probes & Stroke, radius:number, angle:number) {
  const x=radius*Math.sin(angle), z=radius*Math.cos(angle);
  const terms = [{distance:radius, weight:1/radius}];
  const r=air.gap/2;
  for (let k=0;k<6;k++) {
    const phi=(k+.5)*Math.PI/3;
    const dx=r+r*Math.cos(phi)/Math.SQRT2, y=r*Math.sin(phi)/Math.SQRT2;
    for (const sign of [-1,1]) {
      const distance=Math.hypot(x-sign*dx,y,z);
      terms.push({distance,weight:sign/(6*distance)});
    }
  }
  return terms.map(({distance,weight})=>{
    const exact=distance*air.rate/air.speed;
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
  if ("rays" in air) return shellGrid(air,radii,angles);
  const n=radii.length*angles.length;
  const stride=13;
  const offsets=new Int16Array(n*stride);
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
    const width=rms ? 12 : 1;
    const {direct,disc}=air;
    for (let i=0,k=0;i<n;i++,k+=stride) {
      let result=0;
      for (let t=index;t>index-width;t--) {
        const p=t-offsets[k]!;
        let sum=rocking || p<0 ? 0 : direct[p]!*a[k]!+(direct[p-1] ?? 0)*b[k]!;
        for (let q=k+1;q<k+stride;q++) {
          const at=t-offsets[q]!;
          if (at>=0) sum+=disc[at]!*a[q]!+(disc[at-1] ?? 0)*b[q]!;
        }
        result+=rms ? sum*sum : sum;
      }
      field[i]=rms ? Math.sqrt(result/width) : result;
    }
    return field;
  };
}

export const fftSize=1024;
const windowWeights=Float64Array.from({length:fftSize},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/fftSize));
const cosine=windowWeights.map((_,i)=>Math.cos(-2*Math.PI*i/fftSize));
const sine=windowWeights.map((_,i)=>Math.sin(-2*Math.PI*i/fftSize));

// A centred 85.3 ms Hann window. Amplitudes in Pa, calibrated for
// a bin-centred sinusoid. The FFT is also used when paused or seeking.
export function spectrum(air:Air, index:number, listener:number) {
  const re=new Float64Array(fftSize), im=new Float64Array(fftSize);
  for (let i=0,j=0;i<fftSize;i++) {
    const at=index+i-fftSize/2;
    if (at>=0 && at<air.count) re[j]=windowWeights[i]!*air.positions[listener]![at]!;
    let mask=fftSize>>1;
    while (mask && j&mask) { j^=mask; mask>>=1; }
    j^=mask;
  }
  for (let step=2;step<=fftSize;step*=2) {
    for (let i=0;i<fftSize;i+=step) for (let k=0;k<step/2;k++) {
      const j=i+k, l=j+step/2, h=k*fftSize/step;
      const x=re[l]!*cosine[h]!-im[l]!*sine[h]!;
      const y=re[l]!*sine[h]!+im[l]!*cosine[h]!;
      re[l]=re[j]!-x; im[l]=im[j]!-y;
      re[j]=re[j]!+x; im[j]=im[j]!+y;
    }
  }
  const amps=new Float32Array(fftSize/2);
  for (let k=1;k<amps.length;k++) amps[k]=4/fftSize*Math.sqrt(re[k]!**2+im[k]!**2);
  return amps;
}

export function strongest(amps:Float32Array, rate:number) {
  let k=5;
  for (let j=k+1;j<=Math.floor(5000*fftSize/rate);j++) if (amps[j]!>amps[k]!) k=j;
  if (amps[k]!<.0001) return 0;
  const log=(j:number)=>Math.log(Math.max(1e-10,amps[j]!));
  const curve=2*log(k)-log(k-1)-log(k+1);
  const adjust=curve>0 ? Math.max(-.5,Math.min(.5,(log(k+1)-log(k-1))/(2*curve))) : 0;
  return (k+adjust)*rate/fftSize;
}
