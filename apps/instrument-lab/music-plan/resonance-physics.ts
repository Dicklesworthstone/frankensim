// Analytic reference experiments, in SI. These are primitive fixtures, not
// instrument predictions or a port of FrankenSim's coupled instrument solvers.
// Circular membrane: J_m(alpha_mn)=0, NIST DLMF 10.21 and 10.22.
// Rectangular plate: Kirchhoff–Love, all four edges simply supported;
// NASA SP-160, Vibration of Plates, https://ntrs.nasa.gov/citations/19700009156.
export type ResonatorKind = 'membrane' | 'string' | 'plate' | 'air';
export type ResonanceMode = {label:string;frequency:number;omega:number;mass:number;shape(u:number,v:number):number};
export type Resonator = {
  kind:ResonatorKind;name:string;description:string;dimensions:string;boundary:string;
  equation:string;owners:string;plan:string;quantity:'displacement'|'pressure';
  width:number;depth:number;impulse:number;gain:number;modes:ResonanceMode[];
};
const PI=Math.PI;
export function bessel(order:number,x:number):number {
  let term=1;
  for(let k=1;k<=order;k++)term*=x/(2*k);
  let sum=term;
  for(let k=1;k<45;k++){term*=-(x*x)/(4*k*(k+order));sum+=term;if(Math.abs(term)<1e-16)break;}
  return sum;
}
const roots = [
  [0,1,2.40482555769577],[1,1,3.83170597020751],[2,1,5.13562230184068],
  [0,2,5.52007811028631],[3,1,6.38016189592398],[1,2,7.01558666981562],
  [4,1,7.58834243450380],[2,2,8.41724414039986],[0,3,8.65372791291101],
  [3,2,9.76102312998167],[1,3,10.1734681350627],
] as const;
const mode=(label:string,frequency:number,mass:number,shape:ResonanceMode['shape']):ResonanceMode=>({label,frequency,omega:2*PI*frequency,mass,shape});

export function resonator(kind:ResonatorKind,size=1):Resonator {
  if(kind==='membrane'){
    const r=.1778*size,sigma=.25,tension=1200;
    const modes:ResonanceMode[]=[];
    for(const [m,n,a] of roots)for(let orientation=0;orientation<(m===0?1:2);orientation++){
      const mass=sigma*PI*r*r*bessel(m+1,a)**2*(m===0?1:.5);
      modes.push(mode(`${m},${n}${m?' '+(orientation?'b':'a'):''}`,a/(2*PI*r)*Math.sqrt(tension/sigma),mass,(u,v)=>{
        const radius=Math.hypot(u,v);if(radius>1+1e-9)return 0;
        return bessel(m,a*Math.min(1,radius))*(orientation?Math.sin(m*Math.atan2(v,u)):Math.cos(m*Math.atan2(v,u)));
      }));
    }
    return {kind,name:'A stretched membrane',description:'One touch can excite many different shapes. A strike at the centre cannot excite an angular mode with a node there.',dimensions:`Radius ${(r*1000).toFixed(1)} mm · tension 1200 N/m · surface mass 0.25 kg/m²`,boundary:'Circular, fixed rim · linear tension · no shell, cavity or radiation load',equation:'fₘₙ = αₘₙ / (2πR) · √(τ / σ)',owners:'fs-vkplate · fs-couple · fs-bem',plan:'M1.2-W8',quantity:'displacement',width:2*r,depth:2*r,impulse:2e-5,gain:2400,modes};
  }
  if(kind==='string'){
    const length=.65*size,tension=60,mu=.001;
    const modes=Array.from({length:18},(_,i)=>{const n=i+1;return mode(String(n),n/(2*length)*Math.sqrt(tension/mu),mu*length/2,(u)=>Math.sin(n*PI*(u+1)/2));});
    return {kind,name:'A stretched string',description:'The same string answers differently depending on where it is touched. Strike a node and that mode receives no energy.',dimensions:`Length ${(length*1000).toFixed(0)} mm · tension 60 N · linear mass 1 g/m`,boundary:'Pinned ends · ideal flexible string · no bending or bridge load',equation:'fₙ = n / (2L) · √(T / μ)',owners:'grand_piano → fs-string · fs-contact · fs-couple',plan:'M1.1-W6',quantity:'displacement',width:length,depth:.09,impulse:2e-5,gain:1000,modes};
  }
  if(kind==='plate'){
    const a=.5*size,b=.35*size,h=.0015,e=69e9,rho=2700,nu=.33,d=e*h**3/(12*(1-nu*nu));
    const modes:ResonanceMode[]=[];
    for(let m=1;m<=4;m++)for(let n=1;n<=4;n++)modes.push(mode(`${m},${n}`,PI/2*Math.sqrt(d/(rho*h))*((m/a)**2+(n/b)**2),rho*h*a*b/4,(u,v)=>Math.sin(m*PI*(u+1)/2)*Math.sin(n*PI*(v+1)/2)));
    modes.sort((x,y)=>x.frequency-y.frequency);
    return {kind,name:'A bending plate',description:'Bending waves are dispersive. Different shapes ring at frequencies that do not form the harmonic ladder of an ideal string.',dimensions:`${(a*1000).toFixed(0)} × ${(b*1000).toFixed(0)} × 1.5 mm · E 69 GPa · ρ 2700 kg/m³ · ν 0.33`,boundary:'Uniform aluminium reference · simply supported edges · linear thin-plate theory',equation:'fₘₙ = π/2 · √(D / ρh) · [(m/a)² + (n/b)²]',owners:'fs-plate · fs-solid · fs-material · fs-modal',plan:'M1.2-W1a',quantity:'displacement',width:a,depth:b,impulse:2e-4,gain:6000,modes};
  }
  const length=.57*size,radius=.009,rho=1.2,c=343,area=PI*radius*radius;
  const modes=Array.from({length:16},(_,i)=>{
    const n=i+1,f=(2*n-1)*c/(4*length),omega=2*PI*f;
    // Pressure coordinate. Compliance C and generalized mass C/omega² make
    // modal energy 1/2 C p² + 1/2 C/omega² p_dot², in joules.
    return mode(String(n),f,area*length/(2*rho*c*c*omega*omega),u=>Math.cos((2*n-1)*PI*(u+1)/4));
  });
  return {kind,name:'A column of air',description:'Compress a little air and the pressure returns. A closed end and an open end select an odd-harmonic series.',dimensions:`Length ${(length*1000).toFixed(0)} mm · radius 9 mm · c 343 m/s · ρ 1.2 kg/m³`,boundary:'Lossless-wall, 1D uniform duct · closed → pressure-release end · modal damping added',equation:'fₙ = (2n − 1)c / (4L)',owners:'fs-duct · fs-feec · fs-bem · fs-couple',plan:'M2.1-W1',quantity:'pressure',width:length,depth:2*radius,impulse:1e-9,gain:1,modes};
}

export function excite(fixture:Resonator,u:number,v:number):Float64Array {
  const pressure=fixture.quantity==='pressure';
  const factor=pressure?2*1.2*343**2*fixture.impulse/(PI*.009**2*fixture.width):fixture.impulse;
  return Float64Array.from(fixture.modes,m=>factor*m.shape(u,v)/(pressure?1:m.mass));
}
export function modalEnergy(fixture:Resonator,amplitudes:Float64Array):Float64Array {
  return Float64Array.from(fixture.modes,(m,i)=>.5*m.mass*amplitudes[i]!**2*(fixture.quantity==='pressure'?m.omega**2:1));
}
// Exact underdamped modal response. Q is an authored loss control, not an
// acquired instrument property. No integration step or fabricated dt is used.
export function evaluateModes(fixture:Resonator,amplitudes:Float64Array,time:number,q:number,positions:Float64Array,velocities:Float64Array,solo=-1):void {
  for(let i=0;i<fixture.modes.length;i++){
    if(solo>=0&&i!==solo){positions[i]=velocities[i]=0;continue;}
    const w=fixture.modes[i]!.omega,gamma=w/(2*q),wd=Math.sqrt(w*w-gamma*gamma),a=amplitudes[i]!,decay=Math.exp(-gamma*time),s=Math.sin(wd*time),c=Math.cos(wd*time);
    if(fixture.quantity==='pressure'){
      positions[i]=a*decay*(c+gamma/wd*s);velocities[i]=-a*w*w/wd*decay*s;
    }else {
      positions[i]=a/wd*decay*s;velocities[i]=a*decay*(c-gamma/wd*s);
    }
  }
}
export function pickup(fixture:Resonator,values:Float64Array):number {
  let sum=0;for(let i=0;i<fixture.modes.length;i++)sum+=values[i]!*fixture.modes[i]!.shape(.37,.23);return sum;
}

export function sonification(fixture:Resonator,amplitudes:Float64Array,q:number,sampleRate:number,solo=-1):Float32Array {
  const samples=new Float32Array(Math.ceil(sampleRate*1.8)),p=new Float64Array(fixture.modes.length),v=p.slice();
  // Truncate above 90% of Nyquist before sampling, rather than aliasing modes
  // into the audible response on devices with a lower audio sample rate.
  const audible=amplitudes.map((a,i)=>fixture.modes[i]!.frequency<sampleRate*.45?a:0);
  const weights=Float64Array.from(fixture.modes,m=>m.shape(.37,.23));
  let peak=0;
  for(let i=0;i<samples.length;i++){
    evaluateModes(fixture,audible,i/sampleRate,q,p,v,solo);
    const values=fixture.quantity==='pressure'?p:v;
    let value=0;for(let m=0;m<weights.length;m++)value+=values[m]!*weights[m]!;
    samples[i]=value;peak=Math.max(peak,Math.abs(value));
  }
  // Audification only: normalized internal pressure or point velocity. It is
  // not calibrated microphone pressure, nor a full instrument render.
  if(peak>1e-14)for(let i=0;i<samples.length;i++)samples[i]=samples[i]!/peak*.28*Math.min(1,i/(sampleRate*.006),(samples.length-1-i)/(sampleRate*.04));
  return samples;
}
