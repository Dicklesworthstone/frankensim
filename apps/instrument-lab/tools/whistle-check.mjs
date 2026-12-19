import {createHash} from "node:crypto";

export function assertIdentity(expected,src,solver){
  const {id,edition,scale,rate,steps,card,commands,rays,pair}=src;
  const identity={id,edition,scale,rate,steps,card,commands,solver,rays,pair,wall:src.wall};
  if(id!==expected||rate!==48000||solver!==src.solver||!Number.isInteger(steps)||steps<1||
    rays.length!==17||pair.length!==2||src.key!==createHash("sha256").update(JSON.stringify(identity)).digest("hex"))
    throw Error("Wrong instrument, clock or device");
}

// Work is the signed local force times plug velocity, averaged over the
// sixteen sampled states of one packet. There is no claim of energy closure
// at the substep rate. The sixth term is drag, not net work.
export function validatePage({a,first,live,mic,rms,g,stats,dry}){
  const packets=Math.min(375,live.length/166-first);
  if(a.length!==packets*16*166 || packets<1 || !a.every(Number.isFinite))
    throw Error("Invalid probe page");
  const [nu,rho]=dry?[1.511e-5,1.204]:[1.655e-5,1.132];
  const area=g[19]*g[20],drag=4*nu*rho*(g[21]+.43*Math.sqrt(area))/(area/Math.PI);
  for(let t=0;t<packets;t++){
    const index=first+t;
    const base=t*16*166;
    for(let j=0;j<166;j++)if(live[index*166+j]!==a[base+j])throw Error("Live probe mismatch");
    for(let j=0;j<111;j++){
      let s=0;
      for(let k=0;k<16;k++)s+=a[base+k*166+16+j]**2;
      if(rms[index*111+j]!==Math.fround(Math.sqrt(s/16)))throw Error("Pressure envelope mismatch");
    }
    const powers=[0,0,0,0,0,0];
    for(let k=0;k<16;k++){
      const row=base+k*166;
      if(a[row+164]!==mic[index*128+k*8]||a[row+7]!==a[row+151])throw Error("Unsynchronised probe");
      const q=a[row+6],u=q/area;
      if(q*a[row+11]>0)throw Error("Vortex supplied work");
      let sum=0;
      for(let j=0;j<6;j++){
        const force=j===5?-drag*q:a[row+9+j];
        powers[j]+=force*u/16;
        sum+=force;
        const open=a[row+152+j];
        if(open<0||open>1||(!open && a[row+158+j]!==0))throw Error("Bad valve");
      }
      if(!(Math.abs(sum-a[row+14])<5e-9))throw Error("Unbalanced window forces");
    }
    stats.set(powers,index*6);
  }
}
