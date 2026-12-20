// The player's module travels with the validated acoustic solver. Keep
// modules immutable and shareable, but give every take its own two heaps.
import chest from "../../../data/anatomy/human/airway.json" with {type:"json"};
export const poseWidth=144;

// Quasi-steady series throttles for the legacy fixed-slot player.
// The dynamic boundary instead reads the actual gas and taper from the card.
export function mouthPressure(head:number,areaMm2:number,slotMm2:number,rho:number){
  if(!(areaMm2>0 && head>0))return 0;
  const scale=Math.sqrt(slotMm2/(8*1.48));
  const length=.02455*scale,h=.00174*scale,w=.008*scale;
  const dh=2*w*h/(w+h),nu=1.655e-5;
  let u=Math.sqrt(2*head/(rho*1.25));
  const loss=.5*rho*(slotMm2/(.68*areaMm2))**2;
  for(let j=0;j<3;j++){
    const visc=12*rho*nu*length/(h*h)*(1+.044*Math.sqrt(u*dh*dh/(nu*length)));
    u=2*head/(visc+Math.sqrt(visc*visc+4*(loss+.625*rho)*head));
  }
  return Math.max(0,head-loss*u*u);
}

const companions=new WeakMap<WebAssembly.Module,WebAssembly.Module>();
type Exports=WebAssembly.Exports & {
  memory:WebAssembly.Memory;
  body_init:(...args:number[])=>number;
  body_pose:()=>number;
  body_command:(mask:number,effort:number,closure:number)=>number;
};

export function playerPort(device:WebAssembly.Module){
  let module=companions.get(device);
  if(!module){
    const sections=WebAssembly.Module.customSections(device,"wind-player");
    if(!sections.length)return;
    if(sections.length!==1)throw Error("Ambiguous player");
    module=new WebAssembly.Module(sections[0]!);
    companions.set(device,module);
  }
  const player=new WebAssembly.Instance(module,{}).exports as Exports;
  function fit(g:Float32Array,card:string,ambient:boolean){
    const location=card.match(/\(receiver :position \(([^)]+)\)/)?.[1]?.trim().split(/\s+/);
    const gas=card.match(ambient?/\(medium "exterior"([^)]+)\)/:/\(medium "interior-inlet"([^)]+)\)/)?.[1];
    if(location?.length!==3||!location.every(t=>t.endsWith("mm"))||!gas)throw Error("Missing gas or receiver");
    const [x,y,z]=location.map(t=>Number(t.slice(0,-2))*0.001);
    const distance=Math.hypot(x!+g[18]!+g[19]!/2,y!-g[25]!+g[26]!,z!);
    const density=Number(gas.match(/:density\s+(\S+)/)?.[1]);
    const nu=Number(gas.match(/:kinematic-viscosity\s+(\S+)/)?.[1]);
    const support=card.match(/^; support-kg-m (\S+) (\S+)$/m);
    const gravity=support?Number(support[1])*9.80665*Math.cos(24*Math.PI/180):0;
    const args=[g[10]!,g[8]!,distance,g[15]!,g[16]!,g[17]!,g[18]!,density,nu,
      ...Array.from({length:6},(_,i)=>[g[28+4*i]!,g[29+4*i]!]).flat(),
      chest.vital_capacity_m3,chest.initial_m3,chest.resting_m3,
      chest.compliance_m3_per_cmH2O/98.0665,chest.left_fraction,
      chest.left_resistance_Pa_s_m3,chest.right_resistance_Pa_s_m3,
      chest.diaphragm_fraction,chest.diaphragm_area_m2,
      chest.mandible_lever_m,chest.tongue_rest_gap_m,chest.tongue_width_m,chest.corner_width_m,
      gravity,support?Number(support[2]):0,-g[18]!-g[19]!/2];
    const at=player.body_init(...args);
    if(!at)throw Error("Unreachable grip, invalid windway or receiver");
    const rig=Array.from({length:10},(_,i)=>Array.from(new Float64Array(player.memory.buffer,at+120*i,15)));
    const pose=new Float32Array(player.memory.buffer,player.body_pose(),poseWidth*16);
    return {rig,pose,options:{module:module!,args}};
  }
  return {player,fit};
}
