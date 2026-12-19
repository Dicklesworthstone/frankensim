// Slow, open-ended axisymmetric wall response. Plane stress with a free
// exterior. Pressures are relative to ambient. Solve both thick cylinders
// at their common radius before homogenising the small area compliance.
import {readFileSync} from "node:fs";
import {headField} from "../src/tin-whistle/head.mjs";

const cards={
  gold:["gold-14k-px0314","young_modulus","poisson_ratio"],
  brass:["brass-cartridge-c26000-mil-hdbk-698a","young_modulus","poisson_ratio_derived"],
  polymer:["iplex-pvc-u-pipe-engineering-reference","tensile_modulus","poisson_ratio"]
};
export function stock(kind){
  const [card,E,nu]=cards[kind];
  const path=new URL("../../../data/matdb/seed-v1/"+card+"/properties.tsv",import.meta.url);
  const rows=readFileSync(path,"utf8").split("\n").map(s=>s.split("\t"));
  function get(field,units){
    const matches=rows.filter(a=>a[0]==="scalar"&&a[3]===field);
    if(matches.length!==1)throw Error("Missing material constant "+field);
    const [,,,,v,u]=matches[0],x=Number(v)*units[u];
    if(!Number.isFinite(x)||!(x>0))throw Error("Invalid "+card+" "+field);
    return x;
  }
  return {card,rho:get("density",{"kg/m^3":1,"kg/m3":1}),
    E:get(E,{Pa:1,MPa:1e6}),nu:get(nu,{"1":1}),
    proof:kind==="gold"?get("yield_strength_cold_worked",{Pa:1}):null};
}

// Lamé stress field: radial stress A-B/r² and hoop stress A+B/r².
// Plane stress gives u(r)/r = (hoop - nu*radial)/E.
export function strain({E,nu},a,b,inside,outside,r){
  if(!(E>0&&nu> -1&&nu<.5&&a>0&&b>a&&r>=a&&r<=b))throw Error("Invalid cylinder");
  const den=b*b-a*a;
  const A=(a*a*inside-b*b*outside)/den,B=(inside-outside)*a*a*b*b/den;
  return ((1-nu)*A+(1+nu)*B/(r*r))/E;
}
export function jacket(inner,outer,a,b,c){
  const p=strain(inner,a,b,1,0,b)/(strain(outer,b,c,1,0,b)-strain(inner,a,b,0,1,b));
  if(!(p>0&&p<1))throw Error("Non-compressive socket contact");
  return {p,area:2*strain(inner,a,b,1,p,a)};
}

// The decorative polish has no volume. Integrate the head directly on
// the signed solid. For each drill integrate its curved wall intersection
// by horizontal chords, retaining the axial first moment.
export function inventory(card,g,spacing=.125){
  if(!Number.isFinite(spacing)||spacing<=0)throw Error("Invalid voxel spacing");
  const a=g[9]*1e3,b=g[10]*1e3,c=(g[9]+g[21])*1e3;
  const x0=g[27]*1e3,collar=(g[27]+g[13])*1e3,L=g[8]*1e3;
  let tube=Math.PI*(b*b-a*a)*(L-x0),tubeMoment=tube*(L+x0)/2;
  for(let i=0;i<6;i++){
    const r=g[29+4*i]*1e3;
    if(!(r>0&&r<a))throw Error("Unsupported chimney");
    let hole=0;
    for(let j=0;j<1024;j++){
      const z=r*(j+.5)/1024;
      hole+=4*r/1024*Math.sqrt(r*r-z*z)*(Math.sqrt(b*b-z*z)-Math.sqrt(a*a-z*z));
    }
    tube-=hole;tubeMoment-=hole*g[28+4*i]*1e3;
  }
  const sdf=headField(card);
  let head=0,headMoment=0;
  const start=collar-g[14]*1e3;
  // Symmetry in z. Account for partially occupied boundary voxels.
  for(let x=start-spacing/2;x<collar+spacing;x+=spacing){
    let count=0;
    for(let z=spacing/2;z<c+spacing;z+=spacing)
      for(let y=-c-spacing/2;y<c+spacing;y+=spacing)
        count+=Math.min(1,Math.max(0,.5-sdf(x,y,z)/spacing));
    const volume=count*2*spacing**3;
    head+=volume;headMoment+=x*volume;
  }
  return {tube,tubeX:tubeMoment/tube,head,headX:headMoment/head};
}

export function assembly(g,vol,aurum){
  const tube=stock(aurum?"gold":"brass"),head=aurum?tube:stock("polymer");
  const [L,a,b]=g.slice(8,11),c=a+g[21],headLength=g[27],joint=g[13];
  const free=2*strain(tube,a,b,1,0,a),nose=2*strain(head,a,c,1,0,a);
  const socket=jacket(tube,head,a,b,c);
  const area=(nose*headLength+socket.area*joint+free*(L-headLength-joint))/L;
  const tubeG=vol.tube*tube.rho*1e-6,headG=vol.head*head.rho*1e-6;
  // Thin-ring radial mode scale, to gauge the quasi-static approximation.
  const ringHz=Math.sqrt(tube.E/tube.rho)/(Math.PI*(a+b));
  const hoopRatio=(b*b+a*a)/(b*b-a*a);
  return {aurum,head,tube,vol,tubeG,headG,grams:tubeG+headG,
    balance:(tubeG*vol.tubeX+headG*vol.headX)/(tubeG+headG),
    free,nose,socket,area,ringHz,hoopRatio};
}

// Integrate pressure storage per unit bore volume. dV/V = dp/K + dA/A.
// The wall contributes only to the inside. Keep the same gas, viscosity,
// exterior speed, listener and driving history for both material choices.
export function loadWall(text,area,dry){
  if(!(area>=0&&area<1e-6))throw Error("Unphysical wall");
  const exterior=text.match(/\(medium "exterior"([^()]+)\)/)?.[1];
  let count=0;
  const card=text.replace(/\(medium "(interior-inlet|interior-outlet)"([^()]+)\)/g,(_,name,attrs)=>{
    const gas=dry?exterior:attrs;
    if(!gas)throw Error("Missing air card");
    const next=gas.replace(/:bulk-modulus ([\d.]+)Pa/,(_,k)=>{
      count++;
      return ":bulk-modulus "+(Number(k)/(1+area*Number(k))).toFixed(10)+"Pa";
    });
    return '(medium "'+name+'"'+next+')';
  });
  if(count!==2)throw Error("Expected two inside media");
  return card;
}
