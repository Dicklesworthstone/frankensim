// Material cards, drill locations and jacket dimensions of the specimen.
import {readFileSync} from "node:fs";
import {headField} from "../src/tin-whistle/head.mjs";
import {drilledTube,symmetricSolid,sleevedTube,effectiveModulus} from "./concentric-wall.mjs";
export {strain,jacket} from "./concentric-wall.mjs";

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

// The decorative polish has no volume. Inventory dimensions are mm.
export function inventory(card,g,spacing=.125){
  if(!Number.isFinite(spacing)||spacing<=0)throw Error("Invalid voxel spacing");
  const a=g[9]*1e3,b=g[10]*1e3,c=(g[9]+g[21])*1e3;
  const x0=g[27]*1e3,collar=(g[27]+g[13])*1e3,L=g[8]*1e3;
  const drills=Array.from({length:6},(_,i)=>[g[28+4*i]*1e3,g[29+4*i]*1e3]);
  const tube=drilledTube(a,b,x0,L,drills);
  const head=symmetricSolid(headField(card),collar-g[14]*1e3,collar,c,spacing);
  return {tube:tube.volume,tubeX:tube.x,head:head.volume,headX:head.x};
}

export function assembly(g,vol,aurum){
  const tube=stock(aurum?"gold":"brass"),head=aurum?tube:stock("polymer");
  const [L,a,b]=g.slice(8,11),c=a+g[21],headLength=g[27],joint=g[13];
  const wall=sleevedTube(tube,head,a,b,c,L,headLength,joint);
  const tubeG=vol.tube*tube.rho*1e-6,headG=vol.head*head.rho*1e-6;
  return {aurum,head,tube,vol,tubeG,headG,grams:tubeG+headG,
    balance:(tubeG*vol.tubeX+headG*vol.headX)/(tubeG+headG),
    ...wall};
}

// Integrate pressure storage per unit bore volume. dV/V = dp/K + dA/A.
// The wall contributes only to the inside. Keep the same gas, viscosity,
// exterior speed, listener and driving history for both material choices.
export function loadWall(text,area,dry,load){
  if(!(area>=0&&area<1e-6))throw Error("Unphysical wall");
  const exterior=text.match(/\(medium "exterior"([^()]+)\)/)?.[1];
  let count=0;
  const card=text.replace(/\(medium "(interior-inlet|interior-outlet)"([^()]+)\)/g,(_,name,attrs)=>{
    const gas=dry?exterior:attrs;
    if(!gas)throw Error("Missing air card");
    const next=gas.replace(/:bulk-modulus ([\d.]+)Pa/,(_,k)=>{
      count++;
      return ":bulk-modulus "+effectiveModulus(Number(k),area).toFixed(10)+"Pa";
    });
    return '(medium "'+name+'"'+next+')';
  });
  if(count!==2)throw Error("Expected two inside media");
  // Player-side data in SI. Keep it alongside the geometry on round trip
  // without changing the stock acoustic device's input grammar.
  return load?`; support-kg-m ${load.grams/1000} ${load.balance/1000}\n`+card:card;
}
