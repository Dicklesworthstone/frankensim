import * as T from "three";
import {mergeGeometries} from "three/addons/utils/BufferGeometryUtils.js";

// Illustrated surface trim, always outside the acoustic domain. Put it on
// the whole instrument alone so the section stays true to the solid model.
export function finish(shell:T.Group,g:Float32Array){
  const scale=g[8]!/.2673,ro=g[10]!*1000,collar=1000*(g[27]!+g[13]!);
  const gold=new T.MeshStandardMaterial({color:0xffc56b,metalness:.92,roughness:.19});
  const patina=new T.MeshStandardMaterial({color:0x532910,metalness:.8,roughness:.32});
  const resin=new T.MeshStandardMaterial({color:0x074138,metalness:.09,roughness:.23});
  // Bake the rigid ornaments into three draws, with no tessellation loss.
  const detail=new Map<T.Material,T.BufferGeometry[]>([[gold,[]],[patina,[]],[resin,[]]]);
  function stripe(x:number,r:number,thickness:number,m:T.Material){
    const band=new T.TorusGeometry(r,scale*thickness,16,192);
    detail.get(m)!.push(band.rotateY(Math.PI/2).translate(x,0,0));
  }
  for(const dx of [1.45,6.2,9.7])stripe(collar-dx*scale,8.5*scale,.16,resin);
  for(const dx of [3.1,4.35])stripe(collar-dx*scale,8.51*scale,.17,gold);
  for(const base of [collar+3*scale,g[8]!*1000-4.8*scale]){
    stripe(base,ro,.09,patina);
    stripe(base+.52*scale,ro,.12,gold);
    stripe(base+1.43*scale,ro,.09,patina);
  }
  // Two interlaced fine lines in the finish around the upper tube.
  for(const sign of [-1,1]){
    const points=[];
    for(let k=0;k<180;k++){
      const a=2*Math.PI*k/180,r=ro+scale*(.052+sign*.046*Math.cos(6*a));
      points.push(new T.Vector3(collar+scale*(12+sign*2.6*Math.sin(6*a)),
        r*Math.cos(a),r*Math.sin(a)));
    }
    const curve=new T.CatmullRomCurve3(points,true);
    detail.get(patina)!.push(new T.TubeGeometry(curve,432,scale*.094,12,true));
  }
  // A continuous woven border. Small alternating offsets change which
  // strand lies over its neighbour at each crossing.
  for(const x of [19,42])for(const phase of [0,Math.PI]){
    const points=Array.from({length:240},(_,k)=>{
      const angle=k*Math.PI/120,cycle=angle*9+phase;
      const r=ro+scale*(.08+.062*Math.cos(cycle));
      return new T.Vector3(collar+scale*(x+1.1*Math.sin(cycle)),
        r*Math.cos(angle),r*Math.sin(angle));
    });
    const curve=new T.CatmullRomCurve3(points,true);
    detail.get(patina)!.push(new T.TubeGeometry(curve,432,scale*.079,12,true));
  }
  for(const x of [21,39.9])stripe(collar+x*scale,ro,.055,patina);
  stripe(g[8]!*1000-.04*scale,ro-.035*scale,.052,gold);
  for(const [paint,parts] of detail)shell.add(new T.Mesh(mergeGeometries(parts),paint));
  return (alloy:boolean)=>{
    gold.color.setHex(alloy?0xffdf81:0xffc56b);
    patina.color.setHex(alloy?0x986115:0x532910);
    resin.color.setHex(alloy?0xda992b:0x074138);
    resin.metalness=alloy?.97:.09;
  };
}
