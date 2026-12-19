import * as T from "three";
import {mergeGeometries} from "three/addons/utils/BufferGeometryUtils.js";

// A square of turned stock, unwrapped at the outside circumference.
// Pair tangent normals with roughness at unit normal scale so FrankenThreeD
// can transfer subpixel normal variance into the roughness mip chain.
export function turnedMetal(){
  const size=512;
  const normals=new Uint8Array(4*size*size),finish=new Uint8Array(normals.length);
  for(let j=0;j<size;j++){
    const a=2*Math.PI*j/size;
    for(let i=0;i<size;i++){
      const u=2*Math.PI*i/size;
      const p=4*(i+size*j);
      // Fine transverse tool marks and much slower variations in polish.
      // Integral frequencies make both the seam and the axial repeats tile.
      const grain=Math.sin(131*u+.8*Math.sin(3*a))+.55*Math.cos(79*u-2*a);
      const slope=.006*grain+.003*Math.sin(29*u+3*a);
      const dull=.48+.13*Math.sin(5*u+2*a)+.042*grain+.08*Math.sin(11*a-3*u);
      normals[p]=Math.round(127.5*(1+slope));
      normals[p+1]=128;normals[p+2]=normals[p+3]=255;
      finish[p]=finish[p+2]=finish[p+3]=255;
      finish[p+1]=Math.round(255*(.46+.46*dull));
    }
  }
  function tile(data:Uint8Array<ArrayBuffer>){
    const map=new T.DataTexture(data,size,size);
    map.wrapS=map.wrapT=T.RepeatWrapping;
    map.generateMipmaps=true;
    map.minFilter=T.LinearMipmapLinearFilter;
    map.magFilter=T.LinearFilter;
    map.anisotropy=8;
    map.needsUpdate=true;
    return map;
  }
  return new T.MeshStandardMaterial({metalness:.955,roughness:.29,vertexColors:true,
    normalMap:tile(normals),roughnessMap:tile(finish)});
}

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
      const a=2*Math.PI*k/180,r=ro+scale*(.139+sign*.108*Math.cos(6*a));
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
      const r=ro+scale*(.113+.094*Math.cos(cycle));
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
