import * as T from "three";

// Illustrated surface trim, always outside the acoustic domain. Put it on
// the whole instrument alone so the section stays true to the solid model.
export function finish(shell:T.Group,g:Float32Array){
  const scale=g[8]!/.2673,ro=g[10]!*1000,collar=1000*(g[27]!+g[13]!);
  const gold=new T.MeshStandardMaterial({color:0xffc56b,metalness:.92,roughness:.19});
  const patina=new T.MeshStandardMaterial({color:0x532910,metalness:.8,roughness:.32});
  const resin=new T.MeshStandardMaterial({color:0x074138,metalness:.09,roughness:.23});
  function stripe(x:number,r:number,thickness:number,m:T.Material){
    const band=new T.Mesh(new T.TorusGeometry(r,scale*thickness,12,96),m);
    band.rotation.y=Math.PI/2;band.position.x=x;shell.add(band);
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
    for(let k=0;k<181;k++){
      const a=2*Math.PI*k/180,r=ro+.026;
      points.push(new T.Vector3(collar+scale*(12+sign*2.6*Math.sin(6*a)),
        r*Math.cos(a),r*Math.sin(a)));
    }
    const curve=new T.CatmullRomCurve3(points,true);
    shell.add(new T.Mesh(new T.TubeGeometry(curve,288,scale*.094,8,true),patina));
  }
  // Highlight the drilled edge along the actual cylinder intersection.
  for(let i=0;i<6;i++){
    const x=1000*g[28+4*i]!,r=1000*g[29+4*i]!;
    const ring=new T.CatmullRomCurve3(Array.from({length:80},(_,k)=>{
      const a=2*Math.PI*k/80,z=r*Math.sin(a);
      return new T.Vector3(x+r*Math.cos(a),Math.sqrt(ro*ro-z*z),z);
    }),true);
    shell.add(new T.Mesh(new T.TubeGeometry(ring,96,.045*scale,8,true),gold));
  }
  stripe(g[8]!*1000-.04,ro-.035,.052,gold);
}
