import * as T from "three";

/** Refresh a moving surface with fixed, indexed triangles and packed
 * Float32 positions. As in the oboe blade, follow Three's index order
 * and round every face contribution into the same Float32 accumulator. */
export function packedNormals(g:T.BufferGeometry){
  const indices=g.getIndex()!.array,p=g.getAttribute("position").array;
  const normal=new T.BufferAttribute(new Float32Array(p.length),3).setUsage(T.DynamicDrawUsage);
  const n=normal.array;
  g.setAttribute("normal",normal);
  return ()=>{
    n.fill(0);
    for(let i=0;i<indices.length;i+=3){
      const a=3*indices[i]!,b=3*indices[i+1]!,c=3*indices[i+2]!;
      const cx=p[c]!-p[b]!,cy=p[c+1]!-p[b+1]!,cz=p[c+2]!-p[b+2]!;
      const ax=p[a]!-p[b]!,ay=p[a+1]!-p[b+1]!,az=p[a+2]!-p[b+2]!;
      const x=cy*az-cz*ay,y=cz*ax-cx*az,z=cx*ay-cy*ax;
      n[a]!+=x;n[a+1]!+=y;n[a+2]!+=z;
      n[b]!+=x;n[b+1]!+=y;n[b+2]!+=z;
      n[c]!+=x;n[c+1]!+=y;n[c+2]!+=z;
    }
    for(let i=0;i<n.length;i+=3){
      const x=n[i]!,y=n[i+1]!,z=n[i+2]!;
      const scale=1/(Math.sqrt(x*x+y*y+z*z)||1);
      n[i]=x*scale;n[i+1]=y*scale;n[i+2]=z*scale;
    }
    normal.needsUpdate=true;
  };
}
