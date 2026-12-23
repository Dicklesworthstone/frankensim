// Smooth shading for a mesh whose faces do not share vertices, or share them only within one part. Faces that meet at a
// point are shaded as one surface where they turn by less than `crease` radians, so a cut face keeps its sharp edge.
// The grouping is found once, from the positions at the first call. The returned function shades the mesh again after it moved.
import * as T from "three";

/** three.js's own sum of a mesh's smooth normals, on the arrays themselves: the same numbers, several times sooner, for a surface that moves in
 * every picture. The geometry keeps it as its `computeVertexNormals`. A geometry of another make is left as it is. */
export function quickNormals(g:T.BufferGeometry){
  if(!g.getAttribute("normal"))g.computeVertexNormals();
  const position=g.getAttribute("position"),normal=g.getAttribute("normal"),index=g.index?.array;
  const packed=(q:unknown):q is T.BufferAttribute&{array:Float32Array}=>q instanceof T.BufferAttribute&&q.array instanceof Float32Array&&q.itemSize===3;
  if(!index||!packed(position)||!packed(normal))return;
  g.computeVertexNormals=()=>{
    const p=position.array,n=normal.array;n.fill(0);
    for(let i=0;i<index.length;i+=3){
      const a=3*index[i]!,b=3*index[i+1]!,c=3*index[i+2]!,X=p[b]!,Y=p[b+1]!,Z=p[b+2]!;
      const x=p[c]!-X,y=p[c+1]!-Y,z=p[c+2]!-Z,u=p[a]!-X,v=p[a+1]!-Y,w=p[a+2]!-Z,q=y*w-z*v,r=z*u-x*w,s=x*v-y*u;
      n[a]=n[a]!+q;n[a+1]=n[a+1]!+r;n[a+2]=n[a+2]!+s;n[b]=n[b]!+q;n[b+1]=n[b+1]!+r;n[b+2]=n[b+2]!+s;n[c]=n[c]!+q;n[c+1]=n[c+1]!+r;n[c+2]=n[c+2]!+s;
    }
    for(let i=0;i<n.length;i+=3){
      const x=n[i]!,y=n[i+1]!,z=n[i+2]!,l=1/(Math.sqrt(x*x+y*y+z*z)||1);n[i]=x*l;n[i+1]=y*l;n[i+2]=z*l;
    }
    normal.needsUpdate=true;
  };
}

export function softNormals(g:T.BufferGeometry,crease=.9){
  const position=g.getAttribute("position") as T.BufferAttribute,index=g.index,n=index?.count??position.count,corner=(i:number)=>index?index.getX(i):i;
  // Corners at the same place, 1/1000 of a unit apart at most.
  const places=new Map<string,number[]>();
  for(let i=0;i<n;i++){
    const a=corner(i),key=[position.getX(a),position.getY(a),position.getZ(a)].map(x=>Math.round(1000*x)).join();
    const at=places.get(key);if(at)at.push(i);else places.set(key,[i]);
  }
  const rings=[...places.values()],normal=new Float32Array(3*position.count),face=new Float32Array(n),area=new Float32Array(n/3),limit=Math.cos(crease);
  const attribute=new T.BufferAttribute(normal,3);attribute.setUsage(T.DynamicDrawUsage);g.setAttribute("normal",attribute);
  const a=new T.Vector3(),b=new T.Vector3(),c=new T.Vector3();
  function shade(){
    for(let f=0;f<n;f+=3){
      a.fromBufferAttribute(position,corner(f));b.fromBufferAttribute(position,corner(f+1)).sub(a);c.fromBufferAttribute(position,corner(f+2)).sub(a);
      b.cross(c);const size=b.length();area[f/3]=size;if(size>0)b.divideScalar(size);b.toArray(face,f);
    }
    normal.fill(0);
    for(const ring of rings)for(const i of ring){
      const f=Math.floor(i/3),x=face[3*f]!,y=face[3*f+1]!,z=face[3*f+2]!,at=3*corner(i);
      for(const j of ring){
        const h=Math.floor(j/3),u=face[3*h]!,v=face[3*h+1]!,w=face[3*h+2]!;
        if(x*u+y*v+z*w<limit)continue;
        const s=area[h]!;normal[at]=normal[at]!+s*u;normal[at+1]=normal[at+1]!+s*v;normal[at+2]=normal[at+2]!+s*w;
      }
    }
    for(let k=0;k<normal.length;k+=3){
      const l=Math.hypot(normal[k]!,normal[k+1]!,normal[k+2]!)||1;normal[k]=normal[k]!/l;normal[k+1]=normal[k+1]!/l;normal[k+2]=normal[k+2]!/l;
    }
    attribute.needsUpdate=true;
  }
  shade();
  return shade;
}
