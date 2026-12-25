// Smooth shading for a mesh whose faces do not share vertices, or share them only within one part. Faces that meet at a
// point are shaded as one surface where they turn by less than `crease` radians, so a cut face keeps its sharp edge.
// The grouping is found once, from the positions at the first call. The returned function shades the mesh again after it moved.
import * as T from "three";

/** three.js's own sum of a mesh's smooth normals and its own bounding sphere, on the arrays themselves: the same numbers, several times sooner, for a
 * surface that moves in every picture. The geometry keeps them as its `computeVertexNormals` and `computeBoundingSphere`. A geometry of another make is left as it is. */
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
  g.computeBoundingSphere=()=>{
    const p=position.array;let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity,far=0;
    for(let i=0;i<p.length;i+=3){
      const x=p[i]!,y=p[i+1]!,z=p[i+2]!;
      if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;if(z<z0)z0=z;if(z>z1)z1=z;
    }
    const s=g.boundingSphere??=new T.Sphere(),{x:a,y:b,z:c}=s.center.set((x0+x1)*.5,(y0+y1)*.5,(z0+z1)*.5);
    for(let i=0;i<p.length;i+=3){const x=p[i]!-a,y=p[i+1]!-b,z=p[i+2]!-c,q=x*x+y*y+z*z;if(q>far)far=q;}
    s.radius=Math.sqrt(far);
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
  // Where each corner's three numbers start, and for every place the faces that meet there, one list after the other.
  const spot=Uint32Array.from({length:n},(_,i)=>3*corner(i)),meet=Uint32Array.from(rings.flat(),i=>Math.floor(i/3)),to=Uint32Array.from(rings.flat(),i=>spot[i]!);
  function shade(){
    const p=position.array;
    for(let f=0;f<n;f+=3){
      const a=spot[f]!,b=spot[f+1]!,c=spot[f+2]!,X=p[a]!,Y=p[a+1]!,Z=p[a+2]!,x=p[b]!-X,y=p[b+1]!-Y,z=p[b+2]!-Z,u=p[c]!-X,v=p[c+1]!-Y,w=p[c+2]!-Z;
      const q=y*w-z*v,r=z*u-x*w,s=x*v-y*u,size=Math.sqrt(q*q+r*r+s*s),one=size>0?1/size:1;
      area[f/3]=size;face[f]=q*one;face[f+1]=r*one;face[f+2]=s*one;
    }
    normal.fill(0);
    let from=0;
    for(const ring of rings){
      const end=from+ring.length;
      for(let i=from;i<end;i++){
        const f=3*meet[i]!,x=face[f]!,y=face[f+1]!,z=face[f+2]!,at=to[i]!;let q=0,r=0,s=0;
        for(let j=from;j<end;j++){
          const h=meet[j]!,u=face[3*h]!,v=face[3*h+1]!,w=face[3*h+2]!;
          if(x*u+y*v+z*w<limit)continue;
          const big=area[h]!;q+=big*u;r+=big*v;s+=big*w;
        }
        normal[at]=normal[at]!+q;normal[at+1]=normal[at+1]!+r;normal[at+2]=normal[at+2]!+s;
      }
      from=end;
    }
    for(let k=0;k<normal.length;k+=3){
      const x=normal[k]!,y=normal[k+1]!,z=normal[k+2]!,l=1/(Math.sqrt(x*x+y*y+z*z)||1);normal[k]=x*l;normal[k+1]=y*l;normal[k+2]=z*l;
    }
    attribute.needsUpdate=true;
  }
  shade();
  return shade;
}
