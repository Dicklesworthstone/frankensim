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

/** Moves a mesh that widens and sinks. At a stretch `s` and a drop `d` the point (x, y, z) goes to (axis+(x-axis)k, y+d·travel, z·k) with k = 1+s·share, where `travel` and `share` belong to
 * the point; without `share` all widen alike. The function returned puts the mesh there from the shape it has now, with three.js's own sum of its smooth normals and a sphere round it.
 * Where all neighbours of a point widen alike, that sum is (a+d·b, k·c, e+d·f) but for its length, with five sums over its faces that never change: one pass over the points then does it all,
 * and only the faces round the other points are added up again. */
export function spreading(g:T.BufferGeometry,axis:number,travel:ArrayLike<number>,share?:ArrayLike<number>){
  if(!g.getAttribute("normal"))g.computeVertexNormals();
  const position=g.getAttribute("position") as T.BufferAttribute,normal=g.getAttribute("normal") as T.BufferAttribute,index=g.index!.array,count=position.count;
  const p=position.array as Float32Array,n=normal.array as Float32Array,wide=(i:number)=>share?share[i]!:1,sums=new Float64Array(5*count),mixed=new Uint8Array(count),again:number[]=[];
  position.setUsage(T.DynamicDrawUsage);normal.setUsage(T.DynamicDrawUsage);
  for(let i=0;i<index.length;i+=3){const a=index[i]!,b=index[i+1]!,c=index[i+2]!;if(wide(a)!==wide(b)||wide(b)!==wide(c))mixed[a]=mixed[b]=mixed[c]=1;}
  for(let i=0;i<index.length;i+=3){
    const a=index[i]!,b=index[i+1]!,c=index[i+2]!,X=p[3*b]!,Y=p[3*b+1]!,Z=p[3*b+2]!,D=travel[b]!;
    const x=p[3*c]!-X,y=p[3*c+1]!-Y,z=p[3*c+2]!-Z,e=travel[c]!-D,u=p[3*a]!-X,v=p[3*a+1]!-Y,w=p[3*a+2]!-Z,f=travel[a]!-D,part=[y*w-z*v,e*w-z*f,z*u-x*w,x*v-y*u,x*f-e*u];
    for(const at of [a,b,c])for(let k=0;k<5;k++)sums[5*at+k]!+=part[k]!;
    if(mixed[a]||mixed[b]||mixed[c])again.push(3*a,3*b,3*c);
  }
  // Ten numbers a point, side by side: where it is from the axis, how it moves, and its five sums.
  const ten=new Float32Array(10*count),faces=Uint32Array.from(again),odd=Uint32Array.from({length:count},(_,i)=>3*i).filter(i=>mixed[i/3]),sum=new Float32Array(odd.length?3*count:0);
  for(let i=0;i<count;i++)ten.set([p[3*i]!-axis,p[3*i+1]!,p[3*i+2]!,travel[i]!,wide(i),...sums.subarray(5*i,5*i+5)],10*i);
  return(s:number,d:number)=>{
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    for(let i=0,m=0;m<ten.length;i+=3,m+=10){
      const k=1+s*ten[m+4]!,x=axis+ten[m]!*k,y=ten[m+1]!+d*ten[m+3]!,z=ten[m+2]!*k,q=ten[m+5]!+d*ten[m+6]!,r=k*ten[m+7]!,t=ten[m+8]!+d*ten[m+9]!,l=1/(Math.sqrt(q*q+r*r+t*t)||1);
      p[i]=x;p[i+1]=y;p[i+2]=z;n[i]=q*l;n[i+1]=r*l;n[i+2]=t*l;
      if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;if(z<z0)z0=z;if(z>z1)z1=z;
    }
    for(const i of odd)sum[i]=sum[i+1]=sum[i+2]=0;
    for(let i=0;i<faces.length;i+=3){
      const a=faces[i]!,b=faces[i+1]!,c=faces[i+2]!,X=p[b]!,Y=p[b+1]!,Z=p[b+2]!;
      const x=p[c]!-X,y=p[c+1]!-Y,z=p[c+2]!-Z,u=p[a]!-X,v=p[a+1]!-Y,w=p[a+2]!-Z,q=y*w-z*v,r=z*u-x*w,t=x*v-y*u;
      sum[a]!+=q;sum[a+1]!+=r;sum[a+2]!+=t;sum[b]!+=q;sum[b+1]!+=r;sum[b+2]!+=t;sum[c]!+=q;sum[c+1]!+=r;sum[c+2]!+=t;
    }
    for(const i of odd){const x=sum[i]!,y=sum[i+1]!,z=sum[i+2]!,l=1/(Math.sqrt(x*x+y*y+z*z)||1);n[i]=x*l;n[i+1]=y*l;n[i+2]=z*l;}
    position.needsUpdate=normal.needsUpdate=true;
    // Half the box's diagonal reaches every point.
    const ball=g.boundingSphere??=new T.Sphere();ball.center.set((x0+x1)*.5,(y0+y1)*.5,(z0+z1)*.5);ball.radius=.5*Math.hypot(x1-x0,y1-y0,z1-z0);
  };
}

export function softNormals(g:T.BufferGeometry,crease=.9){
  const position=g.getAttribute("position") as T.BufferAttribute,index=g.index,count=position.count,n=index?.count??count,corner=(i:number)=>index?index.getX(i):i;
  // The place of every point: the first point found at the same thousandths of a unit, looked up in a table with room to spare.
  const grid=new Int32Array(3*count),place=new Uint32Array(count),size=2**Math.ceil(Math.log2(2*count+2)),table=new Int32Array(size).fill(-1);
  for(let i=0;i<count;i++){
    const x=grid[3*i]=Math.round(1000*position.getX(i)),y=grid[3*i+1]=Math.round(1000*position.getY(i)),z=grid[3*i+2]=Math.round(1000*position.getZ(i));
    let at=(Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791))>>>0&size-1,j=table[at]!;
    while(j>=0&&(grid[3*j]!==x||grid[3*j+1]!==y||grid[3*j+2]!==z)){at=at+1&size-1;j=table[at]!;}
    if(j<0)table[at]=j=i;
    place[i]=j;
  }
  const normal=new Float32Array(3*count),face=new Float32Array(n),area=new Float32Array(n/3),limit=Math.cos(crease);
  const attribute=new T.BufferAttribute(normal,3);attribute.setUsage(T.DynamicDrawUsage);g.setAttribute("normal",attribute);
  // Where each corner's three numbers start, and for every place the faces that meet there, one list after the other: `ends` says where each list ends.
  const spot=Uint32Array.from({length:n},(_,i)=>3*corner(i)),many=new Uint32Array(count),next=new Uint32Array(count),meet=new Uint32Array(n),to=new Uint32Array(n),ends:number[]=[];
  for(let i=0;i<n;i++)many[place[corner(i)]!]!++;
  for(let i=0,sum=0;i<count;i++)if(many[i]){next[i]=sum;sum+=many[i]!;ends.push(sum);}
  for(let i=0;i<n;i++){const j=next[place[corner(i)]!]!++;meet[j]=Math.floor(i/3);to[j]=spot[i]!;}
  function shade(){
    const p=position.array;
    for(let f=0;f<n;f+=3){
      const a=spot[f]!,b=spot[f+1]!,c=spot[f+2]!,X=p[a]!,Y=p[a+1]!,Z=p[a+2]!,x=p[b]!-X,y=p[b+1]!-Y,z=p[b+2]!-Z,u=p[c]!-X,v=p[c+1]!-Y,w=p[c+2]!-Z;
      const q=y*w-z*v,r=z*u-x*w,s=x*v-y*u,size=Math.sqrt(q*q+r*r+s*s),one=size>0?1/size:1;
      area[f/3]=size;face[f]=q*one;face[f+1]=r*one;face[f+2]=s*one;
    }
    normal.fill(0);
    let from=0;
    for(const end of ends){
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
