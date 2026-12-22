// Implicit distance to the head-solid region of the device card.
// These distances follow fs-rep-frep::declarative, in mm. Never infer an
// acoustic dimension from this display mesh. Reject unfamiliar primitives.
export function headField(card) {
  const tokens = card.replace(/;[^\n]*/g,"").match(/\(|\)|[^\s()]+/g);
  let at = tokens.indexOf('"head-solid"');
  if (at<0 || tokens[++at]!==":code" || tokens[++at]!=="1") throw Error("Missing head solid");
  at++;
  function expr() {
    if(tokens[at++]!=="(") throw Error("Missing solid");
    const op=tokens[at++], values=[], children=[];
    while(tokens[at]!==")") {
      if(tokens[at]==="(") children.push(expr());
      else {
        const arg=tokens[at++];
        const num=Number(arg.replace(/mm$|deg$/,""))*(arg.endsWith("deg")?Math.PI/180:1);
        if(!Number.isFinite(num)) throw Error("Unexpected unit in "+op);
        values.push(num);
      }
    }
    at++;
    const [a,b,c,d,e,f]=values;
    const [left,right]=children;
    if(op==="blend-intersect" && children.length===2 && values.length===1 && a>0)
      return (x,y,z)=>{
        const u=left(x,y,z), v=right(x,y,z), h=Math.max(0,a-Math.abs(u-v));
        return Math.max(u,v)+h*h/(4*a);
      };
    if((op==="intersect" || op==="difference") && !values.length && children.length>=2) {
      const sign=op==="intersect"?1:-1;
      return (x,y,z)=>{
        let r=left(x,y,z);
        for(let i=1;i<children.length;i++) r=Math.max(r,sign*children[i](x,y,z));
        return r;
      };
    }
    if(children.length) throw Error("Unexpected children in "+op);
    if(op==="box" && values.length===6) return (x,y,z)=>Math.max(Math.abs(x-a)-d,Math.abs(y-b)-e,Math.abs(z-c)-f);
    if(op==="half-space" && values.length===4) return (x,y,z)=>a*x+b*y+c*z-d;
    if(values.length!==3) throw Error("Invalid arity for "+op);
    if(op==="x-cylinder") return (x,y,z)=>Math.max(a-x,x-b,Math.sqrt(y*y+z*z)-c);
    if(["above-angle","above-line","below-line"].includes(op)) {
      const m=op==="above-angle"?Math.tan(c):c;
      const unit=(op==="below-line"?1:-1)/Math.hypot(m,1);
      return (x,y)=>unit*(y-b-m*(x-a));
    }
    throw Error("Unknown primitive "+op);
  }
  const field=expr();
  if(tokens[at]!==")") throw Error("Extra solid in head");
  return field;
}

// Lip contact band on the sculpted beak, measured from the intake.
// Use the same solid as the mesh, including the round-over. As in the
// display, a uniform scale takes the reference D to the shorter E flat.
export function lipBearing(card,reference,geometry) {
  const field=headField(card),scale=geometry[8]/reference[8];
  const origin=-1000*(reference[18]+reference[19]/2);
  const centre=-1000*(geometry[25]-geometry[26]);
  // The two lip seats meet at the sides of the cylindrical stock.
  const radius=10-field(origin+7,0,10);
  return {radius:radius*scale,centre,back:6.4*scale,front:7.25*scale,
    height(sign,x,z){
      const sample=y=>field(origin+x/scale,sign*y,z/scale);
      // Walk inward from outside the stock to avoid the second crossing
      // where the upper lip is directly above the windway.
      let lo=radius,hi=lo;
      while(lo>0 && sample(lo)>0){hi=lo;lo=Math.max(0,lo-.2);}
      if(sample(lo)>1e-6)throw Error("No surface under the lip");
      for(let i=0;i<18;i++){
        const y=(lo+hi)/2;
        if(sample(y)>0)hi=y;else lo=y;
      }
      return centre+sign*scale*lo;
    }};
}

// Surface nets. Each sign-changing edge contributes the quad between its
// four adjacent cells. A second evaluation intersects with the median plane
// to expose the windway, pocket and labium without inventing a flat roof.
export function heads(card,geometry) {
  const distance=headField(card);
  const step=.1, start=(geometry[27]+geometry[13]-geometry[14])*1000;
  const nx=Math.ceil((geometry[14]*1000+.94)/step)+1, ny=Math.ceil(18.64/step)+1, nz=ny;
  const stride=[1,nx,nx*ny], off=[0,1,nx,1+nx,nx*ny,nx*ny+1,nx*ny+nx,nx*ny+nx+1];
  const grid=new Float32Array(nx*ny*nz);
  const ox=start-.47, oy=-9.32, oz=-9.32;
  for(let z=0,i=0;z<nz;z++) for(let y=0;y<ny;y++) for(let x=0;x<nx;x++)
    grid[i++]=distance(ox+x*step,oy+y*step,oz+z*step);
  function mesh(section) {
    const field=section?(x,y,z)=>Math.max(z,distance(x,y,z)):distance;
    // The mean crossing is well behaved on smooth stock but blunts the
    // 25° edge where it meets the horizontal bore roof. Inside a crease
    // cell intersect the local tangent planes instead. A weak spring to
    // the mean keeps the fit bounded along an underdetermined edge.
    const points=new Float64Array(36);
    function feature(x,y,z,n){
      const h=step*.002;
      if(Math.abs(field(x,y,z))<h)return [x,y,z];
      let a=.006,b=0,c=0,d=.006,e=0,f=.006,u=0,v=0,w=0;
      for(let i=0;i<n*3;i+=3){
        const p=points[i],q=points[i+1],r=points[i+2];
        const l=(field(p+h,q,r)-field(p-h,q,r))/(2*h);
        const m=(field(p,q+h,r)-field(p,q-h,r))/(2*h);
        const k=(field(p,q,r+h)-field(p,q,r-h))/(2*h);
        const rhs=l*(p-x)+m*(q-y)+k*(r-z)-field(p,q,r);
        a+=l*l;b+=l*m;c+=l*k;d+=m*m;e+=m*k;f+=k*k;
        u+=l*rhs;v+=m*rhs;w+=k*rhs;
      }
      const A=d*f-e*e,B=c*e-b*f,C=b*e-c*d,D=a*f-c*c,E=b*c-a*e,F=a*d-b*b;
      const det=a*A+b*B+c*C;
      return [x+(A*u+B*v+C*w)/det,y+(B*u+D*v+E*w)/det,z+(C*u+E*v+F*w)/det];
    }
    if(section) for(let i=0;i<grid.length;i++)
      grid[i]=Math.max(grid[i],oz+step*Math.floor(i/(nx*ny)));
    const cells=new Int32Array(grid.length).fill(-1);
    const verts=[], faces=[], normals=[], split=new Map();
    // A crossing defines a whole quad, even where the other three
    // vertices sit on a crease. Use the field gradient there to keep
    // each side's shading independent. Copies share exact positions.
    function corner(v,x,y,z){
      const i=3*v;
      if(normals[i]===undefined){
        normals[i]=x;normals[i+1]=y;normals[i+2]=z;
        return v;
      }
      if(normals[i]*x+normals[i+1]*y+normals[i+2]*z>.8)return v;
      let other=split.get(v);
      if(other===undefined){
        other=verts.length/3;
        split.set(v,other);
        verts.push(verts[i],verts[i+1],verts[i+2]);
      }
      return corner(other,x,y,z);
    }
    const crossings=new Float64Array(9);
    for(let z=0;z<nz-1;z++) for(let y=0;y<ny-1;y++) for(let x=0;x<nx-1;x++) {
      const i=x+nx*(y+ny*z), inside=grid[i]<0;
      let k=1;
      while(k<8 && (grid[i+off[k]]<0)===inside) k++;
      if(k===8) continue;
      let sx=0,sy=0,sz=0,n=0;
      for(let axis=0;axis<3;axis++) for(let u=0;u<8;u++) {
        if(u&(1<<axis)) continue;
        const a=grid[i+off[u]], b=grid[i+off[u]+stride[axis]];
        if((a<0)===(b<0)) continue;
        const px=ox+step*(x+(u&1)),py=oy+step*(y+((u>>1)&1)),pz=oz+step*(z+(u>>2));
        const dx=axis===0?step:0,dy=axis===1?step:0,dz=axis===2?step:0;
        let r=a/(a-b);
        // Across a Boolean join the two endpoints may be on different
        // primitives. Linear interpolation there gives a false sawtooth
        // even on an exactly planar blade. Bracket the actual surface.
        if(Math.abs(field(px+r*dx,py+r*dy,pz+r*dz))>1e-5){
          let lo=0,hi=1;
          for(let j=0;j<15;j++){
            if((field(px+r*dx,py+r*dy,pz+r*dz)<0)===(a<0))lo=r;else hi=r;
            r=(lo+hi)/2;
          }
        }
        sx+=points[3*n]=px+r*dx;
        sy+=points[3*n+1]=py+r*dy;
        sz+=points[3*n+2]=pz+r*dz;
        if(!u)crossings.set(points.subarray(3*n,3*n+3),axis*3);
        n++;
      }
      const v=cells[i]=verts.length/3;
      const position=feature(sx/n,sy/n,sz/n,n);
      const clamp=(u,start)=>Math.max(start+step*.001,Math.min(start+step*.999,u));
      verts.push(clamp(position[0],ox+step*x),clamp(position[1],oy+step*y),clamp(position[2],oz+step*z));
      for(let axis=0;axis<3;axis++) {
        if((grid[i+stride[axis]]<0)===inside) continue;
        const a=stride[(axis+1)%3], b=stride[(axis+2)%3];
        const j=cells[i-a], l=cells[i-b], m=cells[i-a-b];
        if(Math.min(j,l,m)<0) throw Error("Open surface net");
        const p=crossings[axis*3],q=crossings[axis*3+1],r=crossings[axis*3+2],h=step*.0001;
        const dx=field(p+h,q,r)-field(p-h,q,r),dy=field(p,q+h,r)-field(p,q-h,r);
        const dz=field(p,q,r+h)-field(p,q,r-h),len=Math.hypot(dx,dy,dz);
        if(!len)throw Error("Missing surface gradient");
        const at=k=>corner(k,dx/len,dy/len,dz/len);
        const V=at(v),J=at(j),M=at(m),L=at(l);
        if(inside) faces.push(V,J,M,V,M,L);
        else faces.push(V,L,M,V,M,J);
      }
    }
    if(!verts.length || !faces.length) throw Error("Empty head");
    return Buffer.concat([Buffer.from(new Uint32Array([verts.length,faces.length]).buffer),
      Buffer.from(new Float32Array(verts).buffer),Buffer.from(new Uint32Array(faces).buffer)]);
  }
  return Buffer.concat([mesh(false),mesh(true)]);
}
