// Build-time tessellation of just the head-solid region of the device card.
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

// Surface nets. Each sign-changing edge contributes the quad between its
// four adjacent cells. A second evaluation intersects with the median plane
// to expose the windway, pocket and labium without inventing a flat roof.
export function heads(card,geometry) {
  const distance=headField(card);
  const step=.15, start=(geometry[27]+geometry[13]-geometry[14])*1000;
  const nx=Math.ceil(geometry[14]*1000/step)+7, ny=126, nz=126;
  const stride=[1,nx,nx*ny], off=[0,1,nx,1+nx,nx*ny,nx*ny+1,nx*ny+nx,nx*ny+nx+1];
  const grid=new Float32Array(nx*ny*nz);
  const ox=start-.47, oy=-9.32, oz=-9.32;
  for(let z=0,i=0;z<nz;z++) for(let y=0;y<ny;y++) for(let x=0;x<nx;x++)
    grid[i++]=distance(ox+x*step,oy+y*step,oz+z*step);
  function mesh(section) {
    if(section) for(let i=0;i<grid.length;i++)
      grid[i]=Math.max(grid[i],oz+step*Math.floor(i/(nx*ny)));
    const cells=new Int32Array(grid.length).fill(-1);
    const verts=[], faces=[];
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
        const r=a/(a-b);
        sx+=(u&1)+(axis===0?r:0);
        sy+=((u>>1)&1)+(axis===1?r:0);
        sz+=(u>>2)+(axis===2?r:0);
        n++;
      }
      const v=cells[i]=verts.length/3;
      verts.push(ox+step*(x+sx/n),oy+step*(y+sy/n),oz+step*(z+sz/n));
      for(let axis=0;axis<3;axis++) {
        if((grid[i+stride[axis]]<0)===inside) continue;
        const a=stride[(axis+1)%3], b=stride[(axis+2)%3];
        const j=cells[i-a], l=cells[i-b], m=cells[i-a-b];
        if(Math.min(j,l,m)<0) throw Error("Open surface net");
        if(inside) faces.push(v,j,m,v,m,l);
        else faces.push(v,l,m,v,m,j);
      }
    }
    if(!verts.length || !faces.length) throw Error("Empty head");
    return Buffer.concat([Buffer.from(new Uint32Array([verts.length,faces.length]).buffer),
      Buffer.from(new Float32Array(verts).buffer),Buffer.from(new Uint32Array(faces).buffer)]);
  }
  return Buffer.concat([mesh(false),mesh(true)]);
}
