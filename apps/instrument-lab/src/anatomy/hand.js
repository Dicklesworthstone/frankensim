// Articulated pair, left thumb through little finger, then right.
// Positions and pad indentation in mm. Tendon loads in N, restraint
// torque in N m. The tendon paths and surface contours are inferred.
import * as T from "three";

const {PI,cos,sin,sqrt,abs,min,max}=Math;
const v=(...u)=>new T.Vector3(...u);
const lerp=(a,b,t)=>a.clone().lerp(b,t);
const direction=(a,b)=>b.clone().sub(a).normalize();
const perp=(a,b)=>v().crossVectors(a,b).normalize();
const shift=(a,b,d)=>a.clone().addScaledVector(b,d);
const X=v(1,0,0);
const tint=hex=>new T.Color(hex);
const skin=tint(0xc79078),warm=tint(0xbe605a),light=tint(0xe5ab8b),pale=tint(0xe4bb96);
const vessel=tint(0x696c66),extensor=tint(0xd6a489);
const knuckleTint=tint(0xbc7961);
const crease=tint(0x783c2b),bed=tint(0xde9993),edge=tint(0xf2d8bb);
const pearl=tint(0xffdfaa),joint=tint(0xe1f0e0),capsule=tint(0xbf9156);
const pulp=tint(0xf49b45),callus=tint(0xffdfa4);
const cord=tint(0x932e34),pull=tint(0xff5c43),band=tint(0x128c8e),taut=tint(0x70fbd5);
const shirt=tint(0xd7cfb7),coat=tint(0x192629);
const colour=new T.Color();

// Dynamic sweeps sharing an immutable index buffer, one draw per layer.
// All sweeps in a layer have the same section count in every posture.
class Surface {
  constructor(parent,roughness,detail){
    this.g=new T.BufferGeometry();
    this.channels=detail?.transparent?4:3;
    const Material=detail?.thickness||detail?.clearcoat?T.MeshPhysicalMaterial:T.MeshStandardMaterial;
    const material=new Material({vertexColors:true,roughness,side:T.DoubleSide,...detail});
    if(detail?.map)this.uv=[];
    this.mesh=new T.Mesh(this.g,material);
    this.mesh.frustumCulled=false;
    this.mesh.castShadow=this.mesh.receiveShadow=true;
    parent.add(this.mesh);
    this.positions=[];
    this.colours=[];
    this.faces=[];
    this.cursor=0;
  }
  ring(count,first){
    if(first||!this.faces)return;
    const start=this.cursor/3;
    for(let i=0;i<count;i++){
      const n=start+i,b=start+(i+1)%count;
      this.faces.push(n-count,b-count,b,n-count,b,n);
    }
  }
  point(x,y,z,col,scale=1,opacity=1){
    const p=this.positions,c=this.colours,k=this.cursor;
    // Grow ordinary arrays only while building topology. Round positions
    // before blending, but keep first-draw colours at full precision.
    // Subsequent indexed stores always target the Float32 GPU attributes.
    if(this.faces){
      p.push(Math.fround(x),Math.fround(y),Math.fround(z));
      c.push(col.r*scale,col.g*scale,col.b*scale);
      if(this.channels===4)c.push(opacity);
    }else{
      p[k]=x;p[k+1]=y;p[k+2]=z;
      const j=k/3*this.channels;
      c[j]=col.r*scale;c[j+1]=col.g*scale;c[j+2]=col.b*scale;
      if(this.channels===4)c[j+3]=opacity;
    }
    this.cursor+=3;
    return k/3;
  }
  at(i){
    return v().fromArray(this.positions,3*i);
  }
  weave(j,n,v,width){
    if(this.uv)this.uv.push(min(j,n-j)*width/n,v);
  }
  join(a,b,skip=0,width=0){
    if(!this.faces)return;
    const n=a.length;
    for(let j=0;j<n;j++){
      if((j+n-skip)%n<width)continue;
      const k=(j+1)%n;
      this.faces.push(a[j],a[k],b[k],a[j],b[k],b[j]);
    }
  }
  // Each hand adds its triangles in order. Share their one-ring
  // neighbourhoods between the palm, four webs and thumb. Only visit
  // new faces when the second hand is appended. Set insertion order
  // is also the order of the sums in both smoothing stencils.
  neighbours(){
    const f=this.faces,near=this.adjacent??=[];
    for(let j=this.seen??0;j<f.length;j+=3){
      const a=f[j],b=f[j+1],c=f[j+2];
      (near[a]??=new Set()).add(b).add(c);
      (near[b]??=new Set()).add(c).add(a);
      (near[c]??=new Set()).add(a).add(b);
    }
    this.seen=f.length;
    return near;
  }
  // Taubin smoothing local to the palm and webs. Leave the measured
  // creases, nails and contact vertices alone.
  blend(start,end){
    if(this.faces){
      const near=this.neighbours();
      this.stencil??=new Map();
      const arcs=[];
      for(let k=start;k<end;k++){
        const a=near[k];
        arcs.push(a?.size??0);
        if(a)for(const i of a)arcs.push(i*3);
      }
      this.stencil.set(start,[new Uint32Array(arcs),new Float32Array(3*(end-start))]);
    }
    const [edges,next]=this.stencil.get(start),p=this.positions;
    const first=start*3;
    for(const gain of [.62,.53,-.37,.48]){
      for(let b=0,j=0;b<next.length;b+=3){
        let x=0,y=0,z=0;
        const count=edges[j++];
        for(let limit=j+count;j<limit;){
          const a=edges[j++];
          x+=p[a];y+=p[a+1];z+=p[a+2];
        }
        // Preserve the Float32 rounding of both the displacement and
        // the resulting position. Swap the whole patch between passes.
        const k=first+b;
        next[b]=p[k]+(count?Math.fround(gain*(x/count-p[k])):0);
        next[b+1]=p[k+1]+(count?Math.fround(gain*(y/count-p[k+1])):0);
        next[b+2]=p[k+2]+(count?Math.fround(gain*(z/count-p[k+2])):0);
      }
      if(this.faces)for(let i=0;i<next.length;i++)p[first+i]=next[i];
      else p.set(next,first);
    }
  }
  // Fair the skin across a thumb's opening: relax the sewn border and the
  // first rings of the thumb together, less and less over the skin around
  // them, so that the web leaves the index as one saddle.
  saddle(hand){
    const patch=this.webs[hand];
    if(this.faces){
      const near=this.neighbours();
      const share=new Map(patch);
      let rim=[...share.keys()];
      for(const keep of [1,.85,.7,.58,.43]){
        const next=[];
        for(const i of rim)for(const j of near[i])if(!share.has(j)){
          share.set(j,keep*share.get(i));
          next.push(j);
        }
        rim=next;
      }
      const ids=[...share.keys()];
      this.webs[hand]={ids:ids.map(i=>3*i),gain:ids.map(i=>.6*share.get(i)),
        arcs:ids.flatMap(i=>[near[i].size,...[...near[i]].map(j=>3*j)]),
        next:new Float32Array(3*ids.length)};
    }
    const {ids,gain,arcs,next}=this.webs[hand],p=this.positions;
    for(let pass=0;pass<24;pass++){
      for(let i=0,j=0;i<ids.length;i++){
        const k=ids[i],count=arcs[j++];
        let x=0,y=0,z=0;
        for(const limit=j+count;j<limit;j++){const a=arcs[j];x+=p[a];y+=p[a+1];z+=p[a+2];}
        next[3*i]=p[k]+gain[i]*(x/count-p[k]);
        next[3*i+1]=p[k+1]+gain[i]*(y/count-p[k+1]);
        next[3*i+2]=p[k+2]+gain[i]*(z/count-p[k+2]);
      }
      for(let i=0;i<ids.length;i++)for(let k=0;k<3;k++)p[ids[i]+k]=next[3*i+k];
    }
  }
  finish(){
    const g=this.g;
    if(this.faces){
      g.setIndex(this.faces);
      if(this.uv){
        g.setAttribute("uv",new T.Float32BufferAttribute(this.uv,2));
        this.uv=null;
      }
      this.faces=this.adjacent=null;
      for(const [attr,key] of [["position","positions"],["color","colours"]]){
        const a=new T.Float32BufferAttribute(this[key],attr==="color"?this.channels:3).setUsage(T.DynamicDrawUsage);
        g.setAttribute(attr,a);
        this[key]=a.array;
      }
    }
    g.attributes.position.needsUpdate=g.attributes.color.needsUpdate=true;
    // This layer always has indexed triangles and tightly packed XYZ.
    // Accumulate in face order, with the same Float32 rounding and
    // orientation as BufferGeometry.computeVertexNormals. Avoid reading
    // and writing six BufferAttributes through accessors per triangle.
    const p=this.positions,f=g.index.array;
    if(!g.attributes.normal)g.setAttribute("normal",
      new T.BufferAttribute(new Float32Array(p.length),3).setUsage(T.DynamicDrawUsage));
    const n=g.attributes.normal.array;
    n.fill(0);
    for(let i=0;i<f.length;i+=3){
      const a=3*f[i],b=3*f[i+1],c=3*f[i+2];
      const x=p[c]-p[b],y=p[c+1]-p[b+1],z=p[c+2]-p[b+2];
      const u=p[a]-p[b],v=p[a+1]-p[b+1],w=p[a+2]-p[b+2];
      const nx=y*w-z*v,ny=z*u-x*w,nz=x*v-y*u;
      n[a]+=nx;n[a+1]+=ny;n[a+2]+=nz;
      n[b]+=nx;n[b+1]+=ny;n[b+2]+=nz;
      n[c]+=nx;n[c+1]+=ny;n[c+2]+=nz;
    }
    for(let i=0;i<n.length;i+=3){
      const x=n[i],y=n[i+1],z=n[i+2];
      const scale=1/(sqrt(x*x+y*y+z*z)||1);
      n[i]=x*scale;n[i+1]=y*scale;n[i+2]=z*scale;
    }
    g.attributes.normal.needsUpdate=true;
    this.cursor=0;
  }
}

const circles=new Map();
function circle(n){
  if(!circles.has(n))circles.set(n,Array.from({length:n},(_,j)=>[cos(2*PI*j/n),sin(2*PI*j/n)]));
  return circles.get(n);
}
function ellipse(sheet,first,at,side,up,r,h,col,scale=1,n=16){
  sheet.ring(n,first);
  const angles=circle(n);
  for(let i=0;i<n;i++){
    const a=angles[i][0]*r,b=angles[i][1]*h;
    sheet.point(at.x+a*side.x+b*up.x,at.y+a*side.y+b*up.y,at.z+a*side.z+b*up.z,col,scale);
  }
}

// Grip conventions, fixed for the lifetime of one indexed hand view.
// A fretting hand opposes the thumb and keeps its nails short. Other
// grips can specify each independently of handedness.
const opposes=p=>p.opposed??(p.id===0);
const shortNail=p=>p.shortNail??p.left;

function guide(p){
  const side=perp(v(...p.bend),v(...p.along));
  const pts=p.joints.map(pt=>v(...pt));
  const [a,b,c,d]=pts;
  const axes=[direction(a,b),direction(b,c),direction(c,d)];
  // Opposition pronates the thumb. Its flexion plane can point across
  // the neck while the pad lies on the neck and the nail faces out.
  if(opposes(p))side.copy(perp(v(-.21,p.slope,-1),axes[2]));
  const back=axes.map(axis=>perp(axis,side));
  const size=[1.24,1,1.035,.974,.865][p.d];
  const load=p.active?min(1,p.pressure*.27):0;
  const girth=p.contour?.radii.slice();
  if(girth){
    // The pulp projects sideways beyond the bony radius. Keep a rim
    // of soft tissue around the nail and continue it up to the DIP.
    girth[3]=max(girth[3],p.contour.nail.width*.60);
    girth[2]=max(girth[2],girth[3]*1.065);
  }
  return {side,pts,axes,back,size,load,p,girth,detail:p.palmDown||!!girth};
}

// Cross sections use a material angle around the bone. +sin is dorsal,
// +cos is the lateral axis of the joint. Both hands share that convention.
const SIDES=32, HALF=SIDES/2, WEB=3;
const square=x=>x*x;
const clamp=x=>max(0,min(1,x));
const smooth=x=>(x=clamp(x),x*x*(3-2*x));
const bell=x=>Math.exp(-x*x);
const between=(a,b,u)=>a+(b-a)*u;
const cycle=(i,n=SIDES)=>(i%n+n)%n;

// A pronated, open hand has a broad first dorsal interosseous spanning
// the first two metacarpals. Follow the index as the thumb abducts. The
// free edge reaches the thumb MCP, then fades along its proximal phalanx.
// The other commissures slope distally from the dorsum to the palm.
// See Chen et al. (2011), table 1, web to tip vs. wrist to tip.
function firstSpace(thumb,index){
  const [a,b]=thumb.pts;
  const toward=lerp(index.pts[0],index.pts[1],.10).sub(lerp(a,b,.67));
  const transverse=toward.clone().projectOnPlane(thumb.axes[0]);
  const span=transverse.length();
  transverse.normalize();
  const free=clamp((span-18)/34);
  return (point,radial,t,at)=>{
    const u=smooth((radial.dot(transverse)+.16)/1.16);
    const drape=t*u*(1-smooth(at));
    point.addScaledVector(thumb.axes[0],drape*(8+5*free));
    point.addScaledVector(transverse,drape*(1+4*free));
    point.addScaledVector(transverse,4*t*(1-t)*u*(2+6*free));
  };
}

// Compact proximal shafts and a sloping free edge. Offset both the
// proximal palm and the first shaft rings, so the skin never folds back
// on a straight finger at the join. The knuckle centres stay put.
function commissure(g,x,y){
  const towardThumb=g.p.left?-x:x;
  const inner=g.p.d===1?-towardThumb:g.p.d===4?towardThumb:abs(x);
  return (3+8*smooth((inner-.06)/.94))*(1-.32*y);
}

// Fine relief in material coordinates, attached to the same vertices
// at every sample. The palette and the grain are illustrations.
const grainSize=256,grainPixels=[];
function grainImage(fabric,close,n=grainSize,threads=1){
  const N=n*n,grain=new Uint8Array(4*N),normal=new Uint8Array(4*N),fineness=n/grainSize;
  let seed=fabric?49:67;
  const noise=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)-.5;
  const band=k=>{
    const v=Float32Array.from({length:k*k},noise);
    return (x,y)=>{
      const a=x*k/n,b=y*k/n;
      const i=Math.floor(a),j=Math.floor(b);
      const row=l=>between(v[i+k*l],v[(i+1)%k+k*l],smooth(a-i));
      return between(row(j),row((j+1)%k),smooth(b-j));
    };
  };
  // Keep the seed sequence identical for both finishes. The cloth
  // consumes the same random draws but needs only the two low bands.
  const fine=band(97),mid=band(37),cloud=band(9),blood=band(5);
  const bump=new Float32Array(N);
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const k=x+y*n,f=fabric?0:fine(x,y),m=fabric?0:mid(x,y),c=cloud(x,y),l=blood(x,y);
    const a=2*PI*x/n,b=2*PI*y/n;
    const weave=fabric&&threads?cos(46*a+2*sin(b))*cos(56*b+sin(a)):0;
    const furrow=fabric?0:abs(sin(12*a+37*b+5*m+4*c))**9;
    const ridge=fabric?0:abs(sin(8*a-23*b+3*m-6*l))**14;
    bump[k]=fabric?.18*fineness*weave+.065*noise():.074*noise()+.08*f-.071*furrow-.035*ridge;
    if(close){
      // In the close view the small intersecting furrows have rounded
      // banks. A few deeper pores interrupt them. Keep both textures
      // in the skin's reference coordinates as it stretches.
      const pore=smooth((f-m*.4-.29)/.16);
      const valley=(.58*furrow+.42*ridge)*(.7+.64*m);
      bump[k]+=.12*m-.2*valley-.26*pore;
      const light=241+16*c+12*m+13*f-32*valley-20*pore;
      grain.set([min(255,light),min(255,light+22*l+8*c),min(255,light+27*l+5*m),255],4*k);
    }else{
      const light=fabric?215+26*weave+24*c+18*noise():241+9*c+6*m+9*f+5*noise()-7*furrow;
      grain.set([min(255,light),min(255,light+11*l),min(255,light+14*l),255],4*k);
    }
  }
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const i=x+y*n;
    const dx=bump[cycle(x-1,n)+y*n]-bump[(x+1)%n+y*n];
    const dy=bump[x+cycle(y-1,n)*n]-bump[x+((y+1)%n)*n];
    const s=127/Math.hypot(1,dx,dy);
    normal.set([128+dx*s,128+dy*s,128+s,255],4*i);
  }
  return [grain,normal];
}

// A thread less than five pixels wide would beat with them in rings.
// The nearest image has ten texels to a thread, and the smaller ones are
// those of the same cloth without threads.
function clothImages(){
  const near=grainImage(true,false,2*grainSize),plain=grainImage(true,false,grainSize,0);
  return near.map((data,i)=>{
    const levels=[{data,width:2*grainSize,height:2*grainSize}];
    for(let n=grainSize,image=plain[i];;){
      levels.push({data:image,width:n,height:n});
      if(n===1)return levels;
      const from=image,row=4*n;
      n/=2;
      image=new Uint8Array(4*n*n);
      for(let y=0;y<n;y++)for(let x=0;x<n;x++)for(let c=0;c<4;c++){
        const k=2*row*y+8*x+c;
        image[4*(n*y+x)+c]=(from[k]+from[k+4]+from[k+row]+from[k+row+4]+2)/4;
      }
    }
  });
}

function grain(fabric,close=false){
  // The three finishes have fixed seeds and no pose or scale inputs.
  // Share read-only pixels, keeping texture transforms and disposal local.
  const [grain,normal]=grainPixels[fabric?2:close?1:0]??=fabric?clothImages():grainImage(false,close);
  function texture(image){
    const {data,width}=fabric?image[0]:{data:image,width:grainSize};
    const map=new T.DataTexture(data,width,width);
    if(fabric)map.mipmaps=image;
    map.generateMipmaps=!fabric;
    map.minFilter=T.LinearMipmapLinearFilter;
    map.magFilter=T.LinearFilter;
    map.wrapS=map.wrapT=T.RepeatWrapping;
    map.anisotropy=fabric?1:4;map.needsUpdate=true;
    return map;
  }
  return {map:texture(grain),normalMap:texture(normal)};
}

// Expose the same deterministic skin detail to other articulated surfaces.
export const skinMaps=()=>grain(false);

function ridges(f,x,dorsal,d,j,detail){
  const shift=detail?x*(.044*cos(4*x+d)+.034*(j-1.5)):0;
  const u=f+shift,t=abs(u);
  const fold=bell((u+.055*x)/.082)+.46*bell((t-.21-.05*x)/.065);
  const wrinkle=bell((abs(u+.064*x*x)-.143)/.06)+.46*bell((t-.305)/.078);
  // Across a bent finger the dorsal lines run out before reaching
  // the sides. Break up their ends over the paired condyles.
  const ends=detail?(.72+.21*cos(6*x+2*f+d))*dorsal:1;
  const slip=dorsal>0?dorsal*bell((x+.08*f)/.26)*bell(f/.68):0;
  return {shift,fold,wrinkle,ends,slip};
}
// The four fingers keep their material angles through both knuckles.
// Both hands share the eight detailed patterns and one plain pattern.
// A rotating thumb samples the same functions at its actual angle.
const creases=[];
function knuckleCreases(g,j){
  const d=g.p.d;
  if(g.phase!==0||!Number.isInteger(d)||d<1||d>4)return null;
  const key=g.detail?2*(d-1)+j:0;
  return creases[key]??=Array.from({length:27},(_,i)=>
    circle(SIDES).map(([x,y])=>ridges((i-13)/13,x,max(0,y),d,j,g.detail)));
}

// The measured breadth is for an uncompressed finger. In a tight
// grip let the facing soft tissue share the intervening space in
// proportion to the two radii. This is a visual contact estimate.
// Neither the axes nor the finger / object contacts move.
function knuckleSpace(rays){
  for(const g of rays){
    const profile=g.p.contour,b=profile?.breadth;
    if(!b)continue;
    const r=profile.nail.jointWidth*.5;
    g.head=[null,{r:r*b[0]/b[1],faces:[]},{r,faces:[]}];
  }
  for(let i=1;i<4;i++)for(const j of [1,2]){
    const a=rays[i],b=rays[i+1],p=a.head?.[j],q=b.head?.[j];
    if(!p||!q)continue;
    const d=b.pts[j].clone().sub(a.pts[j]),distance=d.length();
    const u=distance/(p.r+q.r);
    if(!distance||u>=1.12)continue;
    d.divideScalar(distance);
    const weight=smooth((1.12-u)/.12);
    p.faces.push({n:d,limit:p.r*u,weight});
    q.faces.push({n:d.clone().negate(),limit:q.r*u,weight});
  }
}

// Flexion opens the dorsal knuckle. The palmar folds close into the
// angle between the links. Interpolating a circular tube there gives a
// self-intersection long before the phalanges reach full flexion.
function knuckleSkin(ring,g,j,radius,run,approach=run){
  const {pts,axes,back,size,detail}=g;
  const pattern=knuckleCreases(g,j);
  const next=axes[j],prev=axes[j-1],mid=lerp(prev,next,.5).normalize();
  const top=lerp(back[j-1],back[j],.5).normalize();
  const ca=max(.32,mid.dot(prev)),sa=prev.dot(top);
  const r=radius*size;
  const profile=g.p.contour;
  const curved=profile&&!g.p.palmDown;
  const from=profile&&g.girth[j],to=profile&&g.girth[j+1];
  const head=g.head?.[j];
  const faces=head?.faces.map(({n,limit,weight})=>({
    x:n.dot(g.side),y:n.dot(top),z:n.dot(mid),limit,weight
  }));
  for(let i=-13;i<=13;i++){
    const f=i/13,t=abs(f),one=1-t;
    const reach=f<0?approach:run;
    const shaft=profile?between(from,to,smooth(.5+.5*f)):0;
    // A pair of condyles wider than the shaft, under one continuous
    // sleeve. Scale the distal joint to the supporting finger.
    const articular=profile?(j===1?from:sqrt(.5*profile.nail.jointWidth*from)):0;
    const width=head?between(shaft,head.r,smooth(one))
      :profile?between(shaft,articular,(j===1?.84:.52)*smooth(one))
      +(curved?(.44*bell((t-.24)/.21)-.26*bell((f-.58)/.25))*smooth(one):0)
      :r*(1.045-.064*f-.083*t*t+.038*bell((t-.29)/.22))
      *(g.p.palmDown?(j===1?1.12:1.075):1);
    const row=pattern?.[i+13],curve=smooth(t);
    const bump=detail?bell(f/.58):0,blush=detail?.054*bell((f-.4)/.2):0;
    ring(pts[j],mid,top,(x,y,a,k)=>{
      const volar=max(0,-y),dorsal=max(0,y);
      const h=profile?y*shaft*(.923+.04*square(x))-.82*volar*volar
        :y*r*(1.025-.064*f)-.69*volar;
      const dist=reach*ca+h*sa;
      const outer=h*ca-reach*sa;
      const arc=h>=0?h+(profile?.32:.96)*dorsal:h/ca+1.28*volar;
      const slope=-sa/ca*max(.55,dist);
      // The end derivative follows the straight shaft on either side.
      let z=between(arc,outer,curve)-t*t*one*slope;
      // Over a bent joint the dorsal surface follows an arc about the
      // pivot, then a tangent along the shaft. This also works when the
      // nail leaves very little room on the distal side of the hinge.
      if(curved&&h>0&&sa>0){
        const l=t*dist;
        const crown=l<h*sa?sqrt(max(0,h*h-l*l)):(h-l*sa)/ca;
        z=between(z,crown+.46*dorsal*smooth(one),smooth(dorsal)*smooth(sa/.46));
      }
      if(detail)z+=dorsal*((profile?.14:.58)+(profile?.41:.64)*bell((abs(x)-.44)/.24))*bump;
      // Flexion flattens and fans the small folds over the condyles.
      // Keep them attached to the meridian, even on a rotating thumb.
      const {shift,fold,wrinkle,ends,slip}=row?row[k]:ridges(f,x,dorsal,g.p.d,j,detail);
      const line=volar**3*fold+ends*dorsal**2*wrinkle*(1-.49*sa);
      a[0]=width*x*(1-.015*line);
      a[1]=z+(.58*volar-(profile?.22:.31)*dorsal)*line;
      a[2]=f*max(.72,dist);
      a[3]=(.95+.08*dorsal)*(1-(curved?.42:.28)*line);
      colour.copy(skin).lerp(warm,.4*one+.24*line).lerp(light,.32*volar);
      if(detail)colour.lerp(knuckleTint,(curved?.63:.44)*one*dorsal)
        .lerp(crease,(curved?.29:.16)*line+blush*dorsal)
        .lerp(warm,j===2?.19*smooth(f):0);
      if(g.close&&dorsal>0){
        // Split the dorsal folds over the two condyles. They spread
        // in flexion, leaving a slight rise over the extensor slip.
        const arc=f+shift+.066*x*x;
        const fan=(.14+.058*sa)*(.86+.21*x);
        const folds=(.8*bell((arc+fan)/.058)+bell((arc-fan)/.067)
          +.59*bell((arc+2.16*fan-.065*x)/.075))*ends*dorsal*(1-.58*sa);
        a[1]+=.19*slip-.16*folds;
        a[3]*=1-.26*folds;
        colour.lerp(extensor,.31*slip).lerp(crease,.41*folds);
      }
      if(faces?.length)for(const face of faces){
        const over=face.x*a[0]+face.y*a[1]+face.z*a[2]-face.limit;
        if(over<=-.4)continue;
        const press=(over<.4?square(over+.4)/1.6:over)*face.weight*smooth(one);
        a[0]-=face.x*press;
        a[1]-=face.y*press;
        a[2]-=face.z*press;
      }
    });
  }
}

// The matrix, blade and free margin share a bed with the skin. Distances
// measured down the distal phalanx are relative to its unloaded tip.
const matrix=-12.2;
const margin=left=>left?-1.91:.78;
const alongBlade=(z,left)=>clamp((z-matrix)/(margin(left)-matrix));
const arch=(f,u)=>5.85-.72*square(f-.55)-1.76*u*u-1.3*f**4;

function tipShape(g){
  if(g.tip)return g.tip;
  const {size,p,pts,axes,back}=g;
  let axis=axes[2],up=back[2],side=g.side;
  // The endpoint is the contact point, on the flat part of the
  // opposed thumb's pad, or near the distal end of a pressing digit.
  let tip=pts[3];
  if(opposes(p)){
    for(let j=0;j<4;j++){
      tip=shift(shift(pts[3],axis,5.55*size),up,6.75*size);
      axis=direction(pts[2],tip);
      side=perp(v(-.21,p.slope,-1),axis);up=perp(axis,side);
    }
  }else if(p.nailRoll){
    // Pronating the nail around the last phalanx need not change the
    // flexion plane of the MCP or IP. Keep the joint guides in place.
    side=side.clone().applyAxisAngle(axis,p.nailRoll);
    up=perp(axis,side);
  }
  const bend=p.nailBend;
  const profile=p.contour,nail=profile?.nail;
  const half=nail?.width/2||4.98*size;
  // Map the same material coordinate onto the particular nail. Keep
  // the cropped free edge inside the pad as the matrix moves proximally.
  function axial(z){
    if(!nail||z>=margin(true))return z*size;
    // On a flexed grip the nail fold can approach the distal joint.
    // Taper the collar behind the matrix, leaving the blade full length.
    if(!p.palmDown&&z<matrix)return margin(true)*size-nail.length+.36*(z-matrix);
    return margin(true)*size+(z-margin(true))*nail.length/(margin(true)-matrix);
  }
  const blade=(z,u)=>{
    const f=alongBlade(z,shortNail(p));
    if(nail){
      const sag=nail.radius-sqrt(max(0,square(nail.radius)-square(min(1.12,abs(u))*half)));
      return profile.radii[3]*.92-sag-size*(.68*square(f-.52)+1.24*f**4)-bend*f**3;
    }
    return size*arch(f,u)-bend*f**3;
  };
  // An extended nail meets the object at its free margin. The bone
  // ends inside the pad. Tilt its bed up from the point of contact.
  const offset=shortNail(p)?0:3.78;
  const bedShift=up.clone().multiplyScalar(-offset*size);
  let conform,padShift,marginFit;
  if(p.nailEdge&&nail){
    // Register the underside of the filed margin to a solved contact
    // in the tip frame. Taper the correction through the nail bed and
    // its supporting pulp together. The matrix stays fixed.
    const {normal,tangent,offset,radius,weight,relief,bearing}=p.nailEdge;
    const n=v(...normal).normalize(),t=v(...tangent).normalize();
    const z=margin(false),depth=blade(z,0)+.12-(perp(n,t).dot(side)<0?0:p.bone[15]*1000);
    const marginShift=v(...offset).addScaledVector(axis,-axial(z)).addScaledVector(up,-depth);
    bedShift.lerp(marginShift,weight);
    const soft=radius+p.indent,point=v();
    const edge=v(...offset),lip=edge.dot(t),face=edge.dot(n);
    // On the returning side the free margin is the last part of the
    // finger the cylinder passes. Round off the distal pulp and file
    // the wings into that contour. Fade back into the measured bed
    // before the proximal fold. Preserve the loaded strip itself.
    marginFit=(p,skin)=>{
      const h=p.dot(n)-face;
      const corner=skin?.42:.04;
      const gap=lip-p.dot(t)-(skin?.32:0)-.06*max(0,h);
      const push=gap>=corner?0:gap<=-corner?-gap:square(corner-gap)/(4*corner);
      if(push)p.addScaledVector(t,-weight*push*smooth((13-h)/6));
      if(bearing){
        const gap=bearing(p.x,p.dot(t))-p.dot(n);
        if(gap>0)p.addScaledVector(n,gap);
      }
      return p;
    };
    padShift=n.clone().multiplyScalar(soft+relief(0));
    conform=(x,y,z)=>{
      point.set(x,y,z).sub(tip);
      marginFit(point,true);
      const delta=soft+relief(point.dot(t))-point.dot(n);
      return point.add(tip).addScaledVector(n,weight*max(0,delta));
    };
  }
  const at=(z,u)=>{
    const a=shift(tip,axis,axial(z));
    const w=padShift?p.nailEdge.weight*smooth(1+z/3.6):0;
    a.addScaledVector(bedShift,u*(1-w));
    if(w)a.addScaledVector(padShift,w);
    return a;
  };
  return g.tip={axis,up,side,blade,at,tip,bedShift,axial,half,conform,marginFit};
}

// The thumb's opposition and the angle at the MCP are independent.
// A frame parallel to the nail face travels around the thenar curve.
// The broad base narrows into the proximal shaft, never to a point.
function opposed(section,g,tip){
  const [a,b,c]=g.pts;
  const up=tip.up;
  const betweenEnds=(p,q,r,u)=>lerp(lerp(p,q,u),lerp(q,r,u),u);
  const high=g.girth?shift(tip.at(-14.5,0),tip.axis,-.9):tip.at(-12.3,0);
  const entry=lerp(a,b,.562),out=lerp(b,c,.58);
  for(let i=1;i<=22;i++){
    const t=i/22,pt=betweenEnds(entry,b,out,t);
    const tangent=direction(lerp(entry,b,t),lerp(b,out,t));
    const dorsal=perp(tangent,perp(up,tangent));
    const ball=bell((t-.51)/.235);
    const w=between(12.35,8.9,smooth(t))+.9*ball;
    section(pt,tangent,dorsal,w/g.size,(w+.62)/g.size);
  }
  for(let i=1;i<=20;i++){
    const t=i/20,pt=betweenEnds(out,c,high,t);
    const tangent=direction(lerp(out,c,t),lerp(c,high,t));
    const dorsal=perp(tangent,perp(up,tangent));
    const dist=abs(t-.48);
    const crease=bell((dist-.067)/.03)+.55*bell((dist-.15)/.034);
    const w=8.87-1.04*t+1.34*bell(dist/.24)-.22*crease;
    // Match both radii to the cuticle. The width of a thumb nail can
    // be quite different from that of the narrow part of the shaft.
    const blend=g.girth?smooth((t-.6)/.4):0;
    const r=blend?between(w,(6.46*g.girth[3]/6.5+.22*g.p.indent)/1.075,blend):w;
    const h=w+.41-.5*t;
    const depth=blend?between(h,6.12*between(g.girth[3]/6.5,g.size,.62)-.46,blend):h;
    section(pt,tangent,dorsal,r/g.size,depth/g.size,.29*crease);
  }
}

function flesh(sheet,g){
  const {pts,axes,back,side,size,p,load}=g;
  const [a,b,c,d]=pts;
  const [u,w,t]=axes;
  const n=SIDES,first=sheet.cursor/3;
  const tip=tipShape(g),sense=opposes(p)?-1:1;
  const roll=opposes(p)?0:p.nailRoll||0;
  const cr=cos(g.phase),sr=sin(g.phase),alpha=[0,0,0,0];
  const distalC=cos(g.phase-roll),distalS=sin(g.phase-roll);
  let pad=false;
  const point=v(),radial=v();
  // The soft tissue can be much wider than the matrix, especially on
  // the thumb. Fair the dorsal skin into the proximal nail fold over
  // the last few mm of shaft. Measure along the rolled nail, since a
  // row of the bent joint need not be perpendicular to that axis.
  const matrixAt=g.close&&p.contour&&!opposes(p)?tip.axial(matrix):null;
  let nearMatrix=false;
  function ring(at,axis,up,profile){
    sheet.ring(n,sheet.cursor===first*3);
    const lat=opposes(p)?perp(up,axis):pad&&roll?tip.side:side;
    // Compensate the rolled frame in the angular index so the seam
    // continues along the shaft without twisting the first pulp ring.
    const c=pad?distalC:cr,s=pad?distalS:sr;
    const line=(sheet.cursor/3-first)/n;
    const angles=circle(n);
    for(let j=0;j<n;j++){
      const co=angles[j][0],si=angles[j][1];
      const x=co*c-si*s,y=si*c+co*s;
      profile(x,y,alpha,j);
      const r=alpha[0],h=alpha[1],l=alpha[2],shade=alpha[3];
      let px=at.x+lat.x*r+up.x*h+axis.x*l;
      let py=at.y+lat.y*r+up.y*h+axis.y*l;
      let z=at.z+lat.z*r+up.z*h+axis.z*l;
      if(g.drape&&line<24){
        radial.copy(lat).multiplyScalar(x).addScaledVector(up,y);
        point.set(px,py,z);
        g.drape(point,radial,smooth(1-(line+1)/25));
        px=point.x;py=point.y;z=point.z;
      }
      if(g.detail&&line<30&&!opposes(p)){
        point.set(px,py,z);
        if(g.space){
          radial.copy(lat).multiplyScalar(x).addScaledVector(up,y);
          g.space(point,radial,1,(line+2)/35);
        }else if(line<3){
          point.addScaledVector(u,commissure(g,x,y)*[.75,.36,.10][line]);
        }
        px=point.x;py=point.y;z=point.z;
      }
      if(nearMatrix){
        point.set(px,py,z).sub(tip.tip);
        const length=point.dot(tip.axis)-matrixAt;
        const high=point.dot(tip.up);
        if(length> -5.6&&length<.7&&high>0){
          const u=point.dot(tip.side)/tip.half;
          const weight=smooth((length+5.6)/4.8)*smooth(1-length/.7)
            *smooth((1.06-abs(u))/.54)*smooth(high/4);
          const delta=weight*(tip.blade(matrix,u)+.05-.27*length-high);
          px+=delta*tip.up.x;py+=delta*tip.up.y;z+=delta*tip.up.z;
        }
      }
      // A contact owner can supply its unloaded pad curvature. Use
      // the same profile on the outer skin and the exposed pulp.
      if(pad&&y<0&&p.pulp)z=p.pulp(px,py,z,-y);
      if(pad&&tip.conform){
        const p=tip.conform(px,py,z);
        px=p.x;py=p.y;z=p.z;
      }else if((pad&&!p.localContact&&(p.active||p.indent>0))||p.support){
        const limit=p.support?p.support(px,py):d.z+sense*p.indent;
        const gap=(z-limit)*sense;
        // Round the shoulder of the contact over 0.4 mm. The loaded
        // part lies on the surface, with zero slope at the join.
        const round=gap<=-.2?0:gap>=.2?gap:square(gap+.2)/.8;
        z=limit+sense*round;
      }
      sheet.point(px,py,z,colour,shade);
      if(sheet.uv)sheet.weave(j,n,line*.049+p.d,1.76*size);
    }
  }
  const section=(c,axis,up,r,h,line=0)=>{
    ring(c,axis,up,(x,y,a)=>{
      const soft=max(0,-y);
      a[0]=size*r*x*(1+.053*y*y)*(g.detail?1.075:1);
      a[1]=size*h*y-.82*soft*soft+(g.detail?.46*y:0);
      a[2]=0;
      a[3]=.94+.046*y+.05*bell((1-y)*4);
      colour.copy(skin).lerp(light,.36*soft*soft).lerp(crease,line);
    });
  };
  if(opposes(p))opposed(section,g,tip);
  else if(p.contour){
    const [base,proximal,middle,distal]=g.girth;
    const span=b.distanceTo(c),run=min(12.06*size,.46*span);
    // Fit the DIP and its shaft between the actual hinge and the first
    // skin ring. Running past it turns the surface back into the joint.
    const end=c.distanceTo(d)+(p.palmDown?tip.axial(matrix)-4.35:tip.axial(-14.5)-.35);
    const before=min(7.45*size,.32*span);
    const run2=p.palmDown?before:min(before,.84*end);
    // Taper between the same soft envelopes seen around the tendons.
    // End each shaft tangent to the adjacent joint, even on the short
    // fifth finger and across the rotated thumb metacarpal.
    function shaft(at,dir,up,r){
      section(at,dir,up,r/(1.075*size),(.923*r-.46)/size);
    }
    for(const f of [0,.25,.5,.75]){
      const distance=between((p.d?.35:.61)*a.distanceTo(b),a.distanceTo(b)-run,f);
      shaft(shift(a,u,distance),u,back[0],between(base,proximal,smooth(f)));
    }
    knuckleSkin(ring,g,1,7.83,run);
    for(const f of [.25,.5,.75]){
      shaft(shift(b,w,between(run,span-before,f)),w,back[1],middle*(1-.018*sin(PI*f)));
    }
    nearMatrix=matrixAt!==null;
    knuckleSkin(ring,g,2,6.75,run2,before);
    for(const f of [.25,.5,.75,1]){
      shaft(shift(c,t,between(run2,end,f)),t,back[2],distal*(1-.012*smooth(f)));
    }
  }
  else{
    section(lerp(a,b,p.d?.35:.61),u,back[0],p.d?8.83:9.35,p.d?8.66:9.48);
    section(lerp(a,b,p.d?.50:.663),u,back[0],p.d?8.27:8.79,p.d?8.04:8.98);
    if(p.d)section(lerp(a,b,.63),u,back[0],7.97,7.93);
    const middle=b.distanceTo(c);
    knuckleSkin(ring,g,1,7.83,min(12.06*size,.543*middle));
    section(lerp(b,c,.578),w,back[1],6.87,6.96);
    knuckleSkin(ring,g,2,6.75,min(7.45*size,.362*middle));
  }
  g.pad=sheet.cursor/3;
  pad=true;
  const cuticle=p.contour?[[-14.5,6.46,6.12],[-13.75,6.42,6.12],[-13.1,6.39,6.08],
    [-12.65,6.34,6.11],[-12.35,6.32,6.13],[-12.1,6.31,6.09]]:[];
  for(const [z,r,h] of [...cuticle,[-11.72,6.28,6.19],[-10.95,6.32,6.15],[-9.9,6.51,6.26],
    [-8.4,6.59,6.44],[-6.9,6.57,6.52],[-5.36,6.38,6.42],[-4.35,6.15,6.19],
    [-3.43,5.79,5.64],[-2.7,5.37,5.11],[-1.94,4.86,4.41],[-1.29,4.19,3.72],
    [-.82,3.54,3.03],[-.43,2.79,2.16],[-.18,1.92,1.42],[-.055,1.05,.76]]){
    nearMatrix=matrixAt!==null&&z<matrix+1;
    const progress=smooth(1+z/13);
    const origin=tip.at(z,progress);
    const full=g.detail?bell((z+8.2)/3.55):0;
    const girth=p.contour?between(g.girth[3]/6.5,size,smooth((z+10)/9)):size;
    const lip=p.contour&&shortNail(p)?smooth((-z-1.05)/1.9):smooth((-z-1.9)/1.95);
    const corn=p.left?smooth((z+6)/5):0;
    const collar=opposes(p)&&p.contour?smooth((z+14.5)/3):1;
    ring(origin,tip.axis,tip.up,(x,y,a)=>{
      const soft=max(0,-y);
      // Rounded lateral pulp and a shallow pad under the distal tuft.
      // Pin the ends and the nail bed so loading cannot lever the nail off.
      const lat=girth*r*x*(1+.075*y*y+(p.contour?.021:.061)*full)+x*.22*p.indent;
      const nx=lat/tip.half;
      let high=between(girth,size,.62)*h*y-(.64+.36*full)*soft+.21*y*square(x);
      if(y>0){
        const groove=bell((abs(nx)-1)/.09);
        const fold=.37*bell((abs(nx)-1.12)/.154)-.21*groove;
        const root=p.contour?smooth((z+15-.85*nx*nx)/3.2):smooth((z+12.65)/1.1);
        // Hold the pad under the cropped plate up to its white margin.
        // An earlier rise lets the skin break through at an oblique view.
        const fraction=root*smooth((1.10-abs(nx))/.18)*lip;
        high=between(high+fold,tip.blade(z,nx)-.14,fraction);
        if(p.contour)high+=.24*bell((z+12.14-1.1*nx*nx)/.59)*y*y;
      }
      a[0]=lat;a[1]=high;a[2]=-.15*x*x*progress;
      a[3]=.988-.06*abs(x);
      colour.copy(skin).lerp(warm,.25*collar+.16*progress).lerp(light,between(.36*soft*soft,.47*soft,collar));
      if(p.contour&&y>0)colour.lerp(crease,.11*y*bell((z+12.05-1.15*nx*nx)/.38));
      colour.lerp(pale,(.27+.33*corn+.4*load)*soft);
    });
  }
  const end=tip.at(0,1);
  if(tip.conform)end.copy(tip.conform(end.x,end.y,end.z));
  const minZ=p.support&&!opposes(p)?max(end.z,p.support(end.x,end.y)):undefined;
  const k=sheet.point(end.x,end.y,minZ??(!p.localContact&&p.indent>0&&shortNail(p)&&p.d?d.z+p.indent:end.z),light);
  sheet.weave(0,n,(k-first)/n*.049+p.d,0);
  if(sheet.faces)for(let i=0;i<n;i++)sheet.faces.push(k-n+i,k-n+(i+1)%n,k);
  sheet.join(g.base,Array.from({length:n},(_,i)=>first+i));
  g.ring=first;
  g.end=k;
}

const nailSteps=24;
const nailBeds=[false,true].map(left=>{
  const points=[],n=nailSteps;
  // Cross the proximal fold, lunula, pink bed, and roll under
  // the ivory edge. The corners of each nail are slightly filed.
  const levels=[0,.03,.075,.12,.17,.23,.33,.44,.56,.67,.76,.81,.86,.90,.94,.97,.99,1,1,.99,.95,.86,.80];
  for(let i=0;i<levels.length;i++){
    const f=levels[i];
    for(let j=0;j<=n;j++){
      const x=(2*j-n)/n,round=1-sqrt(max(0,1-x*x));
      const u=x*(.97+.05*sin(PI*f)-.13*f**9);
      const z=between(matrix,margin(left),f)+round*(1.82-3.83*f)+(left?0:.33*x*f);
      const free=smooth((f-(left?.903:.813)+.048*round)*24);
      const q=alongBlade(z,left);
      const moon=smooth((.21-.15*x*x-f)/.064)*smooth(f/.071);
      const rim=bell((f-(left?.887:.811)+.048*round)/.032);
      points.push({z,progress:smooth(1+z/13),lat:4.98*u,height:arch(q,u),flex:q**3,
        bevel:.31*x**8,curve:.57*(1-f)**18,row:i,join:i>0&&j>0,
        tint:bed.clone().lerp(pale,.49*bell((f-.13+.058*x*x)/.08)).lerp(edge,free),
        natural:bed.clone().lerp(crease,.18*x**4).lerp(edge,.53*moon)
          .lerp(warm,.23*rim).lerp(edge,free),
        shade:(i>=18?.79:1)-.1*x*x});
    }
  }
  return points;
});

function nail(sheet,g){
  const {axis,up,side,tip,bedShift,axial,blade,half,marginFit}=tipShape(g);
  const {p,size}=g;
  const thickness=p.bone[15]*1000;
  const lip=p.nailEdge,point=v();
  const normal=lip&&v(...lip.normal).normalize(),tangent=lip&&v(...lip.tangent).normalize();
  const span=p.bone[12]*1000-thickness*.5;
  const across=lip&&perp(normal,tangent);
  const direction=lip&&across.dot(side)<0?-1:1;
  const edge=lip&&v(...lip.offset).add(tip),strip=v();
  // The profile moves with the distal joint. Flex still comes from this
  // particular finger's nail force, including at the filed corners.
  for(const q of nailBeds[shortNail(p)?1:0]){
    const z=axial(q.z),lat=p.contour?half*q.lat/4.98:q.lat*size;
    const high=p.contour?blade(q.z,q.lat/4.98):size*q.height-p.nailBend*q.flex;
    const top=high+(p.contour?.12:.17)-q.bevel-q.curve;
    const h=top-(q.row<17?0:q.row===17?.11:q.row===18?thickness*.78:thickness);
    point.set(tip.x+axis.x*z+bedShift.x*q.progress+side.x*lat+up.x*h,
      tip.y+axis.y*z+bedShift.y*q.progress+side.y*lat+up.y*h,
      tip.z+axis.z*z+bedShift.z*q.progress+side.z*lat+up.z*h);
    if(lip&&q.z>-5){
      // The strip load acts on only part of the plate. Use its
      // tangent and curvature there and blend out to the filed wings.
      const layer=q.row<17?.5:q.row===17?.25:q.row===18?-.25:-.5;
      const dz=z-axial(margin(false)),u=clamp(1+dz/span);
      const height=thickness*(.5+direction*layer)+p.nailBend*(.5*u*u*(3-u)-1);
      const weight=lip.weight*smooth((q.z+5)/3.6)*smooth((half-abs(lat))/(half-500*p.bone[14]));
      point.lerp(strip.copy(edge).addScaledVector(across,direction*lat)
        .addScaledVector(normal,height).addScaledVector(tangent,dz),weight);
    }
    if(marginFit)marginFit(point.sub(tip),false).add(tip);
    const k=sheet.point(point.x,point.y,point.z,g.close?q.natural:q.tint,q.shade);
    if(sheet.faces&&q.join){
      const a=k-nailSteps-2,b=k-nailSteps-1;
      sheet.faces.push(a,k-1,k,a,k,b);
    }
  }
}

// Flaring cortices and separate cartilage ends keep the joint lines
// legible. The thumb starts at its metacarpal, the four other rays at MCP.
function bone(sheet,a,b,side,r){
  const delta=direction(a,b),up=perp(delta,side);
  const across=perp(up,delta);
  for(const [f,k,colour] of [[0,.24,joint],[.024,.72,joint],[.08,1,pearl],
    [.17,.93,pearl],[.32,.64,pearl],[.61,.53,pearl],[.77,.62,pearl],
    [.9,.91,pearl],[.96,.87,pearl],[.99,.55,joint],[1,.13,joint]]){
    const c=shift(lerp(a,b,f),up,.56*sin(f*PI));
    ellipse(sheet,!f,c,across,up,r*k,r*k*.9,colour,.92+.08*f,20);
  }
}

function tendon(sheet,side,points,thick,tint){
  for(let j=0;j<points.length;j++){
    const at=points[j],prev=points[j-1]||at,next=points[j+1]||at;
    const dir=direction(prev,next),up=perp(dir,side);
    const w=(j===0||j===points.length-1?.51:1)*thick;
    ellipse(sheet,!j,at,perp(up,dir),up,w,w*.72,tint,1,10);
  }
}

// Model the exposed fingertip in the same moving section as the nail.
// The load flattens the volar surface against the wire or the neck.
// The nail bed stays attached on the opposite side of the distal tuft.
function pulpSection(sheet,g,tip){
  const {size,p,pts,load}=g,d=pts[3];
  const {at,side,up,blade}=tip;
  const depth=p.bone[17]*1000;
  const outer=p.bone[p.left?18:19]*1000;
  const sense=opposes(p)?-1:1;
  for(let i=0;i<=24;i++){
    const f=i/24,z=-12.35*(1-f);
    const a=at(z,smooth(1+z/13));
    const round=sqrt(max(0,1-square(max(0,2*f-1))));
    const radius=(5.88+.25*load)*size*round*(.78+.22*smooth(f*4));
    sheet.ring(24,!i);
    for(const [u,w] of circle(24)){
      const x=u*radius,lip=smooth((.99-abs(x)/(size*4.98))/.2);
      const pad=(.62*size+depth+outer)*round;
      const roof=blade(z,x/(size*4.98))-.17;
      const bedHeight=between(4.05*size*w,roof,smooth(w*1.7)*lip);
      const y=w<0?w*pad:bedHeight*smooth((-z-1.26)/1.98);
      let px=a.x+side.x*x+up.x*y,py=a.y+side.y*x+up.y*y;
      let pz=a.z+side.z*x+up.z*y;
      if(w<0&&p.pulp)pz=p.pulp(px,py,pz,-w);
      if(tip.conform){
        const edge=tip.conform(px,py,pz);
        px=edge.x;py=edge.y;pz=edge.z;
      }else if(p.active||p.support){
        const limit=p.support?p.support(px,py):d.z+sense*p.indent;
        pz=limit+sense*max(0,sense*(pz-limit));
      }
      const corn=w<-.48&&f>.29||f>.82&&p.left&&p.d;
      sheet.point(px,py,pz,corn?callus:w>0?bed:pulp,.86+.21*load);
    }
  }
}

// Each annular sheath passes from the flanks of the phalanx, across
// the volar tendon bundle, to the other side. The thumb also has an
// oblique band over the proximal phalanx.
function pulley(sheet,at,axis,up,r,width,slant=0){
  const side=perp(up,axis);
  const n=16;
  for(let j=0;j<=n;j++){
    const t=(j/n-.5)*PI,s=sin(t),c=cos(t);
    const pos=shift(shift(shift(at,side,r*.66*s),up,-r*c),axis,slant*s);
    const normal=shift(v(),side,s).addScaledVector(up,-.66*c).normalize();
    ellipse(sheet,!j,pos,axis,normal,width,.37,capsule,.82+.16*c,8);
  }
}

function skeleton(layers,g,base,bonesOnly){
  const {boneLayer,fibres,cushion}=layers;
  const {pts,p,size}=g,[a,b,c]=pts;
  const tip=tipShape(g);
  const distal=shift(tip.at(-5.76,smooth(1-5.76/13)),tip.up,.68*size);
  const chain=[a,b,c,distal];
  const axes=[g.axes[0],g.axes[1],direction(c,distal)];
  const back=axes.map(axis=>perp(axis,opposes(p)?perp(tip.up,axis):g.side));
  const sides=axes.map((axis,j)=>perp(back[j],axis));
  const distance=[7.5,5.85,4.70];
  const tone=min(1,p.ligament*25);
  if(p.d)bone(boneLayer,base,shift(a,axes[0],-1),sides[0],6.7*size);
  for(let j=0;j<3;j++){
    const u=shift(chain[j],axes[j],.61),v=shift(chain[j+1],axes[j],-.61);
    const side=sides[j];
    bone(boneLayer,u,v,side,[5.9,4.81,3.79][j]*size);
    if(bonesOnly)continue;
    const hinge=chain[j],before=axes[j-1]||direction(base,a);
    const neck=colour.copy(capsule).lerp(callus,tone);
    for(const s of [-1,1]){
      const origin=shift(hinge,side,s*[5.9,4.7,3.65][j]*size);
      tendon(fibres,side,[shift(shift(origin,before,-6),side,-s*2),origin,
        shift(shift(origin,axes[j],5),side,-s*1.8)],.95*size,neck);
    }
    if(j||p.d){
      const dir=lerp(before,axes[j],.5).normalize(),up=perp(dir,side);
      pulley(fibres,hinge,dir,up,(distance[j]+1.39)*size,j===2?1.04:1.37);
      if(j<2)pulley(fibres,lerp(u,v,.49),axes[j],back[j],
        (.77*distance[j]+1.57)*size,j?2.01:3.45,p.d?0:3.3);
    }
  }
  if(bonesOnly)return;
  // Flexor profundus reaches the distal phalanx through the divided
  // superficialis. Its two slips wrap to the sides of the middle shaft.
  // The thumb has a single long flexor.
  const start=p.d?base:shift(a,axes[0],-10);
  for(const i of (p.d?[0,-1,1]:[0])){
    const f=i?p.shallow:p.deep;
    const tension=colour.copy(i?band:cord).lerp(i?taut:pull,min(1,f/15));
    const origin=shift(shift(start,back[0],i?-7:-5),sides[0],i*.72);
    const route=[origin];
    for(let j=0;j<(i?2:3);j++){
      const radius=distance[j]*size+(i&&!j?1.39:0);
      const e=shift(chain[j],sides[j],i*(j?2.14:.75)*size);
      const previous=back[j-1]||back[0];
      route.push(shift(shift(e,previous,-radius),axes[j-1]||axes[0],-3.3));
      route.push(shift(e,lerp(previous,back[j],.5).normalize(),-radius));
      route.push(shift(shift(e,back[j],-radius),axes[j],3.3));
      const mid=lerp(chain[j],chain[j+1],j===2?.48:.54);
      if(i&&j){
        route.push(shift(shift(mid,sides[j],i*2.67*size),back[j],-2*size));
      }else{
        route.push(shift(shift(mid,sides[j],i*1.78*size),back[j],-radius*(j===2?.57:.73)));
      }
    }
    tendon(fibres,sides[1],route,(i?.83:1.23)*size,tension);
  }
  // The central slip terminates on the middle phalanx. Paired
  // lateral bands reunite on the distal phalanx. The thumb's long
  // extensor continues over its single interphalangeal joint.
  const top=(j,t,r)=>shift(lerp(chain[j],chain[j+1],t),back[j],r*size);
  const dorsal=[shift(start,back[0],5),top(0,0,6.9),top(0,.48,4.34),
    top(0,.9,5.32),top(0,1,5.66),top(1,0,5.66),top(1,.22,3.81)];
  const end=[top(1,1,4.62),top(2,0,4.62),top(2,.42,2.57)];
  if(!p.d)dorsal.push(top(1,.52,3.2),...end);
  tendon(fibres,sides[1],dorsal,1.34*size,joint);
  if(p.d){
    for(const s of [-1,1]){
      const along=(j,t,w,r)=>shift(top(j,t,r),sides[j],s*w*size);
      const band=[dorsal[2],along(0,.7,2.46,3.65),along(0,.93,4.11,3.5),
        along(1,.04,4.37,3.63),along(1,.36,3.25,2.94),
        along(1,.68,1.59,3.68),...end];
      tendon(fibres,sides[1],band,.89*size,joint);
    }
  }
  pulpSection(cushion,g,tip);
}

// One skin from forearm to fingertips. Each hand has a radial opening
// for the thumb and four pairs of arcs at the heads of the metacarpals.
// A web is shared by both adjacent fingers, including the fold between
// them. Indexing does not depend on pose.
const WING=4*HALF-6*WEB, RIM=WING*2;
const arcEnds=[0,HALF-WEB,2*HALF-3*WEB,3*HALF-5*WEB,WING];

// Where the web between thumb and index is sewn, for the right and the left
// hand. The free edge runs from the volar side of the index to the side of
// the thumb that faces it: column `face` of the thumb meets the border `lag`
// columns further on. The web reaches `rise` mm along the index around
// column `volar`. `bound` is the freedom of the skin over the carpus.
// The short muscles of the thumb arise from the wrist crease and across the
// radial half of the palm: the opening starts there, `heel` columns farther
// into the palm, and the muscle stands `full` mm out towards the little finger.
const webbing=[{face:18.5,lag:8,volar:-13,rise:14,bound:.8,heel:18,full:8},{face:22,lag:-3,volar:-10,rise:20,bound:.6,heel:6,full:0}];

// The transverse profile is fixed in its own section plane. Transport
// that plane with the radial twist before the web and skin relax.
const palmProfiles=[false,true].map(left=>
  [[-.58,31,23],[-.39,30,21],[-.25,29,20],[-.13,27,19],
    [-.065,26.5,18.5],[0,27,18.7],[.05,27.4,18.7],[.08,28,18.7],[.133,29.6,19],
    [.219,32,19.1],[.302,34.7,18.5],[.39,36.8,17.9],[.478,37.8,17.1],
    [.55,38.2,16.4],[.623,38.55,15.5],[.686,38.6,14.5]].map(([f,r,h])=>{
    const profile=[],flat=smooth(f/.75);
    for(let i=0;i<RIM;i++){
      const j=min(i,RIM-i),a=2*PI*i/RIM;
      // Round at the wrist, then flatten and redistribute along the
      // transverse arch. The two pads flank a shallow palmar hollow.
      const linear=1-2*j/WING;
      const x=between(cos(a),linear,flat*.86);
      const y=Math.sign(sin(a))*max(0,1-abs(x)**(2.2+1.5*flat))**.48;
      const radial=x*(left?-1:1);
      const thenar=bell((f-.385)/.315)*bell((radial-.64)/.45);
      const hypothenar=bell((f-.46)/.39)*bell((radial+.68)/.36);
      const inside=max(0,-y),outside=max(0,y);
      const ridge=-outside*bell((f-.77)/.43)*cos(PI*(x*4/(.52+f*.61)+.04));
      const life=bell((f-.57+.19*radial-.37*radial**2)/.017);
      const fold=inside*(.42*life+.64*bell((f-.075-.025*x)/.018));
      const z=h*y-inside*((left?5.6:11.8)*thenar+4.9*hypothenar)+.49*ridge+fold;
      const tuck=left?0:10*bell((1-x)/.2)*smooth((f-.365)/.3);
      const tint=skin.clone().lerp(light,.37*inside).lerp(warm,.2*thenar).lerp(crease,.39*fold);
      profile.push({x:r*x-tuck,z,tint,shade:.99+.06*ridge});
    }
    return {f,profile};
  }));

function web(sheet,rays,wrist,centre,axis,span,normal,left,reach,carpus,sewn){
  const digits=(left?[4,3,2,1]:[1,2,3,4]).map(i=>rays[i]);
  for(const g of digits){g.phase=0;g.base=[];}
  const thumb=rays[0],rings=[];
  // The opposed first metacarpal leaves through the volar surface.
  // The leading one departs sideways through the radial border.
  const wraps=opposes(thumb.p),detail=thumb.detail;
  const open=thumb.p.palmDown||(!wraps&&detail);
  // When both thumbs oppose the fingers, reflect the same volar
  // opening and thenar pad across the wrist on the second hand.
  const mirrored=wraps&&!left&&!open;
  if(open)thumb.space=firstSpace(thumb,rays[1]);
  const heel=open&&sewn?sewn.heel:0;
  const cols=open?28+heel:24;
  const start=open?(left?WING-15:RIM-13-heel):left?WING:mirrored?RIM-cols:RIM-13;
  const volar=(left||mirrored)&&!open;
  const first=volar||heel?5:7,last=volar?13:15;
  // Draw the end of the opening out towards the knuckle of the index.
  const glide=(rim,u)=>rim.forEach((k,i)=>{
    const column=left?WING-i:i>WING?i-RIM:i;
    const q=axis.clone().multiplyScalar(sewn.rise*u*bell((column-sewn.volar)/9));
    sheet.positions[3*k]+=q.x;sheet.positions[3*k+1]+=q.y;sheet.positions[3*k+2]+=q.z;
  });
  for(const {f,profile} of palmProfiles[volar?1:0]){
    const mid=f>0?lerp(wrist,centre,f):shift(wrist,reach,-f*100);
    const tangent=lerp(reach.clone().negate(),axis,smooth((f+.34)/.59)).normalize();
    // The opposing CMC stays near the radius while the four knuckles
    // fan out. Distribute the twist along the palm instead of swinging
    // the thumb socket with every change of the fingerboard angle.
    const side=lerp(carpus,span,smooth((f-.35)/.38));
    const dorsal=perp(tangent,side),across=perp(dorsal,tangent);
    const rim=[];
    for(let i=0;i<RIM;i++){
      const base=profile[mirrored||open&&left?cycle(WING-i,RIM):i];
      let {x,z,tint,shade}=base;
      if(mirrored)x=-x;
      if(detail){
        const width=smooth((f+.17)/.7);
        const back=smooth(z/12)*width;
        const radial=x/38;
        const tendon=back*(.5+.5*cos(PI*(radial*4/(.63+.54*f)+.04)))**3;
        const vein=back*(bell((radial-.26+.16*sin(f*7))/.064)
            +.73*bell((radial+.51-.58*f)/.055));
        if(open)x*=(1+.068*width)*(left?-1:1);
        z+=1.25*tendon+.52*vein+1.27*back*(1-radial*radial);
        tint=colour.copy(tint).lerp(extensor,.33*tendon).lerp(vessel,.29*vein);
        shade*=1+.043*tendon-.086*vein;
      }
      rim.push(sheet.point(mid.x+across.x*x+dorsal.x*z,mid.y+across.y*x+dorsal.y*z,
        mid.z+across.z*x+dorsal.z*z,tint,shade));
      sheet.weave(i,RIM,f*3.6,5.9);
    }
    const m=rings.length;
    if(sewn&&m===last)glide(rim,1);
    if(m)sheet.join(rings[m-1],rim,start,m>first&&m<=last?cols:0);
    rings.push(rim);
  }

  const free=j=>between(sewn.bound,1,.5*(1+cos(2*PI*(j-sewn.face)/SIDES)));

  // Continue the radial border over the trapezium and around the
  // first metacarpal. A least-squares rotation registers this perimeter
  // with the nail plane, without a discrete seam jump as the thumb turns.
  const hole=[];
  const at=(i,j)=>rings[i][cycle(start+j,RIM)];
  for(let j=0;j<cols;j++)hole.push(at(first,j));
  for(let i=first;i<last;i++)hole.push(at(i,cols));
  for(let j=cols;j>0;j--)hole.push(at(last,j));
  for(let i=last;i>first;i--)hole.push(at(i,0));
  const [a,b]=thumb.pts,root=lerp(a,b,.38);
  const along=thumb.axes[0];
  // The first dorsal interosseous and adductor fill the triangular
  // interval between metacarpals I and II. The skin follows the free
  // edge out toward both heads when the thumb opposes the fingers.
  if(wraps&&thumb.girth){
    const arch=direction(b,rays[1].pts[0]).projectOnPlane(along).normalize();
    thumb.drape=(point,radial,u)=>{
      const web=smooth((radial.dot(arch)+.18)/1.18);
      point.addScaledVector(normal,-12*web*u);
      point.addScaledVector(axis,4*web*u);
    };
  }
  const side=perp(wraps?tipShape(thumb).up:thumb.back[0],along),up=perp(along,side);
  let c=0,s=0;
  // Sample the complete opening. Its dorsal border extends across
  // the first dorsal interosseous almost to the second metacarpal.
  const seams=Array.from({length:SIDES+1},(_,j)=>Math.round(j*hole.length/SIDES));
  const outline=seams.slice(0,SIDES).map((offset,j)=>{
    const k=hole[offset];
    const q=sheet.at(k),d=q.clone().sub(root);
    const x=d.dot(side),y=d.dot(up),[u,w]=circle(SIDES)[j];
    c+=x*u+y*w;s+=y*u-x*w;
    return q;
  });
  thumb.phase=Math.atan2(s,c);
  let prev=hole,loose;
  if(sewn){
    for(let j=0;j<=SIDES;j++)
      seams[j]=Math.round((j+sewn.lag*.5*(1+cos(2*PI*(j-sewn.face)/SIDES)))*hole.length/SIDES);
    for(let j=0;j<SIDES;j++)outline[j].copy(sheet.at(hole[cycle(seams[j],hole.length)]));
    if(sheet.faces){
      loose=[];
      for(let j=0;j<SIDES;j++)for(let k=seams[j];k<seams[j+1];k++)
        loose.push([hole[cycle(k,hole.length)],free(j)]);
      (sheet.webs??=[]).push(loose);
    }
  }
  for(const [f,t,r,h] of [[.15,.12,18,16],[.21,.27,17,16],[.28,.47,16.5,15.7],
      [.34,.66,15.3,15],[.405,.83,14.1,14.4],[.49,.96,12.7,13.1],[.561,1,12,12.25]]){
    const mid=lerp(a,b,open?f:wraps?.23+.58*f:.561),rim=[];
    for(let j=0;j<SIDES;j++){
      const angle=2*PI*j/SIDES+thumb.phase,x=cos(angle),y=sin(angle);
      const pt=shift(shift(mid,side,r*x),up,h*y-1.78*max(0,-y));
      if(open){
        const radial=side.clone().multiplyScalar(x).addScaledVector(up,y);
        thumb.space(pt,radial,t,0);
        const dorsal=max(0,radial.dot(normal));
        const bridge=4*t*(1-t);
        const inset=outline[j];
        // Roll out of the carpal arch over the thumb abductor. On
        // the underside the thenar pad sweeps down and back in.
        pt.lerp(inset,1-t);
        pt.addScaledVector(normal,bridge*(dorsal*6.4-2.2*max(0,-radial.dot(normal))));
        pt.addScaledVector(span,(left?-1:1)*bridge*(3.5+2*dorsal));
        if(heel){
          const ulnar=left?1:-1,w=t**.6;
          pt.addScaledVector(span,ulnar*sewn.full*4*w*(1-w)*smooth(ulnar*radial.dot(span)));
        }
      }else if(!wraps){
        pt.lerp(outline[j],1-t);
        // Arch the web before it meets the index. Lofting it straight
        // through the knuckle makes a fold during a rest stroke.
        const web=4*t*(1-t)*bell((j-20)/5.4);
        pt.addScaledVector(axis,-8*web).addScaledVector(normal,6*web).addScaledVector(span,3*web);
      }else{
        pt.lerp(outline[j],1-t);
        if(thumb.drape){
          const radial=side.clone().multiplyScalar(x).addScaledVector(up,y);
          thumb.drape(pt,radial,smooth(t));
          pt.addScaledVector(normal,-10*t*(1-t)*smooth(-radial.dot(normal)));
        }
      }
      const flesh=max(0,-y);
      colour.copy(skin).lerp(light,.24*flesh).lerp(warm,.17*bell((t-.4)/.35));
      rim.push(sheet.point(pt.x,pt.y,pt.z,colour,.96+.05*y));
      sheet.weave(j,SIDES,t*.84,2.9);
    }
    if(prev===hole){
      // Join two or three edges of the palm to each edge of the
      // narrowing first ray. Keep the whole boundary watertight.
      if(sheet.faces)for(let j=0;j<SIDES;j++){
        const n=(j+1)%SIDES,a=seams[j],b=seams[j+1];
        const on=k=>hole[cycle(k,hole.length)],m=on(a+1);
        sheet.faces.push(on(a),m,rim[j],m,rim[n],rim[j]);
        for(let k=a+1;k<b;k++)sheet.faces.push(on(k),on(k+1),rim[n]);
      }
    }else sheet.join(prev,rim);
    if(loose&&t<.9)rim.forEach((k,j)=>loose.push([k,free(j)]));
    prev=rim;
  }
  thumb.base=prev;

  // Bring the transverse arch into the four knuckles. Rotate each
  // cross-section only gradually onto its proximal phalanx.
  prev=rings[rings.length-1];
  const distal=prev;
  for(const [l,turn,dist] of [[-22,0,0],[-16,.04,.08],[-11,.12,.26],[-6,.26,.47],
    [-2,.43,.63],[1,.61,.76],[4,.8,.87],[7,.94,.95],[10,1,1]]){
    const rim=[];
    const knuckle=(g,q)=>{
      const lateral=lerp(span,g.side,turn).normalize();
      const back=lerp(normal,g.back[0],turn).normalize();
      const dir=l>0?g.axes[0]:axis;
      const center=shift(g.pts[0],dir,l);
      const [x,y]=circle(SIDES)[cycle(q)];
      const width=between(open?11.55:10.4,(open?10.15:9.1)*g.size,dist);
      const cap=1.41*bell((l+1)/5);
      const height=between(13.8,9.05*g.size,dist);
      const crest=cap*max(0,y)**2+.59*bell(x/.2)*max(0,y);
      const z=height*y-.81*max(0,-y)+crest;
      const point=shift(shift(center,lateral,x*width),back,z);
      point.addScaledVector(dir,-.72*x*x+1.89*max(0,-y));
      if(detail){
        point.addScaledVector(g.axes[0],smooth((l+10)/20)*commissure(g,x,y));
        point.addScaledVector(back,max(0,y)*(2.12*bell((l+2)/6)+.93*bell(x/.34)));
      }
      return point;
    };
    for(let j=0;j<RIM;j++){
      const h=min(j,RIM-j),sign=j<=WING?1:-1;
      const i=h<=arcEnds[1]?0:h<=arcEnds[2]?1:h<=arcEnds[3]?2:3;
      const g=digits[i],q=sign*(h-arcEnds[i]+(i?WEB:0));
      const point=knuckle(g,q);
      const fork=i<3&&h===arcEnds[i+1],t=sign*WEB;
      if(fork)point.lerp(knuckle(digits[i+1],t),.5);
      if((!left&&i===0||open&&left&&i===3)&&l<0){
        const x=circle(SIDES)[cycle(q)][0];
        const side=left?-1:1;
        point.addScaledVector(span,-side*5*bell((1-side*x)/.3)*smooth(-l/20));
      }
      const y=circle(SIDES)[cycle(q)][1];
      if(detail&&l<0){
        // MC V ends well behind MC III. A single row a fixed distance
        // behind every head would fold back into the heel of the hand.
        // Trace each ray from the last carpal section to its own head.
        const root=sheet.at(distal[j]),u=(l+28)/28;
        const run=max(4,point.clone().sub(root).dot(axis)-l);
        const mid=point.clone().addScaledVector(axis,-l);
        point.copy(root).lerp(mid,smooth(u)).addScaledVector(axis,run*u*(1-u)*(1-2*u));
        const relief=max(0,y)*bell(circle(SIDES)[cycle(q)][0]/.34);
        point.addScaledVector(normal,4*u*(1-u)*relief*.72);
      }else if(l< -6)point.lerp(shift(sheet.at(prev[j]),axis,6),.74*(l+6)/-16);
      colour.copy(skin).lerp(warm,.35*bell(l/7)).lerp(light,.37*max(0,-y));
      if(detail)colour.lerp(knuckleTint,.33*bell((l-3)/5)*max(0,y)).lerp(extensor,.24*bell((l+9)/6)*max(0,y));
      const shadow=detail?smooth((l+10)/18):1;
      const k=sheet.point(point.x,point.y,point.z,colour,.99-(fork?.22*shadow:0)+.045*y);
      sheet.weave(j,RIM,(l+100)/27.8,6.2);
      if(l===10){
        g.base[cycle(q)]=k;
        if(fork)digits[i+1].base[cycle(t)]=k;
      }
      rim.push(k);
    }
    if(sewn&&l<0)glide(rim,.9*square(l/24));
    sheet.join(prev,rim);prev=rim;
  }
  for(let j=0;j<3;j++){
    const a=digits[j],b=digits[j+1];
    const low=sheet.at(b.base[SIDES-WEB]),high=sheet.at(b.base[WEB]);
    for(let k=1-WEB;k<WEB;k++){
      const arch=1-square(k/WEB);
      const p=lerp(low,high,.5*(1+k/WEB));
      p.addScaledVector(axis,2*arch);
      const id=sheet.point(p.x,p.y,p.z,warm,.83-.1*arch);
      sheet.weave(arcEnds[j+1],RIM,4+.04*k,6.2);
      a.base[HALF-k]=b.base[cycle(k)]=id;
    }
  }
}

function palm(layers,rays,cut,arm,fullSleeve,softWeb,bentElbow){
  const {skinLayer,cloth}=layers;
  const [thumb,index,middle,ring,little]=rays.map(r=>r.pts[0]);
  const left=rays[0].p.left,centre=lerp(middle,ring,.45);
  const {wrist,elbow}=arm;
  const axis=direction(wrist,centre);
  const normal=perp(axis,left?direction(index,little):direction(little,index));
  const span=perp(normal,axis);
  const carpus=left&&opposes(rays[0].p)?perp(perp(axis,X),axis):span;
  const reach=direction(wrist,elbow);
  const roots=[shift(thumb,axis,-9)];
  const radial=left?-1:1;
  if(cut){
    const {boneLayer}=layers;
    const top=perp(axis,carpus);
    const at=(x,y,z)=>shift(shift(shift(wrist,carpus,x*radial),axis,y),top,z);
    for(let j=0;j<4;j++)roots.push(at([14,3,-7,-16][j],[26,25,24,22][j],1.6-abs(j-1)*.91));
    // Distal and proximal rows of carpal bones. The pisiform lies
    // palmar to the triquetrum. The radius is on the thumb side.
    for(const [x,y,z,w,h,length] of [[-12,18,0,9,8,7],[2,17,1,7,9,8],
      [13,17,1,5.1,6,6],[22,15,-2,6,6.5,7],[13,5,0,9.6,7,6],
      [-2,4,1,8,7,6],[-15,5,0,6.8,7,5.8],[-16,6,-9,5,4.8,5.1]]){
      const jointAt=x===22?lerp(at(x,y,z),thumb,.44):at(x,y,z);
      for(let j=0;j<=10;j++){
        const f=j/10,k=sin(PI*f)**.63;
        const c=shift(jointAt,axis,(2*f-1)*length);
        ellipse(boneLayer,!j,c,carpus,top,k*w,k*h,j<2||j>8?joint:pearl);
      }
    }
    for(const sign of [-1,1]){
      const end=at(10.5*sign,-2,0);
      bone(boneLayer,shift(end,reach,62),end,carpus,sign===1?12.2:8.5);
    }
  }else web(skinLayer,rays,wrist,centre,axis,span,normal,left,reach,carpus,softWeb&&webbing[left?1:0]);

  const thumbPose=rays[0].p;
  if(cloth.mesh.visible||layers.forearm?.mesh.visible)
    sleeve(cloth,arm,reach,carpus,thumbPose.palmDown,thumbPose.contour&&!thumbPose.palmDown,layers.forearm,fullSleeve,bentElbow);
  return roots;
}

// Round the sleeve over the outside of the joint. Both straight parts
// meet the bend tangentially. Transport each cuff meridian continuously
// around the bend so that pronation never swaps the sleeve's two sides.
// Sleeve rows are indexed by the fixed weave coordinate, even while
// the elbow moves. Only the pinch follows flexion.
const ripples=new Map();
// Drawing sizes [mm]: how far the ulna reaches past the joint, half the
// width of the cloth there and the distance between two of its folds.
const ULNA=27,LOOSE=46,PLEAT=24;
const least=(a,b,soft)=>.5*(a+b-Math.hypot(a-b,soft));
function sleeve(fade,{wrist,elbow,shoulder,closeUp},reach,span,palmDown,raised,cloth=fade,full=false,bent=false){
  const upper=direction(elbow,shoulder),turn=perp(reach,upper);
  const angle=reach.angleTo(upper);
  // Seventy millimetres of rounding cut off the corner that a strongly
  // bent elbow stands in.
  const radius=bent?38:69,run=radius*Math.tan(angle/2);
  const start=shift(elbow,reach,-run);
  const inside=perp(turn,reach),center=shift(start,inside,radius);
  const outer=perp(reach,span),lateral=perp(outer,reach);
  const fore=wrist.distanceTo(elbow)-run;
  // The weave follows material coordinates independent of the elbow
  // angle when the viewer first opens or resumes a take.
  let first=true;
  function section(at,z,r,h,mat,rotation=0,fold=0){
    // Looking back along the hand, a ghost of the upper sleeve would
    // lie across the selected pad. End it at the elbow for a close-up.
    const opacity=full?1:closeUp?1-smooth((z-205)/110):raised?1-smooth((z-315)/165):1-smooth((z-120)/293);
    const xAxis=lateral.clone().applyAxisAngle(turn,rotation);
    const yAxis=outer.clone().applyAxisAngle(turn,rotation);
    const inward=inside.clone().applyAxisAngle(turn,rotation);
    const dx=xAxis.dot(inward),dy=yAxis.dot(inward);
    cloth.ring(64,first);first=false;
    const ring=circle(64);
    if(!ripples.has(z))ripples.set(z,ring.map(([x,y])=>mat===coat?
      .78*(sin(12*x+z*.04)*sin(9*y-z*.05)+.45*cos(15*x+1.7*y+.097*z)):.18*sin(19*x+12*y)));
    const ripple=ripples.get(z);
    for(let j=0;j<64;j++){
      const x=ring[j][0],y=ring[j][1];
      // Pressed flat where the wool turns under at the cuff. An
      // unattenuated fold can put the rolled edge inside the shirt.
      const pressed=(raised||palmDown)&&mat===coat?smooth((z-50)/7):1;
      const amp=pressed*ripple[j]+(fold?fold*(.3+.7*max(0,x*dx+y*dy))*sin(rotation*(full?10:16)+4*x+3*y):0);
      const a=r?x*(r+1.6*amp):0,b=h?y*(h+amp):0;
      cloth.point(at.x+a*xAxis.x+b*yAxis.x,at.y+a*xAxis.y+b*yAxis.y,
        at.z+a*xAxis.z+b*yAxis.z,mat,(.91+.11*amp)*(z===33?.72:1),opacity);
      cloth.weave(j,64,z/35,7);
    }
  }
  // Outside, the cloth lies over the end of the ulna. In the crook the
  // forearm and the upper arm press flat against each other, and the
  // length of cloth that the inner side has to spare lies in folds,
  // which run out from the crook and die away over the elbow.
  function elbowCloth(){
    const half=angle/2,flat=radius+LOOSE;
    const apex=Math.atan2(run+ULNA,radius),peak=Math.hypot(run+ULNA,radius)+6;
    const outward=a=>{
      const corner=least(flat/max(.2,cos(a)),flat/max(.2,cos(angle-a)),14);
      // Round over the tip, open to both sides of it and level with the
      // straight parts where the bend begins and ends.
      const tip=max(flat,peak*cos(a-apex))+160*smooth((abs(a-apex)-.3)/.7);
      const ends=smooth(a/.25)*smooth((angle-a)/.25);
      return LOOSE+ends*(least(corner,tip,14)-flat);
    };
    const spare=LOOSE*angle/(radius*angle+110);
    // Above the bend the crook draws slanting folds round the inner side
    // of the upper arm, and short ones run down from the armhole. They
    // stay with the cloth: z is its own length, b goes round from the crook.
    const crease=phase=>2.75*sqrt(square(sin(phase/2))+.035)-1.95;
    const pull=(z,b)=>{
      const w=z-315,wave=sin(w/31+2*sin(b))+.6*sin(w/17-1.4*cos(b));
      return (1.9+1.9*min(1,angle/1.6))*smooth((w-14)/52)*(1-smooth((w-92)/62))*sqrt(.5+.5*cos(b))
          *crease(2*PI*(w+31*b)/(42+.15*w)+.6*wave)
        +2.7*smooth((w-122)/52)*(1-smooth((w-184)/30))*crease(5*b+.026*w+.7*sin(2*b)+.5*wave);
    };
    const row=(at,z,r,h,a,u,s)=>{
      const xAxis=lateral.clone().applyAxisAngle(turn,a);
      const yAxis=outer.clone().applyAxisAngle(turn,a);
      const inward=inside.clone().applyAxisAngle(turn,a);
      const crook=radius-4+u/Math.tan(max(.2,half)),point=u?1:outward(a)/LOOSE;
      const ring=circle(64);
      cloth.ring(64);
      if(!ripples.has(z))ripples.set(z,ring.map(([x,y])=>
        .78*(sin(12*x+z*.04)*sin(9*y-z*.05)+.45*cos(15*x+1.7*y+.097*z))));
      for(let j=0;j<64;j++){
        const [x,y]=ring[j],wave=ripples.get(z)[j];
        const q=v().addScaledVector(xAxis,x*(r+1.6*wave)).addScaledVector(yAxis,y*(h+wave));
        let deep=q.dot(inward),side=q.dot(turn);
        const i=max(-1,min(1,deep/LOOSE)),slack=max(0,(i+.35)/1.35);
        const phase=2*PI*s*(1+.3*i)/PLEAT+.8*sin(s/29+1.3)+.6*sin(side/22+.7);
        const crest=2*abs(sin(phase/2))-1;
        const fold=.75*PLEAT/PI*sqrt(spare*slack)*Math.exp(-square(s/62))*crest
          +(z>315?pull(z,Math.atan2(side,deep)):0);
        deep*=1+fold/LOOSE;side*=1+fold/LOOSE;
        let pressed=0;
        if(deep>0){
          const held=least(deep,crook,8);
          pressed=square(clamp(deep/LOOSE))*(deep-held);
          deep-=pressed;side*=1+.12*pressed/LOOSE;
        }else{
          const f=smooth(-deep/LOOSE);
          deep*=1+(point-1)*f;side*=1-.22*(point-1)*f;
        }
        cloth.point(at.x+deep*inward.x+side*turn.x,at.y+deep*inward.y+side*turn.y,
          at.z+deep*inward.z+side*turn.z,coat,
          (.91+.08*wave)*(1+.05*fold)*(1-.45*smooth(pressed/16)));
        cloth.weave(j,64,z/35,7);
      }
    };
    for(let j=1;j<=14;j++){
      const t=j/14,u=(fore-137)*(1-t);
      row(shift(wrist,reach,fore-u),137+68*t,45.6+1.4*t,41+5*t,0,u,-u-half*radius);
    }
    for(let j=1;j<=44;j++){
      const t=j/44,a=t*angle;
      row(shift(center,inside.clone().applyAxisAngle(turn,a),-radius),205+110*t,47+t,46,a,0,(a-half)*radius);
    }
    const length=last.distanceTo(shoulder);
    for(let j=1;j<=48;j++){
      const t=.93*j/48,u=t*length,low=min(1,t/.31),high=max(0,t-.31);
      row(lerp(last,shoulder,t),315+t*230,48+6*low+15.6*high,46+5*low+11.3*high,angle,u,half*radius+u);
    }
  }
  // Turn the cuff back down the inside. The cutaway exposes this
  // lining and the forearm ends inside it, behind the wrist bones.
  for(const [z,r,h,mat] of [[68,0,0,coat],[66,28,21,coat],[37,26,18,coat],
    [29,25,17,shirt],[28,25,17,shirt],[29,31,22,shirt],[30,32,23.5,shirt],
    [31,32.3,24.1,shirt],[32,32.25,24,shirt],[33,32,23.7,shirt],[34,32.4,24,shirt],
    [38,33,24.4,shirt],[42,33.5,25,shirt],[49,34,25.5,shirt],[50,35,27,coat],
    [51,37,28.1,coat],[52,37.7,28.7,coat],[54,38,29,coat],[57,37.6,28.9,coat],
    [63,37,29.3,coat],[73,39,31,coat],[85,41,33,coat],[96,42,35,coat],
    [113,44,37,coat],[137,45.6,41,coat]]){
    section(shift(wrist,reach,z),z,r,h,mat);
  }
  const last=shift(elbow,upper,run);
  if(bent)elbowCloth();
  else{
  section(shift(wrist,reach,.5*(fore+137)),170,47,44,coat);
  const bends=full?44:28;
  for(let j=0;j<=bends;j++){
    const t=j/bends,a=t*angle,f=sin(PI*t);
    const at=shift(center,inside.clone().applyAxisAngle(turn,a),-radius);
    section(at,205+110*t,48+2*f,45+3*f,coat,a,full?1.9*f*f:2.6*f);
    if(!j&&cloth!==fade){
      // Share only the boundary ring. Keep the cuff and forearm opaque.
      cloth=fade;
      first=true;
      section(at,205,48,45,coat,a);
    }
  }
  }
  // Like the cello study, fade the arm as it leaves the field of interest.
  if(!bent)for(const [t,r,h] of [[.1,49,47],[.2,52,49],[.31,54,51],[.43,56,52]]){
    section(lerp(last,shoulder,t),315+t*230,r,h,coat,angle);
  }
  if(full){
    // Continue over the deltoid. A round cap lets the arm swivel into
    // the coat even when the elbow comes up level with the shoulder.
    if(!bent)for(const t of [.54,.65,.76,.85,.93]){
      section(lerp(last,shoulder,t),315+t*230,47+18*t,44+15*t,coat,angle);
    }
    for(let j=0;j<=16;j++){
      const a=j*PI/32;
      section(shift(shoulder,upper,54*sin(a)),545+62*a,65*cos(a),59*cos(a),coat,angle);
    }
  }else if(raised)for(const t of [.55,.67,.79]){
    section(lerp(last,shoulder,t),315+t*230,52+10*t,48+10*t,coat,angle);
  }
}

// The lower edge is broad over the heel and narrows into the little
// finger. Indent the skin locally at each contact.
function palmSkin(sheet,start,rest){
  const {positions:p}=sheet;
  const {edge,u,gap,contacts}=rest;
  for(let i=start;i<sheet.cursor;i+=3){
    const [x,z]=edge(p[i+1]);
    if(p[i+2]>z+gap+4)continue;
    const dx=p[i]+x;
    let height=z+gap+min(3,.035*dx*dx);
    for(const c of contacts){
      const dy=p[i+1]-c.y;
      if(abs(dy)<4)height+=c.indent*(1-dy*dy/16)**2;
    }
    const lift=height-p[i+2];
    p[i+2]+=.5*u*(lift+sqrt(lift*lift+.09));
  }
}

function pressurePads(sheet,{contacts}){
  for(const {x,y,z,indent,load} of contacts){
    const depth=max(.5,6.5-indent);
    // Show the two 6.5 mm patches used in the normal contact solve.
    for(const sign of [-1,1])for(let i=0;i<=8;i++){
      const f=i/8,b=sin(f*PI)**.4;
      const centre=v(x+sign*3.25,y,z+indent+depth*f);
      ellipse(sheet,!i,centre,X,v(0,1,0),3.25*b,2*b,
        colour.copy(pulp).lerp(callus,min(1,load*2)),.7+.45*b);
    }
  }
}

// Short-range ambient occlusion in the finger gaps. Approximate the
// neighbours with the moving joint segments. The redder indirect light
// in a closed web lifts as soon as the fingers spread apart.
function interdigit(sheet,rays){
  const p=sheet.positions,c=sheet.colours,bounds=[],span=3*SIDES*3;
  for(const g of rays){
    // Bound nearby skin rings together, after web smoothing and pad contact.
    // Reuse the same bounds for every neighbouring joint.
    const start=3*g.ring,end=3*g.end;
    for(let first=start,i=0;first<end;first+=span,i+=6){
      const limit=min(first+span,end);
      let x0=p[first],x1=x0,y0=p[first+1],y1=y0,z0=p[first+2],z1=z0;
      for(let k=first+3;k<limit;k+=3){
        x0=min(x0,p[k]);x1=max(x1,p[k]);
        y0=min(y0,p[k+1]);y1=max(y1,p[k+1]);
        z0=min(z0,p[k+2]);z1=max(z1,p[k+2]);
      }
      bounds[i]=x0;bounds[i+1]=x1;bounds[i+2]=y0;
      bounds[i+3]=y1;bounds[i+4]=z0;bounds[i+5]=z1;
    }
    for(const neighbour of [rays[g.p.d-1],rays[g.p.d+1]]){
      if(!neighbour)continue;
      for(let j=0;j<3;j++){
        const a=neighbour.pts[j],b=neighbour.pts[j+1],axis=neighbour.axes[j];
        const radius=neighbour.size*[9.6,8.3,6.75][j];
        const run=a.distanceTo(b),dist=radius+13;
        const x0=min(a.x,b.x)-dist,x1=max(a.x,b.x)+dist;
        // l lies in [0,run]. Bound each residual using those endpoints,
        // with the same subtraction order as the exact vertex distance.
        const dx=run*axis.x,dy=run*axis.y,dz=run*axis.z;
        for(let first=start,i=0;first<end;first+=span,i+=6){
          if(bounds[i+1]<x0||bounds[i]>x1)continue;
          const bx=max(0,bounds[i]-a.x-max(0,dx),min(0,dx)-(bounds[i+1]-a.x));
          const by=max(0,bounds[i+2]-a.y-max(0,dy),min(0,dy)-(bounds[i+3]-a.y));
          const bz=max(0,bounds[i+4]-a.z-max(0,dz),min(0,dz)-(bounds[i+5]-a.z));
          if(square(bx)+square(by)+square(bz)>=dist*dist)continue;
          const limit=min(first+span,end);
          for(let k=first;k<limit;k+=3){
            if(p[k]<x0||p[k]>x1)continue;
            const x=p[k]-a.x,y=p[k+1]-a.y,z=p[k+2]-a.z;
            const l=min(run,max(0,x*axis.x+y*axis.y+z*axis.z));
            const d2=square(x-l*axis.x)+square(y-l*axis.y)+square(z-l*axis.z);
            if(d2>=dist*dist)continue;
            const kappa=smooth((dist-sqrt(d2))/13);
            c[k]*=1-.21*kappa;c[k+1]*=1-.31*kappa;c[k+2]*=1-.33*kappa;
          }
        }
      }
    }
  }
}

// The caller places the local frame and supplies ten articulated poses.
// A palm surface and distributed pressure contacts are optional.
export function makeHandView(group,{solidForearm=false,closeSkin=false,fullSleeve=false,softWeb=false,bentElbow=false,sharedNails}={}){
  const layer=(r,detail)=>new Surface(group,r,detail);
  // In a metre-scale scene these assumed optical depths enable the
  // studio renderer's shadow-thickness and wrapped diffuse lighting.
  // Leave glass transmission off. In WebGL the relief, roughness and
  // nail finish also work without the subsurface approximation.
  const skinLayer=closeSkin?layer(.49,{...grain(false,true),ior:1.4,
    thickness:.016,attenuationDistance:.0023,attenuationColor:tint(0xa84020)})
    :layer(.565,grain(false));
  // A cutaway and an intact view of the same grip can share the nail
  // vertices and normals. Keep visibility and camera layers independent.
  const nails=sharedNails?null:closeSkin?layer(.35,{ior:1.51,clearcoat:.38,clearcoatRoughness:.23}):layer(.31);
  const plates=sharedNails?sharedNails.clone(false):nails.mesh;
  if(sharedNails)group.add(plates);
  // Faded sleeve ends must leave the background depth intact for the
  // WebGPU renderer's screen-space lighting.
  const weave={...grain(true),side:T.FrontSide};
  const cloth=layer(.83,fullSleeve?weave:{...weave,transparent:true,depthWrite:false,alphaTest:.005});
  const boneLayer=layer(.47),fibres=layer(.36),cushion=layer(.52);
  const edgeLayer=layer(.53);
  const layers={skinLayer,cloth,boneLayer,fibres,cushion,edgeLayer};
  if(nails)layers.nails=nails;
  if(solidForearm&&!fullSleeve)layers.forearm=layer(.83,weave);
  return (grip,cut,bonesOnly=false)=>{
    bonesOnly=cut&&bonesOnly;
    edgeLayer.mesh.visible=cut&&!bonesOnly&&grip.palm?.u===1;
    if(edgeLayer.mesh.visible)pressurePads(edgeLayer,grip.palm);
    skinLayer.mesh.visible=!cut;
    boneLayer.mesh.visible=cut;
    plates.visible=!bonesOnly;
    fibres.mesh.visible=cushion.mesh.visible=cut&&!bonesOnly;
    const guides=grip.poses.map(guide);
    if(closeSkin)for(const g of guides)g.close=true;
    for(const start of [0,5]){
      const rays=guides.slice(start,start+5);
      const rest=start?grip.palm:null,first=skinLayer.cursor;
      const bases=palm(layers,rays,cut,grip.arms[start/5],fullSleeve,softWeb,fullSleeve&&bentElbow);
      if(!cut){
        if(closeSkin)knuckleSpace(rays);
        const end=skinLayer.cursor/3;
        const starts=[];
        for(const ray of rays){
          starts.push(skinLayer.cursor/3);
          flesh(skinLayer,ray);
        }
        // The first ray is the thumb. The four other webs are disjoint
        // in the vertex buffer, separated by entire finger surfaces.
        skinLayer.blend(first/3,end+SIDES*5);
        for(let i=1;i<5;i++)skinLayer.blend(starts[i],starts[i]+2*SIDES);
        if(softWeb)skinLayer.saddle(start/5);
        if(rays[0].detail)interdigit(skinLayer,rays);
        if(rest)palmSkin(skinLayer,first,rest);
      }
      for(const ray of rays){
        if(cut)skeleton(layers,ray,bases[ray.p.d],bonesOnly);
        if(nails&&!bonesOnly)nail(nails,ray);
      }
    }
    // Fit the outside of the hand to nearby solids before computing
    // normals. The guided joints and internal loads stay untouched.
    if(!cut&&grip.conform){
      grip.conform(skinLayer.positions);
      if(nails)grip.conform(nails.positions);
    }
    for(const layer of Object.values(layers))if(layer.mesh.visible)layer.finish();
    return plates;
  };
}
