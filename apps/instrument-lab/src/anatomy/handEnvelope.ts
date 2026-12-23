// Continuous articulated hand surface. Coordinates in the caller's mm
// frame. The carpus, phalanges and pad centres are supplied by the caller.
// The mesh owns neither the joint angles nor the contact solve.
import * as T from "three";
import skin from "../../../../data/anatomy/human/hand_envelope.json" with {type:"json"};
import pigment from "../../../../data/anatomy/human/hand_reflectance.json" with {type:"json"};
import {skinMaps} from "./hand.js";
import {packedNormals} from "../packedNormals";
import links from "../../../../data/anatomy/human/pressing_hand.json" with {type:"json"};
import nails from "../../../../data/anatomy/human/fingernails.json" with {type:"json"};
type V=T.Vector3;
type Floats=Float32Array;
type Fit=(positions:Floats)=>void;

export interface Ray {
  // CMC or MCP, next joint, IP or DIP, centre of distal pad.
  joints:[V,V,V,V];
  // Across the nail towards the ulnar edge, including thumb opposition.
  across:V;
  roll?:number;
  pad:number;
  normal:V;
  pulp?:(x:number,y:number,z:number,volar:number)=>number;
}

// Precompute the Catmull-Clark stencils of this connectivity once. Keep
// the nail fold welded to the plate, including when the knuckle bends.
function refine(count:number,faces:number[],plate:Uint8Array){
  const incident=Array.from({length:count},()=>[] as number[]);
  const adjacent=incident.map(()=>[] as number[]);
  const edges=new Map<number,number>();
  const borders:number[][]=[];
  const first=count+faces.length/4;
  const corners:number[]=[];
  for(let k=0;k<faces.length;k++){
    const a=faces[k]!,b=faces[k%4===3?k-3:k+1]!;
    const face=count+(k>>2);
    incident[a]!.push(face);
    const key=Math.min(a,b)*count+Math.max(a,b);
    let edge=edges.get(key);
    if(edge===undefined){
      edge=borders.length;
      edges.set(key,edge);
      borders.push([a,b]);
      adjacent[a]!.push(b);adjacent[b]!.push(a);
    }
    borders[edge]!.push(face);
    corners.push(first+edge);
  }
  const next:number[]=[],layer=new Uint8Array(faces.length);
  for(let k=0;k<faces.length;k++){
    next.push(faces[k]!,corners[k]!,count+(k>>2),corners[k%4?k-1:k+3]!);
    layer[k]=plate[k>>2]!;
  }
  const size=first+borders.length;
  const into=new Float32Array(size*3);
  function apply(src:Floats,dst:Floats){
    for(let k=0;k<faces.length;k+=4){
      const a=faces[k]!*3,b=faces[k+1]!*3,c=faces[k+2]!*3,d=faces[k+3]!*3;
      const j=(count+(k>>2))*3;
      for(let u=0;u<3;u++)dst[j+u]=(src[a+u]!+src[b+u]!+src[c+u]!+src[d+u]!)*.25;
    }
    for(let i=0;i<borders.length;i++){
      const e=borders[i]!,a=e[0]!*3,b=e[1]!*3,c=e[2]!*3,d=e[3]!*3;
      const j=(first+i)*3;
      for(let u=0;u<3;u++){
        const ab=src[a+u]!+src[b+u]!;
        dst[j+u]=e.length===3?.5*ab:.25*(ab+dst[c+u]!+dst[d+u]!);
      }
    }
    for(let i=0;i<count;i++){
      const ns=adjacent[i]!,fs=incident[i]!,n=ns.length;
      for(let u=0;u<3;u++){
        const value=src[i*3+u]!;
        if(fs.length!==n){dst[i*3+u]=value;continue;}
        let sum=0;
        for(let j=0;j<n;j++)sum+=src[ns[j]!*3+u]!+dst[fs[j]!*3+u]!;
        dst[i*3+u]=((n-2)*value+sum/n)/n;
      }
    }
  }
  return {apply,into,size,faces:next,plate:layer};
}

// Scale the last segment about its own IP joint. The neutral mesh has
// markedly narrower plates than the adult breadths in the nail card.
// Include the adjacent folds in the map to keep the cuticle closed.
function fitNails(pulp:readonly number[]){
  const bind=skin.joints.map(row=>row.slice());
  for(const [d,faces] of skin.nails.entries()){
    const id=d*3+8,card=nails.digits[d]!;
    let left=Infinity,right=-Infinity,start=Infinity,stop=-Infinity;
    for(const face of faces)for(let c=0;c<4;c++){
      const row=bind[skin.quads[face*4+c]!]!;
      for(let i=0;i<row.length;i+=5)if(row[i]===id){
        left=Math.min(left,row[i+2]!);right=Math.max(right,row[i+2]!);
        start=Math.min(start,row[i+3]!);stop=Math.max(stop,row[i+3]!);
      }
    }
    const length=links[d]![2]!+pulp[d]!;
    const breadth=100*card.width/(right-left);
    const end=10000*(1-2.6/length),base=end-10000*card.length/length;
    for(const row of bind)for(let i=0;i<row.length;i+=5)if(row[i]===id){
      const t=row[i+3]!,x=row[i+2]!,z=row[i+4]!;
      const near=T.MathUtils.smoothstep(t,-2400,3800);
      const rim=T.MathUtils.smoothstep(z,-230,330)*near;
      row[i+2]=x+(d===0?.5*near+.5*rim:rim)*((x-.5*(left+right))*breadth-x);
      // Round the flat underside of the base mesh in the distal frame.
      // Keep the broad cushion behind the clipped nail edge. Blend the
      // nail bed onto a transverse arc of the radius from the card.
      const q=row[i+2]!*.01;
      const arc=card.radius-Math.sqrt(Math.max(.25,card.radius**2-q*q));
      const bed=(d===0?5.7:5.6*card.width/12.3)-arc;
      const plate=T.MathUtils.smoothstep(z,200,420)*near*
        (1-T.MathUtils.smoothstep(Math.abs(q),.37*card.width,.59*card.width));
      const roll=T.MathUtils.smoothstep(t,80,7400);
      const depth=z*(1+roll*(d===0?.23:.29));
      row[i+4]=depth+plate*(100*bed-depth)*.63;
      // The bind surface may extend past 100% of a link. Continue
      // tangentially past the plate instead of pinning that soft margin
      // to the nominal length (the ring plate runs almost to the end).
      const y=t<start?t*base/start:base+(end-base)*(t-start)/(stop-start);
      row[i+3]=t+rim*(y-t);
    }
  }
  return bind;
}

function topology(pulp:readonly number[]){
  const bind=fitNails(pulp);
  const count=skin.joints.length,plate=new Uint8Array(skin.quads.length/4);
  for(const [d,faces] of skin.nails.entries())for(const face of faces)plate[face]=d+1;
  const coarse=refine(count,skin.quads,plate);
  const fine=refine(coarse.size,coarse.faces,coarse.plate);
  const solid:number[]=[],keratin:number[]=[];
  const caps=new Uint8Array(fine.size);
  for(let k=0;k<fine.faces.length;k+=4){
    const a=fine.faces[k]!,b=fine.faces[k+1]!,c=fine.faces[k+2]!,d=fine.faces[k+3]!;
    const nail=fine.plate[k>>2]!;
    if(nail)caps[a]=caps[b]=caps[c]=caps[d]=nail;
    (nail?keratin:solid).push(a,b,c,c,d,a);
  }
  function smooth(points:Floats,out:Floats){
    coarse.apply(points,coarse.into);
    fine.apply(coarse.into,out);
  }
  function field(row:(v:number[],i:number)=>number[]){
    const out=new Float32Array(fine.size*3);
    smooth(new Float32Array(bind.flatMap(row)),out);
    return out;
  }
  const coords=field((_,i)=>[skin.uv[i*2]!*.001,skin.uv[i*2+1]!*.001,0]);
  const uv=new Float32Array(fine.size*2);
  for(let i=0;i<fine.size;i++){
    uv[2*i]=coords[3*i]!;uv[2*i+1]=coords[3*i+1]!;
  }
  // Material coordinates for relief. Measure each crease from the joint
  // on the reference hand. Its location travels with the tissue instead
  // of swimming up the finger during a release. Heights are illustrative
  // (mm). They never change the kinematic chain or its contact readings.
  const gauss=(u:number)=>Math.exp(-u*u);
  const ease=T.MathUtils.smoothstep;
  const back=field(row=>{
    let x=0,y=0,z=0;
    for(let j=0;j<row.length;j+=5){
      const k=row[j]!,w=row[j+1]!/65535,t=row[j+3]!/10000;
      const d=k>=6?Math.floor((k-6)/3):k>=2?k-1:-1;
      const m=d>=0?links[d]!:null;
      const rx=m?m[5]!:0,ry=m?m[7]!+78:80;
      const r=Math.hypot(rx,ry),a=ry/r,b=rx/r;
      const u=row[j+2]!*.01;
      const link=(k-6)%3;
      const reach=k<6?0:link===0?m![0]!*t:link===1?m![0]!+m![1]!*t:
        m![0]!+m![1]!+(m![2]!+pulp[d]!)*t;
      x+=w*(u*a+(k>=6?rx:t*rx));
      y+=w*(-u*b+(k===0?t:k>=6?ry+reach:t*ry));
      z+=w*(row[j+4]!*.01);
    }
    return [x,y,z];
  });
  const lift=new Float32Array(fine.size),side=new Float32Array(fine.size);
  const direction=new Uint8Array(fine.size).fill(1);
  const colors=new Float32Array(fine.size*3);
  const reflectance=atob(pigment.rgb);
  if(reflectance.length!==colors.length)throw Error("Mismatched anatomical material");
  const color=new T.Color(),warm=new T.Color(0xab5948);
  const beige=new T.Color(0xdda288),vein=new T.Color(0x786862),cord=new T.Color(0xe1ae90);
  const shell=new T.Color(0xcf847e),pearl=new T.Color(0xf4dabe);
  for(let i=0;i<fine.size;i++){
    const p=3*i,x=back[p]!,y=back[p+1]!,z=back[p+2]!;
    const dorsal=ease(z,1,9),wrist=gauss(y/15);
    let ridge=0,knuckle=0;
    for(let d=1;d<5;d++){
      const m=links[d]!,t=y/(78+m[7]!);
      const u=x-m[5]!*(.43+.57*t);
      const ligament=gauss(u/3.35)*ease(t,-.18,.41)*(1-ease(t,.87,1.17));
      const head=gauss((x-m[5]!)/7.85)*gauss((y-78-m[7]!)/9.7);
      ridge+=ligament;knuckle+=head;
    }
    // Dorsal venous arch, draining along the two borders of the carpus.
    // The oblique tributary crosses over the middle two extensor bundles.
    const track=(x0:number,y0:number,run:number,width:number)=>
      gauss((x-x0)/width)*gauss((y-y0)/run);
    const network=dorsal*Math.max(
      track(-14+.12*y-3.1*Math.cos(.094*y),9,40,2.25),
      track(17+.096*y+1.4*Math.sin(.16*y),12,47,1.95),
      track(1.04*y-40+1.7*Math.cos(.19*y),34,18,2.5),
      track(.37*y-22+1.5*Math.cos(.17*y),58,18,1.83),
      track(-.21*y-5+2.4*Math.sin(.11*y),53,29,1.8),
      gauss((y-52-.018*x*x+3.5*Math.cos(.21*x))/2.7)*gauss(x/19));
    const styloid=wrist*gauss((Math.abs(x)-19)/6);
    const web=track(-29-.14*y,57,16,8);
    // Transverse breadth at the wrist crease was only 50 mm on the
    // neutral rig. Bring it to 58 mm (Rogers et al., Ergonomics 51,
    // 2008, median wrist breadth). Blend to the cuff and metacarpals.
    const carpus=(1-ease(y,0,47))*ease(y,-47,-17);
    side[i]=.16*x*carpus;
    lift[i]=.048*z*carpus+dorsal*(1.87*ridge+3.85*knuckle+1.62*styloid+2.15*web)+1.03*network;
    color.setRGB(reflectance.charCodeAt(p)/255,reflectance.charCodeAt(p+1)/255,
      reflectance.charCodeAt(p+2)/255,T.SRGBColorSpace);
    color.multiplyScalar(.82).lerp(beige,.18*ease(-z,1,11)).lerp(warm,.35*knuckle*dorsal)
      .lerp(cord,.15*ridge*dorsal).lerp(vein,.29*network);
    color.toArray(colors,p);
  }
  const pads=Array.from({length:5},()=>[] as number[]);
  for(let d=0;d<5;d++){
    const linksD=links[d]!,a=linksD[0]!,b=linksD[1]!;
    const end=linksD[2]!+pulp[d]!;
    // Retarget transverse tissue independently of longitudinal reach.
    // Half breadths of the subdivided neutral mesh at PIP and DIP (mm).
    // Keep the card's relative taper for the four fingers. Anchor the
    // index PIP at 19.4 mm (Rogers), the thumb IP at its own card value.
    const baseWidths=[[9.5,9.25],[8.5,8],[8.6,8],[8.2,7.5],[6.8,6.5]][d]!;
    const ref=nails.breadth[d];
    const scale=19.4/nails.breadth[1]![0]!;
    const prox=ref?ref[0]!*scale:21.8;
    const dist=ref?ref[1]!*scale:nails.digits[d]!.jointWidth;
    const first=6+3*d;
    const station=field(row=>{
      let total=0,along=0,volar=0;
      for(let j=0;j<row.length;j+=5){
        const k=row[j]!-first;
        if(k<0||k>2)continue;
        const w=row[j+1]!/65535,t=row[j+3]!*.0001;
        total+=w;
        along+=w*(k===0?(t-1)*a:k===1?t*b:b+t*end);
        volar+=w*row[j+4]!*.01;
      }
      return [total,along,volar];
    });
    const width=field(row=>{
      let u=0,distal=0;
      for(let j=0;j<row.length;j+=5){
        const k=row[j]!-first;
        if(k<0||k>2)continue;
        const w=row[j+1]!/65535;
        u+=w*row[j+2]!*.01;
        if(k===2)distal+=w;
      }
      return [u,distal,0];
    });
    for(let p=0;p<station.length;p+=3){
      const w=station[p]!,i=p/3;
      if(w<.38)continue;
      if(width[p+1]!>.55)pads[d]!.push(p);
      const t=station[p+1]!/w,h=station[p+2]!/w,x=width[p]!/w;
      const u=t>b/2?t-b:t,wide=t>b/2?.8:1;
      const ext=ease(h,.3,6.2),edge=gauss((Math.abs(x)-3.9)/2.65);
      const head=gauss(u/(6*wide)),neck=gauss((u+10)/6);
      const hood=gauss(x/6.4);
      const fold=u+.023*x*x+.36*Math.sin(.73*x+d)+.28*Math.sin(d*x*.42+1.1);
      const wrinkle=ext*hood*(gauss(fold/.86)+.72*gauss((fold-2.1)/.77)+.69*gauss((fold+2.3)/.81));
      const reach=ease(t,-a+5,-a+22)*(1-ease(t,b+3,b+11))*ease(w,.38,.95);
      const mark=ease(t,b+5,b+14);
      const groove=gauss((u+2)/1.15)*ease(-h,.5,5.4);
      const weight=reach*wide;
      if(reach>0){
        direction[i]=first+(t<0?0:t<b?1:2);
        lift[i]=lift[i]!+weight*(ext*(1.03*head+.36*edge*head+.35*hood-.14*neck)-.38*wrinkle+.41*groove);
        const widthMix=T.MathUtils.smoothstep(t,-1,b);
        const gain=(1-widthMix)*(.5*prox/baseWidths[0]!-1)+widthMix*(.5*dist/baseWidths[1]!-1);
        const flesh=ease(t,-a+3,-6)*(1-ease(t,b+2,b+end*.58))*ease(w,.38,.92);
        side[i]=side[i]!+x*flesh*(gain*(.76+.24*head)-.025*neck);
      }
      if(caps[i]){
        const tip=(t-b)/end;
        const moon=gauss((tip-(.54-.005*x*x))/.096);
        color.copy(shell).lerp(pearl,.33*moon+.92*ease(tip,.836,.903));
      }else{
        color.fromArray(colors,p).lerp(warm,.25*mark+.43*weight*head+.25*ext*wrinkle)
          .multiplyScalar(1-.18*wrinkle-.09*groove);
      }
      color.toArray(colors,p);
    }
  }
  return {bind,count,smooth,pads,uv,colors,lift,side,direction,indices:solid.concat(keratin),split:solid.length};
}

type Topology=ReturnType<typeof topology>;
const templates=new WeakMap<readonly number[],Topology>();

function axis(a:V,b:V,side:V,sign:number){
  const y=b.clone().sub(a);
  const z=side.clone().cross(y).normalize().multiplyScalar(sign);
  const x=y.clone().cross(z).normalize().multiplyScalar(sign);
  return {a,x,y,z};
}
function frames(wrist:V,elbow:V,rays:Ray[],sign:number){
  const bases=rays.map(r=>r.joints[0]);
  const span=bases[4]!.clone().sub(bases[1]!);
  const centre=bases[1]!.clone().add(bases[2]!).add(bases[3]!).multiplyScalar(1/3);
  const forearm=axis(wrist,wrist.clone().sub(elbow).normalize().add(wrist),span,sign);
  const result=[forearm,axis(wrist,centre,span,sign)];
  for(const b of bases.slice(1))result.push(axis(wrist,b,span,sign));
  for(const r of rays){
    const [a,b,c,pad]=r.joints;
    const end=pad.clone().addScaledVector(pad.clone().sub(c).normalize(),r.pad);
    for(const [from,to,weight] of [[a,b,.55],[b,c,1],[c,end,1]] as const){
      const side=r.across.clone();
      if(r.roll)side.applyAxisAngle(to.clone().sub(from).normalize(),sign*r.roll*weight);
      result.push(axis(from,to,side,sign));
    }
  }
  return result;
}

export function handEnvelope(group:T.Group,left:boolean,pulp:readonly number[]){
  const data=templates.get(pulp)??topology(pulp),sign=left?-1:1;
  templates.set(pulp,data);
  const source=new Float32Array(data.count*3),p=new Float32Array(data.colors.length);
  const geom=new T.BufferGeometry();
  const index=new Uint16Array(data.indices);
  if(left)for(let i=0;i<index.length;i+=3)[index[i],index[i+2]]=[index[i+2]!,index[i]!];
  geom.setIndex(new T.BufferAttribute(index,1));
  const position=new T.BufferAttribute(p,3).setUsage(T.DynamicDrawUsage);
  geom.setAttribute("position",position);
  const updateNormals=packedNormals(geom);
  geom.setAttribute("color",new T.BufferAttribute(data.colors,3));
  geom.setAttribute("uv",new T.BufferAttribute(data.uv,2));
  geom.addGroup(0,data.split,0);
  geom.addGroup(data.split,index.length-data.split,1);
  const flesh=new T.MeshPhysicalMaterial({...skinMaps(),vertexColors:true,roughness:.51,
    ior:1.4,thickness:.016,attenuationDistance:.0023,attenuationColor:new T.Color(0xa84020)});
  const nail=new T.MeshPhysicalMaterial({vertexColors:true,roughness:.32,ior:1.51,
    clearcoat:.38,clearcoatRoughness:.25});
  const mesh=new T.Mesh(geom,[flesh,nail]);
  mesh.name=left?"Left hand":"Right hand";
  mesh.frustumCulled=false;
  mesh.castShadow=mesh.receiveShadow=true;
  group.add(mesh);

  return (wrist:V,elbow:V,rays:Ray[],fit:Fit)=>{
    const basis=frames(wrist,elbow,rays,sign);
    for(let i=0;i<data.bind.length;i++){
      const row=data.bind[i]!;
      let x=0,y=0,z=0,total=0;
      for(let j=0;j<row.length;j+=5){
        const f=basis[row[j]!]!,weight=row[j+1]!;
        const u=row[j+2]!*.01,v=row[j+3]!*.0001,w=row[j+4]!*.01;
        x+=weight*(f.a.x+u*f.x.x+v*f.y.x+w*f.z.x);
        y+=weight*(f.a.y+u*f.x.y+v*f.y.y+w*f.z.y);
        z+=weight*(f.a.z+u*f.x.z+v*f.y.z+w*f.z.z);
        total+=weight;
      }
      source[3*i]=x/total;source[3*i+1]=y/total;source[3*i+2]=z/total;
    }
    data.smooth(source,p);
    for(let i=0;i<data.lift.length;i++){
      const {x,z}=basis[data.direction[i]!]!,h=data.lift[i]!,w=data.side[i]!;
      const k=i*3;
      p[k]=p[k]!+h*z.x+w*x.x;
      p[k+1]=p[k+1]!+h*z.y+w*x.y;
      p[k+2]=p[k+2]!+h*z.z+w*x.z;
    }
    for(const [d,r] of rays.entries()){
      // Preserve the given free height of the tuft as it rolls from
      // its end onto its pad. Ease the crown out before the nail fold.
      // The solved bearing shortens this same skin in compression.
      const c=r.joints[3],n=r.normal;
      const distal=basis[8+3*d]!,axis=distal.y.clone().normalize();
      const width=nails.digits[d]!.jointWidth*.407;
      const {x:lateral,z:dorsal}=distal;
      for(const k of data.pads[d]!){
        let x=p[k]!-c.x,y=p[k+1]!-c.y,z=p[k+2]!-c.z;
        // Wrap the pad around the tuft. The pulp already swells below the
        // nail bed before it turns over the end. A cap starting at the
        // very tip leaves a hollow on the volar side of the distal link.
        const forward=(x*axis.x+y*axis.y+z*axis.z)/r.pad;
        if(forward>-1.85){
          const u=(x*lateral.x+y*lateral.y+z*lateral.z)/width;
          const v=(x*dorsal.x+y*dorsal.y+z*dorsal.z)/r.pad;
          const plate=T.MathUtils.smoothstep(v,.12,.78);
          const along=Math.max(0,forward+.23)/1.23;
          const depth=v/(1.08-.26*plate);
          const radius=Math.sqrt(u*u+depth*depth+along*along);
          // Keep the measured transverse nail arch and blend radially
          // into the soft sidewalls. The fingertip and nail move with
          // the distal bone, independently of the support direction.
          const cap=T.MathUtils.smoothstep(forward,-.12,.86);
          const ease=T.MathUtils.smoothstep(forward,-1.85,-.14);
          const amount=ease*(.88-.72*plate+(.12+.68*plate)*cap);
          const change=amount*(1/Math.max(.72,radius)-1);
          const origin=Math.min(forward,-.23)*r.pad;
          x+=(x-origin*axis.x)*change;
          y+=(y-origin*axis.y)*change;
          z+=(z-origin*axis.z)*change;
          p[k]=c.x+x;p[k+1]=c.y+y;p[k+2]=c.z+z;
        }

        const h=x*n.x+y*n.y+z*n.z;
        if(h<=0)continue;
        const u=(x*x+y*y+z*z-h*h)/(r.pad*r.pad);
        if(u>1.45)continue;
        const w=T.MathUtils.smoothstep(h/r.pad,.21,.62)*(1-T.MathUtils.smoothstep(u,.29,.87));
        const t=(r.pad*Math.sqrt(Math.max(0,1-u))-h)*w;
        p[k]=p[k]!+n.x*t;p[k+1]=p[k+1]!+n.y*t;
        p[k+2]=r.pulp?r.pulp(p[k]!,p[k+1]!,p[k+2]!+n.z*t,(h+t)/r.pad):p[k+2]!+n.z*t;
      }
    }
    fit(p);
    position.needsUpdate=true;
    updateNormals();
  };
}
