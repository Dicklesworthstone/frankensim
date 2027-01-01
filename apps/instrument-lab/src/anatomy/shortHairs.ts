// Single short hairs on a sculpted head: along the edge of the tied hair, in the
// brows and on the closed eyelids. Each is a thin strip that starts in the skin.
// Illustrative, drawn once, with no dynamics. Metres.
import * as T from "three";
import {finder,type Scalp} from "./hairline.ts";

const step=T.MathUtils.smoothstep,V=T.Vector3;
type Vec=T.Vector3;
/** Hairs to a square metre of scalp, their greatest length and width [m], and the pieces each is drawn in. */
const DENSE=430000,LONG=.023,WIDE=.00027,PIECES=3;
/** Hairs in one brow and on one lid, their greatest length and width [m]. */
const BROW=420,BROW_LONG=.0085,BROW_WIDE=.00024,LASH=95,LASH_LONG=.0075,LASH_WIDE=.0002;

/** Where a hair would be thinner than `least` metres it breaks into dots. The returned call draws every hair of a mesh of
 *  these strips that wide and as much fainter, and takes it back to its own width nearer by. */
export function keepWhole(hairs:T.Mesh<T.BufferGeometry,T.MeshStandardMaterial>){
  const at=hairs.geometry.getAttribute("position") as T.BufferAttribute,own=Float32Array.from(at.array);
  hairs.material.transparent=true;
  // Shading taken from the depth of the picture would draw a dark rim about every single hair.
  hairs.material.depthWrite=false;
  let now=1;
  return (least:number)=>{
    // In steps of a fifth, so that a slow approach does not send every point again for each picture.
    const wide=1.2**Math.max(0,Math.ceil(Math.log(least/WIDE)/Math.log(1.2)));
    if(wide===now)return;
    now=wide;
    // The two edges of a strip follow each other. Its middle stays.
    for(let i=0;i<own.length;i+=6)for(let k=i;k<i+3;k++){
      const middle=.5*(own[k]!+own[k+3]!),half=.5*wide*(own[k+3]!-own[k]!);
      at.array[k]=middle-half;at.array[k+3]=middle+half;
    }
    at.needsUpdate=true;
    hairs.material.opacity=1/wide;
  };
}

/** Strips of triangles for all short hairs. `p`, `c`, `normals` and `faces` are the head after `thinHair`; the brows are laid
 *  down into the skin there. `brow` tells the vertices of a brow from those of a lid, `up` points to the top of the head. */
export function shortHairs(p:number[],c:number[],normals:number[],faces:number[],ears:number[],scalp:Scalp,
                           brow:(i:number)=>boolean,up:Vec){
  const {from,tones,sculpted,parts,hair,flesh,growth}=scalp;
  const out={p:[] as number[],n:[] as number[],c:[] as number[],faces:[] as number[]};
  let seed=20261231;
  const chance=()=>{
    seed=seed+0x6d2b79f5|0;
    let q=Math.imul(seed^seed>>>15,1|seed);
    q=q+Math.imul(q^q>>>7,61|q)^q;
    return ((q^q>>>14)>>>0)/4294967296;
  };
  const x=new V(),side=new V(),lit=new V();
  /** One more pair of points of a strip. A hair catches the light on one flank: `roll` turns its normal about its length. */
  function point(first:boolean,at:Vec,along:Vec,n:Vec,half:number,roll:number,tone:(k:number)=>number){
    side.crossVectors(along,n).normalize();
    lit.copy(n).addScaledVector(side,roll).normalize();
    for(const w of [-half,half]){
      out.p.push(at.x+w*side.x,at.y+w*side.y,at.z+w*side.z);
      out.n.push(lit.x,lit.y,lit.z);
      for(let k=0;k<3;k++)out.c.push(tone(k));
    }
    const z=out.p.length/3-2;
    if(!first)out.faces.push(z-2,z-1,z,z-1,z+1,z);
  }
  const mean=(list:number[],a:number[])=>[0,1,2].map(k=>list.reduce((s,i)=>s+a[3*i+k]!,0)/list.length);
  const skin=finder(p,[...flesh].filter(i=>ears[i]!<.5),.004);

  comb();
  const small=parts.slice(3).filter(q=>q.length<1000);
  const brows=small.filter(q=>q.every(brow)),lids=small.filter(q=>!q.some(brow));
  const middle=new V().fromArray(mean(brows.flat(),p));
  for(const part of brows)growBrow(part);
  for(const part of lids)growLashes(part);
  return out;

  /** Hairs from the edge of the scalp along the grooves of the sculpted hair, back into the knot. */
  function comb(){
    const locks=hair.filter(i=>growth[i]!>0),near=new Uint8Array(p.length/3);
    for(const i of locks)near[i]=1;
    // The locks ahead of a hair give its direction too: take in the neighbours a few triangles on.
    for(let round=0;round<3;round++){
      const more:number[]=[];
      for(let k=0;k<faces.length;k+=3){
        const a=faces[k]!,b=faces[k+1]!,e=faces[k+2]!;
        if(near[a]||near[b]||near[e])more.push(a,b,e);
      }
      for(const i of more)if(!near[i]){near[i]=1;locks.push(i)}
    }
    // Along a groove the sculpted surface and its colour change least. Sum the changes over the sides of the
    // triangles, share the sums with the neighbours, and take the direction of least change in the surface.
    const order=new Int32Array(p.length/3).fill(-1),sides:number[]=[];
    locks.forEach((i,k)=>{order[i]=k});
    let change:Float64Array=new Float64Array(6*locks.length);
    for(let k=0;k<faces.length;k+=3)for(let j=0;j<3;j++){
      const a=faces[k+j]!,b=faces[k+(j+1)%3]!,s=order[a]!,t=order[b]!;
      if(s<0||t<0)continue;
      sides.push(s,t);
      const [d,e,f]=[0,1,2].map(q=>from[3*b+q]!-from[3*a+q]!) as [number,number,number];
      let turn=0;
      for(let q=0;q<3;q++)turn+=(sculpted[3*b+q]!-sculpted[3*a+q]!)**2+4*(tones[3*b+q]!-tones[3*a+q]!)**2;
      const w=turn/Math.max(1e-12,(d*d+e*e+f*f)**2);
      [d*d,e*e,f*f,d*e,d*f,e*f].forEach((m,q)=>{change[6*s+q]!+=w*m;change[6*t+q]!+=w*m});
    }
    const spread=(field:Float64Array,wide:number,rounds:number)=>{
      for(let round=0;round<rounds;round++){
        const next=field.slice(),weight=new Float64Array(locks.length).fill(1);
        for(let k=0;k<sides.length;k+=2){
          const a=sides[k]!,b=sides[k+1]!;
          weight[a]!+=.5;weight[b]!+=.5;
          for(let q=0;q<wide;q++){next[wide*a+q]!+=.5*field[wide*b+q]!;next[wide*b+q]!+=.5*field[wide*a+q]!}
        }
        field=next.map((v,k)=>v/weight[Math.floor(k/wide)]!);
      }
      return field;
    };
    change=spread(change,6,5);
    const n=new V(),u=new V(),v=new V(),off=new V(),knot=new V().fromArray(mean(parts[2]??hair,from));
    let way:Float64Array=new Float64Array(3*locks.length);
    locks.forEach((i,k)=>{
      n.fromArray(sculpted,3*i);
      u.set(Math.abs(n.x)<.7?1:0,Math.abs(n.x)<.7?0:1,0);
      u.addScaledVector(n,-u.dot(n)).normalize();
      v.crossVectors(n,u);
      const w=change.subarray(6*k,6*k+6),m=(a:Vec,b:Vec)=>w[0]!*a.x*b.x+w[1]!*a.y*b.y+w[2]!*a.z*b.z
        +w[3]!*(a.x*b.y+a.y*b.x)+w[4]!*(a.x*b.z+a.z*b.x)+w[5]!*(a.y*b.z+a.z*b.y);
      const turn=.5*Math.atan2(2*m(u,v),m(u,u)-m(v,v))+.5*Math.PI;
      x.copy(u).multiplyScalar(Math.cos(turn)).addScaledVector(v,Math.sin(turn));
      // The hair is drawn back into the knot, and follows a groove as far as that leads there.
      off.copy(knot).sub(v.fromArray(from,3*i));
      off.addScaledVector(n,-off.dot(n)).normalize();
      x.multiplyScalar(x.dot(off)).addScaledVector(off,.45).normalize().toArray(way,3*k);
    });
    way=spread(way,3,8);

    const here=new V(),along=new V(),a=new V(),b=new V(),e=new V(),rise=new V(),tint=mean(hair,tones);
    // Points on the locks as they are drawn: every corner, and more on the flat of a large triangle.
    const spot={p:[] as number[],flat:[] as number[],n:[] as number[],at:[] as number[]};
    const put=(at:Vec,flat:Vec,smooth:Vec,owner:number)=>{
      at.toArray(spot.p,spot.p.length);flat.toArray(spot.flat,spot.flat.length);
      smooth.toArray(spot.n,spot.n.length);spot.at.push(owner);
    };
    for(const i of locks)put(here.fromArray(p,3*i),n.fromArray(normals,3*i),n,i);
    for(let k=0;k<faces.length;k+=3){
      const t=[faces[k]!,faces[k+1]!,faces[k+2]!] as const;
      if(t.some(i=>order[i]!<0))continue;
      a.fromArray(p,3*t[0]);b.fromArray(p,3*t[1]).sub(a);e.fromArray(p,3*t[2]).sub(a);
      const cuts=Math.ceil(Math.max(b.length(),e.length(),x.copy(e).sub(b).length())/.003);
      if(cuts<2)continue;
      side.crossVectors(b,e).normalize();
      for(let i=0;i<=cuts;i++)for(let j=0;j<=cuts-i;j++){
        const f=i/cuts,g=j/cuts,h=1-f-g;
        if(Math.max(f,g,h)>1-1e-9)continue;
        here.copy(a).addScaledVector(b,f).addScaledVector(e,g);
        lit.set(0,0,0);
        [h,f,g].forEach((w,q)=>lit.addScaledVector(x.fromArray(normals,3*t[q]!),w));
        lit.normalize();
        rise.copy(side);
        if(rise.dot(lit)<0)rise.negate();
        put(here,rise,lit,t[h>=f&&h>=g?0:f>=g?1:2]!);
      }
    }
    const lock=finder(spot.p,spot.at.map((_,i)=>i),.005);
    let before=-1,under=-1;
    for(let k=0;k<faces.length;k+=3){
      const t=[faces[k]!,faces[k+1]!,faces[k+2]!] as const,grown=(growth[t[0]]!+growth[t[1]]!+growth[t[2]]!)/3;
      if(grown<.01||t.some(i=>ears[i]!>.02))continue;
      a.fromArray(p,3*t[0]);b.fromArray(p,3*t[1]).sub(a);e.fromArray(p,3*t[2]).sub(a);
      const count=Math.floor(.5*side.crossVectors(b,e).length()*DENSE*grown+chance());
      for(let h=0;h<count;h++){
        let f=chance(),g=chance();
        if(f+g>1){f=1-f;g=1-g}
        here.copy(a).addScaledVector(b,f).addScaledVector(e,g);
        const length=LONG*(.35+.65*chance())*(.45+.55*grown),bend=.24*(chance()-.5),roll=.9*(chance()-.5);
        // Neighbours hang together in locks a few millimetres wide.
        const shade=(.72+.5*chance())*(1+.22*Math.sin(900*here.x+410*here.y)*Math.sin(760*here.z-530*here.y));
        let last=lock(here.toArray(),.03,false,undefined,before)[0],foot=-1;
        if(last<0)continue;
        before=last;
        for(let j=0;j<=PIECES;j++){
          const s=j/PIECES,q=lock(here.toArray(),.012,false,undefined,last)[0];
          foot=skin(here.toArray(),.012,false,undefined,foot<0?under:foot)[0];
          if(foot>=0)under=foot;
          if(q>=0)last=q;
          if(foot<0&&q<0||foot>=0&&ears[foot]!>.25)break;
          // Lie on whichever is the outer surface here, the scalp or the shell.
          let high=-Infinity;
          if(foot>=0){
            n.fromArray(normals,3*foot);
            high=n.dot(x.fromArray(p,3*foot).sub(here));
          }
          if(q>=0){
            rise.fromArray(spot.flat,3*q);
            const over=rise.dot(x.fromArray(spot.p,3*q).sub(here));
            // Past the end of a lock its face holds nothing up.
            if(over>high&&x.lengthSq()-over*over<.0032**2){high=over;n.fromArray(spot.n,3*q)}
            else if(foot<0)break;
          }
          // A hair does not climb or drop a step.
          if(j&&Math.abs(high)>.003)break;
          here.addScaledVector(n,high+(j?.0003+.0004*Math.sin(Math.PI*s):-.0001));
          const dark=spot.at[last]!;
          x.fromArray(way,3*order[dark]!);
          x.addScaledVector(n,-x.dot(n)).normalize();
          x.addScaledVector(side.crossVectors(n,x),bend*(1-s));
          if(j)along.addScaledVector(n,-along.dot(n)).normalize().lerp(x,.4).normalize();else along.copy(x).normalize();
          const sprung=foot<0?1:step(s,-.35,.45);
          point(!j,here,along,n,.5*WIDE*(.3+.7*step(s,0,.4))*(1-.9*step(s,.45,1)),roll,q=>{
            const tone=shade*.5*(tint[q]!+tones[3*dark+q]!);
            return sprung<1?c[3*foot+q]!+sprung*(tone-c[3*foot+q]!):tone;
          });
          here.addScaledVector(along,length/PIECES);
        }
      }
    }
  }

  /** The solid brow becomes a thin shade in the skin, and hairs lean outwards over it and close on its middle line. */
  function growBrow(part:number[]){
    const centre=new V().fromArray(mean(part,p)),axis=centre.clone().sub(middle).normalize();
    const run=part.map(i=>x.fromArray(p,3*i).sub(centre).dot(axis)),low=Math.min(...run),long=Math.max(...run)-low;
    // The middle line, from the inner end to the outer.
    const BINS=9,line=Array.from({length:BINS},()=>({at:new V(),n:0}));
    part.forEach((i,k)=>{
      const b=line[Math.min(BINS-1,Math.floor(BINS*(run[k]!-low)/long))]!;
      b.at.add(x.fromArray(p,3*i));b.n++;
    });
    for(const b of line)b.at.multiplyScalar(1/Math.max(1,b.n));
    const curve=new T.CatmullRomCurve3(line.filter(b=>b.n).map(b=>b.at));
    const n=new V(),along=new V(),across=new V(),here=new V(),mid=new V(),tint=mean(part,c);
    let half=0;
    const aside=part.map((i,k)=>{
      const [foot]=skin([p[3*i]!,p[3*i+1]!,p[3*i+2]!],.02);
      curve.getPoint((run[k]!-low)/long,mid);
      here.fromArray(p,3*i).sub(mid);
      if(foot>=0)here.addScaledVector(n.fromArray(normals,3*foot),-here.dot(n));
      half=Math.max(half,here.length());
      return here.clone();
    });
    part.forEach((i,k)=>{
      // Its two ends draw in a little, so that only hairs reach them.
      const s=(run[k]!-low)/long;
      curve.getPoint(.09+.85*s,here);
      here.addScaledVector(aside[k]!,.62);
      const [foot]=skin(here.toArray(),.02);
      if(foot<0)return;
      n.fromArray(normals,3*foot);
      here.addScaledVector(n,.00012-n.dot(x.copy(here).sub(side.fromArray(p,3*foot)))).toArray(p,3*i);
      n.toArray(normals,3*i);
      const shade=.8*step(s,0,.3)*(1-step(s,.8,1))*(1-step(aside[k]!.length()/half,.3,.95));
      for(let q=0;q<3;q++)c[3*i+q]=c[3*foot+q]!+shade*(c[3*i+q]!-c[3*foot+q]!);
    });
    for(let h=0;h<BROW;h++){
      const s=.01+.97*chance(),w=(chance()+chance()-1)*half*(1-.6*step(s,.55,1))*(.6+.4*step(s,0,.12));
      curve.getPoint(s,here);curve.getTangent(s,along);
      const [root]=skin(here.toArray(),.02);
      if(root<0)continue;
      n.fromArray(normals,3*root);
      across.crossVectors(n,along).normalize();
      if(across.dot(up)<0)across.negate();
      here.addScaledVector(across,w);
      // At the inner end the hairs stand up. Farther out the lower ones rise to the line and the upper ones come down to it.
      const inner=1-step(s,.02,.3),slope=1.5*inner-.55*(1-inner)*w/half+.25*(chance()-.5);
      const length=BROW_LONG*(.5+.5*chance())*(1-.35*step(s,.7,1)),shade=.55+.6*chance(),roll=.8*(chance()-.5);
      along.addScaledVector(across,slope).normalize();
      for(let j=0;j<=3;j++){
        const t=j/3,[foot]=skin(here.toArray(),.012);
        if(foot<0)break;
        n.fromArray(normals,3*foot);
        here.addScaledVector(n,n.dot(x.fromArray(p,3*foot).sub(here))+(j?.00025+.0003*Math.sin(Math.PI*t):-.0001));
        // Bend over towards the outer end.
        along.addScaledVector(across,-.22*slope*t).addScaledVector(n,-along.dot(n)).normalize();
        const sprung=step(t,-.3,.4);
        point(!j,here,along,n,.5*BROW_WIDE*(.4+.6*step(t,0,.4))*(1-.85*step(t,.5,1)),roll,
          k=>c[3*foot+k]!+sprung*(shade*tint[k]!-c[3*foot+k]!));
        here.addScaledVector(along,length/3);
      }
    }
  }

  /** Lashes stand out from the edge of the closed lid, down and forward, and turn up at their ends. */
  function growLashes(part:number[]){
    const centre=new V().fromArray(mean(part,p)),axis=centre.clone().sub(middle);
    axis.addScaledVector(up,-axis.dot(up)).normalize();
    const run=part.map(i=>x.fromArray(p,3*i).sub(centre).dot(axis)),low=Math.min(...run),long=Math.max(...run)-low;
    const n=new V(),along=new V(),here=new V(),tint=mean(part,c),order=part.map((_,k)=>k).sort((a,b)=>run[a]!-run[b]!);
    // The rim of the solid edge stood on end to the light and shone. It takes the light as the ball of the eye behind it does.
    const ball=new V();
    for(const i of part){
      const [foot]=skin([p[3*i]!,p[3*i+1]!,p[3*i+2]!],.02);
      if(foot>=0)ball.add(x.fromArray(normals,3*foot));
    }
    ball.normalize().multiplyScalar(-.012).add(centre);
    for(const i of part)x.fromArray(p,3*i).sub(ball).normalize().toArray(normals,3*i);
    for(let h=0;h<LASH;h++){
      const s=.04+.94*(h+.7*chance())/LASH,k=order[Math.min(order.length-1,Math.floor(s*order.length))]!;
      here.fromArray(p,3*part[k]!);
      n.fromArray(normals,3*part[k]!);
      const fan=1.1*((run[k]!-low)/long-.42)+.25*(chance()-.5),length=LASH_LONG*(.55+.45*chance())*(.55+.45*step(s,0,.5))*(1-.25*step(s,.85,1));
      along.copy(n).multiplyScalar(.75).addScaledVector(up,-.8-.2*chance()).addScaledVector(axis,fan).normalize();
      const shade=.35+.3*chance();
      for(let j=0;j<=4;j++){
        const t=j/4;
        point(!j,here,along,n,.5*LASH_WIDE*(1-.85*step(t,.3,1)),0,q=>shade*tint[q]!);
        here.addScaledVector(along,length/4);
        along.addScaledVector(up,.3).addScaledVector(n,.08).normalize();
      }
    }
  }
}
