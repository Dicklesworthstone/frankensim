// A cutaway from forearm to knuckles for makeHandView. Input is the
// same ten digit poses and two arm frames, in mm. No second muscle
// solver or animation clock. Routes and muscle envelopes are schematic.
// Tunnel anatomy and insertions: Presazzi et al., J Ultrasound 2011,
// https://pmc.ncbi.nlm.nih.gov/articles/PMC3558235/ and
// https://www.ncbi.nlm.nih.gov/books/NBK534805/ (dorsal compartments).
// Elbow landmarks and insertions: https://www.ncbi.nlm.nih.gov/books/NBK570155/
import * as T from "three";

const {PI,sin,cos,min,max}=Math;
const v=(...p)=>new T.Vector3(...p);
const tint=c=>new T.Color(c);
const axis=(p,q)=>q.clone().sub(p).normalize();
const cross=(a,b)=>v().crossVectors(a,b).normalize();
const bone=tint(0xffdfaa),silk=tint(0xefdcc0),sheath=tint(0xdeb67d);
const belly=tint(0xac3b31),dark=tint(0x74212a),stria=tint(0xe28162);
const cord=tint(0x932e34),pull=tint(0xff5c43),band=tint(0x128c8e),taut=tint(0x70fbd5);
const thread=tint(0xffefbd);

// Excursion from straight in the rendered pose, in mm. With the constant
// moment arms in the shared digit card, dE/dθ = r on each crossed joint.
// Add the elastic rotations to the three relative angles, as in
// fs-biomech/src/digit.rs. This shows the digital contribution alone.
// https://pmc.ncbi.nlm.nih.gov/articles/PMC3124620/
export function flexorTravel(p,shallow){
  const [a,b,c]=p.angles,[x,y,z]=p.flexion??[0,0,0];
  const k=shallow?9:6,palm=p.left&&p.d?1.2:0;
  return 1000*(p.bone[k]*(palm-a+x)+p.bone[k+1]*(a-b+y)+p.bone[k+2]*(b-c+z));
}

// Three's computeVertexNormals for the bundles' packed XYZ buffers.
// Keep face order and round each addition back to Float32.
function bundleNormals(p,index,n){
  n.fill(0);
  for(let i=0;i<index.length;i+=3){
    const a=3*index[i],b=3*index[i+1],c=3*index[i+2];
    const bx=p[b],by=p[b+1],bz=p[b+2];
    const x=p[c]-bx,y=p[c+1]-by,z=p[c+2]-bz;
    const u=p[a]-bx,v=p[a+1]-by,w=p[a+2]-bz;
    const nx=y*w-z*v,ny=z*u-x*w,nz=x*v-y*u;
    // Read all corners before writing, even for a repeated index.
    const ax=n[a]+nx,ay=n[a+1]+ny,az=n[a+2]+nz;
    const sx=n[b]+nx,sy=n[b+1]+ny,sz=n[b+2]+nz;
    const cx=n[c]+nx,cy=n[c+1]+ny,cz=n[c+2]+nz;
    n[a]=ax;n[a+1]=ay;n[a+2]=az;
    n[b]=sx;n[b+1]=sy;n[b+2]=sz;
    n[c]=cx;n[c+1]=cy;n[c+2]=cz;
  }
  for(let i=0;i<n.length;i+=3){
    const x=n[i],y=n[i+1],z=n[i+2];
    const scale=1/(Math.sqrt(x*x+y*y+z*z)||1);
    n[i]=x*scale;n[i+1]=y*scale;n[i+2]=z*scale;
  }
}

// Only the fluting and section number set the angular samples. Plain
// sections share one ring. Keep doubles until the pose and radii are
// applied, in particular multiplying by the groove scale last.
const rings=[];
function section(flutes,j){
  const rows=rings[flutes]??=[];
  if(!flutes)j=0;
  if(rows[j])return rows[j];
  const count=flutes?20:10,row=new Float64Array(4*count);
  for(let k=0;k<count;k++){
    const phi=2*PI*k/count,groove=flutes?cos(flutes*phi+j*.058):0;
    row[4*k]=cos(phi);row[4*k+1]=sin(phi);
    row[4*k+2]=1+.027*groove;
    row[4*k+3]=.91+.12*groove+.07*row[4*k+1];
  }
  rows[j]=row;
  return row;
}

// Smooth elliptical sections on a moving centre line. Use one indexed
// surface for all the bundles on both arms. Parallel transport avoids
// a sudden roll where a tendon turns through its retinaculum.
function bundles(parent){
  const geometry=new T.BufferGeometry();
  const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({
    vertexColors:true,roughness:.46,side:T.DoubleSide,transparent:true,alphaTest:.02
  }));
  mesh.name="Forearm and carpal tunnel";
  mesh.castShadow=mesh.receiveShadow=true;
  mesh.frustumCulled=false;
  parent.add(mesh);
  let pos,color,offset=0;
  const t=v(),u=v(),w=v(),p=v(),a=v(),b=v(),c=tint(0),endPoint=v();
  // Both layers keep every route. Build their shared topology once so
  // that even the first sweep writes directly into the Float32 buffers.
  function prepare(grip,deep){
    const index=[];
    let vertices=0;
    function connect(side,route,flutes=0){
      const count=section(flutes,0).length/4,steps=3*(route.length-1);
      vertices+=count;
      for(let j=1;j<=steps;j++,vertices+=count){
        for(let k=0;k<count;k++){
          const m=vertices+k,n=vertices+(k+1)%count;
          index.push(m-count,n-count,m,m,n-count,n);
        }
      }
    }
    for(let i=0;i<2;i++)arm(connect,grip.poses.slice(5*i,5*i+5),grip.arms[i],i===1&&deep);
    geometry.setIndex(index);
    const attribute=(key,size)=>{
      const attr=new T.Float32BufferAttribute(vertices*size,size).setUsage(T.DynamicDrawUsage);
      geometry.setAttribute(key,attr);
      return attr.array;
    };
    pos=attribute("position",3);color=attribute("color",4);
    geometry.setAttribute("normal",new T.BufferAttribute(new Float32Array(pos.length),3));
  }
  function sweep(side,route,flutes=0,upper=false,visible=true){
    const steps=3*(route.length-1);
    u.copy(side);
    for(let j=0;j<=steps;j++){
      const i=min(route.length-2,Math.floor(j/3)),f=j/3-i;
      const [o,r,h,base]=route[i],[q,R,H,end]=route[i+1];
      a.subVectors(q,route[max(0,i-1)][0]).multiplyScalar(.5);
      b.subVectors(route[min(route.length-1,i+2)][0],o).multiplyScalar(.5);
      const f2=f*f,s=f2*(3-2*f);
      p.copy(o).lerp(q,s).addScaledVector(a,f*(1-f)**2).addScaledVector(b,-f2*(1-f));
      t.subVectors(q,o).multiplyScalar(6*f*(1-f))
        .addScaledVector(a,3*f2-4*f+1).addScaledVector(b,3*f2-2*f).normalize();
      w.crossVectors(t,u);
      if(w.lengthSq()<1e-9)w.crossVectors(t,Math.abs(t.x)<.9?v(1,0,0):v(0,1,0));
      w.normalize();u.crossVectors(w,t).normalize();
      c.copy(base).lerp(end,s);
      // Fall into shadow at the proximal boundary of this dissection.
      // A solid edge here reads as a muscle cut off in mid-air.
      const light=upper?min(1,max(0,p.distanceTo(endPoint)-164)/127):1;
      const alpha=visible?light**2*(3-2*light):0;
      c.multiplyScalar(alpha);
      const ring=section(flutes,j),count=ring.length/4;
      const rx=r+f*(R-r),ry=h+f*(H-h);
      for(let k=0;k<count;k++){
        const scale=ring[4*k+2],shade=ring[4*k+3];
        const x=ring[4*k]*rx*scale,y=ring[4*k+1]*ry*scale;
        pos[offset]=p.x+x*u.x+y*w.x;pos[offset+1]=p.y+x*u.y+y*w.y;pos[offset+2]=p.z+x*u.z+y*w.z;
        const k4=offset/3*4;
        color[k4]=c.r*shade;color[k4+1]=c.g*shade;color[k4+2]=c.b*shade;color[k4+3]=alpha;
        offset+=3;
      }
    }
  }
  function finish(){
    geometry.attributes.position.needsUpdate=geometry.attributes.color.needsUpdate=true;
    const normal=geometry.attributes.normal;
    bundleNormals(pos,geometry.index.array,normal.array);
    normal.needsUpdate=true;
    offset=0;
  }
  return {mesh,prepare,sweep,finish,endPoint};
}

function arm(sweep,rays,{wrist,elbow,shoulder},deep){
  const left=rays[0].left,sign=left?-1:1;
  const bases=rays.map(r=>v(...r.joints[0]));
  const [thumb,index,middle,ring,little]=bases;
  // Same carpal frame and metacarpal origins as the hand surface.
  const distal=axis(wrist,middle.clone().lerp(ring,.45));
  const span=left?cross(cross(distal,v(1,0,0)),distal):
    cross(cross(distal,axis(little,index)),distal);
  const back=cross(distal,span),proximal=axis(wrist,elbow);
  const dorsal=cross(span,proximal),lateral=cross(proximal,dorsal);
  const at=(x,y,z)=>wrist.clone().addScaledVector(y<0?lateral:span,x*sign)
    .addScaledVector(y<0?proximal:distal,Math.abs(y)).addScaledVector(y<0?dorsal:back,z);
  const part=(x,y,z,r,h,c)=>[at(x,y,z),r,h,c];
  const line=(path,r,h,col,side=span)=>sweep(side,path.map(p=>[p,r,h,col]));
  const mid=(a,b,f)=>a.clone().lerp(b,f);
  // Orient the epicondyles in the actual elbow hinge. The radial head
  // stays on the lateral side while the distal radius turns with the
  // hand. Use this same frame for the shared flexor and extensor origins.
  const upper=axis(elbow,shoulder),fore=proximal.clone().negate();
  const radial=cross(fore,upper).multiplyScalar(sign);
  const front=cross(upper,radial).multiplyScalar(sign);
  const joint=(x,y,z)=>elbow.clone().addScaledVector(radial,x)
    .addScaledVector(upper,y).addScaledVector(front,z);
  const origin=(x,z)=>joint(x,0,-z);
  const humerus=(x,y,z,r,h,col)=>[joint(x,y,z),r,h,col];
  const shaft=elbow.distanceTo(shoulder);
  sweep(radial,[humerus(0,-10,0,4,3,bone),humerus(0,0,0,24,13,bone),
    humerus(0,13,-2,29,12,bone),humerus(0,41,-2,15,10,bone),
    humerus(0,shaft*.58,-1,11,10,bone),humerus(0,shaft-25,0,16,15,bone),
    humerus(0,shaft,0,17,19,bone),humerus(0,shaft+16,0,1,1,bone)],0,true);
  const radius=origin(15,0),ulna=origin(-10,4);
  const insertion=(root,t,z)=>root.clone().addScaledVector(fore,t).addScaledVector(front,z);
  const tip=insertion(ulna,-10,-11);
  sweep(radial,[[tip,8,8,bone],[insertion(ulna,6,-11),10,8,bone],
    [insertion(ulna,20,0),9,10,bone]]);
  // Biceps reaches the radius across the bend. Brachialis attaches to
  // the ulna, and the triceps runs behind the joint to the olecranon.
  // The muscle envelopes follow these endpoints without driving them.
  for(const deep of [true,false]){
    const x=deep?-6:6,z=deep?15:30;
    sweep(radial,[humerus(x,shaft-(deep?138:24),z,4,4,dark),
      humerus(x,shaft*(deep?.37:.61),z,deep?19:22,deep?11:17,belly),
      humerus(x,82,z,deep?16:12,11,stria),humerus(x,39,z,6,4,silk),
      [insertion(deep?ulna:radius,deep?22:38,7),5,2.5,silk]],7,true);
  }
  sweep(radial,[humerus(0,shaft-32,-14,11,9,dark),
    humerus(-3,shaft*.56,-19,26,17,belly),humerus(0,74,-17,20,10,stria),
    humerus(0,37,-16,12,4,silk),[tip,8,3,silk]],8,true);
  // Continue the two shafts inside the last 62 mm drawn by the hand.
  for(const s of [-1,1]){
    const root=s===1?radius:ulna;
    sweep(span,[[insertion(root,9,0),8,7,bone],[insertion(root,19,0),10,10,bone],
      [insertion(root,38,0),6,8,bone],
      part(10*s,-142,0,6,6.9,bone),part(10.5*s,-54,0,6.1,6.4,bone)]);
  }
  // Flexor digitorum superficialis and profundus, flexor pollicis
  // longus. Four superficial, four deep and one long thumb tendon.
  // The colour encodes tension at the distal end in the same 0..15 N
  // range as the digital slips. Belly size is an anatomical estimate.
  const slips=[];
  for(const [d,p] of rays.entries()){
    const x=[14,6,2,-2,-6][d],base=bases[d];
    const root=d?at([0,14,3,-7,-16][d],[0,26,25,24,22][d],1.6-Math.abs(d-2)*.91)
      :base.clone().addScaledVector(distal,-9);
    const forward=axis(base,v(...p.joints[1]));
    const across=cross(v(...p.bend),v(...p.along));
    const normal=cross(forward,across);
    const length=d?root:base.clone().addScaledVector(forward,-10);
    for(const shallow of d?[false,true]:[false]){
      const load=max(0,shallow?p.shallow:p.deep);
      const color=(shallow?band:cord).clone().lerp(shallow?taut:pull,min(1,load/15));
      // The middle and ring slips of superficialis sit palmward of
      // the index and little slips, above the deeper row of profundus.
      // https://pmc.ncbi.nlm.nih.gov/articles/PMC4072815/
      const outer=d===1||d===4;
      const z=shallow?(outer?-13:-15.5):d?-9.6:-12,dx=d?x:10;
      const y0=shallow?-92:-69;
      const toPalm=length.clone().addScaledVector(normal,shallow?-7:-5);
      const bodyX=d?x*1.66:17;
      const head=shallow?joint(-25,12,2):insertion(d?ulna:radius,52,6);
      // Draw an inextensible guide through the tunnel. Track a pale
      // fibre on it. Shorten the belly toward its own origin, scaling
      // both radii to preserve sectional volume under axial shortening.
      const travel=flexorTravel(p,shallow);
      const start=-head.clone().sub(wrist).dot(proximal);
      const stretch=1-travel/(y0-start),bulge=1/Math.sqrt(stretch);
      const bellyAt=(y,h,r,depth,col)=>part(bodyX,start+(y-start)*stretch,h,r*bulge,depth*bulge,col);
      const midBelly=bellyAt(-142,shallow?-20:-11,5,6.6,belly);
      const mark=-23-travel;
      const glint=part(dx,mark,z,1.59,1.48,thread);
      // On the palmar side the superficial bundle lies over the deep
      // one. Only the long flexor passes through here for the thumb.
      // Keep both layers in the same moving mesh. Unroof the forearm
      // without changing the pose, the long thumb flexor or the hand.
      const visible=!deep||!shallow;
      if(visible)slips[d]={load,travel,belly:midBelly[0],marker:glint[0]};
      sweep(span,[[head,2.4,2.7,dark],
        bellyAt(-197,shallow?-19:-11,5.2,shallow?8:6,belly),midBelly,
        part(dx*1.2,y0-travel-22*stretch,z,3,4,stria),part(dx,y0-travel,z,1.72,1.54,silk),
        part(dx,mark-15,z,1.64,1.53,color),part(dx,mark-6,z,1.61,1.51,color),
        glint,part(dx,mark+6,z,1.56,1.44,color),part(dx,-10,z,1.51,1.37,color),
        part(dx,5,z,1.46,1.32,color),part(dx,19,z,1.4,1.29,color),
        [toPalm,1.25,1.22,color]],7,false,visible);
    }
    // Extensor tendons travel over the back of the wrist to the
    // digital hoods. The thumb turns around the dorsal radial tubercle.
    const head=length.clone().addScaledVector(normal,5);
    const end=base.clone().addScaledVector(normal,6.7);
    const along=mid(root,base,.5).addScaledVector(back,6);
    const ex=d?x:10;
    sweep(span,[[joint(24,12,-1),3.3,3.5,dark],part(ex*1.35,-207,14,5.4,8,belly),
      part(ex*1.8,-157,16,5,7.1,belly),part(ex,-109,16,3.3,4.2,stria),
      part(ex,-82,15,2.3,1.5,silk),part(ex,-30,13,1.9,1.4,silk),
      part(ex,-6,14,1.75,1.04,silk),part(d?x:17,12,11,1.61,1.13,silk),
      [along,1.65,1,silk],[head,1.55,1,silk],[end,1.47,.84,silk]],6);
    if(!d)continue;
    const neighbour=bases[d-1];
    sweep(span,[[root,1,2,dark],
      [mid(mid(root,base,.37),mid(thumb,neighbour,.94),d===1?.37:.19),d===1?9:5.1,5.2,belly],
      [mid(mid(root,base,.69),neighbour,.15),4.2,3.7,stria],[base,1.6,1.5,silk]],6);
  }
  // Thenar and hypothenar eminences and the four radial/ulnar
  // wrist movers flanking the central bundles.
  for(const side of [-1,1]){
    const tip=side>0?thumb:little;
    sweep(span,[part(15*side,8,-7,3,3,dark),part(21*side,30,-8,9,8,belly),
      [mid(at(25*side,24,-10),tip,.56),7,6,belly],[tip,1.6,2,silk]],7);
    for(const sign of [-1,1]){
      const x=19*side,z=sign*9;
      sweep(span,[[origin(17*side,z),4,3,dark],part(x*1.32,-184,z,8,11,belly),
        part(x*1.24,-121,z,6,8,belly),part(x*1.18,-72,z,3.5,3.6,stria),
        part(x*1.11,-44,z,2.4,2.3,silk),part(x,-4,z,2.2,2,silk),
        part(x*.8,19,z*.52,2,1.8,silk)],8);
    }
    line([at(20*side,-9,0),at(23*side,3,0),at(18*side,16,-1)],3,1.5,sheath,back);
  }
  // Retinacula arch over, rather than through, the moving cords.
  // Flexor side connects scaphoid and trapezium to pisiform and hamate.
  for(const s of [-1,1]){
    for(let j=0;j<4;j++){
      const points=[];
      for(let k=0;k<=8;k++){
        const u=k/4-1,y=(s<0?7:-13)+j*3+(s<0?0:5*u);
        points.push(at(u*(s<0?18:23),y,s*((s<0?18.7:16.4)-8.2*u**4)));
      }
      line(points,1.7,.71,j===0||j===3?silk:sheath,distal);
    }
  }
  // The leader for the flexor travels with the marked fibre.
  const landmarks=(palm,d=2)=>palm
    ?[slips[d].belly.clone().addScaledVector(dorsal,-5),slips[d].marker.clone(),at(0,10,-18.7)]
    :[at(3.6,-132,16),at(2,-35,13),at(0,-7,16.4)];
  return {dorsal,proximal,landmarks,slips};
}

export function makeWristView(parent){
  const {mesh,prepare,sweep,finish,endPoint}=bundles(parent);
  return (grip,show,deep=false)=>{
    mesh.visible=show;
    if(!show)return;
    if(!mesh.geometry.index)prepare(grip,deep);
    for(let i=0;i<2;i++){
      endPoint.copy(grip.arms[i].shoulder);
      const frame=arm(sweep,grip.poses.slice(5*i,5*i+5),grip.arms[i],i===1&&deep);
      if(i===1)grip.carpus=frame;
    }
    finish();
  };
}
