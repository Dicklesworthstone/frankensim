// A cutaway from forearm to knuckles for makeHandView. Input is the
// same ten digit poses and two arm frames, in mm. No second muscle
// solver or animation clock. Routes and muscle envelopes are schematic.
// Tunnel anatomy and insertions: Presazzi et al., J Ultrasound 2011,
// https://pmc.ncbi.nlm.nih.gov/articles/PMC3558235/ and
// https://www.ncbi.nlm.nih.gov/books/NBK534805/ (dorsal compartments).
import * as T from "three";

const {PI,sin,cos,min,max}=Math;
const v=(...p)=>new T.Vector3(...p);
const tint=c=>new T.Color(c);
const axis=(p,q)=>q.clone().sub(p).normalize();
const cross=(a,b)=>v().crossVectors(a,b).normalize();
const bone=tint(0xffdfaa),silk=tint(0xefdcc0),sheath=tint(0xdeb67d);
const belly=tint(0xac3b31),dark=tint(0x74212a),stria=tint(0xe28162);
const cord=tint(0x932e34),pull=tint(0xff5c43),band=tint(0x128c8e),taut=tint(0x70fbd5);

// Smooth elliptical sections on a moving centre line. Use one indexed
// surface for all the bundles on both arms. Parallel transport avoids
// a sudden roll where a tendon turns through its retinaculum.
function bundles(parent){
  const geometry=new T.BufferGeometry();
  const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({
    vertexColors:true,roughness:.46,side:T.DoubleSide
  }));
  mesh.name="Forearm and carpal tunnel";
  mesh.castShadow=mesh.receiveShadow=true;
  mesh.frustumCulled=false;
  parent.add(mesh);
  let pos=[],color=[],index=[],offset=0;
  const t=v(),u=v(),w=v(),p=v(),a=v(),b=v(),c=tint(0),endPoint=v();
  function sweep(side,route,flutes=0){
    const count=flutes?20:10,steps=3*(route.length-1);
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
      const light=min(1,max(0,p.distanceTo(endPoint)-24)/145);
      c.multiplyScalar(light**3*(4-3*light));
      const first=offset/3;
      for(let k=0;k<count;k++){
        const phi=2*PI*k/count,groove=flutes?cos(flutes*phi+j*.058):0;
        const x=cos(phi)*(r+f*(R-r))*(1+.027*groove),y=sin(phi)*(h+f*(H-h))*(1+.027*groove);
        const shade=.91+.12*groove+.07*sin(phi);
        pos[offset]=p.x+x*u.x+y*w.x;pos[offset+1]=p.y+x*u.y+y*w.y;pos[offset+2]=p.z+x*u.z+y*w.z;
        color[offset]=c.r*shade;color[offset+1]=c.g*shade;color[offset+2]=c.b*shade;
        if(index&&j){
          const m=first+k,n=first+(k+1)%count;
          index.push(m-count,n-count,m,m,n-count,n);
        }
        offset+=3;
      }
    }
  }
  function finish(){
    if(index){
      geometry.setIndex(index);index=null;
      const attribute=(key,values)=>{
        const attr=new T.Float32BufferAttribute(values,3).setUsage(T.DynamicDrawUsage);
        geometry.setAttribute(key,attr);
        return attr.array;
      };
      pos=attribute("position",pos);color=attribute("color",color);
    }
    geometry.attributes.position.needsUpdate=geometry.attributes.color.needsUpdate=true;
    geometry.computeVertexNormals();
    offset=0;
  }
  return {mesh,sweep,finish,endPoint};
}

function arm(sweep,rays,{wrist,elbow}){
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
  const reach=wrist.distanceTo(elbow);
  const origin=(x,z)=>at(x,-reach+9,z);
  // Continue the two shafts inside the last 62 mm drawn by the hand.
  for(const s of [-1,1]){
    const root=origin(9*s,0);
    sweep(span,[[root,5,6,bone],part(9*s,-reach+19,0,9,10,bone),
      part(10*s,-142,0,6,6.9,bone),part(10.5*s,-54,0,6.1,6.4,bone)]);
  }
  // Flexor digitorum superficialis and profundus, flexor pollicis
  // longus. Four superficial, four deep and one long thumb tendon.
  // The colour encodes tension at the distal end in the same 0..15 N
  // range as the digital slips. Belly size is an anatomical estimate.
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
      const z=shallow?-15:-10.8,dx=d?x:10;
      const y0=shallow?-92:-69;
      const insertion=length.clone().addScaledVector(normal,shallow?-7:-5);
      const bodyX=d?x*1.66:17;
      sweep(span,[[origin(shallow?-12:1,-4),2.4,2.7,dark],
        part(bodyX,-197,shallow?-19:-11,5.2,shallow?8:6,belly),
        part(bodyX,-142,shallow?-20:-11,5,6.6,belly),
        part(dx*1.2,y0-22,z,3,4,stria),part(dx,y0,z,1.72,1.54,silk),
        part(dx,-40,z,1.6,1.53,silk),part(dx,-12,z,1.51,1.37,color),
        part(dx,5,z,1.46,1.32,color),part(dx,19,z,1.4,1.29,color),
        [insertion,1.25,1.22,color]],7);
    }
    // Extensor tendons travel over the back of the wrist to the
    // digital hoods. The thumb turns around the dorsal radial tubercle.
    const head=length.clone().addScaledVector(normal,5);
    const end=base.clone().addScaledVector(normal,6.7);
    const along=mid(root,base,.5).addScaledVector(back,6);
    const ex=d?x:10;
    sweep(span,[[origin(12,6),3.3,3.5,dark],part(ex*1.35,-207,14,5.4,8,belly),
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
  return {dorsal,proximal};
}

export function makeWristView(parent){
  const {mesh,sweep,finish,endPoint}=bundles(parent);
  return (grip,show)=>{
    mesh.visible=show;
    if(!show)return;
    for(let i=0;i<2;i++){
      endPoint.copy(grip.arms[i].elbow);
      const frame=arm(sweep,grip.poses.slice(5*i,5*i+5),grip.arms[i]);
      if(i===1)grip.carpus=frame;
    }
    finish();
  };
}
