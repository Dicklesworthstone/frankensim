// Adapter from the wind player's two banks of vents to the shared
// adult hand. Joint centres come from the 500 Hz observations in mm.
// Only the sleeves, shoulder placement and elbow swivel are illustrative.
import * as T from 'three'
import human from '../../../../data/anatomy/human/hand.json' with {type:'json'}
import {armPose} from './arm.js'
import {makeHandView} from './hand.js'

const V=T.Vector3
const {sin,cos}=Math

/** Linkage::pose_at rotated through the measured lateral spread. */
export function jointChain(g:number[],q:number,splay=0){
  const dx=g[3]!*cos(splay)+g[4]!*sin(splay)
  const dy=g[4]!*cos(splay)-g[3]!*sin(splay)
  const side=g[5]!,across=new V(side*dy,-side*dx,0)
  const joints=[new V(g[0]!,g[1]!,g[2]!).multiplyScalar(1000)]
  const angles:number[]=[]
  for(let j=0;j<3;j++){
    const angle=g[9+j]!+g[12+j]!*q
    const tangent=new V(dx*cos(angle),dy*cos(angle),-side*sin(angle))
    angles.push(angle)
    joints.push(joints[j]!.clone().addScaledVector(tangent,1000*g[6+j]!))
  }
  return {joints,angles,side,across,dx,dy}
}

type Geometry=[number,number,number,number,number][]

// The short tube rests on the player's trouser leg. Wrap the cloth
// over the bent knee, leaving its crown at the measured contact plane.
// The folds and the seam are illustrative, in millimetres.
function trouserLeg(){
  const mesh=new T.SphereGeometry(1,80,72)
  const pos=mesh.getAttribute('position'),colours=[]
  const wool=new T.Color(0x39454c)
  for(let i=0;i<pos.count;i++){
    const x=pos.getX(i),y=pos.getY(i),z=pos.getZ(i)
    const thigh=Math.max(0,-y)
    const seam=Math.exp(-((x-.78)**2)/.0018)
    const line=31*y+4*x+1.8*cos(x*4)
    const ridge=(.7*sin(line)+.28*sin(1.7*line))*T.MathUtils.smoothstep(thigh,.05,.37)
    const r=1+.036*ridge+.014*seam
    const width=51+thigh*31
    const depth=z>0?45:58+54*thigh
    pos.setXYZ(i,width*r*x+39*thigh*thigh,
      y*63-223*thigh*thigh,Math.min(0,depth*z*r-45-125*thigh*thigh))
    const c=wool.clone().multiplyScalar(1+.16*ridge-.29*seam-.54*thigh)
    colours.push(c.r,c.g,c.b)
  }
  mesh.setAttribute('color',new T.Float32BufferAttribute(colours,3))
  mesh.computeVertexNormals()
  return new T.Mesh(mesh,new T.MeshStandardMaterial({vertexColors:true,roughness:.95}))
}

export function ventGrip(grip:number[][],shape:Geometry){
  const group=new T.Group(),skin=new T.Group()
  group.add(skin)
  const draw=makeHandView(skin)
  const keyed=shape[10]![0]>.45
  const knee=keyed?undefined:trouserLeg()
  if(knee)group.add(knee)

  // The back vent comes second on the short body. Hand surfaces are
  // always thumb first, while finger picks and readings stay in bore order.
  const order=grip[0]![5]!<0?[0,1,2,3,4]:[1,0,2,3,4]
  order.push(9,5,6,7,8)
  const bones=order.map((i,j)=>{
    const info=human.digits[j%5]!,b=grip[i]!.slice(6,9)
    b[15]=info.nail_mm.thickness*.001
    b[17]=info.pad_mm*.001
    b[18]=j?human.callus_m.left_finger:human.callus_m.left_thumb
    b[19]=human.callus_m.right
    return b
  })
  const arms=[1,-1].map((sign,n)=>{
    // The thumb's CMC is the radial end of the distal carpal row.
    // Place the wrist from that fixed socket on each grip.
    const thumb=grip[order[5*n]!]!
    const wrist=new V(1000*thumb[0]!+20,1000*thumb[1]!+sign*27,-54)
    // Abduct the upper arms a little. A tucked elbow puts the return
    // of the sleeve right behind the thumb in the rear view.
    return armPose(wrist,new V(-42,sign*185,-124),new V(wrist.x-85,sign*293,-261))
  })
  let pose=grip.map(g=>jointChain(g,0)),last:Float32Array|undefined,layer=false
  function update(p:Float32Array,cut:boolean){
    const prev=last
    if(prev&&layer===cut&&Math.abs(p[85]!-prev[85]!)<.0001&&Math.abs(p[87]!-prev[87]!)<.005&&
      grip.every((_,i)=>Math.abs(p[8*i]!-prev[8*i]!)<.00009&&
        Math.abs(p[98+2*i]!-prev[98+2*i]!)<.00009&&Math.abs(p[8*i+1]!-prev[8*i+1]!)<.01&&
        Math.abs(p[8*i+3]!-prev[8*i+3]!)<.02&&(!cut||Math.abs(p[8*i+4]!-prev[8*i+4]!)<.05)))return false
    layer=cut
    last=p.slice()
    if(knee){
      const [x,,wall,bore]=shape[9]!
      knee.position.set(x*1000,0,-(wall+bore)*1000-Math.max(0,p[87]!))
    }
    pose=grip.map((g,i)=>jointChain(g,p[i*8]!,p[98+i*2]!))
    const poses=order.map((i,id)=>{
      const d=id%5,left=id<5,g=pose[i]!,opposed=!d,k=i*8
      const [axis,hole,wall,bore]=shape[i]!
      const radius=1000*(wall+bore),x0=axis*1000
      const tip=g.joints[3]!
      const along=tip.clone().sub(g.joints[2]!).normalize()
      const bend=new V().crossVectors(along,g.across).negate()
      const joints=g.joints.map(v=>v.toArray())
      // The grip frame ends at the centre of the pulp, the general
      // hand takes the free end of a short nail or the thumb's pad.
      const scale=[1.24,1,1.035,.974,.865][d]!
      const end=tip.clone()
      if(opposed)end.z+=7.6
      else end.addScaledVector(along,8.4*scale)
      joints[3]=end.toArray()
      // Match Linkage::rim in the two rotated pulp axes, including
      // tangential slip. Blend back into the side folds below the nail.
      const size=[1,1,1.075,.996,.82][d]!
      const bearing=i===9&&keyed?18.35-27*sin(p[85]!):radius
      const approach=1-T.MathUtils.smoothstep(g.side*tip.z-bearing,7.6,12.4)
      const pulp=(x:number,y:number,z:number,volar:number)=>{
        const a=(x-tip.x)*g.dx+(y-tip.y)*g.dy
        const b=(x-tip.x)*g.dy-(y-tip.y)*g.dx
        const free=tip.z-g.side*(7.6-(a*a/32+b*b/24)/size)
        const u=T.MathUtils.smoothstep(volar,.14,.55)*
          (1-T.MathUtils.smoothstep(Math.abs(a),5.1*size,8.7*size))
        return z+approach*u*(free-z)
      }
      const support=(x:number,y:number)=>{
        const surface=Math.sqrt(Math.max(0,radius*radius-y*y))
        if(i===9&&keyed){
          const r=((x-x0+65)/7.9)**2+(y/5.1)**2
          if(r<1)return -16.7+27*sin(p[85]!)-1.65*Math.sqrt(1-r)
        }
        // There is no wood across a vent. Let the pulp bulge a little
        // through the open centre while bearing on the complete rim.
        const r=((x-x0)**2+y*y)/(hole*1000)**2
        return g.side*(surface-(i!==9&&r<1?p[k+1]!*(1-r):0))
      }
      return {id,d,left,opposed,shortNail:true,slope:0,bone:bones[id]!,joints,
        along:along.toArray(),bend:bend.toArray(),active:p[k+2]!>0,
        pressure:p[k+3]!,indent:p[k+1]!,deep:p[k+4]!,shallow:0,nailBend:0,
        ligament:Math.abs(p[k+6]!)*.001,support,pulp}
    })
    draw({poses,arms},cut)
    for(const m of skin.children)if(m instanceof T.Mesh)m.geometry.boundingSphere=null
    return true
  }
  // The five rays share a continuous skin. Resolve a visible hit to
  // the nearest phalanx, retaining the original bore index on both sides.
  function pick(hit:T.Intersection){
    if(hit.object.parent!==skin)return
    const point=group.worldToLocal(hit.point.clone()),shaft=new T.Line3(),near=new V()
    let winner:number|undefined,limit=15*15
    for(const [i,g] of pose.entries())for(let j=0;j<3;j++){
      shaft.set(g.joints[j]!,g.joints[j+1]!).closestPointToPoint(point,true,near)
      const d=point.distanceToSquared(near)
      if(d<limit){limit=d;winner=i}
    }
    return winner
  }
  return {group,pose:update,tip:(i:number)=>pose[i]!.joints[3]!,pick}
}
