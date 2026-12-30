import * as T from 'three'
import {recitalRenderer} from './recitalRenderer'
import {pinch} from './handling'
import {restingTip} from './dudukHands'
import {ventGrip} from './anatomy/ventGrip'
import type {lowerFace} from './anatomy/embouchure'
import {chest,diaphragmEdge,oralFrame,Part} from './windAnatomy'
import adult from '../../../data/anatomy/human/airway.json' with {type:'json'}
import {mergeGeometries} from 'three/examples/jsm/utils/BufferGeometryUtils.js'

export type Geometry = [number,number,number,number,number][]
export type Probe = {row:Float32Array,tip:Float32Array,player?:Float32Array,oral?:Float32Array}
type GPURenderer = T.WebGLRenderer & {
  init():Promise<void>
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>
  onDeviceLost:(info:{message:string})=>void
}
type Factory = {createWebGPURendererClass(lib:typeof import('three/webgpu'),options:object):new(o:T.WebGLRendererParameters)=>GPURenderer}
const [load] = Object.values(import.meta.glob<Factory>('../../../../franken_threed/tools/ingest/three_renderer.mjs'))
const tau=2*Math.PI
const V=T.Vector3

// Longitudinal strips, earlywood, pores and the dark end of the binding.
function timber(cane:boolean){
  const width=cane?512:2048,height=512,bytes=new Uint8Array(width*height*4)
  let state=115
  const noise=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296-.5)
  const fibre=Array.from({length:height},()=>noise())
  const base=cane?[218,177,122]:[104,49,31]
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const t=i/width,v=j/height*tau
    const curl=Math.sin(t*9+v*2)+.41*Math.sin(t*26+v*4)
    const u=j+(cane?.48:5.9)*curl+1.4*Math.sin(11*t+v*6)
    const k=(j*width+i)*4,rnd=fibre[(Math.floor(u)+height)%height]!
    const ray=Math.cos(u*.577+Math.sin(t*18+v*4))
    const figure=Math.sin(v*12+.86*curl+.3*Math.sin(t*18+v*2))
    const fleck=rnd<-.19&&Math.sin(v*45+t*400)+noise()>.64?.73:1
    const grain=.23*rnd+.06*ray+.097*figure+.075*noise()+.105*Math.cos(u*tau/64+curl)
    const f=cane?(1+grain*.47)*(.9+.24*(1-t)):(1+grain)*fleck
    for(let c=0;c<3;c++)bytes[k+c]=Math.min(255,base[c]!*f)
    bytes[k+3]=255
  }
  const tex=new T.DataTexture(bytes,width,height)
  tex.wrapT=T.RepeatWrapping
  tex.colorSpace=T.SRGBColorSpace
  tex.anisotropy=4
  tex.magFilter=T.LinearFilter;tex.minFilter=T.LinearMipmapLinearFilter;tex.generateMipmaps=true;tex.needsUpdate=true
  return tex
}

// A maker's mark on the front of the unpierced foot. Bend the brass
// back and enamel face about the axis of the stock. Decorative only.
function makerMark(){
  const face=document.createElement('canvas')
  face.width=1280;face.height=256
  const c=face.getContext('2d')!
  c.fillStyle='#103035';c.fillRect(0,0,1280,256)
  c.strokeStyle='#d8aa60';c.lineWidth=6
  c.beginPath();c.roundRect(16,16,1248,224,96);c.stroke()
  c.fillStyle='#fff0bd';c.font='bold 157px Georgia, serif'
  c.textBaseline='middle';c.textAlign='center'
  c.fillText('FrankenSim',640,139,796)
  for(const x of [128,1152]){
    c.save();c.translate(x,128);c.beginPath()
    for(let i=0;i<16;i++){
      const a=i*tau/16,r=i%2?46:78
      c.lineTo(r*Math.cos(a),r*Math.sin(a))
    }
    c.closePath();c.stroke();c.restore()
  }
  const map=new T.CanvasTexture(face)
  map.anisotropy=4;map.colorSpace=T.SRGBColorSpace
  return map
}
function cartouche(x:number,metal:T.Material,map:T.Texture){
  const badge=new T.Group()
  badge.position.x=x;badge.rotation.x=.51
  const wrap=(geometry:T.BufferGeometry,r:number,material:T.Material)=>{
    const pos=geometry.getAttribute('position')
    for(let i=0;i<pos.count;i++){
      const y=pos.getY(i),a=y/11.6,d=r+pos.getZ(i)
      const taper=1-.069*(y/4.6)**4
      pos.setXYZ(i,pos.getX(i)*taper,d*Math.sin(a),d*Math.cos(a))
    }
    geometry.computeVertexNormals()
    badge.add(new T.Mesh(geometry,material))
  }
  wrap(new T.BoxGeometry(41,9.2,.62,1,28),11.25,metal)
  wrap(new T.PlaneGeometry(40,8.1,1,28),11.66,new T.MeshStandardMaterial({map,metalness:.24,roughness:.32}))
  const stone=new T.MeshStandardMaterial({color:0x239e9b,metalness:.4,roughness:.16,flatShading:true})
  for(const sign of [-1,1]){
    const jewel=new T.Mesh(new T.IcosahedronGeometry(1.14,0),stone)
    jewel.scale.z=.54;jewel.position.set(sign*16,0,11.72)
    badge.add(jewel)
  }
  return badge
}

function reflection(){
  const data=new Uint16Array(512*256*4)
  for(let j=0;j<256;j++)for(let i=0;i<512;i++){
    const x=i/512,y=j/256
    const strip=(u:number,v:number,w:number,h:number)=>Math.exp(-(((x-u)/w)**8+((y-v)/h)**8))
    const a=4*strip(.7,.7,.19,.073)+1.9*strip(.22,.38,.052,.24)+.32*strip(.49,.87,.4,.12)
    const b=5*strip(.52,.63,.031,.28)+2*strip(.25,.19,.23,.045)
    const k=(j*512+i)*4
    ;[.06+a+.45*b,.055+.8*a+.8*b,.05+.5*a+b,1].forEach((v,n)=>data[k+n]=T.DataUtils.toHalfFloat(v))
  }
  const tex=new T.DataTexture(data,512,256,T.RGBAFormat,T.HalfFloatType)
  tex.mapping=T.EquirectangularReflectionMapping;tex.needsUpdate=true
  return tex
}

// Coordinates in mm along the instrument and radians around it. The
// angular subdivisions agree along every patch boundary, including the
// edges of each pierced patch. Normals follow the continuous turned stock.
// The cut normal points toward the viewer. Turning the section over
// exposes the other set of drillings without closing the bore.
function body(shape:Geometry,cut:0|1|-1){
  const halves=cut?[cut===1?Math.PI:0]:[0,Math.PI]
  const L=shape[10]![0]*1000
  const R=1000*(shape[0]![2]+shape[0]![3]),r=shape[0]![3]*1000
  const xyz:number[]=[],uv:number[]=[],colors:number[]=[],ids:number[]=[],normals:number[]=[]
  const point=(x:number,a:number,rho:number,shade:number,n?:T.Vector3)=>{
    const v=n??new V(0,Math.sin(a),Math.cos(a))
    xyz.push(x,rho*Math.sin(a),rho*Math.cos(a));uv.push(x/L,a/tau)
    colors.push(shade,shade,shade)
    normals.push(v.x,v.y,v.z)
  }
  const grid=(na:number,nb:number,emit:(a:number,b:number)=>void,inv=false)=>{
    const base=xyz.length/3
    for(let j=0;j<=nb;j++)for(let i=0;i<=na;i++){
      emit(i/na,j/nb)
      if(i<na&&j<nb){
        const k=base+i+j*(na+1),l=k+na+1
        if(inv)ids.push(k,l,k+1,l,l+1,k+1)
        else ids.push(k,k+1,l,l,k+1,l+1)
      }
    }
  }
  // The annulus meets the cylinder along a rectangle in the unwrapped
  // chart. The inner edge is a true round drilling, even on the inside.
  const square=(u:number)=>{
    const f=4*u
    const [s,t]=f<=1?[1,2*f-1]:f<=2?[3-2*f,1]:f<=3?[-1,5-2*f]:[2*f-7,-1]
    const d=Math.hypot(s,t)
    return {s,t,c:s/d,y:t/d}
  }
  const N=48,margin=5.75,fillet=.52
  const far=L-1.4,near=89.4
  const stops=[near,...shape.slice(0,10).flatMap(([x])=>[x*1000-margin,x*1000+margin]),far]
  for(let k=1;k<stops.length;k++){
    const start=stops[k-1]!,end=stops[k]!
    const h=k%2===0?shape[(k-2)/2]:undefined
    for(const centre of halves){
      const hole=h&&h[4]===centre
      const sign=centre===0?1:-1
      const radial=(a:number)=>new V(0,Math.sin(a),Math.cos(a))
      for(const radius of [R,r]){
        const inner=radius===r
        const shade=inner?.037:1
        const half=Math.asin(5.42/radius)
        const nx=hole?N:1
        for(const side of [-1,1]){
          grid(nx,28,(u,v)=>{
            const a=centre+side*(half+(Math.PI/2-half)*(side>0?v:1-v))
            point(start+(end-start)*u,a,radius,shade,radial(a).multiplyScalar(inner?-1:1))
          },inner)
        }
        if(!hole){
          grid(1,N,(u,v)=>{
            const a=centre+(2*v-1)*half
            point(start+(end-start)*u,a,radius,shade,radial(a).multiplyScalar(inner?-1:1))
          },inner)
          continue
        }
        const x=h[0]*1000,d=h[1]*1000+(inner?0:fillet)
        grid(4*N,3,(u,v)=>{
          const {s,t,c,y}=square(u)
          const a=centre+t*half*(1-v)+Math.asin(y*d/radius)*v
          point(x+s*margin*(1-v)+c*d*v,a,radius,shade,radial(a).multiplyScalar(inner?-1:1))
        },inner)
      }
      if(hole){
        const x=h[0]*1000,d=h[1]*1000
        grid(4*N,7,(u,v)=>{
          const {c,y}=square(u),phi=v*Math.PI/2
          const dia=d+fillet*(1-Math.sin(phi)),rho=R-fillet*(1-Math.cos(phi))
          const a=centre+Math.asin(dia*y/rho)
          const n=radial(a).multiplyScalar(Math.cos(phi))
            .addScaledVector(new V(-c,-sign*y,0),Math.sin(phi)).normalize()
          point(x+c*dia,a,rho,1-.52*v,n)
        })
        grid(4*N,6,(u,v)=>{
          const {c,y}=square(u),rho=R-fillet-(R-fillet-r)*v
          point(x+d*c,centre+Math.asin(d*y/rho),rho,.038+.442*(1-v)**3,new V(-c,-sign*y,0))
        })
      }
    }
    if(cut)for(const s of [-1,1])grid(1,1,(u,v)=>point(start+(end-start)*u,s*Math.PI/2,r+(R-r)*v,.9,new V(0,0,cut)),s!==cut)
  }
  // Round over both exposed ends. Preserve the circumferential divisions
  // of the adjoining chart on both sides of the wall.
  for(const centre of halves)for(const s of [-1,1]){
    const anchor=s>0?far:near
    for(const band of [-1,0,1]){
      const az=(u:number,rad:number)=>{
        const span=Math.asin(5.42/rad)
        return centre+(band===0?(u*2-1)*span:band*(span+(Math.PI/2-span)*(band<0?1-u:u)))
      }
      grid(band===0?N:28,17,(u,v)=>{
        const i=Math.round(17*v)
        const phi=Math.min(8,Math.max(0,i<=8?i:17-i))*Math.PI/16
        const inside=i>=9
        const a=az(u,inside?r:R)
        const normal=new V(s*Math.sin(phi),0,0)
        const factor=(inside?-1:1)*Math.cos(phi)
        normal.setY(factor*Math.sin(a));normal.setZ(factor*Math.cos(a))
        const rho=(inside?r:R)+(inside?1:-1)*1.4*(1-Math.cos(phi))
        point(anchor+s*1.4*Math.sin(phi),a,rho,inside?.043+.58*Math.sin(phi):1-.31*Math.sin(phi),normal)
      },s===1)
    }
  }
  const g=new T.BufferGeometry()
  g.setIndex(ids)
  for(const [name,arr,stride] of [['position',xyz,3],['normal',normals,3],['uv',uv,2],['color',colors,3]] as const)
    g.setAttribute(name,new T.Float32BufferAttribute(arr,stride))
  return g
}

// The two blades share a mean separation and a 150 µm camber across
// the 18 mm working slit. Wings outside the slit are bound together.
// Section between the tip and regulator is illustrative. Nothing in
// this geometric interpolation is fed into the acoustic solve.
function blade(side:number,material:T.Material,half=false){
  const g=new T.BufferGeometry(),base:number[]=[],uv:number[]=[],ids:number[]=[]
  const tint:number[]=[],edge:number[]=[],weight:number[]=[]
  const nx=44,ny=60,per=(nx+1)*(ny+1)
  for(let skin=0;skin<2;skin++)for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
    const t=i/nx,x=88*t,y=half?j/ny:2*j/ny-1
    const f=T.MathUtils.smoothstep(t,.04,1)
    const w=14.1-6.3*f
    const depth=7.8*Math.pow(t,1.32)
    const gauge=.22+.56*f
    const span=w-gauge*skin
    const a=y*Math.PI/2
    const bow=Math.cos(a)
    const v=span*Math.sin(a)
    const z=bow*(depth+gauge*(1-skin))
    base.push(x,v,side*z);uv.push(t,.5+y*.46)
    const shade=skin?.22:(.54+.46*Math.sqrt(Math.max(0,bow)))*(1-.21*f)
    tint.push(shade,shade,shade)
    weight.push((1-T.MathUtils.smoothstep(x,0,41))*(1-T.MathUtils.smoothstep(Math.abs(v),9,9.6)))
    edge.push(.075*(1-2*Math.min(1,Math.abs(v)/9)))
    const k=skin*per+j*(nx+1)+i,l=k+nx+1
    if(i<nx&&j<ny){
      if((side>0)!==!!skin)ids.push(k,k+1,l,l,k+1,l+1)
      else ids.push(k,l,k+1,l,l+1,k+1)
    }
    if(skin===0&&i===0&&j<ny){
      if(side>0)ids.push(k,l,k+per,l,l+per,k+per)
      else ids.push(k,k+per,l,l,k+per,l+per)
    }
    if(half&&!skin&&!j&&i<nx)ids.push(k,k+per,k+1,k+1,k+per,k+1+per)
  }
  const p=new T.Float32BufferAttribute(base,3)
  g.setIndex(ids);g.setAttribute('position',p)
  g.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  g.setAttribute('color',new T.Float32BufferAttribute(tint,3))
  const normal=new T.Float32BufferAttribute(new Float32Array(base.length),3)
  g.setAttribute('normal',normal)
  // Recompute the shading normals on both faces as the opening moves.
  function bend(gap:number,magnification:number){
    for(let i=0;i<p.count;i++){
      const open=Math.max(0,gap+edge[i]!)
      p.setZ(i,base[3*i+2]!+side*weight[i]!*open*magnification*.5)
    }
    g.computeVertexNormals()
    p.needsUpdate=true
  }
  bend(.30,1)
  return {mesh:new T.Mesh(g,material),bend}
}

// Outside surface of a blade at a lip vertex. Both views meet the
// same camber, width and curvature as the moving mesh above.
function bearing(u:number,z:number,gap:number){
  const t=u/88,f=T.MathUtils.smoothstep(t,.04,1),span=14.1-6.3*f
  const wall=(.22+.56*f+7.8*t**1.32)*Math.sqrt(Math.max(0,1-(z/span)**2))
  const open=Math.max(0,gap+.075*(1-2*Math.min(1,Math.abs(z)/9)))
  return wall+.5*open*(1-T.MathUtils.smoothstep(u,0,41))*(1-T.MathUtils.smoothstep(Math.abs(z),9,9.6))
}

// Median section in the anatomical frame. The two lips bear on the
// outer skins of the very same blade profile used in the reed view.
function embouchure(reed:T.Material){
  const {root,jaw,blade:poseTongue}=oralFrame()
  const sides=[-1,1].map(sign=>{
    const b=blade(sign,reed,true)
    b.mesh.rotation.x=-Math.PI/2;root.add(b.mesh)
    const lip=new Part(),upper=sign>0
    // The lower dental arch is recessed. Keep the vestibules clear of
    // the incisor edges. Carry the wet margins under the external roll
    // and show a cross section through orbicularis oris behind them.
    const back=upper?-5.4:-7.6
    lip.section([[back,11],[back,4],[back+1,1.5],[-2,0],[3.6,0],[6,.5],
      [9.8,1.9],[11,upper?3.8:4.4],[10,upper?5.9:6.9],[7.1,upper?7.9:9.3],
      [4,upper?11:12],[upper?3.6:.7,16],[back+.9,16]],0xc97b5e,0,14,.3)
    lip.section([[back+.9,3],[back+2,.84],[3.6,.37],[6,.9],[9.8,2.8],[8,3.7],
      [2,2.55],[back+1.4,5.7]],0xe78370,.23,3,.13)
    lip.section([[back+1.7,8],[back+2.6,4],[1,3.36],[7.4,4.9],
      [5.1,upper?7.8:9.1],[-.4,12],[back+1.1,13]],0xa74e43,.22,2,.16)
    for(let i=0;i<4;i++)lip.cord([[back+2,6+i*1.37,.47],[-.3,4.7+i*1.5,.47],
      [6.6-i*.89,5+i*1.1,.47]],.13,0xe68b6b,15)
    const m=lip.build(root),pos=m.geometry.attributes.position!,rest=pos.array.slice()
    m.scale.y=sign
    const index=sign<0?80:88
    return (p:Float32Array,gap:number,tip:number,material:T.Material)=>{
      b.mesh.position.x=tip;b.mesh.material=material;b.bend(gap,1)
      const squeeze=p[index+1]!,move=p[index]!
      const rootTravel=upper?0:-1000*adult.mandible_lever_m*Math.sin(p[130]!)
      for(let i=0;i<pos.count;i++){
        const x=rest[3*i]!,y=rest[3*i+1]!,z=rest[3*i+2]!
        const front=x+squeeze*Math.exp(-(((y-4)/5)**2))*T.MathUtils.smoothstep(x,0,8)
        const h=bearing(Math.max(0,front-tip),z,gap)
        const u=T.MathUtils.smoothstep(y,2,15)
        pos.setXYZ(i,front,Math.max(h,y+(h-move)*(1-u)+rootTravel*u),z)
      }
      pos.needsUpdate=true;m.geometry.computeVertexNormals()
    }
  })
  const tip=poseTongue(1000*adult.tongue_rest_gap_m,0,-.22)!
  return {root,tip,pose(p:Float32Array,gap:number,material:T.Material){
    jaw.rotation.z=p[130]!
    const drop=-1000*adult.mandible_lever_m*Math.sin(p[130]!)
    const floor=-.22-.5*Math.max(0,gap+.075)
    poseTongue(p[128]!,drop,floor,p[94]!)
    for(const side of sides)side(p,gap,tip,material)
  }}
}

// The key is a lever on two stationary lugs. The foot cup travels by
// exactly one radius from the seated position at full lift.
function extension(at:number,r:number,silver:T.Material,pad:T.Material){
  const frame=new T.Group(),lever=new T.Group()
  const pivot=at-38
  const rod=(a:T.Vector3,b:T.Vector3,rad:number,parent:T.Group,m=silver)=>{
    const delta=b.clone().sub(a)
    const piece=new T.Mesh(new T.CylinderGeometry(rad,rad,delta.length(),24),m)
    piece.position.copy(a).lerp(b,.5)
    piece.quaternion.setFromUnitVectors(new V(0,1,0),delta.normalize())
    parent.add(piece)
  }
  for(const y of [-3.5,3.5]){
    rod(new V(pivot,y,-9.7),new V(pivot,y,-16.7),1.32,frame)
    rod(new V(pivot,y,-10.3),new V(pivot,y,-11.5),2.25,frame)
  }
  rod(new V(pivot,-5.18,-16.7),new V(pivot,5.18,-16.7),1.47,frame)
  lever.position.set(pivot,0,-16.7)
  rod(new V(-27,0,0),new V(36.6,0,0),1.07,lever)
  const cup=(x:number,y:number,z:number,w:number,d:number,thickness:number)=>{
    const disc=new T.Mesh(new T.SphereGeometry(1,36,18),silver)
    disc.scale.set(w,d,thickness)
    disc.position.set(x,y,z);lever.add(disc)
  }
  cup(-27,0,0,7.9,5.1,1.65)
  cup(38,0,1.97,r+1.75,r+1.75,2.22)
  rod(new V(38,0,2.1),new V(38,0,4.1),r+1.6,lever)
  rod(new V(38,0,4.1),new V(38,0,5.7),r+1.5,lever,pad)
  for(const x of [-19,-17,19,21])rod(new V(x,0,0),new V(x+.76,0,0),1.37,lever)
  frame.add(lever)
  return {frame,lever}
}

export async function stage(canvas:HTMLCanvasElement,status:HTMLElement,selectDigit:(i:number)=>void){
  const scene=new T.Scene(),pivot=new T.Group(),instrument=new T.Group()
  scene.add(pivot);pivot.add(instrument)
  const camera=new T.PerspectiveCamera(32,1,.5,2800)
  const wood=timber(false),cane=timber(true),enamel=makerMark()
  scene.environment=reflection();scene.environmentIntensity=.52
  const lamp=(x:number,y:number,z:number,color:number,power:number)=>{
    const light=new T.DirectionalLight(color,power)
    light.position.set(x,y,z).multiplyScalar(110);scene.add(light)
    return light
  }
  const keyLight=lamp(-3,5,4,0xffebda,1.85)
  lamp(1,3,-2,0x99dfff,2.67);lamp(2,-4,-2,0xffbf88,.95)
  scene.add(new T.HemisphereLight(0xf6efe1,0x413339,.33))
  // Millimetres, centred on the part being inspected. Keep the finger
  // shadows attached to the wood as the player lifts and rolls each pad.
  keyLight.castShadow=true
  const shadow=keyLight.shadow
  shadow.mapSize.set(1536,1536)
  Object.assign(shadow.camera,{left:-310,right:310,bottom:-310,top:310,near:120,far:1500})
  shadow.bias=-.00008;shadow.normalBias=.22;shadow.radius=2.3
  const studioShadow=shadow.clone()
  let fast:T.WebGLRenderer|undefined,native:GPURenderer|undefined,gpu:GPURenderer|undefined
  let pending:Promise<void>|undefined,w=0,h=0,density=0,dirty=true
  const api=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu
  const studio='FrankenThreeD · WebGPU',quick='WebGL 2 · Fast'
  const choice=recitalRenderer(canvas,status,!!(api&&load),studio)
  function activate(device?:GPURenderer){
    gpu=device
    keyLight.shadow=device?studioShadow:shadow
    camera.coordinateSystem=keyLight.shadow.camera.coordinateSystem=
      device?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem
    keyLight.shadow.camera.updateProjectionMatrix()
    density=0;dirty=true
  }
  function fallback(error:unknown){
    console.warn('Duduk WebGPU unavailable',error)
    choice.unavailable()
    const failed=native
    native=pending=undefined
    activate()
    failed?.dispose()
    if(!fast)status.textContent='3D unavailable · audio and probes only'
  }
  async function install(){
    if(!api||!load)throw Error('No WebGPU')
    const [adapter,{createWebGPURendererClass},lib]=await Promise.all([
      api.requestAdapter(),load(),import('three/webgpu')])
    if(!adapter)throw Error('No WebGPU adapter')
    const GPU=createWebGPURendererClass(lib,{firstAdapter:{gpu:api,adapter},maxDraws:192,
      visualPreset:'cinematic',visualStaging:'none',autoIbl:'none',agxLook:'punchy',idleRefine:true,idleMaxSamples:20})
    const r=native=new GPU({canvas:choice.film,alpha:true,antialias:true})
    await r.init()
    r.shadowMap.enabled=true;r.shadowMap.type=T.PCFShadowMap
    r.onDeviceLost=info=>{if(native===r)fallback(info.message)}
    return r
  }
  try{
    fast=new T.WebGLRenderer({canvas,alpha:true,antialias:true})
    fast.toneMapping=T.AgXToneMapping;fast.toneMappingExposure=1.21
    fast.shadowMap.enabled=true;fast.shadowMap.type=T.PCFShadowMap
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();if(!gpu)status.textContent='Waiting for graphics…'})
    canvas.addEventListener('webglcontextrestored',()=>{dirty=true})
  }catch{if(!api||!load)return}
  if(fast){
    activate()
    choice.bind(async studio=>{
      try{
        if(!studio)await pending
        activate(studio?native??await install():undefined)
      }catch(e){fallback(e)}
    })
  }else{
    try{activate(await install())}catch(e){fallback(e);return}
  }
  function present(studioFrame:boolean){
    choice.show(studioFrame)
    const label=studioFrame?studio:quick
    if(status.textContent!==label)status.textContent=label
    if(canvas.dataset.renderer!==label)canvas.dataset.renderer=label
    if(!canvas.dataset.ready)canvas.dataset.ready='1'
  }
  let skin:T.Mesh,bindings:T.Group,blades:ReturnType<typeof blade>[]=[]
  const sections=new Map<1|-1,T.Mesh>()
  let key:ReturnType<typeof extension>|undefined
  let player:ReturnType<typeof ventGrip>|undefined
  let thorax:ReturnType<typeof chest>|undefined
  let mouth:ReturnType<typeof embouchure>|undefined
  let cheeks:ReturnType<typeof lowerFace>|undefined
  let makeFace:typeof lowerFace|undefined,faceAsked=false
  let grip:number[][],geometry:Geometry
  let length=490,focus='whole',roll=-.77,yaw=.43,slope=0,zoom=1,pan=0
  let drag:number|undefined,cutRoll=0,face:1|-1=1
  let dx=0,dy=0
  let stopper:T.Group
  function build(shape:Geometry,gold:boolean,joints:number[][]){
    const materials=new Set<T.Material>()
    // The shared player creates its own skin and cloth maps. The wood
    // and reed textures on the instrument are reused across builds.
    player?.group.traverse(obj=>{
      if(obj instanceof T.Mesh&&obj.material instanceof T.MeshStandardMaterial){
        obj.material.map?.dispose()
        obj.material.normalMap?.dispose()
      }
    })
    instrument.traverse(obj=>{
      if(obj instanceof T.Mesh){obj.geometry.dispose();materials.add(obj.material)}
    })
    materials.forEach(m=>m.dispose());instrument.clear()
    length=shape[10]![0]*1000
    geometry=shape;grip=joints;player=undefined
    const mat=(color:number,metalness=0,roughness=.44,map:T.Texture|null=null,vertexColors=false)=>
      new T.MeshStandardMaterial({color:gold?0xf0bb58:color,metalness:gold?.94:metalness,
        roughness:gold?.235:roughness,map:gold?null:map,vertexColors,side:T.DoubleSide})
    const shaft=mat(0xfff4eb,.035,.425,wood,true)
    skin=new T.Mesh(body(shape,0),shaft)
    sections.clear()
    instrument.add(skin)
    const reed=mat(0xfff5e1,0,.57,cane,true)
    blades=[-1,1].map(sign=>blade(sign,reed))
    instrument.add(...blades.map(b=>b.mesh))
    bindings=new T.Group();instrument.add(bindings)
    const brass=mat(0xdcb170,.88,.29),dark=mat(0x21130f,.05,.59),cord=mat(0x994529,.05,.59)
    bindings.add(cartouche(length-48,brass,enamel))
    key=length>450?extension(shape[9]![0]*1000,shape[9]![1]*1000,mat(0xdddedd,.93,.185),dark):undefined
    if(key)instrument.add(key.frame)
    const pieces=new Map<T.Material,T.BufferGeometry[]>()
    function band(x:number,y:number,z:number,wire:number,m:T.Material){
      const ring=new T.TorusGeometry(1,wire/10,10,96)
      const p=ring.attributes.position!
      for(let i=0;i<p.count;i++){
        const a=Math.atan2(p.getY(i),p.getX(i)),dr=10*(Math.hypot(p.getX(i),p.getY(i))-1)
        p.setXYZ(i,x+10*p.getZ(i),(y+dr)*Math.cos(a),(z+dr)*Math.sin(a))
      }
      ring.computeVertexNormals()
      if(!pieces.has(m))pieces.set(m,[])
      pieces.get(m)!.push(ring)
    }
    for(const x of [90,98,104,length-23,length-13,length-4]){
      band(x,11,11,.38,dark)
      band(x+1,10.92,10.92,.35,brass)
    }
    for(let i=0;i<25;i++)band(69+i*.73,8.69-i*.029,5.78+i*.093,.41,i%6===0?cord:dark)
    for(let i=0;i<10;i++)band(42+i*.78,11.55-i*.083,3.32+i*.079,.45,i===0||i===9?brass:cord)
    for(const side of [-1,1]){
      // Narrow folded tapes reinforce the outside of the ghamish.
      const seam=Array.from({length:28},(_,j)=>{
        const x=3+j*2.5
        return new V(x,side*(14.1-6.3*T.MathUtils.smoothstep(x/88,.04,1)),0)
      })
      bindings.add(new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(seam),50,.43,10),dark))
    }
    for(const [m,parts] of pieces){
      bindings.add(new T.Mesh(mergeGeometries(parts),m));parts.forEach(g=>g.dispose())
    }
    for(const sign of [-1,1]){
      const rail=new T.Mesh(new T.CapsuleGeometry(1.26,24,6,20),cord)
      rail.position.set(46,0,sign*4.26);rail.rotation.z=.039
      bindings.add(rail)
    }
    // Diamond and chevron lines cut around the narrow brown foot band.
    const inlay=[]
    for(const sign of [-1,1]){
      const points=Array.from({length:33},(_,j)=>{
        const a=j*Math.PI/16
        return new V(length-17.4+sign*(j%2?2.7:0),11.02*Math.sin(a),11.02*Math.cos(a))
      })
      inlay.push(new T.TubeGeometry(new T.CatmullRomCurve3(points),224,.205,6))
    }
    bindings.add(new T.Mesh(mergeGeometries(inlay),brass));inlay.forEach(g=>g.dispose())
    // Tethered protective cap, shown removed from the speaking end.
    // Its pose, like the instrument's pose, is illustrative.
    stopper=new T.Group()
    bindings.add(stopper)
    const cap=mat(0xd2aa79,.08,.42,cane)
    const cordPath=(points:T.Vector3[],rad:number,m:T.Material)=>
      new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(points),36,rad,8),m)
    const ties=[
      [new V(45,-11,0),new V(52,-18,-5),new V(71,-23,-11),new V(79,-27,-13)],
      [new V(48,-11,0),new V(58,-15,-3),new V(72,-20,-9),new V(79,-27,-13)]
    ]
    for(const path of ties)stopper.add(cordPath(path,.39,dark))
    const cover=new T.Group()
    cover.position.set(79,-27,-13)
    cover.rotation.set(.79,.24,.33)
    const plate=new T.Mesh(new T.CapsuleGeometry(2.72,23,8,32),cap)
    plate.scale.x=1.8;plate.position.y=-10.8
    cover.add(plate)
    for(const x of [-2,2]){
      const flank=new T.Mesh(new T.CapsuleGeometry(1.07,22,6,20),brass)
      flank.position.set(x,-10.8,.02)
      flank.scale.z=4.5;cover.add(flank)
    }
    for(const y of [-.8,-1.8,-20.3,-21.3]){
      const seam=new T.Mesh(new T.TorusGeometry(4.67,.34,6,36),dark)
      seam.rotation.x=Math.PI/2;seam.position.y=y;cover.add(seam)
    }
    stopper.add(cover)
    instrument.traverse(m=>{if(m instanceof T.Mesh)m.castShadow=m.receiveShadow=true})
    dirty=true
  }
  let digit=6
  function reset(next=focus,index=digit){
    focus=next;roll=next==='tip'?Math.PI/2:next==='foot'?-2.54:next==='holes'?-.22:-.77
    yaw=next==='tip'?1.48:next==='foot'?-.41:next==='holes'?-.26:.43
    if(next==='both'||next==='left'||next==='right'){
      roll=next==='both'?-.035:next==='left'?.32:-.32
      yaw=.12
    }
    if(next==='lever'){
      // On the short body the knee sits behind the vent. Look along
      // the cloth so the opening remains visible through the stroke.
      roll=key?2.57:1.87
      yaw=key?-.29:-.08
    }
    if(next==='mark'){roll=-.49;yaw=.06}
    if(next==='chest'){roll=.06;yaw=-1.41}
    if(next==='oral'){roll=.02;yaw=-.06}
    if(next==='lips'){roll=-.13;yaw=-.69}
    if(next==='digit'){
      digit=index
      const front=grip[digit]![5]!>0
      const side=digit<5?-1:1
      roll=front?side*1.09:Math.PI-side*1.09
      yaw=side*.17
    }
    zoom=1;face=1;cutRoll=slope=pan=0;dirty=true
  }
  let tap:{x:number,y:number}|undefined
  const enlarge=(factor:number)=>{zoom=T.MathUtils.clamp(zoom*factor,.58,6);dirty=true}
  const pinching=pinch(canvas,(scale,x,y)=>{
    enlarge(scale);pan-=x*.45;slope-=y*.003
    // The finger that stays does not turn the picture.
    drag=undefined;tap=undefined
  })
  canvas.onkeydown=e=>{
    if(e.ctrlKey||e.metaKey||e.altKey)return
    const x=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft')
    const y=Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp')
    if(e.key==='+'||e.key==='=')enlarge(1.2)
    else if(e.key==='-')enlarge(1/1.2)
    else if(x||y){
      if(wasCut)cutRoll=T.MathUtils.clamp(cutRoll-y*.12,-1,1)
      else roll-=y*.12
      yaw-=x*.1;hold()
    }else return
    e.preventDefault();e.stopPropagation();dirty=true
  }
  // Keep the eye outside the barrel on either side of the seal.
  function hold(){
    if(focus==='lips'){
      yaw=face===1?T.MathUtils.clamp(yaw,-1.24,.08):T.MathUtils.clamp(yaw,-Math.PI-.08,1.24-Math.PI)
      roll=T.MathUtils.clamp(roll,-.33,.33)
    }else if(focus!=='chest'&&focus!=='oral')yaw=T.MathUtils.clamp(yaw,-1.5,1.5)
  }
  canvas.onpointerdown=e=>{
    if(pinching()){canvas.setPointerCapture(e.pointerId);tap=undefined;return}
    if(drag!==undefined)return
    canvas.setPointerCapture(e.pointerId);drag=e.pointerId;dx=e.clientX;dy=e.clientY
    tap=player?.group.visible&&e.isPrimary&&e.button===0&&!e.shiftKey?{x:dx,y:dy}:undefined
  }
  canvas.onpointermove=e=>{
    if(drag!==e.pointerId)return
    if(tap&&Math.hypot(e.clientX-tap.x,e.clientY-tap.y)<5)return
    tap=undefined
    if(e.shiftKey){pan+=(dx-e.clientX)*.45;slope+=(dy-e.clientY)*.003}
    else{
      if(wasCut)cutRoll=T.MathUtils.clamp(cutRoll+(dy-e.clientY)*.012,-1,1)
      else roll+=(dy-e.clientY)*.012
      yaw+=(dx-e.clientX)*.008;hold()
    }
    dx=e.clientX;dy=e.clientY;dirty=true
  }
  canvas.onpointerup=e=>{
    if(drag!==e.pointerId||!tap||!player?.group.visible||Math.hypot(e.clientX-tap.x,e.clientY-tap.y)>=5)return
    const box=canvas.getBoundingClientRect()
    const ray=new T.Raycaster()
    ray.setFromCamera(new T.Vector2(2*(e.clientX-box.left)/box.width-1,
      1-2*(e.clientY-box.top)/box.height),camera)
    // The tube, palms and other fingers can hide the selected digit.
    // Test only the visible surfaces, including in the anatomy view.
    const visible:T.Mesh[]=[]
    instrument.traverseVisible(o=>{if(o instanceof T.Mesh)visible.push(o)})
    const hit=ray.intersectObjects(visible,false)[0]
    const i=hit&&player.pick(hit)
    if(typeof i==='number')selectDigit(i)
  }
  canvas.onlostpointercapture=e=>{if(drag===e.pointerId){drag=undefined;tap=undefined}}
  canvas.onwheel=e=>{
    e.preventDefault();enlarge(Math.exp(-e.deltaY*.001))
  }
  let wasCut=false,lastGap=NaN,lastLift=-1
  // Fit the two ends and rims in camera space. A fixed camera distance
  // would clip the nearer end of a long tube on a wide screen.
  const fit=(cut:boolean)=>{
    if(focus==='chest'||focus==='oral'||focus==='lips'){
      pivot.rotation.set(roll,yaw,slope,'XYZ')
      pivot.updateMatrixWorld(true)
      camera.fov=32;camera.zoom=zoom
      // Keep the lung bases in view at vital capacity, including on
      // a phone with the title above the rib cage.
      // On a narrow screen leave room on the near side for the
      // cheek at full excursion. The instrument switches sides too.
      const offset=focus==='lips'?face*18*(1-T.MathUtils.smoothstep(camera.aspect,1.4,2.4)):0
      camera.position.set(pan-offset,0,focus==='lips'?Math.max(149,275/camera.aspect):
        focus==='oral'?Math.max(w<550?338:274,345/camera.aspect):
        Math.max(w<550?1010:884,735/camera.aspect))
      camera.setViewOffset(w,h,0,-Math.min(16,h*.055),w,h)
      camera.updateMatrixWorld()
      return
    }
    camera.zoom=1
    const gripView=['both','left','right'].includes(focus)
    const pad=focus==='digit'?restingTip(grip[digit]!):undefined
    const [center,span]=pad?[pad.x,68]:focus==='both'?[length*.58,length*.69]:
      focus==='left'?[grip[2]![0]!*1000-4,151]:focus==='right'?[grip[6]![0]!*1000+11,176]:
      focus==='lever'?(key?[389,115]:[geometry[9]![0]*1000,81]):
      focus==='tip'?[2,12]:focus==='holes'?[length*.59,length*.57]:
      focus==='collar'?[55,107]:focus==='foot'?[length-58,135]:focus==='mark'?[length-48,61]:[length/2,length]
    instrument.position.set(-center-pan,focus==='left'?-63:focus==='right'?63:0,pad?-pad.z:0)
    // Leave room above the rear vent for its lift marker, including
    // the extra line of caption on the narrowest screens.
    const compact=focus==='whole'&&h<335
    const rise=compact?(w<340?.45:.56):.62
    const tilt=slope+(focus==='whole'?Math.min(.72,Math.atan(rise*h/w)):focus==='tip'?-.025:gripView?.34:.135)
    pivot.rotation.set(cut?cutRoll+(face<0?Math.PI:0):roll,yaw,tilt,'ZYX')
    pivot.updateMatrixWorld(true)
    const reach=pad?23:focus==='tip'?11:focus==='foot'?19:focus==='lever'?30:14
    camera.fov=focus==='tip'?19:32
    const points:T.Vector3[]=[]
    for(const side of [-1,1])for(let i=0;i<16;i++){
      const u=i*Math.PI/8
      const slim=focus==='tip'
      points.push(new V(side*span/2,(slim?15:reach)*Math.sin(u),(slim?4.5:reach)*Math.cos(u)).applyQuaternion(pivot.quaternion))
    }
    if(gripView)for(const i of [0,5]){
      if(focus==='left'&&i||focus==='right'&&!i)continue
      const x=grip[i+2]![0]!*1000-center
      for(const [y,z] of [[0,40],[0,-34],[80,42],[73,-34],[147,-48],[120,-71]] as [number,number][])for(const dx of [-48,58]){
        points.push(new V(x+dx,(i?-y:y)+instrument.position.y,z).applyQuaternion(pivot.quaternion))
      }
    }
    const tan=Math.tan(camera.fov*Math.PI/360)
    const bounds=(distance:number)=>{
      let x1=Infinity,x2=-Infinity,y1=Infinity,y2=-Infinity
      for(const p of points){
        const z=tan*Math.max(.01,distance-p.z)
        const u=p.x/(z*camera.aspect),v=p.y/z
        x1=Math.min(x1,u);x2=Math.max(x2,u);y1=Math.min(y1,v);y2=Math.max(y2,v)
      }
      return {dx:(x1+x2)*.5,dy:(y1+y2)*.5,fits:x2-x1<1.85&&y2-y1<(gripView?1.60:1.47)}
    }
    let lo=Math.max(...points.map(p=>p.z))+2,hi=2100
    for(let i=0;i<16;i++){
      const d=.5*(hi+lo)
      if(bounds(d).fits)hi=d;else lo=d
    }
    const {dx,dy}=bounds(hi)
    camera.position.set(0,0,hi/zoom)
    camera.setViewOffset(w,h,dx*w*.5,-(dy+(compact?.145:.059))*h*.5,w,h)
    camera.updateMatrixWorld()
  }
  function draw(probe:Probe,view:string,anatomy:boolean){
    const engine=gpu??fast
    if(!skin||!engine)return
    if(pending){dirty=true;return}
    const cut=view==='bore',show=view==='hands'&&!!probe.player
    if(show&&!player){
      player=ventGrip(grip,geometry);instrument.add(player.group)
    }
    let motion=false
    const lungs=focus==='chest',oral=focus==='oral',lips=focus==='lips'
    if(lungs&&!thorax){
      thorax=chest()
      thorax.root.rotation.set(0,0,0);thorax.root.position.set(20,163,0)
      pivot.add(thorax.root)
    }
    instrument.visible=!lungs&&!oral
    const gap=probe.tip[0]!*.001,lift=probe.row[20]!
    if((oral||lips)&&!mouth){
      mouth=embouchure(blades[0]!.mesh.material)
      mouth.root.position.set(31,8,0);pivot.add(mouth.root)
    }
    if(mouth){
      mouth.root.visible=oral&&!!probe.player
      if(oral&&probe.player){
        mouth.pose(probe.player,gap,blades[0]!.mesh.material)
        motion=true
      }
    }
    // The head is a separate download, fetched when it is first asked for.
    if(lips&&!faceAsked){
      faceAsked=true
      import('./anatomy/embouchure').then(m=>{makeFace=m.lowerFace;dirty=true},
        error=>console.warn('The face could not be loaded.',error))
    }
    if(lips&&mouth&&makeFace&&!cheeks){
      const tip=mouth.tip
      cheeks=makeFace((x,z,gap)=>bearing(Math.max(0,x-tip),z,gap))
      pivot.add(cheeks.root)
    }
    if(cheeks){
      const p=probe.player
      cheeks.root.visible=lips&&!!p
      instrument.rotation.x=lips?-Math.PI/2:0
      if(lips&&p){
        instrument.position.set(mouth!.tip,0,0)
        cheeks.pose({upper:[p[88]!,p[89]!],lower:[p[80]!,p[81]!],
          jaw:1000*adult.mandible_lever_m*Math.sin(p[130]!),
          cheek:p[92]!/2.4},gap)
        motion=true
      }
    }
    if(thorax){
      const p=probe.player
      thorax.root.visible=lungs&&!!p
      if(lungs&&p)motion=thorax.poseMl(1000*p[134]!,1000*p[135]!,p[136]!)
    }
    if(player){
      if(player.group.visible!==show)dirty=true
      player.group.visible=show
      if(show)motion=player.pose(probe.player!,anatomy)
    }
    const close=focus==='tip'||view==='reed'
    const resize=canvas.clientWidth!==w||canvas.clientHeight!==h||density!==devicePixelRatio
    const pose=dirty||resize||wasCut!==cut
    if(!pose&&!motion&&(lungs||Math.abs(gap-lastGap)<(close?.0007:.09)&&lift===lastLift))return
    dirty=false;wasCut=cut;lastGap=gap;lastLift=lift
    if(resize){
      w=Math.max(1,canvas.clientWidth);h=Math.max(1,canvas.clientHeight)
      density=devicePixelRatio
      const ratio=Math.min(Math.max(density,1.5),2,Math.sqrt(2900000/(w*h)))
      engine.setDrawingBufferSize(w,h,ratio);camera.aspect=w/h
    }
    if(pose)fit(cut)
    skin.visible=!cut;bindings.visible=!cut
    if(cut&&!sections.has(face)){
      const section=new T.Mesh(body(geometry,face),skin.material)
      section.castShadow=section.receiveShadow=true
      sections.set(face,section);instrument.add(section)
    }
    sections.forEach((mesh,side)=>{mesh.visible=cut&&side===face})
    stopper.visible=focus!=='tip'&&!lips
    if(key){
      key.frame.visible=!cut
      key.lever.rotation.y=probe.player?.[85]??Math.asin(4.5*lift/38)
    }
    if(instrument.visible)for(const b of blades)b.bend(gap,view==='reed'?12:1)
    if(gpu){
      const device=gpu
      pending=device.renderAsync(scene,camera).then(()=>{
        if(device===gpu)present(true)
      }).catch(e=>{if(device===gpu)fallback(e)}).finally(()=>{pending=undefined})
    }else{engine.render(scene,camera);present(false)}
  }
  function project(x:number,y=0,z=0){
    const root=focus==='chest'&&thorax?thorax.root:focus==='oral'&&mouth?mouth.root:
      focus==='lips'&&cheeks?cheeks.root:instrument
    const p=new V(x,y,z).applyMatrix4(root.matrixWorld).project(camera)
    return {x:(1+p.x)*w/2,y:(1-p.y)*h/2,front:p.z<=1&&p.z>=-1}
  }
  function fingertip(i:number){
    const p=player?.tip(i)
    return p&&project(p.x,p.y,p.z)
  }
  function diaphragm(){
    const p=thorax&&diaphragmEdge(thorax.root)
    return p&&project(p.x,p.y,p.z)
  }
  return {build,draw,project,fingertip,diaphragm,reset,lipSide:()=>focus==='lips'?Math.sign(Math.cos(yaw)):0,
    oralTip:()=>focus==='oral'?mouth?.tip:undefined,turn(cut:boolean){
      if(cut)face=face===1?-1:1
      else if(focus==='lips'){face=face===1?-1:1;yaw=-Math.PI-yaw}
      else if(focus==='chest'||focus==='oral')yaw+=Math.PI
      else roll+=Math.PI
      dirty=true
    },
    needsDraw(){return !!(fast||gpu)&&!pending&&
      (dirty||density!==devicePixelRatio||canvas.clientWidth!==w||canvas.clientHeight!==h)}}
}
