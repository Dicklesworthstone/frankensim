// All distances below in mm. Only the solver moves a joint. The contours,
// web, creases and tendon paths are an anatomical illustration on that rig.
import * as T from 'three'
import {jointChain} from './anatomy/ventGrip.ts'
import type {Geometry} from './dudukStage'
const V=T.Vector3, pi=Math.PI
const {cos,sin}=Math
const skin=0xc78367, pad=0xde957a, bone=0xefddbf, cartilage=0xc7dcd8
const flexor=0xf5724e, extensor=0x5bdac5, collateral=0xe9b356
type Point=T.Vector3
type Section=[number,number,number,number?]
const mix=(a:Point,b:Point,t:number)=>new V().lerpVectors(a,b,t)
const edge=(v:number)=>T.MathUtils.clamp(v,0,1)
const tint=new Map<number,T.Color>()
function color(c:number){
  if(!tint.has(c))tint.set(c,new T.Color(c))
  return tint.get(c)!
}

// Assemble all surfaces of one moving part in one indexed draw. Closed
// rings share vertices across their seam. Reuse buffers at each new pose.
class Loft {
  private ids:number[]=[]
  private points:number[]=[]
  private colors:number[]=[]
  private cursor=0
  private built=false
  private geometry=new T.BufferGeometry()
  mesh:T.Mesh
  constructor(mat:T.Material){
    this.mesh=new T.Mesh(this.geometry,mat)
    this.mesh.frustumCulled=false
  }
  ring(n:number,first:boolean,paint:(u:number)=>void){
    const base=this.cursor
    for(let j=0;j<n;j++){
      paint(j/n)
      if(!first&&!this.built){
        const a=base+j,b=base+(j+1)%n
        this.ids.push(a-n,b-n,a,b-n,b,a)
      }
    }
  }
  point(p:Point,tone:number,f=1){
    const i=this.cursor++,v=color(tone)
    if(!this.built){
      this.points.push(p.x,p.y,p.z)
      this.colors.push(v.r*f,v.g*f,v.b*f)
    }else{
      this.geometry.attributes.position!.setXYZ(i,p.x,p.y,p.z)
      this.geometry.attributes.color!.setXYZ(i,v.r*f,v.g*f,v.b*f)
    }
  }
  finish(){
    const g=this.geometry
    if(!this.built){
      g.setAttribute('position',new T.Float32BufferAttribute(this.points,3).setUsage(T.DynamicDrawUsage))
      g.setAttribute('color',new T.Float32BufferAttribute(this.colors,3).setUsage(T.DynamicDrawUsage))
      g.setIndex(this.ids)
      this.ids=[];this.points=[];this.colors=[];this.built=true
    }
    g.attributes.position!.needsUpdate=g.attributes.color!.needsUpdate=true
    // Ray picks must use the current finger, even after a long extension.
    g.boundingSphere=null
    g.computeVertexNormals()
    this.cursor=0
  }
  // A skeletal link with expanded heads, waist and articular caps.
  shaft(a:Point,b:Point,width:number){
    const dir=b.clone().sub(a).normalize()
    const v=new V().crossVectors(dir,new V(0,0,1)).normalize()
    const z=new V().crossVectors(v,dir)
    const profile:Section[]=[[0,.01,.01],[.024,.74,.56],[.06,1,.79],[.12,.98,.85],
      [.21,.74,.61],[.4,.60,.51],[.58,.56,.51],[.79,.7,.58],[.89,1,.79],[.945,1.03,.84],
      [.975,.88,.7],[.995,.4,.37],[1,.01,.01]]
    for(const [t,x,y] of profile)this.ring(22,t===0,u=>{
      const r=sin(2*pi*u),s=cos(2*pi*u)
      const lobe=1-.14*Math.exp(-36*r*r)*edge((t-.79)*8)
      this.point(mix(a,b,t).addScaledVector(v,r*x*width).addScaledVector(z,s*y*width*lobe),
        t<=.024||t>=.975?cartilage:bone,.84+.16*lobe)
    })
  }
  cord(path:Point[],size:number,shade:number,glow=1){
    const curve=new T.CatmullRomCurve3(path)
    const n=path.length*3
    let axis=new V(0,0,1)
    for(let j=0;j<=n;j++){
      const dir=curve.getTangent(j/n)
      const v=new V().crossVectors(dir,axis).normalize()
      axis=new V().crossVectors(v,dir)
      const p=curve.getPoint(j/n)
      this.ring(9,j===0,u=>this.point(p.clone().addScaledVector(v,size*sin(2*pi*u))
        .addScaledVector(axis,.73*size*cos(2*pi*u)),shade,glow))
    }
  }
  cushion(p:Point,w:number,d:number,h:number,shade:number,tilt:number){
    const n=20
    // Soft square sections hint at the facets of the carpal bones.
    const round=(v:number)=>Math.sign(v)*Math.abs(v)**.78
    for(let j=0;j<=n;j++)this.ring(n,j===0,u=>{
      const x=w*round(sin(pi*j/n)*cos(2*pi*u))
      const y=d*round(sin(pi*j/n)*sin(2*pi*u)),z=h*round(cos(pi*j/n))
      this.point(new V(p.x+x,p.y+cos(tilt)*y-sin(tilt)*z,p.z+sin(tilt)*y+cos(tilt)*z),
        j===1||j===n-1?cartilage:shade,.86+.12*sin(pi*j/n))
    })
  }
}

function articulate(g:number[],q:number,splay=0){
  const {dx,dy,side,across,joints,angles}=jointChain(g,q,splay)
  // Smooth only the surface frames crossing a hinge. The shaft endpoints
  // and the centres of the contact patches stay on their revolute links.
  function at(t:number,offset=0,height=0,swivel?:number){
    const i=Math.min(2,Math.max(0,Math.floor(t)))
    const p=mix(joints[i]!,joints[i+1]!,t-i)
    let a=angles[i]!
    for(const k of [1,2]){
      const f=T.MathUtils.smoothstep(t,k-.23,k+.23)
      if(Math.abs(t-k)<.23)a=angles[k-1]!*(1-f)+angles[k]!*f
    }
    if(swivel!==undefined)a=swivel
    return p.addScaledVector(across,offset).addScaledVector(new V(dx*sin(a),dy*sin(a),side*cos(a)),height)
  }
  return {joints,at,angles,side,across,dx,dy}
}
type Rig=ReturnType<typeof articulate>

// Keep the inspection camera still as the finger rolls off the rim.
export function restingTip(g:number[]){
  return articulate(g,0).joints[3]!
}

// Digit profile in link coordinates. Denser around the distal fold and
// free edge of the nail. The pulp flattens onto the cylinder or rocker.
const flesh:Section[]=[
  [-.30,.1,.1],[-.20,6.7,6.4],[-.12,9.25,9.2],[0,10.1,10.6],[.16,9.76,9.8],
  [.32,9.9,9.9],[.49,9.2,9.5],[.72,8.65,8.9],[.88,8.63,8.8],[.94,8.92,8.86],
  [.976,8.94,8.65,.87],[1,8.92,8.87],[1.055,8.79,8.73,.9],[1.13,8.65,8.8],
  [1.35,8.35,8.43],[1.65,7.96,8.02],[1.86,7.65,7.65],[1.965,7.79,7.45,.84],
  [2,7.87,7.64],[2.06,7.82,7.52,.88],[2.16,7.73,7.63],
  [2.38,7.6,7.54],[2.50,7.55,7.49],[2.58,7.48,7.43],[2.65,7.44,7.38],[2.76,7.34,7.3],[2.9,7.26,7.14],
  [3,7.13,6.97],[3.14,6.89,6.72],[3.27,6.54,6.25],[3.33,6.28,5.94],[3.38,5.96,5.63],
  [3.46,5.12,4.72],[3.54,3.63,3.15],[3.58,2.36,2.14],[3.61,.02,.02]
]
type Vent={x:number;radius:number}

// There is no wall across an open drill. Continue the soft surface from
// the compressed rim to the free paraboloid on axis. This interpolates
// the section inside the hole, where the solver has no contact samples.
function indentation(p:Point,free:number,radius:number,vent?:Vent){
  const depth=Math.max(0,Math.sqrt(Math.max(0,radius*radius-p.y*p.y))-free)
  return !vent||!depth?depth:depth*edge(((p.x-vent.x)**2+p.y*p.y)/vent.radius**2)
}

function contour(shell:Loft,r:Rig,scale:number,plate:number,compression:number,radius:number,vent?:Vent,cut=false){
  const thumb=r.side<0
  const breadth=thumb?1.16:Math.sqrt(scale),tip=r.joints[3]!
  for(const [station,width,h,value=1] of flesh){
    shell.ring(40,station===flesh[0]![0],u=>{
      const co=cos(2*pi*u),s=sin(2*pi*u)
      // Keep the far half of the nail and its folds behind the exposed
      // tuft. Leave the centre plane to the four layers of the pulp.
      const sn=cut?Math.min(-.08,s):s
      // Bend the actual rows of vertices around the nail. A threshold
      // across the triangles would leave a serrated free edge.
      const plateCurve=T.MathUtils.smoothstep(station,2.24,2.58)*
        (1-T.MathUtils.smoothstep(station,3.33,3.61))*
        (.14-.28*T.MathUtils.smoothstep(station,2.58,3.33))
      const t=station+plateCurve*sn*sn*edge(2*co)
      const a=r.angles[2]!*(1-.83*T.MathUtils.smoothstep(t,2.22,3.09))
      // The nail curves back into its lateral folds. Keep the edge and
      // lunula tied to the distal link when the tip flattens on the bore.
      const nail=edge((station-2.50)*11)*edge((3.46-station)*12)
      const keratin=nail*edge((co-.54)*8)
      const x=width*breadth*sn*(1+.016*compression*edge(t-2))
      const y=h*co*breadth+keratin*(.21+2.65*sn*sn)-.2*(1-value)
      const p=r.at(t,x,y,t>2.22?a:undefined)
      if(t>2.15&&co<0){
        const along=(p.x-tip.x)*r.dx+(p.y-tip.y)*r.dy
        const contour=7.6-(along*along/32+x*x/24)/scale
        const influence=T.MathUtils.smoothstep(-co,.25,.69)*T.MathUtils.smoothstep(t,2.15,2.7)
          *(1-T.MathUtils.smoothstep(t,3.16,3.57))
        const soft=(1-influence)*r.side*p.z+influence*(r.side*tip.z-contour)
        p.z=r.side*(plate?Math.max(plate-Math.min(1.65,p.y*p.y/31+x*x/74),soft):
          soft+indentation(p,soft,radius,vent))
      }
      const keratinColor=station>=3.33?0xf8dbc1:station<2.64?0xeab29e:0xde958a
      const tint=keratin>.4?keratinColor:cut&&s>.2?0xae5441:t>2.35&&co<-.4?pad:skin
      const folds=value*(1-.39*keratin*(1-keratin))*(1-.10*sn*sn)
      shell.point(p,tint,folds*(.88+.12*co)*(.8+.2*T.MathUtils.smoothstep(t,-.1,.52)))
    })
  }
}

// A thin fold runs between each pair of proximal phalanges. The web
// shortens toward its centre and follows both fingers as they spread.
function webbing(shell:Loft,a:Rig,b:Rig){
  for(let j=0;j<=10;j++){
    const t=j/10,sag=sin(pi*t)
    shell.ring(24,j===0,u=>{
      const travel=-.19+(.58-.17*sag)*(.5+.5*sin(2*pi*u))
      const h=(8.1-1.6*sag)*cos(2*pi*u)-1.2
      const p=mix(a.at(travel,0,h),b.at(travel,0,h),t)
      shell.point(p,h<0?pad:skin,.89-.16*sag+.09*cos(2*pi*u))
    })
  }
}

// fs_biomech::pulp::FINGERTIP in mm and kPa, from the surface inward.
// Share the shortening in proportion to the series compliances, as in
// the wind player's reduced pressure law.
const thickness=[.2,.32,.85,5.1]
const compliance=thickness.map((t,i)=>t/[1000,140,80,34][i]!)
const series=compliance.reduce((a,b)=>a+b,0)
function layer(i:number,depth:number){
  return thickness[i]!-depth*compliance[i]!/series
}

// Section through the volar pulp. Keep the far half in the dissection so
// the four exposed bands meet the same cylinder as the uncut surface.
// The 16 and 12 mm curvature radii and the compliance fractions come from
// Linkage::rim and pressure(). Lobules and septa are illustrative.
function pulp(x:Loft,r:Rig,scale:number,radius:number,vent?:Vent){
  const tip=r.joints[3]!,axis=new V(r.dx,r.dy,0)
  function section(u:number,v:number){
    const p=tip.clone().addScaledVector(axis,u).addScaledVector(r.across,v)
    const free=tip.z*r.side-7.6+(u*u/32+v*v/24)/scale
    const depth=indentation(p,free,radius,vent)
    const dist=Math.min(1,((u/scale+2)/10)**2+(v/(6.7*scale))**2)
    const taper=Math.sqrt(1-dist)
    const under=free+depth
    const upper=tip.z*r.side-1.13-.32*u+.042*u*u/scale
    const height=Math.max(.08,upper-under)*taper
    const outer=layer(0,depth),epidermis=outer+layer(1,depth),total=epidermis+layer(2,depth)
    const skin=Math.min(height*.8,total*taper)
    const point=(h:number)=>p.clone().setZ(r.side*(under+(h<1?h*skin:skin+(h-1)*(height-skin))))
    return {point,outer:outer/total,epidermis:epidermis/total}
  }
  // Sweep a closed D-shaped section over the half ellipse. Duplicate
  // vertices at the cut so the internal and external normals stay sharp.
  for(let i=0;i<=40;i++){
    const t=-cos(pi*i/40),u=scale*(10*t-2),w=6.7*scale*sin(pi*i/40)
    const {point,outer,epidermis}=section(u,0)
    const band=[0,0,outer,outer,epidermis,epidermis,1,1,1.3,1.62,2,2]
    const colours=[0xffdda9,0xffdda9,0xf4be93,0xc35e42,0xb44936,0xfb9869,
      0xe57f58,0xe2a243,0xffc967,0xf7bd53,0xc77a35,0xc77a35]
    x.ring(44,i===0,q=>{
      const k=Math.round(44*q)
      if(k<12){
        const septum=k>6&&k<11?.95+.12*cos(1.92*u-.64*k):1
        x.point(point(band[k]!),colours[k]!,septum)
      }else if(k<29)x.point(section(u,-w*sin(pi*(k-12)/32)).point(2),0xd59747)
      else x.point(section(u,-w*cos(pi*(k-28)/32)).point(0),pad,.88+.12*cos(.82*u))
    })
  }
  for(let j=-3;j<3;j++){
    const u=j*2.65+.3
    x.cord([section(u-.27,.07).point(1),section(u+.38,.07).point(1.35),section(u+.72,.07).point(2)],.13,0xf9dfaa)
  }
}

function skeleton(x:Loft,r:Rig,scale:number,palm:Point,flex:number,ext:number,radius?:number,vent?:Vent){
  const width=[5.9,5.15,4.4]
  for(let i=0;i<3;i++)x.shaft(r.joints[i]!,r.joints[i+1]!,width[i]!*scale)
  if(r.side===1)x.shaft(palm,r.joints[0]!,6.25*scale)
  for(let i=0;i<3;i++){
    const w=width[i]!*scale
    for(const side of [-1,1]){
      const anchor=i===0?mix(r.joints[0]!,palm,.16).addScaledVector(r.across,side*w*.8):r.at(i-.24,side*w*.83,1)
      x.cord([anchor,r.at(i,side*w*1.06),r.at(i+.19,side*w*.85,-1.9)],1.03,collateral)
    }
  }
  for(const side of [-1,1]){
    const k=side*scale
    const path=[palm.clone().add(new V(0,0,r.side*k*6)),r.at(-.12,0,k*6.35),
      r.at(0,0,k*7.1),r.at(.45,0,k*6.3),r.at(.82,0,k*6),r.at(1,0,k*6.65),
      r.at(1.35,0,k*4.95),r.at(1.75,0,k*4.6),r.at(2,0,k*5.62)]
    if(radius){
      path.push(r.at(2.1,0,k*4.1),r.at(side===1?2.19:2.26,0,k*1.5))
    }else path.push(r.at(2.34,0,k*4.5),r.at(side===1?2.45:2.79,0,k*2.75))
    x.cord(path,side===1?1.16:1.45,side===1?extensor:flexor,.48+.7*edge((side===1?ext:flex)/6))
  }
  if(radius){
    // Superficialis divides around profundus and inserts on the middle
    // phalanx. The thumb has only flexor pollicis longus at its tip.
    if(r.side>0)for(const k of [-scale,scale])
      x.cord([r.at(.14,0,-7.5*scale),r.at(.56,k*2.6,-6.1*scale),
        r.at(1,k*3.5,-5*scale),r.at(1.29,k*3.45,-3*scale),r.at(1.46,k*1.5,-1.3*scale)],
        .9,0xf4aa79,.58+.6*edge(flex/6))
    pulp(x,r,scale,radius,vent)
    return
  }
  // A section of the distal pulp under the tuft, amber adipose tissue
  // against a thin dermal margin. See the diagram for compressed depths.
  for(let j=0;j<=20;j++){
    const theta=pi*j/20,rr=sin(theta)
    x.ring(22,j===0,u=>x.point(r.at(2.97-.5*cos(theta),5*rr*sin(2*pi*u),
      -4.5+rr*2.3*cos(2*pi*u),0),cos(2*pi*u)<-.8?pad:0xd6a04a))
  }
}

// Metacarpals run from the distal row of carpals to the solved knuckles.
// Only the thumb's first link is itself a moving metacarpal.
function wristEnd(g:number[],base:number){
  const thumb=g[5]!<0,sign=Math.sign(g[1]!)
  return new V(base+.57*(1000*g[0]!-base),sign*(thumb?84:106),thumb?-21:-31)
}
export function jointAngles(grip:number[][],i:number,pose:Float32Array){
  const g=grip[i]!,start=i>=5?5:grip[0]![5]!<0?1:0
  const palm=wristEnd(g,grip[start]![0]!*1000+30)
  const rig=articulate(g,pose[i*8]!,pose[98+i*2]!)
  const axis=rig.joints[0]!.clone().sub(palm)
  // Projection of the fixed metacarpal into the finger's flexion plane.
  const datum=rig.side<0?0:Math.atan2(-axis.z,axis.x*rig.dx+axis.y*rig.dy)
  return rig.angles.map((a,j)=>Math.round((a-(rig.angles[j-1]??datum))*180/pi))
}

function palm(shell:Loft,skeleton:Loft,cuff:Loft,base:number,roots:Point[],thumb:Point,sign:number){
  // Vary the distal edge with the real arc of metacarpal heads. The
  // spread at the index and little finger is different on the two grips.
  const profile:Section[]=[
    [-.22,.01,.01],[-.21,23,13],[-.16,27.4,16],[-.08,28.1,16.8],
    [0,28.6,17.4],[.09,29.2,17.6],[.15,30.2,17.4],[.18,30.7,17.3,.91],
    [.205,31.5,17.7],[.27,33.4,18.3],[.37,36.1,18.7],[.5,38.1,18.3],
    [.66,39.6,17.4],[.78,40.4,16.5],[.90,40.2,15.2],[1,40.1,13.8],
    [1.10,39.8,12.1],[1.18,39.3,10.4],[1.24,38,8],[1.28,37,5],
    [1.30,36,2.8],[1.31,35,.2]
  ]
  for(const [t,w,d,shade=1] of profile)shell.ring(80,t===profile[0]![0],u=>{
    const a=2*pi*u,sn=sin(a),co=cos(a)
    const x=-sign*w*sn,k=T.MathUtils.clamp(1.5+x/20,0,3)
    const j=Math.min(2,Math.floor(k)),v=k-j
    const distal=mix(roots[j]!,roots[j+1]!,v)
    const web=T.MathUtils.smoothstep(t,.26,1.24)
    const ridge=Math.cos(2*pi*k)
    const crease=T.MathUtils.smoothstep(t,.96,1.3)*(1-ridge)
    const depth=d*Math.sign(co)*Math.abs(co)**.61
    const y=116-(116-81)*t+web*(Math.abs(distal.y)-81)+2.3*crease
    const z=-44+58.5*Math.min(t,1)+23*Math.max(0,t-1)
    const angle=1.015-.63*T.MathUtils.smoothstep(t,.80,1.3)
    const knuckle=web*(1.4*ridge*Math.max(0,co)-2.2*sn*sn)
    const thenar=co<0?2.9*Math.cos(x*.106)*Math.sin(pi*Math.min(1,t)):0
    const h=depth+knuckle+thenar
    shell.point(new V(base+x,sign*(y+h*sin(angle)),z+h*cos(angle)),
      co>0?skin:pad,shade*(.93+.07*co+.045*ridge*web))
  })

  // Thenar muscle connects the thumb root to the radial side of the wrist.
  const heel=new V(base-8,sign*113,-48)
  const end=thumb.clone().add(new V(-3,-sign*16,2))
  for(let j=0;j<=32;j++){
    const t=j/32,h=sin(pi*t)**.63
    shell.ring(36,j===0,u=>{
      const p=mix(heel,end,t)
      p.x-=sign*17.6*h*sin(2*pi*u)+3*h
      p.z+=h*(15.5*cos(2*pi*u)-2)
      p.y+=sign*6*h*cos(2*pi*u)
      shell.point(p,skin,.89+.11*cos(2*pi*u))
    })
  }
  // Two rows of carpals, the proximal radius and the smaller ulna.
  const row=(x:number,y:number,z:number)=>new V(base+x,sign*y,z)
  for(const [x,y,z,r] of [[-18,100,-30,8.3],[-6,104,-31,7.1],[6.7,105,-32,7.9],
    [19,104,-31,7.6],[-12,111,-42,9.7],[3,113,-42,8.4],[16,112,-42,7.6],[18,104,-46,5.6]] as Section[])
    skeleton.cushion(row(x,y,z),r!*.89,r!,r!*.89,bone,-sign)
  skeleton.shaft(row(-9,130,-70),row(-9,116,-49),13)
  skeleton.shaft(row(14,130,-70),row(14,116,-49),8.5)
  skeleton.cord([row(-18,100,-30),mix(row(-18,100,-30),thumb,.51),thumb],3.7,cartilage)
  // Section through a dark cuff, distinct from the skin in both modes.
  for(const [v,w,d] of [[0,28.6,18],[.6,29.8,19.5],[2,30,20],[4,30,20],
    [4.8,30.1,20.1],[5.6,30,20],[20,31,21],[21,30.8,20.5],[22,29,20],[22,.01,.01]] as Section[]){
    cuff.ring(64,v===0,u=>cuff.point(row(w*sin(2*pi*u),116+.55*v+.835*d*cos(2*pi*u),
      -43-.835*v+.55*d*cos(2*pi*u)),v===4.8?0xd69a57:0x263d4b,.84+.16*cos(2*pi*u)))
  }
}

export function digitName(i:number,grip:number[][]){
  const index=grip[i]![5]!<0?0:i<5?Math.max(1,i):i-4
  return (i<5?'Left ':'Right ')+['thumb','index','middle','ring','little'][index]
}

// A plain cylindrical grip has neither a lever nor a knee stop.
export function hands(grip:number[][],shape:Geometry|undefined,radius=11,vents:Map<number,Vent>=new Map()){
  const group=new T.Group(),outside=new T.Group(),inside=new T.Group()
  const fleshMat=new T.MeshStandardMaterial({vertexColors:true,roughness:.61,side:T.DoubleSide})
  const anatomy=new T.MeshStandardMaterial({vertexColors:true,roughness:.41,side:T.DoubleSide})
  const long=!!shape&&shape[10]![0]>.45
  group.add(outside,inside)
  const wrist=new Loft(fleshMat),palms=new Loft(fleshMat)
  const bones=new Loft(anatomy)
  const anchors:Point[]=[]
  for(const i of [0,5]){
    const start=i===5?5:grip[0]![5]!>0?0:1
    const base=1000*grip[start]![0]!+30
    const thumb=i===5?9:1-start
    const sign=i===5?-1:1
    const roots=grip.slice(i,i+5).flatMap(g=>g[5]!<0?[]:[articulate(g,0).joints[0]!])
    palm(palms,bones,wrist,base,roots,articulate(grip[thumb]!,0).joints[0]!,sign)
    for(let k=i;k<i+5;k++){
      anchors.push(wristEnd(grip[k]!,base))
    }
  }
  palms.finish();wrist.finish();bones.finish()
  outside.add(palms.mesh);group.add(wrist.mesh);inside.add(bones.mesh)
  const webs=new Loft(fleshMat)
  outside.add(webs.mesh)
  const section=new Loft(fleshMat)
  inside.add(section.mesh)
  let previous=-1
  // The unkeyed A has a knee hole. Show a patch of the supporting cloth
  // at its solved normal displacement, leaving the right thumb at rest.
  const knee=new T.Mesh(new T.SphereGeometry(1,44,32),new T.MeshStandardMaterial({color:0x395666,roughness:.96}))
  knee.scale.set(23,45,20);knee.visible=!!shape&&!long;group.add(knee)
  const digits=grip.map((g,i)=>{
    const vent=vents.get(i)
    const bank=new Loft(anatomy),cover=new Loft(fleshMat)
    bank.mesh.userData.digit=cover.mesh.userData.digit=i
    outside.add(cover.mesh);inside.add(bank.mesh)
    const scale=g[5]!<0?1:g[6]!/.047
    let last=Infinity,exposed=false,load=-10,spread=Infinity,other=-10
    const target=new V()
    let rig:Rig
    function set(p:Float32Array,cut:boolean){
      const q=p[8*i]!,flex=p[8*i+4]!,ext=p[8*i+5]!
      const d=p[8*i+1]!,level=cut?flex:d
      const side=p[98+i*2]!
      if(Math.abs(last-q)<.00007&&exposed===cut&&Math.abs(level-load)<.03&&
        (!cut||Math.abs(ext-other)<.03)&&Math.abs(side-spread)<.00007)return false
      last=q;exposed=cut;load=level;other=ext;spread=side
      const r=articulate(g,q,side)
      rig=r
      const plate=long&&i===9?18.35-27*sin(p[85]!):0
      target.copy(r.joints[3]!)
      if(cut){
        skeleton(bank,r,scale,anchors[i]!,flex,ext,shape?undefined:radius,vent);bank.finish()
      }else{
        contour(cover,r,scale,plate,d,radius,vent);cover.finish()
      }
      return true
    }
    return {set,target,get rig(){return rig}}
  })
  const fingers=[0,5].map(i=>digits.slice(i,i+5).filter((_,k)=>grip[i+k]![5]!>0))
  group.visible=false
  return {group,tip:(i:number)=>digits[i]!.target,
    pose(p:Float32Array,cut:boolean,focus=-1){
      let changed=inside.visible!==cut||focus!==previous
      previous=focus
      bones.mesh.visible=wrist.mesh.visible=focus<0
      inside.visible=cut;outside.visible=!cut
      for(const [i,d] of digits.entries())if((focus<0||focus===i)&&d.set(p,cut))changed=true
      section.mesh.visible=cut&&focus>=0&&vents.has(focus)
      if(changed&&section.mesh.visible){
        contour(section,digits[focus]!.rig,grip[focus]![6]!/.047,0,p[8*focus+1]!,radius,vents.get(focus),true)
        section.finish()
      }
      if(changed&&!cut){
        for(const row of fingers){
          for(let j=1;j<row.length;j++)webbing(webs,row[j-1]!.rig,row[j]!.rig)
        }
        webs.finish()
      }
      if(shape&&!long){
        const z=-31-Math.max(0,p[87]!)
        if(Math.abs(knee.position.z-z)>.005)changed=true
        knee.position.set(shape[9]![0]*1000,0,z)
      }
      return changed
    }}
}

// Section normal to the most compressed site. Share the measured total
// depth by the layer compliances used in player.rs. Lateral bulging is
// illustrative. Each arc corresponds to one sector in the rim solve.
export function contactDiagram(canvas:HTMLCanvasElement,depth:number,coverage:number,force:number,solid:boolean,mask:number){
  const w=canvas.clientWidth,h=canvas.clientHeight,k=Math.min(2,devicePixelRatio)
  if(canvas.width!==Math.round(w*k)||canvas.height!==Math.round(h*k)){
    canvas.width=Math.round(w*k);canvas.height=Math.round(h*k)
  }
  const c=canvas.getContext('2d')!
  c.setTransform(k,0,0,k,0,0);c.clearRect(0,0,w,h)
  const a=w*.305,r=Math.min(w*.285,h*.58)
  c.font='10px "JetBrains Mono", monospace';c.textAlign='center'
  // Hold the rim still. The bone advances as the pad shortens and
  // widens. All four bands use the same depth scale.
  const unit=h*.079,rim=h*.779,base=rim-(force>0?0:6)
  const top=base-unit*(6.47-depth)
  let y0=base
  for(let i=0;i<thickness.length;i++){
    const y=y0
    const bulge=Math.min(1,depth*.5)
    c.fillStyle=['#fed5ab','#c36b51','#eea77f','#e2a542'][i]!
    c.beginPath()
    c.moveTo(a-r,top);c.bezierCurveTo(a-r,(top+y)*.5,a-r*(.61+bulge*.28),y,a-r*bulge*.35,y)
    c.lineTo(a+r*bulge*.35,y);c.bezierCurveTo(a+r*(.61+bulge*.28),y,a+r,(top+y)*.5,a+r,top)
    c.closePath();c.fill();y0-=layer(i,depth)*unit
    if(!i){
      c.fillStyle=force>0?'#ff9355':'#78c9be'
      if(solid)c.fillRect(a-r*.61,rim,r*1.22,3)
      else for(const sign of [-1,1])c.fillRect(a+sign*r*.32,rim,sign*r*.33,3)
    }
  }
  c.fillStyle='#f7e2bf';c.beginPath();c.ellipse(a,top-h*.04,r*.62,h*.101,0,0,pi*2);c.fill()
  c.fillStyle='#5e3a27';c.fillText('Bone',a,top-h*.04+3.5)
  if(base-top>h*.105+16)c.fillText('Fat',a,(top+base)*.5+3.5)
  c.fillStyle='#eebda3';c.fillText('Skin over '+(solid?'support':'rim'),a,h-4)
  const b=w*.806,y=h*.42,rad=Math.min(w*.132,h*.29)
  c.lineWidth=Math.min(6,w*.023)
  const n=solid?1:12
  for(let j=0;j<n;j++){
    const seated=solid?coverage>0:(mask&(1<<j))!==0
    c.strokeStyle=seated?'#87ddce':'#2f484d'
    c.beginPath();c.arc(b,y,rad,2*pi*(j-.5)/n+.041,2*pi*(j+.5)/n-.041);c.stroke()
  }
  c.fillStyle='#bfe4df';c.fillText(Math.round(coverage*100)+'%',b,y+3.5)
  c.fillText(solid?'Touch':'Sealed',b,h-4)
}
