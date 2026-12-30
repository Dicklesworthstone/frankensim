// The face around a mouthpiece, in millimetres in the same midsagittal
// frame as oralFrame. +X points out of the mouth along the tube. The head
// is the sculpted study that also wears the whole player's coat: a
// picture of an adult, not a scan and not an input to any contact. The
// lips, the jaw and the cheeks move by the solved numbers alone.
import * as T from 'three'
import study from '../../../../data/anatomy/human/study-head.tsv?raw'

const {abs,cos,sin,exp,hypot,max,min}=Math
const smooth=T.MathUtils.smoothstep
const bell=(x:number)=>exp(-x*x)

export type LipPose={
  upper:[number,number],lower:[number,number], // inward travel and compression
  jaw:number, // lower incisor elevation
  cheek:number, // lateral excursion of each cheek
  fall?:number, // how far the lower lip has left the tube in the middle, with the jaw
}
type Surface=(x:number,z:number,gap:number)=>number

// Pigment, pores and the fine net of furrows between them. One tile is
// 78 mm wide and 72 mm high. Mipmaps keep the pores from turning into
// moving speckle when the view is reduced.
function complexion(){
  const n=1024,data=new Uint8Array(4*n*n),relief=new Float32Array(n*n)
  const normal=new Uint8Array(data.length),pit=new Float32Array(n*n)
  let seed=129
  const sample=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  // One pore in every cell of a jittered grid, 0.9 mm apart, 0.15 to 0.35 mm wide.
  const cells=84,cell=n/cells
  for(let j=0;j<cells;j++)for(let i=0;i<cells;i++){
    const x=(i+.1+.8*sample())*cell,y=(j+.1+.8*sample())*cell,r=1+1.5*sample()**2,deep=.25+.75*sample()
    for(let v=-5;v<=5;v++)for(let u=-5;u<=5;u++){
      const a=Math.floor(x)+u,b=Math.floor(y)+v,d=hypot(a-x,b-y)/r
      if(d<2.4){const k=(a+n)%n+n*((b+n)%n);pit[k]=max(pit[k]!,deep*bell(d))}
    }
  }
  for(let k=0;k<data.length;k+=4){
    const q=k/4,i=q%n,j=Math.floor(q/n)
    const u=Math.PI*2*i/n,v=Math.PI*2*j/n
    const red=5*sin(3*u+sin(4*v))*sin(2*v+1)+3*sin(5*u+sin(9*v))*sin(4*v)+2*sin(21*u+11*v)
    const grain=sample()+sample()-1
    const tone=240+5*grain-30*pit[q]!
    data[k]=tone+red;data[k+1]=tone-red;data[k+2]=tone-2-red
    data[k+3]=255
    // Fine furrows on the lip roll fan away from the wet margin.
    const lip=bell(sin(v/2)*3.8)*bell(sin(u/2)*1.55)
    const ridge=sin(43*u+2.6*sin(12*u+v)+sin(5*v+17*u))
    const net=abs(sin(61*u+37*v+2.1*sin(9*v+3*u)))**.4+abs(sin(47*u-58*v+1.7*sin(8*u-5*v)))**.4
    relief[q]=.035*grain-.62*pit[q]!+.10*net*(1-lip)+lip*(.10*ridge-.35*max(0,ridge)**8)
  }
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const dx=relief[(x+n-1)%n+n*y]!-relief[(x+1)%n+n*y]!
    const dy=relief[x+n*((y+n-1)%n)]!-relief[x+n*((y+1)%n)]!
    const k=127/hypot(1,dx,dy)
    normal.set([128+dx*k,128+dy*k,128+k,255],4*(x+n*y))
  }
  function tile(pixels:Uint8Array){
    const texture=new T.DataTexture(pixels,n,n)
    texture.wrapS=texture.wrapT=T.RepeatWrapping
    texture.generateMipmaps=true
    texture.magFilter=T.LinearFilter;texture.minFilter=T.LinearMipmapLinearFilter
    texture.anisotropy=8
    texture.needsUpdate=true
    return texture
  }
  return {map:tile(data),normalMap:tile(normal)}
}

// `a` holds nine numbers a vertex: place, colour and the normal of the whole head.
type Net={a:number[],f:number[]}
const W=9
const place=(m:Net,i:number)=>[m.a[W*i]!,m.a[W*i+1]!,m.a[W*i+2]!] as const
const distance=(m:Net,i:number)=>hypot(m.a[W*i]!,m.a[W*i+1]!,m.a[W*i+2]!)

// The study in the frame of the lips: where they meet the tube is the origin.
function head():Net&{skin:Uint8Array}{
  const rows=study.trimEnd().split('\n'),first=rows.findIndex(r=>r.startsWith('vertices\t'))+1
  const count=Number(rows[first-1]!.split('\t')[1]),a:number[]=[],f:number[]=[],tone=new T.Color()
  for(let i=0;i<count;i++){
    const [x,y,z,rgb]=rows[first+i]!.split('\t')
    tone.setHex(parseInt(rgb!,16))
    tone.g*=1.09;tone.b*=1.16
    a.push(-.1*Number(y)-138.5,.1*Number(z)-189.5,-.1*Number(x),tone.r,tone.g,tone.b,0,0,0)
  }
  for(let i=first+count+1;i<rows.length;i++)for(const s of rows[i]!.split('\t').slice(0,3))f.push(Number(s))
  const p=new T.Vector3(),q=new T.Vector3(),r=new T.Vector3()
  for(let k=0;k<f.length;k+=3){
    p.fromArray(a,W*f[k]!);q.fromArray(a,W*f[k+1]!).sub(p);r.fromArray(a,W*f[k+2]!).sub(p);q.cross(r)
    for(let s=0;s<3;s++){const o=W*f[k+s]!;a[o+6]!+=q.x;a[o+7]!+=q.y;a[o+8]!+=q.z}
  }
  for(let i=0;i<count;i++){
    p.fromArray(a,W*i+6).normalize();a[W*i+6]=p.x;a[W*i+7]=p.y;a[W*i+8]=p.z
  }
  // Hair, brows and lashes are separate pieces. The skin is the one with the chin.
  const parent=Int32Array.from({length:count},(_,i)=>i)
  const top=(i:number)=>{while(parent[i]!==i)i=parent[i]=parent[parent[i]!]!;return i}
  for(let k=0;k<f.length;k+=3){const i=top(f[k]!);parent[top(f[k+1]!)]=i;parent[top(f[k+2]!)]=i}
  let chin=0,best=1e9
  for(let i=0;i<count;i++){const d=hypot(a[W*i]!+8,a[W*i+1]!+25,a[W*i+2]!);if(d<best){best=d;chin=i}}
  const own=top(chin),skin=new Uint8Array(count)
  for(let i=0;i<count;i++)skin[i]=top(i)===own?1:0
  return {a,f,skin}
}

// Loop's scheme: four triangles for one. The rim that is shared with the
// rest of the head keeps its corners and splits its sides in the middle,
// so that no crack opens there. The free margin of the lips is a smooth curve.
// A vertex has W numbers, its place first.
function refine(m:Net,rim:(i:number)=>boolean,W=9):Net{
  const n=m.a.length/W,edges=new Map<number,[number,number,number,number]>()
  const key=(i:number,j:number)=>i<j?i*n+j:j*n+i
  for(let k=0;k<m.f.length;k+=3)for(let s=0;s<3;s++){
    const i=m.f[k+s]!,j=m.f[k+(s+1)%3]!,o=m.f[k+(s+2)%3]!,e=edges.get(key(i,j))
    if(e)e[3]=o
    else edges.set(key(i,j),[i,j,o,-1])
  }
  const sum=new Float64Array(3*n),free=new Float64Array(3*n),links=new Uint16Array(n),ends=new Uint8Array(n)
  for(const [i,j,,o] of edges.values())for(const [p,q] of [[i,j],[j,i]] as const){
    for(let s=0;s<3;s++){sum[3*p+s]!+=m.a[W*q+s]!;if(o<0)free[3*p+s]!+=m.a[W*q+s]!}
    links[p]!++;if(o<0)ends[p]!++
  }
  const a=m.a.slice()
  for(let i=0;i<n;i++){
    const v=links[i]!,b=v===3?3/16:3/(8*v)
    for(let s=0;s<3;s++)
      if(!ends[i])a[W*i+s]=(1-v*b)*m.a[W*i+s]!+b*sum[3*i+s]!
      else if(!rim(i)&&ends[i]===2)a[W*i+s]=.75*m.a[W*i+s]!+.125*free[3*i+s]!
  }
  const middle=new Map<number,number>()
  for(const [k,[i,j,o,q]] of edges){
    middle.set(k,a.length/W)
    for(let s=0;s<W;s++){
      const half=.5*(m.a[W*i+s]!+m.a[W*j+s]!)
      a.push(s<3&&q>=0?.75*half+.125*(m.a[W*o+s]!+m.a[W*q+s]!):half)
    }
  }
  const f:number[]=[]
  for(let k=0;k<m.f.length;k+=3){
    const i=m.f[k]!,j=m.f[k+1]!,l=m.f[k+2]!
    const x=middle.get(key(i,j))!,y=middle.get(key(j,l))!,z=middle.get(key(l,i))!
    f.push(i,x,z,x,j,y,z,y,l,x,y,z)
  }
  return {a,f}
}

/** The vertices on sides that only one triangle has. */
function margin(f:number[],n:number){
  const sides=new Map<number,number>(),found=new Set<number>()
  for(let k=0;k<f.length;k+=3)for(let s=0;s<3;s++){
    const i=f[k+s]!,j=f[k+(s+1)%3]!,e=min(i,j)*n+max(i,j)
    sides.set(e,(sides.get(e)??0)+1)
  }
  for(const [e,k] of sides)if(k===1){found.add(Math.floor(e/n));found.add(e%n)}
  return found
}

/** Lips, cheeks and jaw that move, and the head they belong to. `rolled` is the share of the red lip that a player turns
 *  in over the teeth. `drawn` is how much narrower the ring of muscle pulls the mouth, corners towards the middle like a
 *  drawstring. `bow` is the angle between the tube and the way the face looks [rad]: the tube hangs below it. */
export function lowerFace(seat:Surface,rolled=0,drawn=0,bow=0,half=21){
  const root=new T.Group(),whole=head(),count=whole.a.length/W
  const skin=new T.MeshPhysicalMaterial({...complexion(),normalScale:new T.Vector2(.55,.55),vertexColors:true,roughness:.5,
    ior:1.4,thickness:.016,attenuationDistance:.0023,attenuationColor:new T.Color(0xa84020)})
  const reach=54
  // The front of the closed lips at each distance to the side. What lies further back is the inside of the mouth.
  const front=(r:number)=>.8-.0205*r*r
  const close:number[]=[]
  for(let k=0;k<whole.f.length;k+=3)
    if(whole.skin[whole.f[k]!]&&distance(whole,whole.f[k]!)<44)close.push(k)
  /** How far a point of the skin lies behind the outermost skin in front of it. */
  const behind=(i:number)=>{
    const [x,y,z]=place(whole,i)
    let most=x
    for(const k of close){
      const a=place(whole,whole.f[k]!),b=place(whole,whole.f[k+1]!),c=place(whole,whole.f[k+2]!)
      const d=(b[1]-a[1])*(c[2]-a[2])-(c[1]-a[1])*(b[2]-a[2])
      if(!d)continue
      const v=((y-a[1])*(c[2]-a[2])-(c[1]-a[1])*(z-a[2]))/d,w=((b[1]-a[1])*(z-a[2])-(y-a[1])*(b[2]-a[2]))/d
      if(v>=0&&w>=0&&v+w<=1)most=max(most,a[0]+v*(b[0]-a[0])+w*(c[0]-a[0]))
    }
    return most-x
  }
  const inside=new Uint8Array(count)
  for(let i=0;i<count;i++){
    const [,y,z]=place(whole,i)
    if(whole.skin[i]&&distance(whole,i)<34&&y<11&&y>-24&&abs(z)<30&&behind(i)>4)inside[i]=1
  }
  const map=new Map<number,number>(),patch:Net={a:[],f:[]},rest:number[]=[],hair:number[]=[]
  for(let k=0;k<whole.f.length;k+=3){
    const t=whole.f.slice(k,k+3)
    if(!whole.skin[t[0]!]){hair.push(...t);continue}
    if(t.some(i=>inside[i]))continue
    if(t.some(i=>distance(whole,i)>reach)){rest.push(...t);continue}
    for(const i of t){
      if(!map.has(i)){map.set(i,map.size);patch.a.push(...whole.a.slice(W*i,W*i+W))}
      patch.f.push(map.get(i)!)
    }
  }
  const outer=(m:Net)=>(i:number)=>distance(m,i)>30
  const once=refine(patch,outer(patch)),fine=refine(once,outer(once))
  const n=fine.a.length/W

  // Which lip a point belongs to: walk along the mesh from the skin above and below.
  const side=new Int8Array(n),links:number[][]=Array.from({length:n},()=>[])
  for(let k=0;k<fine.f.length;k+=3)for(let s=0;s<3;s++)links[fine.f[k+s]!]!.push(fine.f[k+(s+1)%3]!)
  let queue:number[]=[]
  for(let i=0;i<n;i++){const y=place(fine,i)[1];if(abs(y)>9){side[i]=y>0?1:-1;queue.push(i)}}
  while(queue.length){
    const next:number[]=[]
    for(const i of queue)for(const j of links[i]!)if(!side[j]){side[j]=side[i]!;next.push(j)}
    queue=next
  }
  // Half the width of the blades: as far as they reach, the lips stay on them.
  let wide=5
  while(wide<14&&seat(0,wide,0)>0)wide+=.25
  const bend=(x:number,y:number)=>{
    // The lips lie along the tube more than the face does.
    const t=bow*(.42+.58*smooth(hypot(x,y),5,26))
    return [x*cos(t)-y*sin(t),x*sin(t)+y*cos(t)] as const
  }
  // The grain of the skin runs round the head, and under the jaw to the throat.
  const grain=(x:number,y:number,z:number)=>[1.28*Math.atan2(z,100+x),(y+.7*x)/72] as const
  const colours=new Float32Array(3*n),uv=new Float32Array(2*n)
  const border=new T.Color(0x943d37),pink=new T.Color(0xc9665a),plain=new T.Color(0,0,0),tone=new T.Color()
  // The study's painted lips are redder than lips turned in over the teeth. Take the skin just above them.
  let shades=0
  for(let i=0;i<n;i++){
    const [x,y,z]=place(fine,i)
    if(x>0&&abs(z)<12&&y>10&&y<14){plain.r+=fine.a[W*i+3]!;plain.g+=fine.a[W*i+4]!;plain.b+=fine.a[W*i+5]!;shades++}
  }
  plain.multiplyScalar(1/max(1,shades))
  function shape(drawn:number){
    const base=new Float32Array(9*n)
    for(let i=0;i<n;i++){
      const [x0,y0,z0]=place(fine,i),up=side[i]!
      // Height over the line where the closed lips of the study meet.
      const r=abs(z0),line=.8*bell((r-12)/5)-.3,h=max(0,up*(y0-line))
      const lip=1-smooth(r,14,25),hold=1-smooth(hypot(x0,y0,z0),30,reach-9)
      // Corners to the middle, and the skin beyond them follows.
      const pull=drawn*(1-smooth(r,17,46))*(1-smooth(h,7,up>0?22:30))*hold
      const z=z0*(1-pull)
      // Turned in, the roll of the lip is flatter. The ring of muscle carries the skin around it a little forward.
      // Skin that is drawn towards the middle slides along the arch of the teeth.
      const x=x0-rolled*lip*3.4*bell((h-(up>0?4.4:4.6))/3.7)+5*drawn*bell(r/26)*bell((h-9)/7)*hold+front(abs(z))-front(r),y=y0
      const height=(up>0?6.6+1.1*bell((r-4)/3.4)-.3*bell(z0/3):7.7)*(1-smooth(r,9,25))*(1-rolled)
      const red=lip*(1-smooth(h,height*.75,height*1.15+.25))
      const deep=smooth(front(r)-x0,.6,3.4)*(drawn?1-smooth(r,25,32):lip)*(h<6?1:0) // drawn in, the corners open there for a breath
      tone.fromArray(fine.a,W*i+3).lerp(plain,(1-smooth(h,8,13))*(1-smooth(r,20,27)))
      const wet=pink.clone().lerp(border,.25+.55*bell(h/1.3))
      tone.lerp(wet,max(red,deep)).multiplyScalar(1-.62*deep)
      const angle=Math.atan2(z,66+x),[a,b]=bend(x,y);
      [uv[2*i],uv[2*i+1]]=grain(x,y,z)
      const swell=Math.sign(z)*bell((abs(angle)-.92)/.41)*bell((y-1)/17)*smooth(abs(angle),.25,.55)*hold
      const clamp=lip*(1-smooth(h,2,14))
      // On the tube that line runs along it. Towards the corners it follows the face.
      const meet=bend(x,line)[1]
      // An open mouth narrows to its corners. Below the lip the whole chin goes down with the jaw.
      const lens=max(0,1-(z/half)**2),down=up<0?hold*(lens+(1-lens)*smooth(h,2,24)):0
      base.set([a,b-meet,z,swell,clamp,up<0?smooth(h,2,18)*hold:0,1.6*lip*bell((h-3)/3),meet*(1-lip*(1-smooth(r,wide,wide+10))*(1-smooth(h,3,16))),down],9*i)
      tone.toArray(colours,3*i)
    }
    return base
  }
  // To take a breath at the corners the player lets the ring of muscle go by two fifths, and draws it in again.
  const loose=shape(.6*drawn),tight=shape(drawn),base=tight.slice()
  let eased=0
  const g=new T.BufferGeometry(),position=new T.BufferAttribute(new Float32Array(3*n),3)
  g.setIndex(fine.f)
  g.setAttribute('position',position.setUsage(T.DynamicDrawUsage))
  g.setAttribute('color',new T.BufferAttribute(colours,3))
  g.setAttribute('uv',new T.BufferAttribute(uv,2))
  const mesh=new T.Mesh(g,skin)
  mesh.frustumCulled=false
  root.add(mesh)

  // Normals on the shared rim are the whole head's, on both sides of it.
  const turned=(m:Net,i:number)=>{
    const c=cos(bow),s=sin(bow),x=m.a[W*i+6]!,y=m.a[W*i+7]!
    return [x*c-y*s,x*s+y*c,m.a[W*i+8]!] as const
  }
  const seam=[...margin(fine.f,n)].filter(outer(fine))

  // The rest of the head stays still.
  const still=new T.BufferGeometry()
  const p=new Float32Array(3*count),c=new Float32Array(3*count),q=new Float32Array(3*count),t=new Float32Array(2*count)
  for(let i=0;i<count;i++){
    const [x,y,z]=place(whole,i),[a,b]=bend(x,y)
    p.set([a,b,z],3*i);q.set(turned(whole,i),3*i)
    c.set(whole.a.slice(W*i+3,W*i+6),3*i);t.set(grain(x,y,z),2*i)
  }
  const near:number[]=[],far:number[]=[]
  for(let k=0;k<rest.length;k+=3){
    const three=rest.slice(k,k+3)
    ;(three.every(i=>place(whole,i)[1]<45&&distance(whole,i)<175)?near:far).push(...three)
  }
  still.setIndex([...far,...hair])
  still.addGroup(0,far.length,0);still.addGroup(far.length,hair.length,1)
  still.setAttribute('position',new T.BufferAttribute(p,3));still.setAttribute('normal',new T.BufferAttribute(q,3))
  still.setAttribute('color',new T.BufferAttribute(c,3));still.setAttribute('uv',new T.BufferAttribute(t,2))
  root.add(new T.Mesh(still,[skin,new T.MeshStandardMaterial({vertexColors:true,roughness:.59,side:T.DoubleSide})]))

  // Along the jaw and on the throat the study's triangles are up to 29 mm long, and so close up their straight sides
  // show. Refine them twice, as the skin around the mouth. The rims keep their corners: all three parts meet.
  const soft=new T.BufferGeometry()
  root.add(new T.Mesh(soft,skin))
  const parts=[['position',3],['color',3],['uv',2],['normal',3]] as const
  function soften(){
    const index=new Map<number,number>(),wide=parts.reduce((k,part)=>k+part[1],0)
    let m:Net={a:[],f:[]}
    for(const i of near){
      if(!index.has(i)){
        index.set(i,index.size)
        for(const [name,size] of parts)for(let s=0;s<size;s++)m.a.push(still.getAttribute(name).array[size*i+s]!)
      }
      m.f.push(index.get(i)!)
    }
    for(let k=0;k<2;k++)m=refine(m,()=>true,wide)
    const n=m.a.length/wide
    let first=0
    for(const [name,size] of parts){
      const a=new Float32Array(size*n)
      for(let i=0;i<n;i++)for(let s=0;s<size;s++)a[size*i+s]=m.a[wide*i+first+s]!
      soft.setAttribute(name,new T.BufferAttribute(a,size))
      first+=size
    }
    soft.setIndex(m.f)
    soft.computeVertexNormals()
    const normal=soft.getAttribute('normal') as T.BufferAttribute,v=new T.Vector3()
    for(const i of margin(m.f,n)){v.fromArray(m.a,wide*i+first-3).normalize();normal.setXYZ(i,v.x,v.y,v.z)}
    soft.computeBoundingSphere()
  }
  soften()

  return {root,
    /** Where the closed lips meet, this far to the side of the tube. */
    line(z:number){
      const r=abs(z),[x,y]=bend(front(r),.8*bell((r-12)/5)-.3)
      return new T.Vector3(x,y*smooth(r,wide,wide+10),z)
    },
    /** Take the still part from the same head on a dressed player, whose neck bends into its collar. */
    wear(other:T.Mesh){
      root.updateWorldMatrix(true,false);other.updateWorldMatrix(true,false)
      const into=root.matrixWorld.clone().invert().multiply(other.matrixWorld),turn=new T.Matrix3().getNormalMatrix(into)
      for(const [name,put] of [['position',(v:T.Vector3)=>v.applyMatrix4(into)],['normal',(v:T.Vector3)=>v.applyNormalMatrix(turn)]] as const){
        const from=other.geometry.getAttribute(name),to=still.getAttribute(name) as T.BufferAttribute,v=new T.Vector3()
        for(let i=0;i<count;i++){put(v.fromBufferAttribute(from,i));to.setXYZ(i,v.x,v.y,v.z)}
        to.needsUpdate=true
      }
      still.computeBoundingSphere()
      soften()
    },
    pose(l:LipPose,gap:number){
    const fall=l.fall??0,ease=drawn?smooth(gap+fall,0,1):0
    if(ease!==eased){
      eased=ease
      for(let i=0;i<base.length;i++)base[i]=tight[i]!+ease*(loose[i]!-tight[i]!)
    }
    for(let i=0;i<n;i++){
      const o=9*i,w=base[o+4]!,up=side[i]!,[travel,squeeze]=up>0?l.upper:l.lower
      // The jaw hangs from its joint near the ear: what goes down goes back a little.
      const x=base[o]!+base[o+6]!*squeeze-.25*fall*base[o+8]!
      const z=base[o+2]!+l.cheek*base[o+3]!
      let y=base[o+1]!+l.jaw*base[o+5]!-fall*base[o+8]!
      if(w>0){
        const cover=seat(x,z,gap)
        // At the seal, distribute compression through the roll. A
        // hard clamp flattened several rows onto each other and the
        // reed, leaving a flickering stripe as the jaw advanced.
        const depth=up*y
        const give=travel*w*smooth(depth,0,3+abs(travel)*1.5)
        y=T.MathUtils.lerp(y,up*max(cover,depth+cover*w-give),smooth(w,0,.2))
      }
      position.setXYZ(i,x,y+base[o+7]!,z)
    }
    position.needsUpdate=true
    g.computeVertexNormals()
    const normal=g.getAttribute('normal') as T.BufferAttribute
    for(const i of seam)normal.setXYZ(i,...turned(fine,i))
  }}
}
