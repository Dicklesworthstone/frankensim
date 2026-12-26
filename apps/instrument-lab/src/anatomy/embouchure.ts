// External soft tissue around a mouthpiece. Millimetres in the same
// midsagittal frame as oralFrame. +X points out of the mouth. The nose,
// vermilion and folds are an estimated adult surface, not a face scan.
import * as T from 'three'

const {abs,cos,sin,exp}=Math
const smooth=T.MathUtils.smoothstep
const bell=(x:number)=>exp(-x*x)
const side=(a:number,z:number)=>1-smooth(abs(a),z,z+.22)

export type LipPose={
  upper:[number,number],lower:[number,number], // inward travel and compression
  jaw:number, // lower incisor elevation
  cheek:number, // lateral excursion of each cheek
}
type Surface=(x:number,z:number,gap:number)=>number

// Millimetre-scale variation in pigment and pores. Mipmaps keep these
// features from turning into moving speckle when the view is reduced.
function complexion(){
  const n=512,data=new Uint8Array(4*n*n),relief=new Float32Array(n*n)
  const normal=new Uint8Array(data.length)
  let seed=129
  const sample=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  for(let k=0;k<data.length;k+=4){
    const i=k/4%n,j=Math.floor(k/(4*n))
    const u=Math.PI*2*i/n,v=Math.PI*2*j/n
    const red=4*sin(5*u+sin(9*v))*sin(4*v)+2*sin(21*u+11*v)
    const pore=sample()<.041?sample():0
    const grain=sample()+sample()-1
    const tone=237+11*grain-34*pore
    data[k]=tone+red;data[k+1]=tone-red;data[k+2]=tone-2-red
    data[k+3]=255
    // Fine vertical furrows on the lip roll fan away from the wet
    // margin. Keep them in the resting skin coordinates through motion.
    const lip=bell(sin(v/2)*3.8)*bell(sin(u/2)*1.55)
    const ridge=sin(43*u+2.6*sin(12*u+v)+sin(5*v+17*u))
    relief[k/4]=.068*grain-.21*pore+lip*(.052*ridge-.19*Math.max(0,ridge)**8)
  }
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const dx=relief[(x+n-1)%n+n*y]!-relief[(x+1)%n+n*y]!
    const dy=relief[x+n*((y+n-1)%n)]!-relief[x+n*((y+1)%n)]!
    const k=127/Math.hypot(1,dx,dy)
    normal.set([128+dx*k,128+dy*k,128+k,255],4*(x+n*y))
  }
  function tile(pixels:Uint8Array){
    const texture=new T.DataTexture(pixels,n,n)
    texture.wrapS=texture.wrapT=T.RepeatWrapping
    texture.generateMipmaps=true
    texture.magFilter=T.LinearFilter;texture.minFilter=T.LinearMipmapLinearFilter
    texture.anisotropy=4
    texture.needsUpdate=true
    return texture
  }
  return {map:tile(data),normalMap:tile(normal)}
}

// A single surface from the wet margin, out through the lip roll,
// to the cheek and mandible. Shared coordinates at both commissures.
// `rolled` is the share of the red lip that a player turns in over the
// teeth: less of it shows and the roll is flatter. `drawn` is how much
// narrower the ring of muscle pulls the mouth, corners towards the
// middle like a drawstring; the skin round it gathers in short folds.
export function lowerFace(seat:Surface,rolled=0,drawn=0){
  const root=new T.Group()
  const skin=new T.MeshPhysicalMaterial({...complexion(),vertexColors:true,roughness:.51,
    ior:1.4,thickness:.016,attenuationDistance:.0023,attenuationColor:new T.Color(0xa84020)})
  const cols=214,rows=76
  const halves=[1,-1].map(up=>{
    const g=new T.BufferGeometry()
    const position=new T.BufferAttribute(new Float32Array((cols+1)*(rows+1)*3),3)
    const indices:number[]=[],colours:number[]=[],uv:number[]=[]
    const skinTone=new T.Color(0xcb896a),blush=new T.Color(0xdd8366)
    const border=new T.Color(0x943d37),pink=new T.Color(0xcf685a)
    const shadow=new T.Color(0x3a171b)
    const base=new Float32Array(position.count*7)
    for(let j=0;j<=rows;j++)for(let k=0;k<=cols;k++){
      const i=j*(cols+1)+k
      if(k<cols&&j<rows){
        const a=i+1,b=i+cols+1,c=b+1
        if(up>0)indices.push(i,b,a,a,b,c)
        else indices.push(i,a,b,b,a,c)
      }
      // Spend most of the vertices around the seal, nostrils and corners.
      const v=j/rows,t=2*k/cols-1
      const h=(up>0?75:60)*(.29*v+.71*v*v)+57*v**9
      const angle=.78*t+1.2*t**3+.52*t**5,front=side(angle,.94)
      // The two margins have the same rim at h=0. Farther down the
      // masseter fills out the ramus behind the taper of the chin.
      const taper=up>0?1:1-.135*smooth(h,10,44)-.215*smooth(h,32,66)
      const masseter=bell((abs(angle)-1.33)/.28)*bell((up*h+9)/22)
      const cheekbone=bell((abs(angle)-.97)/.37)*bell((up*h-25)/18)
      const rest=(62+4.1*cheekbone+3.5*masseter)*sin(angle)*taper
      const r=abs(rest),pull=drawn*(1-smooth(r,17,46))*(1-smooth(h,7,up>0?22:30))
      const z=rest*(1-pull),lip=1-smooth(r,13,27),mid=bell(z/20)
      const corner=bell((r-24)/5)*bell(h/3)
      const bow=1.56*bell((r-4)/3.4)-.32*bell(z/3)
      const height=(up>0?7.9+bow*(1-.6*rolled):9.8-.48*bell(z/3.2))*(1-smooth(r,6,27))*(1-rolled)
      const red=lip*(1-smooth(h,height*.9,height*1.07+.1))
      const roll=bell(h/(up>0?4.9+.24*bow:5.6)-.785)*(1-.28*rolled)
      const fold=bell((r-16-.34*(21-up*h))/2.5)*bell((up*h-10)/13)
      const ridges=sin(2.21*z+.42*sin(h*.7)+1.6*sin(z*1.16))*.5+sin(z*3.1-h*.33)*.25
      const tone=skinTone.clone().lerp(blush,.47*bell((r-36)/18)*bell((up*h-15)/21))
      let x=66*(cos(angle*(1-pull))-1)-.036*r*front+3.6*cheekbone
      let y=up*h
      // Central tubercle above, two soft lobes below. The pale ridge
      // follows the border of the vermilion rather than a straight seam.
      const lobe=up>0?1.04*bell(z/4.3):.81*bell((r-5.5)/4.6)
      const rim=bell((h-height)/.94)*lip*smooth(height,1,5)
      x+=front*(mid*3.4+lip*((7.35+lobe)*roll-4.1*bell(h/.96)+red*.09*ridges)
        +.31*rim-2.2*corner-1.54*fold)
      // Gathered skin: uneven folds, 2 to 5 mm apart, that run out from the red.
      const deep=.35+.65*sin(.47*z+.9*up)**2
      const crease=drawn*lip*deep*bell((h-height-3.2-deep)/3.1)*Math.max(0,sin(1.7*z+1.3*sin(.71*z+up)+.05*h*sin(z)))**2
      x+=front*(9*drawn*bell(r/19)*bell((h-7)/8)-1.5*crease)
      const away=smooth(h,0,3)
      y+=front*bell(h/8)*(.38*bell((r-18)/3)-.73*bell((r-24)/4))*away
      if(up>0){
        // Philtrum, alar wings and the recessed nares under the nasal tip.
        const column=bell((r-3.6)/1.92)*bell((h-13)/6.8)
        const wings=bell((r-12)/6.1)*bell((h-27)/5.1)
        const nose=bell(z/10.6)*bell((h-33)/9.2)
        const nostril=bell((r-8.7)/4.1)*bell((h-23.1-.24*(r-8.7))/2)
        x+=away*front*(1.25*column-1.13*bell(z/3)*bell((h-15)/6)+9.7*wings+
          17*nose+8*bell(z/8)*smooth(h,30,54)+7.2*bell(z/3)*bell((h-23)/4.4)-4*nostril)
        tone.lerp(shadow,smooth(nostril,.075,.54))
      }else{
        const chin=bell(z/22)*bell((h-34)/12)
        x+=away*front*(7.95*chin*(1-.3*rolled)-2.9*mid*bell((h-16)/4.4)*(1-.6*rolled))
        // Carry the jaw into the neck along the whole circumference.
        // At glancing angles a flat crop leaves a ledge under the chin.
        const drop=4.6*bell((abs(angle)-.64)/.38)-4.8*bell((abs(angle)-1.54)/.42)
        x-=cos(angle)*31*smooth(h+drop,33,64)
        tone.multiplyScalar(1-.22*bell((h-14)/5)*mid-.26*smooth(h,37,57))
      }
      const wet=pink.clone().lerp(border,.3+.36*bell(h/1.4)+.1*ridges)
      tone.lerp(wet,red).multiplyScalar(1+.082*rim-.28*corner-.12*fold-.5*crease-.46*lip*bell(h/1.35))
      // The two 12 cm² cheek patches move laterally. Fall off smoothly
      // towards the corners, jaw and cheekbone. No free-running motion.
      const swell=Math.sign(z)*bell((abs(angle)-.92)/.41)*bell((y-1)/17)*smooth(abs(angle),.25,.55)
      const clamp=lip*(1-smooth(h,2,14))
      const jaw=up<0?front*smooth(h,2,18):0
      base.set([x,y,z,swell,clamp,jaw,roll*lip*away],i*7)
      uv.push(angle*.84,y/72)
      colours.push(tone.r,tone.g,tone.b)
    }
    g.setIndex(indices)
    g.setAttribute('position',position.setUsage(T.DynamicDrawUsage))
    g.setAttribute('color',new T.Float32BufferAttribute(colours,3))
    g.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
    const mesh=new T.Mesh(g,skin)
    mesh.frustumCulled=false
    root.add(mesh)
    return (p:LipPose,gap:number)=>{
      const [travel,squeeze]=up>0?p.upper:p.lower
      for(let i=0;i<position.count;i++){
        const a=i*7,w=base[a+4]!
        const x=base[a]!+base[a+6]!*squeeze
        const z=base[a+2]!+p.cheek*base[a+3]!
        let y=base[a+1]!+p.jaw*base[a+5]!
        if(w>0){
          const cover=seat(x,z,gap)
          // At the seal, distribute compression through the roll. A
          // hard clamp flattened several rows onto each other and the
          // reed, leaving a flickering stripe as the jaw advanced.
          const depth=up*y
          const give=travel*w*smooth(depth,0,3+Math.abs(travel)*1.5)
          y=up*Math.max(cover,depth+cover*w-give)
        }
        position.setXYZ(i,x,y,z)
      }
      position.needsUpdate=true
      g.computeVertexNormals()
      return g.getAttribute('normal')
    }
  })
  const sum=new T.Vector3()
  return {root,pose(p:LipPose,gap:number){
    const a=halves[0]!(p,gap),b=halves[1]!(p,gap)
    // Only the two lips have separate normals at the wet margin.
    for(let i=0;i<=cols;i++)if(abs(i-cols/2)>cols*.18){
      sum.set(a.getX(i)+b.getX(i),a.getY(i)+b.getY(i),a.getZ(i)+b.getZ(i)).normalize()
      a.setXYZ(i,sum.x,sum.y,sum.z);b.setXYZ(i,sum.x,sum.y,sum.z)
    }
  }}
}
