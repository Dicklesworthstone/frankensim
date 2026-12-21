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
  const n=512,data=new Uint8Array(4*n*n)
  let seed=129
  const sample=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  for(let k=0;k<data.length;k+=4){
    const i=k/4%n,j=Math.floor(k/(4*n))
    const red=3*sin(i*.066+sin(j*.107))*sin(j*.046)+2*sin(i*.257+j*.133)
    const tone=234+8*(sample()+sample()-1)+(sample()<.057?-48:4)
    data[k]=tone+red;data[k+1]=tone-red;data[k+2]=tone-1-red
    data[k+3]=255
  }
  const texture=new T.DataTexture(data,n,n)
  texture.wrapS=texture.wrapT=T.RepeatWrapping
  texture.generateMipmaps=true
  texture.magFilter=T.LinearFilter;texture.minFilter=T.LinearMipmapLinearFilter
  texture.needsUpdate=true
  return texture
}

// A single surface from the wet margin, out through the lip roll,
// to the cheek and mandible. Shared coordinates at both commissures.
export function lowerFace(seat:Surface){
  const root=new T.Group()
  const texture=complexion()
  const skin=new T.MeshStandardMaterial({map:texture,vertexColors:true,roughness:.5})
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
      const angle=1.02*t+1.48*t*t*t,front=side(angle,.94)
      const taper=up>0?1:1-.36*smooth(h,10,54)
      const masseter=bell((abs(angle)-1.33)/.28)*bell((up*h+9)/22)
      const cheekbone=bell((abs(angle)-.97)/.37)*bell((up*h-25)/18)
      const z=(62+4.1*cheekbone+3.5*masseter)*sin(angle)*taper
      const r=abs(z),lip=1-smooth(r,13,27),mid=bell(z/20)
      const corner=bell((r-24)/5)*bell(h/3)
      const bow=1.56*bell((r-4)/3.4)-.32*bell(z/3)
      const height=(up>0?7.9+bow:9.8-.48*bell(z/3.2))*(1-smooth(r,6,27))
      const red=lip*(1-smooth(h,height*.9,height*1.07+.1))
      const roll=bell(h/(up>0?4.9:5.6)-.785)
      const fold=bell((r-16-.34*(21-up*h))/2.5)*bell((up*h-10)/13)
      const ridges=sin(6*z+.48*sin(h*1.3)+2*sin(z*2.8))*.5+sin(z*10.2-h*.31)*.25
      const tone=skinTone.clone().lerp(blush,.47*bell((r-36)/18)*bell((up*h-15)/21))
      let x=66*(cos(angle)-1)-.036*r*front+3.6*cheekbone
      let y=up*h
      x+=front*(mid*3.4+lip*(8*roll-4.1*bell(h/.96)+red*.12*ridges)-1.95*corner-1.65*fold)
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
        x+=away*front*(6.9*bell(z/21)*bell((h-34)/13)-3.25*mid*bell((h-17)/4.4))
        // Carry the jaw into the neck along the whole circumference.
        // At glancing angles a flat crop leaves a ledge under the chin.
        x-=cos(angle)*27*smooth(h,38,59)
        tone.multiplyScalar(1-.18*bell((h-14)/5)*mid-.23*smooth(h,38,57))
      }
      const wet=pink.clone().lerp(border,.3+.36*bell(h/1.4)+.1*ridges)
      tone.lerp(wet,red).multiplyScalar(1-.22*corner-.11*fold-.33*lip*bell(h/1.35))
      // The two 12 cm² cheek patches move laterally. Fall off smoothly
      // towards the corners, jaw and cheekbone. No free-running motion.
      const swell=Math.sign(z)*bell((abs(angle)-.92)/.41)*bell((y-1)/17)*smooth(abs(angle),.25,.55)
      const clamp=lip*(1-smooth(h,2,14))
      const jaw=up<0?front*smooth(h,2,18):0
      base.set([x,y,z,swell,clamp,jaw,roll*lip*away],i*7)
      uv.push(angle*1.08,y/62)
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
          y=up*Math.max(cover,up*y+(cover-travel)*w)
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
