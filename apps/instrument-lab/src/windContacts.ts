// The numeric readouts and contact diagram remain available without a
// graphics device. The mesh uses the same joint and layer coordinates.
const {sin,cos,PI:pi}=Math

export const digitAt=[1,2,3,5,6,7];
// Preserve the sign of first contact in the readout. Rounding a small
// positive reaction to zero contradicts the event the visitor just sought.
export function contactForce(load:number){
  if(load>0&&load<.001)return "<0.001 N";
  return load.toFixed(load>0&&load<.1?3:2)+" N";
}

export function digitName(i:number,grip:number[][]){
  const index=grip[i]![5]!<0?0:i<5?Math.max(1,i):i-4
  return (i<5?'Left ':'Right ')+['thumb','index','middle','ring','little'][index]
}

// Linkage::pose_at in the finger's flexion plane.
export function jointFrame(g:number[],q:number,splay:number){
  const dx=g[3]!*cos(splay)+g[4]!*sin(splay)
  const dy=g[4]!*cos(splay)-g[3]!*sin(splay)
  const angles:number[]=[]
  for(let j=0;j<3;j++)angles.push(g[9+j]!+g[12+j]!*q)
  return {dx,dy,angles,side:g[5]!}
}

// Metacarpals run from the distal row of carpals to the solved knuckles.
// Only the thumb's first link is itself a moving metacarpal.
export function wristEnd(g:number[],base:number):[number,number,number]{
  const thumb=g[5]!<0,sign=Math.sign(g[1]!)
  return [base+.57*(1000*g[0]!-base),sign*(thumb?84:106),thumb?-21:-31]
}
export function jointAngles(grip:number[][],i:number,pose:Float32Array){
  const g=grip[i]!,start=i>=5?5:grip[0]![5]!<0?1:0
  const [x,y,z]=wristEnd(g,grip[start]![0]!*1000+30)
  const {dx,dy,angles,side}=jointFrame(g,pose[i*8]!,pose[98+i*2]!)
  // Projection of the fixed metacarpal into the finger's flexion plane.
  const datum=side<0?0:Math.atan2(-(g[2]!*1000-z),(g[0]!*1000-x)*dx+(g[1]!*1000-y)*dy)
  return angles.map((a,j)=>Math.round((a-(angles[j-1]??datum))*180/pi))
}

// fs_biomech::pulp::FINGERTIP in mm and kPa, from the surface inward.
// Share the shortening in proportion to the series compliances, as in
// the wind player's reduced pressure law.
const thickness=[.2,.32,.85,5.1]
const compliance=thickness.map((t,i)=>t/[1000,140,80,34][i]!)
const series=compliance.reduce((a,b)=>a+b,0)
export function layer(i:number,depth:number){
  return thickness[i]!-depth*compliance[i]!/series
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
