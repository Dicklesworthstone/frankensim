import type {Probe} from './dudukStage'

type C=CanvasRenderingContext2D
const gold='#ffcc86',mint='#8be4d4',ink='#f2eee4',skin='#ef9f83'
type Point=[number,number]

function path(c:C,d:string,fill:string|CanvasGradient,stroke='transparent',line=1){
  const p=new Path2D(d)
  c.fillStyle=fill;c.fill(p)
  c.strokeStyle=stroke;c.lineWidth=line;c.stroke(p)
}
function oval(c:C,x:number,y:number,a:number,b:number,color:string,angle=0){
  c.fillStyle=color;c.beginPath();c.ellipse(x,y,a,b,angle,0,2*Math.PI);c.fill()
}
function guide(c:C,x:number,y:number,u:number,v:number,word:string,side:'left'|'right',color=ink){
  c.textAlign=side;c.textBaseline='middle';c.fillStyle=color;c.fillText(word,u,v)
  const dx=(side==='left'?1:-1)*(c.measureText(word).width+6)
  c.strokeStyle=color+'84';c.lineWidth=1
  c.beginPath();c.moveTo(x,y);c.lineTo(u+dx+(x-u-dx)*.33,v);c.lineTo(u+dx,v);c.stroke()
  oval(c,x,y,2,2,color)
}
function arrow(c:C,x:number,y:number,a:number,v:number,color:string){
  if(Math.abs(v)<.02)return
  const length=9+Math.min(22,18*Math.sqrt(Math.abs(v)))
  c.save();c.translate(x,y);c.rotate(a+(v>0?0:Math.PI))
  c.lineWidth=1.8;c.strokeStyle=color;c.beginPath();c.moveTo(-length*.5,0);c.lineTo(length*.5,0)
  c.moveTo(length*.5-5,-3);c.lineTo(length*.5,0);c.lineTo(length*.5-5,3);c.stroke();c.restore()
}

// Centreline schematic, with the measured area encoded by local width.
// The posterior constriction is the face between cells 13 and 14.
function tract(i:number):Point{
  if(i<12)return [137-7*Math.sin(i*Math.PI/12),253-8*i]
  if(i<18){
    const a=(i-12)*Math.PI/12
    return [173-36*Math.cos(a),157-36*Math.sin(a)]
  }
  return [173+8.5*(i-18),121+5*Math.sin(Math.PI*(i-18)/22)]
}

export function breathView(c:C,w:number,h:number,titleBottom:number,probe:Probe,vocal:number[]){
  const p=probe.player,q=probe.oral
  if(!p||!q)return
  // The legend can wrap onto two lines above the cheek callout.
  const height=h-titleBottom-12
  const zoom=Math.min((w-12)/542,height/275)
  if(zoom<=0)return
  c.save()
  c.translate((w-542*zoom)*.5,titleBottom+6+(height-275*zoom)*.5)
  c.scale(zoom,zoom)
  c.lineJoin='round';c.lineCap='round'
  c.font=Math.max(12.5,10.5/zoom)+'px "Inter Variable", sans-serif'
  const seal=p[94]!,intake=p[96]!,pressure=probe.tip[5]!,volume=p[92]!
  // Outline, turbinate folds, bony palate and incisors. These landmarks
  // locate the model. Only the coloured cells are acoustic measurements.
  path(c,'M101 270 Q101 196 96 124 Q84 45 173 16 Q229 -4 300 13 C309 24 310 33 332 48 Q351 61 325 67 Q314 67 319 80 Q326 97 346 99 L347 144 Q330 153 323 162 Q316 168 326 183 C337 207 313 222 279 212 Q239 205 205 218 Q183 234 184 270','#b76f5527','#ffc49977')
  path(c,'M117 98 C124 60 163 29 224 27 Q270 20 306 47 Q332 54 319 60 Q271 64 187 67 Q153 69 142 101Z','#112326','#a3bcbb66')
  path(c,'M156 54 Q184 26 274 42 Q273 48 252 45 Q206 40 156 54 M164 61 Q213 46 280 55 Q200 57 164 61','#c8856570')
  path(c,'M163 80 Q214 60 293 73 L303 91 Q244 76 180 93 Q158 99 149 122 Q136 123 139 103Z','#efcb9b6b','#ffdfad90')
  path(c,'M291 84 Q297 76 305 86 L307 100 L298 101Z','#fae5baaf')
  // Show the small rotation about the mandibular hinge at 32x.
  c.save();c.translate(162,164);c.rotate(-32*p[130]!);c.translate(-162,-164)
  path(c,'M295 164 L300 147 L308 147 L306 160Z','#fae5baaf')
  path(c,'M189 198 Q220 191 278 185 L295 158 L307 156 Q310 190 293 198 Q271 208 246 201 Q210 199 189 208Z','#eac59552','#f2d2a466')
  c.restore()
  // Extra cheek volume is a shunt rather than a second through pipe.
  const b=4+23*volume/40.8
  c.beginPath();c.ellipse(253,121,58,29+b,0,0,Math.PI*2)
  c.fillStyle='#70d5bd0e';c.fill()
  c.setLineDash([4,5]);c.strokeStyle='#8be4d499';c.lineWidth=1;c.stroke();c.setLineDash([])
  const radius=(i:number)=>{
    const area=vocal[3+Math.min(39,i)]!
    const prev=vocal[3+Math.max(0,i-1)]!
    return Math.sqrt(.5*(area+prev)/Math.PI)*1950*(i===14?1-seal:1)
  }
  const edge=(i:number,dir:number):Point=>{
    const [x,y]=tract(i),[u,v]=tract(i+.02),[a,d]=tract(i-.02)
    const k=dir*radius(i)/Math.hypot(u-a,v-d)
    return [x+k*(v-d),y-k*(u-a)]
  }
  for(let i=0;i<40;i++){
    const s=q[i+1]!,opacity=.18+.82*Math.tanh(Math.abs(s)/240)
    c.beginPath()
    for(const point of [edge(i,1),edge(i+1,1),edge(i+1,-1),edge(i,-1)])c.lineTo(...point)
    c.closePath();c.fillStyle=s>=0?'rgba(253,188,97,'+opacity+')':'rgba(94,214,205,'+opacity+')';c.fill()
    c.strokeStyle='#101d2280';c.lineWidth=.5;c.stroke()
  }
  const [x,y]=tract(14)
  // Back and tip are independent. Show a gap until the moving tip
  // actually seats on the lower blade, even under a motor command.
  const gap=Math.max(0,probe.tip[0]!)*.012
  const distance=p[128]!,bearing=p[91]!>0
  const tx=330-5.9*distance,ty=121+gap+1.8+distance*3.05
  const flesh=c.createLinearGradient(201,124,211,222)
  flesh.addColorStop(0,'#ec9478');flesh.addColorStop(.46,'#ad564d');flesh.addColorStop(1,'#692f36')
  path(c,'M161 240 Q149 185 162 '+(175-53*seal)+' Q'+(173-30*seal)+' '+(144-36*seal)+
    ' 214 156 C256 161 '+(tx-15)+' '+(ty-5)+' '+tx+' '+ty+
    ' Q'+tx+' '+(ty+6)+' 292 151 Q284 187 251 187 Q200 190 178 238Z',flesh,'#ffb092a6')
  for(let i=0;i<5;i++){
    const f=174+i*5
    path(c,'M174 '+(f+20)+' Q194 '+(f-28-24*seal)+' '+(227+9*i)+' '+(f-10-i*2),'transparent','#ffba9636')
  }
  if(seal>.01){
    c.strokeStyle=seal>.99?gold:skin;c.lineWidth=1.5+2*seal
    c.beginPath();c.moveTo(x-9,y-5);c.lineTo(x+9,y+5);c.stroke()
  }
  path(c,'M330 '+(121-gap)+' L457 110 L457 132 L330 '+(121+gap)+'Z','#301f17')
  for(const sign of [-1,1]){
    c.save();c.translate(330,121);c.scale(1,sign)
    path(c,'M0 '+gap+' C37 '+(gap+1)+' 82 11 127 11 L127 16 Q63 15 0 '+(gap+2)+'Z','#d3a96b','#ffcf81aa')
    const force=sign===-1?p[90]!:p[82]!
    const t=Math.min(1,force/.4)
    path(c,'M-19 40 Q9 26 26 25 C'+(45+t*5)+' 24 47 8 32 '+(6+gap*.6)+' Q-7 '+(gap+1)+' -12 14Z','#ba5c47','#ed9679')
    oval(c,17,15+gap*.6,16+5*t,7-2*t,'#f38a69b0',-.14)
    c.restore()
  }
  path(c,'M448 104 L457 104 L457 138 L448 138Z','#f8d591')
  for(let j=0;j<5;j++)path(c,'M'+(448+2*j)+' 104v34','transparent','#765034')
  arrow(c,133,234,-Math.PI/2,q[0]!/140,mint)
  arrow(c,182,121,0,p[95]!/160,ink)
  arrow(c,258,121,0,p[93]!/130,mint)
  arrow(c,399,121,0,probe.tip[3]!/140,gold)
  if(intake>1){
    for(const a of [211,293])arrow(c,a,57,Math.PI,intake/1200,mint)
    arrow(c,123,91,Math.PI*.64,intake/1200,mint)
  }
  guide(c,308,55,526,32,intake>1?'Inhale':'Nose','right',mint)
  guide(c,349,106,526,77,'Upper lip','right',skin)
  guide(c,351,136,526,167,'Lower lip','right',skin)
  guide(c,226,121-(29+b)*Math.sqrt(1-(27/58)**2),12,18,'Cheeks','left',mint)
  guide(c,x,y,5,110,seal>.99?'Sealed':'Throat','left',gold)
  guide(c,tx,ty,526,201,bearing?'Tip contact':'Tongue tip','right',bearing?gold:skin)
  guide(c,137,247,8,217,'Glottis','left',mint)
  c.textAlign='left';c.fillStyle=ink
  c.fillText('Mouth   '+Math.round(pressure)+' Pa',213,236)
  c.fillStyle='#afc4c7';c.fillText('Jaw   '+(p[130]!*1000).toFixed(2)+' mrad',213,260)
  // Frontal inset. Expand each lobe with its own volume. The lower
  // edge follows the diaphragm displacement from the relaxed chest.
  const descent=p[136]!,floor=253+.19*descent
  c.save();c.translate(378,0)
  path(c,'M0 214 V229 M-10 238 L0 229 L10 238','transparent','#b8ebde99',3)
  for(const side of [-1,1]){
    const fraction=p[side===1?134:135]!/(side===1?2.25:2.75)
    c.save();c.scale(side*(.62+.38*Math.sqrt(Math.max(0,fraction))),1)
    path(c,'M4 226 C8 207 29 229 29 '+(floor-6)+' Q26 '+(floor-2)+' 6 '+(floor-10)+' Q2 236 4 226Z',
      '#bb655697','#f9ac90b0')
    path(c,'M8 236 L17 242 L24 240 M17 242 L20 '+(floor-12)+' M15 241 L10 '+(floor-14),'transparent','#fcd7bb88')
    c.restore()
  }
  path(c,'M-31 '+floor+' Q0 '+(floor-17)+' 31 '+floor,'transparent',mint,2)
  c.restore()
  c.fillStyle=ink;c.fillText('Diaphragm',421,236)
  c.fillStyle=mint;c.fillText(descent.toFixed(1)+' mm',421,260)
  c.restore()
}

export function lipSection(c:C,w:number,h:number,probe:Probe){
  const p=probe.player
  if(!p)return
  c.save();c.translate(w*.5,h*.5);c.scale(w/240,h/130)
  const gap=Math.max(0,probe.tip[0]!*.024)
  const x=-74-4.1*p[128]!,y=gap+1+3*p[128]!
  path(c,'M-122 15 Q'+(x-11)+' '+(y-6)+' '+x+' '+y+' Q'+x+' '+(y+12)+' -122 46Z','#c46955','#ffaf88')
  for(const side of [-1,1]){
    const i=side<0?88:80,depth=p[i+1]!,force=p[i+2]!
    const move=20*p[i]!
    c.save();c.scale(1,side)
    const y=8+gap*.56,spread=22+depth*18
    path(c,'M-74 '+gap+' Q-25 '+(gap+3)+' 119 18 L119 23 Q0 '+(gap+9)+' -74 '+(gap+2)+'Z','#ecb76a','#ffda8c')
    path(c,'M-73 64 Q-65 '+(40-move)+' -47 '+(17-move*.4)+' Q-44 '+(y-1)+' '+(-spread)+' '+y+' Q24 '+(y+2)+' '+spread+' '+(y+5)+' Q61 18 65 65Z','#b05b4b','#fab99f')
    for(let k=0;k<5;k++){
      const yy=23+k*6-move*.5
      path(c,'M-51 '+(yy+8)+' Q-33 '+(yy-10)+' 52 '+(yy+7),'transparent','#fbb49692',2)
    }
    oval(c,-3,y+4,spread,3,'#ffcc9860',.09)
    arrow(c,0,41,-Math.PI/2,force/.27,ink)
    c.restore()
  }
  if(p[91]!>0)oval(c,x,y,3,3,gold)
  arrow(c,-90,-5,0,probe.tip[3]!/140,mint)
  c.restore()
}
