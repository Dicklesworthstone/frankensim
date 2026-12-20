// A trailing inlet-pressure window for both the recorded and live instrument.
// 768 samples per column matches the packet returned by the audio worklet.
export const windowSize=4096
// Trapezoidal projection on the first eight pressure shapes of a tube
// closed at one end. Each basis vector has squared norm 31/2 on this grid.
export const shapes=Array.from({length:8},(_,i)=>
  Float64Array.from({length:32},(_,j)=>Math.cos((2*i+1)*Math.PI*j/62)))
export function projectColumn(p:Float32Array){
  return shapes.map(shape=>{
    let sum=0
    for(let j=0;j<32;j++)sum+=p[j]!*shape[j]!*(j===0||j===31?.5:1)
    return sum/15.5
  })
}
export function orderAt(x:number,y:number,w:number,h:number){
  if(x<12||x>=w-12||y<h*.70||y>h-6)return
  return Math.floor(8*(x-12)/(w-24))
}

const rate=48000,step=768,span=rate*2,width=span/step+1,height=288
const left=46,inset=16,foot=66
const header=(w:number)=>w>480?83:74
export function timeOffset(x:number,y:number,w:number,h:number){
  if(x<left||x>w-inset||y<header(w)||y>h-foot)return
  return Math.round(span*((x-left)/(w-left-inset)-.5))
}
const bin=rate/windowSize
const phase=Float64Array.from({length:windowSize},(_,i)=>2*Math.PI*i/windowSize)
const cos=phase.map(a=>Math.cos(a)),sin=phase.map(a=>Math.sin(a))
const order=new Uint16Array(windowSize)
for(let i=1;i<windowSize;i++)order[i]=(order[i>>1]!>>1)+(i&1)*windowSize/2
const re=new Float64Array(windowSize),im=new Float64Array(windowSize)

const periodic=cos.map(x=>.5-.5*x)
// Retain the symmetric window of the shorter, instantaneous bar display.
const symmetric=Float64Array.from({length:windowSize/2},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(windowSize/2-1)))
export function pressureBands(samples:Float32Array){return transform(samples,periodic,515)}
export function pressureBars(samples:Float32Array){return transform(samples,symmetric,86)}

// Radix-2 FFT. Reverse 11 bits for the short window by indexing the
// 12-bit table at even positions. The two views share roots and scratch.
function transform(samples:Float32Array,weights:Float64Array,count:number){
  const n=weights.length,stride=windowSize/n
  if(samples.length!==n)throw Error('Incomplete inlet pressure window')
  im.fill(0,0,n)
  for(let i=0;i<n;i++)re[order[i*stride]!]=samples[i]!*weights[i]!
  for(let half=1;half<n;half*=2){
    const inc=windowSize/(2*half)
    for(let i=0;i<n;i+=2*half)for(let j=i,k=0;j<i+half;j++,k+=inc){
      const l=j+half,x=re[l]!*cos[k]!+im[l]!*sin[k]!,y=im[l]!*cos[k]!-re[l]!*sin[k]!
      re[l]=re[j]!-x;im[l]=im[j]!-y
      re[j]=re[j]!+x;im[j]=im[j]!+y
    }
  }
  // A periodic Hann gives P*N/4 for a bin-centred sinusoid of peak P.
  const a=new Float32Array(count)
  for(let i=1;i<count;i++)a[i]=Math.sqrt(re[i]!**2+im[i]!**2)*4/n
  return a
}

export function strongestBand(a:Float32Array){
  let best:{hz:number,pa:number}|undefined
  for(let k=9;k<=512;k++){
    const mid=a[k]!,lo=a[k-1]!,hi=a[k+1]!
    // A loud neighbour outside the plot can spill into the edge bin.
    // Require a local peak and resolve its centre before testing range.
    if(mid<.08||mid<lo||mid<=hi)continue
    const d=2*(hi-lo)/(2*mid+lo+hi),hz=(k+d)*bin
    if(hz<99.99||hz>6000.01)continue
    // Compare peak pressures after correcting for Hann scalloping.
    const u=Math.PI*d,pa=u===0?mid:mid*u*(1-d*d)/Math.sin(u)
    if(pa>=.1&&(!best||pa>best.pa))best={hz,pa}
  }
  return best
}

// A fixed colour scale across seats, instruments, time and live play.
const colours=[[12,23,31],[27,54,73],[32,102,115],[94,186,169],[250,182,97],[255,241,191]]
const palette=Array.from({length:256},(_,n)=>{
  const u=n/51,i=Math.min(4,Math.floor(u))
  return [...colours[i]!.map((v,k)=>Math.round(v+(u-i)*(colours[i+1]![k]!-v))),255]
})
function paintColumn(a:Float32Array){
  const strip=new Uint8ClampedArray(height*4)
  for(let y=0;y<height;y++){
    const k=512*(100/6000)**(y/(height-1)),j=Math.floor(k)
    const amp=a[j]!+(k-j)*(a[j+1]!-a[j]!)
    const t=Math.log10(Math.max(.1,amp))*.25+.25
    strip.set(palette[Math.min(255,Math.round(255*t))]!,4*y)
  }
  return strip
}

type ReadWindow=(end:number)=>Float32Array|undefined
export class Spectrum{
  private columns=new Map<number,Uint8ClampedArray>()
  private sheet?:HTMLCanvasElement
  private picture?:ImageData
  end=0
  private readonly read?:ReadWindow
  constructor(read?:ReadWindow){this.read=read}
  // The live plot advances on packets actually heard, including when
  // the browser draws several packets at once after a busy frame.
  heard(samples:Float32Array){
    this.end+=step
    this.columns.set(this.end,paintColumn(pressureBands(samples)))
    this.columns.delete(this.end-span-step)
  }
  draw(c:CanvasRenderingContext2D,w:number,h:number,now:number,peak:ReturnType<typeof strongestBand>){
    const live=!this.read,start=now-(live?span:span/2),first=Math.floor(start/step)*step
    const right=w-inset,top=header(w),bottom=h-foot
    const x=(at:number)=>left+(right-left)*(at-start)/span
    const y=(hz:number)=>top+(bottom-top)*Math.log(6000/hz)/Math.log(60)
    const sheet=this.sheet??=document.createElement('canvas')
    if(sheet.width!==width){sheet.width=width;sheet.height=height}
    const image=this.picture??=new ImageData(width,height)
    for(const end of this.columns.keys())if(end<first||end>first+span)this.columns.delete(end)
    for(let i=0;i<width;i++){
      const end=first+i*step
      let stripe=this.columns.get(end)
      if(!stripe&&end>=0&&this.read){
        const data=this.read(end)
        if(data){stripe=paintColumn(pressureBands(data));this.columns.set(end,stripe)}
      }
      for(let j=0;j<height;j++){
        const p=4*(width*j+i),q=4*j
        image.data[p]=stripe?.[q]??0;image.data[p+1]=stripe?.[q+1]??0
        image.data[p+2]=stripe?.[q+2]??0;image.data[p+3]=stripe?255:0
      }
    }
    sheet.getContext('2d')!.putImageData(image,0,0)
    const dx=(right-left)/(width-1)
    c.fillStyle='#0c171f';c.fillRect(left,top,right-left,bottom-top)
    c.save();c.beginPath();c.rect(left,top,right-left,bottom-top);c.clip()
    c.drawImage(sheet,x(first)-dx/2,top,width*dx,bottom-top);c.restore()
    c.textAlign='right'
    for(const hz of [100,200,400,800,1600,3200,6000]){
      c.fillStyle='#d4dadb';c.fillText(hz===6000?'6 kHz':hz>=1000?hz/1000+'k':String(hz),left-7,y(hz))
      c.fillStyle='#caecec23';c.fillRect(left,y(hz),right-left,1)
    }
    const from=left+10,to=Math.min(right-18,from+254)
    const ramp=c.createLinearGradient(from,0,to,0)
    colours.forEach(([r,g,b],i)=>ramp.addColorStop(i/5,'rgb('+r+','+g+','+b+')'))
    c.fillStyle=ramp;c.fillRect(from,h-33,to-from,5)
    c.fillStyle='#b6c6c8';c.fillText('Pa',left-7,h-18)
    c.textAlign='center'
    for(let i=0;i<=4;i++)c.fillText(String(10**(i-1)),from+(to-from)*i/4,h-18)
    for(let i=0;i<=4;i++){
      const at=start+span*i/4,center=at===now
      c.fillStyle=center?'#fff3d9':'#d9ecec35';c.fillRect(x(at)-.5,top,1,bottom-top)
      c.textAlign=i===0?'left':i===4?'right':'center'
      c.fillStyle=center?'#ffcd88':'#bccacc'
      c.fillText(center?'Now':(at>now?'+':'')+(at-now)/rate+' s',x(at),bottom+17)
    }
    if(peak){
      c.beginPath();c.arc(x(now),y(peak.hz),4.5,0,2*Math.PI)
      c.fillStyle='#ffcd88';c.fill();c.lineWidth=2;c.strokeStyle='#101e26';c.stroke()
    }
  }
}
