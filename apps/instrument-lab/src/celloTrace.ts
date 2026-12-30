// Reader for tools/cello_stroke.py. Row i is native step i + 1 and PCM frame i.
type Header = {
  version: number; rate: number; count: number; scalePa: number; captureHz: number;
  bowM: number[]; spans: [number,number,number][]; bowStation: number; inputSha256: string;
};
const frameBytes = 32;

export function decodeStroke(bytes: ArrayBuffer) {
  const raw = new DataView(bytes);
  if (raw.getUint32(0) !== 0x46535643) throw new Error("Invalid cello take");
  const size = raw.getUint32(4,true);
  const h: Header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,8,size)));
  const offset = 8 + size;
  if (h.version !== 1 || h.rate !== 48000 || !Number.isSafeInteger(h.count) || h.count < 1 ||
      h.spans.length !== 4 || h.bowM.length < 2 || h.scalePa <= 0 ||
      offset + frameBytes * h.count !== bytes.byteLength) throw new Error("Inconsistent cello clock");
  const pcm = new Float32Array(h.count);
  const pressure = new Float32Array(h.count);
  const [traction, load, slip, ...links] = Array.from({length:7}, () => new Float32Array(h.count));
  const fields = [traction!, load!, slip!, ...links];
  const masks = new Uint8Array(h.count);
  for (let i=0; i<h.count; i++) {
    const at = offset + frameBytes*i;
    const code = raw.getInt16(at,true);
    pcm[i] = code / 32768;
    pressure[i] = h.scalePa * code / 32767;
    const sticking = raw.getUint8(at+2), sliding = raw.getUint8(at+3);
    masks[i] = sticking | (sliding << 3);
    for (let j=0; j<fields.length; j++) fields[j]![i] = raw.getFloat32(at+4+j*4,true);
  }
  function position(sample: number) {
    const t = Math.min(h.bowM.length-1, (sample+1)*h.captureHz/h.rate);
    const k = Math.min(Math.floor(t), h.bowM.length-2);
    return h.bowM[k]! + (t-k)*(h.bowM[k+1]!-h.bowM[k]!);
  }
  function contact(sample: number) {
    const mask = masks[sample]!;
    if (mask === 0) return "Released";
    if (mask === 7) return "Sticking";
    if (mask === 56) return "Sliding";
    return "Mixed";
  }
  return { ...h, pcm, pressure, position, contact, traction: traction!, load: load!, slip: slip!, links };
}
export type Stroke = ReturnType<typeof decodeStroke>;

// Both sides share the same compact pressure and differ only in the sign
// of the antisymmetric field. Keep pressure, waveform and audio on one clock.
export async function listeningPositions(raw: ArrayBuffer, take: Stroke, delta: ArrayBuffer) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256",raw));
  const bytes = new Uint8Array(delta);
  if (delta.byteLength !== 36 + 4*take.count || !digest.every((v,i)=>bytes[i] === v))
    throw new Error("The receiver and stroke are from different renders");
  const view = new DataView(delta);
  const delay = view.getUint32(32,true);
  if (delay !== 140) throw new Error("Unexpected 1 m receiver delay");
  const centre = new Float32Array(take.count);
  centre.set(take.pressure.subarray(0,take.count-delay),delay);
  function side(sign: number) {
    return centre.map((p,i) => p + sign * view.getFloat32(36 + i*4,true));
  }
  const positions = [side(-1), centre, side(1)];
  for (const signal of positions) {
    if (!signal.every(v => Math.abs(v) <= take.scalePa)) throw new Error("Invalid pressure");
  }
  return positions;
}

export function peak(data: Float32Array) {
  let max = 0;
  for (const x of data) max = Math.max(max,Math.abs(x));
  return max || 1;
}

/** The lowest and highest value of each of 4,096 equal stretches of a column,
 * one column after the other. It draws a waveform that has not arrived yet. */
export function envelope<T extends Int8Array|Float32Array>(rows:T,count:number,width:number,columns:number[],stretches=4096) {
  const n=columns.length*2*stretches;
  const out=(rows instanceof Int8Array ? new Int8Array(n) : new Float32Array(n)) as T;
  columns.forEach((column,n)=>{
    const base=2*stretches*n;
    for(let i=0,k=column;i<count;i++,k+=width){
      const j=base+2*Math.floor(i*stretches/count), x=rows[k]!;
      if(x<out[j]!)out[j]=x;
      else if(x>out[j+1]!)out[j+1]=x;
    }
  });
  return out;
}

export function visibleRange(count: number, sample: number, rate = 48000) {
  const n = Math.min(Math.round(rate*.024),count);
  const start = Math.max(0,Math.min(sample-Math.floor(n/2),count-n));
  return { start, n };
}

// Include every sample in each pixel. Point sampling at screen refresh
// frequency would turn the fundamental into a misleading slow oscillation.
// An overview draws the envelope of count samples: see envelope().
export function scope(canvas: HTMLCanvasElement, color: string, overview = false, rate = 48000) {
  const ctx = canvas.getContext("2d")!;
  let last:Float32Array|undefined;
  let bins:Float32Array = new Float32Array(0);
  return (data: Float32Array, scale: number, sample: number, positive=false, count=data.length) => {
    const dpr = Math.min(devicePixelRatio,2);
    const w = Math.round(canvas.clientWidth*dpr), h = Math.round(canvas.clientHeight*dpr);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx.clearRect(0,0,w,h);
    const { n, start } = overview ? { n:count, start:0 } : visibleRange(data.length,sample,rate);
    if (overview && (last !== data || bins.length !== w*2)) {
      bins = new Float32Array(w*2);
      const stretches=data.length/2;
      for (let x=0; x<w; x++) {
        const end=Math.ceil((x+1)*stretches/w);
        for (let i=Math.floor(x*stretches/w); i<end; i++) {
          bins[2*x] = Math.min(bins[2*x]!,data[2*i]!);
          bins[2*x+1] = Math.max(bins[2*x+1]!,data[2*i+1]!);
        }
      }
      last = data;
    }
    const cursor = ((sample-start)/(n-1)) * (w-1);
    const y = (z: number) => h*(positive ? .96-.92*z/scale : .5-.46*z/scale);
    ctx.fillStyle = "#ffffff1f";
    ctx.fillRect(0,y(0),w,1);
    if (!overview) for (let x=0; x<w; x+=w/8) ctx.fillRect(x,0,1,h);
    ctx.lineWidth = 1.25*dpr;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (let x=0; x<w; x++) {
      const a = start + Math.floor(x*n/w);
      let lo = data[a]!, hi = lo;
      for (let k=a+1; !overview && k<start+Math.floor((x+1)*n/w); k++) {
        lo = Math.min(lo,data[k]!);
        hi = Math.max(hi,data[k]!);
      }
      if (overview) {
        lo = bins[x*2]!;
        hi = bins[x*2+1]!;
        ctx.fillStyle = x <= cursor ? color : "#7c8b8c";
        ctx.fillRect(x,y(hi),1,Math.max(1,y(lo)-y(hi)));
      } else {
        const z = x*(n-1)/(w-1 || 1);
        const j = start+Math.floor(z);
        const v = data[j]! + (z%1)*((data[j+1] ?? data[j]!)-data[j]!);
        ctx.lineTo(x,y(n<w ? v : data[a]!));
        if (lo !== hi) { ctx.lineTo(x,y(hi)); ctx.lineTo(x,y(lo)); }
      }
    }
    ctx.stroke();
    if (positive) {
      const warmth=ctx.createLinearGradient(0,0,0,h);
      warmth.addColorStop(0,"#ff814d80");
      warmth.addColorStop(1,"#ff814d08");
      ctx.lineTo(w,y(0));
      ctx.lineTo(0,y(0));
      ctx.fillStyle=warmth;
      ctx.fill();
    }
    ctx.fillStyle = "#fff9e9";
    ctx.fillRect(cursor,0,dpr,h);
    if (!overview) {
      ctx.beginPath();
      ctx.arc(cursor,y(data[sample]!),3*dpr,0,2*Math.PI);
      ctx.fill();
    }
  };
}
