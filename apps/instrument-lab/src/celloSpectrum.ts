import { type Air, fftSize, spectrum, strongest } from "./celloAcoustics";

const low=60, high=5000;
export function frequencyAt(fraction:number) {
  return low*Math.pow(high/low,Math.min(1,Math.max(0,fraction)));
}

// Cache by analysis frame, never by animation frame. A seek, a change
// of microphone and reverse stepping produce the same pixels as playback.
export function spectralView(canvas:HTMLCanvasElement, air:Air) {
  const ctx=canvas.getContext("2d")!;
  const label=document.getElementById("frequency")!;
  const columns=201, height=196, hop=120;
  const image=document.createElement("canvas");
  image.width=columns; image.height=height;
  const plot=image.getContext("2d")!;
  const pixels=plot.createImageData(columns,height);
  const stops=[[9,17,29],[22,44,76],[40,73,141],[26,158,167],[162,219,165],[255,207,96],[255,244,209]];
  const palette=Array.from({length:256},(_,i)=>{
    const t=i/255*(stops.length-1), k=Math.min(stops.length-2,Math.floor(t));
    return stops[k]!.map((x,c)=>x+(t-k)*(stops[k+1]![c]!-x));
  });
  const cache=new Map<number,Uint8ClampedArray>();
  let mic=-1, previous=-1;
  const top=10, bottom=26;
  function column(index:number) {
    const found=cache.get(index);
    if (found) return found;
    const a=spectrum(air,index*hop,mic);
    const data=new Uint8ClampedArray(height*4);
    for (let y=0;y<height;y++) {
      const bin=frequencyAt(1-y/(height-1))*fftSize/air.rate;
      const k=Math.floor(bin);
      const amp=a[k]!+(a[k+1]!-a[k]!)*(bin-k);
      const db=20*Math.log10(Math.max(.0001,amp));
      data.set(palette[Math.min(255,Math.max(0,Math.round(255*(db+80)/80)))]!,4*y);
      data[4*y+3]=255;
    }
    cache.set(index,data);
    if (cache.size>columns*3) cache.delete(cache.keys().next().value!);
    return data;
  }
  return {
    fraction(y:number) {
      const box=canvas.getBoundingClientRect();
      return Math.min(1,Math.max(0,1-(y-box.top-top)/(box.height-top-bottom)));
    },
    draw(index:number,listener:number,hz:number) {
      if (listener!==mic) { mic=listener; previous=-1; cache.clear(); }
      const frame=Math.round(index/hop);
      if (frame!==previous) {
        for (let x=0;x<columns;x++) {
          const time=frame+x-100;
          const data=time<0 || time*hop>=air.count ? null : column(time);
          for (let y=0;y<height;y++) {
            const dest=4*(y*columns+x);
            for (let c=0;c<4;c++) pixels.data[dest+c]=data?.[y*4+c] ?? 0;
          }
        }
        plot.putImageData(pixels,0,0);
        previous=frame;
      }
      const peak=strongest(spectrum(air,index,listener),air.rate);
      label.textContent=peak ? Math.round(peak)+" Hz · "+(air.speed/peak).toFixed(2)+" m" : "—";
      const w=canvas.clientWidth, h=canvas.clientHeight;
      if (!w || !h) return;
      const d=Math.min(2,devicePixelRatio);
      if (canvas.width!==Math.round(w*d) || canvas.height!==Math.round(h*d)) {
        canvas.width=Math.round(w*d); canvas.height=Math.round(h*d);
      }
      ctx.setTransform(d,0,0,d,0,0);
      ctx.clearRect(0,0,w,h);
      const left=43, width=w-left-5, span=h-top-bottom;
      ctx.drawImage(image,left,top,width,span);
      ctx.font="11px 'JetBrains Mono',monospace";
      ctx.textAlign="right"; ctx.textBaseline="middle";
      const at=(f:number)=>top+span*Math.log(high/f)/Math.log(high/low);
      for (const f of [60,125,250,500,1000,2000,5000]) {
        const y=at(f);
        ctx.fillStyle="#bad1e8";
        ctx.fillText(f===5000 ? "5k Hz" : f>=1000 ? f/1000+"k" : ""+f,left-7,y);
        ctx.fillStyle="#fff2";
        ctx.fillRect(left,y,width,1);
      }
      const y=at(hz);
      ctx.fillStyle="#ffc070"; ctx.fillRect(left,y,width,1.3);
      ctx.fillStyle="#f2fcff"; ctx.fillRect(left+width/2,top,1.5,span);
      ctx.fillRect(left+width/2-3,y-3,7,7);
      ctx.textAlign="center";
      ctx.fillText("Now",left+width/2,h-10);
      ctx.textAlign="left"; ctx.fillText("−1 s",left,h-10);
      ctx.textAlign="right"; ctx.fillText("+1 s",w-5,h-10);
    },
  };
}
