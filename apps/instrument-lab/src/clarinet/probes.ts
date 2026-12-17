import { AIRWAY, BLADE, BLOCK, type Geometry, gapAt, KEYS, LIP, LOWER, magnitude, MOUTH, NODES, POSE, RAIL, RATE, REED_MASS, SIDE, type Spectrum, SPECTRUM, STAND, START, TAPS, THROAT } from "./engine";
import { drawOn } from "./stage";

export const get = <T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const amber="#efb96c", mint="#7edfcc";
const measure = (v:number,d=0)=>v.toFixed(d).replace(/^-0(?:\.0+)?$/,(x)=>x.slice(1));

// Accumulate 25 ms across packet boundaries. Switching taps changes only
// the view. All three sensors see the same 1200 steps of the performance.
export class Dynamics {
  private taps:{lab:number[]; model:number[]; count:number; sum:number; squares:number}[];
  private select=get<HTMLSelectElement>("tap");
  private canvas=get<HTMLCanvasElement>("dynamics");
  private cursor=get<HTMLInputElement>("sample");
  readonly side:Float32Array;
  private camera:Float32Array;
  private get moving(){return get<HTMLSelectElement>("space").value==="camera";}
  private stand?:AudioBuffer|null;
  private written=0;
  private bin?:number;
  private get spectrum(){return this.select.selectedIndex===this.taps.length;}

  constructor(id:string,observations:number[][]) {
    this.taps=observations.map(lab=>({lab,model:[],count:0,sum:0,squares:0}));
    this.side=new Float32Array(observations[0]!.length*RATE/40);
    this.camera=new Float32Array(this.side.length);
    get("envelope").hidden=false;
    get("playerName").textContent="Player "+id;
    this.select.onchange=()=>{this.bin=undefined;this.draw();};
    this.canvas.onpointerdown=this.canvas.onpointermove=e=>{
      if(!this.spectrum)return;
      const box=this.canvas.getBoundingClientRect();
      const t=(e.clientX-box.left-42)/(box.width-57);
      this.bin=t<0 || t>1?undefined:Math.round(t*4000*SPECTRUM/RATE);
      this.draw();
    };
    this.canvas.onpointerleave=e=>{
      if(e.pointerType==="mouse" && this.spectrum){this.bin=undefined;this.draw();}
    };
    this.cursor.hidden=true;
    this.cursor.oninput=()=>this.draw();
    this.draw();
  }

  compare(buffer?:AudioBuffer) {
    this.stand=buffer??null;
    if(this.spectrum)this.draw();
  }

  observe(packet:Float32Array) {
    const count=Math.min(BLOCK,this.side.length-this.written);
    this.side.set(packet.subarray(SIDE,SIDE+count),this.written);
    this.camera.set(packet.subarray(STAND,STAND+count),this.written);
    this.written+=count;
    for(let j=0;j<this.taps.length;j++) {
      const tap=this.taps[j]!;
      for(let i=0;i<BLOCK && tap.model.length<tap.lab.length;i++) {
        const p=packet[TAPS+j*BLOCK+i]!;
        tap.sum+=p;
        tap.squares+=p*p;
        if(++tap.count===RATE/40) {
          tap.model.push(Math.sqrt(Math.max(0,tap.squares/tap.count-(tap.sum/tap.count)**2)));
          tap.count=tap.sum=tap.squares=0;
        }
      }
    }
  }

  finish() {
    const {model,lab}=this.taps[this.spectrum?0:this.select.selectedIndex]!;
    if(!model.length)return;
    // Inspect the largest divergence after playback. Retain the whole take
    // so nearby attacks and releases are easy to compare with the slider.
    const delta=(i:number)=>Math.abs(model[i]!-lab[i]!);
    let worst=0;
    for(let i=1;i<model.length;i++)if(delta(i)>delta(worst))worst=i;
    this.cursor.max=String(model.length-1);
    this.cursor.valueAsNumber=worst;
    this.cursor.hidden=false;
    this.draw();
  }
  private spectra(i:number) {
    const {ctx,w,h}=drawOn(this.canvas);
    const hz=RATE/SPECTRUM, x=(bin:number)=>42+(w-57)*bin*hz/4000;
    const y=(db:number)=>10+(h-31)*Math.min(1,-db/60);
    ctx.font='11px "JetBrains Mono", monospace';
    ctx.fillStyle="#55675f";
    ctx.strokeStyle="#d6d9ce";
    ctx.textAlign="right";
    for(const d of [0,-20,-40,-60]){
      ctx.fillText(d===0?"0 dB":String(d),36,y(d)+4);
      ctx.beginPath();ctx.moveTo(x(0),y(d));ctx.lineTo(w-15,y(d));ctx.stroke();
    }
    ctx.textAlign="center";
    for(let k=0;k<=4;k++)ctx.fillText(k?k+"k":"Hz",x(1000*k/hz),h-3);
    const first=(i+.5)*RATE/40-SPECTRUM/2;
    const trace=(track:Float32Array,dashed:boolean)=>{
      if(i<0)return "—";
      // Truncate both windows at the same boundaries on an early stop.
      const block=new Float32Array(SPECTRUM);
      block.set(track.subarray(Math.max(0,first),Math.min(this.written,first+SPECTRUM)),Math.max(0,-first));
      const v=magnitude(block,true);
      const peak=Math.max(...v);
      if(!peak)return "—";
      const level=(k:number)=>20*Math.log10(v[k]!/peak);
      ctx.beginPath();
      ctx.strokeStyle=dashed?"#a45b1c":"#125448";
      ctx.setLineDash(dashed?[4,3]:[]);
      ctx.lineWidth=1.6;
      for(let k=0;k<v.length;k++)ctx.lineTo(x(k),y(level(k)));
      ctx.stroke();
      if(this.bin===undefined)return Math.round(v.indexOf(peak)*hz)+" Hz";
      const d=level(this.bin);
      return (d< -60?"< −60":measure(d,1))+" dB";
    };
    get("measured").textContent=this.stand?trace(this.stand.getChannelData(0),true):this.stand===null?"Unavailable":"Loading…";
    get("computed").textContent=trace(this.moving?this.camera:this.side,false);
    if(this.bin!==undefined)ctx.fillRect(x(this.bin),y(0),1,h-31);
  }

  draw(elapsed=Infinity) {
    const {model,lab}=this.taps[this.spectrum?0:this.select.selectedIndex]!;
    const end=Math.min(model.length,Math.floor(elapsed*40/RATE));
    // Delay the spectrum by two ticks so it can centre on the same instant.
    const i=this.cursor.hidden?end-(this.spectrum?3:1):this.cursor.valueAsNumber;
    this.canvas.dataset.spectrum=String(this.spectrum);
    this.canvas.setAttribute("aria-label",this.spectrum?(this.moving?"Simulated stand":"Side mic")+" and recorded stand spectra relative to each peak in dB":"Pressure, 25 millisecond AC RMS in pascals");
    if(this.spectrum)this.spectra(i);
    else this.pressures(model,lab,end,i);
    const mark=this.bin===undefined?"":Math.round(this.bin*RATE/SPECTRUM)+" Hz · ";
    get("instant").textContent=i>=0?mark+((i+.5)/40).toFixed(3)+" s":"";
    if(!this.cursor.hidden)this.cursor.setAttribute("aria-valuetext",
      get("instant").textContent+", model "+get("computed").textContent+", lab "+get("measured").textContent);
  }

  private pressures(model:number[],lab:number[],end:number,i:number) {
    const {ctx,w,h}=drawOn(this.canvas);
    const n=lab.length;
    const step=this.select.selectedIndex===2?100:500;
    const top=step*Math.ceil(Math.max(3*step,...lab,...model)/step);
    const x=(k:number)=>42+(w-57)*k/n, y=(pa:number)=>9+(h-28)*(1-pa/top);
    ctx.font='11px "JetBrains Mono", monospace';
    ctx.fillStyle="#55675f";
    ctx.strokeStyle="#d6d9ce";
    ctx.textAlign="right";
    for(const v of [0,top/2,top]) {
      ctx.fillText(String(v),36,y(v)+4);
      ctx.beginPath();
      ctx.moveTo(x(0),y(v));ctx.lineTo(x(n),y(v));ctx.stroke();
    }
    ctx.textAlign="center";
    for(let i=0;i<=n;i+=80)ctx.fillText(i/40+" s",x(i),h-2);
    function trace(points:number[],length:number,color:string,dashed:boolean) {
      ctx.beginPath();
      ctx.strokeStyle=color;
      ctx.lineWidth=2;
      ctx.setLineDash(dashed?[4,3]:[]);
      for(let i=0;i<length;i++)ctx.lineTo(x(i+.5),y(points[i]!));
      ctx.stroke();
    }
    trace(lab,n,"#a45b1c",true);
    trace(model,end,"#125448",false);
    if(i>=0)ctx.fillRect(x(i+.5)-.5,y(top),1,h-28);
    const simulated=i>=0 && i<model.length;
    get("computed").textContent=simulated?Math.round(model[i]!)+" Pa":"— Pa";
    get("measured").textContent=i>=0?lab[i]+" Pa":"— Pa";
  }
}

export class Probes {
  private rows=["Pressure","Spring","Damping","Lay","Tongue","Net"].map(name=>{
    const row=document.createElement("div");
    row.className="force";
    row.innerHTML="<span>"+name+"</span><span class='bar'><i></i></span><output></output>";
    get("forces").append(row);
    return {bar:row.querySelector("i")!,value:row.querySelector("output")!};
  });
  private line=get<HTMLCanvasElement>("line");
  private mouth=get<HTMLCanvasElement>("mouth");
  private hz?:number;

  constructor() {
    this.line.onpointerdown=this.line.onpointermove=e=>{
      if(this.line.dataset.spectrum==="true")
        this.hz=Math.max(0,Math.min(4000,4000*e.offsetX/this.line.clientWidth));
    };
    this.line.onpointerleave=e=>{if(e.pointerType==="mouse")this.hz=undefined;};
  }

  paint(s:Float32Array,p:Geometry,airway:boolean,wave?:Float32Array,plot?:Spectrum) {
    get("breathing").hidden=!airway || !s[AIRWAY+2];
    if(plot)this.spectrum(plot);
    else this.column(s,p,airway,wave);
    this.aperture(s,p);
    get("gap").textContent=measure(Math.max(0,s[2]!)*1e3,3)+" mm";
    get("jet").textContent=measure((s[4]!-s[RAIL]!)*1e6)+" cm³/s";
    get("railRow").hidden=s[RAIL+1]!<0;
    get("railFlow").textContent=measure(s[RAIL]!*1e6)+" cm³/s";
    get("mouthPressure").textContent=measure(s[MOUTH]!/1000,2)+" kPa";
    get("mass").textContent=measure(s[REED_MASS]!*1e6,2)+" mg";
    get("lipRow").hidden=!s[BLADE];
    if(s[BLADE]){
      get("biteAt").textContent="Lip · "+measure(500*(p.lipStart+p.lipEnd),1)+" mm";
      get("lipLoad").textContent=measure(s[LIP]!,2)+" N";
    }
    const forces=[s[6]!,s[7]!,s[8]!,s[9]!,s[10]!];
    forces.push(forces.reduce((a,b)=>a+b,0));
    this.rows.forEach(({bar,value},i)=>{
      const v=1000*forces[i]!;
      const fraction=Math.min(50,Math.abs(v)/10);
      bar.style.left=(v>=0 ? 50 : 50-fraction)+"%";
      bar.style.width=fraction+"%";
      bar.style.backgroundColor=v>0?mint:amber;
      value.textContent=measure(v,1);
      value.style.color=v>0?mint:amber;
    });
  }

  private spectrum({sound,bore}:Spectrum) {
    const {ctx,w,h}=drawOn(this.line);
    for(let i=0;i<=16;i++){
      ctx.fillStyle=i%4?"#bfded81c":"#bfded849";
      ctx.fillRect(w*i/16,0,1,h);
    }
    const trace=(v:Float64Array,step:number,low:number,decades:number,color:string)=>{
      ctx.beginPath();
      for(let j=0;j<v.length;j++){
        const height=Math.log10(Math.max(1,v[j]!/low))/decades;
        ctx.lineTo(w*j*step/4000,h-1-(h-2)*Math.min(1,height));
      }
      ctx.lineWidth=1.6;ctx.strokeStyle=color;ctx.stroke();
      const i=(this.hz??0)/step,k=Math.floor(i);
      return v[k]!+(v[k+1]!-v[k]!)*(i-k);
    };
    const z=bore?trace(bore,3*RATE/32768,1e5,3,mint):undefined;
    const p=trace(sound,RATE/4096,.0001,4,amber);
    let text=bore?"1 kHz per division":"Waiting for a steady fingering";
    if(this.hz!==undefined) {
      ctx.fillStyle="#fff9df";
      ctx.fillRect(w*this.hz/4000,0,1,h);
      text=Math.round(this.hz)+" Hz · "+(1000*p).toFixed(1)+" mPa";
      if(z!==undefined)text+=" · "+(z/1e6).toFixed(2)+" MPa·s/m³";
    }
    get("scale").textContent=text;
  }

  private column(s:Float32Array,p:Geometry,airway:boolean,wave?:Float32Array) {
    const {ctx,w,h}=drawOn(this.line);
    const n=s[AIRWAY+2]!;
    const series=wave??(airway?s.subarray(AIRWAY+47,AIRWAY+47+n):s.subarray(START,START+NODES));
    const nb=airway?s[THROAT+4]!:0;
    const split=nb?w*s[THROAT+3]!/(s[THROAT+3]!+s[THROAT]!):0;
    let peak=series.reduce((a,x)=>Math.max(a,Math.abs(x)),0);
    for(let j=0;j<nb;j++) peak=Math.max(peak,Math.abs(s[LOWER+j]!));
    const range=wave||airway?Math.max(airway?50:.25,2**Math.ceil(Math.log2(peak))):Math.max(2000,Math.ceil(peak/1000)*1000);
    const y=(v:number)=>h*(.5-.45*v/range);
    const load=["Fixed pressure","Open","Raised","High","“Aw”","“Ee”",
      "A short low","A short mid","A short high","B short low","B short mid","B short high",
      "B long low","B long mid","B long high"][s[AIRWAY]!]!;
    const position=get<HTMLSelectElement>("space").value;
    const cm=Math.round(100*Math.hypot(s[POSE]!,s[POSE+1]!));
    const mic=position==="camera"?cm+" cm stand":position==="spot"?"Spot mic":position==="side"?"45 cm side":"50 cm axial";
    get("scale").textContent=wave?"±"+range+" Pa · "+mic:airway?
      load+(s[AIRWAY+1]!<.999?" · changing":"")+(n?" · ±"+range+" Pa":""):"±"+range/1000+" kPa";
    ctx.beginPath();
    for(let i=0;i<5;i++) {ctx.moveTo(0,h*i/4);ctx.lineTo(w,h*i/4);}
    for(let i=0;i<=16;i++) {ctx.moveTo(w*i/16,0);ctx.lineTo(w*i/16,h);}
    ctx.strokeStyle="#bfded81c";ctx.lineWidth=.7;ctx.stroke();
    if(airway) {
      get("left").textContent=nb?"Lungs":n?"Glottis":"";
      get("right").textContent=n===44?"Pocket":n?"Lips":"";
      if(!n) return;
      get("glottalFlow").textContent=measure(s[THROAT+1]!*1e6)+" mm² · "+measure(s[THROAT+2]!*1e6)+" cm³/s";
      const work=1000*(s[MOUTH]!-s[0]!)*(s[4]!+s[5]!);
      get("returnWork").textContent=measure(work,1)+" mW";
      get("returnWork").style.color=work<0?mint:amber;
      if(nb) {
        ctx.fillStyle="#a2c7dd16";ctx.fillRect(0,0,split,h);
        ctx.fillStyle="#e9f9f5a8";ctx.fillRect(split-.5,0,1,h);
        ctx.font="10px system-ui";ctx.fillText("Glottis",split-39,11);
      }
      if(n===44) {
        // The two cells downstream of the reed end in a sealed pocket.
        ctx.fillStyle="#e9f9f5a8";ctx.fillRect(w*(n-2.5)/n,0,1,h);
      }
      for(const sign of [-1,1]) {
        ctx.beginPath();
        for(let j=0;j<n;j++) {
          const radius=Math.sqrt(s[AIRWAY+3+j]!/Math.PI);
          // Common 25 mm radius scale fits the wider pharynx of subject B.
          ctx.lineTo(split+(w-split)*(j+.5)/n,h*(.5+sign*.45*radius/.025));
        }
        ctx.lineWidth=1.2;ctx.strokeStyle="#effffbb5";ctx.stroke();
        ctx.lineTo(w,h/2);ctx.lineTo(split,h/2);ctx.fillStyle="#f5fff319";ctx.fill();
      }
    } else if(!wave) p.holes.forEach(({x},i)=>{
      const lift=s[KEYS+i]!;
      if(lift<=0) return;
      ctx.fillStyle="rgba(237,244,220,"+lift*.32+")";
      ctx.fillRect(w*x/p.length-1,0,2,h);
    });
    const shape=new Path2D();
    for(let i=0;i<nb;i++) shape.lineTo(split*(i+.5)/nb,y(s[LOWER+i]!));
    for(let i=0;i<series.length;i++) {
      const x=airway?split+(w-split)*(i+.5)/n:w*i/(series.length-1);
      shape.lineTo(x,y(series[i]!));
    }
    const fill=new Path2D(shape);
    fill.lineTo(w,h/2);fill.lineTo(0,h/2);fill.closePath();
    for(const sign of [1,-1]){
      ctx.save();ctx.beginPath();ctx.rect(0,h/2,w,-sign*h/2);ctx.clip();
      const color=sign>0?amber:mint;
      ctx.fillStyle=color+"3b";ctx.fill(fill);
      ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke(shape);ctx.restore();
    }
    ctx.fillStyle="#def3e650";ctx.fillRect(0,h/2,w,1);
  }

  private aperture(s:Float32Array,p:Geometry) {
    const {ctx,w,h}=drawOn(this.mouth);
    // Local side view, exaggerated gap. The tip and the arrows use the
    // recorded opening and force signs, including during reverse flow.
    ctx.save();ctx.scale(w/300,h/125);
    const tip=52+Math.max(0,s[2]!)*1000*46;
    const jet=(s[4]!-s[RAIL]!)*1e6;
    ctx.beginPath();
    ctx.moveTo(16,49);ctx.quadraticCurveTo(97,3,290,8);ctx.lineTo(290,24);
    ctx.quadraticCurveTo(106,18,46,52);ctx.lineTo(16,52);ctx.closePath();
    ctx.fillStyle="#37514c";ctx.strokeStyle="#9aafa3";ctx.lineWidth=1.2;ctx.fill();ctx.stroke();
    ctx.beginPath();ctx.moveTo(212,50);ctx.lineTo(290,50);ctx.lineTo(290,67);ctx.lineTo(188,67);ctx.closePath();
    ctx.fillStyle="#37514c";ctx.fill();ctx.stroke();
    const reed=ctx.createLinearGradient(18,0,286,0);
    const colors=p.bladeFinish==="coated"?["#92867b","#554d49","#383636"]:
      p.bladeFinish==="polymer"?["#fff1c3","#e3cda4","#b8956b"]:["#fce1a4","#c7924e","#966533"];
    colors.forEach((color,i)=>reed.addColorStop([0,.7,1][i]!,color));
    // Use the solver's facing, section and bending mode. Magnify the
    // opening and thickness independently to make the thin tip readable.
    const top=(i:number)=>67-15*p.blade[i]!.lay/p.blade[0]!.lay+gapAt(s,p,i)*46000;
    ctx.beginPath();
    for(let i=0;i<=80;i++) ctx.lineTo(15+275*i/80,top(i));
    ctx.strokeStyle="#fff2c7";ctx.stroke();
    for(let i=80;i>=0;i--) ctx.lineTo(15+275*i/80,top(i)+2+4600*p.blade[i]!.thickness[0]!);
    ctx.closePath();ctx.fillStyle=reed;ctx.fill();
    const arrow=(x:number,y:number,dx:number,dy:number,color:string,width:number)=>{
      const len=Math.hypot(dx,dy);if(len<3)return;
      ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(dy,dx));
      ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(len-3,0);ctx.strokeStyle=color;
      ctx.lineWidth=width;ctx.stroke();
      ctx.beginPath();ctx.moveTo(len,0);ctx.lineTo(len-6,-3.5);ctx.lineTo(len-6,3.5);ctx.closePath();
      ctx.fillStyle=color;ctx.fill();ctx.restore();
    };
    if(tip>52.5 && Math.abs(jet)>1) {
      const q=Math.min(1,Math.abs(jet)/220);
      arrow(jet>0 ? 0 : 21+52*q,(tip+52)/2,Math.sign(jet)*(20+51*q),0,mint,1+1.8*q);
      arrow(jet>0 ? 93 : 170,44,Math.sign(jet)*75,-Math.sign(jet)*6,mint,1+1.8*q);
      arrow(jet>0 ? 196 : 266,37,Math.sign(jet)*70,0,mint,1+1.8*q);
    }
    const length=(v:number)=>Math.sign(v)*Math.min(35,110*Math.abs(v));
    const pf=length(s[6]!);
    arrow(53,tip+6+Math.max(0,-pf),0,pf,amber,2.8);
    const sf=length(s[7]!);
    arrow(123,66-Math.max(0,sf),0,sf,mint,2.8);
    if(s[10]!<0) {
      const load=length(s[10]!);
      arrow(24,tip+6-load,0,load,"#ff9986",3);
    }
    if(s[BLADE]) {
      const j=Math.round(1000*(p.lipStart+p.lipEnd));
      const x=15+275*j/80, y=top(j)+4+4600*p.blade[j]!.thickness[0]!;
      const dy=Math.min(31,14*Math.sqrt(Math.abs(s[LIP]!)));
      arrow(x,s[LIP]!>0?y+dy:y,0,-Math.sign(s[LIP]!)*dy,"#ffadbf",3);
    }
    ctx.fillStyle="#d6e5df";
    ctx.font=(w<200?"16":"12")+'px "Inter Variable",sans-serif';
    ctx.fillText("Air",37,19);ctx.fillText("Reed",229,105);
    ctx.fillStyle="#a6beb4";ctx.fillText("Gap enlarged",85,119);
    ctx.restore();
  }
}
