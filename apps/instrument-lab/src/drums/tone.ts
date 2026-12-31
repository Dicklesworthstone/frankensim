// The tones of one stroke, read from its solved pressure.
const RATE=48000;
/** Level [dB, any reference] at each of `hz`, Hann window over everything after the blow itself. */
export type Tone={hz:Float64Array;db:Float64Array;peaks:{hz:number;db:number}[]};

type Contact={x:number;y:number;v:number;frame:number};
type StrokeInput={hit:Contact&{limb:string;others?:Contact[]};load:number|undefined};
/** Compare the launched contact, not the keyboard key or MIDI note. */
export function mismatch(a:StrokeInput,b:StrokeInput,variable:"assembly"|"pedal"="assembly"){
  if(a.load===undefined||b.load===undefined)return "The pressure moved during a stroke.";
  if(variable==="assembly"&&a.load!==b.load)return `The steady pressure changed. The earlier stroke used ${a.load.toFixed(2)} N.`;
  const p=a.hit,q=b.hit;
  if(p.x!==q.x||p.y!==q.y||p.v!==q.v||p.limb!==q.limb||p.others?.length!==q.others?.length||
    p.others?.some((r,i)=>{
      const s=q.others![i]!;
      return r.x!==s.x||r.y!==s.y||r.v!==s.v||r.frame-p.frame!==s.frame-q.frame;
    }))
    return "The two strokes differed. Match the earlier strike to compare.";
  return "";
}

/** Keep two setups per material. Only one of the wire/pedal load,
 * material, either head tension or solver rate may change in a comparison. */
export function compareLoads<T>(past:T[],now:T,read:(t:T)=>number|undefined,gold:(t:T)=>boolean=()=>false,
  tensions:(t:T)=>readonly [number,number]|undefined=()=>undefined,rate:(t:T)=>number|undefined=()=>undefined){
  const load=read(now);
  if(load===undefined)return;
  const a=tensions(now);
  const changes=(t:T)=>{
    const b=tensions(t);
    return Number(gold(t)!==gold(now))+Number(read(t)!==load)+Number(rate(t)!==rate(now))+
      Number(a?.[0]!==b?.[0])+Number(a?.[1]!==b?.[1]);
  };
  const other=past.find(t=>changes(t)===1);
  const same=(t:T)=>gold(t)===gold(now);
  const previous=past.find(t=>same(t)&&changes(t)===1);
  past.splice(0,past.length,now,...past.filter(t=>!same(t)||t===previous));
  return other;
}

/** Compare one change at a time. Keep two tensions, resting hands or
 * listening places per material in ordinary air and the most recent other atmosphere. */
export function compareHeads<T extends {gold:boolean;atmosphere:number|"helium";setting?:number;wholeHand?:boolean;above?:boolean}>(past:T[],now:T){
  const otherGas=(t:T)=>(t.atmosphere===1)!==(now.atmosphere===1);
  const changes=(t:T)=>Number(t.setting!==now.setting)+Number(t.wholeHand!==now.wholeHand)+Number(t.above!==now.above);
  const moved=(t:T)=>t.gold===now.gold&&t.atmosphere===now.atmosphere&&changes(t)===1;
  const before=past.find(t=>changes(t)?moved(t):
    t.gold!==now.gold?t.atmosphere===now.atmosphere:otherGas(t));
  const keep=past.filter(t=>t.gold!==now.gold||otherGas(t));
  const previous=past.find(moved);
  if(previous)keep.unshift(previous);
  past.splice(0,past.length,now,...keep);
  return before;
}

/** Octave centres in the comparison, in Hz. A missing or outlying
 * octave breaks the range, even if higher bands agree again. */
export function matchedBands(bandsDb:Record<string,number>){
  const ranges:[number,number][]=[];
  // Integer keys enumerate in ascending order. The first pair is 63, 125.
  for(const [centre,db] of Object.entries(bandsDb)){
    if(Math.abs(db)>4)continue;
    const hz=Number(centre),last=ranges.at(-1);
    if(last&&hz<=2*last[1])last[1]=hz;
    else ranges.push([hz,hz]);
  }
  return ranges.map(([a,b])=>a===b?String(a):`${a}–${b}`).join(", ")||"—";
}

export function toneOf(pressure:Float32Array,low:number,high:number,count=420,sampleRate=RATE,findPeaks=true):Tone{
  // Means of `every` samples: their nulls lie on the bands that would fold back onto low..high.
  const every=Math.max(1,Math.floor(sampleRate/(8*high))),rate=sampleRate/every;
  const from=Math.min(Math.round(.025*sampleRate),pressure.length>>2),n=Math.floor((pressure.length-from)/every),x=new Float64Array(n);
  for(let i=0;i<n;i++){
    let mean=0;for(let j=0;j<every;j++)mean+=pressure[from+i*every+j]!/every;
    x[i]=mean*(1-Math.cos(2*Math.PI*(i+.5)/n));
  }
  const level=(hz:number)=>{ // one bin of the transform, by recursion
    const w=2*Math.PI*hz/rate,c=2*Math.cos(w);let a=0,b=0;
    for(let i=0;i<n;i++){const s=x[i]!+c*a-b;b=a;a=s;}
    return 10*Math.log10(Math.max(1e-30,a*a+b*b-c*a*b));
  };
  const hz=Float64Array.from({length:count},(_,k)=>low*(high/low)**(k/(count-1))),db=hz.map(level);
  // Cymbals show the spectrum alone. Refining every local maximum in a
  // noisy attack would hold the audio messages up for dozens of scans.
  if(!findPeaks)return{hz,db,peaks:[]};
  let top=-Infinity;for(const v of db)top=Math.max(top,v);
  const found:{hz:number;db:number}[]=[];
  for(let k=1;k<count-1;k++){
    if(db[k]!<db[k-1]!||db[k]!<=db[k+1]!||db[k]!<top-26)continue;
    // Close in on the summit between the neighbours.
    let a=hz[k-1]!,b=hz[k+1]!;
    for(let i=0;i<14;i++){const p=a+(b-a)*.382,q=a+(b-a)*.618;if(level(p)<level(q))a=p;else b=q;}
    found.push({hz:(a+b)/2,db:level((a+b)/2)});
  }
  const peaks=found.sort((a,b)=>b.db-a.db).slice(0,4).sort((a,b)=>a.hz-b.hz);
  return{hz,db,peaks};
}

/** The stroke's spectrum over the one it is compared with, on one scale. */
export function drawTone(canvas:HTMLCanvasElement,tone:Tone,before?:Tone){
  const scale=Math.min(2,devicePixelRatio||1),w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;
  canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  const p=canvas.getContext("2d")!,lo=tone.hz[0]!,hi=tone.hz[tone.hz.length-1]!;
  p.scale(scale,scale);
  let top=-Infinity;for(const t of before?[tone,before]:[tone])for(const v of t.db)top=Math.max(top,v);
  const x=(hz:number)=>w*Math.log(hz/lo)/Math.log(hi/lo),y=(db:number)=>20+(h-36)*Math.min(1,(top-db)/60);
  p.font="11px ui-monospace,monospace";p.textAlign="center";
  for(const f of [50,100,200,500,1000,2000,5000,10000])if(f>lo&&f<hi){
    p.strokeStyle="#253034";p.beginPath();p.moveTo(x(f),14);p.lineTo(x(f),h-15);p.stroke();
    p.fillStyle="#7f8d8e";p.fillText(f<1000?`${f} Hz`:`${f/1000} kHz`,x(f),h-3);
  }
  const line=(t:Tone,c:string,width:number)=>{
    p.strokeStyle=c;p.lineWidth=width;p.beginPath();
    t.hz.forEach((f,k)=>k?p.lineTo(x(f),y(t.db[k]!)):p.moveTo(x(f),y(t.db[k]!)));p.stroke();
  };
  if(before)line(before,"#5c8791",1.2);
  line(tone,"#edc06f",1.8);
  p.fillStyle="#f3ddb0";
  const root=tone.peaks[0]?.hz;let end=-1e9;
  for(const q of tone.peaks){
    const text=q.hz===root?`${q.hz.toFixed(0)} Hz`:(q.hz/root!).toFixed(2),half=p.measureText(text).width/2,at=Math.max(half,Math.min(w-half,x(q.hz)));
    if(at-half<end)continue;
    p.fillText(text,at,y(q.db)-6);end=at+half+6;
  }
}
