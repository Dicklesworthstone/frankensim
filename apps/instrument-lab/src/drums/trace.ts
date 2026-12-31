// One solved take as the page receives it: sound per piece, and the motion of every struck
// surface as its own shapes with their amplitudes. Everything is in SI; nothing here is animated.
import {RINGS,SPOKES,type Piece} from "./set";
import {factors,type Meridians,type Wave} from "./air";
import {toneOf} from "./tone";

export const RATE=48000;
/** Which part of the player struck: the score says, the page draws it. */
export type Limb="left"|"right"|"thumb"|"foot";
export type Stroke={t:number;piece:Piece;x:number;y:number;v:number;limb:Limb;n:number;peak_n:number;contact_ms:number;impulse_ns:number;
  /** Only when the stick is laid across the hoop: how far its shaft is from the hoop when the tip lands [m]. */
  rim?:number};
export type Push={t:number;piece:Piece;n:number;ramp:number};
type Block="shapes"|"motion"|"close"|"touch"|"slow"|"airShapes"|"airMotion"|"airClose"|"meridian";
type Header={
  piece:Piece;surfaces:string[];points:number;inner_m:number;radius_m:number;rank:number;pictures:number;strokes:number;
  /** Resting contact from this take's vessel card, in metres [x, y, radius]. */
  pad_m?:[number,number,number];
  stick_kg:number;motion_error:number;at:Record<Block,[byte:number,values:number,columns:number,order:number]>;scale:Record<Block,number[]>;
  /** One stereo file for each place the take is heard from. */
  view:string;view_sha256:string;audio:string[];audio_sha256:string[];peak_pa:number[];
  /** The enclosed air: its standing waves (the first is the uniform pressure) and their loudest moment. Under a wall
   *  that tapers or curves each wave is a table on the half section, `meridian_points` each way. */
  air:{waves:Wave[];rank:number;peak_rms_pa:number;meridian_points?:number};
};
export type Meta={
  schema:string;id:string;title:string;gold:boolean;samples:number;rate:number;places:string[];full_scale_pa:number[];peak_pa:number;
  take_sha256:string;rings:number;spokes:number;picture_frames:number;close_up_frames:number;touch_frames:number;
  pieces:Header[];strokes:Stroke[];forces:Push[];envelope:number[];
};
export const clamp=(x:number,a:number,b:number)=>Math.max(a,Math.min(b,x));

/** A file as it arrives. A line can die without a word, and the browser then waits for minutes. After this long without a
 * byte the request is given up, so that it can be made again. The files share one line, and on a slow one some wait their
 * turn, so a byte of any file counts for all. */
const QUIET_MS=20000;
let latest=0;
export async function watched(url:string,init:RequestInit={},quiet=()=>{}):Promise<Response>{
  const stop=new AbortController();
  let timer:ReturnType<typeof setTimeout>|undefined;
  const alive=()=>{latest=performance.now();};
  const look=()=>{
    const left=latest+QUIET_MS-performance.now();
    if(left>0)timer=setTimeout(look,left);else{quiet();stop.abort();}
  };
  alive();timer=setTimeout(look,QUIET_MS);
  try{
    const r=await fetch(url,{...init,signal:stop.signal});
    if(!r.ok||!r.body){clearTimeout(timer);return r;}
    alive();
    return new Response(r.body.pipeThrough(new TransformStream<Uint8Array<ArrayBuffer>,Uint8Array<ArrayBuffer>>({
      transform(bytes,on){alive();on.enqueue(bytes);},flush(){clearTimeout(timer);}})),{status:r.status,headers:r.headers});
  }catch(e){clearTimeout(timer);throw e;}
}
/** The whole file, asked for up to three times.
 * A different performance of the same length can have the same clock and mesh, so the packer's digest is checked before
 * anything is played or drawn. */
async function whole(url:string,digest?:string){
  const name=url.split("/").pop();
  if(digest!==undefined&&!/^[a-f0-9]{64}$/.test(digest))throw Error(`Missing take digest for ${name}.`);
  let why="";
  for(let go=0;go<3;go++){
    if(go)await new Promise(done=>setTimeout(done,1500*go));
    try{
      const r=await watched(url,go?{cache:"reload"}:{});
      if(!r.ok){why=`the server answered ${r.status}`;if(r.status===404)break;continue;}
      const data=await r.arrayBuffer();
      if(digest===undefined)return data;
      const sum=[...new Uint8Array(await crypto.subtle.digest("SHA-256",data))].map(b=>b.toString(16).padStart(2,"0")).join("");
      if(sum===digest)return data;
      why="it belongs to another take";
    }catch{why="the connection broke off";}
  }
  throw Error(`Could not load ${name}: ${why}.`);
}

/** Undo the packer's coding: each block holds the `order`th differences down its columns, column after column, folded
 * to unsigned, all high bytes before all low ones. The sums wrap as the differences did: every count comes back exactly. */
function decode(coded:Uint8Array,at:Header["at"]){
  const out=new Int16Array(coded.length/2),sums=new Int32Array(3);
  for(const [from,values,columns,order] of Object.values(at)){
    const rows=values/columns;
    for(let c=0,i=from;c<columns;c++){
      sums.fill(0);
      for(let r=0,o=from/2+c;r<rows;r++,o+=columns,i++){
        const folded=coded[i]!<<8|coded[i+values]!;
        let x=(folded>>>1)^-(folded&1);
        for(let k=0;k<order;k++)x=sums[k]=(sums[k]!+x)|0;
        out[o]=x;
      }
    }
  }
  return out;
}

/** One angular Fourier order on each ring. Retaining both quadratures
 * leaves the nodal diameters free to turn. Radial motion is unrestricted. */
export const patterns=["Concentric rings","Two lobes","Four lobes","Six lobes"].map((name,order)=>{
  const phase=(i:number)=>order*2*Math.PI*i/SPOKES,norm=(order?2:1)/SPOKES;
  const cos=Float64Array.from({length:SPOKES},(_,i)=>Math.cos(phase(i)));
  const sin=Float64Array.from({length:SPOKES},(_,i)=>Math.sin(phase(i)));
  function isolate(field:Float32Array){
    for(let j=0;j<RINGS*SPOKES;j+=SPOKES){
      let x=0,y=0;
      for(let i=0;i<SPOKES;i++){x+=field[j+i]!*cos[i]!;y+=field[j+i]!*sin[i]!;}
      for(let i=0;i<SPOKES;i++)field[j+i]=norm*(x*cos[i]!+y*sin[i]!);
    }
    if(order&&field.length>RINGS*SPOKES)field[RINGS*SPOKES]=0;
  }
  return {name,order,isolate};
});
type Pattern=typeof patterns[number];

/** Strongest line in this pattern along the radius of the strike.
 * Project the stored basis once instead of reconstructing 250 surfaces.
 * The polar area element contributes the extra power of radius. */
export function patternPeak(m:Motion,stroke:Stroke,{order}:Pattern){
  const {rank,points,scale,surfaces,pictures}=m.head,rate=RATE/m.meta.picture_frames;
  const first=Math.ceil(Math.round(stroke.t*RATE)/m.meta.picture_frames);
  const n=Math.min(Math.round(.25*rate),pictures-first);
  if(n<.1*rate)return;
  const angle=Math.atan2(stroke.y,stroke.x),weights=new Float64Array(RINGS*SPOKES);
  for(let j=0;j<RINGS;j++)for(let i=0;i<SPOKES;i++){
    weights[j*SPOKES+i]=((j+1)/RINGS)**(order+1)*Math.cos(order*(2*Math.PI*i/SPOKES-angle));
  }
  const project=new Float64Array(rank);
  for(let k=0;k<rank;k++){
    let sum=0;
    const offset=k*points*surfaces.length;
    for(let j=0;j<weights.length;j++)sum+=weights[j]!*m.shapes[offset+j]!;
    project[k]=sum*scale.shapes[k]!*scale.motion[k]!/weights.length;
  }
  const signal=Float32Array.from({length:n},(_,j)=>project.reduce((s,q,k)=>s+q*m.motion[(first+j)*rank+k]!,0));
  return toneOf(signal,40,.4*rate,360,rate).peaks.sort((a,b)=>b.db-a.db)[0]?.hz;
}

/** Everything drawn for one piece. Reading a moment allocates nothing. */
export class Motion{
  readonly shapes:Int16Array;readonly motion:Int16Array;readonly close:Int16Array;readonly touch:Int16Array;readonly slow:Int16Array;
  private readonly crest:Float64Array;
  private readonly airShapes:Int16Array;private readonly airMotion:Int16Array;private readonly airClose:Int16Array;
  private readonly waves:Float64Array;
  /** The waves of a wall that tapers or curves on its half section; none for a straight wall. */
  readonly meridians?:Meridians;
  private readonly a:Float64Array;
  private readonly out:Float32Array[];
  private readonly struckFirst:Float32Array[];
  readonly starts:number[];
  /** Fingers can share one approach and one force trace. Keep each
   * landing sample addressable for the score and the surface close-up. */
  readonly gestures:{first:Stroke;second?:Stroke;third?:Stroke}[];
  private readonly peaks:number[];
  /** Largest surface speed between two pictures of the take [m/s]: one colour scale per piece, for the whole set. */
  readonly fastest:number;
  constructor(readonly head:Header,data:Int16Array,readonly meta:Meta,readonly strokes:Stroke[]){
    const part=(k:Block)=>data.subarray(head.at[k][0]/2,head.at[k][0]/2+head.at[k][1]);
    this.shapes=part("shapes");this.motion=part("motion");this.close=part("close");this.touch=part("touch");this.slow=part("slow");
    this.airShapes=part("airShapes");this.airMotion=part("airMotion");this.airClose=part("airClose");
    this.waves=new Float64Array(head.air.waves.length);
    if(this.shapes.length!==head.rank*head.points*head.surfaces.length||this.motion.length!==head.pictures*head.rank)
      throw Error(`${head.piece}: the view data does not match its header.`);
    if(head.air.meridian_points)this.meridians={points:head.air.meridian_points,values:part("meridian"),scale:head.scale.meridian};
    // Every wave at the middle of the struck surface: with a nodal diameter it is zero there.
    const middle=head.air.waves.map((wave,i)=>factors(wave,i,[0],[0],this.meridians)[0]!);
    this.crest=Float64Array.from({length:head.air.rank},(_,k)=>middle.reduce(
      (s,f,i)=>s+f*this.airShapes[k*this.waves.length+i]!*head.scale.airShapes[k]!,0));
    this.a=new Float64Array(head.rank);
    this.out=head.surfaces.map(()=>new Float32Array(head.points));
    // Both shells have upward displacement. Packs sorted by facing can
    // put the bottom first on that tie. The stick always meets the top.
    this.struckFirst=head.piece==="hihat"&&head.surfaces.length===2&&/\btop\b/i.test(head.surfaces[1]!)
      ?[this.out[1]!,this.out[0]!]:this.out;
    this.starts=strokes.map(s=>Math.round(s.t*RATE));
    this.gestures=strokes.map(first=>({first}));
    // The fingers of a single stroke can land in any order. Measure the
    // whole group from the first arrival so adjacent strokes cannot chain.
    if(/^bongo/.test(head.piece))for(let i=0;i<strokes.length;i++){
      const first=strokes[i]!;
      if(first.limb!=="left"&&first.limb!=="right")continue;
      const follows=(j:number)=>strokes[j]?.limb===first.limb&&this.starts[j]!>=this.starts[i]!&&
        this.starts[j]!-this.starts[i]!<Math.min(.006*RATE,meta.touch_frames);
      if(!follows(i+1))continue;
      const second=strokes[i+1]!;
      if(follows(i+2)){
        this.gestures[i]=this.gestures[i+1]=this.gestures[i+2]={first,second,third:strokes[i+2]!};
        i+=2;
      }else{
        this.gestures[i]=this.gestures[i+1]={first,second};
        i++;
      }
    }
    this.peaks=strokes.map((_,stroke)=>{
      const n=meta.touch_frames,base=2*stroke*n;
      let peak=0;
      for(let i=1;i<n;i++)if(this.touch[base+2*i]!>this.touch[base+2*peak]!)peak=i;
      return peak;
    });
    let most=0;
    for(let i=1;i<head.pictures;i++)most=Math.max(most,this.speedAt(i));
    this.fastest=most||1;
  }
  /** The last stroke on this piece at or before a sample, or -1. */
  last(sample:number){
    let a=0,b=this.starts.length;
    while(a<b){const m=(a+b)>>1;if(this.starts[m]!<=sample)a=m+1;else b=m;}
    return a-1;
  }
  /** At every picture, twice the mean square root of the pressure inside and half the largest surface speed [Pa, m/s]. */
  private levels?:{air:Float32Array;speed:Float32Array};
  private readonly loudest=new Map<number,[air:number,speed:number]>();
  /** Where the colours of a view of this drum end [Pa, m/s]. They follow the sound as it dies, but at two thirds of its
   *  rate in decibels: that far from the loudest moment since the stroke towards the loudest near this one. A pattern can
   *  be read long after the blow, and a stroke still flares and fades. */
  ends(sample:number):[air:number,speed:number]{
    const {pictures,air:{rank},scale}=this.head,wide=this.meta.picture_frames;
    // The stored shapes are orthonormal: the sum of their squares is the mean square over the volume.
    this.levels??={speed:Float32Array.from({length:pictures},(_,i)=>i?this.speedAt(i)/2:0),air:Float32Array.from({length:pictures},(_,i)=>{
      let e=0;
      for(let k=0;k<rank;k++)e+=(this.airMotion[i*rank+k]!*scale.airMotion[k]!)**2;
      return 2*Math.sqrt(e);
    })};
    const {air,speed}=this.levels,stroke=this.last(sample);
    const from=stroke<0?0:Math.floor(this.starts[stroke]!/wide),until=stroke<0?pictures:Math.min(pictures,Math.ceil((this.starts[stroke+1]??Infinity)/wide));
    let most=this.loudest.get(stroke);
    if(!most){
      most=[0,0];
      for(let i=from;i<until;i++){most[0]=Math.max(most[0],air[i]!);most[1]=Math.max(most[1],speed[i]!);}
      this.loudest.set(stroke,most);
    }
    // 20 ms each way, less and less towards both ends, and never into the next stroke.
    const at=sample/wide,reach=20;
    let nowAir=0,nowSpeed=0;
    for(let i=Math.max(0,Math.ceil(at-reach));i<Math.min(until,at+reach);i++){
      const weight=Math.cos(Math.PI/2*(i-at)/reach);
      nowAir=Math.max(nowAir,weight*air[i]!);nowSpeed=Math.max(nowSpeed,weight*speed[i]!);
    }
    // 60 dB under the loudest moment nothing is left to see but the steps in which the motion is stored.
    return[Math.cbrt(most[0]*Math.max(nowAir,most[0]/1000)**2),Math.cbrt(most[1]*Math.max(nowSpeed,most[1]/1000)**2)];
  }
  /** Largest surface speed between a picture and the one before it [m/s]. */
  private speedAt(i:number){
    const {rank,scale}=this.head;
    let e=0;
    for(let k=0;k<rank;k++){
      const d=(this.motion[i*rank+k]!-this.motion[(i-1)*rank+k]!)*scale.motion[k]!*32767*scale.shapes[k]!;
      e+=d*d;
    }
    return Math.sqrt(e)*RATE/this.meta.picture_frames;
  }
  /** Amplitude of a shape at a sample: every sample just after a stroke, else between two pictures. */
  private amplitude(k:number,sample:number,stroke:number){
    return this.between(this.motion,this.close,this.head.scale.motion,this.head.scale.close,this.head.rank,k,sample,stroke);
  }
  private between(motion:Int16Array,close:Int16Array,wide:number[],near:number[],n:number,k:number,sample:number,stroke:number){
    const since=stroke<0?Infinity:sample-this.starts[stroke]!;
    if(since<this.meta.close_up_frames-1){
      const i=Math.floor(since),f=since-i,o=(stroke*this.meta.close_up_frames+i)*n+k;
      return (close[o]!*(1-f)+close[o+n]!*f)*near[k]!;
    }
    const at=clamp(sample/this.meta.picture_frames,0,this.head.pictures-1.001),i=Math.floor(at),f=at-i;
    return (motion[i*n+k]!*(1-f)+motion[(i+1)*n+k]!*f)*wide[k]!;
  }
  /** Pressure amplitude [Pa] of every standing wave of the enclosed air at a sample. */
  air(sample:number){
    const {air:{rank},scale}=this.head,n=this.waves.length,stroke=this.last(sample);
    this.waves.fill(0);
    for(let k=0;k<rank;k++){
      const f=this.between(this.airMotion,this.airClose,scale.airMotion,scale.airClose,rank,k,sample,stroke)*scale.airShapes[k]!;
      if(f)for(let i=0;i<n;i++)this.waves[i]=this.waves[i]!+f*this.airShapes[k*n+i]!;
    }
    return this.waves;
  }
  /** Pressure [Pa] of the enclosed air under the middle of the struck surface. */
  under(sample:number){
    const {air:{rank},scale}=this.head,stroke=this.last(sample);
    let p=0;
    for(let k=0;k<rank;k++)p+=this.between(this.airMotion,this.airClose,scale.airMotion,scale.airClose,rank,k,sample,stroke)*this.crest[k]!;
    return p;
  }
  /** Mean amplitude over 60 ms: how a hand, a pedal or the wires hold the surface. */
  private held(k:number,sample:number){
    // Slide the window continuously. A whole-picture step here would
    // appear as a spike in the velocity of an isolated shape.
    const n=this.head.rank,at=sample/this.meta.picture_frames,c=Math.floor(at),f=at-c;
    const lo=Math.max(0,c-30),hi=Math.min(this.head.pictures-1,c+31);
    let s=0,w=0;
    for(let i=lo;i<=hi;i++){
      const weight=i===c-30?1-f:i===c+31?f:1;
      s+=weight*this.motion[i*n+k]!;w+=weight;
    }
    return w?s/w*this.head.scale.motion[k]!:0;
  }
  private sum(){
    const {rank,points,scale}=this.head;
    this.out.forEach((o,s)=>{
      o.fill(0);
      for(let k=0;k<rank;k++){
        const f=this.a[k]!*scale.shapes[k]!;
        if(!f)continue;
        const at=(k*this.out.length+s)*points;
        for(let i=0;i<points;i++)o[i]=o[i]!+f*this.shapes[at+i]!;
      }
    });
    return this.struckFirst;
  }
  /** Displacement [m] per surface, the vibration enlarged `gain` times about the held position. */
  displacement(sample:number,gain=1,only=-1){
    const stroke=this.last(sample);
    for(let k=0;k<this.head.rank;k++){
      const a=this.amplitude(k,sample,stroke),h=this.held(k,sample);
      this.a[k]=only<0?h+(a-h)*gain:k===only?(a-h)*gain:0;
    }
    return this.sum();
  }
  /** Velocity [m/s] per surface, from the same amplitudes. */
  velocity(sample:number,only=-1){
    const stroke=this.last(sample),since=stroke<0?Infinity:sample-this.starts[stroke]!;
    const step=since<this.meta.close_up_frames-2?1:this.meta.picture_frames;
    const b=Math.min(this.meta.samples-1,sample+step/2),a=Math.max(0,b-step),before=this.last(a),after=this.last(b);
    for(let k=0;k<this.head.rank;k++){
      if(only>=0&&only!==k){this.a[k]=0;continue;}
      const shift=only<0?0:this.held(k,b)-this.held(k,a);
      this.a[k]=(this.amplitude(k,b,after)-this.amplitude(k,a,before)-shift)*RATE/(b-a);
    }
    return this.sum();
  }
  /** One of the take's own shapes alone, its largest point at 1. */
  shape(k:number){
    this.a.fill(0);this.a[k]=1/(32767*this.head.scale.shapes[k]!);
    return this.sum();
  }
  /** Share of the vibration each shape carries in the quarter second after a moment. */
  shares(sample:number){
    const n=this.head.rank,c=Math.floor(sample/this.meta.picture_frames),e=new Float64Array(n);
    let all=0;
    for(let i=c;i<Math.min(c+250,this.head.pictures-1);i++)for(let k=0;k<n;k++){
      const d=(this.motion[(i+1)*n+k]!-this.motion[i*n+k]!)*this.head.scale.motion[k]!;
      e[k]=e[k]!+d*d;all+=d*d;
    }
    return all?e.map(x=>x/all):e;
  }
  /** Largest striker force [N] and newest tip position [m above the resting
   * surface]. Concurrent fingers do not have separate force channels. */
  contact(stroke:number,after:number){
    const n=this.meta.touch_frames;
    if(stroke<0||after<0||after>=n)return null;
    const i=2*(stroke*n+Math.floor(after)),s=this.head.scale.touch;
    return{force:this.touch[i]!*s[0]!,at:this.touch[i+1]!*s[1]!};
  }
  /** First sample attaining this strike's highest recorded tip force. */
  peakFrame(stroke:number){return this.starts[stroke]!+this.peaks[stroke]!;}
  /** Read the graph's exact ordinate instead of rounding an already rounded score value again. */
  peakForce(stroke:number){return this.contact(stroke,this.peaks[stroke]!)!.force;}
  /** Overlapping 15 ms recordings share one maximum-force channel.
   * Follow it from the first landing whichever finger is selected. */
  impact(stroke:number,sample:number){
    const gesture=this.gestures[stroke]!,{first}=gesture,start=this.starts[first.n]!;
    const force=this.contact(first.n,sample-start)?.force??0;
    return{...gesture,start,force,peak:this.peakForce(first.n),peakFrame:this.peakFrame(first.n)};
  }
  /** 1 kHz readings: 0 inner contact force [N], 1 cavity pressure [Pa], 2 to 6 energies [J], stored as their roots. */
  private slowly(i:number,column:number){const x=this.slow[i*7+column]!*this.head.scale.slow[column]!;return column<2?x:x*x;}
  reading(column:number,sample:number){return this.slowly(clamp(Math.floor(sample/this.meta.picture_frames),0,this.head.pictures-1),column);}
  column(column:number,from:number,out:Float32Array){
    for(let i=0;i<out.length;i++){
      const j=from+i;
      out[i]=j<0||j>=this.head.pictures?0:this.slowly(j,column);
    }
    return out;
  }
}

export type Sounds=Map<Piece,AudioBuffer>;
export type Take={meta:Meta;motions:Map<Piece,Motion>;
  /** Settles when `motions` is complete. The sound can be played before that. */
  moves:Promise<unknown>;
  /** The pieces as they are heard from one of the take's places, fetched when that place is first taken. */
  hear(place:number):Promise<Sounds>};
/** Load a take with its sound at one place. A feature lasts at most three quarters of a minute, so nothing is paged.
 * The sound's files come first, and the take is returned once they are decoded; `moves` tells when the motion is there too.
 * `output` is asked for when the first sound has arrived: opening the device can hold the page for a second, which the other
 * files spend on their way. `asked` is called once the sound's files have been requested. */
export async function load(base:string,output:()=>BaseAudioContext,place:number,progress:(done:number,all:number)=>void,asked=()=>{}):Promise<Take>{
  const meta=JSON.parse(new TextDecoder().decode(await whole(base+"take.json"))) as Meta;
  if(meta.schema!=="frankensim.drum-take.v3"||meta.rate!==RATE||meta.rings!==RINGS||meta.spokes!==SPOKES)
    throw Error("This take was made for another version of the page.");
  const motions=new Map<Piece,Motion>(),heard=new Map<number,Promise<Sounds>>();
  let done=0;
  const step=()=>{if(done<2*meta.pieces.length)progress(++done,2*meta.pieces.length);};
  const bytes:Promise<unknown>[]=[];
  const sound=async(head:Header,k:number):Promise<[Piece,AudioBuffer]>=>{
    const coming=whole(base+head.audio[k]!,head.audio_sha256[k]!);
    if(!motions.size)bytes.push(coming);
    const packed=await coming;
    const b=await output().decodeAudioData(packed);
    if(b.sampleRate!==RATE||b.length!==meta.samples)throw Error(`${head.piece}: sound and motion have different clocks.`);
    step();return[head.piece,b];
  };
  const hear=(k:number)=>{
    let wait=heard.get(k);
    if(!wait){
      wait=Promise.all(meta.pieces.map(head=>sound(head,k))).then(list=>new Map(list));
      // Each stereo seat can cost tens of MB of PCM. Playback retains
      // its current buffers while the requested seat is being decoded.
      heard.clear();heard.set(k,wait);wait.catch(()=>{if(heard.get(k)===wait)heard.delete(k);});
    }
    return wait;
  };
  const sounds=hear(Math.min(place,meta.places.length-1));
  // On a slow line the two would share it, and Play would wait for bytes that nobody hears.
  const moves=Promise.all(bytes).then(()=>Promise.all(meta.pieces.map(async head=>{
    const packed=new Response(await whole(base+head.view,head.view_sha256)).body!.pipeThrough(new DecompressionStream("gzip"));
    const data=decode(new Uint8Array(await new Response(packed).arrayBuffer()),head.at);
    motions.set(head.piece,new Motion(head,data,meta,meta.strokes.filter(s=>s.piece===head.piece)));step();
  })));
  moves.catch(()=>{}); // told to whoever waits for it
  asked();
  await sounds;
  return{meta,motions,moves,hear};
}
