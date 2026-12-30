// One solved take as tools/trumpet-pack.py wrote it: moving pages (the player's controls and one whole vibration of the air every
// 40 ms) and sample pages (the lips at every frame). Every file is named with its digest in index.json and checked on arrival.
export type Note=readonly[start:number,end:number,name:string,how:string];
const NAMES=["C","D♭","D","E♭","E","F","G♭","G","A♭","A","B♭","B"];
/** The name of a key as MIDI counts them: 70 is B♭4. */
export const nameOf=(key:number)=>NAMES[key%12]!+(Math.floor(key/12)-1);
/** The frequency of a note by that name, at A4 = 440 Hz. */
export const written=(name:string)=>440*2**((NAMES.indexOf(name.slice(0,-1))+12*Number(name.slice(-1))-57)/12);
/** The phrases of the piece. Each begins and ends where nothing sounds, so that a phrase that repeats cuts no note. */
export const PHRASES=[
  {at:.78,end:7.72,name:"Opening call"},{at:7.74,end:12.77,name:"First trill"},{at:12.78,end:19.36,name:"Down to the low F"},{at:19.38,end:28.95,name:"Trill and close"},
  {at:40.6,end:51,name:"Climb to the high G"},{at:51.05,end:55.2,name:"Call again"},{at:55.21,end:61.14,name:"Running notes"},{at:61.16,end:65.68,name:"Slur up to F"},
  {at:65.72,end:69.62,name:"Trill returns"},{at:69.66,end:80.55,name:"Last trill and close"},
];
export type Take={
  /** `reach`: the largest pressure a place ever has, as a part of the largest anywhere. Its stored bytes are parts of that. */
  id:string;seconds:number;rate:number;places:[string,number][];reach:number[];step:number;phases:number;
  moving:{seconds:number;control:number;pages:string[]};
  sample:{seconds:number;fields:[string,string][];scale:number[];pages:string[]};
  body:{step:number;columns:[string,string][];scale:number[];page:string};
  bell:Bell;
  score:Note[];scoreHash:string;audio:Record<string,string>;
};
/** The bell as an elastic shell: places counted in mm back from the rim, and how each mode moves them, along the axis and outwards,
 *  for one unit of the rim's travel along the axis. */
export type Bell={metal:string;grams:number;wall_mm:number;young_GPa:number;density:number;from_rim:number[];braces:number[];
  modes:{hz:number;q:number;along:number[];out:number[]}[]};
/** Columns of the player's body. Six for each finger follow from `finger`, in the order pad place, piston, pad force, flexor, extensor, curl. */
export const BODY={left:0,right:1,recoil:2,muscle:3,descent:4,out:5,in:6,jaw:7,blade:8,press:9,corners:10,finger:11} as const;
/** Order of the quantities stored at the lips. */
export const TIP={mouth:0,cup:1,out:2,gap:3,jet:4,bell:5} as const;
/** Order of the player's controls. */
export const DRIVE={lungs:0,throat:1,tongue:2,mass:3,stiffness:4,restOut:5,restGap:6,p1:9,p2:8,p3:7} as const;
const DRIVES=11;

export type Vibration={
  /** First opening of the lips in this vibration and its length, in frames. */
  start:number;period:number;
  /** Largest pressure (Pa) anywhere in the tube during the vibration. */
  peak:number;
  air(phase:number,place:number):number;
  tip(phase:number,field:number):number;
  /** How far one mode of the bell moves the rim along the axis, µm. */
  bell(phase:number,mode:number):number;
};

/** The server holds another build than the page that runs. Only opening the page again helps. */
export class Outdated extends Error{}
export async function bytes(url:string,sha?:string,signal?:AbortSignal):Promise<ArrayBuffer>{
  const r=await fetch(url,{signal}).catch(e=>{throw signal?.aborted?e:Error("No connection to the server",{cause:e});});
  if(!r.ok)throw Error("Missing "+url);
  const b=await r.arrayBuffer();
  if(sha){
    const got=[...new Uint8Array(await crypto.subtle.digest("SHA-256",b))].map(x=>x.toString(16).padStart(2,"0")).join("");
    if(got!==sha)throw new Outdated("The page has changed since it was opened",{cause:url});
  }
  return b;
}
async function opened(b:ArrayBuffer):Promise<ArrayBuffer>{
  // A server may already have unpacked it.
  const m=new Uint8Array(b,0,2);
  if(m[0]!==0x1f||m[1]!==0x8b)return b;
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

type Moving={count:number;head:Float32Array;controls:Float32Array;air:Int8Array;tip:Int8Array};
/** ms until a page that did not come is asked for again. The views ask with every picture. */
export const REST=2000;
/** Pages near the one last asked for, fetched once each; the farthest one goes when the shelf is full. */
class Shelf<T>{
  private kept=new Map<number,T>();private running=new Map<number,Promise<T>>();private rests=new Map<number,number>();private near=0;
  readonly size:number;readonly count:number;private make:(i:number)=>Promise<T>;private changed:()=>void;
  constructor(size:number,count:number,make:(i:number)=>Promise<T>,changed:()=>void){this.size=size;this.count=count;this.make=make;this.changed=changed;}
  get(i:number){return this.kept.get(i);}
  want(i:number):Promise<T>|undefined{
    if(i<0||i>=this.count)return;
    this.near=i;
    const have=this.kept.get(i);if(have)return Promise.resolve(have);
    let p=this.running.get(i);
    if(!p){
      if(performance.now()<(this.rests.get(i)??0))return;
      p=this.make(i).then(x=>{
        this.kept.set(i,x);this.rests.delete(i);
        if(this.kept.size>this.size){
          // Measured from where the cursor is now: a page asked for before a jump may come after it.
          const far=[...this.kept.keys()].sort((a,b)=>Math.abs(b-this.near)-Math.abs(a-this.near))[0]!;this.kept.delete(far);
        }
        this.changed();return x;
      }).catch(e=>{this.rests.set(i,performance.now()+REST);throw e;}).finally(()=>this.running.delete(i));
      this.running.set(i,p);
    }
    return p;
  }
}

/** What the views ask of a solved piece, and of live playing (liveTake.ts). */
export type Source=Pick<Pages,"take"|"revision"|"want"|"wantBody"|"controls"|"vibration"|"history"|"body"|"bodyTrace"|"bodyEdge">;

export class Pages{
  revision=0;
  readonly base:string;readonly take:Take;
  private moving:Shelf<Moving>;private samples:Shelf<Int16Array[]>;
  /** `failed` hears of a page that did not come, `came` of every page that did. */
  constructor(base:string,take:Take,failed:(e:unknown)=>void,came=()=>{}){
    this.base=base;this.take=take;
    const changed=()=>{this.revision++;came();},n=take.places.length,w=4+take.sample.fields.length+take.bell.modes.length;
    this.moving=new Shelf(9,take.moving.pages.length,async i=>{
      const b=await opened(await bytes(`${base}m${i}.gz`,take.moving.pages[i]));
      const [count,turns]=new Uint32Array(b,0,2) as unknown as [number,number];
      let at=8;const head=new Float32Array(b,at,count*w);at+=head.byteLength;
      const controls=new Float32Array(b,at,turns*DRIVES);at+=controls.byteLength;
      const air=new Int8Array(b,at,count*take.phases*n);at+=air.byteLength;
      const tip=new Int8Array(b,at,count*take.phases*(w-4));
      if(at+tip.byteLength!==b.byteLength)throw Error("A page of the take is incomplete");
      return{count,head,controls,air,tip};
    },changed);
    this.samples=new Shelf(5,take.sample.pages.length,async i=>{
      const b=await opened(await bytes(`${base}s${i}.gz`,take.sample.pages[i])),f=take.sample.fields.length,len=b.byteLength/2/f;
      return take.sample.fields.map((_,k)=>{
        const q=new Int16Array(b,2*k*len,len);
        for(let j=1;j<len;j++)q[j]=q[j]!+q[j-1]!;
        return q;
      });
    },changed);
    this.fail=failed;this.came=changed;
  }
  private fail:(e:unknown)=>void;private came:()=>void;
  private limbs?:Int16Array[];private asked=false;private rests=0;
  /** Fetch the player's body, one page for the whole piece. */
  wantBody(){
    if(this.asked||performance.now()<this.rests)return;this.asked=true;
    const {page,columns}=this.take.body;
    void bytes(`${this.base}body.gz`,page).then(opened).then(b=>{
      const n=b.byteLength/2/columns.length;
      this.limbs=columns.map((_,k)=>{const q=new Int16Array(b,2*k*n,n);for(let j=1;j<n;j++)q[j]=q[j]!+q[j-1]!;return q;});
      this.came();
    }).catch(e=>{this.asked=false;this.rests=performance.now()+REST;this.fail(e);});
  }
  /** The player's body at a frame, joined linearly. */
  body(frame:number,out=new Float32Array(this.take.body.columns.length)){
    if(!this.limbs)return;
    const {step,scale}=this.take.body,n=this.limbs[0]!.length,x=Math.max(0,Math.min(n-1,frame/this.take.rate/step)),a=Math.min(n-2,Math.floor(x)),u=x-a;
    this.limbs.forEach((q,k)=>{out[k]=scale[k]!*(q[a]!*(1-u)+q[a+1]!*u);});
    return out;
  }
  /** One column of the body from `from` to `to` seconds. Outside the piece it keeps its first and last value. */
  bodyTrace(k:number,from:number,to:number,count=240){
    if(!this.limbs)return;
    const {step,scale}=this.take.body,q=this.limbs[k]!,last=q.length-1;
    return Float32Array.from({length:count},(_,i)=>{
      const x=Math.max(0,Math.min(last,(from+(to-from)*i/(count-1))/step)),a=Math.min(last-1,Math.floor(x)),u=x-a;
      return scale[k]!*(q[a]!*(1-u)+q[a+1]!*u);
    });
  }
  /** Next time (s) after `from` where a column rises through `level`. */
  bodyEdge(k:number,level:number,from:number){
    const {step,scale}=this.take.body,q=this.limbs?.[k];if(!q)return;
    for(let i=Math.max(1,Math.ceil(from/step)+1);i<q.length;i++)if(scale[k]!*q[i]!>=level&&scale[k]!*q[i-1]!<level)return i*step;
    return;
  }
  /** Ask for what the cursor needs. Sample pages are only fetched when asked for. */
  want(frame:number,fine:boolean){
    const t=frame/this.take.rate,m=Math.floor(t/this.take.moving.seconds);
    for(const i of [m,m+1])this.moving.want(i)?.catch(this.fail);
    if(fine){const s=Math.floor(t/this.take.sample.seconds);for(const i of [s,s+1,s-1])this.samples.want(i)?.catch(this.fail);}
  }
  sample(i:number){return this.samples.want(i);}
  /** The player's controls at a frame, joined linearly. */
  controls(frame:number,out=new Float32Array(DRIVES)){
    const {seconds,control}=this.take.moving,t=frame/this.take.rate,i=Math.floor(t/seconds),p=this.moving.get(i);
    if(!p)return;
    const x=(t-i*seconds)/control,n=p.controls.length/DRIVES,a=Math.min(n-1,Math.floor(x)),b=Math.min(n-1,a+1),u=Math.min(1,x-a);
    for(let k=0;k<DRIVES;k++)out[k]=p.controls[a*DRIVES+k]!*(1-u)+p.controls[b*DRIVES+k]!*u;
    return out;
  }
  vibration(frame:number):Vibration|undefined{
    const {step,phases,places,reach}=this.take,t=frame/this.take.rate,i=Math.floor(t/this.take.moving.seconds),p=this.moving.get(i);
    if(!p)return;
    const n=places.length,lips=this.take.sample.fields.length,f=lips+this.take.bell.modes.length,w=4+f,c=Math.min(p.count-1,Math.floor((t-i*this.take.moving.seconds)/step));
    const h=p.head.subarray(c*w,(c+1)*w),A=c*phases*n,B=c*phases*f;
    const mix=(data:Int8Array,at:number,row:number,k:number,phase:number)=>{
      // A smooth curve through the stored phases, which it meets exactly. A vibration has no corners between them.
      const q=(phase-Math.floor(phase))*phases,i=Math.floor(q),u=q-i,at4=(j:number)=>data[at+(i+j+phases)%phases*row+k]!,a=at4(-1),b=at4(0),c=at4(1),d=at4(2);
      return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)));
    };
    return{start:h[0]!,period:h[1]!,peak:h[3]!,air:(phase,k)=>h[2]!*reach[k]!*mix(p.air,A,n,k,phase),tip:(phase,k)=>h[4+k]!*mix(p.tip,B,f,k,phase),
      bell:(phase,k)=>h[4+lips+k]!*mix(p.tip,B,f,lips+k,phase)};
  }
  /** One quantity at the lips over `count` frames ending at `end`; undefined while a page is missing. */
  history(field:number,end:number,count:number,out=new Float32Array(count)):Float32Array|undefined{
    const {seconds,scale}=this.take.sample,size=seconds*this.take.rate,first=end-count+1,s=scale[field]!;
    for(let i=Math.floor(Math.max(0,first)/size);i<=Math.floor(end/size);i++)if(!this.samples.get(i))return;
    for(let j=0;j<count;j++){
      const at=first+j;
      if(at<0){out[j]=s*(this.samples.get(0)![field]![0]??0);continue;} // before the take everything rests where it starts
      const i=Math.floor(at/size);out[j]=s*(this.samples.get(i)![field]![at-i*size]??0);
    }
    return out;
  }
  /** Next frame after `from` where the lips close (or open). */
  async edge(from:number,closing:boolean):Promise<number|undefined>{
    const {seconds,pages,scale}=this.take.sample,size=seconds*this.take.rate;
    // The frame before a page's first is the last of the page before it.
    for(let i=Math.floor(from/size),before=0;i<pages.length;i++){
      const page=await this.samples.want(i);if(!page)return;
      const g=page[TIP.gap]!,z=.002/scale[TIP.gap]!,next=Math.max(0,from-i*size+1);
      if(next)before=g[next-1]!;
      for(let j=next;j<g.length;before=g[j++]!)if((g[j]!<=z)===closing&&(before<=z)!==closing)return i*size+j;
    }
    return;
  }
  /** Next frame after `from` where a valve starts to move. */
  async valve(from:number):Promise<number|undefined>{
    const {seconds,control,pages}=this.take.moving;
    for(let i=Math.floor(from/this.take.rate/seconds);i<pages.length;i++){
      const p=await this.moving.want(i);if(!p)return;
      const n=p.controls.length/DRIVES;
      for(let j=1;j<n;j++){
        const at=Math.round((i*seconds+j*control)*this.take.rate);
        if(at<=from+960)continue;
        for(let k=7;k<10;k++){
          const a=p.controls[(j-1)*DRIVES+k]!,b=p.controls[j*DRIVES+k]!;
          if((a<.02||a>.98)&&Math.abs(b-a)>.004&&(j<2||Math.abs(a-p.controls[(j-2)*DRIVES+k]!)<.004))return at;
        }
      }
    }
    return;
  }
}
