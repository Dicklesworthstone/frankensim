import {tipPeak} from "./toscaLive.worklet.js";

export const brushing=(row:Float32Array,base:number)=>row[tipPeak]!>.001 || row[base+272]!>.001;

// The consumer stamps poses as it plays them, not when the worker
// predicts them. Keep original samples together (including discrete lever
// identities). A replay never writes to the voice or its audio clock.
export class MotionCapture {
  private ring:Float32Array[]=[];
  private next=0;
  private time=-Infinity;
  private stroke:Float32Array[]=[];
  private follow=0;
  private replay:Float32Array[]=[];
  private remaining=0;
  // One most recent loading per pad, then the tongue. A neighbouring
  // finger can replace Last touch without erasing a light articulation.
  private loads:({rows:Float32Array[];onset:number;complete:boolean}|undefined)[]=[];
  private touching=false;
  private last?:Float32Array;
  private base:number;
  constructor(base:number){this.base=base;}
  push(row:Float32Array){
    const t=row.at(-4)!;
    const restart=t<=this.time || row.at(-1)!==this.last?.at(-1);
    if(t-this.time>.020 || restart){
      this.next=this.follow=this.remaining=0;
      this.ring.length=0;
      this.last=undefined;
      this.touching=false;
      // Silence can suspend the worklet. Keep the last landing visible
      // across a pause, but never splice a later pose onto its release.
      if(restart)this.loads=[];
      else for(const load of this.loads)if(load)load.complete=true;
    }
    this.time=t;
    // The vibrating blade can leave and return to a tongue that is
    // still raised. Count this as the same brush until the tip has
    // withdrawn through half of its 2 mm approach. Detect it even
    // when no contact survives to the last sample of the block.
    const wasTouching=this.touching;
    this.touching=wasTouching?brushing(row,this.base):row[tipPeak]!>.001;
    for(let i=0;i<=12;i++){
      const k=this.base+12*i+1;
      let load=this.loads[i];
      if(this.last && (i===12?!wasTouching && this.touching:this.last[k]!<=.001 && row[k]!>.001)){
        const rows=this.ring.slice(this.next).concat(this.ring.slice(0,this.next));
        this.loads[i]=load={rows,onset:rows.length,complete:false};
      }
      if(load && !load.complete){
        load.rows.push(row);
        // A prepared tongue can stay against the reed for up to 180 ms.
        load.complete=load.rows.length===load.onset+(i===12?90:53);
      }
    }
    let changed=false;
    if(this.last){
      // A repeated articulation may touch only the reed, with the
      // fingering unchanged. Include even a light tongue brush.
      changed=wasTouching!==this.touching;
      for(let i=this.base+1;i<this.base+144;i+=12){
        if((row[i]!>.03)!==(this.last[i]!>.03)){changed=true;break;}
      }
    }
    if(changed){
      this.stroke=this.ring.slice(this.next).concat(this.ring.slice(0,this.next));
      this.follow=53;
    }
    if(this.follow>0){this.stroke.push(row);this.follow--;}
    // An inspection can start on the first frame of contact. Finish
    // its window even if another finger lands before the end.
    if(this.remaining>0){
      if(this.stroke!==this.replay)this.replay.push(row);
      this.remaining--;
    }
    this.ring[this.next]=row;
    this.next=(this.next+1)%45;
    this.last=row;
  }
  at(seconds:number){
    for(let i=1;i<=this.ring.length;i++){
      const row=this.ring[(this.next-i+this.ring.length)%this.ring.length]!;
      if(row.at(-4)!<=seconds || i===this.ring.length)return row;
    }
    return undefined;
  }
  // A display interval can span an entire lift or landing. Pick the
  // recorded pose nearest half travel along the largest missed stroke.
  // Never blend two sets of contact forces or invent a lever identity.
  crossing(from:Float32Array|undefined,to:Float32Array){
    const end=to.at(-4)!;
    const a=from??this.at(-Infinity);
    if(!a || a.at(-1)!==to.at(-1) || end<=a.at(-4)! || end-a.at(-4)!>.1)return to;
    let span=.6,axis=-1,mid=0,lever=-1;
    // The pad may be unloading against the spring while the finger
    // remains seated. Measure the free gap, not actuator displacement.
    for(let k=this.base+145;k<this.base+215;k+=10){
      const d=Math.abs(to[k]!-a[k]!)/.0058;
      if(d>span){span=d;axis=k;mid=(to[k]!+a[k]!)/2;}
    }
    if(axis<0)for(let k=this.base+84;k<this.base+144;k+=12){
      const d=Math.abs(to[k]!-a[k]!)/.005;
      if(d>span){span=d;axis=k;mid=(to[k]!+a[k]!)/2;lever=-1;}
      const start=a[k+8]===to[k+8]?a[k+10]!:0;
      const reach=to[k+10]!-start;
      if(reach>span){span=reach;axis=k+10;mid=(start+to[axis]!)/2;lever=k+8;}
    }
    if(axis<0){
      // A repeated articulation can touch and release between two
      // refreshes without moving any finger. Show its strongest actual
      // sample once, keeping every other probe on the same timestamp.
      const tip=this.base+274;
      if(a[tip]!>.001 || to[tip]!>.001)return to;
      let peak=to;
      for(const row of this.ring){
        const t=row.at(-4)!;
        if(t>a.at(-4)! && t<end && row.at(-1)===to.at(-1) &&
          row[tip]!>.001 && row[tip]!>peak[tip]!)peak=row;
      }
      return peak;
    }
    let best=to,error=Math.abs(to[axis]!-mid)*.5;
    for(const row of this.ring){
      const t=row.at(-4)!;
      if(t<=a.at(-4)! || t>=end || row.at(-1)!==to.at(-1))continue;
      if(lever>=0 && row[lever]!==to[lever])continue;
      const delta=Math.abs(row[axis]!-mid);
      if(delta<error){best=row;error=delta;}
    }
    return best;
  }
  snapshot():readonly Float32Array[]{
    this.remaining=this.follow;
    return this.replay=this.stroke;
  }
  get recording(){return this.remaining>0;}
  loading(digit:number){return this.loads[digit];}
  get tongue(){return this.loads[12];}
  get ready(){return this.stroke.length>1;}
}
