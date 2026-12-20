// The consumer stamps poses as it plays them, not when the worker
// predicts them. Keep original samples together (including discrete lever
// identities). A replay never writes to the voice or its audio clock.
export class MotionCapture {
  private ring:Float32Array[]=[];
  private next=0;
  private time=-Infinity;
  private stroke:Float32Array[]=[];
  private follow=0;
  private last?:Float32Array;
  private base:number;
  constructor(base:number){this.base=base;}
  push(row:Float32Array){
    const t=row.at(-4)!;
    if(t-this.time>.020 || t<=this.time){
      this.next=this.follow=0;
      this.ring.length=0;
      this.last=undefined;
    }
    this.time=t;
    let changed=false;
    if(this.last){
      // A repeated articulation may touch only the reed, with the
      // fingering unchanged. Include even a light tongue brush.
      const tip=this.base+274;
      changed=(row[tip]!>.001)!==(this.last[tip]!>.001);
      for(let i=this.base+1;i<this.base+144;i+=12){
        if((row[i]!>.03)!==(this.last[i]!>.03)){changed=true;break;}
      }
    }
    if(changed){
      this.stroke=this.ring.slice(this.next).concat(this.ring.slice(0,this.next));
      this.follow=53;
    }
    if(this.follow>0){this.stroke.push(row);this.follow--;}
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
  snapshot(){return this.stroke.slice();}
  get ready(){return this.stroke.length>1;}
}
