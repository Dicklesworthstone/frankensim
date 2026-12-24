// Put the moving solver grid on the very same rings as a recorded
// performance. See fs-vkplate/examples/strike_score.rs, Probes::open and
// weights. Geometry only. The sound still comes from the full live field.
type Grid={xy:Float32Array;h:number;radius:number};

/** fs-vkplate's Wires::rows rounds half cells away from zero on both sides. */
export function wireRow(y:number,h:number){
  return Math.sign(y)*Math.round(Math.abs(y)/h);
}

/** The middle node is at x=0. The supports one cell beyond the string's nodes are fixed. */
export function alongWire(field:Float32Array,x:number,h:number){
  const u=x/h+(field.length-1)/2,i=Math.floor(u),t=u-i;
  return (field[i]??0)*(1-t)+(field[i+1]??0)*t;
}

export function surfaceMap({xy,h,radius}:Grid,inner:number,rings:number,spokes:number){
  const length=rings*spokes+(inner?0:1);
  const nodes=new Uint32Array(length*4),weights=new Float64Array(length*4);
  const key=(i:number,j:number)=>4096*i+j;
  const cells=new Map<number,number>();
  for(let i=0;i<xy.length/2;i++)cells.set(key(Math.round(xy[2*i]!/h),Math.round(xy[2*i+1]!/h)),i);

  for(let k=0;k<length;k++){
    const j=Math.floor(k/spokes),a=2*Math.PI*(k%spokes)/spokes;
    const r=j===rings?0:inner?inner+(radius-inner)*j/(rings-1):radius*(j+1)/rings;
    const x=r*Math.cos(a),y=r*Math.sin(a),u=Math.floor(x/h),v=Math.floor(y/h),fx=x/h-u,fy=y/h-v;
    let sum=0;
    for(let s=0;s<4;s++){
      const col=s%2,row=s>>1,node=cells.get(key(u+col,v+row));
      if(node===undefined)continue;
      const w=(col?fx:1-fx)*(row?fy:1-fy);
      nodes[4*k+s]=node;weights[4*k+s]=w;sum+=w;
    }
    // Beyond the last membrane node the fixed rim contributes zero.
    // The edge of a cymbal is free, including the lip of the centre hole.
    if(!inner)continue;
    if(sum>1e-6){
      for(let i=4*k;i<4*k+4;i++)weights[i]=weights[i]!/sum;
    }else{
      let d=Infinity;
      for(let i=0;i<xy.length/2;i++){
        const q=(xy[2*i]!-x)**2+(xy[2*i+1]!-y)**2;
        if(q<d){d=q;nodes[4*k]=i;}
      }
      weights.fill(0,4*k,4*k+4);
      weights[4*k]=1;
    }
  }

  function sample(field:Float32Array|undefined,out:Float32Array){
    if(!field){out.fill(0);return 0;}
    let peak=0;
    for(let i=0;i<length;i++){
      let value=0;
      for(let j=i*4;j<i*4+4;j++)value+=weights[j]!*field[nodes[j]!]!;
      out[i]=value;peak=Math.max(peak,Math.abs(value));
    }
    return peak;
  }
  return {length,sample};
}
