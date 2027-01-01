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

/** The share of each grid point in the travel of a place on a free plate. A curved surface is laid through the points
 * within 2.3 cells by least squares, the nearest counting most. The plate's edge lies beyond its last points: a plate
 * that only tilts is drawn exactly out to there, and the curvature is held back a little so that it cannot run away. */
function laid(xy:Float32Array,h:number,x:number,y:number){
  const reach=2.3,near:{node:number;pull:number;terms:number[]}[]=[];
  for(let node=0;node<xy.length/2;node++){
    const u=(xy[2*node]!-x)/h,v=(xy[2*node+1]!-y)/h,d=u*u+v*v;
    if(d<reach*reach)near.push({node,pull:(1-d/reach**2)**2/(d+.02),terms:[1,u,v,u*u,u*v,v*v]});
  }
  const held=[0,1e-9,1e-9,.03,.03,.03];
  const rows=held.map((stiff,p)=>held.map((_,q)=>(p===q?stiff:0)+near.reduce((sum,n)=>sum+n.pull*n.terms[p]!*n.terms[q]!,0)).concat(p?0:1));
  for(let p=0;p<6;p++)for(let q=p+1;q<6;q++){
    const share=rows[q]![p]!/rows[p]![p]!;
    for(let c=p;c<7;c++)rows[q]![c]!-=share*rows[p]![c]!;
  }
  const answer=[0,0,0,0,0,0];
  for(let p=5;p>=0;p--)answer[p]=(rows[p]![6]!-answer.reduce((sum,a,q)=>q>p?sum+rows[p]![q]!*a:sum,0))/rows[p]![p]!;
  return near.map(n=>({node:n.node,weight:n.pull*n.terms.reduce((sum,t,p)=>sum+t*answer[p]!,0)}));
}

/** `inner` is the radius of a free plate's centre hole. A head on a rim has none. */
export function surfaceMap({xy,h,radius}:Grid,inner:number,rings:number,spokes:number){
  const length=rings*spokes+(inner?0:1),each=inner?24:4;
  const nodes=new Uint32Array(length*each),weights=new Float64Array(length*each);
  const key=(i:number,j:number)=>4096*i+j;
  const cells=new Map<number,number>();
  for(let i=0;i<xy.length/2;i++)cells.set(key(Math.round(xy[2*i]!/h),Math.round(xy[2*i+1]!/h)),i);

  for(let k=0;k<length;k++){
    const j=Math.floor(k/spokes),a=2*Math.PI*(k%spokes)/spokes;
    const r=j===rings?0:inner?inner+(radius-inner)*j/(rings-1):radius*(j+1)/rings;
    const x=r*Math.cos(a),y=r*Math.sin(a);
    if(inner){
      laid(xy,h,x,y).forEach(({node,weight},i)=>{nodes[each*k+i]=node;weights[each*k+i]=weight;});
      continue;
    }
    // Beyond the last membrane node the fixed rim contributes zero.
    const u=Math.floor(x/h),v=Math.floor(y/h),fx=x/h-u,fy=y/h-v;
    for(let s=0;s<4;s++){
      const col=s%2,row=s>>1,node=cells.get(key(u+col,v+row));
      if(node===undefined)continue;
      nodes[4*k+s]=node;weights[4*k+s]=(col?fx:1-fx)*(row?fy:1-fy);
    }
  }

  function sample(field:Float32Array|undefined,out:Float32Array){
    if(!field){out.fill(0);return 0;}
    let peak=0;
    for(let i=0;i<length;i++){
      let value=0;
      for(let j=i*each;j<(i+1)*each;j++)value+=weights[j]!*field[nodes[j]!]!;
      out[i]=value;peak=Math.max(peak,Math.abs(value));
    }
    return peak;
  }
  return {length,sample};
}
