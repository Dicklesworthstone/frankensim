/** Read measured or simulated motion of structures under distributed loads.
 * These observations are independent of the integration step and render loop.
 */

/** Probe history for interleaved mean port powers in W. Integrate before
 * subsampling so negative work and sharp changes survive seeks. Times are
 * integer record indices. Return mW for the chart and mJ for energy. */
export function portWork(watts:Float32Array, order:number[], seconds:number, history:number) {
  const ports=order.length, n=watts.length/ports;
  if (!Number.isInteger(n) || n<1 || !(seconds>0 && Number.isFinite(seconds)) ||
      !Number.isInteger(history) || history<1 || new Set(order).size!==ports ||
      order.some(p=>!Number.isInteger(p) || p<0 || p>=ports)) {
    throw new RangeError("Invalid port order, interval or record length");
  }
  const work=order.map(port=>{
    const row=new Float64Array(n+1);
    for(let j=0;j<n;j++)row[j+1]=row[j]!+watts[ports*j+port]!;
    if(!Number.isFinite(row[n]))throw new Error("Nonfinite port work");
    return row;
  });
  const sum=(end:number)=>work.reduce((total,row)=>total+row[end]!,0)*(seconds*1000);
  return (record:number,window:number)=>{
    if (!Number.isInteger(record) || !Number.isInteger(window) || window<1)
      throw new RangeError("Expected integer sample and positive window");
    const end=Math.max(0,Math.min(n,1+record));
    const traces=work.map(row=>Float32Array.from({length:history},(_,i)=>{
      const stop=end-history+1+i;
      if(stop<=0)return 0;
      const start=Math.max(0,stop-window);
      return 1000*(row[stop]!-row[start]!)/(stop-start);
    }));
    const values=traces.map(row=>row.at(-1)!);
    return {traces,values,net:values.reduce((a,b)=>a+b,0),work:sum(end),total:sum(n)};
  };
}

// RMS of linear stress b·F is sqrt(bᵀ E[FFᵀ] b). Retain cross terms:
// equal and opposite forces can cancel at a gauge even when the two loads are large.
export function secondMoment(links:Float32Array[], start:number, n:number) {
  const size=links.length;
  const result=new Float64Array(size*size);
  for (let i=0;i<size;i++) for (let j=0;j<=i;j++) {
    const a=links[i]!, b=links[j]!;
    let sum=0;
    for (let k=start;k<start+n;k++) sum+=a[k]!*b[k]!;
    result[size*i+j]=result[size*j+i]=sum/n;
  }
  return result;
}

export function alongGrain(basis:Float32Array, offset:number, links:number[], moment?:Float64Array) {
  let total=0;
  const size=moment ? Math.sqrt(moment.length) : links.length;
  for (let i=0;i<size;i++) {
    const a=basis[offset+i]!;
    if (moment) {
      for (let j=0;j<size;j++) total+=a*basis[offset+j]!*moment[size*i+j]!;
    } else total-=a*links[i]!; // reaction on the load -> force on the structure
  }
  return moment ? Math.sqrt(Math.max(0,total)) : total;
}

export type PlateModes = {
  sizes:number[]; hz:number[]; rate:number; count:number; shapes:Float32Array; codes:Int8Array;
};

// G3. Sum modal velocities before squaring. Opposite phase can cancel
// even where either mode by itself has a large antinode.
export function plateVelocity(m:PlateModes,time:number,rms:boolean,solo:number,out:Float32Array){
  const n=m.hz.length;
  if(out.length*n!==m.shapes.length)throw new RangeError("The mode shapes belong to another mesh");
  const frames=rms ? Math.max(1,Math.min(m.count,Math.round(m.rate*.024))) : 1;
  const start=Math.max(0,Math.min(m.count-frames,Math.round(time*m.rate)-Math.floor(frames/2)));
  const q=new Float64Array(frames*n);
  for(let i=0;i<q.length;i++){
    const code=m.codes[start*n+i]!;
    q[i]=code*Math.abs(code);
  }
  const first=solo<0?0:solo,end=solo<0?n:solo+1;
  for(let k=0;k<out.length;k++){
    let total=0;
    for(let i=0;i<frames;i++){
      let v=0;
      for(let j=first;j<end;j++)v+=m.shapes[k*n+j]!*q[i*n+j]!;
      total+=rms ? v*v : v;
    }
    out[k]=rms ? Math.sqrt(total/frames) : total;
  }
}
