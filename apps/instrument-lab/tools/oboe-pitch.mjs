// Post-solve display only. No expected pitch enters the lag search.
// A 48 kHz window is centred three fifths of the way through each attack.
export function frequency(samples){
  let mean=0;
  for(const x of samples) mean+=x;
  mean/=samples.length;
  const signal=Float64Array.from(samples,v=>v-mean);
  const r=new Float64Array(210);
  for(let lag=0;lag<r.length;lag++){
    let sum=0;
    for(let i=lag;i<signal.length;i++)sum+=signal[i]*signal[i-lag];
    r[lag]=sum;
  }
  if(r[0]<1e-12*signal.length)return null;
  const peaks=[];
  for(let i=25;i+1<r.length;i++)if(r[i]>r[i-1] && r[i]>=r[i+1])peaks.push(i);
  const best=Math.max(...peaks.map(i=>r[i]));
  if(best<.35*r[0])return null;
  const i=peaks.find(i=>r[i]>.86*best);
  const lag=i+.5*(r[i-1]-r[i+1])/(r[i-1]-2*r[i]+r[i+1]);
  return Math.round(480000/lag)/10;
}

export function concertPitches(samples,notes){
  return notes.map(([f,length])=>{
    const centre=f+Math.floor(length*.6),radius=Math.min(2200,Math.floor(.23*length));
    return frequency(samples.subarray(centre-radius,centre+radius));
  });
}
