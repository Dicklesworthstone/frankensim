// Post-solve display only. No expected pitch enters the lag search.
// A 48 kHz window is centred three fifths of the way through each attack.
export function frequency(samples){
  const n=samples.length;
  let mean=0;
  for(let i=0;i<n;i++)mean+=samples[i];
  mean/=n;
  const signal=new Float64Array(n);
  for(let i=0;i<n;i++)signal[i]=samples[i]-mean;
  const r=new Float64Array(210);
  // Share each reference sample across three lags. Keep the additions for
  // each lag in ascending sample order, including the shorter lags' tails.
  for(let lag=0;lag<r.length;lag+=3){
    let a=0,b=0,c=0,i=0;
    const count=n-lag;
    for(;i<count-2;i++){
      const x=signal[i];
      a+=signal[i+lag]*x;
      b+=signal[i+lag+1]*x;
      c+=signal[i+lag+2]*x;
    }
    if(i<count-1){
      a+=signal[i+lag]*signal[i];
      b+=signal[i+lag+1]*signal[i];
      i++;
    }
    if(i<count)a+=signal[i+lag]*signal[i];
    r[lag]=a;
    r[lag+1]=b;
    r[lag+2]=c;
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
