// Post-solve display only. No expected pitch enters the lag search.
// All inputs are 48 kHz. Score flags use the original longer windows
// centred three fifths of the way through each written note.
export function frequency(samples, { liveMic = false } = {}){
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
  let i=peaks.find(i=>r[i]>.86*best);
  if(liveMic && r[i]<best && best>.86*r[0]){
    // The room can suppress the fundamental. Prefer a stronger full
    // period to its half only with independent evidence for that tone.
    // Integrate over whole cycles to reject the octave. A longer lag
    // alone also fits echoes and can halve the pitch of a clean note.
    const full=peaks.find(lag=>r[lag]===best);
    if(Math.abs(full-2*i)<=1){
      const count=n-n%full;
      let re=0,im=0;
      for(let k=0;k<count;k++){
        const angle=2*Math.PI*k/full;
        re+=signal[k]*Math.cos(angle);
        im+=signal[k]*Math.sin(angle);
      }
      // Require at least 1% of the window energy at the lower frequency.
      if(2*(re*re+im*im)>=.01*count*r[0])i=full;
    }
  }
  const lag=i+.5*(r[i-1]-r[i+1])/(r[i-1]-2*r[i]+r[i+1]);
  return Math.round(480000/lag)/10;
}

export function concertPitches(samples,notes){
  return notes.map(([f,length])=>{
    const centre=f+Math.floor(length*.6),radius=Math.min(2200,Math.floor(.23*length));
    return frequency(samples.subarray(centre-radius,centre+radius));
  });
}
