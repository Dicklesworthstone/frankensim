// Lossless predictors on integer words, including the float bit patterns.
// Surface-net indices are local and successive x,y,z values share high bits.
export function meshBytes(buffer:ArrayBuffer,decode:boolean){
  const a=new Uint32Array(buffer);
  let i=0;
  for(let part=0;part<2;part++){
    const v=a[i++]!,n=a[i++]!;
    if(!(v&&n&&v%3===0&&n%3===0&&i+v+n<=a.length))throw Error("Bad mesh size");
    const start=i,idx=i+v,end=idx+n;
    if(decode){
      for(i=start+3;i<idx;i++)a[i]=a[i]!^a[i-3]!;
      for(i=idx+1;i<end;i++)a[i]=a[i]!+a[i-1]!;
    }else{
      for(i=idx-1;i>=start+3;i--)a[i]=a[i]!^a[i-3]!;
      for(i=end-1;i>idx;i--)a[i]=a[i]!-a[i-1]!;
      i=end;
    }
  }
  if(i!==a.length)throw Error("Unexpected mesh tail");
  return buffer;
}
