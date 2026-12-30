// A mesh in the order that gzip packs best, and back, bit for bit. Two parts,
// each the number of position words, the number of index words, then both.
// Neighbours in the list are neighbours in space: each coordinate travels as
// the difference from the vertex before, counted in floats. Most indices are
// close to the first one not used yet, and travel as the distance from it.
// The sign goes in the lowest bit, then all lowest bytes come first, all
// second bytes and so on.
export function meshBytes(buffer:ArrayBuffer,decode:boolean){
  const from=new Uint32Array(buffer),packed=new Uint8Array(buffer);
  const to=new Uint32Array(from.length),out=new Uint8Array(to.buffer);
  const fold=(d:number)=>(d<<1)^(d>>31),unfold=(w:number)=>(w>>>1)^-(w&1);
  // The sign bit of a float turned into order: -2, -0, 0, 2 count upwards.
  const order=(w:number)=>w^((w>>31)>>>1);
  let i=0;
  for(let part=0;part<2;part++){
    const v=to[i]=from[i++]!,n=to[i]=from[i++]!;
    if(!(v&&n&&v%3===0&&n%3===0&&i+v+n<=from.length))throw Error("Bad mesh size");
    const get=(p:number,count:number)=>packed[p]!|packed[p+count]!<<8|packed[p+2*count]!<<16|packed[p+3*count]!<<24;
    const put=(p:number,count:number,w:number)=>{
      out[p]=w;out[p+count]=w>>8;out[p+2*count]=w>>16;out[p+3*count]=w>>24;
    };
    let p=4*i;
    for(let c=0;c<3;c++)for(let k=i+c,before=0;k<i+v;k+=3,p++){
      if(decode){
        before=(before+unfold(get(p,v)))|0;
        to[k]=order(before);
      }else{
        const here=order(from[k]!|0);
        put(p,v,fold((here-before)|0));
        before=here;
      }
    }
    i+=v;p=4*i;
    for(let k=i,next=0;k<i+n;k++,p++){
      const index=decode?(next-unfold(get(p,n)))>>>0:from[k]!;
      if(decode)to[k]=index;
      else put(p,n,fold((next-index)|0));
      if(index>=next)next=index+1;
    }
    i+=n;
  }
  if(i!==from.length)throw Error("Unexpected mesh tail");
  return to.buffer;
}
