// A D274 packet: the word "D274", the header's length, a JSON header whose
// fields are [first byte, count, type], then the numbers themselves.
const width={"<f4":4,"<u4":4,"<i2":2,"<u2":2,"|i1":1};

export function header(bytes){
  if(bytes.toString("ascii",0,4)!=="D274")throw Error("Expected D274 header");
  return JSON.parse(bytes.subarray(8,8+bytes.readUInt32LE(4)));
}
export function packet(meta,parts){
  const fields={},body=[];
  let at=0;
  for(const [name,data,count,type] of parts){
    fields[name]=[at,count,type];
    const pad=-data.length&3;
    body.push(data,Buffer.alloc(pad));at+=data.length+pad;
  }
  let text=JSON.stringify({...meta,fields});
  // Typed arrays can only begin at a multiple of their own size.
  text+=" ".repeat(-Buffer.byteLength(text)&3);
  const head=Buffer.alloc(8);
  head.write("D274","ascii");head.writeUInt32LE(Buffer.byteLength(text),4);
  return Buffer.concat([head,Buffer.from(text),...body]);
}
// What only the picture needs of a model. It is most of its bytes, and
// the music does not wait for it.
const shapes=["nodes","thickness","triangles","beams","normal","shape"];
export function splitModel(bytes){
  const {fields,...meta}=header(bytes),first=8+bytes.readUInt32LE(4);
  const score=[],board=[];
  for(const [name,[at,count,type]] of Object.entries(fields)){
    const end=first+at+count*width[type];
    if(!(end<=bytes.length))throw Error("Incomplete field "+name);
    (shapes.includes(name)?board:score).push([name,bytes.subarray(first+at,end),count,type]);
  }
  return {score:packet(meta,score),board:packet({},board)};
}
