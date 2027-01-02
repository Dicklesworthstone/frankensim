// A portrait is fixed in the chest frame. Return its indexed geometry
// once, before posing the moving shoulders, arms and hands on the page.
import {castPortrait} from "./playerTorso";

self.onmessage=({data}:MessageEvent<Parameters<typeof castPortrait>[0]>)=>{
  const head=castPortrait(data);
  const {p,c,faces,normals,short,wash}=head;
  const transfer=[p.buffer,c.buffer,faces.buffer,wash.buffer];
  if(normals)transfer.push(normals.buffer);
  if(short)transfer.push(short.p.buffer,short.c.buffer,short.n.buffer,short.faces.buffer);
  self.postMessage(head,{transfer});
};
