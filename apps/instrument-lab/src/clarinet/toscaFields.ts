import * as T from "three";
import { NODES, RATE, START, STRIDE } from "./engine";
import { mapHeight, mapWidth } from "./toscaPhysics";

const clamp=T.MathUtils.clamp;
const p0=.08, extent=Math.asinh(1.5/p0);
const n=mapHeight*mapWidth;
const side=15*mapWidth+100, axis=60*mapWidth+150;
const read=(p:number)=>(p>0?"+":"")+(p*1000).toFixed(1);

// All pressures are in Pa. Search the air, excluding a corridor round the
// sources. Prefer a deep null with strong contributions over quiet samples.
// Return -1 when there is no opposing pair (including the initial silence).
export function cancellation(map:Float32Array,length:number){
  let best=-1,score=0;
  for(let k=0;k<n;k++){
    const x=k%mapWidth-100,y=60-Math.floor(k/mapWidth);
    if(Math.abs(y)<8 && x>=-100*length-8 && x<=8)continue;
    const a=map[k]!,b=map[k+n]!;
    if(a*b>=0)continue;
    const absA=Math.abs(a),absB=Math.abs(b),weaker=Math.min(absA,absB);
    // Gain is at most one, so the weaker pressure bounds the merit.
    if(weaker<=score)continue;
    const gain=1-Math.abs(a+b)/(absA+absB);
    const merit=weaker*gain**8;
    if(merit>score){score=merit;best=k;}
  }
  return best;
}

// A pressure transfer function sampled by the material, so contours are
// interpolated *across* triangles (a large jump may cross several bands).
// Zero gets its own narrow pearl line. The second texture axis adds a
// surveyed grid, with distance and time divisions set by the caller.
function enamel(){
  const size=1024,data=new Uint8Array(8*size);
  const stops=[0x65faff,0x0da4d7,0x144898,0x171d3f,0x8c3242,0xf46b28,0xffdf7c].map(c=>new T.Color(c));
  const ivory=new T.Color(0xfff5ce),tone=new T.Color();
  for(let i=0;i<size;i++){
    const s=i/(size-1),v=s*6,k=Math.min(5,Math.floor(v));
    const line=Math.abs(Math.sin(10*Math.PI*s));
    for(let j=0;j<2;j++){
      tone.copy(stops[k]!).lerp(stops[k+1]!,v-k);
      if(Math.abs(s-.5)<.004)tone.lerp(ivory,.63);
      else if(line<.092)tone.lerp(ivory,.21);
      tone.lerp(ivory,j*.115);
      data.set([255*tone.r,255*tone.g,255*tone.b,255],4*(i+j*size));
    }
  }
  const t=new T.DataTexture(data,size,2);
  t.minFilter=t.magFilter=T.LinearFilter;
  t.needsUpdate=true;
  return new T.MeshStandardMaterial({color:0xa09fa4,map:t,emissiveMap:t,emissive:0x777777,
    roughness:.45,metalness:.12,side:T.DoubleSide});
}

function sheet(cols:number,rows:number,width:number,depth:number,height:number,time:boolean){
  const geom=new T.PlaneGeometry(width,depth,cols-1,rows-1);
  const pos=geom.getAttribute("position") as T.BufferAttribute,uv=geom.getAttribute("uv"),normal=geom.getAttribute("normal");
  const mesh=new T.Mesh(geom,enamel());
  // Fixed bounds also cover the highest possible crest for ray picking.
  geom.boundingSphere=new T.Sphere(new T.Vector3(),Math.hypot(width/2,depth/2,height));
  const dx=width/(cols-1),dy=depth/(rows-1);
  function fill(value:(i:number,j:number,k:number)=>number){
    // PlaneGeometry stores plain Float32 triples for positions and normals, pairs for UVs.
    const positions=pos.array,normals=normal.array,uvs=uv.array;
    for(let j=0,k=0;j<rows;j++)for(let i=0;i<cols;i++,k++){
      const p=value(i,j,k);
      const level=clamp(time?p/2600:Math.asinh(p/p0)/extent,-1,1);
      positions[3*k+2]=height*level;
      const grid=time?(i%8===0||j%6===0):(i%10===0||j%10===0);
      uvs[2*k]=.5+.5*level;
      uvs[2*k+1]=grid?.75:.25;
    }
    // Analytic graph normals from the same slopes, one pass, no face list
    // traversal or temporary vectors at each 6 kHz probe replay step.
    const stride=3*cols;
    for(let j=0,z=2;j<rows;j++){
      const a=+(j>0),b=+(j<rows-1);
      const above=a*stride,below=b*stride,span=dy*(a+b);
      for(let i=0;i<cols;i++,z+=3){
        const l=+(i>0),r=+(i<cols-1);
        const x=(positions[z-3*l]!-positions[z+3*r]!)/(dx*(l+r));
        const y=(positions[z+below]!-positions[z-above]!)/span;
        const inv=1/Math.sqrt(1+x*x+y*y);
        normals[z-2]=x*inv;
        normals[z-1]=y*inv;
        normals[z]=inv;
      }
    }
    pos.needsUpdate=normal.needsUpdate=uv.needsUpdate=true;
  }
  // Depth-tested strips hug the two selected cross-sections. Keep a
  // constant topology and update only the changed rows of positions.
  function ribbon(length:number,along:boolean){
    const g=new T.PlaneGeometry(1,1,1,length-1);
    const a=g.getAttribute("position");
    const strip=new T.Mesh(g,new T.MeshBasicMaterial({
      color:along?0xfff3c4:0x9bfff4,side:T.DoubleSide,polygonOffset:true,
      polygonOffsetFactor:-2,polygonOffsetUnits:-2
    }));
    strip.frustumCulled=false;mesh.add(strip);
    let previous=-1,version=-1;
    return (index:number)=>{
      if(index===previous && version===pos.version)return;
      previous=index;version=pos.version;
      for(let i=0;i<length;i++){
        const k=along?index*cols+i:i*cols+index;
        const x=pos.getX(k),y=pos.getY(k),z=pos.getZ(k)+height*.012;
        const d=width*.001;
        a.setXYZ(2*i,x-(along?0:d),y-(along?d:0),z);
        a.setXYZ(2*i+1,x+(along?0:d),y+(along?d:0),z);
      }
      a.needsUpdate=true;
    };
  }
  const horizontal=ribbon(cols,true),vertical=ribbon(rows,false);
  const picker=new T.Raycaster(),cursor=new T.Vector2();
  function pick(x:number,y:number,camera:T.Camera){
    picker.setFromCamera(cursor.set(2*x-1,1-2*y),camera);
    const hit=picker.intersectObject(mesh,false)[0];
    if(!hit)return -1;
    const p=mesh.worldToLocal(hit.point);
    return clamp(Math.round((p.x+width/2)/dx),0,cols-1)+
      cols*clamp(Math.round((depth/2-p.y)/dy),0,rows-1);
  }
  function pin(k:number){
    horizontal(Math.floor(k/cols));vertical(k%cols);
  }
  return {mesh,pos,pin,pick,fill};
}

// Both surfaces live in the instrument's millimetre frame. The wave plane
// is a spatial slice. In the other view the rear axis is elapsed time.
export function fields(pivot:T.Group,length:number){
  let air:ReturnType<typeof sheet>|undefined,scan:ReturnType<typeof sheet>|undefined;
  let current:ReturnType<typeof sheet>|undefined;
  const data=new Float32Array(n*2);
  let selected=side,probe=0,part="sum",nullFound=true;
  let initial:Float32Array|undefined,frames:Float32Array[]=[],start=-1,count=0,peak=0,trough=0;
  const rms=new Float64Array(NODES);
  const windows=new Map<number,ReturnType<typeof sheet>>();
  let origin=0;
  function show(next?:ReturnType<typeof sheet>){
    if(current)current.mesh.visible=false;
    current=next;
    if(next)next.mesh.visible=true;
  }
  function room(map:Float32Array,source:string){
    if(!air){
      air=sheet(mapWidth,mapHeight,2000,850,200,false);
      pivot.add(air.mesh);
    }
    // A later Wasm call can reuse or detach the observer memory.
    if(!nullFound && map.some((p,i)=>p!==data[i]))nullFound=true;
    data.set(map);part=source;
    air.fill((_i,_j,k)=>(part==="bell"?0:data[k]!)+(part==="holes"?0:data[k+n]!));
    air.pin(selected);show(air);
  }
  function listen(where:string){
    nullFound=true;
    if(where==="null"){
      const k=cancellation(data,length);
      nullFound=k>=0;
      if(nullFound)selected=k;
    }else selected=where==="axis"?axis:side;
    air?.pin(selected);
  }
  function history(rows:Float32Array[],first:number,total:number,sample:number,tap:number,offset:number){
    origin=offset;
    first+=origin;
    scan=windows.get(total);
    if(!scan){
      scan=sheet(NODES,total,length*1000,330,65,true);
      windows.set(total,scan);
      pivot.add(scan.mesh);
    }
    // Each window keeps its topology while the time cursor moves.
    if(count!==total || start!==first || initial!==rows[first] || frames!==rows){
      start=first;initial=rows[first];frames=rows;count=total;
      rms.fill(0);
      scan.fill((i,j)=>{
        const p=rows[first+j]![START+i]!;
        rms[i]=rms[i]!+p*p;
        return p;
      });
      peak=trough=0;
      for(let i=0;i<NODES;i++){
        rms[i]=Math.sqrt(rms[i]!/total);
        if(rms[i]!>rms[peak]!)peak=i;
        if(rms[i]!<rms[trough]!)trough=i;
      }
    }
    probe=(sample-origin)*NODES+tap;
    scan.pin(probe);show(scan);
  }
  function hit(x:number,y:number,camera:T.Camera){
    const k=current?.pick(x,y,camera)??-1;
    if(k>=0 && current===air){
      selected=k;nullFound=true;air?.pin(k);
    }
    return k>=0 && current===scan ? origin*NODES+k : k;
  }
  const v=new T.Vector3();
  function label(g:CanvasRenderingContext2D,camera:T.Camera,w:number,h:number,annotations:boolean){
    if(!current)return;
    const {mesh,pos}=current;
    mesh.updateWorldMatrix(true,false);
    const time=current===scan;
    const k=time?probe:selected;
    v.fromBufferAttribute(pos,k).applyMatrix4(mesh.matrixWorld).project(camera);
    const pinX=w*(1+v.x)/2,pinY=h*(1-v.y)/2;
    function dot(k:number,name:string,colour:string){
      v.fromBufferAttribute(pos,k).applyMatrix4(mesh.matrixWorld).project(camera);
      const x=w*(1+v.x)/2,y=h*(1-v.y)/2;
      if(v.z>1||x<6||x>w-6||y<50||y>h-52)return;
      g.lineWidth=1.6;g.strokeStyle=colour;g.fillStyle="#090d17ee";
      g.beginPath();g.arc(x,y,name?4:7,0,Math.PI*2);g.fill();g.stroke();
      if(!name){g.fillStyle=colour;g.beginPath();g.arc(x,y,2,0,Math.PI*2);g.fill();return;}
      const width=g.measureText(name).width+12;
      const left=clamp(x-width/2,2,w-width-2);
      const below=Math.abs(pinX-x)<width/2+8 && pinY<y-3 && pinY>y-39;
      const top=below?y+10:y-29;
      g.fillRect(left,top,width,18);g.fillStyle=colour;g.fillText(name,left+6,top+13);
    }
    const col=k%(time?NODES:mapWidth),row=Math.floor(k/(time?NODES:mapWidth));
    const ms=(j:number)=>((origin+j)*1000*STRIDE/RATE);
    g.save();
    g.font="11px Jet, monospace";g.textAlign="left";
    if(annotations){
      if(time){
        dot(0,ms(0)+" ms","#fff9cf");
        dot((count-1)*NODES,"+"+ms(count-1).toFixed(1)+" ms","#fff9cf");
        dot(NODES-1,"Bell","#fff9cf");
      }else{
        dot(axis,"Axis","#c7fffd");dot(side,"Side","#c7fffd");
        dot(60*mapWidth+100,"Bell","#ffda83");
      }
    }
    dot(k,"","#ffffe9");
    g.fillStyle="#fff1d4";g.font="italic 20px Fraunces, Georgia, serif";
    g.fillText(time?"A note in time":"Where waves meet",15,27,w-166);
    const p=time?frames[start+row]![START+col]!:0;
    const a=data[selected]!,b=data[selected+n]!,sum=a+b;
    const value=part==="holes"?a:part==="bell"?b:sum;
    const at=(i:number)=>Math.round(1000*length*i/(NODES-1))+" mm";
    g.font="11px Jet, monospace";g.fillStyle="#8de8db";
    const location=time?at(col)+"  /  +"+ms(row).toFixed(3)+" ms  /  "+Math.round(p)+" Pa":
      (col-100)+" cm along  /  "+(60-row)+" cm front  /  "+read(value)+" mPa";
    g.fillText(location,15,w<470?61:49,w-30);
    g.fillStyle="#0a0e18da";g.fillRect(0,h-86,w,54);
    let reading:string,detail:string;
    if(time){
      reading="RMS here  "+Math.round(rms[col]!)+" Pa   ·   "+count*1000*STRIDE/RATE+" ms window";
      g.fillStyle="#93e8ea";
      detail="Min  "+Math.round(rms[trough]!)+" Pa at "+at(trough)+"    Max  "+Math.round(rms[peak]!)+" Pa at "+at(peak);
    }else{
      const total=Math.abs(a)+Math.abs(b);
      reading="Holes "+read(a)+"    Bell "+read(b)+"    Sum "+read(sum)+" mPa";
      g.fillStyle=a*b<0?"#8ce9de":"#ffd092";
      detail=!nullFound?"No opposing pair in this frame":total<1e-6?"Quiet at this point":a*b<0?
        (100*(1-Math.abs(sum)/total)).toFixed(1)+"% cancelled  ·  |sum| versus |holes| + |bell|":
        a*b>0?"Same sign  ·  the two pressures reinforce":"Only one source contributes here";
    }
    g.fillText(detail,15,h-44,w-28);
    g.fillStyle="#fff4dd";
    g.fillText(reading,15,h-65,w-28);
    g.restore();
    return [location,reading,detail].join(". ");
  }
  return {room,listen,history,hit,show,label};
}
