import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {bridgeMap, plate, varnishes} from "../luthier";
import {gunzip, named} from "../arrivingParts";
import {catalog, type Setup, type Triple, clamp} from "./replay";

const V=T.Vector3;
const {PI,sin,cos,sqrt}=Math;
export const point=([x,y,z]:Triple)=>new V(x,z,-y);
export type Part={name:string; vertices:T.Vector3[]; normals:T.Vector3[]; faces:number[]; depth:number};
let stock:Promise<Part[]>|undefined;
function parse(table:string){
  const parts:Part[]=[];
  for(const line of table.split("\n")){
    const r=line.split("\t");
    if(r[0]==="component")parts.push({name:r[1]!,vertices:[],normals:[],faces:[],depth:Number(r[3])});
    const p=parts.at(-1)!;
    if(r[0]==="node"){
      p.vertices.push(new V(Number(r[1]),Number(r[3]),-Number(r[2])));
      p.normals.push(new V(Number(r[4]),Number(r[6]),-Number(r[5])).normalize());
    }
    if(r[0]==="tri")p.faces.push(Number(r[1]),Number(r[2]),Number(r[3]));
  }
  if(parts.length!==37)throw Error("Incomplete Cassavetti assembly");
  return parts;
}
export function assembly(){
  return stock??=named(catalog.shell).then(gunzip).then(b=>parse(new TextDecoder().decode(b)));
}
export function mesh(parent:T.Group,geometry:T.BufferGeometry,material:T.Material){
  const part=new T.Mesh(geometry,material);
  part.castShadow=part.receiveShadow=true;
  parent.add(part);
  return part;
}
export function rod(parent:T.Group,a:T.Vector3,b:T.Vector3,r:number,mat:T.Material,end=r,steps=20){
  const body=mesh(parent,new T.CylinderGeometry(end,r,b.distanceTo(a),steps),mat);
  body.position.lerpVectors(a,b,.5);
  body.quaternion.setFromUnitVectors(new V(0,1,0),b.clone().sub(a).normalize());
  return body;
}
function line(parent:T.Group,path:T.Vector3[],r:number,mat:T.Material,steps=20){
  const curve=new T.CatmullRomCurve3(path);
  return mesh(parent,new T.TubeGeometry(curve,steps,r,8),mat);
}
function oval(parent:T.Group,at:T.Vector3,width:number,height:number,depth:number,mat:T.Material){
  const obj=mesh(parent,new T.SphereGeometry(1,36,20),mat);
  obj.position.copy(at);obj.scale.set(width,height,depth);
  return obj;
}
function geometry(v:T.Vector3[],indices:number[],uv:number[]){
  const geo=new T.BufferGeometry().setFromPoints(v);
  geo.setIndex(indices);
  geo.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  geo.computeVertexNormals();
  return geo;
}

// Make a closed solid from the fitted structural midsurface. The edge
// has independent normals, unlike a rounded interpolation of both faces.
function shell(p:Part){
  const add=p.name==="bridge"||p.name==="bass-bar";
  const n=p.vertices.length,v=p.vertices.map(q=>q.clone()),tri=p.faces.slice();
  if(add){
    const edges=new Map<number,[number,number]>();
    for(let j=0;j<n;j++){
      const normal=p.name==="bridge"?new V(0,1,0):p.normals[j]!;
      v[j]!.addScaledVector(normal,p.depth/2);
      v.push(p.vertices[j]!.clone().addScaledVector(normal,-p.depth/2));
    }
    for(let i=0;i<p.faces.length;i+=3){
      const [x,y,z]=p.faces.slice(i,i+3) as Triple;
      tri.push(z+n,y+n,x+n);
      for(const [a,b] of [[x,y],[y,z],[z,x]] as const){
        const key=Math.min(a,b)*n+Math.max(a,b);
        if(!edges.delete(key))edges.set(key,[a,b]);
      }
    }
    for(const [a,b] of edges.values()){
      const i=v.length;
      v.push(v[a]!,v[a+n]!,v[b+n]!,v[b]!);
      tri.push(i,i+1,i+2,i,i+2,i+3);
    }
  }
  return geometry(v,tri,v.flatMap(q=>p.name==="bridge"?
    [.51+q.x/.061,(q.z-.009+(q.y+.123)*.43)/.057]:[.5+q.z*6+q.x*2.5,.57+q.y*1.75]));
}

function loft(parent:T.Group,rings:T.Vector3[][],m:T.Material){
  const v=rings.flat(),ix:number[]=[],uv:number[]=[];
  const n=rings[0]!.length;
  for(let i=0;i<rings.length;i++)for(let j=0;j<n;j++){
    const a=i*n+j,b=i*n+(j+1)%n;
    if(i)ix.push(a-n,a,b,b,b-n,a-n);
    uv.push(.5+v[a]!.x*7+v[a]!.z*1.8,.5+v[a]!.y*1.3);
  }
  for(let i=2;i<n;i++){
    const k=v.length-n;
    ix.push(0,i-1,i,k,k+i,k+i-1);
  }
  return mesh(parent,geometry(v,ix,uv),m);
}
const series=<T>(n:number,at:(u:number,i:number)=>T)=>Array.from({length:n},(_,i)=>at(i/(n-1),i));
const loop=(at:(t:number)=>T.Vector3,n=40)=>Array.from({length:n},(_,i)=>at(2*PI*i/n));

// Merge only immobile pieces. Strings, player and bow have their own transforms.
function bake(group:T.Group){
  const groups=new Map<T.Material,T.BufferGeometry[]>();
  for(const piece of [...group.children]){
    if(!(piece instanceof T.Mesh)||Array.isArray(piece.material))continue;
    const m:T.Material=piece.material;
    if(!groups.has(m))groups.set(m,[]);
    piece.updateMatrix();
    const geo=piece.geometry.clone().applyMatrix4(piece.matrix);
    groups.get(m)!.push(geo.index?geo.toNonIndexed():geo);
    group.remove(piece);
    piece.geometry.dispose();
  }
  for(const [m,items] of groups){
    const geo=mergeGeometries(items);
    if(!geo)throw Error("Incompatible fitting surfaces");
    mesh(group,geo,m);
    for(const g of items)g.dispose();
  }
}

export function fingerboard(setup:Setup){
  const nut=point(setup.nut[2]!),base=point(setup.bridge[2]!);
  const slope=setup.bridge.reduce((a,r,i)=>a+point(r).z-point(setup.nut[i]!).z,0)/4/(nut.y-base.y);
  const end=nut.y-.305/Math.sqrt(1+slope*slope);
  const section=(y:number)=>{
    const u=clamp((nut.y-y)/(nut.y-end),0,1),r= .01225+.01025*u;
    const crown=.038-sqrt(.038**2-r*r);
    const top=(nut.y-y)*slope-.0005-.004*u;
    const floor=top-crown-.006;
    const depth=.019+.001*(y-.101)/(nut.y-.101)+.021*clamp(1-(y-.101)/.024,0,1);
    return {r,top,crown,floor,depth};
  };
  return {section,nut,end};
}

function fittings(group:T.Group,setup:Setup,wood:T.Material,black:T.Material,silver:T.Material,
                  trim:T.Material,gut:T.Material){
  const {section,nut,end}=fingerboard(setup);
  const neck=nut.y;
  // Curved fingerboard above the maple grip, including the overhang.
  loft(group,series(30,u=>{
    const y=end+(neck-end)*u,{r,top,floor}=section(y);
    return [...series(32,f=>{
      const x=(2*f-1)*r;
      return new V(x,y,top-.038+sqrt(.038**2-x*x));
    }),...series(12,f=>new V(.99*r*(1-2*f),y,floor+.001*sin(PI*f)))];
  }),black);
  loft(group,series(40,u=>{
    const y=.098+u*(neck-.098),{floor,r,depth}=section(y);
    return series(33,s=>new V(r*cos(s*PI),y,floor+.00025-depth*sin(s*PI)));
  }),wood);
  const n=section(neck);
  oval(group,new V(0,neck+.0015,n.top-.0036),.0134,.0025,.0044,black);
  // U-section peg box, receding behind the plane of the nut.
  const bed=(y:number)=>n.floor-.23*(y-neck);
  loft(group,series(32,u=>{
    const y=neck+.089*u,r=.0114-.0032*u+.0025*cos(PI*u)**4,z=bed(y);
    return [[1,0],[.97,.004],[.66,.004],[.58,-.010],[0,-.012],[-.58,-.010],[-.66,.004],
            [-.97,.004],[-1,0],[-.85,-.014],[-.53,-.018],[0,-.019],[.53,-.018],[.85,-.014]]
      .map(([x,h])=>new V(x!*r,y,z+h!));
  }),wood);
  const ys=[.014,.054,.072,.034];
  for(let i=0;i<4;i++){
    const y=neck+ys[i]!,z=bed(y)-.003,side=i<2?-1:1;
    rod(group,new V(-.018*side,y,z),new V(.024*side,y,z),.0032,black,.0041);
    rod(group,new V(.019*side,y,z),new V(.021*side,y,z),.0044,trim);
    oval(group,new V(.030*side,y,z),.011,.0095,.00365,black).rotation.x=(i%3-1)*.64;
    oval(group,new V(.0408*side,y,z),.0018,.002,.002,silver);
    line(group,[point(setup.nut[i]!),new V(setup.nut[i]![0],neck+.003,0),
      new V(.0017*(i-1.5),y,z+.0034)],.00032,silver);
  }
  // The volute is carved on either side of the head. It tapers into the eye.
  const cy=neck+.102,cz=bed(cy)-.003;
  oval(group,new V(0,cy-.001,cz),.011,.021,.018,wood);
  for(const side of [-1,1]){
    const spiral=series(104,u=>{
      const a=-2.38+u*3.65*PI,r=.0195*(1-u)**1.26+.0013;
      return new V(side*(.0067+.008*u),cy+1.13*r*cos(a),cz+r*sin(a));
    });
    line(group,spiral,.0032,wood,100);
    line(group,spiral.map(p=>p.clone().add(new V(side*.00308,0,0))),.00036,trim,100);
    rod(group,new V(.012*side,cy,cz),new V(.017*side,cy,cz),.004,wood,.0046);
  }

  // Tailpiece, saddle, two legs of the tailgut and the end button.
  const saddles=setup.bridge.map((at,i)=>{
    const b=point(at),x=(i-1.5)*.0105,z=.0392-.0043*(x/.02)**2;
    return new V(x,b.y-Math.sqrt(.0625**2-(b.x-x)**2-(b.z-z)**2),z);
  });
  const tailY=saddles.reduce((sum,s)=>sum+s.y,0)/4+.004;
  const tail=(u:number)=>new V(0,tailY-(.291+tailY)*u,.035-.026*u+.002*sin(PI*u));
  loft(group,series(35,u=>{
    const p=tail(u),r=.0087+.013*(1-u)**3+.0016*u**6;
    return loop(t=>new V(r*cos(t),p.y,p.z+.0037*sin(t)-.22*r*cos(t)**2));
  }).reverse(),black);
  for(const delta of [.007,.0088]){
    const p=tail(delta);
    line(group,series(26,u=>new V(.04*(u-.5),p.y-.004,p.z+.0037-.0045*(2*u-1)**2)),.00056,trim);
  }
  // A maker's plate let into the curved ebony rather than a camera label.
  // Its crown follows each cross-section, 0.22 mm proud of the surface.
  const page=document.createElement("canvas");
  page.width=1024;page.height=256;
  const g=page.getContext("2d")!;
  g.fillStyle="#d8a75c";g.fillRect(0,0,1024,256);
  g.fillStyle="#372010";g.fillRect(9,9,1006,238);
  g.fillStyle="#ffdfa3";g.fillRect(15,15,994,226);
  g.fillStyle="#301909";g.font="bold 169px Georgia, serif";g.textAlign="center";
  g.fillText("FrankenSim",512,185,845);
  const enamel=new T.CanvasTexture(page);
  enamel.colorSpace=T.SRGBColorSpace;enamel.anisotropy=8;
  const badge=new T.MeshStandardMaterial({map:enamel,metalness:.47,roughness:.32});
  badge.name="maker";
  const path:T.Vector3[]=[],uv:number[]=[],faces:number[]=[];
  const at=(s:number,t:number)=>{
    const u=.71-.38*s,x=.0098*(.5-t),r=.0087+.013*(1-u)**3+.0016*u**6;
    const p=tail(u);
    p.x=x;p.z+=.0037*sqrt(1-(x/r)**2)-.22*x*x/r+.00022;
    return p;
  };
  for(let i=0;i<=32;i++)for(let j=0;j<=10;j++){
    const k=path.length;
    path.push(at(i/32,j/10));uv.push(i/32,j/10);
    if(i&&j)faces.push(k-12,k-1,k,k-12,k,k-11);
  }
  mesh(group,geometry(path,faces,uv),badge);
  for(const t of [.055,.945])oval(group,at(t,.5),.00076,.00076,.00058,trim);
  for(const side of [-1,1]){
    line(group,[new V(.006*side,-.286,.006),new V(.004*side,-.304,.004),
      new V(.005*side,-.307,-.018),new V(0,-.307,-.024)],.00091,gut);
  }
  rod(group,new V(0,-.300,-.020),new V(0,-.311,-.020),.004,black,.006);
  rod(group,new V(0,-.310,-.020),new V(0,-.3115,-.020),.0056,trim);
  rod(group,new V(-.015,-.303,.001),new V(.015,-.303,.001),.003,black);
  for(let i=0;i<4;i++){
    const p=saddles[i]!;
    const w=point(setup.bridge[i]!);
    const tie=p.clone().add(new V(0,-.007,-.0032));
    rod(group,w,p,setup.radii[i]!,silver);
    rod(group,p,tie,.00053,gut);
    oval(group,tie,.00165,.0024,.0016,trim);
  }
  bake(group);
}

// The same surfaces are used in both materials. Hardware details beyond the
// shell and beam sections illustrate the shape, not additional inertial terms.
export async function carve(setup:Setup){
  const [parts,[front,back]]=await Promise.all([assembly(),varnishes()]);
  const top=new T.Group(),bottom=new T.Group(),ribs=new T.Group(),internal=new T.Group();
  const neck=new T.Group(),foot=new T.Group(),wood=new T.Group();
  wood.add(top,bottom,ribs,neck,foot,internal);
  const bare=bridgeMap();
  const metal=new T.MeshStandardMaterial({color:0xe5d9c5,roughness:.26,metalness:.76,side:T.DoubleSide});
  const trim=new T.MeshStandardMaterial({color:0xe9b867,roughness:.25,metalness:.71,side:T.DoubleSide});
  const ebony=new T.MeshPhysicalMaterial({color:0x170f0f,roughness:.52,roughnessMap:front.roughnessMap,
    clearcoat:.32,clearcoatRoughness:.25,side:T.DoubleSide});
  const gut=new T.MeshStandardMaterial({color:0x241110,roughness:.55,side:T.DoubleSide});
  const maple=new T.MeshStandardMaterial({color:0xf9d7a4,map:bare,roughness:.63,side:T.DoubleSide});
  const shadow=new T.MeshStandardMaterial({color:0x371f0d,map:bare,roughness:.94,side:T.BackSide});
  front.color.setHex(0xfce2c8);front.clearcoatRoughness=.42;
  const factor=1.78;
  const display=parts.map(p=>({...p,vertices:p.vertices.map(v=>v.clone().multiplyScalar(factor))}));
  top.scale.setScalar(1/factor);bottom.scale.setScalar(1/factor);
  plate(top,display,true,front);
  const inside=plate(bottom,display,false,back);
  const wall=mesh(bottom,inside.piece.geometry,shadow);
  wall.position.z=.003;
  for(const p of parts){
    if(p.name==="rib")mesh(ribs,shell(p),back);
    if(p.name==="bridge")mesh(foot,shell(p),maple);
    if(p.name==="soundpost"||p.name==="bass-bar")mesh(internal,shell(p),maple);
  }
  const ribsPart=parts.find(p=>p.name==="rib")!;
  const rim=ribsPart.vertices.filter((_,i)=>i%8===0);
  for(const j of [0,7]){
    const course=rim.map((_,i)=>{
      const p=ribsPart.vertices[i*8+j]!.clone();
      return p.lerp(new V(0,-.105,-.02),.027).add(new V(0,0,j? .002:-.002));
    });
    mesh(internal,new T.TubeGeometry(new T.CatmullRomCurve3(course,true),420,.0026,10,true),maple);
  }
  // Fit the end blocks inside the measured rib. Its outer curve is
  // several millimetres lower than the top of the fingerboard root.
  for(const [y,w] of [[.092,.050],[-.293,.045]] as const){
    loft(internal,series(23,f=>{
      const x=(f-.5)*w;
      const near=rim.filter(q=>Math.sign(q.y)===Math.sign(y)&&Math.abs(q.y-y)<.016)
        .reduce((a,b)=>Math.abs(a.x-x)<Math.abs(b.x-x)?a:b);
      const edge=near.y-Math.sign(y)*.001;
      const inner=y-Math.sign(y)*.009;
      return [new V(x,inner,-.0036),new V(x,edge,-.0036),
        new V(x,edge,-.0365),new V(x,inner,-.0365)];
    }),maple);
  }
  const scroll=back.clone();
  scroll.color.setHex(0xd99461);
  fittings(neck,setup,scroll,ebony,metal,trim,gut);
  const items=new Map<T.Mesh,T.Material>();
  const alloy=new T.MeshPhysicalMaterial({color:0xf6bf62,metalness:.91,roughness:.27,
    clearcoat:.09,clearcoatRoughness:.23,side:T.DoubleSide});
  const burnished=alloy.clone();burnished.color.setHex(0xc58844);burnished.roughness=.42;
  wood.traverse(obj=>{if(obj instanceof T.Mesh&&obj!==wall&&!Array.isArray(obj.material)&&obj.material.name!=="maker")items.set(obj,obj.material)});
  function material(gold:boolean){
    for(const [piece,original] of items)piece.material=gold?(original===ebony||original===back?burnished:alloy):original;
  }
  function open(cut:boolean){
    top.visible=foot.visible=neck.visible=!cut;
    wall.visible=!cut;
    inside.piece.material=cut?maple:items.get(inside.piece)!;
    for(const p of ribs.children)if(p instanceof T.Mesh)p.material=cut?maple:items.get(p)!;
  }
  return {wood,parts,ebony,metal,alloy,material,open,ribs,top,bottom,foot,neck,internal};
}
