// The drawn set, in metres: +x to the player's right, +y up, the audience towards -z.
// Radii, depths, cymbal profiles and the places of the pieces come from geometry.json, which
// copies the descriptions the solver reads. What is drawn stands where it was heard.
import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type {KitField} from "../live/mix";
import {alongWire,wireRow} from "./surface";
import {assemble,bar,box,drawing,group,line,material,mesh,peg,section,tau,up,v} from "../steinwayCraft";
import geometry from "./geometry.json";
import controller from "../../../../data/instruments/descriptions/drums/controller.json" with {type:"json"};
import {Lingering,Section,tonesOver,type Hollow} from "./air";
import {packedNormals} from "../packedNormals";
import type {Station} from "./technique";

export type Piece="kick"|"snare"|"tom-12"|"tom-14"|"hihat"|"splash"|"crash"|"ride"|"kettle-low"|"kettle-high"|"bongo-macho"|"bongo-hembra";
type Place={at:T.Vector3;normal:T.Vector3};
const place=(x:number,y:number,z:number,nx=0,ny=1,nz=0):Place=>({at:v(x,y,z),normal:v(nx,ny,nz).normalize()});

// Centre of the struck surface and the way it faces.
export const places=Object.fromEntries(Object.entries(geometry.places).map(([k,p])=>
  [k,{at:v(p[0],p[1],p[2]),normal:v(p[3],p[4],p[5]).normalize()}])) as Record<Piece,Place>;

// A struck surface is a polar mesh. A trace stores each shape at the same points, so a shape's
// amplitude moves the drawn surface without interpolation: RINGS circles from the inner radius to
// the rim, SPOKES points on each.
export const RINGS=24,SPOKES=72;
export type Surface={
  mesh:T.Mesh;radius:number;inner:number;
  /** Displacement [m, drawn] of every point, ring by ring from the inside. */
  move(field:ArrayLike<number>|null,gain:number):void;
  colour(field:ArrayLike<number>|null,scale:number,linger?:boolean):void;
  /** Height of the surface at rest, `r` metres from its centre, in the mesh's own frame. */
  height(r:number):number;
  /** Interpolate the displacement at a bearing in solver coordinates. */
  lift(x:number,y:number):number;
  /** Draw only the half centred on one spoke, or the whole again. */
  cut(spoke:number|null):void;
};

function surface(parent:T.Object3D,mat:T.MeshStandardMaterial,radius:number,inner:number,rest:(r:number)=>number):Surface{
  const count=RINGS*SPOKES+(inner?0:1);
  const p=new T.BufferAttribute(new Float32Array(count*3),3).setUsage(T.DynamicDrawUsage);
  const c=new T.BufferAttribute(new Float32Array(count*3).fill(1),3).setUsage(T.DynamicDrawUsage);
  const uv=new T.BufferAttribute(new Float32Array(count*2),2);
  const flat=new Float32Array(count);
  const cells:number[]=[],lies:number[]=[]; // the spoke each triangle starts at
  for(let j=0;j<RINGS;j++){
    // Finer towards a hole's edge is not needed; even steps keep the shapes easy to compare.
    const r=inner?inner+(radius-inner)*j/(RINGS-1):radius*(j+1)/RINGS;
    for(let i=0;i<SPOKES;i++){
      const a=tau*i/SPOKES,k=j*SPOKES+i,n=j*SPOKES+(i+1)%SPOKES;
      flat[k]=rest(r);
      // The solver looks at its film from outside: its x is ours, its y points away from the player.
      p.setXYZ(k,r*Math.cos(a),flat[k]!,-r*Math.sin(a));
      uv.setXY(k,.5+.5*r/radius*Math.cos(a),.5-.5*r/radius*Math.sin(a));
      if(j){cells.push(k-SPOKES,k,n-SPOKES,k,n,n-SPOKES);lies.push(i,i);}
      else if(!inner){cells.push(count-1,k,n);lies.push(i);}
    }
  }
  if(!inner){flat[count-1]=rest(0);p.setXYZ(count-1,0,flat[count-1]!,0);uv.setXY(count-1,.5,.5);}
  const g=new T.BufferGeometry();
  g.setIndex(cells);g.setAttribute("position",p);g.setAttribute("uv",uv);g.setAttribute("color",c);
  const updateNormals=packedNormals(g);
  updateNormals();
  g.boundingSphere=new T.Sphere(v(),radius*1.2);
  const m=mesh(parent,g,mat),index=g.getIndex()!,whole=Uint32Array.from(cells);
  const lingering=new Lingering(count);
  // A film is held at its edge. The solver's last cell reaches across the edge and would lift it, 60 times enlarged.
  const moving=(field:ArrayLike<number>|null,i:number)=>!field||!inner&&i>=(RINGS-1)*SPOKES&&i<RINGS*SPOKES?0:field[i]??0;
  let still=true,shown:number|null=null;
  return {mesh:m,radius,inner,height:rest,
    lift(x,y){
      if(still)return 0;
      const f=(Math.atan2(y,x)/tau+1)*SPOKES,i=Math.floor(f),s=f-i;
      const h=(j:number,k:number)=>{
        const n=j<0?count-1:j*SPOKES+k%SPOKES;
        return p.getY(n)-flat[n]!;
      };
      const ring=(j:number)=>h(j,i)*(1-s)+h(j,i+1)*s;
      const r=T.MathUtils.clamp((Math.hypot(x,y)-inner)/(radius-inner)*(inner?RINGS-1:RINGS)-(inner?0:1),inner?0:-1,RINGS-1);
      const a=Math.floor(r);
      return T.MathUtils.lerp(ring(a),ring(Math.min(a+1,RINGS-1)),r-a);
    },
    cut(spoke){
      if(spoke===shown)return;
      shown=spoke;
      // The half that stays goes first; the rest follows undrawn, so the normals still see it.
      let first=0,last=whole.length;
      for(let t=0;t<whole.length;t+=3){
        const keep=spoke===null||(lies[t/3]!-spoke+1.25*SPOKES)%SPOKES<SPOKES/2;
        const to=keep?first:last-3;
        for(let i=0;i<3;i++)index.setX(to+i,whole[t+i]!);
        if(keep)first+=3;else last-=3;
      }
      g.setDrawRange(0,first);index.needsUpdate=true;
    },
    move(field,gain){
      if(!field&&still)return;
      still=!field;
      for(let i=0;i<count;i++)p.setY(i,flat[i]!+gain*moving(field,i));
      p.needsUpdate=true;updateNormals();
    },
    colour(field,scale,linger=false){
      lingering.begin(linger);
      const tone=tonesOver((m.material as T.MeshStandardMaterial).color);
      for(let i=0;i<count;i++){
        const tint=tone(lingering.share(i,scale*moving(field,i)));
        c.setXYZ(i,tint.r,tint.g,tint.b);
      }
      c.needsUpdate=true;
    }};
}

const once=<X>(make:()=>X)=>{let made:X|undefined;return ()=>made??=make();};
// One seed per texture: the same drum on every visit.
function noise(seed:number){
  let s=seed>>>0;
  return()=>{s=Math.imul(s^s>>>15,0x2c1b3c6d)+0x9e3779b9>>>0;return ((s^s>>>13)>>>0)/4294967296;};
}

const PLATE=1024;
/** How far each pixel of a round plate's picture lies from its middle, in pixels. */
const reaches=once(()=>{
  const n=PLATE,far=new Float32Array(n*n);
  for(let y=0;y<n;y++)for(let x=0;x<n;x++)far[y*n+x]=Math.sqrt((x+.5-n/2)**2+(y+.5-n/2)**2);
  return far;
});
/** A random profile along the radius with the given mean slope. Waves shorter than about four times `soft` pixels are smoothed away. */
function turned(r:()=>number,soft:number,slope:number){
  const length=PLATE,raw=Float32Array.from({length},()=>r()-.5),h=new Float32Array(length),reach=Math.ceil(3.5*soft);
  const weight=Float32Array.from({length:2*reach+1},(_,i)=>Math.exp(-(((i-reach)/soft)**2)/2));
  for(let i=0;i<length;i++)for(let k=-reach;k<=reach;k++)h[i]!+=weight[k+reach]!*raw[(i+k+length)%length]!;
  let square=0;
  for(let i=1;i<length;i++)square+=(h[i]!-h[i-1]!)**2;
  const gain=slope/Math.sqrt(square/(length-1));
  return h.map(x=>x*gain);
}
/** Bronze as a lathe and a hammer leave it, heights in pixels of the picture. The turning marks are never finer than the
 * picture can hold: those would beat against its grid and draw fans that no cymbal has. */
function lathedBronze(seed:number,brilliant:number,radius:number){
  const n=PLATE,h=new Float32Array(n*n),r=noise(seed),far=reaches(),mm=n/2/(1000*radius),steep=8;
  const fine=turned(r,Math.max(1.15,.27*mm),.030),bands=turned(r,2.5*mm,.011),broad=turned(r,9*mm,.010);
  const profile=fine.map((x,i)=>x+bands[i]!+broad[i]!);
  for(let i=0;i<h.length;i++){const q=far[i]!,k=Math.floor(q);h[i]=profile[k]!+(q-k)*(profile[k+1]!-profile[k]!);}
  // Hammer marks, about a centimetre across and shallow: round, so each is one curve across times the same curve down.
  const across=new Float32Array(n);
  for(let k=0;k<520*(radius/.254)**2;k++){
    const a=r()*tau,q=(.27+.69*Math.sqrt(r()))*n/2,cx=n/2+q*Math.cos(a),cy=n/2+q*Math.sin(a),w=(4.5+4*r())*mm,deep=w*(.016+.045*r()**2);
    const left=Math.max(0,cx-3*w|0),right=Math.min(n,Math.ceil(cx+3*w)),bottom=Math.min(n,Math.ceil(cy+3*w));
    for(let x=left;x<right;x++)across[x]=Math.exp(-(((x-cx)/w)**2));
    for(let y=Math.max(0,cy-3*w|0);y<bottom;y++){
      const down=deep*Math.exp(-(((y-cy)/w)**2)),row=y*n;
      for(let x=left;x<right;x++)h[row+x]!-=down*across[x]!;
    }
  }
  // The slopes are written `steep` times too large, so that eight bits hold them, and the material takes that back.
  const normal=drawing(n,n,p=>{
    const d=p.createImageData(n,n);
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const gx=(h[y*n+Math.min(n-1,x+1)]!-h[y*n+Math.max(0,x-1)]!)*steep/2;
      const gy=(h[Math.min(n-1,y+1)*n+x]!-h[Math.max(0,y-1)*n+x]!)*steep/2;
      const s=1/Math.sqrt(gx*gx+gy*gy+1),k=4*(y*n+x);
      d.data[k]=127.5-127.5*gx*s;d.data[k+1]=127.5+127.5*gy*s;d.data[k+2]=127.5+127.5*s;d.data[k+3]=255;
    }
    p.putImageData(d,0,0);
  });
  normal.colorSpace=T.NoColorSpace;
  const m=new T.MeshPhysicalMaterial({color:brilliant>.5?0xe9bd72:0xd3a058,metalness:1,roughness:.30-.1*brilliant,
    normalMap:normal,normalScale:new T.Vector2(1/steep,1/steep),side:T.DoubleSide,vertexColors:true,clearcoat:.14,clearcoatRoughness:.3});
  return m;
}

/** Overlapping shallow dimples, as a round hammer leaves them; the tile repeats without a seam. */
function beaten(seed:number,across=8,down=2){
  const n=512,h=new Float32Array(n*n),r=noise(seed);
  for(let k=0;k<620;k++){
    const cx=r()*n,cy=r()*n,w=13+7*r(),deep=.7+.6*r(),reach=Math.ceil(2.2*w);
    for(let j=-reach;j<=reach;j++)for(let i=-reach;i<=reach;i++){
      const y=(Math.floor(cy)+j+n)%n,x=(Math.floor(cx)+i+n)%n;
      h[y*n+x]!-=deep*Math.exp(-(i*i+j*j)/(w*w));
    }
  }
  const map=drawing(n,n,p=>{
    const d=p.createImageData(n,n);
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const gx=2.2*(h[y*n+(x+1)%n]!-h[y*n+(x+n-1)%n]!),gy=2.2*(h[((y+1)%n)*n+x]!-h[((y+n-1)%n)*n+x]!),s=1/Math.hypot(gx,gy,1),k=4*(y*n+x);
      d.data[k]=127.5-127.5*gx*s;d.data[k+1]=127.5+127.5*gy*s;d.data[k+2]=127.5+127.5*s;d.data[k+3]=255;
    }
    p.putImageData(d,0,0);
  });
  map.colorSpace=T.NoColorSpace;map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(across,down);
  return map;
}

function sparkle(base:number,flake:number,seed:number){
  const r=noise(seed);
  const map=drawing(1024,1024,p=>{
    p.fillStyle="#"+base.toString(16).padStart(6,"0");p.fillRect(0,0,1024,1024);
    const c=new T.Color(flake),d=new T.Color(base);
    for(let i=0;i<30000;i++){
      const t=d.clone().lerp(c,.2+.8*r()**2);
      p.fillStyle=`#${t.getHexString()}`;
      const s=1+2.2*r();p.fillRect(r()*1024,r()*1024,s,s);
    }
  });
  map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(4,1);
  return new T.MeshPhysicalMaterial({map,metalness:.35,roughness:.36,clearcoat:1,clearcoatRoughness:.05});
}

function coated(seed:number,tone:number){
  const r=noise(seed);
  const map=drawing(1024,1024,p=>{
    p.fillStyle="#"+tone.toString(16).padStart(6,"0");p.fillRect(0,0,1024,1024);
    // Where sticks land the coat greys first.
    for(let i=0;i<5200;i++){
      const a=r()*tau,q=170*Math.sqrt(-2*Math.log(1-r()*.999));
      p.fillStyle=`rgba(72,69,62,${.012+.05*r()**3})`;
      p.beginPath();p.arc(512+q*Math.cos(a),512+q*Math.sin(a),2+8*r(),0,tau);p.fill();
    }
  });
  return new T.MeshPhysicalMaterial({map,roughness:.74,vertexColors:true,side:T.DoubleSide,sheen:.12});
}

/** Milky polyester, as kettledrums carry it: clouded like calfskin, with a satin shine and no spray coat. */
function milky(seed:number){
  const r=noise(seed);
  const map=drawing(1024,1024,p=>{
    p.fillStyle="#e2dac6";p.fillRect(0,0,1024,1024);
    for(let i=0;i<420;i++){
      const s=30+190*r()**2,x=r()*1024,y=r()*1024;
      const g=p.createRadialGradient(x,y,0,x,y,s);
      g.addColorStop(0,r()>.5?"rgba(150,128,92,.05)":"rgba(255,252,240,.06)");g.addColorStop(1,"rgba(190,170,130,0)");
      p.fillStyle=g;p.fillRect(x-s,y-s,2*s,2*s);
    }
    // The film darkens towards its collar, where no light comes back out of the bowl.
    const g=p.createRadialGradient(512,512,300,512,512,512);
    g.addColorStop(0,"rgba(120,96,62,0)");g.addColorStop(1,"rgba(120,96,62,.20)");p.fillStyle=g;p.fillRect(0,0,1024,1024);
  });
  return new T.MeshPhysicalMaterial({map,roughness:.40,vertexColors:true,side:T.DoubleSide,clearcoat:.35,clearcoatRoughness:.22});
}

function hide(seed:number){
  const r=noise(seed);
  const map=drawing(1024,1024,p=>{
    p.fillStyle="#ecd9b4";p.fillRect(0,0,1024,1024);
    for(let i=0;i<900;i++){
      const s=20+130*r()**2,x=r()*1024,y=r()*1024;
      const g=p.createRadialGradient(x,y,0,x,y,s);
      g.addColorStop(0,r()>.45?"rgba(176,129,70,.055)":"rgba(255,246,222,.07)");g.addColorStop(1,"rgba(200,150,90,0)");
      p.fillStyle=g;p.fillRect(x-s,y-s,2*s,2*s);
    }
  });
  return new T.MeshPhysicalMaterial({map,roughness:.55,vertexColors:true,side:T.DoubleSide,clearcoat:.15,clearcoatRoughness:.5});
}

function staves(seed:number){
  const r=noise(seed);
  const map=drawing(1024,512,p=>{
    for(let i=0;i<16;i++){
      const t=new T.Color(0x8f4a22).lerp(new T.Color(0xc77d3c),r());
      p.fillStyle=`#${t.getHexString()}`;p.fillRect(i*64,0,65,512);
      for(let k=0;k<46;k++){
        p.strokeStyle=`rgba(60,24,8,${.05+.16*r()})`;p.lineWidth=.6+1.5*r();
        const x=i*64+64*r();p.beginPath();p.moveTo(x,0);p.bezierCurveTo(x+6*r()-3,170,x+8*r()-4,340,x+6*r()-3,512);p.stroke();
      }
      p.fillStyle="rgba(28,10,4,.6)";p.fillRect(i*64,0,1.6,512);
    }
  });
  map.wrapS=T.RepeatWrapping;
  return new T.MeshPhysicalMaterial({map,roughness:.34,clearcoat:.8,clearcoatRoughness:.12});
}

/** Turned wood under a thin lacquer. Its grain runs along the stick: `u` goes once round, `v` from end to end. */
function grained(colour:number,seed:number){
  const r=noise(seed),wide=256,long=1024;
  const map=drawing(wide,long,p=>{
    p.fillStyle="#fff";p.fillRect(0,0,wide,long);
    const streak=(x:number,from:number,to:number,sway:number)=>{
      // Drawn a turn to either side as well, so that the picture closes round the stick.
      for(const turn of [-wide,0,wide]){p.beginPath();p.moveTo(x+turn,from);p.bezierCurveTo(x+turn+sway,from+(to-from)/3,x+turn-sway,from+2*(to-from)/3,x+turn+.4*sway,to);p.stroke();}
    };
    for(let i=0;i<34;i++){p.strokeStyle=`rgba(150,92,40,${.03+.07*r()})`;p.lineWidth=3+9*r();streak(wide*r(),-20,long+20,14*r()-7);}
    for(let i=0;i<520;i++){const from=long*r();p.strokeStyle=`rgba(104,58,22,${.06+.16*r()})`;p.lineWidth=.5+.7*r();streak(wide*r(),from,from+18+90*r(),3*r()-1.5);}
  });
  map.wrapS=T.RepeatWrapping;map.anisotropy=8;
  return new T.MeshPhysicalMaterial({map,color:colour,roughness:.5,clearcoat:.35,clearcoatRoughness:.3});
}

/** Every part that the gold edition replaces, film, wire and bronze, also knows its look in gold. */
/** `mirrored` is what gold sees around it, made when the first gold part is asked for. */
export function finishes(mirrored?:()=>T.Texture,strength=1){
  const around=()=>mirrored?{envMap:mirrored(),envMapIntensity:strength}:{};
  const golden=new Map<T.Material,()=>T.Material>();
  const either=<M extends T.Material>(plain:M,metal:()=>T.Material)=>{golden.set(plain,once(metal));return plain;};
  const chrome=new T.MeshPhysicalMaterial({color:0xf1f4f5,metalness:1,roughness:.12});
  const steel=material(0xb9c2c6,.3,.9),rubber=material(0x17181a,.82),felt=material(0x3a3d42,.96);
  const lacquer=sparkle(0x5d0d16,0xffb48a,7),maple=material(0xd2a36c,.5);
  const hoopWood=new T.MeshPhysicalMaterial({color:0x5a0c14,roughness:.28,clearcoat:1,clearcoatRoughness:.07});
  const copper=new T.MeshPhysicalMaterial({color:0xe39a68,metalness:1,roughness:.2,normalMap:beaten(61),normalScale:new T.Vector2(.13,.13)});
  const frame=material(0x24272b,.4,.65),deerskin=material(0xe8dcc3,.88),cord=material(0xcdb68c,.9);
  const hickory=grained(0xf0cf9c,29),beech=grained(0xe3c39f,31);
  const karat=(more:T.MeshPhysicalMaterialParameters={})=>new T.MeshPhysicalMaterial({color:0xffcf62,metalness:1,roughness:.17,side:T.DoubleSide,...around(),...more});
  // Rolled foil under tension has a satin face and is very slightly uneven; a turned cymbal keeps its grooves and hammer marks in any metal.
  const foil=once(()=>karat({roughness:.42,anisotropy:.3,vertexColors:true,normalMap:beaten(19,3,3),normalScale:new T.Vector2(.035,.035)}));
  // The film goes on over the edge and down the side, so its collar is of the same stuff.
  const collar=either(new T.MeshPhysicalMaterial({color:0xe9e8e2,roughness:.45,side:T.DoubleSide}),karat);
  const film=(n:number)=>either(coated(n,0xf2f0ea),foil),skin=(n:number)=>either(hide(n),foil),milk=(n:number)=>either(milky(n),foil);
  const bronze=(n:number,brilliant:number,radius:number)=>{const plain=lathedBronze(n,brilliant,radius);return either(plain,()=>{const c=plain.clone();c.color.set(0xffcf62);return Object.assign(c,around());});};
  const clear=either(new T.MeshPhysicalMaterial({color:0xf6f8fa,roughness:.12,transparent:true,opacity:.28,side:T.DoubleSide,
    depthWrite:false,vertexColors:true,clearcoat:1,clearcoatRoughness:.04}),foil);
  // Walls that have been cut open are seen from both sides.
  const cut=maple.clone();cut.side=T.DoubleSide;
  const lined=maple.clone();lined.vertexColors=true;
  return {cut,lined,chrome,steel,rubber,felt,lacquer,maple,hoopWood,copper,frame,hickory,beech,deerskin,cord,collar,clear,film,skin,milk,bronze,
    staves:staves(23),wire:material(0xd3d8da,.26,.9),golden,either,karat,foil};
}
export type Finishes=ReturnType<typeof finishes>;

function lathe(parent:T.Object3D,mat:T.Material,profile:number[][],n=96,from=0,span=tau){
  return mesh(parent,new T.LatheGeometry(profile.map(([r,y])=>new T.Vector2(r!,y!)),n,from,span),mat);
}

/** Where the film goes on over the edge of its shell. It has the film's own corners and begins half a millimetre
 *  under the film: where two meshes only share an edge, single pixels can fall between them. */
function band(parent:T.Object3D,m:Finishes,profile:number[][]){
  const [r,y]=profile[0]!,under=.0005*Math.sign(profile[1]![1]!-y!);
  return lathe(parent,m.collar,[[r!-.0005,y!+under],...profile],SPOKES);
}

/** A turned outline: the cubic through measured stations [radius, distance from the front] that never swings past one. */
function outlined(stations:number[][]){
  const R=stations.map(s=>s[0]!),Y=stations.map(s=>s[1]!),last=R.length-1;
  const rise=R.slice(1).map((r,i)=>(r-R[i]!)/(Y[i+1]!-Y[i]!));
  const slope=R.map((_,i)=>{const a=rise[Math.max(0,i-1)]!,b=rise[Math.min(last-1,i)]!;return a*b>0?2*a*b/(a+b):0;});
  /** The radius at a distance from the front; beyond the stations, that of the nearest. */
  const radius=(y:number)=>{
    let i=0;while(i<last-1&&Y[i+1]!<=y)i++;
    const h=Y[i+1]!-Y[i]!,t=Math.min(1,Math.max(0,(y-Y[i]!)/h)),w=1-t;
    return R[i]!*w*w*(1+2*t)+R[i+1]!*t*t*(3-2*t)+h*(slope[i]!*t*w*w-slope[i+1]!*t*t*w);
  };
  return{R,Y,last,rise,slope,radius};
}
/** Turn a solid piece of such an outline, `length` long. An ellipse of the same slope rounds each end that lies beyond
 *  its last station by no more than the radius there; any other end stays open, inside its neighbour. The points
 *  stray less than 4 micrometres from the curve, so no corner of it shows. */
function turnedSolid(parent:T.Object3D,mat:T.Material,stations:number[][],length:number,n=56){
  const {R,Y,last,rise,slope,radius}=outlined(stations);
  /** From the axis to just before the station of radius `r`, `deep` behind the end; `s` is the slope to meet. */
  const round=(r:number,deep:number,s:number)=>{
    if(deep<=0||deep>r)return [];
    const q=s*deep/r,u=q<.48?q/(1-q):.95,c=deep/(1-u),a=r/Math.sqrt(1-u*u),turn=Math.acos(u);
    return Array.from({length:16},(_,k)=>[a*Math.sin(turn*k/16),c*(1-Math.cos(turn*k/16))]);
  };
  const outline=round(R[0]!,Y[0]!,slope[0]!);
  for(let i=0;i<last;i++){
    const h=Y[i+1]!-Y[i]!,a=slope[i]!,b=slope[i+1]!,bend=Math.max(Math.abs(6*rise[i]!-4*a-2*b),Math.abs(2*a+4*b-6*rise[i]!))/h;
    const steps=Math.max(1,Math.ceil(h*Math.sqrt(bend/(8*4e-6))));
    for(let k=0;k<steps;k++){const y=Y[i]!+h*k/steps;outline.push([radius(y),y]);}
  }
  outline.push([R[last]!,Y[last]!],...round(R[last]!,length-Y[last]!,-slope[last]!).reverse().map(([r,y])=>[r!,length-y!]));
  const solid=lathe(parent,mat,outline,n),at=solid.geometry.getAttribute("position"),uv=solid.geometry.getAttribute("uv");
  for(let i=0;i<uv.count;i++)uv.setY(i,at.getY(i)/length);
  return solid;
}

/** Shade the inside of a round shell by the light that reaches it: all of it at its lower end, open or under a clear
 *  film, and a part through the film above. Without this a hollow drum looks like a flat board from below. */
function daylight(lining:T.Mesh,radius:number,depth:number,through=.25){
  const at=lining.geometry.getAttribute("position"),shade=new Float32Array(3*at.count);
  // How much of what a wall sees is the open end of its tube, at a distance z along it.
  const sees=(z:number)=>{const q=Math.max(0,z)/(2*radius);return(q*q+.5)/Math.sqrt(q*q+1)-q;};
  for(let i=0;i<at.count;i++){const down=-at.getY(i);shade.fill(Math.min(1,.16+1.68*(sees(depth-down)+through*sees(down))),3*i,3*i+3);}
  lining.geometry.setAttribute("color",new T.BufferAttribute(shade,3));
}

// Outer profiles run upwards, inner ones downwards, so that every face looks out of the solid.
// Parts are built with the struck surface at the origin facing +y, then stood in the room.
function stand(parent:T.Object3D,at:Place){
  const g=group(parent);
  g.position.copy(at.at);
  g.quaternion.setFromUnitVectors(up,at.normal);
  return g;
}

function drum(parent:T.Object3D,m:Finishes,which:"kick"|"snare"|"tom-12"|"tom-14",seed:number){
  const {radius:R,depth:D}=geometry.drums[which],kick=which==="kick";
  const g=stand(parent,places[which]),wall=kick?.0075:.0062,lugs={kick:8,snare:10,"tom-12":6,"tom-14":8}[which];
  const outer=R-.0012;
  // Bearing edges are turned to 45 degrees, so the films rest on a line and not on a face.
  const shell=lathe(g,which==="snare"?m.chrome:m.lacquer,[[outer-.0035,-D+.0006],[outer,-D+.006],[outer,-.006],[outer-.0035,-.0006]],128);
  const lining=lathe(g,m.lined,[[outer-.0035,-.0006],...Array.from({length:15},(_,i)=>[outer-wall,-.007-(D-.014)*i/14]),[outer-.0035,-D+.0006]],96);
  daylight(lining,R,D);
  const batter=surface(g,kick?m.film(seed+1):m.film(seed),R,0,()=>0);
  const reso=surface(g,kick?front(m):m.clear,R,0,()=>-D);
  const hardware=assemble(g,h=>{
    for(const s of [0,1]){
      // The lower hoop mirrors the upper one, so its outline is walked the other way round to face outwards too.
      const y=(q:number)=>s?-D-q:q,faced=(outline:number[][])=>s?outline.reverse():outline;
      if(kick){
        band(h,m,[[R,y(0)],[R+.002,y(-.004)],[R+.0024,y(-.017)]]);
        lathe(h,m.hoopWood,faced([[R+.003,y(-.016)],[R+.017,y(-.016)],[R+.0195,y(-.012)],[R+.0195,y(.018)],[R+.017,y(.022)],[R+.0055,y(.022)],[R+.003,y(.018)],[R+.003,y(-.016)]]),128);
      }else{
        band(h,m,[[R,y(0)],[R+.0022,y(-.004)],[R+.0026,y(-.012)]]);
        // A flanged hoop: the band around the film's hoop, then the lip the rim shots land on.
        const hoop=faced([[R+.0032,y(-.024)],[R+.0145,y(-.0235)],[R+.0145,y(-.0215)],[R+.0052,y(-.021)],[R+.0052,y(.0105)],
          [R+.0085,y(.0128)],[R+.0088,y(.0142)],[R+.0066,y(.0146)],[R+.0034,y(.0118)],[R+.0032,y(-.024)]]);
        if(which==="snare"&&s)gatedHoop(h,m,hoop,R,D);
        else lathe(h,m.chrome,hoop,128);
      }
    }
    for(let i=0;i<lugs;i++){
      const a=tau*(i+.5)/lugs,c=Math.cos(a),s=Math.sin(a),q=outer+.0135,on=(r:number,y:number)=>v(r*c,y,r*s);
      const casing=which==="snare"?D*.36:which==="tom-14"?.045:.052;
      const ends=which==="snare"?[[-D/2+casing/2,1],[-D/2-casing/2,-1]]:[[-.062,1],[-D+.062,-1]];
      if(which==="snare")peg(h,m.chrome,on(q,-D/2-casing/2),on(q,-D/2+casing/2),.0062,.0062,16);
      for(const [y,s1] of ends as [number,number][]){
        const head=s1>0?.017:-D-.017,tip=s1>0?(kick?.024:-.018):(kick?-D-.024:-D+.018);
        if(which!=="snare")peg(h,m.chrome,on(q,y-.5*casing*s1),on(q,y+.3*casing*s1),.0078,.0062,16);
        for(const t of which==="snare"?[-1,1]:[-.3])peg(h,m.chrome,on(outer-.001,y+.0*t-.2*casing*s1),on(q,y-.2*casing*s1),.0046,.0046,10);
        peg(h,m.chrome,on(q,y),on(q,tip+(kick?0:.004*s1)),.0025,.0025,8);
        if(kick){
          // A claw reaches over the wooden hoop and the rod draws it down.
          bar(h,m.chrome,on(R+.0045,s1>0?.0235:-D-.0235),on(R+.024,s1>0?.0235:-D-.0235),.016,.003,.0008);
          bar(h,m.chrome,on(R+.0222,s1>0?.0245:-D-.0245),on(R+.0222,s1>0?-.006:-D+.006),.016,.0028,.0008);
          peg(h,m.chrome,on(q,head+.006*s1),on(q,head+.016*s1),.0046,.0046,6);
        }else{
          peg(h,m.chrome,on(q,tip-.001*s1),on(q,tip+.004*s1),.0058,.0058,14);
          peg(h,m.chrome,on(q,tip+.004*s1),on(q,tip+.011*s1),.0034,.0034,4);
        }
      }
    }
    if(!kick){const a=.21;peg(h,m.chrome,v((outer-.002)*Math.cos(a),-D/2,(outer-.002)*Math.sin(a)),v((outer+.0016)*Math.cos(a),-D/2,(outer+.0016)*Math.sin(a)),.0062,.0062,20);}
  });
  const wires=which==="snare"?snareWires(g,m,D):undefined;
  const air=new Section(g,straight(outer-wall,D),[[outer,-D+.006],[outer,-.006],[outer-.0035,-.0006],[outer-wall,-.007],[outer-wall,-D+.007],[outer-.0035,-D+.0006],[outer,-D+.006]],m.cut);
  return {g,shell,lining,batter,reso,hardware,wires,open:opener(air,[shell,lining],[batter,reso])};
}
/** A hollow with a straight wall: the solver's cylinder as it is. */
const straight=(radius:number,depth:number):Hollow=>({radius,at:(across,down)=>[across*radius,down*depth]});
/** Cut a vessel open on the side of an eye given in the room, or close it. */
function opener(air:Section,walls:T.Object3D[],films:Surface[]){
  const eye=v();
  air.ends=films.map(film=>film.lift);
  return Object.assign((from:T.Vector3|null)=>{
    const spoke=from?air.face(air.group.parent!.worldToLocal(eye.copy(from))):null;
    air.group.visible=!!from;
    for(const w of walls)w.visible=!from;
    for(const f of films)f.cut(spoke);
  },{air});
}

function front(m:Finishes){
  // Printed on film, etched into gold: an etched line returns less light in the metal's own colour.
  const drawn=([ground,ring,name]:string[])=>drawing(1024,1024,p=>{
    p.fillStyle=ground!;p.fillRect(0,0,1024,1024);
    p.strokeStyle=ring!;p.lineWidth=16;p.beginPath();p.arc(512,512,452,0,tau);p.stroke();
    p.lineWidth=4;p.beginPath();p.arc(512,512,430,0,tau);p.stroke();
    p.translate(512,512);p.scale(-1,-1);
    p.fillStyle=name!;p.textAlign="center";p.textBaseline="middle";
    p.font="600 124px Fraunces, Georgia, serif";p.fillText("FrankenSim",0,-8);
    p.fillStyle=ring!;p.font="500 31px Inter, sans-serif";p.fillText("S O L V E D   F R O M   P H Y S I C S",0,92);
  });
  return m.either(new T.MeshPhysicalMaterial({map:drawn(["#f4f1e8","#7d1721","#1a1c20"]),roughness:.42,vertexColors:true,side:T.DoubleSide,
    clearcoat:.5,clearcoatRoughness:.16}),()=>{const etched=m.foil().clone();etched.map=drawn(["#ffffff","#8d6a35","#5c431d"]);return etched;});
}

type Outline=number[][];

/** The snare's lower hoop, cut away where the wires leave the drum on their way to the strainer and to the butt plate. */
function gatedHoop(h:T.Group,m:Finishes,hoop:Outline,R:number,D:number){
  const half=Math.asin(.0495/(R+.0088)),y=(q:number)=>-D+q;
  const left=[[R+.0032,y(.005)],[R+.0052,y(.005)],[R+.0052,y(.021)],[R+.0145,y(.0215)],[R+.0145,y(.0235)],[R+.0032,y(.024)],[R+.0032,y(.005)]];
  const face=(angle:number,end:boolean)=>{
    const f=end?-1:1,item=mesh(h,new T.ShapeGeometry(new T.Shape(hoop.map(([r,q])=>new T.Vector2(f*r!,q!)))),m.chrome);
    item.rotation.y=angle-Math.PI/2+(end?Math.PI:0);
  };
  for(const gate of [.25*tau,.75*tau]){
    lathe(h,m.chrome,left,14,gate-half,2*half);
    lathe(h,m.chrome,hoop,56,gate+half,tau/2-2*half);
    face(gate+half,false);face(gate+tau/2-half,true);
  }
}

/** A flat strap that follows a line drawn in the plane across the drum. */
function strap(h:T.Group,mat:T.Material,path:number[][],width:number,thick:number){
  const c=new T.SplineCurve(path.map(([x,y])=>new T.Vector2(x!,y!))).getPoints(36);
  const out=c.map((_,i)=>{const a=c[Math.max(0,i-1)]!,b=c[Math.min(c.length-1,i+1)]!;return new T.Vector2(a.y-b.y,b.x-a.x).setLength(thick/2);});
  const geo=new T.ExtrudeGeometry(new T.Shape([...c.map((p,i)=>p.clone().add(out[i]!)),...c.map((p,i)=>p.clone().sub(out[i]!)).reverse()]),{depth:width,bevelEnabled:false});
  geo.translate(0,0,-width/2);
  return mesh(h,geo,mat);
}

/** What holds one end of the wires to the shell: a plate that only clamps the strap, or the strainer, whose lever drops them. */
function wireHolder(h:T.Group,m:Finishes,s:number,lever:boolean,D:number){
  const O=geometry.drums.snare.radius-.0012,x=(q:number)=>s*(O+q),y=(q:number)=>-D+q;
  const screw=(q:number,at:number,z:number,r=.0031)=>{
    peg(h,m.chrome,v(x(q-.0006),y(at),z),v(x(q+.0019),y(at),z),r,r*.84,20);
    peg(h,m.frame,v(x(q+.0015),y(at),z),v(x(q+.0021),y(at),z),r*.46,r*.46,6);
  };
  const tall=lever?.070:.033,middle=.029+tall/2;
  box(h,m.chrome,x(.0014),y(middle),0,.0042,tall,.034,.0012);
  for(const z of lever?[0]:[-.0115,.0115])screw(.0035,.029+tall-.0055,z);
  // The strap is pinched between two plates.
  box(h,m.steel,x(.0196),y(.0375),0,.0026,.017,.028,.0006);
  box(h,m.chrome,x(.0230),y(.0375),0,.0026,.017,.028,.0010);
  for(const z of [-.0085,.0085])screw(.0243,.0375,z);
  strap(h,m.rubber,[[x(.0074),-D-.0047],[x(.0150),-D-.0047],[x(.0192),y(-.0005)],[x(.0211),y(.010)],[x(.0213),y(.022)],[x(.0213),y(.049)]],.022,.0008);
  if(!lever){box(h,m.chrome,x(.0105),y(.0395),0,.017,.019,.027,.0025);return;}
  box(h,m.chrome,x(.0105),y(.064),0,.017,.037,.024,.003);
  // The slide that the lever lifts, and the knurled wheel that sets how far.
  box(h,m.steel,x(.0150),y(.0415),0,.0074,.021,.016,.0008);
  peg(h,m.chrome,v(x(.0105),y(.080),0),v(x(.0105),y(.0968),0),.0023,.0023,14);
  section(h,m.chrome,Array.from({length:72},(_,i)=>{const a=tau*i/72,r=i%2?.0079:.0073;return[x(.0105)+r*Math.cos(a),r*Math.sin(a)];}),y(.0846),.0085,.0006);
  peg(h,m.chrome,v(x(.0140),y(.066),-.0162),v(x(.0140),y(.066),.0162),.0032,.0032,20);
  for(const z of [-.0138,.0138])box(h,m.chrome,x(.0195),y(.083),z,.0085,.0437,.0024,.0008).rotation.z=-s*.313;
  box(h,m.chrome,x(.0278),y(.1115),0,.0036,.034,.030,.0015).rotation.z=-s*.185;
}

function snareWires(g:T.Object3D,m:Finishes,D:number){
  const w=geometry.drums.snare.wires,root=group(g),y=-D-.0018;
  // Each strand is a coil a millimetre or so across: a fine screw thread is enough at this scale.
  const thread=drawing(256,8,p=>{for(let i=0;i<256;i++){const s=Math.round(150+105*Math.sin(i*tau/8));p.fillStyle=`rgb(${s},${s},${s})`;p.fillRect(i,0,1,8);}});
  thread.wrapS=thread.wrapT=T.RepeatWrapping;thread.repeat.set(1,7);thread.rotation=Math.PI/2;thread.colorSpace=T.NoColorSpace;
  const mat=(m.wire as T.MeshStandardMaterial).clone();mat.bumpMap=thread;mat.bumpScale=1.2;m.either(mat,()=>m.karat({bumpMap:thread,bumpScale:1.2}));
  // A single mesh keeps the coils joined along each string as it flexes.
  const steps=2*RINGS,sides=8,offset=(i:number)=>(i-(w.strands-1)/2)*w.spacing;
  const coil=new T.CylinderGeometry(.00095,.00095,w.length,sides,steps,true).rotateZ(-Math.PI/2);
  const geo=mergeGeometries(Array.from({length:w.strands},(_,i)=>coil.clone().translate(0,y,-offset(i))));
  const pos=geo.getAttribute("position") as T.BufferAttribute,flat=pos.clone();
  const color=new T.BufferAttribute(new Float32Array(pos.count*3).fill(1),3);
  pos.setUsage(T.DynamicDrawUsage);
  geo.setAttribute("color",color.setUsage(T.DynamicDrawUsage));mat.vertexColors=true;
  const updateNormals=packedNormals(geo);updateNormals();
  const strands=new T.Mesh(geo,mat);
  strands.castShadow=true;root.add(strands);
  let still=true;
  const set=(rows?:KitField["wires"],h=1,scale=1)=>{
    if(!rows&&still)return;
    still=!rows;
    const tone=tonesOver((strands.material as T.MeshStandardMaterial).color);
    for(let i=0;i<w.strands;i++){
      const row=rows?.[wireRow(offset(i),h)];
      for(let j=0;j<=steps;j++){
        const a=(i*(steps+1)+j)*(sides+1),x=flat.getX(a);
        // The end rings stay on the two bars. Positive travel points down.
        const moving=j>0&&j<steps&&row;
        const drop=moving?alongWire(row.displacement,x,h):0;
        const tint=tone(moving?-scale*alongWire(row.v,x,h):0);
        for(let k=a;k<=a+sides;k++){
          pos.setY(k,flat.getY(k)-drop);
          color.setXYZ(k,tint.r,tint.g,tint.b);
        }
      }
    }
    pos.needsUpdate=true;color.needsUpdate=true;updateNormals();
  };
  assemble(root,h=>{
    // Every strand is soldered to a thin plate at each end, just clear of the film.
    const half=w.strands*w.spacing/2+.004,q=w.length/2;
    for(const s of [-1,1]){
      box(h,m.chrome,s*(q-.0015),y-.0017,0,.014,.0014,2*half,.0004);
      box(h,m.steel,s*(q-.0035),y-.0036,0,.005,.0009,.024,.0002);
    }
    wireHolder(h,m,-1,true,D);
    wireHolder(h,m,1,false,D);
  });
  return {root,strands,set};
}

type Cymbal={radius:number;bow:number;bell:number;bellRadius:number;bowRise:number;bellRise:number};
// The rest height and thickness the shell solver is built from.
const rise=(c:Cymbal,r:number)=>{
  const u=Math.max(0,1-r/c.radius);
  return c.bowRise*(.7*u+.3*u*u)+(r<c.bellRadius?c.bellRise*.5*(1+Math.cos(Math.PI*r/c.bellRadius)):0);
};
const HOLE=.0065;

function cymbal(parent:T.Object3D,m:Finishes,c:Cymbal,seed:number,brilliant=0,flip=1){
  const g=group(parent);
  // Origin at the hole, so that a stand holds it there.
  const top=rise(c,HOLE),face=surface(g,m.bronze(seed,brilliant,c.radius),c.radius,HOLE,r=>flip*(rise(c,r)-top));
  return {g,face};
}

function tripod(h:T.Group,m:Finishes,x:number,z:number,turn:number,reach=.27,top=.34){
  peg(h,m.chrome,v(x,.035,z),v(x,top+.06,z),.0127,.0127,24);
  peg(h,m.chrome,v(x,top,z),v(x,top+.035,z),.017,.017,24);
  peg(h,m.chrome,v(x,.10,z),v(x,.135,z),.017,.017,24);
  for(let i=0;i<3;i++){
    const a=turn+tau*i/3,c=Math.cos(a),s=Math.sin(a);
    const foot=v(x+reach*c,.012,z+reach*s),knee=v(x+.014*c,top+.012,z+.014*s).lerp(foot,.52);
    for(const o of [-1,1]){
      const off=v(-s*.0085*o,0,c*.0085*o);
      peg(h,m.chrome,v(x+.014*c,top+.012,z+.014*s).add(off),foot.clone().add(off),.0043,.0043,8);
      peg(h,m.chrome,v(x+.014*c,.118,z+.014*s).add(off),knee.clone().add(off),.0036,.0036,8);
    }
    // One rivet joins each pair of braces to its leg.
    peg(h,m.steel,knee.clone().add(v(.0145*s,0,-.0145*c)),knee.clone().add(v(-.0145*s,0,.0145*c)),.0044,.0044,12);
    peg(h,m.rubber,foot.clone().add(v(-.012*c,.006,-.012*s)),foot.clone().add(v(.018*c,-.001,.018*s)),.013,.0145,14);
  }
}

function boom(h:T.Group,m:Finishes,at:Place,x:number,z:number,turn:number){
  const n=at.normal,under=at.at.clone().addScaledVector(n,-.012),joint=v(x,at.at.y-.17,z);
  tripod(h,m,x,z,turn);
  peg(h,m.chrome,v(x,.38,z),joint,.0095,.0095,20);
  peg(h,m.chrome,v(x,.60,z),v(x,.635,z),.0148,.0148,20);
  const knuckle=joint.clone().add(v(0,.004,0));
  peg(h,m.steel,knuckle.clone().add(v(-.016,0,0)),knuckle.clone().add(v(.016,0,0)),.013,.013,20);
  const back=knuckle.clone().sub(under).normalize();
  peg(h,m.chrome,knuckle.clone().addScaledVector(back,.13),under.clone().addScaledVector(back,.02),.0062,.0062,16);
  held(h,m,at);
}
/** Felts, sleeve and wing nut that hold a cymbal at its hole. */
function held(h:T.Group,m:Finishes,at:Place){
  const n=at.normal,under=at.at.clone().addScaledVector(n,-.012);
  peg(h,m.chrome,under.clone().addScaledVector(n,-.022),at.at.clone().addScaledVector(n,.030),.0032,.0032,12);
  peg(h,m.steel,under.clone().addScaledVector(n,-.024),under.clone().addScaledVector(n,-.008),.0105,.0105,18);
  peg(h,m.felt,under.clone().addScaledVector(n,-.006),at.at.clone().addScaledVector(n,-.0025),.0165,.0165,20);
  peg(h,m.felt,at.at.clone().addScaledVector(n,.0025),at.at.clone().addScaledVector(n,.011),.0165,.0165,20);
  const nut=at.at.clone().addScaledVector(n,.0165);
  peg(h,m.chrome,nut.clone().addScaledVector(n,-.005),nut.clone().addScaledVector(n,.006),.0065,.0065,12);
  bar(h,m.chrome,nut.clone().add(v(-.0135,.002,0)),nut.clone().add(v(.0135,.002,0)),.003,.009,.001);
}

/** Radius of a wall given by stations [depth, radius] at a depth. */
const within=(wall:number[][])=>(depth:number)=>{
  const i=T.MathUtils.clamp(wall.findIndex(s=>s[0]!>=depth),1,wall.length-1),[a,p]=wall[i-1]!,[b,q]=wall[i]!;
  return p!+(q!-p!)*T.MathUtils.clamp((depth-a!)/(b!-a!),0,1);
};
/** A smooth curve through the same stations. */
const smooth=(wall:number[][])=>new T.CatmullRomCurve3(wall.map(([depth,r])=>v(depth!,r!,0)),false,"centripetal")
  .getSpacedPoints(72).map(p=>[p.x,p.y] as const);

function kettle(parent:T.Object3D,m:Finishes,which:"kettle-low"|"kettle-high",seed:number){
  const spec=geometry.vessels[which==="kettle-low"?"kettle-73cm-a2":"kettle-73cm-d3"],R=spec.radius;
  const at=places[which],g=stand(parent,at);
  // The bowl is the wall the solver's air stands in, with a smooth curve through its stations.
  const bottom=spec.depth,inside=within(spec.wall);
  const profile=smooth(spec.wall).map(([depth,r])=>[Math.max(r+.001,.012),-Math.max(depth,.002)]);
  const bowl=lathe(g,m.copper,profile,144);
  bowl.material=(m.copper as T.MeshPhysicalMaterial).clone();(bowl.material as T.Material).side=T.DoubleSide;
  const batter=surface(g,m.milk(seed),R,0,()=>0);
  const hardware=assemble(g,h=>{
    band(h,m,[[R,0],[R+.004,-.003],[R+.013,-.0135]]);
    lathe(h,m.steel,[[R+.0085,-.013],[R+.021,-.013],[R+.021,-.029],[R+.0085,-.029],[R+.0085,-.013]],128);
    for(let i=0;i<8;i++){
      const a=tau*(i+.5)/8,c=Math.cos(a),s=Math.sin(a),on=(r:number,y:number)=>v(r*c,y,r*s);
      peg(h,m.chrome,on(R+.027,.010),on(R+.027,-.085),.0036,.0036,10);
      peg(h,m.chrome,on(R+.027,.010),on(R+.027,.020),.0062,.0062,6);
      bar(h,m.steel,on(R+.018,-.0215),on(R+.034,-.0215),.018,.007,.0015);
      const near=(share:number)=>on(inside(share*bottom)+.018,-share*bottom);
      line(h,m.frame,[on(R+.027,-.085),on(R+.0205,-.13),near(.50),near(.68),near(.84),on(.112,-bottom-.018),on(.05,-bottom-.046)],.0048,8,8);
    }
    peg(h,m.steel,v(0,-bottom-.075,0),v(0,-bottom-.035,0),.058,.058,32);
    lathe(h,m.frame,[[R+.022,-.082],[R+.032,-.082],[R+.032,-.094],[R+.022,-.094],[R+.022,-.082]],96);
  });
  // The frame stands on the floor whatever way the head leans.
  g.updateMatrix();
  const ring=(a:number)=>v((R+.027)*Math.cos(a),-.088,(R+.027)*Math.sin(a)).applyMatrix4(g.matrix),spider=v(0,-bottom-.06,0).applyMatrix4(g.matrix);
  const base=assemble(parent,h=>{
    const x=at.at.x,z=at.at.z;
    lathe(h,m.frame,[[.205,.075],[.232,.075],[.232,.106],[.205,.106],[.205,.075]],72).position.set(x,0,z);
    for(let i=0;i<3;i++){
      const a=.52+tau*i/3,c=Math.cos(a),s=Math.sin(a);
      line(h,m.frame,[v(x+.222*c,.09,z+.222*s),v(x+.235*c,.21,z+.235*s),v(x+.335*c,.44,z+.335*s),v(x+(R+.030)*c,.66,z+(R+.030)*s),ring(a)],.0125,12,10);
      peg(h,m.rubber,v(x+.30*c-.013*s,.038,z+.30*s+.013*c),v(x+.30*c+.013*s,.038,z+.30*s-.013*c),.038,.038,28);
      bar(h,m.steel,v(x+.215*c,.088,z+.215*s),v(x+.304*c,.084,z+.304*s),.034,.02,.004);
      peg(h,m.steel,v(x+.30*c,.038,z+.30*s),v(x+.30*c,.086,z+.30*s),.009,.009,14);
      bar(h,m.frame,v(x+.02*c,.0895,z+.02*s),v(x+.213*c,.0895,z+.213*s),.026,.015,.004);
    }
    // Three spokes hold a boss in the ring. The rod that pulls the head down, and the pedal's heel, sit on it.
    peg(h,m.frame,v(x,.066,z),v(x,.112,z),.040,.036,32);
    bar(h,m.frame,v(x,.066,z+.02),v(x,.125,z+.37),.108,.016,.005);
    bar(h,m.rubber,v(x,.0765,z+.05),v(x,.1325,z+.355),.094,.0045,.0018);
    peg(h,m.steel,v(x,.10,z),spider,.017,.017,24);
  });
  const hollow:Hollow={radius:R,at:(across,down)=>[across*Math.max(inside(down*bottom),.012),down*bottom]};
  const skin=profile.map(([r,y])=>[Math.max(r!-.0016,.008),y!+.0012]).reverse();
  const air=new Section(g,hollow,[...profile,...skin,profile[0]!],bowl.material as T.Material);
  return {g,bowl,batter,hardware,base,open:opener(air,[bowl],[batter])};
}

function bongo(parent:T.Object3D,m:Finishes,which:"bongo-macho"|"bongo-hembra",seed:number){
  const spec=geometry.vessels[which],{radius:R,depth:D}=spec,g=stand(parent,places[which]);
  // Staves 12 mm thick around the wall the solver's air stands in.
  const inside=within(spec.wall),thick=.012,foot=inside(D)+thick;
  const outer=[[foot-.0015,-D],[foot+.001,-D+.004],[inside(.06)+thick+.0012,-.06],[R+.0015,-.018],[R+.0015,-.012],[R-.0012,-.003]];
  const inner=[[R-.0012,-.003],[inside(0)+.002,-.0022],...Array.from({length:15},(_,i)=>{const q=.0055+(D-.0075)*i/14;return[inside(q),-q];}),[inside(D)+.002,-D],[foot-.0015,-D]];
  const shell=lathe(g,m.staves,outer,96),lining=lathe(g,m.lined,inner,96);
  daylight(lining,R,D);
  const batter=surface(g,m.film(seed),R,0,()=>0);
  const hardware=assemble(g,h=>{
    band(h,m,[[R,0],[R+.0028,-.003],[R+.0040,-.0125]]);
    lathe(h,m.chrome,[[R+.0044,-.012],[R+.0088,-.0085],[R+.0098,-.0035],[R+.0088,-.0002],[R+.0066,-.0008],[R+.0064,-.0065],[R+.0044,-.012]],96);
    lathe(h,m.chrome,[[foot+.006,-D+.014],[foot+.010,-D+.014],[foot+.010,-D-.004],[foot+.006,-D-.004],[foot+.006,-D+.014]],96);
    for(let i=0;i<4;i++){
      const a=tau*(i+.5)/4,c=Math.cos(a),s=Math.sin(a),on=(r:number,y:number)=>v(r*c,y,r*s);
      line(h,m.chrome,[on(R+.0078,.0012),on(R+.0150,-.004),on(R+.0152,-.05),on(foot+.0195,-D+.012)],.0033,8,8);
      peg(h,m.chrome,on(foot+.0195,-D+.018),on(foot+.0195,-D-.028),.0031,.0031,8);
      bar(h,m.chrome,on(foot+.0075,-D+.005),on(foot+.028,-D+.005),.016,.008,.002);
      peg(h,m.chrome,on(foot+.0195,-D-.003),on(foot+.0195,-D-.012),.0068,.0068,6);
    }
  });
  const air=new Section(g,{radius:R,at:(across,down)=>[across*inside(down*D),down*D]},[...outer,...inner.slice(1)],m.cut);
  return {g,shell,lining,batter,hardware,open:opener(air,[shell,lining],[batter])};
}

export function buildSet(parent:T.Object3D,mirrored?:()=>T.Texture,strength?:number){
  const g=group(parent),m=finishes(mirrored,strength);
  const drums={kick:drum(g,m,"kick",11),snare:drum(g,m,"snare",12),"tom-12":drum(g,m,"tom-12",13),"tom-14":drum(g,m,"tom-14",14)};
  const c=geometry.cymbals,hang=(at:Place)=>stand(g,at);
  const crash=cymbal(hang(places.crash),m,c.crash,31,.2),ride=cymbal(hang(places.ride),m,c.ride,32),splash=cymbal(hang(places.splash),m,c.splash,33,1);
  const hats=hang(places.hihat),top=cymbal(hats,m,c["hat-top"],34),bottom=cymbal(hats,m,c["hat-bottom"],35,0,-1);
  const kettles={"kettle-low":kettle(g,m,"kettle-low",41),"kettle-high":kettle(g,m,"kettle-high",42)};
  const bongos={"bongo-macho":bongo(g,m,"bongo-macho",51),"bongo-hembra":bongo(g,m,"bongo-hembra",52)};
  // Only the instruments of the selected performance use its material
  // card. Keep the neighbouring sets in their ordinary finishes.
  const stations={kit:[...Object.values(drums),crash,ride,splash,top,bottom],timpani:Object.values(kettles),bongos:Object.values(bongos)};
  function gild(active:Station|false){
    for(const [station,parts] of Object.entries(stations))for(const part of parts)part.g.traverse(o=>{
      if(!(o instanceof T.Mesh))return;
      const plain:T.Material=o.userData.plain??o.material,metal=m.golden.get(plain);
      if(metal){o.userData.plain=plain;o.material=station===active?metal():plain;}
    });
  }
  // The solver's 2 mm opening is face to face. The meshes follow the
  // midplanes, one half-thickness inside each face (kit::hihat).
  const rims=[rise(c["hat-top"],HOLE),rise(c["hat-bottom"],HOLE)] as const;
  const gap=.002,thickness=(c["hat-top"].bow+c["hat-bottom"].bow)/2;
  top.g.position.y=rims[0]+gap;
  const stands=assemble(g,h=>{
    boom(h,m,places.crash,-.60,-.66,.4);boom(h,m,places.ride,.84,-.62,1.1);
    const at=places.hihat.at;
    tripod(h,m,at.x,at.z,.62,.255);
    peg(h,m.chrome,v(at.x,.38,at.z),v(at.x,at.y-.055,at.z),.0095,.0095,20);
    peg(h,m.steel,v(at.x,at.y-.055,at.z),v(at.x,at.y-rims[1]-.012,at.z),.019,.021,24);
    peg(h,m.felt,v(at.x,at.y-rims[1]-.011,at.z),v(at.x,at.y-rims[1]-.003,at.z),.018,.018,22);
    bar(h,m.frame,v(at.x,.011,at.z+.05),v(at.x,.011,at.z+.36),.072,.007,.002);
    bar(h,m.steel,v(at.x,.024,at.z+.292),v(at.x,.024,at.z+.362),.080,.020,.003);
    bar(h,m.rubber,v(at.x,.037,at.z+.292),v(at.x,.037,at.z+.360),.078,.006,.002);
    peg(h,m.chrome,v(at.x-.043,.027,at.z+.288),v(at.x+.043,.027,at.z+.288),.0048,.0048,14);
    // Two rods hold the heel plate to the foot of the post. They run under the footboard, clear of it at full travel.
    for(const q of [-1,1])peg(h,m.chrome,v(at.x+q*.037,.012,at.z+.30),v(at.x+q*.014,.048,at.z+.004),.0036,.0036,8);
    peg(h,m.chrome,v(at.x,.038,at.z),v(at.x,.058,at.z),.017,.017,24);
    // Tom arm, spurs and the snare's basket.
    const kick=places.kick.at,R=geometry.drums.kick.radius,tom=places["tom-12"];
    const foot=v(kick.x-.02,kick.y+R-.004,kick.z-.17),knee=v(kick.x-.02,.66,kick.z-.17);
    peg(h,m.chrome,foot,knee,.0127,.0127,24);peg(h,m.steel,v(foot.x,foot.y,foot.z),v(foot.x,foot.y+.03,foot.z),.022,.022,24);
    const hold=tom.at.clone().addScaledVector(tom.normal,-.10).add(v(.05,0,-geometry.drums["tom-12"].radius-.004));
    peg(h,m.steel,knee.clone().add(v(-.018,0,0)),knee.clone().add(v(.018,0,0)),.017,.017,20);
    peg(h,m.chrome,knee,hold,.0095,.0095,18);
    // The splash rides on a bent rod clamped to the same post.
    const clamp=knee.clone().add(v(0,-.075,0)),n=places.splash.normal,seat=places.splash.at.clone().addScaledVector(n,-.024);
    peg(h,m.steel,clamp.clone().add(v(0,-.014,0)),clamp.clone().add(v(0,.014,0)),.0195,.0195,22);
    bar(h,m.steel,clamp,clamp.clone().add(v(.040,0,-.016)),.020,.024,.003);
    line(h,m.chrome,[clamp.clone().add(v(.034,-.022,-.0135)),clamp.clone().add(v(.034,.06,-.0135)),v(.145,.86,-.578),seat.clone().addScaledVector(n,-.10),seat],.0048,28,12);
    held(h,m,places.splash);
    bar(h,m.chrome,hold.clone().add(v(0,.026,.003)),hold.clone().add(v(0,-.03,.003)),.04,.012,.003);
    for(const s of [-1,1])peg(h,m.chrome,v(kick.x+s*.205,.17,kick.z-.33),v(kick.x+s*.335,.008,kick.z-.45),.0062,.0045,14);
  });
  // The shell and all three legs step out of the kick pedal close-up together.
  const floorLegs=assemble(g,h=>{
    for(let i=0;i<3;i++){
      // The floor tom stands on three legs clear of its shell.
      const a=.9+tau*i/3,c1=Math.cos(a),s1=Math.sin(a),t=places["tom-14"].at,r=geometry.drums["tom-14"].radius+.02;
      const lug=v(t.x+r*c1,.36,t.z+r*s1);
      peg(h,m.chrome,v(t.x+r*c1,.50,t.z+r*s1),v(t.x+(r+.012)*c1,.02,t.z+(r+.012)*s1),.0048,.0048,12);
      peg(h,m.rubber,v(t.x+(r+.012)*c1,.0225,t.z+(r+.012)*s1),v(t.x+(r+.012)*c1,.0012,t.z+(r+.012)*s1),.0115,.0145,16);
      bar(h,m.chrome,v(t.x+(r-.021)*c1,.36,t.z+(r-.021)*s1),lug,.03,.05,.004);
    }
  });
  assemble(g,h=>{
    const s=places.snare,d=geometry.drums.snare,centre=s.at.clone().addScaledVector(s.normal,-d.depth-.045);
    tripod(h,m,centre.x,centre.z,.25,.235,.27);
    peg(h,m.chrome,v(centre.x,.32,centre.z),centre.clone().add(v(0,-.012,0)),.0095,.0095,20);
    peg(h,m.steel,centre.clone().add(v(0,-.02,0)),centre.clone().add(v(0,.006,0)),.018,.018,20);
    for(let i=0;i<3;i++){
      // The arms take the hoop beside its lugs and leave the wires' two gates free.
      const a=tau*4/15+tau*i/3,arm=v(Math.cos(a),0,Math.sin(a)).applyQuaternion(new T.Quaternion().setFromUnitVectors(up,s.normal));
      const out=centre.clone().addScaledVector(arm,d.radius+.019);
      peg(h,m.chrome,centre,out,.0052,.0052,12);
      peg(h,m.chrome,out,out.clone().addScaledVector(s.normal,.058),.0048,.0048,12);
      peg(h,m.rubber,out.clone().addScaledVector(s.normal,.004).addScaledVector(arm,-.002),out.clone().addScaledVector(s.normal,.046).addScaledVector(arm,-.002),.0084,.0084,14);
    }
    // The bongos' bridge and their stand.
    const a=places["bongo-macho"],b=places["bongo-hembra"],ra=geometry.vessels["bongo-macho"].radius,rb=geometry.vessels["bongo-hembra"].radius;
    const low=(p:Place)=>p.at.clone().addScaledVector(p.normal,-.074);
    const left=low(a).add(v(ra-.002,0,0)),right=low(b).add(v(-rb+.002,0,0));
    bar(h,m.hoopWood,left,right,.046,.074,.004);
    const post=left.clone().lerp(right,.5);
    tripod(h,m,post.x,post.z,.52,.27);
    peg(h,m.chrome,v(post.x,.38,post.z),v(post.x,post.y-.05,post.z),.0095,.0095,20);
    peg(h,m.steel,v(post.x,post.y-.075,post.z),v(post.x,post.y-.036,post.z),.017,.014,20);
  });
  const rod=group(g);
  rod.position.copy(places.hihat.at);
  peg(rod,m.chrome,v(0,-.30,0),v(0,.115,0),.0031,.0031,12);
  const clutch=group(top.g);
  function seatHat(field?:Float32Array,upperOnly=false){
    // The preload is already in the field. Move the hardware by the
    // mean travel at the hole, without moving the shell a second time.
    let centre=0,offset=0;
    if(field)for(let i=0;i<SPOKES;i++){
      centre+=field[i]!;
      // Older live engines send only the upper surface. Draw the lower
      // at rest or just touching its lowest rim point, without bending it.
      if(upperOnly)offset=Math.min(offset,gap+field[(RINGS-1)*SPOKES+i]!);
    }
    clutch.position.y=centre/SPOKES;
    rod.position.y=places.hihat.at.y+clutch.position.y;
    bottom.g.position.y=-rims[1]-thickness+offset;
  }
  seatHat();
  peg(clutch,m.felt,v(0,.002,0),v(0,.0095,0),.0155,.0155,20);peg(clutch,m.chrome,v(0,.0097,0),v(0,.042,0),.0082,.0082,18);
  const pedal=kickPedal(g,m);
  const hatBoard=group(g),hat=places.hihat.at;
  hatBoard.position.set(hat.x,.034,hat.z+.285);
  bar(hatBoard,m.steel,v(),v(0,0,-.245),.080,.007,.002);
  bar(hatBoard,m.rubber,v(0,.0055,-.010),v(0,.0055,-.227),.058,.003,.001);
  const pull=peg(g,m.steel,v(),up,.0032,.0032,10);
  const footOnHat=(travel:number)=>{
    hatBoard.rotation.x=Math.asin(Math.sin(.247)-travel/.182);
    const toe=v(0,0,-.245).applyQuaternion(hatBoard.quaternion).add(hatBoard.position);
    const link=v(hat.x,.128,hat.z+.012).sub(toe);
    pull.position.copy(toe).addScaledVector(link,.5);pull.scale.y=link.length();
    pull.quaternion.setFromUnitVectors(up,link.normalize());
  };
  footOnHat(0);
  const throne=assemble(g,h=>{
    // The drummer sits on the front half of the seat.
    const offset=controller.posture.kitSeatOffsetMm;
    const x=geometry.players.kit[0]!-.03+.001*offset[0]!,z=geometry.players.kit[2]!+.09+.001*offset[2]!;
    lathe(h,m.rubber,[[.004,.466],[.14,.466],[.156,.470],[.165,.479],[.170,.492],[.1705,.506],[.168,.520],[.162,.533],[.152,.543],[.138,.550],[.118,.554],[.09,.555],[.05,.553],[.004,.552]],96).position.set(x,.001*offset[1]!,z);
    tripod(h,m,x,z,.8,.25,.24);peg(h,m.chrome,v(x,.28,z),v(x,.47,z),.0127,.0127,20);
  });
  const faces:Record<Piece,Surface>={kick:drums.kick.batter,snare:drums.snare.batter,"tom-12":drums["tom-12"].batter,"tom-14":drums["tom-14"].batter,
    hihat:top.face,splash:splash.face,crash:crash.face,ride:ride.face,"kettle-low":kettles["kettle-low"].batter,"kettle-high":kettles["kettle-high"].batter,
    "bongo-macho":bongos["bongo-macho"].batter,"bongo-hembra":bongos["bongo-hembra"].batter};
  for(const [name,face] of Object.entries(faces))face.mesh.userData.piece=name;
  const lower:Partial<Record<Piece,Surface>>={hihat:bottom.face,kick:drums.kick.reso,snare:drums.snare.reso,
    "tom-12":drums["tom-12"].reso,"tom-14":drums["tom-14"].reso};
  function clearSurfaces(){
    drums.snare.wires!.strands.visible=true;
    drums.snare.wires!.set();
    for(const f of [...Object.values(faces),...Object.values(lower)]){
      f.move(null,1);f.colour(null,1);
    }
    seatHat();
  }
  const vessels:Partial<Record<Piece,ReturnType<typeof opener>>>={kick:drums.kick.open,snare:drums.snare.open,"tom-12":drums["tom-12"].open,"tom-14":drums["tom-14"].open,
    "kettle-low":kettles["kettle-low"].open,"kettle-high":kettles["kettle-high"].open,"bongo-macho":bongos["bongo-macho"].open,"bongo-hembra":bongos["bongo-hembra"].open};
  return {g,m,gild,vessels,drums,crash,ride,splash,top,bottom,hats,kettles,bongos,stands,floorLegs,pedal,throne,rod,seatHat,footOnHat,hatBoard,faces,lower,clearSurfaces};
}
export type DrumSet=ReturnType<typeof buildSet>;

function kickPedal(parent:T.Object3D,m:Finishes){
  const at=places.kick.at,g=group(parent),reach=.125,felt=.024;
  const bracket=group(g),frame=group(g),arm=group(frame);
  const axle=v(at.x,at.y-reach,at.z+felt);
  bracket.position.set(at.x,.015,axle.z);
  bar(g,m.frame,v(at.x,.010,axle.z),v(at.x,.010,at.z+.478),.105,.007,.002);
  assemble(bracket,h=>{
    for(const s of [-1,1])peg(h,m.steel,v(s*.062,0,.01),v(s*.055,.12,0),.0075,.0065,16);
  });
  assemble(frame,h=>{
    peg(h,m.chrome,v(-.066,0,0),v(.066,0,0),.0052,.0052,16);
    for(const sign of [-1,1])peg(h,m.steel,v(sign*.048,0,0),v(sign*.066,0,0),.012,.012,20);
    peg(h,m.steel,v(-.017,0,0),v(.017,0,0),.022,.022,32);
  });
  const board=group(g);board.position.set(at.x,.032,at.z+.42);
  bar(g,m.steel,v(at.x,.024,at.z+.425),v(at.x,.024,at.z+.478),.086,.021,.003);
  bar(g,m.rubber,v(at.x,.0365,at.z+.425),v(at.x,.0365,at.z+.476),.084,.004,.001);
  peg(g,m.chrome,v(at.x-.047,.032,at.z+.42),v(at.x+.047,.032,at.z+.42),.004,.004,16);
  bar(board,m.steel,v(0,0,0),v(0,0,-.265),.085,.007,.002);
  bar(board,m.rubber,v(0,.0052,-.02),v(0,.0052,-.245),.06,.003,.001);
  const strap=bar(g,m.rubber,v(),v(0,0,1),.018,.003,.0008);
  peg(arm,m.chrome,v(0,-.02,0),v(0,reach,0),.0036,.0036,12);
  peg(arm,m.felt,v(0,reach,-felt),v(0,reach,.026),.0225,.0225,28);
  peg(arm,m.steel,v(0,reach,.026),v(0,reach,.031),.012,.012,18);
  // Invert the normal travel of the outer felt face. The shaft is
  // vertical at contact, at the actual height played on this head.
  const swing=(height:number,point=at)=>{
    axle.y=point.y-reach;
    bracket.scale.y=(axle.y-bracket.position.y)/.12;
    frame.position.copy(axle);arm.position.x=point.x-at.x;
    arm.rotation.x=Math.asin(T.MathUtils.clamp((height-felt)/Math.hypot(reach,felt),-.45,.96))+Math.atan2(felt,reach);
    board.rotation.x=Math.asin(.13+T.MathUtils.clamp(height,-.03,.145)/(.182*4));
    const toe=v(0,0,-.265).applyQuaternion(board.quaternion).add(board.position);
    const link=axle.clone().add(v(0,.012,.018)).sub(toe);
    strap.position.copy(toe).addScaledVector(link,.5);strap.scale.z=link.length();
    strap.quaternion.setFromUnitVectors(v(0,0,1),link.normalize());
  };
  swing(.108);
  return {g,arm,board,swing};
}

// A drumstick and a leather-covered timpani stick, each with the end of its head at the origin, pointing along -z.
export function stick(parent:T.Object3D,m:Finishes){
  const g=group(parent);
  // The 5A whose bending is solved (Z5A_PROFILE in crates/fs-vkplate/src/shaft.rs): 406.4 mm long and 14.2 mm across, its corners turned round.
  const s=[[.0035,.0034],[.0045,.0134],[.0025,.0264],[.0035,.0414],[.007112,.1264],[.007112,.3914],[.00687,.4034]];
  turnedSolid(g,m.hickory,s,.4064).rotation.x=Math.PI/2;
  return g;
}
/** The shaft of the timpani stick, whose handle is turned with four grooves for the fingers, at 212, 250, 281 and 314 mm. */
const malletShaft=[[.0045,.0235],[.0049,.050],[.0055,.080],[.0060,.108],[.0066,.138],[.0077,.160],[.0089,.187],[.0088,.194],[.0076,.212],[.0087,.232],
  [.0074,.250],[.0084,.264],[.0076,.281],[.0088,.300],[.0077,.314],[.0085,.323],[.0080,.3292]];
/** Its radius at a distance from the front of the head [m]. */
export const malletRadius=outlined(malletShaft).radius;
export function mallet(parent:T.Object3D,m:Finishes){
  const g=group(parent);
  // The Kaufmann Barock 125, outlined on the maker's two photographs: 335 mm of beech, and a wooden head 24.5 mm across
  // under deerskin that is bound behind it with cord.
  const part=(mat:T.Material,stations:number[][],length:number,n?:number)=>{turnedSolid(g,mat,stations,length,n).rotation.x=Math.PI/2;};
  part(m.deerskin,[[.00764,.00202],[.00962,.00324],[.01124,.00506],[.01225,.0081],[.01114,.01114],[.00967,.01316],[.0078,.01519],[.0069,.0164]],.0164,72);
  part(m.cord,Array.from({length:11},(_,i)=>[i%2?.0075:.0069,.0162+.00039*i]),.0201,48);
  part(m.deerskin,[[.0069,.0199],[.0077,.0213],[.0070,.0223],[.0052,.0233],[.0044,.0243]],.0243,48);
  part(m.beech,malletShaft,.335);
  return g;
}
