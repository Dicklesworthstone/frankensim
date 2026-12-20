// X goes down the strings, +Y towards treble as on the plan.
// Metres throughout. The fretboard, pegbox, veneer,
// purfling and tie details carry no mechanical loads in this reduction.
import * as T from "three";
import {RoundedBoxGeometry} from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {crownZ,wireY,wireZ,neckSections} from "./guitar-posture.js";
import {HARMONICS,SURFACE,TIP,FINGERS,STOP,PIN,order} from "./guitar-engine.js";

const {PI,cos,sin,pow}=Math;
export const v=(...p)=>new T.Vector3(...p);
const group=parent=>{const g=new T.Group();parent.add(g);return g;};
const enamel=(color,roughness=.39,metalness=0)=>new T.MeshStandardMaterial({color,roughness,metalness});
function mesh(parent,geom,material,x=0,y=0,z=0){
  const m=new T.Mesh(geom,material);
  m.position.set(x,y,z);
  m.castShadow=m.receiveShadow=true;
  parent.add(m);
  return m;
}
function carved(parent,dims,material,pos,r=.0007){
  return mesh(parent,new RoundedBoxGeometry(...dims,2,r),material,...pos);
}
function bead(parent,pos,radii,material){
  const o=mesh(parent,new T.SphereGeometry(1,24,14),material,...pos);
  o.scale.set(...radii);
  return o;
}
function rod(parent,p,q,radius,material){
  const a=v(...p), b=v(...q);
  const m=mesh(parent,new T.CylinderGeometry(radius,radius,a.distanceTo(b),14),material);
  m.position.lerpVectors(a,b,.5);
  m.quaternion.setFromUnitVectors(v(0,1,0),b.sub(a).normalize());
  return m;
}
function piping(parent,path,radius,material,segments,closed=false){
  const curve=new T.CatmullRomCurve3(path.map(p=>v(...p)),closed);
  return mesh(parent,new T.TubeGeometry(curve,segments,radius,10,closed),material);
}
function plank(parent,path,z,depth,material,bevel=.00028){
  const g=new T.ExtrudeGeometry(path,{depth,curveSegments:64,bevelSegments:3,bevelThickness:bevel,bevelSize:bevel,bevelEnabled:!!bevel});
  // Book-match perpendicular to the joint, with the grain along X.
  const {position:p,uv}=g.attributes;
  for(let i=0;i<p.count;i++)uv.setXY(i,.5+p.getY(i)/.38,.5+(p.getX(i)-.245)/.51);
  return mesh(parent,g,material,0,0,z);
}
// Merge only static pieces with exactly the same finish, in local
// coordinates. Keep the cutaway and every moving string independent.
function consolidate(parent){
  const buckets=new Map();
  for(const child of parent.children){
    if(!child.isMesh)continue;
    if(!buckets.has(child.material))buckets.set(child.material,[]);
    buckets.get(child.material).push(child);
  }
  for(const [mat,parts] of buckets){
    if(parts.length<2)continue;
    const geometries=parts.map(m=>{
      m.updateMatrix();
      const g=m.geometry.index?m.geometry.toNonIndexed():m.geometry;
      g.applyMatrix4(m.matrix);
      g.clearGroups();
      return g;
    });
    const g=mergeGeometries(geometries);
    if(g) {
      parent.remove(...parts);
      mesh(parent,g,mat);
    }
  }
}

// A mosaic rosette in the 46–63 mm annulus from the drawing. Each stave
// has 13 x 15 individually cut pieces in diamond and chevron patterns.
function rosette(){
  const canvas=document.createElement("canvas");
  canvas.width=canvas.height=2048;
  const c=canvas.getContext("2d");
  c.translate(1024,1024);
  c.scale(1024/63,1024/63);
  const ring=(r,w,colour)=>{
    c.strokeStyle=colour;c.lineWidth=w;c.beginPath();c.arc(0,0,r,0,2*PI);c.stroke();
  };
  const bone="#f4d499",coal="#2b1512",red="#963621",teal="#375852";
  ring(54.5,18,coal);
  for(const [r,w,tint] of [[46.6,.45,bone],[47.25,.4,red],[47.85,.36,bone],
    [49.7,.32,bone],[50.18,.31,red],[58.82,.31,red],[59.3,.32,bone],
    [61.15,.36,bone],[61.75,.4,red],[62.4,.45,bone]])ring(r,w,tint);
  const repeats=48;
  for(let stave=0;stave<repeats;stave++){
    for(let i=-6;i<=6;i++){
      for(let j=-7;j<=7;j++){
        const d=Math.abs(i)+Math.abs(j);
        const colour=d>10?bone:d>8?teal:d>7?coal:d===7?bone:d>4?red:d===4?bone:d>2?coal:d>0?teal:bone;
        const r=54.5+j*.532;
        const a=(stave+i/13)*2*PI/repeats;
        c.save();c.rotate(a);c.fillStyle=colour;
        c.fillRect(r-.255,-.5*2*PI*r/(13*repeats),.51,.97*2*PI*r/(13*repeats));c.restore();
      }
    }
    c.save();c.rotate(stave*2*PI/repeats);
    for(let j=0;j<10;j++){
      c.rotate(2*PI/(repeats*10));
      if(j%2)continue;
      for(const r of [48.7,60.3]){
        c.save();c.translate(r,0);c.rotate(PI/4);c.fillStyle=j%4?bone:red;
        c.fillRect(-.42,-.42,.84,.84);c.restore();
      }
    }
    c.restore();
  }
  const map=pixels(c);
  map.colorSpace=T.SRGBColorSpace;
  map.anisotropy=16;
  const g=new T.RingGeometry(.046,.063,256);
  return [g,new T.MeshPhysicalMaterial({map,roughness:.46,clearcoat:.78,clearcoatRoughness:.29})];
}

function fingerboard(parent,wood,plan){
  const {ebony,bone,steel,cedar,brass,rose,string}=wood;
  const nut=plan.saddle-.65;
  const count=plan.stations.length,side=count/2;
  const outer=order(count),extra=count-6;
  const broad=extra*.0044,half=.0255+broad;
  const zAt=x=>crownZ((x-plan.saddle)*1000)/1000;
  const width=x=>.051+(x-nut)*(.009/-nut)+extra*(.0088+.0029*(x-nut)/.65);
  const board=new T.Shape();
  board.moveTo(nut,half);
  board.lineTo(.115,width(.115)/2);
  // Scallop the end to clear the hole, leaving both pieces of fret 19.
  const [mouth,y0,r]=plan.mouth;
  for(let j=0;j<=64;j++){
    const y=(.5-j/64)*width(.115);
    board.lineTo(Math.min(.115,mouth-Math.sqrt(Math.max(0,(r+.00075)**2-(y-y0)**2))),y);
  }
  board.lineTo(nut,-half);board.closePath();
  const slab=plank(parent,board,.0004,.0056,ebony);
  const pos=slab.geometry.attributes.position;
  for(let j=0;j<pos.count;j++){
    const z=pos.getZ(j);
    pos.setZ(j,z*(zAt(pos.getX(j))-.0015)/.0056);
  }
  slab.geometry.computeVertexNormals();
  for(let f=1;f<=19;f++){
    const x=nut+.65*(1-pow(2,-f/12));
    const w=width(x)/2-.00044;
    const gap=f===19?.024:0;
    const z=zAt(x)-.00086;
    for(const sign of [-1,1])rod(parent,[x,gap*sign,z],[x,w*sign,z],.00086,steel);
  }
  carved(parent,[.004,half*2,.0081],bone,[nut-.002,0,.004],.00038);
  // Half-ellipses sweep into the wide heel. Its taper is visible through
  // the open sides and when the visitor turns the guitar around.
  const profile=[],faces=[],uv=[];
  const stations=[...neckSections.map(([x,h,w])=>[plan.saddle+x/1000,h/1000,w/1000]),
    [-.039,.026,.0295],[-.029,.035,.0296],[-.019,.058,.0297],[-.014,.085,.0298],
    [-.008,.094,.030],[.006,.094,.030]];
  for(let i=0;i<stations.length;i++){
    const [x,h,w]=stations[i];
    for(let j=0;j<=36;j++){
      const a=PI*j/36;
      const r=h<.025?1:1-.65*sin(a)*Math.min(1,(h-.021)/.073);
      profile.push(x,(w+broad+extra*.00145*(x-nut)/.65)*r*cos(a),.0003-h*sin(a));uv.push(i/9,j/36);
      const k=37*i+j;
      if(i&&j)faces.push(k-38,k-37,k,k-38,k,k-1);
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(profile,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(faces);g.computeVertexNormals();
  mesh(parent,g,cedar);
  // Extend both rows by two roller pitches for the wider board.
  const head=group(parent);
  head.position.set(nut-.004,0,0);head.rotation.y=-.31416;
  const block=new T.Shape();
  const run=.035*(side-3),flare=.0039*extra,slotY=.017+flare*.55;
  block.moveTo(0,half);block.lineTo(-.014,.032+flare);block.lineTo(-.119-run,.037+flare);
  block.bezierCurveTo(-.126-run,.036+flare,-.115-run,.022+flare,-.127-run,.019+flare*.4);
  block.quadraticCurveTo(-.122-run,.009,-.13-run,0);
  block.quadraticCurveTo(-.122-run,-.009,-.127-run,-.019-flare*.4);
  block.bezierCurveTo(-.115-run,-.022-flare,-.126-run,-.036-flare,-.119-run,-.037-flare);
  block.lineTo(-.014,-.032-flare);block.lineTo(0,-half);block.closePath();
  for(const sign of [-1,1]){
    const slot=new T.Path(),y=sign*slotY,radius=.007+.001*extra;
    slot.absarc(-.017,y,radius,-PI/2,PI/2,false);
    slot.absarc(-.111-run,y,radius,PI/2,3*PI/2,false);
    slot.closePath();block.holes.push(slot);
  }
  plank(head,block,-.017,.0164,cedar,.0005);
  plank(head,block,.00008,.0015,rose,.00014);
  for(const sign of [-1,1]){
    carved(head,[.096+run,.0016,.012],brass,[-.068-run/2,sign*(.035+flare),-.008]);
    for(let i=0;i<side;i++){
      const x=-.029-.035*i;
      const axle=t=>[x,sign*(flare+t),-.007];
      rod(head,[x,sign*(slotY-.009-extra*.001),-.007],axle(.026),.0046,bone);
      rod(head,axle(.032),axle(.039),.006,brass);
      rod(head,axle(.039),axle(.040),.0027,steel);
      rod(head,axle(.038),axle(.045),.0018,brass);
      bead(head,axle(.048),[.0085,.004,.0055],bone);
      const s=outer[sign===-1?i:count-1-i];
      const y=wireY(s,-650,count)/1000;
      const tie=slotY+.001*(side-1-2*i);
      const target=head.localToWorld(v(x,sign*tie,-.0024));
      const wire=plan.wood.wires[s];
      rod(parent,[nut,y,wireZ(wire,-650,0)/1000],target.toArray(),wire[7]/2,string[s]);
      const coil=[];
      for(let k=0;k<=72;k++){
        const a=k*PI/12;
        coil.push([x-.00495*sin(a),sign*(tie-.000036*k),-.007+.00495*cos(a)]);
      }
      piping(head,coil,.00045,string[s],94);
    }
  }
  consolidate(head);
  consolidate(parent);
}

function bridge(parent,wood,a){
  const {rose,ebony,bone,string}=wood;
  const center=a.saddle+.0093;
  // Slightly scooped wing tips and a raised, bone-edged tie block.
  const outline=new T.Shape();
  outline.moveTo(-.014,-.0914);
  outline.quadraticCurveTo(0,-.080,.014,-.0914);
  outline.lineTo(.014,.0914);
  outline.quadraticCurveTo(0,.080,-.014,.0914);
  outline.closePath();
  const foot=plank(parent,outline,.00035,.0039,rose);
  foot.position.x=center;
  const span=Math.max(...a.stations)-Math.min(...a.stations)+.0223;
  carved(parent,[.009,span,.0044],ebony,[a.saddle,0,.0064]);
  // Crown passes through every wire's underside at the saddle.
  const saddle=carved(parent,[.0024,span-.0018,.004],bone,[a.saddle,0,.00635],.00037);
  const p=saddle.geometry.attributes.position;
  for(let i=0;i<p.count;i++){
    const u=Math.min(1,Math.max(0,(p.getY(i)-a.stations[0])/(a.stations[5]-a.stations[0])));
    const height=a.wood.wires[0][9]*(1-u)+a.wood.wires[5][9]*u;
    p.setZ(i,p.getZ(i)+(height-.004)*(.5+p.getZ(i)/.004));
  }
  saddle.geometry.computeVertexNormals();
  carved(parent,[.013,span,.00435],rose,[center+.007,0,.00655]);
  for(const dx of [.001,.013])carved(parent,[.001,span-.0003,.0007],bone,[center+dx,0,.00865],.00014);
  for(let i=0;i<a.stations.length;i++){
    const y=a.stations[i];
    const x=center+.007;
    const row=[[a.saddle,y,wireZ(a.wood.wires[i],0,0)/1000],[x-.007,y,.00446],[x+.006,y,.0044],
      [x+.0074,y,.0077],[x+.005,y+.001,.0095],[x-.0065,y+.0015,.0095],
      [x-.008,y+.0004,.0075],[x-.007,y-.001,.0089],[x+.005,y-.0016,.0095],
      [x+.0078,y-.0027,.008],[x+.0079,y-.006,.0076]];
    piping(parent,row,a.wood.wires[i][7]/2,string[i],72);
  }
  consolidate(parent);
}

// Side garland with a separate inside face. Use the outer plan path,
// not a solid extrusion, so opening the instrument exposes the cavity.
function rib(parent,edge,wood){
  const {rose,bone,ebony}=wood;
  const points=[],indices=[],uv=[];
  const depth=x=>.094+.007*Math.min(1,x/.245)-.002*Math.max(0,x/.245-1);
  for(let i=0;i<=edge.length;i++){
    const [x,y]=edge[i%edge.length];
    const prev=edge[(i+edge.length-1)%edge.length], next=edge[(i+1)%edge.length];
    const t=v(next[0]-prev[0],next[1]-prev[1],0).normalize();
    for(const d of [0,.0016]){
      for(const z of [-depth(x),-.001]){
        points.push(x-d*t.y,y+d*t.x,z);
        uv.push(.5+z/.38,i/edge.length);
      }
    }
    const k=i*4;
    if(i)for(const [a,b] of [[0,1],[1,3],[3,2],[2,0]]){
      indices.push(k+a-4,k+b-4,k+b,k+a-4,k+b,k+a);
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(points,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(indices);g.computeVertexNormals();
  mesh(parent,g,rose);
  for(const [z,w,m] of [[-.0017,.0018,ebony],[-.004,.0005,bone],[-.005,.00048,ebony],
    [-.097,.0017,ebony],[-.095,.00055,bone]]){
    piping(parent,edge.map(([x,y])=>[x,y,z<-.09?z+.099-depth(x):z]),w,m,480,true);
  }
  consolidate(parent);
}

function heatMap(scene,a){
  const field=new T.BufferGeometry();
  const count=a.vertices.length;
  const positions=new T.Float32BufferAttribute(a.vertices.flatMap(([x,y])=>[x,y,.0005]),3);
  const colors=new T.Float32BufferAttribute(new Float32Array(3*count),3);
  field.setAttribute("position",positions);
  field.setAttribute("color",colors);
  field.setIndex(a.faces.flat());
  const mat=new T.MeshBasicMaterial({side:T.DoubleSide,vertexColors:true,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
  const top=mesh(scene,field,mat);
  top.castShadow=false;
  const wires=new T.BufferGeometry();
  wires.setAttribute("position",positions);
  const edges=new Set();
  for(const face of a.faces)for(let j=0;j<3;j++){
    const u=face[j],w=face[(j+1)%3];
    edges.add(count*Math.min(u,w)+Math.max(u,w));
  }
  wires.setIndex(Array.from(edges).flatMap(k=>[Math.floor(k/count),k%count]));
  const grid=new T.LineSegments(wires,new T.LineBasicMaterial({transparent:true,opacity:.38,color:0xf0e7c7}));
  scene.add(grid);
  const cool=new T.Color(0x29ceb8),dark=new T.Color(0x1c252e),warm=new T.Color(0xffad4c);
  const pale=new T.Color(0xfffee4);
  const colour=new T.Color();
  const values=new Float64Array(count);
  return (d)=>{
    const single=d.view==="modes";
    grid.visible=d.mesh;
    top.visible=d.field||single||d.view==="plate"||d.airMap;
    if(!top.visible&&!grid.visible)return;
    const shapes=d.airMap?d.card.air:d.card.shapes;
    let peak=0;
    for(let i=0;i<count;i++){
      let z=0;
      if(single)z=shapes[d.mode][i];
      else for(let j=0;j<16;j++)z+=shapes[j][i]*d.row[6+j];
      values[i]=z;peak=Math.max(peak,Math.abs(z));
    }
    // Fixed displacement scale for a playing plate. Only the basis view
    // (whose normalization is arbitrary) uses a unit peak.
    for(let i=0;i<count;i++){
      const z=values[i], f=single?z/(peak||1):z/(d.airMap?12:8e-6);
      const u=Math.min(1,Math.abs(f));
      colour.copy(dark).lerp(f>0?warm:cool,Math.min(1,1.6*u)).lerp(pale,Math.max(0,u-.65)*2);
      colors.setXYZ(i,colour.r,colour.g,colour.b);
      const rise=single?.018*f:d.field?.008*Math.tanh(f):0;
      positions.setZ(i,.00055+rise);
    }
    positions.needsUpdate=colors.needsUpdate=true;
  };
}

// A full sine expansion on the active span. Pin the ends exactly. The
// silent side is straight between supports and carries no fitted waveform.
const divisions=192;
const basis=Float32Array.from({length:(divisions+1)*HARMONICS},(_,i)=>{
  const step=Math.floor(i/HARMONICS);
  return step===0||step===divisions?0:sin(PI*(i%HARMONICS+1)*step/divisions);
});

function vibratingWire(root,card,index,material){
  const sides=12,tail=24,n=tail+divisions;
  const coords=new T.BufferAttribute(new Float32Array((n+1)*sides*3),3).setUsage(T.DynamicDrawUsage);
  const normals=new T.BufferAttribute(new Float32Array(coords.array.length),3);
  const g=new T.BufferGeometry();
  const faces=[];
  for(let i=0;i<=n;i++){
    for(let j=0;j<sides;j++){
      const t=2*PI*j/sides,k=i*sides+j,next=i*sides+(j+1)%sides;
      normals.setXYZ(k,0,cos(t),sin(t));
      if(i)faces.push(k-sides,next-sides,next,k-sides,next,k);
    }
  }
  g.setAttribute("position",coords);g.setAttribute("normal",normals);g.setIndex(faces);
  const line=mesh(root,g,material);
  line.castShadow=false;
  line.frustumCulled=false;
  const dot=mesh(root,new T.TorusGeometry(.00345,.00054,10,40),new T.MeshBasicMaterial({color:0xffca74}));
  dot.castShadow=false;
  const k=index*2*HARMONICS;
  return d=>{
    const fret=d.row[STOP+index],wire=d.card.wires[index],radius=wire[7]/2;
    const length=wire[0]*pow(2,-fret/12),scale=d.field&&!d.showHands?6:1;
    let side=0,inset=.006;
    for(let j=1;j<=4;j++){
      const p=SURFACE+j*TIP;
      if(d.section[p]===index+1&&d.section[p+2]===fret){
        side=d.row[FINGERS+TIP*j+10];
        inset=d.section[p+1];
      }
    }
    const first=fret?0:tail;
    g.setDrawRange(first*6*sides,(n-first)*6*sides);
    for(let i=first;i<=n;i++){
      const back=i<tail, f=back?i/tail:(n-i)/divisions;
      const x=back?(length-wire[0])*f+wire[0]:length*f;
      let dy=side*f,dz=d.section[PIN+index]*f;
      if(!back){
        let a=(n-i)*HARMONICS;
      for(let j=0;j<HARMONICS;j++){
          const s=basis[a++];
          dz+=s*d.section[k+j];dy+=s*d.section[k+j+HARMONICS];
        }
      }
      const z=back?(crownZ(-1000*x)*.001+radius+wire[8]*(1-f)):wireZ(wire,-1000*x,fret)*.001;
      const y=wireY(index,-1000*x,d.card.wires.length)*.001;
      for(let j=0;j<sides;j++){
        const s=i*sides+j;
        coords.setXYZ(s,card.saddle-x,y+scale*dy+normals.getY(s)*radius,z+scale*dz+normals.getZ(s)*radius);
      }
    }
    coords.needsUpdate=true;
    dot.position.set(card.saddle-length-inset,wireY(index,-1000*(length+inset),d.card.wires.length)*.001,crownZ(-1000*length)*.001+.0015);
    dot.visible=fret>0&&!d.showHands;
  };
}
export function makeGuitar(scene,a){
  const instrument=group(scene);
  const spruce=timber(false),rose=timber(true);
  const steel=enamel(0xd2c4ab,.29,.78), brass=enamel(0xc39147,.26,.87);
  const wood={spruce,rose,cedar:enamel(0x642d12,.38),bone:enamel(0xf3dfb2,.33),
    ebony:enamel(0x110d0a,.69),brass,steel,
    string:a.stations.map((_,i)=>i<3||i>=6?enamel(0xe0d6c9,.34,.67):enamel(0xd2c5a4,.28,.22))};
  wood.cedar.side=T.DoubleSide;
  const top=group(instrument),back=group(instrument),sides=group(instrument),bars=group(instrument);
  const surface=group(instrument),foot=group(instrument),neck=group(instrument),wires=group(instrument);
  const lining=group(instrument), cavity=group(instrument);
  const rim=new T.CatmullRomCurve3(a.outline.map(([x,y])=>v(x,y,0)),true);
  const edge=rim.getPoints(500).slice(0,-1).map(p=>[p.x,p.y]);
  const outline=()=>new T.Shape(edge.map(([x,y])=>new T.Vector2(x,y)));
  const [x,y,r]=a.mouth;
  const shape=outline(),hole=new T.Path();
  hole.absarc(x,y,r,0,PI*2,true);shape.holes.push(hole);
  plank(top,shape,-.00255,.00225,spruce,.0003);
  const [tiles,inlay]=rosette();
  mesh(top,tiles,inlay,x,y,.00011);
  for(const [distance,radius,mat] of [[.04371,.00037,wood.ebony],[.0451,.00033,wood.bone],[.06375,.00034,wood.ebony]])
    mesh(top,new T.TorusGeometry(distance,radius,8,192),mat,x,y,.00012);
  for(const [distance,radius,mat] of [[.0021,.00125,wood.ebony],[.0036,.00039,wood.bone],[.0044,.0004,wood.ebony]]){
    const path=edge.map(([u,w],i)=>{
      const t=rim.getTangent(i/edge.length);
      return [u-distance*t.y,w+distance*t.x,.00005];
    });
    piping(top,path,radius,mat,500,true);
  }
  consolidate(top);
  const rear=plank(back,outline(),-.099,.00255,rose);
  const p=rear.geometry.attributes.position;
  for(let i=0;i<p.count;i++){
    const u=p.getX(i),w=p.getY(i);
    const crown=.006*Math.max(0,1-((u-.25)/.245)**2-(w/.18)**2);
    p.setZ(i,p.getZ(i)+.005-.007*Math.min(1,u/.245)+.002*Math.max(0,u/.245-1)-crown);
  }
  rear.geometry.computeVertexNormals();
  // Only a small fraction of the exterior illumination enters the box.
  // Use separate inward-facing wood and paper, then let the open-body
  // view reveal the fully lit back and its centre strip.
  const interiorSkin=new T.MeshBasicMaterial({map:rose.map,color:0x1a1410});
  mesh(cavity,rear.geometry,interiorSkin,0,0,rear.position.z+.001);
  const card=document.createElement("canvas");
  card.width=660;card.height=360;
  const c=card.getContext("2d");
  c.fillStyle="#b48c5e";c.fillRect(0,0,660,360);
  c.strokeStyle="#502412";c.lineWidth=5;
  c.strokeRect(13,13,634,334);c.lineWidth=2;c.strokeRect(22,22,616,316);
  c.textAlign="center";c.fillStyle="#3e2214";
  c.font="bold 66px Georgia";c.fillText("FrankenSim",330,143);
  c.font="italic 44px Georgia";c.fillText("Estudio · K. 146",330,218);
  c.font="28px Georgia";c.fillText("Madrid     /     1964",330,290);
  const label=pixels(c);label.colorSpace=T.SRGBColorSpace;
  const stock=new T.MeshBasicMaterial({map:label,color:0x49392c});
  const tag=mesh(cavity,new T.PlaneGeometry(.075,.041),stock,.132,0,-.091);
  tag.scale.x=-1;
  stock.side=T.DoubleSide;
  rib(sides,edge,wood);
  // Section dimensions from the lining drawing. Block pitch is visual.
  const liningWood=enamel(0xd6a76d,.65);
  for(let j=0;j<150;j++){
    const t=(j+.5)/150,p=rim.getPointAt(t),dir=rim.getTangentAt(t);
    if(p.x<.009||p.x>.487)continue;
    const block=carved(lining,[.008,.007,.012],liningWood,[p.x-.005*dir.y,p.y+.005*dir.x,-.008],.00045);
    block.rotation.z=Math.atan2(dir.y,dir.x);
  }
  const blockWood=enamel(0x965228,.55);
  carved(lining,[.015,.048,.095],blockWood,[.48,0,-.05],.003);
  carved(lining,[.028,.058,.088],blockWood,[.016,0,-.047],.004);
  piping(lining,edge.map(([x,y],i)=>{
    const t=rim.getTangent(i/edge.length);
    return [x-.0034*t.y,y+.0034*t.x,-.089-.005*Math.sin(PI*x/.49)];
  }),.0032,blockWood,380,true);
  const seam=[];
  for(let i=0;i<=30;i++){
    const u=.013+i*.46/30;
    const rise=.006*Math.max(0,1-((u-.25)/.245)**2);
    seam.push([u,0,-.094+.005-.007*Math.min(1,u/.245)+.002*Math.max(0,u/.245-1)-rise]);
  }
  piping(lining,seam,.0026,liningWood,70);
  consolidate(lining);
  const blond=enamel(0xd4995a,.59),interior=enamel(0x8c532e,.68);
  for(const [name,x1,y1,x2,y2,width,h] of a.wood.bars){
    if(name==="bridge")continue;
    const front=name.startsWith("brace");
    const len=Math.hypot(x2-x1,y2-y1);
    const bar=carved(front?bars:back,[len,width,h],front?blond:interior,
      [(x1+x2)/2,(y1+y2)/2,front?-.0026-h/2:-.096+h/2],Math.min(width,h)/4);
    bar.rotation.z=Math.atan2(y2-y1,x2-x1);
  }
  consolidate(bars);
  consolidate(back);
  bridge(foot,wood,a);
  fingerboard(neck,wood,a);
  const guides=wood.string.map((m,i)=>vibratingWire(wires,a,i,m));
  const shade=heatMap(surface,a);
  const metal=new T.MeshPhysicalMaterial({color:0xf4bd60,roughness:.25,metalness:.96,
    side:T.DoubleSide,clearcoat:.41,clearcoatRoughness:.18});
  const satin=metal.clone();satin.roughness=.39;satin.color.set(0xf6cf8a);
  const parts=[];
  for(const g of [top,back,bars,foot,sides,neck,wires,lining])g.traverse(m=>{
    if(m.isMesh&&!m.material.isMeshBasicMaterial)parts.push([m,m.material]);
  });
  let lastGold,previous;
  return d=>{
    if(d===previous)return;
    previous=d;
    const gold=d.build==="gold";
    if(lastGold!==gold) {
      for(const [m,natural] of parts)m.material=gold?(natural===spruce||natural===wood.bone?satin:metal):natural;
      lastGold=gold;
    }
    const map=d.view==="plate"||d.view==="modes";
    const open=d.view==="inside";
    const face=(d.field&&d.view==="whole")||d.airMap;
    top.visible=!map&&!open&&!face;
    back.visible=sides.visible=!map;
    lining.visible=open;
    cavity.visible=!map&&!open;
    bars.visible=!map&&!d.airMap;
    neck.visible=foot.visible=wires.visible=!map&&!open&&!d.airMap;
    surface.visible=!open;
    shade(d);
    if(wires.visible)for(const update of guides)update(d);
  };
}

// Immutable canvas artwork is uploaded as a DataTexture. This also
// lets the renderer accumulate stationary samples across frames.
function pixels(c){
  const {width,height}=c.canvas;
  const image=c.getImageData(0,0,width,height);
  const t=new T.DataTexture(new Uint8Array(image.data.buffer),width,height);
  t.generateMipmaps=true;t.anisotropy=16;
  t.magFilter=T.LinearFilter;t.minFilter=T.LinearMipmapLinearFilter;
  t.needsUpdate=true;
  return t;
}

function timber(dark){
  const w=2048,h=768;
  const color=new Uint8Array(w*h*4),normal=new Uint8Array(color.length);
  const growth=new Float32Array(w);
  let rng=dark?7301:3153;
  const rand=()=>((rng=Math.imul(1664525,rng)+1013904223>>>0)/4294967296-.5);
  const pigment=growth.map(()=>rand());
  let phase=0;
  for(let i=0;i<w;i++){
    const uneven=1+.23*sin(i*.014)+.17*sin(i*.027)+.19*rand();
    phase+=uneven*(dark?.86:.74);
    growth[i]=phase;
  }
  for(let j=0;j<h;j++){
    const wandering=1.1*sin(.011*j)+.4*sin(.027*j)+.9*j/h;
    const light=dark?1:.98+.03*cos(j*.009);
    for(let i=0;i<w;i++){
      const x=Math.floor(Math.abs(i-w/2)+w/4);
      const k=4*(j*w+i);
      const ring=growth[x]+wandering+sin(.002*x+.008*j)*.87+rand()*.28;
      const late=pow(.5+.5*cos(ring),6);
      const fibres=pigment[x]+.42*pigment[x+2]+rand()*.35;
      const bands=.6*cos(.039*x+wandering*.18)+.25*sin(.113*x+.006*j)+.21*cos(.008*x-.01*j);
      const stripe=dark?.73+.22*bands+.23*fibres-.24*late+.1*sin(.26*x+wandering):
        light+.027*bands+.045*fibres-.105*late+.01*cos(.72*x+.016*j);
      const seam=(!dark&&Math.abs(i-w/2)<1)?.78:1;
      const f=seam*stripe;
      color[k]=Math.min(255,f*(dark?108:215));
      color[k+1]=f*(dark?49:143);
      color[k+2]=f*(dark?25:62);
      color[k+3]=255;
      normal[k]=128+(i<w/2?-1:1)*(late*15*sin(ring)+fibres*5);
      normal[k+1]=128+2*rand();normal[k+2]=normal[k+3]=255;
    }
  }
  const make=bytes=>{
    const tex=new T.DataTexture(bytes,w,h);
    tex.generateMipmaps=true;tex.minFilter=T.LinearMipmapLinearFilter;
    tex.magFilter=T.LinearFilter;tex.anisotropy=16;tex.needsUpdate=true;
    tex.wrapS=tex.wrapT=T.RepeatWrapping;
    return tex;
  };
  const map=make(color),normalMap=make(normal);map.colorSpace=T.SRGBColorSpace;
  return new T.MeshPhysicalMaterial({map,normalMap,normalScale:new T.Vector2(.19,.19),
    roughness:dark?.46:.48,clearcoat:dark?.21:.58,clearcoatRoughness:dark?.32:.28,
    reflectivity:.32,side:T.DoubleSide});
}
