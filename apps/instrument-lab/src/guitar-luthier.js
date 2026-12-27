// X goes down the strings, +Y towards treble as on the plan.
// Metres throughout. The fretboard, pegbox, veneer,
// purfling and tie details carry no mechanical loads in this reduction.
import * as T from "three";
import {RoundedBoxGeometry} from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {crownZ,wireY,wireZ,neckSections,spanAt,lengthMM} from "./guitar-posture.js";
import setup from "../../../data/instruments/descriptions/guitar/setup.json" with {type:"json"};
import {HARMONICS,SURFACE,TIP,FINGERS,STOP,PIN,SHIFT,order} from "./guitar-engine.js";

const {PI,cos,sin,pow}=Math;
const mix=(a,b,u)=>a+u*(b-a);
const eased=(t,a=0,b=1)=>T.MathUtils.smoothstep(t,a,b);
const mm=.001;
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
function rod(parent,p,q,radius,material,segments=18){
  const a=v(...p), b=v(...q);
  const m=mesh(parent,new T.CylinderGeometry(radius,radius,a.distanceTo(b),segments),material);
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
      const g=m.geometry;
      if(!g.index)g.setIndex(Array.from({length:g.attributes.position.count},(_,i)=>i));
      g.applyMatrix4(m.matrix);
      g.clearGroups();
      return g;
    });
    const g=mergeGeometries(geometries);
    if(!g)throw Error("Incompatible surfaces on a static part");
    parent.remove(...parts);
    mesh(parent,g,mat);
  }
}

// Regular sampling lets continuous edges share normals while a fillet
// and a hard change of material can have their own pairs of end rows.
function surface(parent,finish,along,across,vertex,reverse=false){
  const points=[],uv=[],indices=[];
  for(let i=0;i<=along;i++)for(let j=0;j<=across;j++){
    const [x,y,z,u,w]=vertex(i,j);
    points.push(x,y,z);uv.push(u??i/along,w??j/across);
    if(i&&j){
      const k=i*(across+1)+j,a=k-across-2;
      if(reverse)indices.push(a,a+1,k,a,k,k-1);
      else indices.push(a,k-1,k,a,k,a+1);
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(points,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(indices);g.computeVertexNormals();
  return mesh(parent,g,finish);
}

// File a rounded crown to height along the flare of the board. The
// fret's longitudinal position and its high point stay on the string law.
function fret(parent,x,lo,hi,z,steel){
  const rows=[[0,.09],[.00006,.36],[.00023,.64],[.00045,.86],[.00073,.98],[.001,1]];
  const ends=[...rows.map(([t,r])=>[lo+t,r]),...rows.map(([t,r])=>[hi-t,r]).reverse()];
  surface(parent,steel,ends.length-1,20,(i,j)=>{
    const [y,r]=ends[i],a=j*PI/20;
    return [x+.00105*r*cos(a),y,z-.00114+.00114*r*sin(a)];
  });
}

// The string rests in a shallow U cut into bone at each end. Cap
// height interpolates between adjacent strings, including the bass
// extension whose action is constant across all four courses.
function nutProfile(plan,span){
  const wires=plan.wood.wires,n=wires.length;
  const seats=order(n).map(s=>{
    const wire=wires[s],y=wireY(s,-lengthMM,n)*mm,r=wire[7]/2;
    return [y,wireZ(wire,-lengthMM,0)*mm-r,r];
  });
  const points=[-span/2];
  for(const [y,,r] of seats)for(let k=-9;k<=9;k++)points.push(y+r*k/7);
  points.push(span/2);
  const crest=points.map(y=>{
    let j=0;
    while(j+1<n&&seats[j+1][0]<y)j++;
    const [ya,ha]=seats[j],[yb,hb]=seats[Math.min(n-1,j+1)];
    const h=mix(ha,hb,T.MathUtils.clamp((y-ya)/(yb-ya||1),0,1));
    let lip=.00035;
    for(const [c,,r] of seats)lip=Math.min(lip,r*(1-Math.sqrt(Math.max(0,1-((y-c)/r)**2))));
    return [y,h+lip];
  });
  const arc=[[0,0],[0,.84],[.02,.98],[.05,1],[.28,.99],[.64,.954],[.92,.89],[1,.85],[1,0]];
  return {crest,arc,width:.0042,floor:.00018};
}
function support(parent,wood,plan,nut,span){
  // The nut breaks on the fingerboard edge, the saddle in its centre.
  const x=nut?plan.saddle-spanAt(0):plan.saddle;
  const {width,floor:low,arc,crest}=nut?nutProfile(plan,span):plan.insert;
  const at=(i,j)=>{
    const [p,q]=arc[j],[y,z]=crest[i];
    return [x+width*((nut?0:.5)-p),y,mix(low,z,q)];
  };
  surface(parent,wood.bone,crest.length-1,arc.length-1,at);
  for(const i of [0,crest.length-1])surface(parent,wood.bone,arc.length-1,1,(j,k)=>{
    const [x,y,z]=at(i,j);
    return [x,y,k?z:low];
  },i===0);
}

// Mosaic rosette between radii 46 and 63 mm. A central woven flower
// in dyed veneer, two wheat borders and the outer maple fillets.
function rosette(){
  const c=document.createElement("canvas").getContext("2d");
  const n=2048;
  c.canvas.width=c.canvas.height=n;
  c.translate(n/2,n/2);c.scale(n/126,n/126);
  const ash="#f9d575",coal="#1c0d09",red="#a0290e",fern="#615822";
  const ring=(r,w,colour)=>{
    c.strokeStyle=colour;c.lineWidth=w;c.beginPath();c.arc(0,0,r,0,2*PI);c.stroke();
  };
  ring(54.5,18,coal);
  for(const sign of [1,-1]){
    for(const [d,w,col] of [[8.04,.44,red],[7.47,.56,ash],[6.87,.27,red],
      [5.76,.21,fern],[3.73,.26,ash],[3.44,.28,red],[3.06,.24,ash]]){
      ring(54.5+d*sign,w,col);
    }
    for(let j=0;j<226;j++){
      c.save();c.rotate(j*PI/113);
      c.translate(54.5+4.7*sign,0);
      c.transform(sign,0,sign*.16,1,0,0);
      c.beginPath();c.moveTo(-.81,-.69);c.lineTo(.82,.24);
      c.lineTo(.82,.85);c.lineTo(-.81,-.04);c.closePath();
      c.fillStyle=j%2?"#ecc05a":ash;c.fill();c.restore();
    }
  }
  const repeat=40;
  const tiles=[
    "ffdggddggdff",
    "fdgadddaggdf",
    "dgarrrragagd",
    "garrddrraada",
    "gardaadraagd",
    "garrddrraada",
    "dgarrrragagd",
    "fdgadddaggdf",
    "ffdggddggdff"
  ];
  const colors={f:"#ceb651",d:coal,r:red,a:ash,g:fern};
  for(let j=0;j<repeat;j++){
    for(let i=0;i<24;i++){
      c.save();c.rotate((j+i/24)*2*PI/repeat);
      for(let k=0;k<18;k++){
        const r=51.57+(k+.5)*.326;
        c.fillStyle=colors[tiles[k>>1][i>>1]];
        const arc=2*PI*r/(24*repeat);
        c.fillRect(r-.164,-.495*arc,.322,.99*arc);
      }
      c.restore();
    }
  }
  const map=pixels(c);
  map.colorSpace=T.SRGBColorSpace;
  return new T.MeshPhysicalMaterial({map,roughness:.42,clearcoat:.77,clearcoatRoughness:.23});
}

// The plates follow the splayed sides. Dimensions here are in the
// plate frame, with x along the rail and z normal to the head veneer.
// The worm shaft turns down behind the head, clear of adjacent keys.
function machine(head,wood,sign,side,flare,slope,shaft){
  const {steel,brass,oxide,pearl}=wood;
  const rail=group(head),pitch=.035;
  rail.position.set(-.029,sign*(.032+flare+.015*slope+.00068),shaft);
  rail.rotation.z=-sign*Math.atan(slope);
  const end=(side-1)*pitch;
  const outline=new T.Shape();
  outline.moveTo(.015,0);
  outline.bezierCurveTo(.015,-.006,.011,-.0077,.006,-.0077);
  outline.lineTo(-end-.005,-.0077);
  outline.bezierCurveTo(-end-.011,-.0077,-end-.013,-.003,-end-.017,-.0068);
  outline.quadraticCurveTo(-end-.021,-.0084,-end-.019,-.003);
  outline.quadraticCurveTo(-end-.021,0,-end-.019,.003);
  outline.quadraticCurveTo(-end-.021,.0084,-end-.017,.0068);
  outline.bezierCurveTo(-end-.013,.003,-end-.011,.0077,-end-.005,.0077);
  outline.lineTo(.006,.0077);
  outline.bezierCurveTo(.011,.0077,.015,.006,.015,0);
  for(const s of [-1,1]){
    const slit=new T.Path();
    slit.absellipse(-end-.013,s*.0028,.0045,.00137,0,2*PI,false,-s*.13);
    outline.holes.push(slit);
  }
  const plate=plank(rail,outline,-.0007,.0014,wood.nickel,.00014);
  plate.rotation.x=PI/2;
  plate.position.z=-.00138;
  const axle=sign*.00148;
  const ring=(x,y,z,r,thick,metal)=>{
    const o=mesh(rail,new T.TorusGeometry(r,thick,7,26),metal,x,y,z);
    o.rotation.x=PI/2;
  };
  const screw=(x,y,z,r,angle)=>{
    rod(rail,[x,y,z],[x,y+sign*.00052,z],r,oxide,22);
    const a=.84*r*cos(angle),b=.84*r*sin(angle),h=y+sign*.00054;
    rod(rail,[x-a,h,z-b],[x+a,h,z+b],.00014,steel,6);
  };
  for(const z of [-.00698,.00698]){
    rod(rail,[-end-.005,sign*.00089,z-.00138],[.007,sign*.00089,z-.00138],.00016,brass,8);
  }
  for(let i=0;i<side;i++){
    const x=-i*pitch*Math.hypot(1,slope),y=sign*.004;
    rod(rail,[x,-sign*.003,0],[x,y,0],.00454,oxide,32);
    // A single toothed rim per wheel. Keep the flats on the flanks
    // and bevel only the two cheeks.
    const gear=new T.Shape(),teeth=14;
    for(let j=0;j<teeth;j++)for(const [phase,r] of [[0,4.55],[.15,4.55],[.33,5.5],[.67,5.5],[.85,4.55]]){
      const a=(j+phase)*2*PI/teeth+.066*i;
      const u=r*mm*cos(a),v=r*mm*sin(a);
      if(j||phase)gear.lineTo(u,v);else gear.moveTo(u,v);
    }
    gear.closePath();
    const wheel=plank(rail,gear,0,.00355,brass,.000105);
    wheel.rotation.x=-sign*PI/2;
    wheel.position.set(x,sign*.0012,0);
    ring(x,sign*.00474,0,.00376,.00031,brass);
    screw(x,sign*.00485,0,.00248,1.33*i-.65);
    const h=x-.00744;
    rod(rail,[h,y,.0079],[h,y,-.0245],.0016,brass);
    const helix=[];
    for(let j=0;j<=84;j++){
      const a=2*PI*j/14;
      helix.push([h+.00222*cos(a),y+.00222*sin(a),.00685-j*.000157]);
    }
    piping(rail,helix,.00054,oxide,96);
    for(const [z0,z1,r] of [[.0057,.0076,.00308],[-.0057,-.008,.00324],[-.008,-.009,.00272],
      [-.009,-.012,.00199],[-.012,-.0131,.00262],[-.0131,-.0143,.00215]]){
      rod(rail,[h,y,z0],[h,y,z1],r,brass);
    }
    for(const z of [-.00681,.00681]){
      rod(rail,[h,axle*.29,z],[h,y,z],.001,brass,12);
      ring(h,y,z,.00175,.00025,steel);
    }
    const key=group(rail);
    key.position.set(h,y,-.0194);
    key.rotation.z=sign*(.45+2.19*i);
    const profile=[[-4.25,.13],[-4.14,.71],[-3.7,.99],[-2.96,1],[-1,.91],
      [0,.9],[1,.91],[2.96,1],[3.7,.99],[4.14,.71],[4.25,.13]];
    surface(key,pearl,profile.length-1,32,(a,j)=>{
      const angle=j*2*PI/32,[z,r]=profile[a],u=cos(angle),w=sin(angle);
      return [.0088*u*r,.0047*(1+.12*u*u)*w*r,z*mm];
    },true);
    rod(rail,[h,y,-.02347],[h,y,-.02469],.00234,brass);
    bead(rail,[h,y,-.02461],[.00184,.00184,.00054],oxide);
    if(i===side-1)continue;
    const mid=x-.0171;
    for(const j of [-1,1]){
      const q=mid+j*.00189;
      ring(q,sign*.00087,.00205*j-.00138,.00345,.000155,brass);
      ring(q,sign*.00087,.00205*j-.00138,.00255,.00012,brass);
    }
    screw(mid+.00262,sign*.00089,-.00476,.00164,i*.57);
  }
  screw(.01,sign*.00079,0,.00188,.45);
  // Geometry is already in the rail frame. Combine the buttons with
  // the rest of the plate without changing their individual rotations.
  for(const child of rail.children.slice())if(child.isGroup){
    for(const part of child.children.slice())rail.attach(part);
    rail.remove(child);
  }
  consolidate(rail);
}

function headstock(parent,wood,plan){
  const {cedar,rose,bone,string,brass,oxide}=wood;
  const count=plan.stations.length,side=count/2,outer=order(count),extra=count-6;
  const nut=plan.saddle-spanAt(0),half=.0255+extra*.0044;
  const head=group(parent);
  head.position.set(nut-.004,0,-.00086);head.rotation.y=-.31416;
  // Narrow the extended head towards the crown. The treble and bass
  // fans arrive at different angles on the six and the ten. The slots
  // follow the fans and end *inside* the carved outline on both.
  const run=.035*(side-3),flare=.0039*extra,shaft=-.0069;
  const slope=(.005-flare)/(.098+run);
  const near=extra?.030:.0144,far=extra?.015:.019;
  const radius=extra?.0102:.007;
  const slotY=x=>mix(near,far,(-x-.014)/(.093+run));
  const block=new T.Shape();
  block.moveTo(.0011,half);
  block.bezierCurveTo(-.007,half,-.009,.032+flare,-.014,.032+flare);
  // Carved shoulders and the small central tongue in the head photo.
  block.lineTo(-.112-run,.037);
  block.quadraticCurveTo(-.113-run,.031,-.119-run,.029);
  block.bezierCurveTo(-.118-run,.015,-.131-run,.013,-.1268-run,.00305);
  block.bezierCurveTo(-.1313-run,.0033,-.1313-run,-.0033,-.1268-run,-.00305);
  block.bezierCurveTo(-.131-run,-.013,-.118-run,-.015,-.119-run,-.029);
  block.quadraticCurveTo(-.113-run,-.031,-.112-run,-.037);
  block.lineTo(-.014,-.032-flare);
  block.bezierCurveTo(-.009,-.032-flare,-.007,-half,.0011,-half);
  block.closePath();
  for(const sign of [-1,1]){
    const slot=new T.Path(),a=Math.atan2(sign*(near-far),.093+run);
    slot.absarc(-.014,sign*near,radius,a-PI/2,a+PI/2,false);
    slot.absarc(-.107-run,sign*far,radius,a+PI/2,a+3*PI/2,false);
    slot.closePath();block.holes.push(slot);
  }
  plank(head,block,-.0169,.0162,cedar,.00048);
  plank(head,block,-.00018,.00162,rose,.00025);
  for(const sign of [-1,1]){
    machine(head,wood,sign,side,flare,slope,shaft);
    for(let i=0;i<side;i++){
      const x=-.029-.035*i,z=shaft,centre=slotY(x);
      const peg=t=>[x,sign*t,z];
      const s=outer[sign===-1?i:count-1-i];
      const wire=plan.wood.wires[s],r=wire[7]/2;
      const y=wireY(s,-lengthMM,count)*mm;
      const tie=centre+mm*(extra?[4.3,3.4,3.6,4.25,5.8]:[2.9,1.7,1.4])[i];
      rod(head,peg(centre-radius-.001),peg(centre+radius+.001),.00462,bone,32);
      for(const k of [-1,1])rod(head,peg(centre+k*radius),peg(centre+k*(radius-.00079)),.00488,brass,28);
      const path=[];
      for(let j=0;j<=92;j++){
        const a=j*PI/16;
        path.push([x-(.00462+r)*sin(a),sign*(tie-j*(wire[7]+.00012)/32),z+(.00462+r)*cos(a)]);
      }
      const tail=path.at(-1);
      rod(head,tail,[x,tail[1],z],r,string[s]);
      rod(head,[x,tail[1],z],[x+.00475,tail[1],z-.00028],.00082,oxide);
      piping(head,path,r,string[s],100);
      const start=parent.worldToLocal(head.localToWorld(v(...path[0])));
      rod(parent,[nut,y,wireZ(wire,-lengthMM,0)*mm],start.toArray(),r,string[s]);
    }
  }
  consolidate(head);
}

// The arched back is on the same parabolas as the shell in
// guitar_body.py. Mean square ordinate from its area quadrature.
const backAt=(x,y)=>-.094025-.0555805*x+.0928165*x*x+
  (.004/.183**2)*(y*y-.0076394307);

function neckStock(parent,wood,plan){
  const extra=plan.stations.length-6;
  const nut=plan.saddle-spanAt(0);
  const flare=x=>extra*(.0044+.00145*(x-nut)/spanAt(0));
  const rows=neckSections.map(([x,d,w])=>[plan.saddle+x*mm,d*mm,w*mm]);
  const wide=.0255+extra*.0044;
  // A rounded scarf meets the underside of the head under the nut.
  const scarf=[[-.012,.0194,.005],[-.009,.01835,.0032],[-.006,.01768,.00145],
    [-.004,.01715,.00072],[-.002,.017,.00019]].map(([x,h,w])=>[nut+x,h,wide+w,x]);
  const neck=[...scarf,...rows.map(([x,h,w])=>[x,h,w+flare(x),0])];
  const cedar=wood.cedar;
  const section=(x,y,z)=>[x,y,z,.5+y/.181+z/.114,.639+x/.43];
  surface(parent,cedar,neck.length-1,64,(i,j)=>{
    const a=j*PI/64,[x,h,w,t]=neck[i],flat=eased(-t,.002,.013);
    const sy=sin(a)**(1-.83*flat);
    const lateral=Math.sign(cos(a))*Math.abs(cos(a))**(1-flat*.39);
    return section(x,lateral*w,.0003-h*sy+flat*t*.31);
  });
  // The side edges reach the ribs well before the underside of the
  // neck turns into the heel. Interpolate the digitized widths at
  // 4.7 mm intervals down that heel (neck-heel-vector.tsv).
  const widths=[58.66,54.77,50.97,47.26,43.67,40.25,37.05,34.09,31.45,29.11,
    27.06,25.33,23.87,22.69,21.79,21.16,20.80,20.71,20.94,21.5,22.30];
  const [start,h,w]=neck.at(-1);
  const curve=new T.CatmullRomCurve3([[start,h],[-.048,.0218],[-.039,.0235],
    [-.031,.0267],[-.024,.0335],[-.0208,.044],[-.0216,.057],
    [-.0248,.072],[-.0296,.0855],[-.0332,.0934]].map(([x,z])=>v(x,z,0)));
  const heel=(i,j)=>{
    const t=i/72,a=j*PI/64,d=sin(a);
    const pt=curve.getPoint(t),rise=eased(t,.315,1);
    const front=mix(start,.004,eased(t,0,.495));
    const x=mix(front,pt.x,d);
    const z=mix(.0003-pt.y,.0003,(1-rise)*(1-d));
    const k=T.MathUtils.clamp(-z/.0047,0,20),l=Math.min(19,Math.floor(k));
    const width=.0005*mix(widths[l],widths[l+1],k-l)+flare(x)*(1-.83*k/20);
    const y=mix(w,width,eased(t,0,.46))*cos(a);
    return section(x,y,z);
  };
  surface(parent,cedar,72,64,heel);
  // Dark end cap with a fine layer of maple running just below it.
  for(const [h0,h1,mat] of [[0,.00055,wood.maple],[.00055,.00215,wood.rose]]){
    surface(parent,mat,64,1,(i,j)=>{
      const [x,y,z]=heel(72,i);
      return section(x,y,z-(j?h1:h0));
    });
  }
  surface(parent,wood.rose,64,1,(i,j)=>{
    const [x,y,z]=heel(72,i);
    return section(j?.004:x,y,z-.00215);
  },true);
}

const boardEnd=.115,bridgeReach=.0914,bridgeOffset=.0093,wingRadius=.014;
function boardWidth(plan,x){
  const nut=plan.saddle-spanAt(0),extra=plan.stations.length-6;
  return .051+(x-nut)*(.009/-nut)+extra*(.0088+.0029*(x-nut)/spanAt(0));
}
function fingerboard(parent,wood,plan){
  const {ebony,steel}=wood;
  const nut=plan.saddle-spanAt(0);
  const zAt=x=>crownZ((x-plan.saddle)*1000)*mm;
  const width=x=>boardWidth(plan,x);
  const board=new T.Shape(),end=boardEnd;
  const [mouth,y0,r]=plan.mouth;
  const edge=y=>Math.min(end,mouth-Math.sqrt(Math.max(0,(r+.00075)**2-(y-y0)**2)));
  board.moveTo(nut,width(nut)/2);
  for(let j=0;j<=72;j++){
    const y=(.5-j/72)*width(end);
    board.lineTo(edge(y),y);
  }
  board.lineTo(nut,-width(nut)/2);board.closePath();
  const slab=plank(parent,board,0,.0056,ebony,.00024);
  const pos=slab.geometry.attributes.position;
  for(let j=0;j<pos.count;j++){
    const z=pos.getZ(j);
    pos.setZ(j,z*(zAt(pos.getX(j))-.00112)/.00584);
  }
  slab.geometry.computeVertexNormals();
  for(let f=1;f<=19;f++){
    const x=plan.saddle-spanAt(f),z=zAt(x);
    const w=width(x)/2-.00019;
    if(x<edge(y0)-.00101)fret(parent,x,-w,w,z,steel);
    else{
      const gap=Math.sqrt(Math.max(0,(r+.0011)**2-(mouth-x-.00105)**2));
      fret(parent,x,-w,y0-gap,z,steel);
      fret(parent,x,y0+gap,w,z,steel);
    }
  }
  support(parent,wood,plan,true,width(nut));
  neckStock(parent,wood,plan);
  headstock(parent,wood,plan);
  consolidate(parent);
}

function bridge(parent,wood,a){
  const {rose,bone,string}=wood;
  const X=a.saddle,span=Math.max(...a.stations)-Math.min(...a.stations)+.0223;
  const half=span/2;
  // The end scoop takes wood off the *top* of the wing. The whole
  // rectangular footprint stays glued down. The grain runs along Y.
  const corner=X+bridgeOffset;
  const uv=(x,y,z)=>[x,y,z,.5+(x-corner)/.17,.5+y/.217];
  const edge=bridgeReach;
  for(const sign of [-1,1]){
    const shape=(i,j)=>{
      const t=i/48*2-1,y=mix(half-.00028,edge,j/38);
      const dip=.006*(1-.55*t*t);
      const chamfer=1-.77*eased(y,edge-dip,edge+.00024);
      return uv(corner+wingRadius*t,sign*y,(.0012+.0033*pow(1-t*t,1.65))*chamfer);
    };
    surface(parent,rose,48,38,shape,sign<0);
    for(const i of [0,48])surface(parent,rose,38,1,(j,k)=>{
      const [x,y,z]=shape(i,j);
      return uv(x,y,k?z:0);
    },(i===0)===(sign===1));
    surface(parent,rose,48,1,(i,j)=>{
      const [x,y,z]=shape(i,38);
      return uv(x,y,j?z:0);
    },sign>0);
  }
  const at=(u,w,h,x,z,mat=rose,b=.00028)=>{
    const part=carved(parent,[u,w,h],mat,[X+x,0,z],b);
    const {position:p,uv}=part.geometry.attributes;
    for(let i=0;i<p.count;i++)uv.setXY(i,.5+(p.getX(i)+x)/.165,.5+p.getY(i)/.217);
    return part;
  };
  // One section through the foot and both cheeks of the mortise.
  // 6 mm is the height at the slot. The 8.7 mm dimension is at the
  // tie block. Cut down behind the saddle for the falling strings.
  const {width,floor}=a.insert;
  const section=new T.Shape(),lip=width/2+.00005;
  section.moveTo(-.00464,.00005);
  section.lineTo(.0232,.00005);
  section.lineTo(.0232,.00255);
  section.lineTo(.00453,.00255);
  section.lineTo(.00453,.00443);
  section.lineTo(lip,.00595);
  section.lineTo(lip,floor-.00005);
  section.lineTo(-lip,floor-.00005);
  section.lineTo(-lip,.00595);
  section.bezierCurveTo(-.00366,.00595,-.00464,.0036,-.00464,.00005);
  section.closePath();
  const foot=plank(parent,section,0,span-.0001,rose,.00005);
  foot.rotation.x=PI/2;
  foot.position.set(X,half-.00005,0);
  const {position:pos,uv:figure}=foot.geometry.attributes;
  for(let i=0;i<pos.count;i++)figure.setXY(i,.5+(pos.getX(i)+pos.getY(i))/.165,.5+(half-pos.getZ(i))/.217);
  support(parent,wood,a,false);
  const x0=.0101,x1=.0231;
  const face=new T.Shape();
  face.moveTo(-half,.00247);face.lineTo(half,.00247);
  face.lineTo(half,.00836);face.lineTo(-half,.00836);face.closePath();
  const bore=.00455;
  for(let i=0;i<a.stations.length;i++){
    const hole=new T.Path();
    hole.absarc(a.stations[i],bore,a.wood.wires[i][7]/2+.00028,0,PI*2,true);
    face.holes.push(hole);
  }
  const block=plank(parent,face,0,x1-x0,rose,.00011);
  block.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(v(0,1,0),v(0,0,1),v(1,0,0)));
  block.position.x=X+x0;
  const {position:p,uv:grain}=block.geometry.attributes;
  for(let j=0;j<p.count;j++)grain.setXY(j,.5+(p.getZ(j)+p.getY(j))/.165,.5+p.getX(j)/.217);
  const mid=(x0+x1)/2;
  for(const [inset,color,z] of [[0,bone,.00855],[.00128,wood.dyed,.00861],[.00181,wood.maple,.00867],[.0022,rose,.00873]]){
    at(.01295-2*inset,span-.0002-2*inset,.00036,mid,z,color,.000088);
  }
  for(let i=0;i<a.stations.length;i++){
    const y=a.stations[i],wire=a.wood.wires[i],r=wire[7]/2,nylon=i>=3&&i<6;
    const h=wireZ(wire,0,0)*mm;
    const wirePath=points=>piping(parent,points.map(([x,v,z])=>[X+x,y+v,z]),r,string[i],points.length*6);
    // A tiny radius on the entry lip, straight on both sides of it.
    wirePath([[0,0,h],[.0089,0,bore+(h-bore)*.099],[.01008,0,bore+.000046],
      [.01053,0,bore],[.02278,0,bore]]);
    if(a.stations.length===6){
      // The surveyed Esteso is strung through small coloured stops.
      const end=.02834;
      wirePath([[.02272,0,bore],[end,0,bore],[end+.00096,.00062,bore-.00048],
        [end+.0013,.00031,bore-.0014],[end+.00008,-.00075,bore-.00136],
        [end,-.00145,bore+.00022],[end+.0011,-.0022,bore+.00085]]);
      for(const [x,u,w,mat] of [[.02422,.00103,.00168,wood.bead],[.02675,.00148,.00196,nylon?wood.bead:wood.maple]]){
        bead(parent,[X+x,y,bore],[u,w,w],mat);
      }
    }else{
      // Tail from the hole, over the cap, under the standing length
      // and caught under the first turn behind the bone edge.
      const top=.00894+r,far=x1+r+.00016;
      const left=r+.0004;
      const row=[[.02272,0,bore],[far-.00021,0,bore],[far,0,bore+.00062],
        [far,0,top-.00073],[far-.00023,0,top-.00011],[x1-.00044,0,top],
        [mid,left,top],[x0+.00021,2.75*r,top],[x0-.00068,2.75*r,top-.00021],
        [.0084,2.7*r,bore+.00085],[.00804,1.48*r,bore-.00062],
        [.008,0,bore-.00068],[.008,-2.8*r,bore+.00033],
        [.00893,-3.2*r,top-.00033],[x0+.00015,-3.2*r,top]];
      for(let j=0;j<(nylon?2:1);j++){
        const x=mid-.0014+j*.00416;
        row.push([x-.00088,-2.9*r,top],[x,0,top+2.14*r],[x+.00083,3.3*r,top+.00006]);
        if(nylon&&!j)row.push([x+.00198,0,top+2.15*r]);
      }
      row.push([x1-.0005,3.25*r,top],[far,3.3*r,top-.00018],
        [far,3.28*r,top-.00126],[far+.00021,2.92*r,.00697],
        [far+2.4*r,0,.00665],[far+1.84*r,-.0028,.00643],[far+.00033,-.005,.00615]);
      wirePath(row);
    }
  }
  consolidate(parent);
}

// Indirect light is occluded where the fingerboard and bridge meet the
// top. Bake a soft horizon at their actual footprints in plank UVs.
// The two neck widths share the wood maps, but not this contact map.
function soundboard(plan,spruce){
  const mat=spruce.clone(),w=384,h=512;
  const data=new Uint8Array(w*h*4).fill(255);
  for(let j=0;j<h;j++){
    const x=.245+.51*((j+.5)/h-.5);
    const board=x<boardEnd+.032;
    const dx=Math.max(0,board?x-boardEnd:Math.abs(x-plan.saddle-bridgeOffset)-wingRadius);
    if(dx>.032)continue;
    const extent=board?boardWidth(plan,x)/2:bridgeReach;
    for(let i=0;i<w;i++){
      const y=.38*Math.abs((i+.5)/w-.5),dy=Math.max(0,y-extent);
      const distance=Math.sqrt(dx*dx+dy*dy);
      if(distance>.032)continue;
      const height=board?.006:y<.05?.008:.004;
      const sky=distance/Math.sqrt(distance*distance+height*height);
      data[4*(j*w+i)]=Math.round(255*(.28+.72*sky));
    }
  }
  const map=new T.DataTexture(data,w,h);
  map.magFilter=map.minFilter=T.LinearFilter;
  map.needsUpdate=true;
  mat.aoMap=map;
  return mat;
}

// The plates meet along the outline, with a different depth at
// every station. A triangulation of the perimeter alone cuts straight
// through the arch. Carry the curvature over the entire back instead.
const frontGauge=.002468,rearGauge=.002312;
function shell(a,wood,top,back,sides,lining,cavity){
  const {spruce,rose,bone,ebony,maple,dyed}=wood;
  const rim=new T.CatmullRomCurve3(a.outline.map(([x,y])=>v(x,y,0)),true);
  const count=464;
  rim.arcLengthDivisions=count*3;
  const edge=rim.getSpacedPoints(count).slice(0,-1);
  const path=edge.map(({x,y},i)=>{
    const t=edge[(i+1)%count].clone().sub(edge[(i+count-1)%count]).normalize();
    return d=>[x-d*t.y,y+d*t.x];
  });
  const [mx,my,r]=a.mouth;
  const face=new T.Shape(edge.map(p=>new T.Vector2(p.x,p.y))),hole=new T.Path();
  hole.absarc(mx,my,r,0,PI*2,true);face.holes.push(hole);
  plank(top,face,.00016-frontGauge,frontGauge-.00032,soundboard(a,spruce),.00016);
  mesh(top,new T.RingGeometry(.046,.063,384),wood.inlay,mx,my,.000092);
  for(const [distance,radius,mat] of [[.04384,.00034,dyed],[.04441,.00024,bone],[.04519,.00049,ebony],[.06325,.00035,ebony]])
    mesh(top,new T.TorusGeometry(distance,radius,8,256),mat,mx,my,.00005);

  const plate=(i,j)=>{
    const t=i/36,p=edge[j%count],x=mix(.245,p.x,t),y=p.y*t;
    return [x,y,backAt(x,y),.5+y/.38,.5+(x-.245)/.51];
  };
  surface(back,rose,36,count,plate,true);
  const inside=surface(back,rose,36,count,plate);
  inside.position.z=rearGauge;
  // A shaded interior appears through the soundhole. Remove this
  // shading layer in the cutaway to let light reach the linings.
  const shadow=new T.MeshBasicMaterial({map:rose.map,color:0x473629});
  const liningFace=mesh(cavity,inside.geometry.clone(),shadow,0,0,rearGauge+.00019);
  liningFace.castShadow=false;
  // Turn the side grain along the bouts. Offset alternate strips in
  // from the outer contour to form the purfling, instead of pipes
  // that float clear of the curved ribs at the waist.
  function band(parent,mat,rows,under=false){
    surface(parent,mat,count,rows.length-1,(i,j)=>{
      const [d,h]=rows[j],[x,y]=path[i%count](d);
      const z=under?backAt(x,y)+h:h;
      return [x,y,z,.5+z/.23,3*i/count];
    },under);
  }
  surface(sides,rose,count,1,(i,j)=>{
    const [x,y]=path[i%count](0);
    const z=j?-.0021:backAt(x,y)+.002;
    return [x,y,z,.5+z/.23,3*i/count];
  });
  surface(sides,rose,count,1,(i,j)=>{
    const [x,y]=path[i%count](.00165);
    const z=j?-frontGauge:backAt(x,y)+rearGauge;
    return [x,y,z,.5+z/.23,3*i/count];
  },true);
  for(const [under,parent] of [[false,top],[true,back]]){
    const h=under?1:-1;
    const trim=(mat,rows)=>band(parent,mat,rows.map(([x,z])=>[x*mm,z*mm*h]),under);
    trim(ebony,[[-.27,4.8],[-.27,.63],[-.23,.38],[-.113,.14],[.14,-.045],[.42,-.134],[2.3,-.134]]);
    trim(maple,[[2.3,-.134],[2.87,-.134]]);
    trim(ebony,[[2.87,-.134],[3.62,-.134]]);
    trim(under?bone:dyed,[[3.62,-.134],[4.1,-.134]]);
    trim(ebony,[[4.1,-.134],[4.76,-.134],[4.76,.034]]);
    trim(bone,[[-.25,5.46],[-.27,4.8]]);
    trim(ebony,[[0,6.2],[-.21,6.06],[-.25,5.46]]);
  }
  // Fine maple back strip, sunk into the centre joint. Start and
  // end inside the binding, where the two halves really meet.
  for(const [lo,hi,mat] of [[-.001,-.00062,ebony],[-.00062,.00062,maple],[.00062,.001,ebony]])
    surface(back,mat,80,1,(i,j)=>{
      const x=.0046+.4798*i/80,y=j?hi:lo,depth=.000114;
      return [x,y,backAt(x,y)-depth];
    },true);
  // Continuous back lining, separate triangular glue blocks under
  // the top. Stop at the neck and tail blocks.
  band(lining,maple,[[.0015,.0021],[.00465,.0021],[.00465,.0127],[.0044,.0135],[.0038,.0141],[.00148,.0141]],true);
  const total=rim.getLength(),n=Math.round(total/.0095);
  const ledge=[[.00148,-frontGauge],[.01044,-frontGauge],[.01044,-.005],[.005,-.0149],[.0042,-.01545],[.00148,-.01545]];
  for(let i=0;i<n;i++){
    const p=rim.getPointAt((i+.5)/n),t=rim.getTangentAt((i+.5)/n);
    if((p.x<.025&&Math.abs(p.y)<.031)||(p.x>.466&&Math.abs(p.y)<.026))continue;
    const facet=(j,k)=>{
      const [d,z]=ledge[j],u=total/n*(k-.5)*.866;
      return [p.x-d*t.y+u*t.x,p.y+d*t.x+u*t.y,z];
    };
    surface(lining,spruce,ledge.length-1,1,facet,true);
    for(const k of [0,1]){
      surface(lining,spruce,ledge.length-1,1,(j,side)=>side?facet(j,k):facet(0,k),!!k);
    }
  }
  for(const [x,w,l] of [[.014,.058,.0255],[.479,.048,.0158]]){
    const bottom=backAt(x,0)+rearGauge;
    carved(lining,[l,w,-frontGauge-bottom],wood.cedar,[x,0,(bottom-frontGauge)/2],.0027);
  }
  surface(lining,spruce,76,4,(i,j)=>{
    const x=.005+.479*i/76,y=[-.00493,-.00493,-.0044,.0044,.00493][j];
    const h=[0,.00096,.0015,.0015,0][j];
    return [x,y,backAt(x,y)+rearGauge+h];
  });
  label(cavity,lining,mx,my,wood.print);
  consolidate(top);
  consolidate(sides);
  consolidate(lining);
  // Inset endpoints that terminate on the rim. Both corners, including
  // the end of a skew bar, have to be inside the side on each course.
  return (x,y)=>{
    let inBody=false;
    for(let j=0;j<count;j++){
      const a=edge[j],b=edge[(j+1)%count];
      if((a.y>y)!==(b.y>y)&&mix(a.x,b.x,(y-a.y)/(b.y-a.y))>x)inBody=!inBody;
    }
    return inBody;
  };
}

function imprint(){
  const paper=document.createElement("canvas");
  paper.width=950;paper.height=520;
  const c=paper.getContext("2d");
  c.fillStyle="#e6c18a";c.fillRect(0,0,950,520);
  c.strokeStyle="#64311b";
  for(const d of [15,22,49,54,72]){
    c.lineWidth=d===54?4:2;
    c.strokeRect(d,d,950-2*d,520-2*d);
  }
  c.textAlign="center";c.fillStyle="#542611";
  for(let i=35;i<950;i+=22)for(const y of [35,485]){
    c.save();c.translate(i,y);c.rotate(PI/4);c.strokeRect(-6,-6,12,12);c.restore();
  }
  c.font="italic 46px Georgia";c.fillText("Guitarra de concierto",475,150);
  c.font="bold 112px Georgia";c.fillText("FrankenSim",475,264);
  c.font="45px Georgia";c.fillText("E S T E S O    ·    1 9 6 4",475,348);
  c.font="italic 44px Georgia";c.fillText("Estudio   № 146",475,413);
  const print=pixels(c);print.colorSpace=T.SRGBColorSpace;
  return print;
}
function label(cavity,lining,mx,my,print){
  for(const [parent,tint] of [[cavity,0x826e52],[lining,0xe5d4bd]]){
    const stock=new T.MeshBasicMaterial({map:print,color:tint,side:T.DoubleSide});
    const tag=surface(parent,stock,28,20,(i,j)=>{
      const x=mx-.0054+.069*(.5-i/28),y=my+.0378*(j/20-.5);
      const seam=.0015*(1-eased(Math.abs(y),.0045,.0078));
      return [x,y,backAt(x,y)+rearGauge+.00045+seam];
    },true);
    tag.castShadow=false;
  }
}

function braces(a,bars,back,inBody,spruce){
  const blond=enamel(0xe3af6c,.62),heart=enamel(0x9f5630,.55);
  const layer=setup.reinforcement_mm,[cx,cy]=a.mouth;
  const annulus=new T.Shape(),hole=new T.Path();
  annulus.absarc(cx,cy,layer.ring_outer_radius*mm,0,2*PI,false);
  hole.absarc(cx,cy,layer.ring_inner_radius*mm,0,2*PI,true);
  annulus.holes.push(hole);
  const thickness=layer.ring_thickness*mm;
  plank(bars,annulus,-frontGauge-thickness+.00008,thickness-.00012,spruce,.00008);
  for(const [name,x1,y1,x2,y2,w,h] of a.wood.bars){
    if(name==="bridge")continue;
    const front=name.startsWith("brace"),parent=front?bars:back;
    const length=Math.hypot(x2-x1,y2-y1),dx=(x2-x1)/length,dy=(y2-y1)/length;
    if(name.startsWith("brace-axis-strip")||name==="brace-bridge-back"){
      // The centre seam and bridge backing are thin, flat pieces with
      // grain across the top. Avoid coincident faces at the glue line.
      const piece=carved(bars,[length,w,h],spruce,[(x1+x2)/2,(y1+y2)/2,-frontGauge-h/2+.00004],.00008);
      piece.rotation.z=Math.atan2(dy,dx);
      const {position:p,uv}=piece.geometry.attributes;
      for(let i=0;i<p.count;i++)uv.setXY(i,.5+(dx*p.getX(i)-dy*p.getY(i))/.38,.5+(dy*p.getX(i)+dx*p.getY(i))/.51);
      continue;
    }
    const along=(t,q)=>[x1+t*dx-q*dy,y1+t*dy+q*dx];
    const seat=s=>{
      for(let i=0;i<=40;i++){
        const u=i*.0005;
        const t=s?length-u:u;
        if([w/2+.0019,0,-w/2-.0019].every(q=>inBody(...along(t+(s?.002:-.002),q))))return t;
      }
      throw Error("Brace misses the rim");
    };
    const start=seat(0),end=seat(1);
    const rows=[[.5,0],[.498,.35],[.446,.73],[.37,.9],[.25,.973],[0,1],[-.25,.973],[-.37,.9],[-.446,.73],[-.498,.35],[-.5,0]];
    const finish=front?blond:heart;
    const at=(i,j)=>{
      const t=mix(start,end,i/48),[q,r]=rows[j],[x,y]=along(t,q*w);
      const u=Math.min(t-start,end-t),run=Math.min(.063,.22*length);
      const taper=front?.24+.76*eased(u,0,run):.47+.53*eased(u,.003,run);
      const z=front?-frontGauge:backAt(x,y)+rearGauge;
      return [x,y,z+(front?-1:1)*h*taper*r];
    };
    surface(parent,finish,48,rows.length-1,at,!front);
    if(front)surface(parent,finish,1,1,(i,k)=>at(i*48,k?0:rows.length-1));
    for(const i of [0,48])surface(parent,finish,rows.length-1,1,(j,k)=>k?at(i,j):at(i,0),!!i===front);
  }
  consolidate(bars);
  consolidate(back);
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

// The same pitch that sets the spacing of catches under the pad.
function woundFinish(wire,material,pitch){
  const d=wire[7],w=512,h=32;
  const texels=new Uint8Array(w*h*4);
  for(let i=0;i<w;i++)for(let j=0;j<h;j++){
    const k=4*(j*w+i),a=2*((1+16*i/w-j/h)%1)-1;
    const b=a*pitch/(PI*(d-pitch)),c=Math.sqrt(Math.max(0,1-a*a));
    const r=126/Math.hypot(a,b,c);
    texels[k]=128+a*r;texels[k+1]=128-b*r;texels[k+2]=128+c*r;texels[k+3]=255;
  }
  const detail=new T.DataTexture(texels,w,h);
  detail.wrapS=detail.wrapT=T.RepeatWrapping;
  detail.minFilter=T.LinearMipmapLinearFilter;detail.magFilter=T.LinearFilter;
  detail.generateMipmaps=true;detail.anisotropy=8;detail.needsUpdate=true;
  const finish=material.clone();
  finish.normalMap=detail;finish.normalScale.set(.72,.72);
  return [finish,16*pitch];
}

export function vibratingWire(root,card,index,material){
  const sides=12,tail=24,n=tail+divisions,stride=sides+1;
  const coords=new T.BufferAttribute(new Float32Array((n+1)*stride*3),3).setUsage(T.DynamicDrawUsage);
  const normals=new T.BufferAttribute(new Float32Array(coords.array.length),3).setUsage(T.DynamicDrawUsage);
  const uv=new T.BufferAttribute(new Float32Array((n+1)*stride*2),2).setUsage(T.DynamicDrawUsage);
  const pitch=card.wood.winding?.[index];
  const [finish,period]=pitch?woundFinish(card.wood.wires[index],material,pitch):[material,1];
  const g=new T.BufferGeometry();
  const faces=[];
  for(let i=0;i<=n;i++){
    for(let j=0;j<=sides;j++){
      const t=2*PI*j/sides,k=i*stride+j,next=k+1;
      normals.setXYZ(k,0,cos(t),sin(t));
      if(i&&j<sides)faces.push(k-stride,next-stride,next,k-stride,next,k);
    }
  }
  g.setAttribute("position",coords);g.setAttribute("normal",normals);g.setAttribute("uv",uv);g.setIndex(faces);
  const line=mesh(root,g,finish);
  line.castShadow=false;
  line.frustumCulled=false;
  const dot=mesh(root,new T.TorusGeometry(.00345,.00054,10,40),new T.MeshBasicMaterial({color:0xffca74}));
  dot.castShadow=false;
  const k=index*2*HARMONICS;
  const xyz=coords.array,normal=normals.array;
  const neutralY=new Float64Array(n+1),neutralZ=new Float64Array(n+1);
  const rim=new Float64Array(2*stride);
  let lastFret,lastWire,lastRadius;
  return d=>{
    const fret=d.row[STOP+index],wire=d.card.wires[index],radius=wire[7]/2;
    // Every ring has the same Float32 YZ normals. Keep their offsets
    // in double precision until the displaced vertex is stored.
    if(!Object.is(radius,lastRadius)){
      for(let j=0;j<stride;j++){
        rim[2*j]=normal[3*j+1]*radius;
        rim[2*j+1]=normal[3*j+2]*radius;
      }
      lastRadius=radius;
    }
    const length=spanAt(fret,wire),scale=d.field&&!d.showHands?6:1;
    let side=0,inset=.006;
    const grips=[];
    for(let j=1;j<=4;j++){
      const p=SURFACE+j*TIP,r=FINGERS+j*TIP;
      const f=d.section[p+2];
      if(d.section[p]!==index+1||!f||f>fret)continue;
      if(f===fret){
        side=d.row[r+10];
        inset=d.section[p+1]+d.row[SHIFT+index];
      }
      // At landing the final sample of the old speaking span is
      // relative to its own rest line. Use the new tail from bear().
      if(d.row[r+7]>0&&(f<fret||[4,5,8].includes(d.row[r+11])))
        grips.push({f,inset:f===fret?inset:d.section[p+1],y:d.section[p+9],z:d.section[p+8]});
    }
    const first=fret?0:tail;
    // The speaking span uses the same grid as its modal expansion.
    if(fret!==lastFret||wire!==lastWire){
      g.setDrawRange(first*6*sides,(n-first)*6*sides);
      for(let i=tail;i<=n;i++){
        const x=length*((n-i)/divisions);
        neutralZ[i]=wireZ(wire,-1000*x,fret)*.001;
        neutralY[i]=wireY(index,-1000*x,d.card.wires.length)*.001;
        for(let j=0;j<=sides;j++){
          const s=i*stride+j;
          coords.setX(s,card.saddle-x);
          uv.setXY(s,-x/period,j/sides);
        }
      }
      uv.needsUpdate=true;lastFret=fret;lastWire=wire;
    }
    if(fret){
      // Traverse the short legs from nut to sounding fret. Include
      // the actual mean wire position under each loaded patch. A
      // nearer crown takes up the sag if the straight line cuts it.
      const knots=[[wire[0],0,wire[8]]];
      for(const grip of grips.sort((a,b)=>a.f-b.f)){
        const {f,y,z}=grip,x=spanAt(f,wire),near=spanAt(f-1,wire);
        const [end,u,v]=knots.at(-1);
        if(end<=x)continue;
        const at=Math.max(x+.0001,Math.min(near-.0001,x+grip.inset));
        const q=(end-near)/(end-at);
        if(end>near&&mix(v,z,q)<0)knots.push([near,mix(u,y,q),0]);
        knots.push([at,y,z],[x,f===fret?side:0,f===fret?d.section[PIN+index]:0]);
      }
      if(knots.at(-1)[0]>length)knots.push([length,side,d.section[PIN+index]]);
      // Put a ring exactly at every bend even on the highest frets.
      for(let j=1,i=0;j<knots.length;j++){
        const [x0,y0,z0]=knots[j-1],[x1,y1,z1]=knots[j];
        const start=i,stop=Math.round(tail*j/(knots.length-1));
        for(;i<stop;i++){
          const u=(i-start)/(stop-start),x=mix(x0,x1,u);
          neutralY[i]=wireY(index,-1000*x,d.card.wires.length)*.001+mix(y0,y1,u);
          neutralZ[i]=crownZ(-1000*x)*.001+radius+mix(z0,z1,u);
          for(let k=0;k<=sides;k++){
            coords.setX(i*stride+k,card.saddle-x);
            uv.setXY(i*stride+k,-x/period,k/sides);
          }
        }
      }
      uv.needsUpdate=true;
    }
    const section=d.section,pin=section[PIN+index];
    function ring(i,dy,dz){
      const y=neutralY[i]+scale*dy,z=neutralZ[i]+scale*dz;
      for(let j=0,s=3*i*stride;j<stride;j++,s+=3){
        xyz[s+1]=y+rim[2*j];xyz[s+2]=z+rim[2*j+1];
      }
    }
    let i=first;
    for(;i<tail;i++)ring(i,side*0,pin*0);
    // Leave a whole number of four-station groups after the first ring.
    for(;i<=tail+divisions%4;i++){
      const f=(n-i)/divisions;
      let dy=side*f,dz=pin*f,a=(n-i)*HARMONICS;
      for(let j=0;j<HARMONICS;j++){
        const s=basis[a++];
        dz+=s*section[k+j];dy+=s*section[k+j+HARMONICS];
      }
      ring(i,dy,dz);
    }
    // Share the coefficient loads, keeping the sum in mode order at each station.
    for(;i<=n;i+=4){
      const t=n-i,f0=t/divisions,f1=(t-1)/divisions,f2=(t-2)/divisions,f3=(t-3)/divisions;
      let y0=side*f0,z0=pin*f0,y1=side*f1,z1=pin*f1;
      let y2=side*f2,z2=pin*f2,y3=side*f3,z3=pin*f3;
      let a=t*HARMONICS;
      for(let j=0;j<HARMONICS;j++,a++){
        const z=section[k+j],y=section[k+j+HARMONICS];
        const s0=basis[a],s1=basis[a-HARMONICS],s2=basis[a-2*HARMONICS],s3=basis[a-3*HARMONICS];
        z0+=s0*z;y0+=s0*y;z1+=s1*z;y1+=s1*y;
        z2+=s2*z;y2+=s2*y;z3+=s3*z;y3+=s3*y;
      }
      // Apply each radius offset to the four neighbouring rings together.
      y0=neutralY[i]+scale*y0;z0=neutralZ[i]+scale*z0;
      y1=neutralY[i+1]+scale*y1;z1=neutralZ[i+1]+scale*z1;
      y2=neutralY[i+2]+scale*y2;z2=neutralZ[i+2]+scale*z2;
      y3=neutralY[i+3]+scale*y3;z3=neutralZ[i+3]+scale*z3;
      const step=3*stride;
      for(let j=0,s=i*step;j<stride;j++,s+=3){
        const y=rim[2*j],z=rim[2*j+1];
        xyz[s+1]=y0+y;xyz[s+2]=z0+z;
        xyz[s+step+1]=y1+y;xyz[s+step+2]=z1+z;
        xyz[s+2*step+1]=y2+y;xyz[s+2*step+2]=z2+z;
        xyz[s+3*step+1]=y3+y;xyz[s+3*step+2]=z3+z;
      }
    }
    // Sweep the highlight along the deflected string. Measuring the
    // same azimuth on either side cancels its radius in the tangent.
    for(let i=first;i<=n;i++){
      const a=Math.max(i-1,first)*3*stride,b=Math.min(i+1,n)*3*stride;
      const dx=xyz[b]-xyz[a];
      const y=(xyz[b+1]-xyz[a+1])/dx,z=(xyz[b+2]-xyz[a+2])/dx;
      for(let s=3*i*stride;s<3*(i+1)*stride;s+=3)normal[s]=-y*normal[s+1]-z*normal[s+2];
    }
    coords.needsUpdate=normals.needsUpdate=true;
    dot.position.set(card.saddle-length-inset,wireY(index,-1000*(length+inset),d.card.wires.length)*.001,crownZ(-1000*length)*.001+.0015);
    dot.visible=fret>0&&!d.showHands;
  };
}
// Both neck widths belong to a single stage. Keep the high resolution
// maps resident just once, including when a player switches builds.
export function finishes(){
  const spruce=timber("spruce"),rose=timber("rosewood");
  const steel=enamel(0xd2c4ab,.29,.78), brass=enamel(0xc39147,.26,.87);
  return {spruce,rose,cedar:timber("cedar"),bone:enamel(0xf3dfb2,.33),
    ebony:timber("ebony"),brass,steel,oxide:enamel(0x42362c,.35,.77),
    pearl:enamel(0xfff4e0,.25,.12),maple:enamel(0xe6b769,.42),nickel:enamel(0xcec0a8,.31,.53),
    dyed:enamel(0x9a2917,.4),bead:enamel(0x991524,.17,.12),inlay:rosette(),print:imprint()};
}
export function makeGuitar(scene,a,palette){
  const instrument=group(scene);
  // Consolidate the fixed ties by finish. Each moving wound string
  // still clones its own material for the winding texture and pitch.
  const wound=enamel(0xe0d6c9,.34,.67),nylon=enamel(0xd2c5a4,.28,.22);
  const wood={...palette,string:a.stations.map((_,i)=>i<3||i>=6?wound:nylon)};
  const top=group(instrument),back=group(instrument),sides=group(instrument),bars=group(instrument);
  const surface=group(instrument),foot=group(instrument),neck=group(instrument),wires=group(instrument);
  const lining=group(instrument), cavity=group(instrument);

  const inBody=shell(a,wood,top,back,sides,lining,cavity);
  braces(a,bars,back,inBody,wood.spruce);

  bridge(foot,wood,a);
  fingerboard(neck,wood,a);
  const guides=wood.string.map((m,i)=>vibratingWire(wires,a,i,m));
  const shade=heatMap(surface,a);
  const metal=enamel(0xffc961,.174,.98);
  metal.side=T.DoubleSide;metal.envMapIntensity=1.24;
  const satin=metal.clone();satin.roughness=.325;satin.color.set(0xc18732);
  const engraved=metal.clone();engraved.roughness=.6;engraved.color.set(0xbe7d2b);
  engraved.roughnessMap=wood.inlay.map;
  const alloy=finish=>finish===wood.inlay?engraved:
    finish===wood.ebony||finish===wood.bone||finish===wood.oxide||finish===wood.cedar?satin:metal;
  const parts=[];
  for(const g of [top,back,bars,foot,sides,neck,wires,lining])g.traverse(m=>{
    if(m.isMesh&&!m.material.isMeshBasicMaterial)parts.push([m,m.material]);
  });
  // Still detached from the rotating stand. Include the pegbox and rail
  // transforms in the bounds, but never cache the strings or field surface.
  const fixed=[];
  instrument.updateMatrixWorld(true);
  for(const g of [top,back,bars,foot,sides,neck,lining,cavity])g.traverse(m=>{
    if(m.isMesh&&m.layers.mask===1&&m.frustumCulled){
      const box=new T.Box3().setFromObject(m).expandByScalar(.0005);
      fixed.push({mesh:m,box});
    }
  });
  let lastGold,previous;
  function update(d){
    if(d===previous)return;
    previous=d;
    const gold=d.build==="gold";
    if(lastGold!==gold) {
      for(const [m,natural] of parts)m.material=gold?alloy(natural):natural;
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
  }
  return {update,fixed};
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

function timber(species){
  const dark=species==="rosewood",cedar=species==="cedar",ebony=species==="ebony";
  const [red,green,blue]=dark?[106,53,24]:cedar?[147,74,34]:ebony?[31,21,18]:[226,137,43];
  const w=dark||species==="spruce"?2048:1024,h=dark?1024:512;
  const color=new Uint8Array(w*h*4),normal=new Uint8Array(color.length);
  const growth=new Float32Array(w);
  let rng=dark?7301:3153;
  const rand=()=>((rng=Math.imul(1664525,rng)+1013904223>>>0)/4294967296-.5);
  const pigment=growth.map(()=>rand());
  let phase=0;
  for(let i=0;i<w;i++){
    const uneven=1+.23*sin(i*.014)+.17*sin(i*.027)+.19*rand();
    phase+=uneven*(dark?.86:cedar?.55:ebony?.46:.74);
    growth[i]=phase;
  }
  // The two leaves are book-matched. Evaluate each growth line once
  // per row, retaining each pixel's original three independent draws
  // for grain, pigment and normal in scan order.
  const half=w/2,spruce=species==="spruce";
  const fibreGain=dark?.22:cedar?.134:ebony?.34:.068;
  const lateLoss=dark?.23:cedar?.13:ebony?.12:.143;
  const row=()=>new Float64Array(half+1);
  const rings=row(),fibre=row(),pores=row(),base=row();
  // Separate the across-grain phases from the lengthwise drift.
  // The angle sum needs just one sine/cosine pair per row or column.
  function wave(phase,cosine=false){
    const s=row(),c=row(),out=row();
    for(let d=0;d<=half;d++){
      const angle=phase(d+w/4);
      s[d]=sin(angle);c[d]=cos(angle);
    }
    return drift=>{
      const a=cosine ? -sin(drift) : cos(drift),b=cosine ? cos(drift) : sin(drift);
      for(let d=0;d<=half;d++)out[d]=s[d]*a+c[d]*b;
      return out;
    };
  }
  const bend=wave(x=>.002*x),broad=wave(x=>.039*x,true);
  const narrow=wave(x=>.113*x),slow=wave(x=>.008*x,true);
  const rays=wave(x=>.41*sin(.18*x)+2.4*pigment[Math.floor(x/13)]);
  const cells=wave(x=>2.4*x+pigment[x]*3,true);
  const figured=!cedar&&!ebony;
  const streak=dark?wave(x=>.26*x):wave(x=>.72*x,true);
  const ripple=dark?wave(x=>.01*x):wave(x=>.023*x);
  for(let d=0;d<=half;d++){
    const x=d+w/4;
    fibre[d]=pigment[x]+.42*pigment[x+2];
  }
  for(let j=0;j<h;j++){
    const wandering=1.1*sin(.011*j)+.4*sin(.027*j)+.9*j/h;
    const light=dark?1:.98+.03*cos(j*.009),drift=.27*sin(.01*j);
    const curved=bend(.008*j),wide=broad(wandering*.18),fine=narrow(.006*j),low=slow(-.01*j);
    const radial=rays(.32*j+.3*wandering),pits=cells(wandering*.3);
    const lines=figured?streak(dark?wandering:.016*j):null;
    const curls=figured?ripple(dark ? .008*j : drift):null;
    for(let d=0;d<=half;d++){
      const x=d+w/4;
      rings[d]=growth[x]+wandering+curved[d]*.87;
      const bands=.64*wide[d]+.25*fine[d]+.21*low[d];
      const ray=radial[d],p=Math.max(0,pits[d]),p2=p*p;
      const pore=pores[d]=p2*p2*p*Math.max(0,ray);
      base[d]=dark?.83+.21*bands+.1*lines[d]-.21*pore+.155*sin(.021*x+curls[d]):
        cedar?.89+.076*bands+.03*ray-.25*pore:
        ebony?.93+.19*bands-.4*pore:
        light+.038*bands+.011*ray+.012*lines[d]+.024*curls[d];
    }
    for(let i=0;i<w;i++){
      const d=Math.abs(i-half),k=4*(j*w+i);
      const ring=rings[d]+rand()*.28;
      const c=.5+.5*cos(ring),c2=c*c,late=c2*c2*c2;
      const fibres=fibre[d]+rand()*.35,pore=pores[d];
      const stripe=base[d]+fibres*fibreGain-late*lateLoss;
      const seam=spruce&&d===0?.81:1;
      const f=seam*stripe;
      color[k]=Math.min(255,f*red);
      color[k+1]=f*green;
      color[k+2]=f*blue;
      color[k+3]=255;
      normal[k]=128+(i<w/2?-1:1)*(late*17*sin(ring)+fibres*6+pore*16);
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
  const relief=(spruce||dark)?.25:.19;
  return new T.MeshPhysicalMaterial({map,normalMap,normalScale:new T.Vector2(relief,relief),
    roughness:ebony?.56:dark?.34:.40,clearcoat:ebony?.04:dark?.73:.64,clearcoatRoughness:dark?.17:spruce?.22:.245,
    reflectivity:.32,side:T.DoubleSide});
}
