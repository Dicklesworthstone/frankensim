// Geometry of the string plane and the solved plate. The key setbacks
// and heights are a reconstruction. Bridge footpoints, speaking lengths,
// strike fractions, plate triangles and beam sections come from the solve.
import * as T from "three";
import {assemble, bar, box, group, line, material, mesh, peg, rim, section, tau,
        v, type Finishes} from "./steinwayCraft";
import {BOARD_Y,FALL,casePath,near} from "./steinwayCabinet";
import {clamp,course,type Frame,type Model} from "./steinwayTrace";

export type Course = {
  key:number; x:number; ebony:boolean; start:T.Vector3; end:T.Vector3; crown:T.Vector3;
  along:T.Vector3; lateral:T.Vector3; pins:T.Vector3[]; count:number; length:number;
  mass:number; T:number; EI:number; strike:number; head:number; duplex:number; cents:number;
  core:number; radius:number;
};
const reconstructed=[.038,.064] as const;

export function layout(model:Model):Course[] {
  const [treblePlane,bassPlane]=model.meta.planes??reconstructed;
  return Array.from({length:88},(_,i)=>{
    const data=model.course.subarray(i*course,(i+1)*course);
    const key=i+21,x=data[0]!*.001,ebony=data[1]!==0;
    const [bx,by,count,length,mass,tension,EI,strike,head,duplex,cents]=Array.from(data.subarray(2)) as
      [number,number,number,number,number,number,number,number,number,number,number];
    const bass=i<20;
    const end=near(bx,by,bass?bassPlane:treblePlane);
    // Lay out the hammer line in three sections. Leave every bridge
    // termination at the load point used in the finite element solve.
    // That of key 40 is out of line, so its hammer moves away from key 39's.
    const axis=bass?-.613+i*.01385+(i===19?.0045:0):i<51?-.303+(i-20)*.01535:.17285+(i-51)*.01320;
    const dx=clamp((axis-end.x)/(1-strike),-length*.68,length*.68);
    const start=end.clone().add(v(dx,0,Math.sqrt(length*length-dx*dx)));
    const along=end.clone().sub(start).normalize(),lateral=v(-along.z,0,along.x);
    const crown=start.clone().lerp(end,strike);
    // Count the strings from the right. The solve takes the last one out
    // of the blow under the left pedal, when the hammers have slid right.
    const pins=Array.from({length:count},(_,k)=>lateral.clone().multiplyScalar((!bass?.00324:count>2?.0038:.00435)*((count-1)/2-k)));
    const core=model.sections[i*2]!,radius=core+model.sections[i*2+1]!;
    return {key,x,ebony,start,end,crown,along,lateral,pins,count,length,mass,radius,core,T:tension,EI,
            strike,head,duplex,cents};
  });
}

// Sweep the ribs, bridges and cut-off bar along their actual FE edges.
// A shared mitre at a bend keeps the two faces closed. Every corner of
// a section follows the same displacement as its foot on the panel.
function bracing(parent:T.Group,m:Finishes,model:Model,gold:boolean,skin:(i:number)=>number,edge:Iterable<[number,number]>){
  const b=model.beams,points=model.nodes;
  const [treblePlane,bassPlane]=model.meta.planes??reconstructed;
  const beams=group(parent),move:((y:Float32Array)=>void)[]=[];
  const node=(i:number)=>near(points[i*2]!,points[i*2+1]!,0);
  // The panel's edge leaves each of its nodes in two directions.
  const edges=new Map<number,T.Vector3[]>();
  for(const [i,j] of edge)for(const [p,q] of [[i,j],[j,i]] as const)
    edges.set(p,[...edges.get(p)??[],node(q).sub(node(p)).normalize()]);
  // A rib that ends on the edge is cut along it. A square end would
  // leave one corner standing out beyond the panel, and where a rib
  // leaves the edge at a shallow angle the next section would as well.
  function cut(end:number,i:number,corner:T.Vector3,into:T.Vector3){
    const a=node(end),half=corner.clone().sub(node(i)).setY(0);
    const along=edges.get(end)?.find(e=>e.dot(half)>.5*half.length());
    if(!along)return;
    const inward=into.clone().addScaledVector(along,-into.dot(along)).normalize();
    const beyond=a.sub(corner).dot(inward)/into.dot(inward)+.002;
    if(i===end||beyond>0)corner.addScaledVector(into,beyond);
  }
  // Both bridge paths run outwards from a shared foot on this panel.
  // The mitre must bisect the two outgoing tangents there as well.
  const forks=new Map<number,number[]>();
  for(let j=0;j<b.length;j+=6)if(b[j+5]===1){
    const i=b[j]!,next=forks.get(i)??[];
    next.push(b[j+1]!);forks.set(i,next);
  }
  for(const kind of [0,1,2]){
    const xyz:number[]=[],owners:number[]=[],cells:number[]=[],uv:number[]=[];
    function face(i:number,a:T.Vector3,c:T.Vector3,j:number,d:T.Vector3,e:T.Vector3){
      const n=owners.length;
      cells.push(n,n+1,n+2,n,n+2,n+3);
      owners.push(i,i,j,j);
      for(const p of [a,c,d,e]){xyz.push(p.x,p.y,p.z);uv.push(p.x+p.y,p.z+p.y);}
    }
    for(let p=0;p<b.length;){
      if(b[p+5]!==kind){p+=6;continue;}
      const first=p;
      const ids=[b[p]!],axes:T.Vector3[]=[];
      do{
        const i=b[p]!,j=b[p+1]!;
        axes.push(node(j).sub(node(i)).normalize());
        ids.push(j);p+=6;
      }while(p<b.length&&b[p+5]===kind&&b[p]===ids.at(-1));
      // Earlier takes have a tapered equivalent section. Reconstruct
      // its cap from the register it carries (nearest A0 or C8 seat).
      function distance(key:number){
        const j=(key-21)*course;
        const seat=near(model.course[j+2]!,model.course[j+3]!,0);
        return Math.min(...ids.map(i=>node(i).distanceToSquared(seat)));
      }
      const level=kind!==1?0:model.meta.planes?b[first+4]!+.5*b[first+3]!:
        distance(21)<distance(108)?bassPlane:treblePlane;
      const other=kind===1?forks.get(ids[0]!)?.find(i=>i!==ids[1]):undefined;
      let prev:T.Vector3[]=[];
      for(let k=0;k<ids.length;k++){
        const i=ids[k]!,a=node(i);
        const j=Math.max(0,k-1),l=Math.min(k,axes.length-1);
        // Earlier meshes stop at the final bearing. Leave maple beyond
        // the string for the rear bridge pins, carried by that same node.
        if(kind===1&&k===ids.length-1&&!model.meta.planes)a.addScaledVector(axes[l]!,.010);
        const incoming=!k&&other!==undefined?a.clone().sub(node(other)).normalize():axes[j]!;
        const axis=incoming.clone().add(axes[l]!).normalize();
        const mean=(c:number)=>(b[first+6*j+c]!+b[first+6*l+c]!)*.5;
        const side=v(axis.z,0,-axis.x).multiplyScalar(.5*mean(2)/axis.dot(axes[l]!));
        const bottom=BOARD_Y+(kind===1?skin(i):mean(4)-.5*mean(3));
        const top=BOARD_Y+(kind===1?level:-skin(i));
        const left=a.clone().sub(side),right=a.add(side);
        if(kind!==1)for(const [end,into] of [[ids[0]!,axes[0]!],[ids.at(-1)!,axes.at(-1)!.clone().negate()]] as const)
          if(node(end).distanceTo(node(i))<mean(2)){cut(end,i,left,into);cut(end,i,right,into);}
        const row=[left.clone().setY(bottom),right.clone().setY(bottom),right.setY(top),left.setY(top)];
        if(k)for(let h=0;h<4;h++)face(ids[k-1]!,prev[h]!,prev[(h+1)%4]!,i,row[(h+1)%4]!,row[h]!);
        else if(other===undefined)face(i,row[3]!,row[2]!,i,row[1]!,row[0]!);
        else if(level>(bassPlane+treblePlane)/2)face(i,row[3]!,row[2]!,i,
          right.clone().setY(BOARD_Y+treblePlane),left.clone().setY(BOARD_Y+treblePlane));
        if(k===ids.length-1)face(i,row[0]!,row[1]!,i,row[2]!,row[3]!);
        prev=row;
      }
    }
    const geo=new T.BufferGeometry();
    const pos=new T.Float32BufferAttribute(xyz,3);
    geo.setIndex(cells);geo.setAttribute("position",pos);geo.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
    geo.computeVertexNormals();
    mesh(beams,geo,gold?m.plate:kind===1?m.walnut:m.maple).frustumCulled=false;
    move.push(y=>{
      for(let i=0;i<owners.length;i++)pos.setY(i,xyz[3*i+1]!+y[owners[i]!]!);
      pos.needsUpdate=true;geo.computeVertexNormals();
    });
  }
  return {beams,bend:(y:Float32Array)=>move.forEach(f=>f(y))};
}

function soundboard(parent:T.Group,m:Finishes,model:Model,gold:boolean) {
  const n=model.nodes.length/2;
  const skin=(i:number)=>(model.thickness?.[i]??.008)*.5;
  const cells=Array.from(model.triangles);
  const edge=new Map<number,[number,number]>();
  const owner=Array.from({length:n*2},(_,i)=>i%n);
  // Retain the perimeter edges. The cut edge has its own normals.
  for(let p=0;p<model.triangles.length;p+=3){
    const a=cells[p]!,b=cells[p+1]!,c=cells[p+2]!;
    cells.push(c+n,b+n,a+n);
    for(const [i,j] of [[a,b],[b,c],[c,a]] as const)
      if(!edge.delete(j*n+i))edge.set(i*n+j,[i,j]);
  }
  for(const [a,b] of edge.values()){
    const i=owner.length;
    owner.push(a,b,b,a);
    cells.push(i,i+3,i+2,i,i+2,i+1);
  }
  const pos=new T.BufferAttribute(new Float32Array(3*owner.length),3);
  const rest=new Float32Array(pos.count);
  const rgb=new T.BufferAttribute(new Float32Array(pos.array.length),3);
  const uv=new T.BufferAttribute(new Float32Array(pos.count*2),2);
  const board=new T.BufferGeometry();
  const grain=2.245537269;
  for(let i=0;i<pos.count;i++) {
    const k=owner[i]!,x=model.nodes[k*2]!,y=model.nodes[k*2+1]!;
    const top=i<n||i>=2*n&&(i-2*n)%4<2;
    rest[i]=BOARD_Y+(top?1:-1)*skin(k);
    pos.setXYZ(i,x-.675,rest[i]!,-y-FALL);
    uv.setXY(i,x*Math.cos(grain)+y*Math.sin(grain),y*Math.cos(grain)-x*Math.sin(grain));
    rgb.setXYZ(i,1,1,1);
  }
  board.setIndex(cells);
  board.setAttribute("position",pos);
  board.setAttribute("color",rgb);
  board.setAttribute("uv",uv);
  board.computeVertexNormals();
  const finish=gold?m.brass.clone():m.spruce;
  finish.side=T.DoubleSide;
  const falseColor=material(0xffffff,.63);
  falseColor.vertexColors=true;falseColor.side=T.DoubleSide;
  const panel=mesh(parent,board,finish);
  // release() visits the displayed material. A board swap in the
  // displacement view also retires the unmounted finish and its grain.
  board.addEventListener("dispose",()=>{
    const hidden=panel.material===finish?falseColor:finish;
    hidden.map?.dispose();hidden.dispose();
  });
  const grid=new T.LineSegments(new T.WireframeGeometry(board),
    new T.LineBasicMaterial({color:0xd1faf5,transparent:true,opacity:.18,depthWrite:false}));
  grid.position.y=.00042;grid.visible=false;
  parent.add(grid);
  const {beams,bend}=bracing(parent,m,model,gold,skin,edge.values());
  // Adjacent transverse samples retain their sign. Use a square-root
  // colour scale and a separate, linear visual deflection multiplier.
  const neutral=new T.Color(0x202e39),negative=new T.Color(0x39bdf6),positive=new T.Color(0xff994f);
  const tint=new T.Color();
  const field=new Float32Array(n),offset=new Float32Array(n);
  let relief=false;
  const r=model.meta.rank;
  // Most of several hundred shapes are too still to see. Sum the others.
  const reach=new Float32Array(r),live=new Uint16Array(r);
  for(let i=0;i<model.shape.length;i++)reach[i%r]=Math.max(reach[i%r]!,Math.abs(model.shape[i]!));
  function map(frame:Frame,mode:number,showMesh:boolean,gain:number,playing:boolean) {
    const enabled=mode!==-2;
    grid.visible=enabled&&showMesh;
    if(!enabled && panel.material===finish)return;
    panel.material=enabled?falseColor:finish;
    let max=1e-12,top=0,moving=0;
    if(mode===-1){
      for(let j=0;j<r;j++)top=Math.max(top,Math.abs(frame.q[j]!)*reach[j]!);
      for(let j=0;j<r;j++)if(Math.abs(frame.q[j]!)*reach[j]!>2e-5*top)live[moving++]=j;
    }
    for(let i=0;i<n;i++){
      let y=0;
      if(mode===-1) {
        for(let h=0,row=i*r;h<moving;h++)y+=model.shape[row+live[h]!]!*frame.q[live[h]!]!;
      } else if(mode>=0)y=model.shape[i*r+mode]!;
      field[i]=y;max=Math.max(Math.abs(y),max);
    }
    const moved=enabled&&!showMesh&&!playing;
    for(let i=0;i<n;i++){
      const y=field[i]!;
      const value=mode===-1?y/Math.max(.000002,max):y/max;
      tint.copy(neutral).lerp(value<0?negative:positive,Math.sqrt(Math.min(1,Math.abs(value))));
      rgb.setXYZ(i,tint.r,tint.g,tint.b);
      offset[i]=moved?(mode>=0?.05*value:clamp(gain*y,-.046,.046)):0;
    }
    for(let i=n;i<pos.count;i++)rgb.copyAt(i,rgb,owner[i]!);
    rgb.needsUpdate=true;
    if(moved||relief){
      for(let i=0;i<pos.count;i++)pos.setY(i,rest[i]!+offset[owner[i]!]!);
      pos.needsUpdate=true;board.computeVertexNormals();
      bend(offset);
    }
    relief=moved;
  }
  return {panel,beams,map,grid,field};
}

// The cast perimeter follows the inside of the bent rim. The core prints
// are holes through the casting, leaving the spruce visible underneath.
// The web's outline, its openings and its bolts are traced on a straight-down
// photograph of a model D, scaled by the eight round openings (within 7 mm).
// Along the bass strings and round the tail it follows the solved bridge instead,
// 31 to 45 mm outside it. The real iron reaches over the piece that joins the two
// bridges. Here that piece has the full height that was solved.
// The iron ends at the tail: beside the straight side the soundboard is open.
function web(g:T.Group,m:Finishes){
  const holes=[
    [-.090,-2.394,.032],[-.031,-2.221,.043],[-.002,-2.038,.042],
    [.029,-1.752,.048],[.060,-1.534,.048],[.103,-1.32,.041],
    [.237,-1.05,.035],[.355,-.93,.029],
  ] as const;
  const tail=new T.CatmullRomCurve3([
    [-.487,-2.537],[-.473,-2.505],[-.478,-2.475],[-.505,-2.455],
    [-.54,-2.45],[-.566,-2.47],[-.57,-2.505],[-.553,-2.535]
  ].map(([x,z])=>v(x,0,z)),true).getPoints(64).slice(0,-1);
  // The case is walked from the front of the straight side round the tail.
  const iron=(p:number[])=>p[1]!<-.209&&!(p[0]!<-.6&&p[1]!>-2.475);
  const edge=casePath(-.091).filter(iron);
  const core=new T.CatmullRomCurve3([
    [.678,-.215],[.678,-.6],[.659,-.655],[.562,-.688],[.457,-.728],[.356,-.786],
    [.267,-.824],[.194,-.896],[.136,-.968],[.089,-1.037],[.033,-1.129],
    [-.038,-1.249],[-.085,-1.339],[-.134,-1.443],[-.115,-1.532],[-.036,-1.622],
    [-.033,-1.72],[-.053,-1.845],[-.077,-1.981],[-.112,-2.126],[-.15,-2.245],
    [-.21,-2.345],[-.275,-2.405],[-.345,-2.437],[-.41,-2.448],[-.475,-2.433],
    [-.525,-2.372],[-.565,-2.345],[-.615,-2.365],[-.656,-2.42]
  ].map(([x,z])=>v(x,0,z)),false,"centripetal").getPoints(279);
  section(g,m.plate,[...edge,...core.map(p=>[p.x,p.z])],.041,.022,.002,holes,
    [tail.map(p=>[p.x,p.z] as const)]);
  // The bead on the inner edge runs on into the rim by the straight side.
  line(g,m.plate,[...core,v(edge[0]![0],0,edge[0]![1])].map(p=>p.clone().setY(.064)),.006,10,1);
  line(g,m.plate,[...tail,tail[0]!].map(p=>p.clone().setY(.063)),.005,10,1);
  const lip=casePath(-.105).filter(iron).map(([x,z])=>v(x,.081,z));
  line(g,m.plate,lip,.019,14,1);
  line(g,m.brass,lip.map(p=>p.clone().setY(.098)),.003,8,1);
  for(const [x,z] of [[.649,-.89],[.463,-1.009],[.313,-1.166],[.225,-1.354],[.184,-1.576],
                      [.164,-1.79],[.138,-2.008],[.116,-2.192],[.101,-2.376],[.024,-2.535],
                      [-.158,-2.597],[-.356,-2.604],[-.545,-2.586],[-.7,-2.5]] as const){
    const p=lip.reduce((a,b)=>Math.hypot(b.x-x,b.z-z)<Math.hypot(a.x-x,a.z-z)?b:a);
    peg(g,m.plate,p.clone().setY(.062),p.clone().setY(.10),.023,.017,20);
    bolt(g,m,p.clone().setY(.10));
  }
  for(const [x,z,r] of holes){
    rim(g,m.plate,v(x,.062,z),r+.009,.009);
    rim(g,m.brass,v(x,.0695,z),r+.007,.0017);
    rim(g,m.plate,v(x,.063,z),r+.023,.0026);
  }
}

function bolt(g:T.Group,m:Finishes,p:T.Vector3){
  const at=(y:number)=>p.clone().add(v(0,y));
  peg(g,m.bronze,p,at(.0015),.011,.011,20);
  peg(g,m.steel,at(.0015),at(.006),.007,.007,6);
  peg(g,m.brass,at(.006),at(.0066),.004,.004,16);
  box(g,m.dark,p.x,p.y+.00665,p.z,.006,.00012,.0009);
}

// The cross-bracing stands above both string planes. Its plan follows a
// straight-down photograph of a model D, laid between this scale's own
// dampers and strings. The cross bar runs over the hammers, in front of the
// damper heads, which rise 10 mm into the space behind it. One tongue
// passes the break between bass and tenor and forks behind the dampers.
// Posts stand only on iron. From there low ribs run out to the rim.
function struts(g:T.Group,m:Finishes){
  const at=(x:number,z:number)=>v(x,.138,z);
  const low=at(-.658,-.425),fork=at(-.31,-.47),mid=at(.145,-.522),high=at(.426,-.546);
  const split=at(-.31,-.655),cross=at(-.535,-1.755);
  const heel=at(-.613,-2.427),toe=at(-.355,-2.53),bend=at(-.06,-1.5);
  const notch=at(.146,-1.055),corner=at(.426,-.89),last=at(.674,-.55);
  const front=[at(-.657,-.232),at(-.342,-.232),at(.145,-.232),at(.426,-.232),at(.657,-.232)];
  function brace(a:T.Vector3,b:T.Vector3,w=.017){
    const top=v(0,.012);
    bar(g,m.plate,a,b,w,.029,.004);
    bar(g,m.plate,a.clone().add(top),b.clone().add(top),w+.004,.009,.003);
    bar(g,m.brass,a.clone().add(v(0,.016)),b.clone().add(v(0,.016)),.005,.002,.0008);
  }
  for(const p of front){
    peg(g,m.plate,p.clone().setY(.052),p.clone().setY(.154),.028,.021,28);
    bolt(g,m,p.clone().setY(.154));
  }
  for(const [i,p] of [low,fork,mid,high].entries())brace(front[i]!,p);
  for(const [a,b] of [[low,fork],[fork,mid],[mid,high],[high,last],[low,cross],[fork,split],
                      [split,cross],[split,bend],[cross,toe],[cross,heel],[mid,notch],[high,corner]] as const)
    brace(a,b);
  brace(fork,notch,.012);
  for(const p of [heel,toe,bend,notch,corner]){
    peg(g,m.plate,p.clone().setY(.057),p.clone().setY(.154),.032,.018,24);
    bolt(g,m,p.clone().setY(.154));
  }
  // The treble end of the cross bar rests on the rim flange.
  // The hubs stand just over the painted line on the struts.
  peg(g,m.plate,last.clone().setY(.081),last.clone().setY(.1556),.011,.011,20);
  for(const p of [low,fork,split,cross,mid,high]){
    peg(g,m.plate,p.clone().setY(.122),p.clone().setY(.1556),.021,.019,24);
    bolt(g,m,p.clone().setY(.1556));
  }
  for(const rib of [
    [[-.06,.1,-1.5],[-.034,.082,-1.572],[.018,.069,-1.628],[.078,.067,-1.663],[.145,.07,-1.684]],
    [[.146,.1,-1.055],[.149,.082,-1.125],[.158,.069,-1.2],[.174,.067,-1.27],[.194,.069,-1.334]],
    [[.426,.1,-.89],[.424,.08,-.92],[.418,.07,-.955]]
  ])line(g,m.plate,rib.map(([x,y,z])=>v(x,y,z)),.0105,14,4);
  section(g,m.plate,[[-.397,-.219],[-.294,-.219],[-.305,-.462],[-.315,-.462]],.127,.024,.003);
}

// The pin plate ends short of the speaking lengths to clear the hammers.
// Its pins and bearings are shared with the isolated action.
function casting(parent:T.Group,m:Finishes,keys:Course[]){
  return assemble(parent,g=>{
    const gild=m.plate;
    web(g,m);
    box(g,m.walnut,0,.026,-.273,1.36,.052,.145,.005);
    box(g,gild,0,.053,-.223,1.347,.024,.046,.003);
    const groups=[keys.slice(0,20),keys.slice(20,47),keys.slice(47,70),keys.slice(70)];
    for(const range of groups) {
      const a=range.map(k=>k.start.clone());
      a[0]!.x-=.021;a.at(-1)!.x+=.023;
      const rail=a.map(k=>[k.x,k.z+.009]);
      const pinblock=[...rail,[a.at(-1)!.x,-.202],[a[0]!.x,-.202]];
      section(g,gild,pinblock,a[0]!.y-.029,.013,.001);
      if(range[0]!.key>40)line(g,m.felt,a.map(x=>x.clone().add(v(0,-.009,.031))),.007,12,1);
    }
    // The cap belongs to the FE bridge. Only the recessed hitch-pin
    // lands and the non-speaking lengths belong to this assembly.
    // The strings cross the bridge at a slant. A rear length that was not
    // solved is long enough for the land to stand clear of the bridge,
    // measured square to it. Behind a short solved length the land is narrow.
    const slant=keys.map((c,i)=>{
      const a=keys[i===20?20:Math.max(0,i-1)]!,b=keys[i===19?19:Math.min(87,i+1)]!;
      const line=b.end.clone().sub(a.end).normalize();
      return Math.abs(c.along.x*line.z-c.along.z*line.x);
    });
    const hitch=(c:Course)=>c.duplex>0?clamp(c.duplex,.024,.1):
      clamp(.04/slant[c.key-21]!,c.key<=40?.057:.063,.13);
    const width=(c:Course)=>clamp(2*(hitch(c)*slant[c.key-21]!-.018),.012,.036);
    for(const range of [keys.slice(0,20),keys.slice(20)]){
      const bass=range[0]!.key===21;
      const seats=range.map(c=>c.end.clone());
      const land=range.map(c=>c.end.clone().addScaledVector(c.along,hitch(c)));
      for(let j=0;j<range.length;j++){
        const b=seats[j]!,t=land[j]!;
        const c=range[j]!,w=j?Math.min(width(c),width(range[j-1]!)):width(c);
        // The lowest pin of the long bridge stands in the piece that joins the bridges.
        if(j&&c.key!==42){
          const s=land[j-1]!;
          bar(g,m.plate,s.clone().setY(b.y-.021),t.clone().setY(b.y-.021),w,.02,.001);
        }
        // Iron never touches the soundboard: these posts end inside the web.
        if(j%4===0&&c.key!==41)peg(g,m.plate,t.clone().setY(.045),t.clone().add(v(0,-.018)),w*.44,w*.39,16);
      }
      // Felt mutes the rear lengths that were not solved.
      const muted=range.filter(c=>!(c.duplex>0)&&c.key!==41);
      if(muted.length>1)line(g,m.felt,muted.map(c=>c.end.clone().addScaledVector(c.along,.66*hitch(c))),.007,10,2);
      if(bass)continue;
      // Under the bass strings the pins of the tenor stand on a strip of iron.
      // An arm cast over the end of the bridge ties it to the tail.
      const pins=land.slice(1,16),near:[number,number][]=[],far:[number,number][]=[];
      pins.forEach((p,j)=>{
        const d=pins[Math.min(j+1,pins.length-1)]!.clone().sub(pins[Math.max(j-1,0)]!).setY(0).normalize();
        near.push([p.x-d.z*.012,p.z+d.x*.012]);far.push([p.x+d.z*.048,p.z-d.x*.048]);
      });
      section(g,m.plate,[...near,...far.reverse()],.04,.02,.002);
      line(g,m.plate,[v(-.572,.047,-2.404),v(-.549,.09,-2.354),v(-.519,.096,-2.316),
        v(-.482,.088,-2.268),v(-.448,.054,-2.2)],.011,12,2);
    }
    for(const c of keys){
      c.pins.forEach(offset=>{
        const b=c.end.clone().add(offset);
        b.y+=c.radius;
        const tail=b.clone().addScaledVector(c.along,hitch(c));
        tail.y-=.003;
        peg(g,m.brass,tail.clone().add(v(0,-.019)),tail.clone().add(v(0,.006)),.0025,.0023,7);
        peg(g,m.steel,b,tail,c.core,c.core,8);
        for(const s of [-1,1]){
          const pin=b.clone().addScaledVector(c.along,.005*s).addScaledVector(c.lateral,s*(c.radius+.001));
          peg(g,m.steel,pin.clone().addScaledVector(c.lateral,s*.002).add(v(0,-.012)),
            pin.clone().add(v(0,.004)),.0011,.001,7);
        }
      });
    }
  });
}

function strings(parent:T.Group,model:Model,keys:Course[],gold:boolean) {
  const sides=8,n=model.meta.stations;
  const count=keys.reduce((a,k)=>a+k.count,0);
  const geometry=new T.BufferGeometry(),size=sides*(n+2)*count;
  const station=new T.BufferAttribute(new Float32Array(size*3),3).setUsage(T.DynamicDrawUsage);
  const normals=new T.BufferAttribute(new Float32Array(size*3),3);
  const colors=new T.BufferAttribute(new Float32Array(size*3),3).setUsage(T.DynamicDrawUsage);
  const index:number[]=[];
  const tint=[0xb6b9be,0xf5a765,0xfdd066].map(x=>new T.Color(x));
  const rest=new Float32Array(size);
  let idx=0;
  const bases:number[]=[];
  for(const c of keys) {
    bases.push(idx);
    const color=tint[gold?2:c.key<41?1:0]!;
    const radius=c.radius;
    for(const pin of c.pins) for(let i=0;i<n+2;i++){
      const p=c.start.clone().lerp(c.end,clamp((i-.5)/n,0,1)).add(pin);
      for(let j=0;j<sides;j++){
        const normal=c.lateral.clone().multiplyScalar(Math.cos(tau*j/sides));
        normal.y=Math.sin(tau*j/sides);
        normals.setXYZ(idx,normal.x,normal.y,normal.z);
        // The solver's zero plane is the surface touched by the felt.
        rest[idx]=p.y+radius*(1+normal.y);
        station.setXYZ(idx,p.x+radius*normal.x,rest[idx]!,p.z+radius*normal.z);
        colors.setXYZ(idx,color.r,color.g,color.b);
        const b=j===sides-1?idx+1-sides:idx+1;
        if(i)index.push(idx-sides,idx,b,b,b-sides,idx-sides);
        idx++;
      }
    }
  }
  geometry.setIndex(index);
  geometry.setAttribute("position",station);
  geometry.setAttribute("normal",normals);
  geometry.setAttribute("color",colors);
  const alloy=material(0xffffff,.34,.54);alloy.vertexColors=true;
  const harp=mesh(parent,geometry,alloy,false);
  // The action camera has a 48 kHz observation at each individual
  // contact. Join it to the fixed termination and the moving bridge.
  // The 120 Hz whole-wire snapshots would miss the entire compression.
  const closeup=new T.InstancedMesh(new T.CylinderGeometry(1,1,1,12),
    material(gold?0xfdd066:0xcdd7db,.34,.54),6);
  closeup.frustumCulled=false;closeup.visible=false;
  parent.add(closeup);
  const piece=new T.Object3D(),up=v(0,1),delta=v();
  function segment(i:number,a:T.Vector3,b:T.Vector3,r:number){
    delta.subVectors(b,a);
    piece.position.copy(a).lerp(b,.5);
    piece.scale.set(r,delta.length(),r);
    piece.quaternion.setFromUnitVectors(up,delta.normalize());
    piece.updateMatrix();
    closeup.setMatrixAt(i,piece.matrix);
  }
  const power=new Float32Array(88);
  const moved=new Set<number>();
  function update(frame:Frame,gain:number,detail:boolean,solo?:number) {
    closeup.visible=solo!==undefined;
    harp.visible=!closeup.visible;
    if(solo!==undefined) {
      const c=keys[solo]!,u=frame.hammer.get(c.key)?.u;
      const r=c.radius;
      const bridge=u?.[3]??frame.wire.get(c.key)?.bridge??0;
      for(const [i,pin] of c.pins.entries()){
        const centre=pin.clone();centre.y=r;
        const crown=c.crown.clone().add(centre),end=c.end.clone().add(centre);
        crown.y+=u?.[9+i]??bridge*c.strike;
        end.y+=bridge;
        segment(2*i,c.start.clone().add(centre),crown,r);
        segment(2*i+1,crown,end,r);
      }
      closeup.count=2*c.count;
      closeup.instanceMatrix.needsUpdate=true;
      return;
    }
    let changed=false,color=false;
    for(let i=0;i<88;i++){
      const c=keys[i]!;
      const reading=frame.wire.get(c.key);
      const a=bases[i]!,b=a+(n+2)*sides*c.count;
      const hot=Math.min(1,Math.sqrt(frame.energy[i]!)*7.2);
      if(Math.abs(power[i]!-hot)>.009 || (hot===0&&power[i]!==0)){
        power[i]=hot;
        const base=tint[gold?2:c.key<41?1:0]!;
        for(let j=a;j<b;j++){
          colors.setXYZ(j,base.r+hot*2.5,base.g+hot*.92,base.b*(1-.62*hot));
        }
        color=true;
      }
      if(!reading && !moved.has(i))continue;
      if(!reading || !detail) {
        if(!moved.delete(i)) continue;
        for(let j=a;j<b;j++)station.setY(j,rest[j]!);
      } else {
        moved.add(i);
        // A single measured member per unison. Leave the other members
        // at rest. Endpoints are the pin and the moving bridge.
        for(let k=0;k<n+2;k++){
          const u=k===0?0:k===n+1?reading.bridge:reading.y[k-1]!;
          for(let j=a+sides*k;j<a+sides*(k+1);j++)station.setY(j,rest[j]!+gain*u);
        }
      }
      changed=true;
    }
    if(color)colors.needsUpdate=true;
    if(changed)station.needsUpdate=true;
  }
  return {harp,closeup,update};
}

export function soundbox(parent:T.Group,m:Finishes,keys:Course[],model:Model,gold:boolean){
  const g=group(parent);
  const board=soundboard(g,m,model,gold);
  const frame=group(g);
  casting(frame,m,keys);
  const braces=assemble(frame,h=>struts(h,m));
  const wire=strings(g,model,keys,gold);
  return {g,board,frame,wire,braces};
}
