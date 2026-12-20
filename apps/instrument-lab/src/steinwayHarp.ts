// Geometry of the string plane and the solved plate. The key setbacks
// and heights are a reconstruction. Bridge footpoints, speaking lengths,
// strike fractions, plate triangles and beam sections come from the solve.
import * as T from "three";
import {assemble, bar, bead, box, drawing, group, line, material, mesh, peg, section, tau,
        v, type Finishes} from "./steinwayCraft";
import {BOARD_Y,FALL,near} from "./steinwayCabinet";
import {clamp,course,type Frame,type Model} from "./steinwayTrace";

export type Course = {
  key:number; x:number; ebony:boolean; start:T.Vector3; end:T.Vector3; crown:T.Vector3;
  along:T.Vector3; lateral:T.Vector3; pins:T.Vector3[]; count:number; length:number;
  mass:number; T:number; EI:number; strike:number; head:number; duplex:number; cents:number; radius:number;
};

export function layout(model:Model):Course[] {
  return Array.from({length:88},(_,i)=>{
    const data=model.course.subarray(i*course,(i+1)*course);
    const key=i+21,x=data[0]!*.001,ebony=data[1]!==0;
    const [bx,by,count,length,mass,tension,EI,strike,head,duplex,cents]=Array.from(data.subarray(2)) as
      [number,number,number,number,number,number,number,number,number,number,number];
    const bass=i<20;
    const end=near(bx,by,bass?.064:.038);
    // The scale file clamps several treble seats to a single FE node.
    // Fan the last nine unisons over the bridge cap for the drawing.
    if(i>=80)end.x=.627+(i-80)*.007;
    const axis=bass?-.613+i*.01385:-.303+(i-20)*.01535-Math.max(0,i-69)*.00295;
    const dx=clamp((axis-end.x)/(1-strike),-length*.68,length*.68);
    const start=end.clone().add(v(dx,0,Math.sqrt(length*length-dx*dx)));
    const along=end.clone().sub(start).normalize(),lateral=v(-along.z,0,along.x);
    const crown=start.clone().lerp(end,strike);
    const pins=Array.from({length:count},(_,k)=>lateral.clone().multiplyScalar((bass?.00435:i>=80?.0021:.00324)*(k-(count-1)/2)));
    const density=model.meta.kind==="gold"?13600:7850;
    const radius=clamp(Math.sqrt(mass/(Math.PI*density)),.0005,.0022);
    return {key,x,ebony,start,end,crown,along,lateral,pins,count,length,mass,radius,T:tension,EI,
            strike,head,duplex,cents};
  });
}

function soundboard(parent:T.Group,m:Finishes,model:Model,gold:boolean) {
  const pos=new T.BufferAttribute(new Float32Array(3*model.nodes.length/2),3);
  const rgb=new T.BufferAttribute(new Float32Array(pos.array.length),3);
  const uv=new T.BufferAttribute(new Float32Array(model.nodes.length),2);
  const board=new T.BufferGeometry();
  const grain=2.245537269;
  for(let i=0;i<pos.count;i++) {
    const x=model.nodes[i*2]!,y=model.nodes[i*2+1]!;
    pos.setXYZ(i,x-.675,BOARD_Y,-y-FALL);
    uv.setXY(i,x*Math.cos(grain)+y*Math.sin(grain),y*Math.cos(grain)-x*Math.sin(grain));
    rgb.setXYZ(i,1,1,1);
  }
  board.setIndex(new T.BufferAttribute(Uint16Array.from(model.triangles),1));
  board.setAttribute("position",pos);
  board.setAttribute("color",rgb);
  board.setAttribute("uv",uv);
  board.computeVertexNormals();
  const finish=gold?m.brass.clone():m.spruce.clone();
  finish.side=T.DoubleSide;
  const falseColor=material(0xffffff,.63);
  falseColor.vertexColors=true;falseColor.side=T.DoubleSide;
  const panel=mesh(parent,board,finish);
  const grid=new T.LineSegments(new T.WireframeGeometry(board),
    new T.LineBasicMaterial({color:0xd1faf5,transparent:true,opacity:.18,depthWrite:false}));
  grid.position.y=.00042;grid.visible=false;
  parent.add(grid);
  const beams=assemble(parent,g=>{
    for(let p=0;p<model.beams.length;p+=6){
      const a=model.beams.subarray(p,p+6);
      const point=(i:number)=>near(model.nodes[i*2]!,model.nodes[i*2+1]!,a[4]!);
      const b=point(a[0]!),end=point(a[1]!);
      bar(g,gold?m.plate:a[5]===1?m.walnut:m.maple,b,end,a[2]!,a[3]!,0);
    }
  });
  // Adjacent transverse samples retain their sign. Use a square-root
  // colour scale and a separate, linear visual deflection multiplier.
  const neutral=new T.Color(0x202e39),negative=new T.Color(0x39bdf6),positive=new T.Color(0xff994f);
  const tint=new T.Color();
  const field=new Float32Array(pos.count);
  function map(frame:Frame,mode:number,showMesh:boolean,gain:number,playing:boolean) {
    const r=model.meta.rank;
    const enabled=mode!==-2;
    grid.visible=enabled&&showMesh;
    if(!enabled && panel.material===finish)return;
    panel.material=enabled?falseColor:finish;
    let max=1e-12;
    for(let i=0;i<pos.count;i++){
      let y=0;
      if(mode===-1) {
        for(let j=0;j<r;j++)y+=model.shape[i*r+j]!*frame.q[j]!;
      } else if(mode>=0)y=model.shape[i*r+mode]!;
      field[i]=y;max=Math.max(Math.abs(y),max);
    }
    for(let i=0;i<pos.count;i++){
      const y=field[i]!;
      const value=mode===-1?y/Math.max(.000002,max):y/max;
      tint.copy(neutral).lerp(value<0?negative:positive,Math.sqrt(Math.min(1,Math.abs(value))));
      rgb.setXYZ(i,tint.r,tint.g,tint.b);
      const deflection=mode>=0?.05*value:clamp(gain*y,-.046,.046);
      pos.setY(i,BOARD_Y+(showMesh||playing?0:deflection));
    }
    pos.needsUpdate=true; rgb.needsUpdate=true;
    board.computeVertexNormals();
  }
  return {panel,beams,map,grid,field};
}

// Cast frame. The top rails lie over the tuning block. Capo bar and
// agraffes sit at the individual starting positions of the wires.
function casting(parent:T.Group,m:Finishes,keys:Course[]){
  return assemble(parent,g=>{
    const gild=m.plate;
    const groups=[keys.slice(0,20),keys.slice(20,47),keys.slice(47,70),keys.slice(70)];
    for(const range of groups) {
      const a=range.map(k=>k.start.clone());
      a[0]!.x-=.021;a.at(-1)!.x+=.023;
      const rail=a.map(k=>[k.x,k.z+.009]);
      const pinblock=[...rail,...rail.slice().reverse().map(([x,z])=>[x!,Math.max(z!+.10,-.196)])];
      section(g,gild,pinblock,a[0]!.y-.048,.032,.002);
      line(g,m.brass,a.map(x=>x.clone().add(v(0,-.005,.003))),.005,8,1);
      line(g,m.felt,a.map(x=>x.clone().add(v(0,-.010,.035))),.006,8,1);
    }
    const braces=[
      [[-.69,.114,-.201],[-.679,.117,-1.07],[-.676,.115,-2.49]],
      [[-.347,.121,-.205],[-.455,.128,-1.23],[-.58,.123,-2.477]],
      [[.067,.112,-.209],[.037,.123,-1.25],[.05,.108,-2.43]],
      [[.424,.112,-.237],[.355,.118,-.832],[.177,.111,-1.598]],
      [[.702,.111,-.235],[.679,.11,-.732],[.493,.107,-.91]],
    ];
    for(const outline of braces) {
      const p=outline.map(t=>v(t[0],t[1],t[2]));
      for(let j=0;j<2;j++) {
        const a=p[j]!,b=p[j+1]!;
        bar(g,gild,a,b,.05,.052,.008);
        bar(g,m.brass,a.clone().add(v(0,.027)),b.clone().add(v(0,.027)),.022,.004,.001);
      }
      for(const q of [p[0]!,p[2]!]){
        peg(g,gild,q.clone().add(v(0,-.05)),q.clone().add(v(0,.027)),.044,.037,18);
        peg(g,m.bronze,q.clone().add(v(0,.027)),q.clone().add(v(0,.029)),.014,.014,14);
        peg(g,m.steel,q.clone().add(v(0,.029)),q.clone().add(v(0,.033)),.008,.008,6);
      }
    }
    const rail=[[-.68,-2.26],[-.64,-2.43],[-.51,-2.533],[-.274,-2.56],
      [-.092,-2.54],[.034,-2.452],[.092,-2.32],[.163,-1.731],[.21,-1.365],[.286,-1.149],
      [.426,-.98],[.565,-.872],[.681,-.747],[.69,-.608]].map(([x,z])=>v(x,.082,z));
    line(g,m.plate,rail,.031,16,3);
    line(g,m.brass,rail.map(p=>p.clone().add(v(0,.029))),.005,10,3);
    for(const point of rail){
      peg(g,m.bronze,point.clone().add(v(0,.026)),point.clone().add(v(0,.031)),.013,.013,16);
      peg(g,m.brass,point.clone().add(v(0,.031)),point.clone().add(v(0,.037)),.009,.009,6);
    }
    // Raised ribs and medallion in the bass opening.
    const badge=v(-.499,.119,-.687);
    peg(g,gild,badge.clone().add(v(0,-.062)),badge,.079,.07,32);
    const seal=drawing(512,512,c=>{
      c.fillStyle="#c48940";c.fillRect(0,0,512,512);
      c.strokeStyle="#66380e";c.lineWidth=6;c.fillStyle="#4b2b10";
      for(const r of [193,216,232]){
        c.beginPath();c.arc(256,256,r,0,tau);c.stroke();
      }
      c.textAlign="center";c.font="bold 140px Georgia";c.fillText("D",256,247);
      c.font="66px Georgia";c.fillText("274",256,334);
    });
    const disk=mesh(g,new T.CircleGeometry(.065,44),new T.MeshStandardMaterial({map:seal,roughness:.37,metalness:.42}));
    disk.rotation.x=-Math.PI/2;disk.position.copy(badge);disk.position.y+=.0004;
    for(const c of keys){
      const bass=c.key<=40;
      const start=c.start;
      if(c.key<75) {
        const b=start.clone();
        peg(g,m.brass,b.clone().add(v(0,-.023)),b.clone().add(v(0,.005)),.005,.004,9);
        bar(g,m.brass,b.clone().addScaledVector(c.lateral,-.006),b.clone().addScaledVector(c.lateral,.006),.006,.008,0);
      }
      c.pins.forEach((offset,j)=>{
        const a=start.clone().add(offset);
        const b=c.end.clone().add(offset);
        const p=a.clone().addScaledVector(c.along,-(.046+j*.021+(c.key%2)*.010));
        p.x+=(j-1)*.002;
        peg(g,m.steel,p.clone().add(v(0,-.022)),p.clone().add(v(0,.011)),.0032,.0028,7);
        peg(g,m.bronze,p.clone().add(v(0,-.003)),p.clone().add(v(0,.001)),.004,.004,8);
        peg(g,m.steel,a,p,.00058,.00058,5);
        const tail=b.clone().addScaledVector(c.along,bass?.051:Math.min(.079,Math.max(.032,c.duplex)));
        peg(g,m.brass,tail.clone().add(v(0,-.019)),tail.clone().add(v(0,.006)),.0025,.0023,7);
        peg(g,m.steel,b,tail,bass?.00086:.00054,bass?.00086:.00054,5);
        peg(g,m.steel,b.clone().add(v(.001,-.011)),b.clone().add(v(-.001,.004)),.0013,.0013,5);
      });
    }
  });
}

function strings(parent:T.Group,model:Model,keys:Course[],gold:boolean) {
  const sides=5,n=model.meta.stations;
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
  const frame=casting(g,m,keys);
  const wire=strings(g,model,keys,gold);
  return {g,board,frame,wire};
}
