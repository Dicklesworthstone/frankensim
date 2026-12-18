import * as T from "three";

type Shell = { name:string; vertices:T.Vector3[]; normals:T.Vector3[]; faces:number[] };
const V = T.Vector3;
const {sin, cos, exp, abs, PI} = Math;
const {lerp, smoothstep} = T.MathUtils;

// Optical finish only. The growth rings and the split maple figure share
// book-matched coordinates across both halves, including on the recurve.
export function varnish(maple=false) {
  const w=1536, h=1024;
  const dye=new Uint8Array(w*h*4), grain=new Uint8Array(dye.length), relief=new Uint8Array(dye.length);
  let state=9217;
  const random=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296-.5);
  // Uneven latewood spacing, mirrored across the centre seam. Integrate
  // the spacing so a narrow ring never pushes its neighbours backwards.
  const rings=new Float32Array(w);
  let phase=0;
  for(let i=0;i<=w/2;i++){
    phase+=.96+.31*sin(i*.034)+.19*cos(i*.096)+random()*.36;
    rings[w/2-i]=phase;
    if(i<w/2)rings[w/2+i]=phase;
  }
  const pores=rings.map(()=>random());
  for(let j=0;j<h;j++){
    const drift=.82*sin(j*.013)+.27*cos(j*.049), ripple=sin(j*.021);
    const fold=j*.32+.93*sin(j*.107)+1.5*sin(j*.043);
    for(let i=0;i<w;i++){
      const x=abs(i-w/2), y=j-425, k=4*(j*w+i);
      const s=sin(.016*x+.012*j), t=sin(.009*x-.005*j);
      const ring=rings[i]!+drift+.45*s+.21*t+random()*.13;
      const band=(.5+.5*cos(ring))**5;
      const flame=sin(fold+.022*x+2*s+1.4*t+.37*sin(.093*x+.07*j));
      const worn=.56+.15*sin(x*.016+.017*y+1.2*s)+.09*cos(.032*j-.018*x+2*t)+.09*ripple;
      const fibre=pores[Math.floor(i+drift+2)%w]!;
      const amber=worn**2, pore=fibre*.89+random();
      const value=1+(maple ? .19*flame-.046*band : -.26*band+.025*flame)
        +.115*pore+.043*sin(.34*ring+.005*j);
      // Pigment is deeper on the ribs. Flecks of the amber ground show
      // through the darker red glaze where the finish is thinner.
      dye[k]=Math.min(255,((maple?106:136)+87*amber)*value);
      dye[k+1]=((maple?34:43)+86*amber)*value;
      dye[k+2]=(9+28*amber)*value;
      dye[k+3]=255;
      grain[k]=255;
      grain[k+1]=Math.round(84+60*worn+38*band+28*pore);
      grain[k+2]=0;
      grain[k+3]=255;
      // Faint corrugation of the softer earlywood beneath the finish.
      // Mirror the cross-grain derivative at the centre joint.
      relief[k]=128+Math.sign(i-w/2)*(24*sin(ring)*band+2*s+6*pore);
      relief[k+1]=128+(maple?13*flame:2*t)+3*pore;
      relief[k+2]=255;
      relief[k+3]=255;
    }
  }
  const map=new T.DataTexture(dye,w,h), roughnessMap=new T.DataTexture(grain,w,h);
  const normalMap=new T.DataTexture(relief,w,h);
  map.colorSpace=T.SRGBColorSpace;
  for(const texture of [map,roughnessMap,normalMap]){
    texture.generateMipmaps=true;
    texture.minFilter=T.LinearMipmapLinearFilter;
    texture.magFilter=T.LinearFilter;
    texture.anisotropy=8;
    texture.needsUpdate=true;
  }
  return new T.MeshPhysicalMaterial({map,roughnessMap,normalMap,normalScale:new T.Vector2(.52,.52),
    roughness:.68,clearcoat:.84,clearcoatRoughness:.12,ior:1.5,side:T.DoubleSide});
}

function model(group:T.Group,g:T.BufferGeometry,m:T.Material) {
  const piece=new T.Mesh(g,m);
  piece.castShadow=piece.receiveShadow=true;
  group.add(piece);
  return piece;
}

// One continuous plate per side. The solver splits the table by material
// region, duplicating the nodes along seams. Weld only coincident positions.
// Interpolate the measured tangent planes at quarter triangles, leaving
// every original node in place and the acoustic surface entirely untouched.
export function plate(parent:T.Group, parts:Shell[], top:boolean, finish:T.MeshPhysicalMaterial) {
  const points:T.Vector3[]=[], normals:T.Vector3[]=[], faces:number[]=[];
  const index=new Map<string,number>(), boundary=new Map<string,[number,number]>();
  const neighbours:Set<number>[]=[];
  for(const part of parts.filter(p=>p.name.startsWith(top?"top-":"back-"))){
    const ids=part.vertices.map((p,i)=>{
      const key=p.toArray().join();
      let id=index.get(key);
      if(id===undefined){
        id=points.length;
        index.set(key,id);
        points.push(p);
        normals.push(new V());
        neighbours.push(new Set());
      }
      normals[id]!.add(part.normals[i]!);
      return id;
    });
    for(let i=0;i<part.faces.length;i+=3) {
      const tri=part.faces.slice(i,i+3).map(n=>ids[n]!);
      faces.push(...tri);
      for(let k=0;k<3;k++) {
        const a=tri[k]!,b=tri[(k+1)%3]!,key=a<b?a+"/"+b:b+"/"+a;
        neighbours[a]!.add(b);
        neighbours[b]!.add(a);
        if(!boundary.delete(key)) boundary.set(key,[a,b]);
      }
    }
  }
  normals.forEach(n=>n.normalize());
  const smooth=normals.map((n,i)=>{
    const mean=n.clone().multiplyScalar(neighbours[i]!.size*.64);
    for(const j of neighbours[i]!) mean.add(normals[j]!);
    return mean.normalize();
  });
  const edges=new Map(boundary.values()), prev=new Map([...edges].map(([a,b])=>[b,a]));
  const loops:number[][]=[];
  for(const first of edges.keys()){
    if(!prev.has(first)) continue;
    const loop:number[]=[];
    let a=first;
    while(prev.delete(a)){
      loop.push(a);
      a=edges.get(a)!;
    }
    if(a!==first || loop.length<3) throw new Error("Open plate outline");
    loops.push(loop);
  }
  const mid=new Map<number,number>(), n=points.length;
  const edgeKey=(a:number,b:number)=>Math.min(a,b)*n+Math.max(a,b);
  const half=(a:number,b:number)=>{
    const key=edgeKey(a,b), known=mid.get(key);
    if(known!==undefined) return known;
    const p=points[a]!,q=points[b]!, u=smooth[a]!,v=smooth[b]!;
    const r=p.clone().lerp(q,.5), d=q.clone().sub(p);
    const normal=u.clone().add(v).normalize();
    r.addScaledVector(normal,(v.dot(d)-u.dot(d))*.125);
    mid.set(key,points.length);
    smooth.push(normal);
    return points.push(r)-1;
  };
  // Smooth the traced sound holes along their perimeter. Use the same
  // samples for the bevel, bore and top to avoid cracks in close-ups.
  for(const loop of loops) {
    const path=new T.CatmullRomCurve3(loop.map(i=>points[i]!),true);
    loop.forEach((a,i)=>{
      const b=loop[(i+1)%loop.length]!;
      points[half(a,b)]=path.getPoint((i+.5)/loop.length);
    });
  }
  const triangles:number[]=[];
  for(let k=0;k<faces.length;k+=3){
    const a=faces[k]!,b=faces[k+1]!,c=faces[k+2]!, ab=half(a,b),bc=half(b,c),ca=half(c,a);
    triangles.push(a,ab,ca, ab,b,bc, ca,bc,c, ab,bc,ca);
  }
  const g=new T.BufferGeometry().setFromPoints(points);
  g.setIndex(triangles);
  g.setAttribute("normal",new T.Float32BufferAttribute(smooth.flatMap(p=>p.toArray()),3));
  g.setAttribute("uv",new T.Float32BufferAttribute(points.flatMap(p=>[p.x*2+.5,p.y+.6]),2));
  // Soft contact shading under the raised ebony fittings. Coloured only
  // on the wood, never multiplied into the stress or pressure palettes.
  // Distance from the actual scalloped edge, rather than an oval
  // painted over the waist. The darker glaze stops at the rolled lip.
  const rim=loops.filter(loop=>loop.some(i=>points[i]!.y>0)).flat().map(i=>points[i]!);
  // Cosine-weighted solid angle of a parallel strip from the table.
  // Approximate finite ends by the transverse strip in the other axis.
  const strip=(a:number,b:number,h:number)=>.5*(b/Math.hypot(b,h)-a/Math.hypot(a,h));
  const tint=points.flatMap(({x,y,z})=>{
    let distance2=.089**2;
    for(const p of rim) distance2=Math.min(distance2,(x-p.x)**2+(y-p.y)**2);
    const distance=Math.sqrt(distance2);
    const glaze=(1-smoothstep(distance,.008,.088))*(.92+.08*sin(51*y+10*x));
    const h=Math.max(.008,.025+.16*(.19-y)-z);
    const board=strip(-.03-x,.03-x,h)*strip(-.127-y,.21-y,h);
    const w=lerp(.015,.032,smoothstep(y,-.48,-.32));
    const gap=Math.max(.006,.012+.26*(y+.53)-z);
    const tail=strip(-w-x,w-x,gap)*strip(-.53-y,-.32-y,gap);
    // An upright strip blocks a different fraction of the hemisphere.
    const d=abs(y+.2135);
    const bridge=.5*(1-d/Math.hypot(d,.087))*strip(-.047-x,.047-x,d+.009);
    const feet=exp(-(((abs(x)-.035)/.013)**2+((y+.2135)/.011)**2));
    const occlusion=top ? (1-.88*board)*(1-.91*tail)*(1-.72*bridge)*(1-.84*feet) : 1;
    return [occlusion*(1-.66*glaze),occlusion*(1-.88*glaze),occlusion*(1-.86*glaze)];
  });
  g.setAttribute("color",new T.Float32BufferAttribute(tint,3));
  const wood=finish.clone();
  wood.vertexColors=true;
  model(parent,g,wood);
  const sign=top?1:-1;
  for(const loop of loops){
    const rim=loop.flatMap((a,i)=>[points[a]!,points[half(a,loop[(i+1)%loop.length]!)]!]);
    const outer=rim.some(p=>p.y>0);
    const winding=Math.sign(rim.reduce((sum,p,i)=>{
      const q=rim[(i+1)%rim.length]!;
      return sum+p.x*q.y-p.y*q.x;
    },0));
    // Sweep a rounded lip and twin ebony lines at constant distance
    // along the local inward normal, also through the C-bouts.
    const profile=outer ?
      [[.007,-.0027],[.001,-.0027],[-.0009,-.0018],[-.00145,0],[-.001,.0016],
       [.0004,.00245],[.0024,.002],[.0037,.00145],[.00435,.00132],[.0053,.00118],
       [.006,.00106],[.008,.00062],[.011,-.0008]] :
      [[.0002,.0004],[0,0],[.00025,-.0007],[.00025,-.0045],[.001,-.005]];
    const tones=outer ?
      [0x401905,0x602405,0x9c4512,0xc37629,0xe5a452,0xbf6e2b,0x7b2f0a,0x170d08,
       0xe9c589,0x170d08,0x742707,0x5c1a06] : [0x672408,0x30160b,0x130b06,0x080404];
    const pos:number[]=[],colors:number[]=[],ix:number[]=[];
    const stride=tones.length*2;
    rim.forEach((p,i)=>{
      const q=rim[(i+1)%rim.length]!,r=rim[(i+rim.length-1)%rim.length]!;
      const inward=new V(r.y-q.y,q.x-r.x,0).normalize().multiplyScalar(winding);
      for(let j=0;j<tones.length;j++){
        for(const k of [j,j+1]){
          const [d,z]=profile[k]!;
          pos.push(p.x+d!*inward.x,p.y+d!*inward.y,p.z+sign*z!);
          colors.push(...new T.Color(tones[j]).toArray());
        }
        const a=i*stride+2*j,b=(i+1)%rim.length*stride+2*j;
        ix.push(a,b,a+1,b,b+1,a+1);
      }
    });
    const roll=new T.BufferGeometry();
    roll.setAttribute("position",new T.Float32BufferAttribute(pos,3));
    roll.setAttribute("color",new T.Float32BufferAttribute(colors,3));
    roll.setIndex(ix);
    roll.computeVertexNormals();
    // Purfling needs hard colour boundaries but the rounded edge must
    // reflect the studio lights continuously across those same seams.
    const ns=roll.getAttribute("normal");
    for(let i=1;i<ns.count-1;i+=2){
      if((i+1)%stride===0)continue;
      const n=new V().fromBufferAttribute(ns,i).add(new V().fromBufferAttribute(ns,i+1)).normalize();
      for(const k of [i,i+1])ns.setXYZ(k,n.x,n.y,n.z);
    }
    model(parent,roll,new T.MeshPhysicalMaterial({vertexColors:true,roughness:.29,
      clearcoat:.54,clearcoatRoughness:.2,side:T.DoubleSide}));
  }
}

// Quarter-cut, unfinished maple. Rays cross the narrow fibres on the
// face of the cut. Project the same texture over the bevels and bores.
function bridgeMap() {
  const size=768, data=new Uint8Array(size*size*4);
  let state=7331;
  const random=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296);
  const fibres=Array.from({length:size},random);
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const x=i+1.7*sin(j*.018)+j*.021, y=j+.018*i+2*sin(i*.023);
    const fleck=(.5+.5*sin(y*.63+sin(y*.27)+.5*sin(.04*x)))**4;
    const ray=fleck*(.5+.5*sin(x*.098+2*sin(y*.21)))**3;
    const tint=.94-.18*ray+.07*fibres[Math.floor(x+size)%size]!+.065*(random()-.5)
      -.097*(.5+.5*sin(.48*x+sin(.056*x)))**5;
    const k=4*(j*size+i);
    data[k]=Math.min(255,248*tint);data[k+1]=193*tint;data[k+2]=117*tint;data[k+3]=255;
  }
  const map=new T.DataTexture(data,size,size);
  map.colorSpace=T.SRGBColorSpace;
  map.generateMipmaps=true;
  map.minFilter=T.LinearMipmapLinearFilter;
  map.magFilter=T.LinearFilter;
  map.anisotropy=8;
  map.needsUpdate=true;
  return map;
}

// A display carving through the actual crown slots and foot seats. Keep
// the analysis mesh separate so every stress triangle stays on its element.
export function carvedBridge(parent:T.Group, notches:T.Vector3[], feet:T.Vector3[]){
  const slots=[...notches].sort((p,q)=>p.x-q.x);
  const left=feet[0]!,right=feet[1]!;
  const outline=new T.Shape();
  const crown=[[-48,101],...slots.map(p=>[p.x*1000,p.z*1000]),[46,95]];
  outline.moveTo(-48,101);
  for(let i=1;i<crown.length;i++){
    const [x,z]=crown[i]!, [x0,z0]=crown[i-1]!;
    const slope=(j:number)=>{
      const p=crown[Math.max(0,j-1)]!,q=crown[Math.min(crown.length-1,j+1)]!;
      return (q[1]!-p[1]!)/(q[0]!-p[0]!);
    };
    const h=(x!-x0!)/3;
    outline.bezierCurveTo(x0!+h,z0!+h*slope(i-1),x!-h,z!-h*slope(i),x!,z!);
  }
  // Bass and treble wings, kidney cuts, ankles, then the two feet.
  const wing=(side:number,foot:T.Vector3)=>{
    const x=side*foot.x*1000,z=foot.z*1000;
    const path=[
      [46,95,44,76,39,65],[34,70],[36,75,33,79,30,78],
      [21,76,17,63,22,57],[27,51,33,56,32,63],[45,52],
      [45,52,39,53,36,51],[30,47,x-7,z+10,x-3,z+6],
      [x+1,z+2,x+8,z+6,x+9,z+4],[x+9,z-1],
      [x-10,z+1],[x-10,z+6],[x-6,z+7],[x-9,z+15,20,46,0,46],
    ];
    return path.map(row=>row.map((v,i)=>i%2?v:side*v));
  };
  const treble=wing(1,right),bass=wing(-1,left);
  bass[0]![0]=-48; bass[0]![1]=101;
  // Don't sample a straight cut as a cubic. Collinear samples leave
  // zero-area triangles at the feet after float32 conversion.
  for(const row of treble) {
    if(row.length===2) outline.lineTo(row[0]!,row[1]!);
    else outline.bezierCurveTo(...row as [number,number,number,number,number,number]);
  }
  for(let i=bass.length-1;i>=0;i--){
    const [x1,z1,x2,z2]=bass[i]!;
    const [x,z]=i?bass[i-1]!.slice(-2):[-48,101];
    if(bass[i]!.length===2) outline.lineTo(x!,z!);
    else outline.bezierCurveTo(x2!,z2!,x1!,z1!,x!,z!);
  }
  const heart=new T.Path();
  heart.moveTo(0,69);
  heart.bezierCurveTo(-2,75,-13,82,-11,87);
  heart.bezierCurveTo(-9,92,-2,90,0,84);
  heart.bezierCurveTo(2,90,9,92,11,87);
  heart.bezierCurveTo(13,82,2,75,0,69);
  outline.holes.push(heart);
  const shape=new T.ExtrudeGeometry(outline,{depth:4.2,curveSegments:22,bevelSize:.39,bevelThickness:.39,bevelSegments:5});
  const p=shape.getAttribute("position"), uv=shape.getAttribute("uv");
  const ns=shape.getAttribute("normal");
  for(let i=0;i<p.count;i++){
    const x=p.getX(i),z=p.getY(i),depth=p.getZ(i)-2.1;
    const u=T.MathUtils.clamp((z-22)/91,0,1);
    const taper=lerp(1.9,.48,smoothstep(u,0,1));
    const belly=1-.13*(x/50)**2;
    uv.setXY(i,.5+(x+.48*depth)/112,(z+.52*depth)/130);
    // Inverse-transpose of the taper Jacobian preserves a smooth face
    // through the heart, even where a long triangle crosses the waist.
    const n=new V().fromBufferAttribute(ns,i);
    n.z/=taper*belly;
    n.x+=n.z*depth*taper*.26*x/2500;
    n.y+=n.z*depth*belly*1.42*6*u*(1-u)/91;
    n.normalize();
    ns.setXYZ(i,n.x,n.y,n.z);
    p.setZ(i,depth*taper*belly);
  }
  const bridge=model(parent,shape,new T.MeshStandardMaterial({map:bridgeMap(),roughness:.62}));
  bridge.scale.setScalar(.001);
  bridge.rotation.x=PI/2;
  bridge.position.y=slots[0]!.y;
  return bridge;
}

// Bow-local X is distance along the ribbon. The frog remains the zero
// station so the same recorded travel works with both ribbon lengths.
export function bowModel(group:T.Group,width:number,ebony:T.Material,silver:T.Material) {
  const cane=new T.MeshPhysicalMaterial({color:0x782810,roughness:.32,clearcoat:.52,clearcoatRoughness:.21});
  const ivory=new T.MeshStandardMaterial({color:0xf7deb0,roughness:.52});
  const pearl=new T.MeshPhysicalMaterial({color:0xb6d3ca,roughness:.24,iridescence:.6});
  const ribbon=new T.BoxGeometry(.65,width,.00088,1,48,1);
  const colors=[], p=ribbon.getAttribute("position");
  for(let i=0;i<p.count;i++){
    const u=p.getY(i)/width;
    const strand=.88+.08*sin(231*u)+.04*cos(53*u)-.29*Math.abs(2*u)**6;
    colors.push(strand,strand,strand*.94);
  }
  ribbon.setAttribute("color",new T.Float32BufferAttribute(colors,3));
  const hair=ivory.clone();hair.vertexColors=true;
  model(group,ribbon,hair).position.set(-.325,0,.001);
  const camber=new T.CatmullRomCurve3([new V(-.65,0,.018),new V(-.46,0,.011),
    new V(-.19,0,.012),new V(-.05,0,.020),new V(.051,0,.024)]);
  const shaft=new T.TubeGeometry(camber,96,.0043,12);
  const points=shaft.getAttribute("position");
  for(let i=0;i<points.count;i++){
    const t=Math.floor(i/13)/96;
    const pt=new V().fromBufferAttribute(points,i).lerp(camber.getPointAt(t),.35*(1-t));
    points.setXYZ(i,pt.x,pt.y,pt.z);
  }
  model(group,shaft,cane);
  const solid=(path:T.Shape,depth:number,material:T.Material)=>{
    const g=new T.ExtrudeGeometry(path,{depth,bevelThickness:.00032,bevelSize:.00032,bevelSegments:3});
    const m=model(group,g,material);
    m.rotation.x=PI/2;
    m.position.y=depth/2;
  };
  const tip=new T.Shape();
  tip.moveTo(-.658,.001);
  tip.bezierCurveTo(-.657,.008,-.656,.018,-.650,.0206);
  tip.lineTo(-.633,.019);
  tip.bezierCurveTo(-.642,.016,-.647,.006,-.639,.001);
  tip.closePath();
  solid(tip,.009,cane);
  model(group,new T.BoxGeometry(.020,.010,.0013),ivory).position.set(-.649,0,.0004);
  const frog=new T.Shape();
  frog.moveTo(.001,.001);
  frog.lineTo(.035,.001);
  frog.bezierCurveTo(.045,.001,.048,.011,.046,.021);
  frog.lineTo(.001,.019);
  frog.bezierCurveTo(.016,.017,.016,.009,.001,.007);
  frog.closePath();
  solid(frog,.012,ebony);
  model(group,new T.BoxGeometry(.007,width+.001,.007),silver).position.set(.003,0,.0038);
  model(group,new T.BoxGeometry(.022,.006,.0005),pearl).position.set(.019,0,.0005);
  for(const [r,m] of [[.005,silver],[.0043,ebony],[.003,pearl]] as const){
    model(group,new T.CylinderGeometry(r,r,.0125+(.005-r)*.44,32),m).position.set(.029,0,.011);
  }
  const wrap=(x:number,z:number,r:number,length:number,mat:T.Material,angle=0)=>{
    const m=model(group,new T.CylinderGeometry(r,r,length,16),mat);
    m.rotation.z=-PI/2;m.rotation.y=-angle;
    m.position.set(x,0,z);
  };
  wrap(-.014,.0222,.0052,.031,ebony,.071);
  wrap(-.048,.0203,.0046,.037,silver,.084);
  wrap(.055,.024,.005,.016,silver);
  wrap(.055,.024,.0052,.007,ebony);
  for(const x of [.048,.062]) wrap(x,.024,.0054,.0018,silver);
}
