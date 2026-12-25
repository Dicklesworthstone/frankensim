import * as T from "three";

type Shell = { name:string; vertices:T.Vector3[]; normals:T.Vector3[]; faces:number[] };
const V = T.Vector3;
const {sin, cos, exp, abs, PI} = Math;
const {lerp, smoothstep} = T.MathUtils;

// Light the fixed timber bays once. Planes remain in world space so
// parallax, shadows on the floor and specular highlights track the camera.
export function recitalStage(room:{size:[number,number,number];source:[number,number,number]}) {
  const [width,length,height]=room.size,[x,z,y]=room.source;
  const group=new T.Group();
  const light=(c:CanvasRenderingContext2D,u:number,v:number,w:number,h:number,colour:string)=>{
    c.save();c.translate(u,v);c.scale(w,h);
    const falloff=c.createRadialGradient(0,0,0,0,0,1);
    falloff.addColorStop(0,colour);falloff.addColorStop(1,colour.slice(0,7)+"00");
    c.fillStyle=falloff;c.fillRect(-1,-1,2,2);c.restore();
  };
  function bake(deck:boolean){
    const canvas=document.createElement("canvas"),c=canvas.getContext("2d")!;
    canvas.width=2048;canvas.height=deck ? 2048 : 1024;
    if(deck){
      c.fillStyle="#170e0a";c.fillRect(0,0,2048,2048);
      // Quarter-sawn boards with staggered end joints.
      for(let j=0;j<80;j++){
        const top=j*25.6;
        for(let i=-1;i<5;i++){
          const left=(i+(j*.618)%1)*470;
          c.fillStyle="hsl(25 41% "+(31+4*sin(i*16+j*87))+"%)";c.fillRect(left,top,468,24);
          for(let k=0;k<18;k++){
            c.beginPath();
            for(let a=0;a<=468;a+=12)c.lineTo(left+a,top+2+k*1.1+sin(.021*a+j+k*.27)*sin(k*5.5));
            c.strokeStyle=k%4 ? "#30150730" : "#ffdba229";c.lineWidth=.7;c.stroke();
          }
        }
      }
      const u=2048*x/width,v=2048*z/length;
      c.fillStyle="#060e1bbf";c.fillRect(0,0,2048,2048);
      light(c,u,v,286,180,"#ffa55851");
      for(let i=0;i<6;i++)light(c,(i+.5)*2048/6,0,29,320,"#eda75c23");
      light(c,u,v-2048*.059/length,88,41,"#1b0a05c0");
      light(c,u,v-2048*.059/length,10,6,"#060204ff");
    }else{
      c.fillStyle="#0b1019";c.fillRect(0,0,2048,1024);
      for(let j=0;j<128;j++){
        const a=16*j;
        c.fillStyle="hsl(215 28% "+(9+1.8*sin(j*57))+"%)";c.fillRect(a,0,13,1024);
        c.fillStyle="#8facc230";c.fillRect(a,0,2,1024);
      }
      // Indirect pools of light around the shaded brass sconces.
      for(let i=0;i<6;i++){
        const a=(i+.5)*2048/6;
        c.fillStyle="#051022";c.fillRect(a-25,0,50,1024);
        c.fillStyle="#604022";c.fillRect(a-22,0,2,1024);
        light(c,a,858,120,204,"#ff9b4326");
        light(c,a,630,102,295,"#ffb76642");
        light(c,a,722,47,104,"#ffbc5f79");
        c.fillStyle="#946338";c.fillRect(a-10,690,20,65);
        c.fillStyle="#fff0bd";c.fillRect(a-7,694,14,55);
      }
      const shade=c.createLinearGradient(0,0,0,1024);
      shade.addColorStop(0,"#080e19ed");shade.addColorStop(.7,"#08102470");
      shade.addColorStop(1,"#040815b3");
      c.fillStyle=shade;c.fillRect(0,0,2048,1024);
      for(const top of [496,913,1001]){
        c.fillStyle="#130d0a";c.fillRect(0,top,2048,16);
        c.fillStyle="#483526";c.fillRect(0,top,2048,2);
      }
      // Defocus the distant walls once, leaving fine strings sharp.
      c.filter="blur(4px)";c.drawImage(canvas,0,0);
    }
    const texture=new T.CanvasTexture(canvas);
    texture.anisotropy=16;texture.colorSpace=T.SRGBColorSpace;
    return texture;
  }
  const wall=new T.MeshBasicMaterial({map:bake(false)});
  const floor=new T.MeshPhysicalMaterial({map:bake(true),roughness:.6,color:0xa8afbc,
    specularIntensity:.24,envMapIntensity:.24});
  const centreX=width/2-x,centreZ=length/2-z;
  const stage=new T.Mesh(new T.PlaneGeometry(width,length),floor);
  stage.rotation.x=-PI/2;stage.position.set(centreX,-y,centreZ);
  stage.receiveShadow=true;group.add(stage);
  for(let i=0;i<4;i++){
    const piece=new T.Mesh(new T.PlaneGeometry(i%2 ? length : width,height),wall);
    piece.rotation.y=PI*i/2;
    piece.position.set(centreX-sin(piece.rotation.y)*width/2,height/2-y,
      centreZ-cos(piece.rotation.y)*length/2);
    group.add(piece);
  }
  return group;
}

// Optical finish only. The growth rings and the split maple figure share
// book-matched coordinates across both halves, including on the recurve.
export function varnishes() {
  const pass=varnishRows();
  let next=pass.next();
  while(!next.done)next=pass.next();
  return next.value;
}

// Both plates start with the same seed. Draw the pores and wear once,
// and share the roughness texture. Each finish retains its own colour
// and relief. Yield between rows so touch controls stay responsive.
export function* varnishRows() {
  const w=1536, h=1024;
  const dye=new Uint8Array(w*h*4), grain=new Uint8Array(dye.length), relief=new Uint8Array(dye.length);
  const back=new Uint8Array(dye.length),figure=new Uint8Array(dye.length);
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
  const bend=new Float64Array(w/2+1),wave=new Float64Array(w/2+1),curl=new Float64Array(w/2+1);
  for(let j=0;j<h;j++){
    if(j&&j%32===0)yield;
    const drift=.82*sin(j*.013)+.27*cos(j*.049), ripple=sin(j*.021);
    const fold=j*.32+.93*sin(j*.107)+1.5*sin(j*.043);
    for(let x=0;x<=w/2;x++){
      const s=bend[x]=sin(.016*x+.012*j), t=wave[x]=sin(.009*x-.005*j);
      curl[x]=sin(fold+.022*x+2*s+1.4*t+.37*sin(.093*x+.07*j));
    }
    for(let i=0;i<w;i++){
      const x=abs(i-w/2), y=j-425, k=4*(j*w+i);
      const s=bend[x]!, t=wave[x]!, flame=curl[x]!;
      const ring=rings[i]!+drift+.45*s+.21*t+random()*.13;
      const c=.5+.5*cos(ring),square=c*c,band=square*square*c;
      // Long broken islands of amber ground beneath a red-brown glaze.
      // The growth rings match across the joint. Wear and polish do not.
      const stain=.50+.23*sin(i*.016+.017*y+1.8*s)+.12*cos(.032*j-.018*i+2*t)
        +.09*sin(.067*i+.038*j+2.6*s)+.04*cos(.24*i+.052*j)+.035*ripple;
      const worn=smoothstep(stain,.08,1);
      const fibre=pores[Math.floor(i+drift+2)%w]!;
      const amber=worn**1.7, pore=fibre*.89+random();
      const fleck=.047*sin(.34*ring+.005*j);
      const spruce=1+(-.28*band+.027*flame)+.10*pore+fleck;
      const maple=1+(.23*flame-.046*band)+.10*pore+fleck;
      // Pigment is deeper on the ribs. Flecks of the amber ground show
      // through the darker red glaze where the finish is thinner.
      dye[k]=Math.min(255,(109+98*amber)*spruce);
      dye[k+1]=(32+86*amber)*spruce;
      dye[k+2]=(7+29*amber)*spruce;
      back[k]=Math.min(255,(99+98*amber)*maple);
      back[k+1]=(30+86*amber)*maple;
      back[k+2]=(7+29*amber)*maple;
      dye[k+3]=back[k+3]=255;
      grain[k]=255;
      grain[k+1]=Math.round(101+75*worn+29*band+25*pore);
      grain[k+2]=0;
      grain[k+3]=255;
      // Faint corrugation of the softer earlywood beneath the finish.
      // Mirror the cross-grain derivative at the centre joint.
      figure[k]=relief[k]=128+Math.sign(i-w/2)*(16*sin(ring)*band+1.5*s+5*pore);
      relief[k+1]=128+2*t+3*pore;
      figure[k+1]=128+13*flame+3*pore;
      relief[k+2]=relief[k+3]=figure[k+2]=figure[k+3]=255;
    }
  }
  function textureFor(bytes:Uint8Array){
    const texture=new T.DataTexture(bytes,w,h);
    texture.generateMipmaps=true;
    texture.minFilter=T.LinearMipmapLinearFilter;
    texture.magFilter=T.LinearFilter;
    texture.anisotropy=16;
    texture.needsUpdate=true;
    return texture;
  }
  const roughnessMap=textureFor(grain);
  function finish(colour:Uint8Array,height:Uint8Array){
    const map=textureFor(colour),normalMap=textureFor(height);
    map.colorSpace=T.SRGBColorSpace;
    return new T.MeshPhysicalMaterial({map,roughnessMap,normalMap,normalScale:new T.Vector2(.52,.52),
      roughness:.68,clearcoat:.89,clearcoatRoughness:.34,clearcoatRoughnessMap:roughnessMap,
      clearcoatNormalMap:normalMap,clearcoatNormalScale:new T.Vector2(.11,.11),ior:1.5,side:T.DoubleSide});
  }
  return [finish(dye,relief),finish(back,figure)] as const;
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
// the acoustic mesh untouched. Cut the shallow fluting inside the
// purfling on the visual skin only.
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
  const sign=top?1:-1;
  const holes=loops.filter(loop=>loop.every(i=>points[i]!.y<0)).flat().map(i=>points[i]!);
  const tint=points.flatMap(({x,y,z},i)=>{
    let distance2=.089**2;
    let nearest: T.Vector3|undefined;
    for(const p of rim){
      const d=(x-p.x)**2+(y-p.y)**2;
      if(d<distance2){distance2=d;nearest=p;}
    }
    const distance=Math.sqrt(distance2);
    // Recurve into the edge channel with its analytic tangent. Do not
    // move the outer boundary, apertures or bridge seats.
    if(nearest && distance>.005 && distance<.032){
      const u=(distance-.005)/.027;
      const depth=.0015*sin(PI*u)**2,slope=.0015*PI/.027*sin(2*PI*u);
      g.getAttribute("position").setZ(i,z-sign*depth);
      const n=smooth[i]!.clone().addScaledVector(new V(x-nearest.x,y-nearest.y,0),slope/distance).normalize();
      g.getAttribute("normal").setXYZ(i,n.x,n.y,n.z);
    }
    let edge=.015**2;
    if(top && y<-.11 && y>-.315)for(const p of holes)edge=Math.min(edge,(p.x-x)**2+(p.y-y)**2);
    const glaze=(1-smoothstep(distance,.004,.069))*(.80+.18*sin(51*y+10*x));
    const h=Math.max(.008,.025+.16*(.19-y)-z);
    const board=strip(-.03-x,.03-x,h)*strip(-.127-y,.21-y,h);
    const w=lerp(.015,.032,smoothstep(y,-.48,-.32));
    const gap=Math.max(.006,.012+.26*(y+.53)-z);
    const tail=strip(-w-x,w-x,gap)*strip(-.53-y,-.32-y,gap);
    // An upright strip blocks a different fraction of the hemisphere.
    const d=abs(y+.2135);
    const bridge=.5*(1-d/Math.hypot(d,.087))*strip(-.047-x,.047-x,d+.009);
    const feet=exp(-(((abs(x)-.035)/.013)**2+((y+.2135)/.011)**2));
    const occlusion=top ? (1-.88*board)*(1-.91*tail)*(1-.72*bridge)*(1-.84*feet)
      *(.42+.58*smoothstep(Math.sqrt(edge),0,.009)) : 1;
    return [occlusion*(1-.66*glaze),occlusion*(1-.88*glaze),occlusion*(1-.86*glaze)];
  });
  g.setAttribute("color",new T.Float32BufferAttribute(tint,3));
  const wood=finish.clone();
  wood.vertexColors=true;
  const piece=model(parent,g,wood);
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
       [.006,.00106],[.007,.00049],[.008,-.0002]] :
      [[-.0017,-.0005],[-.001,.00024],[-.00038,.00031],[0,0],[0,-.0007],[-.00018,-.0044],[-.0012,-.005]];
    const tones=outer ?
      [0x401905,0x602405,0x9c4512,0xc37629,0xe5a452,0xbf6e2b,0x7b2f0a,0x170d08,
       0xe9c589,0x170d08,0x742707,0x5c1a06] : [0x531900,0xaa4d13,0x361609,0x140804,0x0a0503,0x060303];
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
    model(parent,roll,new T.MeshPhysicalMaterial({vertexColors:true,roughness:outer ? .32 : .76,
      clearcoat:outer ? .54 : .05,clearcoatRoughness:.2,side:T.DoubleSide}));
  }
  // Keep the welded solver nodes and their display subdivision explicit.
  return {piece,n,points,smooth,edges:Array.from(mid,([key,i])=>
    [Math.floor(key/n),key%n,i] as const)};
}

// Quarter-cut, unfinished maple. Rays cross the narrow fibres on the
// face of the cut. Project the same texture over the bevels and bores.
export function bridgeMap() {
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
      [46,95,44,76,40,66],[38,64,34,69,35,71],[38,79,33,82,29,80],
      [19,77,16,61,22,56],[27,52,34,55,32,63],[37,60,42,52,44,50],
      [41,51,36,52,33,50],[27,44,x-7,z+11,x-3,z+6],
      [x+1,z+3,x+7,z+6,x+9,z+4],[x+9,z-1],
      [x-10,z+1],[x-10,z+5],[x-7,z+6],[x-8,z+16,21,47,0,47],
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
  heart.moveTo(0,65);
  heart.bezierCurveTo(-2,74,-16,80,-13,87);
  heart.bezierCurveTo(-10,94,-2,91,0,84);
  heart.bezierCurveTo(2,91,10,94,13,87);
  heart.bezierCurveTo(16,80,2,74,0,65);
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
export function bowModel(group:T.Group,width:number,ebony:T.Material,silver:T.Material,pivot?:number) {
  const cane=new T.MeshPhysicalMaterial({color:0x782810,roughness:.32,clearcoat:.52,clearcoatRoughness:.21});
  const ivory=new T.MeshStandardMaterial({color:0xf7deb0,roughness:.52});
  const pearl=new T.MeshPhysicalMaterial({color:0xb6d3ca,roughness:.24,iridescence:.6});
  // Flattened hair bundles, all spanning the same frog and tip. Rounded
  // cross sections catch the light individually at close range.
  const hair=ivory.clone();hair.vertexColors=true;
  const ribbon=new T.BufferGeometry(), strands=48;
  const stations=pivot===undefined?[-.65,0]:[-.65,-.325,0];
  const pos:number[]=[],colors:number[]=[],indices:number[]=[];
  for(let i=0;i<strands;i++){
    const u=(i+.5)/strands-.5;
    const base=.89+.06*sin(231*u)+.035*cos(53*u)-.24*abs(2*u)**6;
    const radius=width/(2*strands);
    for(let j=0;j<8;j++){
      const t=PI*j/4;
      for(const x of stations){
        pos.push(x,width*u+radius*cos(t),.00075+.00021*sin(t)+.00006*sin(173*u));
        colors.push(base,base,base*.91);
      }
      for(let k=0;k<stations.length-1;k++){
        const a=(8*i+j)*stations.length+k,b=(8*i+(j+1)%8)*stations.length+k;
        indices.push(a,b,a+1,b,b+1,a+1);
      }
    }
  }
  ribbon.setAttribute("position",new T.Float32BufferAttribute(pos,3));
  ribbon.setAttribute("color",new T.Float32BufferAttribute(colors,3));
  ribbon.setIndex(indices);
  ribbon.computeVertexNormals();
  const bundle=model(group,ribbon,hair);
  // The tensioned study stick has about 7.5 mm of camber. Leave
  // the original fixed mesh intact for the other mountings.
  const camber=new T.CatmullRomCurve3([new V(-.65,0,.018),new V(-.46,0,pivot===undefined?.011:.013),
    new V(-.19,0,pivot===undefined?.012:.0146),new V(-.05,0,.020),new V(.051,0,.024)]);
  const shaft=new T.TubeGeometry(camber,96,.0043,12);
  const points=shaft.getAttribute("position");
  for(let i=0;i<points.count;i++){
    const t=Math.floor(i/13)/96;
    const pt=new V().fromBufferAttribute(points,i).lerp(camber.getPointAt(t),.35*(1-t));
    points.setXYZ(i,pt.x,pt.y,pt.z);
  }
  const stick=model(group,shaft,cane);
  const solid=(path:T.Shape,depth:number,material:T.Material)=>{
    const g=new T.ExtrudeGeometry(path,{depth,bevelThickness:.00032,bevelSize:.00032,bevelSegments:3});
    const m=model(group,g,material);
    m.rotation.x=PI/2;
    m.position.y=depth/2;
    return m;
  };
  const tip=new T.Shape();
  tip.moveTo(-.658,.001);
  tip.bezierCurveTo(-.657,.008,-.656,.018,-.650,.0206);
  tip.lineTo(-.633,.019);
  tip.bezierCurveTo(-.642,.016,-.647,.006,-.639,.001);
  tip.closePath();
  const head=solid(tip,.009,cane);
  const plate=model(group,new T.BoxGeometry(.020,.010,.0013),ivory);
  plate.position.set(-.649,0,.0004);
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
  // Silver lapping follows the cane's local slope under the thumb pad.
  const wire=Array.from({length:1161},(_,k)=>{
    const u=k/1160,t=2*PI*58*u;
    return new V(-.066+.036*u,.00468*cos(t),.01878+.00302*u+.00468*sin(t));
  });
  model(group,new T.TubeGeometry(new T.CatmullRomCurve3(wire),1160,.00028,6),silver);
  wrap(.055,.024,.005,.016,silver);
  wrap(.055,.024,.0052,.007,ebony);
  for(const x of [.048,.062]) wrap(x,.024,.0054,.0018,silver);
  if(pivot===undefined)return;
  const rest=points.clone(),normals=shaft.getAttribute("normal"),faces=normals.clone();
  const band=ribbon.getAttribute("position");
  let bent=false;
  return {movable:[stick,bundle,head,plate],flex(q:number,x:number,angle:number,gap:number){
    if(!x&&!bent)return;
    bent=!!x;
    if(!x){x=.325;gap=0}
    // Same cubic tip shape as the carrier. Rotate the surface normals
    // by the local slope. The grip is the zero of both displacement and slope.
    const length=.65-pivot;
    for(let i=0;i<points.count;i++){
      const s=Math.max(0,(-rest.getX(i)-pivot)/length);
      const a=1.5*q*s*(2-s)/length,c=cos(a),d=sin(a);
      points.setZ(i,rest.getZ(i)+.5*q*s*s*(3-s));
      normals.setXYZ(i,c*faces.getX(i)+d*faces.getZ(i),faces.getY(i),c*faces.getZ(i)-d*faces.getX(i));
    }
    head.position.z=q;plate.position.z=.0004+q;
    // Two straight segments meet at the wire. The gap is measured
    // in the world frame, while these vertices move with the grip.
    const at=gap-angle*(x-pivot);
    for(let i=0;i<band.count;i+=3){
      band.setZ(i,pos[3*i+2]!+q);
      band.setX(i+1,-x);
      band.setZ(i+1,pos[3*i+5]!+at);
    }
    points.needsUpdate=normals.needsUpdate=band.needsUpdate=true;
    ribbon.computeVertexNormals();
  }};
}
