import * as T from "three";
import {mergeAttributes,mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {RoundedBoxGeometry} from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import type {Instrument} from "./take";
import {makerPlate} from "./makerPlate";

const tau=2*Math.PI;
type Finish=T.MeshStandardMaterial;
const finish=(color:number,m=.08,r=.45)=>new T.MeshStandardMaterial({color,metalness:m,roughness:r});

// Brushed tin and quartersawn timber. Vary the grain along the billet and
// across growth rings. All ornament is separate from the acoustic air column.
function grain() {
  const wood=new Uint8Array(512*512*4),tin=new Uint8Array(wood.length);
  const lines=Float64Array.from({length:512},(_,x)=>.79+.07*Math.cos(x/512*37));
  // The three linear wood phases are exact on the pixel grid. Both sine
  // phases have even coefficients, so they share a table at 1/256 spacing.
  const cos512=new Float64Array(31*511+1),sin256=new Float64Array(23*511+1);
  for(let i=0;i<cos512.length;i++)cos512[i]=Math.cos(i/512);
  for(let i=0;i<sin256.length;i++)sin256[i]=Math.sin(i/256);
  for(let y=0;y<512;y++){
    const v=y/512,angle=Math.sin(v*27);
    for(let x=0;x<512;x++){
      const u=x/512;
      const fleck=.055*Math.sin(637*u+angle)*Math.cos(813*u-v*13);
      const k=4*(y*512+x);
      tin[k]=tin[k+1]=tin[k+2]=255*(lines[x]!+fleck);
      tin[k+3]=255;
      const curl=Math.sqrt((4*u-1.7)**2+(v-1.1)**2);
      const fibre=75*u+1.5*Math.sin(curl*8)+.8*cos512[24*x+7*y]!+.2*sin256[19*y+4*x]!;
      const stripe=.68+.12*Math.sin(6*fibre)+.12*Math.cos(1.4*fibre)+fleck+.05*sin256[16*y+6*x]!;
      const f=Math.max(0,Math.min(255,255*stripe));
      wood[k]=f;wood[k+1]=f*(.7+.3*stripe);wood[k+2]=f*stripe;wood[k+3]=255;
    }
  }
  const surface=(pixels:Uint8Array<ArrayBuffer>)=>{
    const t=new T.DataTexture(pixels,512,512);
    t.magFilter=T.LinearFilter;t.minFilter=T.LinearMipmapLinearFilter;t.anisotropy=8;
    t.generateMipmaps=true;t.wrapS=t.wrapT=T.RepeatWrapping;t.needsUpdate=true;
    return t;
  };
  return {wood:surface(wood),tin:surface(tin)};
}

// Case batches have plain, matching attributes and no morph targets.
// Write indices straight into the final buffer instead of growing a JS array.
function mergeIndexedCase(batch:T.BufferGeometry[]){
  let count=0,vertices=0,wide=false;
  for(const g of batch){
    const index=g.index!,n=g.getAttribute("position").count;
    count+=index.count;
    // Three reserves 65535 for primitive restart. Only referenced vertices count.
    if(!wide&&vertices+n>65535)wide=index.array.some(i=>vertices+i>=65535);
    vertices+=n;
  }
  const packed=wide?new T.Uint32BufferAttribute(count,1):new T.Uint16BufferAttribute(count,1);
  let offset=0,cursor=0;
  for(const g of batch){
    const src=g.index!.array;
    for(let i=0;i<src.length;i++)packed.array[cursor++]=src[i]!+offset;
    offset+=g.getAttribute("position").count;
  }
  const merged=new T.BufferGeometry().setIndex(packed);
  for(const name of Object.keys(batch[0]!.attributes)){
    merged.setAttribute(name,mergeAttributes(batch.map(g=>g.getAttribute(name) as T.BufferAttribute)));
  }
  return merged;
}

export function buildCase(scene:T.Group,take:Instrument) {
  const {wood,tin}=grain();
  const walnut=new T.MeshPhysicalMaterial({color:0x542119,map:wood,roughness:.44,
      clearcoat:.26,clearcoatRoughness:.31}),
    oak=finish(0x834122,.07,.41),ebony=finish(0x110c0e),
    deep=finish(0x06090e),gold=finish(0xd99a3d,.84,.34),
    shade=finish(0x78481c,.66),glint=finish(0xffdf90,.64,.25),
    lead=finish(0x9faeb2,.87,.36),lip=finish(0xe6cc94,.77,.32),
    bone=finish(0xffeac8,.03,.29), red=finish(0x8b1c1a);
  oak.map=wood;lead.map=tin;
  const parts=new Map<T.Material,T.BufferGeometry[]>();
  function addPart(m:T.Material,g:T.BufferGeometry) {
    const a=parts.get(m)??[];a.push(g);parts.set(m,a);
  }
  function place(m:T.Material,g:T.BufferGeometry,x=0,y=0,z=0) {
    addPart(m,g.translate(x,y,z));
  }
  // Static copies are only read by the final merge. Translation renormalizes
  // normals with the same matrix at every offset, even for a zero offset.
  const shift=new T.Matrix4(),translatedNormals=new WeakMap<T.BufferGeometry,T.BufferAttribute>();
  function placeCopy(m:T.Material,shape:T.BufferGeometry,x:number,y:number,z:number) {
    const position=shape.getAttribute("position").clone().applyMatrix4(shift.makeTranslation(x,y,z));
    let normal=translatedNormals.get(shape);
    if(!normal){
      normal=shape.getAttribute("normal").clone().applyNormalMatrix(new T.Matrix3().getNormalMatrix(shift));
      translatedNormals.set(shape,normal);
    }
    const copy=new T.BufferGeometry().setIndex(shape.index);
    // Preserve the source order, including UV before normal on lathes.
    copy.attributes={...shape.attributes,position,normal};
    addPart(m,copy);
  }
  const boxes=new Map<string,RoundedBoxGeometry>();
  function box(m:Finish,x:number,y:number,z:number,w:number,h:number,d:number){
    const key=`${w},${h},${d}`;
    let shape=boxes.get(key);
    if(!shape){
      const radius=Math.min(.012,.23*Math.min(w,h,d));
      shape=new RoundedBoxGeometry(w,h,d,1,radius);
      boxes.set(key,shape);
    }
    placeCopy(m,shape,x,y,z);
  }
  function bar(m:Finish,x:number,y:number,z:number,r:number,h:number,rt=r) {
    place(m,new T.CylinderGeometry(rt,r,h,32),x,y,z);
  }
  function turned(m:Finish,x:number,y:number,z:number,profile:number[][]){
    const points=profile.map(p=>new T.Vector2(p[0]!,p[1]!));
    // The top moulding descends. Wind both surfaces outwards.
    if(points[0]!.y>points.at(-1)!.y)points.reverse();
    place(m,new T.LatheGeometry(points,48),x,y,z);
  }
  const sphere=new T.SphereGeometry(1,24,14);
  const beads=new Map<string,T.BufferGeometry>();
  function bead(m:Finish,x:number,y:number,z:number,r:number,h=r,a=0) {
    // Carved leaves repeat sizes even when their tangent angles differ.
    // Keep each transform separate, including the normal pass at zero angle.
    const size=`${r},${h}`,key=`${size},${Object.is(a,-0)?"-0":a}`;
    let shape=beads.get(key);
    if(!shape){
      let scaled=beads.get(size);
      if(!scaled){
        scaled=new T.BufferGeometry().copy(sphere).scale(r,h,r);
        beads.set(size,scaled);
      }
      shape=scaled.clone().rotateZ(a);
      beads.set(key,shape);
    }
    placeCopy(m,shape,x,y,z);
  }
  function cord(m:Finish,r:number,points:T.Vector3[],steps=20){
    place(m,new T.TubeGeometry(new T.CatmullRomCurve3(points),steps,r,12,false));
  }
  function strip(x:number,y:number,z:number,w:number,d:number) {
    box(walnut,x,y,z,w,.114,d);
    const front=z+d/2;
    for(const s of [-1,1]){
      box(oak,x,y+s*.060,z+.012,w+.034,.024,d+.032);
      box(ebony,x,y+s*.078,z+.023,w+.045,.014,d+.044);
      box(walnut,x,y+s*.091,z+.026,w+.058,.020,d+.055);
      box(gold,x,y+s*.089,front+.055,w+.052,.015,.016);
      box(shade,x,y+s*.030,front,w-.012,.01,.015);
    }
    const teeth=Math.floor(w/.081);
    for(let j=0;j<teeth;j++)
      box(gold,x+(j-(teeth-1)*.5)*.081,y,front+.005,.039,.030,.023);
  }
  // Raised scrollwork over the pipe shades. Three lobes grow out of
  // each curling stem. Mirrored pairs leave the pipe mouths unobscured.
  function scroll(x:number,y:number,z:number,w:number,s:number) {
    const pts:T.Vector3[]=[];
    for(let j=0;j<=56;j++){
      const u=j/56, a=u*2.75*Math.PI, r=.36*(1-u)+.026;
      pts.push(new T.Vector3(x+s*w*(.38-r*Math.cos(a)),y+w*(r*Math.sin(a)-.04),z+.04*u));
    }
    cord(gold,.024*w,pts,68);
    const last=pts.at(-1)!;
    bead(glint,last.x,last.y,last.z,.045*w);
    for(let j=2;j<15;j+=2) {
      const p=pts[2*j]!,q=pts[2*j+1]!,a=Math.atan2(q.y-p.y,q.x-p.x)+s*.64;
      const r=w*(.091-.003*j);
      bead(j%4?gold:glint,p.x+Math.cos(a)*r,p.y+Math.sin(a)*r,p.z,r*.45,r*1.4,a-Math.PI/2);
    }
  }
  function panel(x:number,y:number,z:number,w:number,h:number) {
    box(walnut,x,y,z,w,h,.16);
    box(oak,x,y,z+.085,w-.076,h-.076,.026);
    box(ebony,x,y,z+.102,w-.125,h-.125,.018);
    // Raised walnut field with a bevel, narrow fillet and bookmatched carving.
    const a=w/2-.105,b=h/2-.105;
    const frame=new T.Shape();
    frame.moveTo(-a,-b);frame.lineTo(a,-b);frame.lineTo(a,b);frame.lineTo(-a,b);frame.closePath();
    place(walnut,new T.ExtrudeGeometry(frame,{depth:.012,bevelSize:.024,
      bevelThickness:.019,bevelSegments:3}),x,y,z+.123);
    for(const s of [-1,1]){
      box(shade,x+s*a,y,z+.155,.012,2*b-.016,.012);
      box(shade,x,y+s*b,z+.158,2*a+.012,.014,.014);
      if(x===0)continue; // The maker's plate fills the middle panel.
      const reach=Math.min(a,b);
      // Raised ogee tracery rooted at the lower finial.
      const ogee=new T.CubicBezierCurve3(
        new T.Vector3(x,y-.88*b,z+.163),new T.Vector3(x+s*a*.08,y-.52*b,z+.166),
        new T.Vector3(x+s*a*1.47,y-.06*b,z+.165),new T.Vector3(x,y+.83*b,z+.164));
      place(shade,new T.TubeGeometry(ogee,36,.012,8),0,0,0);
      scroll(x+s*.015,y+.23*b,z+.172,reach*.74,s);
      scroll(x+s*(a-.024),y-.68*b,z+.16,reach*.61,-s);
      bead(gold,x,y+s*b*.83,z+.17,.021,.046);
      bead(shade,x+s*.062*reach,y-b*.14,z+.17,.046*reach,.24*reach,-s*.52);
    }
  }
  function column(x:number,base:number,top:number,z:number) {
    const h=top-base;
    box(ebony,x,(base+top)/2,z-.18,.15,h-.031,.31);
    bar(oak,x,(base+top)/2,z,.081,h-.022,.066);
    // All twelve ribs have the same taper.
    const rib=new T.CylinderGeometry(.008,.012,h-.28,32);
    for(let j=0;j<12;j++){
      const a=tau*j/12;
      placeCopy(j%3?walnut:shade,rib,
        x+.071*Math.sin(a),(base+top)/2,z+.071*Math.cos(a));
    }
    for(const s of [1,-1]){
      const y=s===1?base:top;
      turned(gold,x,y,z,[[.114,0],[.114,s*.042],[.081,s*.061],[.098,s*.109],[.077,s*.14],[.081,s*.165]]);
      box(oak,x,y,z,.24,.052,.236);
    }
    turned(gold,x,top+.046,z,[[.079,0],[.067,.041],[.027,.066],[.067,.117],[.055,.196],[0,.304]]);
    bead(glint,x,top+.281,z,.023);
  }
  function chest(x:number,w:number,z:number,base:number,top:number,arch:number) {
    // The side towers project in front of the recessed flats. Step
    // their lining and uprights forward too, including at the returns.
    const back=base<1.5?.186:-.55+.15*z;
    const span=w/2;
    // Follow the same parabola in the back, soffit and cornice.
    // The short front ranks have shallow housings clear of the manuals.
    const rise=(v:number)=>arch*(1-v*v);
    const lining=new T.Shape();
    lining.moveTo(-span,.022);lining.lineTo(span,.022);
    lining.lineTo(span,top-base);lining.quadraticCurveTo(0,top-base+2*arch,-span,top-base);
    lining.closePath();
    place(deep,new T.ExtrudeGeometry(lining,{bevelEnabled:false,depth:.066,curveSegments:36}),
      x,base,back-.04);
    const roof=new T.Shape();
    roof.moveTo(-span,0);roof.quadraticCurveTo(0,2*arch,span,0);
    roof.lineTo(span,.079);roof.quadraticCurveTo(0,2*arch+.079,-span,.079);
    roof.closePath();
    place(walnut,new T.ExtrudeGeometry(roof,{depth:z-back+.077,curveSegments:72,
      bevelThickness:.013,bevelSize:.009,bevelSegments:2}),x,top,back-.046);
    // Return each corner post to the lining. The flats end just inside
    // the tower uprights, leaving the adjacent ranks clear of the sides.
    for(const s of [-1,1]){
      const depth=z-back+.036;
      box(walnut,x+s*(span-.024),(base+top)/2,back+depth/2,.051,top-base+.029,depth);
    }
    const count=Math.floor(w/.084);
    for(let j=0;j<count;j++){
      const v=2*(j+.5)/count-1;
      const h=top-base+rise(v)-.066;
      box(j%2?walnut:ebony,x+span*v,base+.055+h/2,back+.03,.033,h,.032);
    }
    strip(x,base,z-.29,w+.10,.66);
    for(const s of [-1,1])column(x+s*span,base,top,z+.055);
    for(let j=-2;j<=2;j++){
      const p=Array.from({length:25},(_,i)=>{
        const v=i/12-1;
        return new T.Vector3(x+v*span,top+j*.047+rise(v),z+.049+Math.abs(j)*.018);
      });
      cord(j===0?walnut:Math.abs(j)===1?oak:gold,j===0?.062:Math.abs(j)===1?.035:.019,p,64);
    }
    for(const s of [-1,1]){
      scroll(x+s*(span-.064),top-.13,z+.03,w*.35,-s);
      scroll(x+s*.017,top+arch-.123,z+.014,w*.29,s);
    }
    bead(gold,x,top+arch+.049,z+.065,.059,.148);
    for(let j=-3;j<=3;j++){
      const a=j*.27;
      bead(j%2?glint:gold,x+Math.sin(a)*.174,top+arch+.085+Math.cos(a)*.146,z+.068,.026,.155,-a);
    }
  }

  // The three rounded towers carry the twenty-five stopped bass pipes.
  // Two recessed flats carry the manuals. The little front ranks are the
  // separate 2-foot stops at the actual radiating positions.
  box(ebony,0,1.17,-.46,8,2.36,.45);
  strip(0,.095,.02,8.16,1.16);
  for(const s of [-1,1]){
    for(let j=0;j<4;j++)panel(s*(1.31+.762*j),.751,.206,.738,1.05);
    strip(s*2.435,1.30,.094,3.11,.72);
    chest(s*3.30,1.30,.422,2.35,3.554,.37);
    panel(s*3.30,1.82,.271,1.24,.90);
    chest(s*1.75,1.905,.034,1.979,2.969,.386);
    chest(s*1.75,1.24,.39,1.44,1.937,.088);
    for(const y of [2.55,3.01])scroll(s*3.93,y,.105,.66,s);
  }
  chest(0,1.596,.633,2.551,4.079,.459);
  panel(0,2.107,.28,1.61,.643);
  const plaque=makerPlate();
  plaque.position.set(0,2.107,.435);
  scene.add(plaque);
  strip(0,1.697,.14,1.79,.84);
  for(const s of [-1,1])column(s*.908,.18,1.68,.491);
  // UV0 still follows the brushed grain. UV1 reads a single texel
  // per pipe from the pressure-driven emission strip, with no spatial
  // filtering between keys. Keep the feet pickable but off the elastic
  // barrels' material switch, just like the rigid stoppers and the case.
  const glow=new Uint16Array(take.keys.length*4);
  const radiance=new T.DataTexture(glow,take.keys.length,1,T.RGBAFormat,T.HalfFloatType);
  radiance.channel=1;
  radiance.minFilter=radiance.magFilter=T.NearestFilter;
  radiance.needsUpdate=true;
  const shells=[false,true].map(foot=>{
    const body=finish(foot?0xb6b9b7:0xe4e8e8,.89,.28);
    body.map=tin;
    body.emissive.setHex(0xffffff);body.emissiveMap=radiance;
    return {body,geometries:[] as T.BufferGeometry[]};
  });
  const tubes=take.keys.map((k,i)=>{
    const [l,r,w,,cut,,,wall]=take.bank[k]![0], [x,z,y]=take.positions[k]!;
    const stopped=take.capped.includes(k), rank=Math.floor(+k/128);
    const shelf=stopped||rank===5?(Math.abs(x)<1?2.551:2.35):rank===3||rank===4?1.44:1.979;
    const footBase=shelf+.099;
    const h=y-cut/2-footBase;
    const arc=Math.asin(w/(2*r));
    // Split at the actual two lip corners. Use the same vertex rings on
    // both sides of each joint. Independent 32/36/40-gons left bright
    // slivers along the cone and around the cut-up in a raking view.
    const back=(bottom:number,height:number,mid:number)=>
      new T.CylinderGeometry(r,bottom,height,72,1,true,arc,tau-2*arc).translate(0,mid,0);
    // Form the flattened labium *in* the metal. Both lips end at the same
    // chord, preserving the measured opening. The shoulders return to the
    // curved barrel, sharing its side generators all the way to the rim.
    const chord=r*Math.cos(arc);
    function face(upper:boolean){
      const g=new T.BufferGeometry(),vertices:number[]=[],uv:number[]=[],index:number[]=[];
      const steps=20;
      for(let i=0;i<=steps;i++){
        const t=i/steps,a=(2*t-1)*arc,dx=Math.sin(a),dz=Math.cos(a);
        const shoulder=r*(1.24-.61*Math.abs(2*t-1));
        function row(height:number,radius:number,flatten=0){
          vertices.push(radius*dx,height,radius*dz-flatten*(r*dz-chord));
          uv.push(t,upper?(height-cut/2)/(l-cut/2):1+(height+cut/2)/h);
        }
        if(upper){
          row(cut/2,r,1);
          row(cut/2+shoulder*.84,r,.32);
          row(cut/2+shoulder,r);
          row(l,r);
        }else{
          row(-cut/2-h,.215*r);
          row(-cut/2-.32*r,r-.785*r*.32*r/h);
          row(-cut/2-.21*r,r-.785*r*.21*r/h,.2);
          row(-cut/2,r,1);
        }
        if(i)for(let k=i*4;k<i*4+3;k++)index.push(k-4,k,k+1,k-4,k+1,k-3);
      }
      g.setIndex(index);
      g.setAttribute("position",new T.Float32BufferAttribute(vertices,3));
      g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
      g.computeVertexNormals();
      return g;
    }
    const skin=mergeGeometries([back(r,l+cut/2,(l-cut/2)/2),face(true)]);
    const foot=mergeGeometries([back(.215*r,h,-cut/2-h/2),face(false)]);
    [skin,foot].forEach((part,index)=>{
      const uv=new Float32Array(part.getAttribute("position").count*2);
      for(let j=0;j<uv.length;j+=2){uv[j]=(i+.5)/take.keys.length;uv[j+1]=.5;}
      part.setAttribute("uv1",new T.BufferAttribute(uv,2));
      shells[index]!.geometries.push(part.translate(x,y,z));
    });
    glow[4*i+3]=T.DataUtils.toHalfFloat(1);
    // A dark interior, open at the top unless the solve uses a rigid cap.
    // An open bore should show its inner surface rather than a black
    // disc flush with the rim. Keep the lining behind the mouth slit.
    const lining=new T.CylinderGeometry(r-wall,r-wall,l+cut/2,64,1,true);
    lining.scale(-1,1,1);
    lining.computeVertexNormals();
    place(deep,lining,x,y+(l-cut/2)*.5,z);
    // A languid with a straight leading edge behind the flue. A full
    // disc would project through the flattened foot into the light.
    const radius=r-wall,angle=Math.acos((chord-1.6*wall)/radius);
    const languid=new T.Shape();
    languid.absarc(0,0,radius,angle-Math.PI/2,1.5*Math.PI-angle,false);
    languid.closePath();
    place(deep,new T.ShapeGeometry(languid,32).rotateX(-Math.PI/2),x,y-cut/2,z);
    if(!stopped){
      // Roll over the top edge and return down the inside of the bore.
      const roll=[new T.Vector2(r*.994,-wall),new T.Vector2(r*1.006,-.3*wall),
        new T.Vector2(r-.2*wall,0),new T.Vector2(r-.8*wall,0),
        new T.Vector2(r-1.04*wall,-.3*wall),new T.Vector2(r-1.04*wall,-wall)];
      place(lip,new T.LatheGeometry(roll,64),x,y+l,z);
    }
    if(stopped){
      bar(lead,x,y+l+.04*r,z,r*1.08,.18*r);
      bar(oak,x,y+l+.52*r,z,.165*r,.93*r);
      bead(gold,x,y+l+1.01*r,z,.22*r);
    }
    // Roll the edges back into the tube so that an oblique view
    // cannot see daylight between the narrow collar and the barrel.
    const collar=new T.LatheGeometry([new T.Vector2(.99*r,-.04*r),new T.Vector2(1.026*r,-.029*r),
      new T.Vector2(1.026*r,.029*r),new T.Vector2(.99*r,.04*r)],64);
    // Tapering the original changes only its own positions and normals.
    for(const u of [y+cut/2+1.395*r,y+l-.12*r])
      placeCopy(lip,collar,x,u,z);
    const taper=1-.785*.4*r/h;
    place(lip,collar.scale(taper,1,taper),x,y-cut/2-.4*r,z);
    box(lip,x,y+cut/2+wall,z+chord,w,2*wall,2.6*wall);
    box(lead,x,y-cut/2-wall,z+chord,w,2*wall,2*wall);
    for(const side of [-1,1])
      box(lead,x+side*(w+wall)*.5,y,z+chord-wall,1.3*wall,cut+5*wall,4*wall);
    bar(shade,x,footBase+.17*r,z,r*.5,.38*r,r*.32);
    return {x,y,z,l,r,position:new T.Vector3(x,y,z)};
  });
  const bodies=shells.map(({body,geometries})=>{
    const mesh=new T.Mesh(mergeIndexedCase(geometries),body);
    scene.add(mesh);
    return mesh;
  });
  function illuminate(i:number,colour:T.Color,a:number){
    glow[4*i]=T.DataUtils.toHalfFloat(a*colour.r);
    glow[4*i+1]=T.DataUtils.toHalfFloat(a*colour.g);
    glow[4*i+2]=T.DataUtils.toHalfFloat(a*colour.b);
  }

  const keys:{position:T.Vector3;key:string;division:number;press:(on:boolean)=>void}[]=[];
  const knobs:T.Group[]=[];
  function drawstop(rank:number,x:number,y:number){
    place(shade,new T.CylinderGeometry(.055,.055,.026,32).rotateX(Math.PI/2),x,y,.857);
    const knob=new T.Group();
    knob.position.set(x,y,.905);
    scene.add(knob);
    knobs[rank]=knob;
    const face=document.createElement("canvas");
    face.width=face.height=192;
    const pen=face.getContext("2d")!;
    const wash=pen.createRadialGradient(76,46,8,102,100,103);
    wash.addColorStop(0,"#fffdea");wash.addColorStop(.8,"#decda3");wash.addColorStop(1,"#a0845e");
    pen.fillStyle=wash;pen.fillRect(0,0,192,192);
    pen.strokeStyle="#735331";pen.lineWidth=3;
    pen.beginPath();pen.arc(96,96,86,0,tau);pen.stroke();
    pen.fillStyle="#251815";pen.textAlign="center";pen.font="bold 31px Georgia";
    pen.fillText(["II","I","PED"][rank%3]!,96,66);
    pen.font="bold 66px Georgia";
    pen.fillText(["8′","8′","8′","2′","2′","4′","1⅓′"][rank]!,96,139);
    const ink=new T.CanvasTexture(face);
    ink.colorSpace=T.SRGBColorSpace;
    const porcelain=new T.MeshStandardMaterial({map:ink,roughness:.3});
    const cylinder=(m:Finish,a:number,b:number,h:number,z:number)=>{
      const mesh=new T.Mesh(new T.CylinderGeometry(a,b,h,30).rotateX(Math.PI/2),m);
      mesh.position.z=z;knob.add(mesh);
    };
    cylinder(gold,.021,.017,.12,-.057);
    cylinder(ebony,.055,.032,.046,.016);
    cylinder(glint,.052,.054,.01,.043);
    const label=new T.Mesh(new T.CircleGeometry(.048,40),porcelain);
    label.position.z=.049;knob.add(label);
  }
  box(ebony,0,.95,.575,1.676,1.37,.426);
  // The pedalboard is carried on two runners with a brass-capped heel rail.
  for(const s of [-1,1]){
    box(walnut,.467*s,.152,1.115,.082,.17,.775);
    box(ebony,.632*s,.209,1.125,.056,.126,.825);
    box(gold,.632*s,.272,1.122,.032,.009,.793);
  }
  box(walnut,0,.153,1.51,1.338,.115,.075);
  box(gold,0,.185,1.548,1.294,.012,.009);
  box(walnut,0,.85,.833,1.74,.139,.626);
  box(gold,0,.878,1.143,1.704,.012,.015);
  for(const s of [-1,1]){
    box(oak,s*.65,1.276,.8,.343,.73,.08);
    // Raised crosspieces meet recessed stiles, including at the joint
    // with the horizontal divider between pedal and manual.
    for(const side of [-1,1])box(gold,s*.65+side*.149,1.276,.844,.007,.68,.013);
    for(const side of [-1,1])box(gold,s*.65,1.276+side*.345,.847,.305,.012,.016);
    drawstop(s===1?0:1,s*.65,1.305);
    drawstop(s===1?3:4,s*.65,1.438);
    if(s===1)drawstop(6,s*.65,1.568);
    else scroll(-.74,1.58,.855,.18,1);
    drawstop(s===1?5:2,s*.65,1.058);
    box(shade,s*.65,1.184,.848,.288,.018,.018);
  }
  // Travel is an illustration of the key commands. No model of hand force.
  for(let d=0;d<3;d++) {
    const ped=d===2, first=ped?36:48, n=ped?31:49, width=ped?.067:.0304;
    const black=(n:number)=>[1,3,6,8,10].includes(n%12);
    const total=Array.from({length:n},(_,j)=>j+first).filter(k=>!black(k)).length;
    let white=0;
    // Cut each natural around its neighbouring sharps, leaving clearance
    // for independent travel. Bevel the fronts to catch the window light.
    function blank(m:number){
      const sharp=black(m);
      const half=width*(sharp?.29:.463);
      const len=ped?(sharp?.34:.756):(sharp?.157:.25);
      const bevel=ped?.0016:.00072;
      const shoulder=len/2-(ped?.352:.165);
      // Both extrusions grow by a bevel. Leave room at the sharp even
      // when the two neighbours move in opposite directions.
      const inset=width*.18-2*bevel;
      const shape=new T.Shape();
      shape.moveTo(-half,-len/2);shape.lineTo(half,-len/2);
      if(!sharp&&m<first+n-1&&black(m+1)){
        shape.lineTo(half,shoulder);shape.lineTo(inset,shoulder);shape.lineTo(inset,len/2);
      }else shape.lineTo(half,len/2);
      if(!sharp&&m>first&&black(m-1)){
        shape.lineTo(-inset,len/2);shape.lineTo(-inset,shoulder);shape.lineTo(-half,shoulder);
      }else shape.lineTo(-half,len/2);
      shape.closePath();
      const depth=sharp?.032:.033;
      return new T.ExtrudeGeometry(shape,{depth,bevelSize:bevel,bevelThickness:bevel,bevelSegments:2})
        .rotateX(-Math.PI/2).translate(0,-depth/2,0);
    }
    const blanks=Array.from({length:n},(_,j)=>blank(first+j));
    const groups=[false,true].map(sharp=>{
      const surface=ped?sharp?walnut:oak:sharp?ebony:bone;
      const pressed=surface.clone();
      pressed.emissive.set(["#c2acff","#73dfca","#ffc677"][d]!);
      pressed.emissiveIntensity=1.1;
      const batch=mergeGeometries(blanks.filter((_,j)=>black(j+first)===sharp));
      const mesh=new T.Mesh(batch,surface);
      mesh.frustumCulled=false;
      scene.add(mesh);
      return {points:batch.getAttribute("position"),pressed,next:0};
    });
    for(let m=first;m<first+n;m++){
      const sharp=black(m),x=width*(white+(sharp?0:.5)-total/2);
      if(!sharp)white++;
      const y=(ped?.254:1.069-.096*d)+(sharp?.028:0);
      const z=ped?(sharp?.917:1.127):1.036+.119*d-(sharp?.048:0);
      const bank=groups[Number(sharp)]!,start=bank.next;
      const geometry=blanks[m-first]!,shape=geometry.getAttribute("position");
      bank.next+=shape.count;
      function placeKey(down:boolean) {
        const points=bank.points;
        for(let j=0;j<shape.count;j++){
          const i=start+j;
          if(down)points.setXYZ(i,x,y,z);
          else points.setXYZ(i,x+shape.getX(j),y+shape.getY(j),z+shape.getZ(j));
        }
        points.needsUpdate=true;
      }
      placeKey(false);
      const mesh=new T.Mesh(geometry,bank.pressed);
      mesh.position.set(x,y-.014,z);
      mesh.visible=false;scene.add(mesh);
      keys.push({position:mesh.position,key:String(m+d*128),division:d,press(on){
        if(mesh.visible===on)return;
        mesh.visible=on;
        placeKey(on);
      }});
    }
    if(!ped){
      box(red,0,1.085-.096*d,.911+.119*d,.918,.032,.019);
      for(const s of [-1,1])box(walnut,s*.473,1.058-.096*d,1.04+.119*d,.056,.095,.313);
    }
  }
  // Pierced music desk. Leave the felt and both rows of keys in view.
  for(const s of [-1,1]){
    box(walnut,s*.413,1.46,.87,.044,.297,.045);
    scroll(s*.371,1.45,.894,.247,-s);
    for(let j=1;j<=4;j++){
      const a=j*.206;
      const x=s*.255*Math.sin(a),y=.255*Math.cos(a);
      place(j%2?gold:oak,new T.BoxGeometry(.015,.178,.026).rotateZ(-s*a),x*.65,1.322+y*.65,.866);
      bead(glint,x,1.322+y,.875,.012);
    }
  }
  bead(gold,0,1.398,.893,.029,.085);
  bead(glint,0,1.492,.891,.015);
  place(gold,new T.CylinderGeometry(.088,.088,.037,40).rotateX(Math.PI/2),0,1.319,.869);
  const fan=Array.from({length:33},(_,i)=>{
    const a=(i-16)*.054;
    return new T.Vector3(.262*Math.sin(a),1.322+.262*Math.cos(a),.862);
  });
  cord(oak,.013,fan,32);
  strip(0,1.254,.902,.945,.14);
  box(gold,0,1.60,.86,.916,.026,.048);
  for(const [mat,geoms] of parts) {
    // Preserve indexed geometry on homogeneous batches (the mouldings
    // and dozens of carved leaves account for most of the vertices).
    for(const indexed of [true,false]){
      const batch=geoms.filter(g=>!!g.index===indexed);
      if(batch.length)scene.add(new T.Mesh(indexed?mergeIndexedCase(batch):mergeGeometries(batch),mat));
    }
  }
  return {tubes,keys,knobs,plaque,bodies,illuminate,upload:()=>{radiance.needsUpdate=true;},
    setPolish:(on:boolean,pixelsPerMetre:number)=>{
      // Filter unresolved reflections as the camera recedes. A typical
      // manual pipe is 4 cm across. Restore the polish in close-ups.
      const unresolved=1-T.MathUtils.smoothstep(.04*pixelsPerMetre,3,26);
      const barrel=shells[0]!.body;
      barrel.color.setHex(on?0xffcf62:0xe4e8e8);
      barrel.roughness=(on?.25:.28)+.16*unresolved;
      shells[1]!.body.roughness=.32+.15*unresolved;
      barrel.metalness=on?.96:.89;
    }};
}
