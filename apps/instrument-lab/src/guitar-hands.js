// A cutaway of the actual grip. Dimensions in the motor's saddle frame,
// millimetres. The skin and tendon paths are anatomical illustrations.
// Only the joint coordinates, fingertip compression and loads are probes.
import * as T from "three";
import {movements} from "./guitar-movement.js";

const {PI,cos,sin,sqrt,abs,min,max}=Math;
const v=(...u)=>new T.Vector3(...u);
const lerp=(a,b,t)=>a.clone().lerp(b,t);
const direction=(a,b)=>b.clone().sub(a).normalize();
const perp=(a,b)=>v().crossVectors(a,b).normalize();
const shift=(a,b,d)=>a.clone().addScaledVector(b,d);
const X=v(1,0,0);
const tint=hex=>new T.Color(hex);
const skin=tint(0xbf7860),warm=tint(0xb4604d),light=tint(0xeaa689),pale=tint(0xe6b58c);
const crease=tint(0x803e33),bed=tint(0xe5a397),edge=tint(0xffecce);
const pearl=tint(0xffdfaa),joint=tint(0xe1f0e0),capsule=tint(0xbf9156);
const pulp=tint(0xf49b45),callus=tint(0xffdfa4);
const cord=tint(0x932e34),pull=tint(0xff5c43),band=tint(0x128c8e),taut=tint(0x70fbd5);
const shirt=tint(0xd7cfb7),coat=tint(0x192629);
const colour=new T.Color();

// Dynamic sweeps sharing an immutable index buffer, one draw per layer.
// All sweeps in a layer have the same section count in every posture.
class Surface {
  constructor(parent,roughness){
    this.g=new T.BufferGeometry();
    const material=new T.MeshStandardMaterial({vertexColors:true,roughness,side:T.DoubleSide});
    this.mesh=new T.Mesh(this.g,material);
    this.mesh.frustumCulled=false;
    this.mesh.castShadow=this.mesh.receiveShadow=true;
    parent.add(this.mesh);
    this.positions=[];
    this.colours=[];
    this.faces=[];
    this.cursor=0;
  }
  ring(count,first){
    if(first||!this.faces)return;
    const start=this.cursor/3;
    for(let i=0;i<count;i++){
      const n=start+i,b=start+(i+1)%count;
      this.faces.push(n-count,b-count,b,n-count,b,n);
    }
  }
  point(x,y,z,col,scale=1){
    const p=this.positions,c=this.colours,k=this.cursor;
    p[k]=x;p[k+1]=y;p[k+2]=z;
    c[k]=col.r*scale;c[k+1]=col.g*scale;c[k+2]=col.b*scale;
    this.cursor+=3;
  }
  finish(){
    const g=this.g;
    if(this.faces){
      g.setIndex(this.faces);
      this.faces=null;
      for(const [attr,key] of [["position","positions"],["color","colours"]]){
        const a=new T.Float32BufferAttribute(this[key],3).setUsage(T.DynamicDrawUsage);
        g.setAttribute(attr,a);
        this[key]=a.array;
      }
    }
    g.attributes.position.needsUpdate=g.attributes.color.needsUpdate=true;
    g.computeVertexNormals();
    this.cursor=0;
  }
}

const circles=new Map();
function circle(n){
  if(!circles.has(n))circles.set(n,Array.from({length:n},(_,j)=>[cos(2*PI*j/n),sin(2*PI*j/n)]));
  return circles.get(n);
}
function ellipse(sheet,first,at,side,up,r,h,col,scale=1,n=16){
  sheet.ring(n,first);
  for(const [c,s] of circle(n)){
    const a=c*r,b=s*h;
    sheet.point(at.x+a*side.x+b*up.x,at.y+a*side.y+b*up.y,at.z+a*side.z+b*up.z,col,scale);
  }
}

function guide(p){
  const side=perp(v(...p.bend),v(...p.along));
  const pts=p.joints.map(pt=>v(...pt));
  const [a,b,c,d]=pts;
  const axes=[direction(a,b),direction(b,c),direction(c,d)];
  const back=axes.map(axis=>perp(axis,side));
  const size=[1.22,1,1.03,.96,.85][p.d];
  const load=p.active?min(1,p.pressure*.27):0;
  return {side,pts,axes,back,size,load,p};
}

// Blend round the knuckles in a common plane. The back of a flexing
// joint lengthens while the creases on the inside of it close up.
function contour({pts,axes,side,size,p}){
  const rings=[];
  const section=(at,axis,width,depth,colour,shade=1)=>{
    rings.push({at,up:perp(axis,side),r:width*size,h:depth*size,colour,shade});
  };
  const [a,b,c,d]=pts;
  const [u,w,t]=axes;
  if(!p.d){
    section(shift(a,u,-9),u,5,5,skin);
    section(a,u,9.6,10,skin);
  }
  section(lerp(a,b,.21),u,8.78,9.03,skin);
  section(lerp(a,b,.45),u,8.1,8.5,skin);
  section(lerp(a,b,.65),u,7.9,8.1,skin);
  function hinge(at,last,next,r,len){
    const entry=shift(at,last,-len),exit=shift(at,next,len);
    for(let j=0;j<=10;j++){
      const f=j/10,k=sin(PI*f),s=1-abs(.5-f)*2;
      const center=lerp(lerp(entry,at,f),lerp(at,exit,f),f);
      const mark=j===5?.82:j===3||j===7?.92:1;
      const radius=r+k*.95-.45*f;
      section(center,lerp(last,next,f).normalize(),radius,radius+.7*k-.32*s, j===5?warm:skin,mark);
    }
  }
  hinge(b,u,w,7.35,10);
  section(lerp(b,c,.51),w,6.65,7.15,skin);
  hinge(c,w,t,6.25,7.25);
  section(shift(d,t,-9.54*size),t,6.2,6.1,skin);
  for(const [z,x,y] of [[-7.5,6.38,6.13],[-5.4,6.26,5.94],[-3.4,5.72,5.44],
    [-1.8,4.52,4.11],[-.72,3.19,2.53],[-.22,1.88,1.36],[0,.15,.09]]){
    section(shift(d,t,z*size),t,x,y,light);
  }
  return rings;
}

// Compress the palmar side against the local tangent. This view
// illustrates a lumped material law, it is not a tissue stress solve.
function flesh(sheet,g){
  g.ring=sheet.cursor/3;
  const {pts,side,size,p,load}=g;
  const tip=pts[3],sections=contour(g),last=sections.length-1;
  const sense=p.left&&p.d===0?-1:1;
  const z0=tip.z+sense*p.indent;
  for(let i=0;i<sections.length;i++){
    const {at,up,r,h,colour:base,shade}=sections[i];
    sheet.ring(20,!i);
    const pad=i>=last-7;
    for(const [x,y] of circle(20)){
      const a=x*(r+(pad?p.indent*.28:0)), b=y*h-(y<0?.55*size:0);
      const px=at.x+side.x*a+up.x*b,py=at.y+side.y*a+up.y*b;
      let z=at.z+side.z*a+up.z*b;
      const s=max(0,-y);
      colour.copy(base);
      if(pad){
        const corn=p.left?min(1,.18*(i-last+7)):0;
        colour.lerp(pale,(.28+.42*corn+.30*load)*s);
        if(p.active||!p.id){
          const gap=(z-z0)*sense;
          z=z0+sense*.5*(gap+sqrt(gap*gap+.12));
        }
      }else{
        colour.lerp(light,.21*s+.14*max(0,y));
        colour.lerp(crease,min(1,(1-shade)*2.45*s));
      }
      sheet.point(px,py,z,colour,shade);
    }
  }
}

// Undersurface of the keratin, a little pearl crescent over the matrix,
// and a free rim. The nail on the fretting hand is cut back to the pulp.
// Flexing of the free beam is exaggerated only in the section view.
function nail(sheet,{pts,side,axes,back,p,size},row){
  const tip=pts[3],axis=axes[2],up=back[2];
  const bend=!p.left&&p.active?1000*row[22+10*p.s+4]:0;
  const length=p.left?12:14.5;
  const cap=p.left?-1.65:.95;
  for(let i=0;i<=14;i++){
    const f=i/14;
    const z=cap-length*(1-f);
    const curve=1.3*(f-.45)**2;
    const centre=shift(shift(tip,axis,size*z),up,(6.25-curve-1.55*f**4)*size-bend*f**3);
    const width=(i===0?1.75:i===1?3.91:4.8-.7*f**8)*size;
    const thickness=(i===14?.12:.33)*size;
    sheet.ring(20,i===0);
    for(const [x,y] of circle(20)){
      const a=width*x,b=thickness*y-1.62*size*x*x;
      const along=-(i>10?1.75:i<3?-1.18:0)*x*x;
      const u=centre.x+a*side.x+b*up.x+along*axis.x;
      const w=centre.y+a*side.y+b*up.y+along*axis.y;
      const h=centre.z+a*side.z+b*up.z+along*axis.z;
      const free=i>=13+(p.left?1:0);
      sheet.point(u,w,h, free?edge:i<3?pale:bed,i===0?.8:1);
    }
  }
}

// Flaring cortices and separate cartilage ends keep the joint lines
// legible. The thumb starts at its metacarpal, the four other rays at MCP.
function bone(sheet,a,b,side,r){
  const delta=direction(a,b),up=perp(delta,side);
  for(const [f,k,colour] of [[0,.24,joint],[.024,.72,joint],[.08,1,pearl],
    [.17,.93,pearl],[.32,.64,pearl],[.61,.53,pearl],[.77,.62,pearl],
    [.9,.91,pearl],[.96,.87,pearl],[.99,.55,joint],[1,.13,joint]]){
    const c=shift(lerp(a,b,f),up,.56*sin(f*PI));
    ellipse(sheet,!f,c,side,up,r*k,r*k*.9,colour,.92+.08*f,12);
  }
}

function tendon(sheet,side,points,thick,tint){
  for(let j=0;j<points.length;j++){
    const at=points[j],prev=points[j-1]||at,next=points[j+1]||at;
    const up=perp(direction(prev,next),side);
    const w=(j===0||j===points.length-1?.51:1)*thick;
    ellipse(sheet,!j,at,side,up,w,w*.72,tint,1,8);
  }
}

function skeleton(layers,g,base,row){
  const {boneLayer,fibres,cushion}=layers;
  const {pts,axes,back,side,p,size,load}=g;
  const [a,b,c,tip]=pts;
  const distal=shift(tip,axes[2],-6.3*size);
  const chain=[a,b,c,distal];
  if(p.d)bone(boneLayer,base,shift(a,axes[0],-1),side,6.7*size);
  for(let j=0;j<3;j++){
    const u=shift(chain[j],axes[j],.61),v=shift(chain[j+1],axes[j],-.61);
    bone(boneLayer,u,v,side,[5.9,4.81,3.79][j]*size);
    // Collateral bands span adjacent bone heads. Their material torque
    // is the joint term in Digit::advance. They are not a third flexor.
    const hinge=chain[j],before=axes[j-1]||direction(base,a);
    const tone=p.active?min(1,row[p.k+5]*25):0;
    const neck=colour.copy(capsule).lerp(callus,tone);
    for(const s of [-1,1]){
      const origin=shift(hinge,side,s*[5.9,4.7,3.65][j]*size);
      tendon(fibres,side,[shift(shift(origin,before,-6),side,-s*2),origin,
        shift(shift(origin,axes[j],5),side,-s*1.8)],.95*size,neck);
    }
  }
  // Deep tendon to distal phalanx and split superficial tendon to the
  // middle phalanx. The long thumb flexor has no superficial partner.
  for(const i of (p.d?[0,-1,1]:[0])){
    const f=p.active?row[p.k+(i?4:3)]:0;
    const tension=colour.copy(i?band:cord).lerp(i?taut:pull,min(1,f/15));
    const route=[];
    const distance=[7.6,5.65,4.35];
    const start=p.d?base:shift(a,axes[0],-10);
    route.push(shift(start,back[0],-5));
    for(let j=0;j<(i?2:3);j++){
      const r=distance[j]*size+(i?1:0);
      const e=shift(chain[j],side,i*(j?.9:.5));
      const before=back[j-1]||back[0];
      route.push(shift(shift(e,before,-r),axes[j-1]||axes[0],-4));
      route.push(shift(e,lerp(before,back[j],.5).normalize(),-r));
      route.push(shift(shift(e,back[j],-r),axes[j],4));
      const mid=lerp(e,chain[j+1],i&&j?.66:.55);
      route.push(shift(shift(mid,side,i*(j?2:0)),back[j],-r*.73));
    }
    tendon(fibres,side,route,(i?.79:1.32)*size,tension);
  }
  const extensor=[];
  for(let j=0;j<3;j++){
    const radius=[7.1,5.65,4.62][j]*size;
    const point=shift(chain[j],back[j],radius);
    if(!j&&p.d)extensor.push(shift(base,back[0],5));
    if(j)extensor.push(shift(chain[j],back[j-1],radius));
    extensor.push(point,shift(lerp(chain[j],chain[j+1],.58),back[j],.7*radius));
  }
  tendon(fibres,side,extensor,1.45*size,joint);

  // Expose the palmar half of the pad in section. Its thickness and
  // the thin cornified outer patch follow the digit material card.
  const depth=p.bone[17]*1000;
  const outer=p.bone[p.left?18:19]*1000;
  const remaining=max(.5,depth-p.indent);
  const k=p.left&&p.d===0?-1:1;
  for(let j=0;j<=12;j++){
    const f=j/12,u=sin(PI*f)**.57;
    const at=shift(shift(tip,axes[2],-size*12*(1-f)),back[2],-u*3.35);
    const r=u*(5.7*size+.35*p.indent),h=u*remaining*.66+outer;
    cushion.ring(14,!j);
    for(const [a,b] of circle(14)){
      const z=at.z+a*r*side.z+b*h*back[2].z;
      const pressed=tip.z+k*p.indent;
      const t=p.active&&k*z<k*pressed?pressed:z;
      const corn=b<-.65&&j>=6;
      cushion.point(at.x+a*r*side.x+b*h*back[2].x,at.y+a*r*side.y+b*h*back[2].y,t,
        corn?callus:pulp,.87+.26*load);
    }
  }
}

// The two halves of each base ring are also the last row of the palm.
// Adjacent arcs meet at the web. Sharing vertices there keeps the
// normals continuous all the way from the cuff to the fingernail.
function web(sheet,rays,wrist,centre,axis,span,normal,left){
  const order=left?[4,3,2,1]:[1,2,3,4];
  const rim=[];
  for(const d of order){
    for(let i=0;i<=10;i++)rim.push(rays[d].ring+i);
  }
  const side=rim.length-1;
  for(let i=side-1;i>0;i--){
    const start=rays[order[Math.floor(i/11)]].ring;
    rim.push(start+(20-i%11)%20);
  }
  const n=rim.length;
  const s=sheet.positions;
  const outline=rim.map(j=>v(s[3*j],s[3*j+1],s[3*j+2]));
  for(const [f,r,h] of [[-.075,20,13],[0,27,18],[.1,31,19],[.23,34,20.2],[.4,37,19.5],
    [.55,38.7,16],[.695,39,13.8],[.78,38.8,12.6],[.845,38.4,11.8],[.91,37,11.2],[.977,37,10]]){
    const mid=lerp(wrist,centre,f);
    sheet.ring(n,f<0);
    for(let i=0;i<n;i++){
      const j=min(i,n-i),x=1-2*j/side;
      const y=Math.sign(side-i)*max(0,1-abs(x)**3)**.443;
      const thumb=x*(left?1:-1);
      const bump=Math.exp(-(((f-.4)/.28)**2+((thumb+.59)/.41)**2));
      const ridge=max(0,y)*cos((j-5)*2*PI/11)*max(0,f-.37)*2;
      const z=y*h-13*bump*max(0,-y)+1.1*ridge;
      const point=shift(shift(mid,span,r*x),normal,z);
      // Let the final row describe the metacarpal heads while keeping
      // the interdigital folds set a little further back.
      if(f>.695){
        const to=outline[i],offset=to.clone().sub(centre);
        const web=max(0,cos(PI*(j%11)/5)**2);
        const amount=(f-.695)/.394;
        const cap=shift(to,axis,-(1-amount)*(15+web*7));
        cap.addScaledVector(normal,y*2*(1-amount));
        point.lerp(cap,amount**1.55);
        point.addScaledVector(axis,amount*(1-amount)*offset.dot(axis));
      }
      sheet.point(point.x,point.y,point.z,colour.copy(skin).lerp(light,.18*max(0,-y)),.99+.085*ridge);
    }
  }
  if(sheet.faces){
    const k=sheet.cursor/3-n;
    for(let i=0;i<n;i++){
      const next=(i+1)%n;
      sheet.faces.push(k+i,k+next,rim[next],k+i,rim[next],rim[i]);
    }
  }
}

function palm(layers,rays,cut,rest){
  const {skinLayer,cloth}=layers;
  const [thumb,index,middle,ring,little]=rays.map(r=>r.pts[0]);
  const left=rays[0].p.left,centre=lerp(middle,ring,.45);
  const wrist=centre.clone().add(rest?v(...rest.wrist):left?v(-6,10,-88):v(8,-81,26));
  const axis=direction(wrist,centre);
  const normal=perp(axis,left?direction(index,little):direction(little,index));
  const span=perp(normal,axis);
  const roots=[wrist];
  for(let j=1;j<=4;j++){
    roots.push(shift(wrist,span,(left?11.6:-11.6)*(j-2.5)));
  }
  const thumbRoot=shift(wrist,span,left?-19:19);
  roots[0]=thumbRoot;
  if(cut){
    // Schematic carpals across the heel of the palm, with the
    // trapezium beneath the mobile base of the thumb. No carpal DOFs.
    const {boneLayer}=layers;
    for(let j=0;j<4;j++){
      const b=roots[j+1];
      const a=shift(shift(lerp(b,wrist,.19),axis,-13),normal,-2);
      bone(boneLayer,a,b,span,[6,7.7,7.6,5.2][j]);
    }
    const middle=lerp(thumbRoot,thumb,.58);
    bone(boneLayer,thumbRoot,middle,span,7.55);
    bone(boneLayer,middle,thumb,span,7.3);
    for(const side of [-1,1]){
      const b=shift(shift(wrist,span,6*side),normal,-6);
      const c=shift(b,axis,-13);
      bone(boneLayer,c,b,span,6.5);
    }
  }
  if(!cut){
    web(skinLayer,rays,wrist,centre,axis,span,normal,left);
    const v0=shift(lerp(wrist,index,.26),normal,-5);
    const v1=lerp(thumb,rays[0].pts[1],.64);
    const u=direction(v0,v1),a=perp(u,axis),b=perp(u,a);
    for(let j=0;j<=11;j++){
      const f=j/11;
      const r=(11+7*sin(f*PI))*(j===11?.65:1);
      ellipse(skinLayer,!j,lerp(v0,v1,f),a,b,r*.94,r,skin,1,24);
    }
  }
  const end=left?v(108,219,-157):v(208,-223,-8);
  const reach=end.clone().normalize();
  const outer=perp(reach,left?X:v(1,1,0)),lateral=perp(outer,reach);
  for(const [z,r,h,mat] of [[-11,12,10,cut?shirt:skin],[-4,26,18,cut?shirt:skin],[3,30,18.6,cut?shirt:skin],
    [4,31,22,shirt],[5,31.8,22.6,shirt],[7,31,22.5,shirt],[14,32,24,shirt],
    [16,35,26.2,coat],[17,36,27.4,coat],[21,36,28,coat],[30,35,27,coat],
    [49,37,31,coat],[68,40,34,coat],[96,42,37,coat],[142,44,43,coat],
    [185,47,44,coat],[232,48,46,coat],[284,48,44,coat],[319,51,44,coat],
    [390,55,49,coat],[460,58,53,coat],[546,57,52,coat],[710,56,52,coat],[770,0,0,coat]]){
    const at=shift(wrist,reach,z);
    cloth.ring(36,z< -10);
    for(const [x,y] of circle(36)){
      const amp=mat===coat?sin(12*x+z*.04)*sin(9*y-z*.05)+.45*cos(15*x+1.7*y+.097*z):0;
      const a=x*(r+1.8*amp),b=y*(h+amp);
      cloth.point(at.x+a*lateral.x+b*outer.x,at.y+a*lateral.y+b*outer.y,
        at.z+a*lateral.z+b*outer.z,mat,.91+.12*amp);
    }
  }
  return roots;
}

// The lower edge is broad over the heel and narrows into the little
// finger. Indent the skin locally at each of the actual wire crossings.
function palmSkin(sheet,start,rest){
  const {positions:p}=sheet;
  const {edge,u,gap,contacts}=rest;
  for(let i=start;i<sheet.cursor;i+=3){
    const [x,z]=edge(p[i+1]);
    if(p[i+2]>z+gap+4)continue;
    const dx=p[i]+x;
    let height=z+gap+min(3,.035*dx*dx);
    for(const c of contacts){
      const dy=p[i+1]-c.y;
      if(abs(dy)<4)height+=c.indent*(1-dy*dy/16)**2;
    }
    const lift=height-p[i+2];
    p[i+2]+=.5*u*(lift+sqrt(lift*lift+.09));
  }
}

function pressurePads(sheet,{contacts}){
  for(const {x,y,z,indent,load} of contacts){
    const depth=max(.5,6.5-indent);
    // Show the two 6.5 mm patches used in the normal contact solve.
    for(const sign of [-1,1])for(let i=0;i<=8;i++){
      const f=i/8,b=sin(f*PI)**.4;
      const centre=v(x+sign*3.25,y,z+indent+depth*f);
      ellipse(sheet,!i,centre,X,v(0,1,0),3.25*b,2*b,
        colour.copy(pulp).lerp(callus,min(1,load*2)),.7+.45*b);
    }
  }
}

export function makeHands(parent,assembly){
  const poseAt=movements(assembly);
  const group=new T.Group();
  group.scale.setScalar(.001);
  group.position.x=assembly.saddle;
  parent.add(group);
  const layer=r=>new Surface(group,r);
  const skinLayer=layer(.59),nails=layer(.35),cloth=layer(.83);
  const boneLayer=layer(.47),fibres=layer(.36),cushion=layer(.52);
  const edgeLayer=layer(.53);
  const layers={skinLayer,nails,cloth,boneLayer,fibres,cushion,edgeLayer};
  let previous,grip;
  return d=>{
    group.visible=d.showHands;
    if(!group.visible)return null;
    if(previous===d)return grip;
    previous=d;
    grip=poseAt(d);
    const cut=d.cut;
    edgeLayer.mesh.visible=cut&&grip.palm?.u===1;
    if(edgeLayer.mesh.visible)pressurePads(edgeLayer,grip.palm);
    skinLayer.mesh.visible=!cut;
    boneLayer.mesh.visible=fibres.mesh.visible=cushion.mesh.visible=cut;
    const guides=grip.poses.map(guide);
    for(const start of [0,5]){
      const rays=guides.slice(start,start+5);
      const rest=start?grip.palm:null,first=skinLayer.cursor;
      if(!cut)for(const ray of rays)flesh(skinLayer,ray);
      const bases=palm(layers,rays,cut,rest);
      if(rest&&!cut)palmSkin(skinLayer,first,rest);
      for(const ray of rays){
        if(cut)skeleton(layers,ray,bases[ray.p.d],d.row);
        nail(nails,ray,d.row);
      }
    }
    for(const layer of Object.values(layers))if(layer.mesh.visible)layer.finish();
    return grip;
  };
}
