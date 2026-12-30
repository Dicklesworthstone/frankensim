// A head opened along its middle. The near half of whatever head the caller hands over is taken away at the median plane,
// and on the cut stand the parts a breath passes on its way out: throat, soft palate, mouth, tongue, teeth and lips, with
// the skull, the brain and the top of the spine behind them for orientation.
// Drawn, not solved: the section is laid out by eye from common anatomy inside this head's own outline, and no specimen was
// measured. Two readings of the solver move it: how far the tongue stands off the tube and how far the jaw has turned.
import * as T from "three";
import {Part,dentition,parted} from "../windAnatomy";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};

type V=T.Vector3;
type XY=[number,number];
const {sin,cos,abs,min,max,hypot,exp,PI}=Math,{smoothstep:step,lerp}=T.MathUtils;

/** Millimetres from where the lips close: x the way the face looks, y towards the crown, z to the player's right.
 *  `tip` is the end of the tube in the mouth, `under` the way from it to the tongue, `half` the half height of that end. */
export type Opening={mouth:V;look:V;crown:V;right:V;tip:V;under:V;half:number};

const lever=1000*adult.mandible_lever_m;
const hinge:XY=[-lever-2,38];     // the joint of the jaw, just in front of the ear
export const FOOT=-54;            // the head ends here, under the fourth vertebra of the neck, and in front under the jaw
const foot=(x:number)=>FOOT+9*step(x,-66,-52);
/** Where the drawn column of the neck goes on below the section. */
export const COLUMN:XY=[-111,-59];
/** The way down the throat that a windpipe continues. */
export const THROAT:XY=[-90,-55];

const ivory=0xead4b5,dark=0x451a20,lining=0xc05e4e,muscle=0xa04840,flesh=0xd79f86;

// Outlines on the cut. The scalp, the face and the lips are not here: they come from the head itself.
const skull:XY[]=[[-9,74],[-9,88],[-14,115],[-22,130],[-40,150],[-82,168],[-131,168.5],[-155,156],[-174,133],[-186,93],[-177,55],
  [-166,34],[-148,28],[-145,33],[-158,46],[-168,62],[-178,93],[-167,128],[-150,149],[-129,161],[-84,161],[-44,142],[-28,125],
  [-22,108],[-24,84],[-34,70],[-58,72],[-72,71],[-79,69],[-80,61],[-88,60],[-91,69],[-94,64],[-103,45],[-110,34],[-107,30],
  [-98,33],[-84,44],[-62,46],[-58,61],[-36,64],[-18,66]];
const cranium:XY[]=[[-22,84],[-20,110],[-27,127],[-43,144],[-84,163],[-130,163],[-152,151],[-169,129],[-180,93],[-170,60],
  [-150,38],[-128,28],[-114,33],[-104,44],[-95,64],[-90,72],[-78,72],[-58,70],[-34,68]];
const cerebrum:XY[]=[[-26,86],[-24,108],[-30,125],[-46,141],[-84,159],[-129,159],[-149,147.5],[-165,127],[-176,93],[-170,74],
  [-150,66],[-131,72],[-112,76],[-98,80],[-86,77],[-72,75],[-58,75],[-36,74]];
const callosum:XY[]=[[-60,96],[-66,108],[-84,116],[-108,115],[-126,104],[-131,94],[-124,91],[-118,99],[-106,106],[-86,107],
  [-72,101],[-68,93],[-73,88],[-66,87]];
const core:XY[]=[[-57,95],[-65,111],[-84,119],[-109,118],[-129,106],[-135,92],[-124,80],[-96,78],[-70,81]];
const furrows:XY[][]=[
  [[-58,88],[-54,104],[-63,120],[-84,128],[-108,128],[-122,123],[-131,127],[-133,141],[-137,154]],
  [[-137,117],[-146,109],[-149,99]],[[-157,138],[-150,122],[-146,106],[-140,92]],[[-140,92],[-156,92],[-173,86]],
  [[-96,128],[-94,141],[-98,158]],[[-119,159],[-116,148],[-119,138]],[[-27,101],[-40,109],[-47,122]],
  [[-33,126],[-50,130],[-60,143]],[[-63,132],[-67,146],[-62,153]],[[-78,134],[-81,147],[-78,158]],[[-107,136],[-107,148]],
  [[-144,146],[-141,133],[-147,121]],[[-160,124],[-160,111],[-152,101]],[[-146,82],[-159,78],[-172,79]],
  [[-32,82],[-46,85],[-58,83]],[[-28,92],[-42,97],[-52,96]],[[-166,112],[-170,100]],[[-136,86],[-148,73]],
];
const cerebellum:XY[]=[[-121,74],[-131,71],[-150,63],[-166,63],[-158,48],[-146,38],[-134,36],[-127,46],[-125,57],[-120,64]];
const stem:XY[]=[[-97,82],[-110,86],[-117,78],[-121,62],[-124,45],[-127,30],[-129,8],[-129,-54],[-120,-54],[-119,8],[-117,30],
  [-112,42],[-104,49],[-99,58],[-99,68],[-101,75]];
const nose:XY[]=[[2,29.6],[7,40],[1,56],[-10,65],[-36,61.5],[-56,58.5],[-60,48],[-70,45],[-82,41],[-91,32],[-92,25.5],[-87.5,24.5],
  [-80,29.4],[-68,31],[-57,30.2],[-30,30],[-10,31]];
// Behind the upper lip, round the incisor, along the palate, round the raised soft palate and down the back of the throat.
const roof:XY[]=[[-3.8,5.2],[-4.7,12.5],[-6.4,15],[-10.4,14.6],[-11.8,11.8],[-14.4,17],[-22,21],[-40,24],[-57,24.4],[-70,20.6],[-80,14.6],
  [-85.5,9.6],[-90.5,13],[-95,-6],[-97.5,-34],[-98,FOOT]];
// From the root of the tongue forward under it, round the lower incisor to the back of the lower lip.
const floor:XY[]=[[-66,FOOT],[-82,FOOT],[-83,-47],[-78,-36],[-50,-26],[-27,-17],[-17.2,-9.6],[-16.2,-13],[-14,-16.2],[-11.4,-15.4],[-9.8,-12],[-8.4,-9],[-5.6,-4.2]];
const palate:XY[]=[[-4.6,25.6],[-11,29.4],[-30,29],[-57,29],[-58,25.2],[-40,24.8],[-22,22],[-14,18],[-11,15.8],[-7,16.2]];
const velum:XY[]=[[-56,29],[-68,30.6],[-80,29],[-88,24.4],[-91.5,16],[-86,10.4],[-80,15.6],[-70,21.4],[-57,25]];
const tongue:XY[]=[[-2.6,-.6],[-7,2.6],[-18,7],[-32,11.5],[-48,12.5],[-63,8],[-74,-4],[-80,-20],[-80.5,-38],[-77,-49],[-66,-51],[-46,-42],
  [-29,-34],[-26,-24],[-20,-13],[-12,-6.4],[-5,-3.6]];
const chin:XY[]=[[-11.6,-16.5],[-12,-23],[-13,-31],[-17.4,-37],[-25,-38.4],[-28.4,-31],[-26.4,-22.5],[-20,-15.6],[-15.6,-14.6]];
const under:XY[]=[[-26,-34],[-46,-43],[-66,-52],[-73,-53.4],[-60,-50.5],[-36,-42.6],[-25,-40]];
const epiglottis:XY[]=[[-81,-54],[-84.5,-46],[-87.5,-36.5],[-89.4,-37],[-88,-47],[-85,-54]];
const nape:XY[]=[[-150,26],[-161,22],[-160,2],[-163,-26],[-169,FOOT],[-134,FOOT],[-134,20]];
const neck:XY[]=[[-99.8,23],[-100.4,2],[-101,-24],[-101.2,FOOT],[-103,FOOT],[-103.6,-20],[-105,2],[-101,22]];
const vertebrae:XY[][]=[
  [[-100,19],[-98,13],[-100.4,6.5],[-104,7],[-105,13],[-104,19]],                                                 // atlas, front
  [[-110,25],[-106.5,19],[-107,8],[-104,-4],[-103.5,-17],[-119,-18],[-118,-4],[-115,8],[-115,20]],                 // axis with its peg
  [[-103.5,-21],[-103,-34],[-118.5,-35],[-118.5,-22]],[[-102.5,-38],[-102,-52],[-118,-53],[-118,-39]],
  [[-138,20],[-144,21],[-147,15],[-143,9],[-137,12]],                                                              // atlas, back
  [[-133,0],[-144,2],[-157,-4],[-155,-13],[-143,-12],[-133,-9]],
  [[-133,-19],[-143,-21],[-152,-26],[-149,-31],[-133,-27]],[[-133,-37],[-143,-39],[-152,-44],[-149,-49],[-133,-45]],
];

/** Points along a smooth line through `p`. */
const along=(p:XY[],n:number,closed=false):XY[]=>new T.CatmullRomCurve3(p.map(([x,y])=>new T.Vector3(x,y,0)),closed)
  .getSpacedPoints(n).map(q=>[q.x,q.y]);
const plate=(p:XY[],holes:XY[][],z:number,depth:number)=>{
  const shape=new T.Shape(p.map(q=>new T.Vector2(...q)));
  shape.holes=holes.map(h=>new T.Path(h.map(q=>new T.Vector2(...q))));
  return new T.ExtrudeGeometry(shape,{depth,bevelEnabled:false}).translate(0,0,z-depth);
};

/** Keep the side of a surface where `side` is not negative and cut the triangles that cross. New vertices are appended to `p`
 *  and `c`. The segments of the cut are returned with the triangles. */
function cutAway(p:number[],c:number[],faces:number[],side:(x:number,y:number,z:number)=>number){
  const n=p.length/3,at=new Float64Array(n),made=new Map<number,number>(),kept:number[]=[],cut:[number,number][]=[];
  for(let i=0;i<n;i++)at[i]=side(p[3*i]!,p[3*i+1]!,p[3*i+2]!);
  const between=(i:number,j:number)=>{
    const key=i<j?i*n+j:j*n+i,old=made.get(key);
    if(old!==undefined)return old;
    const t=at[i]!/(at[i]!-at[j]!),k=p.length/3;
    for(let s=0;s<3;s++){p.push(lerp(p[3*i+s]!,p[3*j+s]!,t));c.push(lerp(c[3*i+s]!,c[3*j+s]!,t));}
    made.set(key,k);
    return k;
  };
  for(let f=0;f<faces.length;f+=3){
    const ring:number[]=[],edge:number[]=[];
    for(let s=0;s<3;s++){
      const i=faces[f+s]!,j=faces[f+(s+1)%3]!;
      if(at[i]!>=0)ring.push(i);
      if(at[i]!>=0!==at[j]!>=0){const k=between(i,j);ring.push(k);edge.push(k);}
    }
    for(let s=2;s<ring.length;s++)kept.push(ring[0]!,ring[s-1]!,ring[s]!);
    if(edge.length===2)cut.push([edge[0]!,edge[1]!]);
  }
  return{kept,cut};
}
/** Join segments end to end. Open lines first, from one of their ends. */
function lines(cut:[number,number][]){
  const next=new Map<number,number[]>();
  for(const [a,b] of cut)for(const [i,j] of [[a,b],[b,a]] as const){const l=next.get(i);if(l)l.push(j);else next.set(i,[j]);}
  const seen=new Set<number>(),out:number[][]=[];
  for(const start of [...next.keys()].sort((a,b)=>next.get(a)!.length-next.get(b)!.length)){
    if(seen.has(start))continue;
    const line:number[]=[];
    for(let i:number|undefined=start;i!==undefined;i=next.get(i)!.find(j=>!seen.has(j))){line.push(i);seen.add(i);}
    if(line.length>20)out.push(line);
  }
  return out;
}

/** How much of the turn of the jaw a point of the face takes part in: all of it below the lips, none above them, a blend
 *  over the cheek and down the neck. */
function share(x:number,y:number){
  const back=max(0,-x-6),low=-44+.3*max(0,-x-20);
  return(1-step(y,-2.5-.2*back,.3+.5*back))*step(y,low-26,low)*step(x,-128,-108);
}
/** Where a point goes when the jaw turns by `a` [rad], positive closing. */
const turned=(x:number,y:number,a:number):XY=>{
  const u=x-hinge[0],v=y-hinge[1];
  return[u*(cos(a)-1)-v*sin(a),u*sin(a)+v*(cos(a)-1)];
};

function within(ring:XY[],x:number,y:number){
  let odd=false;
  for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const [a,b]=ring[i]!,[c,d]=ring[j]!;
    if(b>y!==d>y&&x<(c-a)*(y-b)/(d-b)+a)odd=!odd;
  }
  return odd;
}

/** The highest a surface stands over a square grid of a millimetre, with `rows` rows from `low` and `cols` columns from `left`.
 *  `at` says where a vertex lies along the two and how high. */
function heights(faces:number[],[low,rows]:XY,[left,cols]:XY,at:(vertex:number)=>readonly[number,number,number]){
  const top=new Float32Array(rows*cols).fill(-Infinity);
  for(let f=0;f<faces.length;f+=3){
    const [a,b,c]=[at(faces[f]!),at(faces[f+1]!),at(faces[f+2]!)];
    const area=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]);
    if(abs(area)<1e-9)continue;
    for(let j=max(0,Math.ceil(min(a[0],b[0],c[0])-low));j<rows&&j+low<=max(a[0],b[0],c[0]);j++)
      for(let k=max(0,Math.ceil(min(a[1],b[1],c[1])-left));k<cols&&k+left<=max(a[1],b[1],c[1]);k++){
        const u=j+low-a[0],w=k+left-a[1],s=(u*(c[1]-a[1])-(c[0]-a[0])*w)/area,t=((b[0]-a[0])*w-u*(b[1]-a[1]))/area;
        if(s< -1e-6||t< -1e-6||s+t>1+1e-6)continue;
        const h=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]),cell=j*cols+k;
        if(h>top[cell]!)top[cell]=h;
      }
  }
  return top;
}

/** The skin of the far half seen from in front: `skin` is how far forward it stands at a height and a depth behind the cut.
 *  `room` is how deep a point may lie and still stay a millimetre and a half behind it, at most `most`. */
function roomBehind(p:number[],faces:number[]){
  const low=-60,rows=140,cols=62,skin=heights(faces,[low,rows],[0,cols],i=>[p[3*i+1]!,-p[3*i+2]!,p[3*i]!]);
  const room=(x:number,y:number,most:number)=>{
    const j=min(rows-2,max(0,y-low)),r=Math.floor(j),front=(k:number)=>lerp(skin[r*cols+k]!,skin[(r+1)*cols+k]!,j-r);
    // The grid starts a millimetre behind the cut, where every triangle is whole.
    for(let k=2,before=front(1);k<=most&&k<cols;k++){
      const now=front(k);
      if(now<x+1.5)return max(.9,before>x+1.5&&Number.isFinite(now)?k-1+(before-x-1.5)/(before-now):k-1);
      before=now;
    }
    return most;
  };
  return{room,skin:(y:number,z:number)=>skin[min(rows-1,max(0,Math.round(y-low)))*cols+min(cols-1,max(1,Math.round(z)))]!};
}

/** The furrowed inner face of one half of the brain. */
function brain(parent:T.Group){
  const middle:XY=[-100,110],round=340,rings=72;
  const edge=along(cerebrum,round,true),beds=[...furrows.map(f=>along(f,20*f.length)),along(core,240,true)].flat();
  const p:number[]=[],c:number[]=[],faces:number[]=[],bed=new T.Color(0x8d4b45),top=new T.Color(0xdca898),tone=new T.Color();
  // Twelve millimetres from a bed nothing of it is left (exp(-18)), so each square of that size keeps the beds in and around it.
  const size=12,around=new Map<number,XY[]>(),square=(x:number,y:number)=>1000*Math.floor(x/size)+Math.floor(y/size);
  for(const q of beds)for(const u of [-size,0,size])for(const w of [-size,0,size]){
    const k=square(q[0]+u,q[1]+w),l=around.get(k);
    if(l)l.push(q);else around.set(k,[q]);
  }
  for(let j=0;j<=rings;j++)for(let i=0;i<round;i++){
    const r=(j/rings)**.85,x=lerp(middle[0],edge[i]![0],r),y=lerp(middle[1],edge[i]![1],r);
    let near=Infinity;
    for(const [a,b] of around.get(square(x,y))??[])near=min(near,(a-x)**2+(b-y)**2);
    const h=within(core,x,y)?.25:(1-exp(-near/8))*(1-r**22);
    p.push(x,y,-2.7+2.6*h);
    tone.copy(bed).lerp(top,.12+.88*h).toArray(c,c.length);
    if(j<rings){
      const a=j*round+i,b=j*round+(i+1)%round;
      faces.push(a,a+round,b,b,a+round,b+round);
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(p,3));
  g.setAttribute("color",new T.Float32BufferAttribute(c,3));
  g.setIndex(faces);g.computeVertexNormals();
  const m=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.5,side:T.DoubleSide}));
  m.receiveShadow=true;parent.add(m);
}

/** `skin` is the closed head in the caller's frame, in metres. */
export function openHead(parent:T.Group,skin:T.Mesh,{mouth,look,crown,right,tip,under:down,half}:Opening){
  const root=new T.Group();root.name="Opened head";parent.add(root);
  root.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(look,crown,right));root.position.copy(mouth);
  const local=(q:V)=>q.clone().sub(mouth);
  // The far half of the head, down to the foot of the section.
  const from=skin.geometry.getAttribute("position"),tint=skin.geometry.getAttribute("color"),q=new T.Vector3();
  const p:number[]=[],c:number[]=[];
  for(let i=0;i<from.count;i++){
    q.fromBufferAttribute(from,i).multiplyScalar(1000).sub(mouth);
    p.push(q.dot(look),q.dot(crown),q.dot(right));
    c.push(tint.getX(i),tint.getY(i),tint.getZ(i));
  }
  const median=cutAway(p,c,[...skin.geometry.index!.array],(_x,_y,z)=>-z-.013);
  const edges=lines(median.cut).map(l=>l.map((i):XY=>[p[3*i]!,p[3*i+1]!]));
  // On the far side the cut rises along the edge of the jaw and leaves the throat off, which would hang below the section.
  const below=cutAway(p,c,median.kept,(x,y,z)=>y-foot(x)-(z<-12?14*step(-z,12,34)*step(x,-130,-100):0)).kept,rest:number[]=[];
  const {skin:front,room}=roomBehind(p,below);
  // A knot of hair reaches into the head it sits on, and a sculpted face may go on behind its lips as a bag. Leave out what
  // would stand inside the skull or the mouth. The bag has skin in front of it and beside it. A cheek that runs straight back
  // also has skin in front of it, but none beside it.
  const side=heights(below,[-32,54],[-102,104],i=>[p[3*i+1]!,p[3*i]!,-p[3*i+2]!]);
  const buried=Array.from({length:p.length/3},(_,i)=>{
    const x=p[3*i]!,y=p[3*i+1]!,z=p[3*i+2]!;
    return z>-32&&within(cranium,x,y)||z>-58&&x>-100&&y>-30&&y<20&&front(y,-z)>x+3
      &&side[(Math.round(y)+32)*104+min(103,Math.round(x)+102)]!>2-z;
  });
  for(let f=0;f<below.length;f+=3){
    const t=below.slice(f,f+3);
    if(!t.some(i=>buried[i]))rest.push(...t);
  }
  // One line runs from the nape over the crown and down the face into the mouth, and out again over the chin to the throat.
  const face=edges.reduce((a,b)=>max(...b.map(([x])=>x))>max(...a.map(([x])=>x))?b:a);
  if(face[0]![0]>face.at(-1)![0])face.reverse();
  const tipOfNose=face.reduce((k,[x],i)=>x>face[k]![0]?i:k,0);
  const enter=face.findIndex(([x,y],i)=>i>tipOfNose&&x< -3.2&&y<16);
  let leave=face.length-1;
  while(leave>enter&&!(face[leave]![1]>-7&&face[leave]![0]< -3.6))leave--;
  if(enter<0||leave<=enter)throw new Error("This head does not open at the lips");
  const above=(l:XY[])=>{
    let i=0,k=l.length-1;
    const over=([x,y]:XY)=>y-foot(x);
    while(over(l[i]!)<0&&i<k)i++;
    while(over(l[k]!)<0&&k>i)k--;
    const meet=(a:XY,b:XY):XY=>{const t=over(a)/(over(a)-over(b));return[lerp(a[0],b[0],t),lerp(a[1],b[1],t)];};
    return[...(i?[meet(l[i-1]!,l[i]!)]:[]),...l.slice(i,k+1),...(k<l.length-1?[meet(l[k]!,l[k+1]!)]:[])];
  };
  const upper=[...above(face.slice(0,enter)),...along(roof,150)];
  const lower=[...above(face.slice(leave)),...along(floor,110)];

  // What does not move. A picture of the whole player resolves about a tenth of a millimetre in depth, so the layers of the
  // cut stand half a millimetre apart: flesh at 0, soft parts at .5, bone at 1, what lies on bone at 1.5.
  const fixed=new Part(),painted=(g:T.BufferGeometry,colour:number)=>fixed.add(g,colour);
  // Keep a part, drawn from `x`, `y`, behind the skin of the far half.
  const hold=(pieces:T.BufferGeometry[],x=0,y=0)=>{
    for(const g of pieces){
      const at=g.getAttribute("position");
      for(let i=0;i<at.count;i++)at.setZ(i,max(at.getZ(i),-room(at.getX(i)+x,at.getY(i)+y,40)));
    }
  };
  painted(plate(upper,[along(nose,120,true),along(cranium,160,true)],0,.8),flesh);
  for(const l of edges)if(l!==face){
    // The hair is a shell over the scalp. Its cut lies behind that of the head.
    const mean=new T.Color();let k=0,x=0,y=0;
    for(const [a,b] of l){x+=a;y+=b;}
    for(let i=0,d=Infinity;i<from.count;i+=3){
      const e=hypot(p[3*i]!-x/l.length,p[3*i+1]!-y/l.length);
      if(e<d&&y/l.length>0){d=e;k=i;}
    }
    mean.setRGB(c[3*k]!,c[3*k+1]!,c[3*k+2]!);
    // An open line is closed along the scalp. A closed one, a knot of hair, lies behind everything else.
    const near=([a,b]:XY)=>face.reduce((m,[x,y],i)=>hypot(x-a,y-b)<hypot(face[m]![0]-a,face[m]![1]-b)?i:m,0);
    const a=near(l[0]!),b=near(l.at(-1)!),ring=hypot(l[0]![0]-l.at(-1)![0],l[0]![1]-l.at(-1)![1])<12;
    if(ring)painted(plate(l,[],-3.7,.5),mean.getHex());
    else painted(plate([...l,...(b>a?face.slice(a,b+1).reverse():face.slice(b,a+1))],[],-.1,.5),mean.getHex());
  }
  fixed.section(cranium,0x4a2024,-3.1,.5,.05);
  fixed.section(skull,ivory,1,6,.4,7);
  fixed.section([[-12,84],[-13,100],[-17,108],[-20,98],[-19,84],[-15,79]],0x5a2a2c,1.5,.4,.05,8);   // frontal sinus
  fixed.section([[-83,54],[-79,49],[-66,49],[-62,57],[-64,65],[-74,65]],0x5a2a2c,1.5,.4,.05,8);     // sphenoid sinus
  fixed.section([[-10,72],[-5,72],[4,55],[2,53],[-7,66]],ivory,1,2,.3,8);                          // nasal bone
  fixed.section(callosum,0xf0dfca,1,2,.35,8);
  fixed.section([[-84,94],[-100,99],[-112,94],[-112,86],[-100,83],[-88,85]],0xcf9a8b,.5,2,.4,8);    // thalamus
  fixed.section(cerebellum,0xc88a7a,.5,3,.4,8);
  for(const [a,b,r] of [[[-138,66],[-150,60],1],[[-140,58],[-160,59],1],[[-139,54],[-156,51],.9],[[-137,50],[-147,42],.8],[[-134,48],[-135,40],.7]] as [XY,XY,number][]){
    fixed.cord([[-126,56,.6],[a[0],a[1],.6],[b[0],b[1],.6]],.75*r,0xf2e0c8,10);
    for(const k of [-1,1])fixed.cord([[a[0],a[1],.6],[lerp(a[0],b[0],.5)-1,lerp(a[1],b[1],.5)+4*k,.6]],.6,0xf2e0c8,6);
  }
  fixed.section(stem,0xecd3b4,.5,3,.4,8);
  fixed.oval(-84.5,65.6,.1,3.6,2.7,2,0xc8695c);                                                     // the gland in its saddle
  fixed.section(palate,ivory,1,20,.35,7);hold(fixed.pieces.slice(-1));
  fixed.section(velum,0xc4635a,.5,18,.5,7);
  fixed.section(nape,muscle,.5,8,.4,7);
  for(let i=0;i<7;i++){
    const t=i/6;
    fixed.cord([[-150-9*t,23-2*t,.4],[-145-13*t,0,.45],[-146-13*t,-26,.45],[-138-29*t,FOOT+1.4,.4]],.5,0xc87665,18);
  }
  fixed.section(neck,0x9c4a42,.5,14,.25,8);
  for(const v of vertebrae)fixed.section(v,ivory,1,9,.6,8);
  for(const [x,y] of [[-111,-19.6],[-110.4,-36.4],[-110,-54]] as XY[])fixed.oval(x,y,-1.5,7.4,1.5,3,0x9dbfc0,-.03);
  fixed.section(epiglottis,0xdcb68f,.5,4,.7,8);
  // Side walls of the open spaces, and what closes them behind.
  const surface=(v:number[],f:number[],colour:number)=>{
    const g=new T.BufferGeometry();
    g.setAttribute("position",new T.Float32BufferAttribute(v,3));g.setIndex(f);g.computeVertexNormals();painted(g,colour);
  };
  const wall=(l:XY[],most:number,colour:number)=>{
    const v:number[]=[],f:number[]=[];
    l.forEach(([x,y],i)=>{
      for(let k=0;k<5;k++)v.push(x,y,lerp(-.8,-room(x,y,most),k/4));
      if(i)for(let k=0;k<4;k++){const a=5*(i-1)+k,b=5*i+k;f.push(a,b,a+1,a+1,b,b+1);}
    });
    surface(v,f,colour);
  };
  // In squares of a millimetre, one row past the outline.
  const back=(l:XY[],most:number,colour:number)=>{
    const x0=Math.floor(min(...l.map(a=>a[0])))-2,y0=Math.floor(min(...l.map(a=>a[1])))-2;
    const n=Math.ceil(max(...l.map(a=>a[0])))+3-x0,m=Math.ceil(max(...l.map(a=>a[1])))+3-y0,v:number[]=[],f:number[]=[],open:boolean[]=[];
    for(let j=0;j<m;j++)for(let i=0;i<n;i++){v.push(x0+i,y0+j,-room(x0+i,y0+j,most));open.push(within(l,x0+i,y0+j));}
    for(let j=0;j<m-1;j++)for(let i=0;i<n-1;i++){
      const a=j*n+i,b=a+n;
      if(open[a]||open[a+1]||open[b]||open[b+1])f.push(a,a+1,b,b,a+1,b+1);
    }
    surface(v,f,colour);
  };
  const passage=along(nose,120,true);
  wall(passage,13,lining);back(passage,13,0x9d4f4b);
  // Three shelves on the side wall of the nose warm and wet the air. It is shut off from the mouth while the player blows.
  for(const [l,r] of [[[[-3,37],[-20,36.5],[-40,35.4],[-53,36.5]],4.3],[[[-13,49],[-28,48],[-42,46.4],[-54,46]],3.6],
    [[[-30,57.4],[-42,56],[-53,54.6]],2.3]] as [XY[],number][])
    fixed.cord(l.map(([x,y]):[number,number,number]=>[x,y,1.6-room(x,y,13)]),r,0xc9776d,24);
  wall(along(roof,150),24,lining);
  back([[-3,7],[-13,21],[-40,29],[-72,29],[-95,20],[-103,0],[-103,FOOT],[-66,FOOT],[-50,-28],[-26,-18],[-8,-9],[-3,-4]],24,dark);
  const teeth=new Part();dentition(teeth,1);hold(teeth.pieces,1,.3);
  // A flat cut under a raking light would show the grain of the shadow map.
  const flat=(m:T.Mesh)=>{m.receiveShadow=false;return m;};
  flat(fixed.build(root));brain(root);
  teeth.build(root).position.set(1,.3,.05);

  // What turns with the jaw: bone and teeth as one piece, the far cheek and the cut below the lips by their share.
  const jaw=new T.Group(),bones=new Part();
  bones.section(chin,ivory,1.5,16,.4,8);
  bones.section([[-.8,-3.6],[-1.6,-6.6],[-5.2,-10.4],[-7.4,-13],[-6.6,-8.6],[-4,-4.6]],0xb5544b,.5,5,.2,8);
  hold(bones.pieces);
  jaw.position.set(...hinge,0);
  flat(bones.build(jaw)).position.set(-hinge[0],-hinge[1],0);
  const row=new Part();dentition(row,-1);hold(row.pieces,-1.5,.3);
  row.build(jaw).position.set(-1.5-hinge[0],.3-hinge[1],.05);root.add(jaw);
  const soft=new Part();
  soft.add(plate(lower,[],0,.8),flesh);
  soft.section(under,muscle,.5,8,.25,8);
  const moving=(m:T.Mesh)=>{
    const at=m.geometry.getAttribute("position") as T.BufferAttribute,home=at.array.slice();
    at.setUsage(T.DynamicDrawUsage);
    const part=new Float32Array(at.count);
    for(let i=0;i<at.count;i++)part[i]=share(home[3*i]!,home[3*i+1]!);
    return(angle:number)=>{
      for(let i=0;i<at.count;i++)if(part[i]!>0){
        const x=home[3*i]!,y=home[3*i+1]!,[u,v]=turned(x,y,angle);
        at.setXY(i,x+part[i]!*u,y+part[i]!*v);
      }
      at.needsUpdate=true;m.geometry.computeVertexNormals();m.geometry.computeBoundingSphere();
    };
  };
  const shell=new T.BufferGeometry();
  {
    // Only the vertices that the far half still uses.
    const name=new Map<number,number>(),v:number[]=[],w:number[]=[],f:number[]=[];
    for(const i of rest){
      let k=name.get(i);
      if(k===undefined){k=name.size;name.set(i,k);v.push(p[3*i]!,p[3*i+1]!,p[3*i+2]!);w.push(c[3*i]!,c[3*i+1]!,c[3*i+2]!);}
      f.push(k);
    }
    shell.setAttribute("position",new T.Float32BufferAttribute(v,3));
    shell.setAttribute("color",new T.Float32BufferAttribute(w,3));
    shell.setIndex(f);shell.computeVertexNormals();
  }
  const cheek=new T.Mesh(shell,new T.MeshStandardMaterial({vertexColors:true,roughness:.59,side:T.DoubleSide}));
  cheek.castShadow=cheek.receiveShadow=true;root.add(cheek);
  const follow=[moving(cheek),moving(flat(soft.build(root)))];

  // The tongue: its root on the jaw and the hyoid, its tip where the solver has it under the end of the tube.
  const meat=new Part();
  meat.section(tongue,0xb04a48,1,17,.35,9);
  meat.section([[-20,-23],[-26,-8],[-40,3],[-56,2],[-68,-8],[-72,-24],[-62,-38],[-42,-34]],0xc65f56,1.5,3,.2,8);
  for(let i=0;i<10;i++){
    const t=i/9,a=PI*(.06+.60*t);
    meat.cord([[-21.5-t,-25-4*t,1.6],[-32-7*sin(a),-22+12*cos(1.3*a),1.6],[-40-29*sin(a),-19+22*cos(1.35*a),1.4]],.42,0xe98d70,14);
  }
  meat.cord(along([[-5,1.4],[-18,6.8],[-32,11.2],[-48,12.2],[-63,7.7],[-74,-4],[-79.6,-20],[-80,-38]],24).map(([x,y]):[number,number,number]=>[x,y,.9]),.65,0xe88a7c,70);
  for(const g of meat.pieces){
    const at=g.getAttribute("position");
    // It narrows to its tip, and keeps inside the row of teeth.
    for(let i=0;i<at.count;i++)at.setZ(i,1+(at.getZ(i)-1)*(1-.72*step(at.getX(i),-26,-3)));
  }
  const muscular=flat(meat.build(root)),body=muscular.geometry.getAttribute("position") as T.BufferAttribute,shape=body.array.slice();
  body.setUsage(T.DynamicDrawUsage);
  const inFrame=(d:V)=>[d.dot(look),d.dot(crown)] as XY,end=inFrame(local(tip)),way=inFrame(down),still=tongue[0]!;
  const free=(x:number,y:number)=>step(x,-32,-5)*step(y,-17,-4),carried=(x:number)=>step(x,-82,-34);
  let lastGap=NaN,lastAngle=NaN;
  /** `gap` is the clearance of the tongue from the tube [mm], `bite` the turn of the jaw [rad], positive closing, and `height`
   *  how far the corners of the mouth are open for a breath [mm]: past what they can give, the jaw hangs. */
  return{root,pose(gap:number,bite:number,height=0){
    const angle=bite-Math.asin(parted(height).fall/lever);
    const turn=!(abs(angle-lastAngle)<4e-4);
    if(turn){jaw.rotation.z=angle;for(const f of follow)f(angle);}
    if(turn||!(abs(gap-lastGap)<.02)||gap===0!==(lastGap===0)){
      const [u,v]=turned(...still,angle),s=carried(still[0]);
      const dx=end[0]+way[0]*(half+gap)-still[0]-s*u,dy=end[1]+way[1]*(half+gap)-still[1]-s*v;
      for(let i=0;i<body.count;i++){
        const x=shape[3*i]!,y=shape[3*i+1]!,[a,b]=turned(x,y,angle),k=carried(x),w=free(x,y);
        body.setXY(i,x+k*a+w*dx,y+k*b+w*dy);
      }
      body.needsUpdate=true;muscular.geometry.computeVertexNormals();muscular.geometry.computeBoundingSphere();
      lastGap=gap;
    }
    if(turn)lastAngle=angle;
  }};
}
