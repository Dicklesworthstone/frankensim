// Two lips behind a ring that is pressed against them, cut through the middle: any mouthpiece with a cup, or a mask's
// edge. Inside the ring the lips are free and their edges stand where the caller says; under it they are squeezed
// between metal and teeth; outside they fold round it. Millimetres in the frame of windAnatomy's oralFrame: +x out of
// the mouth, +y up, the median plane at z=0, the kept half at z<0. The caller gives the motion. The tissue drawn round
// the two edges is an illustration of a cushion of constant thickness, not a stress solution.
import * as T from "three";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};
import {quickNormals} from "./softNormals";

const {max,min,sin,exp}=Math;
const {smoothstep:step,lerp}=T.MathUtils;
const bell=(x:number)=>exp(-x*x);
/** The ring's face at x=0: free inside `inside`, bearing up to `outside`. `free` is the half width of the opening. */
export type Ring={inside:number;outside:number;free:number;teeth:number;
  /** Carry the cut face along the cheek for a wide cup. A fan from one
   *  point can cross the outline twice where the skin folds over the rim. */
  longSection?:boolean;
  /** Curved edges, as the solver has them: each closes in on the other by `sag` at the end of the slit, going as `power` of the distance from the middle. No sag: straight edges. */
  sag:number;power:number};
/** Edge of the lips: how far they stand out through the ring and half the slit between them. Lengths in mm. */
export type LipState={out:number;gap:number;drop:number;corners:number};

const HALF=25,WIDE=34,COLS=68,ROWS=84;
const wet=new T.Color(0x9c3440),red=new T.Color(0xc9605c),skin=new T.Color(0xe2a184),pale=new T.Color(0xf0bb9c),deep=new T.Color(0x4a1b23);
const tissue=()=>new T.MeshPhysicalMaterial({vertexColors:true,roughness:.46,side:T.DoubleSide,clearcoat:.22,clearcoatRoughness:.35});

/** How far the skin stands out of the ring's plane at a distance from its axis, mm. */
function face(far:number,ring:Ring,bulge:number){
  if(far<ring.inside)return bulge*(1-(far/ring.inside)**4)-.05;
  if(far<ring.outside)return -.35-.45*bell((far-.5*(ring.inside+ring.outside))/(.36*(ring.outside-ring.inside)));
  const u=far-ring.outside;
  return -.35+4.6*(1-exp(-u/3.1))*(1-.42*step(u,5,18));
}

/** One lip as rings of points round its section, from the teeth over the free edge to the skin. */
function lip(parent:T.Group,up:1|-1,ring:Ring,finish:T.Material){
  const n=(COLS+1)*(ROWS+1),pos=new T.BufferAttribute(new Float32Array(3*n),3).setUsage(T.DynamicDrawUsage),rgb=new Float32Array(3*n),index:number[]=[];
  for(let j=0;j<COLS;j++)for(let k=0;k<ROWS;k++){
    const a=j*(ROWS+1)+k,b=a+1,c=a+ROWS+1,d=c+1;
    if(up>0)index.push(a,b,c,b,d,c);else index.push(a,c,b,b,c,d);
  }
  const g=new T.BufferGeometry();g.setAttribute("position",pos);g.setAttribute("color",new T.BufferAttribute(rgb,3));g.setIndex(index);quickNormals(g);
  const mesh=new T.Mesh(g,finish);mesh.name=up>0?"Upper lip":"Lower lip";mesh.castShadow=mesh.receiveShadow=true;mesh.frustumCulled=false;parent.add(mesh);

  // The cut face: skin, fat, the ring muscle and the wet lining, all carried by the same outline.
  const LAYERS=ring.longSection?[1,.86,.60,.50,0]:[1,.86,.60,.50],m=ROWS+1,cap=new T.BufferAttribute(new Float32Array(3*(LAYERS.length*m+1)),3).setUsage(T.DynamicDrawUsage),tones=new Float32Array(cap.array.length),fan:number[]=[];
  const layer=[new T.Color(0xc77a68),new T.Color(0xf0b98d),new T.Color(0xb64e4b),new T.Color(0x98393c),new T.Color(0x802e37)];
  for(let j=0;j<LAYERS.length;j++)for(let k=0;k<m;k++){
    layer[j]!.toArray(tones,3*(j*m+k));
    if(k===m-1)continue;
    // Both sections face the viewer, though the lower outline runs the other way round.
    const p=j*m+k,[a,b]=up>0?[p,p+1]:[p+1,p];
    if(j<LAYERS.length-1)fan.push(a,b,a+m,b,b+m,a+m);else if(!ring.longSection)fan.push(a,b,LAYERS.length*m);
  }
  layer[3]!.toArray(tones,3*LAYERS.length*m);
  const flat=new T.BufferGeometry();flat.setAttribute("position",cap);flat.setAttribute("color",new T.BufferAttribute(tones,3));
  flat.setAttribute("normal",new T.BufferAttribute(new Float32Array(cap.array.length).map((_,i)=>i%3===2?1:0),3));flat.setIndex(fan);
  const cutFace=new T.Mesh(flat,finish);cutFace.name=mesh.name+", section";cutFace.receiveShadow=true;cutFace.frustumCulled=false;parent.add(cutFace);

  const back=-ring.teeth,tone=new T.Color(),top=30;
  // At the chin and nose the section merges into the rest of the face.
  if(ring.longSection)for(let l=0;l<LAYERS.length;l++)for(let k=0;k<m;k++){
    const end=step(Math.abs(k/ROWS-.5),.33,.5);
    tone.copy(layer[l]!).lerp(new T.Color(0xcc856e),end).toArray(tones,3*(l*m+k));
  }
  const px=new Float64Array(ROWS+1),py=new Float64Array(ROWS+1);
  // Stations along the outline. Fine at the free edge, coarse on the skin.
  const share=Array.from({length:ROWS+1},(_,k)=>k/ROWS);
  const KNOTS=[0,.10,.19,.27,.34,.385,.42,.455,.50,.58,1];
  let painted=false;
  return(q:LipState)=>{
    const {drop,corners}=q;
    for(let j=0;j<=COLS;j++){
      // Past the end of the slit the flesh is shut within half a millimetre.
      const h=WIDE*(j/COLS)**1.12,half=max(0,q.gap-ring.sag*min(1,h/ring.free)**ring.power)*(1-step(h,ring.free,ring.free+.5));
      const outer=step(h,ring.outside,ring.outside+4)*(1-step(h,HALF-4,HALF));   // the corners open outside the ring
      const jaw=up<0?drop:0,slit=half-.02+corners*outer*(up>0?.16:.84);
      const e=q.out*(1-.75*step(h,ring.free,ring.inside))-1.1*step(h,ring.inside-1,ring.outside)-2.6*step(h,ring.outside,HALF)-.020*max(0,h-ring.outside)**2;
      const bulge=1.5+.35*q.out,thick=lerp(1,.72,step(h,ring.inside,HALF));
      const bow=up>0?1.1*bell((h-4.2)/2.6)-.35*bell(h/1.8):.45*bell((h-4.5)/4);
      const knots:[number,number][]=[[back,top],[back-.05,14],[back+.05,7.4+bow],[back+.7,3.9],[e-2.7,1.55+slit],[e-1.35,.42+slit],[e-.45,.02+slit],[e+.25,.10+slit],[e+.95,.95+slit],[NaN,3.1+slit],[NaN,top]];
      const cheek=.0125*max(0,h-12)**2,ridge=up>0?7.5*bell(h/9):3.2*bell(h/16),groove=up>0?0:1.5*bell(h/15);
      const surface=(y:number)=>{
        const far=Math.sqrt(y*y+h*h),flat=face(far,ring,bulge);
        if(far<=ring.outside)return flat-cheek;   // nose and chin begin outside the ring
        const nose=up>0?ridge*step(y,17,27):ridge*bell((y-24)/7)-groove*bell((y-17.5)/2.6);
        return flat+nose*step(far,ring.outside,ring.outside+5)-cheek;
      };
      // The skin where the red of the lip ends, and 3 mm further.
      const y9=knots[9]![1],s9=surface(y9),x9=max(s9,e+1.15),x10=surface(y9+3);
      for(let k=0;k<=ROWS;k++){
        const t=share[k]!;let i=0;while(i<KNOTS.length-2&&KNOTS[i+1]!<t)i++;
        const u=(t-KNOTS[i]!)/(KNOTS[i+1]!-KNOTS[i]!);
        let x:number,y:number;
        if(i<9){
          const at=(n:number):[number,number]=>n===9?[x9,y9]:n===10?[x10,y9+3]:knots[max(0,n)]!;
          const [a,b,c,d]=[at(i-1),at(i),at(i+1),at(i+2)];
          const spline=(p0:number,p1:number,p2:number,p3:number)=>p1+.5*u*(p2-p0+u*(2*p0-5*p1+4*p2-p3+u*(3*(p1-p2)+p3-p0)));
          x=spline(a[0],b[0],c[0],d[0]);y=spline(a[1],b[1],c[1],d[1]);
        }else{
          y=y9+(top-y9)*u;x=surface(y);const join=1-step(u,0,.12);x+=(x9-s9)*join;
        }
        // The lower lip goes down with the jaw; its free edge follows only where the corners have let go.
        const fall=jaw*(step(y,3,16)+(1-step(y,3,16))*outer*.6);
        const id=j*(ROWS+1)+k;
        px[k]=x*lerp(1,thick,.35);py[k]=y;
        pos.setXYZ(id,px[k]!-.31*fall,up*y-fall,-h);
        if(!painted){
          const inside=1-step(t,.26,.40),lipRed=bell((t-.47)/.10)*(1-step(h,17,26)),grooves=.5+.5*sin(h*3.3+1.2*sin(h*1.4+t*9));
          tone.copy(skin).lerp(pale,.5*bell((y-10)/4)).lerp(red,min(1,1.05*lipRed)).lerp(wet,inside).lerp(deep,.55*inside*step(y,4,14)+.10*grooves*lipRed);
          tone.toArray(rgb,3*id);
        }
        if(!j)for(let l=0;l<LAYERS.length;l++){
          const cx=back+3.0,cy=ring.longSection?max(6.6,y):8.4,r=LAYERS[l]!;
          cap.setXYZ(l*m+k,lerp(cx,px[k]!-.31*fall,r),lerp(up*cy-jaw*step(cy,3,16),up*y-fall,r),0);
        }
      }
      if(!j)cap.setXYZ(LAYERS.length*m,back+3,up*8.4-jaw*step(8.4,3,16),0);
    }
    if(!painted){(g.getAttribute("color") as T.BufferAttribute).needsUpdate=true;painted=true;}
    pos.needsUpdate=cap.needsUpdate=true;g.computeVertexNormals();
  };
}

/** Both lips. `corners` is the open area at the two corners of the mouth in mm²; `drop` the fall of the jaw in mm. */
export function rimSeal(parent:T.Group,ring:Ring){
  const finish=tissue(),pair=[lip(parent,1,ring,finish),lip(parent,-1,ring,finish)];
  let last="";
  return(out:number,gap:number,drop:number,area:number)=>{
    const key=[out.toFixed(3),gap.toFixed(3),drop.toFixed(2),area.toFixed(1)].join();
    if(key===last)return false;last=key;
    const state={out,gap:max(0,gap),drop,corners:area/(2000*adult.corner_width_m)};
    for(const f of pair)f(state);
    return true;
  };
}
/** Fall of the jaw at the lips (mm) for its angle (rad). */
export const jawDrop=(angle:number)=>1000*adult.mandible_lever_m*sin(angle);
