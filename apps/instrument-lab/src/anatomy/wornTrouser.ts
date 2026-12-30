// One leg of dress trousers on a seated person who keeps still. Where the knee bends, the cloth behind it is shortened and
// folds; the folds fan out to both sides, out of step with each other. Over the kneecap it is drawn tight. Below, it hangs
// from the knee, with a pressed edge in front and slack behind the calf, and buckles a little where it meets the shoe. A
// satin braid covers the outer seam. The cloth is drawn and not solved: how many folds there are, where they lie and how
// deep they are is a tailor's choice, and nothing here enters a contact. Points are in metres, lengths of cloth in millimetres.
import * as T from "three";

type V=T.Vector3;
const {sin,cos,sqrt,exp,max,min,abs,PI}=Math,{smoothstep:step,lerp}=T.MathUtils;
const AROUND=128,ROUND=85,BRAID=11; // vertices round the leg, radius of the middle line at the knee, half the width of the braid

/** Half widths [mm] from the hip (0) past the knee (1) to the hem (2): across the leg, in front, behind. */
const cut:[number,number,number,number][]=[
  [0,106,99,99],[.35,95,92,88],[.7,79,83,80],[.92,69,78,77],[1,69,77,76],[1.1,68.5,75,76],[1.3,65,70,80],[1.6,60,66,80],[2,55,66,74]];
function cloth(t:number,k:1|2|3){
  let i=1;
  while(i<cut.length-1&&cut[i]![0]<t)i++;
  const p=cut[i-1]!,q=cut[i]!;
  return lerp(p[k],q[k],step(t,p[0],q[0]));
}
/** A fold: round on its crest and narrow in its valley, between about -1.4 and 0.8. */
export const fold=(phase:number)=>2.75*sqrt(sin(phase/2)**2+.035)-1.95;

/** `out` points away from the other leg, `up` is the vertical. Another `seed` lays the folds elsewhere.
 * On the inner side, from the thigh to just below the knee, the cloth lies flat: what the player holds between the knees rests there. */
export function wornTrouser(parent:T.Object3D,{hip,knee,ankle,up,out,seed=0}:{hip:V;knee:V;ankle:V;up:V;out:V;seed?:number}){
  const thigh=knee.clone().sub(hip),upper=1000*thigh.length();thigh.normalize();
  const down=ankle.clone().sub(knee),lower=1000*down.length();down.normalize();
  const bend=thigh.angleTo(down),side=thigh.clone().cross(down).normalize(),outer=Math.sign(side.dot(out))||1;
  // The middle line runs along the thigh, rounds the knee and goes down the shank.
  const cutOff=ROUND*Math.tan(bend/2),first=upper-cutOff,arc=ROUND*bend,crook=first+arc/2,whole=first+arc+lower-cutOff;
  const start=hip.clone().addScaledVector(thigh,.001*first),center=start.clone().addScaledVector(side.clone().cross(thigh),.001*ROUND);
  const at=(s:number)=>{
    if(s<=first)return{p:hip.clone().addScaledVector(thigh,.001*s),d:thigh.clone()};
    if(s>=first+arc)return{p:knee.clone().addScaledVector(down,.001*(cutOff+s-first-arc)),d:down.clone()};
    const t=(s-first)/ROUND;
    return{p:start.clone().sub(center).applyAxisAngle(side,t).add(center),d:thigh.clone().applyAxisAngle(side,t)};
  };
  const wool=new T.Color(0x1c292f),level=hip.dot(up);

  /** Where the cloth lies [mm from the middle line], towards the hollow of the knee and across, and how high its fold stands. */
  function drape(s:number,a:number){
    const q=s-crook,w=a>PI?a-2*PI:a,near=sqrt(w*w+.05),front=PI-abs(w); // near is about 0 in the hollow, front 0 over the kneecap
    const t=min(s<crook?s/crook:1+q/(whole-crook),2);
    const wave=sin(.032*q+cos(a+seed)+seed)+.7*sin(.021*q-2*sin(a)+1.7*seed);
    // Folds of the bend, narrower and out of step on one side.
    const phase=2*PI*q*lerp(.88,1,step(w,-.5,.5))/(21+21*near)+.55*wave+PI*step(w,-.4,.4)+seed;
    const deep=1.05*bend*(1-step(near,1.45,2.85))*exp(-((q/(46+52*near))**2));
    let h=6.6*deep*fold(phase);
    // Pushed out beside the hollow, drawn tight over the kneecap.
    h+=bend*exp(-((q/62)**2))*(4.5*step(near,.5,1.4)*(1-step(near,1.6,2.5))-1.6*step(near,2.3,3.1));
    // Shallow folds run from the groin across the top of the thigh.
    h+=3.8*step(-q,85,220)*(.6+.4*sin(.017*q+a+seed))*fold(2*PI*q/96+1.7*w*outer+.6*wave+2.1*seed);
    // Below the knee long folds hang from its sides, down and back.
    const hang=step(q,25,150)*step(front,.2,.85);
    h+=hang*(3.7+1.3*sin(.013*q+seed))*fold(3.1*w+2*PI*q/390+.7*wave+seed);
    // The seam under the braid is stiff and folds less.
    h*=1-.65*exp(-((Math.acos(max(-1,min(1,outer*sin(a))))/.32)**2));
    // The hem rests on the shoe and breaks once, in front; the break runs down to both sides.
    const over=q-(whole-crook-66)-11*front*front;
    h+=(1-step(front,.7,2.1))*(5*exp(-(((over+34)/21)**2))-8*exp(-((over/13)**2)));
    // On the inner side nothing stands out against what the knees hold.
    const held=step(-outer*sin(a),.25,.75)*step(q,-330,-240)*(1-step(q,40,120));
    h=lerp(h,min(h,0)*.35,held);
    // The pressed edge: in front from the hem to the knee and faintly on the thigh, behind on the lower half.
    const sharp=8*step(q,70,230)+3.4*step(-q,100,220);
    h+=sharp*exp(-front/.2)+4.5*step(q,170,330)*exp(-abs(w)/.17);
    const c=cos(a),r=cloth(t,c>0?3:2);
    let x=(r+h)*c;
    // In the hollow thigh and calf press cloth against cloth: neither passes the plane between them.
    const room=ROUND-7+max(0,abs(q)-arc/2)/Math.tan(bend/2)-x;
    if(room<40)x+=room-4*Math.log1p(exp(room/4));
    return{x,y:(cloth(t,1)+h)*sin(a),h};
  }
  const p=new T.Vector3(),ink=new T.Color();
  function point(m:{p:V;d:V},inside:V,x:number,y:number){
    return p.copy(m.p).addScaledVector(inside,.001*x).addScaledVector(side,.001*y);
  }
  const shade=(q:V)=>.14+.86*step(q.dot(up)-level,-.35,-.07);

  // The hem is turned in. Where the coat covers the thigh the rings lie further apart.
  const rings:[number,number][]=[];
  for(let s=0;s<whole;s+=s<.42*first?7:3.1)rings.push([s,1]);
  rings.push([whole-1.2,1],[whole,.985],[whole-1,.955],[whole-26,.93]);
  const xyz:number[]=[],rgb:number[]=[],faces:number[]=[],strip:number[]=[],sheen:number[]=[],band:number[]=[],across=6;
  rings.forEach(([s,part],k)=>{
    const m=at(s),inside=side.clone().cross(m.d);
    for(let j=0;j<AROUND;j++){
      const {x,y,h}=drape(s,2*PI*j/AROUND);
      point(m,inside,part*x,part*y).toArray(xyz,xyz.length);
      ink.copy(wool).multiplyScalar((part<.96?.35:.9+.022*max(-6,min(h,5)))*shade(p)).toArray(rgb,rgb.length);
      if(!k)continue;
      const a=(k-1)*AROUND+j,b=(k-1)*AROUND+(j+1)%AROUND;
      faces.push(a,b,a+AROUND,b,b+AROUND,a+AROUND);
    }
    if(part<1)return;
    for(let j=0;j<=across;j++){
      const v=2*j/across-1,a=outer*PI/2+v*BRAID/cloth(min(s<crook?s/crook:1+(s-crook)/(whole-crook),2),2);
      const {x,y}=drape(s,a<0?a+2*PI:a),lift=.9*(1-v**6);
      point(m,inside,x+lift*cos(a),y+lift*sin(a)).toArray(strip,strip.length);
      ink.set(0x141c20).multiplyScalar(shade(p)).toArray(sheen,sheen.length);
      if(!k||!j)continue;
      const c=k*(across+1)+j,b=c-across-1;
      band.push(b-1,b,c-1,b,c,c-1);
    }
  });
  function mesh(name:string,position:number[],color:number[],index:number[],roughness:number){
    const g=new T.BufferGeometry();
    g.setAttribute("position",new T.Float32BufferAttribute(position,3));
    g.setAttribute("color",new T.Float32BufferAttribute(color,3));
    g.setIndex(index);g.computeVertexNormals();
    const m=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness}));
    m.name=name;m.castShadow=m.receiveShadow=true;parent.add(m);
  }
  mesh("Trouser leg",xyz,rgb,faces,.83);
  mesh("Braid",strip,sheen,band,.62);
}
