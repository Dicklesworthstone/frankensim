// The sleeve of a coat on a bent arm that keeps still [mm]. Where cloth is shortened at the inside of a bend it folds, and the
// folds fan out from there to both sides, out of step with each other. The slack hangs below the forearm, and shallow
// folds run round the upper arm from the armhole to the elbow. The cloth is drawn and not solved: how many folds there are,
// where they lie and how deep they are is a tailor's choice, and nothing here enters a contact or a flow.
import * as T from "three";

type V=T.Vector3;
const {sin,cos,sqrt,exp,abs,max,min,PI}=Math,{smoothstep:step,lerp}=T.MathUtils;
const AROUND=144,EVERY=2.3; // vertices round the sleeve, and the distance between two rings [mm]
const HEM=43,TURN=62,HEAD=56; // from the wrist to the cloth, from the elbow to where its curve starts, and the round of the shoulder [mm]

/** Half widths of the smooth sleeve [mm] against the way from the cuff (0) past the elbow (1) to the shoulder (2). */
const girth:[number,number][]=[[0,42],[.18,44.5],[.5,49],[.8,53.5],[1,56],[1.25,58],[1.55,61.5],[1.8,64.5],[2,64]];
function width(t:number){
  let i=1;
  while(i<girth.length-1&&girth[i]![0]<t)i++;
  const [a,p]=girth[i-1]!,[b,q]=girth[i]!;
  return lerp(p,q,step(t,a,b));
}
/** A fold: round on its crest and narrow in its valley, between about -1.4 and 0.8. */
const fold=(phase:number)=>2.75*sqrt(sin(phase/2)**2+.035)-1.95;

/** `span` is the broad side of the wrist, `up` the vertical. Another `seed` lays the folds elsewhere. */
export function wornSleeve(parent:T.Object3D,{wrist,elbow,shoulder,span,up,seed=0}:
  {wrist:V;elbow:V;shoulder:V;span:V;up:V;seed?:number}){
  const fore=elbow.clone().sub(wrist),lower=fore.length();fore.normalize();
  const over=shoulder.clone().sub(elbow),upper=over.length();over.normalize();
  const bend=Math.acos(T.MathUtils.clamp(fore.dot(over),-1,1)),side=fore.clone().cross(over).normalize();
  // The middle line runs along the forearm, rounds the elbow and goes on along the upper arm.
  const first=lower-HEM-TURN,arc=2*TURN*(1-.09*bend*bend),whole=first+arc+upper-TURN,crook=first+arc/2;
  const at=(s:number)=>{
    if(s<=first)return{p:wrist.clone().addScaledVector(fore,HEM+s),d:fore.clone()};
    if(s>=first+arc)return{p:elbow.clone().addScaledVector(over,TURN+s-first-arc),d:over.clone()};
    const t=(s-first)/arc;
    return{p:elbow.clone().addScaledVector(fore,-TURN*(1-t)**2).addScaledVector(over,TURN*t*t),
      d:fore.clone().multiplyScalar(1-t).addScaledVector(over,t).normalize()};
  };
  const halves=fore.clone().add(over).normalize(); // square to the plane that halves the bend
  const xyz:number[]=[],rgb:number[]=[],faces:number[]=[];
  const wool=new T.Color(0x192629),ink=new T.Color(),point=new T.Vector3();
  // The turned edge of the cuff (how far inside, its width and shade), the outside up to the shoulder, and the round over it.
  const edge=[[26,.62,.35],[4,.9,.5],[.8,.965,.75],[0,.99,.95]] as const;
  const rings=Math.round((whole+HEAD*PI/2)/EVERY);
  for(let k=-edge.length;k<=rings;k++){
    const rim=k<0?edge[k+edge.length]!:undefined,run=max(0,k)*EVERY,round=min(max(0,run-whole)/HEAD,PI/2);
    const s=rim?rim[0]:min(run,whole)+HEAD*sin(round);
    const {p,d}=at(s),inside=side.clone().cross(d); // towards the crook of the arm
    if(inside.dot(over)<inside.dot(fore))inside.negate();
    const q=s-crook,base=width(min(s<crook?s/crook:1+q/(whole-crook),2));
    // How far that plane is from the middle line, towards the crook. In the bend itself both lengths are 0 and this is their quotient.
    const slope=abs(inside.dot(halves)),room=slope<1e-6?TURN*cos(bend/2)**2/sin(bend/2):abs(point.copy(p).sub(elbow).dot(halves))/slope;
    // The cuff is as flat as the wrist it goes round.
    const flat=1-step(s,20,150),lay=Math.atan2(span.dot(side),span.dot(inside));
    const hang=up.clone().negate().addScaledVector(d,up.dot(d)),under=Math.atan2(hang.dot(side),hang.dot(inside));
    const slack=hang.length()*(1-step(s,crook-20,crook+90))*step(s,8,120);
    const high=step(s,crook+45,crook+120)*(1-step(s,whole-18,whole+22));
    for(let j=0;j<AROUND;j++){
      const a=2*PI*j/AROUND,w=a>PI?a-2*PI:a,near=sqrt(w*w+.05); // about 0 in the crook, pi at the point of the elbow
      const wave=sin(.043*q+cos(a+seed)+seed)+.7*sin(.029*q-2*sin(a)+1.7*seed);
      // The folds of the bend, narrower and out of step on one side.
      const phase=2*PI*q*lerp(.88,1,step(w,-.5,.5))/(16+15*near)+.55*wave+PI*step(w,-.4,.4)+seed;
      const deep=1.35*bend*(1-step(near,1.35,2.75))*exp(-((q/(34+38*near))**2));
      let r=base+4.4*deep*fold(phase)+.7*wave*step(s,10,60);
      // Cloth is pushed out beside the crook and drawn tight over the point of the elbow.
      r+=5*bend*exp(-((q/46)**2))*(step(near,.5,1.4)*(1-step(near,1.6,2.5))-.45*step(near,2.3,3.1));
      // Folds round the upper arm, deeper on the inside.
      r+=high*(2.3+1.1*cos(a))*(.62+.38*sin(.021*q+a+seed))*fold(2*PI*q/61+a+.5*wave+2.1*seed);
      // Folds of the slack under the forearm.
      const low=max(0,cos(a-under));
      r+=slack*(5.5*low**2+1.1*(.45+low)*fold(2*a+2*PI*q/118+.8*wave+seed));
      r*=lerp(1,1/sqrt((cos(a-lay)/1.13)**2+(sin(a-lay)/.87)**2),flat)*cos(round)*(rim?rim[1]:1);
      // In a sharp bend the cloth of the forearm presses against that of the upper arm. Neither passes the plane between them.
      const x=r*cos(a),free=room-x;
      point.copy(p).addScaledVector(inside,free<30?x+free-3*Math.log1p(exp(free/3)):x).addScaledVector(side,r*sin(a)).toArray(xyz,xyz.length);
      ink.copy(wool).multiplyScalar(rim?rim[2]:.97+.05*deep*fold(phase)).toArray(rgb,rgb.length);
    }
  }
  for(let i=0;i<rings+edge.length;i++)for(let j=0;j<AROUND;j++){
    const a=i*AROUND+j,b=i*AROUND+(j+1)%AROUND;
    faces.push(a,b,a+AROUND,b,b+AROUND,a+AROUND);
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(xyz,3));
  g.setAttribute("color",new T.Float32BufferAttribute(rgb,3));
  g.setIndex(faces);g.computeVertexNormals();
  const cloth=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.8,side:T.DoubleSide}));
  cloth.name="Sleeve";cloth.castShadow=cloth.receiveShadow=true;parent.add(cloth);
  return cloth;
}
