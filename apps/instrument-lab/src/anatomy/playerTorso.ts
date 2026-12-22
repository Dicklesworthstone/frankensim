// A kinematic portrait in the same frame as the two arms. The form is
// illustrative. No head or fabric dynamics enter a contact force.
import * as T from "three";
import study from "../../../../data/anatomy/human/study-head.tsv?raw";

const V=T.Vector3;
type Vec=T.Vector3;
const {sin,cos,PI,abs}=Math;
const {smoothstep:step,lerp}=T.MathUtils;

export type Seat={
  left:Vec;right:Vec;up:Vec;
  jaw:Vec;crown:Vec;look:Vec;
  bearing:{point:Vec;normal:Vec};
};
type Shoulders={left:{shoulder:Vec};right:{shoulder:Vec}};

function surface(parent:T.Group,name:string,p:number[],c:number[],faces:number[],roughness:number){
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(p,3));
  g.setAttribute("color",new T.Float32BufferAttribute(c,3));
  g.setIndex(faces);
  g.computeVertexNormals();
  const m=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness,side:T.DoubleSide}));
  m.castShadow=m.receiveShadow=true;
  m.name=name;
  parent.add(m);
  return m;
}

function portrait(parent:T.Group,{jaw,crown,look}:Seat,frame:T.Matrix4){
  // Local left, posterior, superior. Fit the jaw patch, then rotate
  // about that point rather than about the centre of the head.
  const up=crown.clone().normalize(),left=up.clone().cross(look).normalize();
  const back=up.clone().cross(left);
  const rows=study.trimEnd().split("\n");
  const data=(i:number)=>rows[i]!.split("\t");
  const start=rows.findIndex(r=>r.startsWith("vertices\t"))+1;
  const end=start+Number(data(start-1)[1]);
  const p:number[]=[],c:number[]=[],faces:number[]=[];
  const color=new T.Color();
  const chin=new V(.021,-.112,.151);
  const rotation=new T.Matrix4().makeBasis(left,back,up);
  const neckFrame=frame.clone().invert(),point=new V();
  for(let i=start;i<end;i++){
    const [x,y,z,rgb]=data(i);
    const h=Number(z)*.0001;
    point.set(Number(x)*.0001,Number(y)*.0001,h).sub(chin).applyMatrix4(rotation).add(jaw);
    // Bend the lower neck into the collar, leaving the jaw fixed.
    if(h<.166){
      const t=(1-step(h,.108,.166))*step(Number(y),-880,-640);
      point.applyMatrix4(neckFrame);
      const a=Math.atan2(point.x+.026,point.y+.009);
      point.x=lerp(point.x,-.029+.053*sin(a),t);
      point.y=lerp(point.y,.008+.054*cos(a),t);
      point.z=lerp(point.z,.096+(h-.093)*1.53,t);
      point.applyMatrix4(frame);
    }
    point.toArray(p,p.length);
    color.setHex(parseInt(rgb!,16)).toArray(c,c.length);
  }
  for(let i=end+1;i<rows.length;i++){
    const f=data(i);
    faces.push(Number(f[0]),Number(f[1]),Number(f[2]));
  }
  surface(parent,"Portrait",p,c,faces,.59);
}

export function playerTorso(parent:T.Group,seat:Seat){
  const root=new T.Group();
  parent.add(root);
  root.name="Shoulder study";
  // Cut flat panels in the chest frame, in mm. A raised shoulder lifts
  // the outside of the jacket but leaves the collar on the neck.
  const right=seat.right.clone().sub(seat.left).normalize();
  const front=seat.up.clone().cross(right).normalize();
  const up=right.clone().cross(front);
  const origin=seat.left.clone().lerp(seat.right,.5);
  portrait(root,seat,new T.Matrix4().makeBasis(right,front,up).setPosition(origin));
  const p:number[]=[],c:number[]=[],faces:number[]=[],weights:number[]=[];
  const point=new V(),color=new T.Color(),relative=new V();
  const {point:contact,normal}=seat.bearing;
  const n=normal.clone().normalize();
  function vertex(x:number,y:number,z:number,tint:number,shade=1){
    // The rib cage turns under the fixed neck. Draw the material over
    // the raised clavicle up to the tangent at the support footprint.
    const lean=Math.min(0,z)*(.12+.25*(1-step(z,-422,-39)));
    point.copy(origin).addScaledVector(right,.001*(x+lean)).addScaledVector(front,.001*y).addScaledVector(up,.001*z);
    relative.copy(point).sub(contact);
    const d=relative.dot(n),r=relative.addScaledVector(n,-d).length();
    const lift=step(y,0,53)*step(z,-42,43)*(1-step(r,.017,.113));
    const excess=d+.00009+.7*r*r;
    point.addScaledVector(n,-excess*lift-Math.max(0,excess)*(1-lift)*(1-step(r,.057,.11)));
    point.toArray(p,p.length);
    const fade=step(z,-475,-188);
    color.setHex(tint).multiplyScalar(shade*fade).toArray(c,c.length);
    weights.push(Math.sign(x)*step(abs(x),56,163)*step(z,-204,-36)*(1-lift));
  }
  function panel(n:number,m:number,fn:(u:number,v:number)=>void,reverse=false){
    const offset=p.length/3;
    for(let i=0;i<=n;i++)for(let j=0;j<=m;j++){
      fn(i/n,j/m);
      if(!i||!j)continue;
      const d=offset+i*(m+1)+j,a=d-m-2;
      if(reverse)faces.push(a,d,d-1,a,a+1,d);
      else faces.push(a,d-1,d,a,d,a+1);
    }
  }
  const wool=0x192629,satin=0x131c20,linen=0xeee3cc;
  // Half sections from waist to clavicle.
  const cuts=[
    [-690,190,127],[-388,168,109],[-265,166,104],[-181,172,103],[-126,180,106],
    [-64,187,104],[-31,195,103],[19,209,102],[49,206,100],[67,186,97],
    [79,149,90],[97,99,82],[128,76,72]
  ];
  function at(z:number,k:number){
    const i=cuts.findIndex(r=>r[0]!>=z);
    if(i<=0)return cuts[i===0?0:cuts.length-1]![k]!;
    const a=cuts[i-1]!,b=cuts[i]!;
    return lerp(a[k]!,b[k]!, (z-a[0]!)/(b[0]!-a[0]!));
  }
  function fold(x:number,z:number){
    const t=z+x*.33;
    const flank=step(abs(x),57,148);
    const crease=(1-step(z,-180,-45))*step(z,-450,-240);
    return flank*(1.2*sin(t*.037)*sin(x*.04-z*.052)+1.6*sin(z*.066+x*.031)
      +crease*3.4*sin(.06*(t+.0018*x*x)));
  }
  function bib(z:number){return 57*step(z,-221,65)}
  function depth(x:number,z:number){
    return at(z,2)*Math.pow(Math.max(0,1-(abs(x)/at(z,1))**2.4),.47);
  }
  function throat(z:number){return -29*step(z,-40,130)}
  for(const side of [-1,1]){
    panel(92,64,(u,v)=>{
      const z=lerp(-690,127,1-(1-u)**1.6),w=at(z,1),s=bib(z);
      const a=lerp(Math.asin(s/w),PI,v);
      const x=side*w*sin(a),y=cos(a),f=fold(x,z);
      const seam=1-.22*(1-step(abs(x),1,5));
      vertex(throat(z)+x,Math.sign(y)*depth(x,z)+f,z,wool,seam*(.94+.046*f-.1*step(z,-92,46)*step(abs(x),120,185)));
    },side<0);
    // A turned-over satin facing. Pull the notch towards the sleeve.
    panel(102,20,(u,v)=>{
      const z=lerp(-258,105,u);
      const notch=1-.33*step(z,2,23)*(1-step(z,23,27));
      const w=(14+64*step(z,-258,6)-53*step(z,28,105))*notch;
      const x=side*(bib(z)-4+w*v);
      vertex(throat(z)+x,depth(x,z)+4+6*sin(v*PI)+.5*fold(x,z),z,satin,
        .7+.33*sin(PI*v)+.38*step(v,.94,1));
    },side>0);
  }
  // Pleated shirt and collar, the two ends folded down into the lapel.
  panel(48,48,(u,v)=>{
    const z=lerp(-245,110,u),x=(v*2-1)*(bib(z)+1);
    const pleat=step(abs(x),9,13);
    vertex(throat(z)+x,depth(x,z)+1.5+.7*cos(x*.79)*pleat,z,linen,
      (.85+.08*cos(x*.79)*pleat)*(.8+.2*step(abs(x),8,11))*(1-.48*step(z,27,69)));
  });
  for(const z of [-222,-102,-54,-6,42]){
    const coat=z<-200,r=coat?10:5;
    panel(10,24,(u,v)=>{
      const a=2*PI*v,b=(u-.5)*PI,x=r*cos(b)*sin(a)+(coat?6:0);
      const h=z+r*cos(b)*cos(a);
      vertex(throat(z)+x,depth(x,h)+(coat?10:3)+3*sin(b),h,
        !coat&&u>.45&&u<.71?0xa88d5d:0x090e12,.82+.18*sin(b));
    });
  }
  panel(16,84,(u,v)=>{
    const a=lerp(-PI,PI,v),r=lerp(78,63,u);
    vertex(-29+r*sin(a),8+r*cos(a),100+u*42,linen,.65+.3*u);
  });
  for(const s of [-1,1]){
    panel(16,24,(u,v)=>{
      const x=lerp(9+21*u,63-8*u,v);
      const z=lerp(132-7*v,53+53*v,u);
      vertex(throat(z)+s*x,depth(x,z)+5+4*sin(v*PI),z,linen,.93+.07*v);
    },s<0);
    panel(32,28,(u,v)=>{
      const x=12+43*u,z=87+(2*v-1)*(12+16*u);
      vertex(-24+s*x,119+6*sin(PI*u)+cos(4*PI*v)*(5-u*3)-.18*x,z,0x10161b,.8+.3*sin(v*2*PI));
    },s<0);
  }
  panel(18,16,(u,v)=>{
    const x=2*v-1,h=2*u-1;
    vertex(-24+12*x,124+6*(1-x*x)-3*h*h,87+14*h,0x111c21);
  });
  const jacket=surface(root,"Evening coat",p,c,faces,.73);
  const attr=jacket.geometry.getAttribute("position");
  const dl=new V(),dr=new V();
  return (pose?:Shoulders)=>{
    root.visible=!!pose;
    if(!pose)return;
    if(point.subVectors(pose.left.shoulder,seat.left).equals(dl)
      &&point.subVectors(pose.right.shoulder,seat.right).equals(dr))return;
    dl.subVectors(pose.left.shoulder,seat.left);
    dr.subVectors(pose.right.shoulder,seat.right);
    for(let i=0;i<weights.length;i++){
      const w=weights[i]!;
      if(w===0)continue;
      point.fromArray(p,3*i).addScaledVector(w>0?dr:dl,abs(w));
      attr.setXYZ(i,point.x,point.y,point.z);
    }
    attr.needsUpdate=true;
    jacket.geometry.computeVertexNormals();
  };
}
