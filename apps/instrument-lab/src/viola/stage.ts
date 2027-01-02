import * as T from "three";
import {anatomy, type Mount, type Posture} from "../celloAnatomy";
import {seatedHands,type Layer} from "../celloHands";
import {stoppedPath} from "../violinHands";
import {playerTorso,type Seat} from "../anatomy/playerTorso";
import {flex} from "../violinBridge";
import {bowModel} from "../luthier";
import nails from "../../../../data/anatomy/human/fingernails.json" with {type:"json"};
import {carve, fingerboard, mesh, point, type Part} from "./carving";
import {lens} from "./lens";
import {clamp,colors,type Frame,type Setup,type Basis} from "./replay";

const V=T.Vector3;
export type View="body"|"player"|"modes"|"bridge"|"inside"|"strings"|"air"|"spectrum";
export type Look={focus:string;layer:Layer;mode:number;gain:number;wire:boolean;markers:boolean;arrows:boolean};
export const spatial=(view:View)=>!["strings","air","spectrum"].includes(view);
const up=new V(0,1,0),left=new V(-1,0,0);
const seat:Seat={
  left:new V(-.083,-.259,-.171),right:new V(.174,-.515,-.089),up:new V(-.31,0,.951),
  jaw:new V(-.039,-.261,.011),crown:new V(-.40,.25,.9),look:new V(.04,.99,0),
  bearing:{point:new V(.026,-.249,-.046),normal:new V(-.018,.129,1)}
};

// One human skeleton in the instrument frame. The solved phalanges and
// frog are the endpoints. Choose the elbow branch and the free thumb here.
export function mount(setup:Setup):Mount{
  const {section,nut}=fingerboard(setup);
  return {upper:.302,lower:.255,reverse:true,
    arm(wrist,isLeft){
      const reach=T.MathUtils.smoothstep(wrist.x,.27,.52);
      const shoulder=isLeft?seat.left.clone():seat.right.clone().addScaledVector(new V(.105,.059,.071),reach);
      const pole=isLeft?new V(-.47,-1.04,-1.69):new V(.64-.735*reach,.912-reach,-.069+.28*reach);
      // Shoulder girdle protraction is a posture choice. The last part
      // of the reach is shared with the arm's clavicle construction.
      const d=wrist.distanceTo(shoulder);
      if(d>.596)shoulder.lerp(wrist,(d-.596)/d);
      if(d<.205)shoulder.lerp(wrist,(d-.205)/Math.max(.001,d));
      return {shoulder,pole};
    },
    thumb(station,side){
      const y=clamp(nut.y-.991*station,.106,.233);
      const {floor,r,depth}=section(y);
      const high=T.MathUtils.smoothstep(station,.095,.161);
      const a=.66-.39*clamp(side/.016,-1,1)+.68*high;
      const u=Math.sin(a),v=Math.cos(a);
      return {pad:new V(-r*u,y,floor-depth*v),face:new V(u,0,v),rest:new V(1,0,-1.39+.35*high)};
    }
  };
}

function plates(parts:Part[]){
  const aim=new T.Group(),points:T.Vector3[]=[],normals:T.Vector3[]=[],indices:number[]=[];
  const cells=new Set<string>(),probes:number[]=[];
  for(const p of parts)if(/^(top|back)-/.test(p.name)){
    const base=points.length;
    for(const x of p.faces)indices.push(base+x);
    for(const [i,v] of p.vertices.entries()){
      const id=[Math.round(v.x/.026),Math.round(v.y/.026),p.name.split("-")[0]].join("/");
      if(!cells.has(id)){cells.add(id);probes.push(base+i)}
    }
    points.push(...p.vertices);normals.push(...p.normals);
  }
  const geo=new T.BufferGeometry().setFromPoints(points);
  const rgb=new T.BufferAttribute(new Float32Array(points.length*3),3);
  const positions=geo.getAttribute("position");
  geo.setIndex(indices);
  geo.setAttribute("color",rgb);
  const skin=mesh(aim,geo,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,
    polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));
  skin.frustumCulled=false;
  const lines=mesh(aim,geo,new T.MeshBasicMaterial({color:0xe0f3fa,transparent:true,
    opacity:.28,wireframe:true,depthWrite:false}));
  lines.frustumCulled=false;
  const cold=new T.Color("#47ecd8"),hot=new T.Color("#ff8037"),zero=new T.Color("#142139");
  const tint=new T.Color();
  const arrows=new T.InstancedMesh(new T.ConeGeometry(.00155,1,8).rotateX(Math.PI/2),
    new T.MeshBasicMaterial(),probes.length);
  arrows.frustumCulled=false;
  aim.add(arrows);
  const speed=new Float32Array(points.length);
  const place=new T.Object3D();
  function move(basis:Basis,row:Float32Array,opt:Look){
    if(basis.skin.length!==12*points.length)throw Error("Plate order mismatch");
    let peak=0;
    const from=opt.mode<0?0:opt.mode,end=opt.mode<0?12:opt.mode+1;
    for(let i=0;i<points.length;i++){
      let v=0,x=0;
      for(let k=from;k<end;k++){
        const shape=basis.skin[i*12+k]!;
        v+=row[36+k]!*shape;x+=row[24+k]!*shape;
      }
      peak=Math.max(peak,Math.abs(v));
      speed[i]=v;
      const p=points[i]!,n=normals[i]!,u=opt.gain*x;
      positions.setXYZ(i,p.x+u*n.x,p.y+u*n.y,p.z+u*n.z);
      tint.copy(zero).lerp(v<0?cold:hot,Math.tanh(Math.abs(v)/.004));
      rgb.setXYZ(i,tint.r,tint.g,tint.b);
    }
    positions.needsUpdate=rgb.needsUpdate=true;
    lines.visible=opt.wire;
    arrows.visible=opt.arrows;
    if(opt.arrows){
      probes.forEach((k,i)=>{
        const v=speed[k]!,d=.028*Math.tanh(v/.007);
        place.position.fromBufferAttribute(positions,k).addScaledVector(normals[k]!,Math.abs(d)*.5);
        place.quaternion.setFromUnitVectors(new V(0,0,Math.sign(d)||1),normals[k]!);
        place.scale.set(1,1,Math.max(1e-8,Math.abs(d)));
        place.updateMatrix();
        arrows.setMatrixAt(i,place.matrix);
        arrows.setColorAt(i,d<0?cold:hot);
      });
      arrows.instanceMatrix.needsUpdate=true;
      if(arrows.instanceColor)arrows.instanceColor.needsUpdate=true;
    }
    return peak;
  }
  return {group:aim,move};
}

export type Statistics={velocity?:number;strain?:ReturnType<ReturnType<typeof flex>["deform"]>};

export async function stage(canvas:HTMLCanvasElement,label:HTMLElement,setup:Setup,refresh:()=>void){
  const scene=new T.Scene(),root=new T.Group();
  const eye=lens(canvas,label,scene,refresh);
  const body=await carve(setup);
  const holder=mount(setup);
  const stick=new T.Group(),wires=new T.Group(),markers=new T.Group(),artist=new T.Group();
  const bridge=body.parts.find(p=>p.name==="bridge")!;
  const strain=flex(bridge.vertices,bridge.faces);
  const surface=plates(body.parts);
  root.add(body.wood,wires,stick,markers,surface.group,strain.mesh,artist);
  scene.add(root);
  bowModel(stick,.010,body.ebony,body.metal);
  stick.traverse(c=>{
    if(c instanceof T.Mesh&&c.material instanceof T.MeshPhysicalMaterial)c.material.iridescence=0;
  });
  const wiresMat=body.metal.clone();
  wiresMat.metalness=.48;
  const stringShape=new T.CylinderGeometry(1,1,1,14);
  const points=setup.nut.map((nut,i)=>{
    const b=point(setup.bridge[i]!),n=point(nut);
    const wire=Array.from({length:5},()=>mesh(wires,stringShape,wiresMat));
    const dot=new T.Mesh(new T.SphereGeometry(.0033,22,12),new T.MeshBasicMaterial({color:colors[i]}));
    const stop=dot.clone();markers.add(dot,stop);
    const near=b.clone().lerp(n,setup.wires[i]![6]!/setup.wires[i]![0]!);
    dot.position.copy(near);
    return {b,n,wire,dot,stop};
  });
  const contours=nails.digits.map(nail=>{
    const r=nail.jointWidth/2;
    return {radii:[1.05*r,r,.82*r,.71*r],nail};
  });
  let skin:ReturnType<typeof seatedHands>|undefined,coat:ReturnType<typeof playerTorso>|undefined;
  let lastView:View|undefined,lastFocus="",lastGold:boolean|undefined,opened=false,follow=false;
  const scaled=new V(),direction=new V(),anchor=new V();
  function frame(view:View,focus:string){
    eye.size();
    const aspect=eye.aspect,narrow=aspect<1.25;
    let size=Math.max(.488,.781/aspect),turn=narrow?-.56:-1.13;
    let target=new V(0,-.006,.015),ray=new V(.15,-.40,1);
    follow=false;
    if(narrow)size=Math.max(.792,.57/aspect);
    if(view==="player"&&focus==="full"){
      const top=new V(-.28,-.21,.93).normalize();
      const front=new V(.52,.60,.805).projectOnPlane(top).normalize();
      const side=new V().crossVectors(top,front);
      root.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(side,top,front).transpose());
      target.set(.067,-.178,-.027).applyQuaternion(root.quaternion);
      eye.frame(target,new V(0,.01,1),up,Math.max(.947,1.33/aspect));
      return;
    }
    if(view==="body"||view==="player"){
      switch(focus){
        case "belly": size=Math.max(.369,.515/aspect);turn=-1.16;target.set(0,-.105,.025);break;
        case "bow": size=Math.max(.117,.19/aspect);turn=-.26;ray.set(.61,-.67,.88);target.set(0,-.098,.044);break;
        case "neck":size=Math.max(.245,.35/aspect);turn=-.97;target.set(0,.133,.019);break;
        case "scroll":size=Math.max(.122,.17/aspect);turn=-.72;ray.set(-.82,.2,.65);target.set(0,.303,-.02);break;
        case "tail":size=Math.max(.109,.167/aspect);turn=-1.38;ray.set(-.21,-.31,1);target.set(0,-.232,.022);break;
        case "back":ray.set(.07,-.32,-1);turn=1.04;break;
        case "left":size=Math.max(.165,.239/aspect);turn=-.94;ray.set(-.65,.35,.85);follow=true;break;
        case "right":size=Math.max(.176,.25/aspect);turn=-.05;ray.set(.3,-.8,.9);follow=true;break;
      }
    }else if(view==="bridge"){
      turn=0;size=Math.max(.056,.072/aspect);target.set(0,-.123,.032);ray.set(.05,-1,.12);
    }else{
      turn=narrow?-.42:-1.17;
      size=Math.max(narrow?.555:.372,.512/aspect);target.set(0,-.1,-.012);ray.set(.21,-.38,1);
      if(focus==="back")ray.z=-1;
      if(focus==="post"){target.set(.017,-.132,-.016);size=.133;ray.set(.71,-.37,1)}
      if(focus==="bar"){target.set(-.022,-.110,-.004);size=Math.max(.183,.33/aspect)}
    }
    root.rotation.set(0,0,turn);
    target.applyEuler(root.rotation);
    if(view!=="bridge"&&["full","belly","back"].includes(focus))target.y-=narrow?.038:.024;
    eye.frame(target,ray,up,size);
  }

  function musician(pose:Posture,look:Look){
    skin??=seatedHands(artist,contours,{fullSleeve:true,closeSkin:true},seat.up);
    skin(pose,look.layer);
    if(look.focus==="full"){
      coat??=playerTorso(artist,seat);
      coat(pose,look.layer);
    }else coat?.();
    if(follow){
      const hand=look.focus==="left"?pose.left:pose.right;
      anchor.copy(hand.digits[1]!.origin).lerp(hand.digits[2]!.contact,.51).applyQuaternion(root.quaternion);
      anchor.sub(eye.controls.target);
      eye.controls.target.add(anchor);
      eye.camera.position.add(anchor);
    }
  }

  let down:[number,number]|undefined;
  canvas.addEventListener("pointerdown",e=>{down=[e.clientX,e.clientY]});
  canvas.addEventListener("pointerup",e=>{
    if(lastView!=="bridge"||!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return;
    const box=canvas.getBoundingClientRect();
    strain.pick(eye.camera,2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height);
    refresh();
  });
  function draw(view:View,m:Setup,opt:Look,motion:Frame,basis:Basis|undefined,moving:boolean){
    if(eye.occupied())return;
    const stats:Statistics={};
    if(lastView!==view||lastFocus!==opt.focus){
      frame(view,opt.focus);
      lastView=view;lastFocus=opt.focus;
    }
    const cut=view==="inside",bridgeOnly=view==="bridge",mode=view==="modes";
    body.wood.visible=!bridgeOnly&&!mode;
    strain.mesh.visible=bridgeOnly;
    surface.group.visible=mode;
    wires.visible=stick.visible=!(cut||mode||bridgeOnly);
    markers.visible=wires.visible&&opt.markers;
    artist.visible=view==="player";
    if(m.gold!==lastGold||cut!==opened){
      body.material(m.gold);
      body.open(cut);
      if(m.gold)body.material(true);
      opened=cut;
      lastGold=m.gold;
    }
    if(wires.visible){
      const pose=anatomy(motion.gesture,holder);
      stick.quaternion.setFromUnitVectors(left,pose.stick);
      stick.position.copy(pose.frog).addScaledVector(pose.out,-.00048);
      if(artist.visible)musician(pose,opt);
      const px=eye.controls.getDistance()*Math.tan(Math.PI*eye.camera.fov/360)/Math.max(1,canvas.height);
      for(const [i,{b,n,wire,dot,stop}] of points.entries()){
        const path=stoppedPath(n,b,i,pose);
        const radius=Math.max(m.radii[i]!,Math.min(.00055,.98*px));
        wire.forEach((tube,j)=>{
          tube.visible=path.length>j+1;
          if(!tube.visible)return;
          const from=path[j]!,to=path[j+1]!;
          tube.material=m.gold?body.alloy:wiresMat;
          tube.position.lerpVectors(from,to,.5);
          direction.subVectors(to,from);
          tube.scale.set(radius,direction.length(),radius);
          tube.quaternion.setFromUnitVectors(up,direction.normalize());
        });
        const normal=motion.row[6+i]!;
        dot.visible=normal>0;
        if(motion.distance!==undefined)dot.position.lerpVectors(b,n,motion.distance/m.wires[i]![0]!);
        dot.scale.setScalar(clamp(Math.sqrt(normal)*1.2,.59,1.65));
        const length=motion.row[i+2]!;
        stop.visible=length<.9999;
        scaled.lerpVectors(b,n,length);
        stop.position.copy(scaled);
      }
    }
    if(mode&&basis)stats.velocity=surface.move(basis,motion.row,opt);
    if(bridgeOnly&&basis)stats.strain=strain.deform(basis.bridge,12,
      k=>opt.mode<0||opt.mode===k?motion.row[24+k]!:0,opt.gain,opt.wire);
    void eye.draw(moving);
    return stats;
  }
  return {draw,zoom:eye.zoom,resize:()=>{eye.size();lastView=undefined},pin:()=>{strain.pinPeak();refresh()},
    reset:()=>{lastView=undefined;refresh()}};
}
export type Stage=Awaited<ReturnType<typeof stage>>;
