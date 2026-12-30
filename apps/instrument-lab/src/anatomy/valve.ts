// Median section of the shared adult holding a flat valve between
// rolled lips. Millimetres. The supplied function samples the moving
// outside wall. The motion is a reconstruction from contact coordinates.
import * as T from "three";
import { MOUTH, Part, chest, dentition, parted } from "../windAnatomy";
import { softNormals } from "./softNormals";
import type { lowerFace } from "./embouchure";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};

const { smoothstep } = T.MathUtils;
const lever = 1000 * adult.mandible_lever_m;
// Place both incisal edges behind the corresponding rolls of tissue.
// Lower incisors normally sit further back. Advance the jaw to meet
// the valve while leaving space behind the teeth for a lowered tip.
const arch = (sign: number) => sign > 0 ? 2.8 : 4.4;
type Surface = (x: number, z?: number) => number;

// Uniformly sampled in the resting section so the fine structure
// travels with the tongue and lips. Cosmetic, never an input to contact.
function fibres() {
  const side=256, pixels=new Uint8Array(side*side*4);
  const wave=(x:number)=>Math.sin(2*Math.PI*x);
  for(let i=0;i<side*side;i++){
    const u=(i%side)/side,v=Math.floor(i/side)/side;
    const bend=v+.03*wave(u+v)+.008*wave(2*u-5*v);
    const weave=wave(27*bend+u)+.72*wave(41*bend-3*u)+.4*wave(79*bend-7*u);
    const fleck=wave(73*u+57*v)*wave(21*u-54*v);
    const fine=.12*weave+.2*fleck+.08*wave(3*u-7*v)*wave(u+2*v);
    const d=Math.min(1,Math.max(0,.61+fine));
    pixels[4*i]=206+49*d;
    pixels[4*i+1]=146+109*d;
    pixels[4*i+2]=152+103*d;
    pixels[4*i+3]=255;
  }
  const grain=new T.DataTexture(pixels,side,side);
  grain.wrapT=grain.wrapS=T.RepeatWrapping;
  grain.generateMipmaps=true;
  grain.magFilter=T.LinearFilter;
  grain.minFilter=T.LinearMipmapLinearFilter;
  grain.needsUpdate=true;
  return grain;
}

function mobile(part: Part, root: T.Group, map: T.DataTexture) {
  const mesh = part.build(root);
  const geometry = mesh.geometry;
  const v = geometry.getAttribute("position") as T.BufferAttribute;
  const rest = v.array.slice();
  const uv=new T.BufferAttribute(new Float32Array(2*v.count),2);
  for(let j=0;j<v.count;j++) {
    const x=v.getX(j),y=v.getY(j),z=v.getZ(j);
    uv.setXY(j,(x+.42*z)/6,(y+.21*z)/6);
  }
  geometry.setAttribute("uv",uv);
  mesh.material=mesh.material.clone();
  mesh.material.map=map;
  mesh.material.roughness=.37;
  v.setUsage(T.DynamicDrawUsage);
  const shade = softNormals(geometry);
  return (warp: (x: number, y: number, z: number) => number, back = (x: number) => x) => {
    for (let i = 0; i < v.count; i++)
      v.setXY(i, back(rest[3*i]!), warp(rest[3*i]!, rest[3*i+1]!, rest[3*i+2]!));
    v.needsUpdate = true;
    shade();
    geometry.computeBoundingSphere();
  };
}

// Section through the orbicularis oris. The mucosal surface folds
// between incisor and valve. The lower attachment follows the mandible.
// The pad flattens at contact, with a round free surface on either side.
function cushion(root: T.Group, sign: number, wall: Surface, map: T.DataTexture) {
  const part = new Part();
  part.section([[-.4,3.2],[.5,1.6],[2.8,.22],[6,.16],[9,.65],[13,2.7],
    [13.7,5.5],[11.9,8.8],[10,15],[5.1,17],[3.9,9],[3.3,5],[1.4,3.9]],
    0xd67b65,-.56,sign<0 ? MOUTH-1 : 13,.18,14,sign<0 ? 8 : 1);
  part.section([[1,2.9],[3.4,1.1],[8,1.4],[11.8,3.2],[11.0,6.8],
    [8.1,10.6],[5.1,8.7],[4.4,5.2]],0xa23c43,-.28,5,.10,12);
  // Cross sections of the circumoral muscle bundles. The fibres run
  // transversely around the mouth, out of the plane of this section.
  for (let i=0; i<7; i++) {
    const x=4.4+.96*i;
    for(let j=0; j<3; j++) {
      const y=2.3+j*1.36+.54*Math.cos(i+2*j)+.22*i;
      part.oval(x+.24*j,y,-.29,.37,.53+.22*Math.sin(i),.19,
        j===1?0xca5250:0xc85e55,-.3);
    }
  }
  part.cord([[.45,2.95,-1.1],[.2,2.7,-.25],[1.6,1.07,-.25],[3.6,.35,-.25],[6.5,.38,-.25],
    [10.1,1.42,-.25],[13.1,3.2,-.25],[13.25,6.7,-.25],[11.7,9,-.25]],.34,0xf79987,36);
  part.cord([[.45,2.95,-1.1],[.2,3,-.15],[3,3.9,-.15],[4.05,7.2,-.15],
    [4.5,11.3,-.15],[4.84,12,-1.2]],.21,0xefab92,30);
  for (const piece of part.pieces) {
    const p = piece.getAttribute("position");
    // The longer lower lip thins from its outside towards the corner.
    for (let i=0; i<p.count; i++) {
      const x=p.getX(i), thin=.035*Math.max(0,-p.getZ(i)-9)**2;
      p.setX(i, x + arch(sign)*smoothstep(p.getY(i),1,6) - (sign<0 ? thin*smoothstep(x,2,13) : 0));
    }
  }
  const warp = mobile(part,root,map);
  return (compression: number, jaw: number, fall = 0) => {
    warp((x,y,z) => {
      const fixed = smoothstep(y,1,8);
      const flat = wall(x,z);
      const contact = Math.max(flat, y + flat - .18 - compression);
      // An open mouth closes again at its far corner.
      const open = fixed + (1-fixed)*Math.max(0,1-(z/MOUTH)**2);
      return sign*(contact*(1-fixed)+y*fixed) + jaw*fixed - fall*open;
    });
  };
}

function tip(root: T.Group, wall: Surface, map: T.DataTexture) {
  const blade = new Part();
  blade.section([[-58,-27],[-56,-9],[-43,-2],[-29,-2],[-14,-6],[-7,-7],
    [-2.4,-6.15],[-.76,-5.92],[.42,-6.27],[.53,-7.1],[-.43,-8.8],[-9,-13],
    [-18,-23],[-39,-32]],0xad4147,-.46,15,.23,23);
  blade.section([[-47,-22],[-44,-8],[-31,-5],[-17,-9],[-10,-11],[-20,-22],[-35,-28]],
    0xcf645b,-.17,4,.13);
  for(let i=0;i<9;i++) {
    const t=i/8;
    blade.cord([[-19-t*5,-21-t*2,.08],[-21-t*12,-15-t*3,.07],
      [-14-t*32,-9.9+.86*Math.sin(4*t)-t*t*4.1,.07]],.16,0xf8a478,14);
  }
  // Carry the mucosa continuously round the apex. Keep the terminal
  // point inside the tongue so no tube end appears during a stroke.
  blade.section([[-49,-3.1],[-40,-1.96],[-30,-2],[-15,-5.9],[-8,-6.88],
    [-3,-6.08],[-1,-5.76],[.12,-5.9],[.54,-6.39],[.24,-7.6],[-.33,-8.4],
    [-.23,-7.03],[-.89,-6.35],[-3,-6.66],[-9,-7.78],[-15,-6.9],[-30,-3.5],[-43,-3.8]],
    0xdd7066,-.16,.65,.085,24);
  for(let i=0;i<72;i++) {
    const x=-2.5-i*.48,y=-6.84+.77*Math.cos(.42*(x+2.7))+4.7*smoothstep(-x,11,32);
    blade.oval(x,y+.09*Math.sin(i*5),-.185,.13,.18+.06*Math.sin(i),.155,0xea8873,.21);
  }
  for(let j=0;j<6;j++){
    const v=j*.27;
    blade.cord([[-26-2*j,-5.4-v,.04],[-16,-7.5-v,.04],[-9,-8.1-v,.04],
      [-5,-7.69-v,.04],[-1.45-.45*j,-6.78-v,.04]],.065,0xda7165,44);
  }
  blade.oval(-1.45,-7.41,-1.34,2.04,1.84,1.32,0xbb5151,.24);
  // The mobile apex narrows between the lower teeth. Recess the
  // posterior and lateral surfaces as they approach the incisor.
  let apex = -Infinity;
  for (const piece of blade.pieces) {
    const p=piece.getAttribute("position");
    for (let i=0; i<p.count; i++) {
      const x=p.getX(i);
      const anterior=smoothstep(x,-21,-1);
      const z=p.getZ(i)*(1-.78*anterior);
      const front=x-anterior*(1.5*smoothstep(-z,.3,2)+.9*smoothstep(-p.getY(i),7,11));
      if(front>=0 && Math.abs(z)<.5)apex=Math.max(apex,p.getY(i));
      p.setXYZ(i,front,p.getY(i),z);
    }
  }
  const warp=mobile(blade,root,map);
  return (clearance:number, lift:number, jaw:number, fall:number) => {
    // The ridge of the tongue lifts to the lower surface at the edge.
    // Its visible footprint spreads with indentation. Keep the root on
    // the floor of the mouth as the tip comes in from below.
    // The mechanical target follows the slowly moving blade. Register
    // the free mucosal surface to the instantaneous skin at the measured
    // clearance. Leave overtravel intact so contact still flattens it.
    const reach=Math.max(lift,-wall(0,0)-clearance-apex-.28*jaw);
    warp((x,y,z)=>{
      const mobile=smoothstep(x,-25,-2)*smoothstep(y,-16,-6.6);
      const lifted=y+reach*mobile+jaw*(1-.72*mobile)*smoothstep(x,-55,-12);
      if(x<=-5)return lifted;
      const edge=-wall(x,z)-clearance-.065*Math.min(4,x*x)-.03*z*z;
      return lifted-Math.max(0,lifted-edge)*smoothstep(x,-5,-1);
    // In an open mouth the tip keeps its solved clearance and draws back from the lip that has come down.
    }, x=>x-1.2*fall*smoothstep(x,-50,-2));
  };
}

function oral(root:T.Group, surface:Surface) {
  const upper = new Part(), lower = new Part();
  upper.section([[-50,17],[-32,22],[0,24],[4,19],[-6,14],[-12,11],[-30,15]],
    0xf1c88e,-.86,18);
  upper.cord([[-44,16,-.46],[-23,13,-.46],[-14,11.35,-.46],[-9,12.5,-.46],
    [-8,13,-1.9]],.59,0xda7765,36);
  // The far cheek wraps around the dental arch. Recess the vestibular
  // folds behind the two rows of crowns. The faint ridge between them
  // follows the occlusal plane. Dimensions and shading are illustrative.
  const cheek=new T.PlaneGeometry(68,42,48,48);
  const inside=cheek.getAttribute("position");
  const tint=new T.BufferAttribute(new Float32Array(inside.count*3),3);
  cheek.setAttribute("color",tint);
  const deep=new T.Color(0x120407), lining=new T.Color(0x4c1816);
  const ridge=new T.Color(0x6e2e21), tone=deep.clone();
  for (let i=0;i<inside.count;i++){
    const x=inside.getX(i)-38, y=inside.getY(i)-1;
    const front=smoothstep(x,-37,-3);
    const middle=Math.exp(-((y/4.3)**2));
    const seam=Math.exp(-(((y-.86*Math.sin(.134*x))/.68)**2));
    const side=33-16*front+2*middle-.34*seam;
    inside.setXYZ(i,x,y,-side);
    tone.copy(deep).lerp(lining,(.18+.56*front)*(.13+.87*middle));
    tone.lerp(ridge,.067*seam);
    tint.setXYZ(i,tone.r,tone.g,tone.b);
  }
  // Approximate indirect lighting deep behind the dental arch.
  const liningMesh=new T.Mesh(cheek,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
  liningMesh.position.x=10+arch(1);
  root.add(liningMesh);
  lower.section([[-53,-30],[-30,-24],[-12,-15],[-7,-20],[-5,-36],[-22,-41]],
    0xe6bc83,-.92,18);
  for(const [part,side] of [[upper,1],[lower,-1]] as const) {
    part.section([[-29,17],[-22,12],[-14,10.7],[-10,11.2],[-7.4,10.1],[-5.6,10.7],
      [-4.2,16],[-3.4,20],[-11,23]].map(([x,y])=>[x!-(side<0?2.2:0),side*y!]),
      0xca635e,-.48,14,.27,10);
  }
  dentition(upper,1);
  dentition(lower,-1);
  upper.build(root).position.x=10+arch(1);
  const hinge=new T.Group();
  hinge.position.set(-lever,18,0);
  lower.build(hinge).position.set(lever+10+arch(-1),-18,0);
  root.add(hinge);
  const tissue=fibres();
  const top=cushion(root,1,surface,tissue), base=cushion(root,-1,surface,tissue);
  const tongue=tip(root,surface,tissue);
  return (row:Float32Array)=>{
    // With the mouth open the lower jaw hangs by as much as the lip has left the tube.
    const {fall}=parted(1000*(row[17]??0)), jaw=lever*Math.sin(row[3]!);
    hinge.rotation.z=row[3]!-Math.asin(fall/lever);
    // The section shows the far wall. Both patches of the paired
    // reservoir move outwards by the same distance.
    liningMesh.position.z=-1000*(row[18]??0);
    top(row[6]!*1000,0);
    base(row[7]!*1000,jaw,fall);
    tongue(row[1]!*1000,row[2]!*1000,jaw-fall,fall);
  };
}

/** The face around the tube, once it is loaded: how it is built, the whole player's head, and the angle between the tube
 *  and the way that head looks [rad]. */
export type Face={build:typeof lowerFace;head:T.Mesh;bow:number};
export function oralValve(parent:T.Group, surface:Surface) {
  const cut = new T.Group();
  parent.add(cut);
  let mouth: ReturnType<typeof oral> | undefined, lungs: ReturnType<typeof chest> | undefined;
  let face: ReturnType<typeof lowerFace> | undefined;
  return (view:string, row?:Float32Array, cage=false, person?:Face)=>{
    cut.visible=view==="mouth";
    if(view==="lips" && row && person) {
      if(!face) {
        // Place the wet margin over the same contact strip as the section.
        // Project both surfaces onto the moving wall at each lateral point.
        const offset=2;
        face=person.build((x,z,opening)=>{
          // Keep the central seal on the valve. A rounded opening at
          // either side has the same area as the rectangular flow port.
          const width=1000*adult.corner_width_m;
          const r=Math.abs(z)-15;
          const part=Math.abs(r)<width/2 ? opening*2/Math.PI*Math.sqrt(1-(2*r/width)**2) : 0;
          return Math.max(surface(x+offset,z),part);
        },.55,.5,person.bow,MOUTH); // both lips are drawn in over the teeth to cushion the blades
        // The recess behind the lips, seen through either open corner.
        const behind=[-24,-18,-12,-6,0,6,12,18,24].map(z=>face!.line(z).add(new T.Vector3(-7,0,0)).multiply(new T.Vector3(1,.5,1)));
        const lining=new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(behind),48,4,16).scale(1,2,1),
          new T.MeshStandardMaterial({color:0x39161b,roughness:.7}));
        face.root.add(lining);
        face.root.position.x=offset;
        parent.add(face.root);
        face.wear(person.head);
      }
      // Compression is displacement relative to the blade surface, in m.
      // Earlier takes have a fixed cheek wall.
      const top=1000*row[6]!, base=1000*row[7]!, {corners,fall}=parted(1000*(row[17]??0));
      face.pose({upper:[top,top],lower:[base,base],jaw:lever*Math.sin(row[3]!),cheek:1000*(row[18]??0),fall},corners);
      person.head.visible=false;
    }
    if (face) face.root.visible=view==="lips" && !!row;
    if(cut.visible && row) {
      mouth??=oral(cut,surface);
      mouth(row);
    }
    if(view==="chest" && row) {
      if(!lungs) {
        lungs=chest(true);
        lungs.root.position.set(0,0,0);
        lungs.root.rotation.z=0;
        parent.add(lungs.root);
      }
      lungs.front.visible=cage;
      lungs.poseMl(row[10]!*1e6,row[11]!*1e6,row[12]!*1000);
    }
    if(lungs) lungs.root.visible=view==="chest";
  };
}
