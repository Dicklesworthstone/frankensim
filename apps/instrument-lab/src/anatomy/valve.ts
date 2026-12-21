// Median section of the shared adult holding a flat valve between
// rolled lips. Millimetres. The supplied function samples the moving
// outside wall. The motion is a reconstruction from contact coordinates.
import * as T from "three";
import { Part, chest, dentition } from "../windAnatomy";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};

const { smoothstep } = T.MathUtils;
const lever = 1000 * adult.mandible_lever_m;
// Place both incisal edges behind the corresponding rolls of tissue.
// Lower incisors normally sit further back. Advance the jaw to meet
// the valve while leaving space behind the teeth for a lowered tip.
const arch = (sign: number) => sign > 0 ? 2.8 : 4.4;
type Surface = (x: number) => number;

function mobile(part: Part, root: T.Group) {
  const mesh = part.build(root);
  const geometry = mesh.geometry;
  const v = geometry.getAttribute("position") as T.BufferAttribute;
  const rest = v.array.slice();
  v.setUsage(T.DynamicDrawUsage);
  return (warp: (x: number, y: number, z: number) => number) => {
    for (let i = 0; i < v.count; i++)
      v.setY(i, warp(rest[3*i]!, rest[3*i+1]!, rest[3*i+2]!));
    v.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  };
}

// Section through the orbicularis oris. The mucosal surface folds
// between incisor and valve. The lower attachment follows the mandible.
// The pad flattens at contact, with a round free surface on either side.
function cushion(root: T.Group, sign: number, wall: Surface) {
  const part = new Part();
  part.section([[-.4,3.2],[.5,1.6],[2.8,.22],[6,.16],[9,.65],[13,2.7],
    [13.7,5.5],[11.9,8.8],[10,15],[5.1,17],[3.9,9],[3.3,5],[1.4,3.9]],
    0xd67b65,-.56,13,.18);
  part.section([[1,2.9],[3.4,1.1],[8,1.4],[11.8,3.2],[11.0,6.8],
    [8.1,10.6],[5.1,8.7],[4.4,5.2]],0xa23c43,-.28,5,.10);
  for (let i=0; i<5; i++) {
    const x=5.6+.81*i, y=4.5+.75*Math.cos(i);
    part.oval(x,y,-.3,.47,1.9+.22*i,.31,0xee9f76,-.42);
  }
  part.cord([[.2,2.7,-.25],[1.6,1.07,-.25],[3.6,.35,-.25],[6.5,.38,-.25],
    [10.1,1.42,-.25],[13.1,3.2,-.25],[13.25,6.7,-.25],[11.7,9,-.25]],.34,0xf79987,36);
  part.cord([[.2,3,-.15],[3,3.9,-.15],[4.05,7.2,-.15],[4.5,11.3,-.15]],.21,0xefab92);
  for (const piece of part.pieces) {
    const p = piece.getAttribute("position");
    for (let i=0; i<p.count; i++)
      p.setX(i, p.getX(i) + arch(sign)*smoothstep(p.getY(i),1,6));
  }
  const warp = mobile(part,root);
  return (compression: number, jaw: number) => {
    warp((x,y,z) => {
      const fixed = smoothstep(y,1,8);
      const base = wall(x);
      const edge = Math.max(0,Math.abs(z)-3);
      const flat = base * (1-smoothstep(edge,0,1.5));
      const contact = Math.max(flat, y + flat - .18 - compression);
      return sign*(contact*(1-fixed)+y*fixed) + jaw*fixed;
    });
  };
}

function tip(root: T.Group, wall: Surface) {
  const blade = new Part();
  blade.section([[-58,-27],[-56,-9],[-43,-2],[-29,-2],[-14,-6],[-7,-7],
    [-1,-5.9],[.57,-6.53],[-.43,-8.8],[-9,-13],[-18,-23],[-39,-32]],0xab4148,-.46,15,.23);
  blade.section([[-47,-22],[-44,-8],[-31,-5],[-17,-9],[-10,-11],[-20,-22],[-35,-28]],
    0xcf645b,-.17,4,.13);
  for(let i=0;i<9;i++) {
    const t=i/8;
    blade.cord([[-19-t*5,-21-t*2,.08],[-21-t*12,-15-t*3,.07],
      [-14-t*32,-9.9+.86*Math.sin(4*t)-t*t*4.1,.07]],.16,0xf8a478,14);
  }
  blade.cord([[-50,-5,-.45],[-40,-2,-.45],[-30,-2,-.45],[-16,-5.68,-.45],
    [-9,-6.9,-.45],[-3,-6.17,-.45],[-.34,-5.78,-.45],[.20,-5.81,-.45],[.40,-6.3,-.45]],
    .38,0xf29789,96);
  for(let i=0;i<36;i++) {
    const x=-3-i*1.06,y=-6.6+4.8*smoothstep(-x,10,36);
    blade.oval(x,y+.21*Math.sin(i),-.17,.27,.46,.28,0xeb746b,.36);
  }
  blade.oval(-1.45,-7.41,-1.34,2.04,1.84,1.32,0xbb5151,.24);
  // The mobile apex narrows between the lower teeth. Recess the
  // posterior and lateral surfaces as they approach the incisor.
  for (const piece of blade.pieces) {
    const p=piece.getAttribute("position");
    for (let i=0; i<p.count; i++) {
      const x=p.getX(i);
      const anterior=smoothstep(x,-21,-1);
      const z=p.getZ(i)*(1-.78*anterior);
      p.setXYZ(i,x-anterior*(1.5*smoothstep(-z,.3,2)+.9*smoothstep(-p.getY(i),7,11)),p.getY(i),z);
    }
  }
  const warp=mobile(blade,root);
  return (clearance:number, lift:number, jaw:number) => {
    // The ridge of the tongue lifts to the lower surface at the edge.
    // Its visible footprint spreads with indentation. Keep the root on
    // the floor of the mouth as the tip comes in from below.
    warp((x,y,z)=>{
      const mobile=smoothstep(x,-25,-2)*smoothstep(y,-16,-6.6);
      const lifted=y+lift*mobile+jaw*(1-.72*mobile)*smoothstep(x,-55,-12);
      const edge=-wall(x)-clearance-.065*Math.min(4,x*x)-.03*z*z;
      return lifted-Math.max(0,lifted-edge)*smoothstep(x,-5,-1);
    });
  };
}

function oral(root:T.Group, surface:Surface) {
  const upper = new Part(), lower = new Part();
  upper.section([[-50,17],[-32,22],[0,24],[4,19],[-6,14],[-12,11],[-30,15]],
    0xf1c88e,-.86,18);
  upper.cord([[-44,16,-.46],[-23,13,-.46],[-14,11.35,-.46],[-9,12.5,-.46]],.74,0xda7765,26);
  upper.section([[-66,-30],[-70,21],[-32,30],[-9,18],[-14,-20]],0x592e36,-28,6);
  lower.section([[-53,-30],[-30,-24],[-12,-15],[-7,-20],[-5,-36],[-22,-41]],
    0xe6bc83,-.92,18);
  dentition(upper,1);
  dentition(lower,-1);
  upper.build(root).position.x=10+arch(1);
  const hinge=new T.Group();
  hinge.position.set(-lever,18,0);
  lower.build(hinge).position.set(lever+10+arch(-1),-18,0);
  root.add(hinge);
  const top=cushion(root,1,surface), base=cushion(root,-1,surface), tongue=tip(root,surface);
  return (row:Float32Array)=>{
    const angle=row[3]!, jaw=lever*Math.sin(angle);
    hinge.rotation.z=angle;
    top(row[6]!*1000,0);
    base(row[7]!*1000,jaw);
    tongue(row[1]!*1000,row[2]!*1000,jaw);
  };
}

export function oralValve(parent:T.Group, surface:Surface) {
  const cut = new T.Group();
  parent.add(cut);
  let mouth: ReturnType<typeof oral> | undefined, lungs: ReturnType<typeof chest> | undefined;
  const breathing = new Float32Array(134);
  return (view:string, row?:Float32Array)=>{
    cut.visible=view==="mouth";
    if(cut.visible && row) {
      mouth??=oral(cut,surface);
      mouth(row);
    }
    if(view==="chest" && row) {
      if(!lungs) {
        lungs=chest();
        lungs.root.position.set(0,0,0);
        lungs.root.rotation.z=0;
        parent.add(lungs.root);
      }
      breathing[128]=row[10]!*1e6;
      breathing[129]=row[11]!*1e6;
      breathing[133]=row[12]!*1000;
      lungs.pose(breathing);
    }
    if(lungs) lungs.root.visible=view==="chest";
  };
}
