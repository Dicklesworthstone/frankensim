// A free slot in a median section. Local +X is forward, +Y up, in mm.
// The caller places the exit and supplies the resting surface below it.
// All movements are reconstructions of the same SI sample as the sound.
import * as T from 'three';
import { Part, chest, oralFrame } from '../windAnatomy.ts';
import adult from '../../../../data/anatomy/human/airway.json' with {type:'json'};

const {smoothstep,lerp}=T.MathUtils;
export type Slot={exit:number;centre:number;span:number;incline:number;floor:(x:number,lateral:number)=>number};

// A single continuous surface around the lip, with a flat face on
// the median cut. A two-station extrusion spans the full cheek with
// triangles that cut straight across the rounded support. The extra
// stations also let the corners open while the central slot stays put.
function vermilion(tissue:Part){
  const path=new T.CatmullRomCurve3([[-4,6],[-1,3.4],[4,1.8],[9,.72],
    [13,.18],[15.2,.02],[16,0],[16.45,.77],[16.3,2.1],[15.4,3.8],
    [13.2,5.6],[9.7,7.1],[6.4,12],[3.6,16],[-1.2,15.7],[-2.1,10]]
    .map(([x,y])=>new T.Vector3(x,y,0)),true);
  const n=96,steps=32;
  const ring=path.getPoints(n).slice(0,n).map(p=>new T.Vector2(p.x,Math.max(0,p.y)));
  const faces=T.ShapeUtils.triangulateShape(ring,[]);
  const xyz:number[]=[],ix:number[]=[];
  for(let j=0;j<=steps;j++)for(let k=0;k<n;k++){
    const p=ring[k]!,d=j/steps;
    // Round the commissure into the cheek.
    xyz.push(p.x-(p.x-4)*.19*d**4,p.y*(1-.39*d**3),-.53-23.6*d);
    if(j===steps)continue;
    const a=j*n+k,b=j*n+(k+1)%n;
    ix.push(a,a+n,b,b,a+n,b+n);
  }
  const skin=new T.BufferGeometry();
  skin.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
  skin.setIndex(ix);skin.computeVertexNormals();
  tissue.add(skin,0xc75e59);
  for(const j of [0,steps]){
    const face=new T.BufferGeometry();
    face.setAttribute('position',new T.Float32BufferAttribute(xyz.slice(3*j*n,3*(j+1)*n),3));
    const triangles=faces.flat();
    face.setIndex(j?triangles.reverse():triangles);
    face.computeVertexNormals();
    tissue.add(face,0xd87f69);
  }
}

function margin(root:T.Group,side:1|-1){
  const tissue=new Part();
  // Section through the rolled vermilion, orbicularis oris and glands.
  // Parameterise both halves in distance from the centre of the slit.
  vermilion(tissue);
  tissue.section([[-1,5.6],[2,3.9],[8,2.3],[12,1.8],[13.3,3.3],
    [9.3,5.6],[6.4,8.3],[4.4,12],[1.3,10.4]],0xa43a45,-.29,4,.13);
  for(let i=0;i<7;i++){
    const x=1.5+1.32*i;
    tissue.oval(x,7.6-.45*x,-.21,.43,1.85-.073*x,.26,0xec976e,-.55);
  }
  for(let i=0;i<8;i++)
    tissue.oval(3.8+1.04*i,2.68-.145*(i+3),-.43,.49,.36,.27,0xf3ba89);
  tissue.cord([[-3.8,6,-.44],[.2,3.15,-.44],[6,1.54,-.44],[11,.66,-.44],
    [14.8,.26,-.44],[16,.39,-.44],[16.1,1.5,-.44],[15,4.04,-.44],
    [11.1,6.3,-.44],[7.9,8.68,-.44]],.18,0xffa28b,52);
  const mesh=tissue.build(root),g=mesh.geometry;
  const p=g.getAttribute('position') as T.BufferAttribute,rest=p.array.slice();
  p.setUsage(T.DynamicDrawUsage);
  return (slot:Slot,s:Float32Array,drop:number)=>{
    const corner=s[13]!*1e3/(2*adult.corner_width_m);
    const inward=s[side===1?14:15]!*1000;
    const half=(s[2]!+s[14]!+s[15]!)*500;
    const cos=Math.cos(slot.incline),sin=Math.sin(slot.incline);
    for(let i=0;i<p.count;i++){
      const u=rest[3*i]!,v=rest[3*i+1]!,z=rest[3*i+2]!;
      const edge=smoothstep(u,-3,13)*(1-smoothstep(v,3,15));
      const depth=Math.max(0,-z-.53);
      const lateral=smoothstep(depth,slot.span/2,slot.span/2+2);
      const opening=lerp(half-inward,corner*(side>0?.16:.84),lateral);
      const normal=side*(Math.max(0,v)+opening*edge);
      const roll=smoothstep(u,8,15);
      const x=u+(slot.exit-16)*edge-6*smoothstep(depth,4,23)*edge+
        roll*((u-16)*(cos-1)+normal*sin);
      const jaw=side>0?0:-drop;
      let y=lerp(jaw,slot.centre,edge)+normal+roll*((16-u)*sin+normal*(cos-1));
      if(side<0){
        // Roll the cushion over its support. A smooth compression
        // preserves depth ordering of the cut, muscle and mucosa.
        const wall=slot.floor(x,depth);
        y=wall+.03+.48*Math.log1p(Math.exp((y-wall)/.48));
      }
      p.setXYZ(i,x,y,z);
    }
    p.needsUpdate=true;
    g.computeVertexNormals();g.computeBoundingSphere();
  };
}

export function freeBreath(parent:T.Group,head:T.Group){
  parent.add(head);
  let top:ReturnType<typeof margin>|undefined,base:ReturnType<typeof margin>|undefined;
  let mouth:ReturnType<typeof oralFrame>|undefined;
  let thorax:ReturnType<typeof chest>|undefined;
  const breathing=new Float32Array(134);
  return (region:'mouth'|'lips'|'lungs'|undefined,state:Float32Array|undefined,slot:Slot)=>{
    head.visible=region==='mouth'||region==='lips';
    if(thorax)thorax.root.visible=region==='lungs';
    if(!state||!region)return;
    const s=state.subarray(50,66);
    if(region==='lungs'){
      if(!thorax){
        thorax=chest();
        thorax.root.position.set(0,0,0);
        thorax.root.rotation.z=0;
        parent.add(thorax.root);
      }
      breathing[128]=s[10]!*1e6;
      breathing[129]=s[11]!*1e6;
      breathing[133]=s[9]!*1e3;
      thorax.pose(breathing);
      return;
    }
    if(region==='mouth'&&!mouth){
      mouth=oralFrame();
      head.add(mouth.root);
    }
    top??=margin(head,1);
    base??=margin(head,-1);
    const drop=1000*adult.mandible_lever_m*Math.sin(s[5]!);
    if(mouth){
      mouth.root.visible=region==='mouth';
      if(mouth.root.visible){
        mouth.jaw.rotation.z=-s[5]!;
        mouth.blade(s[12]!*1e3/adult.tongue_width_m,drop);
      }
    }
    top(slot,s,drop);base(slot,s,drop);
  };
}
