import type {DataTexture,Group,Mesh,Vector3} from "three";

export function skinMaps():{map:DataTexture;normalMap:DataTexture};

// Joint and contact coordinates in millimetres, Z up. Loads in newtons.
type Ray={
  id:number; d:number; left:boolean; bone:number[];
  joints:number[][]; along:number[]; bend:number[];
  opposed:boolean; shortNail:boolean; nailRoll?:number; slope?:number;
  palmDown?:boolean;
  contour?:{radii:number[]; nail:{jointWidth:number; width:number; length:number; radius:number};
    breadth?:number[]|null};
  active:boolean; pressure:number; indent:number; nailBend:number;
  // The caller projects the pulp onto an oblique support in conform().
  localContact?:boolean;
  nailEdge?:{offset:number[]; normal:number[]; tangent:number[]; radius:number; weight:number;
    relief:(station:number)=>number; bearing?:(across:number,station:number)=>number};
  deep:number; shallow:number; ligament:number;
  support?:(x:number,y:number)=>number;
  pulp?:(x:number,y:number,z:number,volar:number)=>number;
};
export function makeHandView(group:Group,options?:{solidForearm?:boolean;closeSkin?:boolean;fullSleeve?:boolean;softWeb?:boolean;bentElbow?:boolean;sharedNails?:Mesh}):(grip:{
  poses:Ray[];
  conform?:(positions:number[]|Float32Array)=>void;
  arms:{shoulder:Vector3;wrist:Vector3;elbow:Vector3;closeUp?:boolean}[];
},cut:boolean,bonesOnly?:boolean)=>Mesh;
