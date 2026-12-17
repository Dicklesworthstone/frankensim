import * as T from 'three';
import { besselJ0, TRACT, type LessonParams, type LessonState } from './study-physics';

export type ModeModel = {root:T.Group;update(state:LessonState,params:LessonParams):void;dispose():void};
// All fields are the same ideal reference as the equation and 2D curve.
// Displacement is magnified for inspection; colors encode normalized sign.
export function buildModeModel():ModeModel {
  const root=new T.Group(),dynamic=new T.Group(),guides=new T.Group();root.add(dynamic,guides);
  const copper=new T.MeshStandardMaterial({color:'#bd9564',metalness:.65,roughness:.3});
  const ivory=new T.MeshStandardMaterial({color:'#d0d6c7',metalness:.1,roughness:.5});
  const glass=new T.MeshStandardMaterial({color:'#acc8b5',transparent:true,opacity:.075,depthWrite:false,side:T.DoubleSide,roughness:.3});
  const fieldMaterial=new T.MeshStandardMaterial({vertexColors:true,metalness:.18,roughness:.43,side:T.DoubleSide});
  const negative=new T.Color('#458cbd'),neutral=new T.Color('#dad6b6'),positive=new T.Color('#e99057');
  const color=new T.Color();let kind='',vowel='',closed=false,surface:T.Mesh|null=null,baseY:Float32Array|null=null;
  const stations:{mesh:T.Mesh;u:number}[]=[];
  function mesh(g:T.BufferGeometry,m:T.Material,parent:T.Group,x=0,y=0,z=0):T.Mesh{const o=new T.Mesh(g,m);o.position.set(x,y,z);parent.add(o);o.castShadow=true;return o;}
  function rod(a:T.Vector3,b:T.Vector3,r:number):void{const o=mesh(new T.CylinderGeometry(r,r,a.distanceTo(b),16),copper,guides);o.position.copy(a).add(b).multiplyScalar(.5);o.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),b.clone().sub(a).normalize());}
  const shared=new Set<T.Material>([copper,ivory,glass,fieldMaterial]);
  function clearGroup(g:T.Group):void{g.traverse(o=>{if(o instanceof T.Mesh||o instanceof T.Line){o.geometry.dispose();for(const m of Array.isArray(o.material)?o.material:[o.material])if(!shared.has(m))m.dispose();}});g.clear();}
  function rebuild(state:LessonState,params:LessonParams):void{
    clearGroup(dynamic);clearGroup(guides);stations.length=0;surface=null;kind=state.kind;vowel=params.vowel;closed=params.closed;
    if(kind==='membrane'){
      const indices:number[]=[];
      // A polar disk with a nondegenerate center. Seam duplicates are intentional.
      const vertices:number[]=[0,0,0];for(let r=1;r<=36;r++)for(let i=0;i<=128;i++){const a=i/128*Math.PI*2;vertices.push(r/36*Math.cos(a),0,r/36*Math.sin(a));}
      for(let i=0;i<128;i++)indices.push(0,i+2,i+1);
      for(let r=0;r<35;r++)for(let i=0;i<128;i++){const a=1+r*129+i,b=a+129;indices.push(a,a+1,b,a+1,b+1,b);}
      const disk=new T.BufferGeometry();disk.setAttribute('position',new T.Float32BufferAttribute(vertices,3));disk.setAttribute('color',new T.Float32BufferAttribute(new Float32Array(vertices.length),3));disk.setIndex(indices);
      surface=mesh(disk,fieldMaterial,dynamic);
      const rim=mesh(new T.TorusGeometry(1,.022,12,128),copper,guides);rim.rotation.x=Math.PI/2;
      for(const a of [0,Math.PI/2,Math.PI,Math.PI*1.5])rod(new T.Vector3(Math.cos(a),-.12,Math.sin(a)),new T.Vector3(Math.cos(a),-.4,Math.sin(a)),.012);
    }else if(kind==='string'||kind==='bar'){
      const geo=kind==='string'?new T.CylinderGeometry(.014,.014,1,16,96):new T.BoxGeometry(1,.065,.18,96,1,1);
      if(kind==='string')geo.rotateZ(Math.PI/2);
      geo.setAttribute('color',new T.Float32BufferAttribute(new Float32Array(geo.getAttribute('position').count*3),3));
      surface=mesh(geo,fieldMaterial,dynamic);
      for(const x of [-.5,.5]){if(kind==='string')mesh(new T.BoxGeometry(.05,.3,.25),ivory,guides,x,-.15);}
      rod(new T.Vector3(-.5,-.35,0),new T.Vector3(.5,-.35,0),.002);
    }else{
      for(let i=0;i<=64;i++){
        const u=i/64,chart=TRACT[params.vowel],radius=kind==='tract'?chart.diameters[Math.min(9,Math.floor(u*10))]!/chart.length/2:.055;
        const disc=mesh(new T.CircleGeometry(radius,48),new T.MeshStandardMaterial({color:'#d8d4b4',transparent:true,opacity:.55,side:T.DoubleSide,roughness:.45}),dynamic,u-.5);disc.rotation.y=Math.PI/2;stations.push({mesh:disc,u});
      }
      if(kind==='tube'){
        const pipe=mesh(new T.CylinderGeometry(.056,.056,1,64,1,true),glass,guides);pipe.rotation.z=Math.PI/2;
        for(const x of [-.5,.5]){const rim=mesh(new T.TorusGeometry(.057,.003,10,64),copper,guides,x);rim.rotation.y=Math.PI/2;}
        if(params.closed){const cap=mesh(new T.CircleGeometry(.056,64),ivory,guides,-.501);cap.rotation.y=-Math.PI/2;}
      }
    }
    if(surface){const positions=surface.geometry.getAttribute('position');baseY=Float32Array.from({length:positions.count},(_,i)=>positions.getY(i));}
    root.scale.setScalar(kind==='membrane'?1.5:3.7);
  }
  return {root,update(state,params){
    if(kind!==state.kind||vowel!==params.vowel||(kind==='tube'&&closed!==params.closed))rebuild(state,params);
    const phase=Math.cos(params.phase*Math.PI*2),sample=(u:number):number=>state.shape[Math.min(96,Math.round(u*96))]!*phase;
    if(surface){
      const p=surface.geometry.getAttribute('position'),c=surface.geometry.getAttribute('color');
      for(let i=0;i<p.count;i++){
        const x=p.getX(i),z=p.getZ(i),u=kind==='membrane'?Math.min(1,Math.hypot(x,z)):x+.5;
        const value=kind==='membrane'?besselJ0(2.4048255577*u)*phase:sample(u);
        p.setY(i,(baseY?.[i]??0)+value*(kind==='membrane'?.23:.10));
        color.copy(neutral).lerp(value<0?negative:positive,Math.abs(value));c.setXYZ(i,color.r,color.g,color.b);
      }
      p.needsUpdate=c.needsUpdate=true;surface.geometry.computeVertexNormals();surface.geometry.computeBoundingSphere();
    }
    for(const station of stations){const value=sample(station.u),material=station.mesh.material as T.MeshStandardMaterial;material.color.copy(neutral).lerp(value<0?negative:positive,Math.abs(value));material.opacity=.10+.65*Math.abs(value);}
    // Display scales expose the real length/radius change. The teaching
    // displacement remains magnified and normalized, never a strain estimate.
    if(kind==='membrane')root.scale.setScalar(1.5*params.length/.1778);
    else if(kind==='tract')root.scale.setScalar(3.7);
    else root.scale.set(3.7*params.length/.57,3.7,3.7);
  },dispose(){
    clearGroup(dynamic);clearGroup(guides);shared.forEach(m=>m.dispose());root.clear();
  }};
}
