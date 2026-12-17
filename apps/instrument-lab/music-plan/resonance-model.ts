import * as T from 'three';
import type { Resonator } from './resonance-physics';

type Surface={mesh:T.Mesh;geometry:T.BufferGeometry;uv:Float32Array;basis:Float32Array;count:number;component:number;normalizer:number};
export function buildResonanceModel(fixture:Resonator) {
  const root=new T.Group(),surfaces:Surface[]=[],materials:T.Material[]=[],scale=3.4/fixture.width;
  const cool=new T.Color('#167e79'),warm=new T.Color('#cf792c'),neutral=new T.Color('#485e44'),color=new T.Color();
  const metal=new T.MeshPhysicalMaterial({color:'#9d8060',metalness:.8,roughness:.24,clearcoat:.35});materials.push(metal);
  function surface(component:number):Surface {
    const uv:number[]=[],indices:number[]=[];
    if(fixture.kind==='membrane'){
      const rings=component<0?48:22,steps=component<0?96:64;uv.push(0,0);
      for(let r=1;r<=rings;r++)for(let a=0;a<steps;a++)uv.push(r/rings*Math.cos(a/steps*2*Math.PI),r/rings*Math.sin(a/steps*2*Math.PI));
      for(let a=0;a<steps;a++)indices.push(0,1+(a+1)%steps,1+a);
      for(let r=1;r<rings;r++)for(let a=0;a<steps;a++){
        const i=1+(r-1)*steps+a,j=1+(r-1)*steps+(a+1)%steps,k=i+steps,l=j+steps;indices.push(i,j,k,j,l,k);
      }
    }else {
      const nx=component<0?110:54,ny=fixture.kind==='plate'?(component<0?72:32):4;
      for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++)uv.push(2*i/nx-1,2*j/ny-1);
      for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){const a=j*(nx+1)+i,b=a+1,c=a+nx+1,d=c+1;indices.push(a,c,b,b,c,d);}
    }
    const count=uv.length/2,positions=new Float32Array(count*3),basis=new Float32Array(count*fixture.modes.length);
    const depth=fixture.kind==='string'?.025:fixture.kind==='air'?.14:fixture.depth*scale;
    for(let i=0;i<count;i++){
      positions[3*i]=uv[2*i]!*1.7;positions[3*i+2]=uv[2*i+1]!*depth/2;
      for(let m=0;m<fixture.modes.length;m++)basis[m*count+i]=fixture.modes[m]!.shape(uv[2*i]!,fixture.kind==='string'||fixture.kind==='air'?0:uv[2*i+1]!);
    }
    const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(positions,3).setUsage(T.DynamicDrawUsage));geometry.setAttribute('color',new T.BufferAttribute(new Float32Array(count*3),3).setUsage(T.DynamicDrawUsage));geometry.setIndex(indices);geometry.computeVertexNormals();
    const material=new T.MeshPhysicalMaterial({vertexColors:true,metalness:fixture.kind==='plate'?.45:.24,roughness:.46,side:T.DoubleSide,clearcoat:.18});materials.push(material);
    const mesh=new T.Mesh(geometry,material);mesh.castShadow=mesh.receiveShadow=component<0;mesh.frustumCulled=false;root.add(mesh);
    const wireMaterial=new T.MeshBasicMaterial({color:'#e4eed6',wireframe:true,transparent:true,opacity:component<0?.055:.065,depthWrite:false});materials.push(wireMaterial);
    mesh.add(new T.Mesh(geometry,wireMaterial));
    let normalizer=1;if(component>=0){normalizer=0;for(let i=0;i<count;i++)normalizer=Math.max(normalizer,Math.abs(basis[component*count+i]!));}
    const result={mesh,geometry,uv:Float32Array.from(uv),basis,count,component,normalizer:normalizer||1};surfaces.push(result);return result;
  }
  const main=surface(-1);for(let i=0;i<6;i++)surface(i);
  const frame=new T.Group();root.add(frame);
  if(fixture.kind==='membrane'){
    const rim=new T.Mesh(new T.TorusGeometry(1.72,.035,12,160),metal);rim.rotation.x=Math.PI/2;rim.position.y=-.025;frame.add(rim);
    const inner=new T.Mesh(new T.TorusGeometry(1.77,.012,8,160),metal);inner.rotation.x=Math.PI/2;inner.position.y=-.075;frame.add(inner);
  }else {
    const depth=fixture.kind==='plate'?fixture.depth*scale:.18;
    for(const z of [-depth/2,depth/2]){const rail=new T.Mesh(new T.BoxGeometry(3.5,.025,.025),metal);rail.position.set(0,-.04,z);frame.add(rail);}
    for(const x of [-1.74,1.74]){const rail=new T.Mesh(new T.BoxGeometry(.025,.025,depth+.025),metal);rail.position.set(x,-.04,0);frame.add(rail);}
  }
  const markerMaterial=new T.MeshBasicMaterial({color:'#fff2cb'});materials.push(markerMaterial);
  const marker=new T.Mesh(new T.TorusGeometry(.065,.007,6,40),markerMaterial);marker.rotation.x=Math.PI/2;root.add(marker);
  const pickupMaterial=new T.MeshBasicMaterial({color:'#8ed6cb'});materials.push(pickupMaterial);
  const pickup=new T.Mesh(new T.SphereGeometry(.018,12,8),pickupMaterial);pickup.position.set(.37*1.7,.035,fixture.kind==='membrane'?.23*1.7:fixture.kind==='plate'?.23*fixture.depth*scale/2:0);root.add(pickup);
  function update(values:Float64Array,solo:number,unfold:boolean,u:number,v:number):number {
    let peak=0;
    const quantityScale=fixture.quantity==='pressure'?.035:fixture.gain*scale;
    for(const item of surfaces){
      const component=item.component;
      item.mesh.visible=unfold?(component>=0&&(solo<0||solo===component)):component<0;
      if(!item.mesh.visible)continue;
      const flower=fixture.kind==='membrane'||fixture.kind==='plate',angle=component/6*2*Math.PI;
      if(unfold&&solo<0){
        item.mesh.position.set(flower?Math.cos(angle)*1.45:(component-2.5)*.08,flower?Math.sin(angle)*.35:(component-2.5)*.38,flower?Math.sin(angle)*1.45:(component-2.5)*.11);
        item.mesh.scale.setScalar(flower?.39:.8);
      }else {item.mesh.position.set(0,0,0);item.mesh.scale.setScalar(1);}
      const positions=item.geometry.getAttribute('position'),colors=item.geometry.getAttribute('color');
      for(let i=0;i<item.count;i++){
        let value=0;
        if(component>=0)value=item.basis[component*item.count+i]!/item.normalizer*.45;
        else for(let m=0;m<fixture.modes.length;m++)value+=values[m]!*item.basis[m*item.count+i]!;
        if(component<0)peak=Math.max(peak,Math.abs(value));
        const y=component>=0?value:value*quantityScale;
        positions.setY(i,y);
        const intensity=Math.tanh(Math.abs(y)*(component>=0?3:3.6));color.copy(neutral).lerp(y>=0?warm:cool,intensity);
        colors.setXYZ(i,color.r,color.g,color.b);
      }
      positions.needsUpdate=colors.needsUpdate=true;item.geometry.computeVertexNormals();
      if(component<0)item.geometry.computeBoundingSphere(); // Picking must follow the deformed response.
    }
    frame.visible=marker.visible=pickup.visible=!unfold;
    marker.position.set(u*1.7,.06,(fixture.kind==='membrane'?v*1.7:fixture.kind==='plate'?v*fixture.depth*scale/2:0));
    return peak;
  }
  return {root,pick:main.mesh,anchors:surfaces.slice(1).map(s=>s.mesh),update,dispose(){
    const geometries=new Set<T.BufferGeometry>();root.traverse(object=>{if(object instanceof T.Mesh)geometries.add(object.geometry);});geometries.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());root.clear();
  }};
}
export type ResonanceModel=ReturnType<typeof buildResonanceModel>;
