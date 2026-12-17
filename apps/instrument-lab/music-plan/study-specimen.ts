import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import saxophoneUrl from './parker-saxophone.glb?url';
import violinUrl from './museum-violin.obj?url';
import violinCompressedUrl from './museum-violin.obj.gz?url';

// Smithsonian Open Access, NMAAHC. Download3D asset, not an inferred instrument.
// The scan is a visual specimen: no claim to a complete interior or material map.
export const specimenSource = 'https://3d-api.si.edu/api/v1.0/content/file/search?q=saxophone';
export const violinSource = 'https://muzea.malopolska.pl/en/objects-list/1344';
export type Specimen = { root:T.Group; survey?(fraction:number|null):number; sectionProfile?():Float32Array; dispose():void };
export async function loadViolin():Promise<Specimen> {
  const compressed=typeof DecompressionStream!=='undefined';
  const response=await fetch(compressed?violinCompressedUrl:violinUrl);
  if(!response.ok)throw new Error(`Museum mesh: ${response.status}`);
  const buffer=await response.arrayBuffer(),bytes=new Uint8Array(buffer);
  // A host may transparently decode a gzip response. Check the bytes rather
  // than decompressing twice; older browsers receive the original OBJ.
  const text=bytes[0]===0x1f&&bytes[1]===0x8b
    ?await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
    :new TextDecoder().decode(buffer);
  const positions:number[]=[],indices:number[]=[];
  // The CC0 research mesh has only indexed positions and triangular faces.
  // Preserve every source vertex/triangle; this is not a decimation or a new
  // acoustic specimen. Its source repository already modified the museum mesh.
  for(const line of text.split('\n')) {
    const values=line.trim().split(/\s+/);
    if(values[0]==='v')positions.push(Number(values[1]),Number(values[2]),Number(values[3]));
    else if(values[0]==='f')indices.push(Number(values[1])-1,Number(values[2])-1,Number(values[3])-1);
  }
  if(positions.length!==127968*3||indices.length!==255952*3)throw new Error('Unexpected museum mesh');
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute(positions,3));geometry.setIndex(indices);
  // Right-handed display rotation: source X is the long axis, +Y the front.
  geometry.applyMatrix4(new T.Matrix4().set(0,0,-1,0,1,0,0,0,0,-1,0,0,0,0,0,1));
  geometry.center();geometry.computeVertexNormals();geometry.computeBoundingBox();
  const material=new T.MeshPhysicalMaterial({color:'#7e4825',metalness:.42,roughness:.30,clearcoat:.3,clearcoatRoughness:.3});
  const mesh=new T.Mesh(geometry,material);mesh.castShadow=mesh.receiveShadow=true;
  const root=new T.Group();root.add(mesh);root.scale.setScalar(3.6/(geometry.boundingBox!.max.y-geometry.boundingBox!.min.y));
  root.rotation.z=-.54;root.rotation.y=Math.PI-.18;
  const contours=new T.Group();contours.visible=false;root.add(contours);
  const lineMaterial=new T.LineBasicMaterial({color:'#e1b981',transparent:true,opacity:.72});
  const selectedMaterial=new T.LineBasicMaterial({color:'#fff1c2',transparent:true,opacity:1});
  const p=geometry.getAttribute('position'),index=geometry.getIndex()!;
  const height=geometry.boundingBox!.max.y-geometry.boundingBox!.min.y;
  // Intersect the retained triangles with actual transverse planes. These
  // are surface contours, not a fabricated internal bore or shell thickness.
  function section(fraction:number):{geometry:T.BufferGeometry;width:number} {
    const y=geometry.boundingBox!.min.y+fraction*height,segments:number[]=[];
    let min=Infinity,max=-Infinity;
    for(let f=0;f<index.count;f+=3){
      const ia=index.getX(f),ib=index.getX(f+1),ic=index.getX(f+2),y0=p.getY(ia),y1=p.getY(ib),y2=p.getY(ic);
      if(y<Math.min(y0,y1,y2)||y>=Math.max(y0,y1,y2))continue;
      let hits=0,firstX=0,firstZ=0,lastX=0,lastZ=0;
      for(let edge=0;edge<3;edge++){
        const a=edge===0?ia:edge===1?ib:ic,b=edge===0?ib:edge===1?ic:ia,ya=p.getY(a)-y,yb=p.getY(b)-y;
        if((ya<0&&yb>=0)||(yb<0&&ya>=0)){
          const t=ya/(ya-yb),x=p.getX(a)+t*(p.getX(b)-p.getX(a)),z=p.getZ(a)+t*(p.getZ(b)-p.getZ(a));
          if(hits===0){firstX=x;firstZ=z;}else {lastX=x;lastZ=z;}hits++;
          min=Math.min(min,x);max=Math.max(max,x);
        }
      }
      if(hits===2)segments.push(firstX,y,firstZ,lastX,y,lastZ);
    }
    const result=new T.BufferGeometry();result.setAttribute('position',new T.Float32BufferAttribute(segments,3));
    return {geometry:result,width:Number.isFinite(min)?(max-min)/height:0};
  }
  // Build the static survey only when requested; museum inspection stays cheap.
  let selected:T.LineSegments|null=null,surveyBuilt=false;
  return {root,survey(fraction){
    contours.visible=fraction!==null;material.transparent=fraction!==null;material.opacity=fraction===null?1:.11;material.depthWrite=fraction===null;material.needsUpdate=true;
    if(fraction===null)return 0;
    if(!surveyBuilt){for(let i=1;i<19;i++)contours.add(new T.LineSegments(section(i/19).geometry,lineMaterial));surveyBuilt=true;}
    if(selected){contours.remove(selected);selected.geometry.dispose();}
    const slice=section(fraction);selected=new T.LineSegments(slice.geometry,selectedMaterial);contours.add(selected);return slice.width;
  },sectionProfile(){return selected?.geometry.getAttribute('position').array as Float32Array??new Float32Array();},dispose(){
    contours.traverse(object=>{if(object instanceof T.LineSegments)object.geometry.dispose();});lineMaterial.dispose();selectedMaterial.dispose();
    geometry.dispose();material.dispose();root.clear();
  }};
}
export async function loadSaxophone():Promise<Specimen> {
  const gltf=await new GLTFLoader().loadAsync(saxophoneUrl);
  const root=new T.Group();root.add(gltf.scene);
  const bounds=new T.Box3().setFromObject(gltf.scene),size=bounds.getSize(new T.Vector3()),center=bounds.getCenter(new T.Vector3());
  gltf.scene.position.sub(center);root.scale.setScalar(3.6/Math.max(size.x,size.y,size.z));
  root.rotation.y=-.3;
  root.traverse(object=>{if(object instanceof T.Mesh){object.castShadow=object.receiveShadow=true;}});
  return {root,dispose(){
    const geometries=new Set<T.BufferGeometry>(),materials=new Set<T.Material>(),textures=new Set<T.Texture>();
    root.traverse(object=>{if(object instanceof T.Mesh){geometries.add(object.geometry);for(const material of Array.isArray(object.material)?object.material:[object.material])materials.add(material);}});
    for(const material of materials)for(const value of Object.values(material))if(value instanceof T.Texture)textures.add(value);
    geometries.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());textures.forEach(t=>t.dispose());root.clear();
  }};
}
