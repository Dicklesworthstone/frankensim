import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// Shared scene foundation for the instrument atlas and the resonance exhibit.
// Callers own their model roots and finite render loops. Dispose model roots
// first, then this stage; an idle stage never schedules animation by itself.
export function createStage(host:HTMLElement,label:string) {
  const canvas=document.createElement('canvas');
  const context=canvas.getContext('webgl2',{antialias:true,alpha:true});
  if(!context)throw new Error('WebGL 2 unavailable');
  const renderer=new T.WebGLRenderer({canvas,context,antialias:true,alpha:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;
  renderer.outputColorSpace=T.SRGBColorSpace;renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;
  canvas.setAttribute('aria-label',label);canvas.tabIndex=0;
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(32,1,.05,45);
  camera.position.set(1,2,5);
  const orbit=new OrbitControls(camera,canvas);
  orbit.enableDamping=true;orbit.dampingFactor=.14;orbit.minDistance=1.2;orbit.maxDistance=14;orbit.maxPolarAngle=Math.PI*.9;
  const generator=new T.PMREMGenerator(renderer),room=new RoomEnvironment();
  const environment=generator.fromScene(room,.04);scene.environment=environment.texture;scene.environmentIntensity=.4;room.dispose();generator.dispose();
  scene.add(new T.HemisphereLight('#c8e0d2','#5f4931',2));
  const key=new T.DirectionalLight('#ffe1b2',4);key.position.set(3,7,4);key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.0002;key.shadow.camera.left=-5;key.shadow.camera.right=5;key.shadow.camera.top=5;key.shadow.camera.bottom=-5;scene.add(key);
  const fill=new T.DirectionalLight('#cad5e4',1.6);fill.position.set(-5,2,-3);scene.add(fill);
  const bounce=new T.DirectionalLight('#e5bb92',1.2);bounce.position.set(0,-4,4);scene.add(bounce);
  const rim=new T.SpotLight('#e4c68e',40,15,.8,.8);rim.position.set(2,4,-5);scene.add(rim);
  const floor=new T.Mesh(new T.PlaneGeometry(60,60),new T.ShadowMaterial({color:'#000000',opacity:.28}));
  floor.rotation.x=-Math.PI/2;floor.position.y=-1.9;floor.receiveShadow=true;scene.add(floor);
  host.replaceChildren(canvas);host.dataset.renderer='webgl';
  return {renderer,scene,camera,orbit,canvas,dispose(){
    orbit.dispose();scene.traverse(object=>{if(object instanceof T.Mesh||object instanceof T.LineSegments){object.geometry.dispose();for(const m of Array.isArray(object.material)?object.material:[object.material])m.dispose();}});
    environment.dispose();renderer.dispose();renderer.forceContextLoss();scene.clear();
  }};
}
export type Stage=ReturnType<typeof createStage>;
