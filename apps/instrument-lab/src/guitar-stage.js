import * as T from "three";
import {makeGuitar,finishes,v} from "./guitar-luthier.js";
import {makeHands} from "./guitar-hands.js";
import {seatedPlayer} from "./anatomy/seated";
import {HALL,instrument,RATE} from "./guitar-engine.js";
import {wristAt} from "./guitar-posture.js";
import {film,sample,stillSamples} from "./recitalRenderer";
import {LineError,program} from "./insist";

const [loadRenderer]=Object.values(import.meta.glob("../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const {PI,cos,sin,exp,min,max}=Math;

// Two high studio windows, the darker floor and the rim strip. A linear
// HDR light probe keeps the gold case legible at every orbit angle.
function lightProbe(){
  const w=768,h=384;
  const pixels=new Uint16Array(w*h*4);
  // Factor the radiance of each softbox into azimuth and elevation.
  // Evaluate the profile once per row and column, including on mobile.
  const band=(n,arc,centre,width)=>Float64Array.from({length:n},(_,i)=>
    exp(-(((((i+.5)/n-.5)*arc-centre)/width)**8)));
  const panel=(x,y,dx,dy)=>{
    const az=band(w,2*PI,x,dx),el=band(h,PI,y,dy);
    return (i,j)=>az[i]*el[j];
  };
  const key=panel(2.8,.32,.13,.69),rim=panel(-.72,.41,.053,.8);
  const ceiling=panel(1.63,1.12,1.75,.12),floor=panel(2,-.75,1.2,.38),rail=panel(1.14,-.33,.32,.45);
  const sky=panel(.32,.4,.38,.49),edge=panel(1.88,.13,.052,.61),window=panel(-2,.2,.6,.71);
  const one=T.DataUtils.toHalfFloat(1);
  for(let j=0;j<h;j++){
    const up=sin(((j+.5)/h-.5)*PI),bounce=.35*max(0,-up),light=.028+.08*max(0,up);
    for(let i=0;i<w;i++){
      const warm=key(i,j)*9+rim(i,j)*4+ceiling(i,j)*3+.52*floor(i,j)+1.2*rail(i,j)+bounce;
      const blue=sky(i,j)*3.6+edge(i,j)*3+window(i,j)*1.8;
      const k=4*(j*w+i);
      pixels[k]=T.DataUtils.toHalfFloat(light+warm+.5*blue);
      pixels[k+1]=T.DataUtils.toHalfFloat(light+warm*.79+.73*blue);
      pixels[k+2]=T.DataUtils.toHalfFloat(light+warm*.53+blue);
      pixels[k+3]=one;
    }
  }
  const env=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;
  env.colorSpace=T.LinearSRGBColorSpace;
  env.needsUpdate=true;
  return env;
}

// The coat and head are a kinematic study. Register the shared portrait
// to the arm roots (mm relative to the saddle) in the stage frame (m).
// The guitar back supplies the support plane, with the head turned
// towards the left hand. Neither enters the force calculation.
function recital(parent,saddle){
  const left={shoulder:v()},right={shoulder:v()},pose={left,right};
  let draw;
  const focus=v();
  return (grip,d)=>{
    if(!grip)return draw?.();
    for(const [i,side] of [left,right].entries()){
      side.shoulder.copy(grip.arms[i].shoulder).multiplyScalar(.001);
      side.shoulder.x+=saddle;
    }
    if(!draw){
      const across=right.shoulder.clone().sub(left.shoulder).normalize();
      const front=v(0,0,1),up=across.clone().cross(front).normalize();
      const mid=left.shoulder.clone().lerp(right.shoulder,.5);
      const offset=(x,y,z)=>v().addScaledVector(across,x).addScaledVector(front,y).addScaledVector(up,z);
      draw=seatedPlayer(parent,{
        left:left.shoulder.clone(),right:right.shoulder.clone(),up,
        jaw:mid.add(offset(-.097,.119,.14)),
        crown:offset(-.15,.43,.89),look:offset(-.53,.76,-.45),
        knees:[offset(-.13,.98,.24),offset(.69,.71,-.19)],
        bearing:{point:v(saddle-.172,-.115,-.103),normal:front}
      });
    }
    // Look through a position change. Sample the same score path
    // around the playhead so a seek gives the same result as playback.
    let x=grip.wrist[0];
    if(!d.manual){
      let sum=0;
      for(let i=-5;i<=5;i++)sum+=(6-Math.abs(i))*wristAt(d.player,d.t+i*RATE*.045)[0];
      x=sum/36;
    }
    draw(pose,focus.set(saddle+.001*x,0,.01));
  };
}

export async function makeStage(canvas,a,report) {
  const scene=new T.Scene();
  scene.environment=lightProbe();
  // The diffuse return comes from a cool ceiling and the timber floor.
  // Keep the long, bright reflections in the probe instead of evaluating
  // a pair of underside directional lights at every fragment in all views.
  scene.environmentIntensity=.29;
  scene.add(new T.HemisphereLight(0xc8e0ff,0xe29862,.61));
  function lamp(rgb,strength,x,y,z){
    const light=new T.DirectionalLight(rgb,strength);
    light.position.set(x,y,z);
    scene.add(light);
    return light;
  }
  const key=lamp(0xffead6,2.30,-1.19,.84,.66);
  key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.55,right:.55,bottom:-.53,top:.53,near:.1,far:3});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias=.00035;key.shadow.bias=-.00005;key.shadow.radius=4;
  lamp(0xffc18b,2.36,.64,.75,-.66);
  // Local soft pools fall off across the soundboard and across the
  // back of the neck. Keep the narrow glints on metal a cooler white.
  for(const [x,y,z,p,c] of [[-.44,.23,.45,.21,0xffeacc],[.34,.31,-.51,.21,0xc1e1ff]]){
    const spot=new T.PointLight(c,p);
    spot.position.set(x,y,z);scene.add(spot);
  }
  const stand=new T.Group();
  scene.add(stand);
  const dress=recital(stand,a.saddle);
  const models=new Map(),palette=finishes();
  function setup(n){
    if(!models.has(n)){
      const plan=instrument(a,n===10?"ten-wood":"wood"),group=new T.Group();
      const guitar=makeGuitar(group,plan,palette),player=makeHands(group,plan);
      models.set(n,{group,guitar,player});
      stand.add(group);
    }
    for(const [count,model] of models)model.group.visible=count===n;
    return models.get(n);
  }
  const backdrop=salon(scene);
  const camera=new T.PerspectiveCamera(27,1,.062,12);
  // All four views share one evaluated hand, string surface and
  // sample. Only the main camera takes orbit and zoom gestures.
  const closeUps=["pads","wrist","nails"];
  const views=new T.ArrayCamera([camera,...closeUps.map(()=>camera.clone())]);
  views.layers.enable(1);views.layers.enable(2);
  for(const c of views.cameras)c.viewport=new T.Vector4();
  // Layer 3 keeps every caster in the parent's shadow pass. Layers 4–7
  // admit fixed guitar parts to individual views after the union cull.
  const fixedLayer=3,clip=new T.Matrix4(),frustum=new T.Frustum();
  views.layers.enable(fixedLayer);
  function frameGuitar(fixed,study){
    if(!study){
      camera.layers.enable(fixedLayer);
      return;
    }
    stand.updateMatrix();
    for(const part of fixed)part.mesh.layers.set(fixedLayer);
    for(let i=0;i<views.cameras.length;i++){
      const c=views.cameras[i];
      if(!c.layers.isEnabled(0))continue; // Palmar study sees anatomy alone.
      const layer=fixedLayer+1+i;
      c.layers.enable(layer);
      clip.multiplyMatrices(c.projectionMatrix,c.matrixWorldInverse).multiply(stand.matrix);
      frustum.setFromProjectionMatrix(clip,c.coordinateSystem,c.reversedDepth);
      for(const part of fixed)if(frustum.intersectsBox(part.box))part.mesh.layers.enable(layer);
    }
  }
  const lens=new T.Quaternion(),rotation=new T.Euler();
  let bearing;
  // Pick a clear sight line when the score freezes on a contact. The
  // guarding fingers can hide the very tip we are trying to inspect.
  // Keep the same orbit and centre when stepping through the release.
  function inspection(grip,touch){
    if(bearing?.touch===touch)return bearing;
    const finger=grip.poses[touch.digit],tip=v(...(finger.nailEdge?.wire??finger.joints[3]));
    const samples=[];
    for(const other of grip.poses){
      if(other.left!==finger.left||other.id===0)continue;
      const joints=other.joints.map(p=>v(...p).sub(tip));
      for(let j=1;j<4;j++)for(let k=1;k<=4;k++){
        const p=joints[j-1].clone().lerp(joints[j],k/4);
        if(other!==finger||p.length()>9)samples.push(p);
      }
    }
    let best=-Infinity;
    const ray=v(),q=new T.Quaternion();
    // Look across the strings from beyond the palm. Run a little
    // way down a string to see under the rounded pad of a bent tip.
    for(const az of [0,.36,-.36,.68,-.68,.92,-.92,1.15,-1.15,1.32,-1.32]){
      for(const step of [.16,.4,.7,.95,1.19,1.36]){
        const el=finger.left?-step:step;
        q.setFromEuler(rotation.set(el,-az,0,"ZXY")).invert();
        ray.set(0,0,1).applyQuaternion(q);
        if(ray.z<.19)continue;
        let gap=14;
        for(const p of samples){
          const along=p.dot(ray);
          if(along>0)gap=min(gap,Math.sqrt(max(0,p.lengthSq()-along*along)));
        }
        const merit=gap-.7*Math.abs(az)-Math.abs(ray.z-.255)*4;
        if(merit>best){
          // A rake across a neighbour can otherwise spin the strings
          // upright. Keep the neck to the right in every close-up.
          const up=ray.clone().cross(v(-1,0,0)).normalize();
          const right=up.clone().cross(ray);
          const orientation=q.setFromRotationMatrix(new T.Matrix4().makeBasis(right,up,ray));
          bearing={touch,tip,orientation:orientation.clone()};
          best=merit;
        }
      }
    }
    return bearing;
  }
  function closeCamera(c,kind,grip,aspect,main){
    c.layers.set(0);
    c.layers.enable(kind==="wrist"?1:2);
    let x,y,z,across,tall,az,el,roll;
    const palm=kind==="wrist"&&latest.palmar;
    const touch=latest.touch;
    const detail=main&&touch&&kind===(touch.digit<5?"pads":"nails");
    if(kind==="pads"){
      x=grip.wrist[0];y=grip.wrist[1]-51;z=12;
      across=.127;tall=.076;az=-.27;el=.27;roll=PI-.08;
    }else if(kind==="nails"){
      x=-grip.wrist[2]*(latest.build==="bridge"&&!latest.manual?.51:1)-19;
      y=grip.wrist[3]+34;z=16;
      across=.122;tall=.068;az=-.48;el=.76;roll=PI+.74;
    }else{
      ({x,y,z}=grip.arms[1].wrist);
      y-=24;
      across=.219;tall=.102;az=.59;el=-.075;roll=PI/2-.11;
    }
    const aim=v(a.saddle+x*.001,y*.001,z*.001).applyQuaternion(stand.quaternion);
    lens.setFromEuler(rotation.set(el,-az,-roll,"ZXY")).invert().premultiply(stand.quaternion);
    let size=max(tall,across/aspect);
    if(palm){
      const {proximal,dorsal}=grip.carpus;
      const forward=proximal.clone().negate(),up=dorsal.clone().negate().cross(forward).normalize();
      lens.setFromRotationMatrix(new T.Matrix4().makeBasis(forward,up,forward.clone().cross(up)))
        .premultiply(stand.quaternion);
      // Keep muscle, exposed tendon and the tunnel together in the
      // small panel. In the large view include the distal insertions.
      if(!main)size=max(.083,.217/aspect);
      // Allow for proximal travel of the belly in a tall window too.
      const centre=main?max(34,181-size*aspect*500):50;
      aim.copy(grip.arms[1].wrist).addScaledVector(proximal,centre).multiplyScalar(.001);
      aim.x+=a.saddle;
      aim.applyQuaternion(stand.quaternion);
      c.layers.set(1);
    }else if(detail){
      // The enlarged camera can look between the neighbours. Leave
      // the lower inset wide enough to see the rest of the grip.
      const {orientation,tip}=inspection(grip,touch);
      lens.copy(orientation).premultiply(stand.quaternion);
      aim.copy(tip).multiplyScalar(.001);
      aim.x+=a.saddle;
      aim.applyQuaternion(stand.quaternion);
      size=max(.034,.060/aspect);
    }else if(kind!=="wrist"){
      // Reserve room for the nails and the caption. Keep a steady
      // window through small strokes, but allow an extended thumb
      // or a wide grip to displace the framing when necessary.
      const u=v(1,0,0).applyQuaternion(lens),w=v(0,1,0).applyQuaternion(lens);
      let x0=1,x1=-1,y0=1,y1=-1;
      const first=kind==="pads"?1:5;
      for(let j=first;j<first+4;j++){
        const p=v(...grip.poses[j].joints[3]).multiplyScalar(.001);
        p.x+=a.saddle;p.applyQuaternion(stand.quaternion).sub(aim);
        const k=1.2/(1.2-p.dot(v(0,0,1).applyQuaternion(lens)));
        const x=k*p.dot(u),y=k*p.dot(w);
        x0=min(x0,x);x1=max(x1,x);y0=min(y0,y);y1=max(y1,y);
      }
      size=max(size,(x1-x0+.028)/aspect,(y1-y0+.025)/.76);
      const dx=size*aspect*.5-.014;
      aim.addScaledVector(u,max(x1-dx,0)+min(x0+dx,0))
        .addScaledVector(w,max(y1+.012-size*.47,0)+min(y0-.013+size*.29,0));
    }
    if(main){
      aim.add(pan);
      lens.multiply(new T.Quaternion().setFromEuler(rotation.set(-pitch,yaw,0,"YXZ")));
      pixel=size/main;
    }
    c.aspect=aspect;
    c.position.set(0,0,1.2).applyQuaternion(lens).add(aim);
    c.quaternion.copy(lens);
    c.fov=360/PI*Math.atan(size/(main?zoom:1)/2.4);
    c.updateProjectionMatrix();c.updateMatrixWorld();
  }
  function layoutViews(grip,w,h,upper){
    // Native WebGPU addresses logical pixels from the top. WebGL
    // addresses physical pixels from the bottom of the drawing buffer.
    const ratio=device?1:renderer.getPixelRatio();
    const H=Math.floor(h*ratio),W=Math.floor(w*ratio),top=Math.floor(upper*ratio);
    camera.viewport.set(0,device?0:H-top,W,top);
    for(const [i,key] of closeUps.entries()){
      const c=views.cameras[i+1],u=Math.floor(i*W/3),end=Math.floor((i+1)*W/3);
      c.viewport.set(u,device?top:0,end-u,H-top);
      closeCamera(c,key,grip,(end-u)/(H-top),0);
    }
    // Keep the parent frustum wide enough to include both hands
    // when the main camera is looking at only one fingertip.
    views.position.set(0,0,1.5);views.fov=76;views.aspect=1;
    views.updateProjectionMatrix();views.updateMatrixWorld();
  }
  const target=v(0,0,0);
  // Perspective fit in the starting orbit. Include peg buttons, back
  // and heel, so varying the tilt on a phone never crops a bout.
  const envelope=[];
  for(const [x,y] of a.outline)for(const z of [-.103,.013])envelope.push(v(x,y,z));
  const ends=new Map();
  for(const n of [6,10]){
    const end=envelope.slice(),reach=n===10?.528:.461,w=n===10?.07:.055;
    for(const x of [-reach,-.34])for(const y of [-w,w]){
      end.push(v(x,y,n===10?-.081:-.06),v(x,y,.003));
    }
    ends.set(n,end);
  }
  const corner=v();
  function fit(aim,distance){
    let projected=0;
    for(let pass=0;pass<3;pass++){
      let x0=8,x1=-8,y0=8,y1=-8;
      for(const point of ends.get(latest.card.wires.length)){
        corner.copy(point).applyQuaternion(stand.quaternion).sub(aim);
        const ratio=distance/(distance-corner.z),x=corner.x*ratio,y=corner.y*ratio;
        x0=min(x0,x);x1=max(x1,x);y0=min(y0,y);y1=max(y1,y);
      }
      aim.x+=(x0+x1)*.5;aim.y+=(y0+y1)*.5;
      projected=max((x1-x0)/camera.aspect*1.06,(y1-y0)*1.12);
    }
    return projected;
  }
  let yaw,pitch,basePitch,baseYaw,tilt,span,vertical,zoom=1,framing;
  let renderer,latest,pending=false,running=false,settle=0,width=0,height=0,device;
  let delayed=0,lastFrame=0;
  let lost=false,pixel=0;
  const pan=v(0,0,0);
  // A page view change supplies its new pose on the next render. Drawing
  // the old pose here would put Anatomy insets under the Full controls.
  function reframe(name) {
    clearTimeout(settle);
    framing=name;zoom=1;pan.set(0,0,0);
    const pose={
      anatomy:[.019,.028,.01,1.109,.427,-.095,.115,PI-.085],
      recital:[.02,-.136,-.138,1.36,1.08,.015,-.08,PI-.45],
      full:[.044,.056,-.024,1.06,.54,-.17,.22,PI-.246],
      neck:[-.176,0,0,.623,.223,-.1,.39,PI-.11],
      body:[.249,0,-.016,.628,.462,-.06,.32,PI-.16],
      hands:[.057,0,.022,.81,.37,-.02,.2,PI-.17],
      left:[-.205,.03,.03,.218,.154,-.42,.34,PI-.23],
      thumb:[-.222,.026,-.026,.225,.151,-.73,PI-.265,-.13],
      right:[.205,-.019,.032,.238,.16,-1.10,.99,PI+.12],
      edge:[.217,0,.042,.19,.116,1.31,.09,1.48],
      head:[-.394,0,-.02,.235,.154,.29,.055,PI-.08],
      machines:[-.394,.04,-.031,.218,.106,.055,1.42,-.21],
      heel:[-.033,0,-.041,.218,.155,-.37,1.98,-.12],
      back:[.237,0,-.068,.656,.446,.16,PI-.25,.125],
      soundhole:[.15,0,.001,.201,.154,-.049,.061,PI-.063],
      saddle:[.328,0,.006,.232,.138,.17,-.52,1.55],
      plate:[.244,0,0,.609,.462,0,0,0],
      inside:[.244,0,-.052,.612,.446,-.26,-.59,PI+.08],
      modes:[.244,0,0,.618,.46,-.08,-.27,.06],
      air:[.158,0,.001,.306,.255,.02,-.59,.11]
    }[name];
    target.set(...pose.slice(0,3));
    [span,vertical,baseYaw,basePitch,tilt]=pose.slice(3);
    yaw=pitch=0;
  }
  function home(){reframe(framing);draw();}
  function layout(grip){
    // The canvas fills #window. Re-reading its layout after updating
    // the score and force labels would force a synchronous reflow on
    // every note. Resizes and renderer changes invalidate this pair.
    const w=width||canvas.clientWidth,h=height||canvas.clientHeight;
    if(!w||!h)return false;
    if(width!==w||height!==h){
      width=w;height=h;
      const scale=min(2.6,max(2,window.devicePixelRatio),Math.sqrt(2600000/(w*h)));
      renderer.setDrawingBufferSize(w,h,scale);
      if(device){
        const density=min(scale,window.devicePixelRatio);
        studio.width=Math.round(w*density);
        studio.height=Math.round(h*density);
      }
    }
    const upper=latest.study?Math.round(h*.64):h;
    camera.layers.set(0);
    camera.aspect=w/upper;
    if(framing==="head"||framing==="machines"){
      const ten=latest.card.wires.length===10;
      target.x=ten?-.426:-.394;
      target.z=(ten?-.031:-.02)-(framing==="machines"?.011:0);
      if(framing==="machines")target.y=ten?.05:.035;
      span=framing==="machines"?(ten?.25:.177):(ten?.28:.211);
      if(framing==="head")vertical=ten?.154:.124;
    }
    const compact=framing==="full"?T.MathUtils.smoothstep(1.9-camera.aspect,0,.72):0;
    if(grip&&framing==="left"){
      target.x=a.saddle+grip.wrist[0]*.001;
      target.y=grip.wrist[1]*.001-.024;
    }
    if(grip&&framing==="thumb")target.x=a.saddle+grip.poses[0].target[0]*.001;
    if(grip&&(framing==="right"||framing==="edge")){
      target.x=a.saddle-grip.wrist[2]*(latest.build==="bridge"&&!latest.manual?.00051:.001);
      target.y=grip.wrist[3]*.0005;
      if(grip.palm){
        const {origin,u}=grip.palm;
        target.x+=u*(a.saddle+origin[0]*.001-target.x);
        target.y+=u*(origin[1]*.001-target.y);
      }
    }
    stand.rotation.set(basePitch,-baseYaw,-tilt+.37*compact,"ZXY");
    if(latest.study){
      camera.layers.enable(1);
      layoutViews(grip,w,h,upper);
      if(latest.enlarged){
        closeCamera(camera,latest.enlarged,grip,camera.aspect,upper);
        return true;
      }
    }
    camera.up.set(0,1,0);
    const aim=target.clone();
    // A fixed choice can be followed through a fast shift. Keep the
    // overview steady when the automatic choice changes between notes.
    if(grip&&latest.focus&&zoom>1){
      pad.fromArray(grip.poses[latest.digit].joints[3]).multiplyScalar(.001);
      pad.x+=a.saddle;
      aim.lerp(pad,T.MathUtils.smoothstep(zoom,1,2.15));
    }
    aim.applyQuaternion(stand.quaternion);
    const distance=1.2;
    const size=framing==="full"||latest.study?fit(aim,distance):max(span/camera.aspect,vertical);
    pixel=size/upper;
    aim.add(pan);
    camera.fov=360/PI*Math.atan(size/(zoom*2*distance));
    camera.position.set(sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch)).multiplyScalar(distance).add(aim);
    camera.lookAt(aim);
    camera.updateProjectionMatrix();camera.updateMatrixWorld();
    return true;
  }
  const name=document.querySelector("#renderer");
  const ring=document.querySelector("#fingertip"),angles=document.querySelector("#angles");
  const routes=document.querySelector("#routes");
  const leaders=[...routes.querySelectorAll("g")];
  function identifyWrist(grip,d){
    routes.hidden=!d.study||d.enlarged!=="wrist"||!d.names;
    if(routes.hidden)return;
    const top=Math.round(height*.64);
    // Stay with the last plucking digit between attacks. A stopped
    // score or slow replay can select one voice inside a chord.
    let digit=2,last=-1;
    for(const e of d.hands){
      if(e&&e[0]>last&&e[0]<=d.t&&!e[7]&&e[6]>=0&&e[6]<5){
        digit=e[6];last=e[0];
      }
    }
    if(d.touch?.digit>=5)digit=d.touch.digit-5;
    const sites=grip.carpus.landmarks(d.palmar,digit);
    const tendon=leaders[1].lastElementChild;
    const {load,travel}=grip.carpus.slips[digit];
    const name=width>600?["Thumb","Index","Middle","Ring","Little"][digit]+" tendon · ":"pimac"[digit]+" ";
    const gap=width>490?" · ":" ";
    const text=d.palmar?name+load.toFixed(2)+" N"+gap+travel.toFixed(1)+" mm":"Tendon";
    leaders[1].classList.toggle("long",d.palmar&&(d.deepLayer||digit===0));
    const band=leaders[2].lastElementChild;
    const label=d.palmar?(width>720?"Transverse carpal ligament":"Ligament"):"Retinaculum";
    if(band.textContent!==label)band.textContent=label;
    if(tendon.textContent!==text)tendon.textContent=text;
    for(const [i,p] of sites.entries()){
      const g=leaders[i],[line,dot,label]=g.children;
      p.multiplyScalar(.001);
      p.x+=a.saddle;
      p.applyQuaternion(stand.quaternion).project(camera);
      const outside=Math.max(Math.abs(p.x),Math.abs(p.y),Math.abs(p.z))>1;
      g.style.display=outside?"none":"";
      if(outside)continue;
      const x=width*(1+p.x)/2,y=top*(1-p.y)/2;
      const u=width*[.12,.445,.805][i],v=top*(d.palmar?min(.81,1-53/top):max(.23,53/top));
      dot.setAttribute("cx",x);dot.setAttribute("cy",y);
      line.setAttribute("x1",x);line.setAttribute("y1",y);
      line.setAttribute("x2",u);line.setAttribute("y2",v);
      label.setAttribute("x",u);label.setAttribute("y",v+4);
    }
  }
  const pad=new T.Vector3(),proximal=new T.Vector3(),distal=new T.Vector3();
  function mark(grip,d){
    identifyWrist(grip,d);
    angles.hidden=!d.cut||d.study;
    if(!angles.hidden){
      const pose=grip.poses[d.digit],bones=pose.joints;
      // Include deflection under load. The thumb's first link is its
      // metacarpal, so these joints have different anatomical names.
      const bend=j=>{
        pad.fromArray(bones[j]);
        proximal.copy(pad).sub(distal.fromArray(bones[j-1]));
        distal.fromArray(bones[j+1]).sub(pad);
        return Math.round(proximal.angleTo(distal)*180/PI)+"°";
      };
      const text=(pose.d?"PIP ":"MCP ")+bend(1)+(pose.d?"  ·  DIP ":"  ·  IP ")+bend(2);
      if(angles.textContent!==text)angles.textContent=text;
    }
    const stroke=d.study?d.touch:null;
    ring.hidden=!d.focus&&!stroke;
    if(ring.hidden)return;
    const pose=grip.poses[stroke?.digit??d.digit];
    const panel=stroke?(stroke.digit<5?1:3):0;
    const inset=panel&&closeUps[panel-1]!==d.enlarged;
    const wire=pose.nailEdge?.wire;
    pad.fromArray(stroke?.load&&wire?wire:pose.joints[3]).multiplyScalar(.001);
    pad.x+=a.saddle;
    pad.applyQuaternion(stand.quaternion).project(inset?views.cameras[panel]:camera);
    if(Math.max(Math.abs(pad.x),Math.abs(pad.y),Math.abs(pad.z))>1){
      ring.hidden=true;return;
    }
    const x=(1+pad.x)/2,y=(1-pad.y)/2;
    const top=d.study?Math.round(height*.64)/height:1;
    ring.style.left=100*(inset?(panel-1+x)/3:x)+"%";
    ring.style.top=100*(inset?top+(1-top)*y:top*y)+"%";
    ring.classList.toggle("loaded",stroke?stroke.load>0:pose.pressure>0);
    ring.classList.toggle("inset",!!inset);
  }
  // A canvas can only host one kind of context. Keep the original WebGL
  // canvas drawing while FrankenThreeD loads, and reuse both on later swaps.
  const glShadow=key.shadow,gpuShadow=glShadow.clone();
  let gl,gpu,studio,present,loading=false,returning=false,prepareGL=true,multiple;
  let canGPU=!!(loadRenderer&&navigator.gpu?.requestAdapter);
  function describe(){
    const active=canvas.dataset.renderer,other=device?"WebGL 2":"FrankenThreeD · WebGPU";
    const busy=loading||device&&studio!==canvas?"Loading FrankenThreeD…":returning?"Switching to WebGL 2…":
      !device&&lost?"Restoring WebGL 2…":"";
    name.disabled=!!busy||(device?!gl||lost:!canGPU);
    name.textContent=busy||active;
    name.title=busy||active+" · "+(name.disabled?other+" unavailable":"Switch to "+other);
    name.setAttribute("aria-label",name.title);
  }
  function configure(next){
    renderer=next;
    device=next!==gl;
    width=height=delayed=lastFrame=0;
    // Native camera capture changes the clip convention on the parent and
    // its children. Restore it before layout projects the first overlay.
    key.shadow=device?gpuShadow:glShadow;
    for(const c of [views,...views.cameras,key.shadow.camera]){
      c.coordinateSystem=renderer.coordinateSystem;
      c.updateProjectionMatrix();
    }
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
  }
  function activate(next){
    configure(next);
    if((device?studio:next.domElement)===canvas)attach();
    describe();
    draw();
  }
  function webgl(){
    gl=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:"high-performance"});
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=1.14;
    canvas.addEventListener("webglcontextlost",event=>{
      event.preventDefault();lost=true;
      describe();
    });
    canvas.addEventListener("webglcontextrestored",()=>{
      lost=false;prepareGL=true;
      if(device)describe();else activate(gl);
    });
    canvas.dataset.renderer="WebGL 2 · Fast";
    activate(gl);
  }
  function attach(){
    // Screen-plane motion in metres. Use the same units for a pinch,
    // a drag and a wheel turn, even between queued renderer frames.
    const shift=(x,y)=>pan.add(v(x*pixel,-y*pixel,0).applyQuaternion(camera.quaternion));
    function adjust(delta,x,y,dx=0,dy=0){
      const before=zoom;
      zoom=T.MathUtils.clamp(zoom*delta,.35,5);
      if(x!=null){
        const box=canvas.getBoundingClientRect();
        // When following a finger, zoom into its bearing. Otherwise
        // keep the point under the cursor or pinch centre in place.
        const change=latest?.focus?0:1/before-1/zoom;
        shift((x-box.left-box.width/2)*change-dx/before,
          (y-box.top-box.height*(latest?.study?.32:.5))*change-dy/before);
      }
      draw();
    }
    function orbit(dx,dy,move){
      if(move)shift(-dx/zoom,-dy/zoom);
      else{
        yaw-=dx*.008;
        pitch=T.MathUtils.clamp(pitch+dy*.008,-1.52,1.52);
      }
      draw();
    }
    const contacts=new Map();
    canvas.oncontextmenu=e=>e.preventDefault();
    canvas.onpointerdown=e=>{
      if(contacts.size>=2||e.button!==0&&e.button!==2)return;
      // Keep the playing keys active after a mouse orbit. Tab puts
      // keyboard focus on the camera explicitly.
      e.preventDefault();
      contacts.set(e.pointerId,{x:e.clientX,y:e.clientY,move:e.shiftKey||e.button===2});
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove=e=>{
      const drag=contacts.get(e.pointerId);
      if(!drag)return;
      const x=e.clientX,y=e.clientY,dx=x-drag.x,dy=y-drag.y;
      if(contacts.size===1)orbit(dx,dy,drag.move);
      else{
        const [a,b]=contacts.values(),q=drag===a?b:a;
        const separation=(x,y)=>max(6,Math.hypot(x-q.x,y-q.y));
        adjust(separation(x,y)/separation(drag.x,drag.y),
          .5*(x+q.x),.5*(y+q.y),.5*dx,.5*dy);
      }
      drag.x=x;drag.y=y;
    };
    canvas.onlostpointercapture=e=>contacts.delete(e.pointerId);
    canvas.onwheel=e=>{
      if(e.ctrlKey||e.metaKey||!e.deltaY)return;
      e.preventDefault();
      const unit=e.deltaMode===1?16:e.deltaMode===2?height:1;
      adjust(exp(T.MathUtils.clamp(-e.deltaY*unit*.0015,-.5,.5)),e.clientX,e.clientY);
    };
    canvas.onkeydown=e=>{
      if(e.ctrlKey||e.metaKey||e.altKey)return;
      const delta={ArrowLeft:[-14,0],ArrowRight:[14,0],ArrowUp:[0,-14],ArrowDown:[0,14]}[e.key];
      if(delta)orbit(...delta,e.shiftKey);
      else if(e.key==="Home")home();
      else if(e.key==="+"||e.key==="=")adjust(1/.82);
      else if(e.key==="-")adjust(.82);
      else return;
      e.preventDefault();
    };
    document.querySelector("#undo").onclick=home;
    document.querySelector("#away").onclick=()=>adjust(.82);
    document.querySelector("#near").onclick=()=>adjust(1/.82);
  }
  function backToGL(){
    // The native draw may still own the shared scene until its promise settles.
    if(running){returning=true;describe();}
    else activate(gl);
  }
  function failedGPU(e){
    if(!gpu)return;
    console.warn("FrankenThreeD unavailable",e);
    gpu.dispose();
    gpu=present=studio=null;canGPU=false;
    if(!device)describe();
    else if(gl)backToGL();
    else {
      renderer=null;
      name.disabled=true;
      name.title=name.textContent="3D unavailable";
      name.setAttribute("aria-label",name.title);
    }
  }
  async function draw(pass=0) {
    clearTimeout(settle);
    if(pass&&document.hidden)return;
    if(running){pending=true;return;}
    if(!renderer||!latest||(!device&&lost)||canvas.hidden)return;
    running=true;
    const d=latest,lens=framing;
    // Compiling the first portrait or ArrayCamera pipeline can take
    // seconds. Present this pose with the existing WebGL renderer while
    // Studio prepares it. Never draw the insets under the Full controls.
    const preview=device&&gl&&!lost&&canvas===studio&&multiple!==d.study;
    multiple=d.study;
    if(preview)configure(gl);
    let again=false;
    try {
      // A still exposure must see unchanged instance and vertex versions.
      // Input, playback, resizing and a backend change all restart at zero.
      if(!pass){
        const model=setup(d.card.wires.length);
        const grip=model.player(d);
        dress(d.view==="whole"&&!d.study?grip:null,d);
        if(!layout(grip))return;
        mark(grip,d);
        model.guitar.update(d);
        frameGuitar(model.guitar.fixed,d.study);
        backdrop(d);
      }
      if(device){
        // Preserve the canvas and overlay resolution. Reconstruct from
        // fewer samples only during sustained slow playback. Refine
        // paused views at native resolution, including every seek.
        const now=performance.now();
        if(!d.moving)delayed=0;
        else if(delayed<6)delayed=lastFrame&&now-lastFrame>38?delayed+1:0;
        lastFrame=d.moving?now:0;
        const scale=delayed===6&&!d.study?.78:1;
        if(renderer.getRenderScale()!==scale)renderer.setRenderScale(scale);
        if(pass){
          const ratio=renderer.domElement.width/width;
          if(d.study)for(const c of views.cameras)sample(c,c.viewport.z*ratio,c.viewport.w*ratio,pass);
          else sample(camera,renderer.domElement.width,renderer.domElement.height,pass);
        }
        await renderer.renderAsync(scene,d.study?views:camera);
        if(!gpu||returning||lens!==framing||d.view!==latest.view||d.build!==latest.build)return;
        present??=film(renderer.backend.device,renderer.domElement,studio);
        present(d.moving?"single":pass?"refine":"fresh");
        again=!d.moving&&pass+1<stillSamples;
      }else{
        // Building the filtered light probe changes the WebGL viewport.
        // Do it before the first camera, also after context restoration.
        if(prepareGL){renderer.compile(scene,d.study?views:camera);prepareGL=false;}
        // ArrayCamera leaves the WebGL viewport at the last inset.
        if(!d.study)renderer.setViewport(0,0,width,height);
        renderer.render(scene,d.study?views:camera);
      }
      // A device can be ready long before its first shaders and image.
      // Size the new surface from the mounted one and leave the old
      // picture in place until the first successful presentation.
      const target=device?studio:renderer.domElement;
      if(target!==canvas){
        target.hidden=canvas.hidden;
        canvas.replaceWith(target);canvas=target;
        attach();describe();
      }
      if(device){
        canvas.dataset.idle=renderer.info?.f3d?.idle?.reason||"";
        canvas.dataset.samples=String(pass+1);
      }
      canvas.dataset.ready=d.view;
      canvas.dataset.camera=lens;
      canvas.dataset.build=d.build;
    } catch(e){
      if(!device){report(e);lost=true;}
      else failedGPU(e);
    } finally {
      running=false;
      if(preview)activate(gpu);
      else if(returning){returning=pending=false;activate(gl);}
      else if(pending){pending=false;draw();}
      else if(again&&!document.hidden){
        settle=setTimeout(()=>draw(pass+1),pass?24:110);
      }
    }
  }
  async function webgpu(){
    if(gpu){activate(gpu);return;}
    loading=true;describe();
    let next;
    try {
      const first=await navigator.gpu.requestAdapter();
      if(!first)throw new Error("No WebGPU adapter");
      const [{createWebGPURendererClass},three]=await program(()=>Promise.all([loadRenderer(),import("three/webgpu")]));
      const GPU=createWebGPURendererClass(three,{
        firstAdapter:{gpu:navigator.gpu,adapter:first},maxDraws:1024,
        scene:{batchDisjointViews:true},
        visualPreset:"studio",visualStaging:"none",forwardStudio:true,skinScattering:true,
        dof:{focusDistance:1.2,fStop:14,focalLengthMm:55,maxCocPx:2}
      });
      next=new GPU({canvas:document.createElement("canvas"),alpha:true,antialias:true});
      next.toneMapping=T.AgXToneMapping;
      next.toneMappingExposure=1;
      await next.init();
    } catch(e){
      next?.dispose();
      loading=false;
      // A renderer that did not arrive may arrive the next time.
      if(!(e instanceof LineError))canGPU=false;
      if(!gl)throw e;
      console.warn("Could not initialize FrankenThreeD",e);
      describe();return;
    }
    loading=false;gpu=next;
    studio=canvas.cloneNode(false);
    studio.dataset.renderer="FrankenThreeD · WebGPU";
    gpu.onDeviceLost=failedGPU;
    activate(gpu);
  }
  reframe("full");
  try {webgl();}
  catch(e){
    if(!canGPU)throw e;
    await webgpu();
  }
  name.onclick=()=>device?backToGL():webgpu();
  new ResizeObserver(()=>{width=height=0;draw();}).observe(canvas.parentElement);
  return {frame:reframe,render(d){
    latest=d;
    canvas.hidden=d.power||["spectrum","release"].includes(d.view);
    if(canvas.hidden)routes.hidden=true;
    if(!canvas.hidden)draw();
  }};
}

// Painted plaster arches, timber wainscot and pools of light. These
// occupy the four real walls of the selected room. They stay in world
// space, so the perspective follows the listener when orbiting.
function salon(scene){
  const room=new T.Group();
  scene.add(room);
  const w=1536,h=1024;
  const c=document.createElement("canvas").getContext("2d",{willReadFrequently:true});
  c.canvas.width=w;c.canvas.height=h;
  function pool(x,y,rx,ry,a,b){
    c.save();c.translate(x,y);c.scale(rx,ry);
    const g=c.createRadialGradient(0,0,0,0,0,1);
    g.addColorStop(0,a);g.addColorStop(.33,b);g.addColorStop(1,b.slice(0,7)+"00");
    c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore();
  }
  function shade(x,y,w,h,colors){
    const g=c.createLinearGradient(x,y,x+w,y);
    for(let i=0;i<colors.length;i++)g.addColorStop(i/(colors.length-1),colors[i]);
    c.fillStyle=g;c.fillRect(x,y,w,h);
  }
  function bake(){
    c.filter="blur(4px)";c.drawImage(c.canvas,0,0);c.filter="none";
    const a=c.getImageData(0,0,w,h);
    const t=new T.DataTexture(new Uint8Array(a.data.buffer),w,h);
    t.colorSpace=T.SRGBColorSpace;t.generateMipmaps=true;
    t.magFilter=T.LinearFilter;t.minFilter=T.LinearMipmapLinearFilter;
    t.flipY=true;t.needsUpdate=true;
    // Already exposed in sRGB. A second film curve crushes the dim
    // panels to black and clips the small pools of light at their feet.
    return new T.MeshBasicMaterial({map:t,color:0xb4babe,toneMapped:false});
  }
  c.fillStyle="#213231";c.fillRect(0,0,w,h);
  const bay=w/5;
  for(let j=-1;j<=5;j++){
    const x=bay*(j+.5);
    c.beginPath();c.moveTo(x-120,770);c.lineTo(x-120,355);
    c.arc(x,355,120,PI,2*PI);c.lineTo(x+120,770);c.closePath();
    c.fillStyle="#182825";c.fill();
    c.strokeStyle="#0e1717";c.lineWidth=14;c.stroke();
    c.strokeStyle="#3a4136";c.lineWidth=4;c.stroke();
    c.save();c.clip();
    for(let k=-120;k<120;k+=18){
      shade(x+k,180,18,640,["#112424","#283836","#0e201f"]);
    }
    pool(x,200,171,482,"#6470695a","#6270653d");
    c.restore();
    const q=x-.5*bay;
    shade(q-20,100,40,632,["#0c1212","#3d2d21","#725035","#221b14"]);
    c.fillStyle="#322819";c.fillRect(q-18,374,36,113);
    c.fillStyle="#ac8351";c.fillRect(q-9,366,18,96);
    c.fillStyle="#fff1b9";c.fillRect(q-4,373,8,76);
    if(j%2)continue;
    pool(q,412,144,218,"#ffd69ddd","#e39c4776");
    pool(q,411,58,89,"#ffeec9f3","#ffb95b5c");
    pool(q,301,100,198,"#edb0626d","#e79c4b3c");
    pool(q,542,89,203,"#e8a14f67","#b471383d");
  }
  for(let i=0;i<30;i++)shade(i*w/30,733,w/30,h-733,["#211513","#352119","#36211a","#251613"]);
  for(const y of [112,710,745,955]){
    c.fillStyle="#1b110f";c.fillRect(0,y,w,29);
    c.fillStyle="#543520";c.fillRect(0,y+6,w,12);
    c.fillStyle="#816447";c.fillRect(0,y+7,w,3);
  }
  for(let j=0;j<=5;j++){
    const x=j*bay;
    // Skim the wainscot below the illuminated pilasters. The sources
    // remain fixed in the room as the player or camera turns.
    if(j%2===0){
      pool(x,694,134,210,"#feb3697c","#d8844332");
      pool(x,756,64,111,"#ffe3ab8c","#fcb35538");
    }else{
      pool(x,670,174,242,"#8ebde853","#6f96c239");
      // The reading lamps are low enough to cast a narrow reflection
      // on the polished rail. Bake the halo, the glass and its return
      // together so even a close orbit needs no bloom pass.
      for(const d of [-28,28]){
        pool(x+d,664,72,117,"#ffca75c8","#f59c4448");
        shade(x+d-8,646,16,35,["#d48e47","#fff3cb","#c1833c"]);
        c.fillStyle="#fff4c5";c.fillRect(x+d-4,648,8,28);
        c.fillStyle="#ab753c";c.fillRect(x+d-10,682,20,4);
        pool(x+d,719,40,9,"#fff4c3c9","#ffb96c6d");
        pool(x+d,784,32,108,"#f8aa5b40","#f7974621");
      }
    }
  }
  pool(w/2,h,1100,292,"#080c0de0","#080c0d76");
  const wall=bake();
  for(let j=0;j<4;j++){
    const mesh=new T.Mesh(new T.PlaneGeometry(1,1),wall);
    mesh.rotation.y=j*PI/2;room.add(mesh);
  }
  c.fillStyle="#281b16";c.fillRect(0,0,w,h);
  for(let i=0;i<40;i++){
    const y=i*h/40,offset=(i%4)*-120;
    for(let j=0;j<5;j++)shade(offset+j*480,y,479,h/40-2,["#322216","#533720","#3d2618"]);
  }
  pool(w*.5,h/2,w*.5,h/2,"#ffc88058","#fca85532");
  pool(w*.5,h/2,210,65,"#160e0cde","#160f0c99");
  const floor=new T.Mesh(new T.PlaneGeometry(1,1),bake());
  floor.rotation.x=-PI/2;
  room.add(floor);
  c.fillStyle="#142421";c.fillRect(0,0,w,h);
  for(let i=0;i<=8;i++){
    const x=i*w/8;
    shade(x-14,0,28,h,["#1b1814","#654d32","#3b2818","#130f0d"]);
    if(i%2)pool(x,460,175,570,"#fbad7254","#b9885629");
  }
  const roof=new T.Mesh(new T.PlaneGeometry(1,1),bake());
  roof.rotation.x=PI/2;room.add(roof);
  let last;
  return d=>{
    room.visible=["whole","hands","inside","air"].includes(d.view);
    if(last===d.ear)return;
    last=d.ear;
    const [width,length,height,x,z,y]=d.ear===HALL?[7.5,9.2,4.8,3.55,3.1,1.12]:[4.8,5.6,3.1,2.1,1.9,1.12];
    const cx=width/2-x,cz=length/2-z;
    for(let j=0;j<4;j++){
      const piece=room.children[j],a=j*PI/2;
      piece.scale.set(j%2?length:width,height,1);
      piece.position.set(cx-sin(a)*width/2,height/2-y,cz-cos(a)*length/2);
    }
    floor.scale.set(width,length,1);floor.position.set(cx,-y,cz);
    roof.scale.copy(floor.scale);roof.position.set(cx,height-y,cz);
  };
}
