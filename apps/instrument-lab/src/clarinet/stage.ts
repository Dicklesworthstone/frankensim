import * as T from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { instrument } from "./instrument";
import { AXIAL, BLADE, CONTACT, CHIMNEY, FLOW, gapAt, KEYS, LIP, START, NODES, HOLES, RAIL, STATIONS, type Geometry } from "./engine";

export function drawOn(canvas:HTMLCanvasElement) {
  const w=canvas.clientWidth,h=canvas.clientHeight, d=Math.min(devicePixelRatio,2);
  const ctx=canvas.getContext("2d")!;
  if (canvas.width!==Math.round(w*d) || canvas.height!==Math.round(h*d)) {
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  ctx.setTransform(d,0,0,d,0,0);
  ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}

const clamp=(v:number,lo:number,hi:number)=>Math.min(hi,Math.max(lo,v));

// Sign, length and opacity come from a signed outlet flow in m³/s. The
// vector begins at the aperture for outflow and ends there for inflow.
function flowArrow(ctx:CanvasRenderingContext2D,x:number,y:number,angle:number,q:number,span:number) {
  const f=clamp(Math.abs(q)*1e6/350,0,1);
  if(f<.004) return;
  const size=span*(.3+.7*Math.sqrt(f));
  ctx.save();ctx.translate(x,y);ctx.rotate(angle);
  if(q<0){ctx.translate(size,0);ctx.rotate(Math.PI);}
  ctx.globalAlpha=.28+.72*Math.sqrt(f);
  ctx.fillStyle=ctx.strokeStyle=q>0?"#ffd18a":"#8bf4df";
  ctx.lineWidth=1.4+f;ctx.lineCap="round";
  ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(size-4,0);ctx.stroke();
  ctx.beginPath();ctx.moveTo(size,0);ctx.lineTo(size-6,-3.6);ctx.lineTo(size-6,3.6);
  ctx.closePath();ctx.fill();ctx.restore();
}

// A double stroke stays visible on both pressure colours. The pressure
// sign does not determine the flow direction in a standing wave.
function boreArrow(ctx:CanvasRenderingContext2D,x:number,y:number,a:number,q:number,span:number) {
  const f=clamp(Math.abs(q)*1e6/500,0,1);
  if(f<.006||span<9)return;
  const l=span*(.16+.3*Math.sqrt(f)), tip=Math.min(4.5,.68*l);
  ctx.save();ctx.translate(x,y);ctx.rotate(a+(q<0?Math.PI:0));
  ctx.lineCap="round";ctx.lineJoin="round";ctx.globalAlpha=.48+.52*Math.sqrt(f);
  ctx.beginPath();ctx.moveTo(-l,0);ctx.lineTo(l,0);
  ctx.moveTo(l-tip,-tip*.72);ctx.lineTo(l,0);ctx.lineTo(l-tip,tip*.72);
  ctx.lineWidth=3.4;ctx.strokeStyle="#061a19b8";ctx.stroke();
  ctx.lineWidth=1.5;ctx.strokeStyle="#fffdf2";ctx.stroke();
  ctx.restore();
}

// Keep the stationary instrument and the depth of its surfaces together.
// The live pass still draws the keys, bending reed and pressure mesh in 3D.
class Backdrop {
  readonly base=document.createElement("canvas");
  private active={value:false};
  private target=new T.WebGLRenderTarget(1,1,{
    type:T.HalfFloatType, depthTexture:new T.DepthTexture(1,1), samples:4,
  });
  private plate=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    uniforms:{surface:{value:this.target.texture}},
    vertexShader:"void main(){ gl_Position=vec4(position.xy,0.,1.); }",
    fragmentShader:`
      uniform sampler2D surface;
      void main(){
        ivec2 p=ivec2(gl_FragCoord.xy);
        gl_FragColor=texelFetch(surface,p,0);
        if(gl_FragColor.a>0.) gl_FragColor.rgb/=gl_FragColor.a;
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        gl_FragColor.rgb*=gl_FragColor.a;
      }`,
  }));
  private lens=new T.Camera();
  constructor(canvas:HTMLCanvasElement, materials:T.Material[]) {
    this.plate.frustumCulled=false;
    this.base.setAttribute("aria-hidden","true");
    this.base.style.pointerEvents="none";
    canvas.before(this.base);
    this.hide();
    // Composite only at fragments of the live surfaces. The browser
    // retains the static color layer until the next change of pose.
    for(const material of materials) material.onBeforeCompile=shader=>{
      shader.uniforms.bodyDepth={value:this.target.depthTexture};
      shader.uniforms.maskBody=this.active;
      shader.fragmentShader="uniform sampler2D bodyDepth; uniform bool maskBody;\n"+
        shader.fragmentShader.replace("#include <clipping_planes_fragment>",`
          #include <clipping_planes_fragment>
          if(maskBody && gl_FragCoord.z>texelFetch(bodyDepth,ivec2(gl_FragCoord.xy),0).r) discard;
        `);
    };
  }

  hide() {
    this.base.hidden=true;
    this.active.value=false;
  }

  paint(r:T.WebGLRenderer,scene:T.Scene,camera:T.Camera,dirty:boolean) {
    if(dirty) {
      this.target.setSize(r.domElement.width,r.domElement.height);
      camera.layers.set(0);
      r.setRenderTarget(this.target);
      r.render(scene,camera);
      r.setRenderTarget(null);
      r.render(this.plate,this.lens);
      this.base.width=r.domElement.width;
      this.base.height=r.domElement.height;
      this.base.getContext("2d")!.drawImage(r.domElement,0,0);
      this.base.hidden=false;
      this.active.value=true;
    }
    camera.layers.set(1);
    r.render(scene,camera);
  }
}

export class Stage {
  private renderer?:T.WebGLRenderer;
  private backdrop?:Backdrop;
  private scene=new T.Scene();
  private camera=new T.PerspectiveCamera(29,1,1,4800);
  private plan=new T.OrthographicCamera(-1,1,1,-1,1,4800);
  get hasModel() { return Boolean(this.renderer); }
  private pivot=new T.Group();
  private model:ReturnType<typeof instrument>;
  private zoom=1;
  private roll=0;
  private yaw=0;
  private playingAngle?:number;
  private along=0;
  private dragged=false;
  private view="body";
  private w=0;
  private h=0;
  private dirty=true;
  private old:Float32Array | null=null;
  private lifts=new Float32Array(HOLES).fill(-1);
  private pointChanged=false;
  private pointer?:{x:number;y:number};
  private padCentres=new Float32Array(2*HOLES);
  private stations=new Float32Array(2*STATIONS);
  onPad=(_i:number)=>{};

  constructor(private canvas:HTMLCanvasElement,private overlay:HTMLCanvasElement,private profile:Geometry) {
    this.model=instrument(profile);
    const context=canvas.getContext("webgl2",{alpha:true,antialias:true});
    if (!context) {
      document.querySelector("#interaction")!.textContent="2D bore view · WebGL unavailable";
      document.querySelectorAll<HTMLButtonElement>(".camera button, [data-view=section], [data-view=tip]").forEach(b=>b.disabled=true);
      return;
    }
    const r=this.renderer=new T.WebGLRenderer({canvas,context,antialias:true,alpha:true});
    if(context.getExtension("EXT_color_buffer_float") &&
      context.getInternalformatParameter(context.RENDERBUFFER,context.RGBA16F,context.SAMPLES)?.includes(4)) {
      this.backdrop=new Backdrop(canvas,this.model.live);
    }
    this.camera.layers.enable(1);
    this.plan.layers.enable(1);
    r.setPixelRatio(Math.min(devicePixelRatio,2));
    r.setClearColor(0,0);
    r.toneMapping=T.ACESFilmicToneMapping;
    r.toneMappingExposure=1.02;
    const room=new RoomEnvironment(),environment=new T.PMREMGenerator(r);
    this.scene.environment=environment.fromScene(room,0.025).texture;
    this.scene.environmentIntensity=.64;
    room.dispose();environment.dispose();
    const key=new T.DirectionalLight(0xfff1de,2.35);
    const edge=new T.DirectionalLight(0xd5fff8,2.8);
    const fill=new T.DirectionalLight(0xffdcad,1.1);
    key.position.set(-2,5,3);edge.position.set(1,3,-4);fill.position.set(2,-3,1);
    this.scene.add(key,edge,fill,new T.HemisphereLight(0xfff7de,0x567a76,0.8),this.pivot);
    for(const o of this.scene.children) if(o instanceof T.Light) o.layers.enable(1);
    this.pivot.add(this.model.group);
    this.camera.position.set(0,0,1200);
    this.home();
    let down:{x:number;y:number;id:number;tap:boolean}|undefined;
    canvas.onpointerdown=e=>{
      if(down || e.button!==0) return;
      canvas.setPointerCapture(e.pointerId);
      down={x:e.clientX,y:e.clientY,id:e.pointerId,tap:this.view==="section"};
      this.pointer={x:e.offsetX,y:e.offsetY};this.pointChanged=true;
    };
    canvas.onpointermove=e=>{
      if(!down && this.view==="section") {
        this.pointer={x:e.offsetX,y:e.offsetY};this.pointChanged=true;
      }
      if(down?.id!==e.pointerId) return;
      if(down.tap && Math.hypot(e.clientX-down.x,e.clientY-down.y)<5) return;
      down.tap=false;
      this.pointer=undefined;
      this.turn(e.clientX-down.x,e.clientY-down.y);
      down.x=e.clientX; down.y=e.clientY;
    };
    canvas.onpointerup=e=>{
      if(down?.id!==e.pointerId || !down.tap || this.view!=="section")return;
      const i=this.nearestPad(e.offsetX,e.offsetY);
      if(i>=0)this.onPad(i);
    };
    canvas.onpointerleave=e=>{ if(e.pointerType==="mouse"){this.pointer=undefined;this.pointChanged=true;} };
    canvas.onlostpointercapture=()=>{down=undefined;};
    canvas.onwheel=e=>{
      e.preventDefault();
      this.magnify(Math.exp(-clamp(e.deltaY,-150,150)*.002),e.offsetX/this.w-.5);
    };
    canvas.onkeydown=e=>{
      if(!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      this.turn(e.key==="ArrowLeft"?-20:e.key==="ArrowRight"?20:0,
        e.key==="ArrowUp"?-18:e.key==="ArrowDown"?18:0);
    };
  }

  private nearestPad(x:number,y:number) {
    let best=-1, distance=this.w<590?18:14;
    // Tapping the air column inspects it, even next to a small pad.
    for(let j=0;j<STATIONS;j++)
      distance=Math.min(distance,Math.hypot(this.stations[2*j]!-x,this.stations[2*j+1]!-y));
    for(let i=0;i<HOLES;i++){
      const d=Math.hypot(this.padCentres[2*i]!-x,this.padCentres[2*i+1]!-y);
      if(d<distance) {best=i;distance=d;}
    }
    return best;
  }

  replace(p:Geometry) {
    const last=this.profile.layout;
    if(p.layout.length===last.length && p.layout.every((v,i)=>v===last[i])) return;
    this.pivot.remove(this.model.group);
    this.model.group.traverse(o=>{
      if(o instanceof T.Mesh) {
        o.geometry.dispose();
        if(o.material===this.model.jacket) o.material.dispose();
      }
    });
    this.profile=p;
    this.model=instrument(p);
    this.pivot.add(this.model.group);
    this.dirty=true;
  }

  setView(view:string) {
    this.view=view; this.home();
  }
  private hint() {
    if(!this.renderer)return;
    document.querySelector("#interaction")!.textContent=this.zoom>1
      ?"Drag ↔ to pan · ↕ to rotate"
      :this.view==="section"?"Hold a note · Tap a pad to toggle":"Drag to rotate · Scroll to zoom";
  }
  home() {
    this.zoom=1; this.roll=this.view==="tip" ? -.15 : this.view==="section" ? .06 : .23;
    this.yaw=this.view==="body"?-.55:-.12;
    this.along=0;
    this.hint();
    this.pointer=undefined;
    this.dirty=true; this.dragged=false;
  }
  private turn(dx:number,dy:number) {
    if(this.zoom>1)this.pan(-dx/(this.w*this.zoom));
    else this.yaw=clamp(this.yaw+dx*.005,-1.4,1.4);
    this.roll=this.view==="section"?clamp(this.roll+dy*.012,-1.05,1.05):this.roll+dy*.012;
    this.dirty=this.dragged=true;
  }
  private pan(delta:number) {
    // Fraction of the unzoomed horizontal span along the bore axis.
    const edge=Math.max(0,.5*(1-1/this.zoom));
    this.along=clamp(this.along+delta/Math.max(.4,Math.cos(this.yaw)),-edge,edge);
  }
  magnify(factor:number,focus=0) {
    const old=this.zoom;
    this.zoom=clamp(this.zoom*factor,0.58,4);
    this.pan(focus*(1/old-1/this.zoom));
    this.hint();
    this.dirty=true;
  }

  render(s:Float32Array,field?:{axis:number;scale:number},pose?:number) {
    const {clientWidth:w,clientHeight:h}=this.canvas;
    if(w<1 || h<1) return;
    const resize=this.w!==w || this.h!==h;
    const angle=this.view==="body" && this.zoom<=1 ? pose : undefined;
    if(!this.dirty && !this.pointChanged && !resize && s===this.old && angle===this.playingAngle) return;
    const rolling=angle!==undefined, resetRoll=!rolling && this.playingAngle!==undefined;
    if(resetRoll) {
      this.canvas.style.rotate="";
      if(this.backdrop)this.backdrop.base.style.rotate="";
    }
    this.playingAngle=angle;
    this.pointChanged=false;
    this.old=s;
    if(!this.renderer) {
      this.w=w;this.h=h;this.dirty=false;
      if(field)drawOn(this.overlay);else this.flat(s);
      return;
    }
    const r=this.renderer;
    if(resize) { this.w=w;this.h=h;r.setSize(w,h,false); }
    const {ctx}=drawOn(this.overlay);
    const {tip,bell,group,centers,vents}=this.model;
    const repaint=this.dirty||resize||this.lifts.some((x,j)=>x!==s[KEYS+j]);
    if(field) {
      if(repaint) {
        this.backdrop?.hide();
        const c=this.plan,mm=10/field.scale;
        c.left=-w*mm/2;c.right=w*mm/2;
        c.top=field.axis*mm;c.bottom=(field.axis-h)*mm;
        c.position.z=1400;
        c.updateProjectionMatrix();
        group.position.set(-bell,0,0);
        this.pivot.rotation.set(-Math.PI/2,0,0);
        this.model.apply(s,"body",r.getPixelRatio()/mm);
        this.lifts.set(s.subarray(KEYS,KEYS+HOLES));
        r.render(this.scene,c);
        this.dirty=false;
      }
      return;
    }
    const close=this.view==="tip",section=this.view==="section",small=w<590;
    const span=close?Math.max(98,57*w/h):section?759:694;
    // Keep the full instrument framed. The side camera sees about 20°
    // from vertical at mid-swing. Roll the view so that lies horizontally.
    const limit=Math.min(.32,(h-128)/w);
    const rest=close?-.095:section?-.12:-limit;
    const tilt=rolling?clamp((angle-20)*Math.PI/180,-limit,limit):rest;
    // Keep perspective independent of aspect ratio. The projected midpoint
    // of a long foreshortened instrument is closer to the near end.
    const distance=span*1.9;
    const shift=-Math.sin(this.yaw)*((bell-tip)*.5)**2/distance;
    group.position.set((close?-tip-37:-(tip+bell)*.5-shift)-this.along*span,0,0);
    // The measured tilt is a roll about the optical axis. Project the
    // mechanism with the lights fixed to it, then rotate that projection
    // about the principal point. A new tilt alone needn't rasterise every
    // key again. Zoom, finger motion and changes in perspective still do.
    const lower=small?18:10;
    this.pivot.rotation.set(this.roll,this.yaw,rest,"ZYX");
    this.camera.aspect=w/h;
    this.camera.position.z=distance;
    this.camera.zoom=this.zoom*2*distance*Math.tan(29*Math.PI/360)*this.camera.aspect/span;
    this.camera.updateProjectionMatrix();
    this.camera.setViewOffset(w,h,0,-lower,w,h);
    // At body scale the blade travel is subpixel. Redraw the keywork at
    // actual changes of pose, and project flow indicators at display rate.
    if(repaint||section||close) {
      this.model.apply(s,this.view,r.getPixelRatio()*w*this.zoom/span);
      this.lifts.set(s.subarray(KEYS,KEYS+HOLES));
      if(this.backdrop) this.backdrop.paint(r,this.scene,this.camera,section?repaint:this.dirty||resize);
      else { this.camera.layers.enableAll(); r.render(this.scene,this.camera); }
    }
    if(rolling) {
      this.canvas.style.transformOrigin=`50% ${h/2+lower}px`;
      this.canvas.style.rotate=`${rest-tilt}rad`;
      if(this.backdrop) {
        this.backdrop.base.style.transformOrigin=this.canvas.style.transformOrigin;
        this.backdrop.base.style.rotate=this.canvas.style.rotate;
      }
    }
    if(rolling || resetRoll) {
      // Project labels and flow vectors into the rolled view. CSS y points down.
      this.pivot.rotation.z=tilt;
      this.pivot.updateMatrixWorld(true);
    }
    this.dirty=false;
    const project=(v:T.Vector3)=>{
      const point=v.clone().applyMatrix4(group.matrixWorld).project(this.camera);
      return [(point.x+1)*.5*w,(1-point.y)*.5*h] as const;
    };
    const label=(v:T.Vector3,offset:number,text:string,dx=0)=>{
      const [x,y]=project(v);
      if(x<6||x>w-6||y<28||y>h-3) return;
      ctx.font=(small?"11":"12")+'px "Inter Variable", sans-serif';
      const size=ctx.measureText(text).width;
      const tx=clamp(x+dx,12+size/2,w-12-size/2);
      const ty=clamp(y+offset,small?62:76,h-15);
      if(Math.abs(ty-y)<20) return;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,y+(ty-y)*.52);ctx.lineTo(tx,ty-Math.sign(offset)*10);
      ctx.strokeStyle="rgba(223,241,230,.56)";ctx.lineWidth=.85;ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,2.1,0,2*Math.PI);ctx.fillStyle="#efc48a";ctx.fill();
      ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillStyle="#f2f6ea";
      ctx.fillText(text,tx,ty);
    };
    if(close) {
      // Show which parts of the facing are supporting the blade and the
      // actual direction of the jet. The camera may be looking up at it.
      const mid=-8.3+1000*this.profile.blade[0]!.lay-3000*gapAt(s,this.profile,0);
      const [x,y]=project(new T.Vector3(tip,mid,0));
      const [u,v]=project(new T.Vector3(tip-10,mid,0));
      flowArrow(ctx,x,y,Math.atan2(v-y,u-x),s[RAIL]!-s[4]!,small?20:48);
      if(s[BLADE] && s[LIP]) {
        const j=Math.round(1000*(this.profile.lipStart+this.profile.lipEnd));
        const section=this.profile.blade[j]!;
        const at=new T.Vector3(tip+1000*section.x,
          -8.3+1000*(section.lay-section.thickness[0]!-6*gapAt(s,this.profile,j)),0);
        const [px,py]=project(at);
        at.y-=Math.min(10,4*Math.sqrt(Math.abs(s[LIP]!)));
        const [qx,qy]=project(at);
        const len=Math.hypot(qx-px,qy-py);
        if(len>5) {
          ctx.save();ctx.translate(px,py);ctx.rotate(Math.atan2(qy-py,qx-px));
          if(s[LIP]!<0){ctx.translate(len,0);ctx.rotate(Math.PI);}
          ctx.fillStyle=ctx.strokeStyle="#ffadbf";ctx.lineWidth=small?2:3;
          ctx.beginPath();ctx.moveTo(len,0);ctx.lineTo(5,0);ctx.stroke();
          ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(7,-4);ctx.lineTo(7,4);ctx.fill();
          ctx.restore();
        }
      }
      if(this.model.windowed) {
        const dx=1000*this.profile.length/(NODES-1);
        for(let j=0;j<2;j++) {
          const station=new T.Vector3(tip+(8*j+4.5)*dx,j===0?-2.9:0,0);
          const [a,b]=project(station);
          station.x+=8*dx;
          const [c,d]=project(station);
          boreArrow(ctx,a,b,Math.atan2(d-b,c-a),s[AXIAL+j]!,Math.min(87,.55*Math.hypot(c-a,d-b)));
        }
      }
      if(s[RAIL+1]!>0) {
        const {radius,lay}=this.profile.blade[10]!;
        const y=-8.3+1000*lay-3000*gapAt(s,this.profile,10);
        const [cx,cy]=project(new T.Vector3(tip+5,y,0));
        for(const side of [-1,1]) {
          const [px,py]=project(new T.Vector3(tip+5,y,side*1000*radius));
          if(Math.hypot(px-cx,py-cy)>4)
            flowArrow(ctx,px,py,Math.atan2(py-cy,px-cx),-s[RAIL]!/2,small?16:34);
        }
      }
      for(let j=0;j<s[BLADE]!;j++) {
        const force=s[CONTACT+j]!;
        if(force<=0) continue;
        const [px,py]=project(new T.Vector3(tip+j,-8.3+1000*this.profile.blade[2*j]!.lay,0));
        ctx.fillStyle="#ffb044";
        ctx.beginPath();ctx.arc(px,py,Math.min(4,1+8*Math.sqrt(force)),0,Math.PI*2);ctx.fill();
      }
    } else if(!section) {
      for(const [i,p] of centers.entries()) {
        const q=s[FLOW+i]!;
        if(!s[KEYS+i] || Math.abs(q)<1e-8) continue;
        const [x,y]=project(p);
        const [x1,y1]=project(p.clone().add(new T.Vector3(10,0,0)));
        const radius=(3+this.profile.holes[i]!.radius*1000+Math.min(8,Math.abs(q)*12000))*
          Math.hypot(x1-x,y1-y)/10;
        ctx.beginPath();ctx.arc(x,y,radius,0,2*Math.PI);
        ctx.lineWidth=1.8;ctx.strokeStyle=q>0?"#ffce82":"#94ebda";
        ctx.globalAlpha=.20+Math.min(.8,Math.abs(q)*7200);ctx.stroke();
      }
      ctx.globalAlpha=1;
      const [x,y]=project(new T.Vector3(bell,0,0));
      const [u,v]=project(new T.Vector3(bell+15,0,0));
      const a=Math.atan2(v-y,u-x);
      const lip=small?Math.min(9,w*.021):22;
      flowArrow(ctx,x+Math.cos(a)*lip,y+Math.sin(a)*lip,a,s[11]!,small?15:36);
    }
    if(section) {
      const dx=this.profile.length/(NODES-1);
      let station=-1,distance=17;
      for(let j=0;j<STATIONS;j++){
        const u=1000*((8*j+4.5)*dx-this.profile.barrel);
        const [x,y]=project(new T.Vector3(u,0,0));
        const [x1,y1]=project(new T.Vector3(u+8000*dx,0,0));
        this.stations[2*j]=x;this.stations[2*j+1]=y;
        const span=Math.min(43,.83*Math.hypot(x1-x,y1-y));
        boreArrow(ctx,x,y,Math.atan2(y1-y,x1-x),s[AXIAL+j]!,span);
        if(!this.pointer)continue;
        const d=Math.hypot(this.pointer.x-x,this.pointer.y-y);
        if(d<distance){distance=d;station=j;}
      }
      for(const [i,v] of vents.entries()){
        const [x,y]=project(v.lid.position);
        this.padCentres[2*i]=x;this.padCentres[2*i+1]=y;
        const [u,z]=project(v.lid.position.clone().addScaledVector(v.dir,10));
        const angle=Math.atan2(z-y,u-x);
        flowArrow(ctx,x+(u-x)*.48,y+(z-y)*.48,angle,s[FLOW+i]!,small?22:43);
      }
      const nearest=this.pointer ? this.nearestPad(this.pointer.x,this.pointer.y):-1;
      const [x,y]=project(new T.Vector3(bell,0,0));
      const [u,v]=project(new T.Vector3(bell+15,0,0));
      flowArrow(ctx,x+3,y,Math.atan2(v-y,u-x),s[11]!,small?15:40);
      if(nearest>=0 || station>=0) {
        const [px,py]=nearest>=0 ? project(vents[nearest]!.lid.position)
          :[this.stations[2*station]!,this.stations[2*station+1]!] as const;
        const box=Math.min(w-24,255),left=clamp(px-.5*box,12,w-box-12);
        const top=py>.6*h?Math.max(44,py-110):Math.min(h-87,py+28);
        ctx.beginPath();ctx.arc(px,py,8,0,2*Math.PI);
        ctx.strokeStyle="#ffdaa1";ctx.lineWidth=1.5;ctx.stroke();
        ctx.fillStyle="#0b211ff5";ctx.beginPath();ctx.roundRect(left,top,box,78,9);ctx.fill();
        ctx.textAlign="left";ctx.textBaseline="alphabetic";
        ctx.fillStyle="#ffe1aa";ctx.font='600 12px "Inter Variable",sans-serif';
        if(nearest<0) {
          const edge=8*station+4, at=(edge+.5)*dx;
          const segment=this.profile.pieces.find(k=>k.x1>=at)!;
          const r=segment.r0+(segment.r1-segment.r0)*(at-segment.x0)/(segment.x1-segment.x0);
          const q=s[AXIAL+station]!, p=(s[START+edge]!+s[START+edge+1]!)*.5;
          const mm=1000*(at-this.profile.barrel);
          ctx.fillText("Bore  ·  Ø "+(2000*r).toFixed(2)+" mm",left+12,top+22);
          ctx.font='12px "JetBrains Mono",monospace';ctx.fillStyle="#d3fdea";
          ctx.fillText(p.toFixed(0)+" Pa  ·  "+(q*1e6).toFixed(1)+" cm³/s",left+12,top+42);
          ctx.fillText((q/(Math.PI*r*r)).toFixed(2)+" m/s  ·  "+mm.toFixed(0)+" mm from joint",left+12,top+62);
          return;
        }
        const hole=this.profile.holes[nearest]!;
        const id=nearest===23?"Register vent":"Hole "+(nearest+1);
        const inlet=hole.cut ? (2000*hole.inlet).toFixed(1)+" → " : "";
        ctx.fillText(id+"  ·  Ø "+inlet+(2000*hole.radius).toFixed(1)+" × "+(1000*hole.chimney).toFixed(1)+" mm",left+12,top+22);
        ctx.font='12px "JetBrains Mono",monospace';ctx.fillStyle="#d3fdea";
        ctx.fillText(s[CHIMNEY+nearest]!.toFixed(0)+" Pa  ·  "+(s[FLOW+nearest]!*1e6).toFixed(1)+" cm³/s",left+12,top+42);
        const lift=s[KEYS+nearest]!;
        const opening=hole.pad>0
          ?"Ø "+(2000*hole.pad).toFixed(1)+" pad · "+(1000*hole.rise*lift).toFixed(2)+" mm gap"
          :"Finger hole · "+Math.round(100*lift)+"% open";
        ctx.fillText(opening,left+12,top+62);
        return;
      }
    }
    if(this.zoom<=1.2&&!this.dragged) {
      if(close) {
        label(new T.Vector3(tip+18,-9,0),h*.24,s[BLADE]?"Lay contact · 6× gap":"Cane · 6× gap",-15);
        if(this.model.windowed)label(new T.Vector3(tip+23,2,0),-h*.27,"Chamber",small?-9:-24);
        if(!small || !this.model.windowed)label(new T.Vector3(tip+53,9,0),-h*.24,"Ligature",25);
      } else if(section) {
        label(vents[23]!.lid.position,-h*.22,"Register vent");
        label(new T.Vector3(290,-7,0),h*.26,small?"Airflow":"Airflow · Volume per second");
        if(!small)label(new T.Vector3(556,22,0),-h*.26,"Bell flare",-24);
      } else {
        label(new T.Vector3(tip+16,-8,0),h*.29,this.profile.mouthpiece+" mouthpiece",25);
        if(!small)label(centers[23]!,-h*.28,"Register vent",42);
        label(centers[7]!,-h*.27,"Tone holes",25);
        if(!small)label(new T.Vector3(212,-16,0),h*.27,"Silver keys",-22);
        label(new T.Vector3(555,tilt>0?-25:25,5),tilt>0?h*.31:-h*.31,"Bell",-24);
      }
    }
  }

  private flat(s:Float32Array) {
    const {ctx,w,h}=drawOn(this.overlay);
    const x=(u:number)=>20+(w-40)*u/this.profile.length;
    ctx.save();
    ctx.translate(0,h*.55);
    for (const p of this.profile.pieces) {
      const i=Math.round(p.x0/this.profile.length*(NODES-1));
      ctx.beginPath();ctx.moveTo(x(p.x0),-p.r0*2300);ctx.lineTo(x(p.x1),-p.r1*2300);
      ctx.lineTo(x(p.x1),p.r1*2300);ctx.lineTo(x(p.x0),p.r0*2300);ctx.closePath();
      ctx.fillStyle=s[START+i]!>0?"#eab567":"#79d8c0";ctx.globalAlpha=.35+.65*clamp(Math.abs(s[START+i]!)/1800,0,1);
      ctx.fill();
    }
    ctx.globalAlpha=1;
    for(let j=0;j<STATIONS;j++) {
      const u=(8*j+4.5)*this.profile.length/(NODES-1);
      boreArrow(ctx,x(u),0,0,s[AXIAL+j]!,Math.min(42,(w-40)*.8/STATIONS));
    }
    this.profile.holes.forEach((hole,i)=>{
      const d=i%2===0?-1:1;
      const at=x(hole.x),radius=Math.max(1,(w-40)*hole.radius/this.profile.length);
      const branch=(hole.bore+hole.chimney)*2300;
      const end=branch+hole.rise*2300*s[KEYS+i]!;
      ctx.fillStyle=s[CHIMNEY+i]!>0?"#eab567":"#79d8c0";
      const inlet=Math.max(1,(w-40)*hole.inlet/this.profile.length);
      const base=d*hole.bore*2300, shoulder=base+d*hole.cut*2300;
      ctx.beginPath();ctx.moveTo(at-inlet,base);ctx.lineTo(at-radius,shoulder);
      ctx.lineTo(at-radius,d*branch);ctx.lineTo(at+radius,d*branch);
      ctx.lineTo(at+radius,shoulder);ctx.lineTo(at+inlet,base);ctx.closePath();ctx.fill();
      const lid=Math.max(radius+1,(w-40)*hole.pad/this.profile.length);
      ctx.fillStyle="white";ctx.fillRect(at-lid,d*end,2*lid,3*d);
      flowArrow(ctx,at,d*(end+5),d*Math.PI*.5,s[FLOW+i]!,25);
    });
    flowArrow(ctx,x(this.profile.length),0,0,s[11]!,18);
    ctx.restore();
  }
}
