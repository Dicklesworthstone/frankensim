import "./recitalRenderer.css";
import {ShaderChunk,type OrthographicCamera,type PerspectiveCamera} from "three";

// The instrument canvas owns picking, orbit gestures, accessibility and
// the sample readout for its lifetime. WebGL and WebGPU can't share a
// context. Mount the second surface only when its first frame is ready.
export function recitalRenderer(canvas:HTMLCanvasElement,label:HTMLElement,
                                supported:boolean,studioName:string) {
  const film=document.createElement("canvas");
  film.setAttribute("aria-hidden","true");
  film.className="recital-film";
  // Some stages hide a stale frame while changing instruments or
  // replacing a 3D view with a diagram. Keep that contract on both.
  const mirror=()=>{
    film.style.visibility=canvas.style.visibility==="hidden"?"hidden":"";
    film.style.display=canvas.style.display==="none"?"none":"";
  };
  const visibility=new MutationObserver(mirror);
  const choice=recitalChoice(label,supported,studioName,native=>{
    if(native){
      mirror();
      visibility.observe(canvas,{attributes:true,attributeFilter:["style"]});
      canvas.before(film);
    }else{
      visibility.disconnect();
      film.remove();
    }
    canvas.classList.toggle("recital-control",native);
  });
  return Object.assign(choice,{film});
}

// Stages that already composite both renderers into a common surface
// need just the control and the first-frame acknowledgement.
export function recitalChoice(label:HTMLElement,supported:boolean,studioName:string,
                              present?:(native:boolean)=>void) {
  let studio=false,available=supported,requested:boolean|undefined;
  let select:((next:boolean)=>Promise<void>)|undefined;
  function describe(){
    const enabled=available&&!!select;
    const busy=requested!==undefined;
    const next=studio?"WebGL 2 · Fast":studioName;
    label.classList.toggle("recital-choice",enabled);
    label.tabIndex=enabled?0:-1;
    label.setAttribute("role",enabled?"button":"status");
    label.setAttribute("aria-disabled",String(busy||!enabled));
    label.title=busy?"Preparing the picture…":enabled?"Switch to "+next:"";
    if(label.title)label.setAttribute("aria-label",label.title);
    else label.removeAttribute("aria-label");
  }
  async function change(){
    if(!select||!available||requested!==undefined)return;
    // Initialization can finish well before the first visible exposure.
    // Ignore a second activation until the new frame has been presented.
    requested=!studio;describe();
    try{await select(requested);}
    catch(error){requested=undefined;describe();throw error;}
  }
  label.onclick=change;
  label.onkeydown=e=>{
    if(available&&select&&(e.key==="Enter"||e.key===" ")){
      e.preventDefault();e.stopPropagation();
      if(!e.repeat)void change();
    }
  };
  return {
    get returning(){return requested===false;},
    bind(fn:typeof select){select=fn;requested=undefined;describe();},
    show(native:boolean){
      if(native===studio)return;
      studio=native;
      requested=undefined;
      present?.(native);
      describe();
    },
    unavailable(){available=false;requested=undefined;describe();},
  };
}

// Start on the actual pick ray. The four other positions come in opposing
// pairs, in half-pixel units. Refresh the projection before each exposure
// so a partial sequence never moves the centre of the next view.
const offsets=[[0,0],[.75,.25],[-.75,-.25],[-.25,.75],[.25,-.75]] as const;
export const stillSamples=offsets.length;
export function sample(c:PerspectiveCamera|OrthographicCamera,w:number,h:number,pass:number){
  c.updateProjectionMatrix();
  const [x,y]=offsets[pass]!;
  const m=c.projectionMatrix.elements, i="isOrthographicCamera" in c?12:8;
  m[i]=m[i]!+x/w;
  m[i+1]=m[i+1]!+y/h;
  c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
}

// The studio picture is graded with FrankenThreeD's "punchy" AgX look. The
// AgX of WebGL has no look, so the same scene came out flat and pale there.
// This is that look (visual_preset.mjs: power 1.28, saturation 1.25, eased
// in the low midtones), at the same place in the curve. Call it before the
// first frame: it reaches every WebGL program that is compiled afterwards.
export function punchyAgx(){
  const outset="color = AgXOutsetMatrix * color;";
  const tone=ShaderChunk.tonemapping_pars_fragment;
  if(tone.includes("agxPeak"))return;
  if(!tone.includes(outset)){console.warn("AgX has changed: the WebGL picture stays without its look");return;}
  ShaderChunk.tonemapping_pars_fragment=tone.replace(outset,`
    color = clamp( AgXOutsetMatrix * color, 0.0, 1.0 );
    float agxPeak = max( color.r, max( color.g, color.b ) );
    float agxEase = smoothstep( 0.03, 0.17, agxPeak ) * ( 1.0 - smoothstep( 0.17, 0.75, agxPeak ) );
    color = mix( pow( color, vec3( 1.28 ) ), color, agxEase );
    color = clamp( mix( vec3( dot( color, vec3( 0.2126, 0.7152, 0.0722 ) ) ), color, 1.25 ), 0.0, 1.0 );`);
}

// The renderer may lend its canvas for copying only. A shader then reads a
// copy of the frame, made at the head of the encoder that draws with it.
export function frameReader(device:GPUDevice,input:GPUCanvasContext){
  const COPY_DST=2,TEXTURE_BINDING=4;
  let copy:GPUTexture|undefined;
  return {
    read(encoder:GPUCommandEncoder):GPUTexture{
      const drawn=input.getCurrentTexture(),{width,height,format}=drawn;
      if(drawn.usage&TEXTURE_BINDING)return drawn;
      if(!copy||copy.width!==width||copy.height!==height){
        copy?.destroy();
        copy=device.createTexture({format,size:[width,height],usage:TEXTURE_BINDING|COPY_DST});
      }
      encoder.copyTextureToTexture({texture:drawn},{texture:copy},[width,height]);
      return copy;
    },
    dispose(){copy?.destroy();copy=undefined;},
  };
}

// Cinematic uses one coverage sample per pixel, even with antialias:true.
// Resolve the larger frame on the renderer's own device. The browser's
// bilinear canvas scaling can miss a whole rail between sample locations.
// Keep coverage premultiplied so the theatre shows through at silhouettes.
export function film(device:GPUDevice,source:HTMLCanvasElement,display:HTMLCanvasElement){
  const input=source.getContext("webgpu") as GPUCanvasContext;
  const output=display.getContext("webgpu") as GPUCanvasContext;
  const config=input.getConfiguration?.();
  const format=config?.format??navigator.gpu.getPreferredCanvasFormat();
  // DOM's WebGPU declarations include the flags type but omit these constants.
  const COPY_SRC=1,COPY_DST=2,TEXTURE_BINDING=4,RENDER_ATTACHMENT=16;
  output.configure({device,format,colorSpace:config?.colorSpace,alphaMode:"premultiplied",
    usage:RENDER_ATTACHMENT|COPY_SRC});
  const module=device.createShaderModule({code:`
    @group(0) @binding(0) var frame:texture_2d<f32>;
    @group(0) @binding(1) var bilinear:sampler;
    @group(0) @binding(2) var previous:texture_2d<f32>;
    struct Vertex {
      @builtin(position) pos:vec4f,
      @location(0) uv:vec2f,
      @location(1) @interpolate(flat) count:u32
    }
    @vertex fn cover(@builtin(vertex_index) i:u32,@builtin(instance_index) count:u32)->Vertex {
      let p=vec2f(f32((i<<1u)&2u),f32(i&2u));
      return Vertex(vec4f(p*vec2f(2,-2)+vec2f(-1,1),0,1),p,count);
    }
    // A compact, smooth filter of radius one display pixel. Account for
    // fractional DPR and the area cap. Combine each pair of adjacent
    // texels into a single bilinear lookup (up to 6x6 taps in 9 reads).
    struct Axis { p:vec3f, w:vec3f }
    fn kernel(c:f32,scale:f32,size:f32)->Axis {
      let i=floor(c)+vec3f(-2.5,-0.5,1.5);
      let inv=1.0/max(1.4,scale);
      let a=1.0-smoothstep(vec3f(0),vec3f(1),abs(i-c)*inv);
      let b=1.0-smoothstep(vec3f(0),vec3f(1),abs(i+1.0-c)*inv);
      let w=a+b;
      return Axis((i+b/max(w,vec3f(0.00001)))/size,w/dot(w,vec3f(1)));
    }
    fn row(x:Axis,y:f32)->vec4f {
      return x.w.x*textureSampleLevel(frame,bilinear,vec2f(x.p.x,y),0)
           + x.w.y*textureSampleLevel(frame,bilinear,vec2f(x.p.y,y),0)
           + x.w.z*textureSampleLevel(frame,bilinear,vec2f(x.p.z,y),0);
    }
    @fragment fn resolve(v:Vertex)->@location(0) vec4f {
      let size=vec2f(textureDimensions(frame));
      let scale=fwidth(v.uv)*size;
      let x=kernel(v.uv.x*size.x,scale.x,size.x);
      let y=kernel(v.uv.y*size.y,scale.y,size.y);
      let rgb=row(x,y.p.x)*y.w.x+row(x,y.p.y)*y.w.y+row(x,y.p.z)*y.w.z;
      if(v.count==0u){return rgb;}
      let history=textureLoad(previous,vec2i(v.pos.xy),0);
      if(v.count==16u){
        // Subpixel camera motion only. Reject disocclusion and limit
        // history to the current footprint to avoid trailing silhouettes.
        let delta=abs(history-rgb);
        let jump=max(max(delta.r,delta.g),max(delta.b,delta.a*1.6));
        let a=row(x,y.p.x); let b=row(x,y.p.y); let c=row(x,y.p.z);
        let clipped=clamp(history,min(min(a,b),c)-0.045,max(max(a,b),c)+0.045);
        return mix(rgb,clipped,0.66*(1.0-smoothstep(0.10,0.29,jump)));
      }
      return mix(history,rgb,1.0/f32(v.count+1u));
    }`});
  const pipeline=device.createRenderPipeline({layout:"auto",vertex:{module,entryPoint:"cover"},
    fragment:{module,entryPoint:"resolve",targets:[{format}]}});
  const sampler=device.createSampler({minFilter:"linear",magFilter:"linear"});
  const layout=pipeline.getBindGroupLayout(0);
  const reader=frameReader(device,input);
  let history:GPUTexture|undefined,count=0;
  return (mode:"fresh"|"orbit"|"refine"|"single"="fresh")=>{
    const frame=output.getCurrentTexture();
    // A renderer doing its own accumulation never samples this history.
    // Bind the read-only input twice and skip the full-frame copy.
    const single=mode==="single";
    if(!single&&(!history||history.width!==frame.width||history.height!==frame.height)){
      history?.destroy();
      history=device.createTexture({format,size:[frame.width,frame.height],
        usage:TEXTURE_BINDING|COPY_DST});
      count=0;
    }
    const sample=mode==="refine"?count:mode==="orbit"&&count>0?16:0;
    if(mode!=="refine")count=0;
    const encoder=device.createCommandEncoder();
    const view=reader.read(encoder).createView();
    const bind=device.createBindGroup({layout,entries:[
      {binding:0,resource:view},{binding:1,resource:sampler},
      {binding:2,resource:single?view:history!.createView()}]});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:frame.createView(),
      loadOp:"clear",storeOp:"store"}]});
    pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.draw(3,1,0,sample);pass.end();
    if(!single){
      encoder.copyTextureToTexture({texture:frame},{texture:history!},[frame.width,frame.height]);
      count=Math.min(count+1,8);
    }
    device.queue.submit([encoder.finish()]);
  };
}
