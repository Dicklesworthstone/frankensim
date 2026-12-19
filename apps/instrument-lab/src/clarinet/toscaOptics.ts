import * as T from "three";
import {mergeParts} from "./instrument";
import type {Geometry} from "./engine";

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
  let history:GPUTexture|undefined,count=0;
  return (mode:"fresh"|"orbit"|"refine"="fresh")=>{
    const frame=output.getCurrentTexture();
    if(!history||history.width!==frame.width||history.height!==frame.height){
      history?.destroy();
      history=device.createTexture({format,size:[frame.width,frame.height],
        usage:TEXTURE_BINDING|COPY_DST});
      count=0;
    }
    const sample=mode==="refine"?count:mode==="orbit"&&count>0?16:0;
    if(mode!=="refine")count=0;
    const bind=device.createBindGroup({layout,entries:[
      {binding:0,resource:input.getCurrentTexture().createView()},{binding:1,resource:sampler},
      {binding:2,resource:history.createView()}]});
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginRenderPass({colorAttachments:[{view:frame.createView(),
      loadOp:"clear",storeOp:"store"}]});
    pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.draw(3,1,0,sample);pass.end();
    encoder.copyTextureToTexture({texture:frame},{texture:history},[frame.width,frame.height]);
    count=Math.min(count+1,8);
    device.queue.submit([encoder.finish()]);
  };
}

// Keep the jacket UVs when changing material. The jeweller's lathe
// leaves faint circumferential marks instead of lengthwise wood fibres.
export function turnedMetal(texture:T.DataTexture){
  const {width,height,data}=texture.image;
  if(!data)throw Error("Missing clarinet grain texture");
  const rgba=new Uint8Array(width*height*4);
  for(let j=0,k=0;j<height;j++){
    const tone=Math.round(226+4*Math.sin(j*2.3)+3*Math.sin(j*.94));
    for(let i=0;i<width;i++,k+=4){
      rgba[k]=rgba[k+1]=rgba[k+2]=tone;
      rgba[k+3]=data[k+3]!;
    }
  }
  const t=new T.DataTexture(rgba,width,height);
  t.wrapS=texture.wrapS;t.wrapT=texture.wrapT;
  t.magFilter=T.LinearFilter;t.minFilter=T.LinearMipmapLinearFilter;
  t.generateMipmaps=t.needsUpdate=true;
  return t;
}

// End-to-end grain in the local coordinates of the lathe. The winding
// determines the tangent direction. Sample periodic fibres on a cylinder
// to avoid a seam, with a separate, sparser set of interrupted pores.
// This is optical relief only. No length, hole profile or roughness
// in the acoustic calculation is taken from this finish.
export function polish(jacket:T.MeshStandardMaterial,posts:T.Vector3[],start:number,end:number){
  const w=512,h=1024;
  const raw=new Float32Array(w*h),rgb=new Uint8Array(w*h*4);
  const nextSeed=(s:number)=>(Math.imul(s,1664525)+1013904223)>>>0;
  let seed=0x5ce45;
  const fibre=new Float32Array(w);
  for(let i=0;i<w;i++){
    seed=nextSeed(seed);
    fibre[i]=seed/4294967296-.5;
  }
  for(let j=0;j<h;j++){
    const wave=Math.sin(j*.043)+.33*Math.sin(j*.187);
    for(let i=0;i<w;i++){
      const a=i*Math.PI/256;
      const shift=wave+2.5*Math.sin(3*a+j*.013)+.87*Math.sin(9*a-j*.027);
      const u=i+shift,left=Math.floor(u);
      const small=T.MathUtils.lerp(fibre[left&511]!,fibre[(left+1)&511]!,u-left);
      const figure=.63*Math.cos(17*u*2*Math.PI/w+Math.sin(a*13+j*.009))+.29*Math.sin(5*a+.004*j);
      seed=nextSeed(seed);
      raw[j*w+i]=.32*figure+small+.09*(seed/4294967296-.5);
    }
  }
  for(let k=0;k<6300;k++){
    seed=nextSeed(seed);
    const x=Math.floor(seed/4294967296*w);
    seed=nextSeed(seed);
    const y=Math.floor(seed/4294967296*h);
    seed=nextSeed(seed);
    const len=2+seed/4294967296*14;
    for(let j=0;j<len && y+j<h;j++){
      const i=(y+j)*w+x;
      raw[i]=raw[i]!-.64*Math.sin(j*Math.PI/len);
    }
  }
  const rough=new Uint8Array(rgb.length);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const k=j*w+i;
    const dx=raw[j*w+((i-1)&511)]!-raw[j*w+((i+1)&511)]!;
    const dy=raw[j?k-w:k]!-raw[j<h-1?k+w:k]!;
    // Encode the actual slope. Unit normalScale admits the normal and
    // roughness pair to FrankenThreeD's variance-aware Toksvig mip filter.
    const p=4*k;
    rgb[p]=128+dx*5;
    rgb[p+1]=128+dy*2;
    rgb[p+2]=255;
    rgb[p+3]=255;
    rough[p]=255;
    rough[p+1]=T.MathUtils.clamp(179-61*raw[k]!,100,249);
    rough[p+2]=255;
    rough[p+3]=255;
  }
  // Static crevice occlusion around each post foot, packed into the red
  // channel of the roughness texture. Wrap across the lathe seam.
  for(const post of posts){
    const u=-Math.atan2(post.y,post.z)*w/(2*Math.PI)-.5;
    const v=(post.x-start)*h/(end-start)-.5;
    const dx=2*Math.PI*Math.hypot(post.y,post.z)/w,dy=(end-start)/h;
    for(let j=Math.ceil(v-7/dy);j<=v+7/dy;j++){
      for(let i=Math.ceil(u-7/dx);i<=u+7/dx;i++){
        const d=Math.max(0,Math.hypot((i-u)*dx,(j-v)*dy)-2.25);
        const k=4*(j*w+(i&511));
        rough[k]=rough[k]!*(1-.86*Math.exp(-d*d*.34));
      }
    }
  }
  function wrap(bytes:Uint8Array<ArrayBuffer>){
    const t=new T.DataTexture(bytes,w,h);
    t.wrapS=T.RepeatWrapping;
    t.magFilter=T.LinearFilter;
    t.minFilter=T.LinearMipmapLinearFilter;
    t.generateMipmaps=t.needsUpdate=true;
    return t;
  }
  const lacquer=new T.MeshPhysicalMaterial();
  T.MeshStandardMaterial.prototype.copy.call(lacquer,jacket);
  // Standard.copy replaces defines. Preserve Three's physical shader on
  // the WebGL path as well as the clearcoat binding in FrankenThreeD.
  lacquer.defines={STANDARD:"",PHYSICAL:""};
  lacquer.clearcoat=.32;lacquer.clearcoatRoughness=.205;
  lacquer.specularIntensity=.44;
  lacquer.envMapIntensity=.54;
  lacquer.normalMap=wrap(rgb);lacquer.aoMap=lacquer.roughnessMap=wrap(rough);
  return lacquer;
}

// Engraved bands and hand screws are an interpretation of the exterior.
// Pack these stationary details together by finish for a single shadow pass.
export function engraving(group:T.Group,p:Geometry,tip:number,bell:number,flare:(x:number)=>number){
  const warm:T.BufferGeometry[]=[],silver:T.BufferGeometry[]=[];
  const shift=p.barrelSpan*1000-28.9;
  // Fine rolled wire on the bell face. Seat the back of each bead in
  // the end grain and leave the measured bore opening unobstructed.
  for(const r of [34.75,33.97,29.1]){
    warm.push(new T.TorusGeometry(r,r>34?.29:.105,12,224).rotateY(Math.PI/2).translate(bell-.035,0,0));
  }
  // A pair of chased laurel sprays. Trace every point on the same turned
  // profile as the bell. Each leaf has a raised spine and two bevels.
  for(const side of [-1,1]){
    const sprig=(t:number,v=0,h=.075)=>{
      const x=bell-10-62*t,r=flare(x)+h;
      const a=.63+side*(.09+.31*Math.sin(Math.PI*t*.95)+v/r);
      return new T.Vector3(x,r*Math.sin(a),r*Math.cos(a));
    };
    const stem=Array.from({length:65},(_,i)=>sprig(i/64));
    warm.push(new T.TubeGeometry(new T.CatmullRomCurve3(stem),64,.18,8));
    for(let i=0;i<9;i++){
      const path:T.Vector3[]=[],sign=i%2?-1:1;
      for(let j=0;j<=16;j++){
        const u=j/16,breadth=Math.sin(Math.PI*u)**.8;
        const t=.02+.096*i+.156*u,v=sign*(4.6*u+.7*breadth);
        path.push(sprig(t,v+side*breadth),sprig(t,v,.075+.34*breadth),sprig(t,v-side*breadth));
      }
      const leaf=new T.PlaneGeometry(1,1,2,16).setFromPoints(path);
      leaf.computeVertexNormals();
      warm.push(leaf);
    }
  }
  for(const [x,r,width] of [[2-p.socket*1000,16.7,3],
    [(p.barrelSpan+p.socket)*1000-2,16.7,3],[237+shift,16.2,5],
    [472+shift,18.1,4],[bell-2.3,36.5,3.5]] as const){
    for(const sign of [-1,1]){
      warm.push(new T.TorusGeometry(r+.055,.105,10,192).rotateY(Math.PI/2).translate(x+sign*width*.235,0,0));
    }
    const count=x>bell-3?72:36;
    const path=Array.from({length:count*12},(_,i)=>{
      const a=Math.PI*i/(6*count);
      return new T.Vector3(x+.32*Math.sin(count*a),(r+.055)*Math.sin(a),(r+.055)*Math.cos(a));
    });
    silver.push(new T.TubeGeometry(new T.CatmullRomCurve3(path,true),path.length,.10,8,true));
  }
  for(const x of [tip+39,tip+56]){
    const profile=[new T.Vector2(2,0),new T.Vector2(2.4,.32),new T.Vector2(2.4,2.24),new T.Vector2(2.15,2.52),new T.Vector2(0,2.52)];
    warm.push(new T.LatheGeometry(profile,52).rotateX(Math.PI/2).translate(x,-15,8.4));
    for(let j=0;j<28;j++){
      const a=Math.PI*j/14;
      warm.push(new T.CylinderGeometry(.092,.092,1.92,5)
        .rotateX(Math.PI/2).translate(x+2.4*Math.cos(a),-15+2.4*Math.sin(a),9.68));
    }
    // Filigree follows the ligature, leaving the open space between
    // bands intact. A broad and a hairline edge catch different lights.
    for(const side of [-1,1]){
      warm.push(new T.TorusGeometry(14.14,.087,8,144).rotateY(Math.PI/2).translate(x+side*.98,0,0));
    }
  }
  for(const [pieces,color] of [[warm,0xd8983f],[silver,0x72747a]] as const){
    const mesh=new T.Mesh(mergeParts(pieces),new T.MeshStandardMaterial({color,metalness:.89,roughness:.21}));
    mesh.castShadow=mesh.receiveShadow=true;
    group.add(mesh);
  }
}
