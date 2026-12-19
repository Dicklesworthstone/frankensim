// Offline authoring from apps/instrument-lab. Requires the sibling franken_threed,
// Playwright Chromium with WebGPU, and next/og, React and sharp in frankensim_website.
// PLAYWRIGHT_PATH and OG_PROJECT override the Playwright module and website directory.
// With fontTools and brotli installed, use fresh directories for the fonts and PNGs:
//   python3 tin-whistle-share/fonts.py "$FONTS"
//   node share/cello/render.mjs "$FONTS" "$OUT"
import assert from "node:assert/strict";
import {readFileSync, writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {build} from "vite";

const [fonts,out]=process.argv.slice(2);
assert(fonts && out,"Usage: node share/cello/render.mjs FONT_DIR OUTPUT_DIR");
const root=resolve(import.meta.dirname,"../..");
const web=createRequire(resolve(process.env.OG_PROJECT || resolve(root,"../../../frankensim_website"),"package.json"));
const {ImageResponse}=web("next/og");
const {createElement:h}=web("react");
const sharp=web("sharp");
sharp.concurrency(1);
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const font=(name,file)=>({name,data:readFileSync(resolve(fonts,file))});
const faces=[font("Display","fraunces-normal.ttf"),font("Italic","fraunces-italic.ttf"),
  font("Sans","inter-normal.ttf"),font("Mono",resolve(root,"node_modules/@fontsource/jetbrains-mono/files/jetbrains-mono-latin-500-normal.woff"))];

const time=2.589; // Bar 1, G3 on D. The bow and pressure slice share this clock.
const views=[
  {name:"opengraph-image",height:630,az:-.316,el:-.658,roll:.46,span:.357,cx:318,cy:327},
  {name:"twitter-image",height:600,az:-.310,el:-.673,roll:.432,span:.349,cx:317,cy:310},
];

// Expose the private stage builders only in the in-memory bundle. Use the
// player's actual raw shell imports, geometry, fittings, finishes and decoders.
async function portrait(){
  const stage=resolve(root,"src/celloStage.ts"), entry=resolve(root,"src/share-portrait.mjs");
  const bundle=await build({
    root,configFile:false,publicDir:false,logLevel:"error",
    build:{write:false,minify:false,target:"esnext",rolldownOptions:{input:entry,output:{codeSplitting:false}}},
    plugins:[{
      name:"cello-portrait",enforce:"pre",
      resolveId(id){if(id===entry)return id;},
      load(id){if(id===entry)return `
        import {makeCello,studioLights} from "./celloStage.ts";
        import {decodePrelude} from "./celloPrelude.ts";
        import {readAir} from "./celloAcoustics.ts";
        import * as T from "three";
        import * as GPU from "three/webgpu";
        import {createWebGPURendererClass} from "../../../../franken_threed/tools/ingest/three_renderer.mjs";
        window.portrait=(${shoot});
      `;},
      transform(code,id){if(id===stage)return code+"\nexport {makeCello,studioLights};";}
    }]
  });

  // All requests are fulfilled here. No studio build, audio or server.
  const bin=file=>({body:readFileSync(resolve(root,"src",file))});
  const assets=new Map([
    ["/",{contentType:"text/html",body:'<!doctype html><div id="bridge-preview"><canvas width="232" height="196"></canvas></div><canvas id="art"></canvas><script type="module" src="/studio.js"></script>'}],
    ["/studio.js",{contentType:"text/javascript",body:bundle.output.find(o=>o.isEntry).code}],
    ["/take",bin("cello-performance/cello-prelude.bin")],
    ["/air",bin("cello-performance/cello-air-prelude.bin")],
    ["/stress",bin("cello-bridge.bin")],
  ]);
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN,
    args:["--mute-audio","--enable-unsafe-webgpu","--renderer-process-limit=1","--num-raster-threads=2",
      ...(process.platform==="darwin"?["--use-angle=metal"]:[])]});
  try{
    const page=await browser.newPage();
    await page.route("**/*",route=>{
      const asset=assets.get(new URL(route.request().url()).pathname);
      return asset ? route.fulfill(asset) : route.abort();
    });
    await page.goto("https://cello.local/");
    return await page.evaluate(args=>window.portrait(args),{views,time});
  }finally{
    await browser.close();
  }
}

// Runs in the virtual module above. The studio's reflection cards supply
// the highlights on the varnish. Light the bridge separately from the ribs.
async function shoot({views,time}){
  const read=async url=>(await fetch(url)).arrayBuffer();
  const bytes=await read("/take"),take=decodePrelude(bytes,true);
  const air=await readAir(await read("/air"),bytes,take.count/take.rate);
  const sample=Math.round(time*take.rate),frame=take.at(sample);
  if(take.material!=="wood" || frame.bar!==1 || frame.string!==0 || !take.load[take.inspect(sample)])
    throw Error("Expected the first-bar bowed D string in the wood Prelude");
  const first=Math.round(time*air.rate/2)-45;
  const rays=air.rays.map(row=>Array.from(row.subarray(first,first+70)));

  const scene=new T.Scene(),body=new T.Group();
  const cello=makeCello(body,take,await read("/stress"));
  cello.perform(frame);
  cello.stick.position.x=take.position(sample)+frame.bowOffset;
  scene.environment=studioLights(false);
  scene.environmentIntensity=.455;
  scene.environmentRotation.y=-.078;
  scene.add(body,new T.HemisphereLight(0xe0edff,0xb26135,.08));
  function light(x,y,z,color,intensity){
    const l=new T.DirectionalLight(color,intensity);
    l.position.set(x,y,z);
    scene.add(l);
    return l;
  }
  const key=light(-1.48,-.55,.83,0xffdba5,2.54);
  key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.53,right:.53,bottom:-.56,top:.56,near:.1,far:4.5});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias=.00048;
  key.shadow.bias=-.00006;
  key.shadow.radius=4;
  light(.8,.21,-.42,0x8deeda,5.8);
  light(.64,-.44,.16,0x87cbff,.37);
  light(-.84,-.28,-.67,0x8dcaff,4);
  light(.56,.39,.09,0xffce84,.57);
  const spot=new T.SpotLight(0xffd390,.91,0,.43,.94);
  spot.position.set(.14,-.44,.42);
  spot.target.position.set(0,-.18,.056);
  scene.add(spot,spot.target);

  const canvas=document.getElementById("art");
  const adapter=await navigator.gpu?.requestAdapter();
  if(!adapter)throw Error("The cello portrait requires WebGPU");
  const Renderer=createWebGPURendererClass(GPU,{
    firstAdapter:{gpu:navigator.gpu,adapter},maxDraws:512,
    visualPreset:"parity",visualStaging:"none",autoIbl:"none",
  });
  const renderer=new Renderer({canvas,alpha:true,antialias:true});
  await renderer.init();
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  renderer.toneMapping=T.AgXToneMapping;
  const plates=[];
  for(const {height,az,el,roll,span,cx,cy} of views){
    const distance=.92,w=735*2,h=height*2;
    cello.strings(span/height);
    const camera=new T.PerspectiveCamera(2*Math.atan(span/(2*distance))*180/Math.PI,w/h,.05,8);
    const target=new T.Vector3(0,-.2135,.055);
    camera.position.set(Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el)).multiplyScalar(distance).add(target);
    camera.lookAt(target);
    camera.rotateZ(roll);
    camera.updateMatrixWorld();
    renderer.setDrawingBufferSize(w,h,1);

    // Sample a disc of key directions and stagger subpixels at twice
    // output resolution. Accumulate in floats to preserve the fine hair,
    // penumbra and edge coverage on the transparent studio canvas.
    const buffer=document.createElement("canvas");
    buffer.width=w;
    buffer.height=h;
    const ctx=buffer.getContext("2d",{willReadFrequently:true});
    ctx.globalCompositeOperation="copy";
    const sum=new Float32Array(w*h*4),count=17;
    for(let i=0;i<count;i++){
      const angle=i*2.39996323,r=.205*Math.sqrt((i+.5)/count);
      key.position.set(-1.48,-.55+r*Math.cos(angle),.83+r*Math.sin(angle));
      const dx=(i+.5)/count-.5,dy=((i*5)%count+.5)/count-.5;
      camera.setViewOffset(w,h,w/2-2*cx+dx,h/2-2*cy+dy,w,h);
      await renderer.renderAsync(scene,camera);
      ctx.drawImage(canvas,0,0);
      const px=ctx.getImageData(0,0,w,h).data;
      for(let j=0;j<px.length;j+=4){
        const alpha=px[j+3]/255;
        for(let k=j;k<j+3;k++)sum[k]+=alpha*px[k]*px[k];
        sum[j+3]+=alpha;
      }
    }
    const image=ctx.createImageData(w,h);
    for(let i=0;i<sum.length;i+=4){
      const coverage=sum[i+3];
      if(!coverage)continue;
      for(let j=i;j<i+3;j++)image.data[j]=Math.sqrt(sum[j]/coverage);
      image.data[i+3]=255*coverage/count;
    }
    ctx.putImageData(image,0,0);
    plates.push(buffer.toDataURL().split(",")[1]);
  }
  renderer.dispose();
  return {plates,rays};
}

const paper="#fff3d9",gold="#ffca7b",mint="#8deeda";
const box=(left,top,width,height)=>({display:"flex",position:"absolute",left,top,width,height});
function text(value,x,y,fontFamily,fontSize,color,tracking=0){
  return h("div",{style:{...box(x-285,y,570,fontSize*1.35),justifyContent:"center",whiteSpace:"nowrap",
    fontFamily,fontSize,color,letterSpacing:tracking,lineHeight:1}},value);
}
const line=(d,stroke,strokeWidth=1,opacity=1)=>h("path",{d,stroke,strokeWidth,opacity,fill:"none"});
const svg=(x,y,w,ht,...items)=>h("svg",{width:w,height:ht,viewBox:[0,0,w,ht].join(" "),style:box(x,y,w,ht),fill:"none"},...items);

// A waterfall plot of the seven 6 kHz direct pressures on the one-metre arc.
// Heavy lines pass through every sample. Fine lines interpolate adjacent
// directions as in the player's pressure map. The offsets separate views.
function waterfall(rays,short){
  const step=8,lines=[];
  for(let j=0;j<=6*step;j++){
    const d=j/step,ray=Math.min(5,Math.floor(d)),f=d-ray;
    const points=[];
    for(let i=0;i<70;i++){
      const pressure=(1-f)*rays[ray][i]+f*rays[ray+1][i];
      const x=292+i*1070/69+(d-3)*(short?34:39);
      const y=(short?479:500)+(d-3)*(short?7.3:8)-pressure*(short?106:120);
      points.push([x,y]);
    }
    const major=j%step===0;
    const color=d<=3?blend("#ffb05e","#ffedac",d/3):blend("#9efcef","#1ca9c4",(d-3)/3);
    lines.push(line(curve(points),color,major ? 2.1 : .82,major ? .99 : .64));
  }
  return lines;
}
function blend(a,b,f){
  const chan=(s,i)=>parseInt(s.slice(i,i+2),16);
  return "#"+[1,3,5].map(i=>Math.round(chan(a,i)*(1-f)+chan(b,i)*f).toString(16).padStart(2,"0")).join("");
}
// Uniform-time Catmull-Rom interpolation expressed as cubic Bézier segments.
function curve(pts){
  const xy=(x,y)=>x.toFixed(1)+" "+y.toFixed(1);
  let d="M"+xy(...pts[0]);
  for(let i=1;i<pts.length;i++){
    const [x,y]=pts[i-1],[u,v]=pts[i],a=pts[Math.max(0,i-2)][1],b=pts[Math.min(pts.length-1,i+1)][1];
    const l=(u-x)/3;
    d+="C"+xy(x+l,y+(v-a)/6)+" "+xy(u-l,v-(b-y)/6)+" "+xy(u,v);
  }
  return d;
}

function dust(height){
  let seed=459;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
  const points=[];
  for(let i=0;i<650;i++){
    const cx=random()*1200,cy=random()*height;
    if(cx>680 && (cy<420 || cy>height-90))continue;
    const r=.3+1.34*random()**3;
    points.push(h("circle",{cx,cy,r,fill:random()>.3?gold:mint,opacity:.1+random()**2*.6}));
  }
  return svg(0,0,1200,height,...points);
}

function cover(height,portrait,rays){
  const short=height===600,inset=short?8:0,c=892;
  const bg=background=>h("div",{style:{...box(0,0,1200,height),background}});
  const frame=svg(0,0,1200,height,
    line("M21 21H1179V"+(height-21)+"H21Z",gold,1,.49),
    line("M21 64V21H64M1136 21H1179V64M21 "+(height-64)+"v43h43M1136 "+(height-21)+"h43v-43",gold,2,.96),
    line("M21 54L54 21M1146 21L1179 54M21 "+(height-54)+"l33 33M1146 "+(height-21)+"l33-33",gold,1.3,.9),
    h("path",{fill:gold,d:[37.5,1162.5].flatMap(x=>[37.5,height-37.5].map(y=>"M"+x+" "+(y-6)+"l6 6-6 6-6 -6z")).join("")}));
  return h("div",{style:{display:"flex",position:"relative",width:1200,height,overflow:"hidden",backgroundColor:"#090f19"}},
    bg("radial-gradient(ellipse 257px 388px at 43% 55%,#1f5960 0%,rgba(15,49,54,0) 97%)"),
    bg("radial-gradient(ellipse 468px 231px at 81% 22%,#103544 0%,rgba(12,40,53,0) 99%)"),
    bg("radial-gradient(ellipse 566px 125px at 78% 83%,#125163 0%,rgba(12,40,53,0) 94%)"),
    bg("radial-gradient(ellipse 245px 190px at 34% 63%,#ad6824 0%,rgba(126,70,10,0) 100%)"),
    bg("radial-gradient(ellipse 288px 247px at 7% 28%,#245969 0%,rgba(17,47,57,0) 97%)"),
    dust(height),
    svg(0,0,1200,height,...waterfall(rays,short)),
    h("img",{src:"data:image/png;base64,"+portrait.toString("base64"),width:735,height,style:box(0,0,735,height)}),
    bg("linear-gradient(0deg,rgba(12,4,9,.52) 0%,rgba(7,4,5,0) 24%,rgba(7,3,9,0) 76%,rgba(3,4,11,.42) 100%)"),
    bg("linear-gradient(90deg,rgba(12,4,9,.36) 0%,rgba(7,4,5,0) 18%,rgba(7,3,9,0) 82%,rgba(3,4,11,.20) 100%)"),
    bg("radial-gradient(ellipse 256px 212px at 7% 19%,rgba(255,156,56,.18) 0%,rgba(199,86,30,0) 97%)"),
    frame,
    text("J. S. BACH",c+3,60-inset,"Sans",32,gold,5.75),
    svg(c-210,66-inset,420,22,line("M0 11H68M352 11H420",gold,1.3,.76),
      h("path",{fill:gold,d:"M68 11l7 -5 7 5-7 5zM338 11l7 -5 7 5-7 5z"})),
    text("Cello",c,88-inset,"Display",short?186:189,paper,-5.3),
    text("Suite No. 4",c-4,259-inset*1.5,"Italic",short?94:96,gold,-1.85),
    text("Prelude",c-108,371-inset*2,"Display",43,paper),
    svg(c-23,383-inset*2,12,18,h("path",{fill:gold,d:"M6 0L12 9L6 18L0 9Z"})),
    text("BWV 1010",c+95,375-inset*2,"Mono",36,paper,1.8),
    text("FRANKENSIM",c+3,height-71,"Sans",27,mint,5.5)
  );
}

const {plates,rays}=await portrait();
for(const [i,{name,height}] of views.entries()){
  const image=await sharp(Buffer.from(plates[i],"base64")).resize(735)
    .linear([1.17,1.17,1.17,1],[-13.6,-13.6,-13.6,0]).png().toBuffer();
  const response=new ImageResponse(cover(height,image,rays),{width:1200,height,fonts:faces});
  const png=await sharp(Buffer.from(await response.arrayBuffer())).removeAlpha()
    .png({compressionLevel:9,adaptiveFiltering:true}).toBuffer();
  assert(png.length>30000 && png.readUInt32BE(16)===1200 && png.readUInt32BE(20)===height);
  writeFileSync(resolve(out,name+".png"),png,{flag:"wx"});
  console.log(name,1200,height,png.length);
}
