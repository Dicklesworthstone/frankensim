// From instrument-lab with the franken_threed sibling and WebGPU Chromium.
// OG_PROJECT defaults to the frankensim_website sibling (next/og, React and sharp).
// Set PLAYWRIGHT_PATH and CHROME_BIN for installations outside this package.
// With a fresh scratch directory:
// uv run --no-project --with fonttools --with brotli python tin-whistle-share/fonts.py "$scratch"
// TMPDIR="$scratch" node share/oboe/render.mjs ~/oboe-bwv1013-lab/recover21 "$scratch" "$scratch/cards"
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {gunzipSync} from "node:zlib";
import {build} from "vite";

const [take, scratch, out] = process.argv.slice(2).map(p => resolve(p));
assert(out,"Expected CANTABILE_TAKE FONT_DIR NEW_OUTPUT_DIR");
const root = resolve(import.meta.dirname, "../..");
const web = createRequire(resolve(process.env.OG_PROJECT || resolve(root, "../../../frankensim_website"), "package.json"));
const {ImageResponse} = web("next/og");
const {createElement:h} = web("react");
const sharp = web("sharp");
sharp.concurrency(1);
const {chromium} = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
mkdirSync(out);

// tools/oboe-pack.mjs, format 2 before delivery splits fields from seats.
// Cantabile, first E of the Allemande. The same probe data is served by
// the player in 325a2fea8a958eb39c4dc84a41a2cf85ce9ce8cbda653076d90865df98223735.bin.
const index = JSON.parse(readFileSync(resolve(take, "pages/index.json")));
assert.equal(index.format, 2);
const hash = index.takes[0].pages[0];
assert.equal(hash, "0061ec209707e7ea6509227ca959981350bb6735192725c5d11d148baf804c0f");
const compressed = readFileSync(resolve(take, "pages", hash + ".bin"));
assert.equal(createHash("sha256").update(compressed).digest("hex"), hash);
const bytes = gunzipSync(compressed);
// Skip six mono receivers and two quarter-seconds. As in oboeLab.capture,
// rows 6..245 of this quarter span 20 ms at 12 kHz starting at 600 ms.
const rows = Array.from({length:240}, (_, i) => {
  const offset = 6*48000 + (2*253 + 6 + i)*132;
  return Array.from({length:132}, (_, j) => bytes.readFloatLE(4*(offset+j)));
});
const sample = rows.reduce((best, row) => row[2] > best[2] ? row : best);
const pose = rows.indexOf(sample);
assert.equal(pose,225); // maximum centre gap at 0.61875 s
const frame = 28800 + 4*pose; // the 12 kHz probes start at 600 ms on the 48 kHz clock
const [start,length,midi] = index.notes[0];
assert(midi===76 && start<=frame && frame<start+length,"The reed pose must fall on the opening E5");

// Expose the scene and score only to the in-memory Vite bundle. No changes to
// the player and no dev server, cache, or generated JS in the checkout.
async function bundle() {
  const stage = resolve(root, "src/oboeStage.ts");
  const {output} = await build({
    root, configFile:false, publicDir:false, envFile:false, logLevel:"error",
    plugins:[{name:"oboe-portrait", enforce:"pre", transform(code,id) {
      if(id===resolve(root,"src/oboeScore.ts")) return code + "\nexport {engrave, staff};";
      if(id===stage) return code + `
        import {engrave,staff} from "./oboeScore";
        window.still = {T, studio, instrument, loadRenderer, engrave, staff, threeGPU:()=>import('three/webgpu')};`;
    }}],
    build:{write:false, minify:false, rollupOptions:{input:stage}}
  });
  // The score's stylesheet also has an oboeStage-* filename.
  const entry = output.find(item => item.type==="chunk" && item.isEntry);
  assert(entry,"Missing oboe stage entry module");
  const files = new Map();
  for(const item of output){
    const path = "/"+item.fileName;
    if(item.type==="chunk") files.set(path,{contentType:"text/javascript",body:item.code});
    else if(path.endsWith(".css")) files.set(path,{contentType:"text/css",body:item.source});
  }
  return {src:"/"+entry.fileName,files};
}

// The textured background alone can pass the final image size check.
async function readLayer(url,width,name) {
  const png=await sharp(Buffer.from(url.split(",")[1],"base64")).resize(width).png().toBuffer();
  const {channels}=await sharp(png).stats();
  assert(channels[3]?.min===0 && channels[3].max===255,`Missing or opaque ${name} layer`);
  return png;
}

const {src,files} = await bundle();
async function photograph(shot) {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN,
    args:["--mute-audio","--enable-unsafe-webgpu","--renderer-process-limit=1","--num-raster-threads=2",
      ...(process.platform==="darwin"?["--use-angle=metal"]:[])]});
  try {
    const page = await browser.newPage();
    let pageError;
    page.on("pageerror",err => {pageError ??= err;});
    await page.route("**/*", route => {
      const path = new URL(route.request().url()).pathname;
      if(path==="/") return route.fulfill({contentType:"text/html",body:'<script type="module" src="'+src+'"></script>'});
      if(files.has(path)) return route.fulfill(files.get(path));
      return route.abort();
    });
    await page.goto("http://localhost/");
    if(pageError) throw pageError;
    // Use the player's engraving, with the opening E lit at the reed pose.
    const music = await page.evaluate(notes => {
      const {engrave,staff}=window.still;
      const opening=engrave(notes)[1], first=opening.heads[0];
      const strip=document.createElement("canvas");
      strip.width=320*4;
      strip.height=112*4;
      const ctx=strip.getContext("2d");
      ctx.setTransform(4,0,0,4,0,-4*18);
      staff(ctx,320,1,84,opening,first.x,first,undefined,false);
      const edge=ctx.createLinearGradient(0,18,0,130);
      edge.addColorStop(0,"transparent");
      edge.addColorStop(.25,"white");
      edge.addColorStop(.94,"white");
      edge.addColorStop(1,"transparent");
      ctx.globalCompositeOperation="destination-in";
      ctx.fillStyle=edge;
      ctx.fillRect(0,18,320,112);
      return strip.toDataURL();
    },index.notes);
    await page.evaluate(async ({geometry,sample}) => {
      const {T, studio, instrument,loadRenderer} = window.still;
      const canvas = document.createElement("canvas");
      const {probeWebGLHost,createWebGPURendererClass}=await loadRenderer();
      const firstAdapter=await probeWebGLHost();
      if(!firstAdapter) throw Error("WebGPU adapter unavailable");
      const Renderer=createWebGPURendererClass(await window.still.threeGPU(),{firstAdapter,maxDraws:256});
      const renderer = new Renderer({canvas,antialias:true,alpha:true});
      await renderer.init();
      renderer.toneMapping=T.ACESFilmicToneMapping;
      const scene = new T.Scene(), stage = studio(scene);
      const oboe = instrument(stage,geometry);
      const row = Float32Array.from(sample);
      oboe.update("instrument", row, row, true);
      // The end-grain and thread are centimetres from the lens. Let the
      // wood catch the rim light, and break up the cork's straight streaks
      // into pores using the stage texture itself.
      oboe.model.traverseVisible(mesh=>{
        const m=mesh.material;
        if(m?.roughnessMap){
          m.color.setRGB(1.52,1.48,1.45);
          m.specularIntensity=.27;
          m.clearcoat=.10;
          m.clearcoatRoughness=.21;
        }
        if(m?.map && m.roughness===.89){
          const {data,width}=m.map.image, original=data.slice();
          let seed=76121;
          for(let i=0;i<data.length;i+=4){
            seed=(Math.imul(seed,1664525)+1013904223)>>>0;
            const pore=4*Math.floor(seed/4294967296*width*width);
            for(let k=0;k<3;k++)data[i+k]=.16*original[i+k]+.84*original[pore+k];
          }
          m.map.rotation=.64;
          m.map.anisotropy=8;
          m.map.needsUpdate=true;
        }
        if(m?.vertexColors && m.map){
          m.color.setRGB(1.35,1.15,1);
        }
        if(m?.map && m.roughness===.5){
          m.color.setRGB(2.04,1.14,1.13);
        }
      });
      // Long soft boxes and narrow edge lights, reflected in the keywork.
      const W=768,H=384,texels=new Uint16Array(4*W*H);
      for(let y=0;y<H;y++)for(let x=0;x<W;x++){
        const u=x/W,v=y/H;
        const silk=(a,b,w,h)=>Math.exp(-(((u-a)/w)**6+((v-b)/h)**6));
        const key=1.7*silk(.69,.735,.21,.064)+4.7*silk(.68,.59,.22,.012)
          +.75*silk(.195,.53,.049,.28)+2.8*silk(.73,.232,.31,.025)
          +2.4*silk(.306,.66,.029,.23)+.8*silk(.005,.48,.026,.34);
        const cool=3.2*silk(.953,.48,.034,.35)+5*silk(.88,.46,.008,.28)
          +1.6*silk(.55,.26,.074,.17)+1.2*silk(.38,.6,.023,.21);
        const warm=3.6*silk(.119,.62,.026,.32)+1.4*silk(.433,.79,.052,.16)
          +3.6*silk(.19,.32,.16,.039)+3.5*silk(.485,.58,.007,.22);
        const fill=.028+.17*v**2;
        const rgb=[fill+key+warm+.25*cool,fill+key+.69*warm+.83*cool,fill*1.1+key+.41*warm+cool,1];
        for(let k=0;k<4;k++)texels[4*(y*W+x)+k]=T.DataUtils.toHalfFloat(rgb[k]);
      }
      const env=new T.DataTexture(texels,W,H,T.RGBAFormat,T.HalfFloatType);
      env.mapping=T.EquirectangularReflectionMapping;
      env.needsUpdate=true;
      scene.environment=env;
      scene.environmentIntensity=.51;
      for(let [x,y,z,color,strength] of [[-.7,.9,-.3,0xffbc66,4.7],[1,.35,-.5,0x89f8ff,5],[-.49,.54,.71,0xffd2a4,.095]]){
        const lamp=new T.DirectionalLight(color,strength);
        lamp.position.set(x,y,z);scene.add(lamp);
      }
      scene.background = null;
      for(const name of ["concert","backdrop"]) stage.getObjectByName(name).visible=false;
      renderer.shadowMap.enabled=true;
      renderer.shadowMap.type=T.PCFShadowMap;
      window.expose = async ({h,start,end,reach,tilt,roll,near,far,ev})=>{
        const w=1200;
        renderer.toneMappingExposure=ev;
        // Optical axis through the near endpoint. Project the far endpoint
        // onto its mark with a shifted lens, preserving physical dimensions.
        const a = T.MathUtils.degToRad(tilt), b = T.MathUtils.degToRad(roll);
        const axis = Math.sign(near-far), span = Math.abs(near-far)*.001;
        const eye = new T.Vector3(axis*Math.cos(a),Math.sin(a)*Math.cos(b),Math.sin(a)*Math.sin(b));
        const across = new T.Vector3(-axis,0,0).projectOnPlane(eye).normalize();
        const up = eye.clone().cross(across);
        stage.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across,up,eye)).invert();
        const dx=end[0]-start[0], dy=end[1]-start[1];
        stage.quaternion.premultiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1), Math.atan2(-dy,dx)));
        stage.position.set(-near*.001,0,0).applyQuaternion(stage.quaternion);
        const focal = Math.hypot(dx,dy)*(reach+span*Math.cos(a))/(span*Math.sin(a));
        const camera = new T.PerspectiveCamera(T.MathUtils.radToDeg(2*Math.atan(h/(2*focal))),w/h,.01,3);
        camera.position.z=reach;
        camera.setViewOffset(w,h,w/2-start[0],h/2-start[1],w,h);
        renderer.setDrawingBufferSize(w,h,3);
        await renderer.renderAsync(scene,camera);
        await renderer.renderAsync(scene,camera);
        return canvas.toDataURL();
      };
    },{geometry:index.geometry,sample});
    const score=await readLayer(music,400,"score");
    const url = await page.evaluate(s=>window.expose(s),shot);
    if(pageError) throw pageError;
    const plate=await readLayer(url,1200,"oboe");
    const shadow=await sharp(plate).linear([0,0,0,.77],[0,4,12,0]).blur(16).png().toBuffer();
    return {plate,shadow,score};
  }finally{await browser.close();}
}

const faces=[["Display","fraunces-normal"],["Italic","fraunces-italic"],["Sans","inter-normal"]]
  .map(([name,file])=>({name,data:readFileSync(resolve(scratch,file+".ttf"))}));
const cream="#fff4db",honey="#ffd080",aqua="#84ebdf";
const path=(d,stroke,strokeWidth=1,opacity=1)=>h("path",{d,stroke,strokeWidth,opacity,fill:"none"});
const solid=(d,fill)=>h("path",{d,fill});
// Sweep the 64 taps up behind the keys. Each line follows one pressure
// history, normalized to that tap's peak and ending at the photographed pose.
function field(height){
  const lines=[];
  for(let j=0;j<64;j++){
    const samples=rows.slice(173,pose+1).map(r=>r[51+j]);
    const peak=Math.max(...samples.map(Math.abs));
    const pts=samples.map((p,i)=>{
      const t=i/(samples.length-1), s=j/63;
      const wave=71*p/peak;
      return [116+1220*t+56*Math.sin(s*3+t*5),
        (424-608*t+452*s+385*s**3*t+91*Math.sin(10*t-4*s)+wave)*height/630];
    });
    let d="M"+pts[0].join(" ");
    for(let i=1;i<pts.length;i++){
      const a=pts[i-2]||pts[i-1], b=pts[i-1], c=pts[i], e=pts[i+1]||pts[i];
      const pt=(x,y)=>x.toFixed(2)+" "+y.toFixed(2);
      d+="C"+pt(b[0]+(c[0]-a[0])/6,b[1]+(c[1]-a[1])/6)+" "+
        pt(c[0]-(e[0]-b[0])/6,c[1]-(e[1]-b[1])/6)+" "+pt(...c);
    }
    lines.push(path(d,j<24?"#ffb656":j<34?"#ffe2a4":"#64f3ea",j%16===0?1.55:1,j%16===0?.92:.67));
  }
  return lines;
}

// A light dusting of gold in the stage light. Keep the typography clear.
function lights(height){
  let seed=1013;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223)>>>0)/4294967296;
  const dots=[];
  for(let i=0;i<330;i++){
    const x=375+825*random(), y=height*random();
    if(x<562 && y>100) continue;
    const r=.38+1.5*random()**6;
    dots.push(h("circle",{cx:x,cy:y,r,fill:y<height*.6?"#ffe0a0":"#87ffe8",opacity:.18+.58*random()}));
  }
  return dots;
}

async function cover(name,height){
  const short=height===600;
  const rect=(x,y,w,hgt)=>({display:"flex",position:"absolute",left:x,top:y,width:w,height:hgt});
  const layer=background=>h("div",{style:{...rect(0,0,1200,height),background}});
  const svg=(x,y,w,ht,...children)=>h("svg",{width:w,height:ht,viewBox:"0 0 "+w+" "+ht,
    style:rect(x,y,w,ht),fill:"none"},...children);
  const label=(value,x,y,fontFamily,fontSize,color,letterSpacing=0)=>h("div",{style:{
    display:"flex",position:"absolute",left:x,top:y,fontFamily,fontSize,letterSpacing,color,lineHeight:1}},value);
  const image=(buffer,x,y,w,hgt)=>h("img",{src:"data:image/png;base64,"+buffer.toString("base64"),
    width:w,height:hgt,style:rect(x,y,w,hgt)});
  // Release the 3× WebGPU targets before reframing for the shorter card.
  const {plate,shadow,score}=await photograph({h:height,start:short?[1086,83]:[1090,88],
    end:short?[695,540]:[692,563],tilt:27,roll:11,reach:.198,ev:.79,near:0,far:225});
  // Fine grain breaks up banding in the large areas between contours.
  const grain=Buffer.alloc(1200*height*4);
  let seed=1723;
  for(let i=0;i<grain.length;i+=4){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    grain[i]=grain[i+1]=grain[i+2]=seed>>>31?255:0;
    grain[i+3]=(seed>>>16)%10;
  }
  const paper=await sharp(grain,{raw:{width:1200,height,channels:4}}).png().toBuffer();
  const card=h("div",{style:{display:"flex",position:"relative",width:1200,height,
      overflow:"hidden",backgroundColor:"#060e19"}},
    layer("radial-gradient(ellipse 550px 450px at 80% 69%,#11a598 0%,#033d42 48%,rgba(14,38,58,0) 100%)"),
    layer("radial-gradient(ellipse 455px 412px at 69% 23%,#ffae49 0%,rgba(165,56,34,.59) 47%,rgba(102,21,42,0) 100%)"),
    svg(0,0,1200,height,...field(height)),
    layer("linear-gradient(90deg,#080d1e 0%,rgba(15,17,37,.98) 24%,rgba(28,12,30,.91) 40%,rgba(48,14,28,0) 57%)"),
    layer("radial-gradient(ellipse 544px 400px at 11% 100%,rgba(9,95,100,.42) 0%,rgba(11,66,73,0) 97%)"),
    layer("radial-gradient(ellipse 130px 110px at 92% 12%,rgba(9,9,28,.88) 0%,rgba(9,9,28,0) 100%)"),
    svg(0,0,1200,height,...lights(height)),
    layer("radial-gradient(circle 52px at 52% 21%,#ffd37e 0%,rgba(255,167,71,.19) 20%,rgba(233,115,26,0) 100%)"),
    svg(596,height*.21-28,56,56,
      solid("M28 1L29 26L55 28L29 29L28 55L27 29L1 28L27 26Z",honey),
      solid("M15 15L28 26L41 15L30 28L41 41L28 30L15 41L26 28Z",cream)),
    image(paper,0,0,1200,height),
    image(shadow,0,19,1200,height),
    image(plate,0,0,1200,height),
    svg(66,short?49:54,47,42,path("M1 21H46 M2 22C9 -1 16 -1 24 21S39 43 45 20 M2 20C9 43 16 43 24 21S39 -1 45 22",honey,2.4)),
    label("FrankenSim",126,short?53:58,"Sans",30,cream,-1),
    label("J. S. BACH  ·  BWV 1013",68,short?136:147,"Sans",23,aqua,4.1),
    label("Oboe",54,short?157:172,"Display",203,cream,-7),
    svg(490,short?303:318,32,32,h("circle",{cx:16,cy:16,r:15.5,fill:honey})),
    label("Partita in A minor",64,short?355:375,"Italic",65,honey,-1.4),
    image(score,62,height-171,400,140)
  );
  const rendered=await new ImageResponse(card,{width:1200,height,fonts:faces}).arrayBuffer();
  const png=await sharp(Buffer.from(rendered)).removeAlpha().png({compressionLevel:9,adaptiveFiltering:true}).toBuffer();
  assert.ok(png.length>30000 && png.readUInt32BE(16)===1200 && png.readUInt32BE(20)===height);
  writeFileSync(resolve(out,name+".png"),png,{flag:"wx"});
  console.log(name,1200,height,png.length);
}
await cover("opengraph-image",630);
await cover("twitter-image",600);
