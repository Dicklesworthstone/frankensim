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
assert.equal(rows.indexOf(sample),225); // maximum centre gap at 0.61875 s

// Expose the scene builder only to the in-memory Vite bundle. No changes to
// the player and no dev server, cache, or generated JS in the checkout.
async function bundle() {
  const stage = resolve(root, "src/oboeStage.ts");
  const {output} = await build({
    root, configFile:false, publicDir:false, envFile:false, logLevel:"error",
    plugins:[{name:"oboe-portrait", enforce:"pre", transform(code,id) {
      if(id===stage) return code + "\nwindow.still = {T, studio, instrument, loadRenderer, threeGPU:()=>import('three/webgpu')};";
    }}],
    build:{write:false, minify:false, rollupOptions:{input:stage}}
  });
  return new Map(output.map(item => ["/"+item.fileName, item.code || item.source]));
}

const files = await bundle();
async function photographs(shots) {
  const src = [...files.keys()].find(p => p.includes("/oboeStage-"));
  assert.ok(src);
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN,
    args:["--mute-audio","--enable-unsafe-webgpu","--renderer-process-limit=1","--num-raster-threads=2",
      ...(process.platform==="darwin"?["--use-angle=metal"]:[])]});
  try {
    const page = await browser.newPage();
    page.on("pageerror",err => console.error(String(err)));
    await page.route("**/*", route => {
      const path = new URL(route.request().url()).pathname;
      if(path==="/") return route.fulfill({contentType:"text/html",body:'<script type="module" src="'+src+'"></script>'});
      if(files.has(path)) return route.fulfill({contentType:"text/javascript",body:files.get(path)});
      return route.abort();
    });
    await page.goto("http://localhost/");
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
          m.color.setRGB(1.9,1.7,1.6);
          m.specularIntensity=.31;
          m.clearcoat=.094;
          m.clearcoatRoughness=.24;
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
          m.color.setRGB(1.7,1.3,1.18);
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
    const plates={};
    for(const shot of shots){
      const url = await page.evaluate(s=>window.expose(s),shot);
      const png = Buffer.from(url.split(",")[1],"base64");
      const plate=await sharp(png).resize(1200).png().toBuffer();
      const shadow=await sharp(plate).linear([0,0,0,.77],[0,4,12,0]).blur(shot.near?8:16).png().toBuffer();
      plates[shot.name+shot.h]={plate,shadow};
    }
    return plates;
  }finally{await browser.close();}
}

// Place the whole instrument under the type. The macro looks from the
// tip towards the upper joint. Use a wider diagonal on the shorter cover.
// Release the supersampled targets before moving to the next aspect ratio.
const plates={...await photographs([
  {name:"body",h:630,start:[624,524],end:[74,524],tilt:54,roll:-19,reach:.815,ev:.535,near:648,far:0},
  {name:"reed",h:630,start:[633,114],end:[946,596],tilt:23,roll:-8,reach:.245,ev:.8,near:0,far:252},
]), ...await photographs([
  {name:"body",h:600,start:[638,500],end:[74,500],tilt:56,roll:-19,reach:.82,ev:.535,near:648,far:0},
  {name:"reed",h:600,start:[611,103],end:[945,572],tilt:23,roll:-8,reach:.254,ev:.8,near:0,far:252},
])};
const faces=[["Display","fraunces-normal"],["Italic","fraunces-italic"],["Sans","inter-normal"]]
  .map(([name,file])=>({name,data:readFileSync(resolve(scratch,file+".ttf"))}));
const cream="#fff4db",honey="#ffd080",aqua="#84ebdf";
const path=(d,stroke,strokeWidth=1,opacity=1)=>h("path",{d,stroke,strokeWidth,opacity,fill:"none"});
const solid=(d,fill)=>h("path",{d,fill});
// Space the 64 taps radially. Angle is time and displacement from each
// ellipse is pressure, scaled to that tap's own peak. Catmull-Rom segments
// pass through the actual probe values. The last point is the pose above.
function field(height){
  const lines=[];
  for(let j=0;j<64;j++){
    const samples=rows.slice(152,226).map(r=>r[51+j]);
    const peak=Math.max(...samples.map(Math.abs));
    const pts=samples.map((p,i)=>{
      const a=(i/(samples.length-1)*1.94+.365)*Math.PI;
      const r=154+3.76*j+58*p/peak;
      return [760+r*1.37*Math.cos(a),(275+r*Math.sin(a))*height/630];
    });
    let d="M"+pts[0].join(" ");
    for(let i=1;i<pts.length;i++){
      const a=pts[i-2]||pts[i-1], b=pts[i-1], c=pts[i], e=pts[i+1]||pts[i];
      const pt=(x,y)=>x.toFixed(2)+" "+y.toFixed(2);
      d+="C"+pt(b[0]+(c[0]-a[0])/6,b[1]+(c[1]-a[1])/6)+" "+
        pt(c[0]-(e[0]-b[0])/6,c[1]-(e[1]-b[1])/6)+" "+pt(...c);
    }
    lines.push(path(d,j<14?"#ffcb73":j<36?"#8ffff4":"#67cfef",j%16===0?1.7:.86,j%16===0?.85:.49));
  }
  return lines;
}

async function cover(name,height){
  const short=height===600;
  const rect=(x,y,w,hgt)=>({display:"flex",position:"absolute",left:x,top:y,width:w,height:hgt});
  const layer=background=>h("div",{style:{...rect(0,0,1200,height),background}});
  const svg=(x,y,w,ht,...children)=>h("svg",{width:w,height:ht,viewBox:"0 0 "+w+" "+ht,
    style:rect(x,y,w,ht),fill:"none"},...children);
  const label=(value,x,y,fontFamily,fontSize,color,letterSpacing=0)=>h("div",{style:{
    display:"flex",position:"absolute",left:x,top:y,fontFamily,fontSize,letterSpacing,color,lineHeight:1}},value);
  const image=(buffer,dy=0)=>h("img",{src:"data:image/png;base64,"+buffer.toString("base64"),
    width:1200,height,style:rect(0,dy,1200,height)});
  const reed=plates["reed"+height], body=plates["body"+height];
  const corner=(x,y,s,t)=>svg(x,y,66,66,
    path(`M${s?58:8} ${t?0:66}v${t?47:-47}l${s?-11:11} ${t?11:-11}h${s?-47:47}`,honey,1.6),
    path(`M${s?50:16} ${t?21:45}v${t?18:-18}l${s?-11:11} ${t?11:-11}h${s?-18:18}`,honey,1,.8),
    solid(`M${s?58:8} ${t?52:2}l6 6l-6 6l-6 -6Z`,honey));
  const card=h("div",{style:{display:"flex",position:"relative",width:1200,height,
      overflow:"hidden",backgroundColor:"#050e1a"}},
    layer("radial-gradient(ellipse 595px 565px at 73% 51%,#18868b 0%,#0c3d4e 47%,rgba(14,38,58,0) 99%)"),
    layer("radial-gradient(ellipse 411px 315px at 61% 17%,rgba(255,178,81,.94) 0%,rgba(222,93,45,0.27) 55%,rgba(165,73,20,0) 100%)"),
    svg(0,0,1200,height,...field(height)),
    layer("linear-gradient(90deg,#050d17 0%,#061423 32%,rgba(6,20,35,.94) 41%,rgba(6,20,35,0) 66%)"),
    layer("radial-gradient(ellipse 200px 182px at 52% 18%,rgba(96,40,28,1) 0%,rgba(150,59,20,.49) 56%,rgba(123,54,20,0) 100%)"),
    layer("radial-gradient(ellipse 535px 470px at 22% 62%,rgba(12,56,70,.61) 0%,rgba(14,56,66,0) 100%)"),
    layer("radial-gradient(ellipse 379px 97px at 30% 83%,rgba(81,196,192,.31) 0%,rgba(14,56,66,0) 100%)"),
    layer("radial-gradient(ellipse 105px 55px at 9% 83%,rgba(255,191,83,.21) 0%,rgba(255,191,83,0) 100%)"),
    image(reed.shadow,20),image(body.shadow,10),
    svg(0,0,1200,height,path(`M80 22H1120M1178 80V${height-80}M1120 ${height-22}H80M22 ${height-80}V80`,honey,1,.46)),
    corner(14,14,false,false),corner(1120,14,true,false),
    corner(14,height-80,false,true),corner(1120,height-80,true,true),
    image(reed.plate),image(body.plate),
    svg(76,short?53:58,45,50,solid("M9 2L20 4L21 30H16ZM35 2L24 4L23 30H28ZM15 32H29V35H15ZM16 37H28V40H16ZM18 42H26V47H18Z",honey),
      path("M2 8L10 28 M42 8L34 28",honey,2)),
    label("FRANKENSIM",138,short?64:69,"Sans",26,cream,5.4),
    label("Oboe",64,short?96:105,"Display",198,cream,-6),
    label("Partita in A minor",73,short?294:308,"Italic",66,honey,-1),
    label("J. S. BACH",77,short?389:410,"Sans",28,aqua,4),
    svg(305,short?393:414,23,23,solid("M11 0L17 11L11 22L5 11Z",honey)),
    label("BWV 1013",373,short?389:410,"Sans",28,aqua,4)
  );
  const rendered=await new ImageResponse(card,{width:1200,height,fonts:faces}).arrayBuffer();
  const png=await sharp(Buffer.from(rendered)).removeAlpha().png({compressionLevel:9,adaptiveFiltering:true}).toBuffer();
  assert.ok(png.length>30000 && png.readUInt32BE(16)===1200 && png.readUInt32BE(20)===height);
  writeFileSync(resolve(out,name+".png"),png,{flag:"wx"});
  console.log(name,1200,height,png.length);
}
await cover("opengraph-image",630);
await cover("twitter-image",600);
