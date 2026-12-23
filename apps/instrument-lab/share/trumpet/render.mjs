// From instrument-lab, with WebGL 2 Chromium, Playwright and sharp as for the drums.
// TMPDIR="$scratch" timeout 90 node share/trumpet/render.mjs "$site40" [output-directory]
// Omit the output directory for a fresh proof under TMPDIR. Never overwrite a card.
// PLAYWRIGHT_PATH, CHROME_BIN and OG_PROJECT override the same paths as share/drums.
import assert from "node:assert/strict";
import {existsSync, mkdtempSync, readFileSync, writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {tmpdir} from "node:os";
import {resolve} from "node:path";
import {createServer} from "vite";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const root = resolve(import.meta.dirname, "../..");
assert(process.argv[2], "Usage: node share/trumpet/render.mjs SITE40 [OUTPUT_DIR]");
const site = resolve(process.argv[2]);
const out = process.argv[3] ? resolve(process.argv[3]) : mkdtempSync(resolve(tmpdir(),"trumpet-"));
const filename = resolve(out,"trumpet.jpg");
assert(!existsSync(filename), "Choose a directory without a trumpet.jpg");
const device = readFileSync(resolve(site, "device.txt"), "utf8");
const take = JSON.parse(readFileSync(resolve(site, "silver/index.json")));
const frame = 186292; // Opening call, 3.881083 s, within the vibration stored at 3.88 s.
assert.equal(take.id, "silver");
assert.equal(take.rate, 48000);
assert.equal(take.score.find(([a,b]) => a <= frame/take.rate && frame/take.rate < b)?.[2], "F5");
const web = createRequire(resolve(process.env.OG_PROJECT || resolve(root, "../../../frankensim_website"), "package.json"));
const sharp = web("sharp");
sharp.concurrency(1);
const require = createRequire(import.meta.url);
const {chromium} = require(process.env.PLAYWRIGHT_PATH ||
  (existsSync(resolve(root, "node_modules/playwright")) ? "playwright" :
    resolve(root, "../../../franken_robotics/web/node_modules/playwright-core")));

// Expose only the studio and tube helpers in memory. Never start the player.
const server = await createServer({
  root, configFile:false, envFile:false, publicDir:false, logLevel:"error",
  cacheDir:resolve(tmpdir(), "trumpet-vite"), optimizeDeps:{noDiscovery:true, include:[]},
  server:{host:"127.0.0.1", port:0, watch:null, hmr:false,
    fs:{allow:[root, resolve(root, "../../../franken_threed")]}},
  plugins:[{name:"trumpet-portrait", enforce:"pre", transform(code,id) {
    if (id === resolve(root, "src/trumpet/stage.ts")) return code + "\nexport {T, reflections};";
    if (id === resolve(root, "src/trumpet/model.ts")) return code + "\nexport {lips, WALL, PIECE};";
  }}],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    headless:true, executablePath:process.env.CHROME_BIN,
    args:["--mute-audio", "--renderer-process-limit=1", "--num-raster-threads=1",
      "--disable-background-networking", "--disable-breakpad",
      ...(process.platform === "darwin" ? ["--use-angle=metal"] : [])],
    env:{...process.env, HOME:tmpdir(), XDG_CACHE_HOME:tmpdir()},
  });
  const page = await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(silenceSpeakers);
  const url = server.resolvedUrls.local[0];
  await page.route(url+"portrait.html", route => route.fulfill({contentType:"text/html", body:"<!doctype html><canvas></canvas>"}));
  // Pages wants the current and next ten seconds. It checks both digests
  // against the index before unpacking the pressure and valve controls.
  for (const name of ["m0.gz", "m1.gz"]) {
    await page.route(url+"silver/"+name, route => route.fulfill({
      contentType:"application/octet-stream", body:readFileSync(resolve(site,"silver",name)),
    }));
  }
  await page.goto(url+"portrait.html");
  const png = await page.evaluate(photograph, {device,take,frame});
  const {data,info} = await sharp(Buffer.from(png,"base64")).resize(1200).removeAlpha()
    .jpeg({quality:96, chromaSubsampling:"4:4:4", mozjpeg:true}).toBuffer({resolveWithObject:true});
  assert(info.format==="jpeg" && info.width===1200 && info.height===630 && data.length>30000 && data.length<350000);
  writeFileSync(filename, data, {flag:"wx"});
  console.log(filename, info.width, info.height, data.length, "bytes, F5 at", frame/take.rate, "s");
} finally {
  await browser?.close();
  await server.close();
}

async function photograph({device,take,frame}) {
  const {T, reflections} = await import("/src/trumpet/stage.ts");
  const {readBore, trumpet, smoothRadius, sweep, lips, WALL, PIECE} = await import("/src/trumpet/model.ts");
  const {Pages, DRIVE} = await import("/src/trumpet/take.ts");
  const {shade, ink} = await import("/src/trumpet/plots.ts");
  const pages = await new Promise((done,fail) => {
    const p = new Pages("/silver/", take, fail);
    p.want(frame,false);
    function ready() {
      if (p.vibration(frame)) done(p);
      else requestAnimationFrame(ready);
    }
    ready();
  });
  const v = pages.vibration(frame), d = pages.controls(frame);
  const phase = (frame-v.start)/v.period;
  if (!(phase>=0 && phase<1)) throw Error("The selected sample has moved outside the stored vibration");
  const bore = readBore(device), horn = trumpet(bore,"silver"), {root,layout} = horn;
  const pistons = [d[DRIVE.p1],d[DRIVE.p2],d[DRIVE.p3]];
  if (pistons.some(x => x!==0)) throw Error("Expected the open fingering of F5");
  horn.press(pistons);
  const {air, inlet, outlet} = layout, end = bore.total, seam = end-130;
  const inner = smoothRadius(bore.chain), outer = s => inner(s)+WALL;
  const part = name => root.getObjectByName(name);
  const metal = part("Tubing").material;
  function add(g,material=metal) {
    const o = new T.Mesh(g, material);
    o.castShadow = o.receiveShadow = true;
    root.add(o);
  }
  // Use the model's sweeps at print resolution. The flexible bell is a
  // separate mesh in newer stages. Omit the inscriptions and their mount.
  part("Tubing").visible = false;
  const bellMesh = part("Bell");
  if (bellMesh) bellMesh.visible = false;
  part("Maker's mark").visible = false;
  part("Maker's plate").visible = false;
  part("Slide brace").visible = false;
  add(sweep(air,PIECE.shank+12,inlet,s => Math.max(outer(s),6.2),{pitch:1,around:64}));
  layout.loops.forEach((line,i) => add(sweep(line,0,line.length,() => bore.loops[i][0][1]+WALL+.1,{pitch:1,around:48})));
  const slit = {length:air.length, place(s) {
    const p = air.place(s);
    p.side.set(0,-.38,1).projectOnPlane(p.along).normalize();
    p.normal.crossVectors(p.side,p.along);
    return p;
  }};
  // Open the return from the valves to 130 mm behind the rim. Each ring
  // in sweep has six indices per facet. Keep both silver edges of the slot.
  const around=96, edge=10, angle=2*Math.PI*edge/around;
  const shell=sweep(slit,outlet,seam,outer,{pitch:1,around});
  shell.setIndex(Array.from(shell.index.array).filter((_,i) => {
    const j=Math.floor(i/6)%around;
    return j<around/2+edge || j>=around-edge;
  }));
  add(shell);
  // Intersect the cut plane with both radii. The exposed brass is the
  // difference. Recess the pressure surface between these two edges.
  const cutDepth=s => Math.sin(angle)*outer(s);
  const airWidth=s => Math.sqrt(inner(s)**2-cutDepth(s)**2);
  const section={length:air.length,place(s) {
    const p = slit.place(s);
    p.at.addScaledVector(p.side,-cutDepth(s));
    p.side.multiplyScalar(.48);
    return p;
  }};
  add(lips(section,outlet,seam,airWidth,s=>Math.cos(angle)*outer(s),1),part("Section").material);
  add(sweep(air,seam,end-.45,outer,{pitch:.5,around:192}));
  // A reflection inside the flare sees much less of the room when the
  // opposite wall is in the way. Test the reflected ray against the rim.
  function lightBell(camera,rim) {
    const bell = part("Bell, inside");
    bell.geometry = sweep(air,seam,end-.4,inner,{inward:true,pitch:.35,around:320});
    bell.material = metal.clone();
    bell.material.vertexColors = true;
    bell.material.clearcoat = 0;
    const {position,normal,station} = bell.geometry.attributes;
    const color = new T.BufferAttribute(new Float32Array(3*position.count),3);
    const p=new T.Vector3(),n=new T.Vector3(),r=new T.Vector3();
    for (let i=0;i<position.count;i++) {
      p.fromBufferAttribute(position,i);
      n.fromBufferAttribute(normal,i);
      r.subVectors(p,camera.position).normalize().reflect(n);
      const s=station.getX(i), d=end-s, depth=d/inner(s);
      p.sub(rim).multiplyScalar(r.x).addScaledVector(r,d);
      const clear=inner(end)*r.x-Math.hypot(p.y,p.z);
      const visible=T.MathUtils.smoothstep(clear,-11,9);
      const a = (.115+.885*visible)/(1+.3*depth**2);
      color.setXYZ(i,a,a,a);
    }
    bell.geometry.setAttribute("color",color);
  }
  const lining = part("Bore 1");
  lining.geometry = sweep(section,outlet,seam,airWidth,{open:-1,inward:true,pitch:1,around:64});
  lining.geometry.setAttribute("color",new T.BufferAttribute(new Float32Array(lining.geometry.attributes.position.count*3),3));
  lining.material = new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false});
  root.add(lining);

  // As in field() in trumpet.ts, interpolate the signed pressure at the
  // wall, then use the Tube plot's colour map on a common ±3 kPa scale.
  function paint(duct) {
    const nodes = take.places.map(([name,x],i) => ({name,x,p:v.air(phase,i)})).filter(n => n.name===duct);
    return s => {
      let i = 1;
      while (i<nodes.length-1 && nodes[i].x<s) i++;
      const a = nodes[i-1], b = nodes[i], t = T.MathUtils.clamp((s-a.x)/(b.x-a.x),0,1);
      const p = a.p*(1-t)+b.p*t;
      const [red,green,blue] = shade(p,3000);
      return new T.Color().setRGB(red/255,green/255,blue/255,T.SRGBColorSpace);
    };
  }
  horn.paint(paint("chain"),["loop1","loop2","loop3"].map(paint));
  const {color,uv} = lining.geometry.attributes;
  for (let i=0;i<color.count;i++) {
    const light=.068+1.37*Math.sin(Math.PI*uv.getY(i))**.68;
    color.setXYZ(i,color.getX(i)*light,color.getY(i)*light,color.getZ(i)*light);
  }

  const canvas = document.querySelector("canvas");
  const {GTAOPass} = await import("/node_modules/three/examples/jsm/postprocessing/GTAOPass.js");
  const renderer = new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true});
  renderer.toneMapping = T.AgXToneMapping;
  renderer.toneMappingExposure = 1.14;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene();
  scene.add(root);
  // The stage's window and candle reflections with narrow soft boxes for
  // the long silver tubes. Radiance is linear in this half-float map.
  scene.environment = reflections();
  scene.environmentIntensity = 1.08;
  const {data,width,height} = scene.environment.image;
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const u=x/width, t=y/height;
    const soft=(a,b,w,h) => Math.exp(-(((u-a)/w)**6+((t-b)/h)**6));
    const key=3.2*soft(.57,.46,.013,.35)+1.2*soft(.89,.66,.18,.025)
      +3.5*soft(.33,.31,.23,.009)+3.9*soft(.095,.52,.007,.3)+.41*soft(.51,.7,.27,.08)
      +.67*soft(.79,.12,.2,.048);
    const warm=1.8*soft(.05,.36,.012,.35)+1.9*soft(.665,.505,.009,.26)+1.2*soft(.73,.28,.17,.014)
      +2*soft(.225,.71,.016,.16);
    const cool=1.8*soft(.93,.62,.012,.27)+2*soft(.37,.56,.015,.25)+1.1*soft(.26,.175,.21,.037)
      +2.3*soft(.14,.38,.16,.018);
    const i=4*(y*width+x);
    for (const k of [0,1,2]) {
      const base=T.DataUtils.fromHalfFloat(data[i+k]);
      data[i+k]=T.DataUtils.toHalfFloat(.33*base+key+warm*[1,.56,.32][k]+cool*[.28,.58,1][k]);
    }
  }
  function lamp(x,y,z,color,strength) {
    const l = new T.DirectionalLight(color,strength);
    l.target.position.set(270,28,0);
    l.position.set(x,y,z).normalize().multiplyScalar(1200).add(l.target.position);
    scene.add(l,l.target);
    return l;
  }
  const key = lamp(.35,1,-.75,0xfff0dc,2.5);
  lamp(-.8,.35,.9,0xa9cdf5,1.25);
  lamp(.9,-.25,.4,0xffb980,.55);
  scene.add(new T.HemisphereLight(0xe9eefc,0x3a2c22,.42));
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-330,right:330,bottom:-330,top:330,near:300,far:2600});
  Object.assign(key.shadow,{bias:-.0001,normalBias:.35,radius:2.4});

  // Reflect the adjacent pipes in the valve casings.
  const casings=part("Casings");
  casings.material=metal.clone();
  const cube=new T.WebGLCubeRenderTarget(256,{type:T.HalfFloatType});
  const probe=new T.CubeCamera(4,1000,cube);
  probe.position.set(260,31,-9);
  scene.background=scene.environment;
  casings.visible=false;
  probe.update(renderer,scene);
  casings.visible=true;
  scene.background=null;
  casings.material.envMap=cube.texture;

  for (const [family,file,variationSettings] of [
    ["Display","fraunces/files/fraunces-latin-full-normal",'"wght" 584, "opsz" 90, "SOFT" 0, "WONK" 0'],
    ["Italic","fraunces/files/fraunces-latin-full-italic",'"wght" 540, "opsz" 70, "SOFT" 0, "WONK" 0'],
    ["Sans","inter/files/inter-latin-wght-normal",'"wght" 600'],
  ]) {
    const face = new FontFace(family,"url(/node_modules/@fontsource-variable/"+file+".woff2)",{variationSettings});
    document.fonts.add(await face.load());
  }

  // Shift the lens with the axis still through the bell. Distances are
  // millimetres, angles in radians, scale at the rim in pixels per mm.
  const w=1200, h=630, scale=3, distance=1890, ppm=2.974;
  const rim=air.place(end).at;
  const eye=new T.PerspectiveCamera(T.MathUtils.radToDeg(2*Math.atan(h/(2*ppm*distance))),w/h,distance-140,distance+720);
  eye.position.setFromSphericalCoords(distance,Math.PI/2-.365,Math.PI-.781).add(rim);
  eye.lookAt(rim);
  eye.rotateZ(.125);
  eye.setViewOffset(w,h,w/2-181,h/2-377,w,h);
  scene.environmentRotation.set(.039,-.145,0);
  metal.roughness=.137;
  lightBell(eye,rim);
  renderer.setDrawingBufferSize(w,h,scale);
  renderer.render(scene,eye);

  const card=document.createElement("canvas");
  card.width=w*scale; card.height=h*scale;
  const c=card.getContext("2d");
  c.scale(scale,scale);
  function glow(x,y,rx,ry,color,edge=color.slice(0,7)+"00") {
    c.save(); c.translate(x,y); c.scale(rx,ry);
    const light=c.createRadialGradient(0,0,0,0,0,1);
    light.addColorStop(0,color); light.addColorStop(1,edge);
    c.fillStyle=light; c.fillRect(-1,-1,2,2); c.restore();
  }
  c.fillStyle="#100c16"; c.fillRect(0,0,w,h);
  glow(400,100,701,494,"#691c2a82");
  glow(830,124,504,290,"#b71924c9");
  glow(391,338,346,247,"#ff933792");
  glow(728,463,633,345,"#194583ad");
  glow(140,472,327,225,"#1e5a869f");
  glow(1042,373,290,181,"#0683b5be");

  // Stack the pressure profiles of one vibration behind the instrument,
  // running from cup to bell. The first curve is the instant in the cut.
  c.lineJoin="round";
  const strip=c.createLinearGradient(0,0,w,0);
  strip.addColorStop(0,ink.brass+"8a");
  strip.addColorStop(.4,ink.brass+"cd");
  strip.addColorStop(.82,ink.low+"e9");
  strip.addColorStop(1,ink.text+"cd");
  c.strokeStyle=strip;
  for (let j=0; j<take.phases; j++) {
    const knots=[], q=j/take.phases;
    take.places.forEach(([name,s],i) => {
      if (name!=="chain") return;
      const x=1350-1530*s/end;
      const baseline=548-291*((x-180)/1080)**2+83*(q-.5);
      knots.push([x,baseline+199*v.air(phase-q,i)/v.peak]);
    });
    c.beginPath(); c.moveTo(...knots[0]);
    for (let i=1;i<knots.length;i++) {
      const a=knots[i-2]||knots[i-1], b=knots[i-1], e=knots[i], f=knots[i+1]||e;
      c.bezierCurveTo(b[0]+(e[0]-a[0])/6,b[1]+(e[1]-a[1])/6,e[0]-(f[0]-b[0])/6,e[1]-(f[1]-b[1])/6,...e);
    }
    c.lineWidth=j===0?1.8:1.25;
    c.stroke();
  }
  glow(619,320,795,485,"#0d030900","#08050a75");
  c.save();
  c.shadowColor="#0a0715bd"; c.shadowBlur=19*scale; c.shadowOffsetY=8*scale;
  c.filter="contrast(111%) saturate(118%)";
  c.drawImage(canvas,0,0,w,h);
  c.restore();

  // Contact shadows at the valves and slides. Use the same fixed sampling
  // pattern for the denoiser and the occlusion pass on every run.
  const ao = new GTAOPass(scene,eye,w*scale,h*scale,undefined,
    {radius:21,thickness:35,scale:1.5,samples:35,distanceFallOff:.45},{radius:5});
  ao.normalMaterial.side=T.DoubleSide;
  ao.pdMaterial.uniforms.tNoise.value=ao.gtaoNoiseTexture;
  ao.output=GTAOPass.OUTPUT.Denoise;
  ao.renderToScreen=true;
  ao.render(renderer);
  c.save(); c.globalAlpha=.68; c.globalCompositeOperation="multiply";
  c.drawImage(canvas,0,0,w,h); c.restore();
  ao.dispose();
  cube.dispose();
  renderer.dispose();

  c.textAlign="center";
  c.fillStyle=ink.text; c.font="40px Sans"; c.letterSpacing="-.8px";
  c.fillText("FrankenSim",1020,560);
  c.font="138px Display"; c.letterSpacing="-4.7px";
  c.fillText("Trumpet",292,148);
  c.fillStyle=ink.brass; c.font="59px Italic"; c.letterSpacing="-1.15px";
  c.fillText("Voluntary",383,228);
  return card.toDataURL().split(",")[1];
}
