// From apps/instrument-lab, with an existing scratch directory and a fresh output path:
// TMPDIR="$scratch" timeout 120 node share/drums/render.mjs "$scratch/cards"
// Requires franken_threed, WebGPU Chromium and sharp. PLAYWRIGHT_PATH, CHROME_BIN
// and OG_PROJECT override the Playwright module, browser and website directory.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {existsSync, mkdirSync, writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {tmpdir} from "node:os";
import {resolve} from "node:path";
import {createServer} from "vite";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const root = resolve(import.meta.dirname, "../..");
assert(process.argv[2], "Usage: node share/drums/render.mjs NEW_OUTPUT_DIR");
const out = resolve(process.argv[2]);
const web = createRequire(resolve(process.env.OG_PROJECT || resolve(root, "../../../frankensim_website"), "package.json"));
const sharp = web("sharp");
sharp.concurrency(1);
const require = createRequire(import.meta.url);
const {chromium} = require(process.env.PLAYWRIGHT_PATH ||
  (existsSync(resolve(root, "node_modules/playwright")) ? "playwright" :
    resolve(root, "../../../franken_robotics/web/node_modules/playwright-core")));
mkdirSync(out);

// Positions in the final frame and pixels per metre at each focus. Use a
// shorter lens on the kit for 2:1 and lift the bongos independently of the title.
const cards = [
  {name:"opengraph-image", height:630, kit:[838,322,420], kettles:[252,405,273], bongos:[527,470,610]},
  {name:"twitter-image", height:600, kit:[842,305,403], kettles:[251,384,265], bongos:[530,443,590]},
];

// Read the committed model as a unit. The stage, set and generated geometry
// can be out of sync during a studio edit. Source archives use their own files.
const git = (...args) => execFileSync("git", ["--no-optional-locks", ...args], {cwd:root, encoding:"utf8"});
const revision = existsSync(resolve(root, "../../.git")) && git("rev-parse", "HEAD").trim();
const model = new Map(["stage.ts", "set.ts", "geometry.json"].map(file =>
  [resolve(root, "src/drums", file), "./src/drums/"+file]));
const server = await createServer({
  root, configFile:false, envFile:false, publicDir:false, logLevel:"error",
  cacheDir:resolve(out, ".vite"), optimizeDeps:{noDiscovery:true, include:[]},
  server:{host:"127.0.0.1", port:0, watch:null, hmr:false,
    fs:{allow:[root, resolve(root, "../../../franken_threed")]}},
  plugins:[{name:"drums-portrait", enforce:"pre",
    load(id) {
      if (revision && model.has(id)) return git("show", revision+":"+model.get(id));
    },
    transform(code, id) {
      // Expose the studio helpers only in memory, without starting the player.
      if (id === resolve(root, "src/drums/stage.ts")) return code + `
        export {T, buildSet, room, surroundingLight, loadRenderer};
        export const loadThree = () => import("three/webgpu");`;
    },
  }],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    headless:true, executablePath:process.env.CHROME_BIN,
    args:["--mute-audio", "--enable-unsafe-webgpu", "--renderer-process-limit=1",
      "--num-raster-threads=1", "--disable-background-networking", "--disable-breakpad",
      ...(process.platform === "darwin" ? ["--use-angle=metal"] : [])],
    env:{...process.env, HOME:tmpdir(), XDG_CACHE_HOME:tmpdir()},
  });
  const page = await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(silenceSpeakers);
  const url = server.resolvedUrls.local[0] + "portrait.html";
  await page.route(url, route => route.fulfill({contentType:"text/html", body:"<!doctype html><canvas></canvas>"}));
  await page.goto(url);
  await page.exposeFunction("saveCard", async (i, data) => {
    const {height, name} = cards[i];
    const png = await sharp(Buffer.from(data, "base64")).resize(1200).removeAlpha()
      .png({compressionLevel:9, adaptiveFiltering:true}).toBuffer();
    assert(png.length > 30000 && png.readUInt32BE(16) === 1200 && png.readUInt32BE(20) === height);
    writeFileSync(resolve(out, name + ".png"), png, {flag:"wx"});
    console.log(name, 1200, height, png.length);
  });
  await page.evaluate(photograph, cards);
} finally {
  await browser?.close();
  await server.close();
}

async function photograph(cards) {
  const {T, buildSet, room, surroundingLight, loadRenderer, loadThree} = await import("/src/drums/stage.ts");
  const [{createWebGPURendererClass}, three, adapter] = await Promise.all([
    loadRenderer(), loadThree(), navigator.gpu?.requestAdapter(),
  ]);
  if (!adapter) throw Error("The drums portrait requires WebGPU");
  const Renderer = createWebGPURendererClass(three, {
    visualPreset:"studio", forwardStudio:true, visualStaging:"none", autoIbl:"none",
    maxDraws:512, firstAdapter:{gpu:navigator.gpu, adapter},
  });
  const canvas = document.querySelector("canvas");
  const renderer = new Renderer({canvas, antialias:true, alpha:true});
  await renderer.init();
  renderer.toneMapping = T.AgXToneMapping;
  renderer.toneMappingExposure = 1.03;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;

  const scene = new T.Scene(), world = new T.Group(), studio = new T.Group();
  scene.add(world, studio);
  const openWalls = room(studio);
  const set = buildSet(world);
  for (const close of Object.values(set.vessels)) close(null);
  scene.environment = surroundingLight();
  scene.environmentIntensity = .63;

  // The room reflected in the chrome gets warm and blue strip lights.
  // Azimuth, elevation, angular half-widths and linear RGB radiance.
  const strips = [
    [-2.35,-.37,.067,.70,.12,1.96,3.74], [2.5,-.48,.24,.81,2.97,1.4,.61],
    [2.84,-.39,.029,.62,4.9,2.1,1.53], [.34,-.42,.097,.69,.35,2.65,4.56],
    [-.52,-.47,.20,.5,2.4,.88,.46], [1.43,-1.06,.77,.11,.82,.43,.25],
    [-1.72,-.91,.37,.065,2.2,.99,.45],
  ];
  const {width, height, data} = scene.environment.image;
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const a = (x/width-.5)*2*Math.PI, b = (y/height-.5)*Math.PI;
    // Flag the broad wall lamp that otherwise washes out both hi-hat discs.
    const i = 4*(y*width+x);
    const exposure = b < 0 ? .78 : 1-.93*Math.exp(-(((a+1.32)/.19)**4 + ((b-.42)/.24)**6));
    let r = T.DataUtils.fromHalfFloat(data[i])*exposure;
    let g = T.DataUtils.fromHalfFloat(data[i+1])*exposure;
    let blue = T.DataUtils.fromHalfFloat(data[i+2])*exposure;
    for (const l of strips) {
      const gain = Math.exp(-(((a-l[0])/l[2])**6 + ((b-l[1])/l[3])**6));
      r += gain*l[4]; g += gain*l[5]; blue += gain*l[6];
    }
    data[i] = T.DataUtils.toHalfFloat(r);
    data[i+1] = T.DataUtils.toHalfFloat(g);
    data[i+2] = T.DataUtils.toHalfFloat(blue);
  }
  const materials = new Set();
  studio.traverse(o => {
    if (o.isMesh) for (const m of [o.material].flat()) materials.add(m);
  });
  for (const m of materials) if (m.isMeshStandardMaterial) {
    m.color.multiply(new T.Color(.38,.48,.67));
    m.envMapIntensity *= .32;
    m.roughness = .84;
  }
  function lamp(color, intensity, x, y, z) {
    const light = new T.DirectionalLight(color, intensity);
    light.position.set(x,y,z);
    scene.add(light, light.target);
    return light;
  }
  const key = lamp(0xffd09d,1.84,-2.7,1.35,2.3);
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow, {bias:-.00016, normalBias:.0017, radius:3});
  Object.assign(key.shadow.camera, {left:-2.7, right:2.7, bottom:-2.7, top:2.7, near:.3, far:9});
  key.shadow.camera.updateProjectionMatrix();
  lamp(0x52daf5,1.75,1,.24,-2.1);
  lamp(0xff493a,1.5,3,.12,1.6);
  scene.add(new T.HemisphereLight(0xaacbff,0xff9260,.08));

  for (const [family, file, variationSettings] of [
    ["Roman", "fraunces/files/fraunces-latin-full-normal", '"wght" 580, "opsz" 90, "SOFT" 25'],
    ["Italic", "fraunces/files/fraunces-latin-full-italic", '"wght" 535, "opsz" 88, "SOFT" 25'],
    ["Sans", "inter/files/inter-latin-wght-normal", '"wght" 580'],
  ]) {
    const face = new FontFace(family, "url(/node_modules/@fontsource-variable/"+file+".woff2)", {variationSettings});
    document.fonts.add(await face.load());
  }

  const w = 1200, scale = 3;
  const copper = Object.values(set.kettles).flatMap(o => [o.g, o.base]);
  const wood = Object.values(set.bongos).map(o => o.g);
  const kit = set.g.children.filter(o => !copper.includes(o) && !wood.includes(o) && o !== set.throne);
  // The bridge and post of the bongos are batched with the kit hardware.
  wood.push(set.stands);

  async function cover({height:h, kit:drums, kettles, bongos}) {
    const short = h === 600;
    renderer.setDrawingBufferSize(w*scale, h*scale, 1);
    function layer() {
      const c = document.createElement("canvas");
      c.width = w*scale; c.height = h*scale;
      const ctx = c.getContext("2d");
      ctx.scale(scale,scale);
      return ctx;
    }
    const card = layer(), art = layer();
    function camera(target, [cx,cy,ppm], distance, yaw, tilt) {
      const fov = T.MathUtils.radToDeg(2*Math.atan(h/(2*ppm*distance)));
      const eye = new T.PerspectiveCamera(fov,w/h,.02,32);
      const focus = new T.Vector3(...target);
      eye.position.setFromSphericalCoords(distance, Math.PI/2-tilt, yaw).add(focus);
      eye.lookAt(focus);
      eye.setViewOffset(w,h,w/2-cx,h/2-cy,w,h);
      eye.updateMatrixWorld();
      return eye;
    }
    function veil(...stops) {
      const wash = card.createLinearGradient(0,0,0,h);
      for (const [at,color] of stops) wash.addColorStop(at,color);
      card.fillStyle = wash;
      card.fillRect(0,0,w,h);
    }
    function glow(x,y,rx,ry,color,edge=color.slice(0,7)+"00") {
      card.save();
      card.translate(x,y); card.scale(rx,ry);
      const pool = card.createRadialGradient(0,0,0,0,0,1);
      pool.addColorStop(0,color); pool.addColorStop(1,edge);
      card.fillStyle = pool;
      card.fillRect(-1,-1,2,2);
      card.restore();
    }
    function place(image, filter, alpha=1) {
      card.save();
      card.filter = filter;
      card.globalAlpha = alpha;
      card.drawImage(image,0,0,w,h);
      card.restore();
    }

    const seat = [.03,.65,-.24];
    const backdrop = camera(seat,[835,h*.48,445],2.8,.46,.395);
    world.visible = false;
    studio.visible = true;
    openWalls(backdrop.position);
    await renderer.renderAsync(scene,backdrop);
    card.fillStyle = "#080e18";
    card.fillRect(0,0,w,h);
    place(canvas,"blur("+3*scale+"px) saturate(80%)",.67);
    veil([0,"#060910f9"],[.51,"#061423cc"],[1,"#040a16e0"]);
    glow(1060,.33*h,412,276,"#1599b977");
    glow(320,.64*h,365,240,"#118a959a");
    glow(619,.41*h,325,272,"#db731e72");
    glow(904,.80*h,355,232,"#db571168");

    // Three portraits from the player's side. Each has its own focal length
    // so even the small wooden shells can be read at thumbnail size.
    world.visible = true;
    studio.visible = false;
    async function plate(parts, eye, left=0, right=w) {
      for (const child of set.g.children) child.visible = parts.includes(child);
      await renderer.renderAsync(scene,eye);
      art.save();
      art.beginPath(); art.rect(left,0,right-left,h); art.clip();
      art.drawImage(canvas,0,0,w,h);
      art.restore();
    }
    await plate(copper, camera([-1.705,.78,-.02],kettles,2.54,.34,.36));
    await plate(kit, camera(seat,drums,3.4,-.36,.43));
    art.shadowColor = "#0306169c";
    art.shadowOffsetX = -4*scale;
    art.shadowOffsetY = 7*scale;
    art.shadowBlur = 14*scale;
    await plate(wood, camera([1.425,.85,.02],bongos,1.05,-.45,.49),bongos[0]-185,bongos[0]+185);
    place(art.canvas,"blur("+10*scale+"px) saturate(164%) brightness(138%)",.125);
    place(art.canvas,"saturate(133%) contrast(114%)");
    // Fade the supports into shadow below the last rim.
    veil([0,"#02040b0b"],[.72,"#090c1400"],[.87,"#060b191a"],[.94,"#050b17b8"],[.983,"#050b17"]);
    glow(600,h*.49,750,535,"#00000000","#04040e28");

    const center = 255, line = short ? 60 : 65, gold = "#ffcd83";
    card.textAlign = "center";
    card.fillStyle = "#86eade"; card.font = "25px Sans"; card.letterSpacing = "6px";
    card.fillText("FRANKENSIM",center+3,line+9);
    for (const sign of [-1,1]) {
      const x = center+sign*139;
      card.strokeStyle = gold+"ab"; card.lineWidth = 1.4;
      card.beginPath(); card.moveTo(x,line); card.lineTo(x+sign*57,line); card.stroke();
      card.fillStyle = gold;
      card.beginPath(); card.moveTo(x-6,line); card.lineTo(x,line-4);
      card.lineTo(x+6,line); card.lineTo(x,line+4); card.fill();
    }
    card.font = "148px Roman"; card.letterSpacing = "-5px"; card.fillStyle = "#fff4dd";
    card.fillText("Drums",center-4,short ? 195 : 204);
    card.font = "100px Italic"; card.letterSpacing = "-2px"; card.wordSpacing = "9px";
    card.fillStyle = gold;
    card.fillText("and kettles",center-4,short ? 284 : 294);
    return card.canvas.toDataURL().split(",")[1];
  }
  try {
    for (const [i, card] of cards.entries()) await window.saveCard(i, await cover(card));
  } finally {
    renderer.dispose();
  }
}
