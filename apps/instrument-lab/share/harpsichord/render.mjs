// Render the two social cards from the local studio built by k208_build.mjs.
// node share/harpsichord/render.mjs <local-studio> <fresh-directory>
// Requires ffmpeg and Playwright (set PLAYWRIGHT_MODULE for an external install).
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import { preview } from "vite";

const [studio, output] = process.argv.slice(2);
if (!studio || !output) throw Error("Expected studio and output paths");
const root = fileURLToPath(new URL("../../", import.meta.url));
const data = join(studio, "data/k208-cantabile");
const read = (name) => readFileSync(join(data, name));
const level = JSON.parse(read("catalog.json")).find((t) => t.wood === "spruce-sitka" && !t.stagger);
const take = JSON.parse(gunzipSync(read(level.file)));

// The left and right chamber channels just after the opening A3. Use one
// scale for both curves and taper at the two ends of the printed figure.
const pcm = execFileSync("ffmpeg", [
  "-v", "error", "-threads", "1", "-i", join(data, take.assets.room.file), "-t", "0.45", "-f", "s16le", "-",
]);
const channels = [0, 1].map((ch) =>
  Array.from({ length: 1120 }, (_, i) => pcm.readInt16LE(4 * (16320 + i) + 2 * ch)),
);
const peak = Math.max(...channels.flat().map(Math.abs));
const paths = channels.map((samples) =>
  "M" + samples.map((v, i) => {
    const y = 76 - (v / peak) * 62 * Math.min(1, i / 82, (1119 - i) / 82);
    return (5 + (i * 490) / 1119).toFixed(2) + " " + y.toFixed(1);
  }).join("L"),
);
const font = (style) =>
  readFileSync(join(root, "node_modules/@fontsource-variable/fraunces/files/fraunces-latin-full-" + style + ".woff2")).toString("base64");
const regular = font("normal"), italic = font("italic");
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? "playwright");
mkdirSync(output);
const server = await preview({
  configFile: false,
  root,
  build: { outDir: resolve(studio) },
  preview: { host: "127.0.0.1", port: 0, open: false },
});
let browser;
try {
  browser = await chromium.launch({
    channel: "chromium",
    args: ["--mute-audio", "--enable-unsafe-webgpu", "--renderer-process-limit=2"],
  });
  const p = await browser.newPage({ viewport: { width: 1200, height: 630 } });
  await p.goto(server.resolvedUrls.local[0] + "harpsichord.html");
  await p.waitForSelector("#model[data-frame]");
  if (!(await p.locator("#renderer").innerText()).includes("WebGPU")) throw Error("Expected WebGPU");
  await p.locator("#seek").evaluate((slider) => {
    slider.value = "1.25";
    slider.dispatchEvent(new Event("input"));
  });
  await p.waitForFunction((id) => {
    const { frame, take } = document.querySelector("#model").dataset;
    return frame === "74" && take === id;
  }, level.id);
  await p.addStyleTag({content:`
@font-face{font-family:Card;src:url(data:font/woff2;base64,${italic});font-style:italic;font-weight:100 900}
@font-face{font-family:Card;src:url(data:font/woff2;base64,${regular});font-weight:100 900}
html,body {margin:0!important;padding:0!important;overflow:hidden!important;background:#04181a!important}
body>header,body>footer,body>main{visibility:hidden!important} #model{position:fixed!important;inset:-4px auto auto 414px!important;width:946px!important;height:697px!important;z-index:555;visibility:visible!important}
#cover{position:fixed;inset:0;z-index:556;pointer-events:none;overflow:hidden;color:#fff4d9;
background:linear-gradient(90deg,#031719 0%,#031719 35%,rgba(3,23,25,.96) 37%,rgba(3,23,25,.78) 44%,rgba(3,23,25,.08) 59%,transparent 71%),linear-gradient(0deg,#03171980,transparent 24%)}
#cover *{box-sizing:border-box}
#cover .brand{position:absolute;display:flex;align-items:center;top:61px;left:68px;gap:15px;font:600 30px Card;letter-spacing:-1px;color:#fff3ce}
#cover .brand svg{width:49px;height:49px;color:#f8c072}
#cover .brand span{font:600 15px "Inter Variable";letter-spacing:3.4px;text-transform:uppercase;color:#96c7be;border-left:1px solid #c8a87982;padding-left:21px;margin-left:6px}
#cover .word{position:absolute;left:61px;top:181px;line-height:1;font:450 103px Card;letter-spacing:-2.9px;font-variation-settings:"opsz" 125,"SOFT" 13}
#cover .sonata{position:absolute;top:312px;left:69px;color:#ffc475;font:italic 440 54px Card;letter-spacing:-1.8px;font-variation-settings:"opsz" 72}
#cover .wave{position:absolute;bottom:43px;left:58px;width:518px;height:154px}
#cover .frame{position:absolute;inset:21px;border:1px solid #ffc97873}
#cover .frame>div{position:absolute;inset:0;transform:rotate(180deg)}
#cover .frame>div:before,#cover .frame>div:after,#cover .frame:before,#cover .frame:after{content:"";position:absolute;left:-4px;top:-4px;width:7px;height:7px;transform:rotate(45deg);background:#ffc578}
#cover .frame>div:after,#cover .frame:after{top:auto;bottom:-4px}
`});
  await p.evaluate(([left, right]) => {
    const cover = document.createElement("div");
    cover.id = "cover";
    cover.innerHTML = `
      <div class="word">Harpsichord</div>
      <div class="sonata">Scarlatti · K. 208</div>
      <svg class="wave" viewBox="0 0 510 154" width="518" height="154" fill="none">
        <path d="M5 37H495 M5 57H495 M5 97H495 M5 117H495" opacity=".15" stroke="#81b8aa"/>
        <path d="M5 77H495" stroke="#f7dd96" opacity=".52"/>
        <circle cx="5" cy="76" r="4" fill="#ffd78a"/><circle cx="495" cy="76" r="4" fill="#ffd78a"/>
        <path stroke="#65e6d6" stroke-linejoin="round" stroke-width="2.35"/>
        <path stroke="#ffca72" stroke-linejoin="round" stroke-width="2.35"/>
      </svg>
      <div class="frame"><div></div></div>`;
    const lines = cover.querySelectorAll(".wave path[stroke-width]");
    lines[0].setAttribute("d", left);
    lines[1].setAttribute("d", right);
    cover.prepend(document.querySelector(".brand").cloneNode(true));
    document.body.append(cover);
  }, paths);
  await p.evaluate(() => document.fonts.ready);
  // Frame the lid and keyboard using the studio's orbit and zoom controls.
  await p.mouse.move(850, 320);
  await p.mouse.down();
  await p.mouse.move(855, 326);
  await p.mouse.up();
  await p.mouse.wheel(0, 26);
  await p.mouse.move(2, 2);
  await p.waitForTimeout(1800);
  for (const [height, name] of [[630, "opengraph-image"], [600, "twitter-image"]]) {
    await p.setViewportSize({ width: 1200, height });
    await p.waitForTimeout(300);
    writeFileSync(join(output, name + ".png"), await p.screenshot({ animations: "disabled" }), { flag: "wx" });
  }
} finally {
  await browser?.close();
  await server.close();
}
