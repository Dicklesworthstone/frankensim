// node share/trombone/render.mjs SITE/trombone PACKED_TAKES NEW_DIRECTORY
// Use the recital's own supersampled metal and its axial pressure field at
// the opening A. No recording or remotely served image enters the poster.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { createRequire } from "node:module";
import { gunzipSync } from "node:zlib";
import { silenceSpeakers } from "../../tests/silent-speakers.mjs";

const [site, pack, dest] = process.argv.slice(2);
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const browser = await chromium.launch({
  executablePath: process.env.CHROME, args: ["--mute-audio", "--renderer-process-limit=1", "--use-angle=metal"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1400, height: 760 },
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
  });
  await page.addInitScript(silenceSpeakers);
  await page.route("**/*", async r => {
    const { origin, pathname } = new URL(r.request().url());
    const name = pathname.slice(1) || "index.html";
    if (origin !== "http://127.0.0.1" || !/^(?:assets\/|data\/)?[\w.-]+\.[a-z0-9]+$/.test(name)) return r.abort();
    return r.fulfill({ path: resolve(site, name) });
  });
  await page.goto("http://127.0.0.1/");
  await page.waitForSelector("#horn[data-ready]");
  await page.addStyleTag({ content: "#scene{position:fixed;inset:0;width:1400px;height:760px}" });
  await page.evaluate(() => {
    const s = document.getElementById("scrub");
    s.value = "2.73";
    s.dispatchEvent(new Event("input"));
    return document.fonts.ready;
  });
  await page.waitForFunction(() => document.querySelector("#moment").textContent.startsWith("2.730") &&
    document.querySelector("#horn").dataset.samples === "5" && !document.querySelector("#still").hidden);
  const { rate, takes: { brass } } = JSON.parse(readFileSync(resolve(pack, "book.json")));
  const buf = gunzipSync(readFileSync(resolve(pack, brass.detail[2])));
  const words = new Int16Array(buf.buffer, buf.byteOffset, buf.length / 2);
  const [tip, body, field] = brass.scales;
  const base = tip.length * rate + body.length * rate / 48;
  // A stack of instantaneous bore profiles, 1/12000 s apart.
  const count = brass.layout.bore.length, end = .73 * rate / 4;
  const lines = Array.from({ length: 80 }, () => []);
  for (let c = 0; c < count; c++) {
    let d = 0, p = 0;
    for (let j = 0; j < end; j++) {
      d = (d + words[base + c * rate / 4 + j]) << 16 >> 16;
      p = (p + d) << 16 >> 16;
      if (j >= end - lines.length) lines[j + lines.length - end].push(field[c] * p);
    }
  }
  mkdirSync(dest);
  for (const [name, height] of [["trombone.jpg", 630], ["twitter.jpg", 600]]) {
    const data = await page.evaluate(({ lines, height }) => {
      const canvas = document.createElement("canvas");
      canvas.width = 2400; canvas.height = height * 2;
      const ctx = canvas.getContext("2d");
      ctx.scale(2, 2);
      ctx.translate(0, (height - 630) / 2);
      ctx.fillStyle = "#060e19"; ctx.fillRect(0, 0, 1200, 630);
      const glow = (x, y, r, color) => {
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, color); g.addColorStop(1, color + "00");
        ctx.fillStyle = g; ctx.fillRect(0, 0, 1200, 630);
      };
      glow(900, 180, 540, "#77311e"); glow(460, 404, 440, "#10455d");
      glow(1164, 444, 290, "#0a3643");
      const max = Math.max(...lines.flat().map(Math.abs));
      const ink = ctx.createLinearGradient(0, 0, 1200, 0);
      ink.addColorStop(0, "#ffc28c"); ink.addColorStop(.36, "#65f5ed");
      ink.addColorStop(.57, "#82bcf6"); ink.addColorStop(.77, "#ff8255"); ink.addColorStop(1, "#ffd384");
      ctx.strokeStyle = ink;
      lines.forEach((line, i) => {
        ctx.beginPath();
        const edge = !i || i === lines.length - 1;
        ctx.lineWidth = edge ? 1.4 : .7;
        ctx.globalAlpha = edge ? .74 : .28;
        const y = j => 426 - 110 * j / line.length + 1.3 * i - 157 * line[j] / max;
        const x = j => -36 + 1272 * j / (line.length - 1);
        ctx.moveTo(x(0), y(0));
        for (let j = 1; j < line.length - 1; j++) {
          ctx.quadraticCurveTo(x(j), y(j), x(j + .5), (y(j) + y(j + 1)) * .5);
        }
        ctx.stroke();
      });
      ctx.globalAlpha = 1;
      const horn = document.getElementById("still");
      ctx.shadowColor = "#050710"; ctx.shadowBlur = 35; ctx.shadowOffsetY = 18;
      ctx.filter = "saturate(1.18) contrast(1.12) brightness(1.14)";
      ctx.drawImage(horn, -190, -12, 1400, 760);
      ctx.filter = "none"; ctx.shadowColor = "transparent";
      const type = (s, x, y, font, color, space) => {
        ctx.font = font; ctx.fillStyle = color; ctx.letterSpacing = space + "px"; ctx.fillText(s, x, y);
      };
      type("Trombone", 48, 153, "575 141px Fraunces", "#fff7e6", -9);
      type("Marcello  ·  Sonata in A minor", 60, 211, "530 39px Fraunces", "#ffd08d", -1.3);
      type("FrankenSim", 934, 578, "790 39px Inter", "#fff7e6", -2);
      ctx.lineWidth = 3; ctx.strokeStyle = "#ffd08d"; ctx.beginPath();
      ctx.moveTo(862, 564); ctx.bezierCurveTo(879, 514, 902, 614, 918, 564);
      ctx.bezierCurveTo(902, 514, 879, 614, 862, 564);
      ctx.lineTo(918, 564); ctx.stroke();
      const card = document.createElement("canvas");
      card.width = 1200; card.height = height;
      const c = card.getContext("2d");
      c.imageSmoothingQuality = "high";
      c.drawImage(canvas, 0, 0, 1200, height);
      return card.toDataURL("image/jpeg", .96).split(",")[1];
    }, { lines, height });
    writeFileSync(resolve(dest, name), Buffer.from(data, "base64"), { flag: "wx" });
  }
} finally { await browser.close(); }
