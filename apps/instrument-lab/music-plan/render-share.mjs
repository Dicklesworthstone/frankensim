// Rebuild the two social cards from the same editable typography and SVG artwork.
// Requires the local Vite preview and an existing Playwright installation.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { writeFile } from 'node:fs/promises';
const require = createRequire(resolve(process.env.PLAYWRIGHT_PROJECT || process.cwd(), 'package.json'));
const imported = await import(pathToFileURL(require.resolve('playwright')).href);
const { chromium } = imported.chromium ? imported : imported.default;
const browser = await chromium.launch();
try {
  if(process.argv.includes('--listening')){
    const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:2,reducedMotion:'reduce'});
    await page.goto(process.argv[2]||'http://127.0.0.1:5273/music-plan/');
    await page.locator('#listening-room[data-ready="true"]').waitFor();
    await page.locator('#listening-canvas[data-rendered="true"]').waitFor();
    await page.addStyleTag({content:`html,body,.listening-room,.listening-theatre{background:transparent!important}#listening-canvas{position:relative!important;inset:auto!important;width:800px!important;height:650px!important;margin:0!important}.listening-theatre{height:auto!important}.listening-theatre>:not(#listening-canvas){display:none!important}`});
    await page.locator('#listening-canvas').screenshot({path:fileURLToPath(new URL('pressure-portrait.png',import.meta.url)),omitBackground:true});
    console.log('pressure-portrait.png: native piano microphone-pressure traces, 1600×1300 transparent render');
    await page.close();
  }else if(process.argv.includes('--cinema')){
    const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:2,reducedMotion:'reduce'});
    await page.goto(process.argv[2]||'http://127.0.0.1:5273/music-plan/');
    await page.locator('#native-archive > summary').click();
    await page.locator('#cinema-canvas').scrollIntoViewIfNeeded();
    await page.locator('#cinema-canvas[data-ready="cymbal"][data-rendered="true"]').waitFor();
    await page.addStyleTag({content:`html,body,.cinema,.cinema-theatre,#cinema-canvas{background:transparent!important}#cinema-canvas{position:relative!important;inset:auto!important;width:720px!important;height:720px!important;margin:0!important}.cinema-theatre{height:auto!important;min-height:0!important}.cinema-theatre>:not(#cinema-canvas){display:none!important}`});
    await page.locator('#cinema-canvas').screenshot({path:fileURLToPath(new URL('cinema-portrait.png',import.meta.url)),omitBackground:true});
    console.log('cinema-portrait.png: original native cymbal mesh, bending coordinates, 1440×1440 transparent render');
    await page.close();
  }else if(process.argv.includes('--resonance')){
    const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:2,reducedMotion:'reduce'});
    await page.goto(process.argv[2]||'http://127.0.0.1:5273/music-plan/');
    await page.locator('#physics-bench > summary').click();
    await page.locator('#resonance-canvas').scrollIntoViewIfNeeded();
    await page.locator('#resonance-canvas[data-rendered="true"]').waitFor();
    await page.addStyleTag({content:`html,body,.hero,.resonance-art,#resonance-canvas{background:transparent!important;box-shadow:none!important}#resonance-canvas{width:720px!important;height:800px!important;max-width:none!important}.resonance-art{width:720px!important;height:850px!important;border:0!important}.resonance-art>:not(#resonance-canvas){visibility:hidden!important}.resonance-canvas{inset:0!important}`});
    await page.locator('#resonance-canvas canvas').screenshot({path:fileURLToPath(new URL('resonance-portrait.png',import.meta.url)),omitBackground:true});
    console.log('resonance-portrait.png: computed Bessel modes, 1440×1600 transparent render');
    await page.close();
  }else if(process.argv.includes('--portrait')){
    const page=await browser.newPage({viewport:{width:1000,height:1100},deviceScaleFactor:2,reducedMotion:'reduce'});
    await page.goto(process.argv[2]||'http://127.0.0.1:5273/music-plan/');
    await page.locator('#instruments').scrollIntoViewIfNeeded();
    await page.locator('[data-observatory="specimen"]:not(:disabled)').waitFor();
    await page.locator('[data-observatory="specimen"]').click();
    await page.locator('[data-camera="portrait"]').click();
    await page.addStyleTag({content:`html,body,.atlas,.studio-layout,.studio-workbench,.studio-figure,.observatory-stage,#studio-canvas{background:transparent!important;box-shadow:none!important}#studio-canvas{width:720px!important;height:960px!important;max-width:none!important}.observatory-stage{width:720px!important}.studio-figure{border:0!important} .anatomy-pins,.specimen-desk,.surface-survey,.inspection-views,.stage-watermark,.stage-bottom-label,.stage-coordinate{display:none!important}`});
    await page.locator('#studio-canvas').screenshot({path:fileURLToPath(new URL('violin-portrait.png',import.meta.url)),omitBackground:true});
    console.log('violin-portrait.png: real museum mesh, 1440×1920 transparent render');
    await page.close();
  } else {
  const captures=[];
  for (const [name, height] of [['share.png', 630], ['twitter.png', 600]]) {
    const page = await browser.newPage({ viewport: { width: 1200, height }, deviceScaleFactor: 1, reducedMotion: 'reduce' });
    await page.goto(new URL('share-card.html', process.argv[2] || 'http://127.0.0.1:5273/music-plan/').href);
    await page.evaluate(() => document.fonts.ready);
    await page.locator('img').evaluate(img => img.decode());
    captures.push({name,height,bytes:await page.screenshot()});
    await page.close();
  }
  // Writing the first PNG can restart Vite because its config reads the cards.
  // Capture both pages before publishing either file into the watched tree.
  for(const capture of captures){await writeFile(fileURLToPath(new URL(capture.name,import.meta.url)),capture.bytes);console.log(`${capture.name}: 1200×${capture.height}`);}
  }
} finally { await browser.close(); }
