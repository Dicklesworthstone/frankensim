// Browser regression for the public page. Set PLAYWRIGHT_PROJECT to an existing
// Playwright installation; this test does not add a runtime dependency to the app.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { familyFor } from './studies.ts';
import { silenceSpeakers } from '../tests/silent-speakers.mjs';

const require = createRequire(resolve(process.env.PLAYWRIGHT_PROJECT || process.cwd(), 'package.json'));
const imported = await import(pathToFileURL(require.resolve('playwright')).href);
const { chromium, webkit } = imported.chromium ? imported : imported.default;
const url = process.argv[2] || 'http://127.0.0.1:5273/music-plan/';
const output = process.argv[3];
// Element captures can include viewport-fixed chrome halfway down a tall image.
// Omit it only for section captures; hero screenshots retain the actual header.
const sectionCapture = { style: '.masthead, .skip { visibility: hidden !important; }' };
if (output) await mkdir(output, { recursive: true });
// Check the served snapshot, which stays stable while the source author edits.
// Deployment additionally compares this hash with the finalized source file.
const sourceResponse = await fetch(new URL('technical-plan.md', url), { headers: { 'User-Agent': 'frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)' } });
assert.equal(sourceResponse.status, 200);
const source = await sourceResponse.text();
const expected = source.split('## Appendix E')[1].split('\n').filter(line => /^\| .+ \| [SML] \| /.test(line)).length;
const digest = createHash('sha256').update(source).digest('hex');

for (const [name, engine] of [['chromium', chromium], ['webkit', webkit]]) {
  if(process.env.MUSIC_PLAN_BROWSER && process.env.MUSIC_PLAN_BROWSER!==name)continue;
  // The test presses the listening room's play controls: nothing may reach the speakers.
  // Headless Chromium otherwise draws WebGL in software: on this Mac, minutes of every core instead of 27 s.
  const gpu = process.platform === 'darwin' ? ['--use-angle=metal'] : [];
  const browser = await engine.launch(name === 'chromium' ? { args: ['--mute-audio', ...gpu] } : {});
  try {
    for (const width of [1440, 390]) {
      if(process.env.MUSIC_PLAN_WIDTH && Number(process.env.MUSIC_PLAN_WIDTH)!==width)continue;
      const page = await browser.newPage({ viewport: { width, height: 960 }, reducedMotion: 'reduce', extraHTTPHeaders:{'User-Agent':'frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)'} });
      await page.addInitScript(silenceSpeakers);
      const errors = [];
      const beadRequests=[];
      page.on('request',request=>{if(/\/assets\/bead-updates-[a-f0-9]+\.json$/.test(new URL(request.url()).pathname))beadRequests.push(request.url());});
      let cancelledBeacons = 0;
      page.on('pageerror', error => errors.push(String(error)));
      page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
      page.on('requestfailed', request => {
        const failed = new URL(request.url());
        const reason = request.failure()?.errorText || 'unknown network failure';
        // The hosting zone injects its RUM beacon. Navigation cancels an in-flight
        // beacon in WebKit; only that exact endpoint/cancellation is expected.
        if (failed.origin === new URL(url).origin && failed.pathname === '/cdn-cgi/rum' && /cancel|abort/i.test(reason)) {
          cancelledBeacons++;
          return;
        }
        errors.push(`${request.url()}: ${reason}`);
      });
      const response = await page.goto(url);
      assert.equal(response.status(), 200);
      await page.locator('#work-total').filter({ hasText: `${expected} defined work items` }).waitFor();
      assert.equal(await page.locator('html').getAttribute('data-plan-hash'), digest);
      const download = await page.request.get(new URL('technical-plan.md', url).href);
      assert.equal(download.status(), 200);
      assert.equal(createHash('sha256').update(await download.body()).digest('hex'), digest);
      for (const [selector, height] of [['meta[property="og:image"]', 630], ['meta[name="twitter:image"]', 600]]) {
        const cardUrl = new URL(await page.locator(selector).getAttribute('content'));
        assert.equal(cardUrl.origin, 'https://frankensim.org');
        assert.match(cardUrl.pathname, /^\/music-plan\/assets\/(share|twitter)-[a-f0-9]{12}\.png$/);
        const card = await page.request.get(new URL(cardUrl.pathname, url).href);
        assert.equal(card.status(), 200);
        assert.match(card.headers()['content-type'], /image\/png/);
        const bytes = await card.body();
        assert.ok(bytes.length > 20_000);
        assert.ok(bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])));
        assert.equal(bytes.readUInt32BE(16), 1200);
        assert.equal(bytes.readUInt32BE(20), height);
      }
      await page.evaluate(() => document.fonts.ready);
      const cta = await page.locator('#listening-begin').boundingBox();
      assert.ok(cta.y + cta.height < 844, `Hero CTA below the first 844px at ${width}px`);
      await page.locator('#listening-room[data-ready="true"]').waitFor();
      assert.equal(beadRequests.length,0,'Detailed task data loaded before approaching the roadmap');
      await page.locator('#listening-canvas[data-rendered="true"]').waitFor();
      assert.equal(await page.locator('#listening-component option').count(),32);
      assert.equal(await page.locator('#listening-rms').innerText(),'0.202');
      assert.equal(await page.locator('#listening-play').getAttribute('aria-pressed'),'false');
      await checkAccessibility('native piano pressure score');
      if(output&&name==='chromium')await page.screenshot({path:resolve(output,`listening-hero-${width}.png`)});
      await page.locator('[data-listening-view="body"]').click();
      assert.equal(await page.locator('#listening-room').getAttribute('data-view'),'body');
      assert.match(await page.locator('#listening-geometry-count').innerText(),/3536 exported vertices/);
      await checkAccessibility('piano source geometry');
      if(output&&name==='chromium')await page.locator('.listening-theatre').screenshot({path:resolve(output,`listening-geometry-${width}.png`),...sectionCapture});
      await page.locator('[data-listening-view="score"]').click();
      await page.locator('[data-blend="0"]').click();
      assert.equal(await page.locator('#listening-rms').innerText(),'0.109');
      const soloWave=await page.locator('#listening-wave-path').getAttribute('d');
      await page.locator('#listening-blend').fill('50');
      assert.equal(await page.locator('#listening-blend-value').innerText(),'50%');
      assert.notEqual(await page.locator('#listening-wave-path').getAttribute('d'),soloWave);
      await page.locator('#listening-component').selectOption('31');
      assert.match(await page.locator('#listening-component-name').innerText(),/31 residual modes/);
      await page.locator('#listening-time').fill('2.599');
      assert.equal(await page.locator('#listening-window').innerText(),'2580.0–2600.0 ms');
      assert.ok(!(await page.locator('#listening-wave-path').getAttribute('d')).includes('NaN'));
      await page.locator('#listening-component').selectOption('0');
      await page.locator('[data-blend="100"]').click();
      await page.locator('#listening-audition').click();
      // Press again inside the page, at the moment the note is seen playing: on a busy machine a click sent from
      // here can arrive after the 2.6 s note has ended by itself, and then rightly starts it again.
      await page.waitForFunction(()=>{const button=document.querySelector('#listening-audition');
        if(button.getAttribute('aria-pressed')!=='true'||!(Number(document.querySelector('#listening-room').dataset.time)>.03))return false;
        button.click();return true;});
      assert.equal(await page.locator('#listening-play').getAttribute('aria-pressed'),'false');
      await page.locator('#listening-time').fill('0.15');
      await page.locator('footer a[href="#main"]').click();
      if (width === 390) {
        const menu = page.locator('#section-menu');
        await menu.locator('summary').press('Enter');
        assert.equal(await menu.getAttribute('open'), '');
        assert.equal(await menu.locator('nav a').count(), 5);
        await menu.locator('summary').press('Escape');
        assert.equal(await menu.getAttribute('open'), null);
        await page.setViewportSize({ width: 667, height: 320 });
        await menu.locator('summary').press('Enter');
        const menuBox = await menu.locator('nav').boundingBox();
        assert.ok(menuBox.y + menuBox.height <= 320, 'Landscape menu extends below the viewport');
        await menu.locator('nav a').last().press('Shift+Tab');
        await page.keyboard.press('Tab');
        const lastLink = await menu.locator('nav a').last().boundingBox();
        assert.ok(lastLink.y + lastLink.height <= 320, 'Last menu destination is unreachable');
        await menu.locator('summary').press('Escape');
        await page.setViewportSize({ width, height: 960 });
        await menu.locator('summary').click();
        await menu.getByRole('link', { name: 'The physics', exact: false }).click();
        assert.equal(await menu.getAttribute('open'), null);
        // Keep the document alive: an immediate hard reload here can cancel
        // the legitimate lazy 3D import triggered while following the menu.
        await page.locator('footer a[href="#main"]').click();
      }
      await page.locator('#native-archive > summary').click();
      await page.locator('#cinema-canvas').scrollIntoViewIfNeeded();
      await page.locator('#cinema-canvas[data-ready="cymbal"]').waitFor();
      await page.locator('#cinema-canvas[data-rendered="true"]').waitFor();
      if(output&&name==='chromium')await page.screenshot({path:resolve(output,`cinema-hero-${width}.png`)});
      for(const exhibit of ['cymbal','drum']){
        await page.locator(`[data-cinema="${exhibit}"]`).click();
        await page.locator(`#cinema-canvas[data-ready="${exhibit}"]`).waitFor();
        await page.locator('#cinema-controls').scrollIntoViewIfNeeded();
        await page.locator('#cinema-time').fill('1500');
        assert.equal(await page.locator('#motion').getAttribute('data-frame'),'1500');
        const trace=await page.locator('#cinema-trace-path').getAttribute('d');
        assert.ok(trace.length>1000&&!trace.includes('NaN'));
        if(exhibit==='drum'){
          await page.locator('[data-head="1"]').click();assert.match(await page.locator('#cinema-point').innerText(),/Lower head/);
          assert.equal(await page.locator('#cinema-mode option').count(),4);
          await page.locator('[data-head="0"]').click();
        }
        const tracked=await page.locator('#cinema-point').innerText();
        await page.locator('#cinema-probe').click();assert.notEqual(await page.locator('#cinema-point').innerText(),tracked);
        await page.locator('#cinema-mode').selectOption('1');assert.equal(await page.locator('#cinema-mode').inputValue(),'1');
        assert.notEqual(await page.locator('#cinema-trace-path').getAttribute('d'),trace);
        await page.locator('#cinema-mode').selectOption('-1');
        await page.locator('#cinema-wire').click();assert.equal(await page.locator('#cinema-wire').getAttribute('aria-pressed'),'true');
        await page.locator('#cinema-wire').click();
        await checkAccessibility(`native ${exhibit} replay`);
        if(output&&name==='chromium')await page.locator('#motion').screenshot({path:resolve(output,`cinema-${exhibit}-${width}.png`),...sectionCapture});
      }
      await page.locator('#cinema-play').click();assert.equal(await page.locator('#cinema-play').getAttribute('aria-pressed'),'true');
      await page.waitForFunction(()=>Number(document.querySelector('#motion').dataset.frame)>1500);
      await page.locator('#cinema-play').click();assert.equal(await page.locator('#cinema-play').getAttribute('aria-pressed'),'false');
      const pausedFrame=await page.locator('#motion').getAttribute('data-frame');await page.waitForTimeout(120);assert.equal(await page.locator('#motion').getAttribute('data-frame'),pausedFrame,'Paused native replay still advances');
      await page.locator('#overture-stage').scrollIntoViewIfNeeded();
      await page.locator('#overture-stage[data-ready="true"]').waitFor();
      assert.equal(await page.locator('#overture-canvas').getAttribute('data-renderer'),'webgl');
      if (output && name === 'chromium') await page.screenshot({ path: resolve(output, `hero-${width}.png`) });
      assert.equal(await page.locator('#overture-chapters button').count(),5);
      const portrait=await page.locator('#overture-canvas').screenshot();
      await page.locator('#overture-begin').click();
      assert.equal(await page.locator('#overture-chapters [data-chapter="1"]').getAttribute('aria-pressed'),'true');
      assert.match(await page.locator('#overture-title').innerText(),/player/);
      assert.ok(!portrait.equals(await page.locator('#overture-canvas').screenshot()),'Guided camera did not change');
      for(let chapter=0;chapter<5;chapter++){
        await page.locator(`#overture-chapters [data-chapter="${chapter}"]`).click();
        assert.equal(await page.locator(`#overture-chapters [data-chapter="${chapter}"]`).getAttribute('aria-pressed'),'true');
        const id=(await page.locator('#overture-work').getAttribute('href')).replace('#work-','');
        assert.ok(source.includes(`| ${id} |`),`Unresolved portrait work link ${id}`);
        if(chapter===2){await page.locator('#overture-angle').fill('90');assert.equal(await page.locator('#overture-modulus').innerText(),'0.93');await page.locator('#overture-angle').fill('0');}
        if(chapter===3)assert.equal(await page.locator('#overture-exchange').isVisible(),true);
        if(chapter===2||chapter===3)await checkAccessibility(`portrait chapter ${chapter}`);
      }
      await page.locator('#overture-chapters [data-chapter="0"]').click();
      await page.locator('#overture-contours').click();
      assert.ok((await page.locator('#overture-profile-line').getAttribute('d')).length>100);
      const sectionWidth=await page.locator('#overture-section-width').innerText();
      await page.locator('#overture-section').fill('0.75');assert.notEqual(await page.locator('#overture-section-width').innerText(),sectionWidth);
      assert.ok(!(await page.locator('#overture-profile-line').getAttribute('d')).includes('NaN'));
      if(output&&name==='chromium')await page.locator('#overture-stage').screenshot({path:resolve(output,`overture-survey-${width}.png`)});
      await page.locator('#overture-contours').click();
      if(name==='chromium'&&width===1440&&await page.locator('#overture-expand').isVisible()){
        await page.locator('#overture-expand').click();
        await page.waitForFunction(()=>document.fullscreenElement?.id==='overture-stage');
        await page.locator('#overture-expand').click();
        await page.waitForFunction(()=>!document.fullscreenElement);
      }
      await page.locator('#physics-bench > summary').click();
      await page.locator('#resonance-canvas').scrollIntoViewIfNeeded();
      await page.locator('#resonance-canvas[data-rendered="true"]').waitFor();
      assert.equal(await page.locator('#resonance-canvas').getAttribute('data-renderer'),'webgl');
      assert.equal(await page.locator('#resonance-modes button').count(),6);
      assert.equal(await page.locator('#resonance-frequency').innerText(),'149.1');
      for(const kind of ['membrane','string','plate','air']){
        await page.locator(`[data-resonator="${kind}"]`).click();
        assert.equal(await page.locator(`[data-resonator="${kind}"]`).getAttribute('aria-pressed'),'true');
        await page.locator('.resonance-art').scrollIntoViewIfNeeded();
        const artBox=await page.locator('.resonance-art').boundingBox();
        assert.ok(artBox.y>=59&&artBox.y+artBox.height<=961,`${width}px: stage is outside the viewport beside its controls (${JSON.stringify(artBox)})`);
        const frequency=parseFloat(await page.locator('#resonance-frequency').innerText());
        await page.locator('#resonance-size').fill('1.25');
        const larger=parseFloat(await page.locator('#resonance-frequency').innerText());
        assert.ok(Math.abs(larger/frequency-(kind==='plate'?.64:.8))<.003);
        await page.locator('#resonance-size').fill('1');
        if(output&&name==='chromium')await page.locator('.resonance-art').screenshot({path:resolve(output,`resonance-${kind}-${width}.png`)});
        if(kind==='string'||kind==='air'){
          await page.waitForFunction(()=>Array.from(document.querySelectorAll('#resonance-labels button')).every(b=>b.style.left&&b.style.top));
          const pins=await page.locator('#resonance-labels button').evaluateAll(buttons=>buttons.map(b=>{const r=b.getBoundingClientRect();return {x:r.x,y:r.y,right:r.right,bottom:r.bottom};}));
          for(let i=0;i<pins.length;i++)for(let j=i+1;j<pins.length;j++)assert.ok(pins[i].right<=pins[j].x||pins[j].right<=pins[i].x||pins[i].bottom<=pins[j].y||pins[j].bottom<=pins[i].y,`${kind}: projected mode targets overlap`);
        }
      }
      await page.locator('[data-resonator="membrane"]').click();
      await page.locator('[data-strike="centre"]').click();
      assert.match(await page.locator('#resonance-modes button').nth(1).innerText(),/Not excited/);
      await page.locator('#resonance-modes button').nth(1).press('Enter');
      assert.equal(await page.locator('#resonance-modes button').nth(1).getAttribute('aria-pressed'),'true');
      assert.equal(await page.locator('#resonance-modes button').nth(1).evaluate(b=>document.activeElement===b),true,'Mode selection lost keyboard focus');
      assert.match(await page.locator('#resonance-frequency-label').innerText(),/selected resonance/);
      await page.locator('#resonance-mix').click();
      await page.locator('[data-strike="off"]').click();
      await page.locator('#resonance-time').fill('8');
      const responseBefore=await page.locator('#resonance-canvas').screenshot();
      await page.locator('#resonance-time').fill('11');
      assert.ok(!responseBefore.equals(await page.locator('#resonance-canvas').screenshot()),'Analytic response did not change with time');
      await page.locator('#resonance-play').click();
      assert.equal(await page.locator('#resonance-play').getAttribute('aria-pressed'),'false');
      await page.waitForFunction(()=>document.querySelector('#resonance-time-value').textContent==='12.0 ms');
      await page.locator('#resonance-audio').click();
      await page.locator('#resonance-audio-note').filter({hasText:'Sound on'}).waitFor();
      await page.locator('#resonance-audio').click();
      assert.equal(await page.locator('#resonance-audio').getAttribute('aria-pressed'),'false');
      if(name==='chromium'&&width===1440){
        await page.emulateMedia({reducedMotion:'no-preference'});
        await page.locator('#resonance-play').click();
        await page.waitForFunction(()=>Number(document.querySelector('#resonance-time').value)>.1);
        await page.locator('#resonance-play').click();
        assert.equal(await page.locator('#resonance-play').getAttribute('aria-pressed'),'false');
        await page.emulateMedia({reducedMotion:'reduce'});
      }
      await page.locator('#resonance-unfold').click();
      await page.locator('#resonance-labels button').nth(3).click();
      assert.equal(await page.locator('#resonance-modes button').nth(3).getAttribute('aria-pressed'),'true');
      await page.locator('#resonance-mix').click();
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,'Resonance layout overflows');
      await page.locator('#grain-angle').fill('90');
      assert.equal(await page.locator('#grain-stiffness').innerText(),'0.93');
      assert.equal(await page.locator('#grain-frequency').innerText(),'28%');
      if(output&&name==='chromium')await page.locator('#material-laboratory').screenshot({...sectionCapture,path:resolve(output,`material-${width}.png`)});
      await page.locator('#grain-angle').fill('0');
      assert.equal(await page.locator('#grain-stiffness').innerText(),'11.88');
      await page.getByRole('button', { name: 'All instruments', exact: true }).click();
      await page.locator('#studio-canvas[data-renderer]').waitFor();
      assert.equal(await page.locator('#studio-canvas').getAttribute('data-renderer'), 'webgl');
      async function checkAccessibility(state) {
        if(!process.env.MUSIC_PLAN_AXE)return;
        if(!await page.evaluate(()=>Boolean(window.axe)))await page.addScriptTag({path:process.env.MUSIC_PLAN_AXE});
        const result=await page.evaluate(async()=>window.axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21aa']}}));
        assert.deepEqual(result.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))})),[],`${name} ${width}px: ${state} accessibility`);
      }
      await checkAccessibility('opening, material lesson and default atlas');
      const choices = page.locator('#instrument-list button');
      const count = await choices.count();
      assert.ok(count >= 20);
      const captured = new Set();
      const modesChecked = new Set();
      for (let i = 0; i < count; i++) {
        await choices.nth(i).click();
        assert.equal(await choices.nth(i).getAttribute('aria-pressed'), 'true');
        assert.ok((await page.locator('#instrument-detail h3').innerText()).length > 0);
        const family = familyFor(await choices.nth(i).getAttribute('data-instrument'));
        assert.equal(await page.locator('#studio-canvas').getAttribute('data-family'), family);
        assert.equal(await page.locator('.study-tabs button').count(), 3);
        assert.ok(await page.locator('#module-chain button').count() >= 3);
        assert.ok(await page.locator('#anatomy-pins button').count() >= 2);
        if (!modesChecked.has(family)) {
          await page.locator('[data-observatory="blueprint"]').click();
          assert.equal(await page.locator('#blueprint-nodes button').count(),await page.locator('#module-chain button').count());
          await page.locator('#blueprint-nodes button').last().click();
          assert.equal(await page.locator('#blueprint-reading h4').innerText(),await page.locator('#module-reading h4').innerText());
          if(family==='piano')await checkAccessibility('physical composition map');
          if(output&&name==='chromium'&&width===1440)await page.locator('#observatory-stage').screenshot({...sectionCapture,path:resolve(output,`blueprint-${family}.png`)});
          await page.locator('[data-observatory="reference"]').click();
          assert.equal(await page.locator('#studio-figure').getAttribute('data-view'), 'reference');
          assert.equal(await page.locator('#studio-figure .reference-experiment').count(), 1);
          assert.equal(await page.locator('#anatomy-leaders').isVisible(), false);
          assert.equal(await page.locator('#mode-key').isVisible(), true);
          const modeBefore = await page.locator('#studio-canvas').screenshot();
          await page.locator('#lesson-phase').fill('0.25');
          await page.locator('#lesson-phase').press('Tab');
          const modeAfter = await page.locator('#studio-canvas').screenshot();
          assert.ok(!modeBefore.equals(modeAfter), `${family} 3D reference did not respond to phase`);
          await page.locator('#lesson-phase').fill('0');
          await page.locator('#lesson-phase').press('Tab');
          if(output && name==='chromium' && width===1440)await page.locator('#observatory-stage').screenshot({...sectionCapture,path:resolve(output,`mode-${family}.png`)});
          await page.locator('[data-observatory="anatomy"]').click();
          assert.equal(await page.locator('#studio-figure .reference-experiment').count(), 0);
          await page.locator('#anatomy-pins button').last().click();
          assert.ok((await page.locator('#anatomy-reading h4').innerText()).length > 0);
          for(let movement=0;movement<4;movement++) {
            await page.locator(`[data-movement="${movement}"]`).click();
            assert.equal(await page.locator(`[data-movement="${movement}"]`).getAttribute('aria-pressed'),'true');
            assert.ok((await page.locator('#journey-reading h4').innerText()).length>0);
          }
          await page.locator('#assembly-spread').fill('0.55');
          await page.locator('#assembly-spread').press('Tab');
          assert.equal(await page.locator('#assembly-value').innerText(),'55%');
          await page.locator('#studio-reset').click();
          modesChecked.add(family);
        }
        const instrumentId=await choices.nth(i).getAttribute('data-instrument');
        if (instrumentId === 'saxophone'||instrumentId==='violin') {
          await page.locator('[data-observatory="specimen"]:not(:disabled)').waitFor();
          await page.locator('[data-observatory="specimen"]').click();
          assert.match(await page.locator('#observatory-description').innerText(),instrumentId==='violin'?/museum violin/:/Charlie Parker/);
          assert.equal(await page.locator('#anatomy-leaders').isVisible(),false);
          if(output && name==='chromium')await page.locator('#observatory-stage').screenshot({...sectionCapture,path:resolve(output,`specimen-${instrumentId}-${width}.png`)});
          if(instrumentId==='violin'){
            await checkAccessibility('museum specimen');
            await page.locator('[data-survey="contours"]').click();
            const surveyWidth=await page.locator('#survey-width').innerText();
            await page.locator('#survey-section').fill('0.75');
            assert.notEqual(await page.locator('#survey-width').innerText(),surveyWidth);
            if(output&&name==='chromium')await page.locator('#observatory-stage').screenshot({...sectionCapture,path:resolve(output,`survey-${width}.png`)});
            await page.locator('[data-survey="surface"]').click();
            const portrait=await page.locator('#studio-canvas').screenshot();
            await page.locator('[data-camera="profile"]').click();
            assert.ok(!portrait.equals(await page.locator('#studio-canvas').screenshot()),'Camera preset did not change the specimen');
            await page.locator('#studio-reset').click();
            assert.equal(await page.locator('[data-camera="portrait"]').getAttribute('aria-pressed'),'true');
          }
          await page.locator('[data-observatory="anatomy"]').click();
        }
        if (family === 'percussion') assert.equal(await page.locator('#lesson-length').inputValue(), '0.1778');
        if (family === 'voice') {
          await page.locator('#lesson-vowel').selectOption('u');
          assert.ok(parseFloat(await page.locator('#lesson-frequency').innerText()) < 400);
          await page.locator('#lesson-vowel').selectOption('a');
          assert.ok(parseFloat(await page.locator('#lesson-frequency').innerText()) > 800);
        }
        if (output && name === 'chromium' && width === 1440 && !captured.has(family)) {
          await page.locator('#studio-figure').screenshot({ ...sectionCapture, path: resolve(output, `studio-${family}.png`) });
          captured.add(family);
        }
      }
      await page.getByRole('button', { name: 'Reeds', exact: true }).click();
      await page.getByRole('button', { name: 'Armenian duduk', exact: false }).click();
      assert.equal(await page.locator('#instrument-detail h3').innerText(), 'Armenian duduk');
      await page.getByRole('button', { name: 'The materials', exact: true }).click();
      assert.equal(await page.locator('.material-card').count(), 3);
      await page.getByRole('button', { name: 'Make it real', exact: true }).click();
      assert.equal(await page.locator('.build-steps li').count(), 3);
      await page.getByRole('button', { name: 'The physics', exact: true }).click();
      for (const id of ['studio-explode','studio-cutaway','studio-hide']) {
        await page.locator(`#${id}`).click();assert.equal(await page.locator(`#${id}`).getAttribute('aria-pressed'),'true');
        await page.locator(`#${id}`).click();assert.equal(await page.locator(`#${id}`).getAttribute('aria-pressed'),'false');
      }
      for (const part of ['excitation','structure','air','all']) {
        const button = page.locator(`#studio-layers [data-physical-layer="${part}"]`);
        await button.click();assert.equal(await button.getAttribute('aria-pressed'),'true');
      }
      const closed = parseFloat(await page.locator('#lesson-frequency').innerText());
      await page.locator('#lesson-closed').selectOption('open');
      const open = parseFloat(await page.locator('#lesson-frequency').innerText());
      assert.ok(Math.abs(open - 2 * closed) < .2);
      await page.locator('#lesson-mode').fill('2');
      assert.ok(Math.abs(parseFloat(await page.locator('#lesson-frequency').innerText()) - 2 * open) < .2);
      await page.locator('#lesson-play').click(); // reduced motion steps the phase
      assert.equal(await page.locator('#lesson-play').getAttribute('aria-pressed'),'false');
      await page.locator('#studio-reset').click();
      assert.equal(await page.locator('#lesson-mode').inputValue(),'1');
      const canvas = page.locator('#studio-canvas canvas');
      const beforeOrbit = await canvas.screenshot();
      await canvas.press('ArrowRight');
      assert.ok(!beforeOrbit.equals(await canvas.screenshot()), 'Keyboard orbit did not change the view');
      if (name === 'chromium' && width === 1440) {
        await page.emulateMedia({ reducedMotion: 'no-preference' });
        await page.locator('#lesson-play').click();
        assert.equal(await page.locator('#lesson-play').getAttribute('aria-pressed'),'true');
        await page.waitForFunction(() => Number(document.querySelector('#lesson-phase').value) > .01);
        await page.locator('#lesson-play').click();
        assert.equal(await page.locator('#lesson-play').getAttribute('aria-pressed'),'false');
        await page.emulateMedia({ reducedMotion: 'reduce' });
      }
      const modules = page.locator('#module-chain button');
      for (let i=0;i<await modules.count();i++) { await modules.nth(i).click();assert.equal(await modules.nth(i).getAttribute('aria-pressed'),'true');assert.ok((await page.locator('#module-reading p').innerText()).length>30); }
      if (width === 390) {
        await page.setViewportSize({ width: 320, height: 960 });
        await modules.first().click();
        for (const chapter of ['The materials','Make it real','The physics']) {
          await page.getByRole('button', { name: chapter, exact: true }).click();
          assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),320, `${chapter}: narrow-screen overflow`);
        }
        await page.setViewportSize({ width, height: 960 });
      }
      if (output && name === 'chromium') await page.locator('#instruments').screenshot({ ...sectionCapture, path: resolve(output, `atlas-${width}.png`) });
      for (let i = 0; i < 5; i++) await page.locator('#physics-chain button').nth(i).click();
      assert.match(await page.locator('#physics-detail').innerText(), /microphone/i);
      for (let i = 0; i < 7; i++) await page.locator('#gate-list button').nth(i).click();
      assert.match(await page.locator('#gate-detail').innerText(), /phrase/i);
      if (output && name === 'chromium') {
        await page.locator('#physics').screenshot({ ...sectionCapture, path: resolve(output, `physics-${width}.png`) });
        await page.locator('#standard').screenshot({ ...sectionCapture, path: resolve(output, `gates-${width}.png`) });
      }

      await page.locator('#roadmap').scrollIntoViewIfNeeded();
      await page.locator('#roadmap[data-beads-ready="true"]').waitFor();
      assert.equal(beadRequests.length,1,'Task refinements should load once');
      const beadResponse=await page.request.get(beadRequests[0]);assert.equal(beadResponse.status(),200);
      const beadBytes=await beadResponse.body(),beadSnapshot=JSON.parse(beadBytes.toString());
      assert.equal(beadSnapshot.work.length,expected);
      assert.equal(await page.locator('html').getAttribute('data-beads-hash'),createHash('sha256').update(beadBytes).digest('hex'));
      const refinements=await page.request.get(new URL('bead-refinements.md',url).href);assert.equal(refinements.status(),200);
      assert.match(await refinements.text(),/M5\.5-W2/);assert.match(await refinements.text(),/NotEquivalent/);
      await page.locator('#work-search').fill('M5.5-W2');
      assert.equal(await page.locator('.work-id').first().innerText(),'M5.5-W2');
      await page.locator('#work-M5\\.5-W2 > summary').click();
      await page.locator('#work-M5\\.5-W2 .bead-notes > summary').click();
      await page.locator('#work-M5\\.5-W2 .bead-prose').filter({hasText:'Inconclusive'}).waitFor();
      await checkAccessibility('expanded Beads acceptance and tests');
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,'Beads prose overflows');
      const gt=beadSnapshot.work.find(row=>row.id==='X-Gt3');
      await page.locator('#work-search').fill(gt.beadId);
      assert.equal(await page.locator('.work-id').first().innerText(),'X-Gt3');
      await page.locator('#work-X-Gt3 > summary').click();
      await page.locator('#work-X-Gt3 .bead-notes > summary').click();
      assert.match(await page.locator('#work-X-Gt3 .bead-prose').innerText(), /BLOCKED keeps it open/);
      if(output&&name==='chromium'){
        await page.locator('#work-X-Gt3 .bead-prose > section > h4').last().scrollIntoViewIfNeeded();
        await page.screenshot({path:resolve(output,`beads-protocol-${width}.png`)});
      }
      await page.locator('#work-X-Gt3 .work-deps a[href="#work-M7.1-W2"]').click();
      await page.locator('#work-M7\\.1-W2[open]').waitFor();
      assert.ok(await page.locator('#work-M7\\.1-W2 .work-deps a[href="#work-X-Gt3"]').count()>0,'Reverse Beads dependency missing');
      await page.locator('#work-search').fill('no-such-instrument-zzzz');
      assert.equal(await page.locator('.work-item').count(), 0);
      assert.equal(await page.locator('#load-more').isVisible(), false);
      await page.getByRole('button', { name: 'Reset filters' }).click();
      await page.locator('#work-track').selectOption('M6');
      assert.ok((await page.locator('.work-id').allTextContents()).every(id => id.startsWith('M6.')));
      await page.getByRole('button', { name: 'Reset filters' }).click();
      await page.locator('.work-item summary').first().click();
      const expandedId = await page.locator('.work-item[open]').first().getAttribute('id');
      await page.locator(`details[id="${expandedId}"] .bead-notes > summary`).click();
      await page.locator('#load-more').click();
      assert.equal(await page.locator('.work-item').count(), Math.min(36, expected));
      assert.equal(await page.locator(`details[id="${expandedId}"]`).getAttribute('open'), '');
      assert.equal(await page.locator(`details[id="${expandedId}"] .bead-notes`).getAttribute('open'), '', 'Loading more tasks collapsed the technical notes');
      await page.locator('#work-search').fill('M6.3-W1');
      await page.locator('#work-M6\\.3-W1 > summary').click();
      if (output && name === 'chromium') await page.locator('#roadmap').screenshot({ ...sectionCapture, path: resolve(output, `roadmap-${width}.png`) });
      await page.goto(new URL('#work-M-CL-Q4', url).href);
      await page.locator('#work-M-CL-Q4[open]').waitFor();
      await page.locator('#work-M-CL-Q4 .work-deps a').first().click();
      assert.notEqual(new URL(page.url()).hash, '#work-M-CL-Q4');
      const destinationId = decodeURIComponent(new URL(page.url()).hash.slice(1));
      await page.locator(`details[id="${destinationId}"][open]`).waitFor();
      assert.equal(await page.locator('details.work-item[open]').count(), 1);
      // Previously visited anchors must reopen after search removes their row.
      const currentHash = new URL(page.url()).hash;
      await page.locator('#work-search').fill('no-such-item-zzzz');
      assert.equal(await page.locator('.work-item').count(), 0);
      await page.goto(new URL('#instruments', url).href);
      await page.goto(new URL(currentHash, url).href);
      await page.locator('details.work-item[open]').waitFor();
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
      // A fresh deep link opens before the lazy task snapshot returns. Status
      // badges above it must not push the focused task out of the viewport.
      await page.reload();
      await page.locator('#roadmap[data-beads-ready="true"]').waitFor();
      const direct=await page.locator('details.work-item[open] > summary').boundingBox();
      assert.ok(direct&&direct.y>=60&&direct.y+direct.height<=960,`Deep-linked task moved after Beads loaded: ${JSON.stringify(direct)}`);
      assert.deepEqual(errors, []);
      console.log(`${name} ${width}px: source ${digest.slice(0, 10)}, ${expected} work items; atlas, layers, gates, search, filters, pagination and dependency links passed`);
      if (cancelledBeacons) console.log(`  Hosting RUM beacon cancelled by navigation: ${cancelledBeacons} (expected)`);
      await page.close();
    }
  } finally { await browser.close(); }
}
