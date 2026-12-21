// G3. Run against the built studio with node tests/flute-browser.mjs <studio URL>
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { silenceSpeakers } from './silent-speakers.mjs';

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROME,
  args:['--mute-audio','--renderer-process-limit=1','--enable-unsafe-webgpu','--use-angle=metal']});
try{
  const page=await browser.newPage({viewport:{width:1440,height:970},
    userAgent:'frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)'});
  const errors=[],captures=[];
  page.on('pageerror',err=>errors.push(err.message));
  page.on('request',r=>{if(/\/lens-\d+\.bin/.test(r.url()))captures.push(r.url());});
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(()=>{
    // Observe the real source. Even an immediate stop/start at the same
    // cursor must fail, as must disconnecting it without stopping it.
    const proto=AudioBufferSourceNode.prototype;
    window.calls=[];
    for(const method of ['start','stop','disconnect']){
      const original=proto[method];
      proto[method]=function(...args){
        calls.push(method);
        if(method==='start')window.track=this;
        return original.apply(this,args);
      };
    }
  });
  await page.goto(process.argv[2],{waitUntil:'domcontentloaded'});
  await page.waitForSelector('#concert:enabled',{timeout:90000});
  const views=page.locator('#views button');
  assert.equal(await views.count(),10);
  await page.click('#play');
  await page.waitForFunction(()=>document.querySelector('#seek').valueAsNumber>2);
  const position=()=>page.evaluate(()=>document.querySelector('#seek').valueAsNumber);
  const picture=()=>page.evaluate(()=>{
    const plot=document.querySelector('#physics');
    return plot.hidden?document.querySelector('#stage canvas').dataset.frame:plot.toDataURL();
  });
  for(const width of [1440,390]){
    await page.setViewportSize({width,height:900});
    for(const i of [4,5,8,6,7,9,1,2,3,0]){
      const view=views.nth(i);
      await view.click();
      assert.equal(await view.getAttribute('aria-pressed'),'true');
      if(i===4&&width===390)await page.click('#section');
      const before=await position(),initial=await picture();
      await page.waitForFunction(t=>document.querySelector('#seek').valueAsNumber>t+.14,before,{timeout:4000});
      assert.ok(await picture()!==initial,'Frozen '+await view.textContent());
      if(await page.isVisible('#stage')){
        // A native node can silently bypass temporal AA, shadow cascades
        // and still accumulation while the preset label stays unchanged.
        const surface=page.locator('#stage canvas');
        await page.waitForFunction(()=>{
          const c=document.querySelector('#stage canvas');
          return c.dataset.presented&&c.style.visibility!=='hidden';
        });
        const state=await surface.evaluate(c=>({...c.dataset,w:c.width,h:c.height,
          cssW:c.clientWidth,cssH:c.clientHeight}));
        assert.ok(state.w>=state.cssW&&state.h>=state.cssH);
        if(state.renderer.includes('FrankenThreeD')){
          assert.ok(state.refinement&&state.refinement!=='node-frame',state.refinement);
          assert.equal(state.depth,'depth32float');
        }else assert.match(state.renderer,/WebGL 2/);
      }
      assert.equal(await page.getAttribute('#play','aria-label'),'Pause');
      assert.deepEqual(await page.evaluate(()=>[track.context.state,...calls]),['running','start']);
      assert.deepEqual(captures,[]);
    }
    console.log(width,'all ten views advanced on one source at',await position());
  }
  await views.nth(8).click();
  await page.click('#zoom button:first-child');
  assert.deepEqual(await page.evaluate(()=>calls),['start']);
  await page.click('#zoom button:last-child');
  await page.waitForSelector('#instant:visible');
  assert.equal(await page.getAttribute('#play','aria-label'),'Play');
  await page.click('#play');
  assert.equal(await views.nth(8).getAttribute('aria-pressed'),'true');
  assert.deepEqual(await page.evaluate(()=>calls),['start','stop','disconnect','start']);
  assert.equal(await page.textContent('#scene-error'),'');
  assert.deepEqual(errors,[]);
}finally{await browser.close();}
