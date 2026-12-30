// G3. Run against the built studio with node tests/flute-browser.mjs <studio URL>
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { silenceSpeakers } from './silent-speakers.mjs';

const {chromium,webkit}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright');
const browser=process.env.FLUTE_BROWSER==='webkit'?await webkit.launch():await chromium.launch({executablePath:process.env.CHROME,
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
    // A recording still arriving plays in pieces. One that begins where the
    // piece before it ends on the audio clock belongs to the same start.
    const proto=AudioBufferSourceNode.prototype,ends=new WeakMap(),done=new WeakSet();
    let joint;
    window.calls=[];
    for(const method of ['start','stop','disconnect']){
      const original=proto[method];
      proto[method]=function(...args){
        if(method==='start'){
          const [when,offset,length=this.buffer.duration-offset]=args;
          if(when!==joint)calls.push(method);
          ends.set(this,joint=when+length);
          window.track=this;
        }else if(calls.at(-1)!==method&&!done.has(this)&&this.context.currentTime<ends.get(this))
          calls.push(method);
        if(method==='disconnect')done.add(this);
        return original.apply(this,args);
      };
    }
  });
  async function visit(){
    await page.goto(process.argv[2],{waitUntil:'domcontentloaded'});
    await page.waitForSelector('#concert:enabled',{timeout:90000});
  }
  await visit();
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
    const switches=[];
    for(const i of [4,5,8,6,7,9,1,2,3,0]){
      const view=views.nth(i);
      const start=performance.now();
      await view.click();
      switches.push(Math.round(performance.now()-start));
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
    console.log(width,await page.textContent('#renderer'),'all ten views advanced on one source at',await position(),
      'clicks (ms)',switches.join(', '));
  }
  // Loading hands, looking under the skin and hiding them leave
  // the same running audio source and never open the microscope.
  if(page.url().startsWith('http')){
    const hands=page.getByRole('button',{name:'Hands',exact:true});
    await page.route('**/assets/hands-*.bin',route=>route.abort(),{times:1});
    await hands.click();
    await page.waitForFunction(()=>document.querySelector('#scene-error').textContent.includes('retry'));
    assert.equal(await hands.getAttribute('aria-pressed'),'false');
    assert.deepEqual(await page.evaluate(()=>calls),['start']);
  }
  for(const label of ['Hands','Anatomy','Anatomy']){
    await page.getByRole('button',{name:label,exact:true}).click();
    await page.waitForFunction(()=>!document.querySelector('#hand-view').hasAttribute('aria-busy'));
    await page.waitForFunction(n=>Number(document.querySelector('#stage canvas').dataset.presented)>=n,
      Number(await page.getAttribute('#stage canvas','data-revision')));
    assert.equal(await page.textContent('#scene-error'),'');
    assert.deepEqual(await page.evaluate(()=>calls),['start']);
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
  await views.first().click();
  await page.getByRole('button',{name:'Mouth',exact:true}).click();
  assert.deepEqual(await page.evaluate(()=>calls),['start','stop','disconnect','start']);
  await page.click('#stroke');
  const peak=await position();
  assert.equal(await page.textContent('#air-pressure'),'0');
  await page.click('#release');
  const open=await position();
  assert.ok(open>peak&&Number(await page.textContent('#jet-speed'))>0);
  await page.getByRole('button',{name:'Lips',exact:true}).click();
  const ruler=page.locator('#gesture-step');
  const delay=Math.round(1000*(open-peak));
  for(let repeat=0;repeat<2;repeat++){
    await page.click('#hear-note');
    await page.waitForSelector('#play[aria-label=Play]');
    assert.equal(await position(),open);
    assert.equal(Number(await ruler.inputValue()),delay);
  }
  await page.click('#release');
  assert.equal(await position(),peak);
  await ruler.press('ArrowLeft');
  assert.ok(await position()<peak);
  await page.click('#stroke');
  assert.ok(await position()>peak);
  await page.getByRole('button',{name:'Lungs',exact:true}).click();
  await page.click('#stroke');
  const breath=await position();
  await page.click('#hear-note');
  await page.waitForSelector('#play[aria-label=Play]');
  assert.equal(await position(),breath);
  assert.equal(await page.isVisible('#release'),false);
  assert.equal(await page.textContent('#scene-error'),'');
  if(page.url().startsWith('http')){
    const text=id=>page.textContent('#'+id);
    const move=s=>page.locator('#seek').evaluate((seek,s)=>{
      seek.value=s;seek.dispatchEvent(new Event('input'));
    },s);
    // Another performance's recording can begin. Its digest stops it, only
    // Play asks for the right one, and the music goes on from its place.
    const recordings=[];
    page.on('request',r=>{if(r.url().endsWith('/warm/air.flac'))recordings.push(r.url());});
    await page.route('**/warm/air.flac',route=>route.continue({url:route.request().url().replace('/warm/','/gold/')}));
    // A narrow page asks before it loads the performance.
    await page.setViewportSize({width:1440,height:970});
    await visit();
    await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('did not arrive whole'));
    await move(40);
    await page.waitForTimeout(500);
    assert.match(await text('status'),/did not arrive whole/);
    assert.equal(await page.getAttribute('#play','aria-label'),'Play');
    assert.equal(recordings.length,1);
    await page.unroute('**/warm/air.flac');
    await page.click('#play');
    await page.waitForFunction(()=>document.querySelector('#seek').valueAsNumber>40.3);
    assert.ok(await position()<45);
    assert.doesNotMatch(await text('status'),/arrive|Opening/);
    assert.equal(recordings.length,2);
    // Fields that fail to arrive leave the last picture up, the music
    // running and the graphs marked, and are asked for again.
    const part=/\/warm\/fields-30\.bin$/;
    await page.route(part,route=>route.abort());
    await visit();
    await move(150.2);
    await page.click('#play');
    await views.nth(5).click();
    await page.waitForFunction(()=>document.querySelector('#scene-error').textContent.includes('Trying again'));
    assert.equal(await text('scale'),'This moment is still arriving');
    const at=await position();
    await page.waitForFunction(at=>document.querySelector('#seek').valueAsNumber>at+.3,at);
    await page.click('#play');
    const waiting=await picture();
    await page.unroute(part);
    await page.waitForFunction(()=>!document.querySelector('#scale').textContent.includes('arriving'));
    assert.equal(await text('scene-error'),'');
    assert.ok(await picture()!==waiting);
  }
  assert.deepEqual(errors,[]);
}finally{await browser.close();}
