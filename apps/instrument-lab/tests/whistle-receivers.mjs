// node tests/whistle-receivers.mjs STUDIO_URL SOLVES chromium|webkit
// Check the exact buffers submitted to Web Audio. The complementary
// whistle-sink test checks the actual stereo output for two whole jigs.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {resolve} from "node:path";

const [url,solves,mode]=process.argv.slice(2);
assert.ok(["chromium","webkit"].includes(mode));
const wk=mode==="webkit";
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const browser=await pw[mode].launch({headless:true,...wk?{}:{
  channel:"chromium",args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal"]}});
function pressure(key,file){
  const b=readFileSync(resolve(solves,key,file));
  return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
}
try{
  const page=await browser.newPage({viewport:wk?{width:390,height:844}:{width:1360,height:965},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.addInitScript(()=>{
    const connect=AudioNode.prototype.connect;
    AudioNode.prototype.connect=function(dest,...args){
      if(this instanceof AudioBufferSourceNode&&dest===this.context.destination){
        const mute=this.context.createGain(); mute.gain.value=0;connect.call(mute,dest);
        return connect.call(this,mute);
      }
      return connect.call(this,dest,...args);
    };
    const start=AudioBufferSourceNode.prototype.start;
    window.bufs=[];
    AudioBufferSourceNode.prototype.start=function(at,...args){
      const b=this.buffer;
      const rec={at,loop:this.loop,n:b.length,rate:b.sampleRate};
      window.bufs.push(rec);
      Promise.all(Array.from({length:b.numberOfChannels},async(_,i)=>{
        const h=new Uint8Array(await crypto.subtle.digest("SHA-256",b.getChannelData(i)));
        return Array.from(h,x=>x.toString(16).padStart(2,"0")).join("");
      })).then(hash=>rec.hash=hash).catch(e=>rec.error=String(e));
      return start.call(this,at,...args);
    };
  });
  const waitReady=async id=>page.waitForFunction(id=>document.body.dataset.ready==="yes"&&document.body.dataset.body===id,id);
  const click=async id=>page.locator('#'+id).click();
  await page.goto(url);
  await waitReady("concert");
  let checked=0,seq=0;
  const sum=x=>createHash("sha256").update(Buffer.from(x.buffer)).digest("hex");
  const diff=async (id,ear,bar,start,end,at,loop,pressure)=>{
    const f=at/8;
    if(id.endsWith("sweep"))assert.equal(await page.inputValue("#listener"),"-1");
    else await page.selectOption('#listener',String(ear));
    await page.evaluate(x=>{const s=document.getElementById('seek');s.value=String(x);s.dispatchEvent(new Event('input'));s.dispatchEvent(new Event('change'));},f);
    await page.waitForFunction(i=>Number(document.body.dataset.frame)===i,f);
    if(loop)await click('loop');
    const count=await page.evaluate(()=>window.bufs.length);
    await click("play");
    await page.waitForFunction(n=>window.bufs[n]?.hash||window.bufs[n]?.error,count);
    const z=await page.evaluate(i=>window.bufs[i],count);
    const n=loop?end-start:Math.min(48000,end-at);
    assert.equal(z.error,undefined);
    assert.equal(z.rate,48000);
    assert.equal(z.loop,loop);
    assert.equal(z.n,n);
    assert.ok(Number.isInteger(z.at*128));
    // Independently address the continuous pressure vectors, including
    // the wrap at the final frame of a bar. No packet APIs under test here.
    const expected=(ear===0?[0,1]:[ear-1]).map(ch=>{
      const y=new Float32Array(n);
      for(let i=0;i<n;i++){
        const j=start+(at-start+i)%(end-start);
        y[i]=pressure[ear<0||ear>=3?j:2*j+ch]/2.5;
      }
      return sum(y);
    });
    assert.deepEqual(z.hash,expected);
    if(loop&&ear===0){
      await page.waitForTimeout(1070);
      assert.equal(await page.inputValue('#bar'),String(bar));
      assert.equal(await page.evaluate(()=>window.bufs.length),count+1);
    }
    if(!loop&&n<48000)await page.waitForSelector("#play[aria-label=Play]");
    else await click("play");
    checked++;
    if(loop)await click("loop");
    console.log(id,ear,bar,at,z.n,z.hash.map(x=>x.slice(0,9)),loop?"loop":"seek");
  };
  for(const id of ["concert","clare","cool"]){
    await page.selectOption('#instrument',id);await waitReady(id);
    for(let gold=0;gold<=1;gold++){
      if(gold){await click("material");await waitReady(id)}
      const key=(gold?"gold-":"")+id;
      const notes=JSON.parse(readFileSync(resolve(solves,key,"notes.json"),"utf8"))
        .filter((n,i,all)=>!i||all[i-1].bar!==n.bar);
      const get=file=>pressure(key,file);
      const pair=get("lined"),direct=get("direct");
      for(const ear of [0,1,2,-1,3,4,5]){
        const signal=ear>=3?get("ray"+[4,10,16][ear-3]):ear<0?direct:pair;
        const bar=[19,57,1,53,12,44][seq++%6];
        const start=(notes[bar].downbeat??notes[bar].start)*128;
        const end=(notes[bar+1].downbeat??notes[bar+1].start)*128;
        const at=start+8*1234;
        await diff(key,ear,bar,start,end,at,true,signal);
        const jump=seq%3===0?direct.length-5104:at;
        await diff(key,ear,bar,0,direct.length,jump,false,signal);
      }
      if(gold){await click("material");await waitReady(id)}
    }
  }
  // Nine seconds exceeds the five-page field window. A full loop
  // still has to be an intact single buffer, starting away from zero.
  await click("sweep");await waitReady("sweep");
  for(const key of ["sweep","gold-sweep"]){
    if(key==="gold-sweep"){await click("material");await waitReady("sweep");}
    const direct=pressure(key,"direct");
    assert.equal(direct.length,9*48000);
    await diff(key,-1,0,0,direct.length,148232,true,direct);
    await diff(key,-1,0,0,direct.length,direct.length-8,false,direct);
  }
  assert.deepEqual(errors,[]);
  assert.equal(checked,88);
  console.log("PASS",mode,checked);
}finally{await browser.close();}
