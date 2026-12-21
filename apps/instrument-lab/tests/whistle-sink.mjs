// node tests/whistle-sink.mjs STUDIO_URL SOLVES concert|gold-concert
// Capture actual Chromium Web Audio quanta. Nothing reaches the output
// except a silent worklet. Exercise all eight views while the score runs.
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";
import {createHash} from "node:crypto";
import {readFileSync,writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {fullScalePa} from "../src/tin-whistle/take.ts";

const [url,solves,body]=process.argv.slice(2);
assert.ok(["concert","gold-concert"].includes(body));
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const browser=await chromium.launch({channel:"chromium",headless:true,
  args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal"]});
try{
  const page=await browser.newPage({viewport:{width:1270,height:975},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(silenceSpeakers);
  const errors=[];
  page.on("pageerror",e=>{if(!errors.length)console.error(e.message);errors.push(e.message);});
  const target=new URL(url);
  if(body==="gold-concert")target.searchParams.set("gold","");
  await page.goto(target.href);
  await page.waitForSelector("body[data-ready=yes]",{timeout:110000});
  assert.equal(await page.getAttribute("body","data-gold"),String(body==="gold-concert"));
  const packets=[];
  await page.exposeFunction("captureBlock",(frame,encoded)=>{packets.push([frame,encoded]);});
  await page.evaluate(async()=>{
    const ctx=new AudioContext({sampleRate:48000});
    const code=`
      class Monitor extends AudioWorkletProcessor {
        constructor(){super();this.part=new Float32Array(8192);this.n=0;}
        process(inputs,outputs){
          const input=inputs[0];
          if(this.next===undefined){
            if(!input.length)return true;
            this.next=currentFrame;
          }
          // Count the samples presented to the sink. The hardware clock
          // can repeat a timestamp on a busy host. An empty quantum in
          // the middle must stay in the recording and fail the byte test.
          if(!this.n)this.first=this.next;
          const n=outputs[0][0].length;
          for(let i=0;i<n;i++){
            this.part[this.n++]=input[0]?.[i]??0;
            this.part[this.n++]=input[1]?.[i]??0;
          }
          this.next+=n;
          if(!input.length||this.n===this.part.length){
            const a=this.part.slice(0,this.n);
            this.port.postMessage({frame:this.first,a},[a.buffer]);
            this.n=0;
          }
          return true;
        }
      }
      registerProcessor("capture",Monitor);`;
    const module=URL.createObjectURL(new Blob([code],{type:"text/javascript"}));
    await ctx.audioWorklet.addModule(module);
    URL.revokeObjectURL(module);
    const sink=window.monitor=new AudioWorkletNode(ctx,"capture",{outputChannelCount:[2]});
    sink.onprocessorerror=()=>{throw Error("Worklet capture stopped");};
    sink.port.onmessage=({data:{frame,a}})=>{
      const bytes=new Uint8Array(a.buffer);
      window.captureBlock(frame,btoa(String.fromCharCode(...bytes)));
    };
    sink.connect(ctx.destination);
    window.AudioContext=class {constructor(){return ctx;}};
    const start=AudioBufferSourceNode.prototype.start,connect=AudioNode.prototype.connect;
    AudioBufferSourceNode.prototype.start=function(...args){
      window.firstSample??=Math.round(args[0]*48000);
      (window.starts??=[]).push([Math.round(args[0]*48000),Math.round(ctx.currentTime*48000)]);
      return start.apply(this,args);
    };
    AudioNode.prototype.connect=function(dest,...args){
      if(dest===ctx.destination&&this instanceof AudioBufferSourceNode)return connect.call(this,sink);
      return connect.call(this,dest,...args);
    };
  });
  await page.click("#play");
  await page.waitForSelector("#play.active");
  for(const v of ["player","holes","edge","work","column","space","spectrum","whistle"]){
    await page.waitForTimeout(6000);
    await page.click('[data-view="'+v+'"]');
    console.log(v,await page.innerText("#precise"),await page.innerText("#status"));
  }
  await page.waitForSelector("#play[aria-label=Play]",{timeout:42000});
  await page.waitForTimeout(700);
  assert.equal(errors.length,0,errors[0]);
  const expected=readFileSync(resolve(solves,body,"atrium"));
  assert.equal(expected.length,2792448*8);
  for(let i=0;i<expected.length;i+=4)expected.writeFloatLE(expected.readFloatLE(i)/fullScalePa,i);
  const start=await page.evaluate(()=>window.firstSample);
  const starts=await page.evaluate(()=>window.starts);
  const late=starts.filter(([at,now],i)=>at!==start+i*48000||at<now);
  if(late.length)console.log("First scheduling gap",late[0],"of",late.length);
  assert.ok(packets.length);
  const first=packets[0][0];
  let at=first;
  const captured=Buffer.concat(packets.map(([frame,encoded])=>{
    assert.equal(at,frame,"Missing render quanta");
    const bytes=Buffer.from(encoded,"base64");
    at+=bytes.length/8;
    return bytes;
  }));
  const lead=(start-first)*8;
  if(process.env.WHISTLE_CAPTURE){
    console.log("Capture",captured.length/8,"frames including",lead/8,"of preroll");
    writeFileSync(process.env.WHISTLE_CAPTURE,captured,{flag:"wx"});
  }
  assert.ok(lead>=0&&lead<1024*8);
  assert.ok(!captured.subarray(0,lead).some(Boolean),"Unexpected preroll");
  assert.ok(!captured.subarray(lead+expected.length).some(Boolean),"Unexpected tail");
  const actual=captured.subarray(lead,lead+expected.length);
  console.log(body,actual.length/8,"frames",createHash("sha256").update(actual).digest("hex"));
  assert.ok(actual.equals(expected),"Web Audio output differs from the calibrated solver pressure");
  assert.equal(late.length,0,"Noncontiguous audio schedule");
}finally{await browser.close();}
