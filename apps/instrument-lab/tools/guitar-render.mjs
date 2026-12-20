// Build seekable states, never prerecorded sound, for the site. Also write
// local five-channel WAV files to audition the very same solve. Pass
// --studio NAME to keep only that take's mono studio recording on disk.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {Guitar, RATE, INTERVAL, STRIDE, FINGERS, TIP, STOP, STUDIO, HALL, variants, instrument, baseName} from "../src/guitar-engine.js";
import {strict as assert} from "node:assert";

const [json, wasm, dir, option, value] = process.argv.slice(2);
const studio=option==="--studio";
if(studio)assert(variants.includes(value),"Specify a build for --studio");
const [version,seconds]=studio?[]:[option,value];
const collection = JSON.parse(readFileSync(json));
const mod = new WebAssembly.Module(readFileSync(wasm));
mkdirSync(dir,{recursive:true});
for (const name of version ? [version] : variants) {
  assert(variants.includes(name));
  const assembly=instrument(collection,name);
  const bank = new Guitar(mod, assembly, baseName(name));
  const count = Math.min(assembly.player.samples, Math.round((seconds || 200)*RATE));
  const listeners=[0,1,2,STUDIO,HALL];
  const pcm = new Float32Array(listeners.length*count);
  const states = new Float64Array(Math.ceil(count/INTERVAL)*bank.state.length);
  const start = performance.now();
  let peak = 0, square = 0, releases = 0, first, work = 0, back = 0;
  let press=0, excursion=0, tendon=0, checked=0;
  const notes=assembly.player.events;
  for (let i=0; i<count; i+=INTERVAL) {
    states.set(bank.save(), (i/INTERVAL)*bank.state.length);
    bank.solve(Math.min(INTERVAL,count-i),(t,row,n)=>{
      for(let j=0; j<n; j++){
        const k=j*STRIDE;
        // Verify the active termination just after the attack. A
        // missed hammer-on need not cause any numerical failure.
        while(checked<notes.length && notes[checked][0]+624<=t+j) {
          const [when,s,f]=notes[checked++];
          assert.equal(row[k+STOP+s],f,"missed fret "+f+" at "+when/RATE);
        }
        if(!(j%8))for(let p=k+FINGERS;p<k+STOP;p+=TIP){
          press=Math.max(press,row[p+7]);
          tendon=Math.max(tendon,row[p+3],row[p+4]);
          excursion=Math.max(excursion,Math.abs(row[p]),Math.abs(row[p+1]),Math.abs(row[p+2]));
        }
        for (let s=0; s<bank.count; s++) {
          const base=k+22+10*s;
          if(row[base+9]) {
            releases++;
            first ??= (t+j)/RATE;
          }
          const p=row[base+8]/RATE;
          if(p<0) back-=p; else work+=p;
        }
        for (let l=0; l<listeners.length; l++) {
          const p=row[k+listeners[l]];
          pcm[(t+j)*listeners.length+l]=p;
          peak=Math.max(peak,Math.abs(p));
          square+=p*p;
        }
      }
    });
  }
  console.log(name,{first,releases,checked,press,tendon,excursion,peak,rms:Math.sqrt(square/pcm.length),work,back,
                     seconds:(performance.now()-start)/1000});
  // Seek into a ringing note. Check all five receivers and final state.
  const i=Math.floor(0.52*count/INTERVAL)*INTERVAL;
  const verify = new Guitar(mod,assembly,baseName(name));
  const offset = i/INTERVAL*bank.state.length;
  verify.seek(i,states.subarray(offset,offset+bank.state.length));
  verify.solve(Math.min(INTERVAL,count-i),(t,row,n)=>{
    for(let j=0; j<n; j++) for(let l=0; l<listeners.length; l++)
      assert.equal(pcm[(t+j)*listeners.length+l], row[j*STRIDE+listeners[l]]);
  });
  assert.deepEqual(verify.save(), i+INTERVAL<count ?
    states.slice(offset+bank.state.length,offset+2*bank.state.length) : bank.save());
  writeFileSync(dir+"/"+name+".bin",states,{flag:"wx"});
  if(studio&&name!==value)continue;
  const channels=studio?1:listeners.length;
  const wav=Buffer.alloc(44+count*channels*4);
  wav.write("RIFF"); wav.writeUInt32LE(wav.length-8,4); wav.write("WAVEfmt ",8);
  wav.writeUInt32LE(16,16); wav.writeUInt16LE(3,20); wav.writeUInt16LE(channels,22);
  wav.writeUInt32LE(RATE,24); wav.writeUInt32LE(RATE*4*channels,28);
  wav.writeUInt16LE(4*channels,32); wav.writeUInt16LE(32,34); wav.write("data",36);
  wav.writeUInt32LE(wav.length-44,40);
  const out=new Float32Array(wav.buffer,wav.byteOffset+44,count*channels);
  if(studio){
    const mic=listeners.indexOf(STUDIO);
    for(let j=0;j<count;j++)out[j]=pcm[j*listeners.length+mic];
  }else out.set(pcm);
  writeFileSync(dir+"/"+name+".wav",wav,{flag:"wx"});
}
