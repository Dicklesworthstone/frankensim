// Usage: node tools/tosca-build.mjs warm-dir ambient-dir new-site-dir
import { deflateSync } from "node:zlib";
import { build } from "vite";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import banks from "../../../data/instruments/descriptions/clarinet/paddles.json" with {type:"json"};
import { score, controls, support, seats, warm, ambient, frames, rate, interval, starts, burst, width,
  parentFor, engineHash, alloyHash, gold, solid, thin, hash, captures, exposure, strip } from "./tosca.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const read=(folder,file)=>readFileSync(resolve(folder,file));

// Find a route across the two banks before playing. Each state is a
// pair of places under the little fingers at the END of a hold. Only
// the free hand may change place during a hold. Allow 42 ms to lift
// and 24 ms to travel, just as for a release and slide in the player.
function prepareHands(events,fingering){
  const holds=[];
  const bit=id=>1<<(id-1);
  const lhs=Object.keys(banks.left).map(Number),rhs=Object.keys(banks.right).map(Number);
  const paddles=[...lhs,...rhs].reduce((all,id)=>all|bit(id),0);
  const pitch=name=>score.find(n=>n.concert===name).index;
  const sharp=pitch("C#5"),highG=pitch("G5"),highA=pitch("A5");
  for(let i=0;i<events.length;i++){
    const e=events[i];
    // The live yoke closes F/C under E/B. The three early closures
    // in the concert descent now need only the two front rings.
    e.close&=~4;
    // Cover the downstream F/C outlet under the two quiet C sharps.
    // The E-flat vent remains open under the opposite little finger.
    if(e.index===sharp && e.at<10580*48)e.close|=4;
    // Roll the right index onto the side key and cover the middle
    // ring for high A. The bridge closes 9 as a result. On the third
    // G after the breath the right little finger opens vent 7.
    if(e.index===highA){
      e.open=bit(12);
      e.close|=bit(6);
    }
    if(e.index===highG && e.at>=47575*48 && e.at<48400*48)e.open=bit(7);
    if(e.at===events[i+1]?.at)continue;
    // Resting holes 1 and 3 are open. Pressing 1 or 2 also closes 3
    // mechanically, so choose the driver first.
    const mask=(fingering(e.index)|(e.open??0))&~e.close;
    let required=(mask^5)&paddles;
    if(required&(bit(1)|bit(2)))required&=~bit(3);
    if(holds.at(-1)?.required!==required)holds.push({required,e});
  }
  const distance=(bank,a,b)=>Math.hypot(...bank[a].map((x,i)=>x-bank[b][i]));
  let paths=[{left:2,right:1,cost:0}];
  for(const [i,{required,e}] of holds.entries()){
    const enoughTime=(holds[i+1]?.e.at??frames)-e.at>=66*48;
    const next=[];
    for(const left of lhs){
      for(const right of rhs){
        if(left===right || (required & ~(bit(left)|bit(right))))continue;
        let best;
        for(const prev of paths){
          if(left!==prev.left && (!enoughTime || (required&bit(left))))continue;
          if(right!==prev.right && (!enoughTime || (required&bit(right))))continue;
          const cost=prev.cost+distance(banks.left,prev.left,left)+distance(banks.right,prev.right,right);
          if(!best || cost<best.cost)best={left,right,cost,prev,e};
        }
        if(best)next.push(best);
      }
    }
    if(!next.length)throw Error("No route for low-key mask "+required+" at "+e.at);
    paths=next;
  }
  let route=paths.reduce((a,b)=>a.cost<=b.cost?a:b);
  for(;route.prev;route=route.prev){
    const {left,right,prev,e}=route;
    if(!prev.prev || left!==prev.left || right!==prev.right)e.reach=left|(right<<4);
  }
}

// An alternate reading for the live player, rehearsed by ear against
// Kevin Granero's phrasing. Each line replaces a span of concert knots
// (first and last ms) with the player's chosen [ms, Pa] gestures.
const liveBreath=[
  // Soften the first leap, then keep blowing through the turn.
  [2210,3270,[2210,0],[2470,1560],[2820,1730],[3100,1840],[3270,1660]],
  [3380,4230,[3340,1970],[3550,1810],[3800,2030],[4110,2330],[4230,1950]],
  // Let both Ds recede without starving the intervening E.
  [4300,5420,[4300,1840],[4440,1720],[4660,1600],[4950,1560],[5280,1530],[5420,1590]],
  [5510,7900,[5510,1860],[5800,1970],[6170,2120],[6380,1990],[6580,2210],[6840,2580],[6910,2290],[7180,2460],[7340,2030],[7500,1680],[7900,1540]],
  // Enter the long C sharp gently and let the jaw yield as the air builds.
  [8070,10290,[8070,1720],[8510,1950],[9350,2420],[9990,2370],[10290,2070]],
  [10465,11160,[10465,1570],[10580,1680],[10920,1750],[11160,1990]],
  [13280,13850,[13280,1870],[13550,1770],[13630,1980],[13870,2150]],
  // Release the low G a little sooner to draw air before repeating it.
  [17500,17600,[17450,0],[17750,0]],
  // Carry D into E, then lean into the ornament at the end of high A.
  [19420,20320,[19420,1930],[19690,1860],[19810,2160],[20130,2400],[20320,2900]],
  [20615,21500,[20615,2650],[20990,2290],[21250,2890],[21500,2680]],
  [21960,23250,[21960,1900],[22140,1820],[22480,2280],[22970,3030],[23250,2720]],
  [26600,30100,[26600,2570],[27290,2130],[27730,1830],[27880,1990],[28100,2370],[28450,2180],[29100,2030],[29700,1930],[30100,1770]],
  // Answer the opening with a later accent on each C sharp and the repeated B.
  [31980,32500,[31980,1990],[32190,2150],[32420,2700],[32525,2250]],
  [32750,35450,[32750,1930],[33020,1660],[33250,1570],[33600,2030],[34020,2320],[34320,2770],[34740,2370],[35100,1930],[35450,1830]],
  [35850,38100,[35850,2150],[36600,2540],[37430,2950],[38100,1730]],
  [38440,40940,[38440,1790],[38900,1900],[39200,2130],[39760,2520],[40500,2060],[41100,2610]],
  // Grow from D to G. Sustain the tie with a smaller second swell.
  [41450,42430,[41450,2620],[41800,2050],[42310,2620],[42480,2460]],
  [42800,46120,[42800,3180],[43450,3540],[43900,2520],[44380,1980],[44780,2110],[45250,2070],[45520,2320],[45840,3180],[45960,2580],[46050,0]],
  // Give each of the repeated Gs its own syllable on one exhalation.
  [46560,47560,[46560,2630],[46700,3580],[46950,2960],[47020,2360],[47140,3170],[47300,2630],[47535,2130]],
  // Withdraw into D and leave space before the draw.
  [56710,57760,[56710,2150],[57340,2480],[57700,2730],[57870,2510]],
  [58170,62500,[58170,2240],[58420,1960],[58580,1670],[58950,1870],[59660,2450],[59950,2690],[60400,2520],[61050,2200],[61760,1870],[62500,1550]],
  [62990,62990,[63150,0]],
  // Approach G more quietly to leave room for the rise to A.
  [64600,65500,[64600,2830],[64950,2360],[65100,2460],[65350,2810],[65560,2110]],
  [65950,67560,[65650,1960],[65800,1880],[66020,2210],[66400,2570],[66800,2870],[67230,2920],[67560,2700]],
  // Quiet pickup, then let the reed fall silent as support ebbs.
  [74200,75060,[74200,1900],[74400,1660],[74710,1710],[74870,1810],[75060,1900]],
  [75650,79000,[75650,2020],[76350,1940],[76800,1880],[77400,1780],[78000,1660],[78500,1520],[78900,1390],[79350,0]],
];

// Carry air through the reprise of B, the quiet E and the final D.
// Feather their repeated notes. The original gestures strike a newly
// seated reed hard enough to split those long lines in the live player.
// Use a light tenuto on the opening leap and its return.
export function liveScore(release,fingering=new WebAssembly.Instance(
  new WebAssembly.Module(read(root,"src/clarinet/wind-grip.wasm")),{}).exports.wind_fingering){
  // [onset in ms, duration in ms, peak demand in mN, optional
  // head start in ms, optional near-contact preparation in ms].
  // The tip and reed still have to meet. Each attack has its own
  // balance of foretongue, hand preparation and breath.
  const strokes=new Map([
    [3320,[21,10,16]], [4250,[25,7.15]],
    [13615,[36,33,14]], [21975,[32,7,20]], [25465,[17,14,0,12]], [27885,[42,25]],
    [32010,[17,2.6]], [32580,[17,2.6]], [33425,[34,28,12]],
    [35435,[17,14,0,12]], [35960,[45,49,2]], [40720,[36,3.8]],
    [47065,[15,2.1,3]], [47595,[16,2.75,2]],
    [55575,[32,4.18]], [56090,[29,3.42]], [63940,[33,21]],
    [64940,[44,36,1]], [65655,[32,6.7,15]], [69905,[32,4.56]],
  ]);
  const line=score.map(n=>{
    const ms=n.frame/48,stroke=strokes.get(ms);
    // Carry the swell on G through the tie. Even a grazing approach
    // of the tongue can catch the moving tip on that long note.
    const attack=ms===43775?"tie":[19810,25465,33425,35435,35960].includes(ms)?"portato":n.attack;
    // Start the two soft A gestures early. The new oscillation takes
    // longer to grow at a low head even when the tip is already free.
    const advance=ms===21975?24:ms===65655?18:0;
    return {...n,attack,stroke,frame:n.frame-advance*48};
  });
  // Start flexion ahead of the note by half a typical recruitment
  // interval. Pressure, tract and tongue keep their own score clocks.
  const events=controls(line,release,liveBreath,20);
  const lastAir=events.findLast(e=>e.p>0||e.q>0).at;
  // The resonance fingering lowers the pitch. Firm the lower lip
  // through each C sharp. Yield a little at the crest of the high A.
  // Rehearsed offsets in micrometres, carried between 25 ms knots.
  const adjust=(p,ms)=>{
    const window=(a,b)=>Math.max(0,Math.min(1,(ms-a)/80,(b-ms)/80));
    const firm=(window(3250,4300)+window(7950,10580))*(46+.04*Math.max(0,p-2100));
    return firm*1e-6-14e-6*window(22850,23300);
  };
  let blowing=false,rest;
  for(const e of events){
    // Use the lower short-tube posture for the opening C sharps
    // and the first two stentate notes. Return to Ee on the third.
    if(e.tract===1072 || (e.at>=46550*48 && e.at<47575*48))e.tract=1056;
    const t=Math.floor(e.at/1200)*25;
    e.a-=adjust(e.p,t);
    e.b-=adjust(e.q,t+25);
    // Release a light seal 60 ms early. Let the air start the first
    // F sharp as the pressure crosses the threshold for oscillation.
    if(e.at<2510*48 && e.tongue)e.tongue=e.at<2450*48 ? .044 : 0;
    // Breathe beside the beak only between phrases with no pressure.
    // A tongue stroke alone is not an opportunity for air.
    if(e.p>0 || e.q>0){
      if(rest)rest.inhale=e.at-rest.at;
      rest=undefined;
      blowing=true;
    }else if(blowing && !rest)rest=e;
    if(e.at>lastAir+rate/4)e.index=9; // let the last note decay before lifting
  }
  // G into A. Start closing the low key and rings as the thumb
  // reaches the register vent. The index makes its roll last.
  const roll=events.find(e=>e.at>=17930*48 && e.index===12).at;
  const gather=roll-12*48;
  const first=events.findIndex(e=>e.at>=gather);
  if(events[first].at>gather)events.splice(first,0,{...events[first-1],at:gather});
  for(let j=first;events[j].at<roll;j++){
    events[j].close|=(1<<13)|(1<<10)|(1<<7)|(1<<5)|(1<<4)|1;
    events[j].open=1<<23;
  }
  prepareHands(events,fingering);
  return events;
}

// Share crawlers read the initial HTML. Keep the canonical link stable and
// give each illustration a fresh URL only when its bytes change.
export function sharePage(html,emit){
  const url="https://frankensim.org/clarinet/";
  const title="Puccini’s Tosca · Clarinet in 3D | FrankenSim";
  const description="Hear “E lucevan le stelle” on a simulated clarinet. Watch the reed in slow motion, follow pressure waves through the bore and try a clarinet made of 14K gold.";
  const alt="Puccini’s Tosca, E lucevan le stelle. A blackwood clarinet and golden waves above Rome at night, with a waveform from the simulated performance.";
  function card(name,height){
    const png=read(resolve(root,"share/clarinet"),name+".png");
    if(png.length<33 || png.toString("hex",0,8)!=="89504e470d0a1a0a" ||
      png.toString("ascii",12,16)!=="IHDR" || png.readUInt32BE(16)!==1200 || png.readUInt32BE(20)!==height)
      throw Error(`Expected a 1200×${height} PNG for ${name}`);
    const file=name+"-"+hash(png).slice(0,12)+".png";
    emit(file,png);
    return url+file;
  }
  if(!html.includes("</head>"))throw Error("Missing Tosca page head");
  return html.replace("</head>",`<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="FrankenSim">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${card("opengraph-image",630)}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${card("twitter-image",600)}">
<meta name="twitter:image:alt" content="${alt}">
</head>`);
}

export function verify(take, flags, receipt, parent) {
  const {signature:sourceDigest}=take; // Public hash of the player, score and engine.
  if(take.flags!==flags || sourceDigest!==parentFor(flags) || take.frames!==frames ||
    take.rate!==rate || receipt.room!=="salon" || receipt.channels!==2 || receipt.parent!==parent)
    throw Error("Stale or mixed wind performance");
}

// Each packet carries the raw 48 kHz histories needed by wind_field.
// The observer has a 49-frame delay. Supply the window ending at f+49 so
// that the projected plane and the bore section share a physical time.
// Zero channels consume only a bit. All others retain every float.
export function packets(ports, incident, ticks) {
  const history=384, words=new Float32Array(ticks.length*(1+26*history));
  let at=0;
  for(const f of ticks){
    const slot=at++, first=f+50-history, last=f+49;
    for(let j=0;j<26;j++){
      const start=at, source=j===25?incident:ports;
      const stride=j===25?1:25, column=j===25?0:j;
      let active=false;
      let k=first;
      for(;k<0&&k<=last;k++)words[at++]=0;
      for(;k<=last;k++){
        const q=source[stride*k+column];
        if(!Number.isFinite(q))throw Error("Missing outlet pressure history");
        if(q!==0)active=true;
        words[at++]=q;
      }
      if(!active)at=start;
      else new Uint32Array(words.buffer,4*slot,1)[0]|=1<<j;
    }
  }
  return words.slice(0,at);
}

function mapPackets(readChecked, store){
  const floats=key=>{
    const b=readChecked(key);
    return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
  };
  const ports=floats("ports"), incident=floats("incident"), handles=[];
  // 12 maps per second at play speed. An eight-second tile is under 4 MB.
  const ticks=Array.from({length:Math.ceil(frames/4000)},(_,i)=>i*4000);
  for(let i=0;i<ticks.length;i+=96)handles.push(store(packets(ports,incident,ticks.slice(i,i+96))));
  for(const f of starts)handles.push(store(packets(ports,incident,
    Array.from({length:burst},(_,i)=>f+i*8))));
  return handles;
}

// The buffers sent to speakers have no repeated frames. Only the plotted
// histories overlap, so random seeks have valid pressure and FFT windows.
// Keep the previous 2.5 s of 48 Hz fields and a small context at 6 kHz.
export const page=8*rate,opening=5*rate;
export function bounds(start) {
  const end=Math.min(frames,start===0?opening:start===opening?page:start+page);
  return {start,end,from:Math.max(0,start-30000),to:Math.min(frames,end+24000),
    begin:Math.max(0,start/interval-119),stop:Math.ceil(end/interval)};
}

function pages(checked,pair,store){
  const floats=key=>{
    const b=checked(key);
    return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
  };
  const field=floats("field"),action=floats("action"),sweep=floats("sweep");
  const power=floats("power"), film=floats("film"), size=exposure*strip;
  if(power.length!==frames/8*4 || film.length!==captures.length*size)
    throw Error("Incomplete sample-clock capture");
  const reels=captures.map((_,i)=>store(deflateSync(film.subarray(i*size,(i+1)*size),{level:2})));
  const tracks={left:new Float32Array(frames),right:new Float32Array(frames),
    broad:floats("broad"),axis:floats("axis"),moving:floats("moving"),bell:floats("bell")};
  const holes=new Float32Array(frames);
  for(let i=0;i<frames;i++){
    tracks.left[i]=pair[2*i];tracks.right[i]=pair[2*i+1];
    holes[i]=tracks.broad[i]-tracks.bell[i];
  }
  const peaks={};
  for(const [name,x] of Object.entries({...tracks,holes})){
    if(name==="right")continue;
    const envelope=new Float32Array(2060);
    for(let i=0;i<frames;i++){
      const k=Math.floor(i/1920);
      envelope[k]=Math.max(envelope[k],Math.abs(x[i]));
    }
    peaks[name==="left"?"salon":name]=store(envelope);
  }
  const rows=Math.ceil(frames/interval);
  const work=[0,0,0,0],touches=[],chunks=[];
  let cursor=0;
  for(let start=0;start<frames;start=bounds(start).end){
    const b=bounds(start),{from,to,begin,stop,end}=b;
    // Four prefixes to resume the signed work integral without reading
    // or replaying the whole score. Same arithmetic as the Power view.
    for(;cursor<from/8;cursor++)
      for(let j=0;j<4;j++)work[j]+=power[4*cursor+j]/6000;
    for(let k=start/8;k<end/8;k++)
      if(action[5*k+3]!==0 && (k===0||action[5*k-2]===0))touches.push(k);
    const signals={};
    for(const [name,x] of Object.entries(tracks))
      signals[name]=store(name==="right"?x.subarray(start,end):x.subarray(from,to));
    const probes=[field.subarray(begin*width,stop*width),action.subarray(from/8*5,to/8*5),sweep.subarray(from/8*3,to/8*3)];
    probes.push(power.subarray(from/8*4,to/8*4));
    const bursts=[];
    for(const [i,f] of starts.entries()){
      if(f<start||f>=end)continue;
      if(f+burst*8>end)throw Error("Split slow-motion capture");
      bursts.push(i);
      probes.push(field.subarray((rows+i*burst)*width,(rows+i*burst+burst)*width));
    }
    const raw=Buffer.concat(probes.map(x=>Buffer.from(x.buffer,x.byteOffset,x.byteLength)));
    // Keep the probes byte-exact even in the very quiet solid-metal take.
    chunks.push({...b,bursts,signals,work:work.slice(),probe:store(deflateSync(raw,{level:2}))});
  }
  return {peaks,touches,chunks,reels};
}

async function publishLocal(warmDir,dryDir,outDir) {
  const data=new Map();
  const store = array=>{
    const b=Buffer.from(array.buffer,array.byteOffset,array.byteLength);
    const id=hash(b); data.set(id,b); return id;
  };
  function take(folder,flags,sealed,parent,pressure) {
    const bytes=read(folder,"take.json"), record=JSON.parse(bytes);
    const room=JSON.parse(read(folder,"salon.json"));
    verify(record,flags,room,hash(bytes));
    if(record.engineHash!==(flags>=2**30?alloyHash:engineHash) || record.sealed!==sealed ||
      room.parent!==parent || room.pressure!==pressure)
      throw Error("Unreviewed performance or observer");
    const files={...record.files};
    const checked=name=>{
      const b=read(folder,name+".f32");
      if(hash(b)!==files[name])throw Error("Mismatched "+name);
      return b;
    };
    const raw=read(folder,"salon.f32");
    if(raw.byteLength!==frames*8 || hash(raw)!==pressure)throw Error("Mismatched stereo pressure");
    const pair=new Float32Array(raw.buffer,raw.byteOffset,frames*2);
    const maps=mapPackets(checked, store);
    const stream=pages(checked,pair,store);
    const layout=checked("layout");
    const observer=flags>=2**30?Array.from(new Float32Array(layout.buffer,layout.byteOffset+layout.length-161*4,161)):null;
    return {flags,sealed,files,maps,observer,...stream};
  }
  // The third complete performance has the same controls, with the
  // register vent mechanically sealed for the entire piece.
  const takes=[
    take(warmDir,warm,false,"8844e41c34a3d2099713a8c07c8babc5da0a59b228a2e83e026836b5e97421e8","aef7657b617ad1b635588d4bf9f3c10448ee53360b439a70033f914b7cdbdfb2"),
    take(dryDir,ambient,false,"7a623a9f5c2b72484b50add3e64f450bfbced19ca79aa15b25501bd271b8fe3f","4ab164056193a094c809c7c51f8cd14f62315814b7a490aafdf2d92eaffefc3e"),
    take(resolve(warmDir,"sealed"),warm,true,"7cba9f5b0711916b8d4176f2e21f3f20211bbe6e74795701aebadf66d9d1fa37","d47a8c07f57fbea5f4c43271df660cba9c467ed60b789ee3b3cb5a687215f038"),
    take(resolve(warmDir,"cell"),gold,false,"b0197a4462c5b570605532011cc7afdb84291068606fbfb74a64f05d804b38ef","0a3393834f8d6960c1ed16e91844c7738a18607a55f10f4597d61ea9de315c2b"),
    take(resolve(warmDir,"plate"),solid,false,"4a4efad87790848df714e15e111ae9c35138117f143a4096c234fc99cbdde7e0","dfb4c6ba804c9808ce4c39d30c9cf09bb404d3ecc10f97a771ae960db38146c4"),
    take(resolve(warmDir,"foil"),thin,false,"37e88c6dcaa8de82390edb4a3e531f101b8b339a9fd0977088717933b086efbd","03000a41967bd58a6cee3623b85ed10168c891130496461954841346832f7ae1"),
  ];
  if(!takes.slice(0,3).every(t=>t.files.layout===takes[0].files.layout)) throw Error("Geometry changed");
  // Use the 6 kHz breath command on its own clock. Walking from a
  // note's onset in 1,000-frame steps gave the previous field sample
  // the onset's phase, carrying the highlight into the breath.
  const trace=read(warmDir,"trace.f32");
  if(hash(trace)!==takes[0].files.trace)throw Error("Stale pressure");
  const chart=score.map((n,i)=>{
    let end=score[i+1]?.frame??frames;
    for(let k=Math.ceil(n.frame/8);k*8<end;k++)
      if(trace.readFloatLE(k*5*4)<1000){end=k*8;break;}
    return {...n,end};
  });
  const player=new WebAssembly.Instance(new WebAssembly.Module(read(root,"src/clarinet/wind-grip.wasm")),{}).exports;
  if(!player.wind_init(warm,.5))throw Error("Cannot prepare live performance");
  const events=liveScore(player.wind_release_frames(),player.wind_fingering);
  const rehearsal={support,seats:Object.fromEntries(seats),events,total:frames};
  const config={rehearsal,engineHash,alloyHash,page,openingFrames:opening,score:chart,frames,rate,interval,starts,burst,width,takes,captures,exposure,strip};
  const result=await build({
    root,configFile:false,publicDir:false,base:"./",logLevel:"error",
    define:{__TOSCA__:JSON.stringify(config)},
    build:{emptyOutDir:false,write:false,assetsInlineLimit:1_000_000,target:"es2022",
      rollupOptions:{input:resolve(root,"tosca.html"),output:{codeSplitting:false}}}
  });
  if(!result.output.some(item=>item.type==="chunk" &&
    Object.keys(item.modules).some(p=>p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
    throw Error("Missing FrankenThreeD renderer");
  mkdirSync(outDir,{recursive:true});
  const files=[];
  function emit(name,content) {
    const path=resolve(outDir,name);
    files.push(name);
    if(existsSync(path) && readFileSync(path).equals(Buffer.from(content)))return;
    mkdirSync(dirname(path),{recursive:true});
    writeFileSync(path,content,{flag:"wx"});
  }
  for(const item of result.output){
    if(item.fileName==="tosca.html")emit("index.html",sharePage(String(item.source),emit));
    else emit(item.fileName,item.type==="chunk"?item.code:item.source);
  }
  for(const [id,blob] of data) emit(id+".f32",blob);
  emit("franken_threed-LICENSE.txt",read(root,"../../../franken_threed/LICENSE"));
  console.log(JSON.stringify(files));
}
if(process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url)
  await publishLocal(...process.argv.slice(2));
