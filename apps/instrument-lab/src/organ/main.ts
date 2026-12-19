import "./style.css";
import { stage, colours } from "./stage";
import { performanceData, type Take } from "./take";

type Data=Awaited<ReturnType<typeof performanceData>>;
const el=(s:string)=>document.getElementById(s)!;
const play=el("play") as HTMLButtonElement;
const seek=el("seek") as HTMLInputElement;
const air=el("air") as HTMLSelectElement;
const room=el("room") as HTMLSelectElement;
const voices=Array.from(document.querySelectorAll<HTMLButtonElement>("#voices button"));
const roll=el("roll") as HTMLCanvasElement;
const pretty=(s:number)=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const name=(n:number)=>["C","D♭","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][n%12]!+(Math.floor(n/12)-1);
let data:Data, scene:Awaited<ReturnType<typeof stage>>|undefined, focus=1, signed=false;
let ctx:AudioContext, node:AudioBufferSourceNode|undefined, buffer:AudioBuffer;
let offset=0, start=0, ticket=0, last=-1, duration=182;
let upper=false;
let pinned=-1;
const rank=el("rank") as HTMLButtonElement;
let loadedAir="", loadedRoom="";
const message=(s:string)=>{el("status").textContent=s;};
const position=()=>node ? Math.min(duration,offset+ctx.currentTime-start) : offset;

function score(t:Take) {
  roll.width=Math.round(roll.clientWidth*2);roll.height=roll.clientHeight*2;
  const c=roll.getContext("2d")!, h=roll.height/3;
  for(let rank=0;rank<3;rank++) {
    const keys=t.keys.filter(k=>Math.floor(+k/128)===rank);
    const min=+keys[0]!, range=+keys.at(-1)!-min;
    c.fillStyle=colours[rank]!;
    for(const k of keys){
      const notes=t.events[k]!;
      for(let j=0;j<notes.length;j+=2)
        c.fillRect(roll.width*notes[j]!/t.count,h*(rank+1)-5-(h-7)*(+k-min)/range,
          Math.max(1,(notes[j+1]!-notes[j]!)*roll.width/t.count-.4),3);
    }
  }
}

function inspect(t:number) {
  const {take,read}=data;
  const best=[-1,-1,-1], level=[0,0,0], next=[Infinity,Infinity,Infinity];
  // Follow the strongest sounding pipe, including the release. When the
  // rank is silent, inspect the next attack (or its last pipe at the end).
  take.keys.forEach((k,i)=>{
    const bank=Math.floor(+k/128);
    if(bank!==2 && (bank>=3)!==upper)return;
    const d=bank%3;
    const p=read(i,7);
    if(p>level[d]!) {level[d]=p;best[d]=i;}
    else if(!level[d]) {
      const events=take.events[k]!;
      const at=events.find((f,j)=>j%2===0 && f>=t*take.rate);
      const distance=at===undefined?take.count-events.at(-1)!+take.count:at-t*take.rate;
      if(distance<next[d]!){next[d]=distance;best[d]=i;}
    }
  });
  voices.forEach((btn,d)=>{
    btn.querySelector("b")!.textContent=level[d]!>0?name(+take.keys[best[d]!]!%128+(upper&&d!==2?24:0)):"–";
    btn.style.setProperty("--pct",Math.min(100,level[d]!/3)+"%");
    btn.setAttribute("aria-pressed",String(focus===d));
  });
  const i=pinned>=0?pinned:best[focus]!, key=take.keys[i]!, colour=colours[focus]!;
  const [l,r,,,,lip]=take.bank[key]![0];
  const v=(j:number)=>read(i,j);
  el("note").textContent=name(+key%128+(+key>=384?24:0));
  el("size").textContent=Math.round(1000*l)+" mm × Ø "+(r*2000).toFixed(1)+" mm";
  el("step").textContent=(Math.floor(t*100+1e-9)/100).toFixed(2)+" s";
  el("wind").textContent=v(0).toFixed(0)+" Pa";
  const mN=v(5)*1000;
  el("force").textContent=Math.abs(mN)<.1?(mN*1000).toFixed(1)+" µN":mN.toFixed(1)+" mN";
  el("speed").textContent=v(1).toFixed(1)+" m/s";
  el("mouth").textContent=(v(3)*1000).toFixed(2)+" L/s";
  el("end").textContent=(v(4)*1000).toFixed(2)+" L/s";
  el("rms").textContent=v(7).toFixed(1)+" Pa";
  el("lip").setAttribute("d","M"+(40+lip*750)+" 20l6 -8h-12Z");
  let jet="", wave="M97 58";
  for(let j=0;j<9;j++)jet+=(j?"L":"M")+(40+v(j+25)*750)+" "+(96-j*9.5);
  for(let j=0;j<17;j++)wave+="L"+(97+12.5*j)+" "+(58-v(8+j)*38/500);
  el("jet").setAttribute("d",jet);
  el("wave").setAttribute("d",wave+"L297 58");
  el("wave").setAttribute("fill",colour);
  for(const id of ["jet","wave"])el(id).setAttribute("stroke",colour);
  el("note").style.setProperty("--tint",colour);
}
function draw(){
  const p=position();
  if(data){
    const frame=Math.floor(p*100+1e-9);
    if(last!==frame) {
      data.seek(p);inspect(p);last=frame;
      el("elapsed").textContent=pretty(p);
      el("needle").style.left=100*p/duration+"%";seek.value=String(p);
    }
    scene?.draw(p,data.read,signed,pinned);
  }
  requestAnimationFrame(draw);
}
function pause() {
  offset=position();
  if(node){node.onended=null;node.stop();node.disconnect();node=undefined;}
  play.setAttribute("aria-label","Play");
  play.querySelector("path")!.setAttribute("d","M8 4L28 16 8 28Z");
}
function begin() {
  if(offset>=duration)offset=0;
  if(window.frameElement)window.frameElement.dispatchEvent(new Event("studio-play"));
  const source=ctx.createBufferSource();
  source.buffer=buffer;
  source.connect(ctx.destination);
  start=ctx.currentTime;
  source.onended=()=>{if(node===source){pause();offset=duration;}};
  source.start(start,offset);node=source;
  play.setAttribute("aria-label","Pause");
  play.querySelector("path")!.setAttribute("d","M6 5h7v22H6ZM19 5h7v22h-7Z");
}
function jump(t:number){
  const resume=!!node;
  pause();offset=t;
  if(resume && t<duration)begin();
}
const takes=new Map<string,Data>();
const sounds=new Map<string,AudioBuffer>();
let resume=false;
async function select() {
  const id=++ticket, temp=air.value, mic=room.value, key=temp+mic;
  if(node)resume=true;
  pause();play.disabled=true;
  message("Checking audio and measurements…");
  try {
    ctx??=new AudioContext({sampleRate:48000});
    const next=takes.get(temp)??await performanceData(temp);
    if(id!==ticket)return;
    takes.set(temp,next);
    const sound=sounds.get(key)??await next.listen(ctx,mic);
    if(id!==ticket)return;
    if(sounds.size>=2 && !sounds.has(key))sounds.delete(sounds.keys().next().value!);
    sounds.set(key,sound);
    data=next;buffer=sound;loadedAir=temp;loadedRoom=mic;
    duration=sound.duration;seek.max=String(duration);el("duration").textContent=pretty(duration);
    el("digest").textContent=data.take.take.slice(0,16);
    message("Physics replay · "+data.take.keys.length+" pipes · 48 kHz · 10 ms fields");
    score(data.take);last=-1;scene?.refresh();
    play.disabled=false;
    if(resume)begin();
  } catch(e) {
    if(id!==ticket)return;
    console.error(e);message("Could not verify this take. Check the connection and try again.");
    if(loadedAir){air.value=loadedAir;room.value=loadedRoom;play.disabled=false;}
  } finally {if(id===ticket)resume=false;}
}

play.onclick=async()=>{
  if(node){pause();return;}
  await ctx.resume();
  if(!play.disabled && !node)begin();
};
window.frameElement?.addEventListener("studio-pause",()=>{resume=false;pause();});
window.addEventListener("pagehide",()=>{resume=false;pause();});
window.addEventListener("keydown",e=>{
  if(e.code==="Space" && !e.repeat && !/INPUT|SELECT|BUTTON|SUMMARY/.test((e.target as Element).tagName)) {
    e.preventDefault();play.click();
  }
});
seek.oninput=()=>jump(+seek.value);
function step(delta:number) {
  resume=false;
  pause();
  offset=Math.max(0,Math.min(duration,(Math.floor(offset*100+1e-9)+delta)/100));
}
el("back").onclick=()=>step(-1);
el("next").onclick=()=>step(1);
air.onchange=room.onchange=select;
voices.forEach((btn,d)=>{
  btn.style.setProperty("--tint",colours[d]!);
  btn.onclick=()=>{
    focus=d;last=-1;
    if(d===2)upper=false;
    selectRank();
  };
});
document.querySelectorAll<HTMLButtonElement>("[data-at]").forEach(b=>b.onclick=()=>jump(+b.dataset.at!));
function pin(i:number) {
  pinned=i;last=-1;scene?.refresh();
  el("attack").hidden=el("unpin").hidden=i<0;
  const label=el("pin").querySelector("span")!;
  if(i<0){label.textContent="Tap a pipe to follow it";return;}
  const key=+data.take.keys[i]!;
  upper=key>=384;focus=Math.floor(key/128)%3;
  label.textContent=name(key%128+(upper?24:0))+" · "+(upper?"2′":"8′");
  updateRank();
}
el("attack").onclick=()=>{
  if(pinned<0)return;
  const list=data.take.events[data.take.keys[pinned]!]!;
  const now=(position()+.101)*data.take.rate;
  const next=list.find((frame,j)=>j%2===0 && frame>now)??list[0]!;
  jump(Math.max(0,next/data.take.rate-.1));
};
el("unpin").onclick=()=>pin(-1);
function updateRank(){
  rank.disabled=focus===2;
  rank.setAttribute("aria-pressed",String(upper));
  rank.textContent=focus===2?"8′ pedal":upper?"2′ · switch to 8′":"8′ · switch to 2′";
  }
function selectRank(){
  pin(-1);updateRank();
  scene?.home(focus+1+(upper?3:0));
}
rank.onclick=()=>{upper=!upper;last=-1;selectRank();};
el("home").onclick=()=>{pin(-1);scene?.home();};
el("field").onclick=()=>{
  signed=!signed;
  el("field").setAttribute("aria-pressed",String(signed));
  el("field").textContent=signed?"Show voice colours":"Show signed pressure";
  el("key").textContent=signed?"Blue − / red + · Pa":"Colour · bore RMS";
  scene?.refresh();
};
new ResizeObserver(()=>{if(data)score(data.take);}).observe(roll);
draw();
void select().then(async()=>{
  if(!data)return;
  try {scene=await stage(el("organ") as HTMLCanvasElement,data.take,el("gpu"),pin);}
  catch(e){ console.error(e);el("gpu").textContent="3D unavailable · probes only"; }
});
