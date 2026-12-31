import "./steinway.css";
import {Recital,output} from "./steinwayAudio";
import {editions,readModel,clamp,insist,keyName,nearest,LineError,RATE,type Edition,type Mic,type Frame,type Model,type Note,type Page} from "./steinwayTrace";
import type {Stage,Lens,Display} from "./steinwayStage";
import {initial,byId,write,score,choose,clock,panel,overlay,plotSample,waveform} from "./steinwayPlots";
import {handName} from "./steinwayContacts";
import {livePiano} from "./steinwayLive";
import {pianoInput} from "./steinwayMidi";

const views:Record<Lens,[string,string,string,string]>={
  grand:["Grand","The concert grand","An 88-key scale","The bars show the energy in each group of strings. Play the opening, then follow the right little finger into the first G."],
  hands:["Hands","The pianist","Ten fingers","The hands move between planned positions. During each press the joint angles follow the solved pad and key. Turn on tendons to compare flexion with extension."],
  touch:["Touch","Finger to key","Inside the touch","Force compresses the skin and softer tissue underneath it. The key can keep moving after the finger begins to lift. The arms and free fingers are kinematic."],
  action:["Action","Jack to hammer","Escapement","At let-off the hammer flies free. Each curve is one string’s force on the felt. Click the trace or step one sample at a time to see the hammer rebound before the key rises."],
  strings:["Strings","Hammer to bridge","A choir of wires","Slight differences in tuning let the members of a unison exchange energy through the bridge. The first wire moves at the displayed scale for each of the twelve most energetic notes."],
  board:["Board","Bridge to air","The soundboard","Orange moves up, blue down. Freeze the performance to see relief. Select a bar to isolate a shape. The low modes are eigenmodes and the higher coordinates approximate collections of modes."],
  pedal:["Pedal","Foot to damper","The right pedal","The heel stays planted. Watch the difference between the ball of the foot and the lever beneath it. As the dampers lift, even untouched strings can ring."],
  power:["Energy","Energy balance","Where the work goes","The escaping hammers deliver energy. Some stays in the moving instrument. The rest leaves through losses in the strings, board, felt, dampers and catch. The residual measures the balance."],
  room:["Room","Board to listener","The recital hall","Compare pressures near the piano and in the hall. Reflections travel from the vibrating plate via the lid and walls. The markers show receiver locations. The stage setting is illustrative."],
  spectrum:["Spectrum","At the listener","Inside the sound","Each line measures one frequency in a 171 ms window centred here. The lowest note need not be the strongest. Levels are dB relative to 1 Pa, using the right channel or direct mono."],
  live:["Keyboard","Play your own notes","Live grand","Hold middle C silently, strike the C below it and release that lower key. Listen for the strings still ringing at middle C."],
};
const symbols:Partial<Record<Lens,string>>={
  grand:"M3 4q7 0 10 5t8 2v8H3ZM3 15h18M7 15v4m4-4v4m4-4v4",
  hands:"M7 11V5a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-6a1.5 1.5 0 0 1 3 0v7-4a1.5 1.5 0 0 1 3 0v8c0 7-8 9-12 4L3 13q0-3 4 0Z",
  touch:"M4 11a8 8 0 0 1 16 0M6 18q2-3 2-7a4 4 0 1 1 8 0q0 7-3 10m-4-1q3-4 3-9m6 8 2-5",
  action:"M2 6h20M3 17l13-4M6 16l2 5m7-10 2-3 4 4-2 3z",
  strings:"M3 5h18M3 10h18M3 15h18M3 20h18M7 2v20M17 2v20",
  board:"M2 6q5-5 10 0t10 0M2 12q5-5 10 0t10 0M2 18q5-5 10 0t10 0",
  pedal:"M3 6h18v12H3ZM7 13v7m5-7v7m5-7v7",
  power:"M13 2 4 14h7l-1 8 10-13h-8Z",
  room:"M4 13v-2a8 8 0 0 1 16 0v2M4 12h4v8H6q-2 0-2-2Zm16 0h-4v8h2q2 0 2-2Z",
  spectrum:"M3 13v-2m4 6V7m5 15V2m5 16V6m4 9V9",
  live:"M2 5h20v14H2ZM7 5v14m5-14v14m5-14v14M6 5h2v7H6Zm10 0h2v7h-2Z"
};
const materials={grand:"Concert grand",dry:"Pedal lifted",gold:"14K gold · A220"};
const positions={row:"Audience · 4.3 m",hall:"Microphones · 2.8 m",bench:"Piano bench",direct:"Direct · mono"};
const button=(id:string)=>byId<HTMLButtonElement>(id);
const select=(id:string)=>byId<HTMLSelectElement>(id);
const input=(id:string)=>byId<HTMLInputElement>(id);
const click=(id:string,fn:()=>void)=>button(id).onclick=fn;
const pressed=(el:HTMLElement,on:boolean)=>el.setAttribute("aria-pressed",String(on));
function control(where:string,name:string,action:()=>void,on?:boolean){
  const b=document.createElement("button");b.textContent=name;b.onclick=action;
  if(on!==undefined)pressed(b,on);
  byId(where).append(b);return b;
}
function options<T extends string>(id:string,labels:Record<T,string>,keys:T[],choice:T){
  const s=select(id);
  s.replaceChildren(...keys.map(k=>new Option(labels[k],k)));s.value=choice;
}
const viewButtons=new Map<Lens,HTMLButtonElement>();
const midi=pianoInput(()=>{
  button("perform").lastChild!.textContent=" Tap for MIDI";
});
let recital:Recital,screen3d:Stage|undefined,display=initial(),frame:Frame|undefined;
let pinned:Note|undefined,loading=false,live:ReturnType<typeof livePiano>|undefined;
let version=0,request=0,scheduled=0,follow=-1,loadingIndex=-1;
let navigating=false,wasPlaying=false,eventsAt="",error="",lastVolume=.8;
let bars:[number,number][]=[];
let pendingModel=true;
let wished:Lens|undefined,mouse=false,lost=false;
// The last solved moment of the recital, its page, and the view it was
// drawn in. The scene is built on the instrument that was opened first.
let solved:Frame|undefined,leaf:Page|undefined,shown:Display|undefined,home:Model;
let scene:"coming"|"late"|"here"="coming",since=0;
const status=(s:string)=>write("loading",s);
const onError=(e:unknown)=>{
  lost=false;
  error=e instanceof Error?e.message:String(e);
  byId("state").classList.add("error");write("state",error);
  console.error(e);
};
function invalidate(){
  if(!scheduled)scheduled=requestAnimationFrame(()=>{scheduled=0;paint();});
}
function clearError(){
  // The cache drops failed requests. A retry on the same four-second
  // page must also drop the markers that suppress duplicate requests.
  if(error)follow=loadingIndex=-1;
  error="";lost=false;byId("state").classList.remove("error");
}
// What a screen reader says for the playhead.
function tell(){if(recital)input("seek").setAttribute("aria-valuetext",clock(recital.position()));}
function report(){
  if(!recital)return;
  const running=recital.playing&&!recital.halted;
  button("go").querySelector("use")!.setAttribute("href",running?"#pause":"#play");
  button("go").setAttribute("aria-label",running?"Pause":"Play");
  pressed(button("loop"),!!recital.loop);
  pressed(button("pin"),!!pinned);
  pressed(button("mute"),!recital.volume);
  tell();
  if(!error)write("state",loading?"Changing performance…":recital.halted?"Paused by this device · press Play":recital.buffering||recital.dry?"Buffering…":recital.rate!==1?"Silent slow motion":recital.loop?"Looping bar":running?"Playing":"Ready");
  invalidate();
}
function pin(n?:Note){
  pinned=n;display={...display,pin:n?.key};pressed(button("pin"),!!n);
}
function listeningControls(){
  const busy=loading||!!live||!recital;
  select("edition").disabled=busy||(!editions.dry&&!editions.gold);
  select("mic").disabled=busy||select("mic").options.length<2;
}
function take(f:Frame,p:Page){
  if(!frame&&!loading)button("perform").disabled=false;
  frame=solved=f;leaf=p;
}
// One solved moment to build the scene on: the one at the playhead when
// it is asked for, also if the music has moved on when it arrives.
async function instant(){
  while(!solved){
    const here=recital,s=here.position();
    try{
      const page=await here.pages.request(here.index(s));
      if(!solved&&here===recital)take(page.at(s,pinned?.id,display.finger),page);
    }catch(e){
      // Given up for one that is needed more. Ask for that one.
      if(!(e instanceof DOMException&&e.name==="AbortError"))throw e;
    }
  }
}
// The picture follows the music: its programs, the shapes of the
// soundboard and one solved moment, then the scene.
async function raise(){
  scene="coming";since=performance.now();status("The picture is loading…");
  if(lost){clearError();report();}
  let stuck=false;
  try{
    // Many browsers remember that a program did not load and do not ask
    // for it again. Then only a new start of the page helps.
    const programs=insist("The picture",()=>import("./steinwayStage")).catch(e=>{stuck=true;throw e;});
    const [{stage}]=await Promise.all([programs,home.form(),instant()]);
    // The line is free again for the next pictures of the music.
    scene="here";follow=-1;invalidate();
    pendingModel=recital.model!==home;
    const result=await stage(byId("stage"),home,solved!,status);
    screen3d=result;shown=undefined;
    write("renderer",result.canvas.dataset.renderer??"");
    result.onPaint((d,f)=>{if(display.lens===d.lens)overlay(result,d,f,recital.mic);});
    status("");invalidate();
  }catch(e){
    console.error(e);
    scene=e instanceof LineError?"late":"here";
    if(scene==="late"){
      status("The picture did not arrive. The music plays without it.");
      control("loading",stuck?"Reload the page":"Try again",()=>stuck?location.reload():void raise());
    }else status("3D could not start. The recital and graphs are available.");
    follow=-1;invalidate();
  }
}
async function changeEdition(kind:Edition,mic:Mic){
  if(loading||live)return;
  ++request;
  const id=++version,old=recital;
  const continuePlaying=old?.playing;
  const pos=old?.position()??0;
  old?.pause();loading=true;listeningControls();clearError();report();
  byId("recital").inert=byId("score").inert=button("perform").disabled=true;
  if(!old){write("state","Opening the score…");status("Preparing the instrument…");}
  let next:Recital|undefined;
  try{
    const model=old?.model.meta.kind===kind?old.model:await readModel(kind);
    if(!model.files[mic])mic=model.files.hall?"hall":"direct";
    next=new Recital(model,mic,report,onError,old);
    next.volume=old?.volume??Number(input("volume").value)/100;
    // A reload may leave the menu on slow motion, which is silent.
    if(!old)select("speed").value="1";
    next.rate=old?.rate??1;
    next.loop=old?.loop;
    // The music opens before its first picture is here. Later changes wait
    // for both, so that a picture that stands is never taken away.
    if(old&&old.model!==model)await model.form();
    if(!frame)await next.listen(pos);
    const page=frame?await next.ready(pos):next.pages.get(next.index(pos));
    if(id!==version){next.dispose();return;}
    pendingModel||=old?.model!==model;
    old?.dispose();
    recital=next;home??=model;
    if(pinned){
      // Editions may play different performances: follow the stroke of the
      // same key that starts nearest, not the one with the same number.
      const {key,launch}=pinned;
      pin(model.ordered.filter(n=>n.key===key).sort((a,b)=>Math.abs(a.launch-launch)-Math.abs(b.launch-launch))[0]);
    }
    if(display.mode>=model.meta.rank)display={...display,mode:-1};
    bars=Array.from(model.bars);
    select("bar").replaceChildren(...bars.map(([bar])=>new Option(bar?"Bar "+bar:"Pickup",String(bar))));
    options("mic",positions,(Object.keys(positions) as Mic[]).filter(k=>!!model.files[k]),mic);
    select("edition").value=kind;
    input("seek").max=String(recital.end-1);
    write("duration","/ "+clock(recital.end));
    write("provenance",model.notes.length.toLocaleString("en-US")+" strikes · "+model.meta.rank+" board coordinates · 48 kHz");
    follow=loadingIndex=-1;eventsAt="";
    if(page)take(page.at(pos,pinned?.id,display.finger),page);
    recital.seek(pos,continuePlaying);
    tools();
    if(!old)void raise();
  }catch(e){
    next?.dispose();onError(e);
    if(old){select("edition").value=old.model.meta.kind;select("mic").value=old.mic;if(continuePlaying)old.play();}
    else{
      status("The score could not load.");
      control("loading","Try again",()=>void changeEdition(kind,mic));
    }
  }finally{
    if(id===version){
      loading=false;listeningControls();
      byId("recital").inert=byId("score").inert=button("go").disabled=!recital;button("perform").disabled=!frame;report();
      const lens=wished;wished=undefined;
      if(lens)view(lens);
    }
  }
}
function shift(options:Partial<Display>){
  display={...display,...options};
  tools();invalidate();
}
function liveLens(k:Lens){
  return k==="grand"||k==="touch"||k==="action"||k==="strings"||k==="pedal";
}
function view(lens:Lens){
  if(!recital||loading){
    wished=lens;
    for(const [k,b] of viewButtons)pressed(b,k===lens);
    return;
  }
  ++request;
  if(lens!=="live" && live){
    live.dispose();live=undefined;
    byId("keyboard").hidden=true;byId("recital").hidden=byId("score").hidden=false;
    button("perform").lastChild!.textContent=" Play the piano";
  }
  const finger=lens==="touch"||lens==="hands"?display.finger:undefined;
  // Keep the recorder's pin for returning to the phrase. The player
  // keyboard has its own selection and follows the latest stroke.
  display={...display,lens,zoom:false,jack:false,finger,pin:lens==="live"?undefined:pinned?.key,
    inspect:undefined,holdKey:undefined};
  if(lens==="live"){
    recital.pause();
    byId("recital").hidden=byId("score").hidden=true;
    byId("keyboard").hidden=false;button("perform").lastChild!.textContent=" Back to Chopin";
    live=livePiano(frame!,recital.model,midi,f=>{frame=f;invalidate();});
  }
  listeningControls();
  tools();invalidate();
}
function tools(){
  const {lens,layer,mode,mesh,open,zoom}=display;
  for(const [k,b] of viewButtons){
    const playable=k==="live"||liveLens(k)&&(k!=="touch"||live?.hasTouch());
    b.hidden=lens==="live"?!playable:k==="live";
    pressed(b,k===(lens==="live"?display.inspect??"live":lens));
    if(k==="pedal")b.lastChild!.textContent=lens==="live"?"Pedals":views[k][0];
  }
  const [,label,title,lesson]=views[lens];
  const {soft}=recital.model.meta;
  write("section",label);write("probe",soft&&lens==="pedal"?"Two pedals":title);
  const dry=recital.model.meta.kind==="dry";
  write("lesson",lens==="room"&&!recital.model.files.hall?"This single microphone measures pressure one metre above the board. The calculation sums the motion of the plate at the time the sound left it. This position excludes room reflections.":lens==="pedal"&&dry?"The same key strokes run with the foot removed. Only struck keys lift their dampers. Switch to Concert grand to compare the tails.":lens==="grand"&&recital.model.meta.kind==="gold"?
    "The 14K gold wire needs a lower tension to stay below its proof stress. Listen one octave lower with a new plate, struts, bridges, hammer shanks and wire. The same player plays the same piece.":
    soft&&lens==="pedal"?lesson+" The left pedal slides the whole action sideways. Each hammer then misses one string of its pair or trio.":lesson);
  const switches=byId("switches");
  const held=mouse?-1:Array.from(switches.children).indexOf(document.activeElement!);
  switches.replaceChildren();
  const add=(name:string,fn:()=>void,on?:boolean)=>control("switches",name,fn,on);
  const spectrum=lens==="spectrum";
  byId("spectrum").hidden=!spectrum;
  byId("stage").style.visibility=spectrum?"hidden":"visible";
  byId("overlay").hidden=spectrum;
  byId("hint").hidden=spectrum;
  for(const id of ["minus","plus","home"])button(id).hidden=spectrum;
  write("legend",spectrum?"dB re 1 Pa · Hz":lens==="board"?"−  Down     /     +  Up":lens==="live"?"Live · reduced model":"");
  if(lens==="grand"){
    add("Keyboard",()=>shift({zoom:!zoom}),zoom);
    add("Hide lid",()=>shift({open:!open}),open);
    add("See hands",()=>view("hands"));
  }
  if(lens==="hands"||lens==="touch"||lens==="pedal"&&!dry){
    const foot=lens==="pedal";
    if(foot)add("Shoe",()=>shift({layer:"skin",barefoot:false}),layer==="skin"&&!display.barefoot);
    add("Skin",()=>shift({layer:"skin",barefoot:foot||display.barefoot}),layer==="skin"&&(!foot||!!display.barefoot));
    for(const [v,label] of [["tendons","Tendons"],["bones","Bones"]] as const)
      add(label,()=>shift({layer:v}),layer===v);
    if(lens==="touch")add(zoom?"Whole hand":"Pad close-up",()=>shift({zoom:!zoom}),zoom);
    add("Labels",()=>shift({labels:display.labels===false}),display.labels!==false);
    if(!foot){
      const track=document.createElement("select");
      track.id="finger";
      track.setAttribute("aria-label","Follow a finger");
      track.add(new Option("Follow strikes",""));
      for(const side of [-1,1])for(let k=1;k<=5;k++){
        const digit=k*side;
        if(recital.model.fingers.has(digit))track.add(new Option(handName(digit),String(digit)));
      }
      track.value=display.finger===undefined?"":String(display.finger);
      track.onchange=()=>{
        ++request;
        pin();
        display={...display,finger:track.value?Number(track.value):undefined};
        invalidate();
      };
      switches.append(track);
    }
  }
  if(lens==="strings"||lens==="action")add(zoom?"Whole view":lens==="action"?"Hammer close-up":"Strike point",()=>shift({zoom:!zoom,jack:false}),zoom);
  if(lens==="action"){
    add(display.jack?"Whole view":"Jack close-up",()=>shift({zoom:false,jack:!display.jack}),!!display.jack);
    add("Slow 1/400×",()=>{
      select("speed").value=".0025";recital.rate=.0025;void impact(current(),"launch",true);tools();
    },recital.rate===.0025);
    for(const [probe,label] of [["force","Force"],["felt","Felt loop"],["bridge","Bridge"]] as const)
      add(label,()=>shift({probe}),display.probe===probe);
    if(display.probe==="felt")write("lesson","Each wire traces force against elastic compression of the felt. The dot moves out on loading and back on release. Select a point on either branch to inspect that instant.");
    if(display.probe==="bridge")write("lesson","The strings pull on the bridge as the board moves. Positive power feeds the board. Negative power returns to the strings. This trace isolates the elastic part of the load from this key.");
  }
  if(lens==="strings")for(const n of [1,18,60])add(n+"×",()=>shift({wire:n}),display.wire===n);
  if(lens==="board"){
    const list=document.createElement("select");list.setAttribute("aria-label","Soundboard shape");
    list.add(new Option("Played shape","-1"));
    for(let j=0;j<recital.model.meta.rank;j++)list.add(new Option((j+1)+" · "+recital.model.modes[2*j]!.toFixed(1)+" Hz",String(j)));
    list.value=String(mode);list.onchange=()=>shift({mode:Number(list.value)});
    switches.append(list);add("Mesh",()=>shift({mesh:!mesh}),mesh);
    if(mode===-1&&!mesh)for(const n of [1,500,3500])add(n+"×",()=>shift({gain:n}),display.gain===n);
  }
  if(lens==="room"||lens==="spectrum")for(const k of Object.keys(positions) as Mic[])if(recital.model.files[k])
    add(positions[k],()=>void changeEdition(recital.model.meta.kind,k),recital.mic===k);
  if(lens==="pedal"&&recital.model.meta.kind==="gold")
    add("Wooden grand",()=>void changeEdition("grand",recital.mic));
  else if(lens==="pedal"&&editions.dry)
    add(dry?"Bring the foot back":"Lift the foot",()=>void changeEdition(dry?"grand":"dry",recital.mic));
  eventsAt="";byId("events").replaceChildren();
  if(lens==="live"){
    const {inspect,holdKey}=display;
    if(inspect==="touch"){
      write("section","Touch");write("probe","Your last stroke");
      for(const [v,label] of [["skin","Skin"],["tendons","Tendons"],["bones","Bones"]] as const)
        add(label,()=>shift({layer:v}),layer===v);
      add(zoom?"Whole hand":"Pad close-up",()=>shift({zoom:!zoom}),zoom);
      add("Labels",()=>shift({labels:display.labels===false}),display.labels!==false);
      write("lesson","Play a chord. Auto assigns fingers, with the left hand below middle C. Attack isolates the last stroke. Follow key returns to all reachable contacts. MIDI gives no hand pose.");
    }
    live?.inspect(inspect==="touch");
    if(inspect==="grand")add("Hide lid",()=>shift({open:!open}),open);
    if(inspect==="action"||inspect==="strings"){
      const action=inspect==="action";
      if(action){
        add(zoom?"Whole view":"Hammer close-up",()=>shift({zoom:!zoom,jack:false}),zoom);
        add(display.jack?"Whole view":"Jack close-up",()=>shift({zoom:false,jack:!display.jack}),!!display.jack);
      }else{
        add(zoom?"All strings":"Strike point",()=>shift({zoom:!zoom}),zoom);
        for(const n of [1,18,60])add(n+"×",()=>shift({wire:n}),display.wire===n);
      }
      if(action||zoom)add(holdKey===undefined?"Lock key":"Follow keys",
        ()=>shift({holdKey:holdKey===undefined?frame?.controls?.lastKey:undefined}),holdKey!==undefined);
      write("lesson",action?
        "Play any key to follow its lever, hammer and damper. Lock a key to watch it return while you play the next note. The jack follows the measured key dip.":
        "Hold the sustain pedal and play a low octave. Colour tracks stored energy. The first wire of each sounding group shows its displacement.");
    }
    if(inspect==="pedal")write("lesson","From left to right, una corda shifts the strike, sostenuto catches held dampers and sustain lifts all dampers. The two switches show estimated travel.");
    live?.draw();
  }
  if(held>=0)(switches.children[held] as HTMLElement|undefined)?.focus();
}
function events(f:Frame){
  const b=f.blow;
  if(display.lens!=="action"||!b){
    if(eventsAt){byId("events").replaceChildren();eventsAt="";}
    return;
  }
  const key=recital.model.meta.kind+"-"+b.note.id;if(key===eventsAt)return;
  eventsAt=key;byId("events").replaceChildren();
  for(const [name,t] of [["Drive",Math.floor((b.note.start+b.t)/2)],["Let-off",b.t],["Touch",b.hit],["Peak",b.peak],["Clear",b.clear],["Catch",b.caught-1]] as const)
    control("events",name,()=>{pin(b.note);goTo(t,false,true);});
  for(const [i,t] of b.touches.entries())if(i)control("events","Touch "+(i+1),()=>{pin(b.note);goTo(t,false,true);});
}
function goTo(sample:number,play=false,keep=false){
  ++request;clearError();
  if(!keep)pin();
  // Play at the end begins again. Going there does not.
  recital.seek(sample,play&&sample<recital.end-1);
}
async function impact(n:Note,what:"peak"|"launch"|"lead"="peak",play=false){
  if(live||loading)return;
  const id=++request;
  const here=recital;
  recital.pause();pin(n);clearError();
  if(what==="lead"){
    recital.rate=1;select("speed").value="1";void output().resume();
  }
  try{
    const p=await here.pages.request(here.index(n.launch));
    if(id!==request||here!==recital||live||loading)return;
    const b=p.flight.get(n.id);
    if(!b)throw new Error("The hammer history is missing for "+keyName(n.key));
    if(what==="lead"){pin();goTo(n.launch-RATE*1.25,true);tools();}
    else goTo(what==="launch"?b.t:b.peak,play,true);
  }catch(e){if(request===id)onError(e);}
}
// The note at the playhead, also while the picture of it still loads.
function current(){
  const s=recital.position(),{ordered}=recital.model;
  return frame&&recital.index(frame.sample)===recital.index(s)?frame.note:ordered[nearest(ordered,s)]!;
}
function stepStroke(by:number){
  const list=recital.model.fingers.get(display.finger??0),all=list??recital.model.ordered,note=current();
  const at=all.indexOf(note),i=at<0?nearest(all,note.launch):at;
  void impact(all[clamp(i+by,0,all.length-1)]!);
}
function step(by:number){
  pin(current());goTo(recital.position()+by,false,true);
}
// Use one boundary for stepping, looping and the counter. The hands
// overlap at bars 26–27, so the last strike can be from the prior bar.
function barStart(i:number){
  return i===0?0:i===bars.length?recital.end:Math.max(0,bars[i]![1]-Math.round(.065*RATE));
}
function barAt(sample:number){
  let lo=0,hi=bars.length;
  while(lo+1<hi){
    const mid=(lo+hi)>>>1;
    if(barStart(mid)<=sample)lo=mid;else hi=mid;
  }
  return lo;
}
function goBar(i:number){
  const ix=clamp(i,0,bars.length-1);
  goTo(barStart(ix),recital.playing);
}
// The clock follows the sound, also while the picture of it still loads.
function transport(s:number){
  // A hand on the playhead shows its own time.
  if(navigating)return;
  input("seek").value=String(s);
  if(byId("time").textContent!==clock(s)&&document.activeElement!==input("seek"))tell();
  write("time",clock(s));
  write("sample",String(s));
  const bar=barAt(s);
  if(select("bar").selectedIndex!==bar)select("bar").selectedIndex=bar;
  waveform(recital,s);
}
function draw(f:Frame,p:Page){
  take(f,p);shown=display;
  const n=f.note;
  const s=f.sample;
  write("strike",keyName(n.key));
  if(display.lens==="hands"||display.lens==="touch"){
    const free=display.finger!==undefined&&!pinned&&!f.contacting.has(n.digit);
    write("legend",handName(n.digit)+" · "+(free?"Lifted":keyName(n.key)));
  }
  if(display.lens==="action")write("legend",keyName(n.key)+" · "+((s-n.launch)/48).toFixed(2)+" ms");
  score(recital,f);
  panel(recital,f,p,display);events(f);
}
function paint(){
  if(!recital)return;
  if(live){
    live.draw();
    const legend=display.inspect==="touch"?
      (frame?.contacting.size?handName(frame.note.digit)+" · "+keyName(frame.note.key)+
        (frame.touchTime!==undefined?" · "+(frame.touchTime*1000).toFixed(2)+" ms":
          frame.key.size>1?" · "+frame.contacting.size+" of "+frame.key.size+" contacts":""):"Play a key"):
      display.inspect==="action"||display.inspect==="strings"&&display.zoom?
      (display.holdKey===undefined?"Following ":"Locked on ")+keyName(display.holdKey??frame?.controls?.lastKey??60):
      display.inspect==="strings"?"Wire motion · "+display.wire+"×":"Live · reduced model";
    write("legend",legend);
  }
  else{
    const here=recital;
    const s=recital.position(),i=recital.index(s);
    // Until the scene is here, the line is for the scene, but no longer
    // than half a minute: a line that hangs must not stop the graphs.
    const coming=scene==="coming"&&performance.now()-since<3e4;
    const p=recital.pages.get(i),next=recital.ahead(s,coming);
    transport(s);
    // The music goes on when one picture is lost. So does the page.
    if(p&&lost&&recital.playing){clearError();report();}
    const missed=(j:number)=>(e:unknown)=>{
      // A picture given up on the way is no error.
      if(recital!==here||here.index(here.position())!==j||e instanceof DOMException&&e.name==="AbortError")return;
      onError(e);lost=!here.pages.get(j);
    };
    if(next!==undefined){
      follow=-1;
      if(next>=0)void here.pages.request(next).then(()=>{if(recital===here)invalidate();},missed(next));
    }else if(i!==follow){
      follow=i;
      for(const j of coming?[i]:[i,i+1,i-1])if(j>=0&&j<recital.model.files.pages.length){
        void here.ready(j*here.size).then(()=>{if(recital===here)invalidate();},missed(j));
      }
    }
    if(p){
      if(loadingIndex!==-1){loadingIndex=-1;report();}
      draw(p.at(s,pinned?.id,display.finger),p);
    }else if(loadingIndex!==i){
      loadingIndex=i;
      if(!error&&frame)write("state","Loading motion…");
      // ready() above reports failures of either stream for the current
      // page. Motion can still paint before the audio decoder finishes.
      if(next===undefined)void here.pages.request(i).then(()=>{if(here===recital)invalidate();},()=>{});
    }
    if(recital.playing)invalidate();
    if(!p){
      // The last picture stands until the next is here. A view that is
      // chosen meanwhile shows that moment.
      const turned=solved&&leaf&&display!==shown;
      if(turned)draw(solved!,leaf!);
      const note=current();
      write("strike",keyName(note.key));score(recital,{sample:s,note});
      if(!turned)return;
    }
  }
  if(screen3d&&frame){
    screen3d.update(display,frame,!!live||recital.playing,pendingModel?recital.model:undefined);
    pendingModel=false;
  }
}

function toggle(){
  if(!recital||loading||live)return;
  ++request;clearError();
  if(recital.halted)void output().resume().catch(onError);
  else if(recital.playing)recital.pause();
  else{
    if(recital.rate===1)pin();
    recital.play();
  }
}
function volume(value:number){
  input("volume").value=String(Math.round(value*100));recital.volume=value;report();
}
function enlarge(){
  const wide=document.body.classList.toggle("wide");pressed(button("wide"),wide);
  button("wide").title=wide?"Exit enlarged view":"Enlarge view";
  button("wide").setAttribute("aria-label",button("wide").title);invalidate();
}
for(const k of ["live",...Object.keys(symbols).filter(k=>k!=="live")] as Lens[]){
  const b=control("views",views[k][0],()=>{
    if(!live)view(k);
    else shift({inspect:liveLens(k)?k:undefined,zoom:false,jack:false});
  });
  b.hidden=k==="live";
  b.id="view-"+k;
  b.insertAdjacentHTML("afterbegin",'<svg viewBox="0 0 24 24"><path d="'+symbols[k]+'"/></svg>');
  viewButtons.set(k,b);
}
click("guide",()=>byId<HTMLDialogElement>("method").showModal());
click("perform",()=>view(live?"grand":"live"));
click("go",toggle);
click("restart",()=>goTo(0,recital.playing));
// Mute returns to the level that was chosen, not to one passed on the way to zero.
const chosen=()=>{if(recital?.volume)lastVolume=recital.volume;};
input("volume").onpointerdown=input("volume").onfocus=chosen;
click("mute",()=>{chosen();volume(recital.volume?0:lastVolume);});
input("volume").oninput=()=>volume(Number(input("volume").value)/100);
select("edition").onchange=()=>void changeEdition(select("edition").value as Edition,recital.mic);
select("mic").onchange=()=>void changeEdition(recital.model.meta.kind,select("mic").value as Mic);
select("speed").onchange=()=>{
  const s=recital.position();recital.rate=Number(select("speed").value);
  goTo(s,recital.playing,recital.rate!==1);tools();
};
click("loop",()=>{
  const s=recital.position(),i=barAt(s);
  if(recital.loop){recital.loop=undefined;goTo(s,recital.playing,true);return;}
  const a=barStart(i),b=barStart(i+1);
  recital.loop={from:a,to:b};goTo(a,recital.playing);
});
select("bar").onchange=()=>goBar(select("bar").selectedIndex);
click("nextBar",()=>goBar(barAt(recital.position())+1));
click("prevBar",()=>goBar(barAt(recital.position())-1));
click("prev",()=>stepStroke(-1));click("next",()=>stepStroke(1));
click("less",()=>step(-1));click("more",()=>step(1));
click("inspect",()=>{const n=current();view("action");void impact(n);});
click("pin",()=>{++request;pin(pinned?undefined:current());invalidate();});
click("lead",()=>void impact(current(),"lead",true));
click("home",()=>screen3d?.reset());
click("minus",()=>screen3d?.zoom(1.23));click("plus",()=>screen3d?.zoom(.813));
click("wide",enlarge);
const seek=input("seek");
let moved=false;
seek.oninput=()=>{
  moved=true;
  if(!navigating){++request;wasPlaying=recital.playing;recital.pause();navigating=true;}
  waveform(recital,Number(seek.value));write("time",clock(Number(seek.value)));
};
seek.onchange=()=>{
  const s=Number(seek.value);
  navigating=false;goTo(s,wasPlaying);wasPlaying=false;
};
seek.onfocus=tell;
// Some phones move a slider only by its thumb, which is not drawn here.
seek.onpointerdown=()=>{moved=false;};
seek.onclick=e=>{
  if(moved||!e.detail||!recital)return;
  const box=seek.getBoundingClientRect();
  goTo(clamp((e.clientX-box.left)/box.width,0,1)*(recital.end-1),recital.playing);
};
seek.onkeydown=e=>{
  const by=({ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1,PageUp:10,PageDown:-10} as Record<string,number>)[e.key];
  if(!by||!recital||e.metaKey||e.ctrlKey||e.altKey)return;
  e.preventDefault();goTo(clamp(recital.position()+by*RATE,0,recital.end-1),recital.playing);
};
byId("roll").onclick=e=>{
  const n=choose(e);
  if(n){view("action");void impact(n);}
};
byId("plot").onclick=e=>{
  if(live&&display.inspect==="touch")live.examine(e.offsetX/byId("plot").clientWidth);
  if(live||!frame)return;
  if(display.lens==="board"){
    shift({mode:clamp(Math.floor(e.offsetX/byId("plot").clientWidth*recital.model.meta.rank),0,recital.model.meta.rank-1)});
    return;
  }
  const s=plotSample(e.offsetX,e.offsetY);if(s!==undefined){pin(frame.note);goTo(s,false,true);}
};
// A control keeps the keyboard after a mouse click in most browsers. Space
// would press it again and the arrows would move it, not the music.
window.addEventListener("pointerdown",()=>{mouse=true;},true);
window.addEventListener("keydown",()=>{mouse=false;},true);
for(const kind of ["click","change"])byId("studio").addEventListener(kind,e=>{
  const at=document.activeElement;
  // A list that loses the keyboard closes. It gives it up after the choice.
  if(at instanceof HTMLSelectElement&&kind==="click")return;
  if(mouse&&at instanceof HTMLElement&&at!==document.body&&at.contains(e.target as Node))at.blur();
});
// A closed dialog gives the keyboard back to the button that opened it.
byId("method").addEventListener("close",()=>{if(mouse&&document.activeElement instanceof HTMLElement)document.activeElement.blur();});
window.addEventListener("keydown",e=>{
  if(e.key==="Escape"&&document.body.classList.contains("wide")){enlarge();return;}
  if(!recital||loading||live||e.metaKey||e.ctrlKey||e.altKey||byId<HTMLDialogElement>("method").open)return;
  if(e.target instanceof HTMLSelectElement||e.target instanceof HTMLInputElement&&e.code!=="Space")return;
  if(e.code==="Space"){
    // A focused button is pressed by the browser, Play included.
    if(e.target instanceof HTMLButtonElement)return;
    e.preventDefault();if(!e.repeat)toggle();
  }
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
    e.preventDefault();(e.shiftKey?stepStroke:step)(e.key==="ArrowRight"?1:-1);
  }
});
window.addEventListener("resize",invalidate);
window.addEventListener("online",()=>{
  if(scene==="late")void raise();
  if(!error)return;
  if(recital){clearError();report();}
  else void changeEdition("grand","hall");
});
document.addEventListener("visibilitychange",()=>{
  if(!document.hidden&&recital?.playing&&recital.rate===1&&output().state!=="running")void output().resume().catch(()=>{});
});
window.addEventListener("pagehide",e=>{
  if(e.persisted){recital?.pause();if(live)view("grand");}
  else{live?.dispose();midi.dispose();recital?.dispose();screen3d?.dispose();}
});
options("edition",materials,(Object.keys(materials) as Edition[]).filter(k=>!!editions[k]),"grand");
byId("comparisons").hidden=!editions.gold&&!editions.dry;
byId("goldStudy").hidden=!editions.gold;
byId("dryStudy").hidden=!editions.dry;
void changeEdition("grand","hall");
