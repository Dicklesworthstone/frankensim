import "./guitar.css";
import {RATE,INTERVAL,LEAD,FINGERS,STOP,SURFACE,TIP,SWEEP,COVER,PALM,PULL,instrument,stringName,order,onset,plants,rests} from "./guitar-engine.js";
import {PERIOD,peakTouch,contactHistory} from "./guitar-pages.js";
import {grips,grasp,harmonic,nodes,link,motion as command,tremolo,pickingStudy} from "./guitar-technique.js";
import {stationAt} from "./guitar-posture.js";
import {readInstruments,readProgram,Transport,channels} from "./guitar-transport.js";
import {LineError,onLine,program} from "./insist.ts";
import {timelineKeys} from "./handling.ts";
import {score,probes,bandHz,tablature,wristLoads,contactTrace,watchPlots} from "./guitar-plots.js";
import {MidiPlayer} from "./guitar-midi.js";
import {listenToMidi} from "./live/midiPorts.ts";
import {midiPermission} from "./live/midiInput.ts";

const $=s=>document.getElementById(s);
const press=(id,on)=>$(id).setAttribute("aria-pressed",String(on));
const setText=(node,s)=>{if(node.textContent!==s)node.textContent=s;};
const title=(id,s)=>setText($(id),s);
const pitch=n=>["C","C♯","D","E♭","E","F","F♯","G","G♯","A","B♭","B"][n%12]+(Math.floor(n/12)-1);
const elapsed=t=>Math.floor(t/(60*RATE))+":"+String(Math.floor(t/RATE)%60).padStart(2,"0");
const views={
  whole:["The instrument","Six strings, one body","Watch the quiet strings. A pluck moves the bridge beneath all six, so even a string the player missed can pick up energy."],
  hands:["The player","Under the fingertip","Find a pull-off, then play at 1/400×. The pad rolls until the string slips free. Watch the tendons pull and the pad flatten against the wire. Toggle Anatomy to see the skin."],
  release:["The attack","Over the edge","Catch a release, then step back a few samples. The dark mark tracks twist in the string. Watch the force arrow turn as the string leaves the rounded tip."],
  plate:["The soundboard","The bridge gives back","Gold and teal mark opposite motions of the top. Below zero, power flows back from the saddle into the selected string. Turn on Motion to lift the surface."],
  inside:["The cutaway","A diagonal in the fan","Eleven supports stiffen the top. Look across the hole at the long diagonal. It ties the two sides together at different distances from the bridge. The deeper bars support the back."],
  modes:["Plate and air","Where the top bends","Pick one of the first sixteen shapes. Opposite colours move in opposite directions. The shape is fixed, while the bars show how much energy the player puts into each mode."],
  air:["The cavity","A breath of air","When the plates squeeze the air, the plug in the soundhole accelerates. The trace pairs pressure vertically with outward air speed horizontally. A loop means they peak at different times."],
  spectrum:["The listener","The spectrum","Drag across a peak. Solo band changes only what you hear. The spectrum spans 85 ms. Ticks mark sound arriving from the saddle. Gold traces your seat and teal the direct sound."]
};
function locate(list,t,byTouch=false){
  let lo=0,hi=list.length;
  while(lo<hi){
    const mid=(lo+hi)>>>1,e=list[mid];
    if((byTouch?onset(e):e[0])<=t)lo=mid+1;
    else hi=mid;
  }
  return lo-1;
}
const empty=(i)=>[-1,i,0,-1,0,120,0,0,0];
let transport,stage,collection,assembly,player,voices,ordered;
let chord="Open",shape,legato=false,rotating=false,apoyando=false,staccato=false;
let view="whole",selected=4,follow=true,motion=false,mesh=false,mode=0,pressure=true;
let closeUp="left",playerOn=true,cut=true,bones=false;
let flow=false,orbit=false;
const instrumentViews=["anatomy","full","recital","body","neck"];
const studies=[...document.querySelectorAll("[data-camera]")];
let instrumentFrame="anatomy",detailPlayer=false,enlarged="",palmar=true,deepLayer=false,names=true,expanded=false;
let tabEnabled=true,tabHits=[],longest=0,chosen;
function tabIndex(t){
  return inspecting(t)?chosen.i:locate(player.events,t);
}
function inspecting(t){
  return chosen?.revision===transport.revision&&(t===chosen.sample||transport.slow?.inspection);
}
const showingPlayer=()=>$("detail").value?detailPlayer:playerOn;
const fingers=["Thumb","Index · 1","Middle · 2","Ring · 3","Little · 4","Thumb · p","Index · i","Middle · m","Ring · a","Little"];
function identify(section,row,event){
  const fixed=Number($("digit").value);
  if(fixed>=0)return fixed;
  const right=closeUp==="right";
  let digit=right?5+event[6]:player.seats[event[9]]?.[4]||1;
  let priority=-1;
  for(let i=1;i<=9;i++){
    if((i>=5&&closeUp==="left")||(i<5&&right))continue;
    const s=section[SURFACE+i*TIP]-1;
    if(s<0)continue;
    const k=FINGERS+i*TIP;
    const rank=(s===selected?100:0)+(row[k+11]!==4?50:0)+row[k+7];
    if(rank>priority){priority=rank;digit=i;}
  }
  return digit;
}
let bar=0,scheduled=false,loading=true,opening=false;
const hand=[],strings=[],keys=[],codes=Array.from("ASDFGHTREW",letter=>"Key"+letter);
let linkId=0;
const active=new Map();
let lesson,recital,decay;
const demonstrations=document.querySelectorAll("[data-phrase]");
function markLesson(key,message="Choose a technique to hear it"){
  lesson=key;
  title("lesson",message);
  for(const b of demonstrations)b.setAttribute("aria-pressed",String(b.dataset.phrase===key));
}
// Each comparison is a real input on the same AudioWorklet clock.
// The next stroke waits for a frame of the previous one. No timers
// survive a stopped worklet, a hidden tab or a visitor taking over.
function compareStrokes(t){
  if(!recital||t<recital.next)return;
  release("example");
  const n=recital.notes.shift();
  if(n==null){transport.observe=null;recital=null;markLesson();return;}
  recital.next=t+RATE*1.25;
  if(recital.key==="short"){
    recital.returnMs=n;
    if(!n)decay={curves:[[],[]],peak:0};
    const curve=decay.curves[n?1:0],wire=22+10;
    let off,until;
    // Collect every delivered packet, including those between two
    // paints. Align the two curves on the nail leaving string V.
    transport.observe=(first,last,row)=>{
      if(off==null){
        for(let i=first;i<=last;i++)if(transport.at(i,wire+9)){off=i;break;}
        if(off==null)return;
      }
      if(last-off>RATE)return;
      if(until!=null&&first!==until+1)curve.push([NaN,NaN]);
      until=last;
      const energy=row[wire+7]*1e6;
      decay.peak=Math.max(energy,decay.peak);
      curve.push([(last-off)/RATE,energy]);
      if(n&&decay.touch==null){
        for(let i=Math.max(first,off+n*RATE/1000);i<=last;i++){
          if(transport.at(i,wire+2)>0){decay.touch=(i-off)/RATE;break;}
        }
      }
    };
    pluck("example",1);
    markLesson("short",n?"Short · catch the A":"Long · let the A ring");
    return;
  }
  choose("Open",n);
  pluck("example",1);
  const aim=nodes[n];
  markLesson("chime",(aim?"Touch "+aim.mark:"Open string")+" · "+pitch(player.tuning[1]+(aim?.interval??0)-(transport.name==="gold"?12:0)));
}
function endComparison(){
  decay=null;
  transport.observe=null;
  if(!recital)return;
  const pattern=recital.pattern;
  recital=null;
  if(pattern){
    transport.send({hush:true});
    for(const e of hand)e[3]=transport.liveTime;
  }else release("example");
  markLesson();
}
// The status line speaks to a screen reader. The running account of every note
// beside it does not.
let notice="",waiting="",lost=false;
const LOST="The connection was lost. Loading goes on as soon as it is back.";
function tell(text){title("reading","");title("status",text);}
function wait(text){waiting=text;if(text)tell(lost?LOST:text);}
onLine(gone=>{
  lost=gone;
  if(waiting)wait(waiting);
  else redraw();
});
function fail(e,retry){
  if(expanded)$("expand").click();
  if(transport)transport.observe=null;
  decay=null;
  recital=null;markLesson();
  const playing=!!transport?.playing;
  retry??=transport?()=>go(transport.t,playing):()=>location.reload();
  waiting="";
  tell(transport?"Playback stopped.":"The guitar could not load.");
  transport?.stop();
  if(transport?.live){
    active.clear();
    transport.hand(false);
    manualControls(false);
    retry=manual;
  }
  if(transport&&!transport.pages.worker){
    loading=true;
    lock(true);
    $("build").disabled=$("courses").disabled=false;
    tell("Could not load this instrument.");
    retry=change;
  }
  title("play","Play");title("widePlay","Play");
  reportError(e,retry);
}
function reportError(e,retry){
  $("error").hidden=false;
  title("reason",e.message||String(e));
  // On a phone the transport is a screen below.
  $("error").scrollIntoView({block:"nearest"});
  $("retry").onclick=()=>{$("error").hidden=true;retry();};
  console.error(e);
}
function redraw(){
  if(scheduled)return;
  scheduled=true;
  requestAnimationFrame(render);
}
function render(){
  scheduled=false;
  const tr=transport;
  if(!tr||loading)return;
  const manual=tr.manual;
  const tick=manual?{sample:tr.liveTime,row:tr.liveRow,section:tr.section}:
    tr.pages.moment(tr.current(),tr.playing&&!tr.slow&&!tr.buffering);
  if(tr.buffering){
    if(!waiting)tell(lost?LOST:"Preparing playback…");
    title("play","Pause");title("widePlay","Pause");
  }else if(tr.playing)redraw();
  if(!tick?.section){
    if(!waiting&&(lost||notice))tell(lost?LOST:notice);
    return;
  }
  const {sample:t,row,section}=tick;
  if(manual&&recital&&!recital.pattern)compareStrokes(t);
  const hands=manual?hand:voices.map((list,i)=>list[locate(list,t,true)]||empty(i));
  if(manual&&tr.plan?.repeat){
    const {time,s,d,x,depth,id}=tr.plan.repeat,e=hands[s];
    // The last worklet snapshot can still describe the previous figure
    // while the new thumb stroke is travelling to the string.
    if(e&&e[0]<time&&id===recital?.cycle&&(recital?.pattern||time<e[3])&&time<=t&&!e.pending){
      e[0]=time;e[4]=depth;e[5]=x;e[6]=d;e[7]=0;
      if(recital?.pattern){
        e[2]=shape.frets[s];e[3]=Infinity;
        markLesson(recital.key,recital.pattern+" · "+"pima"[d]+" on string "+stringName(s));
      }
      e.angle=Math.round(Math.abs(tr.plan.repeat.angle)*180/Math.PI);
      if(follow)selected=s;
    }
  }
  // A requested slur may have arrived in the middle of another
  // reach. Show the gesture actually taken on the 48 kHz clock.
  if(manual&&tr.plan?.lastLink){
    const {slur,lastLink}=tr.plan;
    for(const e of hands)if(e.pending&&e.pending<=lastLink){
      if(slur?.id===e.pending){
        if(t<slur.onset)continue;
        e[0]=slur.onset;e[7]=1;e[10]=slur.rising?1:-1;
      }
      delete e.pending;
    }
  }
  if(!manual&&follow){
    const k=locate(ordered,t,true);
    selected=ordered[Math.max(0,k)]?.[1]??4;
  }else if(manual&&row[SWEEP+1]){
    const s=row[SWEEP+2];
    if(follow)selected=s;
  }
  if(!manual){
    bar=barAt(t);
    if($("bars").selectedIndex!==bar)$("bars").selectedIndex=bar;
    setText($("time").firstChild,elapsed(t)+" ");
    title("play",tr.playing?"Pause":t>=tr.limit-1?"Replay":"Play");
    title("widePlay",$("play").textContent);
  }
  const gold=tr.name==="gold";
  const touch=!manual&&inspecting(t)&&chosen.digit?chosen:null;
  const replay=tr.slow?.inspection;
  title("slowStroke",replay?"Hold stroke":"▷ Slow stroke");
  if(touch)touch.load=row[touch.digit<5?FINGERS+TIP*touch.digit+7:24+10*player.events[touch.i][1]];
  if(!$("tablature").hidden){
    const open=player.tuning.map(n=>pitch(n-(gold?12:0)));
    // Look back far enough for the tail of the longest written note.
    const first=Math.max(0,locate(player.events,t-longest-RATE));
    tabHits=tablature($("staff"),player,t,selected,open,first,touch?.i);
    const index=tabIndex(t),e=player.events[Math.max(0,index)];
    const name=pitch(player.tuning[e[1]]+e[2]-(gold?12:0));
    const stroke=e[10]>0?"hammer-on":e[10]<0?"pull-off":["thumb","index","middle","ring"][e[6]];
    const staff=$("staff");
    staff.setAttribute("aria-valuenow",Math.max(1,index+1));
    const force=touch?", "+touch.load.toFixed(2)+" N":"";
    staff.setAttribute("aria-valuetext",name+", string "+stringName(e[1])+", fret "+e[2]+", "+stroke+force);
    title("strokeName",index<0?"Frets · 0 open":t>=e[3]?"String "+stringName(e[1]):name+" · "+stroke);
  }
  const card=gold?assembly.gold:assembly.wood;
  const resting=!manual&&player.covers.some(([on,n])=>on<=t&&t<on+n);
  const palm=resting&&view==="hands"&&closeUp!=="left"&&["-1","9"].includes($("digit").value);
  const digit=palm?9:identify(section,row,hands[selected]);
  const damping=row[FINGERS+digit*TIP+11]===9;
  const partial=manual&&hands[selected][3]>t?hands[selected].partial:0;
  let pad=0;
  for(let i=5;i<10;i++){
    if(section[SURFACE+i*TIP]===selected+1&&row[FINGERS+i*TIP+11]===9)pad=i;
  }
  const study=view==="whole"&&instrumentFrame==="anatomy";
  const showHands=view==="hands"||(view==="whole"&&showingPlayer());
  const airMap=view==="air"&&pressure;
  const power=view==="plate"&&flow;
  if(power&&!manual&&t>=INTERVAL&&t%INTERVAL<5760)tr.pages.request(Math.floor(t/INTERVAL)-1);
  const d={t,at:tr.at,row,hands,s:selected,view,mode,airMap,card,build:tr.name,decay,
    power,average:Number($("average").value),orbit,partial,
    field:motion&&!$("field").hidden,mesh:mesh&&!$("mesh").hidden,
    showHands,study,enlarged,touch,palmar,names,cut:study||view==="hands"&&cut,bones:!study&&bones,digit,palm,
    deepLayer:study&&enlarged==="wrist"&&palmar&&deepLayer,
    trimSleeves:study||view==="hands"&&gripView()!=="hands",
    focus:view==="hands"&&Number($("digit").value)>=0,
    moving:tr.playing||manual,manual,ear:tr.ear,band:tr.band,isolate:tr.isolate,player,plan:tr.plan,section};
  const captions={
    whole:(gold?"14K gold · −8va":tr.name==="bridge"?"Sul ponticello":"Spruce · rosewood")+
      (motion?(showHands?"  /  plate relief":"  /  strings ×6"):""),
    hands:palm?"Wrist "+(section[PALM]*1000).toFixed(2)+" mm  /  Palm edge  /  "+(row[COVER+selected]>0?"Touching":"Clear"):(digit>=5?"Right":"Left")+"  /  "+fingers[digit]+"  /  "+
      ["Free","Stroke","Seating","Hammer-on","Holding","Pull-off","Leaving fret","Bracing","Lifting",
        section[SURFACE+digit*TIP+3]?"Rest stroke":"Damping","Light touch"][row[FINGERS+digit*TIP+11]],
    release:(partial?"Harmonic · "+nodes[partial].mark:pad?"Soft pad":"Nail section")+"  ·  string "+stringName(selected)+"  /  sample "+t.toLocaleString("en-US"),
    inside:"11 braces · 4 bars  /  String "+stringName(selected)+"  /  ΔT "+row[PULL+selected].toFixed(3)+" N",
    air:airMap?"Inside top  ·  16 modes  /  ±12 Pa":"Hole  ·  Ø 87 mm     /     Air  ·  13.04 L",
    modes:"Mode "+(mode+1)+"  ·  "+(card.modes[mode][0]/(2*Math.PI)).toFixed(1)+" Hz  /  basis",
    plate:power?"Bridge power  /  "+d.average+" ms mean  /  mW":"Top  ·  16 modes  /  ±8 µm"+(motion?"  /  relief":""),
    spectrum:"Pressure · dB re 1 Pa  /  11.72 Hz bins"
  };
  if(view==="hands"){
    const [,lens,lead]=description(view);
    title("lens",cut&&bones?"Inside the grip":palm?"Damping a chord":damping?"Quieting one string":lens);
    title("lead",cut&&bones?"Follow the arc of each fingertip. Four fingers bend at three knuckles. The thumb has two phalanges and turns at the base of the palm.":
      palm?"The wires push the wrist above its resting target. Step back 10 ms at a time. Which string touches first? Anatomy shows the two contact patches on each wire.":
      damping&&section[SURFACE+digit*TIP+3]?"After the nail lets go, the same finger lands on the string beside it. Watch the pressure rise as the wire moves into the soft pad.":
      damping&&manual?"The finger that plucked this string has come back. Watch the wire push against the pad as its motion dies away.":
      damping&&digit===5?"The thumb returns to the bass it just played. Step through the landing to see the open string push back against the pad. Listen for how long the other two notes ring.":
      damping?"The ring finger returns as the middle finger plays the string beside it. Step back 1 ms at a time. Watch the wire bounce against the soft pad before it settles.":lead);
  }else if(view==="release"){
    const [sub,lens,lead]=description(view);
    title("tag","03   /   "+(pad?"Damping":sub));
    title("lens",pad?"A returning fingertip":lens);
    title("lead",pad?"The vertical mark shows where the pad meets the string. Step back to the first bump in the force trace. Does the string lose contact again?":lead);
  }
  if(study){
    // Sum simultaneous contacts, including a planted finger. The
    // wrist readout reports the combined long flexor load in the hand.
    d.wrist=wristLoads(row);
    let left=0,right=0;
    for(let i=1;i<5;i++)left+=row[FINGERS+i*TIP+7];
    for(let s=0;s<player.tuning.length;s++)right+=row[24+s*10];
    const curves=contactHistory(tr.at,t,tr.traceSpan);
    const peakHold=manual||tr.playing&&!tr.slow;
    // Each trace flexes beside its own label in a fixed grid column.
    // Measure and draw all three before changing any label's width.
    const loads=[left,d.wrist.total,right];
    for(let i=0;i<loads.length;i++){
      const peak=contactTrace(studies[i].querySelector("canvas"),curves[i]);
      if(peakHold)loads[i]=peak;
    }
    probes(d);
    for(const [i,force] of loads.entries()){
      const text=(peakHold?"peak ":"")+force.toFixed(2);
      setText(studies[i].lastElementChild,text+" N");
    }
    const labels={pads:"Left · fingertip contact",wrist:palmar?"Right · flexors · palm side":"Right · extensors · back of hand",nails:"Right · nail and pad"};
    if(d.deepLayer)labels.wrist="Right · deep flexors";
    captions.whole=labels[enlarged]||captions.whole;
    if(touch&&enlarged!=="wrist"){
      const [,s]=player.events[touch.i];
      captions.whole=(touch.digit<5?"Left":"Right")+" · "+fingers[touch.digit]+" · String "+stringName(s)+" · "+touch.load.toFixed(2)+" N";
    }
    if(replay)captions.whole+=" · 1/400× silent";
  }
  title("caption",captions[view]);
  if(!$("liveLine").hidden){
    const f=row[STOP+selected];
    const note=partial?nodes[partial].interval:f;
    title("liveLine","String "+stringName(selected)+"  ·  "+(partial?"Harmonic "+nodes[partial].mark+" → ":(f?"Fret "+f:"Open")+"  ·  ")+
      pitch(player.tuning[selected]+note-(gold?12:0))+"  ·  ΔT "+row[PULL+selected].toFixed(2)+" N");
  }
  for(let s=0;s<strings.length;s++){
    const n=player.tuning[s]-(gold?12:0);
    const f=row[STOP+s],sounding=f>0||hands[s][3]>t;
    const button=strings[s];
    const pressed=String(selected===s);
    if(button.getAttribute("aria-pressed")!==pressed)button.setAttribute("aria-pressed",pressed);
    button.style.setProperty("--activity",Math.min(100,14*Math.log1p(1e6*row[22+s*10+7]))+"%");
    const aim=manual&&sounding&&hands[s].partial?nodes[hands[s].partial]:null;
    setText(button.firstChild,pitch(n+(aim?.interval??f)));
    setText(button.lastChild,aim?.mark??(sounding?"f"+f:"S"+stringName(s)));
    if(manual){
      const note=shape?.frets[s]??0;
      if(keys[s].disabled!==(note<0))keys[s].disabled=note<0;
      const offset=aim?.interval??nodes[nodeChoice()]?.interval??(shape?.name==="Open"?Number($("fret").value):note);
      setText(keys[s].lastChild,note<0?"×":pitch(n+offset));
      keys[s].classList.toggle("held",activeHas(s)||!!row[SWEEP+1]&&s===row[SWEEP+2]);
    }
  }
  if(!study)probes(d);
  if(!manual){
    $("seek").value=t;
    $("marker").style.left=100*t/tr.limit+"%";
  }
  stage?.render(d);
  const event=hands[selected];
  const message=manual?"Playing by hand · "+(shape?.name??chord):tr.name==="gold"?"14K gold · solid wires tuned one octave down":
    tr.name==="bridge"?"Right wrist at 51% of the original distance":"Nylon trebles · wound basses · drop D";
  const x=manual?event[5]:stationAt(event[5],event[6],tr.name==="bridge");
  const gesture=resting?"Palm · "+row[COVER+selected].toFixed(3)+" N":
    partial?"Natural harmonic · "+nodes[partial].mark:
    pad?fingers[pad]+(section[SURFACE+pad*TIP+3]?" · rest stroke":" · damping"):
    event.pending||event[0]<0||t>=event[3]?"":event[7]?(event[10]>0?"Hammer-on":"Pull-off"):
      "pima"[event[6]]+" · "+x.toFixed(1)+" mm from saddle"+(event.angle?" · "+event.angle+"°":"");
  if(!waiting&&!tr.buffering){
    title("status",notice);
    title("reading",notice?"":message+"   /   String "+stringName(selected)+(gesture?" · "+gesture:""));
  }
}

function showTab(){
  const available=view==="whole"&&["anatomy","recital"].includes(instrumentFrame)&&!transport.manual;
  $("tabToggle").hidden=!available;
  $("slowStroke").hidden=!(available&&instrumentFrame==="anatomy");
  $("transportMini").hidden=!expanded||transport.manual;
  $("backNote").hidden=$("nextNote").hidden=$("slowStroke").hidden;
  press("tabToggle",tabEnabled);
  $("lead").hidden=available&&tabEnabled;
  $("tablature").hidden=!$("lead").hidden;
  if($("tablature").hidden)tabHits=[];
}
function show(name){
  view=name;
  showTab();
  for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
  const [sub,lens,lead]=description(view);
  const index=Object.keys(views).indexOf(view)+1;
  title("tag","0"+index+"   /   "+sub);
  title("lens",lens);title("lead",lead);
  const power=view==="plate"&&flow;
  const graph=power||["release","spectrum"].includes(view);
  $("plot").hidden=!graph;$("renderer").hidden=$("stageTools").hidden=graph;
  $("mode").hidden=view!=="modes";
  $("pressure").hidden=view!=="air";
  $("flow").hidden=view!=="plate";
  $("average").hidden=!power;
  $("orbit").hidden=view!=="inside";
  $("mesh").hidden=power||(!["whole","plate","modes"].includes(view)&&!(view==="air"&&pressure));
  $("field").hidden=power||!["whole","plate"].includes(view);
  const study=view==="whole"&&instrumentFrame==="anatomy";
  $("studies").hidden=!study;
  $("palmar").hidden=$("names").hidden=!study||enlarged!=="wrist";
  $("deepLayer").hidden=$("palmar").hidden||!palmar;
  $("window").classList.toggle("studying",study);
  for(const id of [...instrumentViews,"detail"])$(id).hidden=view!=="whole";
  $("player").hidden=view!=="whole"||study;
  for(const id of instrumentViews)press(id,instrumentFrame===id);
  for(const id of ["left","right","hands","cut","digit"])$(id).hidden=view!=="hands";
  $("bones").hidden=view!=="hands"||!cut;
  for(const id of ["rest","hammer","pull","plant","gesture"])$(id).hidden=view!=="hands"||transport.manual;
  $("liveLine").hidden=!(transport.manual&&view==="release");
  $("listenBand").hidden=view!=="spectrum";
  $("plot").classList.toggle("tuning",view==="spectrum");
  if(view!=="spectrum"&&transport.isolate){
    transport.listen(transport.band,false);press("isolate",false);
  }
  if(stage&&!graph)stage.frame(cameraView());
  redraw();
}
const details={
  head:["Where the string begins","Trace one wire from its winding through a notch in the nut. The string vibrates from there to the saddle until a fret shortens it."],
  machines:["A turn of the key","The worm on each button shaft advances a toothed wheel. Follow the axle through the side plate to the roller. The tuning machines stay fixed during the performance."],
  heel:["The Spanish heel","Orbit the joint from the back. The neck widens into the shoulders of the body and narrows again towards its dark cap."],
  back:["The arch across the grain","Follow the centre seam from the heel to the tail. The back curves lengthwise and across the bouts. Switch to the cutaway to see the four bars that reinforce it."],
  soundhole:["A ring of inlay","Two rows of angled strips frame a mosaic around the soundhole. Zoom past the strings to read the label on the back of the instrument."],
};
function description(view){
  if(view==="whole"&&instrumentFrame==="anatomy"&&enlarged==="wrist")
    return ["Anatomy","Through the wrist","The deep flexor pulls on the last bone. The superficial flexor bends the middle joint. The thumb has just one long flexor. Ochre gives the combined ligament torque in each digit."];
  if(view==="whole"&&instrumentFrame==="anatomy")return ["Anatomy","Touch & release",
    "Enlarge a close-up to follow the stroke. The outer readings add up fingertip forces on each hand. The middle one tracks the pull of the right hand’s long flexor tendons. Watch the pale cords warm under load."];
  if(view==="hands"&&decay&&!lesson)return ["The player","What stopped the A?",
    "Compare the energy left after the thumb came back. The white line marks the first push against the pad. Try your own stroke with Staccato below."];
  if(view==="hands"&&lesson){
    const study={
      slur:["Hammer and pull","Follow string II. The index holds D at the third fret. The little finger strikes the fifth fret for E, then draws the wire sideways to sound D again."],
      thumb:["Catch the bass","Follow the thumb back to the open A string. The pad takes energy out of the bass while the two upper voices keep ringing."],
      rest:["Apoyando","Follow the ring finger at the end of the turn. It plucks the open E and lands on the D beside it. Listen for the E ringing alone above C."],
      short:["Long and short","Listen to two pairs of notes. The thumb lets the first one ring. On the second it returns to the same string and stops it with the soft pad."],
      rock:["Rock the pad","Listen to the high F♯. The left hand rocks along the string and changes the pull at the saddle. Watch the pad grip and slip."],
      chime:["One string, four notes","Listen to the open A, then follow the middle finger to XII, VII and V. Each time, it touches the wire lightly and lifts away."],
    }[lesson];
    return ["The player",...study];
  }
  if(view==="plate"&&flow)return ["The soundboard","Who drives whom?",
    "Gold feeds the top. Teal flows back into a string. Each row has its own scale. Compare the numbers on the right. Can you find a string moving before its first pluck?"];
  if(view==="inside"&&orbit)return ["The cutaway","Two ways to pull",
    "The dot follows the pull on the saddle. Up and down is normal to the top. Side to side is across the strings. Watch the loop turn as the two vibrations drift out of step."];
  if(view==="whole"&&$("detail").value){
    if($("detail").value==="saddle")return ["The instrument","Across the saddle",
      (player.tuning.length===6?"Look for the coloured beads behind the tie block.":"Trace the tails around the tie block. The treble strings have an extra turn.")+
      " The string pulls on the saddle, which transfers its motion to the top."];
    return ["The instrument",...details[$("detail").value]];
  }
  if(view==="air"&&pressure)return ["The cavity","Inside the box",
    "Gold marks compression under the top. Teal marks expansion. Pause and step 1 ms to watch the pattern change. The loop traces mean pressure against air speed at the hole."];
  if(view==="hands"&&$("digit").value==="0")return ["The player","Across the neck",
    "The four fingertips press down. The thumb braces the neck from behind. Compare one held note to a chord and watch the amber pad compress as the load rises."];
  if(transport?.manual&&shape?.touch){
    if(view==="hands")return ["The player","Brush the node",
      "Watch the middle finger touch the wire above the fret and lift away. The string keeps its full length. Compare the load with a stopped note."];
    if(view==="release")return ["The string","Where the wire stays still",
      "Hold a key. The vertical mark locates the fingertip. Count the loops that survive after the load falls to zero. Try changing the hand position."];
  }
  if(view==="hands"&&transport?.manual)return ["The player","Under the fingertip",
    "With Legato on, hold one string and move Solo fret. A second finger strikes the vibrating string or rolls off to uncover a lower note. Try it with Anatomy on."];
  if(view==="whole"&&player.tuning.length===10)return [views.whole[0],"Ten strings, one body",
    "Follow the four outer basses. Even a string the player misses picks up energy through the bridge. In A1 bar 31 the thumb reaches out to the tenth."];
  return views[view];
}
function gripView(){return $("digit").value==="0"?"thumb":closeUp;}
function cameraView(){
  if(view==="air"&&pressure)return "modes";
  return view==="whole"?instrumentFrame:view==="hands"?gripView():view;
}
let held;
function lock(disabled){
  // A control that is disabled while it has the keyboard loses it.
  if(disabled)held??=document.activeElement;
  for(const id of ["slowStroke","backNote","widePlay","nextNote"])$(id).disabled=disabled;
  for(const b of demonstrations)b.disabled=disabled;
  for(const id of ["play","prev","next","rate","loop","seek","bars","ear","before","after","catch","rest","hammer","pull","plant","gesture","manual","build","courses"])
    $(id).disabled=disabled;
  if(disabled)return;
  if([document.body,held].includes(document.activeElement))held?.focus({preventScroll:true});
  held=null;
}
function select(s,auto){
  selected=s;follow=auto;press("follow",auto);redraw();
}
const pickup=1600;
function barStart(i){return Math.max(0,player.bars[i][0]-pickup);}
function barAt(t){return Math.max(0,locate(player.bars,t+pickup));}
function loopAt(i){
  return [barStart(i),player.bars[i+1]?barStart(i+1):player.samples];
}
function go(t,play=transport.playing){
  notice="";
  if(lesson)markLesson();
  if(transport.loop){
    const i=barAt(t);
    transport.loop=loopAt(i);
    t=Math.max(t,transport.loop[0]);
  }
  transport.move(t,play).catch(fail);
  redraw();
}
function toBar(i){
  const n=Math.max(0,Math.min(player.bars.length-1,i));
  go(barStart(n));
}
let choice;
async function change(){
  // An instrument that is playing carries on, and is drawn, until the next one opens.
  // Until then another choice, or the old one again, takes the place of this one.
  choice?.abort();choice=null;
  const previous=transport.pages.worker;
  const prefix=$("courses").value,build=$("build").value,version=prefix+build;
  $("error").hidden=true;
  notice="";
  if(previous&&version===(player.tuning.length===10?"ten-":"")+transport.name){
    loading=opening=false;wait("");lock(false);redraw();return;
  }
  const mine=choice=new AbortController();
  loading=!previous;opening=true;lock(true);
  $("play").disabled=!transport.playing;
  $("build").disabled=$("courses").disabled=false;
  wait("Loading physical checkpoints…");
  try{
    const next=instrument(collection,version);
    await transport.pages.open(version,next,transport,mine.signal);
    // Solving the first second needs no line and is over soon.
    $("build").disabled=$("courses").disabled=true;
    loading=true;
    await transport.load(version,next);
    if(!transport.pages.worker)return;
    assembly=next;
    if(player!==assembly.player)stringControls(assembly.player);
    const card=transport.name==="gold"?assembly.gold:assembly.wood;
    $("mode").replaceChildren(...card.modes.slice(0,16).map(([w],i)=>new Option((i+1)+" · "+(w/(2*Math.PI)).toFixed(1)+" Hz",String(i))));
    $("mode").value=String(mode);
    loading=false;lock(false);redraw();
  }catch(e){
    if(choice!==mine)return;
    const retry=()=>{
      $("courses").value=prefix;$("build").value=build;change();
    };
    // A failed download leaves the previous bank and its audio clock
    // intact, including any pause the listener made during the request.
    if(previous&&transport.pages.worker===previous){
      $("courses").value=player.tuning.length===10?"ten-":"";
      $("build").value=transport.name;
      reportError(e,retry);
      loading=false;lock(false);redraw();
    }else fail(e,retry);
  }finally{if(choice===mine){opening=false;wait("");}}
}
function stepSize(n){
  $("step").value=String(n);
  const unit=n===1?"1 sample":n/48+" ms";
  $("before").title="Back "+unit;
  $("after").title="Forward "+unit;
}
async function catchRelease(){
  const tr=transport,now=tr.current();
  tr.stop();tr.loop=null;press("loop",false);
  const token=tr.revision;
  const list=player.events.filter(e=>!e[7]&&(follow||e[1]===selected));
  if(!list.length){
    notice="String "+stringName(selected)+" resonates sympathetically. Turn on Follow to catch a plucked string.";
    redraw();return;
  }
  const event=list.find(e=>e[0]>now+80)??list[0];
  const [t,s]=event;
  notice="";tell("Finding the next free edge…");
  await tr.warm(t);
  await tr.pages.request(Math.floor((t-LEAD)/INTERVAL));
  await tr.pages.request(Math.floor((t+600)/INTERVAL));
  if(token!==tr.revision)return;
  for(let sample=t-LEAD;sample<t+600;sample++){
    if(tr.at(sample,22+10*s+9)===1){
      select(s,false);
      stepSize(1);tr.t=sample;show("release");return;
    }
  }
  throw Error("No edge crossing on this stroke");
}
function activeHas(s){
  for(const j of active.values())if(j===s)return true;
  return false;
}
let midi,ports,disconnected=false;
const midiHint="Play single keys or a chord across the first twelve frets.";
function disconnectMidi(){
  ports?.dispose();
  ports=null;
  if(transport.live&&shape?.name==="MIDI")prepare();
  title("midi","Connect MIDI");
  press("midi",false);
  title("midiPorts",midiHint);
  title("midiVoice","");
}
function connectMidi(){
  const source=midi;
  if(!source||ports||!transport.live)return;
  disconnected=false;
  title("midi","Disconnect MIDI");
  press("midi",true);
  ports=listenToMidi((id,name)=>{
    const device=source.attach(id,name);
    return {
      accept:(message,stamp)=>{
        if(source!==midi||!transport.live||document.hidden||$("notes").open)return;
        device.accept(message,stamp);
      },
      reset:()=>{
        device.reset();
        title("midiVoice",[...new Set(source.voices.map(v=>v.device.name))].join(" + "));
      }
    };
  },(status,denied)=>{
    if(denied)disconnectMidi();
    title("midiPorts",status);
  });
}
function startMidi(){
  const tr=transport;
  const supported=typeof navigator.requestMIDIAccess==="function";
  $("midi").hidden=!supported;
  if(!supported){
    title("midiPorts","MIDI is unavailable in this browser. Play with keys or touch.");
    return;
  }
  title("midiPorts",midiHint);
  const source=midi=new MidiPlayer(assembly,tr.name,e=>{
    if(!tr.live||midi!==source)return;
    endComparison();
    if(e.shape){
      shape=e.shape;
      for(const b of $("chords").children)b.setAttribute("aria-pressed","false");
      for(const [id,s] of active)if(!e.keep.includes(s)){
        active.delete(id);hand[s][3]=tr.liveTime;
      }
    }
    if(e.up!=null){
      active.delete("midi"+e.up);hand[e.up][3]=tr.liveTime;
    }
    if(e.move){
      const {s}=e.move;
      active.set("midi"+s,s);
      mark(s,e.move,e.join);
      if(follow)selected=s;
    }
    tr.send(e);
  },msg=>title("midiVoice",msg),()=>({depth:Number($("depth").value),point:Number($("point").value),angle:inclination(),partial:nodeChoice(),legato,restMs:restTime(),returnMs:returnTime(),hz:rotationRate()}));
  midiPermission().then(state=>{
    if(source===midi&&state==="granted"&&!disconnected)connectMidi();
  });
}
function nodeChoice(){return Number($("harmonic").value);}
function prepare(s=selected){
  const fret=Number($("fret").value);
  const next=nodeChoice()?harmonic(player.digits,"Open",nodeChoice(),s,liveWires()):grasp(player.digits,chord,fret,s,liveWires());
  if(next.id!==shape?.id){
    if(shape?.name==="MIDI"){
      midi?.silence();
      for(const b of $("chords").children)b.setAttribute("aria-pressed",String(b.textContent===chord));
      title("midiVoice","");
    }
    for(const e of hand)e[3]=transport.liveTime;
    active.clear();
    shape=next;
    transport.send({shape});
  }
}
function liveWires(){
  return (transport.name==="gold"?assembly.gold:assembly.wood).concert;
}
function choose(name,partial=0){
  chord=name;
  $("harmonic").value=String(partial);
  $("legato").disabled=$("tremolo").disabled=$("staccato").disabled=!!partial;
  $("returnControl").hidden=$("returnHint").hidden=!!partial||!staccato;
  $("legatoHint").hidden=partial||!legato;
  $("rotationControl").hidden=partial||!rotating;
  if(partial||chord!=="Open"){$("fret").value="0";title("fretNumber","0");}
  for(const b of $("chords").children)b.setAttribute("aria-pressed",String(b.textContent===name));
  title("hints",partial?"Hold S for a harmonic on the A string. Choose Nail to see its nodes. Select Open to leave solo harmonics.":chord==="Open"?
    (strings.length===10?"W E R T · ":"")+"A S D F G H pluck strings. ← and → set one fret. ↓ and ↑ strum. Space mutes all.":
    "Pick a chord tone with A S D F G H. Sweep down with ↓ or back with ↑. Space mutes all.");
  prepare();redraw();
}
function mark(s,move,join){
  const event=hand[s]=[transport.liveTime+LEAD,s,shape.frets[s],Infinity,move.depth,move.x,move.d,0,0];
  if(!move.direction)event.angle=Math.round(Math.abs(move.params[7])*180/Math.PI);
  if(move.touch)event.partial=move.touch.partial;
  if(join)event.pending=move.id=++linkId;
}
function restTime(){
  return apoyando?Number($("restTime").value):0;
}
function returnTime(){
  return staccato?Number($("returnTime").value):0;
}
function rotationRate(){
  return rotating?Number($("rotation").value):0;
}
function inclination(){
  const slider=$("inclination");
  return slider.value===slider.min?0:slider.valueAsNumber;
}
function rotateHeld(){
  if(!transport.live||!shape)return;
  if(shape.name==="MIDI"){midi?.refresh();return;}
  const treble=[...active.values()].filter(s=>s>=3&&s<=5);
  const pitch=s=>player.tuning[s]+shape.frets[s];
  const [s]=treble.sort((a,b)=>pitch(b)-pitch(a));
  const x=Number($("point").value)*(transport.name==="bridge"?.51:1);
  const depth=Number($("depth").value);
  transport.send({cycle:s==null?null:tremolo(player.digits,shape,s,x,depth,liveWires(),rotationRate(),inclination())});
}
function playHand(s,dir=0,step){
  const tr=transport;
  const x=Number($("point").value)*(tr.name==="bridge"?.51:1);
  const depth=Number($("depth").value);
  const move=command(player.digits,shape,s,x,depth,dir,Number($("speed").value),liveWires(),undefined,
    recital?0:restTime(),recital?recital.returnMs:returnTime(),recital?0:inclination());
  for(let i=0;i<strings.length;i++){
    if(dir?shape.frets[i]<0:i!==s)continue;
    mark(i,move,step?.join);
  }
  tr.send(step?{...step,keep:[],move}:{move});
  if(rotating&&!dir)rotateHeld();
  if(follow&&!dir)selected=s;
}
function solo(){
  if(!legato||shape?.touch||shape?.name!=="Open"||!transport.live)return false;
  const held=new Set(active.values());
  if(held.size!==1)return false;
  const [s]=held,f=Number($("fret").value);
  if(shape.frets[s]===f)return true;
  const wires=liveWires();
  const step=link(player.digits,shape,s,f,wires)??{shape:grasp(player.digits,"Open",f,s,wires)};
  shape=step.shape;
  playHand(s,0,step);
  return true;
}
function pluck(id,s){
  if(!transport.live||!shape||active.has(id)||s>=strings.length)return;
  transport.wake();
  if(id!=="example")endComparison();
  prepare(s);
  if(shape.frets[s]<0)return;
  keys[s].classList.add("held");
  if(activeHas(s)){active.set(id,s);return;}
  active.set(id,s);playHand(s);
}
function release(id){
  const s=active.get(id);
  if(s==null)return;
  // On a phone only a lifted finger may start sound.
  transport.wake();
  active.delete(id);
  if(activeHas(s))return;
  keys[s].classList.remove("held");
  transport.send({up:s});
  hand[s][3]=transport.liveTime;
  if(rotating)rotateHeld();
}
function allUp(){
  endComparison();
  midi?.silence();
  title("midiVoice","");
  active.clear();
  if(!transport.live)return;
  for(const key of keys)key.classList.remove("held");
  transport.send({hush:true});
  for(const e of hand)e[3]=transport.liveTime;
}
function sweep(dir){
  if(!transport.live)return;
  transport.wake();
  if(nodeChoice())choose("Open");
  else if(shape?.name==="MIDI")prepare();
  active.clear();
  playHand(dir>0?shape.first:5,dir);
}
function manualControls(on){
  if(on)startMidi();
  else{disconnectMidi();midi=null;}
  $("pad").hidden=!on;$("piece").hidden=on;
  for(const id of ["prev","bars","next","loop","rate","before","after","step","catch"])$(id).hidden=on;
  title("manual",on?"Back to score":"Play by hand");press("manual",on);
  lock(false);$("build").disabled=$("courses").disabled=on;
  show(view);
}
async function manual(){
  const on=!transport.manual;
  if(lesson){markLesson();transport.loop=null;press("loop",false);}
  $("error").hidden=true;
  notice="";
  lock(true);
  if(on)wait("Opening the playable guitar…");
  allUp();
  shape=null;
  for(let i=0;i<strings.length;i++)hand[i]=empty(i);
  try{
    await transport.hand(on);
    if(on)choose(chord,nodeChoice());
    manualControls(on);
    if(on&&document.activeElement===$("manual"))$("pad").focus({preventScroll:true});
  }catch(e){
    await transport.hand(false);
    manualControls(false);
    fail(e,manual);
  }finally{wait("");}
}
function setup(){
  const tr=transport;
  $("tabToggle").onclick=()=>{tabEnabled=!tabEnabled;showTab();redraw();};
  const staff=$("staff");
  async function pauseAt(i,slow=false){
    if(opening||loading||tr.manual||!player.events[i])return;
    tr.stop();
    const token=tr.revision;
    chosen={i,sample:tr.current(),revision:token};
    const touch=await peakTouch(tr.pages.replay,k=>tr.pages.request(k),player,i);
    if(!touch||tr.revision!==token||opening||loading||tr.manual)return;
    select(player.events[i][1],false);
    stepSize(1);
    if(slow&&touch.load&&view==="whole"&&instrumentFrame==="anatomy"){
      const [time]=player.events[i];
      const peak=touch.sample;
      // Include the run-up, the pressure maximum and the actual escape.
      // For a hammer the force remains on the fret after the impact.
      const start=Math.max(0,Math.min(peak-120,touch.first-48));
      const end=Math.min(tr.limit,Math.max(peak+144,(touch.escape??time)+96));
      if(enlarged!=="wrist")enlarge(touch.digit<5?"pads":"nails");
      stage?.frame("anatomy");
      const moving=tr.move(start,true,{peak,end,speed:1/400});
      chosen={i,...touch,revision:tr.revision};
      await moving;
      return;
    }
    go(touch.sample,false);
    chosen=touch.load?{i,...touch,revision:tr.revision}:null;
  }
  $("slowStroke").onclick=()=>{
    if(tr.slow?.inspection)step(0);
    else{
      $("window").scrollIntoView({block:"nearest"});
      pauseAt(Math.max(0,tabIndex(tr.current())),true).catch(fail);
    }
  };
  $("widePlay").onclick=()=>$("play").click();
  for(const [id,direction] of [["backNote",-1],["nextNote",1]]){
    $(id).onclick=()=>{
      const i=Math.max(0,Math.min(player.events.length-1,tabIndex(tr.current())+direction));
      pauseAt(i).catch(fail);
    };
  }
  $("expand").onclick=()=>{
    expanded=!expanded;
    document.body.classList.toggle("expanded",expanded);
    for(const e of document.querySelectorAll("main > :not(.workbench), .workbench > aside"))e.inert=expanded;
    const label=expanded?"Restore stage":"Expand stage";
    $("expand").setAttribute("aria-label",label);
    $("expand").title=label;
    $("expand").querySelector("path").setAttribute("d",expanded?
      "M3 8h5V3m4 0v5h5m0 4h-5v5m-4 0v-5H3":"M3 8V3h5m4 0h5v5m0 4v5h-5m-4 0H3v-5");
    press("expand",expanded);
    showTab();
    redraw();
    if(!expanded)$("expand").focus({preventScroll:true});
  };
  staff.onclick=e=>{
    const {left,top}=staff.getBoundingClientRect();
    let best,dist=19;
    for(const {x,y,i} of tabHits){
      const gap=Math.hypot(e.clientX-left-x,e.clientY-top-y);
      if(gap<dist){dist=gap;best=i;}
    }
    if(best!=null)pauseAt(best).catch(fail);
  };
  staff.onkeydown=e=>{
    const i=tabIndex(tr.current()),last=player.events.length-1;
    const next={ArrowLeft:i-1,ArrowRight:i+1,ArrowDown:i-1,ArrowUp:i+1,Home:0,End:last,Enter:i}[e.key];
    if(!Number.isInteger(next))return;
    e.preventDefault();e.stopPropagation();
    pauseAt(Math.min(last,Math.max(0,next))).catch(fail);
  };
  const tune=$("tune"),plot=$("plot");
  function band(on){
    const hz=bandHz(tune.valueAsNumber/1000),label=Math.round(hz)+" Hz";
    title("band",label);tune.setAttribute("aria-valuetext",label);
    press("isolate",on);tr.listen(hz,on);redraw();
  }
  tune.oninput=()=>band(tr.isolate);
  // One step of the slider's own arrow keys cannot be heard.
  tune.onkeydown=e=>{
    const by={ArrowLeft:-5,ArrowDown:-5,ArrowRight:5,ArrowUp:5}[e.key];
    if(!by||e.ctrlKey||e.altKey||e.metaKey)return;
    e.preventDefault();
    tune.valueAsNumber+=by;band(tr.isolate);
  };
  $("isolate").onclick=()=>band(!tr.isolate);
  plot.onpointerdown=e=>{
    if(view!=="spectrum"||e.button!==0)return;
    plot.setPointerCapture(e.pointerId);
    slide(e);
  };
  function slide(e){
    const {left,width}=plot.getBoundingClientRect();
    tune.value=String(1000*(e.clientX-left-44)/(width-66));
    band(tr.isolate);
  }
  plot.onpointermove=e=>{
    if(view==="spectrum"&&plot.hasPointerCapture(e.pointerId))slide(e);
  };
  band(false);
  for(const [i,[,part,n,kind]] of player.bars.entries())$("bars").add(new Option(part+" · "+n+"  "+kind,String(i)));
  $("seek").max=player.samples-1;
  let seeking;
  $("seek").oninput=()=>{
    if(seeking===undefined)seeking=tr.playing;
    tr.stop();tr.t=Number($("seek").value);
    $("marker").style.left=100*tr.t/tr.limit+"%";
    $("time").firstChild.textContent=elapsed(tr.t)+" ";
    redraw();
  };
  $("seek").onchange=()=>{go(Number($("seek").value),seeking);seeking=undefined;};
  timelineKeys($("seek"),RATE,()=>$("play").click());
  for(const end of ["keyup","blur"])$("seek").addEventListener(end,()=>{
    if(seeking!==undefined)$("seek").onchange();
  });
  tr.heard=running=>{
    if(running)notice="";
    else if(tr.manual)notice="The sound was interrupted. Pluck a string to go on.";
    else if(tr.playing&&!tr.slow){
      tr.stop();
      notice="The sound was interrupted. Press Play to go on.";
    }else return;
    redraw();
  };
  $("prev").onclick=()=>toBar(barAt(tr.current())-1);$("next").onclick=()=>toBar(barAt(tr.current())+1);
  $("bars").onchange=()=>toBar(Number($("bars").value));
  $("play").onclick=()=>{
    if(tr.slow?.inspection)step(0);
    else go(tr.current()>=tr.limit-1?0:tr.t,!tr.playing);
  };
  $("loop").onclick=()=>{
    tr.loop=tr.loop?null:loopAt(barAt(tr.current()));
    press("loop",!!tr.loop);
    go(tr.loop?tr.loop[0]:tr.current());
  };
  $("rate").onchange=()=>{
    const t=tr.current(),playing=tr.playing;
    tr.stop();tr.rate=Number($("rate").value);go(t,playing);
  };
  $("ear").onchange=()=>{
    tr.ear=channels[Number($("ear").value)];
    if(tr.manual)tr.live?.port.postMessage({listener:tr.ear});
    else go(tr.current());
  };
  $("build").onchange=$("courses").onchange=()=>change();
  function step(direction){
    const t=tr.current()+direction*Number($("step").value);
    const keep=chosen?.digit&&chosen.revision===tr.revision&&
      Math.abs(t-player.events[chosen.i][0])<LEAD+480;
    go(t,false);
    if(keep){chosen.sample=tr.t;chosen.revision=tr.revision;}
  }
  $("before").onclick=()=>step(-1);
  $("after").onclick=()=>step(1);
  $("step").onchange=()=>stepSize(Number($("step").value));
  $("catch").onclick=()=>catchRelease().catch(fail);
  $("gesture").onchange=()=>{
    const control=$("gesture"),action=control.value;
    control.value="";
    if(action)$(action).click();
  };
  $("follow").onclick=()=>select(selected,!follow);
  $("field").onclick=()=>{motion=!motion;press("field",motion);redraw();};
  $("flow").onclick=()=>{flow=!flow;press("flow",flow);show("plate");};
  $("average").onchange=redraw;
  $("orbit").onclick=()=>{orbit=!orbit;press("orbit",orbit);show("inside");};
  $("mesh").onclick=()=>{mesh=!mesh;press("mesh",mesh);redraw();};
  $("pressure").onclick=()=>{pressure=!pressure;press("pressure",pressure);show("air");};
  $("mode").onchange=()=>{mode=Number($("mode").value);redraw();};
  $("player").onclick=()=>{
    if($("detail").value)detailPlayer=!detailPlayer;
    else playerOn=!playerOn;
    if(!playerOn&&instrumentFrame==="recital")return inspect("full");
    press("player",showingPlayer());redraw();
  };
  $("cut").onclick=()=>{
    cut=!cut;press("cut",cut);
    $("bones").hidden=!cut;
    if(!cut){bones=false;press("bones",false);}
    redraw();
  };
  $("bones").onclick=()=>{bones=!bones;press("bones",bones);redraw();};
  const frames=["left","right","hands"];
  function frame(id){
    closeUp=id;
    for(const f of frames)press(f,id===f);
    stage?.frame(gripView());
    const [,lens,lead]=description(view);
    title("lens",lens);title("lead",lead);
    redraw();
  }
  for(const id of frames)$(id).onclick=()=>{
    $("digit").value="-1";frame(id);
  };
  async function demonstrate(key){
    const stop=key===lesson;
    $("error").hidden=true;
    endComparison();
    markLesson();
    tr.stop();tr.loop=null;press("loop",false);
    if(stop){if(tr.manual)allUp();redraw();return;}
    const pattern=key==="roll"?"p i m a":key==="repeat"?"p a m i":"";
    const live=!!pattern||key==="chime"||key==="short";
    if(tr.manual!==live)await manual();
    if(tr.manual!==live||!$("error").hidden)return;
    if(tr.manual)allUp();
    if(pattern){
      if(rotating)$("tremolo").click();
      choose("Dm");
      const x=Number($("point").value)*(tr.name==="bridge"?.51:1);
      const cycle=pickingStudy(player.digits,shape,x,Number($("depth").value),liveWires(),key==="repeat");
      const first=cycle.moves[0];
      for(let s=0;s<hand.length;s++)hand[s]=empty(s);
      select(first.s,true);
      mark(first.s,first);
      cycle.id=++linkId;
      recital={key,pattern,cycle:cycle.id};
      tr.send({move:first});
      tr.send({cycle});
      markLesson(key,pattern+" · p on string "+stringName(first.s));
      if(instrumentFrame!=="anatomy"||view!=="whole")$("anatomy").click();
      return;
    }
    const right=key==="thumb"||key==="rest"||key==="short";
    $("digit").value=key==="short"?"5":"-1";
    show("hands");frame(right?"right":"left");
    stepSize(48);
    if(live){
      $("fret").value="0";title("fretNumber","0");
      choose("Open");
      if(rotating)$("tremolo").click();
      select(1,true);
      recital={key,notes:key==="short"?[0,100,0,100]:[0,2,3,4],next:tr.liveTime};
      compareStrokes(tr.liveTime);
      return;
    }
    const hammer=ordered.find(e=>e[10]===1);
    const thumb=plants(player).find(p=>p.e[6]===0);
    const [s,points]=player.rock[0];
    const [at,wire,message]={
      slur:[hammer[0],hammer[1],"One pluck, two changes of pitch"],
      thumb:[thumb.on,thumb.e[1],"The thumb returns to the bass"],
      rest:[player.rests[0][2],player.events[player.rests[0][0]][1],"The finger lands on the next string"],
      rock:[points[0][0],s,"Watch the pad rock along the wire"],
    }[key];
    select(wire,false);
    if(key==="thumb"||key==="rest")$("digit").value=key==="thumb"?"5":"8";
    if(key==="rock"){
      const e=voices[s].findLast(q=>q[0]<=at&&at<q[3]);
      if(e?.[9]>=0)$("digit").value=player.seats[e[9]][4];
    }
    tr.rate=1;$("rate").value="1";
    tr.loop=loopAt(barAt(at));press("loop",true);
    markLesson(key,message);
    await tr.move(tr.loop[0],true);
  }
  for(const b of demonstrations)b.onclick=()=>demonstrate(b.dataset.phrase).catch(fail);
  window.addEventListener("pointerdown",e=>{
    if(recital?.pattern&&e.target.closest?.(".stage"))return;
    if((recital||decay)&&!e.target.closest?.("#articulation"))endComparison();
  },true);
  function nextSlur(direction){
    const now=tr.current();
    const matches=e=>e[10]===direction;
    const e=ordered.find(q=>matches(q)&&onset(q)>now)??ordered.find(matches);
    if(!e)return;
    const s=e[1];
    const stop=direction>0?e:voices[s].findLast(q=>q[0]<e[0]);
    $("digit").value=player.seats[stop[9]][4];
    stepSize(48);
    select(s,false);frame("left");
    go(onset(e)+1,false);
  }
  $("hammer").onclick=()=>nextSlur(1);
  $("pull").onclick=()=>nextSlur(-1);
  async function nextDamp(){
    const now=tr.current(),card=tr.name==="gold"?assembly.gold:assembly.wood;
    const choices=plants(player).concat(rests(player,tr.name==="bridge",card.wires))
      .sort((a,b)=>a.on-b.on);
    const {e,on,off,s}=choices.find(p=>p.on>now)??choices[0];
    const id=5+e[6];
    const landing=await contactPeak(on,off,id);
    if(landing==null)return;
    $("digit").value=id;
    stepSize(48);
    select(s??e[1],false);frame("right");
    go(landing,false);
  }
  $("plant").onclick=()=>nextDamp().catch(fail);
  async function contactPeak(on,end,id){
    tr.stop();
    const revision=tr.revision;
    // Even during a hold the wire may rebound clear of the skin.
    // Choose the heaviest sampled contact on this build.
    await tr.warm(on);
    if(revision!==tr.revision)return;
    await tr.pages.request(Math.floor((end-1)/INTERVAL));
    if(revision!==tr.revision)return;
    let peak=-1,landing=on;
    for(let t=Math.ceil(on/PERIOD)*PERIOD;t<end;t+=PERIOD){
      const frame=tr.pages.moment(t,true);
      if(!frame)return;
      let load=0;
      if(id!=null)load=frame.row[FINGERS+id*TIP+7];
      else for(let s=0;s<strings.length;s++)load+=frame.row[COVER+s];
      if(load>peak){peak=load;landing=t;}
    }
    return landing;
  }
  async function nextRest(){
    const now=tr.current();
    const [on,n]=player.covers.find(([t])=>t>now)??player.covers[0];
    const landing=await contactPeak(on,Math.min(on+n,on+Math.round(.16*RATE),player.samples));
    if(landing==null)return;
    $("digit").value="-1";frame("right");
    stage?.frame("edge");
    stepSize(480);
    go(landing,false);
  }
  $("rest").onclick=()=>nextRest().catch(fail);
  $("digit").onchange=()=>{
    const choice=Number($("digit").value);
    if(choice>=0)frame(choice<5?"left":"right");
    else frame(closeUp);
  };
  const inspect=id=>{
    instrumentFrame=id;
    press("player",showingPlayer());
    show("whole");
  };
  function enlarge(key){
    enlarged=key;
    $("palmar").hidden=$("names").hidden=key!=="wrist";
    $("deepLayer").hidden=$("palmar").hidden||!palmar;
    if(view==="whole"&&instrumentFrame==="anatomy"){
      const [,lens,lead]=description(view);
      title("lens",lens);title("lead",lead);
    }
    for(const b of studies)b.setAttribute("aria-pressed",String(b.dataset.camera===enlarged));
  }
  $("names").onclick=()=>{names=!names;press("names",names);redraw();};
  $("deepLayer").onclick=()=>{
    deepLayer=!deepLayer;
    press("deepLayer",deepLayer);
    redraw();
  };
  $("palmar").onclick=()=>{
    palmar=!palmar;
    press("palmar",palmar);
    $("deepLayer").hidden=!palmar;
    stage?.frame("anatomy");
    redraw();
  };
  for(const b of studies)b.onclick=()=>{
    enlarge(enlarged===b.dataset.camera?"":b.dataset.camera);
    stage?.frame("anatomy");
    redraw();
  };
  for(const id of instrumentViews)$(id).onclick=()=>{
    if(id==="recital"||id==="anatomy")playerOn=true;
    enlarge("");
    $("detail").value="";inspect(id);
  };
  $("detail").onchange=()=>inspect($("detail").value||"full");
  for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>show(b.dataset.view);
  $("manual").onclick=manual;
  $("midi").onclick=()=>{
    if(ports){disconnected=true;disconnectMidi();}
    else connectMidi();
  };
  for(const name of Object.keys(grips)){
    const b=document.createElement("button");
    b.textContent=name;
    b.onclick=()=>choose(name);
    $("chords").append(b);
  }
  $("down").onclick=()=>sweep(1);
  $("up").onclick=()=>sweep(-1);
  $("hush").onclick=allUp;
  $("harmonic").onchange=()=>choose("Open",nodeChoice());
  $("legato").onclick=()=>{
    legato=!legato;press("legato",legato);
    $("legatoHint").hidden=!legato;
  };
  $("apoyando").onclick=()=>{
    if(staccato&&!apoyando)$("staccato").click();
    apoyando=!apoyando;press("apoyando",apoyando);
    $("restControl").hidden=!apoyando;
    $("restHint").hidden=!apoyando;
  };
  $("staccato").onclick=()=>{
    if(!staccato&&apoyando)$("apoyando").click();
    if(!staccato&&rotating)$("tremolo").click();
    staccato=!staccato;press("staccato",staccato);
    $("returnControl").hidden=$("returnHint").hidden=!staccato;
  };
  $("tremolo").onclick=()=>{
    if(staccato&&!rotating)$("staccato").click();
    rotating=!rotating;press("tremolo",rotating);
    $("rotationControl").hidden=!rotating;
    rotateHeld();
  };
  $("inclination").oninput=()=>{
    const name=inclination()?inclination()+"°":"Auto";
    title("degrees",name);$("inclination").setAttribute("aria-valuetext",name);
    rotateHeld();
    redraw();
  };
  for(const [id,out,unit] of [["fret","fretNumber",""],["depth","stroke"," mm"],["point","mm"," mm"],["speed","velocity"," m/s"],["rotation","tempo","/s"],["restTime","restDuration"," ms"],["returnTime","returnDelay"," ms"]]){
    $(id).oninput=()=>{
      title(out,$(id).value+unit);
      if(id==="fret"&&!solo())choose("Open");
      if(["rotation","point","depth"].includes(id))rotateHeld();
      redraw();
    };
  }
  window.addEventListener("blur",allUp);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)allUp();});
  window.addEventListener("keydown",e=>{
    if(e.defaultPrevented||e.repeat||e.altKey||e.metaKey||e.ctrlKey||$("notes").open)return;
    if(expanded&&e.key==="Escape"){e.preventDefault();$("expand").click();return;}
    if(tr.manual){
      if(!tr.live||!shape)return;
      if(codes.includes(e.code)){e.preventDefault();pluck(e.code,codes.indexOf(e.code));}
      if(e.code==="Space"&&!e.target.matches("select,input,button")){e.preventDefault();allUp();}
      if(["ArrowUp","ArrowDown"].includes(e.code)&&!e.target.matches("select,input")){
        e.preventDefault();sweep(e.code==="ArrowDown"?1:-1);
      }
      if(["ArrowLeft","ArrowRight"].includes(e.code)&&!e.target.matches("select,input")){
        e.preventDefault();
        $("fret").value=Number($("fret").value)+(e.code==="ArrowLeft"?-1:1);
        $("fret").dispatchEvent(new Event("input"));
      }
    }else if(e.code==="Space"&&!e.target.matches("select,input,button")){
      e.preventDefault();$("play").click();
    }
  });
  window.addEventListener("keyup",e=>release(e.code));
  new ResizeObserver(()=>{score($("roll"),player);redraw();}).observe($("scrub"));
  watchPlots(redraw);
  show("whole");
  // Resolve a study link against this performance. A sample number
  // would go stale as soon as a player changed the phrasing.
  return async function openStudy(params){
    const name=params.get("view");
    const key=name==="fretting"?"pads":name==="picking"?"nails":name==="wrist"?"wrist":null;
    if(!key||view!=="whole"||instrumentFrame!=="anatomy"||tr.manual||tr.playing||!$("error").hidden)return;
    const i=params.has("note")?Number(params.get("note"))-1:
      player.events.findIndex(e=>key==="pads"?e[10]>0:!e[7]);
    if(!Number.isInteger(i)||!player.events[i])return;
    if(key==="wrist"&&params.get("layer")==="deep"){
      deepLayer=true;
      press("deepLayer",true);
    }
    enlarge(key);
    stage?.frame("anatomy");
    await pauseAt(i);
    redraw();
  };
}

function stringControls(source){
  player=source;
  chosen=null;
  $("staff").setAttribute("aria-valuemax",player.events.length);
  longest=player.events.reduce((n,e)=>Math.max(n,e[3]-e[0]),0);
  tabHits=[];
  const n=player.tuning.length;
  if(selected>=n)selected=0;
  ordered=player.events.slice().sort((a,b)=>onset(a)-onset(b));
  voices=player.tuning.map((_,i)=>ordered.filter(e=>e[1]===i));
  hand.length=strings.length=keys.length=n;
  for(const id of ["strings","keys"]){
    $(id).replaceChildren();$(id).classList.toggle("ten",n===10);
  }
  for(const i of order(n)){
    hand[i]=empty(i);
    const s=strings[i]=document.createElement("button"),k=keys[i]=document.createElement("button");
    s.append("–",document.createElement("span"));s.title="Inspect string "+stringName(i);
    s.onclick=()=>select(i,false);
    k.append(codes[i].slice(3),document.createElement("span"));
    k.setAttribute("aria-label","Pluck string "+stringName(i));
    k.onpointerdown=e=>{e.preventDefault();k.setPointerCapture(e.pointerId);pluck(e.pointerId,i);};
    k.onlostpointercapture=k.onpointercancel=k.onpointerup=e=>release(e.pointerId);
    k.onkeydown=e=>{if(["Space","Enter","NumpadEnter"].includes(e.code)){e.preventDefault();if(!e.repeat)pluck(e.code,i);}};
    k.onclick=e=>{
      // Assistive activation without the pointer or keyboard pair.
      if(!e.detail){pluck(k,i);release(k);}
    };
    $("strings").append(s);$("keys").append(k);
  }
  const [,lens,lead]=description(view);
  title("lens",lens);title("lead",lead);title("count","FS  /  Strings · "+String(n).padStart(2,"0"));
  score($("roll"),player);
}

// A lost picture must not stop a solved passage or silence the live player.
// The nail and spectrum panels read the same probes without a 3D context.
function noPicture(error){
  console.warn("Guitar drawing unavailable",error);
  const button=$("renderer"),late=error instanceof LineError;
  button.disabled=!late;
  button.title=button.textContent=late?"The 3D view did not arrive · Try again":"3D unavailable · Try Nail or Spectrum";
  button.setAttribute("aria-label",button.title);
  if(late)button.onclick=()=>{
    button.disabled=true;
    button.title=button.textContent="Preparing the instrument…";
    button.setAttribute("aria-label",button.title);
    openPicture(loadPicture());
  };
}
const loadPicture=()=>program(()=>import("./guitar-stage.js"));
async function openPicture(scene){
  try{
    stage=await (await scene).makeStage($("model"),collection,noPicture);
    if(view!=="spectrum"&&view!=="release")stage.frame(cameraView());
    redraw();
  }catch(e){noPicture(e);}
}
async function start(){
  // The views answer once there is something to show.
  const idle=[...document.querySelectorAll(".workbench :is(button,select,input):not(:disabled)")];
  for(const control of idle)control.disabled=true;
  lock(true);
  wait("Loading the score and the 48 kHz solver…");
  $("about").onclick=()=>{if(transport?.live)allUp();$("notes").showModal();};
  // Start the solver and score without waiting for the scene bundle.
  const sound=Promise.all([readInstruments(),readProgram()]);
  const picture=loadPicture();
  picture.catch(()=>{});
  const [instruments,module]=await sound;
  collection=instruments;
  assembly=instrument(collection,$("courses").value+$("build").value);
  stringControls(assembly.player);
  transport=new Transport(module,assembly,redraw,fail);
  const openStudy=setup();
  for(const control of idle)control.disabled=false;
  const loadingSound=change();
  openPicture(picture);
  await loadingSound;
  await openStudy(new URLSearchParams(location.search));
}
start().catch(fail);
