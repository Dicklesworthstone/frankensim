import chart from "../../../../data/instruments/descriptions/tin-whistle/live.json" with {type:"json"};

// Fit the same player's pads to both sizes *after* scaling the body.
// Only the fluctuating part of the flow excites the jet displacement.
export function playingCard(source:string){
  if(source.split("(duct").length!==2)throw Error("Expected one air column");
  if(source.split("(jet-edge").length!==2)throw Error("Expected one flue");
  const duct=`(duct :cover-radius ${chart.coverRadiusMm}mm :rim-width ${chart.rimWidthMm}mm`;
  const flue="(jet-edge :receptivity oscillatory";
  if(source.includes(duct)&&source.includes(flue))return source;
  if(/:(cover-radius|rim-width|receptivity)\b/.test(source))throw Error("Incompatible pad or jet");
  return source.replace("(duct",duct).replace("(jet-edge",flue);
}

// The keyboard adds chromatic grips, extends the upper register
// and uses a different entry pressure for an isolated forked C.
export function liveCard(card:string){
  const source=playingCard(card);
  const end=source.lastIndexOf(")");
  if(end<0)throw Error("Incomplete card");
  const extra=chart.additional.map(({name,register,mask,effortPa})=>
    `  (preset "${name}" :register ${register} :open-mask ${mask} :drive ${effortPa}Pa)`).join("\n");
  const fork=/(\(preset "C6"\s+[^)]*?:drive\s+)[\d.]+Pa/;
  if(!fork.test(source))throw Error("Missing cross-fingered C");
  const live=source.slice(0,end)
    .replace(fork,(_,prefix)=>prefix+chart.fork.effortPa+"Pa");
  return live+"\n"+extra+"\n"+source.slice(end);
}

const strokes=new Map(chart.additional.map(k=>[k.name,k.stroke]));
const range=chart.roll;
const takeUp=(roll:number)=>Math.min(1,Math.abs(roll)/range.takeUp);

// Send muscle commands, never a desired vent area. Roll one pad away
// from its usual position. A forked fingering keeps its separate vents.
export function fingerStroke(key:{name:string;mask:number},roll:number){
  const {name,mask}=key;
  const stroke=strokes.get(name);
  const fingers=Array.from({length:6},(_,i)=>(mask>>i)&1);
  const next=fingers.indexOf(0);
  if(stroke!==undefined){
    fingers[next]=stroke+range.halfRange*roll;
  }else if(roll>0&&next>=0&&name!==range.highest){
    // On vented D, uncovering the foot while the head is still open
    // loses the register. Close the index first. The grip and the air
    // column keep evolving through the change.
    if(name===range.vented)fingers[5]=1-takeUp(roll);
    fingers[next]=range.liftToRim*takeUp(roll)+(range.liftLimit-range.liftToRim)*roll;
  }else if(roll<0){
    const last=mask===chart.fork.mask?2:fingers.lastIndexOf(1);
    if(last>=0)fingers[last]=1-(1-range.landAtRim)*takeUp(roll)+(range.landAtRim-range.landLimit)*roll;
  }
  return fingers;
}

// The upper register vent on D is part of its grip. Keep it open
// through the same three bottom-hand lifts as on the low tonic.
export function ornament(name:string){
  if(name==="D5"||name===range.vented||name===range.closed)return "cran";
  if(name==="C♯6"||name==="C♯7")return "pats";
  return name===range.highest?"flick":"roll";
}

// Leave the first open vent alone. Rock the next open finger, counted
// towards the foot. On the two highest grips it can change the register.
// Those notes and grips without a second open vent use the breath.
export function vibratoPad({name,mask}:{name:string;mask:number}){
  if(name==="C♯7"||name===range.highest)return -1;
  let open=0;
  for(let i=5;i>=0;i--)if((mask&(1<<i))&&++open===2)return i;
  return -1;
}

// Use the closed fingering's effort as the ceiling throughout this
// slide. The ratio changes with the vent, without another attack.
export function liveGrip(keys:{name:string;mask:number;pressurePa:number}[],index:number,roll:number,effort:number,velocity=.5){
  const key=keys[index]!,strokes=fingerStroke(key,roll);
  const grip={strokes,ornament:ornament(key.name),pad:vibratoPad(key)};
  if(key.name===chart.entrance.land&&roll===0)return {...grip,value:effort,land:true};
  if(key.name===chart.entrance.support&&velocity<.5){
    // A ratio preserves expression, breath and a fully closed strip.
    // Only an entrance from rest uses this extra effort.
    const strength=1+(2*velocity-1)*(1-chart.midi.velocity.gentle);
    return {...grip,value:effort,support:1/strength-1};
  }
  if(key.name!==range.vented)return {...grip,value:effort};
  const drive=keys.findIndex(k=>k.name===range.closed);
  if(drive<0)throw Error("Missing closed overblow");
  const ratio=key.pressurePa/keys[drive]!.pressurePa;
  return {...grip,drive,value:effort*(1-(1-ratio)*strokes[5]!)};
}
