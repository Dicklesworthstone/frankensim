import type {Expression} from './live/monophonicMidi.ts'

export type Fingering=[mask:number, roll:number, gapUm:number, shade:number, effort:number]

// Retain the recital shortcuts. The extra five fingerings have their own
// letters on the upper row, including the partly raised low E key.
export const shortcuts='awsdrfghjklizoxcpv'
const limit=(x:number,lo:number,hi:number)=>Math.max(lo,Math.min(hi,x))

/** Estimated playing choices in data/instruments/descriptions/duduk/midi.tsv.
 * Every output is a motor goal. The bore and reed determine pitch and level. */
export function windGesture([mask,roll,gap,shade,effort]:Fingering,air:number,lipTrim:number,m?:Expression){
  const velocity=m?.velocity??.5
  const touch=velocity-.5
  const pressure=limit(m?.pressure??0,0,1)
  const bend=limit((m?.bend??0)/2,-1,1)
  const colour=limit(m?.timbre??0,-1,1)
  // Open the jaw and roll the lips farther onto the cane as the
  // lungs work harder. A small lift is sensitive to the pad itself.
  const stroke=touch*2
  const partial=shade<1,high=!!(mask&15),low=!(mask&127)&&!partial
  const travel=partial?(high?.011:.018):high?(mask&1?.018:.023):low?.063:.054
  const lip=limit(roll+travel*stroke+lipTrim+.088*bend+.025*pressure,0,1)
  const jaw=limit(gap*(1+stroke*(high?.298:.252))*(1+.085*colour),100,300)
  const breath=m?.breath
  const expression=m?.expression??1
  const blowing=breath===undefined ? stroke*.069 : .18*(breath-.5)
  const taper=Math.min(1,8*(breath??1),8*expression)
  // Start from the rehearsed pressure for this vent. Reach the same
  // end points of the Air slider on either side of that resting value.
  const base=effort+(air-.5)*(air<.5?(effort-.39)/.11:(.69-effort)/.19)
  const level=limit(base+blowing+.055*pressure-.065*(m?.soft??0)-.09*(1-expression),.39,.69)
  const pa=jaw*15*(1+1.915*lip)/(1-.3*lip)*level*taper
  // A shaded vent speaks under a smaller initial push. Give a fully
  // open or stopped fingering more help, especially at the foot.
  const attack=low?.45:partial?.29:.36
  // A quiet low note can spend a whole tap waiting for the reed.
  // Brace the tongue a little longer and let the jaw start farther
  // apart. On tightly supported notes arrive at the lip roll last.
  const firstGap=Math.min(300,jaw+46*(1-velocity))
  const firstLip=Math.max(0,lip-Math.max(.06,.6*(roll-.112)))
  const edge=stroke*(high?.019:.025)
  return {
    mask,lip,gap:jaw,shade:shade===1?1:limit(shade+edge+.024*bend,0,1),
    firstGap,firstLip,brace:low?6:0,
    pressure:pa,push:Math.max(0,Math.min(attack,.69/level-1)),
    tongue:.305+.09*touch,modulation:m?.modulation??0,tremolo:m?.tremolo??0
  }
}
