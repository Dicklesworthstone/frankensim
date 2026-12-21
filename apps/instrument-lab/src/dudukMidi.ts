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
  const lip=limit(roll+lipTrim+.088*bend+.025*pressure,0,1)
  const jaw=gap*(1+.085*colour)
  const breath=m?.breath
  const expression=m?.expression??1
  const blowing=breath===undefined ? .09*touch : .18*(breath-.5)
  const taper=Math.min(1,8*(breath??1),8*expression)
  // A partially lifted low key needs more of the breath even for a soft
  // entry. Apply velocity in the same units on either side of neutral.
  const base=effort+(air-.5)*(air<.5?(effort-.39)/.11:(.69-effort)/.19)
  const level=limit(base+blowing+.055*pressure-.065*(m?.soft??0)-.09*(1-expression),.39,.69)
  const pa=jaw*15*(1+1.915*lip)/(1-.3*lip)*level*taper
  // A shaded vent speaks under a smaller initial push. Give a fully
  // open or stopped fingering more help, especially at the foot.
  const attack=shade<1?.105:.35
  return {
    mask,lip,gap:jaw,shade:shade===1?1:limit(shade+.024*bend,0,1),
    pressure:pa,push:Math.max(0,Math.min(attack,.69/level-1)),
    tongue:.305+.09*touch,modulation:m?.modulation??0
  }
}
