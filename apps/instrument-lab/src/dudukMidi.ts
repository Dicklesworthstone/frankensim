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
  // The player eases the lip squeeze as the lungs work harder. A soft
  // attack on the high thumb fingering or under strong lip support
  // needs a little more aperture to keep the oscillation going.
  const stroke=touch*2
  const half=shade<.30
  const soft=roll>.28||(mask&1)?.19:.31
  // With the two smallest lifts, excess pressure can choke the reed.
  // Leave travel in reserve at mid velocity and finish opening the
  // pad as the player opens the jaw, even at the top of the stroke.
  const resting=half?gap-15:gap
  const travel=stroke<0?(half?52:gap*soft):Math.min(300-resting,71)
  const jaw=limit((resting+stroke*travel)*(1+.085*colour),100,300)
  const breath=m?.breath
  const expression=m?.expression??1
  const range=half?(stroke<0?.012:.018):(stroke<0?.025:.068)
  const blowing=breath===undefined ? stroke*range : .18*(breath-.5)
  const taper=Math.min(1,8*(breath??1),8*expression)
  // Start from the rehearsed pressure for this vent. Reach the same
  // end points of the Air slider on either side of that resting value.
  const centre=half?effort-.018:effort
  const base=centre+(air-.5)*(air<.5?(centre-.39)/.11:(.69-centre)/.19)
  const level=limit(base+blowing+.055*pressure-.065*(m?.soft??0)-.09*(1-expression),.39,.69)
  const pa=jaw*15*(1+1.915*lip)/(1-.3*lip)*level*taper
  // A shaded vent speaks under a smaller initial push. Give a fully
  // open or stopped fingering more help, especially at the foot.
  const low=!(mask&127)&&shade===1
  const grip=limit((roll-.16)/.13,0,1)
  const light=Math.max(0,-stroke)
  const attack=low?.45:shade<1?.13+.22*light*limit((shade-.34)/.05,0,1):.35
  // A quiet low note can spend a whole tap waiting for the reed.
  // Brace the tongue a little longer and let the jaw start farther
  // apart. On tightly supported notes arrive at the lip roll last.
  const spread=(low?37:33)*Math.max(light,grip*.74)
  const firstGap=Math.min(300,jaw+spread)
  const firstLip=Math.max(0,lip-Math.min(.87*roll,.21*grip))
  // On a quiet half-hole the lower flow unloads the pad. Settle it
  // closer to the rim, especially at the long end of the tube.
  const edge=half?-.006+stroke*(stroke>0?.015:.028):stroke*(stroke>0?.003:shade<.33?.028:.024)
  return {
    mask,lip,gap:jaw,shade:shade===1?1:limit(shade+edge+.024*bend,0,1),
    firstGap,firstLip,brace:low?6:0,
    pressure:pa,push:Math.max(0,Math.min(attack,.69/level-1)),
    tongue:.305+.09*touch,modulation:m?.modulation??0
  }
}
