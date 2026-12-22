import type { Expression } from './live/monophonicMidi.ts';

// Uncalibrated player gestures. The same pressure range as the breath
// slider, with a taper down to silence at the foot of a breath controller.
// Bend changes lip reach, timbre changes the aim relative to slot height.
// Neither gives a pitch to the air column.
export function fluteBreath(value:number){
  return {support:86+24*value,air:Math.min(1,8*value)};
}

export function fluteExpression(c:Expression){
  const wind=fluteBreath(c.breath??c.velocity);
  const support=wind.support+8*c.pressure-12*c.soft-16*(1-c.expression);
  return {
    level:Math.min(110,Math.max(86,support)),
    // The initial consonant belongs to the key strike, even with a
    // breath controller or pedal holding the supply steady.
    brush:Math.max(0,1-c.velocity/.65),
    air:c.breath===undefined?1:wind.air,
    // The zero position leaves a steady note. The rest asks for
    // two to eight tongue strokes per second at the current strength.
    strokeRate:c.tremolo?2+6*c.tremolo:0,
    vibrato:c.modulation,
    bend:Math.tanh(c.bend/2),
    roll:Math.max(-1,Math.min(1,c.timbre)),
  };
}

// Sustain below half travel slows the release gesture before it arrives.
export function tongueRelease(velocity=0){return 44-20*velocity;}
