import type { Expression } from "./live/monophonicMidi";

// Live wet-reed player, uncalibrated. A wide slide moves to the next
// fingering. The remaining travel acts on the lips in the player, never
// on the microphone. No measured pitch feeds back into these controls.
const unit = (value: number) => Math.min(1, Math.max(0, value));
const air = (value: number) => Math.min(1, 4 * value) * (0.87 + 0.13 * value);
// A request to the tongue, in strokes per second. Leave zero as a true
// sustain, including when a MIDI controller returns to its rest position.
export const tongueRate = (amount: number) => amount > 0 ? 2 + 7 * unit(amount) : 0;
export function oboeGesture(
  key: number,
  controls: { breath: number; vibrato: number; attack: number; bend: number; lip: number;
    repeats?: number; breathStrip?: number },
  midi?: Expression,
) {
  const pressure = unit(midi?.pressure ?? 0);
  const velocity = midi?.velocity ?? controls.attack;
  const wheel = controls.bend + (midi?.bend ?? 0);
  const finger = Math.max(0, Math.min(24, key + Math.round(wheel)));
  const travel = Math.max(-1, Math.min(1, 2 * (key + wheel - finger)));
  const lip = Math.max(-1, Math.min(1, controls.lip + (midi?.timbre ?? 0)));
  const airSupply = air((midi ? midi.breath : controls.breathStrip) ?? 1) * air(midi?.expression ?? 1);
  // The low extension needs more support at the quiet end. The modest
  // pressure range there and wider one above follow the direction of
  // Ob2's ascending arpeggios (Fuks & Sundberg, table A6). These are
  // player trials, not measured MIDI velocities or a dynamic envelope.
  const touch = (127 * velocity - 64) / 63;
  // At very light strikes the fork on F can also lose its lower mode.
  // Keep breath and expression controllers free to take it to silence.
  const quiet = finger < 2 || finger === 5 ? 0.095 : 0.16;
  const lean = touch * (touch < 0 ? quiet : 0.075);
  const soften = 0.07 + Math.min(touch, 0) * (finger < 2 ? 0.04 : 0.03);
  const effort = controls.breath * airSupply *
    (1 + lean + 0.045 * pressure - soften * (midi?.soft ?? 0));
  return {
    key: finger,
    breath: Math.min(1.08, effort),
    vibrato: controls.vibrato + (1 - controls.vibrato) * (midi?.modulation ?? 0),
    tongueHz: tongueRate(Math.max(controls.repeats ?? 0, midi?.tremolo ?? 0)),
    attack: Math.round(7 - 4 * velocity),
    strike: velocity,
    travel,
    lip,
  };
}
