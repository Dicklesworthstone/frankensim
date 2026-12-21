import type { Expression } from "./live/monophonicMidi";

// Live wet-reed player, uncalibrated. A wide slide moves to the next
// fingering. The remaining travel acts on the lips in the player, never
// on the microphone. No measured pitch feeds back into these controls.
const unit = (value: number) => Math.min(1, Math.max(0, value));
const air = (value: number) => Math.min(1, 4 * value) * (0.87 + 0.13 * value);
export function oboeGesture(
  key: number,
  controls: { breath: number; vibrato: number; attack: number; bend: number; lip: number },
  midi?: Expression,
) {
  const pressure = unit(midi?.pressure ?? 0);
  const velocity = midi?.velocity ?? controls.attack;
  const wheel = controls.bend + (midi?.bend ?? 0);
  const finger = Math.max(0, Math.min(24, key + Math.round(wheel)));
  const travel = Math.max(-1, Math.min(1, 2 * (key + wheel - finger)));
  const lip = Math.max(-1, Math.min(1, controls.lip + (midi?.timbre ?? 0)));
  const airSupply = air(midi?.breath ?? 1) * air(midi?.expression ?? 1);
  const effort = controls.breath * airSupply *
    (1 + 0.06 * (velocity - 64 / 127) + 0.045 * pressure - 0.07 * (midi?.soft ?? 0));
  return {
    key: finger,
    breath: Math.min(1.08, effort),
    vibrato: controls.vibrato + (1 - controls.vibrato) * (midi?.modulation ?? 0),
    attack: Math.round(7 - 4 * velocity),
    travel,
    lip,
  };
}
