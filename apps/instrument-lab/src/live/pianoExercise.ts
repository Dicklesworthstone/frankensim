import type { PianoScoreEvent } from './mix';

// Only the player's gestures. The live piano and the score lane both run at 48 kHz.
const strike = (ms: number, on: number, speed: number) => ({ frame: ms * 48, on, speed });
const lift = (ms: number, off: number) => ({ frame: ms * 48, off });
const pedal = (ms: number, sustain: number) => ({ frame: ms * 48, sustain });
const chord = [48, 52, 55, 60, 64, 67];
const silent = [60, 64, 67];

export const exercises: Record<string, PianoScoreEvent[]> = {
  dynamics: [
    strike(0, 57, 0.6), lift(1300, 57),
    strike(1500, 57, 2), lift(2800, 57),
    strike(3000, 57, 4.5), lift(4700, 57),
  ],
  octave: [pedal(0, 1), strike(60, 48, 2.2), strike(420, 60, 2.2),
    lift(700, 48), lift(700, 60), pedal(5600, 0)],
  chord: [pedal(0, 1), ...chord.map(k => strike(80, k, 2.4)),
    ...chord.map(k => lift(420, k)), pedal(3400, 0)],
  sympathetic: [...silent.map(k => ({ frame: 0, silent: k })),
    strike(100, 48, 4), lift(320, 48), ...silent.map(k => lift(4300, k))],
  lowest: [strike(0, 21, 2.8), lift(5200, 21)],
};
