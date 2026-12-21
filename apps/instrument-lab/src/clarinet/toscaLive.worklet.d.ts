/** Page and audio producer use separate cursors over the same shared bank. */
export type Articulation = "legato" | "portato" | "staccato";
export type Gesture =
  | { note: number; breath: number; touch: boolean; release?: number; articulation?: Articulation; velocity?: number }
  | { waver: number }
  | { grip: number }
  | { lipTrim: number }
  | { perform: number };

export function gestures(memory: ArrayBufferLike): {
  send(gesture: Gesture): boolean;
  drain(engine: { play(gesture: Gesture): void }): void;
};

export const probes: number;
export const perimeter: number;
export const oral: number;
export const tipPeak: number;
export const travel: number;
