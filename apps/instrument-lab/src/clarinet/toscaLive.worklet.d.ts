/** Page and audio producer use separate cursors over the same shared bank. */
export type Gesture =
  | { note: number; breath: number; touch: boolean; release?: number }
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
