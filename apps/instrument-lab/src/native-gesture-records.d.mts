export interface NativeGestureField {
  label: string;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: boolean;
  exclusiveMaximum?: boolean;
  choices?: string[];
  text?: boolean;
}
export interface NativeGestureEvent { time: string; transition: string; values: string[]; }
export interface NativeGestureValues { initial: string[]; events: NativeGestureEvent[]; }
export interface NativeGestureTrack extends NativeGestureValues {
  id: string;
  target: string;
  kind: string;
  fields: NativeGestureField[];
  stepOnly: boolean;
  start: number;
  end: number;
  original: string;
  header: string;
  voice?: {source: string; points: {start: number; end: number; words: string[]}[]; sampleRate: number; moves: boolean};
}
export interface NativeGestureSchedule {
  version: number;
  controlRate: number;
  duration: number | null;
  tracks: NativeGestureTrack[];
}
export function nativeGestureTracks(source: string): NativeGestureSchedule | null;
export function editNativeGestureTrack(source: string, track: NativeGestureTrack, values: NativeGestureValues): string;
