import type { LiveKitPieceId } from "./kitMidi";

/**
 * Existing listening mix in FS/Pa at the reference resolution (96ccf8f1b).
 * Matched to the Salamander overheads, with headroom for the attack. These
 * faders are playback settings, independent of the mechanical descriptions.
 */
export const KIT_MONITOR: Readonly<Record<LiveKitPieceId, number>> = {
  kick: 0.0319, snare: 0.0129, "snare-off": 0.0115, "tom-12": 0.0276, "tom-14": 0.0267,
  hihat: 0.134, crash: 0.0496, ride: 0.182,
};
