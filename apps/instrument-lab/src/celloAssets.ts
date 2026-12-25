// Development and multi-instrument builds can omit generated performances.
// build-cello.mjs supplies exactly the files of the selected solve instead.
export const assets = import.meta.glob<string>([
  "./cello-stroke.bin","./cello-rocking.bin","./cello-bridge.bin",
  "./cello-performance/**/cello-*.bin","./cello-performance/**/cello-pair.mp3",
  "./cello-performance/**/cello-prelude.mp3","./cello-performance/**/cello-centre.flac",
],{query:"?url", import:"default", eager:true});
