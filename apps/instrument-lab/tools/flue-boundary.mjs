// Link fs-wind-live's contact port into the pinned ABI-2 device. The old
// browser export exposes only *targets* for its internal valve and linear
// finger ramps. Replace those two actuators, keeping the 192 kHz duct,
// windway, edge, aperture and listener intact. Fail closed on ABI drift.
// Called only after checking the original binary digest.
export function connect(wat){
  const name=wat.match(/\(func (\$\S+AeroacousticDevice6sample) \(type/)?.[1];
  if(!name)throw Error("Missing acoustic step");
  const start=wat.indexOf("  (func "+name+" ");
  const end=wat.indexOf("\n  (func ",start+1);
  const lines=wat.slice(start,end).split("\n").map(l=>l.trim());
  const ports=lines.indexOf("f64.load offset=1077984")-2;
  const valve=lines.indexOf("f64.const -0x1.b333333333333p-1 (;=-0.85;)")-5;
  if(start<0||end<start||ports!==149||valve!==2159||
    lines[6]!=="global.set $__stack_pointer"||lines[11]!=="i32.load offset=1078016"||
    lines[16]!=="i32.load offset=1078012"||lines[valve+21]!=="local.set 30")
    throw Error("Review actuator layout");
  // A single pressure sample drives all four gas substeps. The twelve
  // audio frames between muscle solves interpolate the boundary in Rust.
  lines.splice(valve,21,"local.get $oral");
  lines.splice(7,ports-7,
    "i32.const 0","i32.load offset=1078016","i32.const 6","i32.ne","if","unreachable","end",
    "call $advance","local.set $oral","i32.const 0","i32.load offset=1078012","local.set 4",
    ...Array.from({length:6},(_,i)=>[
      "local.get 4","i32.const "+i,"call $vent","f64.store offset="+(8*i)
    ]).flat());
  lines.splice(2,0,"(local $oral f64)");
  const header=wat.indexOf("\n  (func ");
  if(header<0||header>start)throw Error("Missing device header");
  const linked=wat.slice(0,header)+`
    (import "player" "body_advance" (func $advance (result f64)))
    (import "player" "body_port" (func $vent (param i32) (result f64)))
    (import "player" "body_exchange" (func $exchange (param f64 i32) (result f64)))`+
    wat.slice(header,start)+lines.join("\n")+wat.slice(end);
  // Return the windway flux (field 5), never the oscillatory aperture
  // flow. Add retarded pressure from the corner inlets before the one
  // microphone value is copied to both audio and telemetry.
  const call="call "+name;
  // The compiler also emits a failure branch for a row under 16
  // columns. The normal loop passes frame number 53, output offset 52.
  const at=linked.lastIndexOf(call)+call.length;
  if(linked.split(call).length!==3||
    !/^\s+local.get 9\s+local.get 52\s+i32.add\s+local.get 6\s+f64.load offset=128/.test(linked.slice(at)))
    throw Error("Acoustic step layout");
  return linked.slice(0,at)+`
    local.get 6 local.get 6 f64.load offset=128
    local.get 6 f64.load offset=24 local.get 53 call $exchange
    f64.add f64.store offset=128`+linked.slice(at);
}

function size(n){return n<128?[n]:[(n&127)|128,...size(n>>>7)];}

// Carry a second, independent Rust heap in one content-addressed asset.
// No JS callback on the audio path, no shared-memory or multi-memory
// requirement, no fetching a different controller after a checkpoint.
export function packPlayer(device,player){
  const name=Buffer.from("wind-player");
  const length=1+name.length+player.length;
  return Buffer.concat([device,Buffer.from([0,...size(length),name.length]),name,player]);
}
