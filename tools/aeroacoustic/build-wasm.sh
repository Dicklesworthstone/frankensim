#!/bin/sh
# Link only the pressure/flow packet. The geometry crate also reaches
# browser utilities that import JS. No JS bindings run in the worklet.
set -eu
if [ "$#" != 2 ]; then
    echo "Usage: sh tools/aeroacoustic/build-wasm.sh libaeroacoustic.a OUTPUT.wasm" >&2
    exit 2
fi
if [ ! -f "$1" ] || [ -e "$2" ] || [ -L "$2" ]; then
    echo "Expected a compiled archive and an unused output path" >&2
    exit 2
fi
host=$(rustc -vV | awk '/^host:/ { print $2 }')
linker="$(rustc --print sysroot)/lib/rustlib/$host/bin/rust-lld"
"$linker" -flavor wasm --threads=1 --gc-sections --strip-all --no-entry \
    --stack-first -z stack-size=1048576 --export-memory \
    --export=device_alloc --export=device_load_fsim --export=device_header_ptr \
    --export=device_last_error_ptr --export=device_last_error_len \
    --export=device_preset_count --export=device_preset_mask --export=device_preset_drive \
    --export=device_csg_slice --export=device_step_block "$1" -o "$2"
node --v8-pool-size=1 -e '
    const m = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
    const imports = WebAssembly.Module.imports(m);
    if (imports.length) throw Error("Unexpected worklet imports: "+JSON.stringify(imports));
    new WebAssembly.Instance(m, {});
' "$2"
