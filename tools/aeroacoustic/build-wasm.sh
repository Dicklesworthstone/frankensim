#!/bin/sh
# Link only the pressure/flow packet. The geometry crate also reaches
# browser utilities that import JS. No JS bindings run in the worklet.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "Usage: sh tools/aeroacoustic/build-wasm.sh libaeroacoustic.a OUTPUT.wasm [SOURCE.wasm] [--trace]" >&2
    exit 2
fi
source=
trace=
case "${3-}" in
    --trace) trace=yes ;;
    "") ;;
    *) source=$3
       if [ ! -f "$source" ]; then echo "Missing pressure source" >&2; exit 2; fi ;;
esac
if [ "$#" = 4 ]; then
    if [ -z "$source" ] || [ "$4" != --trace ]; then echo "Expected SOURCE.wasm --trace" >&2; exit 2; fi
    trace=yes
fi
if [ ! -f "$1" ] || [ -e "$2" ] || [ -L "$2" ]; then
    echo "Expected a compiled archive and an unused output path" >&2
    exit 2
fi
host=$(rustc -vV | awk '/^host:/ { print $2 }')
linker="$(rustc --print sysroot)/lib/rustlib/$host/bin/rust-lld"
"$linker" -flavor wasm --threads=1 --gc-sections --strip-all --no-entry \
    --stack-first -z stack-size=1048576 --export-memory \
    --export-if-defined=device_observe_block \
    --export=device_alloc --export=device_load_fsim --export=device_header_ptr \
    --export=device_last_error_ptr --export=device_last_error_len \
    --export=device_preset_count --export=device_preset_mask --export=device_preset_drive \
    --export=device_csg_slice --export=device_step_block "$1" -o "$2"
node --v8-pool-size=1 --input-type=module -e '
    import {readFileSync} from "node:fs";
    import {pathToFileURL} from "node:url";
    const [,lib,device,source,trace] = process.argv;
    const {linkDevice} = await import(pathToFileURL(lib));
    linkDevice(readFileSync(device), source && readFileSync(source), Boolean(trace));
' "$(dirname "$0")/device.mjs" "$2" "$source" "$trace"
