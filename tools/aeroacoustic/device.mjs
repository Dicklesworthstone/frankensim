// Check the complete connection before handing the module to an audio thread.
// Instantiation with the actual Wasm supply also checks all three call signatures.
export function linkDevice(bytes, source, trace = false) {
  const module = new WebAssembly.Module(bytes);
  const expected = [];
  const imports = {};
  if (source) {
    expected.push("player.body_advance", "player.body_exchange", "player.body_port");
    imports.player = new WebAssembly.Instance(new WebAssembly.Module(source), {}).exports;
  }
  const actual = WebAssembly.Module.imports(module).map(i => i.module + "." + i.name).sort();
  if (actual.length !== expected.length || actual.some((name, i) => name !== expected[i])) {
    throw Error("Unexpected duct imports " + JSON.stringify(actual) + ", expected " + JSON.stringify(expected));
  }
  if (WebAssembly.Module.customSections(module, "wind-player").length) {
    throw Error("Supply already attached to this device");
  }
  const api = new WebAssembly.Instance(module, imports).exports;
  if (trace && typeof api.device_observe_block !== "function") {
    throw Error("Rebuild the duct with the full-rate feature for inspecting every frame");
  }
  if (!(api.memory instanceof WebAssembly.Memory) ||
      ["alloc", "load_fsim", "header_ptr", "last_error_ptr", "last_error_len", "preset_count",
       "preset_mask", "preset_drive", "csg_slice", "step_block"].some(name => typeof api["device_" + name] !== "function")) {
    throw Error("Missing the raw device interface");
  }
  return module;
}
