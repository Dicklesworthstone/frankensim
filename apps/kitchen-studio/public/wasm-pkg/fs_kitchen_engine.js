/* @ts-self-types="./fs_kitchen_engine.d.ts" */

/**
 * Top-level coupled commercial kitchen physics engine exported to `apps/kitchen-studio`.
 */
export class StudioKitchenKernel {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        StudioKitchenKernelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_studiokitchenkernel_free(ptr, 0);
    }
    /**
     * Engine provenance string listing active FrankenSim physics owners.
     * @returns {string}
     */
    engine_info() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.studiokitchenkernel_engine_info(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Return the current 56-field flat `Float64Array` telemetry vector.
     * @returns {Float64Array}
     */
    evaluate_snapshot() {
        const ret = wasm.studiokitchenkernel_evaluate_snapshot(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Stateless What-If evaluation using the exact same live FrankenSim physics owners
     * without mutating active studio frost / e-process / acoustic state (used by Split-Screen Diff).
     * @param {boolean} fuel_induction
     * @param {number} burner_firing_frac
     * @param {number} hood_cfm
     * @param {number} mua_crossdraft_pct
     * @param {number} ambient_c
     * @param {number} barometric_pressure_pa
     * @param {number} ambient_rh
     * @param {number} walkin_door_duty_frac
     * @param {number} walkin_hot_pans
     * @param {number} pan_depth_in
     * @param {boolean} walkin_staggered
     * @param {number} rush_orders_per_hr
     * @returns {Float64Array}
     */
    evaluate_whatif(fuel_induction, burner_firing_frac, hood_cfm, mua_crossdraft_pct, ambient_c, barometric_pressure_pa, ambient_rh, walkin_door_duty_frac, walkin_hot_pans, pan_depth_in, walkin_staggered, rush_orders_per_hr) {
        const ret = wasm.studiokitchenkernel_evaluate_whatif(this.__wbg_ptr, fuel_induction, burner_firing_frac, hood_cfm, mua_crossdraft_pct, ambient_c, barometric_pressure_pa, ambient_rh, walkin_door_duty_frac, walkin_hot_pans, pan_depth_in, walkin_staggered, rush_orders_per_hr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Bitmask of physics owners that fell back instead of converging (`0` = all real owners converged).
     * @returns {number}
     */
    fallback_mask() {
        const ret = wasm.studiokitchenkernel_fallback_mask(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Embedded `data/matdb/kitchen-v1` catalog BLAKE3 digest.
     * @returns {string}
     */
    matdb_catalog_digest() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.studiokitchenkernel_matdb_catalog_digest(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Construct a fresh deterministic `StudioKitchenKernel` backed by real FrankenSim owners.
     */
    constructor() {
        const ret = wasm.studiokitchenkernel_new();
        this.__wbg_ptr = ret;
        StudioKitchenKernelFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Render `frames` mono 48 kHz PCM audio samples from `KitchenAcousticSynth`
     * (`fs-modal` + `fs-aeroac` Curle dipole + `fs-psycho` ISO 532-1 loudness/sharpness).
     * @param {number} frames
     * @returns {Float32Array}
     */
    render_audio_block(frames) {
        const ret = wasm.studiokitchenkernel_render_audio_block(this.__wbg_ptr, frames);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Reset dynamic accumulators (sim time, frost mass, e-process, acoustics) while keeping spec & params.
     */
    reset() {
        wasm.studiokitchenkernel_reset(this.__wbg_ptr);
    }
    /**
     * Schema version exported for Mode P Law 8 WASM capability probing.
     * @returns {number}
     */
    schema_version() {
        const ret = wasm.studiokitchenkernel_schema_version(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Configure the active commercial kitchen archetype physical geometry and installed equipment load.
     * @param {number} exemplar_code
     * @param {number} floor_area_m2
     * @param {number} ceiling_height_m
     * @param {number} hood_bottom_clearance_m
     * @param {number} design_exhaust_cfm
     * @param {number} total_hot_rated_kw
     * @param {number} swappable_hot_rated_kw
     * @param {number} cold_rated_kw
     * @param {number} other_elec_rated_kw
     */
    set_kitchen_spec(exemplar_code, floor_area_m2, ceiling_height_m, hood_bottom_clearance_m, design_exhaust_cfm, total_hot_rated_kw, swappable_hot_rated_kw, cold_rated_kw, other_elec_rated_kw) {
        const ret = wasm.studiokitchenkernel_set_kitchen_spec(this.__wbg_ptr, exemplar_code, floor_area_m2, ceiling_height_m, hood_bottom_clearance_m, design_exhaust_cfm, total_hot_rated_kw, swappable_hot_rated_kw, cold_rated_kw, other_elec_rated_kw);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Push canonical ParamBus operating parameters into the live WASM kernel.
     * @param {boolean} fuel_induction
     * @param {number} burner_firing_frac
     * @param {number} hood_cfm
     * @param {number} mua_crossdraft_pct
     * @param {number} ambient_c
     * @param {number} barometric_pressure_pa
     * @param {number} ambient_rh
     * @param {number} walkin_door_duty_frac
     * @param {number} walkin_hot_pans
     * @param {number} pan_depth_in
     * @param {boolean} walkin_staggered
     * @param {number} rush_orders_per_hr
     */
    set_params(fuel_induction, burner_firing_frac, hood_cfm, mua_crossdraft_pct, ambient_c, barometric_pressure_pa, ambient_rh, walkin_door_duty_frac, walkin_hot_pans, pan_depth_in, walkin_staggered, rush_orders_per_hr) {
        const ret = wasm.studiokitchenkernel_set_params(this.__wbg_ptr, fuel_induction, burner_firing_frac, hood_cfm, mua_crossdraft_pct, ambient_c, barometric_pressure_pa, ambient_rh, walkin_door_duty_frac, walkin_hot_pans, pan_depth_in, walkin_staggered, rush_orders_per_hr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Canonical `fs-blake3` 64-character hex digest of the active coupled physics state.
     * @returns {string}
     */
    state_digest_hex() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.studiokitchenkernel_state_digest_hex(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Mode P Law 8 callable `step(dt_s)` export: advances the stateful coupled kitchen
     * kernel deterministically by `dt_s` seconds and returns the updated simulation time [s].
     * @param {number} dt_s
     * @returns {number}
     */
    step(dt_s) {
        const ret = wasm.studiokitchenkernel_step(this.__wbg_ptr, dt_s);
        return ret;
    }
}
if (Symbol.dispose) StudioKitchenKernel.prototype[Symbol.dispose] = StudioKitchenKernel.prototype.free;

/**
 * Install a structured panic hook once at WASM module initialization (WASM Ten-Law Law #3).
 */
export function wasm_init() {
    wasm.wasm_init();
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_5d9e815e6fdf150f: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./fs_kitchen_engine_bg.js": import0,
    };
}

const StudioKitchenKernelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_studiokitchenkernel_free(ptr, 1));

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    return decodeText(ptr >>> 0, len);
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat32ArrayMemory0 = null;
    cachedFloat64ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;


    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('fs_kitchen_engine_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
