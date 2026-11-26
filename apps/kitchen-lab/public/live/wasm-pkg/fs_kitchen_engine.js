/* @ts-self-types="./fs_kitchen_engine.d.ts" */

/**
 * Top-level unified FrankenSim Commercial Kitchen Digital Twin exported to native Rust & WASM.
 */
export class KitchenTwinSim {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        KitchenTwinSimFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_kitchentwinsim_free(ptr, 0);
    }
    /**
     * Current simulated time [s] of the active lab.
     * @returns {number}
     */
    active_time_s() {
        const ret = wasm.kitchentwinsim_active_time_s(this.__wbg_ptr);
        return ret;
    }
    /**
     * Engine version and crate inventory string.
     * @returns {string}
     */
    engine_info() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.kitchentwinsim_engine_info(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Last solver error string (empty when healthy).
     * @returns {string}
     */
    last_error() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.kitchentwinsim_last_error(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Embedded `data/matdb/kitchen-v1` catalog BLAKE3 prefix digest.
     * @returns {string}
     */
    matdb_catalog_digest() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.kitchentwinsim_matdb_catalog_digest(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Construct a fresh unified 4-lab FrankenSim Commercial Kitchen Digital Twin.
     */
    constructor() {
        const ret = wasm.kitchentwinsim_new();
        this.__wbg_ptr = ret;
        KitchenTwinSimFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Flat 10-cell porous depth profiles (116 floats):
     * - `[0..10]` stove steak T [°C] (0 = sear face, 5 = core, 9 = top)
     * - `[10..20]` stove steak dry-basis moisture X_w
     * - `[20..30]` stove steak myosin denaturation `[0..1]`
     * - `[30..40]` stove steak actin denaturation `[0..1]`
     * - `[40..50]` stove steak Maillard progress `[0..1]`
     * - `[50..60]` oven dough T [°C] (0 = crumb core, 9 = outer crust)
     * - `[60..70]` oven dough dry-basis moisture X_w
     * - `[70..80]` oven dough starch gelatinization `[0..1]`
     * - `[80..90]` oven dough Maillard `[0..1]`
     * - `[90..100]` oven dough pore gas pressure [kPa]
     * - `[100..110]` oven microwave volumetric absorption [W/cell]
     * - `[110..116]` walk-in 6-cell hotel pan T [°C] (0 = pan core, 5 = surface)
     * @returns {Float64Array}
     */
    porous_profiles() {
        const ret = wasm.kitchentwinsim_porous_profiles(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Live spatial animation pose vector `[cook0_x, cook0_y, cook0_yaw, cook1_x, cook1_y, cook1_yaw, rack0_x, rack0_y, rack0_yaw, door_open, aisle_in, cursor_s, dur_s, makespan_s, door_conflict_s, split_pieces, fracture_j, friction_j, closure_res_j, steps_per_100]`.
     * @returns {Float64Array}
     */
    prep_spatial_detail() {
        const ret = wasm.kitchentwinsim_prep_spatial_detail(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Render `frames` mono 48 kHz PCM audio samples driven live by active kitchen physics
     * (`fs-modal` + `fs-aeroac` + `fs-psycho`) and update SPL/loudness/sharpness telemetry!
     * @param {number} frames
     * @returns {Float32Array}
     */
    render_audio_block(frames) {
        const ret = wasm.kitchentwinsim_render_audio_block(this.__wbg_ptr, frames);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Reset all 4 labs to initial conditions while retaining current user configurations.
     */
    reset() {
        wasm.kitchentwinsim_reset(this.__wbg_ptr);
    }
    /**
     * Select active lab (`0 = stove`, `1 = oven`, `2 = cold`, `3 = prep/spatial`).
     * @param {number} lab
     */
    select_lab(lab) {
        wasm.kitchentwinsim_select_lab(this.__wbg_ptr, lab);
    }
    /**
     * @param {number} pan_count
     * @param {number} pan_depth_in
     * @param {number} kitchen_ambient_c
     * @param {number} kitchen_rh
     * @param {number} door_open_frac
     * @param {boolean} strip_curtain
     * @param {number} refrigerant_code
     * @param {number} condenser_fouling
     * @param {number} carrier_vent_fraction
     * @param {number} carrier_ambient_c
     * @param {number} carrier_food_mass_kg
     * @param {boolean} use_surrogate
     * @param {boolean} reset
     */
    set_cold_config(pan_count, pan_depth_in, kitchen_ambient_c, kitchen_rh, door_open_frac, strip_curtain, refrigerant_code, condenser_fouling, carrier_vent_fraction, carrier_ambient_c, carrier_food_mass_kg, use_surrogate, reset) {
        wasm.kitchentwinsim_set_cold_config(this.__wbg_ptr, pan_count, pan_depth_in, kitchen_ambient_c, kitchen_rh, door_open_frac, strip_curtain, refrigerant_code, condenser_fouling, carrier_vent_fraction, carrier_ambient_c, carrier_food_mass_kg, use_surrogate, reset);
    }
    /**
     * @param {number} cavity_temp_c
     * @param {number} steam_rh
     * @param {number} fan_speed
     * @param {number} hydration
     * @param {number} initial_mass_g
     * @param {number} microwave_power_w
     * @param {boolean} microwave_pulsed
     * @param {number} microwave_duty
     * @param {number} tray_edge_m
     * @param {number} ambient_pressure_pa
     * @param {boolean} reset
     */
    set_oven_config(cavity_temp_c, steam_rh, fan_speed, hydration, initial_mass_g, microwave_power_w, microwave_pulsed, microwave_duty, tray_edge_m, ambient_pressure_pa, reset) {
        wasm.kitchentwinsim_set_oven_config(this.__wbg_ptr, cavity_temp_c, steam_rh, fan_speed, hydration, initial_mass_g, microwave_power_w, microwave_pulsed, microwave_duty, tray_edge_m, ambient_pressure_pa, reset);
    }
    /**
     * @param {number} food_code
     * @param {number} slice_push_xi
     * @param {number} blade_wear_cuts
     * @param {number} split_stages
     * @param {number} aisle_width_in
     */
    set_prep_config(food_code, slice_push_xi, blade_wear_cuts, split_stages, aisle_width_in) {
        wasm.kitchentwinsim_set_prep_config(this.__wbg_ptr, food_code, slice_push_xi, blade_wear_cuts, split_stages, aisle_width_in);
    }
    /**
     * @param {number} source_code
     * @param {string} pan_id
     * @param {string} fat_id
     * @param {number} power_frac
     * @param {number} steak_mass_g
     * @param {number} ambient_c
     * @param {number} ambient_pressure_pa
     * @param {number} pan_lift_mm
     * @param {number} hood_cfm
     * @param {number} crossdraft_m_s
     * @param {boolean} reset
     */
    set_stove_config(source_code, pan_id, fat_id, power_frac, steak_mass_g, ambient_c, ambient_pressure_pa, pan_lift_mm, hood_cfm, crossdraft_m_s, reset) {
        const ptr0 = passStringToWasm0(pan_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(fat_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        wasm.kitchentwinsim_set_stove_config(this.__wbg_ptr, source_code, ptr0, len0, ptr1, len1, power_frac, steak_mass_g, ambient_c, ambient_pressure_pa, pan_lift_mm, hood_cfm, crossdraft_m_s, reset);
    }
    /**
     * Flat 128-field `f64` telemetry vector across all 4 labs + ledger + acoustics + Planck RGB.
     * @returns {Float64Array}
     */
    snapshot() {
        const ret = wasm.kitchentwinsim_snapshot(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * BLAKE3 digest of the most recent `EpochTopologicalSplit` cutting work transfer record.
     * @returns {string}
     */
    split_receipt_hex() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.kitchentwinsim_split_receipt_hex(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Canonical BLAKE3 hex digest of the current 128-field physics state (native <-> WASM parity).
     * @returns {string}
     */
    state_digest_hex() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.kitchentwinsim_state_digest_hex(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Step all 3 thermal labs simultaneously (useful for multi-lab parity tests).
     * @param {number} dt_stove_s
     * @param {number} dt_oven_s
     * @param {number} dt_cold_s
     */
    step_all(dt_stove_s, dt_oven_s, dt_cold_s) {
        wasm.kitchentwinsim_step_all(this.__wbg_ptr, dt_stove_s, dt_oven_s, dt_cold_s);
    }
    /**
     * Advance the active lab by `dt_s` seconds (clock-free deterministic FrankenSim solve).
     * Also exported under `step_frame(dt_s)` for Mode P Law 8 origin verification!
     * @param {number} dt_s
     * @returns {number}
     */
    step_frame(dt_s) {
        const ret = wasm.kitchentwinsim_step_frame(this.__wbg_ptr, dt_s);
        return ret;
    }
    /**
     * Pour `ml` mL of 13% ABV wine into the skillet (triggers real NRTL Nukiyama deglaze quench!).
     * @param {number} ml
     */
    trigger_deglaze(ml) {
        wasm.kitchentwinsim_trigger_deglaze(this.__wbg_ptr, ml);
    }
    trigger_knife_cut() {
        wasm.kitchentwinsim_trigger_knife_cut(this.__wbg_ptr);
    }
}
if (Symbol.dispose) KitchenTwinSim.prototype[Symbol.dispose] = KitchenTwinSim.prototype.free;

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

const KitchenTwinSimFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_kitchentwinsim_free(ptr, 1));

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

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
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

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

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
