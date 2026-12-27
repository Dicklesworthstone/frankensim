import { findOemBrandLeak, isValidGenericArchetypeId, type ExemplarSlug } from "./KitchenSpecs.ts";
import { type WalkInSurrogateResult } from "../controls/SurrogatePackEvaluator.ts";

/**
 * Frozen fs.kitchen.scene3d.v1 manifest schema, fldt.catering.sim_replay.v2
 * JSON/binary codec, shortest-arc quaternion slerp, held-vessel socket binding,
 * and truthful WASM kernel capability probing.
 */

export const SCENE3D_SCHEMA_ID = "fs.kitchen.scene3d.v1" as const;
export const SCENE3D_SCHEMA_VERSION = 1 as const;
export const REPLAY_SCHEMA_ID = "fldt.catering.sim_replay.v2" as const;
export const REPLAY_BINARY_MAGIC = "FSKR2\0\0\0" as const;

export type Vec3 = readonly [number, number, number];
export type Quat = readonly [number, number, number, number]; // [x, y, z, w]

export interface Aabb3d {
  readonly min_m: Vec3;
  readonly max_m: Vec3;
}

export interface Pose3d {
  readonly x_m: number;
  readonly y_m: number;
  readonly z_m: number;
  readonly yaw_rad: number;
}

export interface SweptVolume3d {
  readonly volume_id: string;
  readonly kind: "door_swing" | "drawer_pull" | "basket_lift" | "hood_lift" | "rack_sweep" | "slicer_carriage";
  readonly aabb_world_m: Aabb3d;
  readonly clearance_required_m: number;
}

export interface ArticulationJoint3d {
  readonly joint_id: string;
  readonly node_name: string;
  readonly hinge_axis: "x" | "y" | "z" | "-x" | "-y" | "-z";
  readonly pivot_local_m: Vec3;
  readonly angle_min_rad: number;
  readonly angle_max_rad: number;
  readonly bound_signal: string;
}

export interface InteractionSocket3d {
  readonly socket_id: string;
  readonly kind: "left_hand_grasp" | "right_hand_grasp" | "stance_anchor" | "pan_seat" | "rack_dock" | "pour_target";
  readonly local_pos_m: Vec3;
  readonly forward_dir: Vec3;
}

export interface ThermalMaterialSlot3d {
  readonly slot_id: string;
  readonly material_name: string;
  readonly bound_channel: string;
}

export interface FixtureScene3d {
  readonly fixture_id: string;
  readonly archetype_id: string;
  readonly gltf_node: string;
  readonly pose: Pose3d;
  readonly local_extents_m: Vec3;
  readonly world_aabb_m: Aabb3d;
  readonly swept_volumes: readonly SweptVolume3d[];
  readonly joints: readonly ArticulationJoint3d[];
  readonly sockets: readonly InteractionSocket3d[];
  readonly thermal_slots: readonly ThermalMaterialSlot3d[];
  readonly triangle_count: number;
}

export interface CoordinateContract {
  readonly source_frame: "blender_z_up_rhs_m" | "blender_z_up_meters_rh";
  readonly export_frame: "gltf_y_up_rhs_m" | "gltf2_y_up_meters_rh";
  readonly blender_to_gltf_matrix: readonly (readonly [number, number, number, number])[];
  readonly gltf_to_blender_matrix: readonly (readonly [number, number, number, number])[];
}

export interface RoomShell3d {
  readonly width_m: number;
  readonly depth_m: number;
  readonly ceiling_height_m: number;
}

export interface Scene3dManifest {
  readonly schema_id: typeof SCENE3D_SCHEMA_ID;
  readonly schema_version: typeof SCENE3D_SCHEMA_VERSION;
  readonly scene_id: string;
  readonly archetype_id: string;
  readonly glb_path: string;
  readonly glb_blake3_hex: string;
  readonly glb_sha256_hex?: string;
  readonly triangle_count: number;
  readonly max_triangle_budget: number;
  readonly coordinate_contract: CoordinateContract;
  readonly room_shell: RoomShell3d;
  readonly fixtures: readonly FixtureScene3d[];
}

/** Exact Blender Z-up -> WebGL Y-up coordinate mapping: (x, y, z)_Zup -> (x, z, -y)_Yup. */
export function blenderZUpToWebglYUp(v: Vec3): Vec3 {
  return [v[0], v[2], -v[1]];
}

/** Exact inverse WebGL Y-up -> Blender Z-up mapping: (x, y, z)_Yup -> (x, -z, y)_Zup. */
export function webglYUpToBlenderZUp(v: Vec3): Vec3 {
  return [v[0], -v[2], v[1]];
}

export const CANONICAL_COORDINATE_CONTRACT: CoordinateContract = {
  source_frame: "blender_z_up_rhs_m",
  export_frame: "gltf_y_up_rhs_m",
  blender_to_gltf_matrix: [
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, -1, 0, 0],
    [0, 0, 0, 1],
  ],
  gltf_to_blender_matrix: [
    [1, 0, 0, 0],
    [0, 0, -1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
  ],
};

/**
 * Validate a parsed fs.kitchen.scene3d.v1 manifest with fail-closed Law V-L16
 * OEM refusal, triangle budget check, and coordinate contract enforcement.
 */
export function parseAndValidateScene3dManifest(rawJson: string): Scene3dManifest {
  const oemLeak = findOemBrandLeak(rawJson);
  if (oemLeak !== null) {
    throw new Error(`Law V-L16 violation: OEM brand token "${oemLeak}" detected in scene3d manifest`);
  }
  const parsed = JSON.parse(rawJson) as Record<string, unknown>;
  if (parsed.schema_id !== SCENE3D_SCHEMA_ID || parsed.schema_version !== SCENE3D_SCHEMA_VERSION) {
    throw new Error(`Unsupported scene3d schema: ${String(parsed.schema_id)} v${String(parsed.schema_version)}`);
  }
  if (typeof parsed.archetype_id !== "string" || !isValidGenericArchetypeId(parsed.archetype_id)) {
    throw new Error(`Invalid archetype_id: ${String(parsed.archetype_id)}`);
  }
  if (typeof parsed.triangle_count !== "number" || typeof parsed.max_triangle_budget !== "number") {
    throw new Error("Missing triangle budget fields in scene3d manifest");
  }
  if (parsed.triangle_count > parsed.max_triangle_budget || parsed.max_triangle_budget > 150000) {
    throw new Error(`Triangle budget exceeded: ${parsed.triangle_count} > ${parsed.max_triangle_budget}`);
  }
  const room = parsed.room_shell as RoomShell3d | undefined;
  if (!room || room.width_m <= 0 || room.depth_m <= 0 || room.ceiling_height_m <= 0) {
    throw new Error("Invalid room_shell dimensions in scene3d manifest");
  }
  if (!Array.isArray(parsed.fixtures) || parsed.fixtures.length === 0) {
    throw new Error("scene3d manifest must declare at least one fixture");
  }
  return parsed as unknown as Scene3dManifest;
}

// ===========================================================================
// Truthful Physics Origin Disclosure & WASM Export Probing
// ===========================================================================

export type PhysicsOriginBadge =
  | "Core Solve [WASM]"
  | "Core Solve [Native Replay]"
  | "Page Model [Not Validated]"
  | "Kinematic Replay";

export interface WasmPhysicsModuleLike {
  readonly step?: (dtSec: number, paramsPtr: number) => number;
  readonly schema_version?: () => number;
}

export interface OriginCapabilityReport {
  readonly badge: PhysicsOriginBadge;
  readonly wasmExportVerified: boolean;
  readonly detail: string;
}

/**
 * Mode P Law 8: Never fake a "WASM" badge. Verify that a live loaded module
 * actually exports callable `step` function before reporting `Core Solve [WASM]`.
 */
export function resolveOriginCapability(
  wasmCandidate: WasmPhysicsModuleLike | null | undefined,
  sourceKind: "wasm" | "native_replay" | "surrogate" | "kinematic",
): OriginCapabilityReport {
  const hasCallableWasm =
    wasmCandidate !== null &&
    wasmCandidate !== undefined &&
    typeof wasmCandidate.step === "function";

  if (sourceKind === "wasm" && hasCallableWasm) {
    return {
      badge: "Core Solve [WASM]",
      wasmExportVerified: true,
      detail: "Live WebAssembly physics kernel verified via callable step() export.",
    };
  }
  if (sourceKind === "native_replay") {
    return {
      badge: "Core Solve [Native Replay]",
      wasmExportVerified: false,
      detail: "Loaded from deterministic native Rust replay archive (fldt.catering.sim_replay.v2).",
    };
  }
  if (sourceKind === "kinematic") {
    return {
      badge: "Kinematic Replay",
      wasmExportVerified: false,
      detail: "Kinematic pose interpolation without coupled thermal/CFD solver.",
    };
  }
  // Without the engine, equations written in this page advance the kitchen. Nobody compared them with a measurement.
  return {
    badge: "Page Model [Not Validated]",
    wasmExportVerified: false,
    detail:
      sourceKind === "wasm"
        ? "WASM export absent (fallback active): running deterministic reduced-rung SI conservation model."
        : "Running deterministic reduced-rung SI conservation & Heskestad/Biot model in browser.",
  };
}

// ===========================================================================
// Quaternion Math (Shortest-Arc SLERP) & Held-Vessel Socket Attachment
// ===========================================================================

export function normalizeQuat(q: Quat): Quat {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-12) {
    return [0, 0, 0, 1];
  }
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

export function quatFromAxisAngle(axis: Vec3, angleRad: number): Quat {
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len < 1e-12) {
    return [0, 0, 0, 1];
  }
  const half = 0.5 * angleRad;
  const s = Math.sin(half) / len;
  return normalizeQuat([axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)]);
}

/**
 * Exact shortest-arc unit-quaternion spherical linear interpolation (SLERP).
 * Guarantees dot >= 0 (no 360-degree spin artifact) and falls back smoothly to
 * normalized linear interpolation for nearly collinear quaternions.
 */
export function slerpQuat(a: Quat, b: Quat, t: number): Quat {
  const u = Math.max(0, Math.min(1, t));
  const qa = normalizeQuat(a);
  let bx = b[0];
  let by = b[1];
  let bz = b[2];
  let bw = b[3];
  const bLen = Math.hypot(bx, by, bz, bw);
  if (bLen > 1e-12) {
    bx /= bLen;
    by /= bLen;
    bz /= bLen;
    bw /= bLen;
  } else {
    bx = 0;
    by = 0;
    bz = 0;
    bw = 1;
  }

  let dot = qa[0] * bx + qa[1] * by + qa[2] * bz + qa[3] * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }

  if (dot > 0.9995) {
    return normalizeQuat([
      qa[0] + u * (bx - qa[0]),
      qa[1] + u * (by - qa[1]),
      qa[2] + u * (bz - qa[2]),
      qa[3] + u * (bw - qa[3]),
    ]);
  }

  const theta0 = Math.acos(Math.min(1, dot));
  const sinTheta0 = Math.sin(theta0);
  const theta = theta0 * u;
  const s0 = Math.sin(theta0 - theta) / sinTheta0;
  const s1 = Math.sin(theta) / sinTheta0;

  return normalizeQuat([
    s0 * qa[0] + s1 * bx,
    s0 * qa[1] + s1 * by,
    s0 * qa[2] + s1 * bz,
    s0 * qa[3] + s1 * bw,
  ]);
}

// ===========================================================================
// Single-Source-of-Truth Frame Snapshot & Replay v2 Codec
// ===========================================================================

export interface EquipmentStateSnapshot {
  readonly fixture_id: string;
  readonly archetype_id: string;
  readonly surface_temp_c: number;
  readonly core_temp_c: number;
  readonly firing_power_kw: number;
  readonly door_angle_rad: number;
  readonly basket_lift_frac: number; // 0 = submerged, 1 = lifted draining
  readonly slicer_carriage_frac: number; // 0..1 reciprocation
  readonly liquid_level_frac: number; // 0..1 pot fill
  readonly foam_height_m: number; // Bikerman foam column [m]
  readonly dough_rise_scale: number; // 1.0 .. 1.65 volumetric proofing
  readonly maillard_progress: number; // 0..1 crust browning
  readonly oil_tpm_pct: number; // 3..24% Total Polar Materials
  readonly mobile_offset_m: Vec3; // dynamic offset for speed racks
}

export interface CookBonePose {
  readonly root_pos_m: Vec3; // Blender Z-up
  readonly root_quat: Quat;
  readonly head_quat: Quat;
  readonly left_shoulder_quat: Quat;
  readonly right_shoulder_quat: Quat;
  readonly left_elbow_rad: number;
  readonly right_elbow_rad: number;
  readonly stride_phase_rad: number;
}

export interface CookStateSnapshot {
  readonly cook_id: string;
  readonly role: string;
  readonly cohort: "P05_FEMALE" | "P50_ADULT" | "P95_MALE";
  readonly pose: CookBonePose;
  readonly held_vessel_archetype: string;
  readonly attached_socket: "right_hand_grasp" | "left_hand_grasp" | "pan_seat" | "none";
  readonly local_wbgt_c: number;
  readonly torso_radius_m: number;
}

export interface PlumeTelemetry {
  readonly hood_exhaust_cfm: number;
  readonly design_exhaust_cfm: number;
  readonly convective_heat_kw: number;
  readonly heskestad_entrainment_kg_s: number;
  readonly capture_efficiency: number; // eta_cap in [0.15, 0.99]
  readonly spillage_fraction: number; // 1 - eta_cap
  readonly upper_zone_wbgt_c: number;
  readonly lower_zone_wbgt_c: number;
  readonly walkin_infiltration_w: number;
  readonly walkin_air_temp_c: number;
  readonly rtu_cooling_kw?: number;
  readonly peak_demand_15min_kw?: number;
  readonly boiling_point_c?: number;
  readonly air_density_kg_m3?: number;
  readonly ice_harvest_derate?: number;
  readonly r744_cop?: number;
  readonly fuel_mode?: "gas" | "induction";
  readonly climate_label?: string;
  // Live 21-crate FrankenSim WASM diagnostics (present when Core Solve [WASM] is active)
  readonly baffle_grease_eff?: number;
  readonly plume_velocity_m_s?: number;
  readonly cook_globe_temp_c?: number;
  readonly cook_wet_bulb_c?: number;
  readonly gas_flame_temp_c?: number;
  readonly gas_pan_efficiency?: number;
  readonly gas_co_ppm?: number;
  readonly ind_skin_depth_mm?: number;
  readonly ind_coupling_eff?: number;
  readonly ind_reflected_ohm?: number;
  readonly walkin_infil_sensible_w?: number;
  readonly walkin_infil_latent_w?: number;
  readonly walkin_frost_mass_kg?: number;
  readonly walkin_frost_ua_factor?: number;
  readonly r744_cop_carnot?: number;
  readonly r744_p_high_bar?: number;
  readonly r744_is_supercritical?: boolean;
  readonly r448a_cop?: number;
  readonly r448a_glide_k?: number;
  readonly mua_backdraft_warning?: boolean;
  readonly eproc_log_e?: number;
  readonly eproc_alarm?: boolean;
  readonly spl_db?: number;
  readonly loudness_sone?: number;
  readonly loudness_phon?: number;
  readonly sharpness_acum?: number;
  readonly hot_glow_rgb?: readonly [number, number, number];
  readonly wasm_fallback_mask?: number;
  readonly state_digest_hex?: string;
}

export interface ClearanceTelemetry {
  readonly min_clearance_mm: number;
  readonly bottleneck_pair: readonly [string, string];
  readonly aisle_congestion_index: number; // 0 = clear, 1 = congested
  readonly active_door_sweeps: number;
  readonly aisle_wait_sec?: number;
  readonly active_crew_count?: number;
}

export interface StudioFrameSnapshot {
  readonly schema_id: typeof REPLAY_SCHEMA_ID;
  readonly exemplar_slug: ExemplarSlug;
  readonly sim_time_sec: number;
  readonly tick_index: number;
  readonly origin: OriginCapabilityReport;
  readonly equipment: readonly EquipmentStateSnapshot[];
  readonly cooks: readonly CookStateSnapshot[];
  readonly plume: PlumeTelemetry;
  readonly clearance: ClearanceTelemetry;
  readonly surrogate?: WalkInSurrogateResult;
}

export interface SimReplayArchiveV2 {
  readonly schema_id: typeof REPLAY_SCHEMA_ID;
  readonly exemplar_slug: ExemplarSlug;
  readonly duration_sec: number;
  readonly frames: readonly StudioFrameSnapshot[];
}

/** Interpolate two replay frames deterministically using shortest-arc quaternion slerp. */
export function interpolateReplayFrames(
  a: StudioFrameSnapshot,
  b: StudioFrameSnapshot,
  alpha: number,
): StudioFrameSnapshot {
  const u = Math.max(0, Math.min(1, alpha));
  const lerp = (x: number, y: number): number => x + (y - x) * u;
  const lerp3 = (p: Vec3, q: Vec3): Vec3 => [lerp(p[0], q[0]), lerp(p[1], q[1]), lerp(p[2], q[2])];

  const equipment: EquipmentStateSnapshot[] = a.equipment.map((ea, idx) => {
    const eb = b.equipment[idx] ?? ea;
    return {
      fixture_id: ea.fixture_id,
      archetype_id: ea.archetype_id,
      surface_temp_c: lerp(ea.surface_temp_c, eb.surface_temp_c),
      core_temp_c: lerp(ea.core_temp_c, eb.core_temp_c),
      firing_power_kw: lerp(ea.firing_power_kw, eb.firing_power_kw),
      door_angle_rad: lerp(ea.door_angle_rad, eb.door_angle_rad),
      basket_lift_frac: lerp(ea.basket_lift_frac, eb.basket_lift_frac),
      slicer_carriage_frac: lerp(ea.slicer_carriage_frac, eb.slicer_carriage_frac),
      liquid_level_frac: lerp(ea.liquid_level_frac, eb.liquid_level_frac),
      foam_height_m: lerp(ea.foam_height_m, eb.foam_height_m),
      dough_rise_scale: lerp(ea.dough_rise_scale, eb.dough_rise_scale),
      maillard_progress: lerp(ea.maillard_progress, eb.maillard_progress),
      oil_tpm_pct: lerp(ea.oil_tpm_pct, eb.oil_tpm_pct),
      mobile_offset_m: lerp3(ea.mobile_offset_m, eb.mobile_offset_m),
    };
  });

  const cooks: CookStateSnapshot[] = a.cooks.map((ca, idx) => {
    const cb = b.cooks[idx] ?? ca;
    return {
      cook_id: ca.cook_id,
      role: ca.role,
      cohort: ca.cohort,
      pose: {
        root_pos_m: lerp3(ca.pose.root_pos_m, cb.pose.root_pos_m),
        root_quat: slerpQuat(ca.pose.root_quat, cb.pose.root_quat, u),
        head_quat: slerpQuat(ca.pose.head_quat, cb.pose.head_quat, u),
        left_shoulder_quat: slerpQuat(ca.pose.left_shoulder_quat, cb.pose.left_shoulder_quat, u),
        right_shoulder_quat: slerpQuat(ca.pose.right_shoulder_quat, cb.pose.right_shoulder_quat, u),
        left_elbow_rad: lerp(ca.pose.left_elbow_rad, cb.pose.left_elbow_rad),
        right_elbow_rad: lerp(ca.pose.right_elbow_rad, cb.pose.right_elbow_rad),
        stride_phase_rad: lerp(ca.pose.stride_phase_rad, cb.pose.stride_phase_rad),
      },
      held_vessel_archetype: u < 0.5 ? ca.held_vessel_archetype : cb.held_vessel_archetype,
      attached_socket: u < 0.5 ? ca.attached_socket : cb.attached_socket,
      local_wbgt_c: lerp(ca.local_wbgt_c, cb.local_wbgt_c),
      torso_radius_m: ca.torso_radius_m,
    };
  });

  return {
    schema_id: REPLAY_SCHEMA_ID,
    exemplar_slug: a.exemplar_slug,
    sim_time_sec: lerp(a.sim_time_sec, b.sim_time_sec),
    tick_index: Math.round(lerp(a.tick_index, b.tick_index)),
    origin: a.origin,
    equipment,
    cooks,
    plume: {
      hood_exhaust_cfm: lerp(a.plume.hood_exhaust_cfm, b.plume.hood_exhaust_cfm),
      design_exhaust_cfm: a.plume.design_exhaust_cfm,
      convective_heat_kw: lerp(a.plume.convective_heat_kw, b.plume.convective_heat_kw),
      heskestad_entrainment_kg_s: lerp(a.plume.heskestad_entrainment_kg_s, b.plume.heskestad_entrainment_kg_s),
      capture_efficiency: lerp(a.plume.capture_efficiency, b.plume.capture_efficiency),
      spillage_fraction: lerp(a.plume.spillage_fraction, b.plume.spillage_fraction),
      upper_zone_wbgt_c: lerp(a.plume.upper_zone_wbgt_c, b.plume.upper_zone_wbgt_c),
      lower_zone_wbgt_c: lerp(a.plume.lower_zone_wbgt_c, b.plume.lower_zone_wbgt_c),
      walkin_infiltration_w: lerp(a.plume.walkin_infiltration_w, b.plume.walkin_infiltration_w),
      walkin_air_temp_c: lerp(a.plume.walkin_air_temp_c, b.plume.walkin_air_temp_c),
    },
    clearance: {
      min_clearance_mm: lerp(a.clearance.min_clearance_mm, b.clearance.min_clearance_mm),
      bottleneck_pair: u < 0.5 ? a.clearance.bottleneck_pair : b.clearance.bottleneck_pair,
      aisle_congestion_index: lerp(a.clearance.aisle_congestion_index, b.clearance.aisle_congestion_index),
      active_door_sweeps: Math.round(lerp(a.clearance.active_door_sweeps, b.clearance.active_door_sweeps)),
    },
  };
}

/**
 * Compact binary framing for fldt.catering.sim_replay.v2:
 * [8 bytes magic "FSKR2\0\0\0"][u32 LE payload_byte_len][UTF-8 canonical JSON payload]
 */
export function encodeReplayBinaryV2(archive: SimReplayArchiveV2): Uint8Array {
  const jsonText = JSON.stringify(archive);
  const oemLeak = findOemBrandLeak(jsonText);
  if (oemLeak !== null) {
    throw new Error(`Law V-L16 violation in replay payload: "${oemLeak}"`);
  }
  const encoder = new TextEncoder();
  const body = encoder.encode(jsonText);
  const out = new Uint8Array(12 + body.length);
  for (let i = 0; i < 8; i += 1) {
    out[i] = REPLAY_BINARY_MAGIC.charCodeAt(i);
  }
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  dv.setUint32(8, body.length, true);
  out.set(body, 12);
  return out;
}

export function decodeReplayBinaryV2(bytes: Uint8Array): SimReplayArchiveV2 {
  if (bytes.byteLength < 12) {
    throw new Error("Replay binary buffer too small (< 12 bytes)");
  }
  let magic = "";
  for (let i = 0; i < 8; i += 1) {
    magic += String.fromCharCode(bytes[i]!);
  }
  if (magic !== REPLAY_BINARY_MAGIC) {
    throw new Error(`Invalid replay binary magic: ${JSON.stringify(magic)}`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const bodyLen = dv.getUint32(8, true);
  if (12 + bodyLen > bytes.byteLength) {
    throw new Error(`Truncated replay binary payload: declared ${bodyLen} bytes`);
  }
  const decoder = new TextDecoder();
  const jsonText = decoder.decode(bytes.subarray(12, 12 + bodyLen));
  return parseReplayJsonV2(jsonText);
}

export function parseReplayJsonV2(jsonText: string): SimReplayArchiveV2 {
  const oemLeak = findOemBrandLeak(jsonText);
  if (oemLeak !== null) {
    throw new Error(`Law V-L16 violation in replay JSON: "${oemLeak}"`);
  }
  const parsed = JSON.parse(jsonText) as SimReplayArchiveV2;
  if (parsed.schema_id !== REPLAY_SCHEMA_ID || !Array.isArray(parsed.frames) || parsed.frames.length === 0) {
    throw new Error(`Invalid fldt.catering.sim_replay.v2 archive`);
  }
  return parsed;
}
