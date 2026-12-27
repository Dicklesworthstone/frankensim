import { hashString32 } from "./TickScheduler.ts";
import type { FixtureScene3d, Scene3dManifest, Vec3 } from "./ReplaySchema.ts";
import mallScene from "../../../../assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.scene3d.v1.json" with { type: "json" };
import mallLoads from "../../../../assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.fsim.json" with { type: "json" };
import driveScene from "../../../../assets/kitchens/exemplars/freestanding_qsr_1450/freestanding_qsr_1450.scene3d.v1.json" with { type: "json" };
import driveLoads from "../../../../assets/kitchens/exemplars/freestanding_qsr_1450/freestanding_qsr_1450.fsim.json" with { type: "json" };
import casualScene from "../../../../assets/kitchens/exemplars/fast_casual_1100/fast_casual_1100.scene3d.v1.json" with { type: "json" };
import casualLoads from "../../../../assets/kitchens/exemplars/fast_casual_1100/fast_casual_1100.fsim.json" with { type: "json" };
import brigadeScene from "../../../../assets/kitchens/exemplars/fine_dining_950/fine_dining_950.scene3d.v1.json" with { type: "json" };
import brigadeLoads from "../../../../assets/kitchens/exemplars/fine_dining_950/fine_dining_950.fsim.json" with { type: "json" };
import cateringScene from "../../../../assets/kitchens/exemplars/commissary_catering_3200/commissary_catering_3200.scene3d.v1.json" with { type: "json" };
import cateringLoads from "../../../../assets/kitchens/exemplars/commissary_catering_3200/commissary_catering_3200.fsim.json" with { type: "json" };

/**
 * Room design inputs and anthropometrics come from assets/kitchens/specs.
 * Each GLB's scene and assembly provide the placed equipment and its loads.
 */

export type ExemplarSlug =
  | "mall-qsr-v1"
  | "freestanding-qsr-v1"
  | "fast-casual-v1"
  | "michelin-brigade-v1"
  | "catering-commissary-v1";

export type EquipmentCategory =
  | "hot_cooking"
  | "hot_holding"
  | "cold_storage"
  | "storage"
  | "prep"
  | "warewashing"
  | "ventilation"
  | "cookware"
  | "utensil";

export interface EquipmentDimensionSpec {
  readonly archetype_id: string;
  readonly category: EquipmentCategory;
  readonly display_name: string;
  readonly width_m: number;
  readonly depth_m: number;
  readonly height_m: number;
  readonly door_swing_deg: number;
  readonly rated_power_w: number;
  readonly gas: boolean;
  readonly source_citation: string;
}

export interface KitchenArchetypeSpec {
  readonly slug: ExemplarSlug;
  readonly archetype_id: string;
  readonly display_name: string;
  readonly width_m: number;
  readonly depth_m: number;
  readonly ceiling_height_m: number;
  readonly floor_area_m2: number;
  readonly hood_bottom_clearance_m: number;
  readonly min_aisle_clear_m: number;
  readonly primary_corridor_m: number;
  readonly door_leaf_width_m: number;
  readonly door_swing_clearance_m: number;
  readonly design_exhaust_cfm: number;
  readonly design_makeup_air_cfm: number;
  readonly max_scene_triangles: number;
  readonly source_citation: string;
}

export interface AnthropometricCohortSpec {
  readonly percentile_id: "P05_FEMALE" | "P50_ADULT" | "P95_MALE";
  readonly cohort_label: string;
  readonly standing_height_m: number;
  readonly eye_height_m: number;
  readonly shoulder_height_m: number;
  readonly elbow_height_m: number;
  readonly hip_height_m: number;
  readonly knee_height_m: number;
  readonly ankle_height_m: number;
  readonly shoulder_breadth_m: number;
  readonly chest_depth_m: number;
  readonly upper_arm_m: number;
  readonly forearm_m: number;
  readonly hand_length_m: number;
  readonly torso_capsule_radius_m: number;
  readonly source_citation: string;
}

/**
 * Former Law V-L16 OEM brand token hashes, now empty: the owner lifted V-L16 on
 * 2026-11-28 so equipment can be named by make and model (matches the empty
 * crates/fs-scenario/src/kitchen.rs KITCHEN_OEM_DENYLIST).
 */
const OEM_TOKEN_HASHES: ReadonlySet<number> = new Set<number>();

/**
 * Scan arbitrary wire text for Law V-L16 OEM brand tokens using ASCII
 * case-insensitive word-boundary tokenization (single words, hyphenated words,
 * and adjacent word bigrams). Returns the offending matched span or null.
 */
export function findOemBrandLeak(text: string): string | null {
  const lower = text.toLowerCase();
  // Check hyphen-preserving tokens first (catches hyphenated names), then word tokens & bigrams.
  const hyphenTokens = lower.match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) ?? [];
  for (const tok of hyphenTokens) {
    if (OEM_TOKEN_HASHES.has(hashString32(tok))) {
      return tok;
    }
  }
  const words = lower.match(/[a-z0-9]+/g) ?? [];
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i]!;
    if (OEM_TOKEN_HASHES.has(hashString32(w))) {
      return w;
    }
    if (i + 1 < words.length) {
      const bigram = `${w} ${words[i + 1]!}`;
      if (OEM_TOKEN_HASHES.has(hashString32(bigram))) {
        return bigram;
      }
    }
  }
  return null;
}

export function isValidGenericArchetypeId(id: string): boolean {
  return /^(NSF|ARCH)-[A-Z0-9-]+$/.test(id) && findOemBrandLeak(id) === null;
}

export const ANTHROPOMETRIC_COHORTS: Readonly<Record<AnthropometricCohortSpec["percentile_id"], AnthropometricCohortSpec>> = {
  P05_FEMALE: {
    percentile_id: "P05_FEMALE",
    cohort_label: "5th Percentile Adult Female Chef",
    standing_height_m: 1.511,
    eye_height_m: 1.402,
    shoulder_height_m: 1.234,
    elbow_height_m: 0.942,
    hip_height_m: 0.785,
    knee_height_m: 0.422,
    ankle_height_m: 0.068,
    shoulder_breadth_m: 0.382,
    chest_depth_m: 0.208,
    upper_arm_m: 0.305,
    forearm_m: 0.232,
    hand_length_m: 0.165,
    torso_capsule_radius_m: 0.175,
    source_citation: "ISO 7250-1:2017; NASA-STD-3000 Vol. I sec. 3.3.1",
  },
  P50_ADULT: {
    percentile_id: "P50_ADULT",
    cohort_label: "50th Percentile Combined Adult Chef",
    standing_height_m: 1.715,
    eye_height_m: 1.600,
    shoulder_height_m: 1.406,
    elbow_height_m: 1.074,
    hip_height_m: 0.892,
    knee_height_m: 0.490,
    ankle_height_m: 0.076,
    shoulder_breadth_m: 0.448,
    chest_depth_m: 0.238,
    upper_arm_m: 0.345,
    forearm_m: 0.264,
    hand_length_m: 0.186,
    torso_capsule_radius_m: 0.205,
    source_citation: "ISO 7250-1:2017; NASA-STD-3000 Vol. I sec. 3.3.1",
  },
  P95_MALE: {
    percentile_id: "P95_MALE",
    cohort_label: "95th Percentile Adult Male Chef",
    standing_height_m: 1.878,
    eye_height_m: 1.760,
    shoulder_height_m: 1.552,
    elbow_height_m: 1.186,
    hip_height_m: 0.985,
    knee_height_m: 0.548,
    ankle_height_m: 0.084,
    shoulder_breadth_m: 0.506,
    chest_depth_m: 0.272,
    upper_arm_m: 0.380,
    forearm_m: 0.292,
    hand_length_m: 0.206,
    torso_capsule_radius_m: 0.235,
    source_citation: "ISO 7250-1:2017; NASA-STD-3000 Vol. I sec. 3.3.1",
  },
};

export const KITCHEN_ARCHETYPES: readonly KitchenArchetypeSpec[] = [
  {
    slug: "mall-qsr-v1",
    archetype_id: "ARCH-KITCHEN-MALL-QSR-400",
    display_name: "Small Mall Food-Court QSR (400 sq ft)",
    width_m: 4.88,
    depth_m: 7.62,
    ceiling_height_m: 2.743,
    floor_area_m2: 37.186,
    hood_bottom_clearance_m: 1.981,
    min_aisle_clear_m: 0.965,
    primary_corridor_m: 0.965,
    door_leaf_width_m: 0.914,
    door_swing_clearance_m: 0.965,
    design_exhaust_cfm: 2200,
    design_makeup_air_cfm: 1870,
    max_scene_triangles: 120000,
    source_citation: "NSF/ANSI 2 & 4; ASHRAE 154 Table 2; ADA 2010 sec. 403.5.1; NFPA 96 sec. 4.1",
  },
  {
    slug: "freestanding-qsr-v1",
    archetype_id: "ARCH-KITCHEN-FREESTANDING-QSR-1450",
    display_name: "Freestanding Drive-Thru Dual-Line QSR (1450 sq ft)",
    width_m: 9.754,
    depth_m: 13.716,
    ceiling_height_m: 3.048,
    floor_area_m2: 133.786,
    hood_bottom_clearance_m: 2.032,
    min_aisle_clear_m: 1.118,
    primary_corridor_m: 1.219,
    door_leaf_width_m: 0.914,
    door_swing_clearance_m: 1.067,
    design_exhaust_cfm: 6400,
    design_makeup_air_cfm: 5440,
    max_scene_triangles: 150000,
    source_citation: "NSF/ANSI 2, 4 & 7; ASHRAE 154 sec. 5.3; ADA 2010 sec. 403.5.1; IMC sec. 507.12",
  },
  {
    slug: "fast-casual-v1",
    archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100",
    display_name: "Fast-Casual Exhibition Grill & Assembly (1100 sq ft)",
    width_m: 7.315,
    depth_m: 14.021,
    ceiling_height_m: 3.048,
    floor_area_m2: 102.564,
    hood_bottom_clearance_m: 2.032,
    min_aisle_clear_m: 1.168,
    primary_corridor_m: 1.219,
    door_leaf_width_m: 0.914,
    door_swing_clearance_m: 1.067,
    design_exhaust_cfm: 4800,
    design_makeup_air_cfm: 4080,
    max_scene_triangles: 145000,
    source_citation: "NSF/ANSI 2, 4 & 7; ASHRAE 154; ADA 2010 sec. 403.5; NFPA 96 (6 in min overhang)",
  },
  {
    slug: "michelin-brigade-v1",
    archetype_id: "ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
    display_name: "Fine-Dining Brigade Euro Island Suite (950 sq ft)",
    width_m: 6.706,
    depth_m: 13.106,
    ceiling_height_m: 3.048,
    floor_area_m2: 87.889,
    hood_bottom_clearance_m: 2.057,
    min_aisle_clear_m: 1.067,
    primary_corridor_m: 1.219,
    door_leaf_width_m: 0.914,
    door_swing_clearance_m: 1.067,
    design_exhaust_cfm: 5200,
    design_makeup_air_cfm: 4420,
    max_scene_triangles: 150000,
    source_citation: "NSF/ANSI 2, 4 & 7; ASHRAE 154 sec. 5.2 (island canopy 12 in overhang); DIN 18851",
  },
  {
    slug: "catering-commissary-v1",
    archetype_id: "ARCH-KITCHEN-COMMISSARY-3200",
    display_name: "Large Catering & Central Commissary (3200 sq ft)",
    width_m: 15.24,
    depth_m: 19.507,
    ceiling_height_m: 3.658,
    floor_area_m2: 297.287,
    hood_bottom_clearance_m: 2.134,
    min_aisle_clear_m: 1.372,
    primary_corridor_m: 1.524,
    door_leaf_width_m: 1.067,
    door_swing_clearance_m: 1.219,
    design_exhaust_cfm: 11500,
    design_makeup_air_cfm: 9775,
    max_scene_triangles: 150000,
    source_citation: "NSF/ANSI 2, 4 & 7; ASHRAE 154; ADA 2010 sec. 403.5.1 (60 in passing corridor)",
  },
];

// The drawing owns geometry, including the local origin and yaw. Its companion
// assembly owns energy source and power. A fixture id is unique within a scene.
const ASSETS = {
  "mall-qsr-v1": { scene: mallScene, assembly: mallLoads },
  "freestanding-qsr-v1": { scene: driveScene, assembly: driveLoads },
  "fast-casual-v1": { scene: casualScene, assembly: casualLoads },
  "michelin-brigade-v1": { scene: brigadeScene, assembly: brigadeLoads },
  "catering-commissary-v1": { scene: cateringScene, assembly: cateringLoads },
} as const;

function equipmentCategory(id: string, source: string): EquipmentCategory {
  if (source === "CompressorRefrigeration") return "cold_storage";
  if (id.startsWith("NSF-HOOD-")) return "ventilation";
  if (/^NSF-(HEATLAMP|HOLDING|STEAMTABLE)/.test(id)) return "hot_holding";
  if (/^NSF-(DISHWASHER|BOOSTER|SINK|HANDWASH|VEG-PREP-SINK)/.test(id)) return "warewashing";
  if (/^NSF-(PREPTABLE|PORTION-SCALE|SLICER|PROCESSOR)/.test(id)) return "prep";
  if (/^NSF-(CHEF-KNIFE|GRATER|CUTTING-BOARD)/.test(id)) return "utensil";
  if (/^NSF-(HOTEL-PAN|STOCKPOT|SKILLET)/.test(id)) return "cookware";
  return source === "PassiveInsulated" ? "storage" : "hot_cooking";
}

export function sceneForExemplar(slug: ExemplarSlug): Scene3dManifest {
  return ASSETS[slug].scene as unknown as Scene3dManifest;
}

function readEquipment(): Record<string, EquipmentDimensionSpec> {
  const catalog: Record<string, EquipmentDimensionSpec> = {};
  for (const { slug, archetype_id } of KITCHEN_ARCHETYPES) {
    const scene = sceneForExemplar(slug);
    const { assembly } = ASSETS[slug];
    if (scene.archetype_id !== archetype_id || scene.scene_id !== assembly.assembly_id) {
      throw new Error(`Kitchen assets do not agree for ${slug}`);
    }
    for (const f of scene.fixtures) {
      const load = assembly.fixtures.find((a) => a.fixture_id === f.fixture_id);
      if (!load || load.archetype_id !== f.archetype_id) throw new Error(`Missing load for ${slug}/${f.fixture_id}`);
      const id = f.archetype_id;
      const prior = catalog[id];
      if (prior && prior.rated_power_w !== load.rated_power_w) {
        throw new Error(`Conflicting power ratings for ${id}`);
      }
      const [width_m, depth_m, height_m] = f.local_extents_m;
      const door = f.joints.find((j) => j.joint_id.includes("door"));
      const category = equipmentCategory(id, load.heating_source);
      catalog[id] = {
        archetype_id: id,
        category,
        display_name: id.replace(/^NSF-/, "").replaceAll("-", " "),
        width_m, depth_m, height_m,
        door_swing_deg: ((door?.angle_max_rad ?? 0) * 180) / Math.PI,
        rated_power_w: load.rated_power_w,
        gas: load.heating_source === "GasBurner",
        source_citation: `${id} in the scene and its companion .fsim.json`,
      };
    }
  }
  return catalog;
}

export const EQUIPMENT_CATALOG: Readonly<Record<string, EquipmentDimensionSpec>> = readEquipment();

export function canSwapFuel(id: string): boolean {
  return !!EQUIPMENT_CATALOG[id]?.gas && /RANGE|GRIDDLE|CHARBROILER/.test(id);
}

export interface BlueprintFixturePlacement extends FixtureScene3d {
  /** Local origin in the room. Yaw is about Blender +Z. */
  readonly x_m: number;
  readonly y_m: number;
  readonly z_m: number;
  readonly yaw_rad: number;
  /** Optional movable feature tag (e.g. rotary_slicer, dough_proofer, soup_kettle). */
  readonly feature_tag?: "rotary_slicer" | "dough_station" | "stockpot_foam" | "induction_pan" | "fry_basket";
  readonly mobile_corridor?: boolean;
}

export interface BlueprintCookStation {
  readonly cook_id: string;
  readonly role: string;
  readonly cohort: AnthropometricCohortSpec["percentile_id"];
  /** Waypoints in Blender Z-up floor coordinates [x_m, y_m]. */
  readonly waypoints_m: readonly (readonly [number, number])[];
  readonly headings_rad: readonly number[];
  readonly held_vessel: "NSF-SAUTE-PAN-SS-11IN" | "NSF-HOTEL-PAN-FULL-4IN" | "NSF-FRY-BASKET-TWIN" | "none";
}

export interface KitchenBlueprint {
  readonly spec: KitchenArchetypeSpec;
  readonly fixtures: readonly BlueprintFixturePlacement[];
  readonly cooks: readonly BlueprintCookStation[];
  readonly hood_zone_m: readonly [number, number, number, number]; // [xMin, yMin, xMax, yMax] Blender Z-up
  readonly hot_zone_center_m: readonly [number, number, number];
  readonly pass_zone_center_m: readonly [number, number, number];
  readonly cold_zone_center_m: readonly [number, number, number];
}

// Jobs select stations. An optional offset in metres is measured along the
// counter, then back into the aisle, from the fixture's own stance socket.
type Stop = string | readonly [string, number, number?];
type Assignment = Omit<BlueprintCookStation, "waypoints_m" | "headings_rad"> & { stops: Stop[] };

const CREWS: Record<ExemplarSlug, Assignment[]> = {
  "mall-qsr-v1": [
    { cook_id: "cook-hotline-1", role: "Fry & Griddle Lead", cohort: "P50_ADULT",
      held_vessel: "NSF-FRY-BASKET-TWIN", stops: ["fryer-twin-1", "griddle-24-1"] },
    { cook_id: "cook-expo-1", role: "Assembly & Expo", cohort: "P05_FEMALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: [["prep-table-48-1", 0.4], ["makeline-1", 0.5]] },
  ],
  "freestanding-qsr-v1": [
    { cook_id: "cook-clamshell", role: "Grill & Fry", cohort: "P95_MALE",
      held_vessel: "NSF-FRY-BASKET-TWIN", stops: ["griddle-west-1", "fryer-west-1", "toaster-west-1", "fryer-west-1"] },
    { cook_id: "cook-makeline", role: "East Makeline", cohort: "P50_ADULT",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: [["makeline-east-1", -0.6], ["makeline-east-1", 0.6]] },
    { cook_id: "cook-coldpull", role: "Cold-Chain Runner", cohort: "P05_FEMALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: ["speedrack-2", ["walkin-freezer-1", 0.9]] },
  ],
  "fast-casual-v1": [
    { cook_id: "cook-grill-exh", role: "Exhibition Grill Chef", cohort: "P50_ADULT",
      held_vessel: "NSF-SAUTE-PAN-SS-11IN", stops: ["griddle-48-1", "charbroiler-36-1"] },
    { cook_id: "cook-makeline-fc", role: "Front Makeline", cohort: "P05_FEMALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: [["makeline-cold-1", 0.25, -0.12], ["makeline-cold-1", -0.65, -0.12]] },
    { cook_id: "cook-prep-boh", role: "BOH Prep", cohort: "P95_MALE",
      held_vessel: "none", stops: [["preptable-boh-1", -0.75], ["preptable-boh-1", 0.8], "speedrack-fc-1", ["preptable-boh-1", 0.8]] },
  ],
  "michelin-brigade-v1": [
    { cook_id: "chef-saucier", role: "Chef de Partie (Saucier)", cohort: "P50_ADULT",
      held_vessel: "NSF-SAUTE-PAN-SS-11IN", stops: [["range-saucier-1", 0, 0.47], ["induction-poisson-1", 0, 0.47]] },
    { cook_id: "chef-tournant", role: "Rotisseur & Garnish", cohort: "P95_MALE",
      held_vessel: "NSF-SAUTE-PAN-SS-11IN", stops: ["charbroiler-rotisseur-1", "griddle-garnish-1"] },
    { cook_id: "chef-expo-cdc", role: "Chef de Cuisine (Pass)", cohort: "P05_FEMALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: [["pass-table-1", -0.65], ["pass-table-1", 0.65]] },
  ],
  "catering-commissary-v1": [
    { cook_id: "comm-hot-lead", role: "Kettle & Skillet Lead", cohort: "P95_MALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: ["kettle-40gal-1", "tilt-skillet-40gal-1"] },
    { cook_id: "comm-rack-runner", role: "Speed-Rack Logistics", cohort: "P50_ADULT",
      held_vessel: "none", stops: ["speedrack-1", ["speedrack-1", -0.85], ["speedrack-4", -0.85], ["speedrack-1", -0.85]] },
    { cook_id: "comm-cold-prep", role: "Cold Prep & Blast Chill", cohort: "P05_FEMALE",
      held_vessel: "NSF-HOTEL-PAN-FULL-4IN", stops: ["preptable-prep-2", "icemachine-comm-1", "blast-chiller-15pan", "icemachine-comm-1"] },
  ],
};

function plan(spec: KitchenArchetypeSpec): KitchenBlueprint {
  const scene = sceneForExemplar(spec.slug);
  const fixtures: BlueprintFixturePlacement[] = scene.fixtures.map((f) => ({
    ...f, ...f.pose,
    feature_tag: f.archetype_id.includes("SLICER") ? "rotary_slicer"
      : f.archetype_id.includes("RANGE") ? "stockpot_foam" : undefined,
  }));
  const cooks = CREWS[spec.slug].map(({ stops, ...person }) => {
    const headings_rad: number[] = [];
    const waypoints_m = stops.map((stop): [number, number] => {
      const [id, along = 0, back = 0]: readonly [string, number?, number?] =
        typeof stop === "string" ? [stop] : stop;
      const f = fixtures.find((v) => v.fixture_id === id);
      const stance = f?.sockets.find((s) => s.kind === "stance_anchor");
      if (!f || !stance) throw new Error(`No standing position for ${spec.slug}/${id}`);
      const x = stance.local_pos_m[0] + along;
      const y = stance.local_pos_m[1] - back;
      const c = Math.cos(f.yaw_rad), s = Math.sin(f.yaw_rad);
      headings_rad.push(f.yaw_rad + Math.atan2(stance.forward_dir[1], stance.forward_dir[0]));
      return [f.x_m + c * x - s * y, f.y_m + s * x + c * y];
    });
    return { ...person, waypoints_m, headings_rad };
  });

  // Type II dish hoods do not collect the plume from the cooking line.
  const hoods = fixtures.filter((f) => f.archetype_id.includes("HOOD-TYPE1"));
  const x0 = Math.min(...hoods.map((f) => f.world_aabb_m.min_m[0]));
  const y0 = Math.min(...hoods.map((f) => f.world_aabb_m.min_m[1]));
  const x1 = Math.max(...hoods.map((f) => f.world_aabb_m.max_m[0]));
  const y1 = Math.max(...hoods.map((f) => f.world_aabb_m.max_m[1]));
  const center = (stations: BlueprintFixturePlacement[]): Vec3 => {
    if (!stations.length) throw new Error(`Missing zone in ${spec.slug}`);
    const mean = (i: number) => stations.reduce((sum, { world_aabb_m: box }) =>
      sum + (box.min_m[i]! + box.max_m[i]!) / 2, 0) / stations.length;
    return [mean(0), mean(1), mean(2)];
  };
  const walkIns = fixtures.filter((f) => f.archetype_id.includes("WALKIN-COOLER"));
  return {
    spec: { ...spec, ...scene.room_shell, hood_bottom_clearance_m: Math.min(...hoods.map((f) => f.z_m)) },
    fixtures, cooks,
    hood_zone_m: [x0, y0, x1, y1],
    hot_zone_center_m: center(fixtures.filter((f) => EQUIPMENT_CATALOG[f.archetype_id]!.category === "hot_cooking")),
    pass_zone_center_m: center(fixtures.filter((f) => /HEATLAMP|PORTION-SCALE/.test(f.archetype_id))),
    cold_zone_center_m: center(walkIns.length ? walkIns : fixtures.filter((f) => f.archetype_id.includes("REACHIN"))),
  };
}

export const KITCHEN_BLUEPRINTS = Object.fromEntries(
  KITCHEN_ARCHETYPES.map((spec) => [spec.slug, plan(spec)]),
) as Readonly<Record<ExemplarSlug, KitchenBlueprint>>;

export function getBlueprint(slug: ExemplarSlug): KitchenBlueprint {
  return KITCHEN_BLUEPRINTS[slug];
}
