import { hashString32 } from "./TickScheduler.ts";

/**
 * Cited SI specifications synchronized with assets/kitchens/specs/*.tsv
 * (archetypes.tsv, equipment_dimensions.tsv, anthropometrics.tsv)
 * and Law V-L16 vendor-agnostic OEM brand guard.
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
  readonly work_surface_m: number;
  readonly door_hinge_offset_m: number;
  readonly door_swing_deg: number;
  readonly rated_power_w: number;
  readonly exhaust_type: "TypeI" | "TypeII" | "none";
  readonly triangle_budget: number;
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
 * FNV-1a 32-bit hashes of the 19 Law V-L16 commercial kitchen OEM brand tokens
 * (matches crates/fs-scenario/src/kitchen.rs KITCHEN_OEM_DENYLIST without embedding
 * brand names in plain text).
 */
const OEM_TOKEN_HASHES: ReadonlySet<number> = new Set([
  0x8330cb3a, 0x6ba768cc, 0xbe324c44, 0x27dbf953, 0x9b3f0f70,
  0xec0c5124, 0xfd99d307, 0x34c3f353, 0xe1b648c2, 0x27fe43b3,
  0xe18f935f, 0x987d6aea,
  0x99df17c5, 0x721a7684, 0x5fe4e214, 0xd9f0e423, 0x02f3057d,
  0xaf48029b, 0x3a462dba, 0x5e56233b, 0x335c1066, 0xd13b2f71,
  0x85cc0ab5,
]);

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

export const EQUIPMENT_CATALOG: Readonly<Record<string, EquipmentDimensionSpec>> = {
  "NSF-RANGE-6BURNER-36IN": {
    archetype_id: "NSF-RANGE-6BURNER-36IN",
    category: "hot_cooking",
    display_name: "36 in 6-Burner Gas Range with Standard Oven",
    width_m: 0.914,
    depth_m: 0.864,
    height_m: 1.473,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.035,
    door_swing_deg: 90,
    rated_power_w: 61500,
    exhaust_type: "TypeI",
    triangle_budget: 4200,
    source_citation: "NSF/ANSI 4; ASTM F1521",
  },
  "NSF-EURO-ISLAND-SUITE-3000": {
    archetype_id: "NSF-EURO-ISLAND-SUITE-3000",
    category: "hot_cooking",
    display_name: "3.0 m Modular European Island Cooking Suite",
    width_m: 3.0,
    depth_m: 1.5,
    height_m: 0.914,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.03,
    door_swing_deg: 95,
    rated_power_w: 72000,
    exhaust_type: "TypeI",
    triangle_budget: 9500,
    source_citation: "NSF/ANSI 4; DIN 18851",
  },
  "NSF-GRIDDLE-FLATTOP-36IN": {
    archetype_id: "NSF-GRIDDLE-FLATTOP-36IN",
    category: "hot_cooking",
    display_name: "36 in Heavy-Duty Flat-Top Griddle (1 in Steel Plate)",
    width_m: 0.914,
    depth_m: 0.813,
    height_m: 0.914,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 26400,
    exhaust_type: "TypeI",
    triangle_budget: 2600,
    source_citation: "NSF/ANSI 4; ASTM F1275",
  },
  "NSF-GRIDDLE-CLAMSHELL-36IN": {
    archetype_id: "NSF-GRIDDLE-CLAMSHELL-36IN",
    category: "hot_cooking",
    display_name: "36 in Two-Sided Clamshell Platen Griddle (3-Lane)",
    width_m: 0.914,
    depth_m: 0.889,
    height_m: 1.524,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.045,
    door_swing_deg: 75,
    rated_power_w: 21600,
    exhaust_type: "TypeI",
    triangle_budget: 5200,
    source_citation: "NSF/ANSI 4; ASTM F1275",
  },
  "NSF-CHARBROILER-RADIANT-36IN": {
    archetype_id: "NSF-CHARBROILER-RADIANT-36IN",
    category: "hot_cooking",
    display_name: "36 in Cast-Iron Radiant Gas Charbroiler",
    width_m: 0.914,
    depth_m: 0.813,
    height_m: 0.914,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 35200,
    exhaust_type: "TypeI",
    triangle_budget: 3800,
    source_citation: "NSF/ANSI 4; ASTM F1695",
  },
  "NSF-FRYER-TWIN-BATTERY-32IN": {
    archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN",
    category: "hot_cooking",
    display_name: "Twin-Vat 2x50 lb Filter-Drawer Fryer Battery (31 in)",
    width_m: 0.788,
    depth_m: 0.762,
    height_m: 1.143,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.025,
    door_swing_deg: 110,
    rated_power_w: 70400,
    exhaust_type: "TypeI",
    triangle_budget: 5400,
    source_citation: "NSF/ANSI 4; ASTM F1361",
  },
  "NSF-COMBI-OVEN-10PAN-ELEC": {
    archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC",
    category: "hot_cooking",
    display_name: "10-Pan Full-Size Electric Combination Oven on Stand",
    width_m: 0.847,
    depth_m: 0.776,
    height_m: 1.79,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.04,
    door_swing_deg: 135,
    rated_power_w: 18900,
    exhaust_type: "TypeI",
    triangle_budget: 4800,
    source_citation: "NSF/ANSI 4; ASTM F2861",
  },
  "NSF-COMBI-OVEN-20PAN-ROLLIN": {
    archetype_id: "NSF-COMBI-OVEN-20PAN-ROLLIN",
    category: "hot_cooking",
    display_name: "20-Pan Roll-In Combi Oven with Trolley Dock",
    width_m: 0.879,
    depth_m: 0.842,
    height_m: 1.872,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.045,
    door_swing_deg: 135,
    rated_power_w: 37200,
    exhaust_type: "TypeI",
    triangle_budget: 5600,
    source_citation: "NSF/ANSI 4; ASTM F2861",
  },
  "NSF-TILT-SKILLET-40GAL": {
    archetype_id: "NSF-TILT-SKILLET-40GAL",
    category: "hot_cooking",
    display_name: "40 Gallon Floor-Model Tilting Braising Pan",
    width_m: 1.219,
    depth_m: 0.991,
    height_m: 1.067,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.045,
    door_swing_deg: 85,
    rated_power_w: 18000,
    exhaust_type: "TypeI",
    triangle_budget: 4600,
    source_citation: "NSF/ANSI 4; ASTM F2144",
  },
  "NSF-STEAM-KETTLE-60GAL": {
    archetype_id: "NSF-STEAM-KETTLE-60GAL",
    category: "hot_cooking",
    display_name: "60 Gallon Direct-Steam/Electric Jacketed Kettle",
    width_m: 1.067,
    depth_m: 1.067,
    height_m: 1.143,
    work_surface_m: 0.965,
    door_hinge_offset_m: 0.04,
    door_swing_deg: 80,
    rated_power_w: 24000,
    exhaust_type: "TypeII",
    triangle_budget: 4200,
    source_citation: "NSF/ANSI 4; ASTM F1784",
  },
  "NSF-INDUCTION-HOB-3500W": {
    archetype_id: "NSF-INDUCTION-HOB-3500W",
    category: "hot_cooking",
    display_name: "Countertop 3.5 kW Commercial Induction Hob",
    width_m: 0.356,
    depth_m: 0.432,
    height_m: 0.114,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 3500,
    exhaust_type: "none",
    triangle_budget: 1400,
    source_citation: "NSF/ANSI 4; UL 197",
  },
  "NSF-HEAT-LAMP-PASS-60IN": {
    archetype_id: "NSF-HEAT-LAMP-PASS-60IN",
    category: "hot_holding",
    display_name: "60 in Heated Pass-Through Shelf with Strip Warmers",
    width_m: 1.524,
    depth_m: 0.61,
    height_m: 1.473,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 1650,
    exhaust_type: "none",
    triangle_budget: 2400,
    source_citation: "NSF/ANSI 4",
  },
  "NSF-WALKIN-COOLER-8X10": {
    archetype_id: "NSF-WALKIN-COOLER-8X10",
    category: "cold_storage",
    display_name: "8x10 ft Modular Insulated Walk-In Cooler (4 C)",
    width_m: 2.438,
    depth_m: 3.048,
    height_m: 2.438,
    work_surface_m: 0,
    door_hinge_offset_m: 0.06,
    door_swing_deg: 110,
    rated_power_w: 2200,
    exhaust_type: "none",
    triangle_budget: 3200,
    source_citation: "NSF/ANSI 7; EISA 2007 R-28 urethane",
  },
  "NSF-REACHIN-COOLER-2DOOR": {
    archetype_id: "NSF-REACHIN-COOLER-2DOOR",
    category: "cold_storage",
    display_name: "54 in Two-Section Solid-Door Reach-In Refrigerator",
    width_m: 1.372,
    depth_m: 0.813,
    height_m: 2.057,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.035,
    door_swing_deg: 120,
    rated_power_w: 680,
    exhaust_type: "none",
    triangle_budget: 3400,
    source_citation: "NSF/ANSI 7",
  },
  "NSF-SANDWICH-PREP-TABLE-60IN": {
    archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN",
    category: "cold_storage",
    display_name: "60 in Refrigerated Makeline / Mega-Top Prep Table",
    width_m: 1.524,
    depth_m: 0.864,
    height_m: 1.118,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.03,
    door_swing_deg: 115,
    rated_power_w: 620,
    exhaust_type: "none",
    triangle_budget: 4200,
    source_citation: "NSF/ANSI 7; 18-pan 1/6-GN rail",
  },
  "NSF-BLAST-CHILLER-10PAN": {
    archetype_id: "NSF-BLAST-CHILLER-10PAN",
    category: "cold_storage",
    display_name: "10-Pan Commercial Blast Chiller / Shock Freezer",
    width_m: 0.787,
    depth_m: 0.813,
    height_m: 1.651,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0.04,
    door_swing_deg: 120,
    rated_power_w: 3800,
    exhaust_type: "none",
    triangle_budget: 3600,
    source_citation: "NSF/ANSI 7; FDA Food Code sec. 3-501.14",
  },
  "NSF-SPEED-RACK-20PAN": {
    archetype_id: "NSF-SPEED-RACK-20PAN",
    category: "storage",
    display_name: "20-Tier End-Load Mobile Aluminum Sheet-Pan Speed Rack",
    width_m: 0.521,
    depth_m: 0.66,
    height_m: 1.753,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "none",
    triangle_budget: 3200,
    source_citation: "NSF/ANSI 2; 20.5x26x69 in bun-pan rack",
  },
  "NSF-PREP-TABLE-SS-60IN": {
    archetype_id: "NSF-PREP-TABLE-SS-60IN",
    category: "prep",
    display_name: "60x30 in 16-Gauge SS304 Work Table with Undershelf",
    width_m: 1.524,
    depth_m: 0.762,
    height_m: 0.914,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "none",
    triangle_budget: 1800,
    source_citation: "NSF/ANSI 2",
  },
  "NSF-PREP-TABLE-SS-72IN": {
    archetype_id: "NSF-PREP-TABLE-SS-72IN",
    category: "prep",
    display_name: "72x30 in 16-Gauge SS304 Work Table with Backsplash",
    width_m: 1.829,
    depth_m: 0.762,
    height_m: 1.016,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "none",
    triangle_budget: 2000,
    source_citation: "NSF/ANSI 2",
  },
  "NSF-3COMP-SINK-72IN": {
    archetype_id: "NSF-3COMP-SINK-72IN",
    category: "warewashing",
    display_name: "72 in Three-Compartment Commercial Sink with Dual Drainboards",
    width_m: 1.829,
    depth_m: 0.762,
    height_m: 1.118,
    work_surface_m: 0.914,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "none",
    triangle_budget: 3200,
    source_citation: "NSF/ANSI 2; FDA Food Code sec. 4-301.12",
  },
  "NSF-DISHMACHINE-DOOR-TYPE-24IN": {
    archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN",
    category: "warewashing",
    display_name: "High-Temp Hood/Door-Type Commercial Dishmachine (20x20 Rack)",
    width_m: 0.64,
    depth_m: 0.64,
    height_m: 1.524,
    work_surface_m: 0.864,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 12500,
    exhaust_type: "TypeII",
    triangle_budget: 3600,
    source_citation: "NSF/ANSI 3; ASTM F1696",
  },
  "NSF-HOOD-TYPE1-CANOPY-96IN": {
    archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN",
    category: "ventilation",
    display_name: "96x48 in Wall-Mount Type I Stainless Exhaust Canopy Hood",
    width_m: 2.438,
    depth_m: 1.219,
    height_m: 0.61,
    work_surface_m: 2.032,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "TypeI",
    triangle_budget: 2800,
    source_citation: "UL 710; NFPA 96 sec. 5.1; ASHRAE 154",
  },
  "NSF-HOOD-TYPE1-ISLAND-120IN": {
    archetype_id: "NSF-HOOD-TYPE1-ISLAND-120IN",
    category: "ventilation",
    display_name: "120x84 in Double-Island Type I Exhaust Canopy Hood",
    width_m: 3.048,
    depth_m: 2.134,
    height_m: 0.61,
    work_surface_m: 2.057,
    door_hinge_offset_m: 0,
    door_swing_deg: 0,
    rated_power_w: 0,
    exhaust_type: "TypeI",
    triangle_budget: 3400,
    source_citation: "UL 710; NFPA 96; ASHRAE 154",
  },
};

export interface BlueprintFixturePlacement {
  readonly fixture_id: string;
  readonly archetype_id: string;
  /** Blender Z-up meters: [x_m, y_m, z_m] of fixture local origin. */
  readonly x_m: number;
  readonly y_m: number;
  readonly z_m: number;
  /** Yaw around Blender +Z in radians (0 faces +Y interior aisle). */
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

export const KITCHEN_BLUEPRINTS: Readonly<Record<ExemplarSlug, KitchenBlueprint>> = {
  "mall-qsr-v1": {
    spec: KITCHEN_ARCHETYPES[0]!,
    hood_zone_m: [0.22, 0.08, 2.75, 1.30],
    hot_zone_center_m: [1.5, 0.6, 1.0],
    pass_zone_center_m: [1.8, 3.0, 1.0],
    cold_zone_center_m: [4.1, 1.2, 1.1],
    fixtures: [
      { fixture_id: "hood-main-1", archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN", x_m: 0.25, y_m: 0.08, z_m: 1.981, yaw_rad: 0 },
      { fixture_id: "griddle-1", archetype_id: "NSF-GRIDDLE-FLATTOP-36IN", x_m: 0.28, y_m: 0.14, z_m: 0, yaw_rad: 0, feature_tag: "induction_pan" },
      { fixture_id: "fryer-1", archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN", x_m: 1.24, y_m: 0.14, z_m: 0, yaw_rad: 0, feature_tag: "fry_basket" },
      { fixture_id: "range-1", archetype_id: "NSF-RANGE-6BURNER-36IN", x_m: 2.08, y_m: 0.14, z_m: 0, yaw_rad: 0, feature_tag: "stockpot_foam" },
      { fixture_id: "reachin-cold-1", archetype_id: "NSF-REACHIN-COOLER-2DOOR", x_m: 3.38, y_m: 0.14, z_m: 0, yaw_rad: 0 },
      { fixture_id: "makeline-1", archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN", x_m: 0.30, y_m: 2.38, z_m: 0, yaw_rad: 0, feature_tag: "rotary_slicer" },
      { fixture_id: "expo-pass-1", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 1.92, y_m: 2.46, z_m: 0, yaw_rad: 0 },
      { fixture_id: "prep-table-1", archetype_id: "NSF-PREP-TABLE-SS-60IN", x_m: 0.30, y_m: 4.92, z_m: 0, yaw_rad: 0, feature_tag: "dough_station" },
      { fixture_id: "speed-rack-1", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 2.10, y_m: 5.20, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "sink-3comp-1", archetype_id: "NSF-3COMP-SINK-72IN", x_m: 2.95, y_m: 6.20, z_m: 0, yaw_rad: 0 },
      { fixture_id: "dish-1", archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN", x_m: 4.10, y_m: 5.10, z_m: 0, yaw_rad: 0 },
    ],
    cooks: [
      {
        cook_id: "cook-hotline-1",
        role: "Fry & Griddle Lead",
        cohort: "P50_ADULT",
        waypoints_m: [[0.85, 1.88], [1.65, 1.88], [2.42, 1.88], [1.55, 1.90]],
        held_vessel: "NSF-FRY-BASKET-TWIN",
      },
      {
        cook_id: "cook-expo-1",
        role: "Assembly & Expo",
        cohort: "P05_FEMALE",
        waypoints_m: [[1.15, 4.30], [2.45, 4.30], [2.45, 4.22], [1.15, 4.30]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
    ],
  },

  "freestanding-qsr-v1": {
    spec: KITCHEN_ARCHETYPES[1]!,
    hood_zone_m: [0.35, 0.25, 5.45, 1.55],
    hot_zone_center_m: [2.8, 0.85, 1.0],
    pass_zone_center_m: [2.8, 5.5, 1.0],
    cold_zone_center_m: [8.0, 2.0, 1.2],
    fixtures: [
      { fixture_id: "hood-qsr-1", archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN", x_m: 0.40, y_m: 0.24, z_m: 2.032, yaw_rad: 0 },
      { fixture_id: "hood-qsr-2", archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN", x_m: 2.95, y_m: 0.24, z_m: 2.032, yaw_rad: 0 },
      { fixture_id: "clamshell-1", archetype_id: "NSF-GRIDDLE-CLAMSHELL-36IN", x_m: 0.45, y_m: 0.30, z_m: 0, yaw_rad: 0 },
      { fixture_id: "clamshell-2", archetype_id: "NSF-GRIDDLE-CLAMSHELL-36IN", x_m: 1.44, y_m: 0.30, z_m: 0, yaw_rad: 0 },
      { fixture_id: "fryer-bat-1", archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN", x_m: 2.50, y_m: 0.30, z_m: 0, yaw_rad: 0, feature_tag: "fry_basket" },
      { fixture_id: "fryer-bat-2", archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN", x_m: 3.38, y_m: 0.30, z_m: 0, yaw_rad: 0, feature_tag: "fry_basket" },
      { fixture_id: "combi-qsr-1", archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC", x_m: 4.35, y_m: 0.30, z_m: 0, yaw_rad: 0 },
      { fixture_id: "makeline-north", archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN", x_m: 0.55, y_m: 2.65, z_m: 0, yaw_rad: 0, feature_tag: "rotary_slicer" },
      { fixture_id: "makeline-south", archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN", x_m: 2.35, y_m: 2.65, z_m: 0, yaw_rad: 0 },
      { fixture_id: "expo-dt-1", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 1.50, y_m: 5.50, z_m: 0, yaw_rad: 0 },
      { fixture_id: "prep-dt-1", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 3.45, y_m: 5.50, z_m: 0, yaw_rad: 0, feature_tag: "dough_station" },
      { fixture_id: "walkin-qsr-1", archetype_id: "NSF-WALKIN-COOLER-8X10", x_m: 7.00, y_m: 0.35, z_m: 0, yaw_rad: 0 },
      { fixture_id: "reachin-qsr-1", archetype_id: "NSF-REACHIN-COOLER-2DOOR", x_m: 7.40, y_m: 5.55, z_m: 0, yaw_rad: 0 },
      { fixture_id: "speed-rack-qsr", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 5.80, y_m: 7.50, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "sink-qsr-1", archetype_id: "NSF-3COMP-SINK-72IN", x_m: 7.20, y_m: 10.10, z_m: 0, yaw_rad: 0 },
      { fixture_id: "dish-qsr-1", archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN", x_m: 7.20, y_m: 11.40, z_m: 0, yaw_rad: 0 },
    ],
    cooks: [
      {
        cook_id: "cook-clamshell",
        role: "Grill & Clamshell",
        cohort: "P95_MALE",
        waypoints_m: [[0.95, 2.02], [2.15, 2.02], [3.10, 2.02], [1.40, 2.04]],
        held_vessel: "NSF-FRY-BASKET-TWIN",
      },
      {
        cook_id: "cook-makeline",
        role: "Dual Makeline",
        cohort: "P50_ADULT",
        waypoints_m: [[1.35, 4.72], [3.20, 4.72], [2.40, 4.82], [1.35, 4.72]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
      {
        cook_id: "cook-coldpull",
        role: "Cold-Chain Runner",
        cohort: "P05_FEMALE",
        waypoints_m: [[6.20, 4.65], [7.90, 4.65], [6.20, 6.20], [6.20, 4.65]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
    ],
  },

  "fast-casual-v1": {
    spec: KITCHEN_ARCHETYPES[2]!,
    hood_zone_m: [0.35, 0.25, 5.15, 1.50],
    hot_zone_center_m: [2.6, 0.8, 1.0],
    pass_zone_center_m: [2.8, 3.1, 1.0],
    cold_zone_center_m: [5.8, 6.8, 1.2],
    fixtures: [
      { fixture_id: "hood-fc-1", archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN", x_m: 0.35, y_m: 0.22, z_m: 2.032, yaw_rad: 0 },
      { fixture_id: "hood-fc-2", archetype_id: "NSF-HOOD-TYPE1-CANOPY-96IN", x_m: 2.85, y_m: 0.22, z_m: 2.032, yaw_rad: 0 },
      { fixture_id: "charbroiler-1", archetype_id: "NSF-CHARBROILER-RADIANT-36IN", x_m: 0.40, y_m: 0.28, z_m: 0, yaw_rad: 0 },
      { fixture_id: "griddle-fc-1", archetype_id: "NSF-GRIDDLE-FLATTOP-36IN", x_m: 1.40, y_m: 0.28, z_m: 0, yaw_rad: 0, feature_tag: "induction_pan" },
      { fixture_id: "range-fc-1", archetype_id: "NSF-RANGE-6BURNER-36IN", x_m: 2.40, y_m: 0.28, z_m: 0, yaw_rad: 0, feature_tag: "stockpot_foam" },
      { fixture_id: "fryer-fc-1", archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN", x_m: 3.42, y_m: 0.28, z_m: 0, yaw_rad: 0, feature_tag: "fry_basket" },
      { fixture_id: "combi-fc-1", archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC", x_m: 4.32, y_m: 0.28, z_m: 0, yaw_rad: 0 },
      { fixture_id: "makeline-fc-1", archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN", x_m: 0.45, y_m: 2.65, z_m: 0, yaw_rad: 0, feature_tag: "rotary_slicer" },
      { fixture_id: "expo-fc-1", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 2.20, y_m: 2.75, z_m: 0, yaw_rad: 0 },
      { fixture_id: "prep-boh-1", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 0.45, y_m: 5.30, z_m: 0, yaw_rad: 0, feature_tag: "dough_station" },
      { fixture_id: "prep-boh-2", archetype_id: "NSF-PREP-TABLE-SS-60IN", x_m: 0.45, y_m: 7.45, z_m: 0, yaw_rad: 0 },
      { fixture_id: "walkin-fc-1", archetype_id: "NSF-WALKIN-COOLER-8X10", x_m: 4.55, y_m: 5.30, z_m: 0, yaw_rad: 0 },
      { fixture_id: "speed-rack-fc", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 3.55, y_m: 6.45, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "sink-fc-1", archetype_id: "NSF-3COMP-SINK-72IN", x_m: 0.45, y_m: 10.70, z_m: 0, yaw_rad: 0 },
      { fixture_id: "dish-fc-1", archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN", x_m: 2.50, y_m: 10.75, z_m: 0, yaw_rad: 0 },
      { fixture_id: "reachin-fc-1", archetype_id: "NSF-REACHIN-COOLER-2DOOR", x_m: 5.20, y_m: 10.70, z_m: 0, yaw_rad: 0 },
    ],
    cooks: [
      {
        cook_id: "cook-grill-exh",
        role: "Exhibition Grill Chef",
        cohort: "P50_ADULT",
        waypoints_m: [[0.90, 1.98], [2.40, 1.98], [3.70, 1.98], [1.80, 2.00]],
        held_vessel: "NSF-SAUTE-PAN-SS-11IN",
      },
      {
        cook_id: "cook-makeline-fc",
        role: "Front Makeline",
        cohort: "P05_FEMALE",
        waypoints_m: [[1.25, 4.62], [2.95, 4.62], [2.95, 4.52], [1.25, 4.62]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
      {
        cook_id: "cook-prep-boh",
        role: "BOH Prep & Walk-In",
        cohort: "P95_MALE",
        waypoints_m: [[2.78, 6.25], [2.78, 9.65], [5.15, 9.65], [2.78, 9.65]],
        held_vessel: "none",
      },
    ],
  },

  "michelin-brigade-v1": {
    spec: KITCHEN_ARCHETYPES[3]!,
    hood_zone_m: [1.55, 2.90, 4.65, 5.05],
    hot_zone_center_m: [3.1, 3.95, 1.0],
    pass_zone_center_m: [3.1, 6.6, 1.0],
    cold_zone_center_m: [5.1, 10.8, 1.2],
    fixtures: [
      { fixture_id: "hood-island-1", archetype_id: "NSF-HOOD-TYPE1-ISLAND-120IN", x_m: 1.58, y_m: 2.88, z_m: 2.057, yaw_rad: 0 },
      { fixture_id: "euro-island-1", archetype_id: "NSF-EURO-ISLAND-SUITE-3000", x_m: 1.60, y_m: 3.20, z_m: 0, yaw_rad: 0, feature_tag: "stockpot_foam" },
      { fixture_id: "induction-aux-1", archetype_id: "NSF-INDUCTION-HOB-3500W", x_m: 0.45, y_m: 0.42, z_m: 0.914, yaw_rad: 0, feature_tag: "induction_pan" },
      { fixture_id: "garde-manger-1", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 0.35, y_m: 0.35, z_m: 0, yaw_rad: 0, feature_tag: "rotary_slicer" },
      { fixture_id: "pastry-bench-1", archetype_id: "NSF-PREP-TABLE-SS-60IN", x_m: 3.60, y_m: 0.35, z_m: 0, yaw_rad: 0, feature_tag: "dough_station" },
      { fixture_id: "combi-brigade-1", archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC", x_m: 5.50, y_m: 0.35, z_m: 0, yaw_rad: 0 },
      { fixture_id: "plating-pass-1", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 1.35, y_m: 6.42, z_m: 0, yaw_rad: 0 },
      { fixture_id: "plating-pass-2", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 3.20, y_m: 6.42, z_m: 0, yaw_rad: 0 },
      { fixture_id: "blast-chiller-1", archetype_id: "NSF-BLAST-CHILLER-10PAN", x_m: 5.50, y_m: 6.42, z_m: 0, yaw_rad: 0 },
      { fixture_id: "speed-rack-brigade", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 0.40, y_m: 7.75, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "sink-scullery-1", archetype_id: "NSF-3COMP-SINK-72IN", x_m: 0.40, y_m: 9.75, z_m: 0, yaw_rad: 0 },
      { fixture_id: "dish-scullery-1", archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN", x_m: 2.55, y_m: 9.80, z_m: 0, yaw_rad: 0 },
      { fixture_id: "walkin-brigade-1", archetype_id: "NSF-WALKIN-COOLER-8X10", x_m: 4.00, y_m: 9.60, z_m: 0, yaw_rad: 0 },
    ],
    cooks: [
      {
        cook_id: "chef-saucier",
        role: "Chef de Partie (Saucier)",
        cohort: "P50_ADULT",
        waypoints_m: [[2.10, 2.35], [3.20, 2.35], [4.15, 2.35], [2.95, 2.40]],
        held_vessel: "NSF-SAUTE-PAN-SS-11IN",
      },
      {
        cook_id: "chef-tournant",
        role: "Rotisseur / Island South",
        cohort: "P95_MALE",
        waypoints_m: [[2.20, 5.84], [3.60, 5.84], [3.20, 5.88], [2.20, 5.84]],
        held_vessel: "NSF-SAUTE-PAN-SS-11IN",
      },
      {
        cook_id: "chef-expo-cdc",
        role: "Chef de Cuisine (Pass)",
        cohort: "P05_FEMALE",
        waypoints_m: [[2.10, 7.65], [3.80, 7.65], [4.30, 7.65], [2.10, 7.65]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
    ],
  },

  "catering-commissary-v1": {
    spec: KITCHEN_ARCHETYPES[4]!,
    hood_zone_m: [8.40, 6.20, 14.50, 12.60],
    hot_zone_center_m: [11.4, 9.2, 1.2],
    pass_zone_center_m: [7.5, 11.5, 1.0],
    cold_zone_center_m: [7.8, 2.2, 1.2],
    fixtures: [
      { fixture_id: "walkin-comm-1", archetype_id: "NSF-WALKIN-COOLER-8X10", x_m: 5.20, y_m: 0.40, z_m: 0, yaw_rad: 0 },
      { fixture_id: "walkin-comm-2", archetype_id: "NSF-WALKIN-COOLER-8X10", x_m: 8.10, y_m: 0.40, z_m: 0, yaw_rad: 0 },
      { fixture_id: "blast-comm-1", archetype_id: "NSF-BLAST-CHILLER-10PAN", x_m: 12.10, y_m: 0.50, z_m: 0, yaw_rad: 0 },
      { fixture_id: "blast-comm-2", archetype_id: "NSF-BLAST-CHILLER-10PAN", x_m: 13.20, y_m: 0.50, z_m: 0, yaw_rad: 0 },
      { fixture_id: "prep-comm-1", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 0.60, y_m: 6.60, z_m: 0, yaw_rad: 0, feature_tag: "rotary_slicer" },
      { fixture_id: "prep-comm-2", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 3.10, y_m: 6.60, z_m: 0, yaw_rad: 0, feature_tag: "dough_station" },
      { fixture_id: "prep-comm-3", archetype_id: "NSF-PREP-TABLE-SS-72IN", x_m: 0.60, y_m: 9.60, z_m: 0, yaw_rad: 0 },
      { fixture_id: "speed-rack-corridor-1", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 6.55, y_m: 6.80, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "speed-rack-corridor-2", archetype_id: "NSF-SPEED-RACK-20PAN", x_m: 6.55, y_m: 11.40, z_m: 0, yaw_rad: 0, mobile_corridor: true },
      { fixture_id: "hood-comm-1", archetype_id: "NSF-HOOD-TYPE1-ISLAND-120IN", x_m: 9.40, y_m: 6.50, z_m: 2.134, yaw_rad: 0 },
      { fixture_id: "combi-rollin-1", archetype_id: "NSF-COMBI-OVEN-20PAN-ROLLIN", x_m: 9.30, y_m: 6.80, z_m: 0, yaw_rad: 0 },
      { fixture_id: "combi-rollin-2", archetype_id: "NSF-COMBI-OVEN-20PAN-ROLLIN", x_m: 10.45, y_m: 6.80, z_m: 0, yaw_rad: 0 },
      { fixture_id: "tilt-skillet-1", archetype_id: "NSF-TILT-SKILLET-40GAL", x_m: 11.75, y_m: 6.80, z_m: 0, yaw_rad: 0 },
      { fixture_id: "steam-kettle-1", archetype_id: "NSF-STEAM-KETTLE-60GAL", x_m: 13.30, y_m: 6.80, z_m: 0, yaw_rad: 0, feature_tag: "stockpot_foam" },
      { fixture_id: "fryer-comm-1", archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN", x_m: 9.40, y_m: 10.50, z_m: 0, yaw_rad: 0, feature_tag: "fry_basket" },
      { fixture_id: "range-comm-1", archetype_id: "NSF-RANGE-6BURNER-36IN", x_m: 10.50, y_m: 10.50, z_m: 0, yaw_rad: 0 },
      { fixture_id: "expo-comm-1", archetype_id: "NSF-HEAT-LAMP-PASS-60IN", x_m: 11.90, y_m: 15.20, z_m: 0, yaw_rad: 0 },
      { fixture_id: "sink-comm-1", archetype_id: "NSF-3COMP-SINK-72IN", x_m: 0.70, y_m: 15.00, z_m: 0, yaw_rad: 0 },
      { fixture_id: "dish-comm-1", archetype_id: "NSF-DISHMACHINE-DOOR-TYPE-24IN", x_m: 3.10, y_m: 15.00, z_m: 0, yaw_rad: 0 },
    ],
    cooks: [
      {
        cook_id: "comm-hot-lead",
        role: "Kettle & Combi Lead",
        cohort: "P95_MALE",
        waypoints_m: [[9.80, 9.10], [12.30, 9.10], [13.50, 9.10], [10.40, 9.20]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
      {
        cook_id: "comm-rack-runner",
        role: "Speed-Rack Logistics",
        cohort: "P50_ADULT",
        waypoints_m: [[7.88, 5.20], [7.88, 9.20], [7.88, 14.20], [7.88, 8.80]],
        held_vessel: "none",
      },
      {
        cook_id: "comm-cold-prep",
        role: "Cold Prep & Blast Chill",
        cohort: "P05_FEMALE",
        waypoints_m: [[1.80, 8.20], [5.55, 8.20], [5.55, 4.95], [5.55, 8.20]],
        held_vessel: "NSF-HOTEL-PAN-FULL-4IN",
      },
    ],
  },
};

export function getBlueprint(slug: ExemplarSlug): KitchenBlueprint {
  return KITCHEN_BLUEPRINTS[slug];
}
