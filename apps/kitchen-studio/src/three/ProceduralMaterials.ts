import * as THREE from "three";
import { createLcg, hashString32 } from "../sim/TickScheduler.ts";

/**
 * Deterministic procedural PBR material library and calibrated Thermal IR colormap.
 *
 * Mode P Law 7: Procedural materials with explicit SRGBColorSpace on albedo maps,
 * seeded deterministic micro-variation (LCG only), and tracked disposal.
 */

export interface ThermalRgb {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

/**
 * Calibrated 6-stop perceptual Inferno ramp from 20°C (cool kitchen ambient) to
 * 350°C (radiant broiler / hot griddle platen). Guaranteed monotonic luminance.
 */
const INFERNO_STOPS: readonly { readonly t: number; readonly r: number; readonly g: number; readonly b: number }[] = [
  { t: 0.0, r: 11 / 255, g: 7 / 255, b: 38 / 255 },
  { t: 0.2, r: 72 / 255, g: 21 / 255, b: 104 / 255 },
  { t: 0.42, r: 152 / 255, g: 39 / 255, b: 103 / 255 },
  { t: 0.66, r: 221 / 255, g: 81 / 255, b: 58 / 255 },
  { t: 0.85, r: 252 / 255, g: 165 / 255, b: 10 / 255 },
  { t: 1.0, r: 252 / 255, g: 255 / 255, b: 164 / 255 },
];

export const THERMAL_MIN_C = 20.0;
export const THERMAL_MAX_C = 350.0;

/**
 * Map a physical surface temperature [°C] onto the calibrated [20°C, 350°C]
 * Inferno false-color ramp in linear RGB [0, 1].
 */
export function thermalColorFromCelsius(
  tempC: number,
  minC: number = THERMAL_MIN_C,
  maxC: number = THERMAL_MAX_C,
): ThermalRgb {
  const span = Math.max(1e-6, maxC - minC);
  const clamped = Number.isFinite(tempC) ? Math.max(0, Math.min(1, (tempC - minC) / span)) : 0;

  for (let i = 0; i < INFERNO_STOPS.length - 1; i += 1) {
    const a = INFERNO_STOPS[i]!;
    const b = INFERNO_STOPS[i + 1]!;
    if (clamped >= a.t && clamped <= b.t) {
      const u = (clamped - a.t) / Math.max(1e-9, b.t - a.t);
      return {
        r: a.r + (b.r - a.r) * u,
        g: a.g + (b.g - a.g) * u,
        b: a.b + (b.b - a.b) * u,
      };
    }
  }
  const last = INFERNO_STOPS[INFERNO_STOPS.length - 1]!;
  return { r: last.r, g: last.g, b: last.b };
}

/** Perceptual relative luminance (Rec. 709) used to audit ramp monotonicity. */
export function relativeLuminance(rgb: ThermalRgb): number {
  return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

/** Map Maillard surface browning progress in [0, 1] to realistic seared crust RGB. */
export function maillardCrustColor(progress: number): THREE.Color {
  const p = Math.max(0, Math.min(1, progress));
  // Raw/pale tan -> golden amber -> deep roasted mahogany
  const r = 0.82 - 0.44 * p * p;
  const g = 0.68 - 0.47 * p;
  const b = 0.50 - 0.40 * Math.sqrt(p);
  return new THREE.Color(r, g, b);
}

/** Map frying oil Total Polar Materials (TPM %) [3% fresh -> 24% degraded] to realistic oil tint. */
export function fryingOilColor(tpmPct: number): THREE.Color {
  const u = Math.max(0, Math.min(1, (tpmPct - 3.0) / 21.0));
  const r = 0.86 - 0.46 * u;
  const g = 0.69 - 0.50 * u;
  const b = 0.19 - 0.14 * u;
  return new THREE.Color(r, g, b);
}

/** Build a deterministic DataTexture when offscreen HTML canvas is unavailable (e.g. headless unit tests). */
function makeProceduralDataTexture(
  width: number,
  height: number,
  seedTag: string,
  pixelFn: (x: number, y: number, w: number, h: number, noise: number) => [number, number, number, number],
  srgb: boolean,
  repeatX: number,
  repeatY: number,
): THREE.DataTexture {
  const prng = createLcg(hashString32(seedTag));
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = (y * width + x) * 4;
      const [r, g, b, a] = pixelFn(x, y, width, height, prng.nextUnit());
      data[idx] = Math.max(0, Math.min(255, Math.round(r)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
      data[idx + 3] = Math.max(0, Math.min(255, Math.round(a)));
    }
  }
  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

export interface KitchenMaterialPalette {
  readonly stainless304: THREE.MeshStandardMaterial;
  readonly stainlessDark: THREE.MeshStandardMaterial;
  readonly stainlessDoor: THREE.MeshStandardMaterial;
  readonly walkinPanel: THREE.MeshStandardMaterial;
  readonly quarryFloor: THREE.MeshStandardMaterial;
  readonly subwayWall: THREE.MeshStandardMaterial;
  readonly ceilingAcoustic: THREE.MeshStandardMaterial;
  readonly castIron: THREE.MeshStandardMaterial;
  readonly griddleSteel: THREE.MeshStandardMaterial;
  readonly hdpeBoard: THREE.MeshStandardMaterial;
  readonly aluminumSheet: THREE.MeshStandardMaterial;
  readonly rubberMat: THREE.MeshStandardMaterial;
  readonly glassOven: THREE.MeshPhysicalMaterial;
  readonly chefJacket: THREE.MeshStandardMaterial;
  readonly chefApron: THREE.MeshStandardMaterial;
  readonly chefPants: THREE.MeshStandardMaterial;
  readonly chefSkin: THREE.MeshStandardMaterial;
  readonly chefToque: THREE.MeshStandardMaterial;
  readonly textures: readonly THREE.Texture[];
  dispose(): void;
}

export function createKitchenMaterialPalette(): KitchenMaterialPalette {
  // 1. Directional brushed SS304 stainless grain
  const ssTex = makeProceduralDataTexture(
    128,
    128,
    "ss304-brushed-v1",
    (x, y, _w, _h, n) => {
      const streak = Math.sin(y * 0.85) * 6 + Math.sin(y * 3.1 + x * 0.04) * 3;
      const base = 186 + streak + (n - 0.5) * 14;
      return [base, base + 2, base + 5, 255];
    },
    true,
    2,
    2,
  );

  // 2. Commercial red-brown non-slip quarry tile floor (150 mm square grid with dark epoxy grout)
  const floorTex = makeProceduralDataTexture(
    128,
    128,
    "quarry-tile-floor-v1",
    (x, y, _w, _h, n) => {
      const tx = x % 32;
      const ty = y % 32;
      const isGrout = tx < 2 || ty < 2;
      if (isGrout) {
        const g = 52 + (n - 0.5) * 8;
        return [g, g - 2, g - 4, 255];
      }
      const tileId = Math.floor(x / 32) * 7 + Math.floor(y / 32) * 13;
      const shade = ((tileId * 29) % 13) - 6;
      return [
        118 + shade + (n - 0.5) * 10,
        74 + shade * 0.7 + (n - 0.5) * 8,
        62 + shade * 0.5 + (n - 0.5) * 8,
        255,
      ];
    },
    true,
    8,
    10,
  );

  // 3. Washable FRP / ceramic commercial subway wall tile
  const wallTex = makeProceduralDataTexture(
    128,
    128,
    "ceramic-subway-wall-v1",
    (x, y, _w, _h, n) => {
      const row = Math.floor(y / 16);
      const offsetX = (x + (row % 2) * 16) % 32;
      const offsetY = y % 16;
      const isGrout = offsetX < 2 || offsetY < 2;
      if (isGrout) {
        return [136, 140, 144, 255];
      }
      const v = 212 + (n - 0.5) * 6;
      return [v, v + 2, v + 4, 255];
    },
    true,
    6,
    3,
  );

  // 4. Seasoned cast iron micro-grain
  const ironTex = makeProceduralDataTexture(
    64,
    64,
    "seasoned-cast-iron-v1",
    (_x, _y, _w, _h, n) => {
      const v = 42 + (n - 0.5) * 18;
      return [v, v, v + 2, 255];
    },
    true,
    2,
    2,
  );

  // 5. Walk-in embossed galvanized aluminum/urethane insulated panel
  const walkinTex = makeProceduralDataTexture(
    64,
    64,
    "walkin-embossed-panel-v1",
    (x, y, _w, _h, n) => {
      const seam = x % 32 === 0 ? -24 : 0;
      const stipple = ((x ^ y) & 3) === 0 ? 5 : -2;
      const v = 198 + seam + stipple + (n - 0.5) * 8;
      return [v, v + 3, v + 6, 255];
    },
    true,
    4,
    2,
  );

  const textures: THREE.Texture[] = [ssTex, floorTex, wallTex, ironTex, walkinTex];

  const stainless304 = new THREE.MeshStandardMaterial({
    name: "MAT_SS304_BRUSHED",
    color: 0xd8dee6,
    map: ssTex,
    metalness: 0.78,
    roughness: 0.34,
  });

  const stainlessDark = new THREE.MeshStandardMaterial({
    name: "MAT_SS304_DARK",
    color: 0x7b8591,
    map: ssTex,
    metalness: 0.82,
    roughness: 0.42,
  });

  const stainlessDoor = new THREE.MeshStandardMaterial({
    name: "MAT_SS304_DOOR",
    color: 0xe2e7ee,
    map: ssTex,
    metalness: 0.84,
    roughness: 0.28,
  });

  const walkinPanel = new THREE.MeshStandardMaterial({
    name: "MAT_WALKIN_INSULATED",
    color: 0xd6dfe8,
    map: walkinTex,
    metalness: 0.45,
    roughness: 0.48,
  });

  const quarryFloor = new THREE.MeshStandardMaterial({
    name: "MAT_QUARRY_TILE",
    color: 0xffffff,
    map: floorTex,
    metalness: 0.05,
    roughness: 0.78,
  });

  const subwayWall = new THREE.MeshStandardMaterial({
    name: "MAT_CERAMIC_WALL",
    color: 0xe6eaee,
    map: wallTex,
    metalness: 0.04,
    roughness: 0.42,
  });

  const ceilingAcoustic = new THREE.MeshStandardMaterial({
    name: "MAT_CEILING_WASHABLE",
    color: 0xcbd2da,
    metalness: 0.02,
    roughness: 0.88,
  });

  const castIron = new THREE.MeshStandardMaterial({
    name: "MAT_CAST_IRON",
    color: 0x353940,
    map: ironTex,
    metalness: 0.62,
    roughness: 0.64,
  });

  const griddleSteel = new THREE.MeshStandardMaterial({
    name: "MAT_GRIDDLE_STEEL_1IN",
    color: 0x9aa2ac,
    map: ssTex,
    metalness: 0.86,
    roughness: 0.24,
  });

  const hdpeBoard = new THREE.MeshStandardMaterial({
    name: "MAT_HDPE_CUTTING_BOARD",
    color: 0xf0ede6,
    metalness: 0.0,
    roughness: 0.65,
  });

  const aluminumSheet = new THREE.MeshStandardMaterial({
    name: "MAT_ALUMINUM_SHEET",
    color: 0xc8d0d8,
    metalness: 0.74,
    roughness: 0.36,
  });

  const rubberMat = new THREE.MeshStandardMaterial({
    name: "MAT_ANTIFATIGUE_MAT",
    color: 0x22262b,
    metalness: 0.04,
    roughness: 0.92,
  });

  const glassOven = new THREE.MeshPhysicalMaterial({
    name: "MAT_OVEN_GLASS",
    color: 0x202730,
    metalness: 0.1,
    roughness: 0.12,
    transparent: true,
    opacity: 0.62,
    transmission: 0.18,
  });

  const chefJacket = new THREE.MeshStandardMaterial({
    name: "MAT_CHEF_JACKET",
    color: 0xf2f0eb,
    metalness: 0.0,
    roughness: 0.82,
  });

  const chefApron = new THREE.MeshStandardMaterial({
    name: "MAT_CHEF_APRON",
    color: 0x2a3340,
    metalness: 0.0,
    roughness: 0.86,
  });

  const chefPants = new THREE.MeshStandardMaterial({
    name: "MAT_CHEF_PANTS",
    color: 0x1c2026,
    metalness: 0.0,
    roughness: 0.88,
  });

  const chefSkin = new THREE.MeshStandardMaterial({
    name: "MAT_CHEF_SKIN",
    color: 0xd5a480,
    metalness: 0.0,
    roughness: 0.72,
  });

  const chefToque = new THREE.MeshStandardMaterial({
    name: "MAT_CHEF_TOQUE",
    color: 0xf7f5f0,
    metalness: 0.0,
    roughness: 0.85,
  });

  const materials: THREE.Material[] = [
    stainless304,
    stainlessDark,
    stainlessDoor,
    walkinPanel,
    quarryFloor,
    subwayWall,
    ceilingAcoustic,
    castIron,
    griddleSteel,
    hdpeBoard,
    aluminumSheet,
    rubberMat,
    glassOven,
    chefJacket,
    chefApron,
    chefPants,
    chefSkin,
    chefToque,
  ];

  return {
    stainless304,
    stainlessDark,
    stainlessDoor,
    walkinPanel,
    quarryFloor,
    subwayWall,
    ceilingAcoustic,
    castIron,
    griddleSteel,
    hdpeBoard,
    aluminumSheet,
    rubberMat,
    glassOven,
    chefJacket,
    chefApron,
    chefPants,
    chefSkin,
    chefToque,
    textures,
    dispose(): void {
      for (const m of materials) {
        m.dispose();
      }
      for (const t of textures) {
        t.dispose();
      }
    },
  };
}
