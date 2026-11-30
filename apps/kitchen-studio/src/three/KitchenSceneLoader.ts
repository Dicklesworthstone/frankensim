import * as THREE from "three";
import {
  EQUIPMENT_CATALOG,
  getBlueprint,
  type BlueprintFixturePlacement,
  type ExemplarSlug,
  type KitchenBlueprint,
} from "../sim/KitchenSpecs.ts";
import { buildManifestForExemplar } from "../sim/PhysicsModel.ts";
import { blenderZUpToWebglYUp, type Scene3dManifest, type Vec3 } from "../sim/ReplaySchema.ts";
import { type KitchenMaterialPalette } from "./ProceduralMaterials.ts";

/**
 * Commercial Kitchen 3D Scene Builder & Manifest Loader.
 *
 * Constructs dimension-accurate commercial kitchen environments directly from
 * cited SI specifications (assets/kitchens/specs/*.tsv) and fs.kitchen.scene3d.v1
 * manifests using exact Blender Z-up -> WebGL Y-up coordinate mapping.
 */

export interface SceneAssetAdapter {
  /** Optional external scene pack resolver for pre-authored binary bundles. */
  readonly name: string;
  loadFixtureOverride?: (
    fixtureId: string,
    archetypeId: string,
    manifest: Scene3dManifest,
  ) => Promise<THREE.Object3D | null>;
}

export interface FixtureRuntimeRig {
  readonly fixture_id: string;
  readonly archetype_id: string;
  readonly display_name: string;
  readonly category: string;
  readonly source_citation: string;
  readonly placement: BlueprintFixturePlacement;
  readonly extents_m: Vec3;
  readonly rootGroup: THREE.Group;
  readonly baseLocalPos: THREE.Vector3;
  readonly doorPivot: THREE.Group | null;
  readonly doorHingeAxis: "x" | "y" | "z";
  readonly doorSign: number;
  readonly fryBasketGroup: THREE.Group | null;
  readonly slicerCarriage: THREE.Group | null;
  readonly liquidMesh: THREE.Mesh | null;
  readonly foamMesh: THREE.Mesh | null;
  readonly doughMesh: THREE.Mesh | null;
  readonly flameRings: readonly THREE.Mesh[];
  readonly inductionRing: THREE.Mesh | null;
  readonly crustMesh: THREE.Mesh | null;
  readonly oilSurfaceMesh: THREE.Mesh | null;
  readonly thermalTargets: readonly THREE.Mesh[];
  readonly originalMaterials: ReadonlyMap<THREE.Mesh, THREE.Material>;
}

export interface LoadedKitchenScene {
  readonly exemplar: ExemplarSlug;
  readonly blueprint: KitchenBlueprint;
  readonly manifest: Scene3dManifest;
  readonly rootGroup: THREE.Group;
  readonly fixtures: ReadonlyMap<string, FixtureRuntimeRig>;
  readonly selectableMeshes: readonly THREE.Object3D[];
  readonly ownedMaterials: readonly THREE.Material[];
  readonly ownedGeometries: readonly THREE.BufferGeometry[];
  /** Convert Blender Z-up kitchen coordinates [m] into world-space Three.js Vector3. */
  zUpToWorld(v: Vec3): THREE.Vector3;
  dispose(): void;
}

export function buildKitchenScene(
  exemplar: ExemplarSlug,
  palette: KitchenMaterialPalette,
  customManifest?: Scene3dManifest,
): LoadedKitchenScene {
  const blueprint = getBlueprint(exemplar);
  const manifest = customManifest ?? buildManifestForExemplar(exemplar);
  const room = blueprint.spec;

  const rootGroup = new THREE.Group();
  rootGroup.name = `KITCHEN_ROOT_${exemplar}`;
  // Center room around world origin while preserving exact (x, z, -y) Blender->WebGL transform
  rootGroup.position.set(-room.width_m * 0.5, 0, room.depth_m * 0.5);

  const ownedMaterials: THREE.Material[] = [];
  const ownedGeometries: THREE.BufferGeometry[] = [];
  const selectableMeshes: THREE.Object3D[] = [];
  const fixtures = new Map<string, FixtureRuntimeRig>();

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    ownedGeometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    ownedMaterials.push(m);
    return m;
  };

  // --- Room Architectural Shell (Quarry tile floor, back + side subway walls, cutaway curbs, ductwork) ---
  const floorGeo = trackGeo(new THREE.BoxGeometry(room.width_m, 0.06, room.depth_m));
  const floorMesh = new THREE.Mesh(floorGeo, palette.quarryFloor);
  floorMesh.position.set(room.width_m * 0.5, -0.03, -room.depth_m * 0.5);
  floorMesh.receiveShadow = true;
  floorMesh.name = "ROOM_FLOOR_QUARRY";
  rootGroup.add(floorMesh);

  // Back wall at y_m = 0 (Z_gl = 0) behind the hot cookline
  const wallThickness = 0.12;
  const backWallGeo = trackGeo(new THREE.BoxGeometry(room.width_m + wallThickness * 2, room.ceiling_height_m, wallThickness));
  const backWall = new THREE.Mesh(backWallGeo, palette.subwayWall);
  backWall.position.set(room.width_m * 0.5, room.ceiling_height_m * 0.5, wallThickness * 0.5);
  backWall.receiveShadow = true;
  rootGroup.add(backWall);

  // Stainless fire-rated back wall cladding behind hot cookline (NFPA 96)
  const [hx0, , hx1] = blueprint.hood_zone_m;
  const splashW = Math.max(1.2, hx1 - hx0 + 0.4);
  const splashGeo = trackGeo(new THREE.BoxGeometry(splashW, room.hood_bottom_clearance_m, 0.015));
  const splashWall = new THREE.Mesh(splashGeo, palette.stainless304);
  splashWall.position.set((hx0 + hx1) * 0.5, room.hood_bottom_clearance_m * 0.5, -0.01);
  splashWall.receiveShadow = true;
  rootGroup.add(splashWall);

  // Right architectural wall at x_m = room.width_m (keeps camera view from -X/-Z unobstructed)
  const rightWallGeo = trackGeo(new THREE.BoxGeometry(wallThickness, room.ceiling_height_m, room.depth_m));
  const rightWall = new THREE.Mesh(rightWallGeo, palette.subwayWall);
  rightWall.position.set(room.width_m + wallThickness * 0.5, room.ceiling_height_m * 0.5, -room.depth_m * 0.5);
  rightWall.receiveShadow = true;
  rootGroup.add(rightWall);

  // Low stainless sanitation cove curbs along cutaway perimeter edges
  const curbH = 0.14;
  const leftCurbGeo = trackGeo(new THREE.BoxGeometry(0.06, curbH, room.depth_m));
  const leftCurb = new THREE.Mesh(leftCurbGeo, palette.stainlessDark);
  leftCurb.position.set(-0.03, curbH * 0.5, -room.depth_m * 0.5);
  rootGroup.add(leftCurb);

  const frontCurbGeo = trackGeo(new THREE.BoxGeometry(room.width_m, curbH, 0.06));
  const frontCurb = new THREE.Mesh(frontCurbGeo, palette.stainlessDark);
  frontCurb.position.set(room.width_m * 0.5, curbH * 0.5, -room.depth_m - 0.03);
  rootGroup.add(frontCurb);

  // Anti-fatigue rubber mat along primary hot cookline aisle
  const matW = Math.min(room.width_m * 0.72, hx1 - hx0 + 0.2);
  const matGeo = trackGeo(new THREE.BoxGeometry(matW, 0.016, 0.78));
  const matMesh = new THREE.Mesh(matGeo, palette.rubberMat);
  matMesh.position.set((hx0 + hx1) * 0.5, 0.008, -(blueprint.hot_zone_center_m[1] + 0.92));
  matMesh.receiveShadow = true;
  rootGroup.add(matMesh);

  // Ceiling structural beam + exhaust duct riser (visual depth without blocking top-down orbit)
  const riserGeo = trackGeo(new THREE.BoxGeometry(0.46, Math.max(0.4, room.ceiling_height_m - room.hood_bottom_clearance_m - 0.55), 0.36));
  const riserMesh = new THREE.Mesh(riserGeo, palette.stainlessDark);
  riserMesh.position.set(
    (hx0 + hx1) * 0.5,
    room.hood_bottom_clearance_m + 0.58 + (room.ceiling_height_m - room.hood_bottom_clearance_m - 0.55) * 0.5,
    -(blueprint.hood_zone_m[1] + 0.55),
  );
  rootGroup.add(riserMesh);

  // --- Build Each Dimension-Accurate Commercial Fixture ---
  for (const placement of blueprint.fixtures) {
    const spec = EQUIPMENT_CATALOG[placement.archetype_id];
    if (!spec) {
      continue;
    }
    const rig = buildFixtureMesh(placement, spec, palette, trackGeo, trackMat);
    rootGroup.add(rig.rootGroup);
    fixtures.set(placement.fixture_id, rig);
    selectableMeshes.push(rig.rootGroup);
  }

  return {
    exemplar,
    blueprint,
    manifest,
    rootGroup,
    fixtures,
    selectableMeshes,
    ownedMaterials,
    ownedGeometries,
    zUpToWorld(v: Vec3): THREE.Vector3 {
      const [gx, gy, gz] = blenderZUpToWebglYUp(v);
      return new THREE.Vector3(gx - room.width_m * 0.5, gy, gz + room.depth_m * 0.5);
    },
    dispose(): void {
      for (const m of ownedMaterials) {
        m.dispose();
      }
      for (const g of ownedGeometries) {
        g.dispose();
      }
    },
  };
}

function buildFixtureMesh(
  placement: BlueprintFixturePlacement,
  spec: {
    readonly archetype_id: string;
    readonly category: string;
    readonly display_name: string;
    readonly width_m: number;
    readonly depth_m: number;
    readonly height_m: number;
    readonly work_surface_m: number;
    readonly door_swing_deg: number;
    readonly source_citation: string;
  },
  palette: KitchenMaterialPalette,
  trackGeo: <T extends THREE.BufferGeometry>(g: T) => T,
  trackMat: <T extends THREE.Material>(m: T) => T,
): FixtureRuntimeRig {
  const w = spec.width_m;
  const d = spec.depth_m;
  const h = spec.height_m;

  const group = new THREE.Group();
  group.name = `FIXTURE_${placement.fixture_id}`;
  group.userData = {
    selectableKind: "fixture",
    fixtureId: placement.fixture_id,
    archetypeId: placement.archetype_id,
    displayName: spec.display_name,
  };

  // Fixture local origin sits at corner (x_m, y_m, z_m) in Z-up -> (x_m, z_m, -y_m) in Y-up.
  // Interior local geometry extends in +X [0..w], +Y [0..h], -Z [0..-d].
  const [gx, gy, gz] = blenderZUpToWebglYUp([placement.x_m, placement.y_m, placement.z_m]);
  group.position.set(gx, gy, gz);
  group.rotation.y = placement.yaw_rad;
  const baseLocalPos = group.position.clone();

  const thermalTargets: THREE.Mesh[] = [];
  const originalMaterials = new Map<THREE.Mesh, THREE.Material>();
  const flameRings: THREE.Mesh[] = [];

  let doorPivot: THREE.Group | null = null;
  let doorHingeAxis: "x" | "y" | "z" = "y";
  let doorSign = 1;
  let fryBasketGroup: THREE.Group | null = null;
  let slicerCarriage: THREE.Group | null = null;
  let liquidMesh: THREE.Mesh | null = null;
  let foamMesh: THREE.Mesh | null = null;
  let doughMesh: THREE.Mesh | null = null;
  let inductionRing: THREE.Mesh | null = null;
  let crustMesh: THREE.Mesh | null = null;
  let oilSurfaceMesh: THREE.Mesh | null = null;

  const registerMesh = (mesh: THREE.Mesh, isThermal = true): THREE.Mesh => {
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData = {
      selectableKind: "fixture",
      fixtureId: placement.fixture_id,
    };
    if (isThermal) {
      thermalTargets.push(mesh);
      originalMaterials.set(mesh, mesh.material as THREE.Material);
    }
    return mesh;
  };

  const addLegs = (legHeight: number): void => {
    const legGeo = trackGeo(new THREE.CylinderGeometry(0.022, 0.022, legHeight, 10));
    const offsets: readonly [number, number][] = [
      [0.06, -0.06],
      [w - 0.06, -0.06],
      [0.06, -(d - 0.06)],
      [w - 0.06, -(d - 0.06)],
    ];
    for (const [lx, lz] of offsets) {
      const leg = registerMesh(new THREE.Mesh(legGeo, palette.stainlessDark), false);
      leg.position.set(lx, legHeight * 0.5, lz);
      group.add(leg);
    }
  };

  const id = placement.archetype_id;

  if (id.includes("HOOD")) {
    // Type I Canopy Exhaust Hood with angled baffle filter bank & warm LED strip
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, h, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainless304), true);
    body.position.set(w * 0.5, h * 0.5, -d * 0.5);
    group.add(body);

    const baffleMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x9aa4b0, metalness: 0.85, roughness: 0.3 }),
    );
    const baffleCount = Math.max(3, Math.floor(w / 0.48));
    const bWidth = (w - 0.16) / baffleCount - 0.02;
    const baffleGeo = trackGeo(new THREE.BoxGeometry(bWidth, 0.38, 0.03));
    for (let i = 0; i < baffleCount; i += 1) {
      const b = registerMesh(new THREE.Mesh(baffleGeo, baffleMat), false);
      b.position.set(0.08 + (i + 0.5) * ((w - 0.16) / baffleCount), 0.24, -0.24);
      b.rotation.x = -0.58;
      group.add(b);
    }

    const ledMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xfff3d8,
        emissive: new THREE.Color(0xffdfa6),
        emissiveIntensity: 1.6,
        roughness: 0.2,
      }),
    );
    const ledGeo = trackGeo(new THREE.BoxGeometry(w * 0.78, 0.025, 0.06));
    const led = registerMesh(new THREE.Mesh(ledGeo, ledMat), false);
    led.position.set(w * 0.5, 0.02, -d * 0.72);
    group.add(led);
  } else if (id.includes("WALKIN")) {
    // Modular Insulated Walk-In Cooler with hinged swinging door + stainless kickplate
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, h, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.walkinPanel), true);
    body.position.set(w * 0.5, h * 0.5, -d * 0.5);
    group.add(body);

    // Recessed cold interior strip visible when door swings open
    const coldInteriorMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xbde4ff,
        emissive: new THREE.Color(0x4a9bd8),
        emissiveIntensity: 0.45,
        roughness: 0.35,
      }),
    );
    const openingGeo = trackGeo(new THREE.BoxGeometry(0.914, 1.981, 0.04));
    const opening = registerMesh(new THREE.Mesh(openingGeo, coldInteriorMat), true);
    opening.position.set(w * 0.5, 1.0, -d + 0.01);
    group.add(opening);

    // Articulated WalkInDoor leaf hinged on left jamb
    doorPivot = new THREE.Group();
    doorPivot.name = `${placement.fixture_id}_WalkInDoor`;
    doorPivot.position.set(w * 0.5 - 0.457, 0, -d - 0.01);
    doorHingeAxis = "y";
    doorSign = -1;

    const leafGeo = trackGeo(new THREE.BoxGeometry(0.914, 1.981, 0.085));
    const leaf = registerMesh(new THREE.Mesh(leafGeo, palette.stainlessDoor), true);
    leaf.position.set(0.457, 0.995, -0.04);
    doorPivot.add(leaf);

    const handleGeo = trackGeo(new THREE.BoxGeometry(0.05, 0.24, 0.05));
    const handle = registerMesh(new THREE.Mesh(handleGeo, palette.stainlessDark), false);
    handle.position.set(0.82, 1.04, -0.095);
    doorPivot.add(handle);
    group.add(doorPivot);
  } else if (id.includes("FRYER")) {
    // Twin-Vat Commercial Fryer with oil vats, frying oil surface, articulated fry baskets, and cabinet door
    addLegs(0.15);
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, 0.76, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainless304), true);
    body.position.set(w * 0.5, 0.15 + 0.38, -d * 0.5);
    group.add(body);

    const flueGeo = trackGeo(new THREE.BoxGeometry(w, 0.23, 0.14));
    const flue = registerMesh(new THREE.Mesh(flueGeo, palette.stainlessDark), true);
    flue.position.set(w * 0.5, 0.91 + 0.115, -0.07);
    group.add(flue);

    // Oil vat surface
    const oilMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xd4a428,
        emissive: new THREE.Color(0x523208),
        emissiveIntensity: 0.35,
        metalness: 0.15,
        roughness: 0.18,
      }),
    );
    const oilGeo = trackGeo(new THREE.BoxGeometry(w - 0.08, 0.025, d * 0.54));
    oilSurfaceMesh = registerMesh(new THREE.Mesh(oilGeo, oilMat), true);
    oilSurfaceMesh.position.set(w * 0.5, 0.905, -d * 0.45);
    group.add(oilSurfaceMesh);

    // Articulated Twin Fry Basket lift assembly
    fryBasketGroup = new THREE.Group();
    fryBasketGroup.name = `${placement.fixture_id}_FryBasketLift`;
    fryBasketGroup.position.set(w * 0.5, 0.90, -d * 0.46);
    const basketGeo = trackGeo(new THREE.BoxGeometry(0.165, 0.14, 0.32));
    const wireMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xcfd6de, metalness: 0.85, roughness: 0.32, wireframe: false }),
    );
    const bLeft = registerMesh(new THREE.Mesh(basketGeo, wireMat), true);
    bLeft.position.set(-0.18, 0.02, 0);
    const bRight = registerMesh(new THREE.Mesh(basketGeo, wireMat), true);
    bRight.position.set(0.18, 0.02, 0);
    const handleGeo = trackGeo(new THREE.CylinderGeometry(0.012, 0.012, 0.26, 8));
    const hLeft = registerMesh(new THREE.Mesh(handleGeo, palette.rubberMat), false);
    hLeft.rotation.x = Math.PI * 0.42;
    hLeft.position.set(-0.18, 0.11, -0.22);
    const hRight = registerMesh(new THREE.Mesh(handleGeo, palette.rubberMat), false);
    hRight.rotation.x = Math.PI * 0.42;
    hRight.position.set(0.18, 0.11, -0.22);
    fryBasketGroup.add(bLeft, bRight, hLeft, hRight);
    group.add(fryBasketGroup);
  } else if (id.includes("RANGE") || id.includes("EURO-ISLAND")) {
    // Heavy-Duty Commercial Gas Range or 3.0 m Euro Island Suite with glowing gas burner rings & oven door
    addLegs(0.14);
    const bodyH = 0.77;
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, bodyH, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainless304), true);
    body.position.set(w * 0.5, 0.14 + bodyH * 0.5, -d * 0.5);
    group.add(body);

    if (!id.includes("EURO-ISLAND")) {
      const riserGeo = trackGeo(new THREE.BoxGeometry(w, 0.54, 0.08));
      const riser = registerMesh(new THREE.Mesh(riserGeo, palette.stainlessDark), false);
      riser.position.set(w * 0.5, 0.914 + 0.27, -0.04);
      group.add(riser);
    }

    // Cast-iron grates & active blue-orange gas flame rings
    const cols = id.includes("EURO-ISLAND") ? 5 : 3;
    const rows = 2;
    const grateGeo = trackGeo(new THREE.BoxGeometry((w - 0.12) / cols - 0.02, 0.024, (d - 0.16) / rows - 0.03));
    const flameGeo = trackGeo(new THREE.TorusGeometry(0.068, 0.012, 8, 20));
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const bx = 0.06 + (c + 0.5) * ((w - 0.12) / cols);
        const bz = -(0.08 + (r + 0.5) * ((d - 0.16) / rows));
        const grate = registerMesh(new THREE.Mesh(grateGeo, palette.castIron), true);
        grate.position.set(bx, 0.922, bz);
        group.add(grate);

        const flameMat = trackMat(
          new THREE.MeshStandardMaterial({
            color: 0x3ba4ff,
            emissive: new THREE.Color(0x2d8cff),
            emissiveIntensity: 2.2,
            roughness: 0.1,
          }),
        );
        const ring = registerMesh(new THREE.Mesh(flameGeo, flameMat), false);
        ring.rotation.x = Math.PI * 0.5;
        ring.position.set(bx, 0.935, bz);
        flameRings.push(ring);
        group.add(ring);
      }
    }

    // Hinged drop-down oven door
    doorPivot = new THREE.Group();
    doorPivot.name = `${placement.fixture_id}_OvenDoor`;
    doorPivot.position.set(w * 0.5, 0.22, -d - 0.01);
    doorHingeAxis = "x";
    doorSign = -1;
    const oDoorGeo = trackGeo(new THREE.BoxGeometry(Math.min(w * 0.72, 0.76), 0.52, 0.045));
    const oDoor = registerMesh(new THREE.Mesh(oDoorGeo, palette.stainlessDoor), true);
    oDoor.position.set(0, 0.26, -0.02);
    doorPivot.add(oDoor);
    group.add(doorPivot);

    // Optional boiling 24-qt Stockpot with liquid surface + Bikerman foam column
    if (placement.feature_tag === "stockpot_foam") {
      const potGeo = trackGeo(new THREE.CylinderGeometry(0.165, 0.165, 0.31, 20, 1, true));
      const pot = registerMesh(new THREE.Mesh(potGeo, palette.stainlessDoor), true);
      pot.position.set(w * 0.28, 0.93 + 0.155, -d * 0.34);
      group.add(pot);

      const liqMat = trackMat(
        new THREE.MeshStandardMaterial({ color: 0xb67c32, roughness: 0.25, metalness: 0.05 }),
      );
      const liqGeo = trackGeo(new THREE.CylinderGeometry(0.154, 0.154, 0.02, 18));
      liquidMesh = registerMesh(new THREE.Mesh(liqGeo, liqMat), true);
      liquidMesh.position.set(w * 0.28, 1.12, -d * 0.34);
      group.add(liquidMesh);

      const foamMat = trackMat(
        new THREE.MeshStandardMaterial({ color: 0xf6efe1, roughness: 0.85, metalness: 0.0 }),
      );
      const foamGeo = trackGeo(new THREE.CylinderGeometry(0.152, 0.156, 0.05, 18));
      foamMesh = registerMesh(new THREE.Mesh(foamGeo, foamMat), false);
      foamMesh.position.set(w * 0.28, 1.15, -d * 0.34);
      group.add(foamMesh);
    }
  } else if (id.includes("GRIDDLE") || id.includes("CHARBROILER")) {
    // Heavy-Duty Griddle / Clamshell Platen / Radiant Charbroiler with seared protein crust
    addLegs(0.14);
    const baseGeo = trackGeo(new THREE.BoxGeometry(w, 0.72, d));
    const base = registerMesh(new THREE.Mesh(baseGeo, palette.stainless304), true);
    base.position.set(w * 0.5, 0.14 + 0.36, -d * 0.5);
    group.add(base);

    const plateMat = id.includes("CHARBROILER") ? palette.castIron : palette.griddleSteel;
    const plateGeo = trackGeo(new THREE.BoxGeometry(w - 0.05, 0.032, d - 0.1));
    const plate = registerMesh(new THREE.Mesh(plateGeo, plateMat), true);
    plate.position.set(w * 0.5, 0.88, -d * 0.5);
    group.add(plate);

    // Searing protein patty/steak whose Maillard crust browns dynamically with physics
    const crustMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xc29e74, roughness: 0.65 }));
    const crustGeo = trackGeo(new THREE.CylinderGeometry(0.085, 0.09, 0.026, 16));
    crustMesh = registerMesh(new THREE.Mesh(crustGeo, crustMat), true);
    crustMesh.position.set(w * 0.36, 0.91, -d * 0.48);
    group.add(crustMesh);

    if (id.includes("CLAMSHELL")) {
      doorPivot = new THREE.Group();
      doorPivot.name = `${placement.fixture_id}_ClamshellPlaten`;
      doorPivot.position.set(w * 0.5, 0.95, -0.14);
      doorHingeAxis = "x";
      doorSign = 1;
      const platenGeo = trackGeo(new THREE.BoxGeometry(w * 0.78, 0.08, d * 0.68));
      const platen = registerMesh(new THREE.Mesh(platenGeo, palette.stainlessDoor), true);
      platen.position.set(0, 0.04, -d * 0.34);
      doorPivot.add(platen);
      group.add(doorPivot);
    }
  } else if (id.includes("COMBI") || id.includes("REACHIN") || id.includes("BLAST")) {
    // Full-Height Insulated / Glass-Door Cabinet (Combi Oven, Reach-In Cooler, Blast Chiller)
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, h, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainless304), true);
    body.position.set(w * 0.5, h * 0.5, -d * 0.5);
    group.add(body);

    // Articulated side-hinged cabinet door
    doorPivot = new THREE.Group();
    doorPivot.name = `${placement.fixture_id}_${id.includes("COMBI") ? "CombiDoor" : "ReachInDoor"}`;
    doorPivot.position.set(0.03, 0, -d - 0.01);
    doorHingeAxis = "y";
    doorSign = -1;

    const dLeafGeo = trackGeo(new THREE.BoxGeometry(w - 0.06, h * 0.78, 0.05));
    const dLeafMat = id.includes("COMBI") ? palette.glassOven : palette.stainlessDoor;
    const dLeaf = registerMesh(new THREE.Mesh(dLeafGeo, dLeafMat), true);
    dLeaf.position.set((w - 0.06) * 0.5, h * 0.52, -0.025);
    doorPivot.add(dLeaf);
    group.add(doorPivot);
  } else if (id.includes("INDUCTION")) {
    // 3.5 kW Countertop Induction Hob with glowing eddy-current coil ring
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, h, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainlessDark), true);
    body.position.set(w * 0.5, h * 0.5, -d * 0.5);
    group.add(body);

    const coilMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xff6229,
        emissive: new THREE.Color(0xff4a1a),
        emissiveIntensity: 1.5,
        roughness: 0.25,
      }),
    );
    const coilGeo = trackGeo(new THREE.TorusGeometry(0.115, 0.012, 10, 28));
    inductionRing = registerMesh(new THREE.Mesh(coilGeo, coilMat), true);
    inductionRing.rotation.x = Math.PI * 0.5;
    inductionRing.position.set(w * 0.5, h + 0.008, -d * 0.5);
    group.add(inductionRing);
  } else if (id.includes("KETTLE") || id.includes("TILT")) {
    // 60-gal Hemispherical Jacketed Kettle / 40-gal Tilting Braising Pan
    const pedGeo = trackGeo(new THREE.BoxGeometry(w * 0.85, 0.34, d * 0.78));
    const ped = registerMesh(new THREE.Mesh(pedGeo, palette.stainlessDark), false);
    ped.position.set(w * 0.5, 0.17, -d * 0.5);
    group.add(ped);

    const bowlGeo = id.includes("KETTLE")
      ? trackGeo(new THREE.CylinderGeometry(w * 0.42, w * 0.36, 0.62, 24))
      : trackGeo(new THREE.BoxGeometry(w * 0.92, 0.44, d * 0.82));
    const bowl = registerMesh(new THREE.Mesh(bowlGeo, palette.stainless304), true);
    bowl.position.set(w * 0.5, 0.64, -d * 0.5);
    group.add(bowl);

    if (placement.feature_tag === "stockpot_foam") {
      const liqMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xb8762c, roughness: 0.22 }));
      const liqGeo = trackGeo(new THREE.CylinderGeometry(w * 0.36, w * 0.36, 0.03, 20));
      liquidMesh = registerMesh(new THREE.Mesh(liqGeo, liqMat), true);
      liquidMesh.position.set(w * 0.5, 0.88, -d * 0.5);
      group.add(liquidMesh);

      const foamMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xf7f1e3, roughness: 0.88 }));
      const foamGeo = trackGeo(new THREE.CylinderGeometry(w * 0.35, w * 0.36, 0.06, 20));
      foamMesh = registerMesh(new THREE.Mesh(foamGeo, foamMat), false);
      foamMesh.position.set(w * 0.5, 0.92, -d * 0.5);
      group.add(foamMesh);
    }
  } else if (id.includes("SPEED-RACK")) {
    // 20-Tier End-Load Mobile Aluminum Sheet-Pan Speed Rack (20.5" x 26" x 69")
    const postGeo = trackGeo(new THREE.BoxGeometry(0.032, h - 0.12, 0.032));
    const corners: readonly [number, number][] = [
      [0.02, -0.02],
      [w - 0.02, -0.02],
      [0.02, -(d - 0.02)],
      [w - 0.02, -(d - 0.02)],
    ];
    for (const [cx, cz] of corners) {
      const post = registerMesh(new THREE.Mesh(postGeo, palette.aluminumSheet), true);
      post.position.set(cx, 0.12 + (h - 0.12) * 0.5, cz);
      group.add(post);
    }
    const panGeo = trackGeo(new THREE.BoxGeometry(w - 0.06, 0.018, d - 0.04));
    for (let tier = 0; tier < 8; tier += 1) {
      const pan = registerMesh(new THREE.Mesh(panGeo, palette.aluminumSheet), false);
      pan.position.set(w * 0.5, 0.24 + tier * 0.18, -d * 0.5);
      group.add(pan);
    }
  } else if (id.includes("HEAT-LAMP-PASS")) {
    // 60 in Heated Expo Pass with overhead amber IR strip warmer
    addLegs(0.86);
    const deckGeo = trackGeo(new THREE.BoxGeometry(w, 0.05, d));
    const deck = registerMesh(new THREE.Mesh(deckGeo, palette.stainless304), true);
    deck.position.set(w * 0.5, 0.89, -d * 0.5);
    group.add(deck);

    const lampMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffa04a,
        emissive: new THREE.Color(0xff6b22),
        emissiveIntensity: 1.8,
        roughness: 0.2,
      }),
    );
    const lampGeo = trackGeo(new THREE.BoxGeometry(w * 0.9, 0.07, 0.14));
    const lamp = registerMesh(new THREE.Mesh(lampGeo, lampMat), true);
    lamp.position.set(w * 0.5, 1.42, -d * 0.5);
    group.add(lamp);
  } else {
    // Prep Tables, Refrigerated Makelines, 3-Compartment Sink, Door-Type Dishmachine
    addLegs(id.includes("SANDWICH") || id.includes("DISH") ? 0.12 : 0.86);
    const topY = id.includes("SANDWICH") || id.includes("DISH") ? h * 0.5 : 0.89;
    const topH = id.includes("SANDWICH") || id.includes("DISH") ? h - 0.12 : 0.05;
    const bodyGeo = trackGeo(new THREE.BoxGeometry(w, topH, d));
    const body = registerMesh(new THREE.Mesh(bodyGeo, palette.stainless304), true);
    body.position.set(w * 0.5, topY, -d * 0.5);
    group.add(body);

    if (id.includes("PREP-TABLE") || id.includes("SANDWICH")) {
      const boardGeo = trackGeo(new THREE.BoxGeometry(w * 0.86, 0.022, 0.28));
      const board = registerMesh(new THREE.Mesh(boardGeo, palette.hdpeBoard), false);
      board.position.set(w * 0.5, 0.925, -d + 0.16);
      group.add(board);
    }

    if (id.includes("SANDWICH")) {
      // Articulated undercounter refrigerated makeline cabinet door (matches door_swing_deg: 115)
      doorPivot = new THREE.Group();
      doorPivot.name = `${placement.fixture_id}_ReachInDoor`;
      doorPivot.position.set(0.06, 0, -d - 0.01);
      doorHingeAxis = "y";
      doorSign = -1;
      const mLeafW = Math.min(w * 0.44, 0.68);
      const mLeafH = 0.66;
      const mLeafGeo = trackGeo(new THREE.BoxGeometry(mLeafW, mLeafH, 0.04));
      const mLeaf = registerMesh(new THREE.Mesh(mLeafGeo, palette.stainlessDoor), true);
      mLeaf.position.set(mLeafW * 0.5, 0.14 + mLeafH * 0.5, -0.02);
      doorPivot.add(mLeaf);
      group.add(doorPivot);
    }

    // Optional reciprocating rotary deli slicer carriage
    if (placement.feature_tag === "rotary_slicer") {
      const baseSlicerGeo = trackGeo(new THREE.BoxGeometry(0.42, 0.08, 0.34));
      const baseSlicer = registerMesh(new THREE.Mesh(baseSlicerGeo, palette.stainlessDark), false);
      baseSlicer.position.set(w * 0.72, 0.954, -d * 0.42);
      group.add(baseSlicer);

      const bladeGeo = trackGeo(new THREE.CylinderGeometry(0.14, 0.14, 0.012, 20));
      const blade = registerMesh(new THREE.Mesh(bladeGeo, palette.stainlessDoor), false);
      blade.rotation.z = Math.PI * 0.35;
      blade.position.set(w * 0.72, 1.07, -d * 0.42);
      group.add(blade);

      slicerCarriage = new THREE.Group();
      slicerCarriage.name = `${placement.fixture_id}_RotarySlicerCarriage`;
      slicerCarriage.position.set(w * 0.72, 1.04, -d * 0.55);
      const trayGeo = trackGeo(new THREE.BoxGeometry(0.18, 0.12, 0.16));
      const tray = registerMesh(new THREE.Mesh(trayGeo, palette.aluminumSheet), false);
      slicerCarriage.add(tray);
      group.add(slicerCarriage);
    }

    // Optional proofing artisan dough loaf scaling with volumetric fermentation
    if (placement.feature_tag === "dough_station") {
      const doughMat = trackMat(
        new THREE.MeshStandardMaterial({ color: 0xebd7b2, roughness: 0.9, metalness: 0.0 }),
      );
      const doughGeo = trackGeo(new THREE.SphereGeometry(0.11, 18, 14));
      doughMesh = registerMesh(new THREE.Mesh(doughGeo, doughMat), true);
      doughMesh.scale.set(1.25, 0.65, 1.0);
      doughMesh.position.set(w * 0.35, 0.97, -d * 0.48);
      group.add(doughMesh);
    }
  }

  return {
    fixture_id: placement.fixture_id,
    archetype_id: placement.archetype_id,
    display_name: spec.display_name,
    category: spec.category,
    source_citation: spec.source_citation,
    placement,
    extents_m: [w, d, h],
    rootGroup: group,
    baseLocalPos,
    doorPivot,
    doorHingeAxis,
    doorSign,
    fryBasketGroup,
    slicerCarriage,
    liquidMesh,
    foamMesh,
    doughMesh,
    flameRings,
    inductionRing,
    crustMesh,
    oilSurfaceMesh,
    thermalTargets,
    originalMaterials,
  };
}
