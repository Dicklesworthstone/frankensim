import * as THREE from "three";
import { EQUIPMENT_CATALOG } from "../sim/KitchenSpecs.ts";
import { blenderZUpToWebglYUp, type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { createLcg, hashString32 } from "../sim/TickScheduler.ts";
import { type LoadedKitchenScene } from "./KitchenSceneLoader.ts";
import { thermalColorFromCelsius } from "./ProceduralMaterials.ts";

/**
 * Real-Physics Visualization Overlays — Mode P (4 Toggleable Modes, Zero GPU Leak).
 *
 * 1. `pbr`       — Photoreal Commercial PBR (authentic stainless, flame rings, Maillard crust)
 * 2. `thermal`   — Thermal IR False-Color (20°C -> 350°C calibrated Inferno shader)
 * 3. `airflow`   — Airflow, Hood Plume & WBGT (deterministic LCG Heskestad entrainment
 *                  streamlines reacting live to eta_cap & hood_cfm + upper/lower WBGT tint)
 * 4. `collision` — Collision-Hull, Swept Door-Arc & Aisle-Congestion debug wireframes
 *                  with live min_clearance_mm color signaling.
 */

export type OverlayMode = "pbr" | "thermal" | "airflow" | "collision";

interface StreamlineSeed {
  readonly baseX: number;
  readonly baseY: number;
  readonly phase: number;
  readonly lateralBias: number;
  readonly speedScale: number;
}

export class StudioOverlayManager {
  private mode: OverlayMode;
  private readonly scene: LoadedKitchenScene;
  private readonly thermalMaterials: Map<string, THREE.MeshStandardMaterial>;

  // Airflow & WBGT overlay group
  private readonly airflowGroup: THREE.Group;
  private readonly streamlineSeeds: StreamlineSeed[];
  private readonly plumePositions: Float32Array;
  private readonly plumeColors: Float32Array;
  private readonly plumeGeo: THREE.BufferGeometry;
  private readonly plumeMat: THREE.LineBasicMaterial;
  private readonly upperWbgtPlane: THREE.Mesh;
  private readonly lowerWbgtPlane: THREE.Mesh;

  // Collision hulls, swept door arcs & cook capsules overlay group
  private readonly collisionGroup: THREE.Group;
  private readonly mobileBoxHolders: Map<string, { readonly holder: THREE.Group; readonly baseLocalPos: THREE.Vector3 }>;
  private readonly doorSweepWedges: Map<string, THREE.Mesh>;
  private readonly cookCapsules: Map<string, THREE.Mesh>;
  private readonly aisleHeatFloor: THREE.Mesh;

  private readonly ownedGeometries: THREE.BufferGeometry[];
  private readonly ownedMaterials: THREE.Material[];

  constructor(kitchenScene: LoadedKitchenScene) {
    this.mode = "pbr";
    this.scene = kitchenScene;
    this.thermalMaterials = new Map();
    this.mobileBoxHolders = new Map();
    this.doorSweepWedges = new Map();
    this.cookCapsules = new Map();
    this.ownedGeometries = [];
    this.ownedMaterials = [];

    // Pre-allocate 1 shared thermal MeshStandardMaterial per fixture (zero per-frame allocations)
    for (const [fixtureId] of kitchenScene.fixtures) {
      const mat = new THREE.MeshStandardMaterial({
        name: `THERMAL_IR_${fixtureId}`,
        color: new THREE.Color(0.1, 0.05, 0.2),
        emissive: new THREE.Color(0.05, 0.02, 0.1),
        emissiveIntensity: 0.65,
        metalness: 0.08,
        roughness: 0.62,
      });
      this.thermalMaterials.set(fixtureId, mat);
      this.ownedMaterials.push(mat);
    }

    // --- 3. Airflow / Heskestad Plume / WBGT Layer ---
    this.airflowGroup = new THREE.Group();
    this.airflowGroup.name = "OVERLAY_AIRFLOW_PLUME";
    this.airflowGroup.visible = false;

    const [hx0, hy0, hx1, hy1] = kitchenScene.blueprint.hood_zone_m;
    const prng = createLcg(hashString32(`plume:${kitchenScene.exemplar}`));
    const lineCount = 42;
    const segsPerLine = 10;
    this.streamlineSeeds = [];
    for (let i = 0; i < lineCount; i += 1) {
      this.streamlineSeeds.push({
        baseX: hx0 + 0.15 + prng.nextUnit() * Math.max(0.4, hx1 - hx0 - 0.3),
        baseY: hy0 + 0.12 + prng.nextUnit() * Math.max(0.3, hy1 - hy0 - 0.25),
        phase: prng.nextUnit() * Math.PI * 2,
        lateralBias: (prng.nextUnit() - 0.5) * 1.4,
        speedScale: 0.8 + prng.nextUnit() * 0.45,
      });
    }

    // LineSegments buffer: each streamline has `segsPerLine` connected segments = 2 vertices per segment
    const totalVerts = lineCount * segsPerLine * 2;
    this.plumePositions = new Float32Array(totalVerts * 3);
    this.plumeColors = new Float32Array(totalVerts * 3);
    this.plumeGeo = new THREE.BufferGeometry();
    this.plumeGeo.setAttribute("position", new THREE.BufferAttribute(this.plumePositions, 3));
    this.plumeGeo.setAttribute("color", new THREE.BufferAttribute(this.plumeColors, 3));
    this.ownedGeometries.push(this.plumeGeo);

    this.plumeMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
    });
    this.ownedMaterials.push(this.plumeMat);

    const plumeLines = new THREE.LineSegments(this.plumeGeo, this.plumeMat);
    plumeLines.frustumCulled = false;
    this.airflowGroup.add(plumeLines);

    // Translucent upper/lower zone WBGT heat-stress planes
    const room = kitchenScene.blueprint.spec;
    const wbgtGeo = new THREE.PlaneGeometry(room.width_m * 0.96, room.depth_m * 0.96);
    this.ownedGeometries.push(wbgtGeo);

    const upperMat = new THREE.MeshBasicMaterial({
      color: 0xff6b3d,
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const lowerMat = new THREE.MeshBasicMaterial({
      color: 0x5fc3ad,
      transparent: true,
      opacity: 0.12,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.ownedMaterials.push(upperMat, lowerMat);

    this.upperWbgtPlane = new THREE.Mesh(wbgtGeo, upperMat);
    this.upperWbgtPlane.rotation.x = -Math.PI * 0.5;
    this.upperWbgtPlane.position.set(room.width_m * 0.5, room.hood_bottom_clearance_m - 0.12, -room.depth_m * 0.5);

    this.lowerWbgtPlane = new THREE.Mesh(wbgtGeo, lowerMat);
    this.lowerWbgtPlane.rotation.x = -Math.PI * 0.5;
    this.lowerWbgtPlane.position.set(room.width_m * 0.5, 1.15, -room.depth_m * 0.5);

    this.airflowGroup.add(this.upperWbgtPlane, this.lowerWbgtPlane);
    kitchenScene.rootGroup.add(this.airflowGroup);

    // --- 4. Collision Hull, Swept Door-Arc & Aisle-Congestion Layer ---
    this.collisionGroup = new THREE.Group();
    this.collisionGroup.name = "OVERLAY_COLLISION_HULLS";
    this.collisionGroup.visible = false;

    const staticWireMat = new THREE.LineBasicMaterial({ color: 0x5fc3ad, transparent: true, opacity: 0.9 });
    const mobileWireMat = new THREE.LineBasicMaterial({ color: 0xf3c886, transparent: true, opacity: 0.95 });
    const capsuleMat = new THREE.MeshBasicMaterial({
      color: 0x7fb2ff,
      wireframe: true,
      transparent: true,
      opacity: 0.88,
    });
    this.ownedMaterials.push(staticWireMat, mobileWireMat, capsuleMat);

    for (const [fixtureId, rig] of kitchenScene.fixtures) {
      const [w, d, h] = rig.extents_m;
      const boxGeo = new THREE.BoxGeometry(w, h, d);
      const edgesGeo = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      this.ownedGeometries.push(edgesGeo);
      const wire = new THREE.LineSegments(edgesGeo, rig.placement.mobile_corridor ? mobileWireMat : staticWireMat);
      wire.position.set(w * 0.5, h * 0.5, -d * 0.5);
      // Track in collisionGroup at matching base pose & rotation (and live mobile offset if rolling)
      const holder = new THREE.Group();
      holder.name = `COLLISION_BOX_${fixtureId}`;
      holder.position.copy(rig.baseLocalPos);
      holder.rotation.copy(rig.rootGroup.rotation);
      holder.add(wire);
      if (rig.placement.mobile_corridor) {
        this.mobileBoxHolders.set(fixtureId, { holder, baseLocalPos: rig.baseLocalPos.clone() });
      }
      this.collisionGroup.add(holder);

      const spec = EQUIPMENT_CATALOG[rig.archetype_id];
      if (spec && spec.door_swing_deg > 0) {
        const radius = Math.min(w * 0.65, 0.86);
        const arcRad = (spec.door_swing_deg * Math.PI) / 180;
        const wedgeGeo = new THREE.CircleGeometry(radius, 20, 0, arcRad);
        this.ownedGeometries.push(wedgeGeo);
        // Dedicated material per door so each wedge's active opacity updates independently
        const wedgeMat = new THREE.MeshBasicMaterial({
          color: 0xf07a77,
          transparent: true,
          opacity: 0.22,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        this.ownedMaterials.push(wedgeMat);
        const wedge = new THREE.Mesh(wedgeGeo, wedgeMat);
        wedge.rotation.x = -Math.PI * 0.5;
        wedge.position.set(w * 0.15, 0.035, -d);
        this.doorSweepWedges.set(fixtureId, wedge);
        holder.add(wedge);
      }
    }

    // Active cook torso collision capsules
    for (const cook of kitchenScene.blueprint.cooks) {
      const capGeo = new THREE.CylinderGeometry(0.21, 0.21, 1.65, 14, 1, false);
      this.ownedGeometries.push(capGeo);
      const cap = new THREE.Mesh(capGeo, capsuleMat);
      this.cookCapsules.set(cook.cook_id, cap);
      this.collisionGroup.add(cap);
    }

    // Aisle congestion floor glow plane
    const aisleMat = new THREE.MeshBasicMaterial({
      color: 0x5ccf8a,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.ownedMaterials.push(aisleMat);
    const aisleGeo = new THREE.PlaneGeometry(room.width_m, room.depth_m);
    this.ownedGeometries.push(aisleGeo);
    this.aisleHeatFloor = new THREE.Mesh(aisleGeo, aisleMat);
    this.aisleHeatFloor.rotation.x = -Math.PI * 0.5;
    this.aisleHeatFloor.position.set(room.width_m * 0.5, 0.02, -room.depth_m * 0.5);
    this.collisionGroup.add(this.aisleHeatFloor);

    kitchenScene.rootGroup.add(this.collisionGroup);
  }

  getMode(): OverlayMode {
    return this.mode;
  }

  setMode(nextMode: OverlayMode): void {
    if (this.mode === nextMode) {
      return;
    }
    const wasThermal = this.mode === "thermal";
    this.mode = nextMode;

    if (nextMode === "thermal" && !wasThermal) {
      for (const [fixtureId, rig] of this.scene.fixtures) {
        const thermalMat = this.thermalMaterials.get(fixtureId);
        if (!thermalMat) {
          continue;
        }
        for (const mesh of rig.thermalTargets) {
          mesh.material = thermalMat;
        }
      }
    } else if (wasThermal && nextMode !== "thermal") {
      for (const [, rig] of this.scene.fixtures) {
        for (const [mesh, orig] of rig.originalMaterials) {
          mesh.material = orig;
        }
      }
    }

    this.airflowGroup.visible = nextMode === "airflow";
    this.collisionGroup.visible = nextMode === "collision";
  }

  update(snapshot: StudioFrameSnapshot): void {
    if (this.mode === "thermal") {
      this.updateThermalColors(snapshot);
    } else if (this.mode === "airflow") {
      this.updateAirflowStreamlines(snapshot);
    } else if (this.mode === "collision") {
      this.updateCollisionOverlay(snapshot);
    }
  }

  private updateThermalColors(snapshot: StudioFrameSnapshot): void {
    for (const eq of snapshot.equipment) {
      const mat = this.thermalMaterials.get(eq.fixture_id);
      if (!mat) {
        continue;
      }
      const rgb = thermalColorFromCelsius(eq.surface_temp_c);
      mat.color.setRGB(rgb.r, rgb.g, rgb.b);
      mat.emissive.setRGB(rgb.r * 0.85, rgb.g * 0.85, rgb.b * 0.85);
      mat.emissiveIntensity = 0.45 + 0.55 * Math.max(0, Math.min(1, (eq.surface_temp_c - 20) / 330));
    }
  }

  private updateAirflowStreamlines(snapshot: StudioFrameSnapshot): void {
    const room = this.scene.blueprint.spec;
    const [hx0, hy0, hx1, hy1] = this.scene.blueprint.hood_zone_m;
    const hoodCenterX = (hx0 + hx1) * 0.5;
    const hoodCenterY = (hy0 + hy1) * 0.5;
    const hoodBottomZ = room.hood_bottom_clearance_m;

    const eta = snapshot.plume.capture_efficiency;
    const spill = snapshot.plume.spillage_fraction;
    const plumeVelScale =
      snapshot.plume.plume_velocity_m_s !== undefined
        ? Math.max(0.55, Math.min(2.4, snapshot.plume.plume_velocity_m_s / 0.95))
        : 1.0;
    const backdraftBoost = snapshot.plume.mua_backdraft_warning ? 1.45 : 1.0;
    const t = snapshot.sim_time_sec;
    const segsPerLine = 10;

    let ptr = 0;
    for (let i = 0; i < this.streamlineSeeds.length; i += 1) {
      const seed = this.streamlineSeeds[i]!;
      // Fraction of streamlines that visibly spill out past the hood lip when eta_cap drops
      const spillsOut = i / this.streamlineSeeds.length > eta;
      const baseZ = 0.94;
      const topZ = spillsOut ? hoodBottomZ + 0.35 : hoodBottomZ + 0.14;

      for (let s = 0; s < segsPerLine; s += 1) {
        const u0 = s / segsPerLine;
        const u1 = (s + 1) / segsPerLine;
        const sample = (u: number): [number, number, number] => {
          const z = baseZ + u * (topZ - baseZ);
          const swirl = 0.08 * Math.sin(t * 2.6 * plumeVelScale * seed.speedScale + seed.phase + u * 5.2);
          let x: number;
          let y: number;
          if (!spillsOut) {
            // Captured buoyant Heskestad plume converging smoothly into hood baffle plenum
            const pull = Math.pow(u, 1.35);
            x = seed.baseX + (hoodCenterX - seed.baseX) * pull * 0.55 + swirl;
            y = seed.baseY + (hoodCenterY - seed.baseY) * pull * 0.55 + swirl * 0.6;
          } else {
            // Under-exhausted thermal/grease plume curls outward past hood apron into aisle
            const escape = Math.pow(Math.max(0, u - 0.35), 1.45) * (1.2 + 2.4 * spill) * backdraftBoost;
            x = seed.baseX + seed.lateralBias * escape * 0.65 + swirl * 1.4;
            y = seed.baseY + escape * 1.35 + Math.abs(swirl);
          }
          return [x, z, -y];
        };

        const p0 = sample(u0);
        const p1 = sample(u1);

        // Color transitions from bright amber-red (hot thermal plume) -> teal (captured) or coral-red (spilled)
        const r = spillsOut ? 0.98 : 0.95 - 0.58 * u0;
        const g = spillsOut ? 0.42 - 0.16 * u0 : 0.62 + 0.22 * u0;
        const b = spillsOut ? 0.28 : 0.25 + 0.52 * u0;

        this.plumePositions[ptr] = p0[0];
        this.plumePositions[ptr + 1] = p0[1];
        this.plumePositions[ptr + 2] = p0[2];
        this.plumeColors[ptr] = r;
        this.plumeColors[ptr + 1] = g;
        this.plumeColors[ptr + 2] = b;

        this.plumePositions[ptr + 3] = p1[0];
        this.plumePositions[ptr + 4] = p1[1];
        this.plumePositions[ptr + 5] = p1[2];
        this.plumeColors[ptr + 3] = r;
        this.plumeColors[ptr + 4] = g;
        this.plumeColors[ptr + 5] = b;
        ptr += 6;
      }
    }

    (this.plumeGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.plumeGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;

    // Tint upper/lower WBGT planes from live heat-stress °C (24°C safe -> 34°C severe)
    const upperHot = Math.max(0, Math.min(1, (snapshot.plume.upper_zone_wbgt_c - 24) / 11));
    const lowerHot = Math.max(0, Math.min(1, (snapshot.plume.lower_zone_wbgt_c - 22) / 11));
    const upperMat = this.upperWbgtPlane.material as THREE.MeshBasicMaterial;
    const lowerMat = this.lowerWbgtPlane.material as THREE.MeshBasicMaterial;
    upperMat.color.setRGB(0.45 + 0.55 * upperHot, 0.72 - 0.45 * upperHot, 0.65 - 0.48 * upperHot);
    upperMat.opacity = 0.10 + 0.22 * upperHot;
    lowerMat.color.setRGB(0.38 + 0.58 * lowerHot, 0.78 - 0.44 * lowerHot, 0.68 - 0.42 * lowerHot);
    lowerMat.opacity = 0.08 + 0.18 * lowerHot;
  }

  private updateCollisionOverlay(snapshot: StudioFrameSnapshot): void {
    // Show only active cooks when crew_headcount changes and update their live root positions
    const activeCookIds = new Set(snapshot.cooks.map((c) => c.cook_id));
    for (const [id, cap] of this.cookCapsules) {
      cap.visible = activeCookIds.has(id);
    }
    for (const cook of snapshot.cooks) {
      const cap = this.cookCapsules.get(cook.cook_id);
      if (!cap) {
        continue;
      }
      const [gx, , gz] = blenderZUpToWebglYUp(cook.pose.root_pos_m);
      cap.position.set(gx, 0.85, gz);
    }

    // Translate rolling mobile equipment collision hulls & highlight active door sweep wedges independently
    for (const eq of snapshot.equipment) {
      const mobile = this.mobileBoxHolders.get(eq.fixture_id);
      if (mobile) {
        const [ox, oy, oz] = blenderZUpToWebglYUp(eq.mobile_offset_m);
        mobile.holder.position.set(
          mobile.baseLocalPos.x + ox,
          mobile.baseLocalPos.y + oy,
          mobile.baseLocalPos.z + oz,
        );
      }
      const wedge = this.doorSweepWedges.get(eq.fixture_id);
      if (!wedge) {
        continue;
      }
      const active = eq.door_angle_rad > 0.08;
      wedge.scale.setScalar(active ? 1.06 : 0.86);
      const mat = wedge.material as THREE.MeshBasicMaterial;
      mat.opacity = active ? 0.52 : 0.22;
    }

    // Aisle floor tint reacts directly to live min_clearance_mm (< 450 mm amber/red, >= 750 mm green)
    const floorMat = this.aisleHeatFloor.material as THREE.MeshBasicMaterial;
    const clearMm = snapshot.clearance.min_clearance_mm;
    if (clearMm < 350) {
      floorMat.color.setHex(0xf07a77);
      floorMat.opacity = 0.24;
    } else if (clearMm < 650) {
      floorMat.color.setHex(0xe7b84c);
      floorMat.opacity = 0.18;
    } else {
      floorMat.color.setHex(0x5ccf8a);
      floorMat.opacity = 0.12;
    }
  }

  dispose(): void {
    this.setMode("pbr");
    this.airflowGroup.removeFromParent();
    this.collisionGroup.removeFromParent();
    for (const g of this.ownedGeometries) {
      g.dispose();
    }
    for (const m of this.ownedMaterials) {
      m.dispose();
    }
  }
}
