import * as THREE from "three";
import { blenderZUpToWebglYUp, type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { type LoadedKitchenScene } from "./KitchenSceneLoader.ts";
import { fryingOilColor, maillardCrustColor, thermalColorFromCelsius } from "./ProceduralMaterials.ts";

/** A GPU batch can span several fixtures, or include an unassigned wall panel. */
export function fixtureIdAt(mesh: THREE.Object3D, instance?: number): string | undefined {
  const data = mesh.userData;
  return instance !== undefined && data.fixtureByInstance
    ? data.fixtureByInstance[instance]?.fixture_id : data.fixtureId;
}

export function applySceneTemperatures(meshes: readonly THREE.Mesh[], snapshot: StudioFrameSnapshot): void {
  const colors = new Map(snapshot.equipment.map(eq => [
    eq.fixture_id, thermalColorFromCelsius(eq.surface_temp_c),
  ]));
  const ambient = thermalColorFromCelsius(snapshot.plume.lower_zone_wbgt_c);
  const tint = new THREE.Color();
  for (const mesh of meshes) {
    const mat = mesh.material as THREE.MeshStandardMaterial;
    if (!mat.color || !mat.emissive) continue;
    if (mesh instanceof THREE.InstancedMesh && mesh.userData.mixedFixtures) {
      // A single material would paint all the instances like the first one.
      mat.color.setHex(0xffffff);
      mat.emissiveIntensity = 0;
      for (let i = 0; i < mesh.count; i++) {
        const c = colors.get(fixtureIdAt(mesh, i) ?? "") ?? ambient;
        mesh.setColorAt(i, tint.setRGB(c.r, c.g, c.b));
      }
      mesh.instanceColor!.needsUpdate = true;
      mesh.userData.thermalTint = true;
    } else {
      const c = colors.get(fixtureIdAt(mesh) ?? "") ?? ambient;
      mat.color.setRGB(c.r, c.g, c.b);
      mat.emissive.copy(mat.color);
      mat.emissiveIntensity = 0.2;
    }
  }
}

/**
 * EquipmentBinder — binds single-source-of-truth StudioFrameSnapshot channels
 * onto articulated 3D kitchen equipment sub-nodes (hinged doors, fry basket lift,
 * rotary slicer carriage, pot liquid & Bikerman foam column, dough proofing scale,
 * gas flame rings, induction coil glow, Maillard crust browning, and oil TPM color).
 */

export function applyEquipmentSnapshot(
  scene: LoadedKitchenScene,
  snapshot: StudioFrameSnapshot,
  thermalOverrideActive: boolean,
): void {
  for (const state of snapshot.equipment) {
    const rig = scene.fixtures.get(state.fixture_id);
    if (!rig) {
      continue;
    }

    // 1. Mobile speed-rack corridor offset
    const [ox, oy, oz] = blenderZUpToWebglYUp(state.mobile_offset_m);
    rig.rootGroup.position.set(
      rig.baseLocalPos.x + ox,
      rig.baseLocalPos.y + oy,
      rig.baseLocalPos.z + oz,
    );

    // 2. Articulated hinged doors (WalkInDoor, CombiDoor, OvenDoor, ReachInDoor, ClamshellPlaten)
    if (rig.doorPivot) {
      const angle = state.door_angle_rad * rig.doorSign;
      if (rig.doorHingeAxis === "x") {
        rig.doorPivot.rotation.set(angle, 0, 0);
      } else if (rig.doorHingeAxis === "y") {
        rig.doorPivot.rotation.set(0, angle, 0);
      } else {
        rig.doorPivot.rotation.set(0, 0, angle);
      }
    }

    // 3. Fry basket lift height (0 = submerged in hot oil, 1 = lifted 0.24 m draining)
    if (rig.fryBasketGroup) {
      rig.fryBasketGroup.position.y = 0.87 + state.basket_lift_frac * 0.24;
    }

    // 4. Rotary slicer carriage reciprocation along worktop axis
    if (rig.slicerCarriage) {
      rig.slicerCarriage.position.x = rig.extents_m[0] * 0.5 + (state.slicer_carriage_frac - 0.5) * 0.24;
    }

    // 5. Boiling pot liquid level & Bikerman foam column height
    if (rig.liquidMesh) {
      const basePotY = rig.archetype_id.includes("KETTLE") ? 0.74 : 0.96;
      const liqY = basePotY + state.liquid_level_frac * 0.20;
      rig.liquidMesh.position.y = liqY;
      if (rig.foamMesh) {
        const foamScaleY = Math.max(0.15, state.foam_height_m / 0.05);
        rig.foamMesh.scale.set(1, foamScaleY, 1);
        rig.foamMesh.position.y = liqY + 0.015 + state.foam_height_m * 0.5;
        rig.foamMesh.visible = state.foam_height_m > 0.006;
      }
    }

    // 6. Proofing dough loaf volumetric morph scale
    if (rig.doughMesh) {
      const s = state.dough_rise_scale;
      const linear = Math.cbrt(s);
      rig.doughMesh.scale.set(1.25 * linear, 0.65 * Math.pow(linear, 1.35), 1.0 * linear);
      rig.doughMesh.position.y = 0.94 + 0.045 * linear;
    }

    // 7. Photoreal thermal/optical cues (suppressed cleanly while Thermal IR shader owns materials)
    const isInduction = snapshot.plume.fuel_mode === "induction";
    const planckRgb = snapshot.plume.hot_glow_rgb;
    const firingNorm = Math.max(0, Math.min(1, state.firing_power_kw / 45));
    if (rig.flameRings.length > 0) {
      const pulse = 0.88 + 0.12 * Math.sin(snapshot.sim_time_sec * 14.0 + rig.baseLocalPos.x * 3.1);
      const scale = isInduction ? 0.92 : 0.62 + 0.45 * firingNorm;
      for (const ring of rig.flameRings) {
        ring.scale.set(scale, scale, 1);
        const mat = ring.material as THREE.MeshStandardMaterial;
        if (isInduction) {
          if (planckRgb) {
            mat.color.setRGB(Math.min(1, 0.45 + planckRgb[0] * 0.55), Math.min(1, 0.18 + planckRgb[1] * 0.55), Math.min(1, 0.06 + planckRgb[2] * 0.4));
            mat.emissive.setRGB(Math.min(1, 0.4 + planckRgb[0] * 0.6), Math.min(1, 0.12 + planckRgb[1] * 0.5), Math.min(1, 0.04 + planckRgb[2] * 0.35));
          } else {
            mat.color.setHex(0xff7038);
            mat.emissive.setHex(0xff4a18);
          }
          mat.emissiveIntensity = 0.6 + 2.2 * firingNorm;
        } else {
          mat.color.setHex(0x3ba4ff);
          mat.emissive.setHex(0x2d8cff);
          mat.emissiveIntensity = (0.4 + 2.4 * firingNorm) * pulse;
        }
      }
    }

    if (rig.inductionRing && !thermalOverrideActive) {
      const mat = rig.inductionRing.material as THREE.MeshStandardMaterial;
      mat.emissiveIntensity = 0.25 + 2.5 * Math.max(0, Math.min(1, (state.surface_temp_c - 60) / 220));
    }

    if (rig.crustMesh && !thermalOverrideActive) {
      const mat = rig.crustMesh.material as THREE.MeshStandardMaterial;
      mat.color.copy(maillardCrustColor(state.maillard_progress));
    }

    if (rig.oilSurfaceMesh && !thermalOverrideActive) {
      const mat = rig.oilSurfaceMesh.material as THREE.MeshStandardMaterial;
      mat.color.copy(fryingOilColor(state.oil_tpm_pct));
      // Subtle bubble-agitation shimmer during submerged frying
      const boilAgitation = (1 - state.basket_lift_frac) * (0.3 + 0.7 * firingNorm);
      mat.emissiveIntensity = 0.15 + 0.45 * boilAgitation * (0.75 + 0.25 * Math.sin(snapshot.sim_time_sec * 18.0));
    }
  }
}
