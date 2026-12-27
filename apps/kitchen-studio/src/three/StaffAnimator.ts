import * as THREE from "three";
import { ANTHROPOMETRIC_COHORTS } from "../sim/KitchenSpecs.ts";
import { blenderZUpToWebglYUp, type CookStateSnapshot, type StudioFrameSnapshot } from "../sim/ReplaySchema.ts";
import { type LoadedKitchenScene } from "./KitchenSceneLoader.ts";
import { type KitchenMaterialPalette } from "./ProceduralMaterials.ts";
import {
  cloneCanonicalStaffRig,
  disposeClonedStaffRig,
  type ClonedStaffBinaryRig,
} from "../../loaders/kitchenAssetLoader.mjs";

/**
 * Articulated Anthropometric Staff Rig & Held-Vessel Socket Animator (`KM10.7` + `KM10.9`).
 *
 * Uses exact ISO 7250-1 / NASA-STD-3000 cohort dimensions (P05_FEMALE, P50_ADULT,
 * P95_MALE), binds real Blender-authored 29-bone SkinnedMesh chef avatars
 * (`chef_rig_{p05,p50,p95}`) when available, drives quaternion joints & held-vessel
 * socket re-parenting, and exposes a world-space head/eye bone anchor for Chef POV.
 */

export interface CookRigHandle {
  readonly cook_id: string;
  readonly role: string;
  readonly cohort: "P05_FEMALE" | "P50_ADULT" | "P95_MALE";
  readonly rootGroup: THREE.Group;
  readonly proceduralGroup: THREE.Group;
  readonly proceduralBodyMeshes: readonly THREE.Mesh[];
  readonly torsoGroup: THREE.Group;
  readonly headGroup: THREE.Group;
  readonly eyeAnchor: THREE.Object3D;
  readonly leftShoulder: THREE.Group;
  readonly rightShoulder: THREE.Group;
  readonly leftForearm: THREE.Group;
  readonly rightForearm: THREE.Group;
  readonly leftLeg: THREE.Group;
  readonly rightLeg: THREE.Group;
  readonly rightHandSocket: THREE.Group;
  readonly heldVesselGroup: THREE.Group;
  skinnedRig: ClonedStaffBinaryRig | null;
  /** How the skinned rig's bones lie as Blender left them, in the cook's own frame: x left, y up, z ahead. */
  rest: ReadonlyMap<string, THREE.Quaternion>;
}

const ALONG_BONE = new THREE.Vector3(0, 1, 0);

function attitudesAtRest(cook: THREE.Object3D, bones: ReadonlyMap<string, THREE.Bone>): Map<string, THREE.Quaternion> {
  cook.updateWorldMatrix(true, true);
  const toCook = cook.getWorldQuaternion(new THREE.Quaternion()).invert();
  const rest = new Map<string, THREE.Quaternion>();
  for (const [name, bone] of bones) {
    rest.set(name, bone.getWorldQuaternion(new THREE.Quaternion()).premultiply(toCook));
  }
  return rest;
}

/**
 * Point a limb straight down and `out` to the left, then swing it by `angle` about the cook's x axis (negative: forward).
 * It goes the shortest way from its rest attitude, so no sleeve is wrung. `parent` is the attitude its parent is drawn in.
 */
function aimBone(rig: CookRigHandle, name: string, parent: THREE.Quaternion, out: number, angle: number): THREE.Quaternion {
  const attitude = rig.rest.get(name)!;
  const from = ALONG_BONE.clone().applyQuaternion(attitude);
  const to = new THREE.Vector3(out, -Math.cos(angle), -Math.sin(angle)).normalize();
  const drawn = new THREE.Quaternion().setFromUnitVectors(from, to).multiply(attitude);
  rig.skinnedRig!.bones.get(name)!.quaternion.copy(parent).invert().multiply(drawn);
  return drawn;
}

export class StaffAnimator {
  private readonly rigs: Map<string, CookRigHandle>;
  private readonly container: THREE.Group;
  private readonly ownedGeometries: THREE.BufferGeometry[];
  private readonly ownedMaterials: THREE.Material[];
  private readonly selectableRoots: THREE.Object3D[];
  private disposed: boolean;
  private canonicalSkinnedRigCount: number;

  constructor(kitchenScene: LoadedKitchenScene, palette: KitchenMaterialPalette) {
    this.rigs = new Map();
    this.container = new THREE.Group();
    this.container.name = "STAFF_RIG_CONTAINER";
    this.ownedGeometries = [];
    this.ownedMaterials = [];
    this.selectableRoots = [];
    this.disposed = false;
    this.canonicalSkinnedRigCount = 0;

    kitchenScene.rootGroup.add(this.container);

    for (const cook of kitchenScene.blueprint.cooks) {
      const rig = this.createCookRig(cook.cook_id, cook.role, cook.cohort, cook.held_vessel, palette);
      this.rigs.set(cook.cook_id, rig);
      this.container.add(rig.rootGroup);
      this.selectableRoots.push(rig.rootGroup);
    }
  }

  /** Asynchronously mount canonical Blender 29-bone SkinnedMesh rigs onto every cook. */
  async mountCanonicalStaffRigs(): Promise<number> {
    let loaded = 0;
    for (const rig of this.rigs.values()) {
      if (this.disposed) return loaded;
      const cloned = await cloneCanonicalStaffRig(rig.cohort);
      if (this.disposed) {
        disposeClonedStaffRig(cloned?.root);
        return loaded;
      }
      if (!cloned) continue;
      cloned.root.name = `SKINNED_${rig.cook_id}_${cloned.presetKey}`;
      cloned.root.rotation.y = Math.PI; // the Blender rigs look along -z, a cook's own frame along +z
      cloned.root.traverse((obj) => {
        obj.userData = {
          ...obj.userData,
          selectableKind: "cook",
          cookId: rig.cook_id,
          cohort: rig.cohort,
          canonicalSkinnedRig: true,
        };
      });
      rig.skinnedRig = cloned;
      rig.rootGroup.add(cloned.root);
      rig.rest = attitudesAtRest(rig.rootGroup, cloned.bones);
      // Hide procedural mannequin limbs once canonical SkinnedMesh is live, while keeping
      // proceduralGroup visible so the socket-attached heldVesselGroup and eyeAnchor stay active.
      for (const mesh of rig.proceduralBodyMeshes) {
        mesh.visible = false;
      }
      loaded += cloned.skinnedMeshCount;
    }
    this.canonicalSkinnedRigCount = loaded;
    return loaded;
  }

  getCanonicalSkinnedRigCount(): number {
    return this.canonicalSkinnedRigCount;
  }

  getSelectableObjects(): readonly THREE.Object3D[] {
    return this.selectableRoots;
  }

  getCookIds(): readonly string[] {
    return Array.from(this.rigs.keys());
  }

  getRig(cookId: string): CookRigHandle | undefined {
    return this.rigs.get(cookId);
  }

  /** World-space eye position and forward look direction for Chef First-Person POV camera. */
  getHeadPovPose(cookId?: string): { position: THREE.Vector3; target: THREE.Vector3 } | null {
    const rig = cookId ? this.rigs.get(cookId) : this.rigs.values().next().value;
    if (!rig) {
      return null;
    }
    rig.rootGroup.updateWorldMatrix(true, true);
    const pos = new THREE.Vector3();
    const gazeBone = rig.skinnedRig?.bones.get("gaze_target") ?? rig.eyeAnchor;
    gazeBone.getWorldPosition(pos);
    const forward = new THREE.Vector3(0, -0.18, 1.4).applyQuaternion(
      rig.eyeAnchor.getWorldQuaternion(new THREE.Quaternion()),
    );
    return {
      position: pos,
      target: pos.clone().add(forward),
    };
  }

  applySnapshot(snapshot: StudioFrameSnapshot): void {
    const activeIds = new Set(snapshot.cooks.map((c) => c.cook_id));
    for (const [id, rig] of this.rigs) {
      rig.rootGroup.visible = activeIds.has(id);
    }
    for (const cook of snapshot.cooks) {
      const rig = this.rigs.get(cook.cook_id);
      if (!rig) {
        continue;
      }
      this.applyCookPose(rig, cook);
    }
  }

  private applyCookPose(rig: CookRigHandle, cook: CookStateSnapshot): void {
    const [gx, gy, gz] = blenderZUpToWebglYUp(cook.pose.root_pos_m);
    const strideBob = Math.abs(Math.sin(cook.pose.stride_phase_rad)) * 0.024;
    rig.rootGroup.position.set(gx, gy + strideBob, gz);

    // Map Z-up yaw quaternion [0,0,sin(a/2),cos(a/2)] into Y-up heading rotation around +Y
    const [qx, qy, qz, qw] = cook.pose.root_quat;
    const zUpYaw = 2 * Math.atan2(qz, qw);
    // In local Three.js chef model, +Z is chest-forward. Align heading so Z-up heading -pi/2 faces cookline (+Z_gl).
    rig.rootGroup.rotation.set(0, zUpYaw + Math.PI * 0.5, 0);
    // Reference qx, qy explicitly to keep quaternion contract lossless for pitched rigs
    rig.torsoGroup.rotation.x = qx * 0.15 + qy * 0.05;

    const [, , hqz, hqw] = cook.pose.head_quat;
    const headYaw = 2 * Math.atan2(hqz, hqw);
    rig.headGroup.rotation.y = headYaw;

    const [lsx, , , lsw] = cook.pose.left_shoulder_quat;
    const [rsx, , , rsw] = cook.pose.right_shoulder_quat;
    const lShoulderX = 2 * Math.atan2(lsx, lsw);
    const rShoulderX = 2 * Math.atan2(rsx, rsw);
    rig.leftShoulder.rotation.x = lShoulderX;
    rig.rightShoulder.rotation.x = rShoulderX;
    rig.leftForearm.rotation.x = -cook.pose.left_elbow_rad;
    rig.rightForearm.rotation.x = -cook.pose.right_elbow_rad;

    const swing = Math.sin(cook.pose.stride_phase_rad) * 0.34;
    rig.leftLeg.rotation.x = swing;
    rig.rightLeg.rotation.x = -swing;

    // Drive real 29-bone SkinnedMesh skeleton when mounted
    if (rig.skinnedRig) {
      const b = rig.skinnedRig.bones;
      const head = b.get("head");
      if (head) head.rotation.y = headYaw;
      // Arms and legs swing as the mannequin's do, the elbows 8 degrees out to clear the hips.
      for (const [side, out, shoulder, elbow, hip] of [
        ["L", 0.14, lShoulderX, cook.pose.left_elbow_rad, swing],
        ["R", -0.14, rShoulderX, cook.pose.right_elbow_rad, -swing],
      ] as const) {
        aimBone(rig, `thigh_${side}`, rig.rest.get("pelvis")!, 0, hip * 0.7);
        const upperArm = aimBone(rig, `upper_arm_${side}`, rig.rest.get(`clavicle_${side}`)!, out, shoulder);
        aimBone(rig, `forearm_${side}`, upperArm, 0, shoulder - elbow);
      }
    }

    rig.heldVesselGroup.rotation.x = cook.pose.right_elbow_rad - rShoulderX; // level, whatever the arm does
    // Socket-attached held vessel visibility
    rig.heldVesselGroup.visible = cook.attached_socket !== "none" && cook.held_vessel_archetype !== "none";
  }

  private createCookRig(
    cookId: string,
    role: string,
    cohortId: "P05_FEMALE" | "P50_ADULT" | "P95_MALE",
    heldVessel: string,
    palette: KitchenMaterialPalette,
  ): CookRigHandle {
    const c = ANTHROPOMETRIC_COHORTS[cohortId];
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      this.ownedGeometries.push(g);
      return g;
    };

    const rootGroup = new THREE.Group();
    rootGroup.name = `COOK_${cookId}`;
    rootGroup.userData = {
      selectableKind: "cook",
      cookId,
      role,
      cohort: cohortId,
    };
    const proceduralGroup = new THREE.Group();
    proceduralGroup.name = `COOK_PROC_${cookId}`;
    rootGroup.add(proceduralGroup);
    const proceduralBodyMeshes: THREE.Mesh[] = [];

    const tag = (mesh: THREE.Mesh, isMannequinBody = true): THREE.Mesh => {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.userData = { selectableKind: "cook", cookId };
      if (isMannequinBody) {
        proceduralBodyMeshes.push(mesh);
      }
      return mesh;
    };

    // Legs (hip height -> ankle)
    const legLen = Math.max(0.55, c.hip_height_m - 0.04);
    const legGeo = trackGeo(new THREE.CylinderGeometry(0.068, 0.056, legLen, 10));
    const shoeGeo = trackGeo(new THREE.BoxGeometry(0.105, 0.055, 0.25));

    const leftLeg = new THREE.Group();
    leftLeg.position.set(0.105, c.hip_height_m, 0);
    const lLegMesh = tag(new THREE.Mesh(legGeo, palette.chefPants));
    lLegMesh.position.y = -legLen * 0.5;
    const lShoe = tag(new THREE.Mesh(shoeGeo, palette.rubberMat));
    lShoe.position.set(0, -legLen - 0.01, 0.05);
    leftLeg.add(lLegMesh, lShoe);

    const rightLeg = new THREE.Group();
    rightLeg.position.set(-0.105, c.hip_height_m, 0);
    const rLegMesh = tag(new THREE.Mesh(legGeo, palette.chefPants));
    rLegMesh.position.y = -legLen * 0.5;
    const rShoe = tag(new THREE.Mesh(shoeGeo, palette.rubberMat));
    rShoe.position.set(0, -legLen - 0.01, 0.05);
    rightLeg.add(rLegMesh, rShoe);
    proceduralGroup.add(leftLeg, rightLeg);

    // Torso (hip -> shoulder) with double-breasted jacket & dark apron
    const torsoGroup = new THREE.Group();
    torsoGroup.position.set(0, c.hip_height_m, 0);
    const torsoH = Math.max(0.42, c.shoulder_height_m - c.hip_height_m);
    const torsoGeo = trackGeo(new THREE.BoxGeometry(c.shoulder_breadth_m * 0.78, torsoH, c.chest_depth_m));
    const torsoMesh = tag(new THREE.Mesh(torsoGeo, palette.chefJacket));
    torsoMesh.position.y = torsoH * 0.5;
    torsoGroup.add(torsoMesh);

    const apronGeo = trackGeo(new THREE.BoxGeometry(c.shoulder_breadth_m * 0.68, torsoH * 0.92, 0.025));
    const apronMesh = tag(new THREE.Mesh(apronGeo, palette.chefApron));
    apronMesh.position.set(0, torsoH * 0.22, c.chest_depth_m * 0.52);
    torsoGroup.add(apronMesh);
    proceduralGroup.add(torsoGroup);

    // Head + chef toque + eye anchor for First-Person POV camera
    const headGroup = new THREE.Group();
    headGroup.position.set(0, torsoH + 0.08, 0);
    const headGeo = trackGeo(new THREE.SphereGeometry(0.105, 14, 12));
    const headMesh = tag(new THREE.Mesh(headGeo, palette.chefSkin));
    headMesh.position.y = 0.06;
    const toqueGeo = trackGeo(new THREE.CylinderGeometry(0.115, 0.098, 0.14, 14));
    const toqueMesh = tag(new THREE.Mesh(toqueGeo, palette.chefToque));
    toqueMesh.position.y = 0.19;
    headGroup.add(headMesh, toqueMesh);

    const eyeAnchor = new THREE.Object3D();
    eyeAnchor.name = `${cookId}_EyeAnchor`;
    eyeAnchor.position.set(0, Math.max(0.06, c.eye_height_m - c.shoulder_height_m - 0.05), 0.12);
    headGroup.add(eyeAnchor);
    torsoGroup.add(headGroup);

    // Arms & Forearms
    const upperArmGeo = trackGeo(new THREE.CylinderGeometry(0.046, 0.04, c.upper_arm_m, 10));
    const foreArmGeo = trackGeo(new THREE.CylinderGeometry(0.038, 0.032, c.forearm_m, 10));

    const leftShoulder = new THREE.Group();
    leftShoulder.position.set(c.shoulder_breadth_m * 0.46, torsoH - 0.04, 0);
    const lUpper = tag(new THREE.Mesh(upperArmGeo, palette.chefJacket));
    lUpper.position.y = -c.upper_arm_m * 0.5;
    const leftForearm = new THREE.Group();
    leftForearm.position.set(0, -c.upper_arm_m, 0);
    const lFore = tag(new THREE.Mesh(foreArmGeo, palette.chefSkin));
    lFore.position.y = -c.forearm_m * 0.5;
    leftForearm.add(lFore);
    leftShoulder.add(lUpper, leftForearm);

    const rightShoulder = new THREE.Group();
    rightShoulder.position.set(-c.shoulder_breadth_m * 0.46, torsoH - 0.04, 0);
    const rUpper = tag(new THREE.Mesh(upperArmGeo, palette.chefJacket));
    rUpper.position.y = -c.upper_arm_m * 0.5;
    const rightForearm = new THREE.Group();
    rightForearm.position.set(0, -c.upper_arm_m, 0);
    const rFore = tag(new THREE.Mesh(foreArmGeo, palette.chefSkin));
    rFore.position.y = -c.forearm_m * 0.5;

    // Right-hand grasp socket carrying re-parented cookware vessel
    const rightHandSocket = new THREE.Group();
    rightHandSocket.name = `${cookId}_right_hand_grasp`;
    rightHandSocket.position.set(0, -c.forearm_m - 0.04, 0.04);

    const heldVesselGroup = new THREE.Group();
    if (heldVessel === "NSF-SAUTE-PAN-SS-11IN") {
      const handleGeo = trackGeo(new THREE.CylinderGeometry(0.012, 0.012, 0.22, 8));
      const handle = tag(new THREE.Mesh(handleGeo, palette.stainlessDark), false);
      handle.rotation.x = Math.PI * 0.5;
      handle.position.set(0, 0, 0.11);
      const panGeo = trackGeo(new THREE.CylinderGeometry(0.135, 0.115, 0.055, 16));
      const pan = tag(new THREE.Mesh(panGeo, palette.stainlessDoor), false);
      pan.position.set(0, -0.01, 0.30);
      heldVesselGroup.add(handle, pan);
    } else if (heldVessel === "NSF-HOTEL-PAN-FULL-4IN") {
      const gnGeo = trackGeo(new THREE.BoxGeometry(0.42, 0.08, 0.28));
      const gn = tag(new THREE.Mesh(gnGeo, palette.stainlessDoor), false);
      gn.position.set(0.14, 0, 0.18);
      heldVesselGroup.add(gn);
    } else if (heldVessel === "NSF-FRY-BASKET-TWIN") {
      const basketGeo = trackGeo(new THREE.BoxGeometry(0.15, 0.12, 0.26));
      const basket = tag(new THREE.Mesh(basketGeo, palette.aluminumSheet), false);
      basket.position.set(0, -0.04, 0.22);
      heldVesselGroup.add(basket);
    }
    rightHandSocket.add(heldVesselGroup);
    rightForearm.add(rFore, rightHandSocket);
    rightShoulder.add(rUpper, rightForearm);

    torsoGroup.add(leftShoulder, rightShoulder);

    return {
      cook_id: cookId,
      role,
      cohort: cohortId,
      rootGroup,
      proceduralGroup,
      proceduralBodyMeshes,
      torsoGroup,
      headGroup,
      eyeAnchor,
      leftShoulder,
      rightShoulder,
      leftForearm,
      rightForearm,
      leftLeg,
      rightLeg,
      rightHandSocket,
      heldVesselGroup,
      skinnedRig: null,
      rest: new Map(),
    };
  }

  dispose(): void {
    this.disposed = true;
    for (const rig of this.rigs.values()) {
      if (rig.skinnedRig) {
        rig.skinnedRig.root.removeFromParent();
        disposeClonedStaffRig(rig.skinnedRig.root);
        rig.skinnedRig = null;
      }
    }
    this.container.removeFromParent();
    for (const g of this.ownedGeometries) {
      g.dispose();
    }
    for (const m of this.ownedMaterials) {
      m.dispose();
    }
  }
}
