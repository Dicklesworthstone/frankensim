/**
 * Canonical Blender-authored Commercial Kitchen Binary Asset Loader (`KM10.9`).
 *
 * Loads the 5 verified exemplar scenes from `/kitchen-assets/exemplars/<dir>/`
 * and the 3 anthropometric SkinnedMesh chef rigs (`p05`, `p50`, `p95`) from
 * `/kitchen-assets/staff/` using Three.js's official binary loader + SkeletonUtils
 * for independent per-cook skeletal cloning, with deep GPU disposal helpers.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import * as SkeletonUtils from "three/examples/jsm/utils/SkeletonUtils.js";

export const EXEMPLAR_ASSET_DIR_MAP = {
  "mall-qsr-v1": "mall_qsr_400",
  "freestanding-qsr-v1": "freestanding_qsr_1450",
  "fast-casual-v1": "fast_casual_1100",
  "michelin-brigade-v1": "fine_dining_950",
  "catering-commissary-v1": "commissary_catering_3200",
};

export const STAFF_COHORT_KEY_MAP = {
  P05_FEMALE: "p05",
  P50_ADULT: "p50",
  P95_MALE: "p95",
};

const sharedLoader = new GLTFLoader();
const staffTemplateCache = new Map();
const staffTemplateInFlight = new Map();
let staffTemplateGeneration = 0;

function countSceneGeometry(root) {
  let meshCount = 0;
  let triangleCount = 0;
  let skinnedMeshCount = 0;
  root.traverse((obj) => {
    if (obj && obj.isMesh) {
      meshCount += 1;
      if (obj.isSkinnedMesh) {
        skinnedMeshCount += 1;
      }
      const geo = obj.geometry;
      if (geo) {
        if (geo.index) {
          triangleCount += Math.floor(geo.index.count / 3);
        } else if (geo.attributes && geo.attributes.position) {
          triangleCount += Math.floor(geo.attributes.position.count / 3);
        }
      }
    }
  });
  return { meshCount, triangleCount, skinnedMeshCount };
}

/** Deeply dispose every geometry, material, texture, and skeleton buffer inside a loaded asset tree. */
export function disposeLoadedAssetTree(root) {
  if (!root) return;
  const seenGeos = new Set();
  const seenMats = new Set();
  const seenTex = new Set();
  const seenSkels = new Set();

  root.traverse((obj) => {
    if (obj && obj.isSkinnedMesh && obj.skeleton && !seenSkels.has(obj.skeleton)) {
      seenSkels.add(obj.skeleton);
      if (typeof obj.skeleton.dispose === "function") {
        obj.skeleton.dispose();
      }
    }
    if (obj && obj.isMesh) {
      if (obj.geometry && !seenGeos.has(obj.geometry)) {
        seenGeos.add(obj.geometry);
        obj.geometry.dispose();
      }
      const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
      for (const m of mats) {
        if (!m || seenMats.has(m)) continue;
        seenMats.add(m);
        for (const key of [
          "map",
          "normalMap",
          "roughnessMap",
          "metalnessMap",
          "emissiveMap",
          "aoMap",
          "bumpMap",
          "alphaMap",
        ]) {
          const tex = m[key];
          if (tex && typeof tex.dispose === "function" && !seenTex.has(tex)) {
            seenTex.add(tex);
            tex.dispose();
          }
        }
        if (typeof m.dispose === "function") {
          m.dispose();
        }
      }
    }
  });
}

/**
 * The Blender rooms are closed boxes. Drop every wall and ceiling face that looks out of the room, and draw the rest
 * from its front only: a camera outside looks past the near walls and the ceiling, one inside still sees them all.
 */
export function openRoomShell(sceneGroup, room) {
  const slack = 0.05; // panels and windows stand up to 4 cm off their wall
  sceneGroup.traverse((mesh) => {
    // A mesh with several materials arrives as a group of that name.
    if (!mesh.isMesh || ![mesh.name, mesh.parent?.name].some((name) => /^arch_(walls|ceiling)/.test(name ?? ""))) return;
    const { index, attributes: { position: p, normal: n } } = mesh.geometry;
    const kept = [];
    for (let t = 0; t < index.count; t += 3) {
      const v = index.getX(t);
      const looksOut =
        (n.getX(v) < -0.5 && p.getX(v) < slack) ||
        (n.getX(v) > 0.5 && p.getX(v) > room.width_m - slack) ||
        (n.getZ(v) > 0.5 && p.getZ(v) > -slack) ||
        (n.getZ(v) < -0.5 && p.getZ(v) < slack - room.depth_m) ||
        (n.getY(v) > 0.5 && p.getY(v) > room.ceiling_height_m + slack);
      if (!looksOut) kept.push(v, index.getX(t + 1), index.getX(t + 2));
    }
    mesh.geometry.setIndex(kept);
    mesh.material.side = THREE.FrontSide;
    mesh.castShadow = false; // the lamps stand outside
  });
}

/**
 * Load one canonical commercial kitchen binary scene + its paired `.scene3d.v1.json` manifest.
 * Returns null only if assets are unreachable (e.g. non-HTTP unit environment).
 */
export async function loadCanonicalExemplarAsset(slug, basePrefix = "./kitchen-assets") {
  const dir = EXEMPLAR_ASSET_DIR_MAP[slug];
  if (!dir) {
    return null;
  }
  const manifestUrl = `${basePrefix}/exemplars/${dir}/${dir}.scene3d.v1.json`;
  const binaryUrl = `${basePrefix}/exemplars/${dir}/${dir}.glb`;

  try {
    const [manifestResp, binaryResp] = await Promise.all([fetch(manifestUrl), fetch(binaryUrl)]);
    if (!manifestResp.ok || !binaryResp.ok) {
      return null;
    }
    const manifest = await manifestResp.json();
    const arrayBuffer = await binaryResp.arrayBuffer();
    const gltf = await new Promise((resolve, reject) => {
      sharedLoader.parse(arrayBuffer, "", resolve, reject);
    });

    const sceneGroup = gltf.scene ?? new THREE.Group();
    sceneGroup.name = `CANONICAL_ASSET_${dir}`;

    // Map manifest gltf_node names to fixture_ids for Click-to-Inspect & thermal overlays
    const nodeToFixture = new Map();
    if (manifest && Array.isArray(manifest.fixtures)) {
      for (const fx of manifest.fixtures) {
        if (fx.gltf_node && fx.fixture_id) {
          nodeToFixture.set(fx.gltf_node, fx);
        }
      }
    }

    sceneGroup.updateMatrixWorld(true);

    // Group repeated static primitives by (geometry, originalMaterial, isHot) for true GPU instancing
    // so large 72-fixture commissaries stay well below the 180 WebGL draw-call budget at 60 fps.
    const rawMeshes = [];
    sceneGroup.traverse((obj) => {
      if (!obj.isMesh || obj.isSkinnedMesh) return;
      // The steel asks for brushed reflections, but no mesh says which way it was brushed: the shader divides by zero.
      if (!obj.geometry.attributes.tangent && !obj.geometry.attributes.uv) obj.material.anisotropy = 0;
      // The tile pattern was drawn by Blender nodes, which a glb cannot carry: the colour under it, from framework.py.
      if (obj.material.name === "quarry_tile_floor") obj.material.color.setRGB(0.35, 0.14, 0.1);
      let matchedFx = null;
      let cur = obj;
      while (cur) {
        if (cur.name && nodeToFixture.has(cur.name)) {
          matchedFx = nodeToFixture.get(cur.name);
          break;
        }
        cur = cur.parent;
      }
      const arch = String(matchedFx?.archetype_id ?? "");
      const isHot =
        arch.includes("RANGE") ||
        arch.includes("EURO-ISLAND") ||
        arch.includes("GRIDDLE") ||
        arch.includes("CHARBROILER") ||
        arch.includes("FRYER") ||
        arch.includes("INDUCTION") ||
        arch.includes("COMBI") ||
        arch.includes("KETTLE") ||
        arch.includes("TILT");
      const isCold =
        arch.includes("WALKIN") ||
        arch.includes("REACHIN") ||
        arch.includes("BLAST") ||
        arch.includes("ICEMACHINE") ||
        arch.includes("MAKELINE-COLD") ||
        arch.includes("UNDERCOUNTER") ||
        arch.includes("FREEZER") ||
        arch.includes("REFRIG");
      const isHood = arch.includes("HOOD") || arch.includes("CANOPY") || arch.includes("VENT");
      const thermalRole = isHot ? "hot" : isCold ? "cold" : isHood ? "hood" : "ambient";
      rawMeshes.push({ obj, matchedFx, arch, isHot, isCold, isHood, thermalRole });
    });

    const batchGroups = new Map();
    const geomIds = new WeakMap();
    const matIds = new WeakMap();
    let nextG = 1;
    let nextM = 1;
    for (const item of rawMeshes) {
      const m = item.obj.material;
      if (!m || Array.isArray(m) || !item.obj.geometry) continue;
      let gId = geomIds.get(item.obj.geometry);
      if (!gId) { gId = nextG++; geomIds.set(item.obj.geometry, gId); }
      let mId = matIds.get(m);
      if (!mId) { mId = nextM++; matIds.set(m, mId); }
      const key = `${gId}:${mId}:${item.thermalRole}`;
      let list = batchGroups.get(key);
      if (!list) { list = []; batchGroups.set(key, list); }
      list.push(item);
    }

    const thermalMeshes = [];
    const originalMaterials = new Map();
    const hotApplianceMeshes = [];
    const coldApplianceMeshes = [];
    const hoodApplianceMeshes = [];
    const instancedContainer = new THREE.Group();
    instancedContainer.name = "GPU_INSTANCED_STATIC_BATCH";
    const invSceneMatrix = new THREE.Matrix4().copy(sceneGroup.matrixWorld).invert();
    const localMat = new THREE.Matrix4();

    const handled = new Set();
    const replacedOrigMats = new Set();
    for (const list of batchGroups.values()) {
      if (list.length < 2) continue;
      const first = list[0];
      replacedOrigMats.add(first.obj.material);
      const sharedMat = first.obj.material.clone();
      sharedMat.userData = {
        ...sharedMat.userData,
        baseColorHex: sharedMat.color ? sharedMat.color.getHex() : 0xffffff,
      };
      const inst = new THREE.InstancedMesh(first.obj.geometry, sharedMat, list.length);
      inst.castShadow = true;
      inst.receiveShadow = true;
      inst.frustumCulled = false;
      const fixtureByInstance = [];
      for (let i = 0; i < list.length; i += 1) {
        const entry = list[i];
        localMat.multiplyMatrices(invSceneMatrix, entry.obj.matrixWorld);
        inst.setMatrixAt(i, localMat);
        fixtureByInstance.push(entry.matchedFx);
        entry.obj.visible = false;
        handled.add(entry.obj);
      }
      inst.instanceMatrix.needsUpdate = true;
      const repFx = list.find((e) => e.matchedFx)?.matchedFx ?? null;
      inst.userData = {
        selectableKind: repFx ? "fixture" : undefined,
        fixtureId: repFx?.fixture_id,
        archetypeId: repFx?.archetype_id,
        fixtureByInstance,
        mixedFixtures: fixtureByInstance.some((fx) => fx !== repFx),
        canonicalAsset: true,
      };
      instancedContainer.add(inst);
      originalMaterials.set(inst, sharedMat);
      thermalMeshes.push(inst);
      if (first.isHot && repFx) {
        hotApplianceMeshes.push({ mesh: inst, archetypeId: first.arch, fixtureId: repFx.fixture_id });
      } else if (first.isCold && repFx) {
        coldApplianceMeshes.push({ mesh: inst, archetypeId: first.arch, fixtureId: repFx.fixture_id });
      } else if (first.isHood && repFx) {
        hoodApplianceMeshes.push({ mesh: inst, archetypeId: first.arch, fixtureId: repFx.fixture_id });
      }
    }

    for (const { obj, matchedFx, arch, isHot, isCold, isHood } of rawMeshes) {
      if (handled.has(obj)) continue;
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (Array.isArray(obj.material)) {
        for (const m of obj.material) {
          if (m) replacedOrigMats.add(m);
        }
        obj.material = obj.material.map((m) => {
          const cloned = m.clone();
          cloned.userData = {
            ...cloned.userData,
            baseColorHex: cloned.color ? cloned.color.getHex() : 0xffffff,
          };
          return cloned;
        });
      } else if (obj.material) {
        replacedOrigMats.add(obj.material);
        const cloned = obj.material.clone();
        cloned.userData = {
          ...cloned.userData,
          baseColorHex: cloned.color ? cloned.color.getHex() : 0xffffff,
        };
        obj.material = cloned;
        originalMaterials.set(obj, cloned);
        thermalMeshes.push(obj);
      }
      if (matchedFx) {
        obj.userData = {
          ...obj.userData,
          selectableKind: "fixture",
          fixtureId: matchedFx.fixture_id,
          archetypeId: matchedFx.archetype_id,
          canonicalAsset: true,
        };
        if (isHot) {
          hotApplianceMeshes.push({ mesh: obj, archetypeId: arch, fixtureId: matchedFx.fixture_id });
        } else if (isCold) {
          coldApplianceMeshes.push({ mesh: obj, archetypeId: arch, fixtureId: matchedFx.fixture_id });
        } else if (isHood) {
          hoodApplianceMeshes.push({ mesh: obj, archetypeId: arch, fixtureId: matchedFx.fixture_id });
        }
      }
    }

    // Remove hidden unbatched duplicates from scene graph so traverse & raycast stay minimal
    for (const obj of handled) {
      obj.removeFromParent();
    }
    if (instancedContainer.children.length > 0) {
      sceneGroup.add(instancedContainer);
    }

    // Dispose orphaned pre-clone GLTF Material wrappers (textures stay shared on live clones)
    const activeMats = new Set();
    sceneGroup.traverse((obj) => {
      if (!obj || !obj.isMesh || !obj.material) return;
      if (Array.isArray(obj.material)) {
        for (const m of obj.material) activeMats.add(m);
      } else {
        activeMats.add(obj.material);
      }
    });
    for (const origMat of replacedOrigMats) {
      if (!activeMats.has(origMat) && typeof origMat.dispose === "function") {
        origMat.dispose();
      }
    }

    openRoomShell(sceneGroup, manifest.room_shell);

    const stats = countSceneGeometry(sceneGroup);
    return {
      slug,
      assetDir: dir,
      manifest,
      sceneGroup,
      thermalMeshes,
      originalMaterials,
      hotApplianceMeshes,
      coldApplianceMeshes,
      hoodApplianceMeshes,
      assetBytes: arrayBuffer.byteLength,
      meshCount: stats.meshCount,
      triangleCount: stats.triangleCount,
      skinnedMeshCount: stats.skinnedMeshCount,
      loadedFromCanonicalBinary: true,
    };
  } catch {
    return null;
  }
}

/**
 * Dispose a per-cook cloned staff rig produced by `cloneCanonicalStaffRig`.
 * Releases only per-instance skeletons and cloned material wrappers while
 * preserving the shared `BufferGeometry` and `Texture` objects owned by
 * `staffTemplateCache` (which are freed once by `disposeStaffTemplateCache`).
 */
export function disposeClonedStaffRig(root) {
  if (!root) return;
  const seenMats = new Set();
  const seenSkels = new Set();

  root.traverse((obj) => {
    if (obj && obj.isSkinnedMesh && obj.skeleton && !seenSkels.has(obj.skeleton)) {
      seenSkels.add(obj.skeleton);
      if (typeof obj.skeleton.dispose === "function") {
        obj.skeleton.dispose();
      }
    }
    if (obj && obj.isMesh) {
      const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
      for (const m of mats) {
        if (!m || seenMats.has(m)) continue;
        seenMats.add(m);
        if (typeof m.dispose === "function") {
          m.dispose();
        }
      }
    }
  });
}

/**
 * Load & cache one anthropometric SkinnedMesh chef rig template (`P05_FEMALE`, `P50_ADULT`, `P95_MALE`)
 * and return an independent deep-cloned instance with its own Skeleton + named bone map.
 */
export async function cloneCanonicalStaffRig(cohortId, basePrefix = "./kitchen-assets") {
  const key = STAFF_COHORT_KEY_MAP[cohortId] ?? "p50";
  const url = `${basePrefix}/staff/chef_rig_${key}.glb`;
  const loadGen = staffTemplateGeneration;

  try {
    let cached = staffTemplateCache.get(key);
    if (!cached) {
      let pending = staffTemplateInFlight.get(key);
      if (!pending) {
        pending = (async () => {
          const resp = await fetch(url);
          if (!resp.ok) return null;
          const bytes = await resp.arrayBuffer();
          const gltf = await new Promise((resolve, reject) => {
            sharedLoader.parse(bytes, "", resolve, reject);
          });
          const entry = { scene: gltf.scene, bytes: bytes.byteLength };
          if (staffTemplateGeneration !== loadGen) {
            disposeLoadedAssetTree(entry.scene);
            return null;
          }
          staffTemplateCache.set(key, entry);
          return entry;
        })().finally(() => {
          if (staffTemplateInFlight.get(key) === pending) {
            staffTemplateInFlight.delete(key);
          }
        });
        staffTemplateInFlight.set(key, pending);
      }
      cached = await pending;
      if (!cached || staffTemplateGeneration !== loadGen) {
        return null;
      }
    }

    const instance = SkeletonUtils.clone(cached.scene);
    const bones = new Map();
    let skinnedCount = 0;

    instance.traverse((obj) => {
      if (obj.isBone && obj.name) {
        bones.set(obj.name, obj);
      }
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        if (obj.isSkinnedMesh) {
          skinnedCount += 1;
        }
        if (Array.isArray(obj.material)) {
          obj.material = obj.material.map((m) => m.clone());
        } else if (obj.material) {
          obj.material = obj.material.clone();
        }
      }
    });

    return {
      cohortId,
      presetKey: key,
      root: instance,
      bones,
      skinnedMeshCount: skinnedCount,
      assetBytes: cached.bytes,
    };
  } catch {
    return null;
  }
}

/** Release cached staff templates on full page teardown. */
export function disposeStaffTemplateCache() {
  staffTemplateGeneration += 1;
  staffTemplateInFlight.clear();
  for (const entry of staffTemplateCache.values()) {
    disposeLoadedAssetTree(entry.scene);
  }
  staffTemplateCache.clear();
}
