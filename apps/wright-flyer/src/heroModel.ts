// Hero airframe loader (A6): the Smithsonian NASM 3-D scan
// (flyer-smithsonian.glb — draco glTF 2.0, CC0 1.0, provenance in
// data/wright-flyer/assets/flyer-model-provenance-v1.json) as a
// presentation skin of the 1903 machine's wings: on by default on a desktop,
// off on a phone, switched under Conditions or by ?hero=1 and ?hero=0.
//
// ROLE-BOUNDARY LAW (flyer-model-provenance-v1): this mesh is
// PRESENTATION ONLY. Physics never reads it; no dimension from it
// feeds any model; the parametric airframe (MACHINES[1903], sourced)
// remains the articulation rig and always loads first.
//
// The scan is of the whole aircraft as it stands in the museum: in metres,
// its nose at +z and the pilot's left at +x like the drawn airframe, but level
// on its skids, where the airframe's axes follow the wing chord. Only the two
// wings are shown: the drawn canard, rudders and propellers move, and the
// scan's would stand still beside them.
//
// All assets are LOCAL (public/): no runtime fetches outside origin —
// CSP/no-fetch law respected.

import * as THREE from "three";
import { MACHINES } from "./airframe/machines.ts";
import { wingMidM } from "./airframe/parametricAirframe.ts";
import { DESIGN_1903 } from "./design.ts";

/**
 * From the scan's axes to the airframe's: the chord's angle to the skids, then the shift that lays the scan's wings on
 * the drawn ones, fitted to the scan (over both wings and the whole span they then agree within 4 cm).
 */
const PLACE = new THREE.Matrix4().makeRotationX(MACHINES[1903].chordToSkidsRad).setPosition(0, -0.282, 0.072);
/** How far from a drawn wing's middle surface the scan still belongs to that wing [m]. */
const WING_WITHIN_M = 0.18;
/** The scan's wings end this far from mid-chord: their cloth hangs a little behind the drawn ones [m]. */
const FORE_AND_AFT_M = 1.06;

/** The faces of the two largest connected pieces: the wings. The rest is what stands close to them, of cradle, engine, struts and wires. */
function twoLargestPieces(position: THREE.BufferAttribute | THREE.InterleavedBufferAttribute, faces: readonly number[][]): number[][] {
  // Points at one place are one point: the scan has several where its texture has a seam.
  const pointAt = new Map<string, number>();
  const parent: number[] = [];
  const pointOf = (i: number): number => {
    const place = [position.getX(i), position.getY(i), position.getZ(i)].map((v) => Math.round(v * 1e4)).join();
    const known = pointAt.get(place);
    if (known !== undefined) return known;
    pointAt.set(place, parent.length);
    return parent.push(parent.length) - 1;
  };
  const pieceOf = (point: number): number => {
    let at = point;
    while (parent[at] !== at) at = parent[at] = parent[parent[at]!]!;
    return at;
  };
  const firstCorners = faces.map((face) => {
    const [a, b, c] = face.map(pointOf) as [number, number, number];
    parent[pieceOf(b)] = pieceOf(a);
    parent[pieceOf(c)] = pieceOf(a);
    return a;
  });
  const pieces = new Map<number, number[][]>();
  faces.forEach((face, i) => {
    const piece = pieceOf(firstCorners[i]!);
    if (!pieces.has(piece)) pieces.set(piece, []);
    pieces.get(piece)!.push(face);
  });
  return [...pieces.values()].sort((a, b) => b.length - a.length).slice(0, 2).flat();
}

/** Bring the scan into the airframe's axes and keep only the faces of its wings. */
export function wingsOfScan(geometry: THREE.BufferGeometry): void {
  geometry.applyMatrix4(PLACE);
  const position = geometry.getAttribute("position");
  const ofWing = (i: number): boolean => {
    const [x, y, z] = [position.getX(i), position.getY(i), position.getZ(i)];
    return Math.abs(z) < FORE_AND_AFT_M && [true, false].some((upper) => Math.abs(y - wingMidM(DESIGN_1903, upper, x, z)) < WING_WITHIN_M);
  };
  const index = geometry.getIndex()!;
  const faces: number[][] = [];
  for (let i = 0; i < index.count; i += 3) {
    const face = [index.getX(i), index.getX(i + 1), index.getX(i + 2)];
    if (face.every(ofWing)) faces.push(face);
  }
  geometry.setIndex(twoLargestPieces(position, faces).flat());
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
}

export interface HeroModel {
  readonly group: THREE.Group;
  /** Dispose GPU resources for every loaded geometry/material. */
  dispose(): void;
}

let cached: Promise<HeroModel | null> | null = null;

/** Lazy-load the scan and cut out its wings. Resolves NULL on any failure (the
 * app keeps the parametric airframe — a missing skin is silent, a
 * broken one would be a bug). Idempotent per page load. */
export function loadHeroAirframe(): Promise<HeroModel | null> {
  if (cached !== null) {
    return cached;
  }
  cached = (async (): Promise<HeroModel | null> => {
    try {
      const [{ GLTFLoader }, { DRACOLoader }] = await Promise.all([
        import("three/examples/jsm/loaders/GLTFLoader.js"),
        import("three/examples/jsm/loaders/DRACOLoader.js"),
      ]);
      const draco = new DRACOLoader();
      // BASE_URL keeps the optional skin working under the app's own path (/wright-flyer/).
      draco.setDecoderPath(`${import.meta.env.BASE_URL}draco/`);
      const loader = new GLTFLoader();
      loader.setDRACOLoader(draco);
      const gltf = await loader.loadAsync(`${import.meta.env.BASE_URL}models/flyer-smithsonian.glb`);
      const root = gltf.scene;
      root.updateMatrixWorld(true);
      const group = new THREE.Group();
      root.traverse((obj) => {
        const mesh = obj as THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
        if (!mesh.isMesh) return;
        const geometry = mesh.geometry.applyMatrix4(mesh.matrixWorld);
        wingsOfScan(geometry);
        // The scan has the shape of the cloth but not its colour: that of the drawn muslin.
        mesh.material.color.set(0xf3ead5);
        const wings = new THREE.Mesh(geometry, mesh.material);
        wings.castShadow = true;
        wings.receiveShadow = true;
        group.add(wings);
      });
      group.visible = false; // the scene shows it in the drawn wings' place
      let disposed = false;
      return {
        group,
        dispose(): void {
          if (disposed) {
            return;
          }
          disposed = true;
          // Drop the module cache TOO: a scene rebuild (a new launch
          // after R/N) must re-load fresh GPU resources, never remount
          // these disposed geometries.
          cached = null;
          group.traverse((obj) => {
            const mesh = obj as THREE.Mesh;
            if (mesh.isMesh) {
              mesh.geometry?.dispose();
              const m = mesh.material;
              if (Array.isArray(m)) {
                m.forEach((mm) => mm.dispose());
              } else {
                m?.dispose();
              }
            }
          });
        },
      };
    } catch (err) {
      console.warn(
        JSON.stringify({
          suite: "wright-flyer-app",
          stage: "hero-model-unavailable",
          message: err instanceof Error ? err.message : String(err),
        }),
      );
      return null;
    }
  })();
  return cached;
}
