import type * as THREE from "three";

export interface LoadedExemplarBinaryAsset {
  readonly slug: string;
  readonly assetDir: string;
  readonly manifest: Record<string, unknown>;
  readonly sceneGroup: THREE.Group;
  readonly thermalMeshes: readonly THREE.Mesh[];
  readonly originalMaterials: ReadonlyMap<THREE.Mesh, THREE.Material>;
  readonly hotApplianceMeshes: readonly {
    readonly mesh: THREE.Mesh;
    readonly archetypeId: string;
    readonly fixtureId: string;
  }[];
  readonly coldApplianceMeshes?: readonly {
    readonly mesh: THREE.Mesh;
    readonly archetypeId: string;
    readonly fixtureId: string;
  }[];
  readonly hoodApplianceMeshes?: readonly {
    readonly mesh: THREE.Mesh;
    readonly archetypeId: string;
    readonly fixtureId: string;
  }[];
  readonly assetBytes: number;
  readonly meshCount: number;
  readonly triangleCount: number;
  readonly skinnedMeshCount: number;
  readonly loadedFromCanonicalBinary: boolean;
}

export interface ClonedStaffBinaryRig {
  readonly cohortId: "P05_FEMALE" | "P50_ADULT" | "P95_MALE";
  readonly presetKey: string;
  readonly root: THREE.Object3D;
  readonly bones: ReadonlyMap<string, THREE.Bone>;
  readonly skinnedMeshCount: number;
  readonly assetBytes: number;
}

export function loadCanonicalExemplarAsset(
  slug: string,
  basePrefix?: string,
): Promise<LoadedExemplarBinaryAsset | null>;

export function openRoomShell(
  sceneGroup: THREE.Object3D,
  room: { readonly width_m: number; readonly depth_m: number; readonly ceiling_height_m: number },
): void;

export function cloneCanonicalStaffRig(
  cohortId: "P05_FEMALE" | "P50_ADULT" | "P95_MALE",
  basePrefix?: string,
): Promise<ClonedStaffBinaryRig | null>;

export function disposeLoadedAssetTree(root: THREE.Object3D | null | undefined): void;
export function disposeClonedStaffRig(root: THREE.Object3D | null | undefined): void;
export function disposeStaffTemplateCache(): void;
