import * as THREE from "three";

const SHADOW_SIDE = {
  [THREE.FrontSide]: THREE.BackSide,
  [THREE.BackSide]: THREE.FrontSide,
  [THREE.DoubleSide]: THREE.DoubleSide,
} as const;

const pause = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Link every shader the next picture of `scene` needs, one at a time, while the page stays alive. A picture that asks
 * for a new shader itself holds the whole page still until the browser has linked it: eight seconds in a row for the
 * first kitchen in Safari.
 */
export async function linkShaders(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera): Promise<void> {
  // three keeps the shadow pass's material to itself, but shares programs: a twin with the same features links its own.
  const twins = new THREE.Group();
  const glass = new Set<THREE.MeshPhysicalMaterial>();
  scene.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    for (const m of [o.material].flat() as THREE.MeshPhysicalMaterial[]) {
      if (m.transmission > 0) glass.add(m);
      if (!o.castShadow) continue;
      const { map = null, alphaMap = null, alphaTest, side, shadowSide } = m;
      const twin = o.clone(false);
      twin.material = new THREE.MeshDepthMaterial({ map, alphaMap, alphaTest, side: shadowSide ?? SHADOW_SIDE[side] });
      twins.add(twin);
    }
  });
  // Shadows, and what stands behind glass, are drawn into targets, without tone mapping: variants of their own.
  const target = new THREE.WebGLRenderTarget(1, 1);
  renderer.setRenderTarget(target);
  const fog = scene.fog;
  scene.fog = null; // shadows know no fog
  renderer.compile(twins, camera, scene);
  scene.fog = fog;
  if (glass.size > 0) {
    // three draws the far side of two-sided glass there by turning its material round for that moment.
    const twoSided = [...glass].filter((m) => m.side === THREE.DoubleSide);
    const turn = (side: THREE.Side): void => {
      for (const m of twoSided) {
        m.side = side;
        m.needsUpdate = true;
      }
    };
    turn(THREE.BackSide);
    renderer.compile(scene, camera);
    turn(THREE.DoubleSide);
  }
  renderer.setRenderTarget(null);
  target.dispose();
  renderer.compile(scene, camera);

  const programs = renderer.info.programs ?? [];
  const giveUp = performance.now() + 20_000;
  for (const program of [...programs]) {
    const { isReady } = program as unknown as { isReady(): boolean };
    // A program whose last material was disposed meanwhile is gone, and would never report itself ready.
    while (programs.includes(program) && !isReady() && performance.now() < giveUp) await pause(10);
    if (performance.now() >= giveUp) return;
    if (!programs.includes(program)) continue;
    program.getUniforms(); // reads the finished link, which the first draw would otherwise do for all of them in a row
    await pause(0);
  }
}
