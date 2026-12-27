// The museum scan on the drawn airframe: the real file, decoded with the decoder the page serves.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import * as THREE from "three";
import { MACHINES } from "../src/airframe/machines.ts";
import { wingsOfScan } from "../src/heroModel.ts";

const PUBLIC = path.resolve(import.meta.dirname, "../public");

async function scan(): Promise<THREE.BufferGeometry> {
  const module = { exports: {} as unknown };
  const source = readFileSync(path.join(PUBLIC, "draco/draco_wasm_wrapper.js"), "utf8");
  new Function("module", "exports", "require", "__dirname", "__filename", source)(module, module.exports, createRequire(import.meta.url), PUBLIC, "");
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const draco = await (module.exports as any)({ wasmBinary: readFileSync(path.join(PUBLIC, "draco/draco_decoder.wasm")) });
  const file = readFileSync(path.join(PUBLIC, "models/flyer-smithsonian.glb"));
  const jsonBytes = file.readUInt32LE(12);
  const gltf = JSON.parse(file.subarray(20, 20 + jsonBytes).toString());
  const packed = gltf.meshes[0].primitives[0].extensions.KHR_draco_mesh_compression;
  const { byteOffset = 0, byteLength } = gltf.bufferViews[packed.bufferView];
  const bytes = file.subarray(20 + jsonBytes + 8).subarray(byteOffset, byteOffset + byteLength);
  const buffer = new draco.DecoderBuffer();
  buffer.Init(new Int8Array(bytes), bytes.length);
  const decoder = new draco.Decoder();
  const mesh = new draco.Mesh();
  assert.ok(decoder.DecodeBufferToMesh(buffer, mesh).ok());
  const values = new draco.DracoFloat32Array();
  decoder.GetAttributeFloatForAllPoints(mesh, decoder.GetAttributeByUniqueId(mesh, packed.attributes.POSITION), values);
  const face = new draco.DracoInt32Array();
  const index: number[] = [];
  for (let f = 0; f < mesh.num_faces(); f += 1) {
    decoder.GetFaceFromMesh(mesh, f, face);
    index.push(face.GetValue(0), face.GetValue(1), face.GetValue(2));
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from({ length: 3 * mesh.num_points() }, (_, i) => values.GetValue(i)), 3));
  return geometry.setIndex(index);
}

test("the scan's wings lie on the drawn ones, and nothing else of the scan is shown", async () => {
  const geometry = await scan();
  wingsOfScan(geometry);
  const [position, index] = [geometry.getAttribute("position"), geometry.getIndex()!];
  const { spanM, chordM, gapM } = MACHINES[1903];
  const corner = (i: number): THREE.Vector3 => new THREE.Vector3().fromBufferAttribute(position, index.getX(i));
  const shown = new THREE.Box3();
  let areaM2 = 0;
  for (let i = 0; i < index.count; i += 3) {
    const [a, b, c] = [corner(i), corner(i + 1), corner(i + 2)];
    for (const p of [a, b, c]) shown.expandByPoint(p);
    areaM2 += b.clone().sub(a).cross(c.clone().sub(a)).length() / 2;
  }
  const size = shown.getSize(new THREE.Vector3());
  assert.ok(Math.abs(size.x - spanM) < 0.05, `the span lies across the aircraft: ${size.x} m`);
  assert.ok(Math.abs(size.z - chordM) < 0.15, `one chord fore and aft: ${size.z} m`);
  assert.ok(Math.abs(size.y - gapM) < 0.6, `two wings, ${size.y} m from the lowest point to the highest`);
  assert.equal(index.count / 3, 17496 + 13594, "the faces of the upper wing and of the lower one");
  // The 1903 machine's right wing was 4 inches longer than its left, and the scan shows it.
  assert.ok(Math.abs(-shown.min.x - shown.max.x - 4 * 0.0254) < 0.03, `right ${-shown.min.x} m, left ${shown.max.x} m`);
  // Both faces of both wings, a little less than two rectangles for the rounded tips.
  assert.ok(areaM2 > 0.95 * 4 * spanM * chordM && areaM2 < 1.05 * 4 * spanM * chordM, `${areaM2} m² of cloth`);
});
