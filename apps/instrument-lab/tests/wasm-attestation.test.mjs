import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../../..');

const REQUIRED_ATTESTATION_FIELDS = [
  'schema',
  'crate_name',
  'feature_set',
  'git_head',
  'cargo_lock_blake3',
  'matdb_pack_schema_version',
  'built_at_utc',
];

/**
 * Validate a compile-time `build_attestation()` JSON payload against expected
 * provenance and refuse schema, crate, lockfile, or commit mismatches.
 */
function verifyBuildAttestation(rawJson, expected = {}) {
  let parsed;
  try {
    parsed = JSON.parse(rawJson);
  } catch (err) {
    throw new Error(`WASM_ATTESTATION_INVALID_JSON: ${err.message}`);
  }
  for (const field of REQUIRED_ATTESTATION_FIELDS) {
    if (!(field in parsed) || parsed[field] === null || parsed[field] === '') {
      throw new Error(`WASM_ATTESTATION_MISSING_FIELD: ${field}`);
    }
  }
  if (parsed.schema !== 'frankensim.wasm-build-attestation.v1') {
    throw new Error(`WASM_ATTESTATION_SCHEMA_MISMATCH: got ${parsed.schema}`);
  }
  if (typeof parsed.matdb_pack_schema_version !== 'number' || parsed.matdb_pack_schema_version < 1) {
    throw new Error(`WASM_ATTESTATION_BAD_MATDB_SCHEMA: ${parsed.matdb_pack_schema_version}`);
  }
  if (expected.crate_name && parsed.crate_name !== expected.crate_name) {
    throw new Error(`WASM_ATTESTATION_CRATE_MISMATCH: expected ${expected.crate_name}, got ${parsed.crate_name}`);
  }
  if (expected.git_head && parsed.git_head !== expected.git_head) {
    throw new Error(`WASM_ATTESTATION_GIT_HEAD_MISMATCH: expected ${expected.git_head}, got ${parsed.git_head}`);
  }
  if (expected.cargo_lock_blake3 && parsed.cargo_lock_blake3 !== expected.cargo_lock_blake3) {
    throw new Error(`WASM_ATTESTATION_LOCK_MISMATCH: expected ${expected.cargo_lock_blake3}, got ${parsed.cargo_lock_blake3}`);
  }
  return parsed;
}

test('apps/wasm-manifest.json governs every primary browser WASM artifact and exists on disk', () => {
  const manifestPath = resolve(repoRoot, 'apps/wasm-manifest.json');
  assert.ok(existsSync(manifestPath), 'apps/wasm-manifest.json must exist');
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.schema, 'frankensim.wasm-matrix.v1');
  assert.equal(manifest.attestation_schema, 'frankensim.wasm-build-attestation.v1');
  assert.ok(Array.isArray(manifest.entries) && manifest.entries.length >= 10);

  for (const entry of manifest.entries) {
    if (entry.output_wasm.startsWith('apps/instrument-lab/')) {
      const cargo = readFileSync(resolve(repoRoot, entry.crate_dir, 'Cargo.toml'), 'utf8');
      assert.equal(cargo.match(/^name\s*=\s*"([^"]+)"/m)?.[1], entry.id);
      assert.ok(existsSync(resolve(repoRoot, entry.lockfile)), entry.id);
      if (entry.attestation_source) assert.ok(existsSync(resolve(repoRoot, entry.attestation_source)), entry.id);
    }
    const wasmPath = resolve(repoRoot, entry.output_wasm);
    const jsPath = resolve(repoRoot, entry.output_js);
    assert.ok(existsSync(wasmPath), `missing WASM for ${entry.id}: ${entry.output_wasm}`);
    assert.ok(existsSync(jsPath), `missing JS wrapper for ${entry.id}: ${entry.output_js}`);
    const magic = readFileSync(wasmPath).subarray(0, 4);
    assert.deepEqual([...magic], [0x00, 0x61, 0x73, 0x6d], `invalid WASM magic for ${entry.id}`);
  }
});

test('build_attestation validator accepts canonical payload and refuses schema/lock/git mismatches', () => {
  const valid = JSON.stringify({
    schema: 'frankensim.wasm-build-attestation.v1',
    crate_name: 'fs-impact-strings',
    feature_set: 'default',
    git_head: '9e3ff602ed000000000000000000000000000000',
    cargo_lock_blake3: 'a'.repeat(64),
    matdb_pack_schema_version: 1,
    built_at_utc: '2026-12-18T05:00:00Z',
  });
  const ok = verifyBuildAttestation(valid, {
    crate_name: 'fs-impact-strings',
    git_head: '9e3ff602ed000000000000000000000000000000',
    cargo_lock_blake3: 'a'.repeat(64),
  });
  assert.equal(ok.crate_name, 'fs-impact-strings');

  // Planted negative controls: schema mismatch, lock mismatch, git mismatch, missing field.
  assert.throws(
    () => verifyBuildAttestation(valid.replace('v1', 'v0')),
    /WASM_ATTESTATION_SCHEMA_MISMATCH/
  );
  assert.throws(
    () => verifyBuildAttestation(valid, { cargo_lock_blake3: 'b'.repeat(64) }),
    /WASM_ATTESTATION_LOCK_MISMATCH/
  );
  assert.throws(
    () => verifyBuildAttestation(valid, { git_head: 'deadbeef' }),
    /WASM_ATTESTATION_GIT_HEAD_MISMATCH/
  );
  assert.throws(
    () => verifyBuildAttestation(JSON.stringify({ schema: 'frankensim.wasm-build-attestation.v1' })),
    /WASM_ATTESTATION_MISSING_FIELD/
  );
});
