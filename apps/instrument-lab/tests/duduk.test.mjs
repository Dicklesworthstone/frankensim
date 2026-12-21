import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import worker from "../cloudflare/duduk.mjs";
import { lowerFace } from "../src/anatomy/embouchure.ts";
import { orderAt, pressureBands, pressureBars, projectColumn, strongestBand, timeOffset, windowSize } from "../src/dudukSpectrum.ts";

test("G3 · inflating the cheeks leaves the lip seal on both moving blades", () => {
  // Two flat plates of known thickness with a variable air gap.
  const seat = (_, z, gap) => Math.abs(z) < 9 ? .22 + gap / 2 : 0;
  const face = lowerFace(seat);
  function sample(gap, cheek) {
    face.pose({upper: [.16, .12], lower: [.29, .14], jaw: .03, cheek}, gap);
    return face.root.children.map(({geometry}, j) => {
      const p = geometry.getAttribute("position");
      let clearance = Infinity, left = 0, right = 0;
      for (let i = 0; i < p.count; i++) {
        const y = p.getY(i), z = p.getZ(i);
        assert.ok(Number.isFinite(p.getX(i) + y + z));
        if (Math.abs(z) < 9) clearance = Math.min(clearance, (j ? -y : y) - seat(0,z,gap));
        left = Math.min(left, z);
        right = Math.max(right, z);
      }
      assert.ok(Math.abs(clearance) < 1e-6);
      assert.ok(Math.abs(left + right) < 1e-5);
      return right - left;
    });
  }
  const initial = sample(.1, 0), full = sample(.3, 17);
  assert.ok(full.every((v,i) => v > initial[i] && v <= initial[i] + 34));
  assert.deepEqual(sample(.1, 0), initial);
});

test("G3 · duduk links preserve the query and only redirect documents", () => {
  const query = "?gold&from=note%2B1&from=breath";
  const request = path => new Request("https://frankensim.org" + path + query);
  const old = "/instrument-tests/duduk";
  for (const path of ["/duduk", old, old + "/", old + "/index.html"]) {
    const response = worker.fetch(request(path), {});
    assert.equal(response.status, 307);
    assert.equal(response.headers.get("location"), request("/duduk/").url);
  }
  const route = name => ({ fetch: req => [name, req.url] });
  const env = { SITE: route("site"), EXPLORER: route("explorer"), ASSETS: route("studio") };
  for (const [path, target] of [["/duduk/", "studio"], ["/duduk/low/10.bin", "studio"],
    [old + "/file", "explorer"], [old + "-study", "explorer"], ["/duduks", "site"]]) {
    const req = request(path);
    assert.deepEqual(worker.fetch(req, env), [target, req.url]);
  }
});

test("G3 · native seeks read the verified performance and refuse a stale seat", async () => {
  const bytes = new TextEncoder().encode("fLaC0123456789");
  const hash = createHash("sha256").update(bytes).digest("hex");
  const request = (range, sha=hash) => worker.fetch(
    new Request(`https://frankensim.org/duduk/listen/${sha}/low/centre.flac`, {headers: {range}}),
    {ASSETS: {fetch(r) {
      assert.equal(r.url, "https://frankensim.org/duduk/low/centre.flac");
      assert.equal(r.headers.has("range"), false);
      return new Response(bytes);
    }}});
  for (const [range, text, span] of [["0-3","fLaC","0-3"],["-2","89","12-13"],["10-","6789","10-13"]]) {
    const res = await request("bytes=" + range);
    assert.equal(res.status, 206);
    assert.equal(res.headers.get("content-range"), "bytes " + span + "/14");
    assert.equal(await res.text(), text);
  }
  assert.equal((await request("bytes=14-")).status, 416);
  assert.equal((await request("bytes=0-3", "0".repeat(64))).status, 409);
});

test("G3 · each short-window bar agrees with direct summation between history frames", () => {
  const samples = Float32Array.from({ length: windowSize }, (_, i) =>
    754 + 303 * Math.sin(i / 35) + 41 * Math.cos(i / 7));
  const bands = pressureBands(samples);
  const recent = samples.subarray(-2048), n = recent.length;
  const bars = pressureBars(recent);
  assert.equal(bars.length, 86);
  for (let k = 1; k <= 85; k++) {
    let re = 0, im = 0;
    for (let j = 0; j < n; j++) {
      const x = recent[j] * (1 - Math.cos(2 * Math.PI * j / (n - 1)));
      const angle = 2 * Math.PI * k * j / n;
      re += x * Math.cos(angle);
      im += x * Math.sin(angle);
    }
    assert.ok(Math.abs(bars[k] - 2 * Math.hypot(re, im) / n) < 0.00005, 'bin ' + k);
  }
  assert.deepEqual(pressureBands(samples), bands);
});

test("G1 · signed pressures separate into two known quarter-wave shapes", () => {
  const p = Float32Array.from({ length: 32 }, (_, j) => {
    const x = j / 31;
    return 700 * Math.cos(1.5 * Math.PI * x) - 245 * Math.cos(7.5 * Math.PI * x);
  });
  const expected = [0, 700, 0, 0, 0, 0, 0, -245];
  projectColumn(p).forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < .001));
  assert.equal(orderAt(320 - 13, 246, 320, 285), 7);
  assert.equal(orderAt(12, 246, 320, 285), 0);
  assert.equal(orderAt(12, 120, 320, 285), undefined);
});

test("G2 · an off-bin inlet tone reports peak pascals and its frequency", () => {
  for (const hz of [100, 220.2, 392.13, 6000]) {
    const samples = Float32Array.from({ length: windowSize }, (_, i) =>
      30 + 617 * Math.sin(2 * Math.PI * hz * i / 48000 + 0.78));
    const peak = strongestBand(pressureBands(samples));
    assert.ok(Math.abs(peak.hz - hz) < 0.01);
    assert.ok(Math.abs(peak.pa - 617) < 0.1);
  }
});

test("G3 · energy outside the plot does not pin the dot to a boundary", () => {
  for (const hz of [80, 99, 6001, 6012]) {
    const samples = Float32Array.from({ length: windowSize }, (_, i) =>
      100 * Math.sin(2 * Math.PI * hz * i / 48000));
    assert.equal(strongestBand(pressureBands(samples)), undefined);
    for (let i = 0; i < samples.length; i++) samples[i] += 4 * Math.sin(2 * Math.PI * 440 * i / 48000);
    assert.ok(Math.abs(strongestBand(pressureBands(samples)).hz - 440) < 0.1);
  }
});

test("G3 · an overtone can dominate, then a silent window clears the readout", () => {
  const samples = Float32Array.from({ length: windowSize }, (_, i) => {
    const t = 2 * Math.PI * 220 * i / 48000;
    return 130 * Math.sin(t) + 300 * Math.cos(3 * t);
  });
  const peak = strongestBand(pressureBands(samples));
  assert.ok(Math.abs(peak.hz - 660) < 0.01);
  assert.ok(Math.abs(peak.pa - 300) < 0.1);
  assert.equal(strongestBand(pressureBands(samples.fill(0))), undefined);
});

test("G0 · the two seconds of history are centred on the cursor in samples", () => {
  for (const width of [320, 1024]) {
    const offset = x => timeOffset(x, 120, width, 300);
    assert.equal(offset(46), -48000);
    assert.equal(offset((width + 30) / 2), 0);
    assert.equal(offset(width - 16), 48000);
    assert.equal(offset(20), undefined);
    assert.equal(timeOffset(width / 2, 282, width, 300), undefined);
  }
});
