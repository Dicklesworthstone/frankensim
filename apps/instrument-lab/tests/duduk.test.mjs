import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import worker from "../cloudflare/duduk.mjs";
import { packPage } from "../tools/duduk-pack.mjs";
import { pageBytes, steps, tip, unpackPage } from "../src/dudukPage.ts";
import { orderAt, pressureBands, pressureBars, projectColumn, strongestBand, timeOffset, windowSize } from "../src/dudukSpectrum.ts";

test("G3 · inflating the cheeks leaves the lip seal on both moving blades", async t => {
  // The face carries a sculpted head, which the page's bundler reads as text.
  const { createServer } = await import("vite");
  const server = await createServer({root: import.meta.dirname + "/..", configFile: false, appType: "custom",
    server: {middlewareMode: true, hmr: false, ws: false, watch: null}, optimizeDeps: {noDiscovery: true}});
  t.after(() => server.close());
  const { lowerFace } = await server.ssrLoadModule("/src/anatomy/embouchure.ts");
  // Two flat plates of known thickness with a variable air gap.
  const seat = (_, z, gap) => Math.abs(z) < 9 ? .22 + gap / 2 : 0;
  const face = lowerFace(seat), [lips] = face.root.children;
  function sample(gap, cheek) {
    face.pose({upper: [.16, .12], lower: [.29, .14], jaw: .03, cheek}, gap);
    const p = lips.geometry.getAttribute("position").array.slice();
    assert.ok(p.every(Number.isFinite));
    // Each lip touches its own blade, and no point of it lies inside.
    for (const [name, side] of [["upper", 1], ["lower", -1]]) {
      let clearance = Infinity;
      for (let i = 0; i < p.length; i += 3) {
        const y = side * p[i+1], z = p[i+2];
        if (Math.abs(z) < 9 && y > 0) clearance = Math.min(clearance, y - seat(0,z,gap));
      }
      assert.ok(Math.abs(clearance) < 1e-6, name + " lip " + clearance + " mm off its blade");
    }
    return p;
  }
  const initial = sample(.1, 0), full = sample(.3, 17), most = [0, 0];
  for (let i = 2; i < full.length; i += 3) {
    const right = +(initial[i] > 0), out = (right ? 1 : -1) * (full[i] - initial[i]);
    assert.ok(out >= 0 && out <= 17);
    most[right] = Math.max(most[right], out);
  }
  assert.ok(most[0] > 3 && Math.abs(most[0] - most[1]) < .02 * most[0], "cheeks " + most + " mm out");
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

test("G0 · a packed page of measurements comes back byte for byte, a cut one is refused", async () => {
  const whole = file => file.buffer.slice(file.byteOffset, file.byteOffset + file.length);
  // Noise in every byte, so each float pattern and each jump between two
  // 16-bit values is there. Then a page of silence with the largest jumps.
  const noise = Buffer.alloc(pageBytes), leaps = Buffer.alloc(pageBytes);
  let seed = 9;
  for (let i = 0; i < pageBytes; i++) noise[i] = (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) >>> 24;
  for (const [at, rows, columns] of [tip, ...steps])
    for (let i = 0; i < rows * columns; i++)
      leaps.writeInt16LE((Math.floor(i / columns) + i) % 2 ? 32767 : -32768, at + 2 * i);
  for (const page of [noise, leaps]) {
    const file = await packPage(page);
    assert.ok(Buffer.from(await unpackPage(whole(file))).equals(page));
    await assert.rejects(unpackPage(whole(file.subarray(0, file.length - 9))));
    await assert.rejects(unpackPage(whole(file.subarray(0, 5000))));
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
