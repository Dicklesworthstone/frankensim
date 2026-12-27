// G3. Exercise real controls, the diaphragm worker, and the muted audio clock.
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const url = process.argv[2];
assert.ok(url, "Pass the instrument lab URL");
const browser = await chromium.launch({ executablePath: process.env.CHROME,
  args: ["--mute-audio", "--renderer-process-limit=1", "--use-angle=metal"] });
try {
  const page = await browser.newPage({ viewport: { width: 1220, height: 860 },
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)" });
  const errors = [], bindings = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => { if (/drum\/engine.*\.wasm/.test(r.url())) bindings.push(r.url()); });
  await page.goto(url);
  await page.locator("#live-kit-root").scrollIntoViewIfNeeded();
  const playback = page.getByLabel("Kit playback scale");
  assert.equal(await playback.inputValue(), "monitor");
  for (const scale of ["headroom", "pressure", "monitor"]) {
    await playback.selectOption(scale);
    assert.equal(await playback.inputValue(), scale);
  }
  for (const force of [80, 0]) {
    await page.locator(`#live-kit [data-force="${force}"]`).click();
    assert.equal(await page.getByLabel("Hi-hat pedal force in newtons").inputValue(), String(force));
  }
  const toggle = page.locator("#live-drum > summary");
  const start = page.locator("#live-drum .ld-start");
  const density = page.locator('input[id$="-striker_density_kg_m3"]');
  const radius = page.locator('input[id$="-tip_radius_m"]');
  const applyGas = page.locator(".ld-gas-apply");
  const gasDensity = page.locator('[data-gas="density"]');
  const soundSpeed = page.locator('[data-gas="speed"]');
  const pressure = page.locator('[data-gas="pressure"]');
  await toggle.click();
  await start.waitFor();
  assert.equal(bindings.length, 0);
  assert.ok(await density.isDisabled() && await radius.isDisabled());
  assert.ok(await applyGas.isDisabled());
  await start.click();
  await toggle.click();
  await toggle.click();
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled ||
    document.querySelector(".ld-start").textContent === "Try again", null, { timeout: 60_000 });
  assert.ok(await page.locator(".ld-strike-btn").isEnabled(), await page.innerText(".ld-note-status"));
  assert.equal(await page.locator('.ld input[id$="-radius_m"]').inputValue(), "0.1703");
  assert.equal(await density.isEnabled(), await radius.isEnabled());
  if (await density.isEnabled()) {
    await density.press("ArrowRight");
    await radius.press("ArrowRight");
    await page.waitForFunction(() => document.querySelector(".ld-status").textContent.includes("Rebuilt"));
    assert.match(await page.innerText(".ld-status"), /eigen-solve reused/);
  } else {
    assert.equal(await page.locator('output[for$="-tip_radius_m"]').innerText(), "Unavailable");
  }
  // Drive the gas inputs the actual engine reported. Both paths must
  // change the physical spring, with no page-side substitute for its reading.
  const material = await pressure.isVisible();
  assert.equal(await gasDensity.isVisible(), !material);
  assert.equal(await soundSpeed.isVisible(), !material);
  if (material) {
    await pressure.fill("100");
  } else {
    assert.equal(await gasDensity.inputValue(), "1.2");
    assert.equal(await soundSpeed.inputValue(), "343");
    await gasDensity.fill("0");
    await applyGas.click();
    assert.match(await page.innerText(".ld-gas-state"), /unchanged/);
    await gasDensity.fill("1.15");
    await soundSpeed.fill("351");
  }
  await applyGas.click();
  // Dry air has K = gamma p. With explicit coefficients K = rho c².
  const bulk = (material ? 1.4 * 100 : 1.15 * 351 ** 2 / 1000).toFixed(2);
  await page.waitForFunction(value => document.querySelector(".ld-gas-state").textContent.includes(value),
    `bulk modulus ${bulk} kPa`);
  assert.match(await page.innerText(".ld-status"), /eigen-solve reused/);
  console.log(await page.innerText(".ld-gas-state"));
  await page.locator(".ld-stage").press("Space");
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  assert.ok(parseFloat(await page.innerText('.ld [data-k="supplied"]')) > 0);
  assert.ok(bindings.length > 0);
  console.log(await page.innerText('.ld [data-s="peak"]'), await page.innerText('.ld [data-k="supplied"]'),
    await density.isEnabled() ? "impact parameters applied" : "older binding, impact inputs disabled");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForFunction(() => document.querySelector(".ld").clientWidth <= 390);
  assert.ok(await page.locator(".ld").evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await toggle.click();
  await toggle.click();
  await start.waitFor();
  assert.ok(await start.isEnabled());
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled,
    null, { timeout: 60_000 });
  assert.ok((await page.innerText(".ld-gas-state")).includes(`bulk modulus ${bulk} kPa`));
  assert.equal(await pressure.isVisible(), material);
  assert.equal(await (material ? pressure : gasDensity).inputValue(), material ? "100" : "1.15");
  if (!material) assert.equal(await soundSpeed.inputValue(), "351");
  await page.locator(".ld-strike-btn").click();
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  // A linked panel can run the same description through the general assembly
  // runtime. No fallback to the fast diaphragm solver may hide a failed load.
  const before = bindings.length;
  const assembly = new URL(url);
  assembly.searchParams.set("engine", "assembly");
  assembly.hash = "live-drum";
  await page.goto(assembly.href);
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled ||
    document.querySelector(".ld-start").textContent === "Try again", null, { timeout: 60_000 });
  assert.ok(await page.locator(".ld-strike-btn").isEnabled(), await page.innerText(".ld-note-status"));
  assert.match(await page.innerText(".ld-status"), /drum_strike\.fsim/);
  const scale = page.getByLabel("Assembly playback scale");
  assert.equal(await scale.inputValue(), "500");
  assert.ok(await page.locator(".ld").evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await page.locator(".ld-strike-btn").click();
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  assert.match(await page.innerText('.ld [data-k="relative"]'), /fs-runtime window ledger/);
  const rawPeak = parseFloat(await page.innerText('.ld [data-s="peak"]'));
  assert.ok(rawPeak < 500 && rawPeak > 50);
  for (const pressure of ["50", "500"]) {
    await scale.selectOption(pressure);
    // Rapid retriggers rewind a single simulation. The displayed pressure
    // comes from the probe and must stay independent of the listening scale.
    await page.locator(".ld-strike-btn").click({ clickCount: 4 });
    await page.waitForFunction(expected =>
      parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) === expected, rawPeak);
  }
  assert.equal(bindings.length, before);
  console.log("Assembly", await page.innerText('.ld [data-s="peak"]'), await page.innerText('.ld [data-k="relative"]'));

  // The same runtime and PET pack also drive a pressure actuator. The
  // nearer microphone must respond before the farther one, in either direction.
  await page.addInitScript(() => {
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      window.played = this.buffer;
      return start.apply(this, args);
    };
  });
  await page.goto(new URL("assemblies.html", url).href);
  await page.selectOption("#example", "diaphragm");
  await page.click("#load");
  const thrust = page.locator('#inputs input[name="thrust"]');
  await thrust.waitFor();
  assert.equal(Number(await page.inputValue("#dt")), 1 / 192_000);
  assert.ok(Math.abs(Number(await thrust.inputValue()) - Math.PI * 0.1 ** 2) < 1e-15);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  const arrival = ({ sign, name }) => {
    const p = Object.fromEntries(Array.from(document.querySelectorAll("#probes tr"),
      row => [row.cells[0].textContent, Number(row.cells[2].textContent)]));
    if (sign * p[name] > 0.01 && (name === "far" || p.far === 0)) {
      return { step: document.querySelector("#steps").textContent, pressure: p[name] };
    }
    return false;
  };
  for (const direction of [1, -1]) {
    if (direction < 0) {
      await thrust.fill(String(-Number(await thrust.inputValue())));
      await thrust.press("Tab");
      await page.getByText(/Accepted.*next simulation step/).waitFor();
    }
    await page.click("#run");
    const near = await (await page.waitForFunction(arrival, { sign: direction, name: "near" })).jsonValue();
    await page.waitForFunction(arrival, { sign: direction, name: "far" });
    await page.click("#pause");
    await page.waitForSelector("#cursor:enabled");
    const steps = await page.innerText("#steps");
    assert.equal(await page.getAttribute("#cursor", "max"), steps);
    // Revisit an intermediate step, then the observed near-only response.
    await page.fill("#cursor", "468");
    assert.equal(await page.innerText("#trace-time"), "2.4375 ms");
    await page.fill("#cursor", near.step);
    const traces = Object.fromEntries((await page.locator("#trace-first, #trace-second").allTextContents())
      .map(text => text.split(" ")));
    assert.equal(Number(traces.near), near.pressure);
    assert.equal(Number(traces.far), 0);
    assert.equal(await page.innerText("#steps"), steps);
    if (await page.isVisible("#listening")) {
      // Leave one incomplete pressure frame in the decimator.
      await page.click("#step");
      await page.waitForSelector("#listen:enabled");
      const paused = await page.innerText("#status");
      await page.fill("#scale-pa", "0.000001");
      await page.click("#listen");
      assert.match(await page.innerText("#playback"), /avoid clipping/);
      assert.equal(await page.innerText("#status"), paused);
      await page.fill("#scale-pa", "1");
      await page.click("#listen");
      assert.match(await page.innerText("#playback"), /pressure frames/);
      const [rate, length, left, right] = await page.evaluate(i =>
        [played.sampleRate, played.length, played.getChannelData(0)[i], played.getChannelData(1)[i]],
      Number(near.step) / 4 - 1);
      assert.equal(rate, 48000);
      assert.equal(length, Number(steps) / 4);
      assert.ok(Math.abs(left - near.pressure) < 1e-7);
      assert.equal(right, 0);
      assert.equal(await page.innerText("#steps"), String(Number(steps) + 1));
      console.log("Pressure playback", length, rate, left, right);
    }
    console.log("Diaphragm", direction, await page.innerText("#probes"));
    await page.click("#reset");
    await page.waitForFunction(() => document.querySelector("#steps").textContent === "0");
    assert.equal(await page.getAttribute("#cursor", "max"), "0");
    assert.ok(await page.isDisabled("#listen"));
  }
  assert.ok(Number(await thrust.inputValue()) > 0);
  await page.selectOption("#example", "gas-spring");
  await page.click("#load");
  await page.waitForFunction(() => document.querySelector("#assembly-name").textContent.startsWith("diaphragm_gas_spring"));
  assert.equal(Number(await page.inputValue("#dt")), 1 / 192000);
  await page.click("#run");
  await page.waitForFunction(() => {
    const values = Object.fromEntries(Array.from(document.querySelectorAll("#probes tr"),
      row => [row.cells[0].textContent, Number(row.cells[2].textContent)]));
    return values.chamber_pressure < 89999 && values.chamber_volume > Math.PI * 0.001;
  });
  await page.click("#pause");
  await page.waitForSelector("#cursor:enabled");
  const endpoint = await page.innerText("#trace-time");
  const count = await page.innerText("#steps");
  for (const [index, probe] of [["2", "chamber_pressure"], ["3", "chamber_volume"]]) {
    await page.selectOption("#series", index);
    const value = await page.locator("#probes tr").filter({ hasText: probe }).locator("td").nth(2).innerText();
    assert.ok((await page.innerText("#trace-first")).startsWith(probe + " " + value + " "));
    assert.equal(await page.textContent("#trace-second"), "");
    assert.equal(await page.innerText("#trace-time"), endpoint);
  }
  await page.fill("#cursor", "0");
  await page.selectOption("#series", "2");
  assert.equal(await page.innerText("#trace-first"), "chamber_pressure 90000 Pa");
  await page.selectOption("#series", "0");
  assert.equal(await page.innerText("#trace-first"), "near 0 Pa");
  assert.equal(await page.innerText("#steps"), count);
  console.log("Sealed chamber", await page.innerText("#probes"));
  if (await page.isVisible("#listening")) {
    assert.deepEqual(await page.locator("#monitor option").allTextContents(), ["near / far", "near", "far"]);
    await page.selectOption("#example", "pickups");
    await page.click("#load");
    await page.waitForFunction(() => document.querySelector("#assembly-name").textContent.startsWith("diaphragm_pickups"));
    await page.click("#run");
    await page.waitForFunction(() => Number(document.querySelector("#steps").textContent) >= 1280);
    await page.click("#pause");
    await page.waitForSelector("#listen:enabled");
    await page.click("#listen");
    assert.match(await page.innerText("#playback"), /pressure frames/);
    const { values, samples } = await page.evaluate(() => ({
      values: Object.fromEntries(Array.from(document.querySelectorAll("#probes tr"),
        row => [row.cells[0].textContent, Number(row.cells[2].textContent)])),
      samples: [0, 1].map(i => {
        const channel = played.getChannelData(i);
        return { last: channel.at(-1), peak: channel.reduce((p, x) => Math.max(p, Math.abs(x)), 0) };
      }),
    }));
    const [front, rear] = samples;
    assert.ok(front.peak > rear.peak && rear.peak > 1e-6);
    assert.ok(Math.abs(front.last - values.front) < 1e-7 && Math.abs(rear.last - values.rear) < 1e-7);
    assert.ok(Math.abs(front.last + rear.last - values.pressure) < 1e-7);
    assert.ok(Math.abs(front.last - rear.last - values.figure_eight) < 1e-7);
    assert.ok(Math.abs(values.supercardioid - 0.37 * values.pressure - 0.63 * values.figure_eight) < 1e-7);
    console.log("Opposed cardioids", samples, values);
    const pausedSteps = await page.innerText("#steps");
    for (const label of Object.keys(values)) {
      await page.selectOption("#monitor", { label });
      await page.click("#listen");
      const [channels, last] = await page.evaluate(() =>
        [played.numberOfChannels, played.getChannelData(0).at(-1)]);
      assert.equal(channels, 1);
      assert.ok(Math.abs(last - values[label]) < 1e-7, label);
    }
    assert.equal(await page.innerText("#steps"), pausedSteps);

    // The two outside microphones face opposite ways. Equal forces cancel
    // in mono, while opposite forces expand the gas and the signals add.
    await page.selectOption("#example", "coupling");
    await page.click("#load");
    const drive = page.locator('#inputs input[name="drive_b"]');
    await drive.waitFor();
    assert.deepEqual(await page.locator("#monitor option").allTextContents(), ["side_a / side_b", "side_a", "side_b"]);
    for (const sign of [1, -1]) {
      assert.equal(await drive.inputValue(), "0");
      await drive.fill(String(sign * 0.03));
      await drive.press("Tab");
      await page.getByText(/Accepted.*next simulation step/).waitFor();
      await page.click("#run");
      await page.waitForFunction(() => Number(document.querySelector("#steps").textContent) >= 1280);
      await page.click("#pause");
      await page.waitForSelector("#listen:enabled");
      await page.click("#listen");
      const [a, b] = await page.evaluate(() => [0, 1].map(i => [...played.getChannelData(i)]));
      assert.equal(a.length, Number(await page.innerText("#steps")) / 4);
      assert.ok(a.some(x => Math.abs(x) > 0.01));
      assert.ok(a.every((x, i) => Math.abs(x + sign * b[i]) < 1e-8));
      await page.click("#reset");
      await page.waitForFunction(() => document.querySelector("#steps").textContent === "0");
      assert.ok(await page.isDisabled("#listen"));
    }

    // The explorer and live panel must hear the same strike, even though
    // one reads accepted trace rows and the other streams stereo blocks.
    await page.selectOption("#example", "strike");
    await page.click("#load");
    await page.waitForFunction(() => document.querySelector("#assembly-name").textContent.startsWith("drum_strike"));
    assert.equal(Number(await page.inputValue("#dt")), 1 / 48000);
    assert.equal(await page.inputValue("#scale-pa"), "500");
    assert.deepEqual(await page.locator("#monitor option").allTextContents(), ["mb / mr", "mb", "mr"]);
    await page.click("#run");
    await page.waitForFunction(() => Number(document.querySelector("#steps").textContent) >= 1024);
    await page.click("#pause");
    await page.waitForSelector("#listen:enabled");
    await page.click("#listen");
    assert.match(await page.innerText("#playback"), /pressure frames/);
    const strike = await page.evaluate(() => [played.length, ...[0, 1].map(i =>
      played.getChannelData(i).reduce((peak, x) => Math.max(peak, Math.abs(x) * 500), 0))]);
    assert.equal(strike[0], Number(await page.innerText("#steps")));
    assert.equal(Math.round(strike[1]), rawPeak);
    assert.ok(strike[2] > 0);
    console.log("Explorer strike", strike);
  }
  for (const [example, name, dt] of [["oscillator", "forced_oscillator", 0.001], ["thermal", "two_body_conduction", 0.05]]) {
    await page.selectOption("#example", example);
    await page.click("#load");
    await page.waitForFunction(id => document.querySelector("#assembly-name").textContent.startsWith(id), name);
    assert.equal(Number(await page.inputValue("#dt")), dt);
    assert.ok(await page.locator("#example-hint").isHidden());
    await page.click("#step");
    await page.waitForFunction(() => document.querySelector("#steps").textContent === "1");
  }
  assert.equal(bindings.length, before);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
