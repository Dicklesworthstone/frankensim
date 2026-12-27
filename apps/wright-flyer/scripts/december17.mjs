// Flies the four flights of 17 December 1903 on the page's engine, once for each of the days drawn from what is not
// known about that day, and scores them against the record. src/missions/december17.ts holds the ranges and the score.
//
//   node scripts/december17.mjs [--days=32] [--threads=4] [--engine=src/wasm-pkg] [--log] [--write]
//   node scripts/december17.mjs --check     can the score tell the page's aircraft from two wrong ones?
//
// Every day is flown twice, by the registered pilots and by the practised ones.
// --write stores the table the page shows, src/missions/december17.json. The same engine gives the same file.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import {
  drawDay, energyScore, FIXED, fly, LIMIT_S, PAGE_AIRCRAFT, PRACTISED_PILOTS, RECORDED, REGISTERED_PILOTS, relative, summarize, UNKNOWN,
} from "../src/missions/december17.ts";
import { DESIGN_1903 } from "../src/design.ts";
import { engineVersion } from "../src/kernel/protocol.ts";

const here = dirname(fileURLToPath(import.meta.url));

if (!isMainThread) {
  const engine = await import(pathToFileURL(resolve(workerData.engine, "fs_flyer_wasm.js")).href);
  engine.initSync({ module: readFileSync(resolve(workerData.engine, "fs_flyer_wasm_bg.wasm")) });
  parentPort.on("message", ({ job, flight, day, sample, pilots, aircraft }) => {
    const drawn = drawDay(RECORDED[flight], day, sample);
    parentPort.postMessage({ job, drawn, flown: fly(engine, drawn, pilots, aircraft) });
  });
} else {
  const options = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
  const enginePath = resolve(options.engine ?? resolve(here, "../src/wasm-pkg"));
  const days = Number(options.days ?? 32);
  const threads = Math.min(8, Number(options.threads ?? 4));
  if (!Number.isInteger(days) || days < 3 || !Number.isInteger(threads) || threads < 1) {
    throw new RangeError("--days needs a whole number from 3 and --threads one from 1 to 8");
  }

  /** Flies every job and answers in the order asked, whatever thread finished first. */
  const flyAll = async (jobs) => {
    const results = new Array(jobs.length);
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(threads, jobs.length) }, () => new Promise((done, failed) => {
      const worker = new Worker(fileURLToPath(import.meta.url), { workerData: { engine: enginePath } });
      const give = () => {
        if (next === jobs.length) return void worker.terminate().then(done);
        const job = next++;
        worker.postMessage({ job, ...jobs[job] });
      };
      worker.on("message", ({ job, drawn, flown }) => {
        results[job] = { drawn, flown };
        give();
      });
      worker.on("error", failed);
      give();
    })));
    return results;
  };

  const feet = (m) => Math.round(m / 0.3048);
  const round = (v, digits) => Number(v.toFixed(digits));

  if ("check" in options) {
    // Flights whose truth is known: the page's aircraft on days nobody else flies. The score has to prefer that
    // aircraft to one balanced a tenth of the chord farther back and to one with a fifth less power. The practised
    // pilots fly: with the registered ones every flight is over before the aircraft can make a difference.
    const truths = 48;
    const pilots = PRACTISED_PILOTS;
    const fleets = { "the page's aircraft": PAGE_AIRCRAFT, "balanced 10 % of the chord farther back": { design: { ...DESIGN_1903, cgForwardM: -0.198 }, power: 1 }, "with 20 % less power": { design: DESIGN_1903, power: 0.8 } };
    const jobs = [];
    for (const flight of [0, 3]) {
      for (let day = 0; day < truths; day += 1) jobs.push({ flight, day, sample: 1, pilots, aircraft: PAGE_AIRCRAFT });
      for (const aircraft of Object.values(fleets)) for (let day = 0; day < days; day += 1) jobs.push({ flight, day, sample: 2, pilots, aircraft });
    }
    const flown = await flyAll(jobs);
    const perFlight = jobs.length / 2;
    let passed = true;
    for (const [k, flight] of [0, 3].entries()) {
      const mine = flown.slice(k * perFlight, (k + 1) * perFlight).map((r) => relative(r.flown, RECORDED[flight]));
      const happened = mine.slice(0, truths);
      const scores = Object.keys(fleets).map((name, i) => {
        const fleet = mine.slice(truths + i * days, truths + (i + 1) * days);
        return { name, each: happened.map((p) => energyScore(fleet, p).score) };
      });
      const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
      console.log(`Days like flight ${RECORDED[flight].id}, ${truths} flights of the page's aircraft scored against ${days} days of each:`);
      for (const { name, each } of scores) {
        const worse = each.map((v, i) => v - scores[0].each[i]);
        const error = Math.sqrt(mean(worse.map((v) => (v - mean(worse)) ** 2)) / (truths - 1));
        console.log(`  ${name}: ${mean(each).toFixed(3)}${name === scores[0].name ? "" : `, worse by ${mean(worse).toFixed(3)} ± ${error.toFixed(3)}`}`);
        if (name !== scores[0].name && mean(worse) <= 0) passed = false;
      }
    }
    console.log(passed ? "The score prefers the true aircraft both times." : "The score does NOT always prefer the true aircraft.");
    process.exitCode = passed ? 0 : 1;
  } else {
    const kinds = { registered: REGISTERED_PILOTS, practised: PRACTISED_PILOTS };
    const jobs = Object.entries(kinds).flatMap(([kind, pilots]) =>
      RECORDED.flatMap((_, flight) => Array.from({ length: days }, (_, day) => ({ kind, flight, day, sample: 0, pilots, aircraft: PAGE_AIRCRAFT }))));
    const flown = await flyAll(jobs);
    if ("log" in options) {
      for (const [i, { drawn, flown: f }] of flown.entries()) {
        console.log(JSON.stringify({ kind: jobs[i].kind, flight: RECORDED[jobs[i].flight].id, day: jobs[i].day, ...drawn, gustSeed: String(drawn.gustSeed), ...f }));
      }
    }
    const rows = {};
    const firstDays = {};
    for (const [n, kind] of Object.keys(kinds).entries()) {
      const mine = flown.slice(n * RECORDED.length * days);
      rows[kind] = RECORDED.map((flight, k) => summarize(flight, mine.slice(k * days, (k + 1) * days).map((r) => r.flown)));
      firstDays[kind] = RECORDED.map((_, k) => mine[k * days].flown);
    }
    for (const [kind, flights] of Object.entries(rows)) for (const f of flights) {
      const ends = Object.entries(f.ends).filter(([, n]) => n > 0).map(([end, n]) => `${n} ${end}`).join(", ");
      console.log(
        `Flight ${f.id}, ${kind} pilots: recorded ${feet(f.recordedDistanceM)} ft in ${f.recordedDurationS} s. Simulated, middle and the tenths at each end: ` +
          `${feet(f.distanceM[1])} ft (${feet(f.distanceM[0])} to ${feet(f.distanceM[2])}), ${f.durationS[1].toFixed(1)} s (${f.durationS[0].toFixed(1)} to ${f.durationS[2].toFixed(1)}). ` +
          `${Math.round(100 * f.shorter)} % shorter, ${Math.round(100 * f.sooner)} % sooner. Score ${f.score.toFixed(3)} ± ${f.standardError.toFixed(3)}. ${ends}.`,
      );
    }
    // How much hangs on the pitch the pilot holds: the practised pilots' flights in three equal parts of its range.
    const [lowAim, highAim] = UNKNOWN.aimDeg.range;
    const byPitch = [0, 1, 2].map((k) => {
      const edge = (n) => lowAim + (n * (highAim - lowAim)) / 3;
      const part = flown.filter((r, i) => jobs[i].kind === "practised" && r.drawn.aimDeg >= edge(k) && r.drawn.aimDeg < edge(k + 1));
      return { aimDeg: [round(edge(k), 2), round(edge(k + 1), 2)], days: part.length, stillFlying: part.filter((r) => r.flown.end === "still flying").length };
    });
    for (const p of byPitch) console.log(`Practised pilots holding the nose ${p.aimDeg.join(" to ")} degrees from trim: ${p.stillFlying} of ${p.days} still flying after ${LIMIT_S} s.`);
    if ("write" in options) {
      const table = {
        engine: engineVersion(readFileSync(resolve(enginePath, "fs_flyer_wasm_bg.wasm"))),
        days,
        limitS: LIMIT_S,
        // The first day of each row stands unrounded, so that a test can fly it again with another build of the engine.
        flights: Object.fromEntries(Object.entries(rows).map(([kind, flights]) => [kind, flights.map((f, k) => ({
          ...f,
          windMps: f.windMps.map((v) => round(v, 2)),
          distanceM: f.distanceM.map((v) => round(v, 1)),
          durationS: f.durationS.map((v) => round(v, 1)),
          longestS: round(f.longestS, 1),
          shorter: round(f.shorter, 3),
          sooner: round(f.sooner, 3),
          score: round(f.score, 3),
          standardError: round(f.standardError, 3),
          firstDay: firstDays[kind][k],
        }))])),
        byPitch,
        pilots: kinds,
        ranges: UNKNOWN,
        fixed: FIXED,
      };
      writeFileSync(resolve(here, "../src/missions/december17.json"), JSON.stringify(table, null, 2) + "\n");
    }
  }
}
