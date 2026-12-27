// Searches the page's five design sliders for the aircraft whose worst flight lasts longest, then flies it and the
// machine of 1903 on days the search never saw. src/missions/designs.ts holds the winds, the score and the search.
//
//   node scripts/designs.mjs [--threads=4] [--most=120] [--engine=src/wasm-pkg] [--log] [--write]
//
// --write stores what the page shows, src/missions/designs.json. The same engine gives the same file.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { DESIGN_1903, designIntoParams } from "../src/design.ts";
import { fly, PRACTISED_PILOTS } from "../src/missions/december17.ts";
import { FOLLOWED_S, FRESH, scoreOf, SEARCHED, searchDesign, windOf } from "../src/missions/designs.ts";
import { engineVersion } from "../src/kernel/protocol.ts";

const here = dirname(fileURLToPath(import.meta.url));

if (!isMainThread) {
  const engine = await import(pathToFileURL(resolve(workerData.engine, "fs_flyer_wasm.js")).href);
  engine.initSync({ module: readFileSync(resolve(workerData.engine, "fs_flyer_wasm_bg.wasm")) });
  parentPort.on("message", ({ job, set, day, design }) => {
    try {
      parentPort.postMessage({ job, flown: fly(engine, windOf(set, day), PRACTISED_PILOTS, { design, power: 1 }, FOLLOWED_S) });
    } catch (why) {
      // The engine returns its refusals as text: this aircraft holds no level flight.
      if (typeof why !== "string") throw why;
      parentPort.postMessage({ job, refused: why });
    }
  });
} else {
  const options = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
  const enginePath = resolve(options.engine ?? resolve(here, "../src/wasm-pkg"));
  const threads = Math.min(8, Number(options.threads ?? 4));
  const most = Number(options.most ?? 120);
  if (!Number.isInteger(threads) || threads < 1 || !Number.isInteger(most) || most < 1) {
    throw new RangeError("--threads needs a whole number from 1 to 8 and --most one from 1");
  }

  const crew = Array.from({ length: threads }, () => new Worker(fileURLToPath(import.meta.url), { workerData: { engine: enginePath } }));
  /** Flies every job and answers in the order asked, whatever thread finished first. */
  const flyAll = async (jobs) => {
    const results = new Array(jobs.length);
    let next = 0;
    await Promise.all(crew.map((worker) => new Promise((done, failed) => {
      const finish = () => {
        worker.off("message", take);
        worker.off("error", failed);
        done();
      };
      const give = () => {
        if (next === jobs.length) return finish();
        const job = next++;
        worker.postMessage({ job, ...jobs[job] });
      };
      const take = ({ job, ...result }) => {
        results[job] = result;
        give();
      };
      worker.on("message", take);
      worker.on("error", failed);
      give();
    })));
    return results;
  };

  const inWords = (design) => {
    const params = new URLSearchParams();
    designIntoParams(design, params);
    return params.toString() || "the machine of 1903";
  };
  /** The scores of these designs on the same days. A design the engine refuses on one day it refuses on all. */
  const scores = async (designs, set) => {
    const flown = await flyAll(designs.flatMap((design) => Array.from({ length: set.days }, (_, day) => ({ set, day, design }))));
    return designs.map((design, i) => {
      const mine = flown.slice(i * set.days, (i + 1) * set.days);
      const refused = mine.find((r) => r.refused !== undefined)?.refused;
      const score = scoreOf(refused === undefined ? mine.map((r) => r.flown) : []);
      if ("log" in options) console.log(JSON.stringify({ sample: set.sample, design: inWords(design), refused, ...score }));
      return score;
    });
  };

  const { best, tried, finished } = await searchDesign(DESIGN_1903, (designs) => scores(designs, SEARCHED), most);
  const [before, after] = await scores([DESIGN_1903, best.design], FRESH);
  await Promise.all(crew.map((worker) => worker.terminate()));

  const round = (score) => Object.fromEntries(Object.entries(score).map(([key, v]) => [key, Number(v.toFixed(1))]));
  const table = {
    engine: engineVersion(readFileSync(resolve(enginePath, "fs_flyer_wasm_bg.wasm"))),
    followedS: FOLLOWED_S,
    tried: tried.length,
    refused: tried.filter((t) => t.score.flights === 0).length,
    finished,
    best: best.design,
    searched: { of1903: round(tried[0].score), best: round(best.score) },
    fresh: { of1903: round(before), best: round(after) },
  };
  console.log(`${table.tried} designs tried on ${SEARCHED.days} days each, ${table.refused} refused by the engine${finished ? "" : "; stopped before it was done"}.`);
  console.log(`Best: ${inWords(best.design)}`);
  for (const [days, pair] of [["the days of the search", table.searched], [`${FRESH.days} fresh days`, table.fresh]]) {
    for (const [name, s] of Object.entries(pair)) {
      console.log(`  ${days}, ${name === "best" ? "best design" : "1903"}: worst ${s.worstS} s, middle ${s.middleS} s and ${s.middleM} m, ${s.stillFlying} of ${s.flights} still flying after ${FOLLOWED_S} s`);
    }
  }
  if ("write" in options) writeFileSync(resolve(here, "../src/missions/designs.json"), `${JSON.stringify(table, null, 2)}\n`);
}
