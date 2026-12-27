// The controls the page sends and the words it shows, headless: device mixing,
// the control mapping, the readouts, and the cards at the end of a flight.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DESIGN_1903 } from "../src/design.ts";
import { outlineOf } from "../src/flightView.ts";
import { NOT_MODELLED_NOTE, ORIGIN_ROWS } from "../src/menu.ts";
import {
  ABOUT_HTML,
  ESTIMATED_NOTE,
  NEUTRAL_CONTROLS,
  assistText,
  describeRun,
  engineInput,
  outcomeLabel,
  rangeWarning,
  rateLabel,
  stepControls,
  valueTexts,
} from "../src/hud.ts";
import { accumulate, blownBack, emptyFacts, outOfSite, parseCard, struckPart, type CardInfo } from "../src/kernel/engineClient.ts";
import { CANARD_OFFSET_FULL_RAD, K, SNAPSHOT_F64S, controlAngles, decodeSnapshot, launchFromParams, type FlightSnapshot } from "../src/kernel/protocol.ts";

const NO_KEYS = { canardUp: false, canardDown: false, warpLeft: false, warpRight: false, recenter: false };
const DT = 1 / 60;

function snapshot(words: Record<number, number>): FlightSnapshot {
  const w = new Float64Array(SNAPSHOT_F64S);
  w[K.mass] = 340.2;
  w[K.weight] = 3336.2;
  w[K.dtAccepted] = 1 / 30;
  for (const [index, value] of Object.entries(words)) {
    w[Number(index)] = value;
  }
  return decodeSnapshot(w);
}

const CARD: CardInfo = {
  massKg: 340.2,
  ixxKgM2: 802.8,
  iyyKgM2: 392,
  izzKgM2: 1040,
  rhoKgM3: 1.294,
  railLengthM: 18.288,
  railCgHeightM: 1.24,
  canardStopRad: Math.PI / 6,
  catapult: false,
  groundEffect: true,
  stallStartRad: 0.3,
  assist: null,
};

test("a touched pad owns its axis and clamps to its travel", () => {
  const c = stepControls(NEUTRAL_CONTROLS, { canardPad: 0.4, warpPad: -2.5, keys: NO_KEYS, gamepad: null }, DT);
  assert.equal(c.canard, 0.4);
  assert.equal(c.warp, -1);
  assert.deepEqual([c.canardSpringing, c.warpSpringing], [true, true]);
});

test("a released pad springs back to neutral", () => {
  let c = stepControls(NEUTRAL_CONTROLS, { canardPad: 0.8, warpPad: null, keys: NO_KEYS, gamepad: null }, DT);
  assert.equal(c.canard, 0.8);
  c = stepControls(c, { canardPad: null, warpPad: null, keys: NO_KEYS, gamepad: null }, DT);
  assert.ok(c.canard > 0 && c.canard < 0.8);
  for (let i = 0; i < 400; i += 1) {
    c = stepControls(c, { canardPad: null, warpPad: null, keys: NO_KEYS, gamepad: null }, DT);
  }
  assert.equal(c.canard, 0);
  assert.equal(c.canardSpringing, false);
});

test("a key held when the pad is released takes over from where the pad left it", () => {
  const first = stepControls(NEUTRAL_CONTROLS, { canardPad: 0.6, warpPad: null, keys: NO_KEYS, gamepad: null }, DT);
  const push = { ...NO_KEYS, canardDown: true };
  const next = stepControls(first, { canardPad: null, warpPad: null, keys: push, gamepad: null }, DT);
  assert.ok(next.canard < 0.6 && next.canard > 0.5, `pushed down from the pad's position: ${next.canard}`);
  assert.equal(next.canardSpringing, false);
});

test("keys slew, the control stays where they left it, and Space recentres", () => {
  let c = NEUTRAL_CONTROLS;
  const pull = { ...NO_KEYS, canardUp: true };
  for (let i = 0; i < 30; i += 1) {
    c = stepControls(c, { canardPad: null, warpPad: null, keys: pull, gamepad: null }, DT);
  }
  assert.ok(c.canard > 0.6 && c.canard < 0.75, `half a second of pull: ${c.canard}`);
  const held = c.canard;
  c = stepControls(c, { canardPad: null, warpPad: null, keys: NO_KEYS, gamepad: null }, DT);
  assert.equal(c.canard, held, "the 1903 lever did not centre itself");
  const recenter = { ...NO_KEYS, recenter: true };
  for (let i = 0; i < 200; i += 1) {
    c = stepControls(c, { canardPad: null, warpPad: null, keys: recenter, gamepad: null }, DT);
  }
  assert.equal(c.canard, 0);
});

test("a deflected gamepad stick gives both axes", () => {
  const c = stepControls(NEUTRAL_CONTROLS, {
    canardPad: null,
    warpPad: 0.9,
    keys: NO_KEYS,
    gamepad: { canard: -0.2, warp: 0.3, mode: "gamepad-stick" },
  }, DT);
  assert.deepEqual([c.canard, c.warp], [-0.2, 0.3]);
});

test("the controls reach the engine as a canard offset about trim and a warp angle", () => {
  const input = engineInput({ canard: 1, warp: -1, canardSpringing: false, warpSpringing: false });
  const full = controlAngles(input, DESIGN_1903.warpStopRad);
  assert.equal(full.canardOffsetRad, CANARD_OFFSET_FULL_RAD);
  assert.equal(full.warpRad, -0.148, "the dossier's 8.5 deg warp limit, the engine's own clamp");
  assert.equal(controlAngles(input, 0.2).warpRad, -0.2, "the cradle's full travel reaches a farther stop too");
});

test("the readouts are the engine's numbers in miles per hour and feet", () => {
  const s = snapshot({ [K.airspeed]: 13.86, [K.posZ]: -3.048, [K.posX]: 36.576, [K.timeS]: 12, [K.omegaProp]: (1025 * 8 * 2 * Math.PI) / (23 * 60) });
  const v = valueTexts(s);
  assert.equal(v.airspeed, "31");
  assert.equal(v.height, "10");
  assert.equal(v.distance, "120");
  assert.equal(v.time, "12.0");
  assert.equal(v.engine, "1025", "propeller 37.3 rad/s through the 23:8 chain");
});

test("outcome and rate are named, and a rate behind real time says so", () => {
  assert.equal(outcomeLabel("on-rail"), "On the launch rail");
  assert.equal(outcomeLabel("airborne"), "Airborne");
  assert.equal(rateLabel(1), "");
  assert.match(rateLabel(0.96), /Running at 0\.96× real time on this device/);
  assert.match(rateLabel(0.62), /Running at 0\.62× real time/);
  assert.equal(rateLabel(0.4, true), "Running at 0.40× real time: the engine needs shorter steps here");
  assert.equal(rateLabel(1, true), "");
});

test("run facts are read off the snapshots: rail exit, flight, touchdown, rest", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 1, [K.onRail]: 1, [K.lift]: 3000, [K.thrust]: 500, [K.airspeed]: 12, [K.outcome]: 0 }));
  f = accumulate(f, snapshot({ [K.timeS]: 2, [K.onRail]: 1, [K.lift]: 3180, [K.thrust]: 520, [K.airspeed]: 15, [K.outcome]: 0 }));
  assert.equal(f.peakLiftOnRailN, 3180);
  assert.equal(f.peakThrustOnRailN, 520);
  assert.equal(f.railExitAirspeedMps, 15);
  assert.equal(f.railExitTimeS, null, "still on the rail");
  f = accumulate(f, snapshot({ [K.timeS]: 2.5, [K.onRail]: 0, [K.railReleased]: 1, [K.posZ]: -2.2, [K.lift]: 3180, [K.outcome]: 1 }));
  assert.equal(f.railExitTimeS, 2.5);
  assert.equal(f.sustainedFlight, false, "off the rail, but its lift is under its weight");
  assert.equal(f.peakLiftAirborneN, 3180);
  f = accumulate(f, snapshot({ [K.timeS]: 2.8, [K.onRail]: 0, [K.railReleased]: 1, [K.posZ]: -2.4, [K.lift]: 3400, [K.outcome]: 1 }));
  assert.equal(f.sustainedFlight, true, "lift carried the weight while airborne");
  // The engine cuts its step at the first touch: the last airborne frame still carries the arrival's sink rate.
  f = accumulate(f, snapshot({ [K.timeS]: 3.1, [K.onRail]: 0, [K.railReleased]: 1, [K.posZ]: -0.2, [K.velZ]: 2.1, [K.lift]: 3400, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 3.2, [K.posX]: 19.6, [K.posZ]: -1.04, [K.velZ]: 0.4, [K.skidInContact]: 1, [K.outcome]: 2 }));
  assert.deepEqual(f.touchdown, { timeS: 3.2, sinkRateMps: 2.1, xM: 19.6 }, "the sink rate it arrived with, not the one the sand left");
  assert.equal(f.peakAltitudeM, 2.4);
  f = accumulate(f, snapshot({ [K.timeS]: 5, [K.posX]: 20.5, [K.skidInContact]: 1, [K.slidingDistance]: 0.95, [K.outcome]: 3 }));
  assert.deepEqual(f.ended, { outcome: "stopped", timeS: 5 });
  assert.equal(f.farthestM, 20.5);
});

test("a card the engine did not fully send is refused", () => {
  const card = parseCard(
    '{"mass_kg":340.200,"ixx_kg_m2":802.800,"iyy_kg_m2":392.000,"izz_kg_m2":1040.000,"rho_kg_m3":1.2940,"rail_length_m":18.2880,"rail_cg_height_m":2.400,"canard_stop_rad":0.523599,"catapult":false}',
  );
  assert.equal(card.railLengthM, 18.288);
  assert.equal(card.catapult, false);
  assert.equal(card.stallStartRad, null, "an engine that does not report the angle leaves it unknown");
  assert.throws(() => parseCard('{"mass_kg":"340"}'), /mass_kg is not a finite number/);
  assert.throws(
    () => parseCard('{"mass_kg":340.2,"ixx_kg_m2":802.8,"iyy_kg_m2":392,"izz_kg_m2":1040,"rho_kg_m3":1.294,"rail_length_m":18.288,"rail_cg_height_m":2.4,"canard_stop_rad":0.5236,"catapult":"no"}'),
    /catapult is not a boolean/,
  );
});

test("past the engine's own stall angle the page warns, in the air only, and the result says so", () => {
  const at = (alpha: number, outcome = 1): FlightSnapshot => snapshot({ [K.timeS]: 2, [K.alpha]: alpha, [K.lift]: 3400, [K.railReleased]: 1, [K.outcome]: outcome });
  assert.equal(rangeWarning(at(0.29), CARD), "");
  assert.match(rangeWarning(at(0.31), CARD), /Past 17° of attack: a rough estimate/);
  assert.match(rangeWarning(at(-0.31), CARD), /Past 17°/, "nose down is as far outside");
  assert.equal(rangeWarning(at(0.31, 0), CARD), "", "on the rail the launch attitude is the rail's");
  assert.equal(rangeWarning(at(0.31), { ...CARD, stallStartRad: null }), "", "no limit reported, no claim made");
  const stalled = accumulate(accumulate(emptyFacts(), at(0.4)), at(0.1));
  assert.match(describeRun(stalled, CARD, "airborneTrim").lines.join(" "), /met the air at up to 23°\. Past 17°/);
  const within = accumulate(emptyFacts(), at(0.2));
  assert.equal(/Past 17°/.test(describeRun(within, CARD, "airborneTrim").lines.join(" ")), false);
});

test("a run that never leaves the ground says so with the measured shortfall", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.onRail]: 1, [K.lift]: 3180, [K.airspeed]: 15, [K.outcome]: 0 }));
  f = accumulate(f, snapshot({ [K.timeS]: 10.7, [K.posX]: 18.3, [K.onRail]: 0, [K.railReleased]: 1, [K.airspeed]: 15, [K.lift]: 3180, [K.velZ]: 2.1, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 11.3, [K.posX]: 19.3, [K.posZ]: -1.04, [K.skidInContact]: 1, [K.outcome]: 2 }));
  f = accumulate(f, snapshot({ [K.timeS]: 14, [K.posX]: 20.3, [K.posZ]: -1.04, [K.skidInContact]: 1, [K.slidingDistance]: 1, [K.outcome]: 3, [K.steps]: 420, [K.ledgerResidual]: -2e-12 }));
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "No launch");
  assert.equal(described.tone, "warn");
  const text = described.lines.join("\n");
  assert.match(text, /full 60 ft of rail/);
  assert.match(text, /34 mph through the air, 156 N short of its 3336 N weight/);
  assert.match(text, /sinking at 2\.1 m\/s, and slid 3 ft to rest/);
  assert.match(text, /pull the canard about a third of the way\. In less than about 15 mph of wind the rail is too short even so/);
  assert.match(text, /120, 175, 200 and 852 ft/);
});

test("a flight that lands reads its distance, height and touchdown from the facts", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.onRail]: 1, [K.lift]: 3900, [K.airspeed]: 14, [K.outcome]: 0 }));
  f = accumulate(f, snapshot({ [K.timeS]: 9.9, [K.posX]: 18.2, [K.onRail]: 0, [K.railReleased]: 1, [K.airspeed]: 14, [K.lift]: 3900, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 21.8, [K.posX]: 36.5, [K.posZ]: -3.2, [K.velZ]: 0.8, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 21.9, [K.posX]: 36.6, [K.posZ]: -1.04, [K.velZ]: 0.1, [K.skidInContact]: 1, [K.outcome]: 2 }));
  f = accumulate(f, snapshot({ [K.timeS]: 24, [K.posX]: 40, [K.posZ]: -1.04, [K.skidInContact]: 1, [K.outcome]: 3, [K.steps]: 720, [K.ledgerResidual]: 1e-12 }));
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "Back on the sand");
  assert.equal(described.tone, "ok");
  const text = described.lines.join("\n");
  assert.match(text, /131 ft from the rail head and 10 ft at the highest/);
  assert.match(text, /31 mph through the air with 3900 N of lift against 3336 N/);
  assert.match(text, /Touched the sand 12\.0 s after leaving the rail, sinking at 0\.8 m\/s/);
  assert.match(text, /after 720 steps: 1\.0e\+0 J|after 720 steps: 1\.0e-12 J/);
  assert.deepEqual(described.stats, [
    ["Distance", "131 ft"],
    ["Highest", "10 ft"],
    ["Air time", "12.0 s"],
    ["Top airspeed", "31 mph"],
  ]);
  assert.match(text, /The flight ended 24\.0 s in, at rest on the sand/);
});

test("the assist states its strength on the engine's own gains, and none without them", () => {
  const text = assistText({ perRad: 1.4, perRadS: 0.55, mostRad: 0.35 });
  assert.match(text, /For each degree the nose is off it adds 1\.4° of elevator, and for each degree a second it turns 0\.55°, up to 20° on top of yours/);
  assert.doesNotMatch(assistText(null), /\d/);
});

test("a refused step is reported as the engine stopping, not as a landing", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 3.5, [K.posX]: 25, [K.posZ]: -4, [K.airspeed]: 11, [K.outcome]: 1 }));
  f = { ...f, ended: { refusal: "after 0 steps: fs-system step error: NotConverged { iterations: 32 }", timeS: 3.5 } };
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "The engine stopped");
  assert.match(described.lines[0]!, /At 3\.5 s, 82 ft out and 13 ft up at 25 mph/);
  assert.equal(described.lines[1], "fs-system step error: NotConverged { iterations: 32 }");
});

test("a refusal on the launch rail does not count the rail run as air time", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 3.2, [K.posX]: 10, [K.airspeed]: 9, [K.onRail]: 1, [K.lift]: 2000, [K.outcome]: 0 }));
  f = { ...f, ended: { refusal: "after 0 steps: fs-system step error: NotConverged { iterations: 32 }", timeS: 3.2 } };
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "The engine stopped");
  assert.deepEqual(described.stats[2], ["Air time", "0.0 s"], "the aircraft has not left the rail");
});

test("a launch that starts in the air and comes to nothing does not speak of a rail", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 1, [K.posZ]: -15, [K.velZ]: 1.1, [K.onRail]: 0, [K.railReleased]: 1, [K.outcome]: 1, [K.lift]: 1000 }));
  f = accumulate(f, snapshot({ [K.timeS]: 4.3, [K.posX]: 9, [K.posZ]: -1.04, [K.velZ]: 1.1, [K.skidInContact]: 1, [K.outcome]: 2 }));
  f = accumulate(f, snapshot({ [K.timeS]: 5.2, [K.posX]: 9.4, [K.skidInContact]: 1, [K.outcome]: 3 }));
  const described = describeRun(f, CARD, "airborneTrim");
  assert.equal(described.title, "No launch");
  const text = described.lines.join("\n");
  assert.match(text, /In the air, its lift reached at most 1000 N\./);
  assert.match(text, /Its skids came down 30 ft out, sinking at 1\.1 m\/s/);
  assert.equal(text.includes("rail"), false, "it never had one");
  assert.deepEqual(described.stats[2], ["Air time", "4.3 s"], "from the start, since there was no rail to leave");
});

test("a launch can be shared through the address", () => {
  assert.deepEqual(launchFromParams(new URLSearchParams("")), {
    scenario: "kittyHawkDec17",
    headwindMps: 9.387_84,
    assist: true,
    gustSeed: null,
    design: DESIGN_1903,
  });
  const shared = launchFromParams(new URLSearchParams("?launch=huffman1904Catapult&wind=24.6&assist=0"));
  assert.equal(shared.scenario, "huffman1904Catapult");
  assert.ok(Math.abs(shared.headwindMps - 11) < 0.01);
  assert.equal(shared.assist, false);
  assert.equal(launchFromParams(new URLSearchParams("?cg=12")).design.cgForwardM, 0.12);
  assert.equal(launchFromParams(new URLSearchParams("?cg=25")).design.cgForwardM, 0, "the elevator could not hold the nose up");
  assert.equal(launchFromParams(new URLSearchParams("?launch=nonsense&wind=-5")).scenario, "kittyHawkDec17");
  assert.equal(launchFromParams(new URLSearchParams("?wind=999")).headwindMps, 9.387_84);
});

test("a run ends when the aircraft leaves the ground the page covers", () => {
  assert.equal(outOfSite(snapshot({ [K.posX]: 1499, [K.posZ]: -299 })), false);
  assert.equal(outOfSite(snapshot({ [K.posX]: 1501 })), true, "past the far edge");
  assert.equal(outOfSite(snapshot({ [K.posX]: -301 })), true, "drifted back over the camp");
  assert.equal(outOfSite(snapshot({ [K.posY]: 801 })), true);
  assert.equal(outOfSite(snapshot({ [K.posZ]: -301 })), true, "too high");
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 40, [K.posX]: 1500.4, [K.posZ]: -14.3, [K.airspeed]: 14.3, [K.outcome]: 1, [K.lift]: 3336, [K.steps]: 1200, [K.ledgerResidual]: 1e-12 }));
  f = { ...f, ended: { outOfSite: true, timeS: 40 } };
  const described = describeRun(f, CARD, "huffman1904Catapult");
  assert.equal(described.title, "Flew on");
  assert.equal(described.tone, "ok");
  assert.match(described.lines[0]!, /4923 ft from the rail head and 47 ft at the highest, still flying at 32 mph/);
  assert.equal(described.lines.some((line) => /sand/.test(line)), false, "nothing was touched");
});

test("a machine the wind pushes back along its rail did not fly on", () => {
  assert.equal(blownBack(snapshot({ [K.posX]: -12.5, [K.onRail]: 1 })), false, "a gust can do this to a launch that still flies");
  assert.equal(blownBack(snapshot({ [K.posX]: -20.1, [K.onRail]: 1 })), true);
  assert.equal(blownBack(snapshot({ [K.posX]: -20.1, [K.onRail]: 0 })), false, "blown backwards through the air is a flight");
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 15.7, [K.posX]: -20.02, [K.onRail]: 1, [K.airspeed]: 9.4, [K.steps]: 471, [K.ledgerResidual]: 1e-12 }));
  const described = describeRun({ ...f, ended: { blownBack: true, timeS: 15.7 } }, CARD, "kittyHawkDec17");
  assert.equal(described.title, "Blown back");
  assert.match(described.lines[0]!, /^15\.7 s after the start the wind had pushed it 66 ft back from where it started\./);
  assert.equal(described.lines.some((line) => /still flying|Highest/.test(line)), false);
});

test("the result names the strike the engine counted", () => {
  const strike = "First strike: right wingtip at 13.47 s (wingtip peak normal 631 N).";
  const facts = { ...emptyFacts(), last: snapshot({ [K.timeS]: 16.7, [K.weight]: 3336 }) };
  for (const sustainedFlight of [true, false]) {
    const lines = (told: string | null): string[] => describeRun({ ...facts, sustainedFlight, strike: told }, CARD, "kittyHawkDec17").lines;
    assert.ok(lines(strike).includes(strike));
    assert.equal(lines(null).some((line) => line.includes("strike")), false);
  }
});

test("a run ends when a part other than the skids goes into the sand", () => {
  const struck = (words: Record<number, number>): string | null => struckPart(snapshot(words), outlineOf(DESIGN_1903));
  const standing = { [K.posZ]: -1.04, [K.outcome]: 2, [K.skidInContact]: 1 };
  assert.equal(struck(standing), null, "on its skids");
  assert.equal(struck({ ...standing, [K.roll]: 0.03 }), null, "a wing tip brushes the sand");
  assert.equal(struck({ ...standing, [K.roll]: 0.2 }), "right wing");
  assert.equal(struck({ ...standing, [K.roll]: -0.2 }), "left wing");
  assert.equal(struck({ [K.posZ]: -2.5, [K.pitch]: -1.2 }), "elevator", "nose down");
  assert.equal(struck({ [K.posZ]: -2.5, [K.pitch]: 1.2 }), "rudder", "on its tail");
  assert.equal(struck({ [K.posZ]: -0.2, [K.roll]: Math.PI, [K.pitch]: -0.07 }), "upper wing", "on its back");
  assert.equal(struck({ [K.posZ]: -12, [K.pitch]: -1.2 }), null, "nose down with air below it");
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 6.2, [K.posX]: 45, [K.posZ]: -2.4, [K.airspeed]: 13, [K.outcome]: 1, [K.lift]: 3900 }));
  f = { ...f, ended: { struck: "left wing", timeS: 6.2 } };
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "Into the sand");
  assert.equal(described.tone, "warn");
  assert.match(described.lines[1]!, /At 6\.2 s, at 29 mph, its left wing went into the sand/);
});

test("a hard arrival is called one, with its sink rate and the limit", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 1, [K.onRail]: 0, [K.railReleased]: 1, [K.outcome]: 1, [K.lift]: 3900 }));
  // A launch that starts in the air was never on the rail.
  assert.equal(f.railExitTimeS, null, "no rail exit is recorded");
  f = accumulate(f, snapshot({ [K.timeS]: 4.2, [K.posX]: 8.9, [K.posZ]: -1.4, [K.velZ]: 7.5, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 4.3, [K.posX]: 9, [K.posZ]: -1.04, [K.velZ]: 2.4, [K.skidInContact]: 1, [K.outcome]: 2 }));
  f = accumulate(f, snapshot({ [K.timeS]: 5.2, [K.posX]: 9.4, [K.skidInContact]: 1, [K.outcome]: 3, [K.steps]: 156 }));
  const described = describeRun(f, CARD, "airborneTrim");
  assert.equal(described.title, "Down on the sand");
  assert.equal(described.tone, "warn");
  const text = described.lines.join("\n");
  assert.match(text, /Touched the sand 4\.3 s after the start, sinking at 7\.5 m\/s/);
  assert.match(text, /hard arrival/);
  assert.equal(text.includes("120, 175, 200 and 852 ft"), false, "no 17 December record on another launch");
});

test("About copy reflects composed 6-DOF loads, ground effect, domain boundaries, and rendered origin table", () => {
  assert.match(ABOUT_HTML, /aeroelastic warp, linked twin-rudder/);
  assert.match(ABOUT_HTML, /3-D Kutta–Joukowski induced drag/);
  assert.match(ABOUT_HTML, /moist-air density and viscosity/);
  assert.match(ABOUT_HTML, /ground effect/);
  assert.match(ABOUT_HTML, /Subsystem origin table/);
  for (const row of ORIGIN_ROWS) {
    assert.ok(ABOUT_HTML.includes(row.part.replaceAll("&", "&amp;")), `About renders origin row: ${row.part}`);
    assert.ok(ABOUT_HTML.includes(row.origin), `About renders origin class: ${row.origin}`);
  }
  assert.ok(ABOUT_HTML.includes(NOT_MODELLED_NOTE), "About renders NOT_MODELLED_NOTE");
  assert.match(ABOUT_HTML, /Every number here is Estimated/);
  assert.match(ESTIMATED_NOTE, /^Estimated/);
  for (const absent of ["tracers", "eigenmodes", "glyphs", "demo=1", "badges", "scorecard", "V_air = 0"]) {
    assert.equal(ABOUT_HTML.includes(absent), false, `About must not name what the page lacks: ${absent}`);
  }
  for (const stale of [
    "side force, roll from wing warp and its damping, and every yaw term",
    "−42 N·m/rad",
    "Oswald efficiency",
    "below advance ratio 0.090",
  ]) {
    assert.equal(ABOUT_HTML.includes(stale), false, `stale claim must not remain in About: ${stale}`);
  }
});

test("smooth liftoff before launch-truck release still records railExitTimeS and air time", () => {
  let f = emptyFacts();
  f = accumulate(f, snapshot({ [K.timeS]: 4.9, [K.onRail]: 1, [K.railReleased]: 0, [K.lift]: 3417, [K.airspeed]: 13.9, [K.outcome]: 0 }));
  // Ground-effect liftoff clears rail contact (onRail=0) several frames before the truck releases (railReleased=1).
  f = accumulate(f, snapshot({ [K.timeS]: 5.0, [K.onRail]: 0, [K.railReleased]: 0, [K.lift]: 3400, [K.airspeed]: 13.9, [K.outcome]: 1 }));
  assert.equal(f.railExitTimeS, null, "truck has not released yet");
  f = accumulate(f, snapshot({ [K.timeS]: 5.37, [K.onRail]: 0, [K.railReleased]: 1, [K.lift]: 3400, [K.airspeed]: 13.9, [K.outcome]: 1 }));
  assert.equal(f.railExitTimeS, 5.37);
  f = accumulate(f, snapshot({ [K.timeS]: 10.77, [K.posX]: 8.5, [K.posZ]: -1.4, [K.velZ]: 12.5, [K.railReleased]: 1, [K.outcome]: 1 }));
  f = accumulate(f, snapshot({ [K.timeS]: 10.8, [K.posX]: 8.5, [K.posZ]: -1.04, [K.velZ]: 0.5, [K.railReleased]: 1, [K.skidInContact]: 1, [K.outcome]: 2 }));
  f = accumulate(f, snapshot({ [K.timeS]: 14.2, [K.posX]: -24.9, [K.posZ]: -1.04, [K.railReleased]: 1, [K.skidInContact]: 1, [K.outcome]: 3, [K.steps]: 441 }));
  const described = describeRun(f, CARD, "kittyHawkDec17");
  assert.equal(described.title, "Down on the sand");
  assert.deepEqual(described.stats[2], ["Air time", "5.4 s"]);
  const text = described.lines.join("\n");
  assert.match(text, /Touched the sand 5\.4 s after leaving the rail, sinking at 12\.5 m\/s/);
  assert.equal(text.includes("after the start"), false);
});
