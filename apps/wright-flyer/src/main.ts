// First Flight — app entry. The page decides nothing physical: it builds the
// scene, starts the engine with a scenario, forwards the pilot's two controls,
// and draws what the engine reports.

import { QosGovernor, type PresentationProfile } from "./qos.ts";
import { createFlyerScene, toggleSound, type CameraMode, type FlyerScene } from "./flyerScene.ts";
import { createHud, type Hud } from "./hud.ts";
import { EngineClient, outOfSite } from "./kernel/engineClient.ts";
import { SCENARIO_INFO, launchFromParams, type Launch } from "./kernel/protocol.ts";
import { smoothView, viewFromSnapshot, type FlightView } from "./flightView.ts";
import "./styles.css";

const MPS_TO_MPH = 2.2369362920544;

function main(): void {
  const app = document.getElementById("app");
  const ui = document.getElementById("ui");
  if (app === null || ui === null) {
    throw new Error("First Flight needs an #app and a #ui element.");
  }
  let launch: Launch = launchFromParams(new URLSearchParams(window.location.search));
  const siteFor = (scenario: keyof typeof SCENARIO_INFO): { huffman: boolean; railLengthM: number } => ({
    huffman: SCENARIO_INFO[scenario].site === "huffman",
    railLengthM: SCENARIO_INFO[scenario].railLengthM,
  });
  // A pilot whose system asks for less motion gets a camera that keeps still.
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  /** In place of a blank page when the browser cannot draw the diorama: no WebGL, or a context it refused. */
  const sayUndrawable = (err: unknown): void => {
    const box = document.createElement("div");
    box.className = "fatal";
    box.setAttribute("role", "alert");
    const lead = document.createElement("b");
    lead.textContent = "This browser cannot draw the flight. ";
    const detail = document.createElement("span");
    detail.textContent = `${err instanceof Error ? err.message : String(err)} Try another browser, or turn on hardware acceleration, and reload the page.`;
    ui.replaceChildren(box);
  };
  let scene: FlyerScene;
  try {
    scene = createFlyerScene(app, siteFor(launch.scenario));
  } catch (err) {
    sayUndrawable(err);
    return;
  }
  scene.setReducedMotion(motionQuery.matches);
  motionQuery.addEventListener("change", (e: MediaQueryListEvent) => scene.setReducedMotion(e.matches));
  /** The presentation profile last chosen by the quality governor, to give a rebuilt scene at once. */
  let profile: PresentationProfile | null = null;
  const adoptScene = (next: FlyerScene): void => {
    scene = next;
    scene.setReducedMotion(motionQuery.matches);
    if (profile !== null) {
      scene.applyQuality(profile);
    }
    scene.resize(app.clientWidth, app.clientHeight);
  };
  let camera: CameraMode = "chase";
  let trimCanardRad = 0;
  let target: FlightView | null = null;
  let view: FlightView | null = null;
  let running = false;
  let ended = false;
  let userPaused = false;
  let engineStepMs = 35;

  const startRun = (): void => {
    ended = false;
    running = true;
    userPaused = false;
    // The last run's pose belongs to it: until the new engine's first state lands, the scene shows the Flyer
    // where it waits, not where the last flight left it.
    target = null;
    view = null;
    hud.setPaused(false);
    hud.resetControls();
    hud.showRun(launch.scenario);
    // The scene forgets the last run: its dolly, the release, the landing and the look round the wreck.
    scene.reset();
    scene.setEnded(false);
    scene.setCamera(camera);
    client.start(launch.scenario, launch.headwindMps, launch.assist, launch.gustSeed);
  };

  /** Pause while the tab is hidden: an aircraft nobody is watching must not fly on. */
  const syncPause = (): void => {
    if (running && !ended) {
      client.setPaused(userPaused || document.hidden);
    }
  };

  /** Keep the address a link to this launch: the launch, its wind and the assist, as they stand now. */
  const syncUrl = (): void => {
    const url = new URL(window.location.href);
    url.searchParams.set("launch", launch.scenario);
    url.searchParams.set("wind", String(launch.headwindMps * MPS_TO_MPH));
    url.searchParams.set("assist", launch.assist ? "1" : "0");
    if (launch.gustSeed === null) url.searchParams.delete("gust");
    else url.searchParams.set("gust", launch.gustSeed.toString());
    window.history.replaceState(null, "", url);
  };

  const hud: Hud = createHud(ui, {
    onInput: (canardOffsetRad, warpRad) => client.input(canardOffsetRad, warpRad),
    onFly: startRun,
    onAssist: (on) => {
      launch = { ...launch, assist: on };
      hud.setAssist(on);
      client.setAssist(on);
      syncUrl();
    },
    onCamera: (mode) => {
      camera = mode;
      // Picking a camera ends the look round the stopped machine: that camera's own view takes over.
      if (ended) {
        scene.setEnded(false);
      }
      scene.setCamera(mode);
      hud.setCamera(mode);
    },
    onPause: (on) => {
      userPaused = on;
      hud.setPaused(on);
      syncPause();
    },
    onRestart: startRun,
    onConditions: (change) => {
      const nextSite = siteFor(change.scenario);
      if (nextSite.huffman !== (SCENARIO_INFO[launch.scenario].site === "huffman")) {
        // The other site is other ground: the whole diorama is built again, and the old one is let go only
        // once the new one stands.
        let next: FlyerScene;
        try {
          next = createFlyerScene(app, nextSite);
        } catch (err) {
          hud.showFatal(`The other site's ground could not be drawn: ${err instanceof Error ? err.message : String(err)} `);
          return;
        }
        scene.dispose();
        adoptScene(next);
      }
      launch = { ...change, assist: launch.assist };
      target = null;
      view = null;
      syncUrl();
      startRun();
    },
    onToggleSound: toggleSound,
  });

  const client = new EngineClient({
    onReady(info) {
      trimCanardRad = info.trimCanardRad;
      hud.setCard(info.card, info.scenario);
      target = viewFromSnapshot(info.first, scene.launch);
      view = target;
      hud.update(info.first, 0);
      console.info(
        JSON.stringify({ suite: "wright-flyer-app", stage: "engine-ready", scenario: info.scenario, tick0Digest: client.receipt() }),
      );
    },
    onSnapshot(snapshot, facts, stepMs) {
      target = viewFromSnapshot(snapshot, scene.launch);
      engineStepMs = stepMs;
      hud.update(snapshot, stepMs);
      if (!ended && facts.ended === null && outOfSite(snapshot)) {
        ended = true;
        client.setPaused(true);
        scene.setEnded(true);
        hud.showResult({ ...facts, ended: { outOfSite: true, timeS: snapshot.timeS } }, launch.scenario);
        console.info(
          JSON.stringify({
            suite: "wright-flyer-app",
            stage: "flight-ended",
            outcome: "out-of-site",
            timeS: snapshot.timeS,
            xM: snapshot.posNed[0],
            digest: client.receipt(),
            snapshots: client.snapshotCount(),
          }),
        );
        return;
      }
      if (facts.ended !== null && !ended) {
        ended = true;
        client.setPaused(true);
        scene.setEnded(true);
        hud.showResult(facts, launch.scenario);
        console.info(
          JSON.stringify({
            suite: "wright-flyer-app",
            stage: "flight-ended",
            outcome: snapshot.outcome,
            timeS: snapshot.timeS,
            xM: snapshot.posNed[0],
            digest: client.receipt(),
            snapshots: client.snapshotCount(),
          }),
        );
      }
    },
    onRefusal(_message, facts) {
      if (!ended) {
        ended = true;
        scene.setEnded(true);
        hud.showResult(facts, launch.scenario);
        console.info(
          JSON.stringify({
            suite: "wright-flyer-app",
            stage: "engine-refusal",
            digest: client.receipt(),
            snapshots: client.snapshotCount(),
          }),
        );
      }
    },
    onFatal(message) {
      hud.showFatal(message);
      console.error(JSON.stringify({ suite: "wright-flyer-app", stage: "engine-fatal", message }));
    },
  });

  hud.setAssist(launch.assist);
  hud.setWind(launch.headwindMps, launch.gustSeed);
  hud.setCamera("chase");
  hud.showWelcome();
  scene.setCamera("arrival");
  document.addEventListener("visibilitychange", syncPause);

  // Presentation-only quality governor: pixel ratio, particles and shadows.
  const qos = new QosGovernor();
  let lastMs = performance.now();
  const frame = (nowMs: number): void => {
    // The first rAF timestamp can precede setup; a negative dt is clamped, not thrown.
    const frameMs = Math.max(0, nowMs - lastMs);
    lastMs = nowMs;
    const dtS = Math.min(0.25, frameMs / 1000);
    const q = qos.sample(frameMs);
    profile = q.profile;
    if (q.changed) {
      scene.applyQuality(q.profile);
    }
    hud.frame(dtS, view === null ? null : view.canardRad, trimCanardRad);
    if (target !== null) {
      // The pose is one engine step old when it lands: ease toward it over about a step.
      view = view === null ? target : smoothView(view, target, dtS, 1.2 * (engineStepMs / 1000));
    }
    scene.render(dtS, view, launch.headwindMps);
    requestAnimationFrame(frame);
  };

  const resize = (): void => scene.resize(app.clientWidth, app.clientHeight);
  window.addEventListener("resize", resize);
  resize();
  requestAnimationFrame(frame);
}

main();
