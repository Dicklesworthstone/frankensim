// First Flight — app entry. The page decides nothing physical: it builds the
// scene, starts the engine with a scenario, forwards the pilot's two controls,
// and draws what the engine reports.

import { PROFILES, QosGovernor, type PresentationProfile } from "./qos.ts";
import { createFlyerScene, toggleSound, type CameraMode, type FlyerScene } from "./flyerScene.ts";
import { designIntoParams, looksAlike } from "./design.ts";
import { createDesignControls } from "./designPanel.ts";
import { createHud, type Hud } from "./hud.ts";
import { EngineClient } from "./kernel/engineClient.ts";
import { SCENARIO_INFO, launchFromParams, windInAddress, type Launch, type StepInput } from "./kernel/protocol.ts";
import { decodeFlight, encodeFlight, type FlightRecord, FlightReplay, type SharedFlight } from "./flightRecord.ts";
import { createReplayBar, createWhyPanel } from "./flightReport.ts";
import { createAirPanel } from "./air/airPanel.ts";
import { smoothView, viewFromSnapshot, type FlightView } from "./flightView.ts";
import { readPorpoise } from "./porpoise.ts";
import "./styles.css";

function main(): void {
  const app = document.getElementById("app");
  const ui = document.getElementById("ui");
  if (app === null || ui === null) {
    throw new Error("First Flight needs an #app and a #ui element.");
  }
  // A flight in the address (`#flight=`) is flown again from its inputs, on its own launch. It stands after the
  // `#`, which a browser keeps to itself: no server sees or cuts a long one.
  const linkText = new URLSearchParams(window.location.hash.slice(1)).get("flight");
  const linked: SharedFlight | null = linkText === null ? null : decodeFlight(linkText);
  const initialParams = new URLSearchParams(window.location.search);
  const compactDevice =
    (typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches) ||
    Math.min(window.innerWidth, window.innerHeight) <= 500;
  // Smithsonian museum wing scan loads in ~1.1 s on desktop (< 2 s budget) so it defaults ON there,
  // and stays an opt-in setting in Conditions (or ?hero=1) on compact/mobile devices.
  const heroParam = initialParams.get("hero");
  const heroDefault = !compactDevice;
  let heroWings = heroParam !== null ? heroParam !== "0" : heroDefault;
  let launch: Launch = linked?.launch ?? launchFromParams(initialParams);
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
    scene = createFlyerScene(app, siteFor(launch.scenario), launch.design, { heroWings });
  } catch (err) {
    sayUndrawable(err);
    return;
  }
  scene.setReducedMotion(motionQuery.matches);
  motionQuery.addEventListener("change", (e: MediaQueryListEvent) => scene.setReducedMotion(e.matches));
  /** The presentation profile last chosen by the quality governor, to give a rebuilt scene at once. */
  let profile: PresentationProfile | null = compactDevice ? PROFILES.critical : null;
  if (profile !== null) {
    scene.applyQuality(profile);
  }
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
  let drawable = false;
  let engineStepMs = 35;
  /** The last finished flight, and its replay while one is on. */
  let record: FlightRecord | null = null;
  let replay: FlightReplay | null = null;
  /** The recorded inputs the engine is flying now, and the link they came from. */
  let script: StepInput[] | null = null;
  let repeated: SharedFlight | null = null;

  /** Launch for the pilot, or fly recorded inputs: a link's, or the pilot's own. */
  const startRun = (inputs: StepInput[] | null = null, from: SharedFlight | null = null): void => {
    script = inputs;
    repeated = from;
    replay = null;
    replayBar.close();
    if (from === null) {
      syncUrl();
    }
    ended = false;
    running = true;
    userPaused = false;
    // The last run's pose belongs to it: until the new engine's first state lands, the scene shows the Flyer
    // where it waits, not where the last flight left it.
    target = null;
    view = null;
    hud.setPaused(false);
    hud.resetControls();
    hud.setAssist(launch.assist, launch.design.stabilizer);
    hud.showRun(launch.scenario, script !== null);
    // The scene forgets the last run: its dolly, the release, the landing and the look round the wreck.
    scene.reset();
    scene.setEnded(false);
    scene.setCamera(camera);
    client.start(launch, script);
    syncPause();
  };

  /** Play the last flight back, from the start or from a moment in it. */
  const watch = (fromS: number | null): void => {
    if (record === null) {
      return;
    }
    replay = new FlightReplay(record);
    if (fromS !== null) {
      replay.seek(fromS);
    }
    scene.reset();
    scene.setEnded(false);
    hud.showReplay();
    replayBar.open(replay);
  };

  /** From the replay back to the flight's result, the machine where it stopped. */
  const endReplay = (): void => {
    replay = null;
    replayBar.close();
    if (record !== null) {
      const last = record.snapshots.at(-1)!;
      target = viewFromSnapshot(last, scene.launch, record.launch.design);
      view = target;
      hud.update(last, 0);
    }
    scene.setEnded(true);
    hud.returnToResult();
  };

  /** What to say of a flight flown from recorded inputs, beside its result. */
  const repeatNote = (flown: FlightRecord): string | null => {
    if (repeated === null) {
      return script === null ? null : "Your own inputs, flown again with the assist off.";
    }
    if (flown.digest === repeated.digest) {
      return "This is the flight in the link: every number came out the same.";
    }
    return flown.engine === repeated.engine
      ? "This flight did not come out as the link's did, although the engine is the same version."
      : `The link's flight was made with engine version ${repeated.engine}. This page has ${flown.engine}, so this flight differs from it.`;
  };

  /** Pause while the tab is hidden: an aircraft nobody is watching must not fly on. */
  const syncPause = (): void => {
    if (running && !ended) {
      client.setPaused(userPaused || document.hidden || !drawable);
    }
  };

  /** A new scene is drawn once its shaders are linked, and no flight runs before it can be seen. */
  const whenDrawable = (): void => {
    const next = scene;
    drawable = false;
    app.setAttribute("aria-busy", "true");
    void next.prepare().then(() => {
      if (next === scene) {
        drawable = true;
        app.removeAttribute("aria-busy");
        syncPause();
      }
    });
  };

  /** Keep the address a link to this launch: the launch, its wind and the assist, as they stand now. */
  const syncUrl = (): void => {
    const url = new URL(window.location.href);
    url.searchParams.set("launch", launch.scenario);
    url.searchParams.set("wind", windInAddress(launch.headwindMps));
    url.searchParams.set("assist", launch.assist ? "1" : "0");
    if (launch.gustSeed === null) url.searchParams.delete("gust");
    else url.searchParams.set("gust", launch.gustSeed.toString());
    if (launch.slipstream && launch.slipstream !== "reciprocal") url.searchParams.set("wash", launch.slipstream);
    else url.searchParams.delete("wash");
    if (launch.throttle !== undefined && launch.throttle !== 1) url.searchParams.set("throttle", String(Math.round(launch.throttle * 100)));
    else url.searchParams.delete("throttle");
    if (launch.mechanicalCanard) url.searchParams.set("canardMech", "1");
    else url.searchParams.delete("canardMech");
    if (launch.boundaryLayerWind) url.searchParams.set("blWind", "1");
    else url.searchParams.delete("blWind");
    if (launch.airframeStrikes) url.searchParams.set("strikes", "1");
    else url.searchParams.delete("strikes");
    if (launch.realisticEngine) url.searchParams.set("realEng", "1");
    else url.searchParams.delete("realEng");
    if (launch.addedMass) url.searchParams.set("addedMass", "1");
    else url.searchParams.delete("addedMass");
    // Only a choice goes into the link: a phone's default must not switch the wings off on the desktop that opens it.
    if (heroWings === heroDefault) url.searchParams.delete("hero");
    else url.searchParams.set("hero", heroWings ? "1" : "0");
    designIntoParams(launch.design, url.searchParams);
    url.hash = "";
    window.history.replaceState(null, "", url);
  };

  const hud: Hud = createHud(ui, {
    onInput: (input) => client.input(input),
    onFly: () => {
      if (linked === null) startRun();
      else startRun(linked.inputs, linked);
    },
    onWatch: () => watch(null),
    onWhy: () => {
      if (record !== null) {
        why.show(record);
        whyPanel.open();
        // Drawn again now that the panel has a width.
        why.show(record);
      }
    },
    onWithoutAssist: () => {
      if (record !== null) {
        launch = { ...record.launch, assist: false };
        startRun(record.inputs.map((input) => ({ ...input, assist: false })));
      }
    },
    onCopyLink: async () => {
      if (record === null) {
        return false;
      }
      const url = new URL(window.location.href);
      url.hash = `flight=${encodeFlight(record)}`;
      window.history.replaceState(null, "", url);
      try {
        await navigator.clipboard.writeText(url.href);
        return true;
      } catch {
        // No permission, or a page without one: the address bar holds the link.
        return false;
      }
    },
    onAssist: (on) => {
      launch = { ...launch, assist: on };
      hud.setAssist(on, launch.design.stabilizer);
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
    onRestart: () => startRun(),
    onConditions: (change) => {
      const nextSite = siteFor(change.scenario);
      const otherSite = nextSite.huffman !== (SCENARIO_INFO[launch.scenario].site === "huffman");
      if (otherSite || !looksAlike(change.design, launch.design)) {
        // Other ground, or an aircraft of another shape: the whole diorama is built again, and the old one is
        // let go only once the new one stands.
        let next: FlyerScene;
        try {
          next = createFlyerScene(app, nextSite, change.design, { heroWings });
        } catch (err) {
          hud.showFatal(`The new scene could not be drawn: ${err instanceof Error ? err.message : String(err)} `);
          return;
        }
        air.attach(null);
        scene.dispose();
        adoptScene(next);
        air.attach(scene.stage);
        whenDrawable();
      }
      // On an aircraft with a stabilizer the assist is that stabilizer: fitting one switches it on.
      launch = { ...change, assist: launch.assist || (change.design.stabilizer && !launch.design.stabilizer) };
      target = null;
      view = null;
      startRun();
    },
    onThrottle: (value) => {
      launch = value === 1 ? { ...launch, throttle: undefined } : { ...launch, throttle: value };
      client.setThrottle(value);
      syncUrl();
    },
    onLeverReleased: (released) => {
      client.setLeverReleased(released);
    },
    onEngineCutout: (cut) => {
      client.setEngineCutout(cut);
    },
    onHeroWings: (enabled) => {
      heroWings = enabled;
      scene.setHeroWings(enabled);
      syncUrl();
    },
    onToggleSound: toggleSound,
  }, createDesignControls());

  const replayBar = createReplayBar(ui, endReplay);
  const why = createWhyPanel({
    onFly: (cgForwardM) => {
      launch = { ...launch, design: { ...launch.design, cgForwardM } };
      hud.setDesign(launch.design);
      startRun();
    },
    onSeek: watch,
  });
  const whyPanel = hud.addPanel(why.element);
  const air = createAirPanel(app);
  air.attach(scene.stage);
  hud.addPanel(air.element, { icon: "air", label: "Air", onOpen: () => air.opened() });

  const client = new EngineClient({
    onReady(info) {
      trimCanardRad = info.trimCanardRad;
      hud.setCard(info.card, info.scenario);
      target = viewFromSnapshot(info.first, scene.launch, launch.design);
      view = target;
      hud.update(info.first, 0);
      console.info(
        JSON.stringify({
          suite: "wright-flyer-app",
          stage: "engine-ready",
          scenario: info.scenario,
          tick0Digest: client.receipt(),
          wasmVariant: info.wasmVariant ?? "plain",
        }),
      );
    },
    onSnapshot(snapshot, _facts, stepMs, input, linkage) {
      target = viewFromSnapshot(snapshot, scene.launch, launch.design);
      engineStepMs = stepMs;
      hud.update(snapshot, stepMs, linkage);
      if (script !== null) {
        hud.setRecordedInput(input);
      }
    },
    onEnd(flown) {
      ended = true;
      record = flown;
      scene.setEnded(true);
      hud.showResult(flown, readPorpoise(flown), repeatNote(flown));
      const last = flown.snapshots.at(-1)!;
      const refused = flown.facts.ended !== null && "refusal" in flown.facts.ended;
      const left = flown.facts.ended !== null && "outOfSite" in flown.facts.ended;
      const back = flown.facts.ended !== null && "blownBack" in flown.facts.ended;
      const struck = flown.facts.ended !== null && "struck" in flown.facts.ended;
      console.info(
        JSON.stringify({
          suite: "wright-flyer-app",
          stage: refused ? "engine-refusal" : "flight-ended",
          outcome: struck ? "struck" : back ? "blown-back" : left ? "out-of-site" : last.outcome,
          timeS: last.timeS,
          xM: last.posNed[0],
          engine: flown.engine,
          digest: flown.digest,
          snapshots: flown.snapshots.length,
        }),
      );
    },
    onUnflyable(message) {
      running = false;
      hud.showUnflyable(launch.design, message);
      console.info(JSON.stringify({ suite: "wright-flyer-app", stage: "design-refused", message }));
    },
    onFatal(message) {
      hud.showFatal(message);
      console.error(JSON.stringify({ suite: "wright-flyer-app", stage: "engine-fatal", message }));
    },
  });

  hud.setAssist(launch.assist, launch.design.stabilizer);
  hud.setWind(launch.headwindMps, launch.gustSeed, {
    slipstream: launch.slipstream,
    throttle: launch.throttle,
    mechanicalCanard: launch.mechanicalCanard,
    boundaryLayerWind: launch.boundaryLayerWind,
    airframeStrikes: launch.airframeStrikes,
    realisticEngine: launch.realisticEngine,
    addedMass: launch.addedMass,
  });
  hud.setDesign(launch.design);
  hud.setHeroWings?.(heroWings);
  hud.setCamera("chase");
  hud.showWelcome(launch.scenario, linkText === null ? null : linked === null ? "unreadable" : "flight");
  scene.setCamera("arrival");
  document.addEventListener("visibilitychange", syncPause);

  // Presentation-only quality governor: pixel ratio, particles and shadows.
  const qos = new QosGovernor(undefined, compactDevice ? "critical" : "normal");
  if (compactDevice) {
    air.setThrottle(PROFILES.critical.fieldThrottle);
  }
  let lastMs = performance.now();
  const frame = (nowMs: number): void => {
    // The first rAF timestamp can precede setup; a negative dt is clamped, not thrown.
    const frameMs = Math.max(0, nowMs - lastMs);
    lastMs = nowMs;
    if (!drawable) {
      requestAnimationFrame(frame);
      return;
    }
    const dtS = Math.min(0.25, frameMs / 1000);
    const q = qos.sample(frameMs);
    profile = q.profile;
    if (q.changed) {
      scene.applyQuality(q.profile);
      air.setThrottle(q.profile.fieldThrottle);
    }
    if (replay !== null) {
      replay.advance(dtS);
      replayBar.sync();
      const { snapshot, input } = replay.now();
      hud.setRecordedInput(input);
      hud.update(snapshot, 0);
      view = replay.view(scene.launch);
    }
    hud.frame(dtS, view === null ? null : view.canardRad, trimCanardRad);
    if (replay === null && target !== null) {
      // The pose is one engine step old when it lands: ease toward it over about a step.
      view = view === null ? target : smoothView(view, target, dtS, 1.2 * (engineStepMs / 1000));
    }
    // The air of the flight being flown, of the one that has ended, or of the one being watched again.
    const flight = replay?.record ?? client.flight();
    if (flight === null || view === null) {
      air.frame(null);
    } else {
      const index = replay?.index() ?? flight.snapshots.length - 1;
      air.frame({ flight, index, pose: viewFromSnapshot(flight.snapshots[index]!, scene.launch, flight.launch.design), drawn: view });
    }
    scene.render(dtS, view, launch);
    requestAnimationFrame(frame);
  };

  const resize = (): void => scene.resize(app.clientWidth, app.clientHeight);
  window.addEventListener("resize", resize);
  resize();
  whenDrawable();
  requestAnimationFrame(frame);
}

main();
