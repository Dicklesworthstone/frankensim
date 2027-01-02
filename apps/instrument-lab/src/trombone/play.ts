import "./play.css";
import { BODY, TIP, type Event, type Metal, type Program, type Seat, type Snapshot } from "./take.ts";
import { RATE } from "./solver.ts";
import { keys } from "./keys.ts";
import { Session } from "./session.ts";
import { natural, type Touch } from "./improvise.ts";
import { clamp } from "./positions.ts";
import { button, choice, label, node, number, pressed, text } from "./draw.ts";
import type { Memory } from "./monitor.ts";
import type { Stage } from "./stage.ts";
import type { scope } from "./scope.ts";
import type { views } from "./views.ts";

// Find the first strong recurrence of the *measured pressure*, independent
// of the requested pitch. Don't report a period for silence or a transient.
export function pitch(frame: Snapshot) {
  const a = frame.trace("tip", TIP.cup, .062).values;
  const factor = 6, n = Math.floor(a.length / factor);
  const z = new Float32Array(n);
  let power = 0;
  for (let i = 0; i < n; i++) {
    let v = 0;
    for (let k = 0; k < factor; k++) v += a[i * factor + k]!;
    z[i] = v / factor;
    if (i > n * .7) power += z[i]! ** 2;
  }
  if (power < n * .3 * 45 ** 2) return;
  const scores = new Float64Array(121);
  let winner = 0, best = .635;
  for (let lag = 10; lag < scores.length; lag++) {
    let ab = 0, norm = 0;
    for (let j = n - 310; j < n; j++) {
      const x = z[j]!, y = z[j - lag]!;
      ab += x * y; norm += x * x + y * y;
    }
    scores[lag] = norm ? 2 * ab / norm : 0;
    const i = lag - 1, value = scores[i]!;
    if (lag > 11 && value > scores[lag]! && value > scores[i - 1]! && value > best) {
      winner = i; best = value + .085;
    }
  }
  if (!winner) return;
  const l = scores[winner - 1]!, r = scores[winner + 1]!;
  return RATE / factor / (winner + .5 * (l - r) / (l + r - 2 * scores[winner]!));
}

type Studio = { program: Program; stage: Stage; lenses: ReturnType<typeof views>; scopes: ReturnType<typeof scope>;
  atRest(metal: Metal): Snapshot | undefined;
  paint(): void; recital(): { metal: Metal; seat: Seat }; stop(): void; back(): void };

export function desk(o: Studio) {
  let live = false, metal: Metal = "brass", seat: Seat = "stalls";
  let session: Session | undefined, loading = 0, free = false;
  let c: Touch = { ...natural }, lastMeter = -10, failure = false;
  let freeze: Memory | undefined, cursor = 0, slow = 0;
  const action = (s: string) => text("action", s);
  const liveStatus = () => action("Live · 48 kHz · " + session!.memory!.layout.cells + " cells");
  const startButton = button("startLive"), swap = button("swap"), mic = choice("seat");
  const practice = button("practice"), track = node<HTMLInputElement>("manual");
  const history = node<HTMLInputElement>("history");
  const sliders = ["air", "tension", "width", "sway"] as const;
  const controls = ["fixed", "slur"] as const;
  function redraw() { if (live) o.paint(); }
  function say(s: string) {
    text("held", s);
    node("held").title = s;
  }
  function unlock() {
    freeze = undefined; slow = 0;
    node("capture").hidden = true;
    pressed(button("freeze"), false); text("freeze", "Freeze view");
    lastMeter = -10;
    redraw();
  }
  function frozen(at?: number) {
    if (!session?.memory || !session.ready) return;
    freeze ??= session.memory.keep();
    cursor = clamp(at == null ? session.sample : Math.round(at * RATE), freeze.first, freeze.last);
    history.min = String(freeze.first); history.max = String(freeze.last);
    history.value = String(cursor);
    slow = 0;
    node("capture").hidden = false;
    pressed(button("freeze"), true); text("freeze", "Live view");
    lastMeter = -10;
    redraw();
  }
  history.oninput = () => frozen(+history.value / RATE);
  button("earlier").onclick = () => frozen((cursor - 1) / RATE);
  button("later").onclick = () => frozen((cursor + 1) / RATE);
  button("scan").onclick = () => { slow = slow ? 0 : performance.now(); redraw(); };
  button("freeze").onclick = () => freeze ? unlock() : frozen();

  const input = keys({
    available: () => live && !failure, ready: () => !!session?.ready, start,
    say, send(cmd, stamp) {
      if ("press" in cmd) unlock();
      if ("lift" in cmd) say("Released");
      session?.command(cmd, stamp);
    },
    silence() {
      session?.command({ quiet: true });
      say("Released");
    },
  });

  function update() {
    c.slide = free ? Number(track.value) / 1000 : undefined;
    for (const id of controls) pressed(button(id), c[id]);
    for (const id of sliders) {
      const control = node<HTMLInputElement>(id);
      control.value = String(c[id] * 100);
      control.title = control.value + "%";
      control.setAttribute("aria-valuetext", control.title);
    }
    pressed(button("auto"), !free);
    session?.command({ controls: c });
    redraw();
  }
  for (const id of sliders) {
    const el = node<HTMLInputElement>(id);
    el.oninput = () => { c[id] = +el.value / 100; update(); };
  }
  for (const id of controls) button(id).onclick = () => { c[id] = !c[id]; update(); };
  track.oninput = () => { free = true; unlock(); update(); };
  for (let i = 0; i < 7; i++) {
    const el = document.createElement("i");
    el.textContent = String(i + 1);
    el.style.left = Math.min(100, 1480 * (2 ** (i / 12) - 1) / 6.05) + "%";
    track.nextElementSibling!.append(el);
  }
  button("auto").onclick = () => { free = !free; update(); };
  button("natural").onclick = () => { c = { ...natural }; free = false; update(); };

  function close(preserve = false) {
    clearTimeout(loading);
    session?.close(); session = undefined;
    if (!preserve) input.panic();
    unlock();
    text("load", ""); text("tuner", ""); text("reach", "");
  }
  function status() {
    const working = !!session && !session.ready;
    startButton.hidden = !!session;
    mic.disabled = swap.disabled = working;
    button("freeze").disabled = !session?.ready;
    node("keyboard").setAttribute("aria-disabled", String(failure));
    for (const b of node("keyboard").querySelectorAll("button")) b.disabled = failure;
    pressed(swap, metal === "gold");
    label(swap.querySelector("span")!, metal === "brass" ? "Try 14K gold" : "Return to brass");
    mic.value = seat;
    redraw();
  }
  function fail(reason: string) {
    close();
    failure = true;
    text("startLive", "Retry audio");
    action(reason + ". Choose Retry audio.");
    status();
  }
  function start() {
    if (session || !live) return;
    failure = false;
    say("Opening…");
    action("Preparing lungs, column and room…");
    try {
      session = new Session(o.program, metal, seat, {
        changed: redraw, fail,
        ready() {
          clearTimeout(loading);
          say("Play a key");
          liveStatus();
          status();
          update();
          input.ready();
        },
      });
      loading = window.setTimeout(() => fail("Audio did not start"), 18000);
      status();
    } catch (e) { fail(e instanceof Error ? e.message : String(e)); }
  }
  startButton.onclick = start;

  function enter(user: boolean) {
    if (live) return;
    o.stop();
    ({ metal, seat } = o.recital());
    live = true; failure = false;
    document.title = "Play the trombone live | FrankenSim";
    document.body.classList.add("live");
    for (const id of ["liveTitle", "desk", "playGuide", "connect"]) node(id).hidden = false;
    node("notice").hidden = true;
    node<HTMLAnchorElement>("guideLink").href = "#playGuide"; text("guideLink", "Playing guide");
    pressed(practice, true);
    label(practice.querySelector("small")!, "Marcello · 4:54"); label(practice.querySelector("strong")!, "Back to recital");
    say("Play a key"); text("startLive", "Enable audio");
    action("Choose Enable audio or play a key.");
    input.enable(); status();
    if (user) start();
    o.lenses.select(o.lenses.view);
    if (matchMedia("(max-width:760px)").matches && user) node("settings").scrollIntoView();
  }
  function leave() {
    if (!live) return;
    live = false;
    document.title = "Trombone · Marcello’s Sonata No. 3 in A minor | FrankenSim";
    input.disable(); close();
    document.body.classList.remove("live");
    for (const id of ["liveTitle", "desk", "playGuide", "connect"]) node(id).hidden = true;
    node<HTMLAnchorElement>("guideLink").href = "#guide"; text("guideLink", "Listening guide");
    pressed(practice, false);
    label(practice.querySelector("small")!, "Live · Keys & MIDI"); label(practice.querySelector("strong")!, "Play it yourself");
    mic.disabled = swap.disabled = false;
    o.lenses.select(o.lenses.view);
    o.back();
  }
  practice.disabled = false;
  practice.onclick = () => {
    if (live) leave(); else enter(true);
    const url = new URL(location.href);
    if (live) url.searchParams.set("play", "1"); else url.searchParams.delete("play");
    window.history.replaceState(window.history.state, "", url);
  };
  window.addEventListener("pagehide", leave);

  function draw() {
    const s = session, clock = s?.clock;
    const memory = freeze ?? s?.memory;
    if (slow && freeze) {
      const now = performance.now();
      cursor = Math.min(freeze.last, cursor + (now - slow) * RATE / 400000);
      slow = cursor < freeze.last ? now : 0;
      history.value = String(Math.round(cursor));
    }
    const end = freeze ? Math.round(cursor) : s?.sample ?? 0;
    const tab = o.lenses.view;
    const frame = memory?.at(end, !!freeze, tab === "bell" || tab === "bore" || tab === "study");
    const moving = !!(freeze ? slow : s?.awake);
    o.stage.layers.rms = !freeze;
    o.lenses.prepare(metal);
    const study = tab === "mouth" || tab === "person" || tab === "breath" || tab === "bore" || tab === "bell";
    o.stage.draw(frame ?? (!s && study ? o.atRest(metal) : undefined), metal, moving, true);
    o.lenses.draw(frame, memory?.note(end), (t, n, side) => memory?.microphone(t, n, side, false), seat);
    const t = frame?.time ?? 0;
    o.scopes.draw(t, frame, (time, length, side) => memory?.microphone(time, length, side, !!freeze), freeze ? .012 : .028);
    if (frame) {
      const x = frame.body[BODY.actual]! * 1000;
      if (!free) track.value = String(x);
      text("reach", number(x, 0) + " mm");
      if (Math.abs(t - lastMeter) > .052 || !moving) {
        const f = pitch(frame);
        text("tuner", f ? number(f) + " Hz" : "— Hz");
        lastMeter = t;
      }
    }
    if (freeze) {
      button("earlier").disabled = cursor <= freeze.first;
      button("later").disabled = button("scan").disabled = cursor >= freeze.last;
      pressed(button("scan"), !!slow);
      text("scan", slow ? "Pause" : "1/400×");
    }
    if (clock) text("load", number(clock.delay * 1000, 0) + " ms queue · " +
      number(clock.load * 100, 0) + "% of real time · " + clock.gaps + (clock.gaps === 1 ? " gap" : " gaps"));
    node("busy").hidden = !o.stage.loading;
    text("busy", o.stage.loading);
    if (moving) redraw();
  }
  if (new URL(location.href).searchParams.has("play")) enter(false);
  return {
    get live() { return live; }, draw, frozen,
    play(n: Event) {
      c = { ...natural }; free = false; update(); input.play(n.midi, n.partial, 1350);
    },
    swap() {
      close(true); metal = metal === "gold" ? "brass" : "gold"; start();
    },
    async listen() {
      const next = mic.value as Seat;
      if (!session) { seat = next; return; }
      try {
        if (await session.listen(next)) {
          seat = next;
          liveStatus();
          redraw();
        }
      }
      catch (e) { mic.value = seat; action(String(e)); }
    },
  };
}
