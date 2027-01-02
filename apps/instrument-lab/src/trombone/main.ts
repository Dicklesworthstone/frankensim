import "./studio.css";
import "./sizes.css";
import { Pictures, program, SEATS, bytes, type Event, type Metal, type Program, type Seat } from "./take.ts";
import { clock, MOVEMENTS, indexAt } from "./score.ts";
import { RATE } from "./solver.ts";
import { Transport } from "./transport.ts";
import { button, choice, key, label, node, number, pad, pressed, spelling, staff, text, waveform } from "./draw.ts";
import { scope } from "./scope.ts";
import { views, type View } from "./views.ts";
import { stage } from "./stage.ts";
import { desk } from "./play.ts";

function problem(message: string) {
  const el = node("notice");
  el.hidden = false; label(el, message);
  console.warn("Trombone", message);
}

function start(p: Program) {
  const { book, score, horn } = p, { notes, phrases } = score;
  let request = 0;
  function invalidate() { request ||= requestAnimationFrame(paint); }
  const t = new Transport(book, invalidate, problem);
  const pictures = new Pictures(book, invalidate, problem);
  const player = stage(pad("horn"), pad("still"), node("renderer"), p, invalidate);
  const play = button("play"), loop = button("loop"), bar = choice("bar"), phrase = choice("phrase");
  const mic = t.microphone.bind(t);
  const trailing = t.trailing.bind(t);
  const slider = node<HTMLInputElement>("scrub"), speed = choice("speed"), swap = button("swap"), seat = choice("seat");
  let live: ReturnType<typeof desk> | undefined;
  function freeze(time: number) {
    if (live?.live) { live.frozen(time); return; }
    t.pause(); seek(time); inspect(true);
  }
  const scopes = scope(invalidate, freeze, () => player.field!.tap);
  const lenses = views(player, p, scopes.select, n => {
    if (live?.live) { live.play(n); return; }
    t.loop = undefined;
    seek(t.playing ? n.start : n.start + Math.min(.15, (n.end - n.start) * .4));
  }, freeze);

  // A bar owns its pickup and the silence before the next attack. Keep
  // the movement boundary through gaps where there is only a piano in
  // the reference. Rehearsal bar numbers restart in each movement.
  const bars = notes.filter((n, i) => !i || notes[i - 1]!.bar !== n.bar || notes[i - 1]!.movement !== n.movement)
    .map(n => ({ ...n, start: n.bar === 1 ? MOVEMENTS[n.movement - 1]!.start : n.start }));
  const byBar = (j: number) => ({ start: bars[j]!.start, end: bars[j + 1]?.start ?? t.length });
  const byPhrase = (j: number) => ({ start: phrases[j]!.start, end: phrases[j]!.end });
  const nearBar = (at: number) => Math.max(0, indexAt(bars, at));
  const nearPhrase = (at: number) => {
    const j = Math.max(0, indexAt(phrases, at));
    const next = phrases[j + 1];
    return next && at >= phrases[j]!.end && (next.start - at < .9 ||
      indexAt(MOVEMENTS, next.start) === indexAt(MOVEMENTS, at) && indexAt(MOVEMENTS, phrases[j]!.start) !== indexAt(MOVEMENTS, at)) ? j + 1 : j;
  };
  const nearNote = (at: number) => {
    const j = indexAt(notes, at);
    return notes[j] && notes[j]!.end > at ? notes[j]! : notes[j + 1] ?? notes.at(-1)!;
  };
  const jumps = MOVEMENTS.map(({ name, mark, start }) => {
    const b = key(name, () => { t.loop = undefined; seek(start); }, node("parts"));
    const tag = document.createElement("b"); tag.textContent = mark; b.prepend(tag);
    const group = document.createElement("optgroup"); group.label = mark + " · " + name;
    bars.forEach((n, j) => { if (MOVEMENTS[n.movement - 1]!.start === start) group.append(new Option("Bar " + n.bar, String(j))); });
    bar.append(group);
    return b;
  });
  phrases.forEach((p, i) => phrase.add(new Option(clock(p.start) + "  " + p.title, String(i))));
  const mics = Object.keys(SEATS) as Seat[];
  for (const s of mics) seat.add(new Option(SEATS[s], s));
  let loopKind = "", find: AbortController | undefined;
  function cancelSearch() {
    find?.abort(); find = undefined; button("close").disabled = false;
  }
  function seek(time: number) {
    cancelSearch();
    t.seek(time);
    if (!t.loop) loopKind = "";
    t.prepare(); invalidate();
  }
  function jumpBar(j: number) {
    if (j < 0 || j >= bars.length) return;
    if (t.loop && loopKind === "Bar") t.repeat(byBar(j));
    else { t.loop = undefined; loopKind = ""; }
    seek(bars[j]!.start);
  }
  function jumpPhrase(j: number) {
    if (j < 0 || j >= phrases.length) return;
    if (t.loop && loopKind === "Phrase") t.repeat(byPhrase(j));
    else { t.loop = undefined; loopKind = ""; }
    seek(phrases[j]!.start);
  }
  function repeat(kind: string) {
    loopKind = kind;
    t.repeat(kind === "Bar" ? byBar(nearBar(t.time)) : kind === "Phrase" ? byPhrase(nearPhrase(t.time)) : undefined);
  }
  function toggle() {
    cancelSearch(); node("notice").hidden = true;
    if (t.playing) t.pause(); else t.play();
  }
  play.disabled = false;
  play.onclick = toggle;
  loop.onclick = () => repeat(!t.loop ? "Bar" : loopKind === "Bar" ? "Phrase" : "");
  button("repeat").onclick = () => repeat(t.loop && loopKind === "Phrase" ? "" : "Phrase");
  bar.onchange = () => jumpBar(+bar.value);
  phrase.onchange = () => jumpPhrase(+phrase.value);
  button("prev").onclick = () => jumpBar(nearBar(t.time) - 1);
  button("next").onclick = () => jumpBar(nearBar(t.time) + 1);
  let seekAt = (x: number) => x;
  pad("staff").onclick = e => {
    const time = seekAt(e.offsetX);
    const n = nearNote(time);
    seek(Math.abs(n.start - time) < .14 ? n.start : time);
  };
  slider.max = String(t.length);
  slider.oninput = () => seek(+slider.value);
  let desired: Metal = t.metal, switchNumber = 0;
  async function change() {
    const id = ++switchNumber;
    cancelSearch();
    const next = seat.value as Seat;
    swap.setAttribute("aria-busy", "true");
    await t.choose(desired, next);
    if (switchNumber !== id) return;
    swap.removeAttribute("aria-busy");
    seat.value = t.seat; desired = t.metal; invalidate();
  }
  seat.onchange = () => live?.live ? live.listen() : change();
  swap.onclick = () => {
    if (live?.live) { live.swap(); return; }
    desired = desired === "gold" ? "brass" : "gold";
    void change();
  };
  function inspect(open: boolean) {
    button("inspect").setAttribute("aria-expanded", String(open)); node("steps").hidden = !open;
    invalidate();
  }
  function pace(multiplier: number) {
    // Non-integer option values have leading dots in the markup.
    speed.selectedIndex = Array.from(speed.options).findIndex(opt => +opt.value === multiplier);
    if (multiplier < .25) inspect(true);
    t.pace(multiplier);
  }
  speed.onchange = () => pace(+speed.value);
  button("slow").onclick = () => pace(t.silent ? 1 : 1 / 400);
  button("inspect").onclick = () => {
    const open = !!node("steps").hidden;
    if (!open && t.silent) pace(1);
    inspect(open);
  };
  function step(direction: number) {
    t.pause(); inspect(true);
    seek((Math.round(t.time * RATE) + direction * +choice("quantum").value) / RATE);
  }
  button("back").onclick = () => step(-1);
  button("forward").onclick = () => step(1);
  button("attack").onclick = () => { t.pause(); seek(nearNote(t.time).start); };
  button("middle").onclick = () => {
    const n = nearNote(t.time); t.pause(); seek((n.start + n.end) / 2);
  };
  button("close").onclick = async () => {
    t.pause(); cancelSearch();
    const ctl = find = new AbortController(), at = t.time;
    button("close").disabled = true;
    const next = nearNote(at);
    node("notice").hidden = true;
    try {
      const contact = await pictures.nextContact(t.metal, Math.max(at, next.start - .07), next.end + 1, ctl.signal);
      if (find !== ctl) return;
      if (contact != null) seek(contact);
      else problem("No full closure near this note. Try another attack.");
    } catch (e) { if (!ctl.signal.aborted) problem(String(e)); }
    finally { if (find === ctl) cancelSearch(); }
  };
  const expand = (on: boolean) => {
    document.body.classList.toggle("expanded", on);
    pressed(button("pop"), on);
    const title = on ? "Exit expanded view" : "Expand studio";
    button("pop").setAttribute("aria-label", title);
    button("pop").title = title;
    invalidate();
  };
  button("pop").onclick = () => expand(!document.body.classList.contains("expanded"));
  window.addEventListener("keydown", e => {
    if (e.key === "Escape") { expand(false); return; }
    if (live?.live) return;
    if (e.altKey || e.ctrlKey || e.metaKey || (e.target as Element)?.matches("input,button,select,a,textarea,[contenteditable]")) return;
    if (e.code === "Space" && !e.repeat) toggle();
    else if (e.key === "ArrowRight") jumpBar(nearBar(t.time) + 1);
    else if (e.key === "ArrowLeft") jumpBar(nearBar(t.time) - 1);
    else if (e.key === "." || e.key === ",") step(e.key === "." ? 1 : -1);
    else return;
    e.preventDefault();
  });

  const stops: [number, View, string, string][] = [
    [.57, "horn", "A single breath", "Hear the first A grow. The hand rocks a few millimetres while the lips open and close hundreds of times."],
    [82.69, "slide", "Almost no slide", "Watch the quick turn between B and D. Two nearby stops on different partials save the hand a long dash."],
    [91.25, "bore", "The long way round", "Follow the low A round the crook in the Allegro. Pause and step to see a pressure crest travel along the two legs."],
    [133.08, "mouth", "Inside an ornament", "The lower E in this little shake lasts less than a tenth of a second. Try slow motion and look for lip contact in the gap trace."],
    [202.04, "bell", "A moving bell", "Choose one of the bending modes to see its share of the movement. Switch to gold and look for a change in frequency."],
    [248.42, "slide", "The high point", "Notice how the slide turns back while the line climbs. Switch to the player’s seat to hear the return from the room."],
  ];
  for (const [at, view, name, detail] of stops) {
    const b = key("", () => {
      t.loop = undefined; seek(at); lenses.select(view); node("studio").scrollIntoView();
    }, node("stops"));
    const heading = document.createElement("strong"), mark = document.createElement("b");
    heading.textContent = name; mark.textContent = clock(at) + "   ↗";
    b.append(mark, heading, detail);
  }
  text("material", "Slide mass rises from " + number(horn.metals.brass.load * 1000, 0) + " to " +
    number(horn.metals.gold.load * 1000, 0) + " g. The lowest axisymmetric mode moves from " +
    number(horn.metals.brass.modes[0]!.hz) + " to " + number(horn.metals.gold.modes[0]!.hz) + " Hz.");

  const envelopes = new Map<string, Uint16Array>();
  let lastEnvelope = "", lastTick = "", lastSize = 0;
  let lastPrepare = -1, lastPlaying: boolean | undefined;
  function paint() {
    request = 0;
    if (live?.live) { live.draw(); return; }
    const at = t.time, m = t.metal, music = t.playing;
    const sample = Math.round(at * RATE);
    const now = indexAt(notes, at), n = notes[now]?.end! > at ? notes[now] : undefined;
    const j = nearBar(at), part = indexAt(MOVEMENTS, at), a = nearPhrase(at), reading = phrases[a]!;
    const magnified = !music && (at > 0 || !node("steps").hidden) || t.silent;
    const frame = pictures.at(m, at, magnified, music);
    if (Math.abs(at - lastPrepare) > .4 || lastPrepare < 0) { t.prepare(at); lastPrepare = at; }
    player.layers.rms = !magnified || !frame?.detail;
    lenses.prepare(m);
    player.draw(frame, m, music);
    lenses.draw(frame, n, trailing, t.seat);
    scopes.draw(at, frame, mic, magnified && !node("steps").hidden ? .012 : .024);
    if (lastPlaying !== music) {
      lastPlaying = music;
      label(play.querySelector("span")!, music ? "Pause" : "Play");
      play.querySelector("path")!.setAttribute("d", music ? "M4 2H8V18H4ZM12 2H16V18H12Z" : "M4 2L18 10L4 18Z");
    }
    const wave = pad("wave"), file = book.takes[m].audio[t.seat].envelope;
    if (lastEnvelope !== file) {
      lastEnvelope = file; lastTick = "";
      if (!envelopes.has(file)) void bytes(file).then(data => {
        envelopes.set(file, new Uint16Array(data)); invalidate();
      }).catch(e => problem(String(e)));
    }
    const image = envelopes.get(file), cursor = (at / t.length * 100).toFixed(4) + "%";
    const pixel = Math.round(at / t.length * wave.clientWidth) + "/" + (t.loop ? t.loop.start + "/" + t.loop.end : "");
    if (image && (lastTick !== pixel || wave.clientWidth !== lastSize)) {
      lastSize = wave.clientWidth; lastTick = pixel;
      waveform(wave, image, at, t.length, t.loop);
    }
    node("hand").style.left = cursor;
    slider.value = String(at);
    slider.setAttribute("aria-valuetext", clock(at));
    text("elapsed", clock(at)); text("tick", "Sample " + sample.toLocaleString("en-US"));
    text("pitch", n ? spelling(n.pitch) : "–");
    text("position", n ? "Pos. " + n.number : "Rest");
    seekAt = staff(pad("staff"), notes, at, n ? now : -1);
    if (bar.value !== String(j)) bar.value = String(j);
    button("prev").disabled = j === 0; button("next").disabled = j === bars.length - 1;
    if (phrase.value !== String(a)) phrase.value = String(a);
    jumps.forEach((el, i) => pressed(el, i === part));
    text("phraseTitle", reading.title + "   /   " + reading.marks);
    text("phraseText", reading.reading);
    label(swap.querySelector("span")!, m === "brass" ? "Try 14K gold" : "Return to brass");
    pressed(swap, m === "gold");
    pressed(loop, !!t.loop);
    label(loop.querySelector("span")!, t.loop ? loopKind || "Note" : "Loop");
    pressed(button("repeat"), !!t.loop && loopKind === "Phrase");
    text("slow", t.silent ? "Normal speed" : "1/400× silent");
    const status = t.buffering ? "Loading sound…" : !frame ? "Loading the instrument…" : player.loading;
    node("busy").hidden = !status; text("busy", status);
    if (music) invalidate();
  }
  window.addEventListener("resize", invalidate);
  document.addEventListener("visibilitychange", invalidate);
  document.fonts.ready.then(invalidate);
  live = desk({
    program: p, stage: player, lenses, scopes, paint: invalidate,
    atRest: m => pictures.at(m, 0, false, false),
    recital: () => ({ metal: t.metal, seat: t.seat }),
    stop() {
      cancelSearch(); t.cancelChoice(); t.pause();
      switchNumber++; swap.removeAttribute("aria-busy");
    },
    back() {
      desired = t.metal; seat.value = t.seat;
      t.prepare(); invalidate();
    },
  });
  const params = new URLSearchParams(location.search);
  lenses.open(params);
  if (!live.live) {
    const at = Number(params.get("t"));
    if (at > 0 && at < t.length) seek(at);
    else t.prepare();
  }
  player.prepare(() => !t.playing && !live?.live);
  invalidate();
}

program().then(start).catch(error => {
  node("busy").hidden = true;
  problem("Couldn’t open the trombone. " + String(error));
});
