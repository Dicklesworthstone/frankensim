// The first E, on its own clock. Each row is a native substep, including
// the instant after impact. Never interpolate across a change of contact.
import { drawing, el } from "./oboeLab";

const steps = 5760, perMs = 288;
const rose = "#ff939a", gold = "#ffc374", teal = "#73e4cd", ink = "#e8f2ef";
const button = (name: string) => el<HTMLButtonElement>(name);

export function tipStudy(hashes: string[], unpack: (hash: string) => Promise<ArrayBuffer>, pause: () => number) {
  const panel = el<HTMLDetailsElement>("native"), choice = el<HTMLSelectElement>("nativeTake");
  const slider = el<HTMLInputElement>("substep"), body = el("nativeBody"), status = el("nativeStatus");
  const plot = el<HTMLCanvasElement>("race"), section = el<HTMLCanvasElement>("section");
  let rows: Float32Array, first = 0, last = 0, narrow = 0, peak = 0;
  let from = 0, until = steps, at = 0, generation = 0, task = 0;
  const value = (i: number, field: number) => rows[i * 9 + field]!;
  const micros = (n: number) => (1000 * n / perMs).toFixed(1) + " µs";
  const percent = (n: number) => (n * 100).toFixed(1) + "%";
  const near = () => until - from < steps;

  function slit() {
    const {ctx: c, w, h} = drawing(section);
    const gap = value(at, 0), spread = value(at, 2), open = value(at, 1);
    const start = 14, end = w - start, mid = h / 2;
    const edge = start + (end - start) * (1 - open);
    const gauge = (x: number) => Math.max(0, gap + spread * (2 * (x - start) / (end - start) - 1));
    // Equivalent slit in profile. Both sides share the same coordinate.
    const scale = (h - 54) / .00059;
    const metal = choice.selectedIndex === 2 || choice.selectedIndex === 3;
    for (const sign of [1, -1]) {
      const y = (x: number) => mid + sign * .5 * scale * gauge(x);
      const shade = c.createLinearGradient(0, mid, 0, mid + sign * (mid - 22));
      shade.addColorStop(0, metal ? "#ffe8a5" : "#f2ca95");
      shade.addColorStop(.45, metal ? "#bf7b28" : "#b57747");
      shade.addColorStop(1, metal ? "#64431e" : "#483528");
      c.beginPath();
      c.moveTo(start, mid + sign * (mid - 22));
      c.lineTo(start, y(start));
      c.lineTo(edge, y(edge));
      c.lineTo(end, y(end));
      c.lineTo(end, mid + sign * (mid - 22));
      c.fillStyle = shade;
      c.fill();
      c.strokeStyle = "#fac987";
      c.stroke();
    }
    c.fillStyle = rose;
    c.fillRect(start, mid - 2.5, edge - start, 5);
    c.font = "11px 'JetBrains Mono', monospace";
    c.fillStyle = ink;
    c.textAlign = "left";
    c.fillText("5.6 mm · height enlarged", start, 15);
    c.fillText((gauge(start) * 1e6).toFixed(1) + " µm", start, h - 6);
    c.textAlign = "right";
    c.fillText((gauge(end) * 1e6).toFixed(1) + " µm", end, h - 6);
    el("openness").textContent = percent(open) + " open";
    el("volume").textContent = "Velocity " + value(at, 3).toFixed(3) + " m/s";
  }
  function traces() {
    const {ctx: c, w, h} = drawing(plot);
    const x = (i: number) => 2 + (w - 4) * (i - from) / (until - from - 1);
    const band = (h - 18) / 3;
    c.fillStyle = "#ff939a19";
    for (let i = from; i < until; i++) {
      if (value(i, 1) === 1) continue;
      const a = i;
      while (i < until && value(i, 1) < 1) i++;
      c.fillRect(x(a), 0, x(i) - x(a), 3 * band);
    }
    c.font = "11px 'JetBrains Mono', monospace";
    function graph(j: number, col: number, k: number, max: number, title: string, unit: string, color: string) {
      const base = band * (j + 1) - 5;
      const y = (i: number) => base - (band - 26) * value(i, col) * k / max;
      c.fillStyle = "#afc6cd48";
      c.fillRect(0, base, w, 1);
      c.fillStyle = color;
      c.textAlign = "left";
      c.fillText(title, 2, band * j + 13);
      c.textAlign = "right";
      c.fillText((value(at, col) * k).toFixed(col === 5 ? 3 : 1) + " " + unit, w - 2, band * j + 13);
      c.beginPath();
      for (let i = from; i < until; i++) c.lineTo(x(i), y(i));
      c.strokeStyle = color;
      c.lineWidth = 1.4;
      c.stroke();
      c.fillStyle = ink;
      c.fillRect(x(at) - .5, j * band + 18, 1, band - 22);
      c.beginPath();
      c.arc(x(at), y(at), 3, 0, 2 * Math.PI);
      c.fill();
    }
    graph(0, 0, 1e6, 500, "Centre gap", "µm", gold);
    graph(1, 5, 1000, 115, "Contact force", "mN", rose);
    graph(2, 4, 1e6, 126, "Jet", "mL/s", teal);
    c.fillStyle = "#adc1c1";
    for (let j = 0; j <= 4; j++) {
      const t = from + (until - from) * j / 4;
      c.textAlign = j === 0 ? "left" : j === 4 ? "right" : "center";
      c.fillText((t / perMs).toFixed(near() ? 3 : 0) + " ms", x(t), h - 2);
    }
  }
  function draw() {
    if (!panel.open || body.hidden) return;
    slider.valueAsNumber = at;
    button("less").disabled = at === from;
    button("more").disabled = at === until - 1;
    el("instant").textContent = "Step " + at + " · " + (.6 + at / 288000).toFixed(7) + " s";
    slit();
    traces();
  }
  function halt() {
    cancelAnimationFrame(task);
    task = 0;
    button("subplay").textContent = "Play at 1/2400";
  }
  function go(i: number) {
    halt();
    at = Math.min(until - 1, Math.max(from, i));
    draw();
  }
  function zoom(inward: boolean) {
    from = inward ? Math.max(0, first - 48) : 0;
    until = inward ? Math.min(steps, last + 49) : steps;
    slider.min = String(from);
    slider.max = String(until - 1);
    button("enlarge").setAttribute("aria-pressed", String(inward));
    button("enlarge").textContent = inward ? "All 20 ms" : "Zoom to contact";
    go(inward ? first : at);
  }
  async function load() {
    const id = ++generation;
    halt();
    body.hidden = true;
    status.textContent = "Loading the first E…";
    try {
      const bytes = await unpack(hashes[choice.selectedIndex]!);
      if (id !== generation) return;
      rows = new Float32Array(bytes);
      if (rows.length !== steps * 9 || !rows.every(Number.isFinite)) throw Error("Invalid tip data");
      first = 1;
      while (first < steps && !(value(first, 1) < 1 && value(first - 1, 1) === 1)) first++;
      last = peak = narrow = first;
      while (last < steps && value(last, 1) < 1) {
        if (value(last, 5) > value(peak, 5)) peak = last;
        if (value(last, 0) < value(narrow, 0)) narrow = last;
        last++;
      }
      const found = last < steps;
      for (const key of ["firstTouch", "crest", "pinch", "lift", "enlarge"]) button(key).disabled = !found;
      el("finding").textContent = found ?
        "The first touch lasts " + micros(last - first) + ". Force peaks " + micros(narrow - peak) +
        " before the gap is smallest. At that minimum, " + percent(value(narrow, 1)) +
        " of the width still passes air. Damping adds force on the way in and eases it on the way out." :
        "The blades stay apart throughout these 20 ms. The large, nearly steady jet produces little sound. Switch to foil and see how the flow pulses.";
      status.textContent = "Rose marks contact. One step lasts 3.47 µs. The regular microscope shows every 24th step. This silent replay has its own clock.";
      body.hidden = false;
      at = found ? first : 0;
      zoom(false);
    } catch {
      if (id === generation) status.textContent = "Could not verify this trace. Reopen to retry.";
    }
  }
  slider.oninput = () => go(slider.valueAsNumber);
  plot.onclick = (e) => go(Math.round(from + (until - from - 1) * (e.offsetX - 2) / (plot.clientWidth - 4)));
  button("less").onclick = () => go(at - 1);
  button("more").onclick = () => go(at + 1);
  button("firstTouch").onclick = () => go(first);
  button("crest").onclick = () => go(peak);
  button("pinch").onclick = () => go(narrow);
  button("lift").onclick = () => go(last);
  button("enlarge").onclick = () => zoom(!near());
  button("subplay").onclick = () => {
    if (task) return halt();
    const start = performance.now(), base = at - from;
    const tick = (time: number) => {
      at = from + (base + Math.floor(Math.max(0, time - start) * .12)) % (until - from);
      draw();
      task = requestAnimationFrame(tick);
    };
    button("subplay").textContent = "Hold";
    task = requestAnimationFrame(tick);
  };
  choice.onchange = load;
  panel.ontoggle = () => {
    if (!panel.open) {
      generation++;
      halt();
      return;
    }
    choice.selectedIndex = pause();
    void load();
  };
  el("magnify").onclick = () => {
    if (panel.open) {
      choice.selectedIndex = pause();
      void load();
    } else panel.open = true;
    panel.scrollIntoView({ block: "start" });
  };
  window.addEventListener("resize", draw);
  window.addEventListener("pagehide", halt);
  panel.hidden = el("magnify").hidden = false;
}
