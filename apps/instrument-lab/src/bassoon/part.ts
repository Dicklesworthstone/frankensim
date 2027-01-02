import { clock, clamp, type Written } from "./data";

// A system stays put until the next page. Printed values are 32nds,
// with 0 for an appoggiatura and -1 for one note of an eighth triplet.
// Keep the unrolled performance clock even on a tie or a printed rest.
type Pen = CanvasRenderingContext2D;
type Head = { mark: Written; accidental: string; x: number; y: number; beat: number; beams: number };
type Measure = { heads: Head[]; width: number; index: number };
type Hit = { x: number; at: number };
const paper = "#f6efdd", light = "#ffc16b", teal = "#8bddcf";
const top = 64, bottom = top + 40, middle = top + 20;
export const partHeight = 134;
const fclef = new Path2D("M4 22 C17 16 24 9 24 -1 C24 -18 2 -15 2 -3 C2 4 11 4 11 -2 C11 -6 7 -7 4 -5 C6 -14 19 -15 18 0 C18 9 13 16 4 21Z");
const flat = new Path2D("M-3 -17H-1.6V-2C6 -10 12 0 -3 7Z M-1.6 4.5Q6 -1 -1.6 -1.2Z");
const natural = new Path2D("M-3.5 -13H-2V-4L3.5 -6V13H2V4L-3.5 6Z M-2 -1V3L2 1V-3Z");
const sharp = new Path2D("M-3 -12H-1.8V14H-3Z M2 -14H3.2V12H2Z M-5.5 -4L5.5 -8V-4.5L-5.5 -.5Z M-5.5 4.5L5.5 .5V4L-5.5 8Z");
const common = new Path2D("M9 2 C8 12 -10 15 -10 0 C-10 -14 8 -13 8 -5 C8 0 1 0 1 -4 C1 -6 3 -7 5 -7 C1 -11 -4 -8 -4 0 C-4 14 6 9 8 2Z");
const rest = new Path2D("M-6 -6 C-10 -14 -2 -15 -2 -9 Q0 -8 5 -13 L-2 13H-4L1 -6 Q-4 -3 -6 -6Z");
const quarter = new Path2D("M-4 -15L5 -5Q-3 0 6 7Q-6 2 1 15Q-12 5 2 4L-5 -3Q2 -8 -4 -14Z");
const trill = new Path2D("M-11 0L-7 -5L-1 0L2 -4L8 1L11 -2L7 5L1 0L-2 4L-8 -1L-11 2Z");
const flag = new Path2D("M0 0 C0 9 14 10 9 21 C12 11 3 13 0 7Z");

function measure(row: Written[], index: number): Measure {
  const memory = new Map<string, string>();
  let width = 8, beat = 0;
  const heads = row.map(mark => {
    const [, name, length] = mark, letter = name[0]!, octave = name.slice(-1);
    const note = letter + octave, alteration = name.slice(1, -1);
    const prior = memory.get(note) ?? ("BE".includes(letter) ? "b" : "");
    const accidental = alteration === prior ? "" : alteration || "n";
    memory.set(note, alteration);
    const step = (Number(octave) - 2) * 7 + "CDEFGAB".indexOf(letter) - 4;
    const y = name === "r" ? middle : bottom - step * 5;
    const count = length === -1 ? 8 / 3 : length;
    width += accidental ? 25 : 13;
    const beams = length === 1 ? 3 : length === 2 ? 2 : length < 8 ? 1 : 0;
    const head = { mark, accidental, x: width, y, beat, beams };
    width += 10 + Math.sqrt(count) * 7;
    beat += count;
    return head;
  });
  return { heads, width: width + 9, index };
}

function glyph(c: Pen, shape: Path2D, x: number, y: number, size = 1, flip = 1) {
  c.save();
  c.translate(x, y); c.scale(size, size * flip);
  c.fill(shape, shape === sharp ? "nonzero" : "evenodd");
  c.restore();
}
function dot(c: Pen, x: number, y: number, r: number) {
  c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.fill();
}
function arc(c: Pen, x: number, y: number, end: number, to: number, peak: number) {
  const dx = (end - x) * 0.25;
  c.beginPath();
  c.moveTo(x, y); c.bezierCurveTo(x + dx, peak, end - dx, peak, end, to);
  c.bezierCurveTo(end - dx, peak + 2.7, x + dx, peak + 2.7, x, y);
  c.fill();
}
function symbol(c: Pen, h: Head) {
  const { mark: [, name, n, , , adorn, dynamic], x, y, accidental } = h;
  if (name === "r") {
    if (n === 16) c.fillRect(x - 7, middle - 5, 14, 5);
    else glyph(c, n === 8 ? quarter : rest, x, middle);
    return;
  }
  const grace = n === 0, r = grace ? 0.74 : 1;
  for (let k = top - 10; k >= y; k -= 10) c.fillRect(x - 9, k - 0.55, 18, 1.1);
  if (accidental) glyph(c, accidental === "#" ? sharp : accidental === "b" ? flat : natural, x - 13, y, 0.89 * r);
  c.beginPath();
  c.ellipse(x, y, (n === 32 ? 7.4 : 6.35) * r, 4.63 * r, -0.38, 0, 2 * Math.PI);
  if (n >= 16) {
    c.moveTo(x, y);
    c.ellipse(x, y, 4.75, n === 32 ? 3.5 : 2.38, n === 32 ? 0.93 : -0.55, 0, Math.PI * 2);
  }
  c.fill("evenodd");
  if (n === 6 || n === 12 || n === 24) dot(c, x + 12.3, y % 10 === 4 ? y - 5 : y, 1.75);
  if (adorn === ".") dot(c, x, y + (y > middle ? 10 : -10), 1.85);
  if (adorn === "m") glyph(c, trill, x, y - 16);
  c.font = "italic bold 19px Georgia,serif";
  if (adorn === "tr") c.fillText("tr", x, y - 11);
  if (dynamic) c.fillText(dynamic, x, 124);
}

// Beam the short notes on each printed beat. Fit the stem ends to a
// single shallow line, including the short secondary beams on dotted pairs.
function stems(c: Pen, run: Head[], active?: Head) {
  const first = run[0]!, last = run[run.length - 1]!;
  const grace = !first.mark[2], triplet = first.mark[2] === -1;
  const direction = grace || run.reduce((t, a) => t + a.y - middle, 0) > 0 ? -1 : 1;
  const dx = -direction * (grace ? 4 : 5.5);
  const slope = clamp((last.y - first.y) * 0.25, -6, 6) / Math.max(1, last.x - first.x);
  const edge = Math.max(...run.map(h => direction * (h.y - slope * (h.x - first.x))));
  const end = (h: Head) => direction * (edge + (grace ? 24 : 31)) + slope * (h.x - first.x);
  for (let j = 0; j < run.length; j++) {
    const h = run[j]!, x = h.x + dx, y = end(h);
    c.fillStyle = h === active ? light : paper;
    c.fillRect(x - 0.68, h.y, 1.36, y - h.y);
    if (run.length === 1) {
      for (let k = 0; k < h.beams; k++) glyph(c, flag, x, y - k * direction * 6, grace ? 0.69 : 1, -direction);
      continue;
    }
    c.fillStyle = paper;
    for (let k = 0; k < h.beams; k++) {
      const next = run[j + 1], prev = run[j - 1];
      if ((!next || next.beams <= k) && prev && prev.beams > k) continue;
      const span = next && next.beams > k ? next.x - h.x : next ? 9 : -9;
      const level = y - direction * k * 6.8, y1 = level + slope * span;
      c.beginPath();
      c.moveTo(x, level); c.lineTo(x + span, y1);
      c.lineTo(x + span, y1 - direction * 4.3); c.lineTo(x, level - direction * 4.3); c.fill();
    }
  }
  if (triplet) {
    c.fillStyle = paper; c.font = "italic bold 14px Georgia,serif";
    c.fillText("3", (first.x + last.x) / 2 + dx, (end(first) + end(last)) / 2 + (direction > 0 ? 14 : -4));
  }
}
function notes(c: Pen, heads: Head[], active?: Head) {
  for (let i = 0; i < heads.length;) {
    const h = heads[i++]!;
    if (h.mark[1] === "r" || h.mark[2] === 32) continue;
    const run = [h], beat = Math.floor((h.beat + 1e-6) / 8);
    while (h.beams && h.mark[2] && i < heads.length) {
      const n = heads[i]!;
      if (!n.beams || !n.mark[2] || n.mark[1] === "r" || Math.floor((n.beat + 1e-6) / 8) !== beat) break;
      run.push(n); i++;
    }
    stems(c, run, active);
  }
  for (let i = 0; i < heads.length; i++) {
    const h = heads[i]!;
    c.fillStyle = h === active ? light : paper;
    symbol(c, h);
    if (h.mark[3] || !heads[i + 1]?.mark[3]) continue;
    const span = [h];
    while (heads[i + span.length]?.mark[3]) span.push(heads[i + span.length]!);
    const last = span[span.length - 1]!;
    const peak = Math.min(...span.map(k => k.y - (k.accidental ? 5 : 0))) - 19;
    c.fillStyle = paper;
    // Start outside the grace flag. Clear a following accidental.
    const right = last.x - 1;
    if (h.mark[2] === 0) {
      arc(c, h.x + 6, h.y - 25, right, last.y - 8, Math.min(peak, h.y - 29));
    } else {
      arc(c, h.x + 2, h.y - 8, right, last.y - (last.accidental ? 13 : 8), peak);
    }
  }
}

const measures = clock.part.map(measure);
const margin = 94;
function line(start: number, width: number, one: boolean) {
  let count = 0, length = margin;
  while (start + count < measures.length) {
    const next = measures[start + count]!;
    if (count && (one || next.index === 46 || length + next.width > width || count === 5)) break;
    length += next.width; count++;
  }
  return { count, length };
}

// Drawing in staff spaces also lets the share card print the exact
// opening measure alongside the instrument.
export function system(c: Pen, width: number, bar: number, ms: number, one = false): Hit[] {
  let first = one ? bar : 0, group = line(first, width, one);
  while (first + group.count <= bar) { first += group.count; group = line(first, width, one); }
  const ratio = Math.min(1, width / (margin + 0.74 * (group.length - margin)));
  const stretch = Math.min(2.35, (width / ratio - margin) / (group.length - margin));
  const end = margin + (group.length - margin) * stretch;
  const hit: Hit[] = [];
  c.save();
  c.translate(0, (1 - ratio) * partHeight / 2);
  c.scale(ratio, ratio);
  c.textAlign = "center";
  c.fillStyle = "#b4c9c7ad";
  for (let y = top; y <= bottom; y += 10) c.fillRect(0, y - 0.44, end, 0.88);
  c.fillStyle = paper;
  glyph(c, fclef, 1, top + 10);
  for (const y of [top + 5, top + 15]) dot(c, 30, y, 1.9);
  glyph(c, flat, 44, bottom - 10); glyph(c, flat, 56, top + 15);
  if (!first || first === 46) glyph(c, common, 78, middle);
  let x = margin;
  for (const { index, heads, width: natural } of measures.slice(first, first + group.count)) {
    const row = heads.map(h => ({ ...h, x: x + h.x * stretch }));
    const next = x + natural * stretch;
    let active: Head | undefined;
    for (const h of row) {
      if (index === bar && ms + 1e-7 >= h.mark[0]) active = h;
      hit.push({ x: h.x * ratio, at: h.mark[0] });
    }
    if (!one) {
      c.fillStyle = index === bar ? teal : "#98aaa9";
      c.font = '12px "JetBrains Mono", monospace';
      c.fillText(clock.bars[index]![0], x + 1, 15);
    }
    if (active) {
      const glow = c.createLinearGradient(active.x - 24, 0, active.x + 24, 0);
      glow.addColorStop(0, "#ffad3400"); glow.addColorStop(0.5, "#ffbb552c"); glow.addColorStop(1, "#ffad3400");
      c.fillStyle = glow; c.fillRect(active.x - 24, 15, 48, 100);
      c.fillStyle = "#ffb04a92"; c.fillRect(active.x - 0.6, 15, 1.2, 100);
    }
    notes(c, row, active);
    c.fillStyle = paper;
    const last = row.at(-1)!;
    if (last.mark[4]) arc(c, last.x + 4, last.y - 7, next, last.y - 13, last.y - 13);
    const start = row[0]!;
    if (measures[index - 1]?.heads.at(-1)?.mark[4]) arc(c, x, start.y - 13, start.x - 3, start.y - 7, start.y - 13);
    c.fillStyle = "#aec4c1"; c.fillRect(next - 1, top, 1, 40);
    if (!one && (index === 45 || index + 1 === clock.bars.length)) {
      c.fillRect(next - 4, top, 4, 40); c.fillRect(next - 8, top, 1.3, 40);
      if (index === 45) for (const y of [middle - 5, middle + 5]) dot(c, next - 13, y, 1.8);
    }
    x = next;
  }
  c.restore();
  return hit;
}

export function follow(canvas: HTMLCanvasElement, seek: (t: number) => void) {
  let targets: Hit[] = [], last = "";
  canvas.onclick = e => {
    if (!targets.length) return;
    const d = (p: Hit) => Math.abs(p.x - e.offsetX);
    seek(targets.reduce((a, b) => d(b) < d(a) ? b : a).at / 1000);
  };
  return (bar: number, t: number) => {
    if (canvas.hidden) return;
    const ms = t * 1000;
    const key = [bar, clock.part[bar]!.findIndex(n => n[0] > ms + 1e-7), canvas.clientWidth, devicePixelRatio].join("/");
    if (last === key || !canvas.clientWidth) return;
    last = key;
    const scale = clamp(devicePixelRatio, 2, 3);
    canvas.width = Math.round(canvas.clientWidth * scale);
    canvas.height = Math.round(canvas.clientHeight * scale);
    const c = canvas.getContext("2d")!;
    const unit = canvas.height / partHeight;
    c.scale(unit, unit);
    targets = system(c, canvas.width / unit, bar, ms);
    for (const p of targets) p.x *= unit * canvas.clientWidth / canvas.width;
    canvas.setAttribute("aria-label", "Bassoon part in bass clef, bar " + clock.bars[bar]![0] + ". Pick a note to seek.");
  };
}
