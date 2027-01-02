// Everything in the performance is on the same clock as the four movements.
// Rehearsal bars are local to this reading. Pitches are concert pitches.
export const DURATION = 293.895;
export const MOVEMENTS = [
  { name: "Adagio", mark: "I", start: 0 },
  { name: "Allegro", mark: "II", start: 91 },
  { name: "Largo", mark: "III", start: 175 },
  { name: "Allegro", mark: "IV", start: 230 },
] as const;

export type Phrase = {
  key: string; title: string; start: number; end: number;
  dynamics: number[]; crest: number; marks: string; reading: string;
};
export type Note = {
  start: number; end: number; midi: number; pitch: string;
  touch: string; movement: number; bar: number; phrase: Phrase;
  partial?: number;
  hairpin?: { dynamics: number[]; crest: number };
  breath?: number;
  draws?: { start: number; end: number; nose: boolean }[];
};
export type Score = { notes: Note[]; phrases: Phrase[] };

const PITCH: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const DYNAMICS = ["pp", "p", "mp", "mf", "f", "ff"];

function table(text: string) {
  return text.trim().split(/\r?\n/).filter(s => s && !s.startsWith("#")).slice(1).map(s => s.split("\t"));
}

export function readScore(staff: string, plan: string): Score {
  const notes: Note[] = [], phrases: Phrase[] = [];
  for (const row of table(plan)) {
    const [key, title, low, top, last, part, reading] = row;
    const dynamics = [low, top, last].map(s => DYNAMICS.indexOf(s!));
    const crest = Number(part);
    if (row.length !== 7 || !key || !reading || !title || dynamics.includes(-1)
        || !(crest > 0 && crest < 1) || phrases.some(p => p.key === key)) {
      throw Error("Invalid phrase " + row);
    }
    phrases.push({ key, title, reading, dynamics, crest, start: Infinity, end: 0,
      marks: [low, top, last].join("  ·  ") });
  }

  let time = -1, active: Note | undefined;
  for (const row of table(staff)) {
    const movement = Number(row[0]), bar = Number(row[1]), phrase = phrases.find(p => p.key === row[2]);
    if (row.length !== 4 || !phrase || !MOVEMENTS[movement - 1] || !Number.isInteger(bar) || bar < 1) {
      throw Error("Invalid measure " + row);
    }
    for (const symbol of row[3]!.split(/\s+/)) {
      const [t, event, extra] = symbol.split(":");
      if (!event || extra !== undefined) throw Error("Invalid event " + symbol);
      const [token, ...swell] = event.split("/");
      const start = Number(t);
      if (!(start > time && start >= 0 && start < DURATION)) throw Error("Check onset " + symbol);
      if (active) {
        active.end = start;
        active.phrase.end = start;
      }
      time = start;
      if (token?.startsWith("-")) {
        const effort = DYNAMICS.indexOf(token.slice(1) || "mp");
        if (effort < 0 || !active) throw Error("Check breath " + symbol);
        active.breath = effort;
        // A long rest may contain several distinct preparations. Reserve
        // the release of the preceding note and the next tongue attack.
        if (swell.length) {
          let free = start + .041;
          active.draws = swell.map(pair => {
            const span = /^(n?)(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$/.exec(pair);
            if (!span || +span[2]! < free || +span[3]! - +span[2]! < .044 || +span[3]! > DURATION) {
              throw Error("Check intake interval " + pair);
            }
            free = +span[3]!;
            return { start: +span[2]!, end: free, nose: !!span[1] };
          });
          time = free + .062;
        }
        active = undefined;
        continue;
      }
      const match = /^(([A-G])([b#]?)([2-5]))([~.!]?)(?:@([2-9]|10))?$/.exec(token!);
      if (!match) throw Error("Check concert pitch " + symbol);
      const [, pitch, name, sign, octave, touch, partial] = match;
      const midi = (+octave! + 1) * 12 + PITCH[name!]! + (sign === "#" ? 1 : sign === "b" ? -1 : 0);
      phrase.start = Math.min(phrase.start, start);
      active = { start, end: DURATION, midi, pitch: pitch!, touch: touch!, movement, bar, phrase };
      if (partial) active.partial = +partial;
      if (swell.length) {
        const dynamics = swell.slice(0, 3).map(s => DYNAMICS.indexOf(s));
        const crest = Number(swell[3]);
        if (swell.length !== 4 || dynamics.includes(-1) || !(crest > 0 && crest < 1)) {
          throw Error("Invalid hairpin on " + symbol);
        }
        active.hairpin = { dynamics, crest };
      }
      notes.push(active);
    }
  }
  if (active || !notes.length || phrases.some(p => p.end <= p.start)) throw Error("Incomplete score");
  return { notes, phrases };
}

// Index of the last entry at or before a time. -1 precedes the opening.
export function indexAt(events: readonly { start: number }[], time: number) {
  let a = 0, b = events.length;
  while (a < b) {
    const i = (a + b) >>> 1;
    if (events[i]!.start <= time) a = i + 1;
    else b = i;
  }
  return a - 1;
}

export function clock(time: number) {
  const t = Math.max(0, Math.floor(time));
  return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0");
}
