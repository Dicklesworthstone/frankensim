// FIELD INSTRUMENTS falsifier battery (beads frankensim-wf-root-guzez.15.1-.15.4).
// Verifies every adapter in src/instruments.ts and src/menu.ts against the
// RC0b anti-fabrication invariants:
//   - .15.1: evidence tiles (badges, scorecard, applicability) emit NO_RECEIPT_SOURCE,
//            never synthetic passes or repeated-hex digests; real builders refuse forgeries.
//   - .15.2: tracers, field-viz, and force-overlay declare ILLUSTRATION / APPROX on line 1.
//   - .15.3: eigenmodes reads fs-flyer's augmented trim poles (never fixed made-up poles)
//            and labels live-state projection ILLUSTRATION; lateral/porpoises are ILLUSTRATION.
//   - .15.4: lessons is a static reading guide that never mints receipts or reacts to flight ticks;
//            sweeps carries ILLUSTRATION on line 1.
//
// Run: node --test test/instruments.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { composeBadge, intersectDomains, standingAt } from "../src/applicability.ts";
import { buildEvidenceBadges, type ReceiptRow } from "../src/evidenceBadges.ts";
import {
  createInstrumentsPanel,
  ILLUSTRATION,
  NO_RECEIPT_SOURCE,
  type InstrumentSample,
} from "../src/instruments.ts";
import { ORIGIN_ROWS } from "../src/menu.ts";

class FakeClassList {
  private readonly set = new Set<string>();
  add(...tokens: string[]): void {
    for (const t of tokens) if (t) this.set.add(t);
  }
  remove(...tokens: string[]): void {
    for (const t of tokens) this.set.delete(t);
  }
  toggle(token: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.set.has(token)) {
        this.set.delete(token);
        return false;
      }
      this.set.add(token);
      return true;
    }
    if (force) this.set.add(token);
    else this.set.delete(token);
    return force;
  }
  contains(token: string): boolean {
    return this.set.has(token);
  }
}

class FakeElement {
  readonly tagName: string;
  classList = new FakeClassList();
  style: Record<string, string> = {};
  attrs = new Map<string, string>();
  listeners = new Map<string, Array<(ev: unknown) => void>>();
  children: FakeElement[] = [];
  parentElement: FakeElement | null = null;
  type = "";
  checked = false;
  disabled = false;
  selectedIndex = 0;
  options: FakeElement[] = [];
  value = "";
  private _text = "";

  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
  }

  set className(val: string) {
    this.classList = new FakeClassList();
    for (const tok of val.split(/\s+/)) this.classList.add(tok);
  }
  get className(): string {
    return "";
  }

  get textContent(): string {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map((c) => c.textContent).join("\n");
  }
  set textContent(val: string) {
    this._text = val;
    this.children = [];
  }

  get childElementCount(): number {
    return this.children.length;
  }

  setAttribute(name: string, val: string): void {
    this.attrs.set(name, val);
  }
  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  appendChild(child: FakeElement): FakeElement {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  append(...nodes: Array<FakeElement | string>): void {
    for (const n of nodes) {
      if (typeof n === "string") {
        const span = new FakeElement("span");
        span.textContent = n;
        this.appendChild(span);
      } else {
        this.appendChild(n);
      }
    }
  }
  replaceChildren(...nodes: Array<FakeElement | string>): void {
    this._text = "";
    this.children = [];
    this.options = [];
    this.append(...nodes);
  }
  add(opt: FakeElement): void {
    this.options.push(opt);
    this.appendChild(opt);
  }
  remove(): void {
    if (this.parentElement) {
      this.parentElement.children = this.parentElement.children.filter((c) => c !== this);
      this.parentElement = null;
    }
  }

  addEventListener(type: string, cb: (ev: unknown) => void): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(cb);
    this.listeners.set(type, arr);
  }
  dispatchEvent(ev: { type: string }): void {
    for (const cb of this.listeners.get(ev.type) ?? []) cb(ev);
  }

  findAll(pred: (el: FakeElement) => boolean): FakeElement[] {
    const out: FakeElement[] = [];
    const walk = (node: FakeElement): void => {
      if (pred(node)) out.push(node);
      for (const c of node.children) walk(c);
    };
    walk(this);
    return out;
  }
}

function installFakeDom(search = ""): {
  root: FakeElement;
  cleanup: () => void;
} {
  const prevDoc = (globalThis as Record<string, unknown>).document;
  const prevWin = (globalThis as Record<string, unknown>).window;
  const prevOpt = (globalThis as Record<string, unknown>).Option;

  const root = new FakeElement("div");
  const winListeners = new Map<string, Array<(ev: unknown) => void>>();

  (globalThis as Record<string, unknown>).document = {
    createElement: (tag: string) => new FakeElement(tag),
  };
  (globalThis as Record<string, unknown>).Option = function Option(text: string, value = text) {
    const el = new FakeElement("option");
    el.textContent = text;
    el.value = value;
    return el;
  };
  (globalThis as Record<string, unknown>).window = {
    location: { href: `http://127.0.0.1:4173/${search}`, search },
    history: { replaceState() {} },
    addEventListener(type: string, cb: (ev: unknown) => void) {
      const arr = winListeners.get(type) ?? [];
      arr.push(cb);
      winListeners.set(type, arr);
    },
    removeEventListener(type: string, cb: (ev: unknown) => void) {
      const arr = winListeners.get(type) ?? [];
      winListeners.set(type, arr.filter((fn) => fn !== cb));
    },
  };

  return {
    root,
    cleanup() {
      (globalThis as Record<string, unknown>).document = prevDoc;
      (globalThis as Record<string, unknown>).window = prevWin;
      (globalThis as Record<string, unknown>).Option = prevOpt;
    },
  };
}

async function flushAsync(): Promise<void> {
  for (let i = 0; i < 12; i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
}

function sample(tick: number): InstrumentSample {
  return {
    tick,
    xM: 12 + tick * 0.2,
    hM: 3.5,
    uMps: 11.4,
    wMps: 0.25,
    qRadS: 0.08,
    thetaRad: 0.06,
    dcRad: 0.04,
    warpRad: 0.03,
    omegaRadS: 44.0,
    gustWMps: 0.15,
    phase: "airborne",
  };
}

function tileLines(root: FakeElement, labelText: string): string[] {
  const tiles = root.findAll((el) => el.classList.contains("wf-inst-tile"));
  const tile = tiles.find((t) => t.children[0]?.textContent === labelText);
  assert.ok(tile, `tile ${labelText} must exist`);
  const content = tile.children[1];
  assert.ok(content, `tile ${labelText} content must exist`);
  return content.children.map((c) => c.textContent);
}

test("RC0b source falsifier: instruments.ts and menu.ts contain zero fabricated digests or hardcoded passes", () => {
  const srcRoot = path.resolve(import.meta.dirname, "../src");
  const instSrc = readFileSync(path.join(srcRoot, "instruments.ts"), "utf8");
  const menuSrc = readFileSync(path.join(srcRoot, "menu.ts"), "utf8");

  assert.equal(/["'][0-9a-f]["']\.repeat\(64\)/i.test(instSrc), false);
  assert.equal(/["'][0-9a-f]{64}["']/i.test(instSrc), false);
  assert.equal(/evidenced-pass/.test(instSrc), false);
  assert.equal(/["'][0-9a-f]{64}["']/i.test(menuSrc), false);

  const badgeRow = ORIGIN_ROWS.find((r) => r.part.includes("Evidence badges"));
  assert.ok(badgeRow, "origin table must disclose Evidence badges & scorecard");
  assert.equal(badgeRow.origin, "unavailable");
  assert.match(badgeRow.detail, /NO_RECEIPT_SOURCE/);

  const instRow = ORIGIN_ROWS.find((r) => r.part.includes("Field instruments"));
  assert.ok(instRow, "origin table must disclose Field instruments");
  assert.equal(instRow.origin, "scripted");
  assert.match(instRow.detail, /ILLUSTRATION/);
});

test("RC0b .15.1: evidence tiles emit NO_RECEIPT_SOURCE only and real builders reject forged passes/digests", async () => {
  const env = installFakeDom("?inst=badges,scorecard,applicability");
  try {
    let onFrameCb: ((s: InstrumentSample | null) => void) | null = null;
    const panel = createInstrumentsPanel(env.root as unknown as HTMLElement, {
      onFrame(cb) {
        onFrameCb = cb;
      },
    });
    await flushAsync();
    assert.ok(onFrameCb, "panel must register onFrame hook");
    for (let t = 1; t <= 5; t += 1) onFrameCb(sample(t));

    for (const label of ["Evidence badges", "Scorecard", "Applicability"]) {
      const lines = tileLines(env.root, label);
      assert.deepEqual(lines, [NO_RECEIPT_SOURCE], `${label} must show only NO_RECEIPT_SOURCE`);
      assert.equal(/[0-9a-f]{64}/i.test(lines.join("\n")), false);
      assert.equal(/\bPASS\b|evidenced-pass|certified/i.test(lines.join("\n")), false);
    }

    // Real evidenceBadges + applicability builders refuse forged/malformed receipts.
    const noReceipt: ReceiptRow[] = [
      { caseId: "c1", verdict: "pass", comparisonClass: "V-01" },
    ];
    const forged = buildEvidenceBadges(noReceipt);
    assert.equal(forged.ok, false);
    if (!forged.ok) assert.equal(forged.refusal.code, "badge-pass-without-receipt");

    const badDigest = buildEvidenceBadges([
      { caseId: "c1", verdict: "pass", receiptDigest: "a".repeat(16), comparisonClass: "V-01" },
    ]);
    assert.equal(badDigest.ok, false);
    if (!badDigest.ok) assert.equal(badDigest.refusal.code, "badge-digest-malformed");

    const validDigest = "0123456789abcdef".repeat(4);
    const realPass = buildEvidenceBadges([
      { caseId: "c1", verdict: "pass", receiptDigest: validDigest, comparisonClass: "V-01" },
    ]);
    assert.equal(realPass.ok, true);
    const domains = [
      {
        subsystem: "aero",
        axes: [{ name: "speed", lo: 8, hi: 16 }],
      },
    ];
    const inter = intersectDomains(domains);
    assert.equal(inter.ok, true);
    if (realPass.ok && inter.ok) {
      const outside = standingAt(inter.value, { speed: 20 });
      assert.equal(outside.ok, true);
      if (outside.ok) {
        const composed = composeBadge(realPass.value[0]!, outside.value, ["aero"]);
        assert.equal(composed.color, "amber");
        assert.match(composed.sentence, /limited by aero/);
      }
      const noDataBadge = buildEvidenceBadges([
        { caseId: "c2", verdict: "unknown", comparisonClass: "V-02" },
      ]);
      assert.equal(noDataBadge.ok, true);
      if (noDataBadge.ok) {
        const gray = composeBadge(noDataBadge.value[0]!, { inside: true }, ["aero"]);
        assert.equal(gray.color, "gray");
        assert.equal(gray.receiptLink, null);
      }
    }

    panel.dispose();
  } finally {
    env.cleanup();
  }
});

test("RC0b .15.2-.15.4: field, stability, lesson, and sweep tiles carry explicit ILLUSTRATION / static-guide labels", async () => {
  const env = installFakeDom("?inst=force-overlay,tracers,porpoises,eigenmodes,field-viz,lessons,sweeps,lateral");
  try {
    let onFrameCb: ((s: InstrumentSample | null) => void) | null = null;
    const panel = createInstrumentsPanel(env.root as unknown as HTMLElement, {
      onFrame(cb) {
        onFrameCb = cb;
      },
    });
    await flushAsync();
    assert.ok(onFrameCb);
    for (let t = 1; t <= 12; t += 1) onFrameCb(sample(t));

    // .15.2: tracers, field-viz, force-overlay
    assert.equal(tileLines(env.root, "Flow tracers")[0], ILLUSTRATION);
    assert.equal(tileLines(env.root, "Field glyphs")[0], ILLUSTRATION);
    assert.match(tileLines(env.root, "Force overlay")[0] ?? "", /^APPROX aero estimate.*NOT sim forces/);

    // .15.3: eigenmodes, lateral, porpoises
    const eigen = tileLines(env.root, "Eigenmodes");
    assert.ok(
      eigen.some((l) => l.startsWith("ENGINE: fs-flyer augmented linearization") || l.includes("engine modes unavailable") || l.includes("engine refused")),
      `eigenmodes must cite engine trim poles or honest unavailability, got: ${eigen.join(" | ")}`,
    );
    assert.ok(eigen.includes(ILLUSTRATION), "live-state teaching projection must carry ILLUSTRATION banner");
    assert.equal(tileLines(env.root, "Lateral view")[0], ILLUSTRATION);
    assert.match(tileLines(env.root, "Why it porpoises")[0] ?? "", /^ILLUSTRATIVE pole.*not engine eigenmodes/);

    // .15.4: lessons (static guide, zero experiment claim) & sweeps (ILLUSTRATION)
    const lessonLines = tileLines(env.root, "Lessons");
    assert.match(
      lessonLines[0] ?? "",
      /Reading guide.*static teaching material.*does not run an experiment or produce evidence/,
    );
    assert.equal(tileLines(env.root, "Sweeps")[0], ILLUSTRATION);
    assert.match(tileLines(env.root, "Sweeps")[1] ?? "", /placeholder, not a flight/);

    // Disposing removes panel cleanly.
    panel.dispose();
    assert.equal(env.root.children.length, 0);
  } finally {
    env.cleanup();
  }
});
