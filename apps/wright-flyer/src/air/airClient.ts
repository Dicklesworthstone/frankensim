// The page's handle on the air worker. One question is on its way at a time; what changed in the
// meantime goes into the next one, so the pictures fall behind on a slow machine and never pile up.

import type { FlightView } from "../flightView.ts";
import { type Aircraft, type AirAnswer, type AirAsk, type AirReply, REMEMBERED_STEPS, type Views } from "./airProtocol.ts";

/** A moment of a flight: the flight's air records, which of them, and the aircraft's pose there. */
export interface Moment {
  aircraft: Aircraft;
  air: readonly Float64Array[];
  index: number;
  pose: FlightView;
}

/** An answer with what it was asked for. */
export interface Answered {
  answer: AirAnswer;
  moment: Moment;
  views: Views;
}

/**
 * The records to send for a moment: those the worker lacks when it follows the last one sent, else the steps
 * before it that the worker remembers.
 */
export function recordsFor(moment: Moment, sent: Pick<Moment, "air" | "index"> | null): { records: Float64Array[]; fresh: boolean } {
  const { air, index } = moment;
  const follows = sent !== null && sent.air === air && index >= sent.index && index - sent.index <= REMEMBERED_STEPS;
  const from = follows ? sent.index + 1 : Math.max(0, index - REMEMBERED_STEPS + 1);
  return { records: air.slice(from, index + 1), fresh: !follows };
}

export class AirClient {
  private worker: Worker | null = null;
  private readonly onAnswer: (answered: Answered) => void;
  private readonly onFault: (message: string) => void;
  /** What the worker has seen last; null after a fault, which leaves it with nothing. */
  private sent: Pick<Moment, "air" | "index"> | null = null;
  private sentViews: Views | null = null;
  private waiting: { id: number; moment: Moment; views: Views } | null = null;
  private lastId = 0;
  private lastAt = 0;
  private puff = false;
  /** The least time between two questions [ms]. */
  gapMs = 0;

  constructor(onAnswer: (answered: Answered) => void, onFault: (message: string) => void) {
    this.onAnswer = onAnswer;
    this.onFault = onFault;
  }

  /** Let a puff go at the probe with the next question. */
  letGo(): void {
    this.puff = true;
  }

  /** Ask about a moment, unless a question is on its way or nothing has changed. `views` is a new object for every change. */
  ask(moment: Moment, views: Views): void {
    if (this.waiting !== null) return;
    const { records, fresh } = recordsFor(moment, this.sent);
    if (records.length === 0 && views === this.sentViews && !this.puff) return;
    const now = performance.now();
    if (views === this.sentViews && now - this.lastAt < this.gapMs) return;
    const id = (this.lastId += 1);
    this.waiting = { id, moment, views };
    this.sent = { air: moment.air, index: moment.index };
    this.sentViews = views;
    this.lastAt = now;
    this.start().postMessage({ id, aircraft: moment.aircraft, records, fresh, views, letGo: this.puff } satisfies AirAsk);
    this.puff = false;
  }

  private start(): Worker {
    if (this.worker !== null) return this.worker;
    const worker = new Worker(new URL("./airWorker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<AirReply>) => this.receive(event.data);
    worker.onerror = (event) => {
      worker.terminate();
      this.worker = null;
      this.forget();
      this.onFault(event.message || "the air worker stopped");
    };
    this.worker = worker;
    return worker;
  }

  private forget(): void {
    this.waiting = null;
    this.sent = null;
  }

  private receive(reply: AirReply): void {
    const asked = this.waiting;
    if (asked === null || reply.id !== asked.id) return;
    if ("fault" in reply) {
      this.forget();
      this.onFault(reply.fault);
      return;
    }
    this.waiting = null;
    this.onAnswer({ answer: reply, moment: asked.moment, views: asked.views });
  }
}
