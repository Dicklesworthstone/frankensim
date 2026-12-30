// A worker that answers questions. Each one carries a number, so that the
// answer finds whoever asked.
type Question<Q> = { turn: number; question: Q };
type Answer<A> = { turn: number; answer: A; error?: string };

/** On the page: ask(question, buffers the page no longer needs). */
export function asking<Q, A>(worker: Worker) {
  const waiting = new Map<number, { resolve: (answer: A) => void; reject: (e: Error) => void }>();
  let turn = 0, broken: Error | undefined;
  worker.onmessage = ({ data }: MessageEvent<Answer<A>>) => {
    const { resolve, reject } = waiting.get(data.turn)!;
    waiting.delete(data.turn);
    if (data.error) reject(Error(data.error));
    else resolve(data.answer);
  };
  // What goes wrong with a question comes back as its answer. This is a
  // worker that did not start, and it never will.
  worker.onerror = () => {
    broken = Error("The background worker did not start");
    for (const { reject } of waiting.values()) reject(broken);
    waiting.clear();
  };
  return (question: Q, handOver: Transferable[] = []) => new Promise<A>((resolve, reject) => {
    if (broken) return reject(broken);
    waiting.set(++turn, { resolve, reject });
    worker.postMessage({ turn, question }, handOver);
  });
}

/** In the worker: how to answer, and which buffers of the answer to hand over. */
export function answering<Q, A>(work: (question: Q) => A | Promise<A>, handOver: (answer: A) => Transferable[]) {
  self.onmessage = async ({ data: { turn, question } }: MessageEvent<Question<Q>>) => {
    try {
      const answer = await work(question);
      self.postMessage({ turn, answer }, { transfer: handOver(answer) });
    } catch (error) {
      self.postMessage({ turn, error: error instanceof Error ? error.message : String(error) });
    }
  };
}
