// Fetch what a page cannot do without over a line that may stall or drop.
// A lost line is not an error to show and stop at: ask again until the line is
// back. An answer that asking again cannot change is one, and is thrown.

/** The line is at fault and not the file. */
export class LineError extends Error {}

const SILENCE = 8000;

/** One request for the whole file. Gives up when the line has said nothing for
 * eight seconds. A slow line that still delivers may take as long as it needs.
 * `came` hears how many bytes have arrived. */
export async function fetchFile(url: string, signal?: AbortSignal, cache?: RequestCache,
  came?: (bytes: number) => void): Promise<ArrayBuffer> {
  const line = new AbortController();
  const stop = () => line.abort();
  if (signal?.aborted) stop();
  signal?.addEventListener("abort", stop, { once: true });
  let silence: ReturnType<typeof setTimeout> | undefined;
  const heard = () => {
    clearTimeout(silence);
    silence = setTimeout(stop, SILENCE);
  };
  heard();
  try {
    const answer = await fetch(url, { signal: line.signal, cache });
    if (answer.status === 429 || answer.status >= 500) throw new LineError("HTTP " + answer.status);
    if (!answer.ok) throw Error("Missing " + url);
    if (!answer.body) return await answer.arrayBuffer();
    const reader = answer.body.getReader();
    const parts: Uint8Array<ArrayBuffer>[] = [];
    let bytes = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      heard();
      came?.(bytes += value.length);
    }
    return await new Blob(parts).arrayBuffer();
  } catch (cause) {
    signal?.throwIfAborted();
    // Browsers report a lost line as a TypeError and the silence as an AbortError.
    const lost = cause instanceof TypeError || (cause instanceof DOMException && cause.name === "AbortError");
    throw lost ? new LineError("The connection was lost", { cause }) : cause;
  } finally {
    clearTimeout(silence);
    signal?.removeEventListener("abort", stop);
  }
}

let missing = 0;
let report: (lost: boolean) => void = () => {};
/** Told when a file has failed to arrive twice in a row, and again when none is missing. */
export const onLine = (listener: (lost: boolean) => void) => {
  report = listener;
};

/** Load until it works: after 0.5, 1, 2, 4 and then every 8 seconds, and at once
 * when the browser says that it is online again. */
export async function insist<T>(load: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  let lost = false;
  try {
    for (let n = 0; ; n++) {
      try {
        return await load();
      } catch (e) {
        if (signal?.aborted || !(e instanceof LineError)) throw e;
      }
      if (n === 1) {
        lost = true;
        if (++missing === 1) report(true);
      }
      await new Promise<void>((resolve) => {
        const go = () => {
          clearTimeout(timer);
          removeEventListener("online", go);
          signal?.removeEventListener("abort", go);
          resolve();
        };
        const timer = setTimeout(go, Math.min(8000, 500 * 2 ** n));
        addEventListener("online", go);
        signal?.addEventListener("abort", go);
      });
      signal?.throwIfAborted();
    }
  } finally {
    if (lost && --missing === 0) report(false);
  }
}

export async function sha256(bytes: ArrayBuffer) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, "0")).join("");
}

/** The file, once `check` accepts what was made of it. A damaged copy is fetched
 * once more past the browser's cache. */
export async function insistOn<T>(url: string, check: (file: ArrayBuffer) => Promise<T>, signal?: AbortSignal): Promise<T> {
  const ask = (cache?: RequestCache) => insist(() => fetchFile(url, signal, cache), signal);
  try {
    return await check(await ask());
  } catch (e) {
    if (signal?.aborted || (e instanceof Error && e.message === "Missing " + url)) throw e;
    return check(await ask("reload"));
  }
}

/** A part of the page's own program. Browsers may keep a failed import, so ask
 * only a few times; after that only a reload helps. */
export async function program<T>(load: () => Promise<T>): Promise<T> {
  for (let wait = 500; ; wait *= 2) {
    try {
      return await load();
    } catch (cause) {
      if (wait > 4000) throw new LineError("A part of the page did not arrive", { cause });
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
  }
}
