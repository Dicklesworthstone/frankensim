// The thread that runs a live engine.
//
// A Worker is an ordinary thread. On a busy computer the system lets it wait, and a wait longer than
// the sound in hand is heard as a gap. The audio thread of a context is served in time. So where the
// browser can open a context that plays to no speaker (`sinkId: {type: 'none'}`, Chromium 110), the
// engine runs in the audio thread of such a context, and the context that plays only takes the sound
// from its queue. Measured on a Mac at a load of 180 to 220, ten notes and the pedal, seconds of
// computing per second of sound: 0.64 in a Worker, 0.41 here; with a soundboard of 76 coordinates
// 0.91 and 0.58 (2027-01-01).
//
// Firefox 159 and Safari 27.2 have no such context and keep the Worker. A second ordinary context that
// puts out zeros is no way round (tried 2027-01-01). In Firefox the context that plays then ran at 0.68 of
// real time, and the sink counted no gap. In Safari the second thread computed hardly faster than a
// Worker (0.57 and 0.62) and its blocks came later.
//
// An audio thread must not compute for seconds without a pause (macOS then takes its rank away), so a
// Worker assembles the engine and hands it over (worker.js, `handOver`).

async function silentContext(sampleRate, url) {
  if (typeof AudioContext !== 'function' || !('setSinkId' in AudioContext.prototype)) return null;
  let context;
  try {
    context = new AudioContext({ sampleRate, latencyHint: 'interactive', sinkId: { type: 'none' } });
    if (context.sinkId?.type !== 'none') throw new Error('this context would play');
    await context.audioWorklet.addModule(url);
    // Without a gesture on the page a context waits for ever. After one it starts, on a busy computer
    // later than after two seconds (2 of 13 starts at a load of 200, and a Worker is at its worst there).
    const patience = navigator.userActivation?.hasBeenActive ? 10000 : 2000;
    await Promise.race([context.resume(), new Promise((_, no) => setTimeout(() => no(new Error('the context did not start')), patience))]);
    return context;
  } catch {
    context?.close().catch(() => {});
    return null;
  }
}

/** A Worker with the live engine, or something that answers as one and runs the engine in an audio
 * thread. The caller sets `onmessage` and `onerror`, sends `init` first and ends with `terminate()`. */
export async function openEngine(baseUrl, sampleRate) {
  const context = await silentContext(sampleRate, `${baseUrl}/piano/audio-thread.js`);
  const worker = new Worker(`${baseUrl}/piano/worker.js`, { type: 'module', name: 'fs-impact-strings' });
  if (!context) return worker;
  const node = new AudioWorkletNode(context, 'fs-live-engine', { numberOfInputs: 0 });
  node.connect(context.destination);
  const host = {
    onmessage: null,
    onerror: null,
    postMessage(message, transfer = []) {
      if (message?.type === 'init') worker.postMessage({ ...message, handOver: true }, transfer);
      else node.port.postMessage(message, transfer);
    },
    terminate() {
      clearTimeout(patience);
      worker.terminate();
      if (context.state !== 'closed') context.close().catch(() => {});
    },
  };
  worker.onmessage = (event) => {
    if (event.data?.type !== 'adopt') { host.onmessage?.(event); return; }
    node.port.postMessage(event.data, [event.data.bytes, event.data.port]);
    worker.terminate();
    patience = setTimeout(() => fail('the audio thread did not take over the piano'), 15000);
  };
  worker.onerror = (event) => host.onerror?.(event);
  const fail = (message) => host.onerror?.(new ErrorEvent('error', { message, cancelable: true }));
  let patience = 0;
  node.port.onmessage = (event) => { clearTimeout(patience); host.onmessage?.(event); };
  node.onprocessorerror = () => fail('the audio thread stopped the piano');
  context.onstatechange = () => { if (context.state !== 'running' && context.state !== 'closed') context.resume().catch(() => {}); };
  return host;
}
