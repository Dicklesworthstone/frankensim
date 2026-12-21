import {LiveMidiInput, type MidiExpressionMessage} from "./midiInput.ts";

type Receiver = {
  accept: (message: MidiExpressionMessage, timeStamp: number) => void;
  reset: () => void;
};

/** One permission request, a separate gesture history per input. Call from
 * the play gesture. Messages from replaced ports and late grants are ignored. */
export function listenToMidi(
  attach: (id: string, name: string) => Receiver,
  report: (text: string, denied?: boolean, ready?: {id: string; name: string}[]) => void,
) {
  const ports = new Map<string, {device:MIDIInput; input: LiveMidiInput; receiver: Receiver; name: string; ready: boolean; failed: boolean}>();
  let access: MIDIAccess | undefined, closed = false;
  function describe() {
    if (closed) return;
    const all = [...ports.values()];
    // Select by identity, even when two controllers report the same name.
    const ready = all.filter(p => p.ready).map(p => ({id: p.device.id, name: p.name}));
    const names = ready.map(p => p.name);
    const failed = all.filter(p => p.failed).map(p => p.name);
    if (failed.length) names.push("Could not open " + failed.join(", "));
    report(names.join(" · ") || (all.length ? "Opening inputs…" : "Plug in a controller to play."), false, ready);
  }
  function reconcile() {
    if (!access || closed) return;
    for (const [id, port] of ports) {
      if (access.inputs.get(id) === port.device && port.device.state === "connected") continue;
      ports.delete(id);
      port.input.dispose();
    }
    for (const device of access.inputs.values()) {
      const {id} = device;
      if (device.state !== "connected" || ports.has(id)) continue;
      const name = device.name || "MIDI input", receiver = attach(id, name);
      const input = new LiveMidiInput({
        requestAccess: async () => access!,
        onMessage() {},
        onExpression: receiver.accept,
        onReset: receiver.reset,
        onState: ({status}) => {
          const port = ports.get(id);
          if (!port) return;
          port.ready = status === "connected";
          port.failed = status === "error";
          describe();
        }
      });
      ports.set(id, {device, input, receiver, name, ready:false, failed:false});
      input.select(id);
      void input.connect();
    }
    describe();
  }
  function refuse(text: string) {
    // The caller needs its subscription back to dispose it, even if
    // requestMIDIAccess throws before returning a promise.
    queueMicrotask(() => { if (!closed) report(text, true); });
  }
  async function start() {
    if (typeof navigator.requestMIDIAccess !== "function") {
      refuse("Unavailable here. Use keys or touch.");
      return;
    }
    report("Waiting for permission…");
    try {
      const grant = await navigator.requestMIDIAccess({sysex:false});
      if (closed) return;
      access = grant;
      access.addEventListener("statechange", reconcile);
      reconcile();
    } catch {
      refuse("Access denied. Use keys or touch.");
    }
  }
  void start();
  return {
    reset() { for (const {receiver} of ports.values()) receiver.reset(); },
    dispose() {
      closed = true;
      access?.removeEventListener("statechange", reconcile);
      for (const {input} of ports.values()) input.dispose();
      ports.clear();
    }
  };
}
