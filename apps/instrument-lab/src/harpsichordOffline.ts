import type { Take } from "./harpsichord";
import { boardTable } from "./harpsichordLive";
import { construction, scoreCommands } from "./harpsichordPacket";
import liveUrl from "./harpsichordArm.wasm?url&no-inline";

/** The live keyboard and score transport keep their clocks and receivers. */
export function offlineBank(pauseScore: () => void) {
  const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const panel = get("offlineBank"),
    files = get("bankFiles"),
    status = get("bankStatus");
  const range = get<HTMLSelectElement>("bankRange"),
    cancel = get("bankCancel");
  const kernel = get<HTMLButtonElement>("bankKernel"),
    keyboard = get<HTMLButtonElement>("bankLive");
  let take: Take;
  let request: AbortController | undefined;

  function stop(message: string) {
    request?.abort();
    request = undefined;
    kernel.disabled = keyboard.disabled = range.disabled = false;
    cancel.hidden = true;
    status.textContent = message;
  }
  function clear() {
    stop("");
    for (const audio of files.querySelectorAll("audio")) {
      audio.pause();
      URL.revokeObjectURL(audio.src);
    }
    files.replaceChildren();
  }
  function pause(except?: HTMLAudioElement) {
    for (const audio of files.querySelectorAll("audio")) if (audio !== except) audio.pause();
  }
  async function render(live: boolean) {
    if (request) return;
    request = new AbortController();
    const { signal } = request;
    kernel.disabled = keyboard.disabled = range.disabled = true;
    cancel.hidden = false;
    const name = live ? "Keyboard engine" : "Shared kernel";
    const frames = Math.round((range.value === "all" ? take.seconds : Math.min(8, take.seconds)) * take.rate);
    const fail = (e: unknown) => {
      if (!signal.aborted) stop(name + " stopped · " + String(e));
    };
    status.textContent = "Loading the " + take.wood + " bridge…";
    try {
      const response = await fetch(boardTable(take), { signal });
      if (!response.ok) throw Error("Missing bridge data.");
      const table = await response.arrayBuffer();
      if (signal.aborted) return;
      const { geometry, ports } = construction(table, take);
      const events = scoreCommands(take);
      const worker = new Worker(new URL("./kernel/render.mjs", document.baseURI), { type: "module" });
      signal.addEventListener("abort", () => worker.terminate(), { once: true });
      worker.onerror = (e) => fail(e.message || "Could not open the render worker.");
      worker.onmessage = ({ data }) => {
        if (signal.aborted) return;
        if (data.error) return fail(data.error);
        if (!data.file) {
          status.textContent =
            name + " · " + Math.floor((100 * data.frame) / frames) + "% · " + data.strikes + " strokes";
          return;
        }
        const kind = live ? "keyboard" : "kernel";
        const previous = files.querySelector<HTMLAudioElement>("." + kind + " audio");
        const row = document.createElement("div"),
          link = document.createElement("a");
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "metadata";
        audio.setAttribute("aria-label", name);
        audio.onplay = () => {
          if (audio.paused || !audio.isConnected) return;
          pauseScore();
          pause(audio);
        };
        audio.src = link.href = URL.createObjectURL(new Blob([data.file], { type: "audio/wav" }));
        link.download = ["K208", take.id.slice(0, 12), range.value, kind].join("-") + ".wav";
        link.textContent = "Save WAV";
        row.className = kind;
        row.append(name, audio, link);
        if (previous) {
          previous.pause();
          URL.revokeObjectURL(previous.src);
          previous.parentElement!.replaceWith(row);
        } else files.append(row);
        stop(
          name +
            " · " +
            data.strikes +
            " strokes · " +
            frames.toLocaleString() +
            " stereo frames · " +
            (3 * data.peak).toPrecision(4) +
            " Pa peak" +
            (data.energy ? " · energy imbalance " + data.energy[6].toExponential(2) + " J" : ""),
        );
      };
      worker.postMessage({ geometry, ports, frames, events, live: live && new URL(liveUrl, document.baseURI).href }, [
        geometry.buffer,
        table,
      ]);
    } catch (e) {
      fail(e);
    }
  }
  cancel.onclick = () => stop("Render cancelled.");
  kernel.onclick = () => void render(false);
  keyboard.onclick = () => void render(true);
  range.onchange = clear;
  window.addEventListener("pagehide", clear);
  function follow(next: Take) {
    if (next === take) return;
    clear();
    take = next;
    panel.hidden = !!take.levers || !!take.arm || take.rate !== 48000;
  }
  return { follow, pause };
}
