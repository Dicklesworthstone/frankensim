// Keys on a timeline and two fingers on a picture, the same on every page.

/** A range input's own arrow keys move by its step, which is one sample on our
 * timelines, and Space does nothing there. Move by seconds, play with Space, and
 * say the time in place of a sample number. */
export function timelineKeys(input: HTMLInputElement, perSecond: number, play: () => void) {
  const say = () => {
    const t = Math.floor(input.valueAsNumber / perSecond);
    input.setAttribute("aria-valuetext", Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0"));
  };
  const steps: Record<string, number> = {
    ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10,
  };
  input.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.key === " ") {
      e.preventDefault();
      e.stopPropagation();
      if (!e.repeat) play();
      return;
    }
    const step = steps[e.key];
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();
    input.valueAsNumber += step * perSecond;
    input.dispatchEvent(new Event("input"));
    say();
  });
  input.addEventListener("focus", say);
  input.addEventListener("input", say);
}

/** Two fingers on `area`: `move` gets the change of their distance as a factor
 * and of their middle in CSS pixels. The result tells whether two are down, so
 * that turning with one finger can wait. */
export function pinch(area: HTMLElement, move: (scale: number, dx: number, dy: number) => void) {
  const fingers = new Map<number, [number, number]>();
  const measure = () => {
    const [[ax, ay], [bx, by]] = [...fingers.values()] as [[number, number], [number, number]];
    return [Math.max(12, Math.hypot(ax - bx, ay - by)), (ax + bx) / 2, (ay + by) / 2] as const;
  };
  area.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch" && fingers.size < 2) fingers.set(e.pointerId, [e.clientX, e.clientY]);
  });
  area.addEventListener("pointermove", (e) => {
    if (!fingers.has(e.pointerId)) return;
    const before = fingers.size === 2 ? measure() : undefined;
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (!before) return;
    const after = measure();
    move(after[0] / before[0], after[1] - before[1], after[2] - before[2]);
  });
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"] as const)
    area.addEventListener(end, (e) => fingers.delete(e.pointerId));
  return () => fingers.size === 2;
}

/** What to tell the visitor about turning and zooming. */
export const byTouch = () => matchMedia("(pointer: coarse)").matches;
