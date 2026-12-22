import "./openPerformance.css";

const connection = (navigator as Navigator & {connection?: {saveData?: boolean}}).connection;
export const saveTransfer = location.protocol !== "file:" &&
  (matchMedia("(pointer: coarse), (max-width: 680px)").matches || !!connection?.saveData);

/** Let a phone open the notes or live instrument without fetching a recital.
 * The poster is already shipped for link previews. Never contact the public
 * site from a local copy. The studio keeps ownership of loading and retries. */
export function openPerformance(title: string, detail: string, size: string,
  live?: HTMLButtonElement): Promise<boolean> {
  if (!saveTransfer) return Promise.resolve(false);
  const main = document.querySelector("main")!;
  const cover = document.createElement("section");
  cover.className = "performance-cover";
  const card = document.querySelector<HTMLMetaElement>('meta[property="og:image"]');
  const canonical = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
  if (card && canonical && card.content.startsWith(canonical.href)) {
    const image = document.createElement("img");
    image.alt = "";
    image.onerror = () => { image.hidden = true; };
    image.src = "./" + card.content.slice(canonical.href.length);
    cover.append(image);
  }
  const heading = document.createElement("h2");
  heading.textContent = title;
  const text = document.createElement("p");
  text.textContent = detail;
  const load = document.createElement("button");
  load.type = "button";
  load.textContent = "Load performance · about " + size + " MB";
  cover.append(heading, text, load);
  main.classList.add("awaiting-performance");
  main.querySelector("header")!.after(cover);
  return new Promise(resolve => {
    function open(keyboard: boolean) {
      if (live) live.onclick = null;
      cover.remove();
      main.classList.remove("awaiting-performance");
      resolve(keyboard);
    }
    load.onclick = () => open(false);
    if (live) live.onclick = () => open(true);
  });
}
