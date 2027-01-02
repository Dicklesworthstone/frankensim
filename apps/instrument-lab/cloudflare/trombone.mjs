const path = "/trombone";
const explorer = "/instrument-tests" + path;
const live = "https://frankensim.org/trombone/?play=1";
const title = "Play the trombone live | FrankenSim";
const description = "Play a B-flat tenor with your keyboard, touch or MIDI. Ride the slide, shape the breath and watch the lips set the air column ringing.";
const meta = content => ({ element(e) { e.setAttribute("content", content); } });

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    if (url.pathname.startsWith(explorer)) {
      const rest = url.pathname.slice(explorer.length);
      if (rest !== "" && rest !== "/" && rest !== "/index.html") return env.EXPLORER.fetch(request);
      url.pathname = path + "/";
      return Response.redirect(url, 307);
    }
    if (url.pathname === path) {
      url.pathname += "/";
      return Response.redirect(url, 308);
    }
    if (!url.pathname.startsWith(path + "/")) return env.SITE.fetch(request);
    const page = await env.ASSETS.fetch(request);
    if (url.pathname !== path + "/" || !url.searchParams.has("play") || !page.ok || !page.body) return page;
    // The same app opens on the live keyboard. Give crawlers a card for
    // that link even if they never run JavaScript.
    return new HTMLRewriter()
      .on("title", { element(e) { e.setInnerContent(title); } })
      .on('link[rel="canonical"]', { element(e) { e.setAttribute("href", live); } })
      .on('meta[property="og:url"]', meta(live))
      .on('meta[property="og:title"]', meta(title))
      .on('meta[name="twitter:title"]', meta(title))
      .on('meta[name="description"]', meta(description))
      .on('meta[property="og:description"]', meta(description))
      .on('meta[name="twitter:description"]', meta(description))
      .transform(page);
  },
};
