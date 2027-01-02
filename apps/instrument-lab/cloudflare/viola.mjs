import {listen} from "./listen.mjs";

// The recital uses relative assets. Keep the slash and preserve the search
// string, including when an old Explorer link lands directly on the page.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    const play = path === "/viola/play" || path === "/viola/viola-play" || path === "/viola/viola-play.html";
    if (path === "/viola" || play || /^\/instrument-tests\/viola(?:\/|$)/.test(path)) {
      url.pathname = play ? "/viola/play/" : "/viola/";
      return Response.redirect(url, 308);
    }
    if (!path.startsWith("/viola/")) return new Response(null, {status:404});
    const take = /^\/viola\/(?:wood|gold|damped)-ear[012]-([a-f0-9]{64})\.mp3$/.exec(path);
    if (!take) return env.ASSETS.fetch(request);
    // Assets can return a whole file even for a one-byte range. Preserve
    // the shared recital handler's byte bounds and conditional requests.
    const response = await listen(request, env, path, take[1]);
    if (response.ok) response.headers.set("Content-Type", "audio/mpeg");
    return response;
  }
};
