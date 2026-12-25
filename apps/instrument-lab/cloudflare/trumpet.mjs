import { listen } from "./listen.mjs";

const path = "/trumpet";
const media = /^\/trumpet\/listen\/([a-f0-9]{64})\/((?:silver|linear|gold)\/(?:front|beside|first|third)\.flac)$/;

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    // The takes, the scripts and the notes resolve relative to the directory.
    if (url.pathname === path) {
      url.pathname += "/";
      return Response.redirect(url, 308);
    }
    const take = media.exec(url.pathname);
    if (take) return listen(request, env, `${path}/${take[2]}`, take[1]);
    if (url.pathname.startsWith(path + "/")) return env.ASSETS.fetch(request);
    // The wildcard also matches names that only begin alike.
    return env.SITE.fetch(request);
  },
};
