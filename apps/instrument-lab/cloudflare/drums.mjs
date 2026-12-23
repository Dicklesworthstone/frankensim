const path = "/drums";

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    // Takes, Wasm and audio worklet resolve relative to the directory.
    if (url.pathname === path) {
      url.pathname += "/";
      return Response.redirect(url, 308);
    }
    if (url.pathname.startsWith(path + "/")) return env.ASSETS.fetch(request);
    // The suffix wildcard also matches unrelated paths such as /drumsticks.
    return env.SITE.fetch(request);
  },
};
