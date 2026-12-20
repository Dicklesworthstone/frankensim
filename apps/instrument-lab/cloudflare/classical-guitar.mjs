const path = "/classical-guitar";

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    // The score, Wasm, audio worklet and checkpoints resolve relative to the directory.
    if (url.pathname === path) {
      url.pathname += "/";
      return Response.redirect(url, 308);
    }
    if (url.pathname.startsWith(path + "/")) return env.ASSETS.fetch(request);
    // The suffix wildcard includes bare names with queries and unrelated paths.
    return env.SITE.fetch(request);
  },
};
