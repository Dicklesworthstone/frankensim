const root = "/double-bass";
const legacy = "/instrument-tests" + root;

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    if (url.pathname === root || url.pathname === legacy || url.pathname === legacy + "/") {
      url.pathname = root + "/";
      return Response.redirect(url, 308);
    }
    if (url.pathname.startsWith(root + "/")) return env.ASSETS.fetch(request);
    return env.SITE.fetch(request);
  }
};
