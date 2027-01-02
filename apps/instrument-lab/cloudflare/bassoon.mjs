// A bare name with a query and old Explorer links must both resolve
// beside the relative solver, score, and recording assets.
const documentPaths = new Set([
  "/bassoon", "/bassoon/index.html",
  "/instrument-tests/bassoon", "/instrument-tests/bassoon/", "/instrument-tests/bassoon/index.html",
]);

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    if (documentPaths.has(url.pathname)) {
      url.pathname = "/bassoon/";
      return Response.redirect(url, 307);
    }
    if (url.pathname.startsWith("/bassoon/")) return env.ASSETS.fetch(request);
    // The wildcard can also match a similarly named page or an old attachment.
    return (url.pathname.startsWith("/instrument-tests/") ? env.EXPLORER : env.SITE).fetch(request);
  },
};
