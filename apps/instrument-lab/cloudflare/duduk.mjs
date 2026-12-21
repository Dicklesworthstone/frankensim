// Keep the score, microphones and WASM relative to one canonical directory.
const studio = "/duduk/";
const old = "/instrument-tests/duduk";

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    const path = url.pathname;
    if (path === "/duduk" || path === old || path === old + "/" || path === old + "/index.html") {
      url.pathname = studio;
      return Response.redirect(url, 307);
    }
    if (path.startsWith(studio)) return env.ASSETS.fetch(request);
    // Existing Explorer files and similarly named pages still belong to their original Workers.
    return (path.startsWith("/instrument-tests/") ? env.EXPLORER : env.SITE).fetch(request);
  }
};
