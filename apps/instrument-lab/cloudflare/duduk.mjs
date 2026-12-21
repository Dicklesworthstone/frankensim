// Keep the score, microphones and WASM relative to one canonical directory.
const studio = "/duduk/";
const old = "/instrument-tests/duduk";

// A native media element can start on the first frames and seek to
// another phrase. Check the complete recording against the score's
// digest here, before returning any range, just as the Blob player does.
async function track(request, env, sha, file) {
  if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, {status: 405});
  const asset = await env.ASSETS.fetch(new Request(new URL(studio + file, request.url)));
  if (asset.status !== 200) return new Response(null, {status: 404});
  const bytes = await asset.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(hash, n => n.toString(16).padStart(2, "0")).join("") !== sha)
    return new Response(null, {status: 409});

  const size = bytes.byteLength, tag = '"' + sha + '"';
  const headers = new Headers({
    "Content-Type": "audio/flac", "Accept-Ranges": "bytes", "ETag": tag,
    "Cache-Control": "public, max-age=31536000, immutable"
  });
  const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers.get("range") || "");
  const validator = request.headers.get("if-range");
  let start = 0, end = size, status = 200;
  if (request.method === "GET" && range && (range[1] || range[2]) && (!validator || validator === tag)) {
    start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
    if (range[1] && range[2]) end = Math.min(size, Number(range[2]) + 1);
    if (start >= end) return new Response(null, {status: 416, headers: {"Content-Range": "bytes */" + size}});
    headers.set("Content-Range", `bytes ${start}-${end-1}/${size}`);
    status = 206;
  }
  headers.set("Content-Length", String(end - start));
  return new Response(request.method === "HEAD" ? null : new Uint8Array(bytes, start, end-start), {status, headers});
}

export default {
  fetch(request, env) {
    const url = new URL(request.url);
    if (url.host !== "frankensim.org") return new Response(null, { status: 404 });
    const path = url.pathname;
    if (path === "/duduk" || path === old || path === old + "/" || path === old + "/index.html") {
      url.pathname = studio;
      return Response.redirect(url, 307);
    }
    const media = /^\/duduk\/listen\/([a-f0-9]{64})\/((?:low|a|gold)\/(?:reed|centre|foot|direct|audience)\.flac)$/.exec(path);
    if (media) return track(request, env, media[1], media[2]);
    if (path.startsWith(studio)) return env.ASSETS.fetch(request);
    // Existing Explorer files and similarly named pages still belong to their original Workers.
    return (path.startsWith("/instrument-tests/") ? env.EXPLORER : env.SITE).fetch(request);
  }
};
