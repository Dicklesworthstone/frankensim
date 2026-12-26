/** Answer with one recording, whole or in the byte range a media element asks for, after checking it against its digest.
 * `file` is the asset's path from the root of the site, `sha` the SHA-256 that the page's index names. */
export async function listen(request, env, file, sha) {
  if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, { status: 405 });
  const asset = await env.ASSETS.fetch(new Request(new URL(file, request.url)));
  if (asset.status !== 200) return new Response(null, { status: 404 });
  const bytes = await asset.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(hash, n => n.toString(16).padStart(2, "0")).join("") !== sha) return new Response(null, { status: 409 });

  const size = bytes.byteLength, tag = `"${sha}"`;
  const headers = new Headers({
    "Content-Type": file.endsWith(".mp4") ? "audio/mp4" : "audio/flac", "Accept-Ranges": "bytes", "ETag": tag,
    "Cache-Control": "public, max-age=31536000, immutable",
  });
  const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers.get("range") || "");
  const validator = request.headers.get("if-range");
  let start = 0, end = size, status = 200;
  if (request.method === "GET" && range && (range[1] || range[2]) && (!validator || validator === tag)) {
    start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
    if (range[1] && range[2]) end = Math.min(size, Number(range[2]) + 1);
    if (start >= end) return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${size}` } });
    headers.set("Content-Range", `bytes ${start}-${end - 1}/${size}`);
    status = 206;
  }
  headers.set("Content-Length", String(end - start));
  return new Response(request.method === "HEAD" ? null : new Uint8Array(bytes, start, end - start), { status, headers });
}
