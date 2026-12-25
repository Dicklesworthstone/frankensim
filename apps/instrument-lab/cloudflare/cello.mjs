// Matched files are served directly by Assets: the recital in /cello/, the
// playable cello in /cello/play/ and the gold studio in /cello/gold/, which is
// the recital published here until 25 December 2026. Pages opened before then
// still ask for its files under /cello/assets/. Older ones are at STUDIOS.
export default {
  async fetch(request,env){
    const url=new URL(request.url);
    // Without the slash the studio's relative files would be looked up here.
    if(url.pathname==="/cello/gold" || url.pathname==="/cello/play"){
      url.pathname+="/";
      return Response.redirect(url,308);
    }
    if(url.pathname.startsWith("/cello/play/") || url.pathname.startsWith("/cello/gold/"))
      return env.ASSETS.fetch(request);
    if(url.pathname.startsWith("/cello/assets/")){
      const kept=await env.ASSETS.fetch(new Request(new URL(url.pathname.replace("/cello/","/cello/gold/"),url),request));
      if(kept.status!==404)return kept;
    }
    return env.STUDIOS.fetch(request);
  }
};
