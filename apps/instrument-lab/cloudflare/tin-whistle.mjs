const path="/tin-whistle";

// Only the bare alias needs a redirect. Preserve the exact query, including
// flag parameters like ?gold. The normal studio and its files use assets first.
export default {
  fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    if(url.pathname===path){
      url.pathname+="/";
      return Response.redirect(url,307);
    }
    if(url.pathname.startsWith(path+"/"))return env.ASSETS.fetch(request);
    // A plain fetch skips the current site's zone route and reaches the
    // legacy origin. Send lookalikes through the same Worker as /*.
    return env.SITE.fetch(request);
  }
};
