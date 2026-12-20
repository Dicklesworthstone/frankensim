const path="/clarinet";
const studio="/instrument-tests/clarinet/";

export default {
  fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    // The Explorer iframe requests the old studio with ?embed. Send it
    // to the current performance while keeping already open scores playable.
    if(url.pathname===path || url.pathname===studio || url.pathname===studio+"index.html"){
      url.pathname=path+"/";
      return Response.redirect(url,307);
    }
    if(url.pathname.startsWith(studio))return env.EXPLORER.fetch(request);
    // Let the standalone audio worker and worklet share a queue. The
    // Explorer's iframe inherits the isolation policy of its parent.
    if(url.pathname===path+"/" && url.searchParams.has("play") && !url.searchParams.has("embed")){
      return env.ASSETS.fetch(request).then(asset=>{
        const response=new Response(asset.body,asset);
        response.headers.set("Cross-Origin-Opener-Policy","same-origin");
        response.headers.set("Cross-Origin-Embedder-Policy","require-corp");
        return response;
      });
    }
    if(url.pathname.startsWith(path+"/"))return env.ASSETS.fetch(request);
    return env.SITE.fetch(request);
  }
};
