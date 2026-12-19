export default {
  fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    if(url.pathname==="/organ"){
      // The player resolves its score, pressure fields and audio relative to this directory.
      url.pathname="/organ/";
      return Response.redirect(url,308);
    }
    if(url.pathname.startsWith("/organ/"))return env.ASSETS.fetch(request);
    return env.SITE.fetch(request);
  }
};
