const path="/clarinet";

export default {
  fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    if(url.pathname===path){
      // Preserve shared query parameters and give relative assets a base.
      url.pathname+="/";
      return Response.redirect(url,307);
    }
    if(url.pathname.startsWith(path+"/"))return env.ASSETS.fetch(request);
    return env.SITE.fetch(request);
  }
};
