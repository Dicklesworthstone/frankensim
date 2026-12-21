// The recital resolves its motion, audio and live worker relative to /piano/.
export default {
  fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    const path=url.pathname;
    if(path==="/piano" || /^\/instrument-tests\/piano(?:\/(?:index\.html)?)?$/.test(path)){
      url.pathname="/piano/";
      return Response.redirect(url,307);
    }
    if(path.startsWith("/piano/"))return env.ASSETS.fetch(request);
    // Leave old files and similarly named pages with their original sites.
    return (path.startsWith("/instrument-tests/")?env.EXPLORER:env.SITE).fetch(request);
  }
};
