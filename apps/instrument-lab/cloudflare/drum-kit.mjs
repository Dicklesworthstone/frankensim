export default {
  fetch(request,env) {
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    const path=url.pathname;
    if(path==="/drum-kit" || /^\/instrument-tests\/drum-kit(?:\/(?:index\.html)?)?$/.test(path)){
      url.pathname="/drum-kit/";
      return Response.redirect(url,307);
    }
    if(path.startsWith("/drum-kit/"))return env.ASSETS.fetch(request);
    return (path.startsWith("/instrument-tests/")?env.EXPLORER:env.SITE).fetch(request);
  }
};
