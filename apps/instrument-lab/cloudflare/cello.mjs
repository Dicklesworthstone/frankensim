// Matched files, including /cello/play/, are served directly by Assets.
// Preserve the recital's URLs, including ranges and old content hashes.
export default {
  async fetch(request,env){
    const {pathname}=new URL(request.url);
    if(pathname==="/cello/play" || pathname.startsWith("/cello/play/"))
      return env.ASSETS.fetch(request);
    const response=await env.STUDIOS.fetch(request);
    if(pathname!=="/cello/" || request.method!=="GET" || !response.ok ||
        !response.headers.get("content-type")?.startsWith("text/html"))return response;
    // Older pages have a lab label here. Stop inserting once the
    // recital supplies its own link.
    let linked=false;
    return new HTMLRewriter()
      .on('header a[href="/cello/play/"]',{element(){linked=true;}})
      .on("header > span",{element(el){
        if(linked)return;
        linked=true;
        el.replace('<a style="font-size:16px;color:#ffbf72;margin-left:auto" href="/cello/play/">Play live · MIDI ↗</a>',{html:true});
      }}).transform(response);
  }
};
