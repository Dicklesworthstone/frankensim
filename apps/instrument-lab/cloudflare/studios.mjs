// Every playable instrument lives at frankensim.org/<name>/. This Worker owns the
// addresses no instrument's own Worker has, and sends every old Explorer page on.
const explorer="/instrument-tests";

// Served here, straight from the Explorer's deployment: one copy, so the address
// plays whatever was last published. A page that gets its own Worker leaves this set.
const served=new Set(["violin","oboe","cello"]);
// These have a Worker of their own. Only their old Explorer page is redirected here.
const elsewhere=new Set(["flute","organ","harpsichord","tin-whistle","classical-guitar"]);
// The playable page beside a recital, when this Worker serves both.
const live={oboe:"oboe-live"};

const escape=text=>String(text).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"})[c]);

/** The share tags of one page. Without a card there is only the canonical address. */
export function shareTags(name,card,page=""){
  const url=`https://frankensim.org/${name}/`;
  const tags=[`<link rel="canonical" href="${url+page}">`];
  if(card){
    const meta=(kind,key,value)=>tags.push(`<meta ${kind}="${key}" content="${escape(value)}">`);
    meta("name","description",card.description);
    meta("property","og:type","website");
    meta("property","og:site_name","FrankenSim");
    meta("property","og:url",url+page);
    meta("property","og:title",card.title);
    meta("property","og:description",card.description);
    meta("property","og:image",url+card.opengraph);
    meta("property","og:image:type","image/png");
    meta("property","og:image:width",1200);
    meta("property","og:image:height",630);
    meta("property","og:image:alt",card.imageAlt);
    meta("name","twitter:card","summary_large_image");
    meta("name","twitter:title",card.title);
    meta("name","twitter:description",card.description);
    meta("name","twitter:image",url+card.twitter);
    meta("name","twitter:image:alt",card.imageAlt);
  }
  return tags.join("\n");
}

async function studio(name,request,env,path=""){
  const headers=new Headers(request.headers);
  // The page is rewritten, so the Explorer's validator does not describe it.
  headers.delete("if-none-match");
  headers.delete("if-modified-since");
  const [page,cards]=await Promise.all([
    env.EXPLORER.fetch(new Request(`https://frankensim.org${explorer}/${name}/${path}`,{method:request.method,headers,redirect:"manual"})),
    env.ASSETS.fetch(new Request("https://frankensim.org/cards.json")).then(r=>r.ok?r.json():{}).catch(()=>({}))
  ]);
  if(!page.ok || !(page.headers.get("content-type")||"").startsWith("text/html"))return page;
  const card=path&&cards[name]?{...cards[name],...cards[name].live}:cards[name];
  let tagged=false;
  const rewriter=new HTMLRewriter()
    .on('meta[property="og:image"]',{element(){tagged=true;}})
    .on("head",{element(head){
      // A page that brings its own share tags keeps them.
      head.onEndTag(end=>{if(!tagged)end.before(shareTags(name,card,path)+"\n",{html:true});});
    }});
  if(name==="violin"){
    // The playable violin ships independently of the recorded Chaconne.
    rewriter.on("#scene .head h1",{element(title){
      title.after('<a href="/violin/live/" style="display:inline-block;padding-top:5px;font-size:14px;font-weight:600">Play the violin live ↗</a>',{html:true});
    }});
  }
  if(name==="cello"){
    // Its script names the way back to the Explorer only at the old address. Here it leads to the front page's list.
    let first=true;
    rewriter.on("header a",{element(link){
      if(!first)return;
      first=false;
      link.setAttribute("href","/#studios");
      link.setAttribute("aria-label","FrankenSim: all instruments");
      link.setInnerContent("← All instruments");
    }});
    if(cards.cello)rewriter.on("title",{element(title){title.setInnerContent(cards.cello.title);}});
  }
  const response=rewriter.transform(page);
  const changed=new Response(response.body,response);
  changed.headers.delete("etag");
  return changed;
}

// The static host caps a file at 25 MiB and ignores Range, so a long recording is stored in
// parts. Present the parts as one seekable file: a browser starts it at once and fetches
// around each seek. /<name>/assets/joined/<sha>-<from>-<to>,... names the bytes to take from
// each part. The names are digests, so an answer never changes.
const joinable=/^\/assets\/joined\/((?:[0-9a-f]{64}-\d{1,9}-\d{1,9}(?:,(?=[0-9a-f])|(?=\.))){1,16})\.(flac|mp4)$/;
function cut(from,to){
  let at=0;
  return new TransformStream({transform(chunk,out){
    const a=Math.max(0,from-at),b=Math.min(chunk.length,to-at);
    if(a<b)out.enqueue(chunk.subarray(a,b));
    at+=chunk.length;
    if(at>=to)out.terminate();
  }});
}
async function joined(name,list,type,request,env){
  const parts=list.split(",").map(item=>{
    const [sha,from,to]=item.split("-");
    return {sha,from:Number(from),to:Number(to)};
  });
  if(parts.some(p=>p.from>=p.to))return new Response(null,{status:400});
  const size=parts.reduce((n,p)=>n+p.to-p.from,0);
  const headers=new Headers({"content-type":"audio/"+type,"accept-ranges":"bytes","cache-control":"public, max-age=31536000, immutable"});
  let start=0,end=size,status=200;
  const [,first,last]=/^bytes=(\d*)-(\d*)$/.exec(request.headers.get("range")||"")||[];
  if(first || last){
    if(first){start=Number(first);if(last)end=Math.min(size,Number(last)+1);}
    else start=Math.max(0,size-Number(last));
    if(start>=end){
      headers.set("content-range",`bytes */${size}`);
      return new Response(null,{status:416,headers});
    }
    status=206;
    headers.set("content-range",`bytes ${start}-${end-1}/${size}`);
  }
  const wanted=[];
  let at=0;
  for(const {sha,from,to} of parts){
    const a=Math.max(start-at,0),b=Math.min(end-at,to-from);
    if(a<b)wanted.push({sha,from:from+a,to:from+b});
    at+=to-from;
  }
  const open=async({sha})=>{
    const part=await env.EXPLORER.fetch(new Request(`https://frankensim.org${explorer}/${name}/assets/${sha}.bin`));
    if(!part.ok)throw new Error("Missing part "+sha);
    return part.body;
  };
  // Open the first part before answering, so a missing recording is a 404.
  let body;
  try{body=await open(wanted[0]);}catch{return new Response(null,{status:404});}
  if(request.method==="HEAD"){
    await body.cancel();
    headers.set("content-length",String(end-start));
    return new Response(null,{status,headers});
  }
  const {readable,writable}=new FixedLengthStream(end-start);
  void (async()=>{
    for(const [i,part] of wanted.entries())
      await (i?await open(part):body).pipeThrough(cut(part.from,part.to)).pipeTo(writable,{preventClose:true});
    await writable.close();
  })().catch(e=>writable.abort(e).catch(()=>{}));
  return new Response(readable,{status,headers});
}

export default {
  async fetch(request,env){
    const url=new URL(request.url);
    if(url.host!=="frankensim.org")return new Response(null,{status:404});
    const old=url.pathname.startsWith(explorer+"/");
    const [,name,rest]=(old?url.pathname.slice(explorer.length):url.pathname).match(/^\/([^/]+)(.*)$/)||[];

    if(old){
      // Documents move. Files stay, for pages that are already open.
      if((served.has(name) || elsewhere.has(name)) && (rest==="" || rest==="/" || rest==="/index.html")){
        url.pathname=`/${name}/`;
        return Response.redirect(url,307);
      }
      return env.EXPLORER.fetch(request);
    }
    // /flute?utm_source=... matches neither route of the flute's own Worker.
    if(elsewhere.has(name) && rest===""){
      url.pathname=`/${name}/`;
      return Response.redirect(url,307);
    }
    if(!served.has(name))return env.SITE.fetch(request);
    if(rest==="" || rest==="/index.html"){
      url.pathname=`/${name}/`;
      return Response.redirect(url,307);
    }
    if(rest==="/" || (live[name] && rest==="/"+live[name]))return studio(name,request,env,rest.slice(1));
    const recording=joinable.exec(rest);
    if(recording && (request.method==="GET" || request.method==="HEAD"))
      return joined(name,recording[1],recording[2],request,env);
    if(/^\/(opengraph|twitter)-image-[0-9a-f]{12}\.png$/.test(rest))return env.ASSETS.fetch(request);
    url.pathname=explorer+url.pathname;
    const file=await env.EXPLORER.fetch(new Request(url,request),{redirect:"manual"});
    const to=file.headers.get("location");
    if(!to)return file;
    const target=new URL(to,url);
    if(target.pathname.startsWith(`${explorer}/${name}/`))target.pathname=target.pathname.slice(explorer.length);
    return Response.redirect(target,file.status);
  }
};
