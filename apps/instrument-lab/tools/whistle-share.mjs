import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";

const url="https://frankensim.org/tin-whistle/";
const title="The Tin Whistle · How breath becomes a note";
const description="Hear the Irish jig “Maid on the Green” on a simulated tin whistle. Slow the air jet to 1/400 speed, follow the pressure waves and try the same tune in 14K gold.";
const alt="The Tin Whistle. A brass whistle with an emerald mouthpiece crosses turquoise and gold traces of the air pressure inside its bore.";

// The studio serves static HTML. A crawler sees both images without
// loading the concert archive, executing JavaScript or entering Explorer.
export function sharePage(html,emit){
  function image(name,height){
    const png=readFileSync(new URL("../tin-whistle-share/"+name+".png",import.meta.url));
    if(png.length<33||png.subarray(0,8).toString("hex")!=="89504e470d0a1a0a"||
        png.toString("ascii",12,16)!=="IHDR"||png.readUInt32BE(16)!==1200||png.readUInt32BE(20)!==height)
      throw Error("Invalid whistle image "+name);
    const digest=createHash("sha256").update(png).digest("hex").slice(0,16);
    const asset="share/"+name+"-"+digest+".png";
    emit(asset,png);
    return url+asset;
  }
  if(!html.includes("</title>")||html.includes('property="og:image"'))
    throw Error("Unexpected whistle page head");
  return html.replace("</title>",`</title>
<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="FrankenSim">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${image("opengraph",630)}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${image("twitter",600)}">
<meta name="twitter:image:alt" content="${alt}">`);
}
