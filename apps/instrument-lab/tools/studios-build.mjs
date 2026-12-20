// node tools/studios-build.mjs OUT
// Copy the share cards of the pages studios.mjs serves, named by their content, and
// list them in cards.json. A page whose share/<name>/ is incomplete gets no card.
// Keep published images in share/<name>/previous/ under their hashed names
// so old links survive a build into an empty OUT.
import {createHash} from "node:crypto";
import {existsSync,mkdirSync,readdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname,join} from "node:path";
import {fileURLToPath} from "node:url";

const share=join(dirname(fileURLToPath(import.meta.url)),"../share");
const size={opengraph:[1200,630],twitter:[1200,600]};
const digest=png=>createHash("sha256").update(png).digest("hex").slice(0,12);

export function build(out,names=["violin","oboe","cello"],from=share){
  mkdirSync(out,{recursive:true});
  const cards={};
  for(const name of names){
    const previous=join(from,name,"previous");
    if(existsSync(previous)){
      mkdirSync(join(out,name),{recursive:true});
      for(const file of readdirSync(previous)){
        const match=/^(?:opengraph|twitter)-image-([0-9a-f]{12})\.png$/.exec(file);
        if(!match)continue;
        const png=readFileSync(join(previous,file));
        if(digest(png)!==match[1])throw new Error(`${name}: changed bytes for ${file}`);
        writeFileSync(join(out,name,file),png);
      }
    }
    const source=kind=>join(from,name,kind+"-image.png");
    if(!existsSync(join(from,name,"meta.json")) || !Object.keys(size).every(kind=>existsSync(source(kind))))continue;
    const {title,description,imageAlt}=JSON.parse(readFileSync(join(from,name,"meta.json"),"utf8"));
    if(![title,description,imageAlt].every(text=>typeof text==="string" && text.trim()))throw new Error(`${name}: meta.json needs title, description and imageAlt`);
    const card=cards[name]={title,description,imageAlt};
    mkdirSync(join(out,name),{recursive:true});
    for(const [kind,[width,height]] of Object.entries(size)){
      const png=readFileSync(source(kind));
      if(png.readUInt32BE(16)!==width || png.readUInt32BE(20)!==height)throw new Error(`${name}: ${kind} is not ${width}x${height}`);
      card[kind]=`${kind}-image-${digest(png)}.png`;
      writeFileSync(join(out,name,card[kind]),png);
    }
  }
  writeFileSync(join(out,"cards.json"),JSON.stringify(cards));
  return cards;
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  if(process.argv.length!==3)throw new Error("usage: node tools/studios-build.mjs OUT");
  const cards=build(process.argv[2]);
  console.log(`share cards: ${Object.keys(cards).join(", ")||"none yet"}`);
}
