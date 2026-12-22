// node share/drum-kit/render.mjs KIT_ENGINE FRESH_DIRECTORY
// The head is the reference grid of the rack tom. The trace is its microphone in Pa.
import {createRequire} from "node:module";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
const [engine,out]=process.argv.slice(2);
const {initSync,KitPiece}=await import(pathToFileURL(resolve(engine,"engine.js")));
initSync({module:readFileSync(join(engine,"engine_bg.wasm"))});
const p=new KitPiece("tom-12",1);
const r=p.radius();
p.strike(-.28*r,-.08*r,3.5);
const first=p.render(192,1);
const head={v:[...p.velocity()],xy:[...p.surfaceXY()],h:p.surfaceH(),r};
const pressure=[...first,...p.render(960,1)];
p.free();
mkdirSync(out);
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const browser=await chromium.launch({args:["--mute-audio","--renderer-process-limit=1"]});
try{
  const page=await browser.newPage();
  for(const [name,height] of [["opengraph",630],["twitter",600]]){
    const png=await page.evaluate(({head:{v,xy,h,r},pressure,height})=>{
      const canvas=document.createElement("canvas");
      canvas.width=2400; canvas.height=2*height;
      const g=canvas.getContext("2d");
      g.scale(2,2); g.translate(0,(height-600)/2);
      function gradient(a,b,colours){
        const f=g.createLinearGradient(...a,...b);
        colours.forEach((c,i)=>f.addColorStop(i/(colours.length-1),c));
        return f;
      }
      const metal=x=>gradient([-x,0],[x,0],["#41352d","#fff6da","#605649","#bd8c61","#fff1c9","#966f45","#302b2a"]);
      g.fillStyle=gradient([340,70],[1240,640],["#0c1014","#263234","#834325"]);
      g.fillRect(0,-20,1200,640);
      g.save();
      g.translate(907,282); g.rotate(-.16);
      const a=365,b=210;
      g.fillStyle=gradient([-a,0],[a,0],["#210f11","#812218","#c04e2e","#630f0a","#83291a","#1d1010"]);
      g.fillRect(-a,0,2*a,420);
      const oval=(x,y,w,h,colour)=>{
        g.fillStyle=colour;g.beginPath();g.ellipse(x,y,w,h,0,0,2*Math.PI);g.fill();
      };
      for(let i=0;i<6;i++){
        const t=(i+.5)*Math.PI/6;
        g.save();g.translate(a*Math.cos(t),b*Math.sin(t));
        const w=11+9*Math.sin(t);
        g.fillStyle=metal(w/3);g.fillRect(-w/3,0,2*w/3,160);
        g.fillStyle=metal(w);g.beginPath();g.roundRect(-w,92,w*2,80,w/2);g.fill();
        g.restore();
      }
      oval(0,13,a+7,b+10,metal(a));oval(0,2,a+8,b+9,"#342728");oval(0,-1,a+7,b+8,metal(a));
      oval(0,0,a-2,b-2,"#47352c");oval(0,2,a-8,b-10,"#f5e3c6");
      const n=Math.ceil(r/h),m=n*2+1,grid=document.createElement("canvas");
      grid.width=grid.height=m;
      const ctx=grid.getContext("2d"),peak=Math.max(...v.map(Math.abs));
      for(let i=0;i<v.length;i++){
        ctx.fillStyle=v[i]>0?"#ee5421":"#007576";
        ctx.globalAlpha=Math.pow(Math.abs(v[i])/peak,.42);
        ctx.fillRect(n+Math.round(xy[2*i]/h),n+Math.round(xy[2*i+1]/h),1,1);
      }
      g.save();g.clip();g.imageSmoothingQuality="high";
      const w=m*h/(2*r)*(a-8),z=m*h/(2*r)*(b-10);
      g.drawImage(grid,-w,2-z,2*w,2*z);
      g.restore();
      g.translate(-.28*(a-8),-.08*(b-10)-26); g.rotate(-.49);
      g.shadowColor="#1f0c03a0";g.shadowOffsetY=42;g.shadowBlur=34;
      g.fillStyle=gradient([0,-20],[0,20],["#9b612e","#ffe7b0","#d49656","#512c19"]);
      g.fill(new Path2D("M0 -12 Q14 -14 30 -9 Q90 -10 180 -21 L600 -21 L600 21 L180 21 Q90 10 30 9 Q14 14 0 12 C-18 9 -18 -9 0 -12"));
      g.restore();
      g.fillStyle="#f7c986";g.font="600 21px 'Avenir Next',sans-serif";g.letterSpacing="5px";
      g.fillText("FRANKENSIM",64,83);
      g.letterSpacing="-5px";g.font="126px Baskerville,Georgia,serif";g.fillStyle="#fff3df";
      g.fillText("Drum kit",54,272);
      g.letterSpacing="0px";g.font="italic 42px Baskerville,Georgia,serif";g.fillStyle="#f7c986";
      g.fillText("Seven pieces to play",64,343);
      g.beginPath();
      const max=Math.max(...pressure.map(Math.abs));
      pressure.forEach((p,i)=>g.lineTo(64+388*i/pressure.length,464-p*52/max));
      g.lineWidth=1.8;g.strokeStyle="#68decc";g.stroke();
      g.font="500 16px 'Avenir Next',sans-serif";g.letterSpacing="3px";
      g.fillText("RACK TOM   /   FIRST 24 MS",64,550);
      const card=document.createElement("canvas");card.width=1200;card.height=height;
      card.getContext("2d").drawImage(canvas,0,0,1200,height);
      return card.toDataURL().split(",")[1];
    },{head,pressure,height});
    writeFileSync(join(out,name+"-image.png"),Buffer.from(png,"base64"),{flag:"wx"});
  }
}finally{await browser.close();}
