import {catalog, timecode, clamp, type Take, type Head, headAt} from "./replay";

export const byId=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
export const button=(id:string)=>byId<HTMLButtonElement>(id);
export const select=(id:string)=>byId<HTMLSelectElement>(id);
export const pressed=(el:HTMLElement,on:boolean)=>el.setAttribute("aria-pressed",String(on));
// White gutters between systems in the three 2200px Simrock scans.
// The first system also carries the title and the piano cue. Never let
// a neighbouring staff's slurs drift across the highlight on this one.
const gutters=[
  [289,437,550,688,794,910,1027,1144,1260,1379,1511],
  [176,300,428,539,644,749,855,960,1073,1173,1285,1397,1526],
  [193,313,424,528,636,755,866,980,1091,1202,1315,1422,1542]
];
export function brush(canvas:HTMLCanvasElement){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.max(1,Math.min(devicePixelRatio||1,2.5));
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);
    canvas.height=Math.round(h*d);
  }
  const c=canvas.getContext("2d")!;
  c.setTransform(d,0,0,d,0,0);
  c.textAlign="left";c.textBaseline="alphabetic";
  c.clearRect(0,0,w,h);
  return {c,w,h};
}
export function scroll(take:Take,jump:(time:number)=>void,refresh:()=>void){
  const bars=select("bars"),paper=byId<HTMLCanvasElement>("paper"),modal=byId<HTMLDialogElement>("score");
  const wave=byId<HTMLCanvasElement>("wave");
  const pageImages=catalog.pages.map(url=>{
    const img=new Image();img.decoding="async";img.onload=refresh;img.src=url;
    return img;
  });
  const music=take.heads;
  const book=document.createElement("div");
  let marks:HTMLButtonElement[]=[];
  let follow=true,browse=0,current=0,last="",left=0,span=0,time=0;
  const firstBar=take.bars.slice(0,-1).map((_,i)=>music.findIndex(h=>h[1]===i+1));
  function seekBar(i:number){
    const j=clamp(i,0,take.bars.length-2);
    browse=firstBar[j]!;
    if(follow)jump(take.bars[j]!/1000);
    else refresh();
  }
  bars.replaceChildren(...firstBar.map((_,i)=>new Option("Bar "+(i+1),String(i))));
  bars.onchange=()=>seekBar(Number(bars.value));
  button("prev").onclick=()=>seekBar(Number(bars.value)-1);
  button("next").onclick=()=>seekBar(Number(bars.value)+1);
  button("follow").onclick=()=>{
    follow=!follow;pressed(button("follow"),follow);refresh();
  };
  const nearest=(pg:number,y:number,x:number)=>{
    const cuts=gutters[pg-1]!;
    const i=clamp(cuts.filter(t=>t<y).length,1,cuts.length-1);
    let d=Infinity,found=0;
    music.forEach((h,j)=>{
      if(h[2]!==pg||h[3]<cuts[i-1]!||h[3]>=cuts[i]!)return;
      const dist=Math.abs(x-h[6]);
      if(dist<d){found=j;d=dist}
    });
    return found;
  };
  function playHead(i:number){
    follow=true;
    pressed(button("follow"),true);
    jump(music[i]![0]/1000);
  }
  button("staff").onclick=e=>{
    const h=music[browse]!,box=paper.getBoundingClientRect();
    if(!e.detail)playHead(browse);
    else playHead(nearest(h[2],h[3],left+span*(e.clientX-box.left)/box.width));
  };
  button("fullPage").onclick=()=>{
    if(!book.isConnected){
      const list=modal.querySelector("div")!;
      list.append(book);
      marks=pageImages.map((img,i)=>{
        const b=document.createElement("button");
        b.setAttribute("aria-label","Page "+(i+1)+", select a note to jump");
        const img2=new Image();
        img2.src=img.src;img2.alt="Brahms · Op. 120 No. 1 · Bratsche · "+(i+1);
        b.append(img2);book.append(b);
        b.onclick=e=>{
          const r=b.getBoundingClientRect();
          const j=nearest(i+1,img2.naturalHeight*(e.clientY-r.top)/r.height,
            img2.naturalWidth*(e.clientX-r.left)/r.width);
          modal.close();
          if(e.detail)playHead(j);
          else playHead(music.findIndex(h=>h[2]===i+1));
        };
        return b;
      });
    }
    modal.showModal();
    const h=music[browse]!,b=marks[h[2]-1]!,img=pageImages[h[2]-1]!;
    const place=()=>{modal.scrollTop=b.offsetTop+b.clientWidth*h[3]/img.naturalWidth-modal.clientHeight*.45};
    requestAnimationFrame(place);
    void Promise.all(marks.map(x=>x.querySelector("img")!.decode())).then(place).catch(()=>{});
  };
  modal.onclick=e=>{if(e.target===modal)modal.close()};
  const sameStaff=(a:Head,b:Head)=>a[2]===b[2]&&a[3]===b[3];
  function score(now:number){
    time=now;
    current=headAt(take,time);
    if(follow)browse=current;
    const h=music[browse]!,img=pageImages[h[2]-1]!;
    bars.value=String(h[1]-1);
    button("prev").disabled=h[1]===1;
    button("next").disabled=h[1]===236;
    if(!img.naturalWidth)return;
    const w=paper.clientWidth,r=paper.clientHeight;
    const key=[browse,follow,w,r,img.naturalWidth].join("/");
    if(last===key||!r||!w)return;
    last=key;
    const {c}=brush(paper);
    const total=h[5]-h[4]+30;
    // Give ledger lines, slurs and dynamics the same vertical space on
    // a wide strip as on a phone. Centre short systems on the paper.
    const cuts=gutters[h[2]-1]!,j=cuts.findIndex(y=>y>h[3]);
    const top=cuts[j-1]!,height=cuts[j]!-top;
    const scale=r/Math.max(125,height);
    span=w/scale;
    left=span>total?(h[4]+h[5]-span)/2:clamp(h[6]-span*.44,h[4]-13,h[4]-13+total-span);
    c.imageSmoothingEnabled=true;c.imageSmoothingQuality="high";
    c.drawImage(img,left,top,span,height,0,(r-height*scale)/2,w,height*scale);
    const x=(h[6]-left)*scale;
    const next=music[browse+1],prev=music[browse-1];
    const stop=next&&sameStaff(h,next)?(next[6]+h[6])/2:h[6]+16;
    const start=prev&&sameStaff(h,prev)?Math.max(h[6]-17,(prev[6]+h[6])/2):h[6]-14;
    c.globalCompositeOperation="multiply";
    c.fillStyle=follow?"#f9c16b96":"#99dada95";
    c.fillRect((start-left)*scale,0,(stop-start)*scale,r);
    c.fillStyle=follow?"#ba5705":"#167066";
    c.beginPath();c.moveTo(x-6,0);c.lineTo(x+6,0);c.lineTo(x,8);c.fill();
    c.fillRect((start-left)*scale,r-3,(stop-start)*scale,3);
    c.globalCompositeOperation="source-over";
  }

  function timeline(m:Take,range?:[number,number]){
    const {c,w,h}=brush(wave);
    const peak=Math.max(...m.envelope);
    const progress=w*time/m.seconds;
    if(range){
      c.fillStyle="#e6b56240";
      c.fillRect(range[0]*w/m.seconds,0,(range[1]-range[0])*w/m.seconds,h);
    }
    for(let x=0;x<w;x+=2){
      let y=0;
      for(let i=Math.floor(x/w*m.envelope.length);i<(x+2)/w*m.envelope.length;i++)
        y=Math.max(y,m.envelope[i]??0);
      y=Math.max(.8,Math.pow(y/peak,.62)*h*.48);
      c.fillStyle=x<progress?"#ffbd62":"#98acb1";
      c.fillRect(x,h*.5-y,1.38,2*y);
    }
    c.fillStyle="#fff4d6";
    c.fillRect(progress-1,0,2,h);
    byId("clock").textContent=timecode(time);
  }
  return {score,timeline,select:seekBar};
}
