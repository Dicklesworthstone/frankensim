// A static optical backdrop. Repaint on size changes only. The concert
// room is a separate acoustic calculation, never inferred from this set.
export function hall(canvas:HTMLCanvasElement){
  const c=canvas.getContext("2d",{alpha:false})!;
  let width=0,height=0;
  function paint(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h||(w===width&&h===height))return;
    width=w;height=h;
    canvas.width=w;canvas.height=h;
    const floor=h*.71,vanish=h*.48;
    const gradient=(x:number,y:number,u:number,v:number,...colors:string[])=>{
      const gr=c.createLinearGradient(x,y,u,v);
      colors.forEach((color,i)=>gr.addColorStop(i/(colors.length-1),color));
      return gr;
    };
    function glow(x:number,y:number,rx:number,ry:number,color:string){
      c.save();c.translate(x,y);c.scale(rx,ry);
      const g=c.createRadialGradient(0,0,0,0,0,1);
      g.addColorStop(0,color);g.addColorStop(1,"transparent");
      c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore();
    }
    function rect(x:number,y:number,dx:number,dy:number,fill:string|CanvasGradient){
      c.fillStyle=fill;c.fillRect(x,y,dx,dy);
    }
    rect(0,0,w,h,"#071d25");
    // Recessed frames, curved reveals, gilded edges and a dark dado.
    const bay=w/5;
    for(let j=-1;j<6;j++){
      const x=(j+.5)*bay;
      c.save();c.translate(x,0);
      rect(-bay*.49,0,bay*.98,floor,gradient(-bay*.5,0,bay*.5,0,"#040f17","#1b4043","#1d3a3f","#06141c"));
      for(let k=-12;k<=12;k++){
        const a=k*bay*.036;
        rect(a,0,bay*.022,floor,gradient(a,0,a+bay*.022,0,"#05101899","#6cb7ac38"));
      }
      for(const s of [-1,1]){
        const a=s*bay*.49;
        rect(a-5,0,11,floor,gradient(a-5,0,a+5,0,"#24150f","#a06639","#312118","#140d0b"));
        rect(a-2,0,1.5,floor,"#d9aa60");
      }
      const y=floor*(j%2?.33:.51);
      glow(0,y,bay*.51,h*.52,"#e4883ca6");
      rect(-4,y-24,8,56,"#4c2c17");
      rect(-2,y-20,4,48,"#ae6939");
      for(const s of [-1,1]){
        const a=s*bay*.047;
        rect(a-2,y-14,4,23,"#ffdf97");
        glow(a,y,12,23,"#fff4c1");
      }
      c.restore();
    }
    rect(0,floor-58,w,58,gradient(0,floor-58,0,floor,"#8f5e3d","#2d1815","#231614","#483126"));
    rect(0,floor-54,w,2,"#d2965a");
    for(let k=0;k<32;k++)rect(w*k/32,floor-48,3,46,"#090c0d99");
    rect(0,floor-9,w,9,"#130e0c");
    rect(0,floor,w,h-floor,gradient(0,floor,0,h,"#392621","#986441","#482c24"));
    for(let j=-18;j<18;j++){
      c.beginPath();
      c.moveTo(w*.47+j*w*.048,floor);
      c.lineTo(w*.47+j*w*.048*(h-vanish)/(floor-vanish),h);
      c.strokeStyle="#22100cbc";c.lineWidth=1;c.stroke();
    }
    for(let d=1;d<h-floor;d+=4+d/5)rect(0,floor+d,w,1,"#29181391");
    for(let j=0;j<5;j++)glow((j+.5)*bay,floor+9,bay*.32,h*.48,"#ffa85c8a");
    glow(.51*w,.42*h,.53*w,.77*h,"#1e5c62c0");
    glow(.5*w,.88*h,.44*w,h*.084,"#130f0dd1");
  }
  new ResizeObserver(paint).observe(canvas);
  paint();
}
