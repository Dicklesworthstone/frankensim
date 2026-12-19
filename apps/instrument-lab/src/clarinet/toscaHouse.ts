// An illustrative opera house behind the instrument. The optics below
// never enter the acoustic model. Render once, with depth-dependent blur.
export function theatre(){
  const canvas=document.querySelector<HTMLCanvasElement>("#house")!;
  const w=1920,h=960;
  canvas.width=w; canvas.height=h;
  const g=canvas.getContext("2d")!;
  const bank=document.createElement("canvas");
  bank.width=w;bank.height=h;
  const b=bank.getContext("2d")!;
  const fade=g.createLinearGradient(0,0,0,h);
  fade.addColorStop(0,"#0d0710");
  fade.addColorStop(.53,"#39121a");
  fade.addColorStop(1,"#120f16");
  g.fillStyle=fade;g.fillRect(0,0,w,h);
  function bulb(x:number,y:number,r:number){
    const glow=b.createRadialGradient(x,y,r*.25,x,y,r*6);
    glow.addColorStop(0,"#ffebbd");glow.addColorStop(.16,"#ffb652bb");
    glow.addColorStop(.37,"#ee802d64");glow.addColorStop(1,"#bc531800");
    b.fillStyle=glow;b.fillRect(x-6*r,y-6*r,12*r,12*r);
    b.beginPath();b.arc(x,y,r,0,Math.PI*2);b.fillStyle="#fff2cf";b.fill();
  }
  for(let tier=0;tier<4;tier++){
    b.clearRect(0,0,w,h);
    for(let i=-8;i<=8;i++){
      const a=i/7, x=w/2+1090*Math.sin(a*1.26);
      const y=73+tier*166+(tier-3)*30*a*a, span=100*(1-.55*a*a);
      b.save();b.translate(x,y);b.transform(1,(tier-3)*.08*a,0,1,0,0);
      const box=b.createLinearGradient(-span,0,span,0);
      for(const [s,c] of [[0,"#351015"],[.18,"#9b2731"],[.3,"#4c111c"],[.56,"#130b10"],[.76,"#390d17"],[.92,"#891521"],[1,"#361a14"]] as const)box.addColorStop(s,c);
      b.fillStyle=box;b.fillRect(-span,-141,2*span,165);
      for(let d=-1;d<=1;d+=2){
        for(const [offset,width,color] of [[0,11,"#773724"],[-6,3,"#f9bb60"],[5,3,"#ba6337"]] as const){
          b.fillStyle=color;b.fillRect(d*span+offset,-144,width,149);
        }
      }
      b.fillStyle="#641924";b.fillRect(-span,-5,2*span,41);
      for(const [dy,thick,color] of [[-13,7,"#b16637"],[-10,2,"#ffdda1"],[3,4,"#cb9353"],[21,2,"#cf9342"],[27,7,"#752e1e"],[34,4,"#150c11"]] as const){
        b.fillStyle=color;b.fillRect(-span,dy,2*span,thick);
      }
      for(let j=-3;j<=3;j++){
        b.strokeStyle="#e09c51";b.lineWidth=2;
        b.beginPath();b.ellipse(j*span/4,12,span/10,8,0,0,Math.PI*2);b.stroke();
      }
      if(Math.abs(i)>2 || tier===0){
        bulb(-span+5,-53,6);bulb(-span+5,-69,4);
        bulb(-span-7,-63,4);bulb(-span+17,-63,4);
      }
      b.restore();
    }
    g.filter="blur("+(8-tier*.8)+"px)";
    g.drawImage(bank,0,0);
  }
  g.filter="none";
  const pit=g.createLinearGradient(0,385,0,h);
  pit.addColorStop(0,"#190c1400");pit.addColorStop(.52,"#100e14e8");pit.addColorStop(1,"#100d11");
  g.fillStyle=pit;g.fillRect(0,385,w,h-385);
  for(let j=0;j<11;j++){
    for(let k=-23;k<=23;k++){
      const x=w/2+(k+j%2*.5)*(54+j*3);
      const y=626+26*j-(6+j*.2)*(k/5)**2;
      const seat=g.createLinearGradient(0,y-16,0,y+13);
      seat.addColorStop(0,"#a05239");seat.addColorStop(.16,"#551623");seat.addColorStop(1,"#1b0d16");
      g.fillStyle=seat;g.beginPath();g.ellipse(x,y,25+1.5*j,16,0,0,Math.PI*2);g.fill();
    }
  }
  g.filter="blur(6px)";g.drawImage(canvas,0,0);g.filter="none";
  // Defocused pairs of lamps in the side boxes. Keep the central aisle
  // dark so the highlights on the instrument stay distinct as it turns.
  g.save();
  g.globalCompositeOperation="screen";
  for(const side of [-1,1])for(let row=0;row<3;row++){
    for(let i=0;i<6;i++){
      const u=i/6, x=w/2+side*(289+u*744);
      const y=113+row*221-(2.25-row*.6)*u*u*101+side*24;
      const r=(8+17*u+row*2)*(side<0?.87:1);
      for(const k of [-1,1]){
        const lamp=x+k*r*1.27;
        const hue=g.createRadialGradient(lamp,y,0,lamp,y,3.2*r);
        hue.addColorStop(0,"#ffcd76");
        hue.addColorStop(.26,"#ffb251");
        hue.addColorStop(.31,"#ffe6ab");
        hue.addColorStop(.34,"#ff79264c");
        hue.addColorStop(1,"#e3450700");
        g.globalAlpha=(.24+.49*u)*(row===1?.71:1);
        g.fillStyle=hue;g.fillRect(lamp-4*r,y-4*r,8*r,8*r);
      }
    }
  }
  g.restore();
  const wash=g.createRadialGradient(.52*w,.4*h,25,.5*w,.48*h,w*.55);
  wash.addColorStop(0,"#19172542");wash.addColorStop(.7,"#0e11196a");wash.addColorStop(1,"#0c0913e8");
  g.fillStyle=wash;g.fillRect(0,0,w,h);
  const light=g.createLinearGradient(0,0,0,h);
  light.addColorStop(0,"#0c0711dc");light.addColorStop(.55,"#150b170c");light.addColorStop(1,"#170f18ce");
  g.fillStyle=light;g.fillRect(0,0,w,h);
}
