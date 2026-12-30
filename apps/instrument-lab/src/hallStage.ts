import * as T from "three";
import { recitalStage } from "./luthier";

/** A rectangular hall as the solver heard it, in metres. Axes of the page: x
 * across the platform, y up, z from the stage wall towards the audience. */
export type Hall = {
  size:[across:number,length:number,height:number];
  source:[x:number,z:number,y:number];
  platform:[x0:number,x1:number,z0:number,z1:number];
  panelling:number;
  microphones?:[x:number,z:number,y:number][];
  pair?:[x:number,z:number,y:number][];
};

/** A room without a platform or seats: the player sits on its floor. */
export type Room = Pick<Hall,"size"|"source">;

/** Its floor, its four timber walls with their lamps, and its ceiling. */
export function roomStage(room:Room):T.Group {
  const group=recitalStage(room),[across,length,height]=room.size,[x,z,y]=room.source;
  const ceiling=new T.Mesh(new T.PlaneGeometry(across,length),new T.MeshBasicMaterial({color:0x0b1019}));
  ceiling.rotation.x=PI/2;
  ceiling.position.set(across/2-x,height-y,length/2-z);
  group.add(ceiling);
  return group;
}

const {PI,sin,floor,round}=Math;
// The same wood on every visit.
let state=7001;
const random=()=>(state=Math.imul(state,1664525)+1013904223>>>0)/4294967296;

function canvas(w:number,h:number){
  const board=document.createElement("canvas");
  board.width=w;board.height=h;
  return [board,board.getContext("2d")!] as const;
}

function finish(board:HTMLCanvasElement,across=1){
  const map=new T.CanvasTexture(board);
  map.colorSpace=T.SRGBColorSpace;map.anisotropy=16;
  map.wrapS=T.RepeatWrapping;map.repeat.x=across;
  return map;
}

function pool(c:CanvasRenderingContext2D,x:number,y:number,w:number,h:number,colour:string){
  c.save();c.translate(x,y);c.scale(w,h);
  const g=c.createRadialGradient(0,0,0,0,0,1);
  g.addColorStop(0,colour);g.addColorStop(1,colour.slice(0,7)+"00");
  c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore();
}

/** One bay of wall with a shaded lamp in the middle: hard plaster, and framed
 * mahogany below it to the height of the panelling, if there is any. */
function bay(width:number,height:number,dado:number){
  const px=400,[board,c]=canvas(round(width*px),round(Math.min(height,5.1)*px));
  const w=board.width,h=board.height,cap=h-(dado||.2)*px,lamp=(dado ? cap-.52*px : h-2.32*px);
  const plaster=c.createLinearGradient(0,0,0,cap);
  plaster.addColorStop(0,"#14100d");plaster.addColorStop(.55,"#2a211a");plaster.addColorStop(1,"#3a2d22");
  c.fillStyle=plaster;c.fillRect(0,0,w,cap);
  if(dado)panels(c,w,h,cap,px,width);else paint(c,w,h,cap,px);
  pool(c,w/2,lamp-.1*px,.62*px,1.5*px,"#ffb56a4d");
  pool(c,w/2,lamp+.5*px,.8*px,1.1*px,"#ff9a4a33");
  pool(c,w/2,lamp,.2*px,.36*px,"#ffd08a88");
  c.fillStyle="#8c6338";c.fillRect(w/2-.035*px,lamp-.13*px,.07*px,.26*px);
  c.fillStyle="#ffe9bd";c.fillRect(w/2-.024*px,lamp-.11*px,.048*px,.2*px);
  // Distant walls lie outside the plane of focus.
  c.filter="blur(3px)";c.drawImage(board,0,0);
  return board;
}

/** Flat colour on plaster: a paler field inside two painted lines, and a low skirting. */
function paint(c:CanvasRenderingContext2D,w:number,h:number,cap:number,px:number){
  for(let i=0;i<260;i++){
    // A trowelled wall is never one even colour.
    const r=(.08+.3*random())*px;
    pool(c,random()*w,random()*cap,r,r*(.6+random()),i%2 ? "#0c090812" : "#c9a57a0d");
  }
  const side=.2*px,top=.3*px,field=c.createLinearGradient(0,top,0,cap);
  field.addColorStop(0,"#2b241d");field.addColorStop(.6,"#4a3b2c");field.addColorStop(1,"#54422f");
  c.globalAlpha=.72;c.fillStyle=field;c.fillRect(side,top,w-2*side,cap-top-.24*px);c.globalAlpha=1;
  for(const [inset,line,colour] of [[0,.018,"#8a693f"],[.055,.006,"#b48c57"]] as const){
    c.strokeStyle=colour;c.lineWidth=line*px;
    c.strokeRect(side+inset*px,top+inset*px,w-2*(side+inset*px),cap-top-(.24+2*inset)*px);
  }
  c.fillStyle="#1d120b";c.fillRect(0,cap,w,h-cap);
  c.fillStyle="#5a3f29";c.fillRect(0,cap,w,3);
}

function panels(c:CanvasRenderingContext2D,w:number,foot:number,cap:number,px:number,width:number){
  c.fillStyle="#2a1810";c.fillRect(0,cap,w,foot-cap);
  for(let i=0;i<900;i++){
    // Long, faint ribbons of figure in the wood.
    const x=random()*w,y=cap+random()*(foot-cap),l=(.1+.5*random())*px;
    c.fillStyle=i%3 ? "#0f080438" : "#8d5a381f";c.fillRect(x,y,1+random()*2,l);
  }
  const count=round(width/.62),step=w/count,rail=.095*px;
  for(let i=0;i<count;i++){
    for(const [top,bottom] of [[cap+.16*px,cap+.55*px],[cap+.66*px,foot-.25*px]] as const){
      const a=i*step+rail/2,b=(i+1)*step-rail/2,m=.028*px;
      // The lamp hangs above, so upper bevels fall into shadow.
      c.fillStyle="#120604";c.fillRect(a,top,b-a,bottom-top);
      c.fillStyle="#6b442c";c.fillRect(a+m*.4,bottom-m,b-a-m*.8,m*.6);
      const field=c.createLinearGradient(0,top,0,bottom);
      field.addColorStop(0,"#4b2d1e");field.addColorStop(1,"#352015");
      c.fillStyle=field;c.fillRect(a+m,top+m,b-a-2*m,bottom-top-2*m);
      c.fillStyle="#8f623f55";c.fillRect(a+m,bottom-m*1.3,b-a-2*m,1.5);
    }
  }
  c.fillStyle="#150806";c.fillRect(0,cap+.05*px,w,.025*px);
  c.fillStyle="#5d3a25";c.fillRect(0,cap-.012*px,w,.062*px);
  c.fillStyle="#a5774f";c.fillRect(0,cap-.012*px,w,2);
  c.fillStyle="#170907";c.fillRect(0,foot-.15*px,w,.15*px);
  c.fillStyle="#4b2f1f";c.fillRect(0,foot-.15*px,w,3);
}

/** Narrow boards across the platform, with the player's own pool of light. */
function boards(width:number,depth:number,u:number,v:number){
  // 4,096 texels is the widest picture every phone accepts.
  const px=Math.min(290,floor(4096/width)),[board,c]=canvas(round(width*px),round(depth*px)),w=board.width,h=board.height;
  const rows=round(depth/.085),step=h/rows;
  for(let j=0;j<rows;j++){
    let left=-((j*.618)%1)*2.2*px;
    while(left<w){
      const long=(1.7+.9*((j*7+left)%1))*px,shade=29+4.5*sin(j*41+left);
      c.fillStyle=`hsl(26 40% ${shade}%)`;c.fillRect(left,j*step,long,step);
      for(let k=0;k<7;k++){
        c.strokeStyle=k%3 ? "#2c14082e" : "#ffd9a01c";c.lineWidth=.8;c.beginPath();
        for(let a=0;a<=long;a+=24)c.lineTo(left+a,(j+.12+.12*k)*step+1.2*sin(.012*a+j*3+k));
        c.stroke();
      }
      c.fillStyle="#120804";c.fillRect(left+long-1.2,j*step,1.6,step);
      left+=long;
    }
    c.fillStyle="#150a05d0";c.fillRect(0,j*step,w,1.4);
  }
  c.fillStyle="#070c17a8";c.fillRect(0,0,w,h);
  pool(c,u*px,v*px,1.75*px,1.35*px,"#ffb06466");
  pool(c,u*px,(v-.06)*px,.5*px,.24*px,"#180a05c0");
  return board;
}

/** Everything the hall's card names and nothing else: four walls, a ceiling,
 * the platform's boards and the seats that absorb the sound. */
export function hallStage(hall:Hall){
  const [across,length,height]=hall.size,[x,z,y]=hall.source,[x0,x1,z0,z1]=hall.platform;
  const group=new T.Group(),level=-y;
  const plane=(w:number,h:number,material:T.Material)=>{
    const piece=new T.Mesh(new T.PlaneGeometry(w,h),material);group.add(piece);return piece;
  };
  // Lamps every two and a half metres. Above the lit band the plaster is dark.
  const span=2.46,lit=Math.min(height,5.1),picture=bay(span,height,hall.panelling);
  for(let i=0;i<4;i++){
    const wide=i%2 ? length : across,turn=PI*i/2;
    const at=(h:number)=>new T.Vector3(across/2-x-sin(turn)*across/2,h+level,length/2-z-Math.cos(turn)*length/2);
    const wall=plane(wide,lit,new T.MeshBasicMaterial({map:finish(picture,round(wide/span))}));
    wall.rotation.y=turn;wall.position.copy(at(lit/2));
    if(height>lit){
      const upper=plane(wide,height-lit,new T.MeshBasicMaterial({color:0x14100d}));
      upper.rotation.y=turn;upper.position.copy(at((height+lit)/2));
    }
  }
  const ceiling=plane(across,length,new T.MeshBasicMaterial({color:0x120f0d}));
  ceiling.rotation.x=PI/2;ceiling.position.set(across/2-x,height+level,length/2-z);

  const timber=new T.MeshPhysicalMaterial({map:finish(boards(x1-x0,z1-z0,x-x0,z-z0)),
    roughness:.55,color:0xb4b8c0,specularIntensity:.26,envMapIntensity:.26});
  const stage=plane(x1-x0,z1-z0,timber);
  stage.rotation.x=-PI/2;stage.position.set((x0+x1)/2-x,level,(z0+z1)/2-z);stage.receiveShadow=true;
  // The carpet surrounds the platform. It never lies under it.
  const carpet=new T.MeshStandardMaterial({color:0x190b0c,roughness:1,envMapIntensity:.05});
  for(const [a,b,c,d] of [[0,across,z1,length],[0,x0,z0,z1],[x1,across,z0,z1]] as const){
    if(b-a<1e-3||d-c<1e-3)continue;
    const patch=plane(b-a,d-c,carpet);
    patch.rotation.x=-PI/2;patch.position.set((a+b)/2-x,level,(c+d)/2-z);patch.receiveShadow=true;
  }
  group.add(seats(hall,level));
  return group;
}

function seats({size:[across,length],source:[x,z],platform:[,,,front]}:Hall,level:number){
  const pitch=.86,wide=.53,aisle=1.1,rows=floor((length-front-1.6)/pitch),half=floor((across-aisle-.8)/(2*wide));
  const position:number[]=[],normal:number[]=[],index:number[]=[];
  const block=(cx:number,cy:number,cz:number,w:number,h:number,d:number)=>{
    const box=new T.BoxGeometry(w,h,d),base=position.length/3;
    const p=box.getAttribute("position"),n=box.getAttribute("normal"),f=box.getIndex()!;
    for(let i=0;i<p.count;i++){
      position.push(p.getX(i)+cx,p.getY(i)+cy,p.getZ(i)+cz);normal.push(n.getX(i),n.getY(i),n.getZ(i));
    }
    for(let i=0;i<f.count;i++)index.push(base+f.getX(i));
    box.dispose();
  };
  for(let r=0;r<rows;r++)for(let k=0;k<2*half;k++){
    const side=k<half ? -1 : 1,n=k<half ? k : k-half;
    const a=across/2+side*(aisle/2+(n+.5)*wide)-x,b=front+1.25+r*pitch-z;
    block(a,level+.43,b,wide-.05,.11,.44);
    block(a,level+.66,b+.25,wide-.05,.56,.08);
  }
  const shape=new T.BufferGeometry();
  shape.setAttribute("position",new T.Float32BufferAttribute(position,3));
  shape.setAttribute("normal",new T.Float32BufferAttribute(normal,3));
  shape.setIndex(index);
  return new T.Mesh(shape,new T.MeshStandardMaterial({color:0x3d1013,roughness:.95,envMapIntensity:.1}));
}
