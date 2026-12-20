import * as T from "three";
import {assemble, bar, bead, box, drawing, grain, group, line, material, mesh, peg,
        section, tau, v, type Finishes} from "./steinwayCraft";

export const BOARD_Y=.035, FALL=.58, HINGE=-.746, LEVEL=.177, LID=34*Math.PI/180;
export const baseY=-.735;
export const near = (x:number,y:number,z:number)=>v(x-.675,BOARD_Y+z,-(y+FALL));
// The bass spine and the concave treble return. The turned tail follows
// the outline of the reconstructed plate, with a projecting lid lip.
const profile=[
  [-.767,.282],[-.767,1.60],[-.767,2.39],[-.757,2.52],[-.715,2.607],
  [-.62,2.66],[-.46,2.682],[-.22,2.686],[-.065,2.671],[.048,2.633],
  [.116,2.546],[.157,2.395],[.195,2.10],[.232,1.81],[.264,1.532],
  [.309,1.317],[.373,1.185],[.475,1.064],[.621,.958],
  [.713,.874],[.757,.782],[.767,.672],[.767,.282],
] as const;
function path(offset=0) {
  const curve=new T.CatmullRomCurve3(profile.map(([x,z])=>v(x,0,-z)));
  const points=curve.getPoints(146);
  return points.map((p,i)=>{
    const d=points[Math.min(i+1,points.length-1)]!.clone().sub(points[Math.max(0,i-1)]!).normalize();
    return [p.x+d.z*offset,p.z-d.x*offset];
  });
}

function band(g:T.Object3D,m:T.Material,y:number,h:number,outer:number,inner:number) {
  return section(g,m,[...path(outer),...path(inner).reverse()],y,h,Math.min(.001,h*.14,Math.abs(inner-outer)*.18));
}
function plaque(g:T.Group,m:Finishes) {
  const name=drawing(1536,256,p=>{
    p.fillStyle="#0f1012";p.fillRect(0,0,1536,256);
    const gold=p.createLinearGradient(0,0,0,256);
    gold.addColorStop(0,"#c88539");gold.addColorStop(.37,"#ffe4a0");
    gold.addColorStop(.72,"#e2b055");gold.addColorStop(1,"#f5dc95");
    p.strokeStyle=p.fillStyle=gold;p.lineWidth=4;
    p.translate(768,0);p.textAlign="center";p.textBaseline="middle";
    for(const side of [-1,1]){
      p.save();p.scale(side,1);p.beginPath();p.moveTo(-2,107);
      p.bezierCurveTo(77,91,12,43,52,20);p.bezierCurveTo(65,12,71,39,53,33);
      p.moveTo(0,55);p.quadraticCurveTo(29,51,46,35);
      for(let i=0;i<5;i++){p.moveTo(7*i,55-i*2.7);p.lineTo(7*i,100-i*3);}
      p.moveTo(0,110);p.lineTo(37,110);p.stroke();p.restore();
    }
    p.font="108px Georgia,serif";
    for(const [i,c] of Array.from("FRANKENSIM").entries())p.fillText(c,(i-4.5)*113,184);
  });
  box(g,m.brass,0,.081,-.162,.246,.042,.004,.0016);
  const plate=mesh(g,new T.PlaneGeometry(.244,.0406),new T.MeshBasicMaterial({map:name}),false);
  plate.position.set(0,.081,-.15986);
}

// Linear taper with turned mouldings and double brass castors.
function leg(g:T.Group,m:Finishes,x:number,z:number,angle:number) {
  const root=group(g);root.position.set(x,0,z);root.rotation.y=angle;
  box(root,m.lacquer,0,-.172,0,.166,.066,.166,.009);
  box(root,m.brass,0,-.211,0,.128,.005,.128,.001);
  box(root,m.ebony,0,-.229,0,.136,.028,.136,.004);
  const shaft=mesh(root,new T.CylinderGeometry(.083,.046,.384,4,1,false,Math.PI/4),m.lacquer);
  shaft.position.y=-.434;
  box(root,m.ebony,0,-.615,0,.075,.033,.075,.004);
  peg(root,m.brass,v(0,-.668),v(0,-.629),.039,.046,24);
  peg(root,m.bronze,v(0,-.68),v(0,-.659),.03,.03,24);
  for(const side of [-1,1]){
    peg(root,m.brass,v(side*.009,-.699,.012),v(side*.036,-.699,.012),.035,.035,28);
    peg(root,m.bronze,v(side*.036,-.699,.012),v(side*.037,-.699,.012),.026,.026,24);
    peg(root,m.brass,v(side*.037,-.699,.012),v(side*.04,-.699,.012),.011,.011,18);
    bar(root,m.brass,v(side*.011,-.656,0),v(side*.011,-.699,.012),.007,.024);
  }
}
export const PEDAL_X=.078;
export const PEDAL_AXIS=v(0,-.645,-.417);
export const LEVER=.201;

function lyre(g:T.Group,m:Finishes) {
  box(g,m.lacquer,0,-.202,-.408,.245,.07,.132,.009);
  for(const s of [-1,1]){
    const x=s*.084;
    peg(g,m.lacquer,v(x*1.23,-.593,-.414),v(x,-.23,-.411),.027,.031,18);
    for(const y of [-.235,-.252,-.561,-.582]){
      const r=y<-.4?.103:.084;
      peg(g,m.brass,v(s*r,y-.004,-.411),v(s*r,y+.004,-.411),.033,.033,18);
    }
    peg(g,m.brass,v(s*.10,-.6,-.45),v(s*.22,-.13,-.86),.008);
    box(g,m.lacquer,s*.116,-.622,-.396,.042,.096,.129,.007);
  }
  box(g,m.lacquer,0,-.59,-.405,.282,.046,.163,.008);
  box(g,m.lacquer,0,-.68,-.405,.279,.031,.156,.009);
  box(g,m.brass,0,-.662,-.329,.228,.004,.005);
  box(g,m.brass,0,-.609,-.324,.238,.003,.004);
}
export function cabinet(parent:T.Group,m:Finishes){
  const shell=assemble(parent,g=>{
    band(g,m.lacquer,-.153,.319,0,-.082);
    band(g,m.walnut,-.114,.277,-.0825,-.087);
    band(g,m.lacquer,.163,.009,.001,-.089);
    band(g,m.brass,.1722,.0012,-.066,-.0682);
    band(g,m.ebony,-.154,.023,.003,-.083);
    // Underbracing, keybed and front cornice.
    for(const [x,z,x1,z1] of [
      [-.637,-.42,-.63,-2.52],[-.488,-.426,-.247,-2.58],
      [-.264,-.426,-.044,-2.495],[.068,-.42,.177,-1.426],[.28,-.42,.527,-.949]] as const) {
      bar(g,m.walnut,v(x,-.053,z),v(x1,-.053,z1),.066,.123,.003);
    }
    box(g,m.lacquer,0,-.103,-.286,1.505,.105,.584,.009);
    box(g,m.ebony,0,-.067,-.001,1.536,.034,.062,.006);
    box(g,m.lacquer,0,-.034,-.002,1.497,.029,.034,.005);
    box(g,m.brass,0,-.027,.0155,1.425,.00135,.0008);
    for(const s of [-1,1]){
      box(g,m.lacquer,s*.668,-.013,-.145,.108,.089,.323,.008);
      const cheek=section(g,m.lacquer,[[-.140,-.150],[-.302,-.158],[-.302,.04],
         [.018,.04],[.018,-.038],[-.001,-.049],[-.042,-.087],[-.075,-.122]],-.039,.078,.001);
      // Local x runs along the keys and local -z points up.
      cheek.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(v(0,0,1),v(-1,0,0),v(0,-1,0)));
      cheek.position.set(s*.726,0,0);
      box(g,m.lacquer,s*.735,-.031,-.143,.075,.15,.314,.011);
      box(g,m.lacquer,s*.725,.057,-.234,.083,.208,.137,.009);
      for(let j=0;j<4;j++){
        peg(g,m.brass,v(s*.734,.049,-.038-.067*j),v(s*.734,.052,-.038-.067*j),.004);
      }
    }
    leg(g,m,-.65,-.247,.06);leg(g,m,.65,-.247,-.06);leg(g,m,-.294,-2.453,-.16);
    lyre(g,m);
  });
  const desk=assemble(parent,g=>{
    box(g,m.lacquer,0,.077,-.18,1.41,.163,.032,.006);
    box(g,m.felt,0,.011,-.162,1.237,.009,.009,.001);
    box(g,m.brass,0,.154,-.162,1.406,.003,.002);
    box(g,m.lacquer,0,.157,-.23,1.424,.031,.109,.006);
    box(g,m.ebony,0,.157,-.285,1.443,.016,.009,.003);
    plaque(g,m);
  });
  // The interior of the lid has a satin finish. At grazing angles the
  // polished rim would otherwise mirror individual strings into the shot.
  const satin=m.lacquer.clone();
  satin.roughness=.34;satin.clearcoat=.32;satin.clearcoatRoughness=.28;
  const lid=assemble(parent,g=>{
    // Horizontal hinge along the bass side. All lid coordinates are
    // relative to that hinge so the open lid retains its plan form.
    const cover=path(.012).map(([x,z])=>[x!-HINGE,z!]);
    section(g,satin,cover,0,.027,.0025);
    const inset=path(-.031).map(([x,z])=>v(x!-HINGE,-.0007,z));
    line(g,m.brass,inset,.00092,6,1);
    box(g,m.lacquer,.746,.049,-.427,1.552,.02,.285,.007);
    for(let j=0;j<5;j++){
      const x=.14+j*.318;
      box(g,m.brass,x,.032,-.289,.067,.004,.029,.001);
      peg(g,m.brass,v(x-.034,.037,-.282),v(x+.034,.037,-.282),.004);
    }
    box(g,m.brass,1.142,-.003,-.88,.055,.009,.047,.003);
  });
  lid.position.set(HINGE,LEVEL,0);lid.rotation.z=LID;
  const prop=assemble(parent,g=>{
    const a=v(.499,.153,-.931),b=v(HINGE+1.142*Math.cos(LID),LEVEL+1.142*Math.sin(LID),-.88);
    bar(g,m.ebony,a,b,.028,.026,.003);
    peg(g,m.brass,a,a.clone().lerp(b,.056),.02,.017,16);
    peg(g,m.brass,b.clone().lerp(a,.029),b,.015,.013,16);
    for(const z of [-.56,-1.4,-2.34])peg(g,m.brass,v(HINGE,LEVEL,z),v(HINGE,LEVEL,z-.14),.007,.007,16);
  });
  const trapwork=group(parent);
  const pedals=[-PEDAL_X,0,PEDAL_X].map(x=>{
    const pivot=group(trapwork);
    pivot.position.copy(PEDAL_AXIS);pivot.position.x=x;
    const foot=assemble(pivot,g=>{
      bar(g,m.brass,v(0,0,-.048),v(0,0,.171),.019,.016,.004);
      bead(g,m.brass,v(0,0,.178),.022,.01,.055,24);
      bead(g,m.brass,v(0,.003,LEVER),.019,.008,.032,32);
      peg(g,m.brass,v(-.019,0,0),v(.019,0,0),.014);
    });
    const rod=peg(trapwork,m.brass,v(x*.78,-.629,-.461),v(x*.78,-.132,-.461),.0043,.0043,14);
    return (dip:number)=>{pivot.rotation.x=Math.asin(Math.min(1,dip/LEVER));rod.position.y=-.38+dip*.22;};
  });
  return {shell,desk,lid,prop,pedals,trapwork};
}

export function hall(parent:T.Group) {
  const maple=grain(0x633d28,1.1,1.2,.43),wall=material(0x151e2f,.77),dark=material(0x0c111a),
    rail=material(0x765336,.31,.6),blue=material(0x1f364d,.41,.08);
  const light=new T.MeshBasicMaterial({color:0xffcc89});
  const shade=drawing(256,256,p=>{
    const gr=p.createRadialGradient(128,128,1,128,128,128);
    gr.addColorStop(0,"#000a");gr.addColorStop(.65,"#0006");gr.addColorStop(1,"#0000");
    p.fillStyle=gr;p.fillRect(0,0,256,256);
  });
  function occlusion(x:number,z:number,w:number,h:number,y:number){
    const plane=mesh(parent,new T.PlaneGeometry(w,h),
      new T.MeshBasicMaterial({map:shade,transparent:true,depthWrite:false}),false);
    plane.rotation.x=-Math.PI/2;
    plane.position.set(x,y,z);
  }
  occlusion(-.126,-1.198,3.9,4.6,baseY+.0002);
  for(const [x,z] of [[-.65,-.247],[.65,-.247],[-.294,-2.453]] as const)occlusion(x,z,.48,.4,baseY+.0004);
  return assemble(parent,g=>{
    const floor=mesh(g,new T.PlaneGeometry(16.1,23.4),maple);
    floor.rotation.x=-Math.PI/2;floor.position.y=baseY;
    for(let i=-24;i<=24;i++){
      box(g,dark,i*.155,baseY,-1,.001,.0001,9.);
    }
    // Faceted concert shell and narrow brass reveals.
    const r=5.7;
    for(let i=0;i<68;i++){
      const a=tau*i/68;
      const wallGroup=group(g);
      wallGroup.position.set(Math.sin(a)*r,0,-Math.cos(a)*r-1.1);
      wallGroup.rotation.y=-a;
      box(wallGroup,wall,0,2,-.04,.534,5.5,.09);
      box(wallGroup,blue,-.239,1.86,.019,.034,5.1,.074);
      box(wallGroup,rail,-.208,1.7,.024,.011,4.8,.019);
      box(wallGroup,dark,0,-.599,.025,.54,.262,.06);
      if(i%4===2) {
        box(wallGroup,rail,0,.57,.07,.103,1.98,.062);
        box(wallGroup,light,0,.57,.109,.024,1.67,.019);
      }
    }
  });
}
