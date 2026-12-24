// The air inside a vessel, on a cut through its axis. The solver holds it as a list of standing waves,
// the first of which is the uniform pressure: of a cylinder, which have a formula, or of a wall that
// tapers or curves, which the take brings as tables. A take stores the amplitude of each wave, and this
// file adds them up. Nothing here is animated.
import * as T from "three";
import {group,mesh,tau} from "../steinwayCraft";

/** One standing wave: J_m(alpha r / R) {cos, sin}(m a) cos(p pi z / L), and its frequency [Hz]. With
 *  tables, `p` is instead the wave's column in them. */
export type Wave=[m:number,p:number,sine:number,alpha:number,hz:number];
/** Waves on the half section of a wall that is not straight: rows from the struck end down, in each the
 *  points from the axis to the wall, and at every point one value for each wave. */
export type Meridians={points:number;values:Int16Array;scale:number[]};
/** The drawn hollow: the inner radius and the depth of the wall at a share of the way in and down. */
export type Hollow={radius:number;at(across:number,down:number):[r:number,depth:number]};

const ACROSS=18,DOWN=16,SPOKES=72;
/** J_m(x) by its integral: the trapezoid rule is exact to rounding for a whole period. */
export function bessel(m:number,x:number){
  const n=48+2*Math.ceil(Math.abs(x)+m);
  let s=0;
  for(let i=0;i<n;i++){const t=tau*(i+.5)/n;s+=Math.cos(m*t-x*Math.sin(t));}
  return s/n;
}

/** The `index`th wave without its angle, at shares `across` of the way to the wall and `down` of the depth. */
export function factors([m,p,,alpha]:Wave,index:number,across:number[],down:number[],tables?:Meridians){
  const out=new Float32Array(across.length*down.length).fill(1);
  if(tables){
    if(!index)return out;
    const {points:n,values,scale}=tables,columns=scale.length;
    const cell=(share:number):[number,number]=>{const x=share*(n-1),i=Math.min(Math.floor(x),n-2);return[i,x-i];};
    down.forEach((d,j)=>{
      const [row,v]=cell(d);
      across.forEach((a,i)=>{
        const [col,u]=cell(a),at=(r:number,c:number)=>values[(r*n+c)*columns+p]!;
        out[j*across.length+i]=scale[p]!*((1-v)*((1-u)*at(row,col)+u*at(row,col+1))+v*((1-u)*at(row+1,col)+u*at(row+1,col+1)));
      });
    });
    return out;
  }
  const wide=across.map(a=>bessel(m,alpha*a));
  down.forEach((d,j)=>{const f=Math.cos(p*Math.PI*d);wide.forEach((w,i)=>out[j*across.length+i]=w*f);});
  return out;
}

const high=new T.Color(0xff8a2a),low=new T.Color(0x27b8d8),rest=new T.Color(0xf4efe4);

export class Section{
  readonly group:T.Group;
  private readonly wall:T.Mesh;
  private readonly sheet:T.Mesh;
  private readonly colour:T.BufferAttribute;
  private waves:Wave[]=[];
  /** Radial and axial factors of every wave at every point of half the sheet. */
  private table=new Float32Array(0);
  private turn=0;
  /** How far the films at the struck end and at the other are drawn from rest, at a place in solver coordinates [m]. */
  ends:((x:number,y:number)=>number)[]=[];
  private readonly place:T.BufferAttribute;
  private readonly still:Float32Array;
  /** `profile` runs once round the section of the wall, as [radius, height] pairs, and closes on itself. */
  constructor(parent:T.Object3D,hollow:Hollow,profile:number[][],wall:T.Material){
    this.group=group(parent);
    // Half the wall, kept on the far side of the cut (x > 0 in this group), and the cut itself at x = 0.
    this.wall=mesh(this.group,new T.LatheGeometry(profile.map(([r,y])=>new T.Vector2(r!,y!)),72,0,Math.PI),wall);
    // The two faces the cut leaves on the wall.
    const face=new T.ShapeGeometry(new T.Shape(profile.map(([r,y])=>new T.Vector2(r!,y!))));
    for(const s of [-1,1])mesh(this.group,face,wall).rotation.y=-s*Math.PI/2;
    const wide=2*ACROSS+1,count=wide*(DOWN+1),at=new Float32Array(3*count),cells:number[]=[];
    for(let j=0;j<=DOWN;j++)for(let i=0;i<wide;i++){
      const s=(i-ACROSS)/ACROSS,[r,y]=hollow.at(Math.abs(s),j/DOWN),k=3*(j*wide+i);
      at[k+1]=-y;at[k+2]=Math.sign(s)*r;
      if(i<wide-1&&j<DOWN){const a=j*wide+i;cells.push(a,a+1,a+wide,a+1,a+wide+1,a+wide);}
    }
    const g=new T.BufferGeometry();
    this.colour=new T.BufferAttribute(new Float32Array(3*count).fill(1),3).setUsage(T.DynamicDrawUsage);
    this.still=at.slice();this.place=new T.BufferAttribute(at,3).setUsage(T.DynamicDrawUsage);
    g.setIndex(cells);g.setAttribute("position",this.place);g.setAttribute("color",this.colour);
    g.computeVertexNormals();
    this.sheet=mesh(this.group,g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}),false);
    this.sheet.castShadow=this.sheet.receiveShadow=false;
    this.group.visible=false;
  }
  /** Take the list of waves of a take. The factors are worked out once. */
  hold(waves:Wave[],tables?:Meridians){
    if(waves===this.waves)return;
    this.waves=waves;
    const shares=(n:number)=>Array.from({length:n+1},(_,i)=>i/n),across=shares(ACROSS),down=shares(DOWN);
    this.table=new Float32Array(waves.length*across.length*down.length);
    waves.forEach((wave,w)=>this.table.set(factors(wave,w,across,down,tables),w*across.length*down.length));
  }
  /** Turn the cut towards an eye given in the vessel's own frame, in the steps a film's spokes allow.
   *  Returns the spoke in the middle of the half that stays. */
  face(eye:T.Vector3){
    const spoke=Math.round((Math.atan2(eye.x,eye.z)/tau+.25)*SPOKES);
    this.turn=this.group.rotation.y=spoke*tau/SPOKES;
    return(spoke+SPOKES)%SPOKES;
  }
  /** Keep the cut air between the films as they are drawn, enlarged: its ends go with them, and what lies between
   *  in proportion to its place. Otherwise a film that rises leaves a gap above the air. */
  private follow(){
    const [struck,other]=this.ends,wide=2*ACROSS+1,c=Math.cos(this.turn),s=Math.sin(this.turn);
    if(!struck)return;
    for(let i=0;i<wide;i++){
      const across=(j:number)=>this.still[3*(j*wide+i)+2]!,near=across(0),far=across(DOWN);
      const up=struck(near*s,-near*c),down=other?other(far*s,-far*c):0;
      for(let j=0;j<=DOWN;j++)this.place.setY(j*wide+i,this.still[3*(j*wide+i)+1]!+up*(1-j/DOWN)+down*j/DOWN);
    }
    this.place.needsUpdate=true;
  }
  /** Excess pressure [Pa] on the cut from the amplitude of every wave; `full` is the end of the colour scale. */
  paint(amplitude:ArrayLike<number>,full:number){
    this.follow();
    const row=ACROSS+1,wide=2*ACROSS+1,size=row*(DOWN+1),n=this.waves.length;
    // The solver's angle runs from our +x towards our -z; the half of the cut at +z here lies at this one.
    const angle=this.turn-Math.PI/2,near=new Float64Array(n),far=new Float64Array(n);
    this.waves.forEach(([m,,sine],w)=>{
      const f=(amplitude[w]??0)*(sine?Math.sin(m*angle):Math.cos(m*angle));
      near[w]=f;far[w]=m%2?-f:f;
    });
    const tint=new T.Color();
    for(let j=0;j<=DOWN;j++)for(let i=0;i<wide;i++){
      const at=j*row+Math.abs(i-ACROSS),f=i>=ACROSS?near:far;
      let p=0;
      for(let w=0;w<n;w++)p+=f[w]!*this.table[w*size+at]!;
      const x=T.MathUtils.clamp(p/full,-1,1);
      tint.copy(rest).lerp(x>0?high:low,Math.abs(x)**.6);
      this.colour.setXYZ(j*wide+i,tint.r,tint.g,tint.b);
    }
    this.colour.needsUpdate=true;
  }
}
