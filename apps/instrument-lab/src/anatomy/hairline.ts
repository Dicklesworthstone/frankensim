// The sculpted hair is a shell that ends in a lip a centimetre thick, like the
// rim of a cap. Real hair begins flat on the skin and sparse. Lay the last part
// of the shell down, let the skin show through it, and let the roots darken the
// skin before it. Illustrative, drawn once, with no dynamics. Metres.
import * as T from "three";

const step=T.MathUtils.smoothstep;
/** The shell comes down to the skin over this distance [m]. */
const THIN=.024;
/** The skin is split down to sides of this length [m] as far as this from the hair. */
const FINE=.0026,BAND=.02;
/** How far the roots show in the skin before the hair [m], and how dark they make it. */
const ROOTS=.0048,DARK=.95,UNDER=.0042;

/** What `shortHairs` needs to know of a head that has been through here: the places, colours and normals of the sculpture,
 *  its separate parts, largest first, which of them are hair and skin, and how densely short hairs grow at each vertex. */
export type Scalp={from:number[];tones:number[];sculpted:number[];parts:number[][];hair:number[];flesh:Set<number>;growth:Float32Array};

type Fits=(i:number)=>boolean;
/** The nearest of the listed points within a radius, and its distance. With `some` the first that is found will do.
 *  `guess` is a listed point that may be near: a good one saves most of the search. */
export function finder(p:number[],list:Iterable<number>,cell:number){
  // Cells that share a place in the table do no harm: the distance to every point is taken.
  const ids=Int32Array.from(list),size=2**Math.ceil(Math.log2(2*ids.length+2));
  const first=new Int32Array(size).fill(-1),next=new Int32Array(ids.length);
  const part=(x:number)=>Math.floor(x/cell);
  const key=(i:number,j:number,k:number)=>(Math.imul(i,73856093)^Math.imul(j,19349663)^Math.imul(k,83492791))&(size-1);
  for(let m=ids.length-1;m>=0;m--){
    const i=ids[m]!,k=key(part(p[3*i]!),part(p[3*i+1]!),part(p[3*i+2]!));
    next[m]=first[k]!;first[k]=m;
  }
  /** Square of how far a coordinate in cell `own` is from the cell `off` farther on, a nanometre less for rounding. */
  const gap=(x:number,own:number,off:number)=>{
    const d=off>0?(own+off)*cell-x:off<0?x-(own+off+1)*cell:0;
    return d>1e-9?(d-1e-9)**2:0;
  };
  return (at:number[],radius:number,some=false,fits?:Fits,guess=-1):[number,number]=>{
    const x=at[0]!,y=at[1]!,z=at[2]!;
    let best=-1,least=radius*radius;
    if(guess>=0){
      const d=(p[3*guess]!-x)**2+(p[3*guess+1]!-y)**2+(p[3*guess+2]!-z)**2;
      if(d<least){least=d;best=guess}
    }
    const n=Math.ceil(radius/cell),a=part(x),b=part(y),c=part(z);
    // Ring by ring from the point's own cell. What lies farther out is at least so many cells away.
    for(let ring=0;ring<=n&&((ring-1)*cell)**2*Math.sign(ring-1)<least;ring++){
      for(let i=-ring;i<=ring;i++)for(let j=-ring;j<=ring;j++){
        const wall=Math.abs(i)===ring||Math.abs(j)===ring,aside=gap(x,a,i)+gap(y,b,j);
        if(aside>=least)continue;
        for(let k=-ring;k<=ring;k+=wall||!ring?1:2*ring){
          if(aside+gap(z,c,k)>=least)continue;
          for(let m=first[key(a+i,b+j,c+k)]!;m>=0;m=next[m]!){
            const q=ids[m]!,d=(p[3*q]!-x)**2+(p[3*q+1]!-y)**2+(p[3*q+2]!-z)**2;
            if(d>=least||fits&&!fits(q))continue;
            if(some)return [q,Math.sqrt(d)];
            least=d;best=q;
          }
        }
      }
    }
    return [best,Math.sqrt(least)];
  };
}

function normalsOf(p:number[],faces:number[]){
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(p,3));
  g.setIndex(faces);
  g.computeVertexNormals();
  return Array.from(g.getAttribute("normal").array);
}

/** Changes the arrays of the drawn head in place and returns its normals. `c` holds three and `wash` four numbers
 *  to a vertex, `ears` how far each vertex belongs to an ear, where no hair grows, and `above` how far to the strip
 *  over an ear, which short hair covers. Fills `scalp`, if one is given. */
export function thinHair(p:number[],c:number[],wash:number[],faces:number[],ears:number[],above:number[],scalp?:Partial<Scalp>){
  const normals=normalsOf(p,faces),count=p.length/3;
  // The hair and the skin are the two largest separate parts. The hair is the darker one.
  const part=Uint32Array.from({length:count},(_,i)=>i);
  const root=(i:number)=>{while(part[i]!==i)i=part[i]=part[part[i]!]!;return i};
  for(let k=0;k<faces.length;k+=3)for(const j of [1,2])part[root(faces[k+j]!)]=root(faces[k]!);
  const parts=new Map<number,number[]>();
  for(let i=0;i<count;i++){const r=root(i),q=parts.get(r);if(q)q.push(i);else parts.set(r,[i])}
  const pieces=[...parts.values()].sort((a,b)=>b.length-a.length),[m,n]=pieces as [number[],number[]];
  const light=(list:number[])=>list.reduce((s,i)=>s+c[3*i+1]!,0)/list.length;
  const [hair,skin]=light(m)<light(n)?[m,n]:[n,m];
  const flesh=new Set(skin),shell=finder(p,hair,.006);
  const at=(i:number,a=p)=>[a[3*i]!,a[3*i+1]!,a[3*i+2]!];
  /** Height of point q over the skin at vertex i. */
  const height=(q:number,i:number)=>[0,1,2].reduce((s,k)=>s+(p[3*q+k]!-p[3*i+k]!)*normals[3*i+k]!,0);

  // Skin with hair standing over it is covered. Bare skin hangs together with the
  // foot of the neck, so a gap between two vertices of the hair is not taken for a clearing.
  function bareSkin(){
    const open=new Set<number>();
    for(const i of flesh){
      const over=(q:number)=>{
        const h=height(q,i);
        return h>-.001&&(p[3*q]!-p[3*i]!)**2+(p[3*q+1]!-p[3*i+1]!)**2+(p[3*q+2]!-p[3*i+2]!)**2-h*h<UNDER**2;
      };
      if(ears[i]!>.5||shell(at(i),.017,true,over)[0]<0)open.add(i);
    }
    return largest(open);
  }
  /** The largest piece of a set of vertices that hangs together by the sides of the triangles. */
  function largest(open:Set<number>){
    const next=new Map<number,number[]>();
    for(let k=0;k<faces.length;k+=3)for(let j=0;j<3;j++){
      const a=faces[k+j]!,b=faces[k+(j+1)%3]!;
      if(!open.has(a)||!open.has(b))continue;
      for(const [s,t] of [[a,b],[b,a]] as const){const q=next.get(s);if(q)q.push(t);else next.set(s,[t])}
    }
    let most:Set<number>=new Set();
    const seen=new Set<number>();
    for(const i of open){
      if(seen.has(i))continue;
      const group=new Set([i]),work=[i];
      seen.add(i);
      while(work.length)for(const j of next.get(work.pop()!)??[])if(!seen.has(j)){seen.add(j);group.add(j);work.push(j)}
      if(group.size>most.size)most=group;
    }
    return most;
  }

  const first=finder(p,bareSkin(),.01),rim=finder(p,hair.filter(i=>first(at(i),.02,true)[0]>=0),.5*BAND);
  // Halve every long side near the rim, for both triangles that share it.
  for(let round=0;round<3;round++){
    const middle=new Map<number,number>(),old=faces.splice(0);
    const half=(i:number,j:number)=>{
      const key=Math.min(i,j)*1048576+Math.max(i,j),known=middle.get(key);
      if(known!==undefined)return known;
      const x=p[3*i]!,y=p[3*i+1]!,z=p[3*i+2]!,u=p[3*j]!,v=p[3*j+1]!,w=p[3*j+2]!;
      let to=-1;
      if((x-u)**2+(y-v)**2+(z-w)**2>FINE**2&&rim([.5*(x+u),.5*(y+v),.5*(z+w)],BAND,true)[0]>=0){
        to=p.length/3;
        p.push(.5*(x+u),.5*(y+v),.5*(z+w));
        const up=new T.Vector3().fromArray(normals,3*i).add(new T.Vector3().fromArray(normals,3*j)).normalize();
        normals.push(up.x,up.y,up.z);
        for(let k=0;k<3;k++)c.push(.5*(c[3*i+k]!+c[3*j+k]!));
        for(let k=0;k<4;k++)wash.push(.5*(wash[4*i+k]!+wash[4*j+k]!));
        ears.push(.5*(ears[i]!+ears[j]!));
        above.push(.5*(above[i]!+above[j]!));
        flesh.add(to);
      }
      middle.set(key,to);
      return to;
    };
    for(let k=0;k<old.length;k+=3){
      let t=[old[k]!,old[k+1]!,old[k+2]!] as [number,number,number];
      if(!flesh.has(t[0])){faces.push(...t);continue}
      let s=[half(t[0],t[1]),half(t[1],t[2]),half(t[2],t[0])] as [number,number,number];
      const cuts=s.filter(x=>x>=0).length;
      // Turn the triangle until one cut lies on its first side, or the only whole side does.
      while(cuts===1&&s[0]<0||cuts===2&&s[0]>=0){t=[t[1],t[2],t[0]];s=[s[1],s[2],s[0]]}
      const [a,b,e]=t,[x,y,z]=s;
      if(!cuts)faces.push(a,b,e);
      else if(cuts===1)faces.push(a,x,e,x,b,e);
      else if(cuts===2)faces.push(z,y,e,a,b,y,a,y,z);
      else faces.push(a,x,z,x,b,y,z,y,e,x,y,z);
    }
  }

  const open=bareSkin(),noEar=(i:number)=>ears[i]!<.1;
  const bare=finder(p,[...open].filter(noEar),.012),any=finder(p,[...flesh].filter(noEar),.004);
  const hidden=new Set([...flesh].filter(i=>!open.has(i))),covered=finder(p,hidden,.005);
  // The hollow of an ear is covered too, but it does not hang together with the scalp.
  const grown=scalp&&largest(hidden),growth=new Float32Array(p.length/3);
  const mean=[0,1,2].map(k=>hair.reduce((s,i)=>s+c[3*i+k]!,0)/hair.length);
  const rooted=(tone:number,k:number,share:number)=>tone+share*(1.3*mean[k]!-tone);
  const from=p.slice(),edges:[number,number,number][]=[];
  if(scalp)Object.assign(scalp,{from,tones:c.slice(),sculpted:normals.slice(),parts:pieces,hair,flesh,growth});
  for(const i of hair){
    const here=at(i,from),[near,d]=bare(here,THIN+.012);
    if(near<0)continue;
    const h=[0,1,2].reduce((s,k)=>s+(here[k]!-from[3*near+k]!)*normals[3*near+k]!,0);
    const along=Math.sqrt(Math.max(0,d*d-h*h)),[foot]=any(here,.02);
    if(foot<0||along>THIN)continue;
    const over=Math.max(0,[0,1,2].reduce((s,k)=>s+(here[k]!-from[3*foot+k]!)*normals[3*foot+k]!,0));
    const lay=over*step(along,-.003,THIN)+.0003-over;
    // At its edge the shell has the colour and the slope of the skin with roots in it.
    const edge=1-step(along,UNDER,UNDER+.007),even=.5*(1-step(along,.004,THIN));
    edges.push([i,foot,.85*(1-step(along,.004,THIN))]);
    growth[i]=step(along,.001,.006)*(1-step(along,.014,THIN));
    for(let k=0;k<3;k++){
      p[3*i+k]!+=lay*normals[3*foot+k]!;
      const tone=c[3*i+k]!+even*(mean[k]!-c[3*i+k]!);
      c[3*i+k]=tone+edge*(rooted(c[3*near+k]!,k,DARK)-tone);
    }
  }
  // No hairline is a clean curve. The roots reach out unevenly, over a few millimetres.
  const uneven=([x,y,z]:number[])=>Math.sin(613*x!+271*z!)*Math.sin(541*z!-337*y!)*.5+.25*Math.sin(1130*y!+870*x!);
  for(const i of flesh){
    const here=at(i),[near,d]=covered(here,.02);
    if(near<0)continue;
    const reach=open.has(i)?Math.max(0,d-UNDER)*(1-.85*above[i]!)*(1+.45*uneven(here)):0;
    const share=DARK*Math.exp(-((reach/ROOTS)**2))*(1-ears[i]!);
    for(let k=0;k<3;k++)c[3*i+k]=rooted(c[3*i+k]!,k,share);
    // Short hairs thin out over the bare skin, and stop where the shell above takes over.
    if(grown?.has(open.has(i)?near:i))growth[i]=open.has(i)?share**1.6:1-step(bare(here,.012)[1],.004,.01);
  }
  const drawn=normalsOf(p,faces);
  for(const i of hair)for(let k=0;k<3;k++)normals[3*i+k]=drawn[3*i+k]!;
  const own=new T.Vector3(),under=new T.Vector3();
  for(const [i,foot,share] of edges)
    own.fromArray(normals,3*i).lerp(under.fromArray(normals,3*foot),share).normalize().toArray(normals,3*i);
  return normals;
}
