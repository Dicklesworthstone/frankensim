import * as T from "three";

// Reflections of two tall strip lights and a warm ceiling panel.
// Linear half-float radiance. Only illumination, no baked instrument.
export function galleryLight(){
  const w=768,h=384,pixels=new Uint16Array(w*h*4);
  for(let j=0;j<h;j++){
    const el=Math.PI*((j+.5)/h-.5);
    for(let i=0;i<w;i++){
      const az=2*Math.PI*((i+.5)/w-.5);
      const panel=(a:number,b:number,x:number,y:number)=>{
        const d=Math.atan2(Math.sin(az-a),Math.cos(az-a));
        return Math.exp(-((d/x)**8+((el-b)/y)**8));
      };
      const tungsten=9*panel(2.64,.35,.11,.52)+5*panel(2.4,.35,.035,.52)
        +2.3*panel(-1.42,1.05,1.13,.12)+.52*Math.max(0,-Math.sin(el));
      const sky=5*panel(.23,.18,.36,.68)+3*panel(-.68,.08,.047,.71)
        +2*panel(-2.05,.58,.14,.42)+.076;
      const k=(j*w+i)*4;
      pixels[k]=T.DataUtils.toHalfFloat(tungsten+.69*sky);
      pixels[k+1]=T.DataUtils.toHalfFloat(.72*tungsten+.82*sky);
      pixels[k+2]=T.DataUtils.toHalfFloat(.43*tungsten+sky);
      pixels[k+3]=T.DataUtils.toHalfFloat(1);
    }
  }
  const texture=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  texture.mapping=T.EquirectangularReflectionMapping;
  texture.magFilter=texture.minFilter=T.LinearFilter;
  texture.needsUpdate=true;
  return texture;
}
