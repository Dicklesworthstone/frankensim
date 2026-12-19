import * as T from "three";

// Reflections of two tall strip lights and a warm ceiling panel.
// Linear half-float radiance. Only illumination, no baked instrument.
export function galleryLight(){
  const w=768,h=384,pixels=new Uint16Array(w*h*4);
  // Each super-Gaussian is separable. Keep the original HDR resolution
  // without doing all the trigonometry for every texel on first paint.
  const band=(centre:number,width:number)=>Float64Array.from({length:w},(_,i)=>{
    const az=2*Math.PI*((i+.5)/w-.5)-centre;
    return Math.exp(-((Math.atan2(Math.sin(az),Math.cos(az))/width)**8));
  });
  const key=band(2.64,.11),edge=band(2.4,.035),ceiling=band(-1.42,1.13);
  const window=band(.23,.36),line=band(-.68,.047),rim=band(-2.05,.14);
  for(let j=0;j<h;j++){
    const el=Math.PI*((j+.5)/h-.5);
    const strip=(y:number,d:number)=>Math.exp(-(((el-y)/d)**8));
    const a=strip(.35,.52),b=strip(1.05,.12),floor=.52*Math.max(0,-Math.sin(el));
    const c=strip(.18,.68),d=strip(.08,.71),e=strip(.58,.42);
    for(let i=0;i<w;i++){
      const tungsten=9*key[i]!*a+5*edge[i]!*a+2.3*ceiling[i]!*b+floor;
      const sky=5*window[i]!*c+3*line[i]!*d+2*rim[i]!*e+.076;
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
