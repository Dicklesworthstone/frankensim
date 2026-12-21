import {Vector3 as V,MathUtils as M} from "three";
import {anatomy,type Mount} from "./celloAnatomy.ts";
import type {Gesture} from "./celloPlayer";
import {liveHands} from "./celloLiveHands.ts";

// The bow extends to the player's left. Metres in the scan frame with
// the strings facing +Z. The two arm lengths are STUDY_ARM. Shoulder
// placement and the elbow branch illustrate one possible playing stance.
export function shoulder(neck:number[][]):Mount {
  return {upper:.302,lower:.255,reverse:true,
    arm(w,left){
      const lean=M.smoothstep(w.x,.31,.56);
      // Study posture fitted to reduce wrist flexion and side deviation
      // over the score. The shoulders start 379 mm apart. Protract the
      // bow shoulder gradually as the right hand approaches the tip.
      return left
        ? {shoulder:new V(-.025,-.236,-.179),pole:new V(-.48,-1.03,-1.66)}
        : {shoulder:new V(.262+.074*lean,-.470+.002*lean,-.100+.082*lean),
           pole:new V(.79+.55*lean,-.48+.32*lean,-.92-.58*lean)};
    },
    thumb(station,side){
      // The opposed pulp slides on the G side of the same oval section
      // lofted in the scene. Round the heel as the hand shifts up.
      const high=M.smoothstep(station,.085,.151);
      const y=M.clamp(237-991*station,110,209);
      const i=neck.findIndex(row=>row[0]!>=y);
      const a=neck[i-1]!, b=neck[i]!, t=(y-a[0]!)/(b[0]!-a[0]!);
      const at=(j:number)=>.001*M.lerp(a[j]!,b[j]!,t);
      const theta=.67-.4*M.clamp(side/.015,-1,1)+.69*high;
      const u=Math.sin(theta),v=Math.cos(theta);
      const pad=new V(at(1)-at(2)*u,y*.001,M.lerp(at(3),at(4),.5-.5*v));
      return {pad,face:new V(u,0,v),rest:new V(1,0,-1.39+.35*high)};
    }
  };
}

// In this mounting the solver measures travel from the frog, so the
// origin is at zero. The ribbon still spans the full length of the bow.
export type HandStudy=Omit<Parameters<typeof liveHands>[0],"hair">;
export function liveHand(hand:HandStudy){
  return liveHands({...hand,hair:0});
}

export function violinist(neck:number[][]){
  const mount=shoulder(neck);
  return (frame:Gesture)=>anatomy(frame,mount);
}
