// Joint centres in mm. The intersection of the two reach spheres is a
// circle. The nearest point to the elbow guide selects the swivel without
// needing the last frame (also works when scrubbing backwards).
import {Vector3} from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};

export function armPose(wrist,shoulder,guide,card=adult){
  const u=card.stature_mm*card.upper_arm_fraction;
  const f=card.stature_mm*card.forearm_fraction;
  const axis=new Vector3().subVectors(shoulder,wrist);
  const d=axis.length();
  if(!(d>Math.abs(f-u)&&d<f+u))throw RangeError("Arm outside reach");
  axis.divideScalar(d);
  const along=(f*f+d*d-u*u)/(2*d);
  const radial=new Vector3().subVectors(guide,wrist);
  radial.addScaledVector(axis,-radial.dot(axis));
  if(!(radial.lengthSq()>1e-12))throw RangeError("Ambiguous elbow guide");
  const elbow=wrist.clone().addScaledVector(axis,along)
    .addScaledVector(radial.normalize(),Math.sqrt(Math.max(0,f*f-along*along)));
  return {wrist,elbow,shoulder};
}
