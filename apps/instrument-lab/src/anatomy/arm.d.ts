import type {Vector3} from "three";

// Joint centres and the elbow swivel guide use millimetres.
export function armPose(wrist:Vector3,shoulder:Vector3,guide:Vector3,card?:{
  stature_mm:number;
  upper_arm_fraction:number;
  forearm_fraction:number;
}):{wrist:Vector3;elbow:Vector3;shoulder:Vector3};
