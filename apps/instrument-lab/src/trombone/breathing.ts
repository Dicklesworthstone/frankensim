import * as T from "three";
import { chest } from "../windAnatomy.ts";
import { quickNormals } from "../anatomy/softNormals.ts";
import { BODY, type Snapshot } from "./take.ts";

export function thorax() {
  const { root, poseMl, front } = chest(true);
  root.rotation.set(0, 0, 0); root.position.set(0, 150, 0);
  root.traverse(o => { if (o instanceof T.Mesh) quickNormals(o.geometry); });
  return { root, pose(b: Snapshot["body"], closed: boolean) {
    front.visible = closed;
    poseMl(b[BODY.left]!, b[BODY.right]!, b[BODY.descent]!);
  } };
}
