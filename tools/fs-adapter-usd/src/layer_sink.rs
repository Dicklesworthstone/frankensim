//! Non-destructive OpenUSD `LayerSink` trajectory write-back with non-uniform ancestor
//! scale shear cancellation (exact port of MuJoCo `a6a603c`
//! `src/experimental/usd/layer_sink.cc`; `S2`).
//!
//! When an ancestor prim carries non-uniform scale (e.g. `(2, 1, 1)`), writing raw
//! local `translate` + `orient` ops causes shear on rotated child prims—especially during
//! subframe SLERP interpolation. Following `a6a603c`, `LayerSink` emits a time-invariant
//! `uniform matrix4d xformOp:transform:mujocoParentInv` that cancels the ancestor's
//! non-uniform scale/shear before applying rigid `(translate, orient)` + `scale:mujoco`,
//! keeping outer references and simulated parent links intact with **zero shear** at every
//! keyframe AND every intermediate subframe!

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::math::{Mat4, quat_normalize, quat_slerp};
use crate::usda::UsdStage;

const SCALE_TOLERANCE: f64 = 1.0e-6;

#[inline]
fn is_uniform_scale(s: [f64; 3]) -> bool {
    let tol = SCALE_TOLERANCE * s[0].abs();
    (s[1] - s[0]).abs() <= tol && (s[2] - s[0]).abs() <= tol
}

#[inline]
fn is_unit_scale(s: [f64; 3]) -> bool {
    (s[0] - 1.0).abs() <= SCALE_TOLERANCE
        && (s[1] - 1.0).abs() <= SCALE_TOLERANCE
        && (s[2] - 1.0).abs() <= SCALE_TOLERANCE
}

/// One simulated body bound by [`LayerSink::bind`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoundSinkBody {
    pub body_id: usize,
    pub path: String,
    /// Index in `LayerSink::bodies` of the nearest simulated ancestor, if any.
    pub parent: Option<usize>,
    /// Static transform from this body's USD parent up to the nearest simulated ancestor
    /// (including the ancestor's world scale when uniform).
    pub static_xform: Mat4,
    pub parent_scale: f64,
    /// Set when the prim resets the xform stack or a static ancestor is singular.
    pub reset_xform_stack: bool,
    /// Time-invariant inverse canceling non-uniform ancestor scale/shear (`a6a603c`).
    pub parent_inv: Option<Mat4>,
    /// Preserved world or local scale op (`xformOp:scale:mujoco`).
    pub scale: Option<[f64; 3]>,
}

/// One trajectory sample frame for all bound bodies (`world_pos`, `world_quat_wxyz`).
#[derive(Clone, Debug, PartialEq)]
pub struct SinkFrame {
    pub time_code: f64,
    /// Rigid world `(pos_m, quat_wxyz)` indexed by `body_id`.
    pub poses: Vec<([f64; 3], [f64; 4])>,
}

/// Time-sampled USD override ops written for one bound prim.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimOverrideTrack {
    pub path: String,
    pub reset_xform_stack: bool,
    pub parent_inv: Option<Mat4>,
    pub scale: Option<[f64; 3]>,
    pub xform_op_order: Vec<String>,
    pub translate_samples: Vec<(f64, [f64; 3])>,
    pub orient_samples: Vec<(f64, [f64; 4])>,
}

/// Compiled `LayerSink` binding over an existing [`UsdStage`].
#[derive(Clone, Debug)]
pub struct LayerSink {
    pub time_codes_per_second: f64,
    pub bodies: Vec<BoundSinkBody>,
    /// Original static local-to-parent matrices of every prim path in the base stage
    /// (used by [`Self::compose_world_xform_at`] for exact subframe shear verification).
    stage_parent_path: BTreeMap<String, Option<String>>,
    stage_local_xform: BTreeMap<String, (Mat4, bool)>,
}

impl LayerSink {
    /// Bind a list of simulated body prim paths (indexed by `body_id`) to `stage`,
    /// visiting ancestors first exactly like MuJoCo `LayerSink::Bind` (`a6a603c`).
    #[must_use]
    pub fn bind(stage: &UsdStage, body_paths: &[String]) -> Self {
        let mut stage_parent_path = BTreeMap::new();
        let mut stage_local_xform = BTreeMap::new();
        for prim in &stage.prims {
            let ppath = prim.parent.map(|pi| stage.prims[pi].path.clone());
            stage_parent_path.insert(prim.path.clone(), ppath);
            stage_local_xform.insert(prim.path.clone(), prim.local_xform());
        }

        let mut body_ids: Vec<usize> = body_paths
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.is_empty() && stage.prim_index(p).is_some())
            .map(|(i, _)| i)
            .collect();
        // Ancestors first (path depth), deterministic tie-break by body_id.
        body_ids.sort_by_key(|&id| {
            let depth = body_paths[id].bytes().filter(|&b| b == b'/').count();
            (depth, id)
        });

        let mut body_index: BTreeMap<String, usize> = BTreeMap::new();
        let mut world_scales: Vec<[f64; 3]> = Vec::new();
        let mut bodies: Vec<BoundSinkBody> = Vec::with_capacity(body_ids.len());

        for body_id in body_ids {
            let path = body_paths[body_id].clone();
            let prim_idx = stage.prim_index(&path).expect("validated prim index");
            let prim = &stage.prims[prim_idx];
            let (local_xform, resets_xform_stack) = prim.local_xform();

            // Walk static ancestors up to nearest simulated ancestor (or root / resetXformStack).
            let mut parent: Option<usize> = None;
            let mut static_xform = Mat4::IDENTITY;
            if !resets_xform_stack {
                let mut cur = prim.parent;
                while let Some(anc_idx) = cur {
                    if anc_idx == 0 {
                        break;
                    }
                    let anc = &stage.prims[anc_idx];
                    if let Some(&sim_parent_slot) = body_index.get(&anc.path) {
                        parent = Some(sim_parent_slot);
                        break;
                    }
                    let (anc_local, anc_resets) = anc.local_xform();
                    static_xform = static_xform.mul(anc_local);
                    if anc_resets {
                        break;
                    }
                    cur = anc.parent;
                }
            }

            let mut use_world_scale = resets_xform_stack;
            let mut bound = BoundSinkBody {
                body_id,
                path: path.clone(),
                parent: None,
                static_xform: Mat4::IDENTITY,
                parent_scale: 1.0,
                reset_xform_stack: false,
                parent_inv: None,
                scale: None,
            };

            if resets_xform_stack {
                bound.reset_xform_stack = true;
            } else {
                if let Some(p_slot) = parent {
                    static_xform = static_xform.mul(Mat4::from_scale(world_scales[p_slot]));
                }
                let inv_opt = static_xform.inverse_affine();
                let (parent_scale, _, has_shear) = static_xform.factor_scale_and_quat();
                let parent_singular = inv_opt.is_none()
                    || parent_scale[0].abs() <= SCALE_TOLERANCE
                    || parent_scale[1].abs() <= SCALE_TOLERANCE
                    || parent_scale[2].abs() <= SCALE_TOLERANCE;
                if parent_singular {
                    bound.reset_xform_stack = true;
                    use_world_scale = true;
                } else if !has_shear && is_uniform_scale(parent_scale) {
                    bound.parent = parent;
                    bound.static_xform = static_xform;
                    bound.parent_scale = parent_scale[0];
                } else {
                    // MuJoCo `a6a603c`: cancel non-uniform scale or shear with a time-invariant
                    // inverse transform op so outer references and simulated parent links remain
                    // intact while keeping subframe SLERP shear-free!
                    bound.parent = parent;
                    bound.parent_inv = inv_opt.map(|(inv, _)| inv);
                    use_world_scale = true;
                }
            }

            let (scale, _, _) = if use_world_scale {
                stage.local_to_world(prim_idx).factor_scale_and_quat()
            } else {
                local_xform.factor_scale_and_quat()
            };
            let w_scale = if use_world_scale {
                scale
            } else {
                [
                    scale[0] * bound.parent_scale,
                    scale[1] * bound.parent_scale,
                    scale[2] * bound.parent_scale,
                ]
            };
            world_scales.push(w_scale);
            if !is_unit_scale(scale) {
                bound.scale = Some(scale);
            }
            let slot = bodies.len();
            body_index.insert(path, slot);
            bodies.push(bound);
        }

        Self {
            time_codes_per_second: stage.time_codes_per_second,
            bodies,
            stage_parent_path,
            stage_local_xform,
        }
    }

    /// Convert a sequence of world-pose [`SinkFrame`]s into per-prim override tracks.
    #[must_use]
    pub fn build_tracks(&self, frames: &[SinkFrame]) -> Vec<PrimOverrideTrack> {
        let mut tracks: Vec<PrimOverrideTrack> = self
            .bodies
            .iter()
            .map(|b| {
                let mut op_order = Vec::new();
                if b.reset_xform_stack {
                    op_order.push("!resetXformStack!".to_owned());
                } else if b.parent_inv.is_some() {
                    op_order.push("xformOp:transform:mujocoParentInv".to_owned());
                }
                op_order.push("xformOp:translate:mujoco".to_owned());
                op_order.push("xformOp:orient:mujoco".to_owned());
                if b.scale.is_some() {
                    op_order.push("xformOp:scale:mujoco".to_owned());
                }
                PrimOverrideTrack {
                    path: b.path.clone(),
                    reset_xform_stack: b.reset_xform_stack,
                    parent_inv: b.parent_inv,
                    scale: b.scale,
                    xform_op_order: op_order,
                    translate_samples: Vec::with_capacity(frames.len()),
                    orient_samples: Vec::with_capacity(frames.len()),
                }
            })
            .collect();

        for frame in frames {
            let mut world_xforms = vec![Mat4::IDENTITY; self.bodies.len()];
            for (i, body) in self.bodies.iter().enumerate() {
                let (pos, quat_raw) = frame
                    .poses
                    .get(body.body_id)
                    .copied()
                    .unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]));
                let mut translation = pos;
                let mut orient = quat_normalize(quat_raw);
                world_xforms[i] = Mat4::from_quat_translation(orient, translation);

                // Match MuJoCo `layer_sink.cc:215-226`:
                // - When `parent_inv` is set, `static_xform` is IDENTITY, so `parent_xform`
                //   is `world_xforms[parent]` (pure rigid!). `mujocoParentInv` cancels the
                //   non-uniform static/parent scale on the USD stack, leaving pure rigid
                //   parent-relative `(translation, orient)`!
                if body.parent.is_some() || body.static_xform != Mat4::IDENTITY {
                    let parent_xform = match body.parent {
                        None => body.static_xform,
                        Some(p_slot) => body.static_xform.mul(world_xforms[p_slot]),
                    };
                    if let Some((parent_inv_m, _)) = parent_xform.inverse_affine() {
                        let rel = world_xforms[i].mul(parent_inv_m);
                        translation = rel.translation();
                        let scaled_rel = Mat4::from_scale([body.parent_scale; 3]).mul(rel);
                        let (_, q, _) = scaled_rel.factor_scale_and_quat();
                        orient = quat_normalize(q);
                    }
                }

                tracks[i].translate_samples.push((frame.time_code, translation));
                tracks[i].orient_samples.push((frame.time_code, orient));
            }
        }
        tracks
    }

    /// Evaluate the USD-composed local-to-world matrix of any prim in the stage under the
    /// emitted `tracks` at arbitrary continuous `time_code` (linear translation + shortest-arc
    /// quaternion SLERP between adjacent keyframes, matching OpenUSD Hydra subframe playback!).
    #[must_use]
    pub fn compose_world_xform_at(
        &self,
        tracks: &[PrimOverrideTrack],
        target_path: &str,
        time_code: f64,
    ) -> Mat4 {
        let track_map: BTreeMap<&str, &PrimOverrideTrack> =
            tracks.iter().map(|t| (t.path.as_str(), t)).collect();
        let mut chain = Vec::new();
        let mut cur = Some(target_path.to_owned());
        while let Some(path) = cur {
            if path == "/" {
                break;
            }
            if let Some(tr) = track_map.get(path.as_str()) {
                let (m, resets) = eval_track_local(tr, time_code);
                chain.push(m);
                if resets {
                    break;
                }
            } else if let Some(&(m, resets)) = self.stage_local_xform.get(&path) {
                chain.push(m);
                if resets {
                    break;
                }
            }
            cur = self
                .stage_parent_path
                .get(&path)
                .and_then(|opt| opt.clone());
        }
        let mut total = Mat4::IDENTITY;
        for m in chain {
            total = total.mul(m);
        }
        total
    }

    /// Serialize `tracks` as a valid non-destructive `#usda 1.0` override layer (`over "..."`),
    /// merging shared ancestor paths into a single prim hierarchy so multi-body stages never
    /// emit duplicate sibling `over` specs.
    #[must_use]
    pub fn write_override_usda(&self, tracks: &[PrimOverrideTrack]) -> String {
        #[derive(Default)]
        struct OverrideTrie<'a> {
            children: BTreeMap<&'a str, OverrideTrie<'a>>,
            track: Option<&'a PrimOverrideTrack>,
        }

        fn emit_trie(node: &OverrideTrie<'_>, depth: usize, out: &mut String) {
            for (seg, child) in &node.children {
                let pad = "    ".repeat(depth);
                let _ = writeln!(out, "{pad}over \"{seg}\" {{");
                let inner_pad = "    ".repeat(depth + 1);
                if let Some(tr) = child.track {
                    if let Some(pinv) = tr.parent_inv {
                        let _ = writeln!(
                            out,
                            "{inner_pad}uniform matrix4d xformOp:transform:mujocoParentInv = ({})",
                            fmt_mat4(pinv)
                        );
                    }
                    if let Some(sc) = tr.scale {
                        let _ = writeln!(
                            out,
                            "{inner_pad}uniform double3 xformOp:scale:mujoco = ({}, {}, {})",
                            canon_zero(sc[0]),
                            canon_zero(sc[1]),
                            canon_zero(sc[2])
                        );
                    }
                    let _ = write!(out, "{inner_pad}uniform token[] xformOpOrder = [");
                    for (i, op) in tr.xform_op_order.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        let _ = write!(out, "\"{op}\"");
                    }
                    out.push_str("]\n");
                    let _ = writeln!(
                        out,
                        "{inner_pad}double3 xformOp:translate:mujoco.timeSamples = {{"
                    );
                    for &(tc, p) in &tr.translate_samples {
                        let _ = writeln!(
                            out,
                            "{inner_pad}    {}: ({}, {}, {}),",
                            canon_zero(tc),
                            canon_zero(p[0]),
                            canon_zero(p[1]),
                            canon_zero(p[2])
                        );
                    }
                    let _ = writeln!(out, "{inner_pad}}}");
                    let _ = writeln!(
                        out,
                        "{inner_pad}quatd xformOp:orient:mujoco.timeSamples = {{"
                    );
                    for &(tc, q) in &tr.orient_samples {
                        let _ = writeln!(
                            out,
                            "{inner_pad}    {}: ({}, {}, {}, {}),",
                            canon_zero(tc),
                            canon_zero(q[0]),
                            canon_zero(q[1]),
                            canon_zero(q[2]),
                            canon_zero(q[3])
                        );
                    }
                    let _ = writeln!(out, "{inner_pad}}}");
                }
                emit_trie(child, depth + 1, out);
                let _ = writeln!(out, "{pad}}}");
            }
        }

        let mut root = OverrideTrie::default();
        for tr in tracks {
            let mut cur = &mut root;
            for seg in tr
                .path
                .trim_start_matches('/')
                .split('/')
                .filter(|s| !s.is_empty())
            {
                cur = cur.children.entry(seg).or_default();
            }
            cur.track = Some(tr);
        }

        let mut out = String::new();
        let _ = writeln!(out, "#usda 1.0");
        let _ = writeln!(
            out,
            "(\n    timeCodesPerSecond = {}\n)\n",
            canon_zero(self.time_codes_per_second)
        );
        emit_trie(&root, 0, &mut out);
        out
    }
}

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn eval_track_local(tr: &PrimOverrideTrack, time_code: f64) -> (Mat4, bool) {
    let t = sample_vec3(&tr.translate_samples, time_code);
    let q = sample_quat(&tr.orient_samples, time_code);
    // OpenUSD xformOpOrder = [parentInv?, translate, orient, scale?]
    // Row-vector local composition applies LAST op first: M_local = S * R * T * ParentInv!
    let mut local = Mat4::IDENTITY;
    if let Some(sc) = tr.scale {
        local = local.mul(Mat4::from_scale(sc));
    }
    local = local.mul(Mat4::from_quat_translation(q, [0.0; 3]));
    local = local.mul(Mat4::from_translation(t));
    if let Some(pinv) = tr.parent_inv {
        local = local.mul(pinv);
    }
    (local, tr.reset_xform_stack)
}

fn sample_vec3(samples: &[(f64, [f64; 3])], tc: f64) -> [f64; 3] {
    if samples.is_empty() {
        return [0.0; 3];
    }
    if tc <= samples[0].0 || samples.len() == 1 {
        return samples[0].1;
    }
    for win in samples.windows(2) {
        let (t0, v0) = win[0];
        let (t1, v1) = win[1];
        if tc <= t1 {
            let alpha = if (t1 - t0).abs() > 1.0e-15 {
                ((tc - t0) / (t1 - t0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return [
                v0[0] + alpha * (v1[0] - v0[0]),
                v0[1] + alpha * (v1[1] - v0[1]),
                v0[2] + alpha * (v1[2] - v0[2]),
            ];
        }
    }
    samples[samples.len() - 1].1
}

fn sample_quat(samples: &[(f64, [f64; 4])], tc: f64) -> [f64; 4] {
    if samples.is_empty() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if tc <= samples[0].0 || samples.len() == 1 {
        return samples[0].1;
    }
    for win in samples.windows(2) {
        let (t0, q0) = win[0];
        let (t1, q1) = win[1];
        if tc <= t1 {
            let alpha = if (t1 - t0).abs() > 1.0e-15 {
                ((tc - t0) / (t1 - t0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return quat_slerp(q0, q1, alpha);
        }
    }
    samples[samples.len() - 1].1
}

fn fmt_mat4(m: Mat4) -> String {
    let mut parts = Vec::with_capacity(4);
    for r in m.rows {
        parts.push(format!(
            "({}, {}, {}, {})",
            canon_zero(r[0]),
            canon_zero(r[1]),
            canon_zero(r[2]),
            canon_zero(r[3])
        ));
    }
    parts.join(", ")
}
