//! Linear Blend Skinning (`<skin>` / binary `.skn`) pure-visual asset loader and
//! zero-allocation runtime evaluator (`Q4`).
//!
//! Mirrors MuJoCo `mjCSkin::LoadSKN` (`user_mesh.cc:3820`) and `mjv_updateSkin`:
//! - **Zero physics DOFs:** skins deform purely from parent rigid body `SE(3)` poses.
//! - **Exact binary `.skn` layout:** 16-byte LE header `(nvert, ntexcoord, nface, nbone)`,
//!   float32 vertices/texcoords, int32 faces, and per-bone 40-byte name + `bindpos` +
//!   `bindquat` + `vcount` + `vertid` + `vertweight`.
//! - **Outward normal inflation:** supports MuJoCo `skin_inflate` along area-weighted
//!   smooth vertex normals after LBS blending.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, bounded allocations.

#![forbid(unsafe_code)]

use crate::IoError;
use crate::mjcf::MjcfSkin;
use fs_math::det;

/// Resource bounds enforced when parsing binary `.skn` files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkinLimits {
    /// Maximum accepted `.skn` file size in bytes (default 64 MiB).
    pub max_bytes: usize,
    /// Maximum accepted vertex count (default 1,000,000).
    pub max_vertices: usize,
    /// Maximum accepted triangle face count (default 2,000,000).
    pub max_faces: usize,
    /// Maximum accepted bone count (default 4,096).
    pub max_bones: usize,
}

impl Default for SkinLimits {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_vertices: 1_000_000,
            max_faces: 2_000_000,
            max_bones: 4_096,
        }
    }
}

/// One bone binding in a [`SkinAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct SkinBone {
    /// Owning MJCF rigid body name.
    pub body_name: String,
    /// Bone world/bind translation `[m]`.
    pub bind_pos: [f64; 3],
    /// Bone unit bind quaternion `[w, x, y, z]`.
    pub bind_quat: [f64; 4],
    /// Influenced vertex indices (`0..vertices.len()`).
    pub vert_ids: Vec<u32>,
    /// Linear blend weights corresponding to `vert_ids`.
    pub vert_weights: Vec<f64>,
}

/// Immutable pure-visual Linear Blend Skinning asset (`<skin>` or binary `.skn`, `Q4`).
#[derive(Clone, Debug, PartialEq)]
pub struct SkinAsset {
    /// Skin asset name.
    pub name: String,
    /// Optional `<asset><material>` name.
    pub material: Option<String>,
    /// Display RGBA color.
    pub rgba: [f64; 4],
    /// Outward surface normal inflation offset `[m]` (`skin_inflate`).
    pub inflate: f64,
    /// Visual group index.
    pub group: i32,
    /// Bind-pose vertex positions `[m]`.
    pub vertices: Vec<[f64; 3]>,
    /// Optional per-vertex UV texture coordinates.
    pub texcoords: Vec<[f64; 2]>,
    /// Triangle face connectivity over `vertices`.
    pub faces: Vec<[u32; 3]>,
    /// Bone bindings driving linear blend skinning.
    pub bones: Vec<SkinBone>,
}

#[inline]
fn normalize_quat_wxyz(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / det::sqrt(n2);
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn quat_rotate_vec3(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

#[inline]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

impl SkinAsset {
    /// Build a validated [`SkinAsset`] from a parsed inline [`MjcfSkin`].
    ///
    /// # Errors
    /// Refuses malformed vertex/face counts, out-of-range vertex references, or mismatched bone weights.
    pub fn from_mjcf_skin(skin: &MjcfSkin) -> Result<Self, IoError> {
        if skin.vertex.is_empty() || skin.vertex.len() % 3 != 0 {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "skin {:?} requires non-empty vertex array with length divisible by 3 (got {})",
                    skin.name,
                    skin.vertex.len()
                ),
            });
        }
        if skin.face.is_empty() || skin.face.len() % 3 != 0 {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "skin {:?} requires non-empty face array with length divisible by 3 (got {})",
                    skin.name,
                    skin.face.len()
                ),
            });
        }
        if skin.bones.is_empty() {
            return Err(IoError::Malformed {
                at: 0,
                what: format!("skin {:?} requires at least one bone", skin.name),
            });
        }
        let nvert = skin.vertex.len() / 3;
        let vertices: Vec<[f64; 3]> = skin
            .vertex
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        if !skin.texcoord.is_empty() && skin.texcoord.len() != nvert * 2 {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "skin {:?} texcoord length {} must be 0 or 2*nvert ({})",
                    skin.name,
                    skin.texcoord.len(),
                    nvert * 2
                ),
            });
        }
        let texcoords: Vec<[f64; 2]> = skin
            .texcoord
            .chunks_exact(2)
            .map(|c| [c[0], c[1]])
            .collect();
        let mut faces = Vec::with_capacity(skin.face.len() / 3);
        for (fi, tri) in skin.face.chunks_exact(3).enumerate() {
            for &idx in tri {
                if (idx as usize) >= nvert {
                    return Err(IoError::Malformed {
                        at: fi,
                        what: format!(
                            "skin {:?} face vertex index {idx} out of range 0..{nvert}",
                            skin.name
                        ),
                    });
                }
            }
            faces.push([tri[0], tri[1], tri[2]]);
        }
        let mut bones = Vec::with_capacity(skin.bones.len());
        for (bi, b) in skin.bones.iter().enumerate() {
            if b.vertid.len() != b.vertweight.len() || b.vertid.is_empty() {
                return Err(IoError::Malformed {
                    at: bi,
                    what: format!(
                        "skin {:?} bone {:?} has mismatched or empty vertid/vertweight",
                        skin.name, b.body
                    ),
                });
            }
            for &vid in &b.vertid {
                if (vid as usize) >= nvert {
                    return Err(IoError::Malformed {
                        at: bi,
                        what: format!(
                            "skin {:?} bone {:?} vertex index {vid} out of range",
                            skin.name, b.body
                        ),
                    });
                }
            }
            bones.push(SkinBone {
                body_name: b.body.clone(),
                bind_pos: b.bindpos,
                bind_quat: normalize_quat_wxyz(b.bindquat),
                vert_ids: b.vertid.clone(),
                vert_weights: b.vertweight.clone(),
            });
        }
        Ok(Self {
            name: skin.name.clone(),
            material: skin.material.clone(),
            rgba: skin.rgba,
            inflate: skin.inflate,
            group: skin.group,
            vertices,
            texcoords,
            faces,
            bones,
        })
    }

    /// Zero-allocation Linear Blend Skinning (LBS) + smooth area-weighted vertex normal
    /// computation + optional outward `inflate` offset (`Q4`).
    ///
    /// `bone_world_poses` must align 1:1 with `self.bones` (`(pos_m, quat_wxyz)`).
    /// `out_verts` and `out_normals` must both have length `self.vertices.len()`.
    ///
    /// # Errors
    /// Refuses slice length mismatches or non-finite bone poses.
    pub fn evaluate_skin_into(
        &self,
        bone_world_poses: &[([f64; 3], [f64; 4])],
        out_verts: &mut [[f64; 3]],
        out_normals: &mut [[f64; 3]],
    ) -> Result<(), IoError> {
        if bone_world_poses.len() != self.bones.len() {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "expected {} bone poses for skin {:?}, got {}",
                    self.bones.len(),
                    self.name,
                    bone_world_poses.len()
                ),
            });
        }
        let nvert = self.vertices.len();
        if out_verts.len() != nvert || out_normals.len() != nvert {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "skin {:?} output buffers must have length {nvert} (got verts={}, normals={})",
                    self.name,
                    out_verts.len(),
                    out_normals.len()
                ),
            });
        }
        out_verts.fill([0.0_f64; 3]);
        out_normals.fill([0.0_f64; 3]);

        // Pass 1: Linear Blend Skinning over every bone (zero heap allocations).
        for (bone, &(live_pos, live_quat_raw)) in self.bones.iter().zip(bone_world_poses.iter()) {
            if !live_pos.iter().all(|v| v.is_finite()) || !live_quat_raw.iter().all(|v| v.is_finite()) {
                return Err(IoError::Malformed {
                    at: 0,
                    what: format!("non-finite bone pose for skin {:?} bone {:?}", self.name, bone.body_name),
                });
            }
            let live_q = normalize_quat_wxyz(live_quat_raw);
            let bind_q_inv = quat_conj(normalize_quat_wxyz(bone.bind_quat));
            let delta_q = quat_mul(live_q, bind_q_inv);
            let rot_bind_pos = quat_rotate_vec3(delta_q, bone.bind_pos);
            let delta_t = [
                live_pos[0] - rot_bind_pos[0],
                live_pos[1] - rot_bind_pos[1],
                live_pos[2] - rot_bind_pos[2],
            ];
            for (&vid_u32, &w) in bone.vert_ids.iter().zip(bone.vert_weights.iter()) {
                let vid = vid_u32 as usize;
                let v0 = self.vertices[vid];
                let rv = quat_rotate_vec3(delta_q, v0);
                out_verts[vid][0] += w * (rv[0] + delta_t[0]);
                out_verts[vid][1] += w * (rv[1] + delta_t[1]);
                out_verts[vid][2] += w * (rv[2] + delta_t[2]);
            }
        }

        // Pass 2: Smooth area-weighted outward vertex normals.
        for &[ia, ib, ic] in &self.faces {
            let a = out_verts[ia as usize];
            let b = out_verts[ib as usize];
            let c = out_verts[ic as usize];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            for idx in [ia as usize, ib as usize, ic as usize] {
                out_normals[idx][0] += n[0];
                out_normals[idx][1] += n[1];
                out_normals[idx][2] += n[2];
            }
        }
        for (v, n) in out_verts.iter_mut().zip(out_normals.iter_mut()) {
            let len = det::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if len > 1.0e-15 {
                let inv = 1.0 / len;
                n[0] *= inv;
                n[1] *= inv;
                n[2] *= inv;
                if self.inflate != 0.0 {
                    v[0] += self.inflate * n[0];
                    v[1] += self.inflate * n[1];
                    v[2] += self.inflate * n[2];
                }
            } else {
                *n = [0.0, 0.0, 1.0];
            }
        }
        Ok(())
    }
}

struct SknCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SknCursor<'a> {
    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], IoError> {
        let end = self.pos.checked_add(len).ok_or_else(|| IoError::Malformed {
            at: self.pos,
            what: "SKN cursor overflow".to_string(),
        })?;
        if end > self.data.len() {
            return Err(IoError::Malformed {
                at: self.pos,
                what: format!(
                    "unexpected EOF in binary SKN file (needed {len} bytes, {} remaining)",
                    self.data.len() - self.pos
                ),
            });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_i32(&mut self) -> Result<i32, IoError> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f64, IoError> {
        let b = self.read_exact(4)?;
        let v = f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if !v.is_finite() {
            return Err(IoError::Malformed {
                at: self.pos.saturating_sub(4),
                what: "non-finite float32 value in binary SKN file".to_string(),
            });
        }
        Ok(v)
    }
}

/// Parse a MuJoCo binary `.skn` byte buffer using default [`SkinLimits`] (`Q4`).
pub fn parse_skn_bytes(name: &str, bytes: &[u8]) -> Result<SkinAsset, IoError> {
    parse_skn_bytes_with_limits(name, bytes, &SkinLimits::default())
}

/// Parse a MuJoCo binary `.skn` byte buffer with explicit [`SkinLimits`] (`Q4`).
pub fn parse_skn_bytes_with_limits(
    name: &str,
    bytes: &[u8],
    limits: &SkinLimits,
) -> Result<SkinAsset, IoError> {
    if bytes.len() > limits.max_bytes {
        return Err(IoError::ResourceBound {
            what: format!("SKN size {} exceeds limit {}", bytes.len(), limits.max_bytes),
        });
    }
    if bytes.len() < 16 {
        return Err(IoError::Malformed {
            at: 0,
            what: "missing 16-byte header in binary SKN file".to_string(),
        });
    }
    let mut cur = SknCursor { data: bytes, pos: 0 };
    let nvert_i = cur.read_i32()?;
    let ntex_i = cur.read_i32()?;
    let nface_i = cur.read_i32()?;
    let nbone_i = cur.read_i32()?;
    if nvert_i <= 0 || ntex_i < 0 || nface_i <= 0 || nbone_i <= 0 {
        return Err(IoError::Malformed {
            at: 0,
            what: format!(
                "invalid SKN header counts (nvert={nvert_i}, ntexcoord={ntex_i}, nface={nface_i}, nbone={nbone_i})"
            ),
        });
    }
    let nvert = nvert_i as usize;
    let ntex = ntex_i as usize;
    let nface = nface_i as usize;
    let nbone = nbone_i as usize;
    if nvert > limits.max_vertices || nface > limits.max_faces || nbone > limits.max_bones {
        return Err(IoError::ResourceBound {
            what: format!(
                "SKN counts (nvert={nvert}, nface={nface}, nbone={nbone}) exceed limits"
            ),
        });
    }
    if ntex != 0 && ntex != nvert {
        return Err(IoError::Malformed {
            at: 4,
            what: format!("SKN ntexcoord ({ntex}) must be 0 or equal to nvert ({nvert})"),
        });
    }

    let mut vertices = Vec::with_capacity(nvert);
    for _ in 0..nvert {
        vertices.push([cur.read_f32()?, cur.read_f32()?, cur.read_f32()?]);
    }
    let mut texcoords = Vec::with_capacity(ntex);
    for _ in 0..ntex {
        texcoords.push([cur.read_f32()?, cur.read_f32()?]);
    }
    let mut faces = Vec::with_capacity(nface);
    for fi in 0..nface {
        let a = cur.read_i32()?;
        let b = cur.read_i32()?;
        let c = cur.read_i32()?;
        for idx in [a, b, c] {
            if idx < 0 || (idx as usize) >= nvert {
                return Err(IoError::Malformed {
                    at: fi,
                    what: format!("SKN face vertex index {idx} out of range 0..{nvert}"),
                });
            }
        }
        faces.push([a as u32, b as u32, c as u32]);
    }
    let mut bones = Vec::with_capacity(nbone);
    for bi in 0..nbone {
        let raw_name = cur.read_exact(40)?;
        let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(raw_name.len());
        let body_name = core::str::from_utf8(&raw_name[..nul])
            .map_err(|_| IoError::Malformed {
                at: cur.pos.saturating_sub(40),
                what: format!("non-UTF-8 bone name at bone {bi}"),
            })?
            .to_string();
        let bind_pos = [cur.read_f32()?, cur.read_f32()?, cur.read_f32()?];
        let bind_quat = normalize_quat_wxyz([
            cur.read_f32()?,
            cur.read_f32()?,
            cur.read_f32()?,
            cur.read_f32()?,
        ]);
        let vcount_i = cur.read_i32()?;
        if vcount_i <= 0 || (vcount_i as usize) > nvert {
            return Err(IoError::Malformed {
                at: cur.pos.saturating_sub(4),
                what: format!("invalid SKN bone {bi} vertex count {vcount_i}"),
            });
        }
        let vcount = vcount_i as usize;
        let mut vert_ids = Vec::with_capacity(vcount);
        for _ in 0..vcount {
            let vid = cur.read_i32()?;
            if vid < 0 || (vid as usize) >= nvert {
                return Err(IoError::Malformed {
                    at: cur.pos.saturating_sub(4),
                    what: format!("SKN bone {bi} vertex id {vid} out of range 0..{nvert}"),
                });
            }
            vert_ids.push(vid as u32);
        }
        let mut vert_weights = Vec::with_capacity(vcount);
        for _ in 0..vcount {
            vert_weights.push(cur.read_f32()?);
        }
        bones.push(SkinBone {
            body_name,
            bind_pos,
            bind_quat,
            vert_ids,
            vert_weights,
        });
    }

    Ok(SkinAsset {
        name: name.to_string(),
        material: None,
        rgba: [0.5, 0.5, 0.5, 1.0],
        inflate: 0.0,
        group: 0,
        vertices,
        texcoords,
        faces,
        bones,
    })
}

/// Serialize a [`SkinAsset`] to canonical MuJoCo binary `.skn` format (`Q4`).
#[must_use]
pub fn write_skn_bytes(skin: &SkinAsset) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(skin.vertices.len() as i32).to_le_bytes());
    out.extend_from_slice(&(skin.texcoords.len() as i32).to_le_bytes());
    out.extend_from_slice(&(skin.faces.len() as i32).to_le_bytes());
    out.extend_from_slice(&(skin.bones.len() as i32).to_le_bytes());
    for v in &skin.vertices {
        for c in v {
            out.extend_from_slice(&(*c as f32).to_le_bytes());
        }
    }
    for uv in &skin.texcoords {
        for c in uv {
            out.extend_from_slice(&(*c as f32).to_le_bytes());
        }
    }
    for f in &skin.faces {
        for idx in f {
            out.extend_from_slice(&(*idx as i32).to_le_bytes());
        }
    }
    for b in &skin.bones {
        let mut name_buf = [0u8; 40];
        let src = b.body_name.as_bytes();
        let copy_len = src.len().min(39);
        name_buf[..copy_len].copy_from_slice(&src[..copy_len]);
        out.extend_from_slice(&name_buf);
        for c in &b.bind_pos {
            out.extend_from_slice(&(*c as f32).to_le_bytes());
        }
        for c in &b.bind_quat {
            out.extend_from_slice(&(*c as f32).to_le_bytes());
        }
        out.extend_from_slice(&(b.vert_ids.len() as i32).to_le_bytes());
        for &vid in &b.vert_ids {
            out.extend_from_slice(&(vid as i32).to_le_bytes());
        }
        for &w in &b.vert_weights {
            out.extend_from_slice(&(w as f32).to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_skin_binary_skn_roundtrip_se3_identity_and_inflate() {
        // Closed outward-oriented cube skin bound across 2 bones with weights summing to 1.
        let verts = vec![
            [-0.1, -0.1, -0.1],
            [0.1, -0.1, -0.1],
            [0.1, 0.1, -0.1],
            [-0.1, 0.1, -0.1],
            [-0.1, -0.1, 0.1],
            [0.1, -0.1, 0.1],
            [0.1, 0.1, 0.1],
            [-0.1, 0.1, 0.1],
        ];
        let faces = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ];
        let skin = SkinAsset {
            name: "hand_glove".to_string(),
            material: None,
            rgba: [0.8, 0.7, 0.6, 1.0],
            inflate: 0.0,
            group: 0,
            vertices: verts.clone(),
            texcoords: vec![[0.0, 0.0]; 8],
            faces,
            bones: vec![
                SkinBone {
                    body_name: "palm".to_string(),
                    bind_pos: [0.0, 0.0, -0.1],
                    bind_quat: [1.0, 0.0, 0.0, 0.0],
                    vert_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
                    vert_weights: vec![1.0, 1.0, 1.0, 1.0, 0.4, 0.4, 0.4, 0.4],
                },
                SkinBone {
                    body_name: "finger".to_string(),
                    bind_pos: [0.0, 0.0, 0.1],
                    bind_quat: [1.0, 0.0, 0.0, 0.0],
                    vert_ids: vec![4, 5, 6, 7],
                    vert_weights: vec![0.6, 0.6, 0.6, 0.6],
                },
            ],
        };

        // 1. Binary `.skn` round-trip parity & truncation refusal!
        let bytes = write_skn_bytes(&skin);
        let parsed = parse_skn_bytes("hand_glove", &bytes).expect("parse skn");
        assert_eq!(parsed.vertices.len(), 8);
        assert_eq!(parsed.faces, skin.faces);
        assert_eq!(parsed.bones.len(), 2);
        assert_eq!(parsed.bones[0].body_name, "palm");
        assert_eq!(parsed.bones[1].body_name, "finger");
        assert!(parse_skn_bytes("trunc", &bytes[..bytes.len() - 8]).is_err());

        // 2. Rigid SE(3) motion identity: apply identical rotation + translation to BOTH bones
        //    => every skinned vertex transforms by exact SE(3) to < 1e-13!
        let th = 0.73_f64;
        let q_rig = normalize_quat_wxyz([
            (0.5 * th).cos(),
            0.3 * (0.5 * th).sin(),
            -0.5 * (0.5 * th).sin(),
            0.8 * (0.5 * th).sin(),
        ]);
        let t_rig = [0.45, -0.25, 1.10];
        let pose_palm = (
            {
                let r = quat_rotate_vec3(q_rig, skin.bones[0].bind_pos);
                [r[0] + t_rig[0], r[1] + t_rig[1], r[2] + t_rig[2]]
            },
            q_rig,
        );
        let pose_finger = (
            {
                let r = quat_rotate_vec3(q_rig, skin.bones[1].bind_pos);
                [r[0] + t_rig[0], r[1] + t_rig[1], r[2] + t_rig[2]]
            },
            q_rig,
        );
        let mut out_v = vec![[0.0; 3]; 8];
        let mut out_n = vec![[0.0; 3]; 8];
        skin.evaluate_skin_into(&[pose_palm, pose_finger], &mut out_v, &mut out_n)
            .expect("eval lbs");
        for (i, &v0) in verts.iter().enumerate() {
            let rv = quat_rotate_vec3(q_rig, v0);
            let exp = [rv[0] + t_rig[0], rv[1] + t_rig[1], rv[2] + t_rig[2]];
            for k in 0..3 {
                assert!(
                    (out_v[i][k] - exp[k]).abs() < 1.0e-13,
                    "rigid SE(3) identity drift on vert[{i}][{k}]"
                );
            }
        }

        // 3. Outward normal inflation (`inflate = 0.01`): every cube corner expands outward by 1 cm!
        let mut inflated = skin.clone();
        inflated.inflate = 0.01;
        let mut out_vi = vec![[0.0; 3]; 8];
        let mut out_ni = vec![[0.0; 3]; 8];
        let bind_poses = [
            (skin.bones[0].bind_pos, skin.bones[0].bind_quat),
            (skin.bones[1].bind_pos, skin.bones[1].bind_quat),
        ];
        inflated
            .evaluate_skin_into(&bind_poses, &mut out_vi, &mut out_ni)
            .expect("eval inflate");
        for (i, ((&v0, &vi), &ni)) in verts.iter().zip(out_vi.iter()).zip(out_ni.iter()).enumerate()
        {
            let dx = vi[0] - v0[0];
            let dy = vi[1] - v0[1];
            let dz = vi[2] - v0[2];
            let disp = det::sqrt(dx * dx + dy * dy + dz * dz);
            let nlen = det::sqrt(ni[0] * ni[0] + ni[1] * ni[1] + ni[2] * ni[2]);
            let outward = v0[0] * ni[0] + v0[1] * ni[1] + v0[2] * ni[2];
            assert!((nlen - 1.0).abs() < 1.0e-12, "normal {i} not unit: {nlen}");
            assert!(outward > 0.0, "normal {i} not outward: dot={outward}");
            assert!(
                (disp - 0.01).abs() < 1.0e-12,
                "inflated corner {i} displacement {disp} != 0.01"
            );
            for k in 0..3 {
                assert!(
                    (vi[k] - (v0[k] + 0.01 * ni[k])).abs() < 1.0e-13,
                    "inflated corner {i}[{k}] must equal v0 + inflate * n"
                );
            }
        }
    }
}
