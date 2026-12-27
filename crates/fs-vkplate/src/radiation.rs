//! Exterior air loading of a drum head's motion beyond its compact volume model,
//! from a baked, dimensionless modal radiation table (bead .370, ruling 6310).
//!
//! The table holds `zhat_rs(ka) = Z_rs / (rho c a^2)` for clamped-membrane
//! shapes on a unit disk in an infinite rigid baffle, computed with
//! `fs_bem::modal_loading` by fs-bem's `examples/membrane_head_radiation.rs`. A head of
//! radius `a` in the current gas sees `Z_rs(omega) = rho c a^2 zhat_rs(omega a / c)`,
//! so density and sound speed always come from the instrument's gas. The
//! volume (`m = 0`) motion keeps the kit builder's compact monopole, piston
//! air mass and cavity. By default only `m >= 1` families load the head, and
//! the baked `m = 0` family only states that compact model's error in the
//! receipt. A head whose own losses are modelled (a film law on its bending
//! operator, `Body::attach_film_maxwell`, or a viscous face layer) extends the
//! load to every shape its grid resolves (`ModalAirLoad::new_with_losses`), so
//! that the air mass and the viscous layer reach every resolved mode; its
//! volume shapes `(0,n)`, `n >= 2`, then take the baked load less the compact
//! model's share, and `(0,1)` stays compact. Shapes too short for the table
//! radiate by [`wall_resistance`], the same quantity in closed form. The film's
//! loss is never in this load: the film law is the plate's own.
//!
//! A second table ([`CLOSED_ROUTE`], same format, from
//! `examples/revolved_head_radiation.rs`) is for a head that closes one end of a
//! rigid cylinder in free space. Sound passes round the rim there, so a shape
//! whose waves are longer than the head radiates 0.6 to 0.8 of what it does in
//! the baffle (the volume shapes half) and rings that much longer. [`Surround`]
//! names which of the two a table describes.
//!
//! The time-domain load is narrowband. Each retained mode gets the diagonal
//! resistance `Re Z_rr` and air mass `-Im Z_rr / omega` at its own loaded
//! frequency, found by fixed-point iteration on the head's Rayleigh-quotient
//! stiffness and mass. The neglected coupling between modes of one family is
//! bounded to first order and reported, never silently dropped.
//! Air inertia and resistance share the implicit low-rank solve. The resistance
//! acts on centred velocity, so its work is nonnegative and its discretization
//! does not introduce the first-order frequency bias of a backward velocity.
//!
//! Only arithmetic, `sqrt` and `fs_math::det`'s deterministic `ln`/`exp` are
//! used here (no platform libm), so native and WASM builds evaluate the same
//! shapes and loads.

use crate::GasState;
use crate::mirror_fold::MirrorFold;
use std::fmt::Write as _;

/// The shipped table, baked by fs-bem's `examples/membrane_head_radiation.rs`.
pub const SHIPPED_TABLE: &str = include_str!("../data/head-radiation-planar-baffled.tsv");
/// The head that closes one end of a free rigid cylinder 1.2 radii deep, baked by fs-bem's
/// `examples/revolved_head_radiation.rs`. It serves every drum-shaped body here, 0.4 to 1.6 radii deep.
pub const FREE_STANDING_TABLE: &str = include_str!("../data/head-radiation-closed-cylinder-1.2.tsv");

pub const TABLE_FORMAT: &str = "frankensim.vkplate-head-radiation.v1";
pub const ROUTE: &str = "planar-baffled-rayleigh";
pub const GEOMETRY: &str = "unit-disk-in-infinite-rigid-baffle";
/// The closed cylinder solved on its outline, one angular order at a time, by
/// fs-bem's `examples/revolved_head_radiation.rs`.
pub const CLOSED_ROUTE: &str = "closed-body-of-revolution";
pub const CLOSED_GEOMETRY: &str = "unit-disk-closing-rigid-cylinder";
/// Families `m >= 1` load the head; the `m = 0` family is baked only to state
/// the compact volume model's error (`R_compact / R_baffled`), never applied.
pub const MODE_SET: &str = "clamped-membrane-bessel";

#[path = "../../fs-math/src/special/disk_modes.rs"]
mod disk_modes;
pub use disk_modes::{ModeShape, bessel_j, bessel_zero};

/// What stands around the loaded disk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Surround {
    /// An infinite rigid wall in the disk's own plane.
    Baffle,
    /// A rigid closed cylinder behind the disk, in otherwise free gas.
    Cylinder { depth_radii: f64 },
}

/// A parsed table: family blocks of `zhat` at increasing `ka` samples.
#[derive(Clone, Debug)]
pub struct RadiationTable {
    modes: Vec<ModeShape>,
    ka: Vec<f64>,
    /// Per family `m`: the indices into `modes`, in table order.
    families: Vec<(usize, Vec<usize>)>,
    /// Per family: the first sample from which every diagonal resistance is
    /// above the bake's rounding floor (the multipole cancellation of a high
    /// `m` family at small `ka` leaves only roundoff below it).
    resolved_from: Vec<usize>,
    /// `[ka sample][family][r * size + s]` as baked: `(Re zhat, Im zhat)`.
    blocks: Vec<Vec<Vec<(f64, f64)>>>,
    pub identity: String,
    /// Largest measured interpolation error over all intervals and modes.
    pub interpolation_bound: f64,
    /// `[interval][mode]`, measured at parse from the bake's midpoints.
    interval_error: Vec<Vec<f64>>,
    pub discretization_bound: f64,
    pub content_hash: u64,
    pub surround: Surround,
}

/// One interpolated entry. `resistance` is `None` below the family's
/// resolved range, where only its bound `resistance_bound` (the value at the
/// first resolved sample; low-ka resistance increases with ka) is known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zhat {
    pub resistance: Option<f64>,
    pub resistance_bound: f64,
    pub reactance: f64,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
    })
}

impl RadiationTable {
    pub fn shipped() -> Result<RadiationTable, String> {
        RadiationTable::parse(SHIPPED_TABLE)
    }

    /// The table for a head on a body that stands free in the gas, or in an infinite wall.
    ///
    /// # Errors
    /// Refuses a damaged table.
    pub fn around(free_standing: bool) -> Result<RadiationTable, String> {
        RadiationTable::parse(if free_standing { FREE_STANDING_TABLE } else { SHIPPED_TABLE })
    }

    /// Parse and verify a table. It refuses another format, route, geometry
    /// or mode family; a mode whose zero differs from this crate's own shape;
    /// and an incomplete, nonfinite or unordered sample grid.
    pub fn parse(text: &str) -> Result<RadiationTable, String> {
        let refuse = |what: &str| format!("head radiation table: {what}");
        let mut lines = text.lines();
        if lines.next() != Some(TABLE_FORMAT) {
            return Err(refuse("not a frankensim.vkplate-head-radiation.v1 table"));
        }
        let (mut route, mut geometry, mut mode_set, mut identity) = (None, None, None, Vec::new());
        let mut depth = None;
        let mut discretization = None;
        let mut modes: Vec<ModeShape> = Vec::new();
        let mut ka: Vec<f64> = Vec::new();
        let mut entries: Vec<(usize, usize, usize, f64, f64)> = Vec::new();
        let mut resolved: Vec<(usize, usize)> = Vec::new();
        let mut probes: Vec<(usize, f64, f64, f64)> = Vec::new();
        let mut midpoints: Vec<(f64, usize, f64, f64)> = Vec::new();
        let number = |s: &str| s.parse::<f64>().map_err(|_| refuse("malformed number"));
        let index = |s: &str| s.parse::<usize>().map_err(|_| refuse("malformed index"));
        for line in lines {
            let cols: Vec<&str> = line.split('\t').collect();
            match cols[0] {
                "route" if cols.len() == 2 => route = Some(cols[1]),
                "geometry" if cols.len() >= 2 => {
                    geometry = Some(cols[1]);
                    depth = cols.get(2).and_then(|c| c.strip_prefix("depth ")).map(number).transpose()?;
                    identity.push(line.to_string());
                }
                "mode-set" if cols.len() >= 2 => {
                    mode_set = Some(cols[1]);
                    identity.push(line.to_string());
                }
                "declaration" | "note" => identity.push(line.to_string()),
                "discretization-bound" if cols.len() == 2 => {
                    discretization = Some(number(cols[1])?)
                }
                "probe" if cols.len() == 5 => {
                    probes.push((
                        index(cols[1])?,
                        number(cols[2])?,
                        number(cols[3])?,
                        number(cols[4])?,
                    ));
                }
                "zmid" if cols.len() == 5 => {
                    midpoints.push((
                        number(cols[1])?,
                        index(cols[2])?,
                        number(cols[3])?,
                        number(cols[4])?,
                    ));
                }
                "mode" if cols.len() == 4 => {
                    let (m, n, zero) = (index(cols[1])?, index(cols[2])?, number(cols[3])?);
                    if n == 0 || modes.iter().any(|s| s.m == m && s.n == n) {
                        return Err(refuse("modes start at n = 1 and are unique"));
                    }
                    let shape = ModeShape::new(m, n);
                    if (shape.zero - zero).abs() > 1e-9 * zero {
                        return Err(refuse(
                            "a mode's Bessel zero differs from this crate's shape",
                        ));
                    }
                    modes.push(shape);
                }
                "ka" if cols.len() == 2 => {
                    let value = number(cols[1])?;
                    if !(value.is_finite() && value > 0.0)
                        || ka.last().is_some_and(|&last| value <= last)
                    {
                        return Err(refuse("ka samples must be positive and increasing"));
                    }
                    ka.push(value);
                }
                "resistance-resolved-from" if cols.len() == 3 => {
                    resolved.push((index(cols[1])?, index(cols[2])?))
                }
                "z" if cols.len() == 6 => entries.push((
                    index(cols[1])?,
                    index(cols[2])?,
                    index(cols[3])?,
                    number(cols[4])?,
                    number(cols[5])?,
                )),
                _ => return Err(refuse("unknown or malformed row")),
            }
        }
        let surround = match (route, geometry, depth) {
            (Some(ROUTE), Some(GEOMETRY), None) => Some(Surround::Baffle),
            (Some(CLOSED_ROUTE), Some(CLOSED_GEOMETRY), Some(depth_radii))
                if depth_radii.is_finite() && depth_radii > 0.0 =>
            {
                Some(Surround::Cylinder { depth_radii })
            }
            _ => None,
        };
        let Some(surround) = surround.filter(|_| mode_set == Some(MODE_SET)) else {
            return Err(refuse(
                "route, geometry or mode set is not the one this crate applies",
            ));
        };
        let Some(discretization_bound) = discretization else {
            return Err(refuse("missing discretization bound"));
        };
        if modes.is_empty() || ka.len() < 2 {
            return Err(refuse("no modes or fewer than two ka samples"));
        }
        // The bake's own shape evaluations must be this crate's shapes.
        for (i, shape) in modes.iter().enumerate() {
            let checked: Vec<_> = probes.iter().filter(|p| p.0 == i).collect();
            if checked.is_empty() {
                return Err(refuse("a mode has no probe values"));
            }
            for &&(_, x, y, value) in &checked {
                if (shape.value(x, y, false) - value).abs() > 1e-12 * value.abs().max(1.0) {
                    return Err(refuse("a probe value differs from this crate's shape"));
                }
            }
        }
        if probes.iter().any(|p| p.0 >= modes.len()) || midpoints.is_empty() {
            return Err(refuse(
                "a probe names an undeclared mode, or no midpoint samples",
            ));
        }
        let mut families: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, shape) in modes.iter().enumerate() {
            match families.iter_mut().find(|(m, _)| *m == shape.m) {
                Some((_, members)) => members.push(i),
                None => families.push((shape.m, vec![i])),
            }
        }
        let mut blocks: Vec<Vec<Vec<Option<(f64, f64)>>>> = ka
            .iter()
            .map(|_| {
                families
                    .iter()
                    .map(|(_, f)| vec![None; f.len() * f.len()])
                    .collect()
            })
            .collect();
        for (sample, r, s, re, im) in entries {
            let (Some(shape_r), Some(shape_s)) = (modes.get(r), modes.get(s)) else {
                return Err(refuse("entry names an undeclared mode"));
            };
            if sample >= ka.len() || shape_r.m != shape_s.m || !re.is_finite() || !im.is_finite() {
                return Err(refuse(
                    "entry outside the sample grid, across families, or nonfinite",
                ));
            }
            let f = families
                .iter()
                .position(|(m, _)| *m == shape_r.m)
                .unwrap_or(0);
            let members = &families[f].1;
            let size = members.len();
            let (a, b) = (
                members.iter().position(|&i| i == r).unwrap_or(0),
                members.iter().position(|&i| i == s).unwrap_or(0),
            );
            for (x, y) in [(a, b), (b, a)] {
                if blocks[sample][f][x * size + y].is_some_and(|v| v != (re, im)) {
                    return Err(refuse("a family block is not symmetric"));
                }
                blocks[sample][f][x * size + y] = Some((re, im));
            }
        }
        let mut resolved_from = vec![usize::MAX; families.len()];
        for (m, first) in resolved {
            let Some(f) = families.iter().position(|(fm, _)| *fm == m) else {
                return Err(refuse("a resolution row names an undeclared family"));
            };
            if first >= ka.len() || resolved_from[f] != usize::MAX {
                return Err(refuse("a resolution row is outside the grid or repeated"));
            }
            resolved_from[f] = first;
        }
        if resolved_from.contains(&usize::MAX) {
            return Err(refuse(
                "every family needs its resistance-resolved-from row",
            ));
        }
        let blocks = blocks
            .into_iter()
            .map(|families| {
                families
                    .into_iter()
                    .map(|block| block.into_iter().collect::<Option<Vec<_>>>())
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| refuse("a family block is incomplete"))?;
        for (f, (_, members)) in families.iter().enumerate() {
            let size = members.len();
            for sample in &blocks[resolved_from[f]..] {
                if (0..size).any(|a| sample[f][a * size + a].0 <= 0.0) {
                    return Err(refuse("a resolved diagonal resistance is not positive"));
                }
            }
        }
        let mut table = RadiationTable {
            modes,
            ka,
            families,
            resolved_from,
            blocks,
            identity: identity.join(" | "),
            interpolation_bound: 0.0,
            interval_error: Vec::new(),
            discretization_bound,
            content_hash: fnv1a(text.as_bytes()),
            surround,
        };
        // This crate's interpolation rule against the bake at midpoints, per
        // interval and mode: resolved resistance relative to itself, reactance
        // relative to |Z| (it crosses zero where a shape turns supersonic).
        // Spans `zhat` refuses are not measured; they are never used.
        let intervals = table.ka.len() - 1;
        table.interval_error = vec![vec![f64::INFINITY; table.modes.len()]; intervals];
        for (k, r, re, im) in midpoints {
            if r >= table.modes.len() || !(re.is_finite() && im.is_finite()) {
                return Err(refuse("a midpoint sample is undeclared or nonfinite"));
            }
            let interval = table
                .interval(k)
                .ok_or_else(|| refuse("a midpoint lies outside the ka grid"))?;
            let Ok(z) = table.zhat(r, r, k) else { continue };
            let mut error = (z.reactance - im).abs() / re.hypot(im);
            if let Some(resistance) = z.resistance {
                error = error.max((resistance - re).abs() / re.abs());
            }
            table.interval_error[interval][r] = error;
        }
        table.interpolation_bound = table
            .interval_error
            .iter()
            .flatten()
            .filter(|e| e.is_finite())
            .fold(0.0, |a, &e| a.max(e));
        Ok(table)
    }

    /// The sample interval containing `ka`, if inside the grid.
    fn interval(&self, ka: f64) -> Option<usize> {
        let (lo, hi) = self.ka_range();
        (ka >= lo && ka <= hi).then(|| {
            self.ka
                .partition_point(|&x| x < ka)
                .clamp(1, self.ka.len() - 1)
                - 1
        })
    }

    /// The measured interpolation error of `mode`'s diagonal in the interval
    /// containing `ka` (infinite where unmeasured or outside the grid).
    pub fn interpolation_error(&self, mode: usize, ka: f64) -> f64 {
        self.interval(ka)
            .map_or(f64::INFINITY, |i| self.interval_error[i][mode])
    }

    pub fn modes(&self) -> &[ModeShape] {
        &self.modes
    }
    pub fn ka_range(&self) -> (f64, f64) {
        (self.ka[0], self.ka[self.ka.len() - 1])
    }

    /// `zhat_rs(ka)` for two modes of one family; zero across families.
    /// Between samples it is linear in `ln ka`: of `ln Re` and `ln(-Im)` on
    /// the diagonal (exact for the low-ka power laws), and of the entry
    /// normalized by the geometric mean of its two diagonals off it. Outside
    /// the sampled range it refuses; it never clamps or extrapolates.
    pub fn zhat(&self, r: usize, s: usize, ka: f64) -> Result<Zhat, String> {
        use fs_math::det::{exp, ln};
        let (lo, hi) = self.ka_range();
        if !(ka >= lo && ka <= hi) {
            return Err(format!(
                "head radiation: ka {ka} is outside the table's [{lo}, {hi}]"
            ));
        }
        let m = self.modes[r].m;
        if self.modes[s].m != m {
            return Ok(Zhat {
                resistance: Some(0.0),
                resistance_bound: 0.0,
                reactance: 0.0,
            });
        }
        let f = self
            .families
            .iter()
            .position(|(fm, _)| *fm == m)
            .unwrap_or(0);
        let members = &self.families[f].1;
        let size = members.len();
        let a = members.iter().position(|&i| i == r).unwrap_or(0);
        let b = members.iter().position(|&i| i == s).unwrap_or(0);
        let upper = self
            .ka
            .partition_point(|&x| x < ka)
            .clamp(1, self.ka.len() - 1);
        let t = (ln(ka) - ln(self.ka[upper - 1])) / (ln(self.ka[upper]) - ln(self.ka[upper - 1]));
        let at = |sample: usize, x: usize, y: usize| self.blocks[sample][f][x * size + y];
        let log_lerp = |v0: f64, v1: f64| exp(ln(v0) + t * (ln(v1) - ln(v0)));
        let diagonal = |x: usize| -> Result<(Option<f64>, f64, f64), String> {
            let (r0, r1) = (at(upper - 1, x, x), at(upper, x, x));
            if r0.1 >= 0.0 || r1.1 >= 0.0 {
                let shape = &self.modes[members[x]];
                return Err(format!(
                    "head radiation: the ({},{}) reactance is not mass-like near ka {ka} (a supersonic shape); refused",
                    shape.m, shape.n
                ));
            }
            let resolved = upper - 1 >= self.resolved_from[f];
            let resistance = resolved.then(|| log_lerp(r0.0, r1.0));
            let bound = at(self.resolved_from[f], x, x).0;
            Ok((resistance, bound, -log_lerp(-r0.1, -r1.1)))
        };
        let (ra, bound_a, xa) = diagonal(a)?;
        if a == b {
            return Ok(Zhat {
                resistance: ra,
                resistance_bound: bound_a,
                reactance: xa,
            });
        }
        let (rb, bound_b, xb) = diagonal(b)?;
        let normalized = |sample: usize, part: fn((f64, f64)) -> f64| {
            part(at(sample, a, b))
                / (part(at(sample, a, a)) * part(at(sample, b, b)))
                    .abs()
                    .sqrt()
        };
        let lerp = |part: fn((f64, f64)) -> f64| {
            let (c0, c1) = (normalized(upper - 1, part), normalized(upper, part));
            c0 + t * (c1 - c0)
        };
        let resistance = match (ra, rb) {
            (Some(ra), Some(rb)) => Some(lerp(|v| v.0) * (ra * rb).sqrt()),
            _ => None,
        };
        Ok(Zhat {
            resistance,
            resistance_bound: (bound_a * bound_b).sqrt(),
            reactance: lerp(|v| v.1) * (xa * xb).sqrt(),
        })
    }
}

/// One head's retained narrowband modal load, fixed for one gas and grid.
///
/// With area-weighted shapes `U = W Phi`, Gram `G = Phi' W Phi`, retained
/// resistances `R` and air masses `Ma` (diagonal), the generalized velocity
/// is `G^-1 U' v`, so the nodal damping is `U B U'` with `B = G^-1 R G^-1`
/// and the nodal added mass `U A U'` with `A = G^-1 Ma G^-1`. The centred
/// resistance and air inertia enter the same prepared factor through
/// `C = A / k^2 + B / (2 k)`; no additional dynamical states are needed.
#[derive(Clone, Debug)]
pub struct ModalAirLoad {
    /// Area-weighted shapes, one per retained mode and parity: `h^2 phi(node)`.
    pub(crate) cols: Vec<Vec<f64>>,
    gram: Vec<f64>,
    air: Vec<f64>,
    /// Diagonal modal resistance, including any admitted viscous face layer.
    /// Retained alongside `air` to prepare their joint Gram congruence directly.
    resistance: Vec<f64>,
    /// `B` and `A` (row-major, `cols.len()` square).
    pub(crate) damping: Vec<f64>,
    pub(crate) mass: Vec<f64>,
    /// The lowest and highest retained shapes' loaded frequencies [Hz].
    pub(crate) loaded_hz: (f64, f64),
    /// Woodbury data for the air mass and centred resistance at the prepared step.
    pub(crate) prepared: Option<Prepared>,
    /// Per-step buffers: nodal right-hand side and correction, projections.
    pub(crate) rhs: Vec<f64>,
    pub(crate) corr: Vec<f64>,
    pub(crate) p_wp: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) w2: Vec<f64>,
    za: Vec<f64>,
    zb: Vec<f64>,
    /// Scratch for `solve_body_response`: each node's `g D^-1`, the weights of the SAV gradient's projection.
    pub(crate) ga: Vec<f64>,
    /// The last step's projections, read by the next step in place of summing them again.
    kept: KeptProjections,
    /// Scratch for `load_rhs`: each shape's `za + zb`, the weights of the right-hand side's shape sum.
    zs: Vec<f64>,
    /// The rim's own motion as the shapes meet it, when the rim is free to move (`carried_frame`).
    rim: Option<Rim>,
    /// Shared worker threads for the shape passes, with the shapes laid out for them (`share_workers`).
    pub(crate) par: Option<Parallel>,
    /// The shapes folded onto a quarter of the grid (`fold_mirrors`), for passes on the stepping thread.
    pub(crate) fold: Option<MirrorFold>,
    /// One line per retained mode, then the summary and stated scope.
    pub receipt: Vec<String>,
    /// Largest first-order share of the dropped in-family coupling, relative
    /// to the retained resistance and to the retained air mass.
    pub dropped_loss_share: f64,
    pub dropped_mass_share: f64,
}

/// `U' w` from the last `load_rhs` and `U' wn` from the last `radiated`, each with the vector it projects.
/// The leapfrog's swap makes the next step's `wp` this step's `w` and its `w` this step's `wn`, so `load_rhs`
/// reads a projection here when its vector has the kept one's length and bits: `crate::dot` of the same
/// column and the same bits is the same sum. Any other vector is summed.
#[derive(Clone, Debug, Default)]
struct KeptProjections {
    w: Vec<f64>,
    p_w: Vec<f64>,
    wn: Vec<f64>,
    p_wn: Vec<f64>,
}

/// The surface moves by its own `w` and by what its rim carries it along, and the gas outside meets the sum. With
/// `s` a node's share in the rim's three motions `q`, the shapes meet `U' s q` on top of `U' w`.
#[derive(Clone, Debug)]
struct Rim {
    /// `U' s`, shape by shape.
    on: Vec<[f64; 3]>,
    /// This step's `-(A U' s q'' + B U' s q')`, one weight per shape for the right-hand side's shape sum.
    push: Vec<f64>,
    /// `U' s (qn - qp)`, for the heat.
    swept: Vec<f64>,
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A pool shared by the load's shape passes, and the shapes laid out for it: `rows`, shape by shape (each shape's
/// `nodes` values), and `columns`, node by node (each node's value in every shape, in shape order).
#[derive(Clone, Debug)]
pub(crate) struct Parallel {
    pool: std::sync::Arc<crate::pool::Pool>,
    rows: std::sync::Arc<[f64]>,
    columns: std::sync::Arc<[f64]>,
    nodes: usize,
}

/// `out[r] = crate::dot(&cols[r], x)` for each shape `r`; on the shared workers when there are any (each shape's dot
/// on one thread, so the same bits). A fold gives the same sums in another order (`mirror_fold`).
pub(crate) fn project(cols: &[Vec<f64>], par: Option<&Parallel>, fold: Option<&mut MirrorFold>, x: &[f64], out: &mut [f64]) {
    match (par, fold) {
        (Some(p), _) => p.pool.run(&p.rows, p.nodes, x, crate::pool::Kind::Dot, out),
        (None, Some(fold)) => fold.project(x, out),
        (None, None) => {
            for (o, col) in out.iter_mut().zip(cols) {
                *o = crate::dot(col, x);
            }
        }
    }
}

/// `out[r]` for each shape `r` is the `.sum()` of `cols[r][i] * x[i]` in ascending node, eight shapes at a time
/// (`ordered_sums`); on the shared workers when there are any.
pub(crate) fn project_in_order(cols: &[Vec<f64>], par: Option<&Parallel>, fold: Option<&mut MirrorFold>, x: &[f64], out: &mut [f64]) {
    match (par, fold) {
        (Some(p), _) => {
            let empty = crate::ordered_sums::empty_sum();
            p.pool.run(&p.rows, p.nodes, x, crate::pool::Kind::Ordered(empty), out);
        }
        (None, Some(fold)) => fold.project(x, out),
        (None, None) => crate::ordered_sums::sums_of_products(|r| cols[r].as_slice(), x, out),
    }
}

/// `out[i] = init + x[0] cols[0][i] + x[1] cols[1][i] + ...` for each node `i`, the terms added in ascending shape.
/// One thread runs the shapes over every node; the shared workers, when there are any, take whole nodes from the
/// node-by-node layout and add the same terms in the same order, so the same bits.
pub(crate) fn spread(cols: &[Vec<f64>], par: Option<&Parallel>, fold: Option<&mut MirrorFold>, init: f64, x: &[f64], out: &mut [f64]) {
    match (par, fold) {
        (Some(p), _) => p.pool.run(&p.columns, cols.len(), x, crate::pool::Kind::Ordered(init), out),
        (None, Some(fold)) => {
            out.fill(init);
            fold.add(x, out);
        }
        (None, None) => {
            out.fill(init);
            for (c, col) in x.iter().zip(cols) {
                for (o, u) in out.iter_mut().zip(col) {
                    *o += c * u;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Prepared {
    pub(crate) k: f64,
    /// Cholesky factor (lower, row-major) of `C^-1 + V' D^-1 V` over the
    /// columns `[u?, modal...]`, with
    /// `C^-1 = k^2 G (Ma + k R / 2)^-1 G` for the modal block and
    /// `1 / mu` for the volume column.
    pub(crate) chol: Vec<f64>,
    /// `L^-1 V'`, one row of columns per node: the columns in the basis in which the matrix above
    /// is the identity. A contact reads its nodes' rows and solves nothing for them.
    pub(crate) white: Vec<f64>,
    pub(crate) with_volume: bool,
    /// SAV Schur denominator for the current prediction's frozen gradient.
    /// When present, `ModalAirLoad::b` and `w2` hold `V'D^-1 g` and its
    /// solve through `chol`. `load_rhs` and `prepare` invalidate all three;
    /// contact/friction inverse queries within that prediction reuse them.
    pub(crate) sav_schur: Option<f64>,
}

/// Mode `(m, n, parity)` retained on a head, with its narrowband load.
struct Retained {
    shape: usize,
    sine: bool,
    stiffness: f64,
    mass: f64,
    omega: f64,
    ka: f64,
    resistance: f64,
    /// Below the table's resolved range: no resistance is applied, and the
    /// true one is under this bound.
    below_resolution: Option<f64>,
    air_mass: f64,
    iterations: usize,
    /// MAC against the family's Rayleigh-Ritz estimate of the FD mode.
    mac: f64,
    /// Stokes face-layer resistance at the loaded frequency.
    viscous_resistance: f64,
    /// `shape` indexes the table's modes; false: a shape beyond the table's
    /// set (evanescent air mass, radiation resistance in closed form).
    in_table: bool,
    /// A volume shape's share already on the compact net-volume model,
    /// `(R_c V^2, piston air mass V^2 / A^2)`, not in `resistance`/`air_mass`.
    compact: Option<(f64, f64)>,
    /// A table shape's evanescent air mass over its table air mass, minus 1.
    evanescent_check: Option<f64>,
}

fn cholesky(a: &mut [f64], n: usize) -> Result<(), String> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return Err("head radiation: the air-mass system is not positive definite".into());
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / d;
        }
        for i in 0..j {
            a[i * n + j] = 0.0;
        }
    }
    Ok(())
}

/// Solve `L y = b` in place.
pub(crate) fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..][..=i];
        b[i] = (b[i] - crate::dot(&row[..i], &b[..i])) / row[i];
    }
}

pub(crate) fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= l[i * n + k] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for k in i + 1..n {
            v -= l[k * n + i] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
}

fn invert_spd(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut l = a.to_vec();
    cholesky(&mut l, n)?;
    let mut inverse = vec![0.0; n * n];
    for j in 0..n {
        let mut e = vec![0.0; n];
        e[j] = 1.0;
        cholesky_solve(&l, n, &mut e);
        for i in 0..n {
            inverse[i * n + j] = e[i];
        }
    }
    Ok(inverse)
}

/// `Re Z / (rho c a^2)` of a clamped-membrane shape in an infinite rigid wall, one face, at `ka` below its
/// Bessel zero `j`: the power its waves longer than the air's carry away,
/// `2 pi ka^2 j^2 int_0^1 J_m(ka s)^2 / (j^2 - ka^2 s^2)^2 dx`, `s^2 = 1 - x^2`.
///
/// The film's own waves are too short to send sound off; what does is the end of the film at its rim. This is
/// the diagonal of the shipped table, whose 2902 resolved entries it meets within their discretization (1.9 %),
/// for shapes of any order. Beyond the table's set the waves are so short that a body behind the rim changes
/// little, so it also serves the head that stands free.
///
/// `None` at or above `j`, where the shape itself outruns the air.
#[must_use]
pub fn wall_resistance(shape: &ModeShape, ka: f64) -> Option<f64> {
    let j = shape.zero;
    if !(ka > 0.0 && ka < j) {
        return None;
    }
    // Simpson's rule; the integrand turns at most ka / pi times over the interval.
    let half = 16 + (2.0 * ka).ceil() as usize;
    let step = 0.5 / half as f64;
    let mut sum = 0.0;
    for i in 0..=2 * half {
        let x = i as f64 * step;
        let s2 = (1.0 - x * x).max(0.0);
        let gap = j * j - ka * ka * s2;
        let wave = bessel_j(shape.m, ka * s2.sqrt());
        let weight = if i == 0 || i == 2 * half { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * wave * wave / (gap * gap);
    }
    Some(2.0 * std::f64::consts::PI * ka * ka * j * j * sum * step / 3.0)
}

/// Shapes are retained when the grid resolves them: at least six nodes per
/// radial wavelength and per azimuthal wavelength at the rim. With spacing
/// `h` on a head of radius `a` that is `j_mn <= 2 pi a / (6 h)` and
/// `m <= 2 pi a / (6 h)`.
pub const NODES_PER_WAVELENGTH: f64 = 6.0;

/// A head whose own losses are modelled also carries, down to this many nodes per wavelength, the losses to the
/// air (no air mass) of those shapes which send out at least [`LOUD_SHAPE_DB_S`]. The grid lowers their
/// frequencies by up to a tenth, but without that they would ring on in the film alone.
pub const NODES_PER_RADIATING_WAVELENGTH: f64 = 4.0;

/// See [`NODES_PER_RADIATING_WAVELENGTH`]: the decay by radiation alone [dB/s] from which a shape counts.
pub const LOUD_SHAPE_DB_S: f64 = 1.0;

/// The loaded-frequency fixed point refuses beyond this many iterations.
pub const MAX_LOADED_ITERATIONS: usize = 100;

/// A shape whose MAC against its family's Rayleigh-Ritz FD mode is below
/// this carries a caveat in the receipt.
pub const LOW_MAC: f64 = 0.9;

/// Eigenpairs of a small symmetric matrix by cyclic Jacobi rotations
/// (columns of the returned row-major matrix are the eigenvectors).
fn jacobi_eigen(a: &mut [f64], n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum::<f64>()
            .sqrt();
        if off <= 1e-15 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    v
}

/// MAC of each trial shape against the FD head's own modes as estimated by
/// Rayleigh-Ritz on the family's trials and one Krylov step `M^-1 K phi`
/// (mass-orthonormalized; nearly dependent directions are dropped).
fn ritz_macs(
    phis: &[&Vec<f64>],
    kphis: &[&Vec<f64>],
    mass: &[f64],
    stiffness: &dyn Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let m_dot = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .zip(mass)
            .map(|((x, y), m)| x * y * m)
            .sum::<f64>()
    };
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let candidates = phis.iter().map(|p| (*p).clone()).chain(
        kphis
            .iter()
            .map(|kp| kp.iter().zip(mass).map(|(k, m)| k / m).collect()),
    );
    for mut v in candidates {
        let norm0 = m_dot(&v, &v).sqrt();
        for _ in 0..2 {
            for q in &basis {
                let c = m_dot(q, &v);
                for (x, y) in v.iter_mut().zip(q) {
                    *x -= c * y;
                }
            }
        }
        let norm = m_dot(&v, &v).sqrt();
        if norm > 1e-8 * norm0 {
            basis.push(v.iter().map(|x| x / norm).collect());
        }
    }
    let b = basis.len();
    let images: Vec<Vec<f64>> = basis.iter().map(|q| stiffness(q)).collect();
    let mut a = vec![0.0; b * b];
    for i in 0..b {
        for j in 0..b {
            a[i * b + j] =
                0.5 * (crate::dot(&basis[i], &images[j]) + crate::dot(&basis[j], &images[i]));
        }
    }
    let vectors = jacobi_eigen(&mut a, b);
    phis.iter()
        .map(|phi| {
            let coefficients: Vec<f64> = basis.iter().map(|q| m_dot(q, phi)).collect();
            let norm = m_dot(phi, phi);
            (0..b)
                .map(|k| {
                    let c: f64 = (0..b).map(|i| coefficients[i] * vectors[i * b + k]).sum();
                    c * c / norm
                })
                .fold(0.0, f64::max)
        })
        .collect()
}

impl ModalAirLoad {
    /// Inertia and resistance that belong to given shapes one by one: the force on the body is
    /// `-sum_j on_j (inertia_j d2/dt2 + resistance_j d/dt) (on_j' w)`. The inertias are positive, the resistances not
    /// negative. Nothing here radiates: it is the same implicit part of the step, without the gas.
    pub(crate) fn on_shapes(on: Vec<Vec<f64>>, inertia: Vec<f64>, resistance: Vec<f64>, loaded_hz: (f64, f64)) -> ModalAirLoad {
        let (n, nodes) = (on.len(), on.first().map_or(0, Vec::len));
        let diagonal = |v: &[f64]| {
            let mut out = vec![0.0; n * n];
            for (i, x) in v.iter().enumerate() { out[i * n + i] = *x; }
            out
        };
        ModalAirLoad {
            cols: on,
            // `prepare` reads `A^-1 = gram diag(1 / air) gram`; here `A` is diagonal in the shapes themselves.
            gram: diagonal(&vec![1.0; n]),
            damping: diagonal(&resistance),
            mass: diagonal(&inertia),
            air: inertia,
            resistance,
            loaded_hz,
            prepared: None,
            rhs: vec![0.0; nodes],
            corr: vec![0.0; nodes],
            p_wp: vec![0.0; n],
            y: vec![0.0; n + 1],
            b: vec![0.0; n + 1],
            w2: vec![0.0; n + 1],
            za: vec![0.0; n],
            zb: vec![0.0; n],
            ga: Vec::with_capacity(nodes),
            kept: KeptProjections::default(),
            zs: Vec::new(),
            rim: None,
            par: None,
            fold: None,
            receipt: vec![],
            dropped_loss_share: 0.0,
            dropped_mass_share: 0.0,
        }
    }


    /// Build the load of a clamped full circular head of `radius` whose nodes
    /// are `xy` (centred) with spacing `h`, nodal `mass` and linear
    /// `stiffness(v) -> K v`, in `gas`. Every `m >= 1` table mode the grid
    /// resolves is retained in both parities; the rest are named in the
    /// receipt as upper bounds. `compact_volume_resistance` is the volume
    /// model's resistance on net volume velocity [Pa s/m^3], compared with
    /// the baked `m = 0` self-resistance for the receipt only.
    pub fn new(
        table: &RadiationTable,
        radius: f64,
        h: f64,
        xy: &[[f64; 2]],
        mass: &[f64],
        stiffness: &dyn Fn(&[f64]) -> Vec<f64>,
        gas: &GasState,
        compact_volume_resistance: Option<f64>,
    ) -> Result<ModalAirLoad, String> {
        Self::new_with_losses(
            table,
            radius,
            h,
            xy,
            mass,
            stiffness,
            gas,
            compact_volume_resistance,
            None,
            None,
        )
    }

    /// The general constructor, with an optional Stokes face layer
    /// `(areal density, coincidence frequency)`.
    ///
    /// `extend` (the piston air mass over the head's area squared [kg/m^4],
    /// 0 without one) retains every shape the grid resolves, not only the
    /// table's `m >= 1` set, so that the air mass and the viscous layer reach
    /// every resolved mode (the caller extends when the head's own loss is
    /// modelled: a film law on its bending operator, or the viscous layer).
    /// A volume shape `(0,n)`, `n >= 2`, takes the table's
    /// baffled load less what the compact net-volume model already gives it
    /// (`compact_volume_resistance` and the piston, times its volume
    /// squared); `(0,1)` stays on the compact model alone. A shape beyond the
    /// table's set takes the air mass of its untruncated evanescent field,
    /// `rho A / sqrt(k_s^2 - k^2)` (A its area integral of phi^2, k_s its
    /// Bessel zero over the radius), and the radiation resistance of
    /// [`wall_resistance`]; on fewer than six nodes per wavelength, that
    /// resistance alone ([`NODES_PER_RADIATING_WAVELENGTH`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_losses(
        table: &RadiationTable,
        radius: f64,
        h: f64,
        xy: &[[f64; 2]],
        mass: &[f64],
        stiffness: &dyn Fn(&[f64]) -> Vec<f64>,
        gas: &GasState,
        compact_volume_resistance: Option<f64>,
        viscous: Option<(f64, f64)>,
        extend: Option<f64>,
    ) -> Result<ModalAirLoad, String> {
        if let Some((areal_density, coincidence_hz)) = viscous
            && !(areal_density.is_finite() && areal_density > 0.0 && coincidence_hz.is_finite() && coincidence_hz > 0.0)
        {
            return Err("head viscous layer needs positive areal density and coincidence frequency".into());
        }
        if !(radius > 0.0 && h > 0.0 && radius.is_finite() && h.is_finite())
            || xy.len() != mass.len()
        {
            return Err("head radiation: invalid head geometry".into());
        }
        let (rho, c) = (gas.density, gas.sound_speed);
        let scale = rho * c * radius * radius;
        let limit = 2.0 * std::f64::consts::PI * radius / (NODES_PER_WAVELENGTH * h);
        let h2 = h * h;
        let sample = |shape: &ModeShape, sine: bool| -> Vec<f64> {
            xy.iter()
                .map(|p| shape.value(p[0] / radius, p[1] / radius, sine))
                .collect()
        };
        let quotient = |phi: &[f64], k_phi: &[f64]| -> (f64, f64) {
            (
                phi.iter().zip(k_phi).map(|(a, b)| a * b).sum(),
                phi.iter().zip(mass).map(|(a, m)| a * a * m).sum(),
            )
        };
        let mut retained: Vec<Retained> = Vec::new();
        let (mut phis, mut kphis): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
        let mut dropped = Vec::new();
        // In-vacuo frequency [Hz] and label of every shape the table refused.
        let mut refused_shapes: Vec<(f64, String)> = Vec::new();
        let mut volume_lines = Vec::new();
        // The table's shapes, then (extended) every shape the grid resolves
        // that the table's set lacks.
        let tabulated = table.modes().len();
        let mut shapes: Vec<ModeShape> = table.modes().to_vec();
        // Down to this order a shape may still be carried for its radiation alone.
        let reach = if extend.is_some() { limit * NODES_PER_WAVELENGTH / NODES_PER_RADIATING_WAVELENGTH } else { limit };
        if extend.is_some() {
            for m in 0..=(reach as usize) {
                for n in 1.. {
                    if table.modes().iter().any(|s| s.m == m && s.n == n) {
                        continue;
                    }
                    let shape = ModeShape::new(m, n);
                    if shape.zero > reach {
                        break;
                    }
                    shapes.push(shape);
                }
            }
        }
        let (compact_r, piston) = (compact_volume_resistance.unwrap_or(0.0), extend.unwrap_or(0.0));
        for (index, shape) in shapes.iter().enumerate() {
            let in_table = index < tabulated;
            let label = format!("({},{})", shape.m, shape.n);
            let unresolved = shape.zero > limit || shape.m as f64 > limit;
            let radiation_only = unresolved && shape.zero <= reach && {
                let phi = sample(shape, false);
                let (stiff, modal_mass) = quotient(&phi, &stiffness(&phi));
                wall_resistance(shape, (stiff / modal_mass).sqrt() * radius / c)
                    .is_some_and(|z| 10.0 / std::f64::consts::LN_10 * scale * z / modal_mass >= LOUD_SHAPE_DB_S)
            };
            let unresolved = unresolved && !radiation_only;
            if unresolved && shape.m == 0 {
                volume_lines.push(format!(
                    "volume shape {label}: not resolved by this grid, no comparison"
                ));
                continue;
            }
            // The receipt's main claim is the (1,1) shape's load: without it
            // the drum refuses whole.
            if unresolved && shape.m == 1 && shape.n == 1 {
                return Err(format!(
                    "head radiation: this grid cannot resolve the (1,1) shape (j_mn {:.3} > {limit:.3}); the drum refuses",
                    shape.zero
                ));
            }
            if unresolved {
                dropped.push(format!(
                    "{label} dropped: j_mn = {:.3} exceeds the grid's {limit:.3}; NO exterior load (no radiation loss, no air mass), so its T60 is an upper bound, not a computed decay",
                    shape.zero
                ));
                continue;
            }
            if shape.m == 0 && in_table {
                // The compact route's error at this ka: a diagnostic, and
                // (extended) the share subtracted from the shape's own load.
                let applied = extend.is_some() && shape.n >= 2;
                let phi = sample(shape, false);
                let (stiff, modal_mass) = quotient(&phi, &stiffness(&phi));
                let omega = (stiff / modal_mass).sqrt();
                let ka = omega * radius / c;
                let volume: f64 = phi.iter().sum::<f64>() * h2;
                let baffled = table
                    .zhat(index, index, ka)
                    .map(|z| (z.resistance.map(|r| scale * r), scale * z.resistance_bound));
                let line = match (compact_volume_resistance, baffled) {
                    (Some(compact), Ok((Some(r), _))) => format!(
                        "{label}: ka {ka:.4} in vacuo; R_compact / R_baffled = {:.3} (compact: the kit's net-volume resistance times this shape's volume squared; baffled: Re Z at this frequency); diagnostic, not applied",
                        compact * volume * volume / r
                    ),
                    (Some(compact), Ok((None, bound))) => format!(
                        "{label}: ka {ka:.4} in vacuo; R_baffled below the table's resolution (< {bound:.3e} kg/s), R_compact {:.3e} kg/s; diagnostic, not applied",
                        compact * volume * volume
                    ),
                    (_, Err(e)) => format!("{label}: no baffled comparison ({e})"),
                    (None, _) => format!(
                        "{label}: ka {ka:.4} in vacuo; this head has no compact volume resistance to compare"
                    ),
                };
                let line = if applied {
                    line.replace("diagnostic, not applied", "applied: the shape takes the baffled load less this compact share, unless a dropped-shape line names it")
                } else {
                    line
                };
                volume_lines.push(format!("volume shape {line}"));
                if !applied {
                    continue;
                }
            }
            // The area integral of phi^2 and wavenumber of a shape beyond the
            // table: its untruncated field decays as exp(-sqrt(k_s^2 - k^2) z).
            let k_shape = shape.zero / radius;
            let evanescent = |phi: &[f64], omega: f64| -> Result<f64, String> {
                let kz2 = k_shape * k_shape - (omega / c) * (omega / c);
                if !(kz2 > 0.0) {
                    return Err(format!("the shape is supersonic at {omega:.1} rad/s, no evanescent air mass"));
                }
                Ok(rho * phi.iter().map(|v| v * v).sum::<f64>() * h2 / kz2.sqrt())
            };
            let parities: &[bool] = if shape.m == 0 { &[false] } else { &[false, true] };
            for &sine in parities {
                let phi = sample(shape, sine);
                let k_phi = stiffness(&phi);
                let (stiff, modal_mass) = quotient(&phi, &k_phi);
                if !(stiff > 0.0 && modal_mass > 0.0) {
                    return Err(format!(
                        "head radiation: mode {label} has no positive stiffness and mass on this grid"
                    ));
                }
                // The shape's exterior load at omega: its total air mass and,
                // in the table, the table's entry.
                let air_at = |omega: f64| -> Result<(f64, Option<Zhat>), String> {
                    if in_table {
                        let z = table.zhat(index, index, omega * radius / c)?;
                        Ok((if radiation_only { 0.0 } else { -scale * z.reactance / omega }, Some(z)))
                    } else {
                        Ok((if radiation_only { 0.0 } else { evanescent(&phi, omega)? }, None))
                    }
                };
                // Loaded frequency: omega^2 (M + Ma(omega)) = K, by fixed point.
                // A table refusal along the way (outside its ka range, or a
                // supersonic non-mass-like span) refuses THIS shape: it gets
                // no exterior load and is named as an upper bound. Nothing is
                // clamped or extrapolated.
                let mut omega = (stiff / modal_mass).sqrt();
                let mut iterations = 0;
                let refused = loop {
                    iterations += 1;
                    let air_mass = match air_at(omega) {
                        Ok((air_mass, _)) => air_mass,
                        Err(e) => break Some(e),
                    };
                    let next = (stiff / (modal_mass + air_mass)).sqrt();
                    let done = (next - omega).abs() <= 1e-13 * omega;
                    omega = next;
                    if done {
                        break None;
                    }
                    if iterations == MAX_LOADED_ITERATIONS {
                        return Err(format!(
                            "head radiation: mode {label} loaded frequency did not converge in {MAX_LOADED_ITERATIONS} iterations"
                        ));
                    }
                };
                let ka = omega * radius / c;
                let (air_total, z) = match refused.map_or_else(|| air_at(omega), Err) {
                    Ok(load) => load,
                    Err(e) => {
                        let parity = if sine { "sin" } else { "cos" };
                        if shape.m == 1 && shape.n == 1 {
                            return Err(format!(
                                "head radiation: the (1,1) {parity} shape is refused ({e}); the drum refuses"
                            ));
                        }
                        let hz = (stiff / modal_mass).sqrt() / (2.0 * std::f64::consts::PI);
                        refused_shapes.push((hz, format!("{label} {parity}")));
                        dropped.push(format!(
                            "{label} {parity} refused for this shape at {hz:.1} Hz in vacuo ({e}); NO exterior load (no radiation loss, no air mass), so its T60 is an upper bound, not a computed decay"
                        ));
                        continue;
                    }
                };
                let mut air_mass = air_total;
                let (mut resistance, below_resolution) = match z.as_ref().map(|z| z.resistance) {
                    Some(Some(r)) if r >= 0.0 => (scale * r, None),
                    Some(Some(_)) => {
                        return Err(format!(
                            "head radiation: mode {label} has an active load at ka {ka}"
                        ));
                    }
                    Some(None) => (0.0, z.as_ref().map(|z| scale * z.resistance_bound)),
                    None => (wall_resistance(shape, ka).map_or(0.0, |z| scale * z), None),
                };
                // A table shape's own air mass against its untruncated
                // evanescent field (the law applied beyond the table).
                let evanescent_check = (extend.is_some() && in_table && !radiation_only)
                    .then(|| evanescent(&phi, omega).ok().map(|e| e / air_total - 1.0))
                    .flatten();
                // A volume shape's net volume already carries the compact
                // monopole's resistance and the piston's air mass: apply the
                // rest, so that its own load is the table's (beyond the
                // table, the closed form's and the evanescent air mass).
                let compact = if shape.m == 0 {
                    let volume: f64 = phi.iter().sum::<f64>() * h2;
                    let (r_c, m_c) = (compact_r * volume * volume, if radiation_only { 0.0 } else { piston * volume * volume });
                    let r_off = if below_resolution.is_none() { r_c } else { 0.0 };
                    if !(resistance >= r_off && air_mass > m_c || radiation_only && resistance > r_off) {
                        dropped.push(format!(
                            "{label} kept on the compact model alone: its compact share (R {r_c:.3e} kg/s, air mass {m_c:.3e} kg) exceeds its own load (R {resistance:.3e} kg/s, air mass {air_mass:.3e} kg)"
                        ));
                        continue;
                    }
                    resistance -= r_off;
                    air_mass -= m_c;
                    Some((r_c, m_c))
                } else {
                    None
                };
                let viscous_resistance = match viscous {
                    Some((areal_density, coincidence_hz)) => {
                        let layer = crate::air_loss::plate_viscous_layer(
                            areal_density,
                            omega,
                            omega / (2.0 * std::f64::consts::PI * coincidence_hz),
                            2,
                            gas,
                        )?;
                        layer.loss_factor * modal_mass * omega
                    }
                    None => 0.0,
                };
                retained.push(Retained {
                    shape: index,
                    sine,
                    stiffness: stiff,
                    mass: modal_mass,
                    omega,
                    ka,
                    resistance,
                    below_resolution,
                    air_mass,
                    iterations,
                    mac: 1.0,
                    viscous_resistance,
                    in_table,
                    compact,
                    evanescent_check,
                });
                phis.push(phi);
                kphis.push(k_phi);
            }
        }
        let n = retained.len();
        if n == 0 {
            return Err(
                "head radiation: the grid resolves none of the table's m >= 1 modes".into(),
            );
        }
        // MAC per (family, parity) against Rayleigh-Ritz FD modes.
        let mut groups: Vec<(usize, bool)> = retained
            .iter()
            .map(|r| (shapes[r.shape].m, r.sine))
            .collect();
        groups.sort_unstable();
        groups.dedup();
        for (m, sine) in groups {
            let members: Vec<usize> = (0..n)
                .filter(|&i| shapes[retained[i].shape].m == m && retained[i].sine == sine)
                .collect();
            let macs = ritz_macs(
                &members.iter().map(|&i| &phis[i]).collect::<Vec<_>>(),
                &members.iter().map(|&i| &kphis[i]).collect::<Vec<_>>(),
                mass,
                stiffness,
            );
            for (&i, mac) in members.iter().zip(macs) {
                retained[i].mac = mac;
            }
        }
        let cols: Vec<Vec<f64>> = phis
            .iter()
            .map(|phi| phi.iter().map(|v| v * h2).collect())
            .collect();
        drop(kphis);
        // Gram of the sampled shapes in the area metric: G = Phi' W Phi.
        let mut gram = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let g: f64 = cols[i]
                    .iter()
                    .zip(&cols[j])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / h2;
                gram[i * n + j] = g;
                gram[j * n + i] = g;
            }
        }
        let inverse = invert_spd(&gram, n)?;
        let sandwich = |diag: &dyn Fn(usize) -> f64| {
            let mut out = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    out[i * n + j] = (0..n)
                        .map(|r| inverse[i * n + r] * diag(r) * inverse[r * n + j])
                        .sum();
                }
            }
            out
        };
        let resistance: Vec<f64> = retained
            .iter()
            .map(|r| r.resistance + r.viscous_resistance)
            .collect();
        let damping = sandwich(&|r| resistance[r]);
        let mass_matrix = sandwich(&|r| retained[r].air_mass);
        // First-order back-reaction of the dropped in-family coupling at each
        // retained mode's loaded frequency (same parity only: the families
        // of a circular baffled disk do not couple cos to sin).
        let (mut loss_share, mut mass_share) = (0.0_f64, 0.0_f64);
        let mut shares = Vec::with_capacity(n);
        for a in &retained {
            // Beyond the table there is no coupling entry to bound.
            if !a.in_table {
                shares.push((f64::NAN, f64::NAN));
                continue;
            }
            let (mut d_re, mut d_im) = (0.0, 0.0);
            for b in &retained {
                if std::ptr::eq(a, b)
                    || !b.in_table
                    || b.sine != a.sine
                    || shapes[b.shape].m != shapes[a.shape].m
                {
                    continue;
                }
                let w = a.omega;
                // A partner the table cannot evaluate here leaves the share unbounded.
                let (Ok(z), Ok(zs)) = (
                    table.zhat(a.shape, b.shape, a.ka),
                    table.zhat(b.shape, b.shape, a.ka),
                ) else {
                    (d_re, d_im) = (f64::INFINITY, f64::INFINITY);
                    break;
                };
                let (zr, zi) = (scale * z.resistance.unwrap_or(0.0), scale * z.reactance);
                let (bz_re, bz_im) = (zs.resistance.unwrap_or(0.0), zs.reactance);
                // D_s = K_s - w^2 M_s - i w Z_ss(w); delta = i w Z_rs Z_sr / D_s.
                let (dr, di) = (
                    b.stiffness - w * w * b.mass + w * scale * bz_im,
                    -w * scale * bz_re,
                );
                let (pr, pi) = (zr * zr - zi * zi, 2.0 * zr * zi);
                let (nr, ni) = (-w * pi, w * pr);
                let den = dr * dr + di * di;
                d_re += (nr * dr + ni * di) / den;
                d_im += (ni * dr - nr * di) / den;
            }
            let share = (
                if a.resistance > 0.0 {
                    d_re.abs() / a.resistance
                } else {
                    0.0
                },
                if a.air_mass > 0.0 { d_im.abs() / (a.omega * a.air_mass) } else { 0.0 },
            );
            loss_share = loss_share.max(share.0);
            mass_share = mass_share.max(share.1);
            shares.push(share);
        }
        let mut receipt = Vec::new();
        let mut low_mac = 0;
        for (r, share) in retained.iter().zip(&shares) {
            let shape = &shapes[r.shape];
            // A volume shape's compact share is part of its exterior load.
            let (r_c, m_c) = r.compact.unwrap_or((0.0, 0.0));
            let t60 = |resistance: f64| 6.907755 * 2.0 * (r.mass + r.air_mass + m_c) / resistance;
            let loss = match (r.in_table, r.below_resolution) {
                (true, None) => format!("radiation T60 {:.3} s", t60(r.resistance + r_c)),
                (true, Some(bound)) => format!(
                    "radiation below the table's resolution, none applied{}: its T60 is an upper bound (true radiation T60 > {:.3e} s)",
                    if r_c > 0.0 { format!(" beyond the compact monopole's (T60 {:.3e} s)", t60(r_c)) } else { String::new() },
                    t60(bound)
                ),
                (false, _) => format!(
                    "radiation NOT TABULATED (j_mn {:.3} lies beyond the table's set): T60 {:.3} s by the closed form for a head in a wall; {}",
                    shape.zero,
                    t60(r.resistance + r_c),
                    if r.air_mass + m_c > 0.0 { "air mass of the untruncated shape's evanescent field" } else { "no air mass (fewer than six nodes per wavelength)" }
                ),
            };
            let tag = match (shape.m == 0, r.in_table) {
                (false, true) => "",
                (true, true) => " [volume]",
                (false, false) => " [untabulated]",
                (true, false) => " [volume untabulated]",
            };
            let interpolation = if r.in_table {
                // The bound sums tabulated partners only: an untabulated one has no coupling entry.
                let untabulated = retained.iter().any(|b| !b.in_table && b.sine == r.sine && shapes[b.shape].m == shape.m);
                let partners = if untabulated { " to its tabulated partners (its untabulated partners' is not bounded)" } else { "" };
                format!("ka interpolation <= {:.1e}; dropped in-family coupling{partners} <= {:.1e} of its resistance, {:.1e} of its air mass",
                    table.interpolation_error(r.shape, r.ka), share.0, share.1)
            } else {
                "ka interpolation n/a; dropped in-family coupling not tabulated".to_string()
            };
            let extended_note = if extend.is_some() {
                let mut note = String::new();
                if r.compact.is_some() {
                    let _ = write!(note, "; compact net-volume share: R_c V^2 {r_c:.3e} kg/s, piston air mass {m_c:.3e} kg (exterior air mass in all {:.3e} kg)", r.air_mass + m_c);
                }
                if let Some(check) = r.evanescent_check {
                    let _ = write!(note, "; evanescent air mass {:+.1} % against the table's", 100.0 * check);
                }
                if viscous.is_some() {
                    let _ = write!(note, "; viscous T60 {:.3} s", t60(r.viscous_resistance));
                }
                let _ = write!(
                    note,
                    "; load T60 {:.3} s",
                    t60(r.resistance + r_c + r.viscous_resistance)
                );
                note
            } else {
                String::new()
            };
            let caveat = if r.mac < LOW_MAC {
                low_mac += 1;
                "; LOW MAC: the FD mode differs from this shape, so its load is approximate"
            } else {
                ""
            };
            receipt.push(format!(
                "({},{}) {}{tag}: in vacuo {:.1} Hz, loaded {:.1} Hz (ka {:.4}, {} iterations), air mass {:.3e} kg on {:.3e} kg, {loss}; MAC {:.4}{caveat}; {interpolation}{extended_note}",
                shape.m, shape.n, if r.sine { "sin" } else { "cos" },
                (r.stiffness / r.mass).sqrt() / (2.0 * std::f64::consts::PI),
                r.omega / (2.0 * std::f64::consts::PI), r.ka, r.iterations, r.air_mass, r.mass, r.mac,
            ));
        }
        // At a glance: does a refusal reach into the band that dominates the decay?
        let refused_note = refused_shapes
            .iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or_else(
                || "no shape refused by the table".to_string(),
                |(hz, label)| {
                    format!(
                        "{} shapes refused by the table, the lowest {label} at {hz:.1} Hz in vacuo",
                        refused_shapes.len()
                    )
                },
            );
        let (route, scope) = match table.surround {
            Surround::Baffle => (format!("{ROUTE}, {GEOMETRY}"), "each head in its own infinite rigid baffle; no shell diffraction".to_string()),
            Surround::Cylinder { depth_radii } => (
                format!("{CLOSED_ROUTE}, {CLOSED_GEOMETRY} {depth_radii} radii deep"),
                format!("each head closing its own rigid cylinder, {depth_radii} radii deep, in free gas"),
            ),
        };
        let mut summary = String::new();
        let _ = write!(
            summary,
            "head radiation: {n} shapes from table {:016x} ({route}, {MODE_SET}); largest dropped in-family coupling between tabulated shapes, first order: {:.2e} of a retained resistance, {:.2e} of a retained air mass; narrowband: Re Z_rr and -Im Z_rr/omega at each mode's loaded frequency (fixed point, refused beyond {MAX_LOADED_ITERATIONS} iterations); ka interpolation <= {:.1e} over the whole table (each shape states its own), discretization <= {:.1e} (relative); {} shapes dropped as upper bounds (modes the grid cannot resolve, shapes the table refused, volume shapes kept on the compact model alone); {refused_note}; {low_mac} shapes below MAC {LOW_MAC}",
            table.content_hash,
            loss_share,
            mass_share,
            table.interpolation_bound,
            table.discretization_bound,
            dropped.len()
        );
        if extend.is_some() {
            let volume = retained.iter().filter(|r| r.compact.is_some()).count();
            let beyond = retained.iter().filter(|r| !r.in_table).count();
            let checks = retained.iter().filter_map(|r| r.evanescent_check.filter(|_| shapes[r.shape].zero >= 15.0));
            let (lo, hi) = checks.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
            let check = if lo <= hi {
                format!("{:+.1} % to {:+.1} %", 100.0 * lo, 100.0 * hi)
            } else {
                "no such shape retained on this grid".to_string()
            };
            let _ = write!(
                summary,
                "; extended to every shape the grid resolves (the head's own losses are modelled): {volume} volume shapes (m = 0, n >= 2) take the table's load (or beyond it the closed form's) less the compact net-volume model's own share, (0,1) staying on the compact model alone; {beyond} shapes beyond the table's set take the radiation resistance of a head in a wall in closed form and, on at least {NODES_PER_WAVELENGTH} nodes per wavelength, the air mass of their untruncated evanescent field, rho A / sqrt(k_s^2 - k^2); {} shapes on {NODES_PER_RADIATING_WAVELENGTH} to {NODES_PER_WAVELENGTH} nodes per wavelength take the resistance alone, the others there sending out less than {LOUD_SHAPE_DB_S} dB/s; that air mass against the table's own shapes with j_mn >= 15: {check}",
                retained.iter().filter(|r| shapes[r.shape].zero > limit).count()
            );
        }
        receipt.push(summary);
        if viscous.is_some() {
            let (low, high) = retained.iter().map(|r| r.viscous_resistance / (r.mass * r.omega))
                .fold((f64::INFINITY, 0.0_f64), |(lo, hi), eta| (lo.min(eta), hi.max(eta)));
            let uncovered = if extend.is_some() {
                "(0,1) and the dropped shapes carry none"
            } else {
                "m = 0 and dropped shapes carry none"
            };
            receipt.push(format!(
                "head viscous layer: exact linear Stokes face loss on both faces, eta {low:.3e} to {high:.3e} at each retained mode's loaded frequency; {uncovered}, so their decays stay upper bounds; every retained mode is below coincidence"
            ));
        }
        if viscous.is_some() {
            let (low, high) = retained.iter().map(|r| r.viscous_resistance / (r.mass * r.omega))
                .fold((f64::INFINITY, 0.0_f64), |(lo, hi), eta| (lo.min(eta), hi.max(eta)));
            receipt.push(format!(
                "head viscous layer: exact linear Stokes face loss on both faces, eta {low:.3e} to {high:.3e} at each retained mode's loaded frequency; m = 0 and dropped shapes carry none, so their decays stay upper bounds; every retained mode is below coincidence"
            ));
        }
        receipt.push(format!(
            "head radiation retention: a shape needs {NODES_PER_WAVELENGTH} grid spacings per radial and per azimuthal wavelength, j_mn <= 2 pi a / ({NODES_PER_WAVELENGTH} h) = {limit:.3} and m <= {limit:.3}"
        ));
        receipt.extend(dropped.iter().map(|line| format!("head radiation {line}")));
        receipt.extend(volume_lines);
        receipt.push(if extend.is_some() {
            format!("head radiation scope: {scope}; no exterior coupling between the batter and resonant heads' m >= 1 motion; no cavity loading of m >= 1 modes; shapes beyond the table's set carry their evanescent air mass and the radiation resistance of such a shape in a rigid wall, none where the shape outruns the air; shapes the grid cannot resolve carry no exterior load; a shape's load T60 is its radiation, compact share and viscous layer together, and a film loss is never in it (a film law is the plate's own, on its bending operator)")
        } else {
            format!("head radiation scope: {scope}; no exterior coupling between the batter and resonant heads' m >= 1 motion; no cavity loading of m >= 1 modes; shapes outside the table's set carry no exterior load")
        });
        let nodes = xy.len();
        Ok(ModalAirLoad {
            cols,
            gram,
            air: retained.iter().map(|r| r.air_mass).collect(),
            resistance,
            damping,
            mass: mass_matrix,
            loaded_hz: retained
                .iter()
                .map(|r| r.omega / (2.0 * std::f64::consts::PI))
                .fold((f64::INFINITY, 0.0), |(lo, hi), hz| {
                    (lo.min(hz), hi.max(hz))
                }),
            prepared: None,
            rhs: vec![0.0; nodes],
            corr: vec![0.0; nodes],
            p_wp: vec![0.0; n],
            y: vec![0.0; n + 1],
            b: vec![0.0; n + 1],
            w2: vec![0.0; n + 1],
            za: vec![0.0; n],
            zb: vec![0.0; n],
            ga: Vec::with_capacity(nodes),
            kept: KeptProjections::default(),
            zs: Vec::new(),
            rim: None,
            par: None,
            fold: None,
            receipt,
            dropped_loss_share: loss_share,
            dropped_mass_share: mass_share,
        })
    }

    pub fn shapes(&self) -> usize {
        self.cols.len()
    }

    /// Run this load's shape passes on `pool`. The shapes are copied twice for it (shape by shape and node by node),
    /// about two more copies of `cols` in memory. Refused (returns `false`, the passes stay on the stepping thread)
    /// when the shapes do not all have one length, which every built load has.
    pub(crate) fn share_workers(&mut self, pool: &std::sync::Arc<crate::pool::Pool>) -> bool {
        let nodes = self.cols.first().map_or(0, Vec::len);
        if self.cols.is_empty() || self.cols.iter().any(|c| c.len() != nodes) || self.rhs.len() != nodes
            || self.corr.len() != nodes {
            return false;
        }
        let shapes = self.cols.len();
        let rows: Vec<f64> = self.cols.iter().flatten().copied().collect();
        let columns: Vec<f64> = (0..nodes).flat_map(|i| self.cols.iter().map(move |c| c[i])).collect();
        debug_assert_eq!(columns.len(), shapes * nodes);
        self.par = Some(Parallel { pool: std::sync::Arc::clone(pool), rows: rows.into(), columns: columns.into(), nodes });
        true
    }

    /// Take this load's shape passes over a quarter of the grid, for nodes `xy` with spacing `h`. The sums are the
    /// same with their additions in another order, so a caller who needs the bits of the plain passes must not ask.
    /// Refused (returns `false`, nothing changes) on a grid or shapes without the two mirror symmetries.
    pub(crate) fn fold_mirrors(&mut self, xy: &[[f64; 2]], h: f64) -> bool {
        self.fold = MirrorFold::new(xy, h, self.cols.len(), |r| self.cols[r].as_slice());
        self.fold.is_some()
    }

    /// `out = M v` for a modal-space matrix stored row-major: each row's `.sum()` in ascending column, eight
    /// rows at a time (`ordered_sums`), the same bits as one row at a time.
    pub(crate) fn apply(matrix: &[f64], v: &[f64], out: &mut [f64]) {
        let n = v.len();
        crate::ordered_sums::sums_of_products(|i| &matrix[i * n..(i + 1) * n], v, &mut out[..n]);
    }

    /// The modal part of a step's right-hand side,
    /// `rhs = U (A (2 P_w - P_wp) / k^2 + B P_wp / (2 k))` with `P = U' w`.
    /// The unknown `U B U' wn / (2 k)` is in the prepared system, so the full
    /// force is `-U B U' (wn - wp) / (2 k)`. Leaves `U' wp` in `p_wp` for heat.
    /// `P_wp` and `P_w` are read from `KeptProjections` when `wp` and `w` have the bits of the last call's `w`
    /// and the last `radiated`'s `wn`, as after the leapfrog's swap; otherwise they are summed.
    pub(crate) fn load_rhs(&mut self, w: &[f64], wp: &[f64], k: f64) {
        // Each prediction has a newly evaluated SAV gradient. This function
        // also reuses b below, so no cached projection may survive it.
        if let Some(prepared) = &mut self.prepared {
            prepared.sav_schur = None;
        }
        let n = self.cols.len();
        let par = self.par.as_ref();
        let kept = &mut self.kept;
        let wp_kept = kept.p_w.len() == n && same_bits(wp, &kept.w);
        let w_kept = kept.p_wn.len() == n && same_bits(w, &kept.wn);
        // U' wp: the last call's U' w, or summed; then U' w: the last radiated's U' wn, or summed
        if wp_kept {
            self.p_wp[..n].copy_from_slice(&kept.p_w[..n]);
        } else {
            project(&self.cols, par, self.fold.as_mut(), wp, &mut self.p_wp[..n]);
        }
        kept.p_w.resize(n, 0.0);
        if w_kept {
            kept.p_w.copy_from_slice(&kept.p_wn[..n]);
        } else {
            project(&self.cols, par, self.fold.as_mut(), w, &mut kept.p_w);
        }
        for r in 0..n {
            let (pw, pwp) = (kept.p_w[r], self.p_wp[r]);
            self.y[r] = (2.0 * pw - pwp) / (k * k);
            self.b[r] = pwp / (2.0 * k);
        }
        kept.w.clear();
        kept.w.extend_from_slice(w);
        ModalAirLoad::apply(&self.mass, &self.y[..n], &mut self.za);
        ModalAirLoad::apply(&self.damping, &self.b[..n], &mut self.zb);
        self.zs.clear();
        self.zs.extend(self.za.iter().zip(&self.zb).map(|(a, b)| a + b));
        if let Some(rim) = &self.rim {
            for (z, push) in self.zs.iter_mut().zip(&rim.push) { *z += push; }
        }
        spread(&self.cols, par, self.fold.as_mut(), 0.0, &self.zs, &mut self.rhs);
    }

    pub(crate) fn rim_is_free(&self) -> bool {
        self.rim.is_some()
    }

    /// Let the rim move: `shares` is each node's share in its three motions.
    pub(crate) fn free_the_rim(&mut self, shares: &[[f64; 3]]) {
        let on = self.cols.iter().map(|col| std::array::from_fn(|d| col.iter().zip(shares).map(|(u, s)| u * s[d]).sum())).collect();
        let n = self.cols.len();
        self.rim = Some(Rim { on, push: vec![0.0; n], swept: vec![0.0; n] });
    }

    /// The rim's motion in the step about to be taken: its acceleration, and what it travels from the last place to
    /// the next. The gas's push on the surface joins the next `load_rhs`, its heat the next `radiated`.
    pub(crate) fn rim_moves(&mut self, acceleration: &[f64; 3], travel: &[f64; 3], k: f64) {
        let Some(rim) = &mut self.rim else { return };
        let n = self.cols.len();
        let along = |s: &[f64; 3], q: &[f64; 3]| s[0] * q[0] + s[1] * q[1] + s[2] * q[2];
        for r in 0..n {
            self.y[r] = along(&rim.on[r], acceleration);
            rim.swept[r] = along(&rim.on[r], travel);
            self.b[r] = rim.swept[r] / (2.0 * k);
        }
        ModalAirLoad::apply(&self.mass, &self.y[..n], &mut self.za);
        ModalAirLoad::apply(&self.damping, &self.b[..n], &mut self.zb);
        for ((push, a), b) in rim.push.iter_mut().zip(&self.za).zip(&self.zb) { *push = -(a + b); }
    }

    /// The gas's inertia against the rim's three motions, summed: at most this much adds to the surface's own mass.
    pub(crate) fn rim_mass(&self, shares: &[[f64; 3]]) -> f64 {
        (0..3).map(|d| {
            let on: Vec<f64> = self.cols.iter().map(|col| col.iter().zip(shares).map(|(u, s)| u * s[d]).sum()).collect();
            let mut air = vec![0.0; on.len()];
            ModalAirLoad::apply(&self.mass, &on, &mut air);
            on.iter().zip(&air).map(|(a, b)| a * b).sum::<f64>()
        }).sum()
    }

    /// Energy the modal damping removes over one step at centred velocity
    /// `(wn - wp) / 2k`: `(U'(wn - wp))' B (U'(wn - wp)) / 4k`. Keeps `U' wn` and `wn` for the next `load_rhs`.
    pub(crate) fn radiated(&mut self, wn: &[f64], k: f64) -> f64 {
        let n = self.cols.len();
        let kept = &mut self.kept;
        kept.p_wn.resize(n, 0.0);
        project(&self.cols, self.par.as_ref(), self.fold.as_mut(), wn, &mut kept.p_wn);
        for r in 0..n {
            self.y[r] = kept.p_wn[r] - self.p_wp[r];
        }
        if let Some(rim) = &self.rim {
            for (y, swept) in self.y.iter_mut().zip(&rim.swept) { *y += swept; }
        }
        kept.wn.clear();
        kept.wn.extend_from_slice(wn);
        ModalAirLoad::apply(&self.damping, &self.y[..n], &mut self.zb);
        crate::dot(&self.y[..n], &self.zb) / (4.0 * k)
    }

    /// Prepare the Woodbury factor for step `k`, nodal compliances `ia`
    /// (`D^-1`) and an optional volume column `u = h^2` with weight `mu`.
    /// The modal block is `A / k^2 + B / (2 k)`. Its inverse is formed from
    /// the original positive masses and nonnegative resistances, preserving
    /// the Gram congruence without another dense inverse or a timestep CFL.
    pub(crate) fn prepare(
        &mut self,
        k: f64,
        ia: &[f64],
        volume: Option<(f64, f64)>,
    ) -> Result<(), String> {
        let n = self.cols.len();
        let size = n + usize::from(volume.is_some());
        let mut q = vec![0.0; size * size];
        let off = usize::from(volume.is_some());
        for i in 0..n {
            for j in 0..n {
                let v: f64 = (0..n)
                    .map(|r| {
                        self.gram[i * n + r] * self.gram[r * n + j]
                            / (self.air[r] + 0.5 * k * self.resistance[r])
                    })
                    .sum();
                q[(i + off) * size + j + off] = k * k * v;
            }
        }
        let column = |c: usize| -> Vec<f64> {
            if let (Some((h2, _)), 0) = (volume, c) {
                vec![h2; ia.len()]
            } else {
                self.cols[c - off].clone()
            }
        };
        if let Some((_, mu)) = volume {
            q[0] += 1.0 / mu;
        }
        let columns: Vec<Vec<f64>> = (0..size).map(column).collect();
        for i in 0..size {
            for j in 0..=i {
                let v: f64 = columns[i]
                    .iter()
                    .zip(&columns[j])
                    .zip(ia)
                    .map(|((a, b), d)| a * b * d)
                    .sum();
                q[i * size + j] += v;
                if i != j {
                    q[j * size + i] += v;
                }
            }
        }
        cholesky(&mut q, size)?;
        let mut white = vec![0.0; ia.len() * size];
        for (node, row) in white.chunks_exact_mut(size.max(1)).enumerate() {
            for (v, column) in row.iter_mut().zip(&columns) {
                *v = column[node];
            }
            solve_lower(&q, size, row);
        }
        self.prepared = Some(Prepared {
            k,
            chol: q,
            white,
            with_volume: volume.is_some(),
            sav_schur: None,
        });
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod centered_tests {
    use super::*;
    use std::f64::consts::PI;

    /// The columns in the basis where the coupling is the identity: row by row their products are
    /// `V M^-1 V'` as a full solve gives it, with an enclosed volume and without.
    #[test]
    fn whitened_columns_carry_the_inverse_of_the_coupling() {
        let cols = vec![vec![1.0, 0.2, -0.1, 0.7], vec![0.4, 0.9, 0.3, -0.2]];
        let ia = [0.8, 1.4, 0.7, 1.1];
        for volume in [None, Some((0.6, 0.12))] {
            let mut load = manufactured_load(cols.clone(), vec![0.3, 0.15], vec![120.0, 75.0]);
            load.prepare(0.002, &ia, volume).unwrap();
            let ready = load.prepared.as_ref().unwrap();
            let size = cols.len() + usize::from(volume.is_some());
            assert_eq!(ready.white.len(), ia.len() * size);
            let shapes = |node: usize| -> Vec<f64> {
                let held = volume.map(|(h2, _)| h2);
                held.into_iter().chain(cols.iter().map(|column| column[node])).collect()
            };
            for i in 0..ia.len() {
                let mut solved = shapes(i);
                cholesky_solve(&ready.chol, size, &mut solved);
                for j in 0..ia.len() {
                    let direct = crate::dot(&solved, &shapes(j));
                    let white = |node: usize| &ready.white[node * size..][..size];
                    let got = crate::dot(white(i), white(j));
                    let scale = (crate::dot(white(i), white(i)) * crate::dot(white(j), white(j))).sqrt();
                    assert!((got - direct).abs() < 1e-13 * scale, "{volume:?} {i} {j}: {got} against {direct}");
                }
            }
        }
    }

    /// Manufactured passive modal coefficients on a nonorthogonal port basis.
    /// All stepping and response operations below are the production owners.
    pub(crate) fn manufactured_load(cols: Vec<Vec<f64>>, air: Vec<f64>, resistance: Vec<f64>) -> ModalAirLoad {
        let n = cols.len();
        let nodes = cols[0].len();
        let mut gram = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                gram[i * n + j] = crate::dot(&cols[i], &cols[j]);
            }
        }
        let inverse = invert_spd(&gram, n).unwrap();
        let (mut mass, mut damping) = (vec![0.0; n * n], vec![0.0; n * n]);
        for i in 0..n {
            for j in 0..n {
                for r in 0..n {
                    mass[i * n + j] += inverse[i * n + r] * air[r] * inverse[r * n + j];
                    damping[i * n + j] += inverse[i * n + r] * resistance[r] * inverse[r * n + j];
                }
            }
        }
        ModalAirLoad {
            cols,
            gram,
            air,
            resistance,
            damping,
            mass,
            loaded_hz: (1.0, 10_000.0),
            prepared: None,
            rhs: vec![0.0; nodes],
            corr: vec![0.0; nodes],
            p_wp: vec![0.0; n],
            y: vec![0.0; n + 1],
            b: vec![0.0; n + 1],
            w2: vec![0.0; n + 1],
            za: vec![0.0; n],
            zb: vec![0.0; n],
            ga: Vec::with_capacity(nodes),
            kept: KeptProjections::default(),
            zs: Vec::new(),
            rim: None,
            par: None,
            fold: None,
            receipt: vec![],
            dropped_loss_share: 0.0,
            dropped_mass_share: 0.0,
        }
    }

    fn near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1e-25),
            "{actual:.16e} vs {expected:.16e}"
        );
    }

    /// Independent pivoted elimination of the full nodal matrix, not Woodbury.
    fn dense_solve(mut matrix: Vec<f64>, mut rhs: Vec<f64>) -> Vec<f64> {
        let n = rhs.len();
        for j in 0..n {
            let pivot = (j..n)
                .max_by(|&i, &k| matrix[i * n + j].abs().total_cmp(&matrix[k * n + j].abs()))
                .unwrap();
            for k in 0..n {
                matrix.swap(j * n + k, pivot * n + k);
            }
            rhs.swap(j, pivot);
            let diagonal = matrix[j * n + j];
            for k in j..n {
                matrix[j * n + k] /= diagonal;
            }
            rhs[j] /= diagonal;
            for i in 0..n {
                if i != j {
                    let factor = matrix[i * n + j];
                    for k in j..n {
                        matrix[i * n + k] -= factor * matrix[j * n + k];
                    }
                    rhs[i] -= factor * rhs[j];
                }
            }
        }
        rhs
    }

    fn nodal_matrix(load: &ModalAirLoad, matrix: &[f64]) -> Vec<f64> {
        let n = load.cols[0].len();
        let modes = load.cols.len();
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                for r in 0..modes {
                    for s in 0..modes {
                        out[i * n + j] += load.cols[r][i] * matrix[r * modes + s] * load.cols[s][j];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn g1_centered_head_load_matches_dense_response_with_volume_and_sav() {
        let k = 0.002;
        let h2 = 0.6;
        let masses = [1.2, 0.7, 1.5, 0.9];
        let s0 = [0.0, 2.0, 7.0, 3.0];
        let cf: Vec<_> = (0..4)
            .map(|i| [k * k / (masses[i] * (1.0 + s0[i] * k)), 0.0, 0.0, 0.0])
            .collect();
        let gradient = [120.0, -80.0, 30.0, 50.0];
        let rhs = [0.2, -1.0, 0.5, 3.0];
        let port = [0.3, -0.7, 1.0, 0.4];
        for air in [false, true] {
            for volume in [false, true] {
                for sav in [false, true] {
                    let mu = if volume { 0.12 / (k * k) } else { 0.0 };
                    let mut load = manufactured_load(
                        vec![vec![1.0, 0.2, -0.1, 0.7], vec![0.4, 0.9, 0.3, -0.2]],
                        vec![0.3, 0.15],
                        vec![120.0, 75.0],
                    );
                    load.prepare(
                        k,
                        &cf.iter().map(|a| a[0]).collect::<Vec<_>>(),
                        volume.then_some((h2, mu)),
                    )
                    .unwrap();
                    let mass = nodal_matrix(&load, &load.mass);
                    let damping = nodal_matrix(&load, &load.damping);
                    let mut operator = vec![0.0; 16];
                    for i in 0..4 {
                        for j in 0..4 {
                            let entry = &mut operator[i * 4 + j];
                            *entry = if i == j { 1.0 / cf[i][0] } else { 0.0 };
                            if air {
                                *entry +=
                                    mass[i * 4 + j] / (k * k) + damping[i * 4 + j] / (2.0 * k);
                            }
                            if volume {
                                *entry += mu * h2 * h2;
                            }
                            if sav {
                                *entry += gradient[i] * gradient[j] / 4.0;
                            }
                        }
                    }
                    let expected = dense_solve(operator.clone(), rhs.to_vec());
                    let mut actual = rhs;
                    let factor = load.prepared.as_ref().unwrap().chol.as_ptr();
                    crate::solve_body_response(
                        &cf,
                        &gradient,
                        sav,
                        h2,
                        mu,
                        air.then_some(&mut load),
                        &mut actual,
                        k,
                    );
                    for i in 0..4 {
                        near(actual[i], expected[i], 2e-12);
                    }
                    let mut response = port;
                    crate::solve_body_response(
                        &cf,
                        &gradient,
                        sav,
                        h2,
                        mu,
                        air.then_some(&mut load),
                        &mut response,
                        k,
                    );
                    let expected = dense_solve(operator, port.to_vec());
                    let compliance = crate::dot(&port, &response);
                    near(compliance, crate::dot(&port, &expected), 3e-13);
                    assert!(compliance > 0.0);
                    near(
                        crate::dot(&port, &actual),
                        crate::dot(&rhs, &response),
                        3e-13,
                    );
                    // Repeated port queries reuse the prepared factor.
                    assert_eq!(factor, load.prepared.as_ref().unwrap().chol.as_ptr());
                }
            }
        }
    }

    fn compare_fresh_port_responses(
        load: &mut ModalAirLoad,
        cf: &[[f64; 4]],
        gradient: &[f64],
        sav: bool,
        h2: f64,
        mu: f64,
        k: f64,
    ) {
        for port in [
            [0.2, -1.0, 0.5, 3.0],
            [0.3, -0.7, 1.0, 0.4],
            [-0.1, 0.8, -0.9, 0.2],
        ] {
            // Repreparing the clone forces a fresh SAV projection; its
            // operator and force are identical to the cached query's.
            let mut fresh = load.clone();
            fresh
                .prepare(
                    k,
                    &cf.iter().map(|a| a[0]).collect::<Vec<_>>(),
                    (mu > 0.0).then_some((h2, mu)),
                )
                .unwrap();
            let (mut actual, mut expected) = (port, port);
            crate::solve_body_response(cf, gradient, sav, h2, mu, Some(&mut *load), &mut actual, k);
            crate::solve_body_response(
                cf,
                gradient,
                sav,
                h2,
                mu,
                Some(&mut fresh),
                &mut expected,
                k,
            );
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }

    #[test]
    fn g5_sav_projection_cache_matches_fresh_queries_across_predictions_and_clocks() {
        let mut load = manufactured_load(
            vec![vec![1.0, 0.2, -0.1, 0.7], vec![0.4, 0.9, 0.3, -0.2]],
            vec![0.3, 0.15],
            vec![120.0, 75.0],
        );
        let h2 = 0.6;
        let masses = [1.2, 0.7, 1.5, 0.9];
        let s0 = [0.0, 2.0, 7.0, 3.0];
        let coefficients = |k: f64| -> Vec<[f64; 4]> {
            (0..4)
                .map(|i| [k * k / (masses[i] * (1.0 + s0[i] * k)), 0.0, 0.0, 0.0])
                .collect()
        };
        let k = 0.002;
        let cf = coefficients(k);
        let mu = 0.12 / (k * k);
        load.prepare(
            k,
            &cf.iter().map(|a| a[0]).collect::<Vec<_>>(),
            Some((h2, mu)),
        )
        .unwrap();
        compare_fresh_port_responses(&mut load, &cf, &[120.0, -80.0, 30.0, 50.0], true, h2, mu, k);

        // A new prediction changes the gradient and overwrites b as RHS
        // scratch. Neither the previous projection nor its denominator survives.
        load.load_rhs(&[0.01, -0.02, 0.03, 0.04], &[0.005; 4], k);
        compare_fresh_port_responses(&mut load, &cf, &[-50.0, 20.0, 90.0, -70.0], true, h2, mu, k);

        // Changing the clock changes both the nodal diagonal and the
        // centered modal factor, and invalidates its SAV projection directly.
        let k = 0.001;
        let cf = coefficients(k);
        let mu = 0.12 / (k * k);
        load.prepare(
            k,
            &cf.iter().map(|a| a[0]).collect::<Vec<_>>(),
            Some((h2, mu)),
        )
        .unwrap();
        compare_fresh_port_responses(&mut load, &cf, &[30.0, 40.0, -60.0, 80.0], true, h2, mu, k);

        // A non-SAV query cannot leave a cached denominator paired with
        // overwritten scratch when SAV is subsequently enabled again.
        compare_fresh_port_responses(&mut load, &cf, &[0.0; 4], false, h2, mu, k);
        compare_fresh_port_responses(
            &mut load,
            &cf,
            &[100.0, 10.0, -30.0, -20.0],
            true,
            h2,
            mu,
            k,
        );
    }

    fn one_mode_step(
        load: &mut ModalAirLoad,
        cf: &[[f64; 4]],
        w: f64,
        wp: f64,
        k: f64,
        dry_mass: f64,
        stiffness: f64,
    ) -> f64 {
        load.load_rhs(&[w], &[wp], k);
        let mut response = [dry_mass * (2.0 * w - wp) / (k * k) - stiffness * w + load.rhs[0]];
        crate::solve_body_response(cf, &[0.0], false, 1.0, 0.0, Some(load), &mut response, k);
        response[0]
    }

    #[test]
    fn g1_centered_head_resonance_converges_in_pitch_and_decay() {
        let (dry, air, sigma) = (1.2, 0.8, 400.0);
        let mass = dry + air;
        let omega = 2.0 * PI * 1000.0;
        let stiffness = mass * omega * omega;
        let omega_d = (omega * omega - sigma * sigma).sqrt();
        let mut errors = Vec::new();
        for rate in [24_000.0, 48_000.0, 96_000.0] {
            let k = 1.0 / rate;
            let cf = [[k * k / dry, 0.0, 0.0, 0.0]];
            let mut load = manufactured_load(vec![vec![1.0]], vec![air], vec![2.0 * sigma * mass]);
            load.prepare(k, &[cf[0][0]], None).unwrap();
            // Recover the amplification polynomial from two production steps.
            let a = one_mode_step(&mut load, &cf, 1.0, 0.0, k, dry, stiffness);
            let b = one_mode_step(&mut load, &cf, 0.0, 1.0, k, dry, stiffness);
            let radius = (-b).sqrt();
            let decay = -radius.ln() / k;
            let frequency = (a / (2.0 * radius)).acos() / k;
            errors.push([
                (decay / sigma - 1.0).abs(),
                (frequency / omega_d - 1.0).abs(),
            ]);
        }
        for observable in 0..2 {
            for rung in 0..2 {
                let order = (errors[rung][observable] / errors[rung + 1][observable]).log2();
                assert!(
                    (1.95..2.05).contains(&order),
                    "observable {observable}, rung {rung}: convergence order {order}"
                );
            }
        }
    }

    #[test]
    fn g0_centered_head_radiation_closes_staggered_energy() {
        let (dry, air, sigma, rate) = (1.2, 0.8, 400.0, 48_000.0);
        let mass = dry + air;
        let stiffness = mass * (2.0 * PI * 1000.0).powi(2);
        let k = 1.0 / rate;
        for resistance in [0.0, 2.0 * sigma * mass] {
            let cf = [[k * k / dry, 0.0, 0.0, 0.0]];
            let mut load = manufactured_load(vec![vec![1.0]], vec![air], vec![resistance]);
            load.prepare(k, &[cf[0][0]], None).unwrap();
            let energy =
                |w: f64, wp: f64| 0.5 * mass * ((w - wp) / k).powi(2) + 0.5 * stiffness * w * wp;
            let (mut w, mut wp) = (1e-5, 1e-5);
            let initial = energy(w, wp);
            let (mut heat, mut worst) = (0.0, 0.0_f64);
            for _ in 0..960 {
                let wn = one_mode_step(&mut load, &cf, w, wp, k, dry, stiffness);
                let loss = load.radiated(&[wn], k);
                assert!(loss >= 0.0);
                heat += loss;
                worst = worst.max(((energy(wn, w) + heat - initial) / initial).abs());
                (wp, w) = (w, wn);
            }
            assert!(worst < 5e-12, "relative energy closure {worst}");
        }
    }

    /// A load stepped with the leapfrog's swap reads `U' wp` and `U' w` from the projections it kept; a clone
    /// that forgets them before each call sums every one. Both give the same bits, also on the steps whose `w`
    /// or `wp` is not the kept vector (those are summed). The SAV column's `b` sums, eight columns at a time and
    /// then the three after them, have the bits of each column's `.sum()`.
    #[test]
    fn kept_projections_and_eight_column_sums_keep_every_bit() {
        let (shapes, nodes) = (11, 23);
        let entry = |r: usize, i: usize| ((r * 37 + i * 101 + r * i * 7) % 113) as f64 / 113.0 - 0.45;
        let cols: Vec<Vec<f64>> = (0..shapes)
            .map(|r| (0..nodes).map(|i| entry(r, i) * if i == r { 3.0 } else { 1.0 }).collect())
            .collect();
        let air: Vec<f64> = (0..shapes).map(|r| 0.1 + 0.02 * r as f64).collect();
        let resistance: Vec<f64> = (0..shapes).map(|r| 5.0 + r as f64).collect();
        let mut kept = manufactured_load(cols, air, resistance);
        let k = 1.0 / 96_000.0;
        let cf: Vec<[f64; 4]> =
            (0..nodes).map(|i| [k * k / (1e-3 * (1.0 + 0.01 * i as f64)), 0.0, 0.0, 0.0]).collect();
        kept.prepare(k, &cf.iter().map(|a| a[0]).collect::<Vec<_>>(), None).unwrap();
        let g: Vec<f64> = (0..nodes).map(|i| entry(i, 3) * 1e3).collect();
        let mut summed = kept.clone();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut wp = vec![0.0; nodes];
        let mut w: Vec<f64> = (0..nodes).map(|i| 1e-6 * entry(i, 5)).collect();
        for step in 0..7 {
            match step {
                3 => w[7] += 1e-9,  // not the last wn: summed
                5 => wp[2] -= 1e-9, // not the last w: summed
                _ => {}
            }
            kept.load_rhs(&w, &wp, k);
            summed.kept = KeptProjections::default();
            summed.load_rhs(&w, &wp, k);
            assert_eq!(bits(&kept.rhs), bits(&summed.rhs), "rhs at step {step}");
            assert_eq!(bits(&kept.p_wp), bits(&summed.p_wp), "U' wp at step {step}");
            let mut wn: Vec<f64> = (0..nodes).map(|i| 2.0 * w[i] - wp[i] + kept.rhs[i] * cf[i][0]).collect();
            let mut other = wn.clone();
            crate::solve_body_response(&cf, &g, true, 1.0, 0.0, Some(&mut kept), &mut wn, k);
            crate::solve_body_response(&cf, &g, true, 1.0, 0.0, Some(&mut summed), &mut other, k);
            assert_eq!(bits(&wn), bits(&other), "response at step {step}");
            for (r, col) in kept.cols.iter().enumerate() {
                let plain: f64 = col.iter().zip(&g).zip(&cf).map(|((u, g), a)| u * (g * a[0])).sum();
                assert_eq!(kept.b[r].to_bits(), plain.to_bits(), "b of column {r} at step {step}");
            }
            summed.kept = KeptProjections::default();
            assert_eq!(kept.radiated(&wn, k).to_bits(), summed.radiated(&wn, k).to_bits(), "heat at step {step}");
            (wp, w) = (w, wn);
        }
    }

    #[test]
    fn shared_workers_keep_every_bit() {
        // 19 shapes on 53 nodes: blocks of eight with remainders in both layouts, without and with the volume column
        let (shapes, nodes) = (19, 53);
        let entry = |r: usize, i: usize| ((r * 37 + i * 101 + r * i * 7) % 113) as f64 / 113.0 - 0.45;
        let cols: Vec<Vec<f64>> = (0..shapes)
            .map(|r| (0..nodes).map(|i| entry(r, i) * if i == r { 3.0 } else { 1.0 }).collect())
            .collect();
        let air: Vec<f64> = (0..shapes).map(|r| 0.1 + 0.02 * r as f64).collect();
        let resistance: Vec<f64> = (0..shapes).map(|r| 5.0 + r as f64).collect();
        let k = 1.0 / 96_000.0;
        let cf: Vec<[f64; 4]> =
            (0..nodes).map(|i| [k * k / (1e-3 * (1.0 + 0.01 * i as f64)), 0.0, 0.0, 0.0]).collect();
        let ia: Vec<f64> = cf.iter().map(|a| a[0]).collect();
        let g: Vec<f64> = (0..nodes).map(|i| entry(i, 3) * 1e3).collect();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let threads = [2, 3, 5];
        for (volume, h2, mu) in [(None, 1.0, 0.0), (Some((0.7, 40.0)), 0.7, 40.0)] {
            let mut serial = manufactured_load(cols.clone(), air.clone(), resistance.clone());
            serial.prepare(k, &ia, volume).unwrap();
            let pools: Vec<_> = threads.iter().map(|&t| crate::pool::Pool::new(t).expect("workers start")).collect();
            let mut shared: Vec<ModalAirLoad> = pools
                .iter()
                .map(|pool| {
                    let mut load = serial.clone();
                    assert!(load.share_workers(pool));
                    load
                })
                .collect();
            let mut wp = vec![0.0; nodes];
            let mut w: Vec<f64> = (0..nodes).map(|i| 1e-6 * entry(i, 5)).collect();
            for step in 0..6 {
                if step == 3 {
                    w[7] += 1e-9; // not the last wn: U' w summed again
                }
                serial.load_rhs(&w, &wp, k);
                let start: Vec<f64> = (0..nodes).map(|i| 2.0 * w[i] - wp[i] + serial.rhs[i] * cf[i][0]).collect();
                let mut wn = start.clone();
                crate::solve_body_response(&cf, &g, true, h2, mu, Some(&mut serial), &mut wn, k);
                let b = serial.b.clone();
                // a second response in the same step, as a contact iteration makes: b is kept, y and corr are not
                let mut again: Vec<f64> = start.iter().map(|v| 0.5 * v).collect();
                crate::solve_body_response(&cf, &g, true, h2, mu, Some(&mut serial), &mut again, k);
                let heat = serial.radiated(&wn, k);
                for (load, t) in shared.iter_mut().zip(threads) {
                    let at = format!("step {step}, {t} threads, volume {volume:?}");
                    load.load_rhs(&w, &wp, k);
                    assert_eq!(bits(&load.rhs), bits(&serial.rhs), "rhs, {at}");
                    assert_eq!(bits(&load.p_wp), bits(&serial.p_wp), "U' wp, {at}");
                    let mut theirs = start.clone();
                    crate::solve_body_response(&cf, &g, true, h2, mu, Some(&mut *load), &mut theirs, k);
                    assert_eq!(bits(&theirs), bits(&wn), "response, {at}");
                    assert_eq!(bits(&load.b), bits(&b), "b, {at}");
                    let mut theirs: Vec<f64> = start.iter().map(|v| 0.5 * v).collect();
                    crate::solve_body_response(&cf, &g, true, h2, mu, Some(&mut *load), &mut theirs, k);
                    assert_eq!(bits(&theirs), bits(&again), "second response, {at}");
                    assert_eq!(load.radiated(&wn, k).to_bits(), heat.to_bits(), "heat, {at}");
                }
                (wp, w) = (w, wn);
            }
        }
    }
}
