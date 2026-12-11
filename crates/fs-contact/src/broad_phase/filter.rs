//! 4-layer robotics collision filter matching MuJoCo 4.1.1 semantics
//! (`engine_collision_driver.c`).
//!
//! Layers:
//! 1. **One-way bitmask**: `(contype_1 & conaffinity_2) != 0 || (contype_2 & conaffinity_1) != 0`.
//! 2. **Body topology & sleep**: skip same `weld_id`, skip both DOF-less
//!    (static/mocap), skip both sleeping, skip sleeping-vs-world-static while
//!    **retaining sleeping-vs-mocap** so kinematic motion wakes resting stacks,
//!    and skip parent-child weld links unless `filter_parent` is disabled.
//! 3. **Sorted `<exclude>` body-pair list**: `O(N + M)` merge scan over
//!    canonical `(hi, lo)` pairs.
//! 4. **Sorted explicit `<pair>` geom-pair list**: `O(N + M)` merge scan
//!    bypassing bitmask, `<exclude>`, weld, and parent-child filters while
//!    suppressing dynamic duplicate emission for the same geom pair.

#![forbid(unsafe_code)]

use core::ops::Range;

/// Canonical unordered pair of 32-bit identifiers `(hi, lo)` with `hi <= lo`.
///
/// Mirrors MuJoCo's `mjPacked32`: `hi` occupies the upper 32 bits of the
/// packed signature (`min(a, b)`) and `lo` occupies the lower 32 bits
/// (`max(a, b)`), so lexicographical order on `(hi, lo)` matches ascending
/// `u64` signature order and is invariant under argument swap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalPair {
    /// Smaller identifier (upper half of the 64-bit canonical signature).
    pub hi: u32,
    /// Larger identifier (lower half of the 64-bit canonical signature).
    pub lo: u32,
}

impl CanonicalPair {
    /// Construct a canonical pair with `hi = a.min(b)` and `lo = a.max(b)`.
    #[inline]
    #[must_use]
    pub const fn new(a: u32, b: u32) -> Self {
        if a <= b {
            Self { hi: a, lo: b }
        } else {
            Self { hi: b, lo: a }
        }
    }

    /// Packed 64-bit signature matching `(hi, lo)` ordering.
    #[inline]
    #[must_use]
    pub const fn signature(self) -> u64 {
        ((self.hi as u64) << 32) | (self.lo as u64)
    }

    /// Whether `id` is either endpoint of the pair.
    #[inline]
    #[must_use]
    pub const fn contains(self, id: u32) -> bool {
        self.hi == id || self.lo == id
    }
}

/// Sleep state of a rigid body (matching MuJoCo `mjtSleepState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SleepState {
    /// Awake and participating in dynamic simulation.
    #[default]
    Awake,
    /// Sleeping; skipped against other sleeping and world-static bodies,
    /// kept against awake dynamic bodies and mocap bodies.
    Asleep,
    /// Static world or kinematically scripted body with zero solver DOFs.
    Static,
}

/// Per-body filtering metadata consumed by [`CollisionFilter`] and SAP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyFilterState {
    /// Stable caller body identifier (unique within a broad-phase call).
    pub body_id: u32,
    /// Weld-group representative body ID (`0` denotes the static world).
    pub weld_id: u32,
    /// Weld-group representative of `weld_id`'s kinematic parent body
    /// (`body_weldid[body_parentid[weldbody]]` in MuJoCo; `0` if attached to world).
    pub parent_weld_id: u32,
    /// Velocity DOF count of this body's weld group (`0` for static & mocap).
    pub weld_dof_count: u32,
    /// True for a kinematically driven mocap body (`weld_id != 0`, `weld_dof_count == 0`).
    ///
    /// Sleeping dynamic bodies stay active against mocap bodies so motion wakes them.
    pub is_mocap: bool,
    /// Current sleep state.
    pub sleep_state: SleepState,
    /// Bitwise OR of `contype` across this body's collidable geoms.
    pub contype: u32,
    /// Bitwise OR of `conaffinity` across this body's collidable geoms.
    pub conaffinity: u32,
}

impl BodyFilterState {
    /// Convenience constructor for an awake, single-body dynamic entity attached to world.
    #[inline]
    #[must_use]
    pub const fn dynamic(body_id: u32, contype: u32, conaffinity: u32) -> Self {
        Self {
            body_id,
            weld_id: body_id,
            parent_weld_id: 0,
            weld_dof_count: 6,
            is_mocap: false,
            sleep_state: SleepState::Awake,
            contype,
            conaffinity,
        }
    }

    /// Convenience constructor for a static world-welded body (`weld_id = 0`, 0 DOFs).
    #[inline]
    #[must_use]
    pub const fn static_world(body_id: u32, contype: u32, conaffinity: u32) -> Self {
        Self {
            body_id,
            weld_id: 0,
            parent_weld_id: 0,
            weld_dof_count: 0,
            is_mocap: false,
            sleep_state: SleepState::Static,
            contype,
            conaffinity,
        }
    }

    /// Convenience constructor for a non-world mocap body (`weld_id = body_id`, 0 DOFs).
    #[inline]
    #[must_use]
    pub const fn mocap(body_id: u32, contype: u32, conaffinity: u32) -> Self {
        Self {
            body_id,
            weld_id: body_id,
            parent_weld_id: 0,
            weld_dof_count: 0,
            is_mocap: true,
            sleep_state: SleepState::Static,
            contype,
            conaffinity,
        }
    }

    /// Whether the body's aggregate mask permits any dynamic collision.
    #[inline]
    #[must_use]
    pub const fn is_collidable(&self) -> bool {
        is_collidable_mask(self.contype, self.conaffinity)
    }

    /// Whether the body is static and non-mocap (so sleeping bodies skip it).
    #[inline]
    #[must_use]
    pub const fn is_world_static(&self) -> bool {
        self.weld_id == 0 || (self.weld_dof_count == 0 && !self.is_mocap)
    }

    /// Whether the body is a non-world mocap body.
    #[inline]
    #[must_use]
    pub const fn is_active_mocap(&self) -> bool {
        self.is_mocap && self.weld_id != 0
    }

    /// Whether the body has DOFs and is awake (or sleep filtering is disabled).
    #[inline]
    #[must_use]
    pub const fn has_awake_dofs(&self, sleep_filter: bool) -> bool {
        self.weld_dof_count > 0 && (!sleep_filter || matches!(self.sleep_state, SleepState::Awake))
    }

    /// Whether the body marks SAP intervals as active (pairs where neither side
    /// is active are skipped directly in the sweep loop).
    #[inline]
    #[must_use]
    pub const fn is_active_for_sap(&self, sleep_filter: bool) -> bool {
        self.has_awake_dofs(sleep_filter) || (sleep_filter && self.is_active_mocap())
    }
}

/// One-way MuJoCo collision bitmask test.
///
/// Returns `true` iff `(contype_1 & conaffinity_2) != 0 || (contype_2 & conaffinity_1) != 0`.
/// When all four masks are zero (or one entity has both zero), returns `false`.
#[inline]
#[must_use]
pub const fn bitmask_allows(
    contype_1: u32,
    conaffinity_1: u32,
    contype_2: u32,
    conaffinity_2: u32,
) -> bool {
    (contype_1 & conaffinity_2) != 0 || (contype_2 & conaffinity_1) != 0
}

/// Returns `true` iff an entity has at least one nonzero `contype` or `conaffinity` bit.
#[inline]
#[must_use]
pub const fn is_collidable_mask(contype: u32, conaffinity: u32) -> bool {
    contype != 0 || conaffinity != 0
}

/// A body-pair `<exclude>` rule blocking dynamic collision between two bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyPairExclude(pub CanonicalPair);

impl BodyPairExclude {
    /// Construct a canonical body-pair exclusion.
    #[inline]
    #[must_use]
    pub const fn new(body_a: u32, body_b: u32) -> Self {
        Self(CanonicalPair::new(body_a, body_b))
    }

    /// Return the underlying canonical body pair.
    #[inline]
    #[must_use]
    pub const fn pair(self) -> CanonicalPair {
        self.0
    }
}

/// An explicit `<pair>` geom-pair override bypassing bitmask, `<exclude>`,
/// weld, and parent-child filters and suppressing duplicate dynamic emission.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairOverride {
    /// Canonical pair of body identifiers owning `geom_a` and `geom_b`.
    pub body_pair: CanonicalPair,
    /// Smaller geom identifier.
    pub geom_a: u32,
    /// Larger geom identifier.
    pub geom_b: u32,
    /// Optional explicit margin override `[m]` (must be finite and `>= 0.0`).
    pub margin_override: Option<f64>,
    /// Optional explicit gap override `[m]` (must be finite and `>= 0.0`).
    /// When combined with `margin_override`, spatial filtering uses
    /// `margin_eff + gap_eff` so setting `o_margin = 0` never drops per-geom or
    /// per-pair `gap` (MuJoCo `30ab43a`).
    pub gap_override: Option<f64>,
    /// Caller's stable index for this explicit `<pair>` entry.
    pub pair_index: u32,
}

/// Alias for [`PairOverride`] emphasizing explicit geom-pair declarations.
pub type ExplicitGeomPair = PairOverride;

impl PairOverride {
    /// Create a canonical explicit geom-pair override.
    #[inline]
    #[must_use]
    pub const fn new(body_1: u32, body_2: u32, geom_1: u32, geom_2: u32, pair_index: u32) -> Self {
        let (geom_a, geom_b) = if geom_1 <= geom_2 {
            (geom_1, geom_2)
        } else {
            (geom_2, geom_1)
        };
        Self {
            body_pair: CanonicalPair::new(body_1, body_2),
            geom_a,
            geom_b,
            margin_override: None,
            gap_override: None,
            pair_index,
        }
    }

    /// Attach an explicit margin override `[m]` for spatial filtering.
    #[inline]
    #[must_use]
    pub const fn with_margin(mut self, margin: f64) -> Self {
        self.margin_override = Some(margin);
        self
    }

    /// Attach an explicit gap override `[m]` for spatial filtering.
    #[inline]
    #[must_use]
    pub const fn with_gap(mut self, gap: f64) -> Self {
        self.gap_override = Some(gap);
        self
    }

    /// Canonical sort key `(body_hi, body_lo, geom_a, geom_b)`.
    #[inline]
    #[must_use]
    pub const fn sort_key(&self) -> (u32, u32, u32, u32) {
        (
            self.body_pair.hi,
            self.body_pair.lo,
            self.geom_a,
            self.geom_b,
        )
    }
}

/// Refusal when constructing or updating a [`CollisionFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterError {
    /// An explicit `<pair>` paired a geom with itself.
    SelfGeomPair {
        /// Offending geom identifier.
        geom_id: u32,
    },
    /// An explicit `<pair>` carried a negative or non-finite margin override.
    InvalidMargin {
        /// `pair_index` of the offending override.
        pair_index: u32,
    },
    /// Two explicit `<pair>` entries referenced the same unordered geom pair.
    DuplicateExplicitPair {
        /// Smaller geom identifier.
        geom_a: u32,
        /// Larger geom identifier.
        geom_b: u32,
    },
}

impl core::fmt::Display for FilterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SelfGeomPair { geom_id } => {
                write!(f, "explicit pair cannot pair geom {geom_id} with itself")
            }
            Self::InvalidMargin { pair_index } => {
                write!(
                    f,
                    "explicit pair {pair_index} has negative or non-finite margin override"
                )
            }
            Self::DuplicateExplicitPair { geom_a, geom_b } => {
                write!(f, "duplicate explicit pair for geoms ({geom_a}, {geom_b})")
            }
        }
    }
}

impl core::error::Error for FilterError {}

/// Output record of [`CollisionFilter::merge_body_pairs_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergedBodyPair {
    /// Canonical body pair `(hi, lo)`.
    pub pair: CanonicalPair,
    /// True if dynamic geom-pair checks (midphase/single-geom) should run for this body pair
    /// (i.e. it came from dynamic broad phase and was not suppressed by `<exclude>`).
    pub run_dynamic: bool,
    /// Start index into [`CollisionFilter::explicit_pairs`] matching `pair`.
    pub explicit_start: usize,
    /// Exclusive end index into [`CollisionFilter::explicit_pairs`] matching `pair`.
    pub explicit_end: usize,
}

impl MergedBodyPair {
    /// Slice index range of explicit `<pair>` entries for this body pair.
    #[inline]
    #[must_use]
    pub const fn explicit_range(&self) -> Range<usize> {
        self.explicit_start..self.explicit_end
    }
}

/// 4-layer robotics collision filter with sorted `<exclude>` and `<pair>` tables.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionFilter {
    filter_parent: bool,
    sleep_filter: bool,
    excludes: Vec<CanonicalPair>,
    explicit_pairs: Vec<PairOverride>,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self::new(true, false)
    }
}

impl CollisionFilter {
    /// Create a filter with empty `<exclude>` and `<pair>` tables.
    #[must_use]
    pub const fn new(filter_parent: bool, sleep_filter: bool) -> Self {
        Self {
            filter_parent,
            sleep_filter,
            excludes: Vec::new(),
            explicit_pairs: Vec::new(),
        }
    }

    /// Create and validate a filter with sorted `<exclude>` and explicit `<pair>` tables.
    ///
    /// Duplicate `<exclude>` entries are deduplicated. Duplicate explicit `<pair>`
    /// entries for the same unordered `(geom_a, geom_b)`, self-pairs, and invalid
    /// margins are refused with [`FilterError`].
    pub fn try_new(
        filter_parent: bool,
        sleep_filter: bool,
        excludes: &[BodyPairExclude],
        explicit_pairs: &[PairOverride],
    ) -> Result<Self, FilterError> {
        let mut filter = Self::new(filter_parent, sleep_filter).with_excludes(excludes);
        filter.set_explicit_pairs(explicit_pairs)?;
        Ok(filter)
    }

    /// Replace the `<exclude>` table (canonicalized, sorted, and deduplicated).
    #[must_use]
    pub fn with_excludes(mut self, excludes: &[BodyPairExclude]) -> Self {
        self.set_excludes(excludes);
        self
    }

    /// Mutably replace the `<exclude>` table (canonicalized, sorted, and deduplicated).
    pub fn set_excludes(&mut self, excludes: &[BodyPairExclude]) {
        self.excludes.clear();
        self.excludes.extend(
            excludes
                .iter()
                .map(|ex| CanonicalPair::new(ex.0.hi, ex.0.lo)),
        );
        self.excludes.sort_unstable();
        self.excludes.dedup();
    }

    /// Replace and validate the explicit `<pair>` override table.
    pub fn with_explicit_pairs(mut self, pairs: &[PairOverride]) -> Result<Self, FilterError> {
        self.set_explicit_pairs(pairs)?;
        Ok(self)
    }

    /// Mutably replace and validate the explicit `<pair>` override table.
    pub fn set_explicit_pairs(&mut self, pairs: &[PairOverride]) -> Result<(), FilterError> {
        let mut next = Vec::with_capacity(pairs.len());
        for &p in pairs {
            if p.geom_a == p.geom_b {
                return Err(FilterError::SelfGeomPair { geom_id: p.geom_a });
            }
            if let Some(m) = p.margin_override
                && (!m.is_finite() || m < 0.0)
            {
                return Err(FilterError::InvalidMargin {
                    pair_index: p.pair_index,
                });
            }
            if let Some(g) = p.gap_override
                && (!g.is_finite() || g < 0.0)
            {
                return Err(FilterError::InvalidMargin {
                    pair_index: p.pair_index,
                });
            }
            let (geom_a, geom_b) = if p.geom_a <= p.geom_b {
                (p.geom_a, p.geom_b)
            } else {
                (p.geom_b, p.geom_a)
            };
            next.push(PairOverride {
                body_pair: CanonicalPair::new(p.body_pair.hi, p.body_pair.lo),
                geom_a,
                geom_b,
                margin_override: p.margin_override,
                gap_override: p.gap_override,
                pair_index: p.pair_index,
            });
        }
        next.sort_unstable_by_key(|p| (p.geom_a, p.geom_b, p.pair_index));
        for win in next.windows(2) {
            if win[0].geom_a == win[1].geom_a && win[0].geom_b == win[1].geom_b {
                return Err(FilterError::DuplicateExplicitPair {
                    geom_a: win[0].geom_a,
                    geom_b: win[0].geom_b,
                });
            }
        }
        next.sort_unstable_by_key(PairOverride::sort_key);
        self.explicit_pairs = next;
        Ok(())
    }

    /// Whether parent-child weld links are filtered out for dynamic pairs.
    #[inline]
    #[must_use]
    pub const fn filter_parent(&self) -> bool {
        self.filter_parent
    }

    /// Toggle parent-child weld link filtering.
    #[inline]
    pub const fn set_filter_parent(&mut self, enabled: bool) {
        self.filter_parent = enabled;
    }

    /// Whether sleep filtering is enabled.
    #[inline]
    #[must_use]
    pub const fn sleep_filter(&self) -> bool {
        self.sleep_filter
    }

    /// Toggle sleep filtering.
    #[inline]
    pub const fn set_sleep_filter(&mut self, enabled: bool) {
        self.sleep_filter = enabled;
    }

    /// Canonical sorted, deduplicated `<exclude>` body pairs.
    #[inline]
    #[must_use]
    pub fn excludes(&self) -> &[CanonicalPair] {
        &self.excludes
    }

    /// Canonical sorted explicit `<pair>` geom-pair overrides, ordered by
    /// `(body_pair.hi, body_pair.lo, geom_a, geom_b)`.
    #[inline]
    #[must_use]
    pub fn explicit_pairs(&self) -> &[PairOverride] {
        &self.explicit_pairs
    }

    /// Layer 2 body-pair filter (weld, both DOF-less, sleep, parent-child),
    /// matching MuJoCo `filterBodyPair` (`engine_collision_driver.c:515-557`).
    ///
    /// Returns `true` when the pair is **allowed** to proceed.
    #[inline]
    #[must_use]
    pub const fn allows_body_pair_topology(
        &self,
        a: &BodyFilterState,
        b: &BodyFilterState,
    ) -> bool {
        // Same body or welded into the same rigid group.
        if a.body_id == b.body_id || a.weld_id == b.weld_id {
            return false;
        }

        // Both DOF-less (static-static, static-mocap, mocap-mocap): no forces can act.
        if a.weld_dof_count == 0 && b.weld_dof_count == 0 {
            return false;
        }

        // Sleep filtering: skip sleeping-sleeping and sleeping-vs-world-static,
        // while keeping sleeping-vs-mocap so kinematic motion wakes resting trees.
        if self.sleep_filter {
            let asleep_a = matches!(a.sleep_state, SleepState::Asleep);
            let asleep_b = matches!(b.sleep_state, SleepState::Asleep);
            if asleep_a && asleep_b {
                return false;
            }
            if (asleep_a && b.is_world_static()) || (asleep_b && a.is_world_static()) {
                return false;
            }
        }

        // Parent-child weld skip (world-attached bodies with weld_id == 0 are NOT skipped).
        if self.filter_parent
            && a.weld_id != 0
            && b.weld_id != 0
            && (a.weld_id == b.parent_weld_id || b.weld_id == a.parent_weld_id)
        {
            return false;
        }

        true
    }

    /// Layers 1 + 2 combined: topology/sleep check plus one-way aggregate bitmask.
    #[inline]
    #[must_use]
    pub const fn allows_body_pair(&self, a: &BodyFilterState, b: &BodyFilterState) -> bool {
        self.allows_body_pair_topology(a, b)
            && bitmask_allows(a.contype, a.conaffinity, b.contype, b.conaffinity)
    }

    /// Sleep gate for an explicit `<pair>` override.
    ///
    /// When `sleep_filter` is disabled, explicit pairs always bypass all filters.
    /// When `sleep_filter` is enabled, explicit pairs stay active when either body
    /// is awake with DOFs OR when a sleeping body meets a non-world mocap body.
    #[inline]
    #[must_use]
    pub const fn allows_explicit_pair_sleep(
        &self,
        a: &BodyFilterState,
        b: &BodyFilterState,
    ) -> bool {
        if !self.sleep_filter {
            return true;
        }
        if a.has_awake_dofs(true) || b.has_awake_dofs(true) {
            return true;
        }
        let asleep_a = matches!(a.sleep_state, SleepState::Asleep);
        let asleep_b = matches!(b.sleep_state, SleepState::Asleep);
        (asleep_a && b.is_active_mocap()) || (asleep_b && a.is_active_mocap())
    }

    /// Point query whether a body pair is in the sorted `<exclude>` list.
    #[inline]
    #[must_use]
    pub fn is_excluded(&self, pair: CanonicalPair) -> bool {
        self.excludes.binary_search(&pair).is_ok()
    }

    /// `O(N + M)` merge scan combining sorted, deduplicated dynamic body pairs
    /// with the sorted `<exclude>` and explicit `<pair>` tables.
    ///
    /// Zero heap allocations once `out` has sufficient capacity.
    ///
    /// Guarantees:
    /// - Emitted [`MergedBodyPair`] records are strictly ascending by `pair`.
    /// - Every dynamic pair in `excludes` has `run_dynamic = false` (and is omitted
    ///   entirely unless an explicit `<pair>` exists on the same body pair).
    /// - Every explicit `<pair>` is covered exactly once, even when its owning body
    ///   pair was excluded, filtered out by bitmask/parent-child, or absent from
    ///   `sorted_dynamic`.
    pub fn merge_body_pairs_into(
        &self,
        sorted_dynamic: &[CanonicalPair],
        out: &mut Vec<MergedBodyPair>,
    ) {
        out.clear();
        let excludes = &self.excludes;
        let explicit = &self.explicit_pairs;
        let mut ex_idx = 0usize;
        let mut pair_idx = 0usize;
        let mut last_sig: Option<u64> = None;

        for &bp in sorted_dynamic {
            let sig = bp.signature();
            if last_sig == Some(sig) {
                continue;
            }
            last_sig = Some(sig);

            // Emit any explicit-only body pairs strictly before `bp`.
            while pair_idx < explicit.len() && explicit[pair_idx].body_pair.signature() < sig {
                let ep_bp = explicit[pair_idx].body_pair;
                let start = pair_idx;
                while pair_idx < explicit.len() && explicit[pair_idx].body_pair == ep_bp {
                    pair_idx += 1;
                }
                out.push(MergedBodyPair {
                    pair: ep_bp,
                    run_dynamic: false,
                    explicit_start: start,
                    explicit_end: pair_idx,
                });
            }

            // Collect explicit overrides sharing body pair `bp`.
            let explicit_start = pair_idx;
            while pair_idx < explicit.len() && explicit[pair_idx].body_pair == bp {
                pair_idx += 1;
            }
            let explicit_end = pair_idx;

            // Advance `<exclude>` cursor to `bp`.
            while ex_idx < excludes.len() && excludes[ex_idx].signature() < sig {
                ex_idx += 1;
            }
            let excluded = ex_idx < excludes.len() && excludes[ex_idx] == bp;
            let run_dynamic = !excluded;

            if run_dynamic || explicit_start < explicit_end {
                out.push(MergedBodyPair {
                    pair: bp,
                    run_dynamic,
                    explicit_start,
                    explicit_end,
                });
            }
        }

        // Emit trailing explicit-only body pairs after the last dynamic pair.
        while pair_idx < explicit.len() {
            let ep_bp = explicit[pair_idx].body_pair;
            let start = pair_idx;
            while pair_idx < explicit.len() && explicit[pair_idx].body_pair == ep_bp {
                pair_idx += 1;
            }
            out.push(MergedBodyPair {
                pair: ep_bp,
                run_dynamic: false,
                explicit_start: start,
                explicit_end: pair_idx,
            });
        }
    }
}

/// Returns `true` iff unordered `(geom_1, geom_2)` is present in a slice of
/// [`PairOverride`] entries for a single body pair (sorted by `(geom_a, geom_b)`).
#[inline]
#[must_use]
pub fn is_geom_pair_in_slice(explicit_slice: &[PairOverride], geom_1: u32, geom_2: u32) -> bool {
    if explicit_slice.is_empty() {
        return false;
    }
    let (ga, gb) = if geom_1 <= geom_2 {
        (geom_1, geom_2)
    } else {
        (geom_2, geom_1)
    };
    if explicit_slice.len() <= 8 {
        explicit_slice
            .iter()
            .any(|p| p.geom_a == ga && p.geom_b == gb)
    } else {
        explicit_slice
            .binary_search_by_key(&(ga, gb), |p| (p.geom_a, p.geom_b))
            .is_ok()
    }
}
