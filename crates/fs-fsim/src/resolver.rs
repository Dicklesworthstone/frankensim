//! Transactional semantic attach option conflict resolver (Round-2 L4,
//! modeled on MuJoCo 4.1.1 `src/user/user_resolver.cc`).
//!
//! When independently authored `.fsim` assemblies (for example a kitchen scene
//! with `timestep = 0.002 s, iterations = 50` and a dexterous gripper with
//! `timestep = 0.001 s, iterations = 100`) are attached via `(attach ...)`,
//! blind last-writer-wins overwrites silently corrupt solver tolerances or
//! physical constants.
//!
//! [`resolve_attach_options`] tracks an explicit per-field `authored` bitmask
//! and evaluates every option in a single transactional pass:
//! - [`OptionMergeRule::Min`]: stricter numeric value wins (`timestep`, tolerances).
//! - [`OptionMergeRule::Max`]: larger iteration/budget cap wins (`iterations`, etc.).
//! - [`OptionMergeRule::BitOr`]: union of enable/disable feature flags.
//! - [`OptionMergeRule::RequireEqual`]: incompatible physical settings (`gravity`,
//!   `integrator`, `cone`, `impratio`) fail closed even under `ConflictPolicy::Merge`.
//!
//! All mutations are staged into a candidate copy and committed atomically **only**
//! if zero conflicts occurred; any error leaves the parent option set completely
//! untouched.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, `wasm32`-clean, zero `HashMap`/`HashSet`.

#![forbid(unsafe_code)]

use core::fmt;

use crate::authoring::ConflictPolicy;

/// Merge policy governing how two explicitly authored differing values combine
/// under [`ConflictPolicy::Merge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionMergeRule {
    /// Adopt the stricter (smaller) numeric value (e.g. `timestep`, solver tolerances).
    Min,
    /// Adopt the more generous (larger) numeric value (e.g. iteration caps).
    Max,
    /// Combine bitmasks via bitwise OR (`parent | child`).
    BitOr,
    /// Incompatible physics settings must match; differ fails closed even under `Merge`.
    RequireEqual,
}

/// Bitmask indices tracking which fields of [`AttachOptionSet`] were explicitly authored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OptionField {
    /// Simulation timestep `[s]` (`Min`).
    Timestep = 0,
    /// Primary solver tolerance (`Min`).
    Tolerance = 1,
    /// Linesearch slope tolerance (`Min`).
    LsTolerance = 2,
    /// Proximal noslip outer tolerance (`Min`).
    NoslipTolerance = 3,
    /// Continuous collision detection tolerance (`Min`).
    CcdTolerance = 4,
    /// Primary solver iteration cap (`Max`).
    Iterations = 5,
    /// Linesearch evaluation cap (`Max`).
    LsIterations = 6,
    /// Proximal noslip outer iteration cap (`Max`).
    NoslipIterations = 7,
    /// CCD iteration cap (`Max`).
    CcdIterations = 8,
    /// Gravitational acceleration vector `[m/s^2]` (`RequireEqual`).
    Gravity = 9,
    /// Time integrator identifier (`RequireEqual`).
    Integrator = 10,
    /// Friction cone encoding identifier (`RequireEqual`).
    Cone = 11,
    /// Normal-to-tangential impedance ratio (`RequireEqual`).
    Impratio = 12,
    /// Bitmask of explicitly enabled solver/physics features (`BitOr`).
    EnableFlags = 13,
    /// Bitmask of explicitly disabled solver/physics features (`BitOr`).
    DisableFlags = 14,
}

impl OptionField {
    /// Bitmask bit corresponding to this field.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1_u64 << (self as u8)
    }

    /// Canonical field name for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Timestep => "timestep",
            Self::Tolerance => "tolerance",
            Self::LsTolerance => "ls_tolerance",
            Self::NoslipTolerance => "noslip_tolerance",
            Self::CcdTolerance => "ccd_tolerance",
            Self::Iterations => "iterations",
            Self::LsIterations => "ls_iterations",
            Self::NoslipIterations => "noslip_iterations",
            Self::CcdIterations => "ccd_iterations",
            Self::Gravity => "gravity",
            Self::Integrator => "integrator",
            Self::Cone => "cone",
            Self::Impratio => "impratio",
            Self::EnableFlags => "enable_flags",
            Self::DisableFlags => "disable_flags",
        }
    }

    /// Semantic merge rule applied under [`ConflictPolicy::Merge`].
    #[must_use]
    pub const fn merge_rule(self) -> OptionMergeRule {
        match self {
            Self::Timestep
            | Self::Tolerance
            | Self::LsTolerance
            | Self::NoslipTolerance
            | Self::CcdTolerance => OptionMergeRule::Min,
            Self::Iterations
            | Self::LsIterations
            | Self::NoslipIterations
            | Self::CcdIterations => OptionMergeRule::Max,
            Self::EnableFlags | Self::DisableFlags => OptionMergeRule::BitOr,
            Self::Gravity | Self::Integrator | Self::Cone | Self::Impratio => {
                OptionMergeRule::RequireEqual
            }
        }
    }
}

/// Authored-tracked simulation options attached to a `.fsim` assembly or sub-assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct AttachOptionSet {
    /// Simulation timestep `[s]` (default `0.002`).
    pub timestep: f64,
    /// Primary constraint solver tolerance (default `1e-8`).
    pub tolerance: f64,
    /// Linesearch slope tolerance (default `0.01`).
    pub ls_tolerance: f64,
    /// Proximal noslip outer tolerance (default `1e-6`).
    pub noslip_tolerance: f64,
    /// Continuous collision detection tolerance (default `1e-6`).
    pub ccd_tolerance: f64,
    /// Primary solver iteration budget (default `100`).
    pub iterations: u32,
    /// Linesearch evaluation budget (default `50`).
    pub ls_iterations: u32,
    /// Proximal noslip outer iteration budget (default `0`).
    pub noslip_iterations: u32,
    /// CCD iteration budget (default `50`).
    pub ccd_iterations: u32,
    /// World gravity vector `[m/s^2]` (default `[0.0, 0.0, -9.81]`).
    pub gravity: [f64; 3],
    /// Integrator name (default `"implicitfast"`).
    pub integrator: String,
    /// Friction cone encoding name (default `"elliptic"`).
    pub cone: String,
    /// Normal-to-tangential impedance ratio (default `1.0`).
    pub impratio: f64,
    /// Enabled optional physics/solver feature flags (default `0`).
    pub enable_flags: u64,
    /// Disabled optional physics/solver feature flags (default `0`).
    pub disable_flags: u64,
    /// Explicit authored bitmask indexed by [`OptionField::bit`].
    authored_mask: u64,
}

impl Default for AttachOptionSet {
    fn default() -> Self {
        Self {
            timestep: 0.002,
            tolerance: 1.0e-8,
            ls_tolerance: 0.01,
            noslip_tolerance: 1.0e-6,
            ccd_tolerance: 1.0e-6,
            iterations: 100,
            ls_iterations: 50,
            noslip_iterations: 0,
            ccd_iterations: 50,
            gravity: [0.0, 0.0, -9.81],
            integrator: "implicitfast".to_owned(),
            cone: "elliptic".to_owned(),
            impratio: 1.0,
            enable_flags: 0,
            disable_flags: 0,
            authored_mask: 0,
        }
    }
}

impl AttachOptionSet {
    /// Return whether `field` was explicitly marked authored.
    #[must_use]
    pub const fn is_authored(&self, field: OptionField) -> bool {
        (self.authored_mask & field.bit()) != 0
    }

    /// Raw authored bitmask.
    #[must_use]
    pub const fn authored_mask(&self) -> u64 {
        self.authored_mask
    }

    /// Explicitly mark `field` as authored.
    pub fn mark_authored(&mut self, field: OptionField) {
        self.authored_mask |= field.bit();
    }

    /// Bitwise equality across every option value and the authored bitmask
    /// (canonicalizing `-0.0` to `+0.0`).
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        let eq_f64 = |a: f64, b: f64| {
            let ca = if a == 0.0 { 0.0_f64 } else { a };
            let cb = if b == 0.0 { 0.0_f64 } else { b };
            ca.to_bits() == cb.to_bits()
        };
        self.authored_mask == other.authored_mask
            && eq_f64(self.timestep, other.timestep)
            && eq_f64(self.tolerance, other.tolerance)
            && eq_f64(self.ls_tolerance, other.ls_tolerance)
            && eq_f64(self.noslip_tolerance, other.noslip_tolerance)
            && eq_f64(self.ccd_tolerance, other.ccd_tolerance)
            && self.iterations == other.iterations
            && self.ls_iterations == other.ls_iterations
            && self.noslip_iterations == other.noslip_iterations
            && self.ccd_iterations == other.ccd_iterations
            && eq_f64(self.gravity[0], other.gravity[0])
            && eq_f64(self.gravity[1], other.gravity[1])
            && eq_f64(self.gravity[2], other.gravity[2])
            && self.integrator == other.integrator
            && self.cone == other.cone
            && eq_f64(self.impratio, other.impratio)
            && self.enable_flags == other.enable_flags
            && self.disable_flags == other.disable_flags
    }

    /// Set `timestep` and mark it authored.
    #[must_use]
    pub fn with_timestep(mut self, timestep: f64) -> Self {
        self.timestep = timestep;
        self.mark_authored(OptionField::Timestep);
        self
    }

    /// Set `tolerance` and mark it authored.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self.mark_authored(OptionField::Tolerance);
        self
    }

    /// Set `ls_tolerance` and mark it authored.
    #[must_use]
    pub fn with_ls_tolerance(mut self, ls_tolerance: f64) -> Self {
        self.ls_tolerance = ls_tolerance;
        self.mark_authored(OptionField::LsTolerance);
        self
    }

    /// Set `noslip_tolerance` and mark it authored.
    #[must_use]
    pub fn with_noslip_tolerance(mut self, noslip_tolerance: f64) -> Self {
        self.noslip_tolerance = noslip_tolerance;
        self.mark_authored(OptionField::NoslipTolerance);
        self
    }

    /// Set `ccd_tolerance` and mark it authored.
    #[must_use]
    pub fn with_ccd_tolerance(mut self, ccd_tolerance: f64) -> Self {
        self.ccd_tolerance = ccd_tolerance;
        self.mark_authored(OptionField::CcdTolerance);
        self
    }

    /// Set `iterations` and mark it authored.
    #[must_use]
    pub fn with_iterations(mut self, iterations: u32) -> Self {
        self.iterations = iterations;
        self.mark_authored(OptionField::Iterations);
        self
    }

    /// Set `ls_iterations` and mark it authored.
    #[must_use]
    pub fn with_ls_iterations(mut self, ls_iterations: u32) -> Self {
        self.ls_iterations = ls_iterations;
        self.mark_authored(OptionField::LsIterations);
        self
    }

    /// Set `noslip_iterations` and mark it authored.
    #[must_use]
    pub fn with_noslip_iterations(mut self, noslip_iterations: u32) -> Self {
        self.noslip_iterations = noslip_iterations;
        self.mark_authored(OptionField::NoslipIterations);
        self
    }

    /// Set `ccd_iterations` and mark it authored.
    #[must_use]
    pub fn with_ccd_iterations(mut self, ccd_iterations: u32) -> Self {
        self.ccd_iterations = ccd_iterations;
        self.mark_authored(OptionField::CcdIterations);
        self
    }

    /// Set `gravity` and mark it authored.
    #[must_use]
    pub fn with_gravity(mut self, gravity: [f64; 3]) -> Self {
        self.gravity = gravity;
        self.mark_authored(OptionField::Gravity);
        self
    }

    /// Set `integrator` and mark it authored.
    #[must_use]
    pub fn with_integrator(mut self, integrator: impl Into<String>) -> Self {
        self.integrator = integrator.into();
        self.mark_authored(OptionField::Integrator);
        self
    }

    /// Set `cone` and mark it authored.
    #[must_use]
    pub fn with_cone(mut self, cone: impl Into<String>) -> Self {
        self.cone = cone.into();
        self.mark_authored(OptionField::Cone);
        self
    }

    /// Set `impratio` and mark it authored.
    #[must_use]
    pub fn with_impratio(mut self, impratio: f64) -> Self {
        self.impratio = impratio;
        self.mark_authored(OptionField::Impratio);
        self
    }

    /// Set `enable_flags` and mark it authored.
    #[must_use]
    pub fn with_enable_flags(mut self, flags: u64) -> Self {
        self.enable_flags = flags;
        self.mark_authored(OptionField::EnableFlags);
        self
    }

    /// Set `disable_flags` and mark it authored.
    #[must_use]
    pub fn with_disable_flags(mut self, flags: u64) -> Self {
        self.disable_flags = flags;
        self.mark_authored(OptionField::DisableFlags);
        self
    }
}

/// Non-fatal resolution diagnostic emitted when a child option is adopted, merged, or ignored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveWarning {
    /// Option field involved.
    pub field: OptionField,
    /// Human-readable description of parent/child values and action taken.
    pub message: String,
}

/// Fatal semantic conflict refusing an attach merge without mutating the parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveConflict {
    /// Conflicting option field.
    pub field: OptionField,
    /// Merge rule governing this field.
    pub rule: OptionMergeRule,
    /// Human-readable description of parent and child values.
    pub message: String,
}

/// Successful transactional resolution report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveReport {
    /// Non-fatal diagnostics recorded during resolution.
    pub warnings: Vec<ResolveWarning>,
    /// Fields adopted from child where parent had only the default.
    pub adopted_fields: Vec<OptionField>,
    /// Fields semantically merged (`Min`, `Max`, or `BitOr`) where both authored distinct values.
    pub merged_fields: Vec<OptionField>,
}

/// Refusal error returned when one or more fields cannot be resolved; parent state
/// is guaranteed completely unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveError {
    /// Every fatal conflict discovered across all option fields.
    pub conflicts: Vec<ResolveConflict>,
    /// Non-fatal warnings discovered alongside conflicts.
    pub warnings: Vec<ResolveWarning>,
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "attach option resolution failed with {} conflict(s): ",
            self.conflicts.len()
        )?;
        for (i, c) in self.conflicts.iter().enumerate() {
            if i > 0 {
                write!(f, "; ")?;
            }
            write!(f, "{}", c.message)?;
        }
        Ok(())
    }
}

impl std::error::Error for ResolveError {}

/// Transactionally resolve `child` options into `parent` under `mode`.
///
/// Follows MuJoCo `user_resolver.cc` semantics:
/// 1. Unauthored child fields equal to defaults are ignored.
/// 2. Equal parent/child values succeed silently (promoting parent's authored bit under `Merge`).
/// 3. If only child authored a field: `Merge` adopts it (with warning); `Warn`/`Error` keep
///    parent's default (with warning).
/// 4. If both authored distinct values:
///    - `Error` records a conflict;
///    - `Warn` keeps parent's value (with warning);
///    - `Merge` applies `field.merge_rule()` (`Min`, `Max`, `BitOr`), or records a conflict
///      when the rule is `RequireEqual` (e.g. differing `gravity` or `integrator`).
/// 5. If ANY conflict occurred (or any float field is non-finite), returns `Err(ResolveError)`
///    with **zero mutation** applied to `parent`.
///
/// # Errors
/// Returns [`ResolveError`] listing every fatal conflict while leaving `parent` untouched.
pub fn resolve_attach_options(
    mode: ConflictPolicy,
    parent: &mut AttachOptionSet,
    child: &AttachOptionSet,
) -> Result<ResolveReport, ResolveError> {
    let defaults = AttachOptionSet::default();
    let mut staged = parent.clone();
    let mut state = ResolverState::default();

    resolve_f64(
        mode,
        OptionField::Timestep,
        &mut staged.timestep,
        child.timestep,
        defaults.timestep,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_f64(
        mode,
        OptionField::Tolerance,
        &mut staged.tolerance,
        child.tolerance,
        defaults.tolerance,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_f64(
        mode,
        OptionField::LsTolerance,
        &mut staged.ls_tolerance,
        child.ls_tolerance,
        defaults.ls_tolerance,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_f64(
        mode,
        OptionField::NoslipTolerance,
        &mut staged.noslip_tolerance,
        child.noslip_tolerance,
        defaults.noslip_tolerance,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_f64(
        mode,
        OptionField::CcdTolerance,
        &mut staged.ccd_tolerance,
        child.ccd_tolerance,
        defaults.ccd_tolerance,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_u32(
        mode,
        OptionField::Iterations,
        &mut staged.iterations,
        child.iterations,
        defaults.iterations,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_u32(
        mode,
        OptionField::LsIterations,
        &mut staged.ls_iterations,
        child.ls_iterations,
        defaults.ls_iterations,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_u32(
        mode,
        OptionField::NoslipIterations,
        &mut staged.noslip_iterations,
        child.noslip_iterations,
        defaults.noslip_iterations,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_u32(
        mode,
        OptionField::CcdIterations,
        &mut staged.ccd_iterations,
        child.ccd_iterations,
        defaults.ccd_iterations,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_vec3_eq(
        mode,
        OptionField::Gravity,
        &mut staged.gravity,
        child.gravity,
        defaults.gravity,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_str_eq(
        mode,
        OptionField::Integrator,
        &mut staged.integrator,
        &child.integrator,
        &defaults.integrator,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_str_eq(
        mode,
        OptionField::Cone,
        &mut staged.cone,
        &child.cone,
        &defaults.cone,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_f64(
        mode,
        OptionField::Impratio,
        &mut staged.impratio,
        child.impratio,
        defaults.impratio,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_flags(
        mode,
        OptionField::EnableFlags,
        &mut staged.enable_flags,
        child.enable_flags,
        defaults.enable_flags,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );
    resolve_flags(
        mode,
        OptionField::DisableFlags,
        &mut staged.disable_flags,
        child.disable_flags,
        defaults.disable_flags,
        &mut staged.authored_mask,
        child.authored_mask,
        &mut state,
    );

    if !state.conflicts.is_empty() {
        return Err(ResolveError {
            conflicts: state.conflicts,
            warnings: state.warnings,
        });
    }

    *parent = staged;
    Ok(ResolveReport {
        warnings: state.warnings,
        adopted_fields: state.adopted_fields,
        merged_fields: state.merged_fields,
    })
}

#[derive(Default)]
struct ResolverState {
    conflicts: Vec<ResolveConflict>,
    warnings: Vec<ResolveWarning>,
    adopted_fields: Vec<OptionField>,
    merged_fields: Vec<OptionField>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_f64(
    mode: ConflictPolicy,
    field: OptionField,
    pval: &mut f64,
    cval: f64,
    dval: f64,
    parent_mask: &mut u64,
    child_mask: u64,
    state: &mut ResolverState,
) {
    let bit = field.bit();
    let rule = field.merge_rule();
    if !pval.is_finite() || !cval.is_finite() {
        state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: format!("{}: non-finite value (parent={pval}, child={cval})", field.name()),
        });
        return;
    }
    let child_authored = (child_mask & bit) != 0 || cval != dval;
    if !child_authored {
        return;
    }
    let parent_authored = (*parent_mask & bit) != 0 || *pval != dval;
    if *pval == cval {
        if (*parent_mask & bit) == 0 && mode == ConflictPolicy::Merge {
            *parent_mask |= bit;
        }
        return;
    }
    let prefix = format!(
        "{}: parent has {}{}, child has {cval}",
        field.name(),
        *pval,
        if parent_authored { "" } else { " (default)" }
    );
    if !parent_authored {
        if mode == ConflictPolicy::Merge {
            *pval = cval;
            *parent_mask |= bit;
            state.adopted_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, adopting child value"),
            });
        } else {
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, keeping parent value"),
            });
        }
        return;
    }
    match mode {
        ConflictPolicy::Warn => state.warnings.push(ResolveWarning {
            field,
            message: format!("{prefix}, keeping parent value"),
        }),
        ConflictPolicy::Error => state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: prefix,
        }),
        ConflictPolicy::Merge => match rule {
            OptionMergeRule::Min => {
                let merged = (*pval).min(cval);
                let action = if merged == cval {
                    "taking the minimum"
                } else {
                    "keeping parent value (the minimum)"
                };
                *pval = merged;
                *parent_mask |= bit;
                state.merged_fields.push(field);
                state.warnings.push(ResolveWarning {
                    field,
                    message: format!("{prefix}, {action}"),
                });
            }
            OptionMergeRule::Max => {
                let merged = (*pval).max(cval);
                let action = if merged == cval {
                    "taking the maximum"
                } else {
                    "keeping parent value (the maximum)"
                };
                *pval = merged;
                *parent_mask |= bit;
                state.merged_fields.push(field);
                state.warnings.push(ResolveWarning {
                    field,
                    message: format!("{prefix}, {action}"),
                });
            }
            OptionMergeRule::RequireEqual | OptionMergeRule::BitOr => {
                state.conflicts.push(ResolveConflict {
                    field,
                    rule,
                    message: prefix,
                });
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_u32(
    mode: ConflictPolicy,
    field: OptionField,
    pval: &mut u32,
    cval: u32,
    dval: u32,
    parent_mask: &mut u64,
    child_mask: u64,
    state: &mut ResolverState,
) {
    let bit = field.bit();
    let rule = field.merge_rule();
    let child_authored = (child_mask & bit) != 0 || cval != dval;
    if !child_authored {
        return;
    }
    let parent_authored = (*parent_mask & bit) != 0 || *pval != dval;
    if *pval == cval {
        if (*parent_mask & bit) == 0 && mode == ConflictPolicy::Merge {
            *parent_mask |= bit;
        }
        return;
    }
    let prefix = format!(
        "{}: parent has {}{}, child has {cval}",
        field.name(),
        *pval,
        if parent_authored { "" } else { " (default)" }
    );
    if !parent_authored {
        if mode == ConflictPolicy::Merge {
            *pval = cval;
            *parent_mask |= bit;
            state.adopted_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, adopting child value"),
            });
        } else {
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, keeping parent value"),
            });
        }
        return;
    }
    match mode {
        ConflictPolicy::Warn => state.warnings.push(ResolveWarning {
            field,
            message: format!("{prefix}, keeping parent value"),
        }),
        ConflictPolicy::Error => state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: prefix,
        }),
        ConflictPolicy::Merge => match rule {
            OptionMergeRule::Min => {
                *pval = (*pval).min(cval);
                *parent_mask |= bit;
                state.merged_fields.push(field);
                state.warnings.push(ResolveWarning {
                    field,
                    message: format!("{prefix}, taking the minimum ({})", *pval),
                });
            }
            OptionMergeRule::Max => {
                *pval = (*pval).max(cval);
                *parent_mask |= bit;
                state.merged_fields.push(field);
                state.warnings.push(ResolveWarning {
                    field,
                    message: format!("{prefix}, taking the maximum ({})", *pval),
                });
            }
            OptionMergeRule::RequireEqual | OptionMergeRule::BitOr => {
                state.conflicts.push(ResolveConflict {
                    field,
                    rule,
                    message: prefix,
                });
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_vec3_eq(
    mode: ConflictPolicy,
    field: OptionField,
    pval: &mut [f64; 3],
    cval: [f64; 3],
    dval: [f64; 3],
    parent_mask: &mut u64,
    child_mask: u64,
    state: &mut ResolverState,
) {
    let bit = field.bit();
    let rule = field.merge_rule();
    if pval.iter().any(|v| !v.is_finite()) || cval.iter().any(|v| !v.is_finite()) {
        state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: format!("{}: non-finite vector", field.name()),
        });
        return;
    }
    let child_authored = (child_mask & bit) != 0 || cval != dval;
    if !child_authored {
        return;
    }
    let parent_authored = (*parent_mask & bit) != 0 || *pval != dval;
    if *pval == cval {
        if (*parent_mask & bit) == 0 && mode == ConflictPolicy::Merge {
            *parent_mask |= bit;
        }
        return;
    }
    let prefix = format!(
        "{}: parent has {:?}{}, child has {:?}",
        field.name(),
        *pval,
        if parent_authored { "" } else { " (default)" },
        cval
    );
    if !parent_authored {
        if mode == ConflictPolicy::Merge {
            *pval = cval;
            *parent_mask |= bit;
            state.adopted_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, adopting child value"),
            });
        } else {
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, keeping parent value"),
            });
        }
        return;
    }
    match mode {
        ConflictPolicy::Warn => state.warnings.push(ResolveWarning {
            field,
            message: format!("{prefix}, keeping parent value"),
        }),
        ConflictPolicy::Error | ConflictPolicy::Merge => state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: prefix,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_str_eq(
    mode: ConflictPolicy,
    field: OptionField,
    pval: &mut String,
    cval: &str,
    dval: &str,
    parent_mask: &mut u64,
    child_mask: u64,
    state: &mut ResolverState,
) {
    let bit = field.bit();
    let rule = field.merge_rule();
    let child_authored = (child_mask & bit) != 0 || cval != dval;
    if !child_authored {
        return;
    }
    let parent_authored = (*parent_mask & bit) != 0 || pval.as_str() != dval;
    if pval.as_str() == cval {
        if (*parent_mask & bit) == 0 && mode == ConflictPolicy::Merge {
            *parent_mask |= bit;
        }
        return;
    }
    let prefix = format!(
        "{}: parent has `{}`{}, child has `{cval}`",
        field.name(),
        pval,
        if parent_authored { "" } else { " (default)" }
    );
    if !parent_authored {
        if mode == ConflictPolicy::Merge {
            pval.clear();
            pval.push_str(cval);
            *parent_mask |= bit;
            state.adopted_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, adopting child value"),
            });
        } else {
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, keeping parent value"),
            });
        }
        return;
    }
    match mode {
        ConflictPolicy::Warn => state.warnings.push(ResolveWarning {
            field,
            message: format!("{prefix}, keeping parent value"),
        }),
        ConflictPolicy::Error | ConflictPolicy::Merge => state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: prefix,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_flags(
    mode: ConflictPolicy,
    field: OptionField,
    pval: &mut u64,
    cval: u64,
    dval: u64,
    parent_mask: &mut u64,
    child_mask: u64,
    state: &mut ResolverState,
) {
    let bit = field.bit();
    let rule = field.merge_rule();
    let child_authored = (child_mask & bit) != 0 || cval != dval;
    if !child_authored {
        return;
    }
    let parent_authored = (*parent_mask & bit) != 0 || *pval != dval;
    if *pval == cval {
        if (*parent_mask & bit) == 0 && mode == ConflictPolicy::Merge {
            *parent_mask |= bit;
        }
        return;
    }
    let prefix = format!(
        "{}: parent has 0x{:x}{}, child has 0x{cval:x}",
        field.name(),
        *pval,
        if parent_authored { "" } else { " (default)" }
    );
    if !parent_authored {
        if mode == ConflictPolicy::Merge {
            *pval = cval;
            *parent_mask |= bit;
            state.adopted_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, adopting child flags"),
            });
        } else {
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, keeping parent flags"),
            });
        }
        return;
    }
    match mode {
        ConflictPolicy::Warn => state.warnings.push(ResolveWarning {
            field,
            message: format!("{prefix}, keeping parent flags"),
        }),
        ConflictPolicy::Error => state.conflicts.push(ResolveConflict {
            field,
            rule,
            message: prefix,
        }),
        ConflictPolicy::Merge => {
            *pval |= cval;
            *parent_mask |= bit;
            state.merged_fields.push(field);
            state.warnings.push(ResolveWarning {
                field,
                message: format!("{prefix}, taking bitwise union (0x{:x})", *pval),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_merge_applies_min_max_bitor_and_adopts_child_only_authored_fields() {
        let mut parent = AttachOptionSet::default()
            .with_timestep(0.002)
            .with_iterations(50)
            .with_enable_flags(0b0011);
        // Note: parent did NOT author `tolerance` or `cone` (still defaults!).
        let child = AttachOptionSet::default()
            .with_timestep(0.001)
            .with_iterations(120)
            .with_tolerance(1.0e-10)
            .with_cone("pyramidal")
            .with_enable_flags(0b0101);

        let rep = resolve_attach_options(ConflictPolicy::Merge, &mut parent, &child)
            .expect("semantic merge succeeds");
        assert_eq!(parent.timestep, 0.001);
        assert_eq!(parent.iterations, 120);
        assert_eq!(parent.tolerance, 1.0e-10);
        assert_eq!(parent.cone, "pyramidal");
        assert_eq!(parent.enable_flags, 0b0111);
        assert!(parent.is_authored(OptionField::Tolerance));
        assert!(parent.is_authored(OptionField::Cone));
        assert!(rep.merged_fields.contains(&OptionField::Timestep));
        assert!(rep.merged_fields.contains(&OptionField::Iterations));
        assert!(rep.merged_fields.contains(&OptionField::EnableFlags));
        assert!(rep.adopted_fields.contains(&OptionField::Tolerance));
        assert!(rep.adopted_fields.contains(&OptionField::Cone));
    }

    #[test]
    fn transactional_rollback_leaves_parent_untouched_on_incompatible_physics_conflict() {
        let mut parent = AttachOptionSet::default()
            .with_timestep(0.002)
            .with_iterations(50)
            .with_gravity([0.0, 0.0, -9.81])
            .with_integrator("implicitfast");
        let snapshot = parent.clone();

        // Child has mergeable timestep/iterations AND two incompatible RequireEqual fields!
        let child = AttachOptionSet::default()
            .with_timestep(0.0005)
            .with_iterations(200)
            .with_gravity([0.0, 0.0, -1.62])
            .with_integrator("euler");

        let err = resolve_attach_options(ConflictPolicy::Merge, &mut parent, &child)
            .expect_err("conflicting gravity and integrator must refuse");
        assert_eq!(err.conflicts.len(), 2);
        assert_eq!(err.conflicts[0].field, OptionField::Gravity);
        assert_eq!(err.conflicts[1].field, OptionField::Integrator);
        // Exact transactional guarantee: parent was NOT partially mutated by timestep/iterations!
        assert_eq!(parent, snapshot);
    }

    #[test]
    fn warn_and_error_policies_respect_authored_tracking() {
        let mut parent = AttachOptionSet::default().with_timestep(0.002);
        let child = AttachOptionSet::default()
            .with_timestep(0.001)
            .with_iterations(200);

        // Error mode refuses the both-authored timestep conflict without mutating parent.
        let snapshot = parent.clone();
        let err = resolve_attach_options(ConflictPolicy::Error, &mut parent, &child)
            .expect_err("error mode refuses conflict");
        assert_eq!(err.conflicts.len(), 1);
        assert_eq!(err.conflicts[0].field, OptionField::Timestep);
        assert_eq!(parent, snapshot);

        // Warn mode keeps parent values and emits warnings for both fields.
        let rep = resolve_attach_options(ConflictPolicy::Warn, &mut parent, &child)
            .expect("warn mode succeeds");
        assert_eq!(parent.timestep, 0.002);
        assert_eq!(parent.iterations, 100);
        assert_eq!(rep.warnings.len(), 2);
    }
}
