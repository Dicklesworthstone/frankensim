//! One material body assembled from independently oriented component surfaces.
//!
//! Each part keeps its own material, thickness, directors and fluid roles.
//! The original mortar owner ties the complete component pencils before one
//! shared eigensolve. Forces, pressure and every viscous cross term observe
//! those same modes. No component modes are truncated before assembly.
//!
//! This is unloaded linear mechanics. Rigid seams do not imply glue compliance,
//! assembled prestress, a closed fluid skin or resolved interior/exterior air.

use super::{
    AcousticRealizeError, ResolvedShearShell, ShellProjectionBudget, invalid, owner, poll,
    shell_mode_budget_admits,
};
use crate::bowed_string::runtime::reciprocal::bank::radiation::bem::SkinLoadStore;
use crate::plate_viscosity::ModalPlateViscosity;
use crate::render::schedule::force::coupled::{ModalAttachment, ModalConnection};
use crate::thin_plate::CompactBody;
use fs_exec::CancelGate;
use fs_material::state_point::ResolvedMaterialStatePoint;
use fs_plate::shell::{
    junction::{
        EdgeTie, FaceTie, RotationCoupling, ShellComponent, TieBudget, TieKind, TieReceipt,
        tie_shells_with_faces,
    },
    ShellModel,
    mitc::{
        ConstraintFrame, MitcBudget, NodalDirectors, ShellConstraint, ShellMass, assemble_mitc3p,
    },
    modes_shell,
};
use std::borrow::Cow;

mod store;
pub use store::MAX_SHELL_MODES_ENTRY_BYTES;

/// One independently oriented material midsurface, before ties are eliminated.
#[derive(Clone, Debug)]
pub struct MaterialShellComponent {
    /// Unique nonempty part identity; never used to select a physical law.
    pub name: String,
    /// Original regions and explicit exterior/cavity facet selections.
    pub specimen: ResolvedShearShell,
    /// Directors belong to this smooth component, never averaged across seams.
    pub directors: NodalDirectors,
    /// Homogeneous GLOBAL supports. Local frames await support in the tie owner.
    pub constraints: Vec<ShellConstraint>,
    /// Original translational and rotary mass discretization.
    pub mass: ShellMass,
    /// Positive numerical drilling stabilization, never material damping.
    pub drilling_alpha: f64,
    /// Original per-component assembly extent.
    pub assembly_budget: MitcBudget,
}

/// Inertia of a solid the shell does not mesh, carried on named nodes of one part.
///
/// The mass joins the translational diagonal of the part's own mass matrix
/// before the ties, shared equally over `nodes`. It is rigidly attached to each
/// of them, adds no rotary inertia, no stiffness, no loss and no fluid role, and
/// it says nothing about what the solid touches: a body carrying one stays free.
#[derive(Clone, Debug, PartialEq)]
pub struct ShellPointMass {
    /// Index into [`MaterialShellAssembly::components`].
    pub component: usize,
    /// Distinct nodes of that part, each free in all three translations.
    pub nodes: Vec<usize>,
    /// Total mass [kg] over all of `nodes`, positive and finite.
    pub mass_kg: f64,
}

/// Complete component sources and work-conjugate seams, in canonical part order.
#[derive(Clone, Debug)]
pub struct MaterialShellAssembly {
    /// Independently sourced top, back, ribs or other generic structural parts.
    pub components: Vec<MaterialShellComponent>,
    /// Original nonmatching edge ties; indices address `components`.
    pub edge_ties: Vec<EdgeTie>,
    /// Original overlapping face ties; indices address `components`.
    pub face_ties: Vec<FaceTie>,
    /// Explicit mortar work and geometric admission limits.
    pub tie_budget: TieBudget,
    /// Opt-in inertia of solids the shell does not mesh; empty on a body naming none.
    pub point_masses: Vec<ShellPointMass>,
}

/// One physical force/moment footprint distributed over any number of parts.
#[derive(Clone, Debug)]
pub struct ShellAssemblyForcePort {
    /// One GLOBAL six-DOF row per component, in original node order. Translation
    /// entries are force fractions; rotation entries are moment/N arms [m].
    /// Empty participation is a correctly sized zero row, never a missing part.
    pub components: Vec<Vec<f64>>,
}

/// Whole-body spectral and projection controls, independent of part materials.
#[derive(Clone, Debug)]
pub struct ShellAssemblyReductionOptions {
    /// Original angular-frequency-squared interval (low,high] [rad²/s²].
    pub eigenvalue_window: (f64, f64),
    /// Lowest modes retained AFTER the complete tied body has been assembled.
    pub n_modes: usize,
    /// Complete force, pressure and full-loss projection allowance.
    pub projection_budget: ShellProjectionBudget,
    /// Cumulative physical nodes across every component, before ties.
    pub max_total_nodes: usize,
    /// Cumulative physical triangles across every component.
    pub max_total_triangles: usize,
}

/// One assembled basis and all work-conjugate material and acoustic projections.
#[derive(Clone, Debug)]
pub struct MaterialShellAssemblyImage {
    source: MaterialShellAssembly,
    physical_modes: Vec<Vec<Vec<f64>>>,
    force_ports: Vec<Vec<f64>>,
    volume_shapes: Vec<f64>,
    cavity_volume_shapes: Vec<f64>,
    intervals: Vec<(f64, f64)>,
    radiators: Vec<CompactBody>,
    damping: ModalPlateViscosity,
    interface_columns: Vec<Vec<Vec<f64>>>,
    tie_receipt: TieReceipt,
    coating_relaxation: Option<super::coating::relaxation::ShellCoatingRelaxation>,
    substrate_relaxation: Option<super::constant_loss::relaxation::ShellSubstrateRelaxation>,
    kept_modes: Option<(fs_blake3::ContentHash, bool)>,
}

impl MaterialShellAssemblyImage {
    /// With a store: the key its modal solve is kept under, and whether the solve was read from there.
    pub const fn kept_modes(&self) -> Option<(fs_blake3::ContentHash, bool)> {
        self.kept_modes
    }
    /// Exact original geometry, material records, fluid roles and tie inputs.
    pub const fn source(&self) -> &MaterialShellAssembly {
        &self.source
    }
    /// Component-major, then mode-major GLOBAL six-DOF physical vectors. Every
    /// component uses the SAME mass-normalized assembled eigenvector signs.
    pub fn physical_modes(&self) -> &[Vec<Vec<f64>>] {
        &self.physical_modes
    }
    /// Work-conjugate modal force/displacement rows in caller port order.
    pub fn force_ports(&self) -> &[Vec<f64>] {
        &self.force_ports
    }
    /// Sum of explicitly exterior-facing normal-volume rows [m²/sqrt(kg)].
    pub fn volume_shapes_m2_per_sqrt_kg(&self) -> &[f64] {
        &self.volume_shapes
    }
    /// Sum of outward-from-cavity rows [m²/sqrt(kg)]; one common compression port.
    pub fn cavity_volume_shapes_m2_per_sqrt_kg(&self) -> &[f64] {
        &self.cavity_volume_shapes
    }
    /// Original assembled eigenvalue residual intervals, not continuum bounds.
    pub fn eigenvalue_intervals(&self) -> &[(f64, f64)] {
        &self.intervals
    }
    /// Frequencies of the retained dry structural modes in projection order [Hz].
    /// These precede string, cavity and exterior loading. The highest retained
    /// mode is neither a material validity limit nor a bound on emitted sound.
    pub fn modal_frequencies_hz(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.radiators.iter().map(|mode| mode.omega / core::f64::consts::TAU)
    }
    /// Complete sum of component modal viscosity matrices, including cross terms.
    pub const fn damping(&self) -> &ModalPlateViscosity {
        &self.damping
    }
    /// Source-fitted film memory after equal-time aggregation across the whole
    /// assembled body. Wood and glue viscosity remain in `damping()` once.
    pub fn coating_relaxation(&self) -> Option<&super::coating::relaxation::ShellCoatingRelaxation> {
        self.coating_relaxation.as_ref()
    }
    /// Causal substrate memory aggregated over the same complete body basis.
    /// Unselected Kelvin--Voigt regions and glue remain in `damping()`.
    pub fn substrate_relaxation(&self) -> Option<&super::constant_loss::relaxation::ShellSubstrateRelaxation> {
        self.substrate_relaxation.as_ref()
    }
    /// Component-major material-interface rows, in each component's source order.
    pub fn interface_columns(&self) -> &[Vec<Vec<f64>>] {
        &self.interface_columns
    }
    /// Original mortar geometry/work receipt.
    pub const fn tie_receipt(&self) -> &TieReceipt {
        &self.tie_receipt
    }
    pub(crate) fn radiators(&self) -> &[CompactBody] {
        &self.radiators
    }
    pub(crate) fn interface_damping_connections(&self, component: usize) -> Vec<ModalConnection> {
        self.source
            .components
            .iter()
            .zip(&self.interface_columns)
            .flat_map(|(part, columns)| part.specimen.interfaces.iter().zip(columns))
            .filter(|(source, _)| source.law().damping_n_s_m != 0.0)
            .map(|(source, column)| ModalConnection {
                left: ModalAttachment {
                    component,
                    shapes: column.clone(),
                },
                right: ModalAttachment {
                    component,
                    shapes: vec![0.0; column.len()],
                },
                stiffness_n_m: 0.0,
                damping_n_s_m: source.law().damping_n_s_m,
                rest_extension_m: 0.0,
            })
            .collect()
    }
}

impl MaterialShellAssembly {
    /// Whether a compliant junction supplies positive viscous loss. No
    /// coefficient is inferred from glue stiffness or a material name.
    pub fn has_viscous_glue(&self) -> bool {
        self.edge_ties
            .iter()
            .map(|tie| tie.kind)
            .chain(self.face_ties.iter().map(|tie| tie.kind))
            .any(|kind| {
                matches!(kind, TieKind::Compliant(glue)
                if glue.viscosity_n_s_m3.is_some_and(|eta| eta.iter().any(|v| *v > 0.0)))
            })
    }

    /// Replace a complete regional material source while keeping all geometry,
    /// force/fluid roles and junction ownership. Actual thickness is re-derived
    /// from the source policy during reduction, including fixed-mass changes.
    pub fn with_region_material(
        &self,
        component: &str,
        region: &str,
        material: &ResolvedMaterialStatePoint,
        gate: &CancelGate,
    ) -> Result<Self, AcousticRealizeError> {
        poll(gate)?;
        let matches: Vec<_> = self
            .components
            .iter()
            .enumerate()
            .filter(|(_, part)| part.name == component)
            .map(|(i, _)| i)
            .collect();
        if matches.len() != 1 {
            return Err(invalid("assembly material swap needs one named component"));
        }
        let mut result = self.clone();
        let part = &mut result.components[matches[0]];
        part.specimen = part.specimen.with_region_material(region, material, gate)?;
        poll(gate)?;
        Ok(result)
    }

    /// Assemble full source-bound components and ties BEFORE the one spectral
    /// slice. All force, fluid and loss terms then use that same physical basis.
    /// No fitted frequency, diagonal loss replacement or per-part truncation;
    /// the one opt-in exception is [`Self::reduce_with_modal_damping`], a
    /// printed modal damping law imposed by congruence the way the films' loss
    /// is. It is not a fit.
    ///
    /// Explicit pressure ownership is required on every part; an internal part
    /// may select neither fluid. Adjacent triangles of a component must give
    /// each shared node one thickness; represent thickness steps as separate
    /// parts so attachment skin offsets cannot be silently averaged.
    ///
    /// # Errors
    /// Invalid/ambiguous sources, local support frames, constrained slave tie
    /// coordinates, physical-port or cumulative-work limits, material bands,
    /// original shell/mortar/spectral refusals or cancellation.
    pub fn reduce(
        &self,
        options: &ShellAssemblyReductionOptions,
        force_ports: &[ShellAssemblyForcePort],
        gate: &CancelGate,
    ) -> Result<MaterialShellAssemblyImage, AcousticRealizeError> {
        self.reduce_with_modal_damping(options, force_ports, None, None, gate)
    }

    /// [`Self::reduce`] with an optional printed modal damping law
    /// ([`super::constant_loss::ModalDampingLaw`]) imposed on the summed modal
    /// loss: every retained mode then carries the law's damping ratio at its
    /// own frequency, by positive-diagonal congruence (cross terms by the
    /// geometric mean, passivity kept). The law replaces the wood, viscous-glue
    /// and film loss of the body together, so it is a TOTAL structural damping;
    /// connection (joint) losses live in the interface columns and stay. It
    /// refuses beside hereditary coating or substrate memory, which carry their
    /// own loss, and on a mode whose own loss is not positive.
    ///
    /// With a `store`, the tied pencil's modal solve is read from the store when it keeps one under the solve's key
    /// (both matrices, the window and the solver's options; [`MaterialShellAssemblyImage::kept_modes`]), with every bit
    /// the solve gives, and is kept there otherwise. The key cannot see a change to the eigensolver, so a store holds
    /// the solves of one build.
    ///
    /// # Errors
    /// Those of [`Self::reduce`], the law's refusals above, the store's own failures and a kept solve that is damaged,
    /// incomplete or another solve's.
    pub fn reduce_with_modal_damping(
        &self,
        options: &ShellAssemblyReductionOptions,
        force_ports: &[ShellAssemblyForcePort],
        law: Option<&super::constant_loss::ModalDampingLaw>,
        store: Option<&dyn SkinLoadStore>,
        gate: &CancelGate,
    ) -> Result<MaterialShellAssemblyImage, AcousticRealizeError> {
        poll(gate)?;
        let n = options.n_modes;
        let budget = options.projection_budget;
        if self.components.is_empty()
            || self.components.len() > 64
            || !shell_mode_budget_admits(n, budget.max_modes)
            || !budget.reference_resistance_n_s_m.is_finite()
            || budget.reference_resistance_n_s_m <= 0.0
            || !options.eigenvalue_window.0.is_finite()
            || !options.eigenvalue_window.1.is_finite()
            || options.eigenvalue_window.0 < 0.0
            || options.eigenvalue_window.1 <= options.eigenvalue_window.0
            || force_ports.is_empty()
            || force_ports.len() > 4096
        {
            return Err(invalid(
                "shell assembly requires bounded parts, modes, ports, window and resistance",
            ));
        }
        let mut names = std::collections::BTreeSet::new();
        // All films in one body must have one explicit constitutive selection;
        // a hidden mixture of frozen and hereditary coatings is not admitted.
        let mut coating_options = None;
        let mut sliced_coatings = false;
        for part in &self.components {
            if part.specimen.coatings.is_empty() { continue; }
            match part.specimen.coating_relaxation {
                Some(options) => {
                    if coating_options.is_some_and(|old| old != options) {
                        return Err(invalid("assembled coating memory requires one common explicit fit/state policy"));
                    }
                    coating_options = Some(options);
                }
                None => sliced_coatings = true,
            }
        }
        if coating_options.is_some() && sliced_coatings {
            return Err(invalid("an assembled body cannot mix sliced and hereditary coating selections"));
        }
        let mut total_nodes = 0usize;
        let mut total_triangles = 0usize;
        let mut work = Some(4 * n * n * n);
        for part in &self.components {
            poll(gate)?;
            if part.name.trim().is_empty()
                || !names.insert(part.name.as_str())
                || part
                    .constraints
                    .iter()
                    .any(|c| c.frame != ConstraintFrame::Global)
            {
                return Err(invalid(
                    "shell assembly needs unique part names and global support frames",
                ));
            }
            let source = &part.specimen;
            let nodes = source.mesh.nodes.len();
            let triangles = source.mesh.tris.len();
            total_nodes = total_nodes
                .checked_add(nodes)
                .ok_or_else(|| invalid("assembly node extent overflow"))?;
            total_triangles = total_triangles
                .checked_add(triangles)
                .ok_or_else(|| invalid("assembly triangle extent overflow"))?;
            if total_nodes > options.max_total_nodes
                || total_triangles > options.max_total_triangles
            {
                return Err(invalid(
                    "shell assembly exceeds its cumulative geometry allowance",
                ));
            }
            let surfaces = source.pressure_surfaces().ok_or_else(|| {
                invalid(
                    "every assembled shell part requires explicit exterior and cavity ownership",
                )
            })?;
            work = work
                .and_then(|w| source.loss_projection_terms(n)?.checked_add(w))
                .and_then(|w| {
                    6usize
                        .checked_mul(nodes)?
                        .checked_mul(n)?
                        .checked_mul(force_ports.len())?
                        .checked_add(w)
                })
                .and_then(|w| {
                    fs_plate::shell::pressure::projection_terms(nodes, surfaces.exterior.len(), n)?
                        .checked_add(w)
                })
                .and_then(|w| {
                    fs_plate::shell::pressure::projection_terms(nodes, surfaces.cavity.len(), n)?
                        .checked_add(w)
                });
        }
        // A conservative dense upper bound covers recovery and dual force work
        // through the mortar maps, even when their actual rows are sparse.
        work = work.and_then(|w| {
            total_nodes
                .checked_mul(6)?
                .checked_mul(total_nodes.checked_mul(6)?)?
                .checked_mul(n.checked_add(force_ports.len())?)?
                .checked_add(w)
        });
        // Project the original glue C in the same basis. Bound n sparse
        // products densely and include all n^2 modal inner products.
        if self.has_viscous_glue() {
            work = work.and_then(|w| {
                let dofs = total_nodes.checked_mul(6)?;
                dofs.checked_mul(dofs)?
                    .checked_mul(n)?
                    .checked_add(dofs.checked_mul(n)?.checked_mul(n)?)?
                    .checked_add(w)
            });
        }
        if work.is_none_or(|w| w > budget.max_projection_terms) {
            return Err(invalid(
                "complete assembly projection exceeds its declared allowance",
            ));
        }
        for port in force_ports {
            if port.components.len() != self.components.len()
                || port
                    .components
                    .iter()
                    .zip(&self.components)
                    .any(|(row, part)| {
                        row.len() != 6 * part.specimen.mesh.nodes.len()
                            || row.iter().any(|v| !v.is_finite())
                    })
                || !port.components.iter().flatten().any(|v| *v != 0.0)
            {
                return Err(invalid(
                    "assembly force port requires finite physical rows for every part",
                ));
            }
        }
        self.check_slave_supports()?;
        let mut models = Vec::with_capacity(self.components.len());
        let mut thickness = Vec::with_capacity(self.components.len());
        for part in &self.components {
            poll(gate)?;
            let source = &part.specimen;
            thickness.push(nodal_thickness(source)?);
            let model = assemble_mitc3p(
                &source.mesh,
                &part.directors,
                &source.sections,
                &part.constraints,
                part.mass,
                part.assembly_budget,
                part.drilling_alpha,
                || gate.is_requested(),
            )
            .map_err(owner)?;
            let laws: Vec<_> = source.interfaces.iter().map(|i| i.law().clone()).collect();
            models.push(
                model
                    .with_connections(&laws, source.interface_budget, || gate.is_requested())
                    .map_err(owner)?,
            );
        }
        let mut pencils: Vec<Cow<'_, ShellModel>> =
            models.iter().map(|model| Cow::Borrowed(model.pencil())).collect();
        self.add_point_masses(&mut pencils)?;
        let parts: Vec<_> = self
            .components
            .iter()
            .enumerate()
            .map(|(id, part)| ShellComponent {
                id,
                mesh: &part.specimen.mesh,
                model: pencils[id].as_ref(),
                nodal_thickness_m: &thickness[id],
            })
            .collect();
        let tied = tie_shells_with_faces(
            &parts,
            &self.edge_ties,
            &self.face_ties,
            self.tie_budget,
            || gate.is_requested(),
        )
        .map_err(owner)?;
        let spectral = fs_modal::SliceOptions {
            mass_diagonal_equilibration: true,
            ..Default::default()
        };
        poll(gate)?;
        let window = options.eigenvalue_window;
        let key = store.map(|s| (s, store::key(&tied.model, window, &spectral)));
        let kept = match &key {
            Some((s, key)) => store::load(*s, key, tied.model.k.nrows())?,
            None => None,
        };
        let loaded = kept.is_some();
        // A miss solves the window and keeps it, every mode before the head.
        let report = if let Some(report) = kept {
            report
        } else {
            let report = modes_shell(&tied.model, window, &spectral).map_err(owner)?;
            if let Some((s, key)) = &key {
                store::keep(*s, key, &report)?;
            }
            report
        };
        poll(gate)?;
        if report.modes.len() < n {
            // The count is only known after the whole window is solved: name it, so the next request can ask for it.
            return Err(owner(format_args!(
                "assembled shell window has fewer modes than requested: it holds {}, {n} requested",
                report.modes.len()
            )));
        }
        let modes = &report.modes[..n];
        // Every retained mode against every original component band, once, right after the
        // eigensolve and before any expansion or projection: the refusal names the whole miss.
        let retained: Vec<f64> = modes
            .iter()
            .map(|mode| fs_math::det::sqrt(mode.lambda))
            .collect();
        if let Some(text) = band_refusal(&support_bands(&self.components), &retained) {
            return Err(owner(text));
        }
        let mut physical_modes = vec![Vec::with_capacity(n); self.components.len()];
        let mut intervals = Vec::with_capacity(n);
        let mut omega = Vec::with_capacity(n);
        for mode in modes {
            poll(gate)?;
            let w = fs_math::det::sqrt(mode.lambda);
            let component_free = tied.expand_component_free(&mode.phi).map_err(owner)?;
            for (i, free) in component_free.iter().enumerate() {
                physical_modes[i].push(models[i].expand(free).map_err(owner)?);
            }
            intervals.push(mode.interval);
            omega.push(w);
        }
        let mut projected = vec![vec![0.0; n]; force_ports.len()];
        for (row, input) in projected.iter_mut().zip(force_ports) {
            poll(gate)?;
            let inputs: Vec<_> = input.components.iter().map(Vec::as_slice).collect();
            let reduced = tied.project_loads(&inputs).map_err(owner)?;
            for (j, mode) in modes.iter().enumerate() {
                let mut value = 0.0;
                let mut scale = 0.0;
                for (i, full) in input.components.iter().enumerate() {
                    for (&force, &displacement) in full.iter().zip(&physical_modes[i][j]) {
                        value += force * displacement;
                        scale += (force * displacement).abs();
                    }
                }
                let expected: f64 = reduced.iter().zip(&mode.phi).map(|(a, b)| a * b).sum();
                if !value.is_finite()
                    || !scale.is_finite()
                    || (value - expected).abs() > 1e-11 * scale.max(1.0)
                {
                    return Err(invalid(
                        "assembled physical force projection lost work conjugacy",
                    ));
                }
                row[j] = value;
            }
            if row.iter().all(|v| *v == 0.0) {
                return Err(invalid(
                    "assembly force footprint is detached from retained modes",
                ));
            }
        }
        let mut volume_shapes = vec![0.0; n];
        let mut cavity_volume_shapes = vec![0.0; n];
        let mut matrix = vec![0.0; n * n];
        if self.has_viscous_glue() {
            poll(gate)?;
            let basis: Vec<_> = modes.iter().map(|mode| mode.phi.clone()).collect();
            add(
                &mut matrix,
                &tied.project_glue_damping(&basis).map_err(owner)?,
            )?;
        }
        let mut interface_columns = Vec::with_capacity(self.components.len());
        let mut coating_forms = Vec::new();
        let mut substrate_forms = Vec::new();
        let mut exterior_area = 0.0;
        for (i, part) in self.components.iter().enumerate() {
            poll(gate)?;
            let source = &part.specimen;
            let pressure = source.pressure_ports(gate)?;
            add(
                &mut volume_shapes,
                &pressure
                    .exterior
                    .project_modes(&physical_modes[i], budget.max_projection_terms, || {
                        gate.is_requested()
                    })
                    .map_err(owner)?,
            )?;
            add(
                &mut cavity_volume_shapes,
                &pressure
                    .cavity
                    .project_modes(&physical_modes[i], budget.max_projection_terms, || {
                        gate.is_requested()
                    })
                    .map_err(owner)?,
            )?;
            exterior_area += pressure.exterior.area_m2();
            add(&mut matrix, &source.project_material_viscosity(&part.directors,
                &physical_modes[i], &omega, part.assembly_budget,
                budget.max_projection_terms, gate)?)?;
            coating_forms.extend(source.project_coating_forms(&part.directors,
                &physical_modes[i], &omega, part.assembly_budget,
                budget.max_projection_terms, gate)?);
            substrate_forms.extend(source.project_substrate_form(&part.directors,
                &physical_modes[i], &omega, part.assembly_budget,
                budget.max_projection_terms, gate)?);
            let laws: Vec<_> = source.interfaces.iter().map(|i| i.law().clone()).collect();
            interface_columns.push(
                models[i]
                    .project_connections(&laws, &physical_modes[i], source.interface_budget, || {
                        gate.is_requested()
                    })
                    .map_err(owner)?,
            );
        }
        if let Some(law) = law {
            if coating_options.is_some() || self.components.iter().any(|p| p.specimen.substrate_relaxation.is_some()) {
                return Err(invalid(
                    "a modal damping law cannot sit beside hereditary coating or substrate memory, which carry their own loss",
                ));
            }
            super::constant_loss::impose_modal_damping(&mut matrix, &omega, law)?;
        }
        // Localized adhesive loss can have an undamped subspace. Reuse the
        // existing PSD channel owner without adding artificial diagonal loss.
        let damping = if self.has_viscous_glue() {
            ModalPlateViscosity::from_psd_modal_matrix(
                matrix,
                n,
                budget.reference_resistance_n_s_m,
                gate,
            )?
        } else {
            ModalPlateViscosity::factor(matrix, n, budget.reference_resistance_n_s_m, gate)?
        };
        let radiators = omega
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                CompactBody::from_mass_normalized_projection(
                    w,
                    volume_shapes[i],
                    projected[0][i],
                    exterior_area,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let coating_relaxation = match coating_options {
            Some(options) => super::coating::relaxation::ShellCoatingRelaxation::from_projected(
                coating_forms, &omega, options, budget.max_projection_terms, gate)?,
            None => None,
        };
        let substrate_relaxation = super::constant_loss::relaxation::ShellSubstrateRelaxation::from_projected(
            substrate_forms, &omega, budget.max_projection_terms, gate)?;
        poll(gate)?;
        Ok(MaterialShellAssemblyImage {
            source: self.clone(),
            physical_modes,
            force_ports: projected,
            volume_shapes,
            cavity_volume_shapes,
            intervals,
            radiators,
            damping,
            interface_columns,
            tie_receipt: tied.receipt,
            coating_relaxation,
            substrate_relaxation,
            kept_modes: key.map(|(_, key)| (key, loaded)),
        })
    }

    // A rotation of the three translation axes leaves m I as m I, so the support
    // frame does not matter; a constrained axis would drop the mass, so it refuses.
    // Before the ties, so a slave node's share reaches its masters by the same
    // congruence as the rest of its row.
    fn add_point_masses(
        &self,
        pencils: &mut [Cow<'_, ShellModel>],
    ) -> Result<(), AcousticRealizeError> {
        for load in &self.point_masses {
            let pencil = pencils
                .get_mut(load.component)
                .ok_or_else(|| invalid("point mass names an absent shell component"))?;
            let mut nodes = load.nodes.clone();
            nodes.sort_unstable();
            nodes.dedup();
            if nodes.is_empty() || nodes.len() != load.nodes.len() {
                return Err(invalid("point mass requires distinct nodes"));
            }
            if !load.mass_kg.is_finite() || load.mass_kg <= 0.0 {
                return Err(invalid("point mass requires a positive finite mass"));
            }
            let share = load.mass_kg / nodes.len() as f64;
            let pencil = pencil.to_mut();
            for dof in nodes.iter().flat_map(|node| (0..3).map(move |axis| 6 * node + axis)) {
                let row = pencil
                    .dof_map
                    .get(dof)
                    .copied()
                    .flatten()
                    .ok_or_else(|| invalid("point mass node must be free in all three translations"))?;
                let diagonal = pencil
                    .m
                    .row(row)
                    .0
                    .binary_search(&row)
                    .map_err(|_| invalid("point mass node has no translational inertia row"))?;
                pencil.m.row_values_mut(row)[diagonal] += share;
            }
        }
        Ok(())
    }

    // The current mortar owner eliminates free slave coordinates. It cannot
    // propagate a prescribed slave support back to its masters, so such input
    // must refuse rather than silently dropping one of the physical conditions.
    fn check_slave_supports(&self) -> Result<(), AcousticRealizeError> {
        let check = |component: usize, node: usize, rotations: RotationCoupling| {
            let part = self
                .components
                .get(component)
                .ok_or_else(|| invalid("unknown shell tie component"))?;
            let dofs = if rotations == RotationCoupling::Full {
                6
            } else {
                3
            };
            if part
                .constraints
                .iter()
                .any(|c| c.node == node && c.mask[..dofs].iter().any(|v| *v))
            {
                return Err(invalid(
                    "shell tie slave supports require original mortar constraint composition",
                ));
            }
            Ok(())
        };
        for tie in &self.edge_ties {
            if !matches!(tie.kind, TieKind::Rigid) {
                continue;
            }
            for &node in &tie.b.nodes {
                check(tie.b.component, node, tie.rotations)?;
            }
        }
        for tie in &self.face_ties {
            if !matches!(tie.kind, TieKind::Rigid) {
                continue;
            }
            let part = self
                .components
                .get(tie.slave_component)
                .ok_or_else(|| invalid("unknown shell tie component"))?;
            for &triangle in &tie.slave_tris {
                let nodes = part
                    .specimen
                    .mesh
                    .tris
                    .get(triangle)
                    .ok_or_else(|| invalid("unknown shell tie triangle"))?;
                for &node in nodes {
                    check(tie.slave_component, node, tie.rotations)?;
                }
            }
        }
        Ok(())
    }
}

fn nodal_thickness(source: &ResolvedShearShell) -> Result<Vec<f64>, AcousticRealizeError> {
    let mut values = vec![0.0; source.mesh.nodes.len()];
    for (element, tri) in source.mesh.tris.iter().enumerate() {
        let h = source.regions[source.element_regions[element]].thickness_m;
        for &node in tri {
            if values[node] != 0.0 && values[node] != h {
                return Err(invalid(
                    "shell component has ambiguous nodal thickness; split the thickness step into parts",
                ));
            }
            values[node] = h;
        }
    }
    Ok(values)
}

fn add(target: &mut [f64], input: &[f64]) -> Result<(), AcousticRealizeError> {
    if target.len() != input.len() {
        return Err(invalid(
            "assembled physical projections have different extents",
        ));
    }
    for (target, value) in target.iter_mut().zip(input) {
        *target += value;
        if !target.is_finite() {
            return Err(invalid("assembled physical projection overflows"));
        }
    }
    Ok(())
}

/// One original source applicability band [rad/s] and the names a refusal must report.
struct SupportBand {
    component: String,
    source: String,
    band: (f64, f64),
}

fn support_bands(components: &[MaterialShellComponent]) -> Vec<SupportBand> {
    let mut bands = Vec::new();
    for part in components {
        for r in &part.specimen.regions {
            bands.push(SupportBand {
                component: part.name.clone(),
                source: format!(
                    "region '{}' ({})",
                    r.input.region.region.name,
                    r.input.region.material.material()
                ),
                band: r.omega_band,
            });
        }
        for (k, r) in part.specimen.interfaces.iter().enumerate() {
            bands.push(SupportBand {
                component: part.name.clone(),
                source: format!("interface {k}"),
                band: r.omega_band_rad_s(),
            });
        }
    }
    bands
}

/// The original refusal predicate, unchanged: a retained mode must be finite, positive and
/// inside EVERY component region and interface band.
fn mode_misses(w: f64, bands: &[SupportBand]) -> bool {
    !w.is_finite() || w <= 0.0 || bands.iter().any(|b| w < b.band.0 || w > b.band.1)
}

/// `None` when every retained mode is inside every band; otherwise the refusal text, which names the
/// first miss (mode index, Hz, component, material region, band) and then every band that is missed
/// with its counts, and every retained mode that misses one.
fn band_refusal(bands: &[SupportBand], omega: &[f64]) -> Option<String> {
    use core::fmt::Write;
    let hz = |w: f64| w / core::f64::consts::TAU;
    let missed: Vec<usize> = (0..omega.len())
        .filter(|&j| mode_misses(omega[j], bands))
        .collect();
    let first = *missed.first()?;
    let w = omega[first];
    let mut text = format!(
        "assembled shell mode lies outside original component material support: {} of {} retained modes miss a band (retained span {:.3} to {:.3} Hz)",
        missed.len(),
        omega.len(),
        hz(omega[0]),
        hz(omega[omega.len() - 1])
    );
    let _ = match bands.iter().find(|b| w < b.band.0 || w > b.band.1) {
        Some(b) => write!(
            text,
            "; first miss: mode {first} at {:.3} Hz, component '{}', {}, band [{:.3}, {:.3}] Hz",
            hz(w),
            b.component,
            b.source,
            hz(b.band.0),
            hz(b.band.1)
        ),
        None => write!(
            text,
            "; first miss: mode {first} has a non-finite or non-positive angular frequency ({w:e} rad/s)"
        ),
    };
    text.push_str("; bands missed [component | source | band | modes below | modes above]:");
    for b in bands {
        let below = omega
            .iter()
            .filter(|&&w| w.is_finite() && w < b.band.0)
            .count();
        let above = omega
            .iter()
            .filter(|&&w| w.is_finite() && w > b.band.1)
            .count();
        if below + above > 0 {
            let _ = write!(
                text,
                " [{} | {} | [{:.3}, {:.3}] Hz | {below} below | {above} above]",
                b.component,
                b.source,
                hz(b.band.0),
                hz(b.band.1)
            );
        }
    }
    text.push_str("; modes missing a band (index:Hz):");
    for &j in &missed {
        let _ = write!(text, " {j}:{:.3}", hz(omega[j]));
    }
    Some(text)
}

#[cfg(test)]
mod band_tests {
    use super::*;

    const TAU: f64 = core::f64::consts::TAU;
    fn band(component: &str, source: &str, lo_hz: f64, hi_hz: f64) -> SupportBand {
        SupportBand {
            component: component.into(),
            source: source.into(),
            band: (lo_hz * TAU, hi_hz * TAU),
        }
    }
    fn rad(hz: f64) -> f64 {
        hz * TAU
    }

    #[test]
    fn a_planted_mode_below_a_band_is_refused_with_every_named_field() {
        let bands = [
            band("top", "region 'spruce' (spruce/p/q rev 1)", 100.0, 5000.0),
            band("back", "region 'maple' (maple/p/q rev 2)", 150.0, 10_000.0),
        ];
        let omega = [rad(41.0), rad(99.0), rad(120.0), rad(160.0), rad(300.0)];
        let text = band_refusal(&bands, &omega).unwrap();
        assert!(text.starts_with(
            "assembled shell mode lies outside original component material support: 3 of 5 retained modes miss a band (retained span 41.000 to 300.000 Hz)"
        ), "{text}");
        assert!(text.contains(
            "first miss: mode 0 at 41.000 Hz, component 'top', region 'spruce' (spruce/p/q rev 1), band [100.000, 5000.000] Hz"
        ), "{text}");
        assert!(text.contains(
            "[top | region 'spruce' (spruce/p/q rev 1) | [100.000, 5000.000] Hz | 2 below | 0 above]"
        ), "{text}");
        assert!(text.contains(
            "[back | region 'maple' (maple/p/q rev 2) | [150.000, 10000.000] Hz | 3 below | 0 above]"
        ), "{text}");
        assert!(
            text.ends_with("modes missing a band (index:Hz): 0:41.000 1:99.000 2:120.000"),
            "{text}"
        );
    }

    #[test]
    fn a_planted_mode_above_a_band_and_an_interface_band_are_named() {
        let bands = [
            band("top", "region 'spruce' (spruce/p/q rev 1)", 100.0, 5000.0),
            band("top", "interface 0", 20.0, 700.0),
        ];
        let omega = [rad(150.0), rad(650.0), rad(900.0), rad(6000.0)];
        let text = band_refusal(&bands, &omega).unwrap();
        assert!(text.contains("2 of 4 retained modes miss a band"), "{text}");
        assert!(text.contains("first miss: mode 2 at 900.000 Hz, component 'top', interface 0, band [20.000, 700.000] Hz"), "{text}");
        assert!(
            text.contains("[top | interface 0 | [20.000, 700.000] Hz | 0 below | 2 above]"),
            "{text}"
        );
        assert!(text.contains("[top | region 'spruce' (spruce/p/q rev 1) | [100.000, 5000.000] Hz | 0 below | 1 above]"), "{text}");
        assert!(
            text.ends_with("modes missing a band (index:Hz): 2:900.000 3:6000.000"),
            "{text}"
        );
    }

    #[test]
    fn a_non_finite_or_non_positive_mode_is_named_as_such() {
        let bands = [band(
            "top",
            "region 'spruce' (spruce/p/q rev 1)",
            100.0,
            5000.0,
        )];
        assert!(band_refusal(&bands, &[rad(200.0)]).is_none());
        for w in [0.0, -3.0, f64::NAN, f64::INFINITY] {
            let text = band_refusal(&bands, &[rad(200.0), w]).unwrap();
            assert!(text.contains("1 of 2 retained modes miss a band"), "{text}");
        }
        let text = band_refusal(&bands, &[rad(200.0), f64::NAN]).unwrap();
        assert!(
            text.contains("first miss: mode 1 has a non-finite or non-positive angular frequency"),
            "{text}"
        );
    }

    #[test]
    fn the_shared_predicate_is_the_original_inline_predicate_on_every_probe() {
        let bands = [
            band("top", "region 'spruce' (spruce/p/q rev 1)", 100.0, 5000.0),
            band("back", "region 'maple' (maple/p/q rev 2)", 150.0, 10_000.0),
            band("back", "interface 0", 20.0, 700.0),
        ];
        // The predicate as it stood inline in `reduce`, transcribed on plain (lo, hi) tuples.
        let edges: Vec<(f64, f64)> = bands.iter().map(|b| b.band).collect();
        let original =
            |w: f64| !w.is_finite() || w <= 0.0 || edges.iter().any(|&(lo, hi)| w < lo || w > hi);
        let mut grid = vec![
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
        ];
        for &(lo, hi) in &edges {
            for edge in [lo, hi] {
                grid.extend([
                    edge,
                    f64::from_bits(edge.to_bits() + 1),
                    f64::from_bits(edge.to_bits() - 1),
                ]);
            }
        }
        grid.extend((1..4000).map(|k| f64::from(k) * 17.0));
        let mut inside = 0;
        for &w in &grid {
            assert_eq!(mode_misses(w, &bands), original(w), "w = {w:e}");
            assert_eq!(
                band_refusal(&bands, &[w]).is_some(),
                original(w),
                "w = {w:e}"
            );
            inside += usize::from(!original(w));
        }
        assert!(
            inside > 100 && inside < grid.len(),
            "the probe set must cover both verdicts"
        );
        // A whole in-band spectrum is never refused, an edge-exact one neither.
        // (rad(150) = 942.5 rad/s is the largest lower edge, rad(700) = 4398 rad/s the smallest upper edge.)
        let inband: Vec<f64> = (0..64).map(|k| rad(150.0) + f64::from(k) * 40.0).collect();
        assert!(band_refusal(&bands, &inband).is_none());
        assert!(band_refusal(&bands, &[bands[1].band.0, bands[2].band.1]).is_none());
    }
}
