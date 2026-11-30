//! Kelvin--Voigt resultants on the original shear-deformable elastic space.
//!
//! Membrane [N s/m], bending [N m s] and transverse shear [N s/m] are
//! symmetric tensors in each facet frame, with the membrane/bending cross
//! resultant retained for unsymmetric coatings. No drilling penalty is
//! dissipated. Bubble rotations are eliminated using the ELASTIC transformation;
//! the complete physical C is then projected by congruence on the supplied modes.
//! This is a fixed condensed trial space, not a frequency-dependent elimination
//! of dynamic bubble coordinates.

use super::{element, MitcBudget, NodalDirectors, PlateError, ShearShellSection, ShellMesh};
use fs_math::det;

/// Full local material resultants; zero must be explicitly supplied.
#[derive(Clone, Copy, Debug)]
pub struct ShearShellViscosity {
    membrane: [f64; 9],
    coupling: [f64; 9],
    bending: [f64; 9],
    shear: [f64; 3],
}

/// Original constitutive Gram factors, prepared once for physical heat.
#[derive(Clone, Debug)]
pub(super) struct ShearDissipation {
    coupled: [[f64; 6]; 6],
    shear: [[f64; 6]; 3],
}

impl ShearDissipation {
    pub(super) fn channels(&self, membrane: [f64; 3], bending: [f64; 3], shear: [f64; 2]) -> [f64; 12] {
        let strain = [membrane[0], membrane[1], membrane[2], bending[0], bending[1], bending[2]];
        let mut channels = [0.0; 12];
        for column in 0..6 {
            channels[column] = (0..6).map(|row| self.coupled[row][column] * strain[row]).sum();
            channels[6+column] = self.shear[0][column] * shear[0] + self.shear[1][column] * shear[1];
        }
        channels
    }

    pub(super) fn power(&self, membrane: [f64; 3], bending: [f64; 3], shear: [f64; 2]) -> f64 {
        let channels = self.channels(membrane, bending, shear);
        (0..6).map(|column| {
            channels[column] * channels[column] + channels[6+column] * channels[6+column]
        }).sum()
    }
}
fn bad(what: &'static str) -> PlateError { PlateError::BadSection { what } }
fn admit_spd3(v: &[f64; 9]) -> Result<(), PlateError> {
    if v.iter().any(|x| !x.is_finite())
        || (0..3).any(|i| (0..3).any(|j| v[3*i+j] != v[3*j+i])) {
        return Err(bad("shell viscosity must be finite and symmetric"));
    }
    if v.iter().all(|x| *x == 0.0) { return Ok(()); }
    if [v[0], v[4], v[8]].iter().any(|x| *x <= 0.0) {
        return Err(bad("shell viscosity must be positive definite or explicitly zero"));
    }
    let s = [det::sqrt(v[0]), det::sqrt(v[4]), det::sqrt(v[8])];
    let a = v[1]/s[0]/s[1]; let b = v[2]/s[0]/s[2]; let c = v[5]/s[1]/s[2];
    let pivot = 1.0-a*a;
    if !pivot.is_finite() || pivot <= 0.0 {
        return Err(bad("shell viscosity has an unresolved or nonpositive pivot"));
    }
    let t = (c-a*b)/det::sqrt(pivot);
    if !t.is_finite() || 1.0-b*b-t*t <= 0.0 {
        return Err(bad("shell viscosity has an unresolved or nonpositive pivot"));
    }
    Ok(())
}
fn admit3(v: &[f64; 9]) -> Result<(), PlateError> {
    if admit_spd3(v).is_ok() { return Ok(()); }
    fs_material::plane_stress_viscosity::factor_passive_resultant(v)
        .map(|_| ())
        .map_err(|_| bad("shell viscosity must be symmetric positive semidefinite"))
}
impl ShearShellViscosity {
    pub(super) fn dissipation(&self) -> Result<ShearDissipation, PlateError> {
        let [a, b, c] = self.shear;
        // Shear uses the same original-unit passive resultant factor as A/B/D.
        // Normalizing a nearly rank-one shear tensor before an eigensolve can
        // corrupt a resolved weak transverse channel through cancellation.
        let shear = super::factor_coupled_block(
            &[a, b, 0.0, b, c, 0.0, 0.0, 0.0, 0.0], &[0.0; 9], &[0.0; 9], true,
        )?;
        Ok(ShearDissipation {
            coupled: super::factor_coupled_block(&self.membrane, &self.coupling, &self.bending, true)?,
            shear: core::array::from_fn(|row| shear[row]),
        })
    }

    /// Matrices already expressed in the facet strain coordinates, with
    /// engineering in-plane shear in slot three. Shear is [13,13/23,23];
    /// any physical shear-correction factor is included by the section compiler.
    /// Directional-only loss and undamped subspaces are admitted without a floor.
    pub fn new(membrane: [f64; 9], bending: [f64; 9], shear: [f64; 3])
        -> Result<Self, PlateError>
    {
        admit3(&membrane)?; admit3(&bending)?;
        let [a,b,c] = shear;
        if shear.iter().any(|x| !x.is_finite())
            || (!shear.iter().all(|x| *x == 0.0)
                && (a <= 0.0 || c <= 0.0 || (b/det::sqrt(a)/det::sqrt(c)).abs() >= 1.0)) {
            admit3(&[a,b,0.0,b,c,0.0,0.0,0.0,0.0])?;
        }
        Ok(Self { membrane, coupling: [0.0; 9], bending, shear })
    }
    /// Complete viscous A/B/D resultants in the same facet coordinates as the
    /// elastic section. B has units N s. Its sign depends on layer order;
    /// passivity is checked on the full six-component block, never on B alone.
    /// Semidefinite loss and an explicit zero layer remain legal.
    pub fn new_coupled(membrane: [f64; 9], coupling: [f64; 9], bending: [f64; 9],
        shear: [f64; 3]) -> Result<Self, PlateError>
    {
        let mut out = Self::new(membrane, bending, shear)?;
        super::admit_coupled_block(&membrane, &coupling, &bending, true)?;
        out.coupling = coupling;
        Ok(out)
    }
    /// A, D and shear resultants in the facet frame. Use `coupled_matrices`
    /// to retain the membrane/bending cross resultant of a laminate.
    pub const fn matrices(&self) -> ([f64; 9], [f64; 9], [[f64; 2]; 2]) {
        let [a,b,c] = self.shear;
        (self.membrane, self.bending, [[a,b],[b,c]])
    }
    /// Complete physical A/B/D/shear resultants, including cross-layer loss.
    pub const fn coupled_matrices(&self) -> ([f64; 9], [f64; 9], [f64; 9], [[f64; 2]; 2]) {
        let [a,b,c] = self.shear;
        (self.membrane, self.coupling, self.bending, [[a,b],[b,c]])
    }
    /// Explicit source zero; no weak damping is inserted to resolve a gauge.
    pub fn is_zero(&self) -> bool {
        self.membrane.iter().chain(&self.coupling).chain(&self.bending).chain(&self.shear).all(|x| *x == 0.0)
    }
}

/// Largest number of physical modes one viscosity projection admits. It bounds the stored element actions and the
/// dense `modes x modes` result; `max_projection_terms` still governs cost. fs-couple ties its shell ceiling to this
/// constant at compile time, so a body that fits the shell ceiling never reaches this refusal.
pub const MAX_VISCOSITY_MODES: usize = 1024;

/// Checked conservative operation count for condensation and modal projection.
/// This is cold computation, not a wall-clock promise.
pub fn projection_terms(nodes: usize, triangles: usize, modes: usize) -> Option<usize> {
    triangles.checked_mul(1_000_000usize.checked_add(
        4096usize.checked_mul(modes)?)?.checked_add(
        84usize.checked_mul(modes)?.checked_mul(modes)?)?)?
        .checked_add(6usize.checked_mul(nodes)?.checked_mul(modes)?)
}

pub(super) type PhysicalStrain = ([f64; 3], [f64; 3], [f64; 2]);

// One physical contraction for instantaneous and hereditary resultants.
// The original element supplies every basis strain and its elastic bubble
// expansion; neither material law re-condenses its own trial space.
pub(super) fn projected_strains(
    field: &element::PreparedStrainField,
    local: &[[f64; 20]],
    lambda: [f64; 3],
    output: &mut [PhysicalStrain],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), PlateError> {
    let basis: [PhysicalStrain; 20] = core::array::from_fn(|column| {
        let mut unit = [0.0; 20];
        unit[column] = 1.0;
        field.eval(&unit, lambda[1], lambda[2])
    });
    for (rate, strain) in local.iter().zip(output) {
        if cancelled() { return Err(PlateError::Cancelled); }
        let mut membrane = [0.0; 3];
        let mut bending = [0.0; 3];
        let mut shear = [0.0; 2];
        for (column, &value) in rate.iter().enumerate() {
            for k in 0..3 {
                membrane[k] += basis[column].0[k] * value;
                bending[k] += basis[column].1[k] * value;
            }
            for k in 0..2 { shear[k] += basis[column].2[k] * value; }
        }
        if membrane.iter().chain(&bending).chain(&shear).any(|v| !v.is_finite()) {
            return Err(bad("shell projected physical strain overflow"));
        }
        *strain = (membrane, bending, shear);
    }
    Ok(())
}

// Small projections fit the contiguous mode-major layout without a transpose.
const PACKED_VISCOSITY_MIN_MODES: usize = 128;

// Keep each modal pair's channel additions in the same order as f64::sum.
fn accumulate_viscosity_row(
    row: &mut [f64],
    components: &[f64],
    active: &[usize],
    n: usize,
    i: usize,
) -> Result<(), PlateError> {
    const TILE: usize = 16;
    for (tile_index, out) in row.chunks_mut(TILE).enumerate() {
        let first = i + tile_index * TILE;
        let mut sums = [-0.0; TILE];
        for &k in active {
            let component = &components[k * n..][..n];
            let left = component[i];
            let right = &component[first..][..out.len()];
            for (sum, &value) in sums.iter_mut().zip(right) {
                *sum += left * value;
            }
        }
        for (value, sum) in out.iter_mut().zip(sums) {
            *value += sum;
            if !value.is_finite() {
                return Err(bad("shell modal viscosity overflow"));
            }
        }
    }
    Ok(())
}

/// Project complete physical material dissipation on already expanded global
/// displacement/rotation vectors. For M-orthonormal modes the result is C [1/s].
/// Work-conjugate support frames must be expanded by MitcShellModel::expand,
/// never reconstructed using dof_map alone. No modal diagonalization occurs.
///
/// Geometry/section/budget admission precedes temporary allocations; cancellation
/// is polled at each element, quadrature rule and mode row. This function makes
/// no eigenpair, material-source, or truncation-accuracy claim.
/// # Errors
/// Missing coverage, invalid vectors, nonpositive viscosity, excessive work,
/// or a refused elastic enrichment.
#[allow(clippy::too_many_arguments)]
pub fn project_viscosity(
    mesh: &ShellMesh, directors: &NodalDirectors, sections: &[ShearShellSection],
    viscosity: &[ShearShellViscosity], modes: &[Vec<f64>],
    budget: MitcBudget, max_projection_terms: usize,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<f64>, PlateError> {
    if cancelled() { return Err(PlateError::Cancelled); }
    if mesh.nodes.len() > budget.max_nodes || mesh.tris.len() > budget.max_triangles {
        return Err(bad("shell viscosity exceeds its declared mesh budget"));
    }
    directors.validate(mesh)?;
    if sections.len() != mesh.tris.len() || viscosity.len() != mesh.tris.len()
        || modes.is_empty() || modes.len() > MAX_VISCOSITY_MODES
        || modes.iter().any(|p| p.len() != 6*mesh.nodes.len() || p.iter().any(|x| !x.is_finite())) {
        return Err(bad("shell viscosity requires complete sections and bounded physical mode vectors"));
    }
    let n = modes.len();
    if projection_terms(mesh.nodes.len(), mesh.tris.len(), n)
        .is_none_or(|work| work > max_projection_terms) {
        return Err(bad("shell viscosity projection exceeds its explicit work allowance"));
    }
    for section in sections { section.validate()?; }
    let mut out = vec![0.0; n*n];
    let mut components = (n >= PACKED_VISCOSITY_MIN_MODES).then(|| vec![0.0; 12 * n]);
    for (e, tri) in mesh.tris.iter().enumerate() {
        if cancelled() { return Err(PlateError::Cancelled); }
        if viscosity[e].is_zero() { continue; }
        let g = mesh.facet(e)?;
        let field = element::PreparedStrainField::new(mesh, tri, g,
            tri.map(|i| directors.vectors[i]), &sections[e], &mut cancelled)?;
        let law = viscosity[e].dissipation()?;
        let active: Vec<usize> = (0..12).filter(|&column| {
            if column < 6 { law.coupled.iter().any(|row| row[column] != 0.0) }
            else { law.shear[..2].iter().any(|row| row[column-6] != 0.0) }
        }).collect();
        let local: Vec<[f64; 20]> = modes.iter().map(|p| {
            let nodal = core::array::from_fn(|i| p[6*tri[i/6]+i%6]);
            field.expand(&nodal)
        }).collect();
        if local.iter().flatten().any(|v| !v.is_finite()) {
            return Err(bad("shell viscosity elastic expansion overflow"));
        }
        let mut channels = vec![[0.0; 12]; n];
        let mut strains = vec![([0.0; 3], [0.0; 3], [0.0; 2]); n];
        for (lambda, weight) in element::stiffness_rule() {
            if cancelled() { return Err(PlateError::Cancelled); }
            // Evaluate the ORIGINAL strain map once per quadrature point.
            // Form strain before constitutive factors: dense C assembly followed
            // by a modal contraction can erase resolved weak material channels.
            projected_strains(&field, &local, lambda, &mut strains, &mut cancelled)?;
            let scale = det::sqrt(g.area_m2) * det::sqrt(weight);
            for (mode, &(membrane, bending, shear)) in strains.iter().enumerate() {
                if cancelled() { return Err(PlateError::Cancelled); }
                channels[mode] = law.channels(membrane, bending, shear).map(|v| scale*v);
                if channels[mode].iter().any(|v| !v.is_finite()) {
                    return Err(bad("shell viscosity strain channel overflow"));
                }
            }
            if let Some(components) = components.as_mut() {
                for &k in &active {
                    for (value, mode) in components[k * n..][..n].iter_mut().zip(&channels) {
                        *value = mode[k];
                    }
                }
                for (i, row) in out.chunks_exact_mut(n).enumerate() {
                    if cancelled() { return Err(PlateError::Cancelled); }
                    accumulate_viscosity_row(&mut row[i..], components, &active, n, i)?;
                }
                continue;
            }
            for i in 0..n {
                if cancelled() { return Err(PlateError::Cancelled); }
                for j in i..n {
                    let value: f64 = active.iter().map(|&k| channels[i][k]*channels[j][k]).sum();
                    out[n*i+j] += value;
                    if !out[n*i+j].is_finite() { return Err(bad("shell modal viscosity overflow")); }
                    out[n*j+i] = out[n*i+j];
                }
            }
        }
    }
    if components.is_some() {
        // All upper entries have their final value before copying the transpose.
        for i in 1..n {
            let (previous_rows, rest) = out.split_at_mut(i * n);
            for (j, row) in previous_rows.chunks_exact(n).enumerate() {
                rest[j] = row[i];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shell::mitc::{element, ShellMass};

    #[test]
    fn g0_resolved_weak_material_loss_is_not_clipped_by_admission_tolerance() {
        let diagonal = 1.0 + 1e-14;
        let law = ShearShellViscosity::new_coupled(
            [1.0, 1.0, 0.0, 1.0, diagonal, 0.0, 0.0, 0.0, 1.0],
            [0.0; 9], [0.0; 9], [0.0; 3],
        ).unwrap();
        // Direct original-source quadratic form on [-1,1,0] is diagonal-1.
        // Its positive Schur pivot lies below the zero-eigenvalue allowance;
        // that allowance may admit rounding, but must never erase real heat.
        let expected = diagonal - 1.0;
        let power = law.dissipation().unwrap().power([-1.0, 1.0, 0.0], [0.0; 3], [0.0; 2]);
        assert!(power > 0.0);
        assert!((power / expected - 1.0).abs() < 4e-15, "{power:e} vs {expected:e}");
    }

    #[test]
    fn g0_modal_projection_preserves_resolved_weak_loss_and_exact_null_strain() {
        let mesh = ShellMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]], vec![[0, 1, 2]]).unwrap();
        let directors = NodalDirectors::new(&mesh, vec![[0.0, 0.0, 1.0]; 3], 0.9).unwrap();
        let amplitudes = [1.0, -2.0, 0.0, 0.5];
        let modes: Vec<Vec<f64>> = amplitudes.iter().map(|amplitude| {
            mesh.nodes.iter().flat_map(|p| [-amplitude*p[0], amplitude*p[1],
                0.0, 0.0, 0.0, 0.0]).collect()
        }).collect();
        for diagonal in [1.0, 1.0 + 1e-14, 1.0 + 1e-15] {
            let law = ShearShellViscosity::new(
                [1.0, 1.0, 0.0, 1.0, diagonal, 0.0, 0.0, 0.0, 0.0],
                [0.0; 9], [0.0; 3],
            ).unwrap();
            let projected = project_viscosity(&mesh, &directors, &[section()], &[law],
                &modes, MitcBudget { max_nodes: 3, max_triangles: 1 },
                2_000_000, || false).unwrap();
            let large_modes: Vec<_> = modes.iter().cycle()
                .take(PACKED_VISCOSITY_MIN_MODES + 1).cloned().collect();
            let packed = project_viscosity(&mesh, &directors, &[section()], &[law],
                &large_modes, MitcBudget { max_nodes: 3, max_triangles: 1 },
                4_000_000, || false).unwrap();
            for (i, row) in packed.chunks_exact(large_modes.len()).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    let a = i % amplitudes.len();
                    let b = j % amplitudes.len();
                    assert_eq!(value.to_bits(), projected[a * amplitudes.len() + b].to_bits(),
                        "packed projection differs at ({i}, {j})");
                }
            }
            for (i, a) in amplitudes.iter().enumerate() {
                for (j, b) in amplitudes.iter().enumerate() {
                    // Constant physical strain [-a,a,0]: the original tensor
                    // dissipates area * (V22-V12) * a*b. Assembling a dense
                    // nodal C first loses 1--10% of this resolved weak channel.
                    let expected = 0.5 * (diagonal - 1.0) * a * b;
                    let actual = projected[amplitudes.len()*i+j];
                    if expected == 0.0 {
                        assert_eq!(actual, 0.0, "undamped strain acquired loss");
                    } else {
                        assert!((actual / expected - 1.0).abs() < 1e-12,
                            "projected {actual:e} vs original tensor {expected:e}");
                    }
                }
            }
        }
    }

    fn section() -> ShearShellSection {
        ShearShellSection::from_orthotropic_solid(
            2.0e8,1.1e8,0.25,4.0e7,3.0e7,1.0e7,0.012,800.0,0.31,5.0/6.0).unwrap()
    }
    #[test]
    fn g0_same_elastic_enrichment_preserves_proportional_material_work() {
        let mesh=ShellMesh::new(vec![[0.0,0.0,0.0],[0.4,0.03,0.05],
            [0.07,0.3,0.04]],vec![[0,1,2]]).unwrap();
        let g=mesh.facet(0).unwrap();
        let normals=[g.frame[2];3];
        let section=section();
        let (a,d,s)=section.matrices();
        let tau=0.0017;
        let law=ShearShellViscosity::new(a.map(|v|tau*v),d.map(|v|tau*v),
            [s[0][0]*tau,s[0][1]*tau,s[1][1]*tau]).unwrap();
        let (k,_)=element::matrices(&mesh,&mesh.tris[0],&g,normals,&section,ShellMass::Consistent,&mut ||false).unwrap();
        let c=element::viscosity_matrix(&mesh,&mesh.tris[0],&g,normals,&section,&law,&mut ||false).unwrap();
        let scale=k.iter().flatten().map(|x|x.abs()).fold(0.0_f64,f64::max)*tau;
        for i in 0..18 { for j in 0..18 {
            assert!((c[i][j]-tau*k[i][j]).abs()<2e-11*scale);
        } }
        let directors=NodalDirectors::new(&mesh,normals.to_vec(),0.9).unwrap();
        let vectors=vec![(0..18).map(|i|((i*7+3) as f64).sin()*0.03).collect::<Vec<_>>(),
            (0..18).map(|i|((i*11+2) as f64).cos()*0.07).collect()];
        let budget=MitcBudget {max_nodes:3,max_triangles:1};
        let projected=project_viscosity(&mesh,&directors,&[section],&[law],&vectors,
            budget,2_000_000,||false).unwrap();
        for i in 0..2 {for j in 0..2 {
            let mut expected=0.0;
            for a in 0..18 {for b in 0..18 {expected+=vectors[i][a]*c[a][b]*vectors[j][b];}}
            assert!((projected[2*i+j]-expected).abs()<1e-12*expected.abs().max(1.0));
        }}
        assert_ne!(projected[1],0.0);
        assert!(projected[0]*projected[3]>=projected[1]*projected[1]);
        assert!(project_viscosity(&mesh,&directors,&[section],&[law],&vectors,budget,1,||false).is_err());
        assert!(project_viscosity(&mesh,&directors,&[section],&[law],&vectors,budget,2_000_000,||true).is_err());
    }
    #[test]
    fn g0_explicit_zero_and_indefinite_viscosity_have_no_hidden_regularization() {
        let zero=ShearShellViscosity::new([0.0;9],[0.0;9],[0.0;3]).unwrap();
        assert!(zero.is_zero());
        let mut v=[0.0;9]; v[0]=1.0; v[4]=1.0; v[8]=1.0; v[1]=2.0; v[3]=2.0;
        assert!(ShearShellViscosity::new(v,[0.0;9],[0.0;3]).is_err());
        assert!(ShearShellViscosity::new([0.0;9],[0.0;9],[1.0,2.0,1.0]).is_err());
    }

    #[test]
    fn g1_coupled_loss_uses_the_same_complete_elastic_trial_space() {
        let mesh=ShellMesh::new(vec![[0.0,0.0,0.0],[0.4,0.03,0.05],
            [0.07,0.3,0.04]],vec![[0,1,2]]).unwrap();
        let g=mesh.facet(0).unwrap();
        let base=section(); let (a,d,s)=base.matrices(); let z=0.001;
        let section=ShearShellSection::new_coupled(
            fs_material::sheet::SheetMatrix::from_coefficients(a).unwrap(),a.map(|v|z*v),
            fs_material::sheet::SheetMatrix::from_coefficients(core::array::from_fn(|k|d[k]+z*z*a[k])).unwrap(),
            [s[0][0],s[0][1],s[1][1]],1.0,base.areal_mass_kg_m2(),
            z*base.areal_mass_kg_m2(),base.rotary_inertia_kg()+z*z*base.areal_mass_kg_m2(),0.0).unwrap();
        let (a,b,d,s)=section.coupled_matrices(); let tau=0.0017;
        let law=ShearShellViscosity::new_coupled(a.map(|v|tau*v),b.map(|v|tau*v),d.map(|v|tau*v),
            [s[0][0]*tau,s[0][1]*tau,s[1][1]*tau]).unwrap();
        let (k,_)=element::matrices(&mesh,&mesh.tris[0],&g,[g.frame[2];3],&section,
            ShellMass::Consistent,&mut ||false).unwrap();
        let c=element::viscosity_matrix(&mesh,&mesh.tris[0],&g,[g.frame[2];3],&section,&law,&mut ||false).unwrap();
        let scale=k.iter().flatten().map(|x|x.abs()).fold(0.0_f64,f64::max)*tau;
        for i in 0..18 { for j in 0..18 {
            assert!((c[i][j]-tau*k[i][j]).abs()<2e-11*scale);
        } }
    }

    #[test]
    fn g0_signed_coupled_loss_is_admitted_only_as_a_passive_full_block() {
        let directional=|v|[v,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0];
        assert!(ShearShellViscosity::new_coupled(directional(4.0),directional(-2.0),
            directional(1.0),[0.0;3]).is_ok());
        assert!(ShearShellViscosity::new_coupled(directional(4.0),directional(2.01),
            directional(1.0),[0.0;3]).is_err());
        assert!(ShearShellViscosity::new_coupled([0.0;9],directional(1.0),
            [0.0;9],[0.0;3]).is_err());
    }

    #[test]
    fn directional_membrane_loss_matches_affine_channel_energy_and_keeps_null_modes() {
        let mesh=ShellMesh::new(vec![[0.0,0.0,0.0],[1.0,0.0,0.0],
            [0.0,1.0,0.0]],vec![[0,1,2]]).unwrap();
        let directors=NodalDirectors::new(&mesh,vec![[0.0,0.0,1.0];3],0.9).unwrap();
        let a=[1.0,-2.0,0.0,0.0,0.5,3.0,0.0,-1.0];
        let modes:Vec<Vec<f64>>=a.iter().enumerate().map(|(i,slope)| {
            mesh.nodes.iter().flat_map(|p| [slope*p[0]+i as f64*p[1]+0.25,
                0.7*p[0]-0.3*p[1],0.0,0.0,0.0,0.0]).collect()
        }).collect();
        let law=ShearShellViscosity::new([4.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
            [0.0;9],[0.0;3]).unwrap();
        let projected=project_viscosity(&mesh,&directors,&[section()],&[law],&modes,
            MitcBudget{max_nodes:3,max_triangles:1},2_000_000,||false).unwrap();
        for i in 0..a.len() {for j in 0..a.len() {
            // Independent affine membrane energy: area * A11 * du_i/dx * du_j/dx.
            let expected=0.5*4.0*a[i]*a[j];
            assert!((projected[a.len()*i+j]-expected).abs()<2e-12);
        }}
        assert!(ShearShellViscosity::new([0.0;9],[0.0;9],[4.0,6.0,9.0]).is_ok());
        assert!(ShearShellViscosity::new([0.0;9],[0.0;9],[0.0,1.0,0.0]).is_err());
    }
}
