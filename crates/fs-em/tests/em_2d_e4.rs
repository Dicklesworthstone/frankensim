//! E4 2-D planar A_z and axisymmetric A_phi/r magnetostatics conformance,
//! closed-form oracles (coaxial cable, permeable sphere in uniform field),
//! PM recoil orientation round-trip, potential-lane Hessian/Legendre receipts,
//! strongly monotone nonintegrable H(B) Newton globalization + force-claim
//! refusal, FEEC 8-lane formulation proof, and release no-mock gate for
//! `frankensim-ext-em-2d-magnetostatics-zcdl`.

use std::f64::consts::PI;

use fs_em::planar::{
    MagneticError, PlanarMagnetostatics,
    axisymmetric::AxisymmetricMagnetostatics,
    monotone::{
        GyroAnisotropicReluctivity, MonotoneMagneticError, MonotoneNewtonControls,
        MonotoneReluctivityLaw, PlanarMonotoneMagnetostatics, certify_planar_az_formulation,
        verify_potential_lane_receipt,
    },
    nonlinear::{
        IsotropicMagneticMaterial, NonlinearMagneticControls, PlanarNonlinearMagnetostatics,
    },
    permanent::{PlanarMagneticMaterial, PlanarRecoilMaterial},
};
use fs_evidence::ValidityDomain;
use fs_feec::{
    assembly::{incidence_to_csr, stiffness},
    formulation::{QoiConvergenceWitness, RefinementLevel},
    weighted::WeightedAssemblyLimits,
    weighted2::{CellWeight2, weighted_mass_matrix_2d},
};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    field_storage::{
        MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY,
        nonlinear::{REVERSIBLE_FIELD_STRENGTH_PROPERTY, ReversibleMagneticMaterial},
        permanent::{
            FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_PERMEABILITY_PROPERTY, REMANENT_FLUX_DENSITY_PROPERTY, ResolvedRecoilMaterial,
        },
    },
    state_point::{
        MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
        ScalarPropertyRequirement, resolve_material_state_point,
    },
};
use fs_qty::{Dims, QuantitySpec, Temperature};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::CheckedCgConfig;
use fs_sparse::Csr;

const MU0: f64 = 4.0e-7 * PI;
const RELUCTIVITY_DIMS: Dims = Dims([-1, -1, 2, 0, 2, 0]);

fn limits() -> WeightedAssemblyLimits {
    WeightedAssemblyLimits {
        max_cells: 20_000,
        max_dofs: 50_000,
        max_triplets: 200_000,
    }
}

fn cg_config() -> CheckedCgConfig {
    CheckedCgConfig {
        tolerance: 1.0e-12,
        max_iterations: 4_000,
        max_corrections: 2,
    }
}

fn linear_material(mu: f64, tag: &str) -> ResolvedMaterialStatePoint {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(MAGNETIC_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS),
            value: PropertyValue::Scalar {
                value: mu,
                dims: MAGNETIC_PERMEABILITY_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: format!("synthetic linear permeability {tag}"),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: tag.into(),
            phase: "solid".into(),
            process: "synthetic-e4".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let req = ScalarPropertyRequirement::try_new(
        MAGNETIC_PERMEABILITY_PROPERTY,
        MAGNETIC_PERMEABILITY_DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )
    .unwrap();
    resolve_material_state_point(
        &card,
        &QueryPoint::new(),
        &[req],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

fn saturating_reversible_material() -> ReversibleMagneticMaterial {
    // Strictly convex monotone saturating curve H(B) = nu_0 * B + nu_sat * B^3 on B in [0, 3.0] T.
    let nu_0 = 1.0 / (250.0 * MU0);
    let nu_sat = 2.0e5;
    let knots: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let b = 3.0 * (i as f64) / 60.0;
            let h = nu_0 * b + nu_sat * b * b * b;
            (b, h)
        })
        .collect();
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(REVERSIBLE_FIELD_STRENGTH_PROPERTY, FIELD_STRENGTH_DIMS),
            value: PropertyValue::Curve {
                abscissa: "B".into(),
                abscissa_dims: FLUX_DENSITY_DIMS,
                knots,
                dims: FIELD_STRENGTH_DIMS,
            },
            validity: ValidityDomain::unconstrained()
                .with_quantity("T", QuantitySpec::dimensional(Temperature::DIMS), 200.0, 500.0)
                .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0, 3.0),
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: "manufactured saturating reversible H(B) curve".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic-soft-iron".into(),
            phase: "solid".into(),
            process: "reversible-e4".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let pt = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(Temperature::DIMS), 300.0)
        .unwrap()
        .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0)
        .unwrap();
    ReversibleMagneticMaterial::resolve(
        &card,
        &pt,
        "B",
        3.0,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

fn recoil_material(mu: f64, br: f64) -> ResolvedRecoilMaterial {
    let mut claims = ClaimSet::new();
    for (name, dims, value) in [
        (RECOIL_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS, mu),
        (REMANENT_FLUX_DENSITY_PROPERTY, FLUX_DENSITY_DIMS, br),
        (RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY, FIELD_STRENGTH_DIMS, -2.0e6),
        (RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY, FIELD_STRENGTH_DIMS, 2.0e6),
        (RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, FIELD_STRENGTH_DIMS, 2.0e6),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: "manufactured NdFeB-class recoil fixture".into(),
                    license: "test-only".into(),
                    artifact: None,
                },
            })
            .unwrap();
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic-recoil-magnet".into(),
            phase: "solid".into(),
            process: "recoil-e4".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    ResolvedRecoilMaterial::resolve(&card, &QueryPoint::new(), MaterialPropertySelection::SingleClaimOnly)
        .unwrap()
}

fn unit_square_mesh(n: usize, thickness: f64, label: &str) -> TriComplex2 {
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            vertices.push([(i as f64) / (n as f64), (j as f64) / (n as f64)]);
        }
    }
    let mut faces = Vec::with_capacity(2 * n * n);
    let idx = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            let v00 = idx(i, j);
            let v10 = idx(i + 1, j);
            let v01 = idx(i, j + 1);
            let v11 = idx(i + 1, j + 1);
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    TriComplex2::from_indexed_triangles(label, vertices, faces, Metric2::planar(thickness).unwrap())
        .unwrap()
}

fn annulus_mesh(r_in: f64, r_out: f64, nr: usize, nt: usize, thickness: f64) -> TriComplex2 {
    let mut vertices = Vec::with_capacity((nr + 1) * nt);
    for ir in 0..=nr {
        let r = r_in + (r_out - r_in) * (ir as f64) / (nr as f64);
        for it in 0..nt {
            let theta = 2.0 * PI * (it as f64) / (nt as f64);
            vertices.push([r * theta.cos(), r * theta.sin()]);
        }
    }
    let idx = |ir: usize, it: usize| (ir * nt + (it % nt)) as u32;
    let mut faces = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let a = idx(ir, it);
            let b = idx(ir + 1, it);
            let c = idx(ir + 1, it + 1);
            let d = idx(ir, it + 1);
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    TriComplex2::from_indexed_triangles(
        "coaxial-annulus",
        vertices,
        faces,
        Metric2::planar(thickness).unwrap(),
    )
    .unwrap()
}

fn restrict_csr_to_free(full: &Csr, free: &[usize]) -> Csr {
    let n = full.nrows();
    let mut map = vec![usize::MAX; n];
    for (i, &v) in free.iter().enumerate() {
        map[v] = i;
    }
    let mut row_ptr = Vec::with_capacity(free.len() + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for &v in free {
        let (c_slice, v_slice) = full.row(v);
        for (&w, &val) in c_slice.iter().zip(v_slice) {
            if map[w] != usize::MAX {
                cols.push(map[w]);
                vals.push(val);
            }
        }
        row_ptr.push(cols.len());
    }
    Csr::from_parts(free.len(), free.len(), row_ptr, cols, vals)
}

fn run_az_mms_level(n: usize) -> (RefinementLevel, TriComplex2, Csr, usize) {
    let mu = MU0;
    let nu = 1.0 / mu;
    let mesh = unit_square_mesh(n, 1.0, &format!("mms-az-{n}"));
    let air = linear_material(mu, "air-mms");
    let mats = vec![air; mesh.faces().len()];
    let prob = PlanarMagnetostatics::new(mesh.clone(), mats, limits(), &mut || false).unwrap();

    // Manufactured A_exact(x,y) = sin(pi x) sin(pi y), J_z = 2 pi^2 / mu * sin(pi x) sin(pi y).
    let exact = |p: [f64; 2]| (PI * p[0]).sin() * (PI * p[1]).sin();
    let mut currents = Vec::with_capacity(mesh.faces().len());
    for face in mesh.faces() {
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
        currents.push(2.0 * PI * PI * nu * exact([cx, cy]));
    }
    let mut bc = Vec::new();
    let mut free = Vec::new();
    for (v, p) in mesh.vertices().iter().enumerate() {
        if p[0] <= 1.0e-12 || p[0] >= 1.0 - 1.0e-12 || p[1] <= 1.0e-12 || p[1] >= 1.0 - 1.0e-12 {
            bc.push((v, 0.0));
        } else {
            free.push(v);
        }
    }
    let field = prob.solve(&currents, &bc, cg_config(), &mut || false).unwrap();

    // Compute L2 error via 3-point edge-midpoint quadrature (exact for quadratic P1^2).
    let mut l2_sq = 0.0_f64;
    for (t, face) in mesh.faces().iter().enumerate() {
        let vol = mesh.face_measure(t).unwrap();
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let a_v = face.map(|v| field.potential_wb_m()[v as usize]);
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let mid = [0.5 * (pts[i][0] + pts[j][0]), 0.5 * (pts[i][1] + pts[j][1])];
            let a_num = 0.5 * (a_v[i] + a_v[j]);
            let err = a_num - exact(mid);
            l2_sq += (vol / 3.0) * err * err;
        }
    }
    let l2_err = l2_sq.sqrt();

    // Assemble restricted SPD stiffness via fs-feec for coercivity & condition number witness.
    let weights = vec![CellWeight2::Scalar(nu); mesh.faces().len()];
    let mass = weighted_mass_matrix_2d(&mesh, 1, &weights, RELUCTIVITY_DIMS, limits(), &mut || false)
        .unwrap();
    let d0 = incidence_to_csr(&mesh.d0());
    let k_full = stiffness(&d0, mass.matrix());
    let k_free = restrict_csr_to_free(&k_full, &free);
    let stab = fs_feec::formulation::estimate_spd_coercivity(&k_free, 24, 500, &mut || false).unwrap();
    let level = RefinementLevel {
        h: 1.0 / (n as f64),
        ndof: free.len(),
        condition_number: stab.condition_number(),
        error: l2_err,
    };
    (level, mesh, k_free, bc.len())
}

#[test]
fn g1_coaxial_cable_closed_form_and_az_mms_ladder_certified() {
    // 1. Coaxial cable annular air gap r in [R1, R2], current I = 100 A inside inner conductor.
    let r_in = 0.01;
    let r_out = 0.03;
    let current_a = 100.0;
    let a_exact = |r: f64| -(MU0 * current_a / (2.0 * PI)) * (r / r_in).ln();
    let b_exact = |r: f64| MU0 * current_a / (2.0 * PI * r);

    let mut coax_errs = Vec::new();
    for (nr, nt) in [(6, 24), (12, 48)] {
        let mesh = annulus_mesh(r_in, r_out, nr, nt, 1.0);
        let air = linear_material(MU0, "coax-air");
        let prob = PlanarMagnetostatics::new(
            mesh.clone(),
            vec![air; mesh.faces().len()],
            limits(),
            &mut || false,
        )
        .unwrap();
        let mut bc = Vec::new();
        for (v, p) in mesh.vertices().iter().enumerate() {
            let r = p[0].hypot(p[1]);
            if (r - r_in).abs() < 1.0e-9 {
                bc.push((v, 0.0));
            } else if (r - r_out).abs() < 1.0e-9 {
                bc.push((v, a_exact(r_out)));
            }
        }
        let zeros = vec![0.0; mesh.faces().len()];
        let field = prob.solve(&zeros, &bc, cg_config(), &mut || false).unwrap();
        let mut max_a_rel = 0.0_f64;
        let a_scale = a_exact(r_out).abs();
        for (v, p) in mesh.vertices().iter().enumerate() {
            let r = p[0].hypot(p[1]);
            let rel = (field.potential_wb_m()[v] - a_exact(r)).abs() / a_scale;
            max_a_rel = max_a_rel.max(rel);
        }
        let mut max_b_rel = 0.0_f64;
        for (t, face) in mesh.faces().iter().enumerate() {
            let pts = face.map(|v| mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            let r = cx.hypot(cy);
            let b = field.magnetic_flux_density_t()[t];
            let b_mag = b[0].hypot(b[1]);
            let rel = (b_mag - b_exact(r)).abs() / b_exact(r);
            max_b_rel = max_b_rel.max(rel);
        }
        coax_errs.push((max_a_rel, max_b_rel));
    }
    assert!(
        coax_errs[1].0 < 0.01 && coax_errs[1].0 < 0.35 * coax_errs[0].0,
        "coaxial A_z must converge at ~O(h^2): {coax_errs:?}"
    );
    assert!(
        coax_errs[1].1 < 0.06 && coax_errs[1].1 < 0.65 * coax_errs[0].1,
        "coaxial |B| must converge under refinement: {coax_errs:?}"
    );

    // 2. 2-D P1 A_z MMS convergence ladder + FEEC 8-lane FormulationProofLane certificate.
    let (l4, _, _, _) = run_az_mms_level(4);
    let (l8, _, _, _) = run_az_mms_level(8);
    let (l16, mesh16, k_free16, n_bc16) = run_az_mms_level(16);
    let conv = QoiConvergenceWitness::from_ladder(2.0, 0.2, vec![l4, l8, l16]).unwrap();
    let cert = certify_planar_az_formulation(
        &mesh16,
        &k_free16,
        n_bc16,
        (1.0 / MU0, 1.0 / MU0),
        None,
        conv,
        "e4.em_2d.planar_az_mms",
        &mut || false,
    )
    .expect("8-lane FEEC formulation proof for planar A_z");
    assert!((cert.lane().qoi_convergence.asymptotic_order - 2.0).abs() <= 0.2);
}

#[test]
fn g1_axisymmetric_sphere_in_uniform_field_closed_form() {
    // Permeable sphere of radius R=0.25 with mu_r=5 in uniform axial field B0=0.1 T.
    // Exact interior field: B_z_in = 3 * mu_r / (mu_r + 2) * B0 = 15/7 * B0.
    // Meridional domain (r, z) in [0, L] x [-L, L] partitioned radially around the sphere.
    let r_sphere = 0.25_f64;
    let r_outer = 1.25_f64;
    let mu_r = 5.0_f64;
    let b0 = 0.1_f64;
    let b_inside_exact = (3.0 * mu_r / (mu_r + 2.0)) * b0;
    let dipole_factor = (mu_r - 1.0) / (mu_r + 2.0);
    let u_exact = |r: f64, z: f64| -> f64 {
        let rho = r.hypot(z);
        if rho <= r_sphere {
            0.5 * b_inside_exact
        } else {
            let ratio = r_sphere / rho;
            0.5 * b0 * (1.0 + 2.0 * dipole_factor * ratio * ratio * ratio)
        }
    };

    // Build a sphere-conforming meridional (r, z) polar grid: rho in [0, r_outer], polar angle phi in [0, pi].
    let build_meridional_sphere_mesh = |n_in: usize, n_out: usize, n_phi: usize| -> (TriComplex2, Vec<bool>) {
        // Radial rings: 0 (origin), 1..=n_in (inside sphere, ring n_in is r_sphere), n_in+1..=n_in+n_out (outside).
        let mut radii = Vec::with_capacity(n_in + n_out + 1);
        radii.push(0.0);
        for i in 1..=n_in {
            radii.push(r_sphere * (i as f64) / (n_in as f64));
        }
        for i in 1..=n_out {
            let t = (i as f64) / (n_out as f64);
            radii.push(r_sphere + (r_outer - r_sphere) * t * t);
        }
        let mut vertices = vec![[0.0, 0.0]]; // vertex 0 is origin (r=0, z=0)
        for &rho in &radii[1..] {
            for j in 0..=n_phi {
                let phi = PI * (j as f64) / (n_phi as f64);
                let r = if j == 0 || j == n_phi { 0.0 } else { rho * phi.sin() };
                let z = rho * phi.cos();
                vertices.push([r, z]);
            }
        }
        let ring_v = |ir: usize, j: usize| -> u32 { (1 + (ir - 1) * (n_phi + 1) + j) as u32 };
        let mut faces = Vec::new();
        let mut inside = Vec::new();
        // First ring around origin.
        for j in 0..n_phi {
            faces.push([0, ring_v(1, j + 1), ring_v(1, j)]);
            inside.push(true);
        }
        // Subsequent annular meridional rings.
        let n_rings = radii.len() - 1;
        for ir in 1..n_rings {
            let is_in = ir < n_in;
            for j in 0..n_phi {
                let v00 = ring_v(ir, j);
                let v10 = ring_v(ir + 1, j);
                let v11 = ring_v(ir + 1, j + 1);
                let v01 = ring_v(ir, j + 1);
                faces.push([v00, v11, v10]);
                inside.push(is_in);
                faces.push([v00, v01, v11]);
                inside.push(is_in);
            }
        }
        let mesh = TriComplex2::from_indexed_triangles(
            "axisym-permeable-sphere",
            vertices,
            faces,
            Metric2::axisymmetric(2.0 * PI).unwrap(),
        )
        .unwrap();
        (mesh, inside)
    };

    let mut errs = Vec::new();
    for (n_in, n_out, n_phi) in [(3, 6, 12), (6, 12, 24), (9, 18, 36)] {
        let (mesh, inside) = build_meridional_sphere_mesh(n_in, n_out, n_phi);
        let mat_in = linear_material(mu_r * MU0, "sphere-core");
        let mat_out = linear_material(MU0, "sphere-air");
        let mats: Vec<_> = inside
            .iter()
            .map(|&is_in| if is_in { mat_in.clone() } else { mat_out.clone() })
            .collect();
        let prob = AxisymmetricMagnetostatics::new(mesh.clone(), mats, limits(), &mut || false).unwrap();
        let mut bc = Vec::new();
        for (v, &[r, z]) in mesh.vertices().iter().enumerate() {
            if (r.hypot(z) - r_outer).abs() < 1.0e-9 {
                bc.push((v, u_exact(r, z)));
            }
        }
        let zeros = vec![0.0; mesh.faces().len()];
        let field = prob.solve(&zeros, &bc, cg_config(), &mut || false).unwrap();

        // Measure mean interior axial B_z across all sphere triangles.
        let mut sum_bz = 0.0_f64;
        let mut sum_vol = 0.0_f64;
        for (t, &is_in) in inside.iter().enumerate() {
            if is_in {
                let vol = mesh.face_measure(t).unwrap();
                let verts_b = field.cell_vertex_flux_density_t()[t];
                let bz_avg = (verts_b[0][1] + verts_b[1][1] + verts_b[2][1]) / 3.0;
                sum_bz += vol * bz_avg;
                sum_vol += vol;
            }
        }
        let mean_bz = sum_bz / sum_vol;
        let rel_err = (mean_bz - b_inside_exact).abs() / b_inside_exact;
        errs.push(rel_err);
    }
    assert!(
        errs[2] < 0.015 && errs[1] < 0.4 * errs[0] && errs[2] < 0.6 * errs[1],
        "axisymmetric permeable sphere B_z must match 3*mu_r/(mu_r+2)*B0 and converge monotonically: {errs:?}"
    );
}

#[test]
fn g1_g3_pm_recoil_orientation_roundtrip_and_potential_lane_receipt() {
    // 1. Permanent magnet orientation-convention round-trip (rotation covariance & sign flip).
    let base_mesh = unit_square_mesh(4, 0.5, "pm-rot-base");
    let theta = 0.65_f64;
    let (s, c) = (theta.sin(), theta.cos());
    let rot2 = |v: [f64; 2]| [c * v[0] - s * v[1], s * v[0] + c * v[1]];
    let rot_verts: Vec<[f64; 2]> = base_mesh.vertices().iter().copied().map(rot2).collect();
    let rot_mesh = TriComplex2::from_indexed_triangles(
        "pm-rot-rotated",
        rot_verts,
        base_mesh.faces().to_vec(),
        Metric2::planar(0.5).unwrap(),
    )
    .unwrap();

    let rec = recoil_material(1.05 * MU0, 1.2);
    let air = linear_material(MU0, "pm-air");
    let make_models = |mesh: &TriComplex2, dir: [f64; 2]| -> Vec<PlanarMagneticMaterial> {
        mesh.faces()
            .iter()
            .map(|face| {
                let pts = face.map(|v| mesh.vertices()[v as usize]);
                let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
                let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
                if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.75 {
                    PlanarMagneticMaterial::Recoil(PlanarRecoilMaterial::new(rec.clone(), dir).unwrap())
                } else {
                    PlanarMagneticMaterial::Linear(air.clone())
                }
            })
            .collect()
    };
    let dir0 = [1.0, 0.0];
    let base_models = make_models(&base_mesh, dir0);
    // Assign the exact same cell indices in rotated mesh with rotated direction.
    let rot_models: Vec<PlanarMagneticMaterial> = base_models
        .iter()
        .map(|m| match m {
            PlanarMagneticMaterial::Linear(mat) => PlanarMagneticMaterial::Linear(mat.clone()),
            PlanarMagneticMaterial::Recoil(_) => {
                PlanarMagneticMaterial::Recoil(PlanarRecoilMaterial::new(rec.clone(), rot2(dir0)).unwrap())
            }
        })
        .collect();
    let flip_models: Vec<PlanarMagneticMaterial> = base_models
        .iter()
        .map(|m| match m {
            PlanarMagneticMaterial::Linear(mat) => PlanarMagneticMaterial::Linear(mat.clone()),
            PlanarMagneticMaterial::Recoil(_) => {
                PlanarMagneticMaterial::Recoil(PlanarRecoilMaterial::new(rec.clone(), [-1.0, 0.0]).unwrap())
            }
        })
        .collect();

    let boundary_of = |mesh: &TriComplex2| -> Vec<(usize, f64)> {
        let mut bc = Vec::new();
        for (v, p) in base_mesh.vertices().iter().enumerate() {
            let _ = mesh;
            if p[0] <= 1.0e-12 || p[0] >= 1.0 - 1.0e-12 || p[1] <= 1.0e-12 || p[1] >= 1.0 - 1.0e-12 {
                bc.push((v, 0.0));
            }
        }
        bc
    };
    let bc = boundary_of(&base_mesh);
    let zeros = vec![0.0; base_mesh.faces().len()];

    let p_base = PlanarMagnetostatics::new_with_material_models(
        base_mesh.clone(),
        base_models,
        limits(),
        &mut || false,
    )
    .unwrap();
    let p_rot = PlanarMagnetostatics::new_with_material_models(
        rot_mesh,
        rot_models,
        limits(),
        &mut || false,
    )
    .unwrap();
    let p_flip = PlanarMagnetostatics::new_with_material_models(
        base_mesh.clone(),
        flip_models,
        limits(),
        &mut || false,
    )
    .unwrap();

    let f_base = p_base.solve(&zeros, &bc, cg_config(), &mut || false).unwrap();
    let f_rot = p_rot.solve(&zeros, &bc, cg_config(), &mut || false).unwrap();
    let f_flip = p_flip.solve(&zeros, &bc, cg_config(), &mut || false).unwrap();

    for (v, (&a0, (&ar, &af))) in f_base
        .potential_wb_m()
        .iter()
        .zip(f_rot.potential_wb_m().iter().zip(f_flip.potential_wb_m()))
        .enumerate()
    {
        assert!((a0 - ar).abs() < 1.0e-11, "vertex {v}: A_z not rotation invariant");
        assert!((a0 + af).abs() < 1.0e-11, "vertex {v}: A_z not odd under Br -> -Br");
    }
    for t in 0..base_mesh.faces().len() {
        let b_rot_expected = rot2(f_base.magnetic_flux_density_t()[t]);
        let b_rot_actual = f_rot.magnetic_flux_density_t()[t];
        assert!(
            (b_rot_expected[0] - b_rot_actual[0]).hypot(b_rot_expected[1] - b_rot_actual[1]) < 1.0e-10,
            "triangle {t}: B did not rotate covariantly"
        );
    }

    // 2. Potential-based nonlinear H(B) + recoil magnet -> Hessian symmetry, convexity, Legendre receipt.
    let sat = saturating_reversible_material();
    let nl_mats: Vec<IsotropicMagneticMaterial> = base_mesh
        .faces()
        .iter()
        .map(|face| {
            let pts = face.map(|v| base_mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.50 {
                IsotropicMagneticMaterial::Reversible(sat.clone())
            } else if cx > 0.25 && cx < 0.75 && cy >= 0.50 && cy < 0.75 {
                IsotropicMagneticMaterial::Recoil(
                    PlanarRecoilMaterial::new(rec.clone(), [0.0, 1.0]).unwrap(),
                )
            } else {
                IsotropicMagneticMaterial::Linear(air.clone())
            }
        })
        .collect();
    let nl_prob = PlanarNonlinearMagnetostatics::new(base_mesh.clone(), nl_mats, limits(), &mut || false)
        .unwrap();
    let mut currents = vec![0.0; base_mesh.faces().len()];
    for (t, face) in base_mesh.faces().iter().enumerate() {
        let pts = face.map(|v| base_mesh.vertices()[v as usize]);
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        if cx < 0.25 {
            currents[t] = 5.0e5;
        }
    }
    let init = vec![0.0; base_mesh.vertices().len()];
    let nl_controls = NonlinearMagneticControls {
        absolute_residual_tolerance_a_m: 1.0e-11,
        relative_residual_tolerance: 1.0e-11,
        max_newton_iterations: 30,
        max_backtracks: 20,
        linear: cg_config(),
    };
    let nl_field = nl_prob
        .solve(&currents, &bc, &init, nl_controls, &mut || false)
        .unwrap();
    let receipt = verify_potential_lane_receipt(&nl_field, 1.0e-11, 1.0e-12)
        .expect("potential-lane Hessian & Legendre receipt");
    assert!(receipt.min_hessian_eigenvalue_m_h > 0.0);
    assert!(
        receipt.max_hessian_asymmetry_m_h
            <= 1.0e-12 * receipt.max_hessian_eigenvalue_m_h.max(1.0)
    );
    assert!(receipt.supports_virtual_work);
    // Potential-based lane permits rigid_magnet_virtual_work on the accepted static field.
    let disp = vec![[0.0, 0.0]; base_mesh.vertices().len()];
    let vw = nl_field.rigid_magnet_virtual_work(&disp, &mut || false).unwrap();
    assert!(vw.abs() < 1.0e-14);
}

#[test]
fn g0_g1_monotone_nonintegrable_lane_newton_logs_and_force_claim_refusal() {
    let mesh = unit_square_mesh(6, 1.0, "monotone-gyro-core");
    let nu_air = 1.0 / MU0;
    let gyro_core = GyroAnisotropicReluctivity {
        nu_0_m_h: 4.0e3,
        nu_sat_m_h_per_t2: 1.5e4,
        principal_anisotropy: [1.0, 1.4],
        gamma_0_m_h: 9.0e2,
        gamma_1_m_h_per_t2: 2.5e3,
        max_flux_density_t: 2.5,
        coercivity_lower_bound_m_h: 2.0e3,
        label: "gyro-aniso-nonintegrable-core".to_owned(),
    };
    gyro_core.validate().unwrap();
    let linear_air_law = GyroAnisotropicReluctivity {
        nu_0_m_h: nu_air,
        nu_sat_m_h_per_t2: 0.0,
        principal_anisotropy: [1.0, 1.0],
        gamma_0_m_h: 0.0,
        gamma_1_m_h_per_t2: 0.0,
        max_flux_density_t: 10.0,
        coercivity_lower_bound_m_h: 0.9 * nu_air,
        label: "linear-air".to_owned(),
    };

    let laws: Vec<GyroAnisotropicReluctivity> = mesh
        .faces()
        .iter()
        .map(|face| {
            let pts = face.map(|v| mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.75 {
                gyro_core.clone()
            } else {
                linear_air_law.clone()
            }
        })
        .collect();

    let prob = PlanarMonotoneMagnetostatics::new(mesh.clone(), laws.clone(), limits(), &mut || false)
        .unwrap();

    // 1. Verify analytic nonsymmetric Fréchet Jacobian against central finite differences
    //    AND verify genuine interior nonsymmetry ||K_free - K_free^T|| > 0!
    let probe_pot: Vec<f64> = mesh
        .vertices()
        .iter()
        .map(|&[x, y]| {
            if x <= 1.0e-12 || x >= 1.0 - 1.0e-12 || y <= 1.0e-12 || y >= 1.0 - 1.0e-12 {
                0.0
            } else {
                0.08 * (PI * x).sin() * (PI * y).sin()
                    + 0.04 * x * (1.0 - x) * y * (1.0 - y) * (x + 0.3)
            }
        })
        .collect();
    let (_r0, jac_full) = prob.assemble_jacobian(&probe_pot, &mut || false).unwrap();
    let mut bc = Vec::new();
    let mut free = Vec::new();
    for (v, p) in mesh.vertices().iter().enumerate() {
        if p[0] <= 1.0e-12 || p[0] >= 1.0 - 1.0e-12 || p[1] <= 1.0e-12 || p[1] >= 1.0 - 1.0e-12 {
            bc.push((v, 0.0));
        } else {
            free.push(v);
        }
    }
    let jac_free = restrict_csr_to_free(&jac_full, &free);
    let mut max_asym = 0.0_f64;
    for r in 0..jac_free.nrows() {
        let (cols, vals) = jac_free.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            max_asym = max_asym.max((v - jac_free.get(c, r)).abs());
        }
    }
    assert!(
        max_asym > 1.0,
        "gyrotropic core interface must yield genuinely nonsymmetric Jacobian, got max_asym={max_asym:e}"
    );

    // Directional finite-difference check of J * d against (r(A + eps d) - r(A - eps d)) / (2 eps).
    let dir: Vec<f64> = mesh
        .vertices()
        .iter()
        .enumerate()
        .map(|(i, &[x, y])| if i % 2 == 0 { 0.3 * x * (1.0 - y) } else { -0.2 * y * (1.0 - x) })
        .collect();
    let eps = 1.0e-7;
    let p_plus: Vec<f64> = probe_pot.iter().zip(&dir).map(|(a, d)| a + eps * d).collect();
    let p_minus: Vec<f64> = probe_pot.iter().zip(&dir).map(|(a, d)| a - eps * d).collect();
    let (r_plus, _) = prob.assemble_jacobian(&p_plus, &mut || false).unwrap();
    let (r_minus, _) = prob.assemble_jacobian(&p_minus, &mut || false).unwrap();
    let mut j_dir = vec![0.0; mesh.vertices().len()];
    jac_full.spmv(&dir, &mut j_dir);
    let mut fd_err = 0.0_f64;
    let mut j_norm = 0.0_f64;
    for (&jd, (&rp, &rm)) in j_dir.iter().zip(r_plus.iter().zip(&r_minus)) {
        let fd = (rp - rm) / (2.0 * eps);
        fd_err = fd_err.hypot(jd - fd);
        j_norm = j_norm.hypot(jd);
    }
    assert!(
        fd_err <= 1.0e-7 * j_norm,
        "analytic nonsymmetric Jacobian must match central FD: rel_err={:.3e}",
        fd_err / j_norm
    );

    // 2. Solve strongly monotone nonintegrable problem with Newton-FGMRES + globalization log.
    let currents: Vec<f64> = mesh
        .faces()
        .iter()
        .map(|face| {
            let pts = face.map(|v| mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            3.0e4 * (PI * cx).sin() * (PI * cy).sin()
        })
        .collect();
    let init = vec![0.0; mesh.vertices().len()];
    let controls = MonotoneNewtonControls {
        absolute_residual_tolerance_a_m: 1.0e-11,
        relative_residual_tolerance: 1.0e-11,
        max_newton_iterations: 25,
        max_backtracks: 16,
        linear_relative_tolerance: 1.0e-12,
        krylov_restart: 40,
        max_krylov_cycles: 30,
    };
    let field = prob
        .solve(&currents, &bc, &init, controls, &mut || false)
        .expect("strongly monotone Newton-FGMRES solve");
    assert!(field.final_residual_norm_a_m() <= field.residual_target_a_m());
    assert!(field.newton_history().len() >= 2);
    let receipt = field.coercivity_receipt();
    assert!(receipt.min_sym_eigenvalue_m_h >= gyro_core.coercivity_lower_bound_m_h());
    assert!(receipt.max_curl_h_m_h > 100.0);
    assert!(!receipt.is_integrable_potential);
    assert!(!receipt.supports_virtual_work);

    // 3. Explicit energy, coenergy, and virtual-work FORCE-CLAIM REFUSALS!
    assert!(matches!(
        field.stored_energy_j(),
        Err(MonotoneMagneticError::NoPotentialEnergyRefused { .. })
    ));
    assert!(matches!(
        field.coenergy_j(),
        Err(MonotoneMagneticError::NoPotentialEnergyRefused { .. })
    ));
    let disp = vec![[0.01, 0.0]; mesh.vertices().len()];
    assert!(matches!(
        field.virtual_work(&disp),
        Err(MonotoneMagneticError::MonotoneForceClaimRefused { .. })
    ));

    // 4. Bitwise deterministic replay.
    let field_replay = prob
        .solve(&currents, &bc, &init, controls, &mut || false)
        .unwrap();
    assert_eq!(
        field.potential_wb_m().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        field_replay.potential_wb_m().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 5. Cancellation, zero-iteration nonconvergence, out-of-range B, and coercivity-violation refusals!
    assert!(matches!(
        prob.solve(&currents, &bc, &init, controls, &mut || true),
        Err(MonotoneMagneticError::Magnetic(MagneticError::Cancelled))
    ));
    let zero_iter_controls = MonotoneNewtonControls {
        max_newton_iterations: 0,
        ..controls
    };
    assert!(matches!(
        prob.solve(&currents, &bc, &init, zero_iter_controls, &mut || false),
        Err(MonotoneMagneticError::Nonconvergence { .. })
    ));

    // Hostile twin A: impossible coercivity lower bound exceeds actual lambda_min(sym(dH/dB)).
    let mut bad_coercive_laws = laws.clone();
    bad_coercive_laws[0].coercivity_lower_bound_m_h = 1.0e12;
    let bad_coercive_prob =
        PlanarMonotoneMagnetostatics::new(mesh.clone(), bad_coercive_laws, limits(), &mut || false)
            .unwrap();
    assert!(matches!(
        bad_coercive_prob.solve(&currents, &bc, &init, controls, &mut || false),
        Err(MonotoneMagneticError::CoercivityViolation { .. })
    ));

    // Hostile twin B: tiny admitted B ceiling causes immediate FieldRange refusal (no silent extrapolation).
    let mut tiny_b_laws = laws;
    for l in &mut tiny_b_laws {
        l.max_flux_density_t = 1.0e-9;
    }
    let tiny_b_prob =
        PlanarMonotoneMagnetostatics::new(mesh, tiny_b_laws, limits(), &mut || false).unwrap();
    let tiny_b_res = tiny_b_prob.solve(&currents, &bc, &probe_pot, controls, &mut || false);
    assert!(matches!(tiny_b_res, Err(MonotoneMagneticError::FieldRange { .. })));
}

#[test]
fn e4_em_2d_end_to_end_gate() {
    // 1. 2-D A_z MMS convergence ladder + FEEC 8-lane certificate.
    let (l4, _, _, _) = run_az_mms_level(4);
    let (l8, _, _, _) = run_az_mms_level(8);
    let (l16, mesh16, k_free16, n_bc16) = run_az_mms_level(16);
    let conv = QoiConvergenceWitness::from_ladder(2.0, 0.2, vec![l4, l8, l16]).unwrap();
    let cert = certify_planar_az_formulation(
        &mesh16,
        &k_free16,
        n_bc16,
        (1.0 / MU0, 1.0 / MU0),
        None,
        conv,
        "e4.em_2d.planar_az_mms",
        &mut || false,
    )
    .unwrap();
    let mms_slope = cert.lane().qoi_convergence.asymptotic_order;

    // 2. Potential-based nonlinear + recoil solve with verified Hessian/Legendre receipt.
    let mesh = unit_square_mesh(6, 1.0, "e4-gate-mesh");
    let air = linear_material(MU0, "e4-air");
    let sat = saturating_reversible_material();
    let rec = recoil_material(1.05 * MU0, 1.1);
    let nl_mats: Vec<IsotropicMagneticMaterial> = mesh
        .faces()
        .iter()
        .map(|face| {
            let pts = face.map(|v| mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.50 {
                IsotropicMagneticMaterial::Reversible(sat.clone())
            } else if cx > 0.25 && cx < 0.75 && cy >= 0.50 && cy < 0.75 {
                IsotropicMagneticMaterial::Recoil(
                    PlanarRecoilMaterial::new(rec.clone(), [1.0, 0.0]).unwrap(),
                )
            } else {
                IsotropicMagneticMaterial::Linear(air.clone())
            }
        })
        .collect();
    let bc: Vec<(usize, f64)> = mesh
        .vertices()
        .iter()
        .enumerate()
        .filter(|(_, p)| p[0] <= 1.0e-12 || p[0] >= 1.0 - 1.0e-12 || p[1] <= 1.0e-12 || p[1] >= 1.0 - 1.0e-12)
        .map(|(v, _)| (v, 0.0))
        .collect();
    let currents = vec![2.0e4; mesh.faces().len()];
    let init = vec![0.0; mesh.vertices().len()];
    let nl_prob = PlanarNonlinearMagnetostatics::new(mesh.clone(), nl_mats, limits(), &mut || false)
        .unwrap();
    let nl_field = nl_prob
        .solve(
            &currents,
            &bc,
            &init,
            NonlinearMagneticControls {
                absolute_residual_tolerance_a_m: 1.0e-11,
                relative_residual_tolerance: 1.0e-11,
                max_newton_iterations: 30,
                max_backtracks: 20,
                linear: cg_config(),
            },
            &mut || false,
        )
        .unwrap();
    let pot_receipt = verify_potential_lane_receipt(&nl_field, 1.0e-11, 1.0e-12).unwrap();

    // 3. Strongly monotone nonintegrable H(B) Newton-FGMRES solve + explicit force refusal + replay.
    let gyro = GyroAnisotropicReluctivity {
        nu_0_m_h: 4.0e3,
        nu_sat_m_h_per_t2: 1.2e4,
        principal_anisotropy: [1.0, 1.3],
        gamma_0_m_h: 8.0e2,
        gamma_1_m_h_per_t2: 2.0e3,
        max_flux_density_t: 2.5,
        coercivity_lower_bound_m_h: 2.0e3,
        label: "e4-gyro-core".to_owned(),
    };
    let air_law = GyroAnisotropicReluctivity {
        nu_0_m_h: 1.0 / MU0,
        nu_sat_m_h_per_t2: 0.0,
        principal_anisotropy: [1.0, 1.0],
        gamma_0_m_h: 0.0,
        gamma_1_m_h_per_t2: 0.0,
        max_flux_density_t: 10.0,
        coercivity_lower_bound_m_h: 0.9 / MU0,
        label: "e4-air".to_owned(),
    };
    let mono_laws: Vec<_> = mesh
        .faces()
        .iter()
        .map(|face| {
            let pts = face.map(|v| mesh.vertices()[v as usize]);
            let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
            if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.75 {
                gyro.clone()
            } else {
                air_law.clone()
            }
        })
        .collect();
    let mono_prob =
        PlanarMonotoneMagnetostatics::new(mesh.clone(), mono_laws, limits(), &mut || false).unwrap();
    let mono_ctrl = MonotoneNewtonControls {
        absolute_residual_tolerance_a_m: 1.0e-11,
        relative_residual_tolerance: 1.0e-11,
        max_newton_iterations: 25,
        max_backtracks: 16,
        linear_relative_tolerance: 1.0e-12,
        krylov_restart: 40,
        max_krylov_cycles: 30,
    };
    let mono_field = mono_prob
        .solve(&currents, &bc, &init, mono_ctrl, &mut || false)
        .unwrap();
    let mono_replay = mono_prob
        .solve(&currents, &bc, &init, mono_ctrl, &mut || false)
        .unwrap();
    let replay_exact = mono_field
        .potential_wb_m()
        .iter()
        .zip(mono_replay.potential_wb_m())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(replay_exact);

    // 4. Hostile twins: monotone force claim refused, non-unit PM direction refused, non-coercive refused.
    let hostile_force_refused = mono_field
        .virtual_work(&vec![[0.01, 0.0]; mesh.vertices().len()])
        .is_err();
    let hostile_energy_refused = mono_field.stored_energy_j().is_err();
    let hostile_pm_dir_refused = PlanarRecoilMaterial::new(rec, [2.0, 0.0]).is_err();
    assert!(hostile_force_refused && hostile_energy_refused && hostile_pm_dir_refused);

    println!(
        "E4_EM_2D_OK case=e4.em_2d seed=0 mms_order={mms_slope:.4} pot_duality={:.3e} pot_hess_min={:.3e} mono_iters={} mono_res={:.3e} mono_curl_h={:.3e} mono_coercivity={:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        pot_receipt.max_legendre_duality_residual_j,
        pot_receipt.min_hessian_eigenvalue_m_h,
        mono_field.newton_history().len() - 1,
        mono_field.final_residual_norm_a_m(),
        mono_field.coercivity_receipt().max_curl_h_m_h,
        mono_field.coercivity_receipt().min_sym_eigenvalue_m_h,
    );
}
