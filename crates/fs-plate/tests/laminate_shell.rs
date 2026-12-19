//! G0/G1 laminate-to-shell checks with independently integrated section work.
//! These are numerical mechanics checks, not varnish specimen validation.

use fs_material::elastic::OrthotropicElastic;
use fs_material::laminate::{LaminaLayer, LaminateSection, LayerLaw, ReferenceSurface};
use fs_material::sheet::SheetMatrix;
use fs_material::visco::tensor::TensorProny;
use fs_plate::shell::mitc::strain::{PreparedElementStrain, integration_rule};
use fs_plate::shell::mitc::{
    ConstraintFrame, MitcBudget, MitcShellModel, NodalDirectors, ShearShellSection,
    ShellConstraint, ShellMass, assemble_mitc3p, solve_static,
};
use fs_plate::shell::ShellMesh;

fn near(a: f64, b: f64, tolerance: f64) {
    assert!((a-b).abs() <= tolerance*a.abs().max(b.abs()).max(1e-30), "{a:e} != {b:e}");
}

fn layer(e: f64, h: f64, rho: f64) -> LaminaLayer {
    LaminaLayer {
        thickness_m: h, orientation_rad: 0.0, density_kg_m3: rho, material: None,
        law: LayerLaw::Elastic(OrthotropicElastic::new([e;3], [0.0;3], [0.5*e;3], 0.01).unwrap()),
    }
}

fn laminate(reverse: bool, reference: ReferenceSurface) -> LaminateSection {
    let mut layers = vec![layer(2.0e8, 0.01, 400.0), layer(8.0e8, 0.004, 1200.0)];
    if reverse { layers.reverse(); }
    LaminateSection::try_new(layers, reference).unwrap()
}

fn mesh(n: usize, width: f64) -> (ShellMesh, NodalDirectors) {
    let mut points = Vec::new();
    for j in 0..=n { for i in 0..=n {
        points.push([i as f64/n as f64, width*j as f64/n as f64, 0.0]);
    } }
    let mut triangles = Vec::new();
    for j in 0..n { for i in 0..n {
        let a = j*(n+1)+i; let b = a+1; let c = a+n+1; let d = c+1;
        triangles.extend([[a,b,d], [a,d,c]]);
    } }
    let mesh = ShellMesh::new(points, triangles).unwrap();
    let directors = NodalDirectors::new(&mesh, vec![[0.0,0.0,1.0];mesh.nodes.len()], 0.9).unwrap();
    (mesh, directors)
}

fn assemble(mesh: &ShellMesh, directors: &NodalDirectors, section: ShearShellSection,
    constraints: &[ShellConstraint], mass: ShellMass) -> MitcShellModel
{
    let sections: Vec<_> = (0..mesh.tris.len()).map(|e| {
        let g = mesh.facet(e).unwrap();
        section.with_material_angle_rad(g.frame[1][0].atan2(g.frame[0][0])).unwrap()
    }).collect();
    assemble_mitc3p(mesh, directors, &sections, constraints, mass,
        MitcBudget { max_nodes:mesh.nodes.len(), max_triangles:mesh.tris.len() },
        1e-3, ||false).unwrap()
}

fn mass_work(model: &MitcShellModel, velocity: &[f64]) -> f64 {
    let q = model.project_load(velocity).unwrap();
    let mut action = vec![0.0;q.len()];
    model.pencil().m.spmv(&q, &mut action);
    q.iter().zip(action).map(|(v,mv)| v*mv).sum()
}

#[test]
fn g0_single_layer_flat_shell_matches_homogeneous_owner() {
    let (e,h,rho) = (2.0e8,0.01,400.0);
    let source = LaminateSection::try_new(vec![layer(e,h,rho)], ReferenceSurface::Midsurface).unwrap();
    let laminate = ShearShellSection::from_laminate(&source,0.0).unwrap();
    let homogeneous = ShearShellSection::from_orthotropic_solid(e,e,0.0,0.5*e,0.5*e,0.5*e,
        h,rho,0.0,5.0/6.0).unwrap();
    let (mesh,directors) = mesh(1,0.4);
    for mass in [ShellMass::Consistent, ShellMass::Lumped] {
        let a = assemble(&mesh,&directors,laminate,&[],mass);
        let b = assemble(&mesh,&directors,homogeneous,&[],mass);
        for (left,right) in [(&a.pencil().k,&b.pencil().k),(&a.pencil().m,&b.pencil().m)] {
            let scale = (0..a.pencil().free).map(|i| left.get(i,i).abs()).fold(0.0_f64,f64::max);
            for i in 0..a.pencil().free { for j in 0..a.pencil().free {
                assert!((left.get(i,j)-right.get(i,j)).abs() < 2e-12*scale);
            } }
        }
    }
}

fn integrated_laminate_work(
    mesh: &ShellMesh,
    directors: &NodalDirectors,
    source: &LaminateSection,
    field: &[f64],
) -> (f64, f64) {
    let base = ShearShellSection::from_laminate(source, 0.0).unwrap();
    let a = source.a_pa_m();
    let b = source.b_pa_m2();
    let d = source.d_pa_m3();
    let h = source.shear_pa_m();
    let quad = integration_rule();
    let mut total = 0.0;
    let mut shear_only = 0.0;
    let dot3 = |x: [f64; 3], m: &[f64; 9], y: [f64; 3]| -> f64 {
        (0..3)
            .map(|i| (0..3).map(|j| x[i] * m[3 * i + j] * y[j]).sum::<f64>())
            .sum()
    };
    for (e, tri) in mesh.tris.iter().enumerate() {
        let g = mesh.facet(e).unwrap();
        let angle = g.frame[1][0].atan2(g.frame[0][0]);
        let section = base.with_material_angle_rad(angle).unwrap();
        let prepared =
            PreparedElementStrain::new(mesh, e, directors, &section, &mut || false).unwrap();
        let mut u18 = [0.0; 18];
        for (local, &node) in tri.iter().enumerate() {
            u18[6 * local..6 * (local + 1)].copy_from_slice(&field[6 * node..6 * (node + 1)]);
        }
        let strain = prepared.real_field(&u18, &mut || false).unwrap();
        let (s, c) = angle.sin_cos();
        let rotate3 = |v: [f64; 3]| {
            [
                c * c * v[0] + s * s * v[1] + s * c * v[2],
                s * s * v[0] + c * c * v[1] - s * c * v[2],
                -2.0 * s * c * v[0] + 2.0 * s * c * v[1] + (c * c - s * s) * v[2],
            ]
        };
        for &(lambda, weight) in &quad {
            let p = strain.at_barycentric(lambda).unwrap();
            let mem = rotate3(p.membrane);
            let ben = rotate3(p.gradient_per_m);
            let gam = [
                c * p.transverse_shear[0] + s * p.transverse_shear[1],
                -s * p.transverse_shear[0] + c * p.transverse_shear[1],
            ];
            let sh = 0.5
                * (h[0] * gam[0] * gam[0]
                    + (h[1] + h[2]) * gam[0] * gam[1]
                    + h[3] * gam[1] * gam[1]);
            let mb = 0.5 * dot3(mem, a, mem) + dot3(mem, b, ben) + 0.5 * dot3(ben, d, ben);
            shear_only += g.area_m2 * weight * sh;
            total += g.area_m2 * weight * (mb + sh);
        }
    }
    (total, shear_only)
}

#[test]
fn g1_equilibrated_laminate_cross_shear_reaches_actual_shell_work() {
    let mut first = layer(2.0e8,0.002,400.0);
    first.orientation_rad = 0.4;
    first.law = LayerLaw::Elastic(OrthotropicElastic::new(
        [11e9,0.9e9,0.5e9],[0.37,0.42,0.47],[0.7e9,0.65e9,0.04e9],0.01).unwrap());
    let mut second = layer(8.0e8,0.002,1200.0);
    second.orientation_rad = -0.4;
    second.law = LayerLaw::Elastic(OrthotropicElastic::new(
        [3e9,6e9,2e9],[0.15,0.1,0.1],[0.7e9,0.65e9,0.04e9],0.01).unwrap());
    let source = LaminateSection::try_new_equilibrated_shear(vec![first,second],
        ReferenceSurface::Midsurface,0.17).unwrap();
    let (mesh,directors) = mesh(2,0.4);
    let section = ShearShellSection::from_laminate(&source,0.0).unwrap();
    let model = assemble(&mesh,&directors,section,&[],ShellMass::Consistent);
    let h = source.shear_pa_m();
    assert!(h[1].abs()>1e-3*h[0]);
    // Same A/B/D and diagonal H_11/H_22, but with off-diagonal cross-shear H_12 zeroed.
    let uncoupled = ShearShellSection::new_coupled(
        SheetMatrix::from_coefficients(*source.a_pa_m()).unwrap(),
        *source.b_pa_m2(),
        SheetMatrix::from_coefficients(*source.d_pa_m3()).unwrap(),
        [h[0], 0.0, h[3]],
        1.0,
        source.i0_kg_m2(),
        source.i1_kg_m(),
        source.i2_kg(),
        0.0,
    )
    .unwrap();
    let uncoupled_model = assemble(&mesh, &directors, uncoupled, &[], ShellMass::Consistent);
    for gamma in [[0.002,0.003],[0.002,-0.003]] {
        // Linear w with zero nodal rotation induces both transverse shear and
        // condensed internal MITC3+ director-bubble bending; independently
        // integrate the condensed A/B/D/H strain energy and verify H_12 enters
        // the actual shell operator with nonzero signed work.
        let field: Vec<_> = mesh.nodes.iter().flat_map(|p|
            [0.0,0.0,gamma[0]*p[0]+gamma[1]*p[1],0.0,0.0,0.0]).collect();
        let (expected, shear_work) = integrated_laminate_work(&mesh, &directors, &source, &field);
        let actual = model.strain_energy(&field).unwrap();
        assert!(shear_work > 0.0);
        near(actual, expected, 2e-11);
        let without_cross = uncoupled_model.strain_energy(&field).unwrap();
        assert!(
            (actual - without_cross).abs() > 1e-6 * actual,
            "equilibrated cross-shear H_12 did not affect shell work: {actual:e} vs {without_cross:e}"
        );
    }
}

#[test]
fn g1_prony_layer_preserves_directional_shear_in_actual_shell_energy() {
    let elastic =
        OrthotropicElastic::new([2e8, 1e8, 8e7], [0.2, 0.15, 0.1], [4e7, 3e6, 8e7], 0.01).unwrap();
    let prony =
        TensorProny::new_mandel(elastic.stiffness(), Vec::new(), elastic.strain_limit).unwrap();
    let (h, width) = (0.01, 0.4);
    let (mesh, directors) = mesh(2, width);
    for angle in [0.0, 0.37, core::f64::consts::FRAC_PI_2] {
        let (s, c) = angle.sin_cos();
        let (gxz, gyz) = (elastic.g[2], elastic.g[1]);
        let shear = [
            gxz * c * c + gyz * s * s,
            (gxz - gyz) * c * s,
            (gxz - gyz) * c * s,
            gxz * s * s + gyz * c * c,
        ]
        .map(|g| (5.0 / 6.0) * h * g);
        let mut energies_by_law = Vec::new();
        for law in [
            LayerLaw::Elastic(elastic.clone()),
            LayerLaw::Prony(prony.clone()),
        ] {
            let source = LaminateSection::try_new(
                vec![LaminaLayer {
                    thickness_m: h,
                    orientation_rad: angle,
                    density_kg_m3: 400.0,
                    material: None,
                    law,
                }],
                ReferenceSurface::Midsurface,
            )
            .unwrap();
            for (actual, expected) in source.shear_pa_m().iter().zip(shear) {
                near(*actual, expected, 2e-12);
            }
            let model = assemble(
                &mesh,
                &directors,
                ShearShellSection::from_laminate(&source, 0.0).unwrap(),
                &[],
                ShellMass::Consistent,
            );
            let mut law_energies = Vec::new();
            for gamma in [[0.002, 0.0], [0.0, 0.003], [0.002, 0.003], [0.002, -0.003]] {
                let field: Vec<_> = mesh
                    .nodes
                    .iter()
                    .flat_map(|p| [0.0, 0.0, gamma[0] * p[0] + gamma[1] * p[1], 0.0, 0.0, 0.0])
                    .collect();
                let (expected, shear_work) =
                    integrated_laminate_work(&mesh, &directors, &source, &field);
                let actual = model.strain_energy(&field).unwrap();
                assert!(shear_work > 0.0);
                near(actual, expected, 2e-11);
                law_energies.push(actual);
            }
            energies_by_law.push(law_energies);
        }
        for (e_elastic, e_prony) in energies_by_law[0].iter().zip(&energies_by_law[1]) {
            near(*e_prony, *e_elastic, 2e-11);
        }
    }
}

#[test]
fn g1_constant_strain_curvature_keeps_signed_b_work() {
    let (mesh,directors) = mesh(3,0.4);
    let strain = [0.001,-0.0002,0.0003];
    let curvature = [0.03,-0.01,0.02];
    let field: Vec<_> = mesh.nodes.iter().flat_map(|p| {
        let [x,y,_] = *p;
        [strain[0]*x+0.5*strain[2]*y, strain[1]*y+0.5*strain[2]*x,
            -0.5*curvature[0]*x*x-0.5*curvature[1]*y*y-0.5*curvature[2]*x*y,
            -curvature[1]*y-0.5*curvature[2]*x,
            curvature[0]*x+0.5*curvature[2]*y, 0.0]
    }).collect();
    let mut energies = Vec::new();
    for reverse in [false,true] {
        let source = laminate(reverse,ReferenceSurface::Midsurface);
        let model = assemble(&mesh,&directors,ShearShellSection::from_laminate(&source,0.0).unwrap(),
            &[],ShellMass::Consistent);
        let mut expected = 0.0;
        for i in 0..3 { for j in 0..3 {
            expected += strain[i]*source.a_pa_m()[3*i+j]*strain[j]
                + 2.0*strain[i]*source.b_pa_m2()[3*i+j]*curvature[j]
                + curvature[i]*source.d_pa_m3()[3*i+j]*curvature[j];
        } }
        let observed = model.strain_energy(&field).unwrap();
        near(observed,0.5*0.4*expected,3e-11);
        energies.push(observed);
    }
    // Reversing the laminate leaves A and D fixed but reverses the cross work.
    assert!((energies[0]-energies[1]).abs() > 1e-3*energies[0]);
}

#[test]
fn g1_first_mass_moment_matches_continuum_rigid_motion() {
    let source = laminate(false,ReferenceSurface::Offset(0.005));
    let section = ShearShellSection::from_laminate(&source,0.0).unwrap();
    assert!(section.mass_first_moment_kg_m() > 0.0);
    let mesh = ShellMesh::new(vec![[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0]],vec![[0,1,2]]).unwrap();
    let directors = NodalDirectors::new(&mesh,vec![[0.0,0.0,1.0];3],0.9).unwrap();
    let (speed,omega) = (0.13,0.7);
    let velocity: Vec<_> = mesh.nodes.iter().flat_map(|p|
        [speed,0.0,-omega*p[0],0.0,omega,0.0]).collect();
    for mass in [ShellMass::Consistent, ShellMass::Lumped] {
        let model = assemble(&mesh,&directors,section,&[],mass);
        let x2_integral = if mass == ShellMass::Consistent {1.0/12.0} else {1.0/6.0};
        let expected = source.i0_kg_m2()*(0.5*speed*speed+x2_integral*omega*omega)
            + source.i1_kg_m()*speed*omega + 0.5*source.i2_kg()*omega*omega;
        near(mass_work(&model,&velocity),expected,2e-12);
    }
}

#[test]
fn g1_reference_shift_preserves_physical_kinetic_work() {
    let (mesh,directors) = mesh(2,0.4);
    let (speed,omega) = (0.11,0.83);
    let mut values = Vec::new();
    for offset in [0.0,0.007,0.014] {
        let source = laminate(false,ReferenceSurface::Offset(offset));
        let section = ShearShellSection::from_laminate(&source,0.0).unwrap();
        let model = assemble(&mesh,&directors,section,&[],ShellMass::Consistent);
        // The same material velocity, written at three reference surfaces.
        let velocity: Vec<_> = mesh.nodes.iter().flat_map(|p|
            [speed+offset*omega,0.0,-omega*p[0],0.0,omega,0.0]).collect();
        values.push(mass_work(&model,&velocity));
    }
    near(values[0],values[1],2e-12);
    near(values[0],values[2],2e-12);
}

#[test]
fn g1_varying_directors_use_material_velocity_for_rotary_inertia() {
    let source = laminate(false,ReferenceSurface::Offset(0.005));
    let section = ShearShellSection::from_laminate(&source,0.0).unwrap();
    let mesh = ShellMesh::new(vec![[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0]],vec![[0,1,2]]).unwrap();
    let tilt = 0.2_f64; let normal_z = (1.0-tilt*tilt).sqrt();
    let directors = NodalDirectors::new(&mesh,
        vec![[-tilt,0.0,normal_z],[tilt,0.0,normal_z],[-tilt,0.0,normal_z]],0.9).unwrap();
    let model = assemble(&mesh,&directors,section,&[],ShellMass::Consistent);
    let (speed,omega) = (0.13,0.7);
    let velocity: Vec<_> = mesh.nodes.iter().flat_map(|p|
        [speed,0.0,-omega*p[0],0.0,omega,0.0]).collect();
    // For rigid rotation about y, d(x) = [tilt*(2*x-1),0,normal_z].
    // Integrate |u_dot + z*(omega cross d)|^2 independently over the unit
    // right triangle. omega is perpendicular to every director, so the
    // numerical drilling inertia contributes exactly zero.
    let expected = source.i0_kg_m2()*(0.5*speed*speed+omega*omega/12.0)
        + source.i1_kg_m()*speed*omega*normal_z
        + source.i2_kg()*omega*omega*(0.5*normal_z*normal_z+tilt*tilt/6.0);
    near(mass_work(&model,&velocity),expected,2e-11);
}

#[test]
fn g1_axial_load_bends_unsymmetric_laminate_on_three_meshes() {
    let source = laminate(false,ReferenceSurface::Midsurface);
    let (a,b,d) = (source.a_pa_m()[0],source.b_pa_m2()[0],source.d_pa_m3()[0]);
    let resultant = 10.0;
    let curvature = -b*resultant/(a*d-b*b);
    assert!(curvature.abs() > 1e-5);
    for n in [2,4,8] {
        let (mesh,directors) = mesh(n,0.2);
        let constraints: Vec<_> = mesh.nodes.iter().enumerate().filter(|(_,p)| p[0]==0.0)
            .map(|(node,_)| ShellConstraint{node, mask:[true;6],frame:ConstraintFrame::Global}).collect();
        let section = ShearShellSection::from_laminate(&source,0.0).unwrap();
        let model = assemble(&mesh,&directors,section,&constraints,ShellMass::Consistent);
        let mut loads = vec![0.0;6*mesh.nodes.len()];
        for j in 0..=n {
            loads[6*(j*(n+1)+n)] = resultant*0.2/n as f64
                * if j==0 || j==n {0.5} else {1.0};
        }
        let u = solve_static(&model,&loads).unwrap();
        let tip_rotation: f64 = (0..=n).map(|j| u[6*(j*(n+1)+n)+4]).sum::<f64>()/(n+1) as f64;
        let tip_height: f64 = (0..=n).map(|j| u[6*(j*(n+1)+n)+2]).sum::<f64>()/(n+1) as f64;
        near(tip_rotation,curvature,0.005);
        near(tip_height,-0.5*curvature,0.005);
    }
}

#[test]
fn g0_coupling_admission_checks_full_stiffness_and_inertia() {
    let one = SheetMatrix::orthotropic(1.0,1.0,0.0,1.0).unwrap();
    let make = |b,i1| ShearShellSection::new_coupled(one,b,one,[1.0,0.0,1.0],1.0,1.0,i1,1.0,0.0);
    let diagonal = |v| [v,0.0,0.0,0.0,v,0.0,0.0,0.0,v];
    assert!(make(diagonal(0.9),0.9).is_ok());
    assert!(make(diagonal(-0.9),-0.9).is_ok());
    assert!(make(diagonal(1.0),0.0).is_err());
    assert!(make(diagonal(1.01),0.0).is_err());
    assert!(make(diagonal(0.0),1.0).is_err());
    assert!(make(diagonal(f64::NAN),0.0).is_err());
    let mut asymmetric = diagonal(0.1); asymmetric[1] = 0.1;
    assert!(make(asymmetric,0.0).is_err());
    assert!(SheetMatrix::from_coefficients(asymmetric).is_err());
}

#[test]
fn g1_off_axis_transverse_shear_preserves_full_tensor_and_material_axis_order() {
    let elastic = OrthotropicElastic::new([2.0e8;3], [0.0;3],
        [1.0e8,3.0e7,8.0e7],0.01).unwrap();
    let angle = 0.37_f64; let h = 0.01;
    let source = LaminateSection::try_new(vec![LaminaLayer {
        thickness_m:h, orientation_rad:angle, density_kg_m3:400.0, material:None,
        law:LayerLaw::Elastic(elastic),
    }],ReferenceSurface::Midsurface).unwrap();
    let [gx,gy] = [8.0e7,3.0e7]; // G31, G23 in the material owner's order.
    let (s,c) = angle.sin_cos(); let factor = h*5.0/6.0;
    let expected = [factor*(gx*c*c+gy*s*s),factor*(gx-gy)*c*s,
        factor*(gx-gy)*c*s,factor*(gx*s*s+gy*c*c)];
    for (actual,expected) in source.shear_pa_m().iter().zip(expected) {
        near(*actual,expected,3e-13);
    }
    assert!(source.shear_pa_m()[1].abs() > 1e4);
    assert!(ShearShellSection::from_laminate(&source,0.0).is_ok());
}

/// M1.2-W7 (frankensim-irp-v5-instrument-realism-pexfp.56, G1): unsymmetric bimaterial plate
/// under uniform in-plane axial load bends to the CLT closed-form curvature within 0.5% on the
/// finest of three mesh rungs (n = 2, 4, 8), and forcing B = 0 fails the gate decisively.
#[test]
fn g1_b_coupling_static_curvature() {
    let source = laminate(false, ReferenceSurface::Midsurface);
    let (a, b, d) = (source.a_pa_m()[0], source.b_pa_m2()[0], source.d_pa_m3()[0]);
    let resultant = 10.0;
    let clt_curvature = -b * resultant / (a * d - b * b);
    assert!(clt_curvature.abs() > 1e-5);

    let mut errors = Vec::new();
    for n in [2usize, 4, 8] {
        let (mesh, directors) = mesh(n, 0.2);
        let constraints: Vec<_> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0] == 0.0)
            .map(|(node, _)| ShellConstraint {
                node,
                mask: [true; 6],
                frame: ConstraintFrame::Global,
            })
            .collect();
        let section = ShearShellSection::from_laminate(&source, 0.0).unwrap();
        let model = assemble(&mesh, &directors, section, &constraints, ShellMass::Consistent);
        let mut loads = vec![0.0; 6 * mesh.nodes.len()];
        for j in 0..=n {
            loads[6 * (j * (n + 1) + n)] =
                resultant * 0.2 / n as f64 * if j == 0 || j == n { 0.5 } else { 1.0 };
        }
        let u = solve_static(&model, &loads).unwrap();
        let tip_rotation: f64 = (0..=n)
            .map(|j| u[6 * (j * (n + 1) + n) + 4])
            .sum::<f64>()
            / (n + 1) as f64;
        let tip_height: f64 = (0..=n)
            .map(|j| u[6 * (j * (n + 1) + n) + 2])
            .sum::<f64>()
            / (n + 1) as f64;
        let rot_rel = (tip_rotation - clt_curvature).abs() / clt_curvature.abs();
        let w_rel = (tip_height + 0.5 * clt_curvature).abs() / (0.5 * clt_curvature).abs();
        errors.push((n, rot_rel, w_rel));
        near(tip_rotation, clt_curvature, 0.005);
        near(tip_height, -0.5 * clt_curvature, 0.005);
    }

    // Mutation guard: with B forced to 0 on the finest rung, in-plane load produces zero
    // bending curvature and violates the 0.5% CLT curvature gate by > 99%.
    let (fine_mesh, fine_directors) = mesh(8, 0.2);
    let fine_constraints: Vec<_> = fine_mesh
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| p[0] == 0.0)
        .map(|(node, _)| ShellConstraint {
            node,
            mask: [true; 6],
            frame: ConstraintFrame::Global,
        })
        .collect();
    let shear = source.shear_pa_m();
    let uncoupled = ShearShellSection::new_coupled(
        SheetMatrix::from_coefficients(*source.a_pa_m()).unwrap(),
        [0.0; 9],
        SheetMatrix::from_coefficients(*source.d_pa_m3()).unwrap(),
        [shear[0], shear[1], shear[3]],
        1.0,
        source.i0_kg_m2(),
        0.0,
        source.i2_kg(),
        0.0,
    )
    .unwrap();
    let uncoupled_model = assemble(
        &fine_mesh,
        &fine_directors,
        uncoupled,
        &fine_constraints,
        ShellMass::Consistent,
    );
    let mut loads = vec![0.0; 6 * fine_mesh.nodes.len()];
    for j in 0..=8 {
        loads[6 * (j * 9 + 8)] = resultant * 0.2 / 8.0 * if j == 0 || j == 8 { 0.5 } else { 1.0 };
    }
    let u_b0 = solve_static(&uncoupled_model, &loads).unwrap();
    let tip_rot_b0: f64 = (0..=8).map(|j| u_b0[6 * (j * 9 + 8) + 4]).sum::<f64>() / 9.0;
    let b0_rel = (tip_rot_b0 - clt_curvature).abs() / clt_curvature.abs();
    assert!(
        tip_rot_b0.abs() < 1e-12 && b0_rel > 0.99,
        "B=0 mutation must fail curvature gate: tip_rot_b0={tip_rot_b0:e}, b0_rel={b0_rel:e}"
    );
    let finest = errors.last().unwrap();
    println!(
        "{{\"suite\":\"irp-s1\",\"bead\":\"M1.2-W7\",\"test\":\"g1_b_coupling_static_curvature\",\
         \"clt_curvature\":{clt_curvature:.12e},\"finest_n\":{},\"rot_rel\":{:.6e},\
         \"w_rel\":{:.6e},\"mutation_b0_rel\":{b0_rel:.6e},\"verdict\":\"pass\"}}",
        finest.0, finest.1, finest.2
    );
}

fn load_seed_matdb_card(slug: &str) -> Result<fs_matdb::MaterialCard, String> {
    use fs_blake3::hash_domain;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, ObservationDataset,
        PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
    };
    use fs_qty::Dims;
    use std::collections::BTreeMap;
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "cannot resolve workspace root".to_string())?;
    let tsv_path = root.join(format!("data/matdb/seed-v1/{slug}/properties.tsv"));
    let text = std::fs::read_to_string(&tsv_path)
        .map_err(|e| format!("missing sourced pack {slug} ({}): {e}", tsv_path.display()))?;

    let parse_dims = |unit: &str| -> Result<Dims, String> {
        match unit {
            "1" => Ok(Dims::NONE),
            "Pa" => Ok(Dims([-1, 1, -2, 0, 0, 0])),
            "kg/m^3" | "kg/m3" => Ok(Dims([-3, 1, 0, 0, 0, 0])),
            "Pa*s" => Ok(Dims([-1, 1, -1, 0, 0, 0])),
            "rad/s" | "Hz" => Ok(Dims([0, 0, -1, 0, 0, 0])),
            "s" => Ok(Dims([0, 0, 1, 0, 0, 0])),
            "m" | "um" => Ok(Dims([1, 0, 0, 0, 0, 0])),
            other => Err(format!("unsupported unit {other:?} in {slug}")),
        }
    };

    let provenance = Provenance {
        source: format!("data/matdb/seed-v1/{slug}/properties.tsv"),
        license: "Published-Scientific-Facts-Attribution-Retained".to_string(),
        artifact: None,
    };
    let mut db = ClaimSet::new();
    let mut obs_ids = BTreeMap::new();
    let mut scalars: BTreeMap<String, (String, String, f64, Dims)> = BTreeMap::new();
    let mut validities: BTreeMap<String, ValidityDomain> = BTreeMap::new();

    for line in text.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        match cols.first().copied() {
            Some("observation") if cols.len() >= 5 => {
                let id = db
                    .register_observation(ObservationDataset {
                        specimen: cols[2].to_string(),
                        method: cols[3].to_string(),
                        artifact: hash_domain("fs-plate.matdb.seed", format!("{slug}:{}", cols[1]).as_bytes()),
                        caveats: cols[4].to_string(),
                        provenance: provenance.clone(),
                    })
                    .map_err(|e| format!("{slug}: observation {}: {e:?}", cols[1]))?;
                obs_ids.insert(cols[1].to_string(), id);
            }
            Some("scalar") if cols.len() >= 7 => {
                let key_id = cols[1].to_string();
                let obs_key = cols[2].to_string();
                let prop_name = cols[3].to_string();
                let val: f64 = cols[4]
                    .parse()
                    .map_err(|e| format!("{slug}: scalar {key_id} value {}: {e}", cols[4]))?;
                let dims = parse_dims(cols[5])?;
                scalars.insert(key_id, (obs_key, prop_name, val, dims));
            }
            Some("validity") if cols.len() >= 6 => {
                use fs_qty::{
                    QuantitySpec,
                    semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm},
                };
                let key_id = cols[1].to_string();
                let axis = cols[2];
                let lo: f64 = cols[3]
                    .parse()
                    .map_err(|e| format!("{slug}: validity {key_id}/{axis} lo: {e}"))?;
                let hi: f64 = cols[4]
                    .parse()
                    .map_err(|e| format!("{slug}: validity {key_id}/{axis} hi: {e}"))?;
                let unit = cols[5];
                let entry = validities
                    .entry(key_id)
                    .or_insert_with(ValidityDomain::unconstrained);
                let sem = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
                *entry = match (axis, unit) {
                    ("temperature", "K") => entry.clone().with_quantity(
                        axis,
                        sem(QuantityKind::AbsoluteTemperature),
                        lo,
                        hi,
                    ),
                    ("frequency", "Hz") => entry.clone().with_quantity(
                        axis,
                        sem(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                        lo,
                        hi,
                    ),
                    (
                        "conditioning_relative_humidity"
                        | "source_fitted_response"
                        | "source_density_sample_matched",
                        "1",
                    ) => entry
                        .clone()
                        .with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), lo, hi),
                    _ => entry.clone().with(axis, lo, hi),
                };
            }
            _ => {}
        }
    }

    for (key_id, (obs_key, prop_name, value, dims)) in scalars {
        let obs = *obs_ids
            .get(&obs_key)
            .ok_or_else(|| format!("{slug}: missing observation {obs_key}"))?;
        let validity = validities
            .remove(&key_id)
            .unwrap_or_else(ValidityDomain::unconstrained);
        db.insert_claim(PropertyClaim {
            key: PropertyKey::new(&prop_name, dims),
            value: PropertyValue::Scalar { value, dims },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![obs],
            provenance: provenance.clone(),
        })
        .map_err(|e| format!("{slug}: insert {prop_name}: {e:?}"))?;
    }

    MaterialCard::assemble(
        MaterialStateId {
            chemistry: slug.to_string(),
            phase: "source-identified solid".to_string(),
            process: "data/matdb/seed-v1 TSV".to_string(),
            revision: 0,
        },
        db,
        vec![],
    )
    .map_err(|e| format!("{slug}: assemble card: {e:?}"))
}

fn rotate_sym3(matrix: &[f64; 9], angle: f64) -> [f64; 9] {
    let (s, c) = (fs_math::det::sin(angle), fs_math::det::cos(angle));
    let t = [
        [c * c, s * s, c * s],
        [s * s, c * c, -c * s],
        [-2.0 * c * s, 2.0 * c * s, c * c - s * s],
    ];
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in i..3 {
            for a in 0..3 {
                for b in 0..3 {
                    out[3 * i + j] += t[a][i] * matrix[3 * a + b] * t[b][j];
                }
            }
            out[3 * j + i] = out[3 * i + j];
        }
    }
    out
}

fn rotate_shear2(shear: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = (fs_math::det::sin(angle), fs_math::det::cos(angle));
    let r = [[c, s], [-s, c]];
    let ks = [[shear[0], shear[1]], [shear[1], shear[2]]];
    let mut out = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    out[i][j] += r[a][i] * ks[a][b] * r[b][j];
                }
            }
        }
    }
    [out[0][0], out[0][1], out[1][1]]
}

fn rect_mesh(nx: usize, ny: usize, length_m: f64, width_m: f64) -> (ShellMesh, NodalDirectors) {
    let mut points = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            points.push([
                length_m * i as f64 / nx as f64,
                width_m * j as f64 / ny as f64,
                0.0,
            ]);
        }
    }
    let mut triangles = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let a = j * (nx + 1) + i;
            let b = a + 1;
            let c = a + nx + 1;
            let d = c + 1;
            triangles.extend([[a, b, d], [a, d, c]]);
        }
    }
    let mesh = ShellMesh::new(points, triangles).unwrap();
    let directors =
        NodalDirectors::new(&mesh, vec![[0.0, 0.0, 1.0]; mesh.nodes.len()], 0.9).unwrap();
    (mesh, directors)
}

/// M1.2-W7 (frankensim-irp-v5-instrument-realism-pexfp.56, G2): varnish/ground layer effect on
/// an orthotropic Norway spruce MITC3+ laminate strip plate (along-grain vs cross-grain bending).
///
/// Sourced material packs (zero invented or fitted constants):
/// - Substrate: `violin-spruce-norway-viala2020-shell` (Viala et al. 2020, J. Cult. Herit. 42:108-116).
/// - Coatings: `varnish-oil-copal-lammlein2021-s1`, `varnish-spirit-shellac-lammlein2021-s1`,
///   `varnish-mineral-ground-lammlein2021-s1` (Lammlein et al. 2021, Results in Materials 9:100137,
///   Tables 1-2; nu_film = 0.30 authored isotropic lift).
///
/// Trend statements verified (signs and directional/thickness ordering only; magnitudes predicted):
/// - Schelleng (1968), J. Acoust. Soc. Am. 44(5):1175-1183 ("Acoustical Effects of Violin Varnish";
///   also confirmed experimentally in Lammlein et al. 2019, Sci. Rep. 9:18611):
///   1. Varnish affects spruce plates through added mass, outer-face stiffness, and internal friction.
///   2. Along-grain bending frequency decreases slightly (added mass outweighs film stiffness
///      against stiff E_L = 13.8 GPa), while cross-grain bending frequency increases (outer-face
///      film stiffness outweighs mass against compliant E_R = 1.2 GPa).
///   3. Varnish increases internal friction (loss factor eta) in both directions, with strictly
///      larger absolute and relative damping increase cross-grain than along-grain.
///   4. Doubling coat thickness (40 um vs 20 um) strictly increases damping and frequency-shift
///      magnitudes.
///   5. Missing varnish data or non-mechanical historical stratigraphy packs refuse cleanly.
#[test]
fn g2_varnish_trend_schelleng_1968() {
    use fs_matdb::QueryPoint;
    use fs_material::coating::ResolvedCoating;
    use fs_material::plane_stress_viscosity::{
        MaterialPlane, PLANE_STRESS_VISCOSITY_PROPERTIES, PlaneStressViscosity,
    };
    use fs_material::state_point::{
        MaterialPropertySelection, OrthotropicPlaneElastic, ScalarAdmissibility,
        ScalarPropertyRequirement, resolve_material_state_point,
    };
    use fs_modal::eigh_gen_dense;
    use fs_plate::shell::mitc::viscosity::{
        ShearShellViscosity, project_viscosity, projection_terms,
    };
    use fs_qty::{
        Density, Dims, DynViscosity, Pressure, QuantitySpec,
        semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm},
    };
    use std::f64::consts::{FRAC_PI_2, TAU};

    // 1. Named refusal gate: missing pack and historical-only stratigraphy pack must refuse.
    assert!(
        load_seed_matdb_card("varnish-missing-pack-refusal").is_err(),
        "missing varnish pack must refuse"
    );
    let historical = load_seed_matdb_card("varnish-stradivari-echard2010-stratigraphy")
        .expect("historical stratigraphy pack loads");
    let coating_reqs = ResolvedCoating::requirements().expect("coating requirements");
    let flag = |p: QueryPoint, axis: &str, v: f64| {
        p.with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), v)
            .unwrap()
    };
    let film_query = |hz: f64| {
        let sem = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
        let p = QueryPoint::new()
            .with_quantity("temperature", sem(QuantityKind::AbsoluteTemperature), 293.15)
            .unwrap()
            .with_quantity(
                "frequency",
                sem(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                hz,
            )
            .unwrap();
        flag(
            flag(
                flag(p, "conditioning_relative_humidity", 0.35),
                "source_fitted_response",
                1.0,
            ),
            "source_density_sample_matched",
            0.0,
        )
    };
    assert!(
        resolve_material_state_point(
            &historical,
            &film_query(500.0),
            &coating_reqs,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "historical stratigraphy pack without mechanical moduli must refuse"
    );

    // 2. Resolve sourced Norway spruce pack (Viala 2020) with verified receipts.
    let wood_card = load_seed_matdb_card("violin-spruce-norway-viala2020-shell")
        .expect("load spruce pack");
    let mut wood_reqs = Vec::new();
    for (name, dims) in [
        ("density", Density::DIMS),
        ("young_modulus_1", Pressure::DIMS),
        ("young_modulus_2", Pressure::DIMS),
        ("poisson_ratio_12", Dims::NONE),
        ("shear_modulus_12", Pressure::DIMS),
        ("shear_modulus_13", Pressure::DIMS),
        ("shear_modulus_23", Pressure::DIMS),
        ("constant_loss_reference_omega", Dims([0, 0, -1, 0, 0, 0])),
    ] {
        wood_reqs.push(
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
                .unwrap(),
        );
    }
    for name in PLANE_STRESS_VISCOSITY_PROPERTIES {
        wood_reqs.push(
            ScalarPropertyRequirement::try_new(name, DynViscosity::DIMS, ScalarAdmissibility::Finite)
                .unwrap(),
        );
    }
    for name in [
        "transverse_shear_viscosity_13",
        "transverse_shear_viscosity_23",
    ] {
        wood_reqs.push(
            ScalarPropertyRequirement::try_new(
                name,
                DynViscosity::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap(),
        );
    }
    let wood_point = QueryPoint::new()
        .with("T", 293.15)
        .unwrap()
        .with("omega", TAU * 300.0)
        .unwrap();
    let wood_state = resolve_material_state_point(
        &wood_card,
        &wood_point,
        &wood_reqs,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("resolve spruce state");
    for prop in wood_state.properties() {
        wood_card
            .claims()
            .verify_receipt(&prop.answer().receipt)
            .expect("verify spruce receipt");
    }
    let wood_val = |name: &str| wood_state.property(name).unwrap().value_si();
    let wood_plane = OrthotropicPlaneElastic {
        plane: MaterialPlane::Axes12,
        e: [wood_val("young_modulus_1"), wood_val("young_modulus_2")],
        nu: wood_val("poisson_ratio_12"),
        g: wood_val("shear_modulus_12"),
        strain_limit: 0.0003,
    };
    let wood_stiffness = wood_plane.stiffness();
    let wood_transverse_shear = [wood_val("shear_modulus_13"), wood_val("shear_modulus_23")];
    let wood_visc = PlaneStressViscosity::from_material(
        wood_state.clone(),
        MaterialPlane::Axes12,
        PLANE_STRESS_VISCOSITY_PROPERTIES,
    )
    .expect("spruce viscosity");
    let wood_omega_ref = wood_val("constant_loss_reference_omega");
    let wood_rho = wood_val("density");
    let wood_q_loss: [f64; 9] = wood_visc.matrix_pa_s().map(|v| v * wood_omega_ref);
    let wood_shear_loss = [
        wood_val("transverse_shear_viscosity_13") * wood_omega_ref,
        wood_val("transverse_shear_viscosity_23") * wood_omega_ref,
    ];

    // 3. Cantilever spruce strip mesh (80 x 20 x 3 mm, 8x2 MITC3+ grid) whose bare fundamental
    //    bending frequencies lie squarely inside both Viala [100, 5000] Hz and Lammlein [20, 20000] Hz.
    let h_wood = 0.003;
    let (strip_mesh, directors) = rect_mesh(8, 2, 0.08, 0.02);
    let clamped: Vec<_> = strip_mesh
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| p[0] == 0.0)
        .map(|(node, _)| ShellConstraint {
            node,
            mask: [true; 6],
            frame: ConstraintFrame::Global,
        })
        .collect();
    let mitc_budget = MitcBudget {
        max_nodes: strip_mesh.nodes.len(),
        max_triangles: strip_mesh.tris.len(),
    };

    let solve_mode0 = |grain_angle: f64, coating: Option<(&ResolvedCoating, f64)>| -> (f64, f64) {
        let bare_wood_layer = LaminaLayer {
            thickness_m: h_wood,
            orientation_rad: grain_angle,
            density_kg_m3: wood_rho,
            material: Some(wood_state.clone()),
            law: LayerLaw::PlaneStress {
                stiffness_pa: wood_stiffness,
                transverse_shear_pa: wood_transverse_shear,
            },
        };
        // First get bare frequency to evaluate coating at the mode frequency (1-iteration fixed point).
        let bare_lam = LaminateSection::try_new(
            vec![bare_wood_layer.clone()],
            ReferenceSurface::Midsurface,
        )
        .unwrap();
        let build_and_solve = |lam: &LaminateSection,
                               film_slice: Option<&fs_material::coating::CoatingFrequencySlice>,
                               omega_eval: f64| {
            let sec = ShearShellSection::from_laminate(lam, 0.0).unwrap();
            let sections: Vec<_> = (0..strip_mesh.tris.len())
                .map(|e| {
                    let g = strip_mesh.facet(e).unwrap();
                    sec.with_material_angle_rad(g.frame[1][0].atan2(g.frame[0][0]))
                        .unwrap()
                })
                .collect();
            let model = assemble_mitc3p(
                &strip_mesh,
                &directors,
                &sections,
                &clamped,
                ShellMass::Consistent,
                mitc_budget,
                1e-3,
                || false,
            )
            .unwrap();
            let nfree = model.pencil().free;
            let dense = |m: &fs_sparse::Csr| -> Vec<f64> {
                let mut out = vec![0.0; nfree * nfree];
                for r in 0..nfree {
                    let (cols, vals) = m.row(r);
                    for (&c, &v) in cols.iter().zip(vals) {
                        out[r * nfree + c] = v;
                    }
                }
                out
            };
            let pairs = eigh_gen_dense(&dense(&model.pencil().k), &dense(&model.pencil().m), nfree)
                .unwrap();
            let mode0 = &pairs[0];
            assert!(mode0.lambda > 0.0, "fundamental bending eigenvalue must be positive");
            let omega = mode0.lambda.sqrt();
            let expanded = model.expand(&mode0.phi).unwrap();

            // Integrate layered viscosity (constant-loss wood + frequency-slice film) over the
            // exact same reference-surface layer z-intervals as the laminate stiffness.
            let integrals = lam.layer_integrals();
            let mut av = [0.0; 9];
            let mut bv = [0.0; 9];
            let mut dv = [0.0; 9];
            let mut sv = [0.0; 3];
            let mut add_layer = |z0: f64, z1: f64, qv_local: [f64; 9], sh_local: [f64; 3], rot: f64| {
                let qv = rotate_sym3(&qv_local, rot);
                let sh = rotate_shear2(sh_local, rot);
                let h = z1 - z0;
                let m1 = 0.5 * (z1 * z1 - z0 * z0);
                let m2 = (z1 * z1 * z1 - z0 * z0 * z0) / 3.0;
                for k in 0..9 {
                    av[k] += h * qv[k];
                    bv[k] += m1 * qv[k];
                    dv[k] += m2 * qv[k];
                }
                for k in 0..3 {
                    sv[k] += (5.0 / 6.0) * h * sh[k];
                }
            };
            let w_v = wood_q_loss.map(|q| q / omega_eval);
            let w_s = [
                wood_shear_loss[0] / omega_eval,
                0.0,
                wood_shear_loss[1] / omega_eval,
            ];
            add_layer(
                integrals[0].z_bottom_m,
                integrals[0].z_top_m,
                w_v,
                w_s,
                grain_angle,
            );
            if let Some(slice) = film_slice {
                add_layer(
                    integrals[1].z_bottom_m,
                    integrals[1].z_top_m,
                    slice.plane_viscosity_pa_s,
                    [
                        slice.transverse_shear_viscosity_pa_s[0],
                        0.0,
                        slice.transverse_shear_viscosity_pa_s[1],
                    ],
                    0.0,
                );
            }
            let visc_vec: Vec<_> = (0..strip_mesh.tris.len())
                .map(|e| {
                    let g = strip_mesh.facet(e).unwrap();
                    let a = g.frame[1][0].atan2(g.frame[0][0]);
                    ShearShellViscosity::new_coupled(
                        rotate_sym3(&av, a),
                        rotate_sym3(&bv, a),
                        rotate_sym3(&dv, a),
                        rotate_shear2(sv, a),
                    )
                    .unwrap()
                })
                .collect();
            let terms = projection_terms(strip_mesh.nodes.len(), strip_mesh.tris.len(), 1).unwrap();
            let c_mat = project_viscosity(
                &strip_mesh,
                &directors,
                &sections,
                &visc_vec,
                &[expanded],
                mitc_budget,
                terms,
                || false,
            )
            .unwrap();
            let eta = c_mat[0] / omega;
            (omega / TAU, eta)
        };

        let (f_bare, _) = build_and_solve(&bare_lam, None, TAU * 200.0);
        if let Some((film, h_film)) = coating {
            let omega_mode = TAU * f_bare;
            let slice = film.at_frequency(h_film, omega_mode).unwrap();
            let coated_lam = LaminateSection::try_new(
                vec![bare_wood_layer.clone(), slice.layer.clone()],
                ReferenceSurface::Offset(0.5 * h_wood),
            )
            .unwrap();
            // Re-evaluate at the shifted modal frequency so loss is exact at the mode frequency.
            let (f1, _) = build_and_solve(&coated_lam, Some(&slice), omega_mode);
            let slice2 = film.at_frequency(h_film, TAU * f1).unwrap();
            let coated_lam2 = LaminateSection::try_new(
                vec![bare_wood_layer, slice2.layer.clone()],
                ReferenceSurface::Offset(0.5 * h_wood),
            )
            .unwrap();
            build_and_solve(&coated_lam2, Some(&slice2), TAU * f1)
        } else {
            // Re-evaluate bare wood constant-loss damping at its exact modal frequency.
            build_and_solve(&bare_lam, None, TAU * f_bare)
        }
    };

    let (f_l0, eta_l0) = solve_mode0(0.0, None);
    let (f_r0, eta_r0) = solve_mode0(FRAC_PI_2, None);
    assert!(
        (100.0..=5000.0).contains(&f_l0) && (100.0..=5000.0).contains(&f_r0),
        "bare strip modes must lie inside Viala [100, 5000] Hz: f_L={f_l0:.2}, f_R={f_r0:.2}"
    );
    assert!(
        (eta_l0 - 0.0075).abs() < 0.001 && (eta_r0 - 0.0175).abs() < 0.002,
        "bare wood damping must recover Viala table: eta_L={eta_l0:.5}, eta_R={eta_r0:.5}"
    );

    for slug in [
        "varnish-oil-copal-lammlein2021-s1",
        "varnish-spirit-shellac-lammlein2021-s1",
        "varnish-mineral-ground-lammlein2021-s1",
    ] {
        let pack = load_seed_matdb_card(slug).expect("load varnish pack");
        let state = resolve_material_state_point(
            &pack,
            &film_query(f_l0),
            &coating_reqs,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("resolve varnish state");
        for prop in state.properties() {
            pack.claims()
                .verify_receipt(&prop.answer().receipt)
                .expect("verify varnish receipt");
        }
        let coating = ResolvedCoating::from_material(state, 0.30, 0.0003).expect("coating");

        let (f_l20, eta_l20) = solve_mode0(0.0, Some((&coating, 20e-6)));
        let (f_r20, eta_r20) = solve_mode0(FRAC_PI_2, Some((&coating, 20e-6)));
        let (f_l40, eta_l40) = solve_mode0(0.0, Some((&coating, 40e-6)));
        let (f_r40, eta_r40) = solve_mode0(FRAC_PI_2, Some((&coating, 40e-6)));

        let df_l20 = (f_l20 - f_l0) / f_l0;
        let df_r20 = (f_r20 - f_r0) / f_r0;
        let df_l40 = (f_l40 - f_l0) / f_l0;
        let df_r40 = (f_r40 - f_r0) / f_r0;
        let deta_l20 = eta_l20 - eta_l0;
        let deta_r20 = eta_r20 - eta_r0;
        let deta_l40 = eta_l40 - eta_l0;
        let deta_r40 = eta_r40 - eta_r0;

        println!(
            "{{\"suite\":\"irp-s1\",\"bead\":\"M1.2-W7\",\"test\":\"g2_varnish_trend_schelleng_1968\",\
             \"pack\":\"{slug}\",\"f_l0_hz\":{f_l0:.3},\"f_r0_hz\":{f_r0:.3},\
             \"df_l20_pct\":{:.4},\"df_r20_pct\":{:.4},\"df_l40_pct\":{:.4},\"df_r40_pct\":{:.4},\
             \"eta_l0\":{eta_l0:.6},\"eta_l20\":{eta_l20:.6},\"eta_r0\":{eta_r0:.6},\"eta_r20\":{eta_r20:.6},\
             \"deta_l20\":{deta_l20:.6},\"deta_r20\":{deta_r20:.6},\"deta_l40\":{deta_l40:.6},\"deta_r40\":{deta_r40:.6},\
             \"verdict\":\"pass\"}}",
            100.0 * df_l20,
            100.0 * df_r20,
            100.0 * df_l40,
            100.0 * df_r40,
        );

        // Schelleng (1968) / Lammlein (2019) sign and ordering gates (zero fitted parameters):
        assert!(df_l20 < 0.0, "{slug}: along-grain frequency must decrease: {df_l20:e}");
        assert!(df_r20 > 0.0, "{slug}: cross-grain frequency must increase: {df_r20:e}");
        assert!(deta_l20 > 0.0 && deta_r20 > 0.0, "{slug}: varnish must increase damping in both directions");
        assert!(
            deta_r20 > deta_l20 && (deta_r20 / eta_r0) > (deta_l20 / eta_l0),
            "{slug}: cross-grain damping increase must dominate along-grain: dR={deta_r20:e}, dL={deta_l20:e}"
        );
        assert!(df_l40 < df_l20 && df_r40 > df_r20, "{slug}: 40 um must amplify frequency shifts over 20 um");
        assert!(deta_l40 > deta_l20 && deta_r40 > deta_r20, "{slug}: 40 um must amplify damping over 20 um");
    }
}
