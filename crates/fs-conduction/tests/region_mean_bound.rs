#![cfg(feature = "thermal-verification")]
//! Native component means on a full assembly: no artificial region boundaries.
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::verification::{ConductionBoundError, FluxBudget, TetError};
use fs_conduction::verification::region::{GoalResidualLimits, RegionMeanConfig,
    bound_temperature_region_mean, solve_with_region_mean_bound};
use fs_conduction::{ConductionMesh, ConductionProblem, ConductivityModel, InitialGuess,
    ScalarField, SolveConfig, ThermalBc, ThermalBoundaryBuilder};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

fn with_cx(f: impl FnOnce(&Cx<'_>, &CancelGate)) {
    let gate=CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx=Cx::new(&gate,arena,StreamKey {seed:73,kernel_id:11,tile:0,iteration:0},
            Budget::INFINITE,ExecMode::Deterministic);
        f(&cx,&gate)
    })
}
fn config(n: usize) -> (SolveConfig,RegionMeanConfig) {
    let mut primal=SolveConfig::default();
    primal.nonlinearity=fs_conduction::Nonlinearity::FixedPoint {relaxation:1.0,max_backtracks:8};
    primal.stop.residual_rtol=1e-11;primal.stop.residual_atol=1e-12;
    primal.linear.tolerance=1e-13;
    let region=RegionMeanConfig {dual:primal.linear,
        residual_limits:GoalResidualLimits {max_rows:n,max_nonzeros:64*n},flux:FluxBudget::default()};
    (primal,region)
}
fn cells(mesh:&ConductionMesh,end:f64)->Vec<usize> {
    mesh.complex().tets.iter().enumerate().filter_map(|(e,tet)|
        tet.iter().all(|&v|mesh.positions()[v as usize][0]<=end).then_some(e)).collect()
}
fn contains(bound:&fs_conduction::verification::region::RegionMeanFieldBound,truth:f64) {
    let interval=bound.bound.enclosure;
    assert!(interval.lo<=truth && truth<=interval.hi,"{interval:?} excludes {truth}");
}

#[test]
fn regional_native_dual_does_not_smear_load_across_shared_vertices() {
    with_cx(|cx,_| {
        let (complex,points)=box_grid([4,2,2],[1.0;3]);
        let mesh=ConductionMesh::new(complex,points).unwrap();
        let boundary=|t|ThermalBoundaryBuilder::new(&mesh)
            .region("ends",|f|on_box_face(f.centroid[0],0.0)||on_box_face(f.centroid[0],1.0),
                ThermalBc::dirichlet(t).unwrap()).unwrap().adiabatic_remainder().finish().unwrap();
        let primal_bc=boundary(300.0);
        let material=ConductivityModel::isotropic_declared(1.0).unwrap();
        let source=ScalarField::Nodal(mesh.positions().iter().map(|p|6.0*p[0]).collect());
        let problem=ConductionProblem {mesh:&mesh,boundary:&primal_bc,material:&material,
            element_materials:None,source:&source};
        let (primal,configuration)=config(mesh.vertex_count());
        let selected=cells(&mesh,0.5);
        let result=solve_with_region_mean_bound(cx,problem,&[],&selected,primal.clone(),configuration).unwrap();
        contains(&result.region,300.21875);
        let native=fs_conduction::solve(cx,problem,primal.clone()).unwrap();
        assert_eq!(result.primal.temperature,native.temperature);
        assert_eq!(result.region.dual_analysis.stability_iterations,0);
        let mut short=configuration;short.dual.max_iterations=1;
        let bounded=bound_temperature_region_mean(cx,problem,&[],&native.temperature,&selected,short).unwrap();
        contains(&bounded,300.21875);
        assert!(bounded.dual_analysis.dual_iterations<=1);
        assert!(result.region.dual_analysis.dual_iterations<=configuration.dual.max_iterations);
        assert!(mesh.positions().iter().zip(&result.region.dual_temperature)
            .any(|(p,z)|p[0]>0.5 && p[0]<1.0 && *z>0.0),"unselected domain still transmits heat");
        // This tempting nodal substitute adds a ramp load in the adjacent slab.
        let wrong_source=ScalarField::Nodal(mesh.positions().iter()
            .map(|p|if p[0]<=0.5 {1.0}else{0.0}).collect());
        let dual_bc=boundary(0.0);let mut dual_config=primal;dual_config.initial=InitialGuess::Uniform(0.0);
        let wrong=fs_conduction::solve(cx,ConductionProblem {boundary:&dual_bc,source:&wrong_source,..problem},dual_config).unwrap();
        assert!(wrong.temperature.iter().zip(&result.region.dual_temperature)
            .any(|(a,b)|(a-b).abs()>1e-5));
        let mut reversed=selected;reversed.reverse();
        let replay=bound_temperature_region_mean(cx,problem,&[],&result.primal.temperature,&reversed,configuration).unwrap();
        assert_eq!(replay.bound.enclosure,result.region.bound.enclosure);
        assert_eq!(replay.dual_temperature,result.region.dual_temperature);
        let unfinished=vec![300.0;mesh.vertex_count()];
        let bound=bound_temperature_region_mean(cx,problem,&[],&unfinished,&reversed,configuration).unwrap();
        contains(&bound,300.21875);
        assert_eq!(unfinished,vec![300.0;mesh.vertex_count()]);
    });
}

#[test]
fn nonuniform_volume_and_original_admission_are_retained() {
    with_cx(|cx,gate| {
        let (complex,mut points)=box_grid([4,2,2],[1.0;3]);
        for p in &mut points {if p[0]==0.25 {p[0]=0.125;}}
        let mesh=ConductionMesh::new(complex,points).unwrap();
        let boundary=ThermalBoundaryBuilder::new(&mesh)
            .region("left",|f|on_box_face(f.centroid[0],0.0),ThermalBc::dirichlet(300.0).unwrap()).unwrap()
            .region("right",|f|on_box_face(f.centroid[0],1.0),ThermalBc::dirichlet(302.0).unwrap()).unwrap()
            .adiabatic_remainder().finish().unwrap();
        let material=ConductivityModel::isotropic_declared(2.0).unwrap();let source=ScalarField::Uniform(0.0);
        let problem=ConductionProblem {mesh:&mesh,boundary:&boundary,material:&material,element_materials:None,source:&source};
        let (primal,configuration)=config(mesh.vertex_count());let selected=cells(&mesh,0.5);
        let result=solve_with_region_mean_bound(cx,problem,&[],&selected,primal.clone(),configuration).unwrap();
        contains(&result.region,300.5);
        assert!(result.region.bound.enclosure.hi-result.region.bound.enclosure.lo<1e-4);
        for bad in [vec![],vec![0,0],vec![mesh.element_count()]] {
            assert!(solve_with_region_mean_bound(cx,problem,&[],&bad,primal.clone(),configuration).is_err());
        }
        let mut low=configuration;low.residual_limits.max_rows=0;
        assert!(matches!(solve_with_region_mean_bound(cx,problem,&[],&selected,primal.clone(),low),
            Err(ConductionBoundError::Verification(TetError::Budget))));
        for field in [vec![],vec![f64::NAN;mesh.vertex_count()],vec![300.0;mesh.vertex_count()]] {
            assert!(bound_temperature_region_mean(cx,problem,&[],&field,&selected,configuration).is_err());
        }
        gate.request();
        assert!(matches!(solve_with_region_mean_bound(cx,problem,&[],&selected,primal,configuration),
            Err(ConductionBoundError::Verification(TetError::Cancelled))));
    });
}

fn joint_surface(mesh:&ConductionMesh,r:f64)->Vec<fs_conduction::InterfaceSurface> {
    use fs_matdb::{ClaimSet,InterfaceSystemCard,InterpolationPolicy,MaterialStateId,
        PropertyClaim,PropertyKey,PropertyValue,Provenance,QueryPoint,SelectionPolicy,
        SurfaceSpec,SystemContext,UncertaintyModel};
    use fs_conduction::{AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS as DIMS,
        AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY as PROPERTY,InterfaceResistance,InterfaceSurface,ThermalInterfaces};
    let mut claims=ClaimSet::new();
    claims.insert_claim(PropertyClaim {key:PropertyKey::new(PROPERTY,DIMS),
        value:PropertyValue::Scalar{value:r,dims:DIMS},validity:fs_evidence::ValidityDomain::unconstrained(),
        uncertainty:UncertaintyModel::Unstated,interpolation:InterpolationPolicy::ConstantWithinValidity,
        observations:Vec::new(),provenance:Provenance{source:"regional contact fixture".into(),license:"internal-test-use".into(),artifact:None}}).unwrap();
    let face=|name:&str|SurfaceSpec{material:MaterialStateId{chemistry:name.into(),phase:"solid".into(),
        process:"as-fixtured".into(),revision:0},texture_frame:"contact-normal".into()};
    let card=InterfaceSystemCard::assemble(face("a"),face("b"),SystemContext{medium:"dry".into(),third_body:None,
        environment:"vacuum".into(),history:"unaged".into()},claims,Vec::new()).unwrap();
    let resistance=InterfaceResistance::from_card("joint",&card,&QueryPoint::new(),SelectionPolicy::SingleClaimOnly).unwrap();
    vec![InterfaceSurface::new("joint",ThermalInterfaces::coincident_face_pairs(mesh).unwrap(),resistance).unwrap()]
}
fn two_slabs()->(ConductionMesh,usize) {
    let mut points=Vec::new();let mut tets=Vec::new();let mut per=0;
    for side in 0..2 {
        let (complex,p)=box_grid([2;3],[1.0;3]);per=p.len();
        let offset=points.len() as u32;
        tets.extend(complex.tets.into_iter().map(|tet|tet.map(|v|v+offset)));
        points.extend(p.into_iter().map(|[x,y,z]|[x+side as f64,y,z]));
    }
    (ConductionMesh::new(fs_rep_mesh::TetComplex::from_tets(points.len(),tets),points).unwrap(),per)
}

#[test]
fn hot_component_is_not_diluted_by_cold_solid_and_contact_flux_is_preserved() {
    with_cx(|cx,_| {
        let (mesh,_)=two_slabs();
        let boundary=ThermalBoundaryBuilder::new(&mesh)
            .region("hot",|f|on_box_face(f.centroid[0],0.0),ThermalBc::dirichlet(400.0).unwrap()).unwrap()
            .region("cold",|f|on_box_face(f.centroid[0],2.0),ThermalBc::dirichlet(300.0).unwrap()).unwrap()
            .adiabatic_remainder().finish().unwrap();
        let material=ConductivityModel::isotropic_declared(1.0).unwrap();let source=ScalarField::Uniform(0.0);
        let problem=ConductionProblem{mesh:&mesh,boundary:&boundary,material:&material,element_materials:None,source:&source};
        let (primal,configuration)=config(mesh.vertex_count());
        let selected=cells(&mesh,1.0);let surfaces=joint_surface(&mesh,2.0);let before=surfaces.clone();
        let bound=solve_with_region_mean_bound(cx,problem,&surfaces,&selected,primal.clone(),configuration).unwrap();
        // Two unit slabs, k=1 and R=2: q=25; left mean387.5, right312.5, whole350.
        contains(&bound.region,387.5);
        assert!(bound.region.bound.enclosure.lo>387.49);
        let interfaces=fs_conduction::ThermalInterfaces::new(&mesh,&boundary,surfaces.clone()).unwrap();
        let reference=fs_conduction::solve_with_interfaces(cx,problem,&interfaces,primal.clone()).unwrap();
        assert_eq!(reference.temperature,bound.primal.temperature);
        assert_eq!(surfaces,before);
        let right:Vec<_>=(0..mesh.element_count()).filter(|e|!selected.contains(e)).collect();
        let cold=bound_temperature_region_mean(cx,problem,&surfaces,&reference.temperature,&right,configuration).unwrap();
        contains(&cold,312.5);
        assert!(cold.bound.enclosure.hi<bound.region.bound.enclosure.lo);
        assert!(solve_with_region_mean_bound(cx,problem,&[],&selected,primal,configuration).is_err());
    });
}

#[test]
fn region_heating_can_drain_only_through_an_unselected_contacted_component() {
    with_cx(|cx,_| {
        let (mesh,per)=two_slabs();
        let boundary=ThermalBoundaryBuilder::new(&mesh)
            .region("cold",|f|on_box_face(f.centroid[0],2.0),ThermalBc::dirichlet(300.0).unwrap()).unwrap()
            .adiabatic_remainder().finish().unwrap();
        let material=ConductivityModel::isotropic_declared(1.0).unwrap();
        let source=ScalarField::Nodal(mesh.positions().iter().enumerate().map(|(i,p)|if i<per {6.0*p[0]}else{0.0}).collect());
        let problem=ConductionProblem{mesh:&mesh,boundary:&boundary,material:&material,element_materials:None,source:&source};
        let surfaces=joint_surface(&mesh,2.0);let selected=cells(&mesh,1.0);
        let (primal,configuration)=config(mesh.vertex_count());
        let full=solve_with_region_mean_bound(cx,problem,&surfaces,&selected,primal,configuration).unwrap();
        // Left T=310-x^3; right T=300+3*(2-x). Regional mean is309.75, not305.625.
        contains(&full.region,309.75);
        assert!(full.region.dual_temperature[per..].iter().any(|v|*v>0.0));
        let reused=bound_temperature_region_mean(cx,problem,&surfaces,&full.primal.temperature,&selected,configuration).unwrap();
        assert_eq!(full.region.bound.enclosure,reused.bound.enclosure);
        assert_eq!(full.region.dual_temperature,reused.dual_temperature);
        let incomplete=vec![300.0;mesh.vertex_count()];
        let result=bound_temperature_region_mean(cx,problem,&surfaces,&incomplete,&selected,configuration).unwrap();
        contains(&result,309.75);
        assert!(result.bound.integral.residual_correction.hi>0.0);
        assert_eq!(incomplete,vec![300.0;mesh.vertex_count()]);
    });
}

fn exact_cubic_energy_error(
    mesh: &ConductionMesh,
    temperature: &[f64],
    k_tensor: [[f64; 3]; 3],
    h_robin: f64,
) -> f64 {
    // 4-point Gauss-Legendre on [0, 1] (integrates polynomials up to degree 7 exactly).
    const NODES: [f64; 4] = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_2,
        0.930_568_155_797_026_3,
    ];
    const WEIGHTS: [f64; 4] = [
        0.173_927_422_568_726_92,
        0.326_072_577_431_273_1,
        0.326_072_577_431_273_1,
        0.173_927_422_568_726_92,
    ];
    let positions = mesh.positions();
    let mut err_sq = 0.0_f64;
    for (e, tet) in mesh.complex().tets.iter().enumerate() {
        let p = tet.map(|v| positions[v as usize]);
        let vals = tet.map(|v| temperature[v as usize]);
        let vol = mesh.element_volume(e);
        // Compute constant P1 gradient of u_h on tet e via 3x3 edge Jacobian.
        let m = [
            [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]],
            [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]],
            [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]],
        ];
        let rhs = [vals[1] - vals[0], vals[2] - vals[0], vals[3] - vals[0]];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let inv_row = |r0: [f64; 3], r1: [f64; 3]| {
            [
                (r0[1] * r1[2] - r0[2] * r1[1]) / det,
                (r0[2] * r1[0] - r0[0] * r1[2]) / det,
                (r0[0] * r1[1] - r0[1] * r1[0]) / det,
            ]
        };
        let c0 = inv_row(m[1], m[2]);
        let c1 = inv_row(m[2], m[0]);
        let c2 = inv_row(m[0], m[1]);
        let grad_uh = [
            c0[0] * rhs[0] + c1[0] * rhs[1] + c2[0] * rhs[2],
            c0[1] * rhs[0] + c1[1] * rhs[1] + c2[1] * rhs[2],
            c0[2] * rhs[0] + c1[2] * rhs[1] + c2[2] * rhs[2],
        ];
        // Duffy-mapped tensor-product Gauss-Legendre on the reference tetrahedron.
        let mut cell_int = 0.0_f64;
        for (ia, &a) in NODES.iter().enumerate() {
            let wa = WEIGHTS[ia] * (1.0 - a) * (1.0 - a);
            for (ib, &b) in NODES.iter().enumerate() {
                let wb = WEIGHTS[ib] * (1.0 - b);
                for (ic, &c) in NODES.iter().enumerate() {
                    let l1 = a;
                    let l2 = (1.0 - a) * b;
                    let l3 = (1.0 - a) * (1.0 - b) * c;
                    let l0 = 1.0 - l1 - l2 - l3;
                    let x = l0 * p[0][0] + l1 * p[1][0] + l2 * p[2][0] + l3 * p[3][0];
                    let du_dx = 4.0 - 4.0 * x - 3.0 * x * x;
                    let d = [du_dx - grad_uh[0], -grad_uh[1], -grad_uh[2]];
                    let kd = [
                        k_tensor[0][0] * d[0] + k_tensor[0][1] * d[1] + k_tensor[0][2] * d[2],
                        k_tensor[1][0] * d[0] + k_tensor[1][1] * d[1] + k_tensor[1][2] * d[2],
                        k_tensor[2][0] * d[0] + k_tensor[2][1] * d[1] + k_tensor[2][2] * d[2],
                    ];
                    let q = d[0] * kd[0] + d[1] * kd[1] + d[2] * kd[2];
                    cell_int += wa * wb * WEIGHTS[ic] * q;
                }
            }
        }
        err_sq += 6.0 * vol * cell_int;
    }
    // Robin boundary term on x = 1 where exact u(1) = 301.0 (constant).
    for face in mesh.boundary() {
        if on_box_face(face.centroid[0], 1.0) {
            let e = face.vertices.map(|v| 301.0 - temperature[v as usize]);
            let sum = e[0] + e[1] + e[2];
            let sq = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
            err_sq += h_robin * face.area * (sq + sum * sum) / 12.0;
        }
    }
    err_sq.sqrt()
}

#[test]
fn independent_mms_energy_and_region_mean_effectivity_ladder() {
    use fs_conduction::verification::region::hotspot::{
        REGION_VOLUME_MEAN_LABEL, audit_region_certificate, seal_region_mean_field_bound,
    };
    with_cx(|cx, _| {
        // Exact solution u(x) = 300 + 4x - 2x^2 - x^3 on [0,1]^3 with full SPD tensor
        // K = [[2,0,0],[0,3,0.5],[0,0.5,4]], affine source f(x) = 8 + 12x,
        // Dirichlet u(0) = 300, Robin h = 4, T_ref = 299.5 on x = 1, adiabatic sides.
        let k_tensor = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.5], [0.0, 0.5, 4.0]];
        let exact_right_mean = 301.0 + 35.0 / 96.0;
        let mut prev_energy_bound = f64::INFINITY;
        for n in [2usize, 4, 6] {
            let (complex, points) = box_grid([n, n, n], [1.0; 3]);
            let mesh = ConductionMesh::new(complex, points).unwrap();
            let boundary = ThermalBoundaryBuilder::new(&mesh)
                .region("left", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::dirichlet(300.0).unwrap())
                .unwrap()
                .region("right", |f| on_box_face(f.centroid[0], 1.0), ThermalBc::robin(4.0, 299.5).unwrap())
                .unwrap()
                .adiabatic_remainder()
                .finish()
                .unwrap();
            let material = ConductivityModel::constant_tensor(k_tensor).unwrap();
            let source = ScalarField::Nodal(mesh.positions().iter().map(|p| 8.0 + 12.0 * p[0]).collect());
            let problem = ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                element_materials: None,
                source: &source,
            };
            let (primal_cfg, region_cfg) = config(mesh.vertex_count());
            let right_cells: Vec<usize> = mesh
                .complex()
                .tets
                .iter()
                .enumerate()
                .filter_map(|(e, tet)| {
                    tet.iter()
                        .all(|&v| mesh.positions()[v as usize][0] >= 0.5)
                        .then_some(e)
                })
                .collect();
            let sol = solve_with_region_mean_bound(
                cx,
                problem,
                &[],
                &right_cells,
                primal_cfg,
                region_cfg,
            )
            .unwrap();
            contains(&sol.region, exact_right_mean);
            let true_energy_err =
                exact_cubic_energy_error(&mesh, &sol.primal.temperature, k_tensor, 4.0);
            let claimed_energy_upper = sol.region.bound.integral.primal.energy_error_upper;
            assert!(
                claimed_energy_upper >= true_energy_err,
                "rung {n}: energy majorant {claimed_energy_upper} missed true error {true_energy_err}"
            );
            let effectivity = claimed_energy_upper / true_energy_err;
            assert!(
                effectivity >= 1.0 && effectivity < 12.0,
                "rung {n}: unexpected effectivity {effectivity}"
            );
            assert!(
                claimed_energy_upper < prev_energy_bound,
                "rung {n}: energy majorant did not decrease ({claimed_energy_upper} vs {prev_energy_bound})"
            );
            prev_energy_bound = claimed_energy_upper;

            let cert = seal_region_mean_field_bound(
                cx,
                problem,
                &[],
                &sol.primal.temperature,
                &sol.region,
                REGION_VOLUME_MEAN_LABEL,
                region_cfg.flux,
            )
            .unwrap();
            let audit = audit_region_certificate(
                cx,
                problem,
                &[],
                &sol.primal.temperature,
                &sol.region.dual_temperature,
                &sol.region.bound.selection,
                REGION_VOLUME_MEAN_LABEL,
                &cert,
                region_cfg.flux,
            )
            .unwrap();
            assert!(audit.recomputed_enclosure.lo <= exact_right_mean);
            assert!(exact_right_mean <= audit.recomputed_enclosure.hi);
        }
    });
}

#[test]
fn hotspot_regularized_peak_tightens_lower_bound_and_tracks_gap_honestly() {
    use fs_conduction::verification::region::hotspot::{
        ComparisonBarrierMethod, HotspotSelectionMode, PeakUpperBound,
        solve_with_hotspot_peak_bound,
    };
    use fs_conduction::verification::region::{ErrorTermStatus, RequirementVerdict};
    with_cx(|cx, _| {
        let k_tensor = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.5], [0.0, 0.5, 4.0]];
        let exact_max_k = 300.0 + 40.0 / 27.0;
        let (complex, points) = box_grid([6, 2, 2], [1.0; 3]);
        let mesh = ConductionMesh::new(complex, points).unwrap();
        let boundary = ThermalBoundaryBuilder::new(&mesh)
            .region("left", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::dirichlet(300.0).unwrap())
            .unwrap()
            .region("right", |f| on_box_face(f.centroid[0], 1.0), ThermalBc::robin(4.0, 299.5).unwrap())
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let material = ConductivityModel::constant_tensor(k_tensor).unwrap();
        let source = ScalarField::Nodal(mesh.positions().iter().map(|p| 8.0 + 12.0 * p[0]).collect());
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &material,
            element_materials: None,
            source: &source,
        };
        let all_cells: Vec<usize> = (0..mesh.element_count()).collect();
        let (primal_cfg, region_cfg) = config(mesh.vertex_count());
        let whole = solve_with_region_mean_bound(
            cx,
            problem,
            &[],
            &all_cells,
            primal_cfg.clone(),
            region_cfg,
        )
        .unwrap();
        let peak = solve_with_hotspot_peak_bound(
            cx,
            problem,
            &[],
            &all_cells,
            HotspotSelectionMode::VertexStar,
            primal_cfg.clone(),
            region_cfg,
        )
        .unwrap();
        assert!(
            peak.hotspot.point_max_lower_k > whole.region.bound.enclosure.lo,
            "localized hotspot lower bound must sharpen whole-domain mean"
        );
        assert!(
            peak.hotspot.point_max_lower_k <= exact_max_k,
            "lower bound {} exceeded true continuum peak {}",
            peak.hotspot.point_max_lower_k,
            exact_max_k
        );
        let PeakUpperBound::AdmittedBarrier {
            upper_k,
            regularization_gap_upper_k,
            method,
            ..
        } = peak.hotspot.point_max_upper
        else {
            panic!("expected admitted two-sided slab barrier on box slab");
        };
        assert_eq!(method, ComparisonBarrierMethod::TwoSidedSlab);
        assert!(upper_k >= exact_max_k);
        assert!(regularization_gap_upper_k >= upper_k - peak.hotspot.point_max_lower_k - 1e-12);
        assert_eq!(
            peak.hotspot.evaluate_max_limit(upper_k + 0.5, &[]),
            RequirementVerdict::Satisfied
        );
        assert_eq!(
            peak.hotspot
                .evaluate_max_limit(peak.hotspot.point_max_lower_k - 0.1, &[]),
            RequirementVerdict::Violated
        );
        assert_eq!(
            peak.hotspot.evaluate_max_limit(
                upper_k + 0.5,
                &[ErrorTermStatus::NoData {
                    term: "material-conductivity-uncertainty"
                }],
            ),
            RequirementVerdict::Indeterminate
        );

        // Non-slab skewed geometry: upper bound MUST stay NoData (never fabricated from H1),
        // yet guaranteed lower-bound violation still reports Violated.
        let (skew_complex, mut skew_points) = box_grid([4, 2, 2], [1.0; 3]);
        for p in &mut skew_points {
            p[0] += 0.2 * p[1];
        }
        let skew_mesh = ConductionMesh::new(skew_complex, skew_points).unwrap();
        let skew_bc = ThermalBoundaryBuilder::new(&skew_mesh)
            .region(
                "left",
                |f| (f.centroid[0] - 0.2 * f.centroid[1]).abs() < 1e-9,
                ThermalBc::dirichlet(300.0).unwrap(),
            )
            .unwrap()
            .region(
                "right",
                |f| (f.centroid[0] - 0.2 * f.centroid[1] - 1.0).abs() < 1e-9,
                ThermalBc::dirichlet(300.0).unwrap(),
            )
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let skew_source = ScalarField::Uniform(24.0);
        let skew_problem = ConductionProblem {
            mesh: &skew_mesh,
            boundary: &skew_bc,
            material: &material,
            element_materials: None,
            source: &skew_source,
        };
        let skew_cells: Vec<usize> = (0..skew_mesh.element_count()).collect();
        let (skew_primal_cfg, skew_region_cfg) = config(skew_mesh.vertex_count());
        let skew_peak = solve_with_hotspot_peak_bound(
            cx,
            skew_problem,
            &[],
            &skew_cells,
            HotspotSelectionMode::VertexStar,
            skew_primal_cfg,
            skew_region_cfg,
        )
        .unwrap();
        assert!(matches!(
            skew_peak.hotspot.point_max_upper,
            PeakUpperBound::NoData { .. }
        ));
        assert_eq!(
            skew_peak.hotspot.evaluate_max_limit(1000.0, &[]),
            RequirementVerdict::Indeterminate
        );
        assert_eq!(
            skew_peak
                .hotspot
                .evaluate_max_limit(skew_peak.hotspot.point_max_lower_k - 0.1, &[]),
            RequirementVerdict::Violated
        );

        // Layered matching-contact slab admits LayeredContactSlab upper barrier.
        let (contact_mesh, _) = two_slabs();
        let contact_bc = ThermalBoundaryBuilder::new(&contact_mesh)
            .region("hot", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::dirichlet(400.0).unwrap())
            .unwrap()
            .region("cold", |f| on_box_face(f.centroid[0], 2.0), ThermalBc::dirichlet(300.0).unwrap())
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let iso = ConductivityModel::isotropic_declared(1.0).unwrap();
        let zero = ScalarField::Uniform(0.0);
        let contact_problem = ConductionProblem {
            mesh: &contact_mesh,
            boundary: &contact_bc,
            material: &iso,
            element_materials: None,
            source: &zero,
        };
        let surfaces = joint_surface(&contact_mesh, 2.0);
        let left_cells = cells(&contact_mesh, 1.0);
        let (c_primal, c_region) = config(contact_mesh.vertex_count());
        let contact_peak = solve_with_hotspot_peak_bound(
            cx,
            contact_problem,
            &surfaces,
            &left_cells,
            HotspotSelectionMode::VertexStar,
            c_primal,
            c_region,
        )
        .unwrap();
        assert!(matches!(
            contact_peak.hotspot.point_max_upper,
            PeakUpperBound::AdmittedBarrier {
                method: ComparisonBarrierMethod::LayeredContactSlab,
                upper_k,
                ..
            } if upper_k >= 400.0
        ));
    });
}

#[test]
fn three_d_narrow_bump_counterexample_proves_h1_cannot_bound_point_max() {
    // Smooth compactly-supported radial bump in 3-D:
    //   phi_eps(r) = (1 - (r/eps)^2)^2  for r < eps,  0 for r >= eps.
    // Exact maximum is 1.0 for every eps > 0, while exact 3-D H^1 seminorm is
    //   ||grad phi_eps||_{L^2(R^3)} = sqrt(512 * pi / 315) * sqrt(eps) -> 0.
    let c = (512.0 * std::f64::consts::PI / 315.0).sqrt();
    let mut prev_h1 = f64::INFINITY;
    for &eps in &[1e-1_f64, 1e-3, 1e-5, 1e-7, 1e-11] {
        let peak_value = (1.0 - (0.0 / eps).powi(2)).powi(2);
        let h1_seminorm = c * eps.sqrt();
        assert!((peak_value - 1.0).abs() < 1e-15);
        assert!(h1_seminorm < prev_h1);
        prev_h1 = h1_seminorm;
    }
    // At eps = 1e-11, H^1 seminorm is < 1e-5 while peak error remains 1.0 (> 10^5 x larger).
    assert!(prev_h1 < 1e-5);
}

#[test]
fn nonlinear_conductivity_refuses_verified_and_consumer_rejects_mutations() {
    use fs_conduction::ConductivityTable;
    use fs_conduction::verification::region::ConsumerAuditError;
    use fs_conduction::verification::region::hotspot::{
        HOTSPOT_REGULARIZED_PEAK_LABEL, HotspotSelectionMode, audit_region_certificate,
        bound_hotspot_peak, seal_region_mean_field_bound, solve_with_hotspot_peak_bound,
    };
    with_cx(|cx, _| {
        let (complex, points) = box_grid([2, 2, 2], [1.0; 3]);
        let mesh = ConductionMesh::new(complex, points).unwrap();
        let boundary = ThermalBoundaryBuilder::new(&mesh)
            .region("left", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::dirichlet(300.0).unwrap())
            .unwrap()
            .region("right", |f| on_box_face(f.centroid[0], 1.0), ThermalBc::dirichlet(350.0).unwrap())
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let source = ScalarField::Uniform(10.0);
        let all_cells: Vec<usize> = (0..mesh.element_count()).collect();
        let (primal_cfg, region_cfg) = config(mesh.vertex_count());

        // 1. Nonlinear k(T) MUST refuse (frozen conductivity cannot mint Verified).
        let nonlinear_k = ConductivityModel::isotropic(
            ConductivityTable::declared_curve(vec![(250.0, 1.0), (450.0, 2.5)]).unwrap(),
        );
        let nl_problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &nonlinear_k,
            element_materials: None,
            source: &source,
        };
        let nl_sol = fs_conduction::solve(cx, nl_problem, primal_cfg.clone()).unwrap();
        assert!(matches!(
            bound_hotspot_peak(
                cx,
                nl_problem,
                &[],
                &nl_sol.temperature,
                &all_cells,
                HotspotSelectionMode::VertexStar,
                region_cfg,
            ),
            Err(ConductionBoundError::Verification(TetError::Unsupported(_)))
        ));

        // 2. Linear verified hotspot certificate -> independent consumer rejects every mutation.
        let linear_k = ConductivityModel::isotropic_declared(2.0).unwrap();
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &linear_k,
            element_materials: None,
            source: &source,
        };
        let sol = solve_with_hotspot_peak_bound(
            cx,
            problem,
            &[],
            &all_cells,
            HotspotSelectionMode::VertexStar,
            primal_cfg,
            region_cfg,
        )
        .unwrap();
        let cert = &sol.hotspot.certificate;
        let sel = &sol.hotspot.hotspot_mean.bound.selection;
        let dual = &sol.hotspot.hotspot_mean.dual_temperature;

        // Clean independent re-audit succeeds.
        audit_region_certificate(
            cx,
            problem,
            &[],
            &sol.primal.temperature,
            dual,
            sel,
            HOTSPOT_REGULARIZED_PEAK_LABEL,
            cert,
            region_cfg.flux,
        )
        .unwrap();

        // Mutate QoI label to temperature-max -> rejected.
        assert!(matches!(
            audit_region_certificate(
                cx,
                problem,
                &[],
                &sol.primal.temperature,
                dual,
                sel,
                "temperature-max",
                cert,
                region_cfg.flux,
            ),
            Err(ConsumerAuditError::FunctionalMismatch(_))
        ));

        // Mutate conductivity -> rejected.
        let alt_k = ConductivityModel::isotropic_declared(2.001).unwrap();
        let alt_problem = ConductionProblem {
            material: &alt_k,
            ..problem
        };
        assert!(matches!(
            audit_region_certificate(
                cx,
                alt_problem,
                &[],
                &sol.primal.temperature,
                dual,
                sel,
                HOTSPOT_REGULARIZED_PEAK_LABEL,
                cert,
                region_cfg.flux,
            ),
            Err(ConsumerAuditError::DigestMismatch(_))
        ));

        // Corrupt one patch flux in presented certificate -> rejected by digest.
        let mut corrupt_cert = cert.clone();
        corrupt_cert.bound.integral.primal.outward_flux_integrals[0][0] = corrupt_cert
            .bound
            .integral
            .primal
            .outward_flux_integrals[0][0]
            .add(fs_verify::interval::Iv::point(1e-4));
        assert!(matches!(
            audit_region_certificate(
                cx,
                problem,
                &[],
                &sol.primal.temperature,
                dual,
                sel,
                HOTSPOT_REGULARIZED_PEAK_LABEL,
                &corrupt_cert,
                region_cfg.flux,
            ),
            Err(ConsumerAuditError::DigestMismatch(_))
        ));

        // Corrupt one patch flux AND re-seal with matching digest -> STILL rejected by
        // independent local divergence / face continuity verification!
        let mut bad_field_bound = fs_conduction::verification::region::RegionMeanFieldBound {
            dual_temperature: sol.hotspot.hotspot_mean.dual_temperature.clone(),
            dual_analysis: sol.hotspot.hotspot_mean.dual_analysis.clone(),
            bound: cert.bound.clone(),
        };
        bad_field_bound.bound.integral.primal.outward_flux_integrals[0][0] = bad_field_bound
            .bound
            .integral
            .primal
            .outward_flux_integrals[0][0]
            .add(fs_verify::interval::Iv::point(1e-4));
        let resealed_corrupt = seal_region_mean_field_bound(
            cx,
            problem,
            &[],
            &sol.primal.temperature,
            &bad_field_bound,
            HOTSPOT_REGULARIZED_PEAK_LABEL,
            region_cfg.flux,
        )
        .unwrap();
        assert!(matches!(
            audit_region_certificate(
                cx,
                problem,
                &[],
                &sol.primal.temperature,
                dual,
                sel,
                HOTSPOT_REGULARIZED_PEAK_LABEL,
                &resealed_corrupt,
                region_cfg.flux,
            ),
            Err(
                ConsumerAuditError::FaceFluxContinuityViolation { .. }
                    | ConsumerAuditError::CellEquilibriumViolation { .. }
                    | ConsumerAuditError::NeumannTraceViolation { .. }
            )
        ));
    });
}
