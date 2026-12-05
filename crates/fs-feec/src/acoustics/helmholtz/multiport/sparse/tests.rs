use super::*;
use crate::acoustics::helmholtz::{Medium, multiport::InteriorMultiport};
use crate::fixtures::single_tet;

const AIR: Medium = Medium {
    density_kg_m3: 1.2,
    sound_speed_m_s: 343.0,
};
const TRANSPORT: BoundaryLayerTransport = BoundaryLayerTransport {
    dynamic_viscosity_pa_s: 1.84e-5,
    thermal_conductivity_w_m_k: 0.0257,
    cp_j_kg_k: 1005.0,
    heat_capacity_ratio: 1.4,
};
const GEOMETRY: BoundaryLayerGeometry = BoundaryLayerGeometry {
    minimum_curvature_radius_m: f64::INFINITY,
    minimum_half_gap_m: 0.05,
    maximum_layer_ratio: 0.05,
};
const LIMITS: SparseInteriorLimits = SparseInteriorLimits {
    max_pressure_dofs: 10,
    max_factor_bytes: 1 << 20,
    direct: DirectLimits {
        max_symbolic_entries: 4096,
        max_analysis_work: 1 << 20,
        max_numeric_work: 1 << 24,
        max_front_dim: 24,
    },
    ordering: DirectOrdering::Amd,
    residual_tolerance: 1e-11,
};

fn ports(face: [u32; 3]) -> [BoundaryMode; 2] {
    [
        BoundaryMode::uniform(&[face]),
        BoundaryMode {
            traces: vec![(face, [-1.0, 0.0, 1.0])],
        },
    ]
}

#[test]
fn sparse_full_pressure_matches_dense_with_signed_modes_and_wall_work() {
    let (mesh, positions) = single_tet();
    let positions: Vec<_> = positions.iter().map(|x| x.map(|v| 0.1 * v)).collect();
    let fe = HelmholtzFe::new(&mesh, &positions, 2, AIR).unwrap();
    let faces = fe.boundary_faces();
    let modes = ports(faces[0]);
    let wall = SparseInteriorWall {
        faces: &faces[1..],
        transport: TRANSPORT,
        geometry: GEOMETRY,
    };
    let flow = [C64::new(6.0e-6, -2.0e-6), C64::new(-5.0e-6, 3.0e-6)];
    let frequency = 570.0;
    for walls in [None, Some(wall)] {
        let dense = match walls {
            Some(wall) => InteriorMultiport::new_full_with_boundary_layers(
                &fe,
                &modes,
                fe.ndof(),
                wall.faces,
                wall.transport,
                wall.geometry,
                &|| false,
            ),
            None => InteriorMultiport::new_full(&fe, &modes, fe.ndof(), &|| false),
        }
        .unwrap();
        let sparse = SparseInteriorMultiport::new(&fe, &modes, walls, LIMITS, &|| false).unwrap();
        assert_eq!(sparse.port_areas_m2(), dense.port_areas_m2());
        let prepared = sparse.prepare(frequency, &|| false).unwrap();
        assert_eq!(
            prepared.factor_stats().n,
            fe.ndof() * if walls.is_some() { 2 } else { 1 }
        );
        let result = prepared.response(&flow, &|| false).unwrap();
        let expected = dense
            .prepare(frequency, &|| false)
            .unwrap()
            .response(&flow, &|| false)
            .unwrap();
        assert_eq!(result.field.amplitudes.len(), fe.ndof());
        assert_eq!(result.field.inward_flow_m3_s, flow);
        for (&actual, &expected) in result.field.pressure_pa.iter().zip(&expected.pressure_pa) {
            assert!((actual - expected).abs() <= 3e-11 * expected.abs());
        }
        for (&[re, im], &[expect_re, expect_im]) in
            result.field.amplitudes.iter().zip(&expected.amplitudes)
        {
            let expected = C64::new(expect_re, expect_im);
            assert!((C64::new(re, im) - expected).abs() <= 3e-11 * expected.abs().max(1e-6));
        }
        let oracle = dense
            .boundary_layer_power(frequency, &expected.amplitudes)
            .unwrap();
        let power = result.wall_power;
        assert!((power.viscous_w - oracle.viscous_w).abs() <= 3e-10 * oracle.viscous_w);
        assert!((power.thermal_w - oracle.thermal_w).abs() <= 3e-10 * oracle.thermal_w);
        if walls.is_some() {
            assert!(power.viscous_w > 0.0 && power.thermal_w > 0.0);
        }
        let input = result.field.input_power_w();
        let work_scale = result
            .field
            .pressure_pa
            .iter()
            .zip(flow)
            .map(|(p, q)| p.abs() * q.abs())
            .sum::<f64>();
        assert!((input - power.viscous_w - power.thermal_w).abs() <= 3e-11 * work_scale);
        let impedance = prepared.impedance(&|| false).unwrap();
        assert!(impedance[1].abs() > 0.0 && impedance[3].abs() > 0.0);
        assert!((impedance[1] - impedance[2]).abs() <= 3e-11 * impedance[0].abs());
        assert_eq!(impedance, prepared.impedance(&|| false).unwrap());
        assert!(result.backward_error <= LIMITS.residual_tolerance);
    }
}

#[test]
fn sparse_full_pressure_refuses_invalid_work_and_preserves_the_factor_on_cancel() {
    let (mesh, positions) = single_tet();
    let fe = HelmholtzFe::new(&mesh, &positions, 2, AIR).unwrap();
    let faces = fe.boundary_faces();
    let modes = ports(faces[0]);
    let small = SparseInteriorLimits {
        max_pressure_dofs: fe.ndof() - 1,
        ..LIMITS
    };
    assert!(SparseInteriorMultiport::new(&fe, &modes, None, small, &|| false).is_err());
    let bad_wall = SparseInteriorWall {
        faces: &faces,
        transport: TRANSPORT,
        geometry: GEOMETRY,
    };
    assert!(SparseInteriorMultiport::new(&fe, &modes, Some(bad_wall), LIMITS, &|| false).is_err());
    let limited = SparseInteriorLimits {
        max_factor_bytes: 1,
        ..LIMITS
    };
    let small = SparseInteriorMultiport::new(&fe, &modes, None, limited, &|| false).unwrap();
    assert!(matches!(
        small.prepare(570.0, &|| false),
        Err(SparseInteriorError::Acoustic(AcousticFeError::Factor(
            LdltError::FactorBudget { cap: 1, .. }
        ))),
    ));
    let wall = SparseInteriorWall {
        faces: &faces[1..],
        ..bad_wall
    };
    let limited = SparseInteriorLimits {
        direct: DirectLimits {
            max_numeric_work: 1 << 20,
            ..LIMITS.direct
        },
        ..LIMITS
    };
    let small = SparseInteriorMultiport::new(&fe, &modes, Some(wall), limited, &|| false).unwrap();
    assert!(matches!(
        small.prepare(570.0, &|| false),
        Err(SparseInteriorError::Acoustic(AcousticFeError::Factor(
            LdltError::WorkLimit {
                stage: "numeric",
                ..
            }
        )))
    ));
    let sparse = SparseInteriorMultiport::new(&fe, &modes, Some(wall), LIMITS, &|| false).unwrap();
    assert!(sparse.prepare(0.01, &|| false).is_err()); // Outside the thin-layer band.
    assert!(matches!(
        sparse.prepare(570.0, &|| true),
        Err(SparseInteriorError::Acoustic(AcousticFeError::Cancelled))
    ));
    let prepared = sparse.prepare(570.0, &|| false).unwrap();
    assert!(prepared.response(&[C64::ONE], &|| false).is_err());
    let flow = [C64::ONE, C64::ONE];
    let expected = prepared.response(&flow, &|| false).unwrap();
    let calls = std::cell::Cell::new(0);
    assert!(matches!(
        prepared.response(&flow, &|| {
            calls.set(calls.get() + 1);
            calls.get() == 5
        }),
        Err(SparseInteriorError::Acoustic(AcousticFeError::Cancelled)),
    ));
    assert_eq!(
        prepared
            .response(&flow, &|| false)
            .unwrap()
            .field
            .amplitudes,
        expected.field.amplitudes
    );
}

#[test]
fn grouped_pressure_impedance_matches_separate_columns_and_cancels() {
    let (mesh, positions) = single_tet();
    let positions: Vec<_> = positions.iter().map(|x| x.map(|v| 0.1 * v)).collect();
    let fe = HelmholtzFe::new(&mesh, &positions, 2, AIR).unwrap();
    let faces = fe.boundary_faces();
    let face = faces[0];
    let modes = [
        [1.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0],
        [1.0, 2.0, 1.0],
        [0.0, -0.5, -1.0],
    ]
    .map(|trace| BoundaryMode {
        traces: vec![(face, trace)],
    });
    let wall = SparseInteriorWall {
        faces: &faces[1..],
        transport: TRANSPORT,
        geometry: GEOMETRY,
    };
    let count = modes.len();
    for wall in [None, Some(wall)] {
        let model = SparseInteriorMultiport::new(&fe, &modes, wall, LIMITS, &|| false).unwrap();
        let prepared = model.prepare(570.0, &|| false).unwrap();
        let expected = prepared.impedance(&|| false).unwrap();
        for column in 0..count {
            let mut flows = vec![C64::ZERO; count];
            flows[column] = C64::ONE;
            let result = prepared.response(&flows, &|| false).unwrap();
            for (row, pressure) in result.field.pressure_pa.iter().enumerate() {
                let value = expected[row * count + column];
                assert_eq!(value.re.to_bits(), pressure.re.to_bits());
                assert_eq!(value.im.to_bits(), pressure.im.to_bits());
            }
        }
        let calls = std::cell::Cell::new(0);
        assert!(matches!(
            prepared.impedance(&|| {
                calls.set(calls.get() + 1);
                calls.get() == 47
            }),
            Err(SparseInteriorError::Acoustic(AcousticFeError::Cancelled)),
        ));
        assert_eq!(prepared.impedance(&|| false).unwrap(), expected);
    }
}
