//! Steam on a cold load. Saturated steam condenses on food far faster than the surface pores
//! can take the water in; the condensate that finds no room runs off, but only after giving up
//! its latent heat. That heat is what makes steaming fast: it holds the surface near the dew
//! point, the boundary textbook steam-cooking estimates use. These checks run a lean beef slab
//! on a fine surface mesh with a 10 s step (the case where dropping that heat, or adding it
//! outside the implicit conduction, left the surface tens of kelvin cold) against the same slab
//! with its face held at 100 C.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_porous::solver1d::STANDARD_ATMOSPHERE_PA;
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, PorousMaterialSpec, PorousSolver1d, StepConfig1d,
};

const C0_K: f64 = 273.15;
const STEP_S: f64 = 10.0;
const DONE_CORE_K: f64 = C0_K + 74.0;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 2861,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Half of a 25 mm lean beef slab (insulated mid-plane), 16 cells graded to 0.25 mm at the face.
fn half_slab() -> PorousSolver1d {
    PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 1.0e-2,
            thickness_m: 0.0125,
        },
        16,
        PorousMaterialSpec::lean_beef().expect("beef"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .and_then(|s| s.with_graded_cells(None, Some(2.5e-4)))
    .expect("solver")
}

struct Cook {
    minutes: f64,
    face_c_at_2_min: f64,
    max_mass_defect: f64,
    max_enthalpy_defect: f64,
}

/// Cooks the slab from 4 C until its centre reaches 74 C with `outer` on the face.
fn cook(outer: FaceFluxMode) -> Cook {
    let s = half_slab();
    let mut st = s.initial_uniform_state(C0_K + 4.0, 0.0).expect("init");
    let n = st.cells.len();
    let bc = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer,
    };
    let mut out = Cook {
        minutes: f64::NAN,
        face_c_at_2_min: f64::NAN,
        max_mass_defect: 0.0,
        max_enthalpy_defect: 0.0,
    };
    with_cx(|cx| {
        for step in 1..=540_u32 {
            let (next, receipt) = s.advance_step(&st, STEP_S, bc, None, cx).expect("step");
            out.max_mass_defect = out.max_mass_defect.max(receipt.mass_conservation_defect);
            out.max_enthalpy_defect = out
                .max_enthalpy_defect
                .max(receipt.enthalpy_conservation_defect);
            st = next;
            let minutes = f64::from(step) * STEP_S / 60.0;
            if step == 12 {
                out.face_c_at_2_min = st.cells[n - 1].temperature_k - C0_K;
            }
            if st.cells[0].temperature_k >= DONE_CORE_K {
                out.minutes = minutes;
                return;
            }
        }
    });
    out
}

#[test]
fn steam_heats_a_cold_slab_about_as_fast_as_a_face_held_at_the_dew_point() {
    // A fan-oven coefficient and its Chilton-Colburn mass-transfer partner; the vapour is the
    // whole atmosphere, as in a steamer's cavity.
    let steam = cook(FaceFluxMode::Convective {
        h_conv_w_m2_k: 27.5,
        t_ambient_k: C0_K + 100.0,
        h_mass_m_s: 0.032,
        p_vapor_ambient_pa: STANDARD_ATMOSPHERE_PA,
        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
        surface_oil_film: false,
        oil_transfer_conductance_m_per_pa_s: 0.0,
        luikov_mass_transfer: None,
        q_rad_w_m2: 0.0,
    });
    let held = cook(FaceFluxMode::Dirichlet {
        t_surface_k: C0_K + 100.0,
        x_w_surface: None,
    });
    println!(
        "case=steam-vs-dew-point steam_min={:.2} held_min={:.2} steam_face_c_2min={:.1} \
         steam_mass_defect={:.2e} steam_enthalpy_defect={:.2e}",
        steam.minutes,
        held.minutes,
        steam.face_c_at_2_min,
        steam.max_mass_defect,
        steam.max_enthalpy_defect
    );
    assert!(held.minutes.is_finite() && steam.minutes.is_finite());
    // Condensing steam brings the face to within 10 K of 100 C within two minutes of loading
    // (sensible heat alone at 27.5 W/m2K would leave it near 25 C). It stays a few kelvin
    // under: the condensation conductance is the Chilton-Colburn one, about 1.5 kW/m2K at this
    // gap, where pure steam condenses on a cold wall faster still.
    assert!(
        steam.face_c_at_2_min > 90.0,
        "steamed face at {:.1} C after 2 min",
        steam.face_c_at_2_min
    );
    // The centre then follows within the lag the face's condensation coefficient leaves.
    let ratio = steam.minutes / held.minutes;
    assert!(
        (0.9..=1.15).contains(&ratio),
        "steam {:.2} min against {:.2} min at a 100 C face",
        steam.minutes,
        held.minutes
    );
    // The runoff brings heat and no mass: both books still close.
    assert!(steam.max_mass_defect < 1.0e-10, "{}", steam.max_mass_defect);
    assert!(
        steam.max_enthalpy_defect < 1.0e-10,
        "{}",
        steam.max_enthalpy_defect
    );
}
