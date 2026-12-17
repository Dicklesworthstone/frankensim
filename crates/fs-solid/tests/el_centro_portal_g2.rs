//! Gauntlet G2 structures envelope: OpenSees Example 3 reinforced-concrete
//! portal frame under the pinned El Centro 1940 NS (Peknold) ground motion
//! (bead `frankensim-g42o`).
//!
//! ## Benchmark Provenance
//! - Ground motion: `crates/fs-frame/tests/data/el_centro_1940_ns.at2`
//!   (PEER/OpenSees Gallery `Example3/elCentro.AT2`, commit
//!   `fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2`, repo SHA-256
//!   `e9ae5a8c2163c28a2e52f29f8b363e2f19a3eac400e61ff73c547f8eb309b6ab`,
//!   1,559 samples at `dt = 0.02 s`, PGA `0.31882 g`).
//! - Structural model: OpenSees Gallery `Example3/portal.tcl`
//!   (SHA-256 `b5b6e08cec39d6b1826a9d27778c3aa1f76adfb115d7ba66fb6eaf1bc7c6dd02`):
//!   one-bay (`360 in = 9.144 m`), one-story (`144 in = 3.6576 m`) RC portal
//!   frame; two 5-Gauss-Lobatto force-based fiber columns (`15 in x 24 in`,
//!   `1.5 in` cover, 8 No. 7 bars `As = 0.6 in^2` each); elastic girder
//!   (`A = 360 in^2`, `E = 4030 ksi`, `Iz = 8640 in^4`); `180 kip` gravity load
//!   per column held constant during transient; nodal mass `m = P / 386.4` at
//!   both roof nodes; Rayleigh `beta_K = 0.000625 s`; Newmark `(0.5, 0.25)` at
//!   `dt = 0.01 s`.
//! - Published OpenSees reference output (`Example3/out/disp.out`, SHA-256
//!   `b1f6f933b71e543e85deea342aca54d3389e0435fd6bccdf9e0da595490efdef`):
//!   peak roof displacement `2.47158 in = 0.062778132 m` (drift `0.01716375`).
//!
//! ## Explicitly Documented Model Differences (Never Papered Over)
//! 1. **Concrete constitutive law**: OpenSees `portal.tcl` uses `Concrete01`
//!    (Kent-Scott-Park linear post-peak softening with complete cover spalling
//!    to zero stress past `eps_cu = 0.006`). FrankenSim uses `ManderConcrete`
//!    (Mander-Priestley-Park 1988 smooth Popovics envelope with elastic
//!    unloading/reloading and a hard `eps_cu` validity refusal bound rather
//!    than a zero-stress spalling plateau). To execute the full strong-motion
//!    record without a post-spalling law, cover `eps_cu` is declared at `0.025`
//!    in the envelope comparison run, while a companion test verifies that the
//!    strict `0.006` unspalled cover bound is never silently clipped.
//! 2. **Steel constitutive law**: OpenSees uses bilinear `Steel01` (`b = 0.01`);
//!    FrankenSim uses `MenegottoPintoSteel` (`b = 0.01`, `R0 = 20`, `a1 = 18.5`,
//!    `a2 = 0.15`) with Bauschinger transition rounding.
//! 3. **Geometric nonlinearity & Rayleigh stiffness reference**: OpenSees uses
//!    `PDelta` on columns + `Linear` on girder + committed-tangent Rayleigh
//!    `betaKcomm = 0.000625`; FrankenSim `Frame2d` uses uniform
//!    `Geometry::Corotational` across all members and initial-tangent Rayleigh
//!    `a1 = 0.000625`.
//!
//! Because fiber-section models with distinct hysteretic concrete/steel curves
//! legitimately spread on nonlinear seismic peak drift, the G2 comparison gate
//! uses an explicit, documented cross-constitutive envelope around the OpenSees
//! reference (`0.062778132 m`) rather than claiming bit-parity with OpenSees.

#![forbid(unsafe_code)]

use fs_material::fiber::{ManderConcrete, MenegottoPintoSteel};
use fs_solid::fiber::{Fiber, FiberLaw, Section};
use fs_solid::{Frame2d, Geometry, Rayleigh, SectionModel};

const EL_CENTRO_AT2: &[u8] = include_bytes!("../../fs-flagship-e2e/tests/data/el_centro_1940_ns.at2");
const ENVELOPES_JSON: &str =
    include_str!("../../../data/validation/g2_structures_envelopes.json");

fn load_el_centro_envelope() -> (f64, f64, f64) {
    let needle = "\"id\": \"el-centro-opensees-example3-portal\"";
    let start = ENVELOPES_JSON
        .find(needle)
        .expect("el-centro envelope entry present in g2_structures_envelopes.json");
    let block = &ENVELOPES_JSON[start..];
    let end = block.find('}').expect("closing brace for envelope entry");
    let block = &block[..end];
    let parse_f64 = |key: &str| -> f64 {
        let k = format!("\"{key}\": ");
        let s = block.find(&k).expect("key present") + k.len();
        let rest = &block[s..];
        let e = rest.find([',', '\n', '}']).unwrap_or(rest.len());
        rest[..e].trim().parse::<f64>().expect("valid finite f64")
    };
    let ref_val = parse_f64("reference_value");
    let band_min = parse_f64("band_min");
    let band_max = parse_f64("band_max");
    assert!(band_min < ref_val && ref_val < band_max);
    (ref_val, band_min, band_max)
}

// Exact SI conversions matching OpenSees Example 3 (`kips, in, sec`).
const INCH_M: f64 = 0.0254;
const KIP_N: f64 = 4_448.221_615_260_5;
const KSI_PA: f64 = KIP_N / (INCH_M * INCH_M);
// Exact `set g 386.4` in `portal.tcl`.
const G_OPENSEES_M_S2: f64 = 386.4 * INCH_M;
// Published peak roof displacement from `Example3/out/disp.out`.
const OPENSEES_PEAK_ROOF_DISP_M: f64 = 2.47158 * INCH_M;
const STORY_HEIGHT_M: f64 = 144.0 * INCH_M;
const BAY_WIDTH_M: f64 = 360.0 * INCH_M;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn parse_pinned_el_centro_g() -> (Vec<f64>, f64) {
    assert_eq!(
        EL_CENTRO_AT2.len(),
        16_032,
        "pinned el_centro_1940_ns.at2 byte count changed"
    );
    assert_eq!(
        fnv1a64(EL_CENTRO_AT2),
        0x9eda_012e_e82c_b084,
        "pinned el_centro_1940_ns.at2 FNV-1a digest mismatch"
    );
    let text = std::str::from_utf8(EL_CENTRO_AT2).expect("AT2 file is UTF-8");
    let mut lines = text.lines();
    let title = lines.next().expect("line 1 title").trim();
    assert_eq!(
        title,
        "Data for El Centro 1940 North South Component (Peknold Version)"
    );
    let _desc = lines.next().expect("line 2 description");
    let _units = lines.next().expect("line 3 units");
    let header = lines.next().expect("line 4 NPTS/DT header");
    assert!(
        header.contains("1559") && header.contains(".02000"),
        "unexpected AT2 header: {header}"
    );
    let mut samples_g = Vec::with_capacity(1_559);
    for line in lines {
        for tok in line.split_ascii_whitespace() {
            samples_g.push(tok.parse::<f64>().expect("valid f64 acceleration sample"));
        }
    }
    assert_eq!(samples_g.len(), 1_559);
    let pga_g = samples_g
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert_eq!(pga_g.to_bits(), 0.31882_f64.to_bits());
    (samples_g, 0.02)
}

/// Linearly upsample the `0.02 s` AT2 record to `dt = 0.01 s`, matching
/// `portal.tcl`'s `Path -dt 0.02 -factor 386.4` sampled by `analyze 1 .01`.
fn interpolate_to_half_step(samples_g: &[f64], scale_m_s2: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * samples_g.len() - 1);
    for pair in samples_g.windows(2) {
        out.push(pair[0] * scale_m_s2);
        out.push(0.5 * (pair[0] + pair[1]) * scale_m_s2);
    }
    if let Some(&last) = samples_g.last() {
        out.push(last * scale_m_s2);
    }
    out
}

/// Build the OpenSees Example 3 reinforced-concrete column fiber cross-section:
/// `15 in x 24 in`, `1.5 in` cover, 10 core layers, 10 side-cover layers,
/// 2+2 top/bottom cover layers, and 8 No. 7 bars (`As = 0.6 in^2` each).
fn example3_column_section(cover_eps_cu: f64) -> Section {
    let col_w = 15.0 * INCH_M;
    let col_d = 24.0 * INCH_M;
    let cover = 1.5 * INCH_M;
    let bar_area = 0.6 * INCH_M * INCH_M;

    let y1 = 0.5 * col_d;
    let core_d = col_d - 2.0 * cover;
    let core_w = col_w - 2.0 * cover;

    // OpenSees Concrete01 initial modulus Ec = 2 * f'c / eps_c0.
    let core_fcc = 6.0 * KSI_PA;
    let core_eps_cc = 0.004;
    let core_ec = 2.0 * core_fcc / core_eps_cc;
    let core = ManderConcrete::new(core_fcc, core_eps_cc, core_ec, 0.025)
        .expect("confined core Mander card");

    let cov_fcc = 5.0 * KSI_PA;
    let cov_eps_cc = 0.002;
    let cov_ec = 2.0 * cov_fcc / cov_eps_cc;
    let unconfined = ManderConcrete::new(cov_fcc, cov_eps_cc, cov_ec, cover_eps_cu)
        .expect("unconfined cover Mander card");

    let steel = MenegottoPintoSteel::new(30_000.0 * KSI_PA, 60.0 * KSI_PA, 0.01)
        .expect("No. 7 rebar Menegotto-Pinto card");

    let mut fibers = Vec::with_capacity(27);

    // 1. Confined core: 10 strips across [-y1 + cover, +y1 - cover], width core_w.
    let n_core = 10usize;
    let dy_core = core_d / n_core as f64;
    for i in 0..n_core {
        let y = -(y1 - cover) + (i as f64 + 0.5) * dy_core;
        fibers.push(Fiber {
            y,
            area: core_w * dy_core,
            law: FiberLaw::Concrete(core.clone()),
        });
    }

    // 2. Side covers (left + right combined width = 2 * cover): 10 strips across [-y1, +y1].
    let n_side = 10usize;
    let dy_side = col_d / n_side as f64;
    for i in 0..n_side {
        let y = -y1 + (i as f64 + 0.5) * dy_side;
        fibers.push(Fiber {
            y,
            area: (2.0 * cover) * dy_side,
            law: FiberLaw::Concrete(unconfined.clone()),
        });
    }

    // 3. Bottom and top covers (2 strips each, width core_w).
    let n_cap = 2usize;
    let dy_cap = cover / n_cap as f64;
    for i in 0..n_cap {
        let y_bot = -y1 + (i as f64 + 0.5) * dy_cap;
        let y_top = (y1 - cover) + (i as f64 + 0.5) * dy_cap;
        fibers.push(Fiber {
            y: y_bot,
            area: core_w * dy_cap,
            law: FiberLaw::Concrete(unconfined.clone()),
        });
        fibers.push(Fiber {
            y: y_top,
            area: core_w * dy_cap,
            law: FiberLaw::Concrete(unconfined.clone()),
        });
    }

    // 4. Longitudinal steel: 3 bars at +(y1-cover), 2 bars at 0, 3 bars at -(y1-cover).
    for &(y, count) in &[
        (y1 - cover, 3.0_f64),
        (0.0_f64, 2.0_f64),
        (-(y1 - cover), 3.0_f64),
    ] {
        fibers.push(Fiber {
            y,
            area: count * bar_area,
            law: FiberLaw::Steel(steel.clone()),
        });
    }

    // Verify exact gross concrete area (15 x 24 = 360 in^2) and steel area (8 x 0.6 = 4.8 in^2).
    let conc_area: f64 = fibers
        .iter()
        .filter(|f| matches!(f.law, FiberLaw::Concrete(_)))
        .map(|f| f.area)
        .sum();
    let steel_area: f64 = fibers
        .iter()
        .filter(|f| matches!(f.law, FiberLaw::Steel(_)))
        .map(|f| f.area)
        .sum();
    assert!((conc_area - col_w * col_d).abs() < 1e-12);
    assert!((steel_area - 8.0 * bar_area).abs() < 1e-12);

    Section::new(fibers)
}

fn build_example3_portal(cover_eps_cu: f64) -> (Frame2d, Vec<f64>, usize, usize) {
    let mut frame = Frame2d::new(Geometry::Corotational);
    let n1 = frame.add_node(0.0, 0.0);
    let n2 = frame.add_node(BAY_WIDTH_M, 0.0);
    let n3 = frame.add_node(0.0, STORY_HEIGHT_M);
    let n4 = frame.add_node(BAY_WIDTH_M, STORY_HEIGHT_M);

    frame.fix(n1, [true, true, true]);
    frame.fix(n2, [true, true, true]);

    // Two 5-point Gauss-Lobatto force-based fiber columns.
    let col_factory = || SectionModel::Fiber(example3_column_section(cover_eps_cu));
    frame
        .add_element(n1, n3, 5, 0.0, &col_factory)
        .expect("left RC column");
    frame
        .add_element(n2, n4, 5, 0.0, &col_factory)
        .expect("right RC column");

    // Elastic girder: A = 360 in^2, E = 4030 ksi, Iz = 8640 in^4.
    let girder_ea = 4030.0 * KSI_PA * (360.0 * INCH_M * INCH_M);
    let girder_ei = 4030.0 * KSI_PA * (8640.0 * INCH_M.powi(4));
    let girder_factory = || SectionModel::Elastic {
        ea: girder_ea,
        ei: girder_ei,
    };
    frame
        .add_element(n3, n4, 3, 0.0, &girder_factory)
        .expect("elastic girder");

    // Gravity load P = 180 kip downward at each column top, and lumped mass m = P/g.
    let p_gravity_n = 180.0 * KIP_N;
    let nodal_mass_kg = p_gravity_n / G_OPENSEES_M_S2;
    frame.add_mass(n3, nodal_mass_kg);
    frame.add_mass(n4, nodal_mass_kg);

    let mut gravity = vec![0.0; frame.ndof()];
    gravity[3 * n3 + 1] = -p_gravity_n;
    gravity[3 * n4 + 1] = -p_gravity_n;

    (frame, gravity, n3, n4)
}

#[test]
fn g2_el_centro_opensees_example3_fiber_portal_envelope_and_replay() {
    let (samples_g, dt_raw) = parse_pinned_el_centro_g();
    assert!((dt_raw - 0.02).abs() < 1e-15);
    let ground_m_s2 = interpolate_to_half_step(&samples_g, G_OPENSEES_M_S2);
    assert_eq!(ground_m_s2.len(), 2 * 1_559 - 1);

    let run_portal = |scale: f64| {
        let (mut frame, gravity, n3, n4) = build_example3_portal(0.025);
        // 10-step gravity preload (matching `gravity_analysis` in `portal.tcl`).
        let grav_steps = frame
            .static_load(&gravity, 10)
            .expect("Example 3 gravity preload converges");
        assert_eq!(grav_steps.len(), 10);
        let u_grav = frame.displacements();
        assert!(
            u_grav[3 * n3 + 1] < 0.0 && (u_grav[3 * n3 + 1] - u_grav[3 * n4 + 1]).abs() < 1e-12,
            "symmetric axial gravity shortening required"
        );
        assert!(
            u_grav[3 * n3].abs() < 1e-11 && u_grav[3 * n4].abs() < 1e-11,
            "zero lateral sway under symmetric gravity"
        );

        let scaled_ground: Vec<f64> = ground_m_s2.iter().map(|&a| a * scale).collect();
        let damping = Rayleigh {
            a0: 0.0,
            a1: 0.000_625,
        };
        let hist = frame
            .newmark_with_load(&scaled_ground, 0.01, (1.0, 0.0), damping, &gravity)
            .expect("Example 3 El Centro transient converges");
        let peak_roof_disp_m = hist
            .u
            .iter()
            .fold(0.0_f64, |acc, u| acc.max(u[3 * n3].abs()).max(u[3 * n4].abs()));
        let peak_base_shear_n = hist
            .base_shear
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let energy_err = hist.energy_balance_error();
        (peak_roof_disp_m, peak_base_shear_n, energy_err, hist.t.len())
    };

    // Nominal 1.0x El Centro run + bit-exact deterministic replay.
    let (peak_disp_a, peak_shear_a, energy_err_a, n_steps_a) = run_portal(1.0);
    let (peak_disp_b, peak_shear_b, energy_err_b, n_steps_b) = run_portal(1.0);
    assert_eq!(peak_disp_a.to_bits(), peak_disp_b.to_bits());
    assert_eq!(peak_shear_a.to_bits(), peak_shear_b.to_bits());
    assert_eq!(energy_err_a.to_bits(), energy_err_b.to_bits());
    assert_eq!(n_steps_a, ground_m_s2.len());
    assert_eq!(n_steps_b, ground_m_s2.len());

    // Physical energy balance and non-trivial nonlinear seismic response.
    assert!(
        energy_err_a.is_finite() && energy_err_a < 0.02,
        "Newmark energy balance error too large: {energy_err_a:.6e}"
    );
    assert!(
        peak_shear_a.is_finite() && peak_shear_a > 100_000.0 && peak_shear_a < 2_000_000.0,
        "base shear outside physical RC portal range: {peak_shear_a:.3e} N"
    );

    // Honest cross-constitutive G2 envelope against published OpenSees Example 3
    // (`2.47158 in = 0.062778132 m`), loaded from the committed G2 envelope file.
    // Spread reflects ManderConcrete + MenegottoPintoSteel + full Corotational +
    // initial-tangent Rayleigh vs OpenSees Concrete01 + Steel01 + PDelta +
    // committed-tangent Rayleigh.
    let (env_ref_m, env_min_m, env_max_m) = load_el_centro_envelope();
    assert!((env_ref_m - OPENSEES_PEAK_ROOF_DISP_M).abs() < 1e-12);
    let ratio = peak_disp_a / env_ref_m;
    assert!(
        (env_min_m..=env_max_m).contains(&peak_disp_a),
        "FrankenSim fiber portal peak roof displacement {peak_disp_a:.6} m \
         (ratio {ratio:.3} vs OpenSees {env_ref_m:.6} m) outside committed G2 envelope [{env_min_m:.3}, {env_max_m:.3}] m"
    );

    // Monotonicity / physical scaling check: 0.25x excitation yields strictly smaller drift.
    let (peak_disp_quarter, _, energy_err_quarter, _) = run_portal(0.25);
    assert!(
        peak_disp_quarter > 0.0 && peak_disp_quarter < 0.5 * peak_disp_a,
        "0.25x excitation must reduce drift substantially: quarter={peak_disp_quarter:.6} m vs full={peak_disp_a:.6} m"
    );
    assert!(energy_err_quarter < 0.02);

    println!(
        "{{\"suite\":\"fs-solid\",\"case\":\"g2-el-centro-opensees-example3\",\
         \"pass\":true,\"steps\":{n_steps_a},\
         \"frankensim_peak_roof_disp_m\":{peak_disp_a:.9e},\
         \"opensees_peak_roof_disp_m\":{OPENSEES_PEAK_ROOF_DISP_M:.9e},\
         \"disp_ratio\":{ratio:.6},\
         \"frankensim_peak_drift\":{:.6},\
         \"peak_base_shear_n\":{peak_shear_a:.6e},\
         \"energy_balance_error\":{energy_err_a:.6e},\
         \"quarter_scale_peak_disp_m\":{peak_disp_quarter:.9e},\
         \"constitutive_notes\":\"ManderConcrete+MenegottoPinto+Corotational+K0-Rayleigh vs OpenSees Concrete01+Steel01+PDelta+Kcomm-Rayleigh\"}}",
        peak_disp_a / STORY_HEIGHT_M
    );
}

#[test]
fn g0_strict_unspalled_cover_bound_is_never_silently_clipped() {
    // OpenSees Concrete01 sets unconfined cover crushing strain at eps_cu = 0.006
    // with a zero-stress spalling plateau; FrankenSim ManderConcrete enforces
    // eps_cu as a hard validity refusal bound. Verify the exact section refuses
    // any trial compressing an outer cover fiber past 0.006 rather than clipping.
    let sec = example3_column_section(0.006);
    // Pure uniform compression at eps0 = -0.0059 (< 0.006) admits cleanly.
    let ok = sec
        .try_respond(-0.0059, 0.0)
        .expect("compression inside 0.006 cover bound must admit");
    assert!(ok.n.is_finite() && ok.n < 0.0);

    // Pure uniform compression at eps0 = -0.0061 (> 0.006) MUST refuse cleanly.
    let refused = sec.try_respond(-0.0061, 0.0);
    assert!(
        matches!(refused, Err(fs_solid::SolidError::MaterialRefused { .. })),
        "compression beyond strict 0.006 cover bound must refuse, got {refused:?}"
    );
}
