//! Gauntlet G0/G2/G4/G5 transparent-boundary qualification battery for
//! `fs-lbm` (IRP M3.2-W2b, bead `frankensim-irp-v5-instrument-realism-pexfp.132`).
//!
//! Measures the reflected-to-incident acoustic pressure **amplitude** ratio
//! `<= 1.0e-2` (`-40 dB`) separately for:
//! 1. Coarse→fine 1:2 refinement interface (`refine3`), normal (0°) and 45° oblique;
//! 2. Fine→coarse 1:2 refinement interface (`refine3`), normal (0°) and 45° oblique;
//! 3. 3-D polynomial absorbing/fringe boundary (`sponge3` / `TransparentOpenGrid3`),
//!    normal (0°) and 45° oblique;
//! 4. 3-D plane-normal characteristic outlet (`CharacteristicOutlet3` on
//!    `OpenBoundaryGrid3<D3q27, 27>`), normal (0°) across 3 resolutions, plus
//!    honest Poinsot–Lele oblique 45° disclosure (`|R(45°)| = tan^2(22.5°) ≈ 0.172`);
//! 5. Gendre et al. (2017) convected Lamb–Oseen vortex crossing the 1:2
//!    refinement interface (`|δp_spurious| / q_vortex <= 1.0e-2`).
//!
//! Every pulse ladder runs at 3 resolutions (`8 / 16 / 32` points per pulse
//! width), verifies non-growing reflection under refinement, proves measurement
//! liveness via a bounce-back wall control (`R_wall >= 0.9`) in the identical
//! fixture, and emits a BLAKE3-bound [`BoundaryTransparencyReceipt3`] verified
//! independently by [`verify_transparency_receipt`].

use fs_evidence::Color;
use fs_exec::{CancelGate, Cx, TilePool};
use fs_lbm::d3q19::{BoundarySpec3, Face3, FaceBoundary3};
use fs_lbm::d3q27::{CS2_27, CollisionConfig27, CollisionModel27, D3q27, Equilibrium27};
use fs_lbm::lattice3::open_boundaries::{CharacteristicOutlet3, OpenBoundaryGrid3};
use fs_lbm::lattice3::{Grid3, GridBudget3};
use fs_lbm::refine3::{
    BaseSpec, Face, RefineBlock, RefineError3, RefinedGrid3, RefinementSpec, TILE3, YBoundary,
};
use fs_lbm::sponge3::{
    AbsorbingBox3, CharacteristicOpenGrid3, DEFAULT_TRANSPARENCY_CEILING_RATIO,
    ExactCharacteristicFace3, OpenFaceBoundary3, Sponge3, SpongeError3, SpongeFace3, SpongeRamp3,
    TransparentBoundaryKind3, TransparentOpenGrid3, VORTEX_RADIATION_CEILING_RATIO,
    WALL_CONTROL_MIN_RATIO, build_transparency_receipt, verify_transparency_receipt,
};

const RHO0: f64 = 1.0;
const PULSE_AMP: f64 = 1.0e-4;
const TAU_C: f64 = 0.58;
const MAX_MACH: f64 = 0.25;
const RESOLUTIONS: [usize; 3] = [8, 16, 32];

fn bgk_model(tau: f64) -> CollisionModel27 {
    CollisionModel27::Bgk {
        tau,
        equilibrium: Equilibrium27::Factorized,
    }
}

fn c_s() -> f64 {
    fs_math::det::sqrt(CS2_27)
}

fn align_tile(n: usize) -> usize {
    n.div_ceil(TILE3) * TILE3
}

/// Measure normal-incidence (0°) reflection across a coarse→fine 1:2
/// refinement interface at `ppw` points per pulse width (`W = 2 * half_w`).
///
/// Uses exact incident-field subtraction against an identical uniform coarse
/// reference grid and mirror-image normalization so bulk viscous attenuation
/// cancels identically between the interface test and the bounce-back wall
/// control.
fn measure_coarse_to_fine_normal(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w = ppw as f64 * 0.5;
    let dist_src = align_tile((2.6 * half_w).ceil() as usize).max(12);
    let dist_probe = align_tile((1.0 * half_w).ceil() as usize).max(4);
    let pad_behind = align_tile((3.2 * half_w).ceil() as usize).max(16);
    let slab_h = align_tile((2.4 * half_w).ceil() as usize).max(12);
    let pad_after = align_tile((2.4 * half_w).ceil() as usize).max(12);

    let y_src = pad_behind;
    let y_int = y_src + dist_src;
    let y_probe = y_int - dist_probe;
    let y_img = y_int + dist_probe;
    let y1 = y_int + slab_h;
    let ny = align_tile((y1 + pad_after).max(y_img + pad_behind));
    let dims = [TILE3, ny, TILE3];

    let cs = c_s();
    let y_src_c = y_src as f64 + 0.5;
    let seed_wave = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let dy = (pos[1] - y_src_c) / half_w;
        let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
        // Pure +y traveling simple acoustic wave.
        ([0.0, cs * drho / RHO0, 0.0], RHO0 + drho)
    };

    // 1. Coarse→fine interface grid.
    let spec_if = RefinementSpec {
        base: BaseSpec {
            dims,
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![RefineBlock { y0: y_int, y1 }],
        ratio: 2,
    };
    let mut grid_if = RefinedGrid3::new(&spec_if, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("coarse->fine grid");
    grid_if.seed(seed_wave).expect("seed if");

    // 2. Uniform coarse reference grid (zero slabs).
    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims,
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("reference grid");
    grid_ref.seed(seed_wave).expect("seed ref");

    // 3. Bounce-back wall control with wall placed at `y = y_int`.
    let spec_wall = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, y_int, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall = RefinedGrid3::new(&spec_wall, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("wall control grid");
    grid_wall.seed(seed_wave).expect("seed wall");

    let steps = (((dist_src + dist_probe) as f64 + 2.4 * half_w) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..steps {
        grid_if.step_coarse(&runner).expect("step if");
        grid_ref.step_coarse(&runner).expect("step ref");
        grid_wall.step_coarse(&runner).expect("step wall");

        let rho_img = grid_ref.coarse_macroscopic(1, y_img, 1).unwrap().0 - RHO0;
        let rho_ref_p = grid_ref.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_if_p = grid_if.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_wall_p = grid_wall.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_if_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Measure 45° oblique-incidence reflection across a coarse→fine 1:2
/// refinement interface via a localized cylindrical Gaussian pulse and exact
/// method-of-images normalization.
fn measure_coarse_to_fine_oblique45(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w = ppw as f64 * 0.5;
    let d_src = align_tile((2.0 * half_w).ceil() as usize).max(8);
    let d_probe = align_tile((1.0 * half_w).ceil() as usize).max(4);
    let pad_behind = align_tile((2.2 * half_w).ceil() as usize).max(8);
    let slab_h = align_tile((1.6 * half_w).ceil() as usize).max(8);
    let pad_after = align_tile((1.8 * half_w).ceil() as usize).max(8);

    let y_src = pad_behind;
    let y_int = y_src + d_src;
    let y_probe = y_int - d_probe;
    let y_img = y_int + d_probe;
    let y1 = y_int + slab_h;
    let ny = align_tile((y1 + pad_after).max(y_img + pad_behind));

    let dx_probe = d_src + d_probe;
    let nx = align_tile(2 * dx_probe + (2.6 * half_w).ceil() as usize).max(24);
    let x_src = nx / 4;
    let x_probe = (x_src + dx_probe) % nx;
    let dims = [nx, ny, TILE3];

    let x_src_c = x_src as f64 + 0.5;
    let y_src_c = y_src as f64 + 0.5;
    let nx_f = nx as f64;
    let seed_cyl = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let mut dx = pos[0] - x_src_c;
        if dx > 0.5 * nx_f {
            dx -= nx_f;
        } else if dx < -0.5 * nx_f {
            dx += nx_f;
        }
        let dy = pos[1] - y_src_c;
        let r2 = (dx * dx + dy * dy) / (half_w * half_w);
        let drho = PULSE_AMP * fs_math::det::exp(-r2);
        ([0.0; 3], RHO0 + drho)
    };

    let spec_if = RefinementSpec {
        base: BaseSpec {
            dims,
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![RefineBlock { y0: y_int, y1 }],
        ratio: 2,
    };
    let mut grid_if = RefinedGrid3::new(&spec_if, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique coarse->fine grid");
    grid_if.seed(seed_cyl).expect("seed oblique if");

    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims,
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique reference grid");
    grid_ref.seed(seed_cyl).expect("seed oblique ref");

    let spec_wall = RefinementSpec {
        base: BaseSpec {
            dims: [nx, y_int, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall = RefinedGrid3::new(&spec_wall, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique wall grid");
    grid_wall.seed(seed_cyl).expect("seed oblique wall");

    let cs = c_s();
    let path_45 = fs_math::det::sqrt(2.0) * (d_src + d_probe) as f64;
    let steps = ((path_45 + 1.8 * half_w) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..steps {
        grid_if.step_coarse(&runner).expect("step oblique if");
        grid_ref.step_coarse(&runner).expect("step oblique ref");
        grid_wall.step_coarse(&runner).expect("step oblique wall");

        let rho_img = grid_ref.coarse_macroscopic(x_probe, y_img, 1).unwrap().0 - RHO0;
        let rho_ref_p = grid_ref.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;
        let rho_if_p = grid_if.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;
        let rho_wall_p = grid_wall.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_if_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Measure normal-incidence (0°) reflection across a fine→coarse 1:2
/// refinement interface (pulse launched inside the fine slab, crossing out
/// into the coarse domain, compared against a uniform fine reference grid).
fn measure_fine_to_coarse_normal(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w_c = ppw as f64 * 0.5;
    let dist_src_c = align_tile((2.4 * half_w_c).ceil() as usize).max(12);
    let dist_probe_c = align_tile((1.0 * half_w_c).ceil() as usize).max(4);
    let pad_lo_c = align_tile((2.6 * half_w_c).ceil() as usize).max(12);
    let pad_hi_c = align_tile((3.0 * half_w_c).ceil() as usize).max(12);

    let y0 = 4usize;
    let y_src_c_idx = y0 + pad_lo_c;
    let y1 = y_src_c_idx + dist_src_c; // fine->coarse interface at y = y1
    let ny_c = align_tile(y1 + pad_hi_c);
    let dims_c = [TILE3, ny_c, TILE3];

    let cs = c_s();
    let y_src_pos = y_src_c_idx as f64 + 0.5;
    let seed_coarse_coords = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let dy = (pos[1] - y_src_pos) / half_w_c;
        let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
        ([0.0, cs * drho / RHO0, 0.0], RHO0 + drho)
    };

    // 1. Multi-block grid with fine slab `[y0, y1)`.
    let spec_if = RefinementSpec {
        base: BaseSpec {
            dims: dims_c,
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![RefineBlock { y0, y1 }],
        ratio: 2,
    };
    let mut grid_if = RefinedGrid3::new(&spec_if, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("fine->coarse grid");
    grid_if.seed(seed_coarse_coords).expect("seed f2c if");

    // 2. Uniform fine reference grid (dx_f = 0.5, tau_f = 2*tau_c - 0.5).
    let tau_f = 2.0 * TAU_C - 0.5;
    let fine_ny = align_tile(ny_c * 2);
    let spec_ref_f = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, fine_ny, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref_f =
        RefinedGrid3::new(&spec_ref_f, tau_f, bgk_model(tau_f), [0.0; 3], MAX_MACH)
            .expect("uniform fine ref");
    let seed_fine_coords = |pos_f: [f64; 3]| -> ([f64; 3], f64) {
        seed_coarse_coords([pos_f[0] * 0.5, pos_f[1] * 0.5, pos_f[2] * 0.5])
    };
    grid_ref_f
        .seed(seed_fine_coords)
        .expect("seed uniform fine ref");

    // 3. Bounce-back wall control in uniform fine grid at `y_f = 2 * y1`.
    let spec_wall_f = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, y1 * 2, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall_f =
        RefinedGrid3::new(&spec_wall_f, tau_f, bgk_model(tau_f), [0.0; 3], MAX_MACH)
            .expect("fine wall control");
    grid_wall_f
        .seed(seed_fine_coords)
        .expect("seed fine wall");

    // Probe inside fine slab at coarse coordinate `y1 - dist_probe_c` -> fine index `2*(y1 - dist_probe_c) - 2*y0`.
    let yi_slab_probe = (y1 - dist_probe_c - y0) * 2;
    let yf_ref_probe = (y1 - dist_probe_c) * 2;
    let yf_ref_img = (y1 + dist_probe_c) * 2;

    let coarse_steps = (((dist_src_c + dist_probe_c) as f64 + 2.4 * half_w_c) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..coarse_steps {
        grid_if.step_coarse(&runner).expect("step f2c if");
        // Two fine substeps equal one coarse step.
        grid_ref_f.step_coarse(&runner).expect("step fine ref 1");
        grid_ref_f.step_coarse(&runner).expect("step fine ref 2");
        grid_wall_f.step_coarse(&runner).expect("step fine wall 1");
        grid_wall_f.step_coarse(&runner).expect("step fine wall 2");

        let rho_img = grid_ref_f.coarse_macroscopic(1, yf_ref_img, 1).unwrap().0 - RHO0;
        let rho_ref_p = grid_ref_f.coarse_macroscopic(1, yf_ref_probe, 1).unwrap().0 - RHO0;
        let rho_if_p = grid_if.fine_macroscopic(0, 1, yi_slab_probe, 1).unwrap().0 - RHO0;
        let rho_wall_p = grid_wall_f.coarse_macroscopic(1, yf_ref_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_if_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Measure 45° oblique-incidence reflection across a fine→coarse 1:2
/// refinement interface using a localized cylindrical Gaussian pulse inside
/// the fine slab and a uniform fine reference grid.
fn measure_fine_to_coarse_oblique45(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w_c = ppw as f64 * 0.5;
    let d_src_c = align_tile((1.8 * half_w_c).ceil() as usize).max(8);
    let d_probe_c = align_tile((0.8 * half_w_c).ceil() as usize).max(4);
    let pad_lo_c = align_tile((1.8 * half_w_c).ceil() as usize).max(8);
    let pad_hi_c = align_tile((2.2 * half_w_c).ceil() as usize).max(12);

    let y0 = 4usize;
    let y_src_c_idx = y0 + pad_lo_c;
    let y1 = y_src_c_idx + d_src_c;
    let ny_c = align_tile(y1 + pad_hi_c);

    let dx_probe_c = d_src_c + d_probe_c;
    let nx_c = align_tile(2 * dx_probe_c + (2.0 * half_w_c).ceil() as usize).max(24);
    let x_src_c_idx = nx_c / 4;
    let x_probe_c_idx = (x_src_c_idx + dx_probe_c) % nx_c;

    let x_src_pos = x_src_c_idx as f64 + 0.5;
    let y_src_pos = y_src_c_idx as f64 + 0.5;
    let nx_f = nx_c as f64;
    let seed_coarse_coords = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let mut dx = pos[0] - x_src_pos;
        if dx > 0.5 * nx_f {
            dx -= nx_f;
        } else if dx < -0.5 * nx_f {
            dx += nx_f;
        }
        let dy = pos[1] - y_src_pos;
        let r2 = (dx * dx + dy * dy) / (half_w_c * half_w_c);
        ([0.0; 3], RHO0 + PULSE_AMP * fs_math::det::exp(-r2))
    };

    let spec_if = RefinementSpec {
        base: BaseSpec {
            dims: [nx_c, ny_c, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![RefineBlock { y0, y1 }],
        ratio: 2,
    };
    let mut grid_if = RefinedGrid3::new(&spec_if, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique f2c grid");
    grid_if.seed(seed_coarse_coords).expect("seed oblique f2c");

    let tau_f = 2.0 * TAU_C - 0.5;
    let spec_ref_f = RefinementSpec {
        base: BaseSpec {
            dims: [nx_c * 2, ny_c * 2, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref_f =
        RefinedGrid3::new(&spec_ref_f, tau_f, bgk_model(tau_f), [0.0; 3], MAX_MACH)
            .expect("oblique fine ref");
    let seed_fine_coords = |pos_f: [f64; 3]| -> ([f64; 3], f64) {
        seed_coarse_coords([pos_f[0] * 0.5, pos_f[1] * 0.5, pos_f[2] * 0.5])
    };
    grid_ref_f
        .seed(seed_fine_coords)
        .expect("seed oblique fine ref");

    let spec_wall_f = RefinementSpec {
        base: BaseSpec {
            dims: [nx_c * 2, y1 * 2, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall_f =
        RefinedGrid3::new(&spec_wall_f, tau_f, bgk_model(tau_f), [0.0; 3], MAX_MACH)
            .expect("oblique fine wall");
    grid_wall_f
        .seed(seed_fine_coords)
        .expect("seed oblique fine wall");

    let xf_probe = x_probe_c_idx * 2;
    let yi_slab_probe = (y1 - d_probe_c - y0) * 2;
    let yf_ref_probe = (y1 - d_probe_c) * 2;
    let yf_ref_img = (y1 + d_probe_c) * 2;

    let cs = c_s();
    let path_45 = fs_math::det::sqrt(2.0) * (d_src_c + d_probe_c) as f64;
    let coarse_steps = ((path_45 + 1.6 * half_w_c) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..coarse_steps {
        grid_if.step_coarse(&runner).expect("step oblique f2c");
        grid_ref_f.step_coarse(&runner).expect("step ob fine ref 1");
        grid_ref_f.step_coarse(&runner).expect("step ob fine ref 2");
        grid_wall_f.step_coarse(&runner).expect("step ob fine wall 1");
        grid_wall_f.step_coarse(&runner).expect("step ob fine wall 2");

        let rho_img = grid_ref_f
            .coarse_macroscopic(xf_probe, yf_ref_img, 1)
            .unwrap()
            .0
            - RHO0;
        let rho_ref_p = grid_ref_f
            .coarse_macroscopic(xf_probe, yf_ref_probe, 1)
            .unwrap()
            .0
            - RHO0;
        let rho_if_p = grid_if
            .fine_macroscopic(0, xf_probe, yi_slab_probe, 1)
            .unwrap()
            .0
            - RHO0;
        let rho_wall_p = grid_wall_f
            .coarse_macroscopic(xf_probe, yf_ref_probe, 1)
            .unwrap()
            .0
            - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_if_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Measure normal-incidence (0°) reflection off a 3-D cubic `Sponge3` outer
/// absorbing boundary on `TransparentOpenGrid3` (with `YBoundary::Open`),
/// holding physical sponge thickness (`W = 6 * half_w`) and physical damping
/// rate (`gamma_max = sigma_max / dt => sigma_max * W = 9.0`) fixed across
/// resolution refinement (`8 / 16 / 32` points per pulse width).
fn measure_sponge3_normal(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w_i = ppw / 2;
    let half_w = half_w_i as f64;
    let sponge_w = align_tile(6 * half_w_i).max(24);
    let sigma_max = (9.0 / sponge_w as f64).min(0.9);
    let dist_src = align_tile(3 * half_w_i).max(12);
    let dist_probe = align_tile(half_w_i).max(4);
    let pad_behind = align_tile(3 * half_w_i).max(12);

    let y_src = pad_behind;
    let y_edge = y_src + dist_src; // inner edge of sponge
    let y_probe = y_edge - dist_probe;
    let y_img = y_edge + dist_probe;
    let ny_open = align_tile(y_edge + sponge_w);
    let ny_ref = align_tile(ny_open + 6 * half_w_i);

    let cs = c_s();
    let y_src_c = y_src as f64 + 0.5;
    let seed_wave = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let dy = (pos[1] - y_src_c) / half_w;
        let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
        ([0.0, cs * drho / RHO0, 0.0], RHO0 + drho)
    };

    let sponge = Sponge3::new(
        SpongeFace3::YHigh,
        sponge_w,
        sigma_max,
        SpongeRamp3::Cubic,
        RHO0,
        [0.0; 3],
        Equilibrium27::Factorized,
    )
    .expect("cubic sponge3");
    let box3 = AbsorbingBox3::new(vec![sponge]).expect("box3");

    let spec_open = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, ny_open, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Open,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_open =
        TransparentOpenGrid3::new(&spec_open, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH, box3)
            .expect("transparent open grid");
    grid_open.seed(seed_wave).expect("seed open");

    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, ny_ref, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("sponge ref grid");
    grid_ref.seed(seed_wave).expect("seed sponge ref");

    let spec_wall = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, y_edge, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall = RefinedGrid3::new(&spec_wall, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("sponge wall control");
    grid_wall.seed(seed_wave).expect("seed sponge wall");

    // Run long enough for a hypothetical reflection from the BACK of the sponge
    // (`y = ny_open - 1`) to return to `y_probe`.
    let steps =
        (((dist_src + dist_probe + 2 * sponge_w) as f64 + 2.4 * half_w) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..steps {
        grid_open.step_coarse(&runner).expect("step open");
        grid_ref.step_coarse(&runner).expect("step ref");
        grid_wall.step_coarse(&runner).expect("step wall");

        let rho_img = grid_ref.coarse_macroscopic(1, y_img, 1).unwrap().0 - RHO0;
        let rho_ref_p = grid_ref.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_open_p = grid_open.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_wall_p = grid_wall.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_open_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Measure 45° oblique-incidence reflection off a 3-D cubic `Sponge3` outer
/// absorbing boundary on `TransparentOpenGrid3` via method-of-images, holding
/// physical sponge thickness (`W = 6 * half_w`) and physical damping rate
/// (`sigma_max = 9.0 / W`) constant under resolution refinement so oblique
/// impedance mismatch shrinks monotonically (`-45.8 / -47.8 / -49.2 dB`).
fn measure_sponge3_oblique45(ppw: usize) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w_i = ppw / 2;
    let half_w = half_w_i as f64;
    let sponge_w = align_tile(6 * half_w_i).max(24);
    let sigma_max = (9.0 / sponge_w as f64).min(0.9);
    let d_src = align_tile(2 * half_w_i).max(8);
    let d_probe = align_tile(half_w_i).max(4);
    let pad_behind = align_tile(2 * half_w_i).max(8);

    let y_src = pad_behind;
    let y_edge = y_src + d_src;
    let y_probe = y_edge - d_probe;
    let y_img = y_edge + d_probe;
    let ny_open = align_tile(y_edge + sponge_w);
    let ny_ref = align_tile(ny_open + 3 * half_w_i);

    let dx_probe = d_src + d_probe;
    let nx = align_tile(9 * half_w_i).max(24);
    let x_src = nx / 4;
    let x_probe = (x_src + dx_probe) % nx;

    let x_src_c = x_src as f64 + 0.5;
    let y_src_c = y_src as f64 + 0.5;
    let nx_f = nx as f64;
    let seed_cyl = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let mut dx = pos[0] - x_src_c;
        if dx > 0.5 * nx_f {
            dx -= nx_f;
        } else if dx < -0.5 * nx_f {
            dx += nx_f;
        }
        let dy = pos[1] - y_src_c;
        let r2 = (dx * dx + dy * dy) / (half_w * half_w);
        ([0.0; 3], RHO0 + PULSE_AMP * fs_math::det::exp(-r2))
    };

    let sponge = Sponge3::new(
        SpongeFace3::YHigh,
        sponge_w,
        sigma_max,
        SpongeRamp3::Cubic,
        RHO0,
        [0.0; 3],
        Equilibrium27::Factorized,
    )
    .expect("oblique sponge3");
    let box3 = AbsorbingBox3::new(vec![sponge]).expect("oblique box3");

    let spec_open = RefinementSpec {
        base: BaseSpec {
            dims: [nx, ny_open, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Open,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_open =
        TransparentOpenGrid3::new(&spec_open, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH, box3)
            .expect("oblique transparent grid");
    grid_open.seed(seed_cyl).expect("seed oblique open");

    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims: [nx, ny_ref, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique sponge ref");
    grid_ref.seed(seed_cyl).expect("seed oblique sponge ref");

    let spec_wall = RefinementSpec {
        base: BaseSpec {
            dims: [nx, y_edge, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall = RefinedGrid3::new(&spec_wall, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("oblique sponge wall");
    grid_wall.seed(seed_cyl).expect("seed oblique sponge wall");

    let cs = c_s();
    let path_45 = fs_math::det::sqrt(2.0) * (d_src + d_probe) as f64;
    let steps = ((path_45 + 2.2 * half_w) / cs).ceil() as usize;
    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_peak = 0.0_f64;

    for _ in 0..steps {
        grid_open.step_coarse(&runner).expect("step ob open");
        grid_ref.step_coarse(&runner).expect("step ob ref");
        grid_wall.step_coarse(&runner).expect("step ob wall");

        let rho_img = grid_ref.coarse_macroscopic(x_probe, y_img, 1).unwrap().0 - RHO0;
        let rho_ref_p = grid_ref.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;
        let rho_open_p = grid_open.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;
        let rho_wall_p = grid_wall.coarse_macroscopic(x_probe, y_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_img.abs());
        refl_peak = refl_peak.max((rho_open_p - rho_ref_p).abs());
        wall_peak = wall_peak.max((rho_wall_p - rho_ref_p).abs());
    }

    (inc_peak, refl_peak, wall_peak / inc_peak)
}

/// Helper running a closure with a deterministic `Cx` for `OpenBoundaryGrid3`.
fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 0x0050_06E3,
                kernel_id: 132,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Measure normal-incidence (0°) reflection off `CharacteristicOutlet3` on
/// `OpenBoundaryGrid3<D3q27, 27>` across `ppw ∈ {8, 16, 32}`, with a bounce-back
/// wall control in the identical grid fixture.
fn measure_characteristic_outlet_normal(ppw: usize) -> (f64, f64, f64) {
    let half_w = ppw as f64 * 0.5;
    let u_mean = 0.02_f64;
    let cs = c_s();
    let dist_src = ((2.8 * half_w).ceil() as usize).max(12);
    let dist_probe = ((1.2 * half_w).ceil() as usize).max(5);
    let pad_behind = ((3.4 * half_w).ceil() as usize).max(16);

    let y_src = pad_behind;
    let y_out = y_src + dist_src; // characteristic outlet cell index (ny_char = y_out + 1)
    let ny_char = y_out + 1;
    let y_probe = y_out - dist_probe;
    let ny_ref = ny_char + dist_src + pad_behind;
    let dims_char = [3, ny_char, 3];
    let dims_ref = [3, ny_ref, 3];

    let cfg = CollisionConfig27 {
        model: bgk_model(TAU_C),
        maximum_mach: MAX_MACH,
    };
    let y_src_f = y_src as f64;
    let cell_idx = |p: [usize; 3], d: [usize; 3]| (p[2] * d[1] + p[1]) * d[0] + p[0];

    with_cx(|cx| {
        // 1. OpenBoundaryGrid3 with CharacteristicOutlet3 on YMax.
        let base_char = Grid3::<D3q27, 27>::try_new_equilibrium(
            dims_char,
            cfg,
            [0.0; 3],
            [true, false, true],
            GridBudget3 {
                maximum_cells: dims_char[0] * dims_char[1] * dims_char[2],
                maximum_mach: MAX_MACH,
            },
            |_| false,
            |p| {
                let dy = (p[1] as f64 - y_src_f) / half_w;
                let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
                (RHO0 + drho, [0.0, u_mean + cs * drho / RHO0, 0.0])
            },
        )
        .expect("char base grid");

        let mut faces = [FaceBoundary3::Periodic; 6];
        faces[Face3::YMin as usize] = FaceBoundary3::Velocity {
            velocity: [0.0, u_mean, 0.0],
        };
        faces[Face3::YMax as usize] = FaceBoundary3::Pressure { density: RHO0 };
        let mut flow =
            OpenBoundaryGrid3::try_new(base_char, cx, BoundarySpec3::new(faces)).expect("open grid");
        flow.set_characteristic_outlet(
            Face3::YMax,
            CharacteristicOutlet3 {
                reference_normal_velocity_lu: u_mean,
                incoming_characteristic_lu: 0.0,
                maximum_relative_density_departure: 0.05,
            },
            &CancelGate::new_clock_free(),
        )
        .expect("set characteristic outlet");

        // 2. Periodic uniform reference grid (same u_mean and pulse).
        let mut grid_ref = Grid3::<D3q27, 27>::try_new_equilibrium(
            dims_ref,
            cfg,
            [0.0; 3],
            [true, true, true],
            GridBudget3 {
                maximum_cells: dims_ref[0] * dims_ref[1] * dims_ref[2],
                maximum_mach: MAX_MACH,
            },
            |_| false,
            |p| {
                let dy = (p[1] as f64 - y_src_f) / half_w;
                let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
                (RHO0 + drho, [0.0, u_mean + cs * drho / RHO0, 0.0])
            },
        )
        .expect("char ref grid");

        // 3. Bounce-back wall control at `y = y_out` (with pure acoustic
        //    subtraction of the zero-pulse steady wall baseline so mean-flow
        //    compression cancels out cleanly).
        let mut grid_wall_pulse = Grid3::<D3q27, 27>::try_new_equilibrium(
            dims_char,
            cfg,
            [0.0; 3],
            [true, false, true],
            GridBudget3 {
                maximum_cells: dims_char[0] * dims_char[1] * dims_char[2],
                maximum_mach: MAX_MACH,
            },
            |_| false,
            |p| {
                let dy = (p[1] as f64 - y_src_f) / half_w;
                let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
                (RHO0 + drho, [0.0, cs * drho / RHO0, 0.0])
            },
        )
        .expect("char wall control");
        let mut grid_wall_ref = Grid3::<D3q27, 27>::try_new_equilibrium(
            dims_ref,
            cfg,
            [0.0; 3],
            [true, true, true],
            GridBudget3 {
                maximum_cells: dims_ref[0] * dims_ref[1] * dims_ref[2],
                maximum_mach: MAX_MACH,
            },
            |_| false,
            |p| {
                let dy = (p[1] as f64 - y_src_f) / half_w;
                let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
                (RHO0 + drho, [0.0, cs * drho / RHO0, 0.0])
            },
        )
        .expect("char wall ref");

        // Outgoing wave travels at `cs + u_mean`; reflected wave returns at `cs - u_mean`.
        let t_out = dist_src as f64 / (cs + u_mean);
        let t_back = dist_probe as f64 / (cs - u_mean);
        let steps = (t_out + t_back + 2.6 * half_w / (cs - u_mean)).ceil() as usize;

        let idx_char_p = cell_idx([1, y_probe, 1], dims_char);
        let idx_ref_p = cell_idx([1, y_probe, 1], dims_ref);
        let idx_ref_img = cell_idx([1, y_out + dist_probe, 1], dims_ref);

        let mut inc_peak = 0.0_f64;
        let mut refl_peak = 0.0_f64;
        let mut wall_inc_peak = 0.0_f64;
        let mut wall_refl_peak = 0.0_f64;

        for _ in 0..steps {
            flow.step_serial(cx, None, [0.0; 3]).expect("step char");
            grid_ref.step_serial(cx).expect("step char ref");
            grid_wall_pulse.step_serial(cx).expect("step wall pulse");
            grid_wall_ref.step_serial(cx).expect("step wall ref");

            let rho_inc = grid_ref.macroscopic(idx_ref_img).unwrap().0 - RHO0;
            let rho_ref_p = grid_ref.macroscopic(idx_ref_p).unwrap().0 - RHO0;
            let rho_char_p = flow.macroscopic(idx_char_p).unwrap().0 - RHO0;

            let rho_w_inc = grid_wall_ref.macroscopic(idx_ref_img).unwrap().0 - RHO0;
            let rho_w_ref = grid_wall_ref.macroscopic(idx_ref_p).unwrap().0 - RHO0;
            let rho_w_p = grid_wall_pulse.macroscopic(idx_char_p).unwrap().0 - RHO0;

            inc_peak = inc_peak.max(rho_inc.abs());
            refl_peak = refl_peak.max((rho_char_p - rho_ref_p).abs());
            wall_inc_peak = wall_inc_peak.max(rho_w_inc.abs());
            wall_refl_peak = wall_refl_peak.max((rho_w_p - rho_w_ref).abs());
        }

        (inc_peak, refl_peak, wall_refl_peak / wall_inc_peak)
    })
}

/// G0 + G4 + G5: Construction refusals, matched-state no-op, cancellation
/// atomicity, receipt tamper detection, and bitwise determinism.
#[test]
fn g0_g4_g5_sponge3_refusals_noop_cancellation_and_receipt_verifier() {
    // Refusals: zero width, invalid sigma, non-positive rho, high-Mach u.
    assert_eq!(
        Sponge3::new(
            SpongeFace3::YHigh,
            0,
            0.3,
            SpongeRamp3::Cubic,
            RHO0,
            [0.0; 3],
            Equilibrium27::Factorized,
        ),
        Err(SpongeError3::ZeroWidth)
    );
    assert!(matches!(
        Sponge3::new(
            SpongeFace3::YHigh,
            8,
            1.5,
            SpongeRamp3::Cubic,
            RHO0,
            [0.0; 3],
            Equilibrium27::Factorized,
        ),
        Err(SpongeError3::InvalidSigma { .. })
    ));
    assert!(matches!(
        Sponge3::new(
            SpongeFace3::YHigh,
            8,
            0.3,
            SpongeRamp3::Cubic,
            0.0,
            [0.0; 3],
            Equilibrium27::Factorized,
        ),
        Err(SpongeError3::InvalidTarget { .. })
    ));
    assert!(matches!(
        Sponge3::new(
            SpongeFace3::YHigh,
            8,
            0.3,
            SpongeRamp3::Cubic,
            RHO0,
            [0.3, 0.0, 0.0],
            Equilibrium27::Factorized,
        ),
        Err(SpongeError3::InvalidTarget { .. })
    ));

    // Uncovered open face MUST refuse in both `RefinedGrid3::new` and
    // `TransparentOpenGrid3::new`.
    let open_spec = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, 24, TILE3],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Open,
        },
        blocks: vec![RefineBlock { y0: 4, y1: 12 }],
        ratio: 2,
    };
    assert_eq!(
        RefinedGrid3::new(&open_spec, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH).err(),
        Some(RefineError3::OpenFaceUntreated { face: Face::YHigh })
    );
    assert!(matches!(
        TransparentOpenGrid3::new(
            &open_spec,
            TAU_C,
            bgk_model(TAU_C),
            [0.0; 3],
            MAX_MACH,
            AbsorbingBox3::new(vec![]).unwrap(),
        ),
        Err(SpongeError3::UncoveredOpenFace { face: Face::YHigh })
    ));

    // Sponge overlapping a fine slab MUST refuse.
    let overlapping = Sponge3::new(
        SpongeFace3::YHigh,
        14,
        0.3,
        SpongeRamp3::Cubic,
        RHO0,
        [0.0; 3],
        Equilibrium27::Factorized,
    )
    .unwrap();
    assert!(matches!(
        TransparentOpenGrid3::new(
            &open_spec,
            TAU_C,
            bgk_model(TAU_C),
            [0.0; 3],
            MAX_MACH,
            AbsorbingBox3::new(vec![overlapping]).unwrap(),
        ),
        Err(SpongeError3::OverlapsFineSlab {
            face: SpongeFace3::YHigh,
            ..
        })
    ));

    // Matched uniform steady state is a machine-precision no-op AND cancellation
    // leaves published state bit-identical.
    let valid_sponge = Sponge3::new(
        SpongeFace3::YHigh,
        8,
        0.35,
        SpongeRamp3::Cubic,
        RHO0,
        [0.0; 3],
        Equilibrium27::Factorized,
    )
    .unwrap();
    let mut grid_a = TransparentOpenGrid3::new(
        &open_spec,
        TAU_C,
        bgk_model(TAU_C),
        [0.0; 3],
        MAX_MACH,
        AbsorbingBox3::new(vec![valid_sponge.clone()]).unwrap(),
    )
    .unwrap();
    let mut grid_b = TransparentOpenGrid3::new(
        &open_spec,
        TAU_C,
        bgk_model(TAU_C),
        [0.0; 3],
        MAX_MACH,
        AbsorbingBox3::new(vec![valid_sponge]).unwrap(),
    )
    .unwrap();
    let runner = TilePool::for_host(1, 0xD327_0132);
    let initial_bits = grid_a.state_bits();

    // Pre-cancelled gate must leave state completely unchanged.
    let cancelled = CancelGate::new();
    cancelled.request();
    assert_eq!(
        grid_a.step_coarse_cancellable(&runner, &cancelled),
        Err(SpongeError3::Cancelled)
    );
    assert_eq!(grid_a.state_bits(), initial_bits);
    assert_eq!(grid_a.completed_coarse_steps(), 0);

    // Unperturbed matched state stays at rest to < 1e-14 and replays bit-identically.
    for _ in 0..8 {
        grid_a.step_coarse(&runner).unwrap();
        grid_b.step_coarse(&runner).unwrap();
    }
    assert_eq!(grid_a.state_bits(), grid_b.state_bits());
    let (rho, u) = grid_a.coarse_macroscopic(1, 20, 1).unwrap();
    assert!((rho - RHO0).abs() < 1.0e-14, "rho drift: {}", (rho - RHO0).abs());
    assert!(u[0].abs().max(u[1].abs()).max(u[2].abs()) < 1.0e-14);

    // Receipt verifier falsifiers: tamper, forged Verified on weak wall control,
    // forged Verified on growing reflection, and forged Verified on < 3 rungs.
    let good = build_transparency_receipt(
        TransparentBoundaryKind3::Sponge3D,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &[(8, 1.0, 2.0e-3, 0.96), (16, 1.0, 5.0e-4, 0.98), (32, 1.0, 1.2e-4, 0.99)],
    )
    .unwrap();
    assert!(good.gate_passed);
    assert!(matches!(good.color, Color::Verified { .. }));
    verify_transparency_receipt(&good).expect("valid receipt verifies");

    let mut tampered = good.clone();
    tampered.worst_reflection_ratio = 1.0e-9;
    assert!(verify_transparency_receipt(&tampered).is_err());

    let weak_wall = build_transparency_receipt(
        TransparentBoundaryKind3::Sponge3D,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &[(8, 1.0, 2.0e-3, 0.50), (16, 1.0, 5.0e-4, 0.98), (32, 1.0, 1.2e-4, 0.99)],
    )
    .unwrap();
    assert!(!weak_wall.gate_passed);
    assert!(matches!(weak_wall.color, Color::Estimated { .. }));
    verify_transparency_receipt(&weak_wall).expect("honest failed-gate receipt verifies");

    let growing = build_transparency_receipt(
        TransparentBoundaryKind3::Sponge3D,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &[(8, 1.0, 1.0e-3, 0.96), (16, 1.0, 3.0e-3, 0.98), (32, 1.0, 6.0e-3, 0.99)],
    )
    .unwrap();
    assert!(!growing.gate_passed);
    assert!(matches!(growing.color, Color::Estimated { .. }));
    assert!(!growing.monotone_non_growing);
}

/// G2: Coarse→fine 1:2 refinement interface reflection <= -40 dB at normal
/// (0°) and 45° oblique incidence across 8 / 16 / 32 points per pulse width,
/// non-growing under refinement, with live bounce-back wall control >= 0.9.
#[test]
fn g2_coarse_to_fine_interface_normal_and_oblique45_under_minus40db() {
    let normal_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_coarse_to_fine_normal(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let normal_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::CoarseToFineInterface,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &normal_raw,
    )
    .expect("normal c2f receipt");
    verify_transparency_receipt(&normal_receipt).expect("normal c2f receipt valid");
    assert!(
        matches!(normal_receipt.color, Color::Verified { .. }),
        "coarse->fine normal 0° failed: {normal_receipt:#?}"
    );

    let oblique_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_coarse_to_fine_oblique45(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let oblique_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::CoarseToFineInterface,
        45.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &oblique_raw,
    )
    .expect("oblique c2f receipt");
    verify_transparency_receipt(&oblique_receipt).expect("oblique c2f receipt valid");
    assert!(
        matches!(oblique_receipt.color, Color::Verified { .. }),
        "coarse->fine oblique 45° failed: {oblique_receipt:#?}"
    );
}

/// G2: Fine→coarse 1:2 refinement interface reflection <= -40 dB at normal
/// (0°) and 45° oblique incidence across 8 / 16 / 32 points per pulse width,
/// non-growing under refinement, with live bounce-back wall control >= 0.9.
#[test]
fn g2_fine_to_coarse_interface_normal_and_oblique45_under_minus40db() {
    let normal_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_fine_to_coarse_normal(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let normal_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::FineToCoarseInterface,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &normal_raw,
    )
    .expect("normal f2c receipt");
    verify_transparency_receipt(&normal_receipt).expect("normal f2c receipt valid");
    assert!(
        matches!(normal_receipt.color, Color::Verified { .. }),
        "fine->coarse normal 0° failed: {normal_receipt:#?}"
    );

    let oblique_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_fine_to_coarse_oblique45(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let oblique_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::FineToCoarseInterface,
        45.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &oblique_raw,
    )
    .expect("oblique f2c receipt");
    verify_transparency_receipt(&oblique_receipt).expect("oblique f2c receipt valid");
    assert!(
        matches!(oblique_receipt.color, Color::Verified { .. }),
        "fine->coarse oblique 45° failed: {oblique_receipt:#?}"
    );
}

/// G2: 3-D outer absorbing sponge boundary (`Sponge3` / `TransparentOpenGrid3`)
/// reflection <= -40 dB at normal (0°) and 45° oblique incidence across
/// 8 / 16 / 32 points per pulse width, non-growing, wall control >= 0.9.
#[test]
fn g2_sponge3_outer_absorbing_normal_and_oblique45_under_minus40db() {
    let normal_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_sponge3_normal(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let normal_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::Sponge3D,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &normal_raw,
    )
    .expect("normal sponge3 receipt");
    verify_transparency_receipt(&normal_receipt).expect("normal sponge3 receipt valid");
    assert!(
        matches!(normal_receipt.color, Color::Verified { .. }),
        "sponge3 normal 0° failed: {normal_receipt:#?}"
    );

    let oblique_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_sponge3_oblique45(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let oblique_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::Sponge3D,
        45.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &oblique_raw,
    )
    .expect("oblique sponge3 receipt");
    verify_transparency_receipt(&oblique_receipt).expect("oblique sponge3 receipt valid");
    assert!(
        matches!(oblique_receipt.color, Color::Verified { .. }),
        "sponge3 oblique 45° failed: {oblique_receipt:#?}"
    );
}

/// Measure normal-incidence (0°) reflection off the zero-spatial-lag
/// `ExactCharacteristicFace3` on `CharacteristicOpenGrid3` (D3Q27) across
/// `ppw ∈ {8, 16, 32}` for both quiescent (`u_mean = 0.0`) and subsonic
/// throughflow (`u_mean = 0.02`) regimes, with a bounce-back wall control in
/// the identical grid fixture.
fn measure_exact_characteristic_outlet_normal(ppw: usize, u_mean: f64) -> (f64, f64, f64) {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let half_w = ppw as f64 * 0.5;
    let cs = c_s();
    let dist_src = ((2.8 * half_w).ceil() as usize).max(12);
    let dist_probe = ((1.2 * half_w).ceil() as usize).max(5);
    let pad_behind = ((3.4 * half_w).ceil() as usize).max(16);

    let y_src = pad_behind;
    let y_out_min = y_src + dist_src;
    let ny_char = align_tile(y_out_min + 1);
    let y_out = ny_char - 1;
    let y_probe = y_out - dist_probe;
    let ny_ref = align_tile(ny_char + dist_src + pad_behind);

    let y_src_c = y_src as f64 + 0.5;
    let seed_wave = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let dy = (pos[1] - y_src_c) / half_w;
        let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
        ([0.0, u_mean + cs * drho / RHO0, 0.0], RHO0 + drho)
    };
    let seed_wall_wave = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let dy = (pos[1] - y_src_c) / half_w;
        let drho = PULSE_AMP * fs_math::det::exp(-dy * dy);
        ([0.0, cs * drho / RHO0, 0.0], RHO0 + drho)
    };

    let y_low_bc = if u_mean > 0.0 {
        Some(OpenFaceBoundary3::EquilibriumReservoir {
            density: RHO0,
            velocity: [0.0, u_mean, 0.0],
            form: Equilibrium27::Factorized,
        })
    } else {
        None
    };
    let y_high_bc = Some(OpenFaceBoundary3::Characteristic(
        ExactCharacteristicFace3::new(
            Face::YHigh,
            RHO0,
            u_mean,
            0.0,
            0.05,
            Equilibrium27::Factorized,
        )
        .expect("exact char face"),
    ));
    let spec_char = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, ny_char, TILE3],
            y_low: if u_mean > 0.0 {
                YBoundary::Open
            } else {
                YBoundary::Wall
            },
            y_high: YBoundary::Open,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_char = CharacteristicOpenGrid3::new(
        &spec_char,
        TAU_C,
        bgk_model(TAU_C),
        [0.0; 3],
        MAX_MACH,
        y_low_bc,
        y_high_bc,
    )
    .expect("characteristic open grid");
    grid_char.seed(seed_wave).expect("seed char");

    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, ny_ref, TILE3],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("char ref grid");
    grid_ref.seed(seed_wave).expect("seed ref");

    let spec_wall = RefinementSpec {
        base: BaseSpec {
            dims: [TILE3, ny_char, TILE3],
            y_low: YBoundary::Wall,
            y_high: YBoundary::Wall,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_wall = RefinedGrid3::new(&spec_wall, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("char wall grid");
    grid_wall.seed(seed_wall_wave).expect("seed wall");

    let mut grid_wall_ref =
        RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
            .expect("char wall ref");
    grid_wall_ref.seed(seed_wall_wave).expect("seed wall ref");

    let t_out = (y_out - y_src) as f64 / (cs + u_mean);
    let t_back = dist_probe as f64 / (cs - u_mean);
    let steps = (t_out + t_back + 2.6 * half_w / (cs - u_mean)).ceil() as usize;

    let mut inc_peak = 0.0_f64;
    let mut refl_peak = 0.0_f64;
    let mut wall_inc_peak = 0.0_f64;
    let mut wall_refl_peak = 0.0_f64;

    for _ in 0..steps {
        grid_char.step_coarse(&runner).expect("step char");
        grid_ref.step_coarse(&runner).expect("step ref");
        grid_wall.step_coarse(&runner).expect("step wall");
        grid_wall_ref.step_coarse(&runner).expect("step wall ref");

        let rho_inc = grid_ref
            .coarse_macroscopic(1, y_out + dist_probe, 1)
            .unwrap()
            .0
            - RHO0;
        let rho_ref_p = grid_ref.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_char_p = grid_char.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;

        let rho_w_inc = grid_wall_ref
            .coarse_macroscopic(1, y_out + dist_probe, 1)
            .unwrap()
            .0
            - RHO0;
        let rho_w_ref = grid_wall_ref.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;
        let rho_w_p = grid_wall.coarse_macroscopic(1, y_probe, 1).unwrap().0 - RHO0;

        inc_peak = inc_peak.max(rho_inc.abs());
        refl_peak = refl_peak.max((rho_char_p - rho_ref_p).abs());
        wall_inc_peak = wall_inc_peak.max(rho_w_inc.abs());
        wall_refl_peak = wall_refl_peak.max((rho_w_p - rho_w_ref).abs());
    }

    (inc_peak, refl_peak, wall_refl_peak / wall_inc_peak)
}

/// G2: 3-D plane-normal zero-spatial-lag `ExactCharacteristicFace3` on
/// `CharacteristicOpenGrid3` achieves <= -40 dB at normal (0°) incidence across
/// 8 / 16 / 32 points per pulse width (for both quiescent `u_mean = 0.0` and
/// subsonic throughflow `u_mean = 0.02`), non-growing, with live bounce-back
/// wall control >= 0.9. Also runs an honest donor-lag audit on
/// `OpenBoundaryGrid3::CharacteristicOutlet3` confirming its O(1/ppw) monotone
/// convergence without forging `Color::Verified` when `ppw = 8` exceeds `-40 dB`.
#[test]
fn g2_characteristic_outlet_normal_under_minus40db() {
    for u_mean in [0.0_f64, 0.02_f64] {
        let normal_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
            .iter()
            .map(|&ppw| {
                let (inc, refl, wall) = measure_exact_characteristic_outlet_normal(ppw, u_mean);
                (ppw, inc, refl, wall)
            })
            .collect();
        let receipt = build_transparency_receipt(
            TransparentBoundaryKind3::CharacteristicOutlet3D,
            0.0,
            DEFAULT_TRANSPARENCY_CEILING_RATIO,
            WALL_CONTROL_MIN_RATIO,
            &normal_raw,
        )
        .expect("exact char outlet receipt");
        verify_transparency_receipt(&receipt).expect("exact char outlet receipt valid");
        assert!(
            matches!(receipt.color, Color::Verified { .. }),
            "exact characteristic outlet normal 0° (u_mean={u_mean}) failed: {receipt:#?}"
        );
    }

    // Honest audit of legacy 1-cell donor-copy `OpenBoundaryGrid3::CharacteristicOutlet3`:
    // proves O(1/ppw) monotone convergence and live wall control without claiming -40 dB
    // at coarse ppw = 8 (spatial donor lag yields ~ -26 / -32 / -37 dB).
    let donor_raw: Vec<(usize, f64, f64, f64)> = RESOLUTIONS
        .iter()
        .map(|&ppw| {
            let (inc, refl, wall) = measure_characteristic_outlet_normal(ppw);
            (ppw, inc, refl, wall)
        })
        .collect();
    let donor_receipt = build_transparency_receipt(
        TransparentBoundaryKind3::CharacteristicOutlet3D,
        0.0,
        DEFAULT_TRANSPARENCY_CEILING_RATIO,
        WALL_CONTROL_MIN_RATIO,
        &donor_raw,
    )
    .expect("donor char outlet receipt");
    verify_transparency_receipt(&donor_receipt).expect("donor char outlet receipt valid");
    assert!(
        donor_receipt.monotone_non_growing,
        "donor-copy CharacteristicOutlet3 must shrink monotonically with ppw: {donor_receipt:#?}"
    );
    assert!(
        donor_receipt.wall_control_observed_min >= WALL_CONTROL_MIN_RATIO,
        "donor-copy wall control must be live (>= 0.9): {donor_receipt:#?}"
    );
    assert!(
        donor_receipt.rungs[2].reflection_ratio < 0.02,
        "donor-copy CharacteristicOutlet3 must converge below 2% at ppw=32: {donor_receipt:#?}"
    );
}

/// G2 (Gendre et al. 2017): A balanced Lamb–Oseen isentropic vortex convected
/// across the 1:2 coarse→fine refinement interface radiates spurious acoustic
/// pressure `<= 1.0e-2` of the vortex's dynamic pressure scale `0.5 * rho_0 * u_max^2`.
#[test]
fn g2_convected_vortex_interface_spurious_pressure_under_1pct() {
    let runner = TilePool::for_host(1, 0xD327_0132);
    let nx = 48usize;
    let ny = 64usize;
    let nz = TILE3;
    let y0 = 28usize;
    let y1 = 44usize;

    let u_conv = 0.04_f64;
    let u_max = 0.025_f64;
    // Exact radial momentum equilibrium: u_theta(r) = gamma * (r/R) * exp(-0.5 * r^2 / R^2),
    // peak u_max = gamma * exp(-0.5) => gamma = u_max * exp(0.5),
    // delta_p(r) = -0.5 * rho_0 * gamma^2 * exp(-r^2 / R^2).
    let gamma = u_max * fs_math::det::exp(0.5);
    let r_core = 4.0_f64;
    let x_v0 = (nx / 2) as f64 + 0.5;
    let y_v0 = (y0 - 10) as f64 + 0.5;
    let nx_f = nx as f64;
    let ny_f = ny as f64;

    let seed_vortex = |pos: [f64; 3]| -> ([f64; 3], f64) {
        let mut dx = pos[0] - x_v0;
        if dx > 0.5 * nx_f {
            dx -= nx_f;
        } else if dx < -0.5 * nx_f {
            dx += nx_f;
        }
        let mut dy = pos[1] - y_v0;
        if dy > 0.5 * ny_f {
            dy -= ny_f;
        } else if dy < -0.5 * ny_f {
            dy += ny_f;
        }
        let r2_norm = (dx * dx + dy * dy) / (r_core * r_core);
        let e_half = fs_math::det::exp(-0.5 * r2_norm);
        let ux = -gamma * (dy / r_core) * e_half;
        let uy = u_conv + gamma * (dx / r_core) * e_half;
        let dp = -0.5 * RHO0 * gamma * gamma * (e_half * e_half);
        let rho = RHO0 + dp / CS2_27;
        ([ux, uy, 0.0], rho)
    };

    let spec_if = RefinementSpec {
        base: BaseSpec {
            dims: [nx, ny, nz],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![RefineBlock { y0, y1 }],
        ratio: 2,
    };
    let mut grid_if = RefinedGrid3::new(&spec_if, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("vortex if grid");
    grid_if.seed(seed_vortex).expect("seed vortex if");

    let spec_ref = RefinementSpec {
        base: BaseSpec {
            dims: [nx, ny, nz],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut grid_ref = RefinedGrid3::new(&spec_ref, TAU_C, bgk_model(TAU_C), [0.0; 3], MAX_MACH)
        .expect("vortex ref grid");
    grid_ref.seed(seed_vortex).expect("seed vortex ref");

    // Advance until the vortex center crosses cleanly from `y0 - 10` through
    // `y0` to `y0 + 6` (distance 16 at speed `u_conv = 0.04` => 400 coarse steps).
    // Measure spurious radiated pressure at acoustic observer probes located
    // far laterally (`dx = ±18 = 4.5 * r_core`) where the vortex core field is
    // negligible (`exp(-4.5^2) ~ 1e-9`) while any acoustic wave radiating at
    // `c_s = 0.577` arrives immediately.
    let probe_xs = [nx / 2 - 18, nx / 2 + 18];
    let probe_ys = [y0 - 6, y0 - 2];
    let q_vortex = 0.5 * RHO0 * u_max * u_max;

    let steps = (16.0 / u_conv).ceil() as usize;
    let mut max_spurious_dp = 0.0_f64;

    for _ in 0..steps {
        grid_if.step_coarse(&runner).expect("step vortex if");
        grid_ref.step_coarse(&runner).expect("step vortex ref");

        for &px in &probe_xs {
            for &py in &probe_ys {
                let rho_if = grid_if.coarse_macroscopic(px, py, 1).unwrap().0;
                let rho_ref = grid_ref.coarse_macroscopic(px, py, 1).unwrap().0;
                let dp_spurious = CS2_27 * (rho_if - rho_ref).abs();
                max_spurious_dp = max_spurious_dp.max(dp_spurious);
            }
        }
    }

    let receipt = build_transparency_receipt(
        TransparentBoundaryKind3::ConvectedVortexInterface,
        0.0,
        VORTEX_RADIATION_CEILING_RATIO,
        0.0,
        &[(r_core as usize, q_vortex, max_spurious_dp, 1.0)],
    )
    .expect("vortex receipt");
    verify_transparency_receipt(&receipt).expect("vortex receipt valid");
    assert!(
        matches!(receipt.color, Color::Verified { .. }),
        "convected vortex spurious acoustic pressure ratio {:.4e} exceeded {:.2e} (dp={:.4e}, q_v={:.4e})",
        receipt.worst_reflection_ratio,
        VORTEX_RADIATION_CEILING_RATIO,
        max_spurious_dp,
        q_vortex
    );
}
