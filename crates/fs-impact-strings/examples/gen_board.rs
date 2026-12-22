//! Generate the soundboard shipped with the live engine (run NATIVELY).
//!
//! It is the offline reference's own computation:
//! `steinway_d::build_resolved_with_total_loss(16, 0.03, true, ...)` ->
//! `board_geometry::BoardGeometry::prepare_reduced_with_ports`. The result is
//! written in the layout documented at `Description::board_bytes` and embedded
//! by the library with `include_bytes!`. Re-run it whenever the reference board
//! modules change; the output path must not exist.
//!
//! usage: gen_board OUT.bin [source_band_hz=2400] [spec=pod,32,16,16,8000] [mesh=16,0.03] [damping=total] [gas_record=reference] [acoustic_levels=0]
//! Each level splits the cells used for radiation loss and microphone integration into four.
//! For P1 fields use `area:M2` instead of a level to cap the area per point.
//! Append `--export DIR` for just the declared mesh, or `--geometry FILE.fsb`
//! to solve a material substitution in that mesh. A supplied FSB owns all
//! support, loss and gas records and must cover the scale's bridge points.
//! `spec` is the reference's --board-reduction. The live boards take N/2 exact low modes and the
//! POD of every key's static and 16 harmonic bridge responses from the first unprotected mode to
//! 8 kHz (`pod,N,N/2,16,8000`). Above 2 kHz they follow the complete slice about 3x more closely
//! in radiated pressure and 7-17x in bridge conductance than the pivoted
//! `N,N/2,200,400,800,1600,2300` boards did, and improve steadily with N
//! (examples/board_admittance.rs; grand_piano/BOARD_REDUCTION.md).
//! For normal impact alone, `impulse-pod,N,KEEP` allocates the remaining
//! coordinates by integrated dissipation after a unit impulse at each port.
//! This projection has no axial rows and cannot drive longitudinal waves.
//! `mesh` is DIVISIONS,RIB_NORMAL_STEP_M of `steinway_d::build_resolved*` (the board the graded
//! offline renders use: piano_geometry --divisions 16 --rib-normal-step-m 0.03), or `preset` for
//! the unrefined `steinway_d::build*(8)`.
//! `damping` is `total` (default, `frankensim-gi0p1`: `damping,total` = wood material loss from
//! pexfp.373's loss packs + two-sided baffled Rayleigh radiation in the declared gas record +
//! stated-unknown rim/support lower bound, with zero authored 0.015 on the default path),
//! `material` (pexfp.373 material-only), or `authored` (legacy comparison `damping,0.015` only).
use fs_impact_strings::refmods::{geometry, steinway_d};
use fs_impact_strings::Description;
use std::io::Write;

const LEGACY_AUTHORED_RATIO: f64 = 0.015;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DampingMode {
    Total,
    Material,
    Authored,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(out) = args.get(1) else {
        eprintln!(
            "usage: gen_board OUT.bin [source_band_hz=2400] [spec=pod,32,16,16,8000] [mesh=16,0.03] [damping=total|material|authored] [gas_record] [acoustic_levels=0]"
        );
        std::process::exit(2);
    };
    let band: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2400.0);
    let spec = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "pod,32,16,16,8000".to_owned());
    let mesh = args.get(4).map_or("16,0.03", String::as_str);
    let mode = match args.get(5).map_or("total", String::as_str) {
        "total" => DampingMode::Total,
        "material" => DampingMode::Material,
        "authored" => DampingMode::Authored,
        other => {
            eprintln!("damping must be total, material, or authored, not {other}");
            std::process::exit(2);
        }
    };
    let gas_record = args
        .get(6)
        .filter(|s| s.as_str() != "reference")
        .cloned()
        .unwrap_or_else(|| steinway_d::ENVIRONMENT_RECORD.trim().to_owned());
    use fs_impact_strings::refmods::board_geometry::AcousticRefinement;
    let levels = match args.get(7).map(String::as_str).unwrap_or("0") {
        s if s.starts_with("area:") => AcousticRefinement::MaxPointAreaM2(
            s[5..].parse().expect("expected acoustic point area in square metres"),
        ),
        s => AcousticRefinement::Uniform(s.parse().expect("expected a level or area:M2")),
    };
    let material_policy = steinway_d::LossPolicy {
        extrapolate_frequency: true,
        sugar_pine_loss_unknown: true,
    };
    let total_policy = steinway_d::TotalLossPolicy {
        material: material_policy,
        radiation_sides: 2,
        radiation_gas_record: Some(gas_record),
        support: steinway_d::SupportLossPolicy::StatedUnknownLowerBound,
    };
    let materials = steinway_d::reference_materials().expect("board materials");
    let preset = match (mesh, mode) {
        ("preset", DampingMode::Total) => {
            steinway_d::build_with_total_loss(8, true, &materials, &total_policy)
        }
        ("preset", DampingMode::Material) => {
            steinway_d::build_with_material_loss(8, true, &materials, material_policy)
        }
        ("preset", DampingMode::Authored) => steinway_d::build(8),
        (mesh, mode) => {
            let (divisions, step) = mesh
                .split_once(',')
                .expect("mesh is DIVISIONS,STEP or preset");
            let (divisions, step) = (
                divisions.parse().expect("divisions"),
                step.parse().expect("rib-normal step"),
            );
            match mode {
                DampingMode::Total => steinway_d::build_resolved_with_total_loss(
                    divisions,
                    step,
                    true,
                    &materials,
                    &total_policy,
                ),
                DampingMode::Material => steinway_d::build_resolved_with_material_loss(
                    divisions,
                    step,
                    true,
                    &materials,
                    material_policy,
                ),
                DampingMode::Authored => steinway_d::build_resolved(divisions, step, true),
            }
        }
    }
    .expect("board geometry");
    let preset = match args.get(8..).unwrap_or_default() {
        [] => preset,
        [option, dir] if option == "--export" => {
            let root = std::path::Path::new(dir);
            std::fs::create_dir(root).expect("new mesh directory");
            for (file, body) in [("board.fsb", preset.geometry), ("board.obj", preset.obj)] {
                std::fs::File::create_new(root.join(file))
                    .and_then(|mut w| w.write_all(body.as_bytes()))
                    .expect("mesh file");
            }
            return;
        }
        [option, path] if option == "--geometry" => steinway_d::Preset {
            geometry: std::fs::read_to_string(path).expect("declared board geometry"),
            obj: String::new(),
        },
        _ => {
            eprintln!("expected --export DIR or --geometry FILE.fsb");
            std::process::exit(2);
        }
    };
    let courses = geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV).expect("embedded scale");
    let start = std::time::Instant::now();
    use fs_impact_strings::{impact_basis, refmods::board_geometry::BoardGeometry};
    let (desc, receipt) = if let Some((budget, keep)) =
        impact_basis::request(&spec).expect("impact projection")
    {
        let keys: Vec<_> = courses.iter().map(|c| c.midi).collect();
        let geometry = BoardGeometry::read(&preset.geometry)
            .and_then(|g| g.with_acoustic_refinement(levels)).expect("board geometry");
        let full = geometry.prepare_source_slice(&keys, band).expect("FE source slice");
        let sub = impact_basis::project(&full, budget, keep).expect("impact subspace");
        let mesh = preset.geometry.lines().find(|s| s.starts_with("# mechanical mesh:")).unwrap_or("");
        let source = format!("{}; {mesh}; {} source modes in (0,{band}] Hz; normal impacts, third-octave dissipation POD {spec}, no axial rows",
            full.provenance, full.modes.len());
        for key in keys {
            let p = usize::from(key - 21);
            let inverse = |m: &[fs_impact_strings::refmods::linear::BoardMode]| {
                m.iter().map(|mode| mode.bridge[p].powi(2)).sum::<f64>()
            };
            println!("station {key} inverse mass [1/kg] full {:.6} projected {:.6}",
                inverse(&full.modes), inverse(&sub.modes));
        }
        (Description {
            courses: courses.clone(), board: sub.modes, surface: sub.surface,
            damping: Some(sub.damping), bridge_axial_rows: Default::default(),
            bridge_lateral_rows: Default::default(),
            board_area_m2: full.area_m2, board_mass_kg: full.mass_kg,
            board_provenance: source, exact_low_modes: sub.exact,
        }, None)
    } else {
        Description::prepare_reduction_on(&preset, courses.clone(), band, &spec, true, levels)
            .expect("reduced board with axial bridge rows")
    };
    println!(
        "prepared in {:.3} s: {} coordinates ({} exact low modes), {} surface points, {:.6} kg, {:.6} m^2",
        start.elapsed().as_secs_f64(),
        desc.board.len(),
        desc.exact_low_modes,
        desc.surface.len(),
        desc.board_mass_kg,
        desc.board_area_m2
    );
    println!("{}", desc.board_provenance);
    for (i, b) in desc.board.iter().enumerate() {
        println!(
            "coordinate {i:2}: {:10.4} Hz{}",
            b.frequency_hz,
            if i < desc.exact_low_modes {
                " (exact FE mode)"
            } else {
                " (projected-pencil Ritz)"
            }
        );
    }
    if let Some(receipt) = receipt {
        print!("{}", receipt.tsv());
        for b in receipt.band_summary(&[0.0, 200.0, 400.0, 800.0, 1600.0, band]) {
            let source = b.source_bracket_mean_ratio.map_or_else(String::new, |(lo, hi)| {
                format!(
                    "; Qiu-vs-Ono source bracket {lo:.5}-{hi:.5} ({:.3}-{:.3} x 0.015)",
                    lo / LEGACY_AUTHORED_RATIO,
                    hi / LEGACY_AUTHORED_RATIO
                )
            });
            let proxy = b.proxy_mean_ratio.map_or_else(String::new, |(lo, hi)| {
                format!("; Pinus proxy bracket {lo:.5}-{hi:.5}")
            });
            let sup_bound = b
                .mean_support_residual_bound_ratio
                .map_or_else(String::new, |rem| {
                    format!("; rim/support residual bound <= {rem:.5}")
                });
            println!(
                "band {:.0}-{:.0} Hz: {} source modes, total zeta mean {:.5} [mat {:.5} + rad {:.5} + sup {:.5}] (min {:.5}, max {:.5}) = {:.3} x legacy 0.015{source}{proxy}{sup_bound}",
                b.band_hz.0,
                b.band_hz.1,
                b.modes,
                b.mean_ratio,
                b.mean_material_ratio,
                b.mean_radiation_ratio,
                b.mean_support_ratio,
                b.min_ratio,
                b.max_ratio,
                b.mean_ratio / LEGACY_AUTHORED_RATIO
            );
        }
        for caveat in &receipt.caveats {
            println!("caveat: {caveat}");
        }
        for (i, b) in desc.board.iter().enumerate() {
            println!(
                "coordinate {i:2}: damping ratio {:.5} = {:.3} x legacy 0.015",
                b.damping_ratio,
                b.damping_ratio / LEGACY_AUTHORED_RATIO
            );
        }
    }
    let bytes = desc.board_bytes();
    // Round trip before publishing: the loader must reproduce what was written.
    let back = Description::from_board_bytes(courses, &bytes).expect("round trip");
    assert_eq!(back.board.len(), desc.board.len());
    for (a, b) in back.board.iter().zip(&desc.board) {
        assert_eq!(a.frequency_hz.to_bits(), b.frequency_hz.to_bits());
        assert_eq!(a.damping_ratio.to_bits(), b.damping_ratio.to_bits());
        assert_eq!(a.bridge, b.bridge);
    }
    assert_eq!(back.damping, desc.damping);
    assert_eq!(back.bridge_axial_rows, desc.bridge_axial_rows);
    assert_eq!(back.bridge_lateral_rows, desc.bridge_lateral_rows);
    let worst = back
        .surface
        .iter()
        .zip(&desc.surface)
        .flat_map(|(a, b)| a.mode_shape.iter().zip(&b.mode_shape))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let scale = desc
        .surface
        .iter()
        .flat_map(|p| p.mode_shape.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    println!(
        "single-precision surface shapes: max |error| {worst:.3e} against max |shape| {scale:.3e}"
    );
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .and_then(|mut f| f.write_all(&bytes))
        .unwrap_or_else(|e| {
            eprintln!("{out}: {e}");
            std::process::exit(1);
        });
    println!("wrote {} bytes to {out}", bytes.len());
}
