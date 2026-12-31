//! The natural frequencies of a part that is held, or hangs free, and where each of them moves it most.
//!
//! [`slice_window`] finds the modes and counts the eigenvalues below a frequency by the signs of a factorization, so it
//! passes none over. Elements of this kind only take motions away from the solid they fill, which can raise its frequencies
//! and never lower them. So the lower of the answers of two meshes is the nearer one, and how far the finer mesh lowers it
//! shows how much the mesh still matters.

use std::f64::consts::PI;

use fs_modal::{ModalError, SliceOptions, SliceReport, slice_window};

use super::solid::{Body, Material, Meshes, Model, Why, extent, why};

/// Ways in which a part that nothing holds moves without bending.
const RIGID: usize = 6;

#[derive(Debug, Clone)]
pub(super) struct Mode {
    pub(super) hertz: f64,
    /// What the coarser mesh gives.
    pub(super) coarser: f64,
    /// Where the part moves most [m], and which way.
    pub(super) at: [f64; 3],
    pub(super) way: [f64; 3],
    /// The share of the part's mass that shaking the held faces along x, y and z sets in motion in this mode.
    pub(super) shares: [f64; 3],
}

/// The number of eigenvalues above `low` and up to `high`, without finding them: after one step of the search, fs-modal
/// refuses with the number it could not find.
fn count(model: &Model, low: f64, high: f64) -> Result<usize, ModalError> {
    let one_step = SliceOptions {
        max_lanczos: 1,
        max_restarts: 1,
        ..SliceOptions::default()
    };
    let (k, m) = (&model.assembly.stiffness, &model.assembly.mass);
    match slice_window(k, m, (low, high), &one_step) {
        Ok(report) => Ok(report.expected),
        Err(ModalError::WindowUnresolved { expected, .. }) => Ok(expected),
        Err(error) => Err(error),
    }
}

/// An end of the window above `low` with at least `wanted` eigenvalues in it, and not many more, starting at `end`.
fn window_end(model: &Model, low: f64, mut end: f64, wanted: usize) -> Result<f64, ModalError> {
    let (mut few, mut many) = (low, f64::INFINITY);
    for _ in 0..100 {
        match count(model, low, end) {
            Ok(found) if found < wanted => few = end,
            Ok(found) if found <= 2 * wanted + 8 => return Ok(end),
            Ok(_) => many = end,
            // The window ends on an eigenvalue.
            Err(ModalError::Factor { .. }) => {
                end *= 1.0137;
                continue;
            }
            Err(error) => return Err(error),
        }
        end = match (many.is_finite(), few > 0.0) {
            (false, _) => 4.0 * end,
            // Eigenvalues too close together to part: the window takes all of them.
            (true, true) if many <= few * (1.0 + 1e-9) => return Ok(many),
            (true, true) => (few * many).sqrt(),
            (true, false) => many / 16.0,
        };
    }
    Err(ModalError::InvalidWindow { low, high: end })
}

/// As near below the lowest eigenvalue between `low` and `end` as six halvings come.
fn just_below(model: &Model, low: f64, end: f64) -> Result<f64, ModalError> {
    let (mut below, mut above) = (low, end);
    for _ in 0..6 {
        let middle = 0.5 * (below + above);
        match count(model, low, middle) {
            Ok(0) => below = middle,
            Ok(_) | Err(ModalError::Factor { .. }) => above = middle,
            Err(error) => return Err(error),
        }
    }
    Ok(below)
}

/// At least the `wanted` lowest modes above `low`, looking up to about `end` first.
fn modes(model: &Model, low: f64, mut end: f64, wanted: usize) -> Result<SliceReport, ModalError> {
    let (k, m) = (&model.assembly.stiffness, &model.assembly.mass);
    let mut from = low;
    for _ in 0..8 {
        match slice_window(k, m, (from, end), &SliceOptions::default()) {
            Ok(report) if report.modes.len() >= wanted => return Ok(report),
            Ok(_) => end *= 1.2,
            Err(ModalError::Factor { .. }) => end *= 1.0137,
            // The search starts from the middle of the window. The lowest modes of a part that lies on its held face crowd
            // at the upper end, as far from the middle as others above it. Then the middle moves to just below the lowest.
            Err(error @ ModalError::WindowUnresolved { .. }) => {
                let next = 2.0 * just_below(model, low, end)? - end;
                if next <= from {
                    return Err(error);
                }
                from = next;
            }
            Err(error) => return Err(error),
        }
    }
    Err(ModalError::InvalidWindow { low, high: end })
}

fn hertz(eigenvalue: f64) -> f64 {
    eigenvalue.max(0.0).sqrt() / (2.0 * PI)
}

/// The `wanted` lowest natural frequencies of `body`. `free`: nothing holds it.
pub(super) fn rings(
    body: &Body,
    material: &Material,
    free: bool,
    meshes: &Meshes,
    wanted: usize,
) -> Result<Vec<Mode>, Why> {
    const FEWER: &str =
        "ask for fewer frequencies, or export the part with a coarser or finer tolerance";
    let failed = |error: ModalError| {
        let what = format!("the search for its frequencies did not end: {error}");
        why(what, FEWER)
    };
    let (coarse, fine) = (&meshes.coarse, &meshes.fine);

    // The eigenvalue of a sound wave as long as the part, and of a bending wave in a strip as thin as this part.
    let length = extent(&body.corners);
    let sound = material.modulus / (material.density * length * length);
    let slim = 2.0 * body.volume / (body.area * length);
    let bending = slim * slim * sound;
    let rigid = if free { RIGID } else { 0 };
    let mut low = if free { 0.1 * bending } else { 0.0 };
    let mut found = None;
    for _ in 0..5 {
        let end = window_end(coarse, low, 50.0 * bending, wanted).map_err(failed)?;
        let slow = modes(coarse, low, end, wanted).map_err(failed)?;
        let end = 1.02 * slow.modes[wanted - 1].lambda;
        let report = modes(fine, low, end, wanted).map_err(failed)?;
        let below = [slow.below_low, report.below_low];
        if below == [rigid; 2] {
            found = Some((slow, report));
            break;
        }
        // Either it bends more slowly than its shape suggests, or rounding lifts the motions without bending off zero.
        low *= if below[1] > rigid { 0.1 } else { 10.0 };
    }
    let (slow, report) = found.ok_or_else(|| {
        why(
            "its slowest bending cannot be told from its motion as a whole",
            "hold it somewhere, such as `--hold z=min`",
        )
    })?;

    let modes = report.modes.iter().zip(&slow.modes).take(wanted);
    let modes = modes.map(|(mode, slow)| {
        let mut moves = vec![[0.0; 3]; fine.nodes.len()];
        for (value, dof) in mode.phi.iter().zip(&fine.assembly.free_dofs) {
            moves[dof / 3][dof % 3] = *value;
        }
        let (most, size) = farthest(&moves);
        let largest = moves[most]
            .iter()
            .fold(0.0_f64, |a, x| if x.abs() > a.abs() { *x } else { a });
        let shares = [0, 1, 2].map(|axis| {
            let part = moves.iter().zip(&fine.carries);
            let part: f64 = part.map(|(way, mass)| way[axis] * mass).sum();
            part * part / fine.assembly.total_mass_kg
        });
        Mode {
            hertz: hertz(mode.lambda),
            coarser: hertz(slow.lambda),
            at: fine.nodes[most],
            way: moves[most].map(|x| x / size.max(f64::MIN_POSITIVE).copysign(largest)),
            shares,
        }
    });
    Ok(modes.collect())
}

/// The node that moves farthest, and how far. Corners of a symmetric part move alike but for rounding: the first of them
/// stands for all.
pub(super) fn farthest(moves: &[[f64; 3]]) -> (usize, f64) {
    let mut most = (0, 0.0);
    for (node, way) in moves.iter().enumerate() {
        let far = way.iter().map(|x| x * x).sum::<f64>().sqrt();
        if far > most.1 * (1.0 + 1e-6) {
            most = (node, far);
        }
    }
    most
}

#[cfg(test)]
mod tests {
    use super::super::solid::tests::{STEEL, bar, meshes_of};
    use super::super::solid::{Shell, Side};
    use super::*;

    const END: Side = Side { axis: 0, at: 0.0 };

    fn ask(body: &Body, material: Material, held: &[Side], wanted: usize) -> Vec<Mode> {
        ask_on(60.0, body, material, held, wanted)
    }

    fn ask_on(
        points: f64,
        body: &Body,
        material: Material,
        held: &[Side],
        wanted: usize,
    ) -> Vec<Mode> {
        let meshes = meshes_of(body, &material, held, points);
        let found = rings(body, &material, held.is_empty(), &meshes, wanted);
        found.unwrap_or_else(|why| panic!("{}", why.what))
    }

    /// Without sideways strain the wave along a bar is exact in three dimensions: c / 4 L with one end held, where it
    /// moves 8 / pi^2 of the mass, and c / 2 L with both ends free. No answer of a mesh may lie below it.
    #[test]
    fn a_bar_rings_lengthwise_at_the_speed_of_sound_over_its_length() {
        let body = bar([0.03, 0.01, 0.01]);
        let sound = (200e9_f64 / 7800.0).sqrt();
        let (one_end, free) = (ask(&body, STEEL, &[END], 6), ask(&body, STEEL, &[], 5));
        for (modes, exact) in [(&one_end, sound / 0.12), (&free, sound / 0.06)] {
            let lengthwise =
                |mode: &&Mode| mode.way[0].abs() > 0.99 && (mode.hertz / exact - 1.0).abs() < 0.02;
            let mode = modes.iter().find(lengthwise);
            let mode = mode.unwrap_or_else(|| panic!("{exact}: {modes:?}"));
            let off = mode.hertz / exact - 1.0;
            assert!((-1e-9..1e-3).contains(&off), "{off}: {modes:?}");
            assert!(mode.coarser > mode.hertz, "{modes:?}");
        }
        let largest = one_end
            .iter()
            .map(|mode| mode.shares[0])
            .fold(0.0, f64::max);
        assert!((largest - 8.0 / (PI * PI)).abs() < 1e-3, "{largest}");
        // The two bendings of a square bar are the same, and move its free end across.
        let [y, z] = [&one_end[0], &one_end[1]];
        assert!((y.hertz / z.hertz - 1.0).abs() < 5e-3, "{one_end:?}");
        assert!(y.at[0] > 0.0299 && y.way[0].abs() < 0.3, "{y:?}");
    }

    /// Ten times as long as thick, held at one end: 1.8751^2 / 2 pi of c r / L^2 by Euler and Bernoulli, for a thin beam.
    /// Shear and the inertia of turning take 0.3 percent off: 815.7 Hz by products of polynomials up to the twelfth degree.
    #[test]
    fn a_slender_bar_bends_as_beam_theory_says() {
        let steel = Material {
            poisson: 0.29,
            ..STEEL
        };
        let modes = ask(&bar([0.1, 0.01, 0.01]), steel, &[END], 2);
        let radius = 0.01 / 12.0_f64.sqrt();
        let thin = 1.875_104_f64.powi(2) / (2.0 * PI) * (200e9_f64 / 7800.0).sqrt() * radius / 0.01;
        for mode in &modes {
            assert!((mode.hertz / thin - 1.0).abs() < 0.01, "{thin}: {modes:?}");
            let off = mode.hertz / 815.7 - 1.0;
            assert!((-1e-3..1e-2).contains(&off), "{off}: {modes:?}");
            // 0.6131 of the mass of a thin beam moves in its first bending.
            let across = mode.shares[1] + mode.shares[2];
            assert!(
                (across - 0.613).abs() < 0.01 && mode.shares[0] < 1e-6,
                "{mode:?}"
            );
        }
    }

    /// The same solids by another method (Rayleigh and Ritz with products of Legendre polynomials, which lie above the
    /// exact values too), worked out before this code first ran. Bending and twisting at a held end need more points than
    /// the other tests take: with 60 the twisting mode of the held bar came out 1.09 % high.
    #[test]
    fn all_modes_agree_with_a_solution_by_polynomials() {
        let steel = Material {
            poisson: 0.29,
            ..STEEL
        };
        let held = ask_on(150.0, &bar([0.03, 0.01, 0.01]), steel, &[END], 6);
        let free = ask_on(150.0, &bar([0.03, 0.01, 0.006]), steel, &[], 4);
        let polynomials = [8506.5, 8506.5, 24_257.0, 38_823.5, 38_823.5, 42_522.6];
        let hanging = [30_799.5, 42_705.6, 44_243.5, 72_306.7];
        for (modes, others) in [(&held, &polynomials[..]), (&free, &hanging[..])] {
            assert_eq!(modes.len(), others.len());
            for (mode, other) in modes.iter().zip(others) {
                let off = mode.hertz / other - 1.0;
                assert!((-2e-3..1e-2).contains(&off), "{off}: {modes:?}");
            }
        }
    }

    /// A plate that lies on its held face shears across its thickness. In the one motion that is the same everywhere the
    /// free side runs along by a quarter wave: c / 4 t with c^2 = G / density, by Rayleigh no lower than the lowest mode,
    /// but for the mesh. Many modes lie close above it, and the search from the middle of the window found none of them.
    #[test]
    fn a_plate_on_its_held_face_shears_across_its_thickness() {
        let steel = Material {
            poisson: 0.29,
            ..STEEL
        };
        let below = Side { axis: 2, at: 0.0 };
        let modes = ask_on(30.0, &bar([0.1, 0.06, 0.003]), steel, &[below], 3);
        let shear = (200e9_f64 / 2.58 / 7800.0).sqrt() / (4.0 * 0.003);
        assert_eq!(modes.len(), 3);
        assert!(
            (0.97..1.01).contains(&(modes[0].hertz / shear)),
            "{modes:?}"
        );
        assert!(modes[2].hertz < 1.05 * shear, "{modes:?}");
        for mode in &modes {
            assert!(mode.at[2] > 0.0029 && mode.way[2].abs() < 0.7, "{mode:?}");
        }
    }

    /// The same bar a thousand times as large rings a thousand times lower.
    #[test]
    fn a_larger_part_rings_lower_and_a_hollow_one_higher() {
        let small = ask(&bar([0.03, 0.01, 0.01]), STEEL, &[END], 3);
        let large = ask(&bar([30.0, 10.0, 10.0]), STEEL, &[END], 3);
        for (small, large) in small.iter().zip(&large) {
            assert!((small.hertz / large.hertz / 1000.0 - 1.0).abs() < 1e-3);
        }
        // A closed hollow in the free half takes away weight where the bar moves most.
        let mut hollow = bar([0.03, 0.01, 0.01]);
        let inner = bar([0.012, 0.006, 0.006]);
        let first = hollow.corners.len() as u32;
        let moved = |p: &[f64; 3]| [p[0] + 0.016, p[1] + 0.002, p[2] + 0.002];
        hollow.corners.extend(inner.corners.iter().map(moved));
        let facets = inner.outer.facets.iter();
        hollow.cavities.push(Shell {
            facets: facets
                .map(|facet| facet.map(|corner| corner + first))
                .collect(),
            inside: moved(&inner.outer.inside),
        });
        hollow.volume -= inner.volume;
        hollow.area += inner.area;
        hollow.outer.inside = [0.005, 0.0047, 0.0052];
        let hollow = ask(&hollow, STEEL, &[END], 3);
        assert!(hollow[0].hertz > 1.05 * small[0].hertz, "{hollow:?}");
    }
}
