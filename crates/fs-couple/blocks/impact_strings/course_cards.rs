//! Steinway-D-based string and hammer parameters which actually drive mechanics.
//!
//! Chabassier & Durufle, Physical parameters for piano modeling, INRIA RT-0425
//! (2012), section 3 and Appendix A (WRAPPED, not the six-metre virtual scale):
//! https://hal.inria.fr/hal-00688679
//! Author-uploaded readable copy:
//! https://www.researchgate.net/publication/265569903_Physical_parameters_for_piano_modeling
//!
//! These are the authors' fitted MODEL parameters based on six measured strings,
//! not 88 factory measurements. Effective diameter/density homogenize windings;
//! density is not the literal density of copper. Preserve their tabulated tension
//! and precision rather than quietly forcing equal temperament. A4 is near 441 Hz.
//! A0/Bb0/B0 and C8 are absent in Appendix A: the four extensions below are
//! explicit estimates. A0's 2.01 m length is from Steinway's Model D specifications.
//! Strings per key are the published count (`strings_per_key`). Duplex lengths,
//! patch areas/thicknesses and relaxation spectrum remain estimated. Do not relabel these as measured felt coupons.
use super::geometry::Course;
use fs_material::{WoolFelt, visco::GeneralizedMaxwell};
use fs_math::det;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

const PIANO_PRESET_CARD: &str =
    include_str!("../../../../data/instruments/descriptions/piano/steinway-d-rt0425.preset.tsv");

struct PianoPresetCard {
    scalars: BTreeMap<String, f64>,
    wrapped: [[f64; 5]; 84],
}

impl PianoPresetCard {
    fn scalar(&self, key: &str) -> f64 {
        *self
            .scalars
            .get(key)
            .unwrap_or_else(|| panic!("missing piano preset scalar `{key}`"))
    }
}

fn piano_preset() -> &'static PianoPresetCard {
    static CARD: OnceLock<PianoPresetCard> = OnceLock::new();
    CARD.get_or_init(|| {
        let mut lines = PIANO_PRESET_CARD.lines();
        assert_eq!(
            lines.next(),
            Some("frankensim.instrument-preset.v1"),
            "invalid piano preset card header"
        );
        let _cols = lines.next();
        let mut scalars = BTreeMap::new();
        let mut wrapped = [[0.0_f64; 5]; 84];
        let mut seen = [false; 84];
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 7, "piano preset card row must have 7 columns");
            match cols[0] {
                "scalar" => {
                    let v: f64 = cols[2].parse().expect("valid piano scalar f64");
                    scalars.insert(cols[1].to_owned(), v);
                }
                "wrapped_string" => {
                    let midi: usize = cols[1].parse().expect("valid MIDI key");
                    let idx = midi.checked_sub(24).expect("wrapped MIDI >= 24");
                    let vals: Vec<f64> = cols[2]
                        .split(',')
                        .map(|s| s.parse::<f64>().expect("valid wrapped string f64"))
                        .collect();
                    assert_eq!(vals.len(), 5, "wrapped_string row needs 5 values");
                    wrapped[idx] = [vals[0], vals[1], vals[2], vals[3], vals[4]];
                    seen[idx] = true;
                }
                _ => {}
            }
        }
        assert!(seen.iter().all(|&s| s), "incomplete wrapped_string table");
        PianoPresetCard { scalars, wrapped }
    })
}

/// Authored uniform soundboard modal damping ratio loaded from the piano preset card.
pub fn board_modal_damping_ratio() -> f64 {
    piano_preset().scalar("board_modal_damping_ratio")
}

/// Published dimensions for this assembly. The mechanical owner accepts any
/// admissible beam and has no knowledge of the specimen or its actuator.
pub fn link_geometry() -> fs_couple::flexure_link::Geometry {
    let card = piano_preset();
    fs_couple::flexure_link::Geometry {
        length_m: card.scalar("link_length_m"),
        area_m2: card.scalar("link_area_m2"),
        inertia_m4: card.scalar("link_inertia_m4"),
        density_kg_m3: card.scalar("link_density_kg_m3"),
        young_pa: card.scalar("link_young_pa"),
        shear_pa: card.scalar("link_shear_pa"),
        shear_factor: card.scalar("link_shear_factor"),
        head_offset_m: card.scalar("link_head_offset_m"),
        jack_station_m: card.scalar("link_drive_station_m"),
        damping_ratio: card.scalar("link_damping_ratio"),
    }
}

/// Estimated velocity and material loss for the unbound demonstration wire.
pub fn unbound_wire_loss() -> Result<(GeneralizedMaxwell, f64), String> {
    let card = piano_preset();
    let spectrum = GeneralizedMaxwell::new(
        card.scalar("fallback_bending_equilibrium_pa"),
        vec![
            (card.scalar("fallback_bending_fast_pa"), card.scalar("fallback_bending_fast_s")),
            (card.scalar("fallback_bending_slow_pa"), card.scalar("fallback_bending_slow_s")),
        ],
    ).map_err(|e| e.to_string())?;
    Ok((spectrum, card.scalar("fallback_velocity_drag_per_s")))
}

/// Section 3.1, equations (2)-(4), with piano key number i = MIDI - 20.
/// K is the force coefficient [N/m^p] applied to EACH string in the source
/// model's unison contact equation (M2AN 48 (2014), equation 3.8).
pub fn hammer_parameters(midi: u8) -> Result<(f64, f64, f64), String> {
    if !(21..=108).contains(&midi) { return Err("hammer key outside A0..C8".into()); }
    let card = piano_preset();
    let i = f64::from(midi - 20);
    Ok((card.scalar("hammer_mass_intercept_kg") + card.scalar("hammer_mass_slope_kg") * i,
        card.scalar("hammer_exponent_c2") * i * i
            + card.scalar("hammer_exponent_c1") * i
            + card.scalar("hammer_exponent_c0"),
        det::pow(
            10.0,
            card.scalar("hammer_stiffness_log10_c1") * i
                + card.scalar("hammer_stiffness_log10_c0"),
        )))
}

/// Legacy conversion of the published force envelope to the EXISTING WoolFelt
/// stress law. It divided K across the unison, making each string too soft.
/// q, residual crush and Prony times are estimates; the spectrum is scaled to
/// each hammer's actual reference tangent, never the old uniform 5 MPa modulus.
pub fn hammer_material(c: &Course) -> Result<(WoolFelt, GeneralizedMaxwell), String> {
    hammer_material_with_allocation(c, false)
}

/// Source-consistent stiffness for each unison string. The published R_H
/// dissipation is not yet represented by the estimated Prony spectrum.
pub fn hammer_material_rt0425(c: &Course) -> Result<(WoolFelt, GeneralizedMaxwell), String> {
    hammer_material_with_allocation(c, true)
}

/// The source's conservative K_H law, with no estimated crush or Prony loss.
/// Pair it with `hammer_relaxation_rt0425` in the coupled contact solver.
pub fn hammer_material_rt0425_damped(c: &Course) -> Result<(WoolFelt, GeneralizedMaxwell), String> {
    c.validate()?;
    let card = piano_preset();
    let (_, p, k) = hammer_parameters(c.midi)?;
    let reference = card.scalar("felt_reference_strain");
    let max_strain = card.scalar("felt_max_strain");
    let stress = k * c.unison as f64 * det::pow(reference * c.felt_thickness_m, p) / c.felt_area_m2;
    let law = WoolFelt::new(stress, reference, p, p, 0.0, max_strain).map_err(|e| e.to_string())?;
    let elastic = GeneralizedMaxwell::new(p * stress / reference, vec![])
        .map_err(|e| e.to_string())?;
    Ok((law, elastic))
}

/// RT-0425 §3.1 equation (5), N s / m^p per string. The negative exponent
/// agrees with Appendix A: C1 2.434e5 and A4 6.470e5 in the printed table.
pub fn hammer_relaxation_rt0425(midi: u8) -> Result<f64, String> {
    let card = piano_preset();
    let (_, _, k) = hammer_parameters(midi)?;
    let i = f64::from(midi - 20);
    Ok(k * det::pow(
        10.0,
        card.scalar("hammer_relaxation_log10_c1") * i + card.scalar("hammer_relaxation_log10_c0"),
    ))
}

/// RT-0425 section 3.2 equation (6): transverse string loss rate [1/s] and
/// strain-rate coefficient [s]. The four unlisted end keys use the published
/// formula as an explicit extrapolation, just as the scale does.
pub fn string_damping_rt0425(midi: u8) -> Result<(f64, f64), String> {
    if !(21..=108).contains(&midi) { return Err("string damping key outside A0..C8".into()); }
    let card = piano_preset();
    let i = f64::from(midi - 20);
    Ok((
        (card.scalar("string_loss_slope_per_s") * i + card.scalar("string_loss_offset_per_s")).max(0.0),
        card.scalar("string_loss_strain_slope_s") * i + card.scalar("string_loss_strain_intercept_s"),
    ))
}

fn hammer_material_with_allocation(c: &Course, per_string: bool)
    -> Result<(WoolFelt, GeneralizedMaxwell), String> {
    c.validate()?;
    let card = piano_preset();
    let (_, p, k) = hammer_parameters(c.midi)?;
    let reference = card.scalar("felt_reference_strain");
    let force_coefficient = if per_string { k * c.unison as f64 } else { k };
    let stress = force_coefficient * det::pow(reference * c.felt_thickness_m, p) / c.felt_area_m2;
    let law = WoolFelt::new(
        stress,
        reference,
        p,
        p + card.scalar("felt_unload_delta_p"),
        card.scalar("felt_crush_fraction"),
        card.scalar("felt_max_strain"),
    )
    .map_err(|e| e.to_string())?;
    let tangent = p * stress / reference;
    let prony = GeneralizedMaxwell::new(
        card.scalar("prony_e_inf_share") * tangent,
        vec![
            (card.scalar("prony_term0_share") * tangent, card.scalar("prony_term0_tau_s")),
            (card.scalar("prony_term1_share") * tangent, card.scalar("prony_term1_tau_s")),
        ],
    )
    .map_err(|e| e.to_string())?;
    Ok((law, prony))
}

/// Strings struck by one key of the nine-foot grand: 8 single (A0-E1), 5 double
/// (F1-A1) and 75 triple, 243 in all; the wound notes B-flat 1 to E2 are triples.
/// Total: J. Barron, "Piano: The Making of a Steinway Concert Grand" (2006).
/// The triple at C2: Chabassier, Chaigne & Joly, INRIA RR-8181 (2012), Fig. 11.
fn strings_per_key(midi: u8) -> usize {
    match midi {
        ..=28 => 1,
        29..=33 => 2,
        _ => 3,
    }
}

pub fn courses() -> Result<Vec<Course>, String> {
    let card = piano_preset();
    let e_pa = card.scalar("wire_young_modulus_pa");
    let a4_hz = card.scalar("a4_reference_hz");
    let a0_len = card.scalar("a0_length_m");
    let a0_step = card.scalar("a0_length_step_m");
    let bass_d = card.scalar("bass_ext_diameter_m");
    let bass_t = card.scalar("bass_ext_tension_n");
    let c8_base_len = card.scalar("c8_base_length_m");
    let c8_d = card.scalar("c8_diameter_m");
    let steel_rho = card.scalar("steel_density_kg_m3");
    let end_strike_frac = card.scalar("end_strike_fraction");
    let felt_a0 = card.scalar("felt_thickness_a0_m");
    let felt_span = card.scalar("felt_thickness_span_m");
    let felt_area = card.scalar("felt_area_m2");
    let duplex_div = card.scalar("duplex_length_divisor");
    let detune_cents = card.scalar("detune_cents");

    let mut result = Vec::with_capacity(88);
    for midi in 21..=108 {
        let (length, d_mm, rho, tension, strike) = if (24..=107).contains(&midi) {
            let [l, d, rho, t, x] = card.wrapped[usize::from(midi - 24)];
            (l, d, rho, t, x)
        } else {
            // Four explicitly ESTIMATED end extensions. Bass: preserve C1's
            // effective core and tension, solve wrapping mass at the desired f1.
            // Treble: continue diameter/length, solve tension with EI held fixed.
            let f = a4_hz * det::pow(2.0, (f64::from(midi) - 69.0) / 12.0);
            let (l, d): (f64, f64) = if midi < 24 {
                (a0_len - a0_step * f64::from(midi - 21), bass_d)
            } else { (c8_base_len / det::pow(2.0, 1.0 / 12.0), c8_d) };
            let a = PI * d * d / 4.0;
            let ei = e_pa * PI * d.powi(4) / 64.0;
            let wave = PI / l;
            let (rho, tension) = if midi < 24 {
                ((bass_t * wave * wave + ei * wave.powi(4)) / (TAU * f).powi(2) / a, bass_t)
            } else {
                (steel_rho, (TAU * f).powi(2) * steel_rho * a / (wave * wave) - ei * wave * wave)
            };
            (l, d * 1000.0, rho, tension, end_strike_frac * l)
        };
        let d = 0.001 * d_mm;
        let fraction = f64::from(midi - 21) / 87.0;
        let c = Course {
            midi, unison: strings_per_key(midi),
            length_m: length, linear_density_kg_m: rho * PI * d * d / 4.0,
            tension_n: tension, flexural_rigidity_nm2: e_pa * PI * d.powi(4) / 64.0,
            bonded_section: None,
            strike_fraction: strike / length, hammer_mass_kg: hammer_parameters(midi)?.0,
            felt_thickness_m: felt_a0 - felt_span * fraction, felt_area_m2: felt_area,
            duplex_length_m: if midi <= 40 { 0.0 } else { length / duplex_div },
            detune_cents, string_cents: None, string_rigidity: None,
        };
        c.validate()?;
        result.push(c);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_material::Uniaxial;
    #[test]
    fn published_string_loss_rates_match_report_and_name_end_extrapolation() {
        let c1 = string_damping_rt0425(24).unwrap();
        let a4 = string_damping_rt0425(69).unwrap();
        let b7 = string_damping_rt0425(107).unwrap();
        assert!((c1.0 - 0.005).abs() < 1e-14);
        assert!((a4.0 - 0.230).abs() < 1e-14);
        assert!((b7.0 - 0.420).abs() < 1e-14);
        assert!((c1.1 - 1.6386e-9).abs() < 1e-20);
        assert!((a4.1 - 2.8896e-9).abs() < 1e-20);
        assert!((b7.1 - 3.9460e-9).abs() < 1e-20);
        assert_eq!(string_damping_rt0425(21).unwrap().0, 0.0);
        assert!(string_damping_rt0425(20).is_err());
        assert!(string_damping_rt0425(109).is_err());
    }
    #[test]
    fn the_nine_foot_grand_carries_its_published_243_strings() {
        let s = courses().unwrap();
        assert_eq!(s.iter().map(|c| c.unison).sum::<usize>(), 243);
        for (count, keys) in [(1, 21..=28), (2, 29..=33), (3, 34..=108)] {
            assert!(s.iter().filter(|c| keys.contains(&c.midi)).all(|c| c.unison == count));
        }
        // Not an input: the frame's total load, published as about 20 tonnes.
        let tonnes = s.iter().map(|c| c.tension_n * c.unison as f64).sum::<f64>() / 9806.65;
        assert!((18.0..=21.0).contains(&tonnes), "{tonnes} t");
    }
    #[test]
    fn published_scale_break_and_tensions_are_not_smoothed_or_retuned() {
        let s = courses().unwrap();
        assert_eq!(s.len(), 88);
        assert_eq!(s[3].length_m, 2.007);
        assert_eq!(s[3].tension_n, 1722.0);
        assert_eq!(s[19].length_m, 1.378); // E2: wrapped bass
        assert_eq!(s[20].length_m, 1.837); // F2: long plain-string bridge
        assert_eq!(s[48].length_m, 0.404);
        assert_eq!(s[48].tension_n, 701.0);
        assert_eq!(s[86].length_m, 0.052);
        assert!((s[48].partial_hz(1, 701.0) - 441.0).abs() < 2.0);
        for c in &s {
            let nominal = 441.0 * 2.0f64.powf((f64::from(c.midi) - 69.0) / 12.0);
            // The source rounds millimetric lengths, especially in the treble.
            assert!((c.partial_hz(1, c.tension_n) / nominal - 1.0).abs() < 0.025);
        }
        assert_eq!(super::super::geometry::read_scale(&super::super::geometry::write_scale(&s)).unwrap(), s);
    }
    #[test]
    fn per_key_stress_reconstructs_total_hammer_force_without_unison_multiplication() {
        for c in courses().unwrap() {
            let (law, prony) = hammer_material(&c).unwrap();
            let (mass, p, k) = hammer_parameters(c.midi).unwrap();
            assert_eq!(mass, c.hammer_mass_kg);
            for strain in [0.01, 0.08, 0.2, 0.4] {
                let per_string = c.felt_area_m2 / c.unison as f64
                    * law.stress(strain, &law.initial_state());
                let force = k * (strain * c.felt_thickness_m).powf(p);
                assert!((per_string * c.unison as f64 / force - 1.0).abs() < 1e-10);
            }
            let instant = prony.e_inf + prony.terms.iter().map(|t| t.0).sum::<f64>();
            assert!((instant / law.tangent(0.2, &law.initial_state()) - 1.0).abs() < 1e-10);
        }
        assert!(hammer_parameters(20).is_err());
        assert!(hammer_parameters(109).is_err());
    }
    #[test]
    fn published_hammer_stiffness_applies_to_each_unison_string() {
        for c in courses().unwrap() {
            let (law, _) = hammer_material_rt0425(&c).unwrap();
            let (_, p, k) = hammer_parameters(c.midi).unwrap();
            for strain in [0.01, 0.08, 0.2, 0.4] {
                let force = c.felt_area_m2 / c.unison as f64
                    * law.stress(strain, &law.initial_state());
                let expected = k * (strain * c.felt_thickness_m).powf(p);
                assert!((force / expected - 1.0).abs() < 1e-10, "key {}", c.midi);
            }
        }
    }
    #[test]
    fn published_hammer_polynomials_match_table_examples() {
        let (m, p, k) = hammer_parameters(24).unwrap();
        assert!((m * 1000.0 - 10.95).abs() < 0.005);
        assert!((p - 2.310).abs() < 0.0005);
        assert!((k / 7.160e7 - 1.0).abs() < 1e-4);
        let (m, p, k) = hammer_parameters(69).unwrap();
        assert!((m * 1000.0 - 8.14).abs() < 0.005);
        assert!((p - 2.543).abs() < 0.0005);
        assert!((k / 1.755e10 - 1.0).abs() < 1e-4);
    }
    #[test]
    fn published_relaxation_and_conservative_law_match_appendix_a() {
        for (midi, expected) in [(24, 2.434e5), (69, 6.470e5), (107, 1.477e6)] {
            let r = hammer_relaxation_rt0425(midi).unwrap();
            assert!((r / expected - 1.0).abs() < 5e-4, "key {midi}: {r}");
            let c = courses().unwrap()[usize::from(midi - 21)];
            let (law, prony) = hammer_material_rt0425_damped(&c).unwrap();
            assert_eq!(law.crush_fraction, 0.0);
            assert_eq!(law.q, law.p);
            assert!(prony.terms.is_empty());
        }
    }
}
