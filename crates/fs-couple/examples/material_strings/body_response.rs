//! Read-only harmonic response of the same source-bound shell image.
//! Structural output retains a unit peak force. Loaded output also admits
//! coherent physical bridge loads; WAV rendering continues through the
//! complete string/body/cavity/bow owner.
use super::{Result, input, poll};
use fs_couple::shear_shell::coating::harmonic::{
    ShellCoatingHarmonicOptions, ShellCoatingHarmonicResponse,
};
use fs_couple::shear_shell::{MaterialShellImage, assembly::MaterialShellAssemblyImage};
use fs_math::c64::C64;
use std::{ffi::OsString, fmt::Write as _, fs::OpenOptions, io::Write as _, path::{Path, PathBuf}};

#[path = "body_response/loaded.rs"]
mod loaded;
#[path = "body_response/strain.rs"]
mod strain;

/// Harmonic loading in original bridge declaration order.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Excitation {
    /// One original bridge, normalized to a 1 N real peak force.
    Unit(usize),
    /// Every separately normalized unit-force column.
    All,
    /// Authored (bridge, peak force in newtons) records, with exp(-i omega t).
    /// Ordered duplicates remain independent coherent loads until source binding.
    Coherent(Vec<(usize, C64)>),
}

const MAX_COHERENT_FORCE_RECORDS: usize = 64;

pub(super) struct Options {
    analysis_only: bool,
    loaded: bool,
    output: PathBuf,
    minimum_hz: f64,
    maximum_hz: f64,
    points: usize,
    /// Unit transfer, complete transfer matrix, or a physical coherent drive.
    excitation: Excitation,
    /// Explicit additional resource allowance for a prepared local observer.
    strain: Option<strain::Options>,
}

impl Options {
    pub(super) fn extract(args: &[OsString]) -> Result<(Vec<OsString>, Option<Self>)> {
        let mut retained = args.iter().take(2).cloned().collect::<Vec<_>>();
        let mut selected = None;
        let mut strain = None;
        let mut forces = Vec::new();
        let number = |value: &OsString| -> Result<f64> {
            Ok(value
                .to_str()
                .ok_or("body-response numbers must be UTF-8")?
                .parse()?)
        };
        let mut index = 2;
        while index < args.len() {
            if args[index] == "--body-response-force" {
                if forces.len() == MAX_COHERENT_FORCE_RECORDS {
                    return Err("coherent body response admits at most 64 force records".into());
                }
                let values = args.get(index + 1..index + 4)
                    .ok_or("--body-response-force needs BRIDGE_INDEX REAL_N IMAG_N")?;
                let bridge = values[0].to_str().ok_or("invalid body-response force bridge")?
                    .parse::<usize>()?;
                let force = C64::new(number(&values[1])?, number(&values[2])?);
                if bridge >= 8 || !force.re.is_finite() || !force.im.is_finite() {
                    return Err("body-response force needs a bridge index in 0..8 and finite real/imaginary peak newtons".into());
                }
                forces.push((bridge, force));
                index += 4;
                continue;
            }
            if args[index] == "--body-response-strain" {
                if strain.is_some() {
                    return Err("select --body-response-strain only once".into());
                }
                let values = args.get(index + 1..index + 3)
                    .ok_or("--body-response-strain needs MAX_BYTES MAX_WORK")?;
                strain = Some(strain::Options::parse(values)?);
                index += 3;
                continue;
            }
            if args[index] != "--body-response"
                && args[index] != "--body-response-only"
                && args[index] != "--loaded-body-response"
                && args[index] != "--loaded-body-response-only"
            {
                retained.push(args[index].clone());
                index += 1;
                continue;
            }
            if selected.is_some() {
                return Err("select exactly one structural or loaded body-response option".into());
            }
            let values = args
                .get(index + 1..index + 6)
                .ok_or("body-response needs NEW.tsv MIN_HZ MAX_HZ POINTS BRIDGE_INDEX|all|coherent")?;
            let minimum_hz = number(&values[1])?;
            let maximum_hz = number(&values[2])?;
            let points: usize = values[3]
                .to_str()
                .ok_or("invalid body-response point count")?
                .parse()?;
            let loaded = args[index] == "--loaded-body-response"
                || args[index] == "--loaded-body-response-only";
            let excitation = if values[4] == "all" || values[4] == "coherent" {
                if !loaded {
                    return Err("bridge selections 'all' and 'coherent' require a loaded body-response command".into());
                }
                if values[4] == "all" { Excitation::All }
                else { Excitation::Coherent(Vec::new()) }
            } else {
                Excitation::Unit(values[4].to_str().ok_or("invalid body-response bridge index")?.parse::<usize>()?)
            };
            if !minimum_hz.is_finite()
                || !maximum_hz.is_finite()
                || minimum_hz <= 0.0
                || maximum_hz <= minimum_hz
                || !(2..=1024).contains(&points)
                || matches!(&excitation, Excitation::Unit(bridge) if *bridge >= 8)
            {
                return Err("body-response requires finite 0 < MIN_HZ < MAX_HZ, 2..=1024 points and a bridge index in 0..8 (or 'all'/'coherent' for a loaded response)".into());
            }
            selected = Some(Self {
                analysis_only: args[index] == "--body-response-only"
                    || args[index] == "--loaded-body-response-only",
                loaded,
                output: PathBuf::from(&values[0]),
                minimum_hz,
                maximum_hz,
                points,
                excitation,
                strain: None,
            });
            index += 6;
        }
        if let Some(strain) = strain {
            selected.as_mut().ok_or("--body-response-strain requires a body-response command")?
                .strain = Some(strain);
        }
        match selected.as_mut().map(|option| &mut option.excitation) {
            Some(Excitation::Coherent(records)) if !forces.is_empty() => *records = forces,
            Some(Excitation::Coherent(_)) => {
                return Err("coherent body response requires at least one --body-response-force record".into());
            }
            _ if !forces.is_empty() => {
                return Err("--body-response-force requires a loaded body-response command with selector 'coherent'".into());
            }
            _ => {}
        }
        Ok((retained, selected))
    }

    pub(super) const fn analysis_only(&self) -> bool {
        self.analysis_only
    }
    pub(super) fn output_path(&self) -> &Path {
        &self.output
    }
    pub(super) const fn loaded(&self) -> bool {
        self.loaded
    }

    fn frequency_hz(&self, point: usize) -> f64 {
        if point == 0 {
            self.minimum_hz
        } else if point + 1 == self.points {
            self.maximum_hz
        } else {
            let lo = fs_math::det::ln(self.minimum_hz);
            let span = fs_math::det::ln(self.maximum_hz) - lo;
            fs_math::det::exp(lo + span * point as f64 / (self.points - 1) as f64)
        }
    }

    /// Finish every source-band and solve check before creating a new report.
    pub(super) fn write(
        &self,
        shell: Option<&MaterialShellImage>,
        assembly: Option<&MaterialShellAssemblyImage>,
        gate: &fs_exec::CancelGate,
    ) -> Result<()> {
        if self.loaded {
            return Err("loaded body-response requires the actual coupled performer".into());
        }
        let bridge = match &self.excitation {
            Excitation::Unit(bridge) => *bridge,
            _ => return Err("the unloaded structural response requires one unit-force bridge".into()),
        };
        let (ports, memory) = if let Some(image) = shell {
            (image.force_ports(), image.coating_relaxation())
        } else if let Some(image) = assembly {
            (image.force_ports(), image.coating_relaxation())
        } else {
            return Err("body-response requires a curved shell or assembled shell body".into());
        };
        let force: Vec<_> = ports
            .get(bridge)
            .ok_or("body-response bridge index is absent from this body")?
            .iter()
            .map(|&value| C64::from_re(value))
            .collect();
        let films = memory.map_or(0, |image| image.films().len());
        let mut strain = self.strain.map(|options| options.prepare(shell, assembly, self.points, gate))
            .transpose()?;
        let strain_columns = strain.as_ref().map(|observer| strain::additional_columns(observer.film_count()))
            .transpose()?.unwrap_or(0);
        let columns = (2 * ports.len() + films + 12).checked_add(strain_columns)
            .ok_or("body-response column count overflow")?;
        let bytes = self
            .points
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(32))
            .and_then(|n| n.checked_add(films.checked_mul(256)?));
        if bytes.is_none_or(|bytes| bytes > 8 * 1_048_576) {
            return Err("body-response exceeds 8 MiB; reduce its point count".into());
        }
        let budget = ShellCoatingHarmonicOptions {
            maximum_work: input::MAX_WORK as usize / self.points,
            solve_relative_tolerance: 1e-10,
        };
        let response = |omega| -> Result<ShellCoatingHarmonicResponse> {
            Ok(if let Some(image) = shell {
                image.coating_harmonic_response(omega, &force, budget, gate)?
            } else {
                assembly
                    .expect("checked shell image")
                    .coating_harmonic_response(omega, &force, budget, gate)?
            })
        };
        let mut text = String::new();
        writeln!(text, "# frankensim-body-response-v{}", if strain.is_some() { 2 } else { 1 })?;
        writeln!(text, "# scope: unloaded structural body\n# excluded: strings, bow/contact, cavity pressure feedback, exterior radiation reaction and configured microphone filters")?;
        writeln!(
            text,
            "# peak phasors: exp(-i omega t); linear transfer normalized to a 1 N peak force at bridge {}\n# amplitude range: {}\n# film law: exact source response at each admitted frequency; wood/glue: fixed reduced viscosity",
            bridge, if strain.is_some() { "see optional local coating bounds; no continuum or nonlinear amplitude certificate" }
                else { "no per-element strain certificate" }
        )?;
        writeln!(
            text,
            "# modes: {}; total work allowance: {}; source support checked at every frequency",
            force.len(),
            input::MAX_WORK
        )?;
        if let Some(memory) = memory {
            let band = memory.source_band_rad_s();
            writeln!(
                text,
                "# source-fit band Hz: {} {}",
                band.0 / core::f64::consts::TAU,
                band.1 / core::f64::consts::TAU
            )?;
            for (index, film) in memory.films().iter().enumerate() {
                let input = film.source().input();
                writeln!(
                    text,
                    "# film {index}: region={} source={} thickness_m={}",
                    input.region,
                    input.material.source().identity(),
                    input.thickness_m
                )?;
            }
        }
        if let Some(observer) = &strain {
            strain::metadata(&mut text, observer, strain::Units::PerNewton)?;
        }
        if text.len() > 8 * 1_048_576 {
            return Err("body-response source metadata exceeds 8 MiB".into());
        }
        write!(text, "frequency_hz")?;
        for port in 0..ports.len() {
            write!(
                text,
                "\tbridge{port}_mobility_re_m_s_per_N\tbridge{port}_mobility_im_m_s_per_N"
            )?;
        }
        write!(
            text,
            "\texterior_volume_re_m3_s_per_N\texterior_volume_im_m3_s_per_N\tcavity_volume_re_m3_s_per_N\tcavity_volume_im_m3_s_per_N\texternal_power_W_per_N2\twood_glue_loss_W_per_N2\tinterface_loss_W_per_N2"
        )?;
        for film in 0..films {
            write!(text, "\tfilm{film}_loss_W_per_N2")?;
        }
        write!(
            text,
            "\ttotal_loss_W_per_N2\tpower_residual_W_per_N2\tsolve_relative_residual"
        )?;
        if let Some(observer) = &strain { strain::header(&mut text, observer.film_count(), strain::Units::PerNewton)?; }
        writeln!(text)?;
        for point in 0..self.points {
            poll(gate)?;
            let frequency = self.frequency_hz(point);
            let value = response(core::f64::consts::TAU * frequency)?;
            let strain_report = strain.as_mut().map(|observer| {
                observer.evaluate(&value.displacement_m_sqrt_kg, gate)
            }).transpose()?;
            write!(text, "{frequency:.17e}")?;
            for port in &value.force_port_velocity_m_s {
                write!(text, "\t{:.17e}\t{:.17e}", port.re, port.im)?;
            }
            for volume in [
                value.exterior_volume_velocity_m3_s,
                value.cavity_volume_velocity_m3_s,
            ] {
                write!(text, "\t{:.17e}\t{:.17e}", volume.re, volume.im)?;
            }
            write!(
                text,
                "\t{:.17e}\t{:.17e}\t{:.17e}",
                value.external_power_w,
                value.background_dissipation_w,
                value.interface_dissipation_w
            )?;
            for loss in &value.film_dissipation_w {
                write!(text, "\t{loss:.17e}")?;
            }
            write!(
                text,
                "\t{:.17e}\t{:.17e}\t{:.17e}",
                value.total_dissipation_w(),
                value.power_residual_w,
                value.solve_relative_residual
            )?;
            if let Some(report) = &strain_report { strain::row(&mut text, report)?; }
            writeln!(text)?;
            if text.len() > 8 * 1_048_576 {
                return Err("body-response exceeds 8 MiB; reduce its point count".into());
            }
        }
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&self.output)?
            .write_all(text.as_bytes())?;
        eprintln!(
            "body_response={:?}; frequencies={}; drive_bridge={}; normalization_peak_force_N=1; scope=linear_unloaded_structural_response",
            self.output, self.points, bridge
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn response_only_needs_no_wav_and_preserves_source_options() {
        let args = words(&[
            "renderer",
            "performance",
            "--body-response-only",
            "response.tsv",
            "100",
            "2000",
            "32",
            "0",
            "--body-profile",
            "body.profile",
            "--self-contained",
        ]);
        let (retained, option) = Options::extract(&args).unwrap();
        let option = option.unwrap();
        assert!(option.analysis_only());
        assert_eq!(option.excitation, Excitation::Unit(0));
        assert_eq!(
            retained,
            words(&[
                "renderer",
                "performance",
                "--body-profile",
                "body.profile",
                "--self-contained"
            ])
        );
        let args = words(&[
            "renderer",
            "performance",
            "render.wav",
            "--body-response",
            "response.tsv",
            "100",
            "2000",
            "32",
            "0",
        ]);
        let (retained, option) = Options::extract(&args).unwrap();
        assert!(!option.unwrap().analysis_only());
        assert_eq!(retained, words(&["renderer", "performance", "render.wav"]));
        let args = words(&[
            "renderer",
            "performance",
            "render.wav",
            "--loaded-body-response",
            "loaded.tsv",
            "100",
            "2000",
            "32",
            "0",
        ]);
        let (retained, option) = Options::extract(&args).unwrap();
        assert!(option.as_ref().unwrap().loaded());
        assert!(!option.unwrap().analysis_only());
        assert_eq!(retained, words(&["renderer", "performance", "render.wav"]));
        let args = words(&[
            "renderer", "performance", "--loaded-body-response-only",
            "loaded.tsv", "101", "2000", "32", "0",
            "--body-profile", "body.profile", "--self-contained",
        ]);
        let (retained, option) = Options::extract(&args).unwrap();
        let option = option.unwrap();
        assert!(option.loaded() && option.analysis_only());
        assert_eq!(retained, words(&[
            "renderer", "performance", "--body-profile", "body.profile", "--self-contained",
        ]));
    }

    #[test]
    fn response_modes_are_exclusive_and_require_complete_arguments() {
        let first = [
            "renderer",
            "performance",
            "--body-response-only",
            "response.tsv",
            "100",
            "2000",
            "32",
            "0",
        ];
        let mut repeated = words(&first);
        repeated.extend(words(&[
            "--body-response",
            "other.tsv",
            "100",
            "2000",
            "32",
            "0",
        ]));
        assert!(Options::extract(&repeated).is_err());
        repeated.truncate(first.len());
        repeated.extend(words(&[
            "--loaded-body-response-only", "other.tsv", "101", "2000", "32", "0",
        ]));
        assert!(Options::extract(&repeated).is_err());
        assert!(Options::extract(&words(&first[..7])).is_err());
    }

    #[test]
    fn all_bridges_selects_a_loaded_matrix_without_changing_source_arguments() {
        for command in ["--loaded-body-response", "--loaded-body-response-only"] {
            let args = words(&[
                "renderer", "performance", command, "matrix.tsv", "101", "2000", "32", "all",
                "--body-profile", "body.profile",
            ]);
            let (retained, option) = Options::extract(&args).unwrap();
            let option = option.unwrap();
            assert!(option.loaded());
            assert_eq!(option.excitation, Excitation::All);
            assert_eq!(retained, words(&["renderer", "performance", "--body-profile", "body.profile"]));
        }
        for command in ["--body-response", "--body-response-only"] {
            assert!(Options::extract(&words(&[
                "renderer", "performance", command, "matrix.tsv", "101", "2000", "32", "all",
            ])).is_err());
        }
        for bridge in ["-1", "8", "ALL", "0,1", ""] {
            assert!(Options::extract(&words(&[
                "renderer", "performance", "--loaded-body-response-only", "matrix.tsv",
                "101", "2000", "32", bridge,
            ])).is_err());
        }
    }

    #[test]
    fn strain_observer_budgets_attach_to_either_response_in_either_option_order() {
        for command in ["--body-response-only", "--loaded-body-response-only"] {
            for before in [false, true] {
                let mut args = words(&["renderer", "performance"]);
                let response = words(&[command, "new.tsv", "101", "2000", "8", "0"]);
                let strain = words(&["--body-response-strain", "1048576", "100000000"]);
                if before { args.extend(strain); args.extend(response); }
                else { args.extend(response); args.extend(strain); }
                args.extend(words(&["--body-profile", "body.profile"]));
                let (retained, selected) = Options::extract(&args).unwrap();
                assert_eq!(selected.unwrap().strain, Some(strain::Options {
                    maximum_bytes: 1_048_576, maximum_work: 100_000_000,
                }));
                assert_eq!(retained, words(&["renderer", "performance", "--body-profile", "body.profile"]));
            }
        }
    }

    #[test]
    fn strain_observation_requires_one_response_and_explicit_positive_resources() {
        assert!(Options::extract(&words(&[
            "renderer", "performance", "--body-response-strain", "1024", "1000",
        ])).is_err());
        for values in [vec![], vec!["1024"], vec!["0", "1000"], vec!["1024", "0"],
            vec!["-1", "1000"], vec!["1.5", "1000"], vec!["1024", "NaN"],
            vec!["184467440737095516160", "1000"]] {
            let mut args = words(&[
                "renderer", "performance", "--loaded-body-response-only", "new.tsv",
                "101", "2000", "8", "all", "--body-response-strain",
            ]);
            args.extend(words(&values));
            assert!(Options::extract(&args).is_err(), "{values:?}");
        }
        assert!(Options::extract(&words(&[
            "renderer", "performance", "--loaded-body-response-only", "new.tsv", "101", "2000", "8", "all",
            "--body-response-strain", "1024", "1000", "--body-response-strain", "1024", "1000",
        ])).is_err());
    }


    #[test]
    fn coherent_forces_preserve_authored_order_phase_and_source_options() {
        for command in ["--loaded-body-response", "--loaded-body-response-only"] {
            for before in [false, true] {
                let mut args = words(&["renderer", "performance"]);
                let response = words(&[command, "coherent.tsv", "101", "2000", "32", "coherent"]);
                let forces = words(&[
                    "--body-response-force", "2", "0.5", "-0.25",
                    "--body-response-force", "0", "-1", "0",
                    "--body-response-force", "2", "0", "0.75",
                ]);
                if before { args.extend(forces); args.extend(response); }
                else { args.extend(response); args.extend(forces); }
                args.extend(words(&[
                    "--body-response-strain", "1048576", "100000000",
                    "--body-profile", "body.profile",
                ]));
                let (retained, selected) = Options::extract(&args).unwrap();
                let selected = selected.unwrap();
                assert!(selected.loaded());
                assert_eq!(selected.analysis_only(), command.ends_with("-only"));
                assert_eq!(selected.excitation, Excitation::Coherent(vec![
                    (2, C64::new(0.5, -0.25)),
                    (0, C64::new(-1.0, 0.0)),
                    (2, C64::new(0.0, 0.75)),
                ]));
                assert_eq!(selected.strain, Some(strain::Options {
                    maximum_bytes: 1_048_576, maximum_work: 100_000_000,
                }));
                assert_eq!(retained, words(&[
                    "renderer", "performance", "--body-profile", "body.profile",
                ]));
            }
        }
    }

    #[test]
    fn coherent_records_require_the_explicit_loaded_selector() {
        let force = ["--body-response-force", "0", "1", "0"];
        let mut args = words(&["renderer", "performance"]);
        args.extend(words(&force));
        assert!(Options::extract(&args).is_err());
        for command in ["--body-response", "--body-response-only",
            "--loaded-body-response", "--loaded-body-response-only"] {
            for selector in ["0", "all", "coherent"] {
                if command.starts_with("--loaded-") && selector == "coherent" { continue; }
                let mut args = words(&[
                    "renderer", "performance", command, "new.tsv", "101", "2000", "8", selector,
                ]);
                args.extend(words(&force));
                assert!(Options::extract(&args).is_err(), "{command} {selector}");
            }
        }
        for command in ["--loaded-body-response", "--loaded-body-response-only"] {
            assert!(Options::extract(&words(&[
                "renderer", "performance", command, "new.tsv", "101", "2000", "8", "coherent",
            ])).is_err());
        }
    }

    #[test]
    fn coherent_force_rows_are_complete_finite_and_bounded_before_source_binding() {
        let first = [
            "renderer", "performance", "--loaded-body-response-only", "new.tsv",
            "101", "2000", "8", "coherent",
        ];
        for values in [vec![], vec!["0"], vec!["0", "1"],
            vec!["-1", "1", "0"], vec!["8", "1", "0"],
            vec!["0", "NaN", "0"], vec!["0", "inf", "0"], vec!["0", "-inf", "0"],
            vec!["0", "1", "NaN"], vec!["0", "1", "inf"], vec!["0", "1", "-inf"]] {
            let mut args = words(&first);
            args.push(OsString::from("--body-response-force"));
            args.extend(words(&values));
            assert!(Options::extract(&args).is_err(), "{values:?}");
        }
        let mut args = words(&first);
        for _ in 0..MAX_COHERENT_FORCE_RECORDS {
            args.extend(words(&["--body-response-force", "7", "0", "0"]));
        }
        let (_, selected) = Options::extract(&args).unwrap();
        let Excitation::Coherent(records) = selected.unwrap().excitation else { panic!("coherent") };
        assert_eq!(records, vec![(7, C64::ZERO); MAX_COHERENT_FORCE_RECORDS]);
        // Source binding owns actual bridge existence and coherent summation.
        // Explicit zero loads remain valid for cancellation/zero-response cases.
        args.extend(words(&["--body-response-force", "0", "1", "0"]));
        assert!(Options::extract(&args).is_err());
    }
}
