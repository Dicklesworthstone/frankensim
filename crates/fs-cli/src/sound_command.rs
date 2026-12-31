//! `frankensim sound <recording.wav>`: standard sound-quality metrics of a recording (bead
//! `frankensim-rwpsv`).
//!
//! [`fs_psycho::wav::read_wav`] reads the file. A WAVE file holds fractions of full scale, not
//! pressures, so one of two calibrations is required: `--pa-per-full-scale <Pa>`, the pressure a
//! full-scale sample stands for, or `--level <dB>`, the unweighted equivalent level of the whole
//! channel re 20 µPa. The pressures then go to fs-psycho: ISO 532-1 stationary and time-varying
//! loudness, DIN 45692 sharpness, Daniel-Weber roughness, fluctuation strength, and the ECMA-74
//! tone-to-noise and prominence ratios with the tones they find. A metric that cannot be computed
//! for this recording says why, and the others are still given.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::Path;

use fs_math::det;
use fs_psycho::fluctuation::{FS_FRAME, fluctuation_strength_frame};
use fs_psycho::roughness::{DW_BLOCK, roughness_dw_block};
use fs_psycho::signal::{loudness_stationary_from_pcm, loudness_time_varying, phon_from_sone};
use fs_psycho::tonality::{Tonality, prominence_ratio_ecma, tone_to_noise_ecma};
use fs_psycho::wav::{MAX_WAV_BYTES, read_wav};
use fs_psycho::{AIR_REFERENCE_PRESSURE_PA, SoundField, sharpness_din, spl_from_pressure_rms};

use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.sound.v1";
pub(crate) const USAGE: &str = "frankensim sound <recording.wav> (--level <dB> | \
                                --pa-per-full-scale <Pa>) [--channel <n>] [--field free|diffuse] \
                                [--ledger <ledger.db>]";
/// The longest recording measured, s. Time-varying loudness keeps 240 values for each 0.5 ms
/// frame, about half a gigabyte for two minutes.
const MAX_SECONDS: f64 = 120.0;
/// Seconds left out at the start of stationary loudness, while the third-octave filters settle,
/// when the recording is longer than [`SKIP_AFTER_S`]: the value of fs-psycho's comparison with
/// the ISO 532-1 reference program.
const SKIP_S: f64 = 0.5;
const SKIP_AFTER_S: f64 = 1.0;
/// Prominent tones the terminal lists for each ratio; the document keeps them all.
const SHOWN_TONES: usize = 5;
const NO_CLAIM: &str = "Standard metrics of the recording as calibrated, not a judgment of how \
                        it sounds: they do not replace listening. A level given with --level is \
                        taken as stated.";
const FIX: &str = "see `frankensim sound --help`; `frankensim sound \
                   data/listening/reed-sustained.wav --level 70` measures a recording";

/// How fractions of full scale become pascals.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Calibration {
    /// The unweighted equivalent level of the whole channel, dB re 20 µPa.
    Level(f64),
    /// The pressure of a full-scale sample, Pa.
    FullScale(f64),
}

#[derive(Debug, Clone, PartialEq)]
struct Request {
    file: OsString,
    calibration: Calibration,
    /// The channel to measure, from 1; needed when the file has more than one.
    channel: Option<usize>,
    field: SoundField,
}

/// One metric, or why this recording does not have it.
type Metric<T> = Result<T, String>;

struct Answer {
    sample_rate: u32,
    bits_per_sample: u16,
    float: bool,
    channels: usize,
    channel: usize,
    frames: usize,
    pa_per_full_scale: f64,
    level_db: f64,
    rms_pa: f64,
    peak_pa: f64,
    /// Samples at the largest magnitude the encoding holds, a sign of clipping.
    at_full_scale: usize,
    field: SoundField,
    /// Seconds left out at the start of stationary loudness.
    skip_s: f64,
    /// Sones and phons.
    loudness: Metric<(f64, f64)>,
    /// Acum.
    sharpness: Metric<f64>,
    /// N5 and the largest value, sones.
    time_varying: Metric<(f64, f64)>,
    /// Asper, and the blocks averaged.
    roughness: Metric<(f64, usize)>,
    /// Vacil.
    fluctuation: Metric<f64>,
    tone_to_noise: Metric<Tonality>,
    prominence: Metric<Tonality>,
}

impl Answer {
    fn seconds(&self) -> f64 {
        self.frames as f64 / f64::from(self.sample_rate)
    }
}

fn why(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn number_of(flag: &str, value: Option<&OsString>) -> Result<f64, String> {
    let text = value
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{flag} needs a number"))?;
    text.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("{flag} takes a number, not `{text}`"))
}

fn request(args: &[OsString]) -> Result<Request, String> {
    let mut file: Option<OsString> = None;
    let mut level = None;
    let mut full_scale = None;
    let mut channel = None;
    let mut field = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let repeated = match arg.to_str() {
            Some("--level") => level.replace(number_of("--level", rest.next())?).is_some(),
            Some("--pa-per-full-scale") => {
                let pa = number_of("--pa-per-full-scale", rest.next())?;
                if pa <= 0.0 {
                    return Err(format!(
                        "--pa-per-full-scale is a pressure above zero, not {pa}"
                    ));
                }
                full_scale.replace(pa).is_some()
            }
            Some("--channel") => {
                let text = rest.next().and_then(|value| value.to_str()).unwrap_or("");
                let number = text
                    .parse::<usize>()
                    .ok()
                    .filter(|number| *number >= 1)
                    .ok_or_else(|| {
                        format!("--channel takes a channel number from 1, not `{text}`")
                    })?;
                channel.replace(number).is_some()
            }
            Some("--field") => {
                let value = match rest.next().and_then(|value| value.to_str()) {
                    Some("free") => SoundField::Free,
                    Some("diffuse") => SoundField::Diffuse,
                    other => {
                        return Err(format!(
                            "--field is `free` or `diffuse`, not `{}`",
                            other.unwrap_or("")
                        ));
                    }
                };
                field.replace(value).is_some()
            }
            Some(flag) if flag.starts_with("--") => {
                return Err(format!("`{flag}` is not an option of this command"));
            }
            _ if file.is_some() => {
                return Err("it measures one recording at a time".to_owned());
            }
            _ => {
                file = Some(arg.clone());
                false
            }
        };
        if repeated {
            return Err(format!("`{}` is given twice", arg.to_string_lossy()));
        }
    }
    let file = file.ok_or("it needs a recording: a .wav file")?;
    let calibration = match (level, full_scale) {
        (Some(db), None) => Calibration::Level(db),
        (None, Some(pa)) => Calibration::FullScale(pa),
        (None, None) => {
            return Err(
                "a WAVE file holds no sound level, only fractions of full scale: give \
                        --level <dB>, the level of the whole recording, or \
                        --pa-per-full-scale <Pa>, the pressure of a full-scale sample"
                    .to_owned(),
            );
        }
        (Some(_), Some(_)) => {
            return Err("give --level or --pa-per-full-scale, not both".to_owned());
        }
    };
    Ok(Request {
        file,
        calibration,
        channel,
        field: field.unwrap_or(SoundField::Free),
    })
}

/// Daniel-Weber roughness, the mean over the whole blocks of the channel.
fn roughness(pcm: &[f64], sample_rate: f64) -> Metric<(f64, usize)> {
    let blocks = pcm.len() / DW_BLOCK;
    if blocks == 0 {
        return Err(format!(
            "it needs a block of {DW_BLOCK} samples; the channel has {}",
            pcm.len()
        ));
    }
    let mut sum = 0.0;
    for block in pcm.chunks_exact(DW_BLOCK) {
        sum += roughness_dw_block(block, sample_rate).map_err(why)?;
    }
    Ok((sum / blocks as f64, blocks))
}

fn measure(bytes: &[u8], request: &Request) -> Result<Answer, String> {
    let recording = read_wav(bytes).map_err(why)?;
    let channels = recording.channels.len();
    let channel = match request.channel {
        Some(number) if number <= channels => number,
        Some(number) => {
            return Err(format!(
                "it has {channels} channel(s), so there is no channel {number}"
            ));
        }
        None if channels == 1 => 1,
        None => {
            return Err(format!(
                "it has {channels} channels: name the one to measure with --channel 1 to \
                 --channel {channels}"
            ));
        }
    };
    let seconds = recording.seconds();
    if seconds > MAX_SECONDS {
        return Err(format!(
            "it is {seconds:.1} s long, and this command measures at most {MAX_SECONDS} s: cut \
             out the part to measure"
        ));
    }
    let samples = &recording.channels[channel - 1];
    let mean_square = samples.iter().map(|x| x * x).sum::<f64>() / samples.len() as f64;
    if !(mean_square > 0.0) {
        return Err(format!("channel {channel} is silent: every sample is zero"));
    }
    let rms_unit = mean_square.sqrt();
    let pa_per_full_scale = match request.calibration {
        Calibration::FullScale(pa) => pa,
        Calibration::Level(db) => AIR_REFERENCE_PRESSURE_PA * det::pow(10.0, db / 20.0) / rms_unit,
    };
    if !(pa_per_full_scale.is_finite() && pa_per_full_scale > 0.0) {
        return Err("the stated level gives no finite full-scale pressure".to_owned());
    }
    let pcm: Vec<f64> = samples.iter().map(|x| x * pa_per_full_scale).collect();
    let level_db = spl_from_pressure_rms(&pcm, AIR_REFERENCE_PRESSURE_PA).map_err(why)?;
    // The largest magnitude the encoding holds: the top integer code, or 1 for floats.
    let top = if recording.float {
        1.0
    } else {
        1.0 - 1.0 / (1u64 << (recording.bits_per_sample - 1)) as f64
    };
    let peak = samples.iter().fold(0.0f64, |most, x| most.max(x.abs()));

    let sample_rate = f64::from(recording.sample_rate);
    let skip_s = if seconds > SKIP_AFTER_S { SKIP_S } else { 0.0 };
    let (loudness, sharpness) =
        match loudness_stationary_from_pcm(&pcm, sample_rate, skip_s, request.field) {
            Ok(stationary) => (
                phon_from_sone(stationary.sones)
                    .map(|phons| (stationary.sones, phons))
                    .map_err(why),
                sharpness_din(&stationary.specific).map_err(why),
            ),
            Err(error) => (Err(why(&error)), Err(why(&error))),
        };
    let fluctuation = if pcm.len() < FS_FRAME {
        Err(format!(
            "it needs {FS_FRAME} samples, {:.2} s at this rate; the channel has {}",
            FS_FRAME as f64 / sample_rate,
            pcm.len()
        ))
    } else {
        fluctuation_strength_frame(&pcm, sample_rate).map_err(why)
    };
    Ok(Answer {
        sample_rate: recording.sample_rate,
        bits_per_sample: recording.bits_per_sample,
        float: recording.float,
        channels,
        channel,
        frames: pcm.len(),
        pa_per_full_scale,
        level_db,
        rms_pa: rms_unit * pa_per_full_scale,
        peak_pa: peak * pa_per_full_scale,
        at_full_scale: samples.iter().filter(|x| x.abs() >= top).count(),
        field: request.field,
        skip_s,
        loudness,
        sharpness,
        time_varying: loudness_time_varying(&pcm, sample_rate, request.field)
            .map(|series| (series.n5, series.n_max))
            .map_err(why),
        roughness: roughness(&pcm, sample_rate),
        fluctuation,
        tone_to_noise: tone_to_noise_ecma(&pcm, sample_rate).map_err(why),
        prominence: prominence_ratio_ecma(&pcm, sample_rate).map_err(why),
    })
}

fn num(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_owned()
    }
}

fn string(value: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, value);
    out
}

fn object(fields: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_json_string(&mut out, name);
        out.push(':');
        out.push_str(value);
    }
    out.push('}');
    out
}

fn metric<T>(result: &Metric<T>, fields: impl FnOnce(&T) -> Vec<(&'static str, String)>) -> String {
    match result {
        Ok(value) => object(&fields(value)),
        Err(reason) => object(&[("not_computed", string(reason))]),
    }
}

fn tonality(result: &Metric<Tonality>) -> String {
    metric(result, |found| {
        let tones: Vec<String> = found
            .tones
            .iter()
            .map(|tone| {
                object(&[
                    ("frequency_hz", num(tone.frequency_hz)),
                    ("ratio_db", num(tone.ratio_db)),
                    ("prominent", tone.prominent.to_string()),
                ])
            })
            .collect();
        let prominent = found.tones.iter().filter(|tone| tone.prominent).count();
        vec![
            ("total_db", num(found.total_db)),
            ("prominent_tones", prominent.to_string()),
            ("tones", format!("[{}]", tones.join(","))),
        ]
    })
}

fn field_name(field: SoundField) -> &'static str {
    match field {
        SoundField::Free => "free",
        SoundField::Diffuse => "diffuse",
    }
}

/// The JSON document the ledger keeps.
fn document(name: &str, request: &Request, answer: &Answer) -> String {
    let mut calibration = Vec::new();
    if let Calibration::Level(db) = request.calibration {
        calibration.push(("stated_level_db", num(db)));
    }
    calibration.push(("pa_per_full_scale", num(answer.pa_per_full_scale)));
    let encoding = if answer.float { "float" } else { "integer PCM" };
    let mut out = object(&[
        ("schema", string(SCHEMA)),
        ("recording", string(name)),
        ("sample_rate_hz", answer.sample_rate.to_string()),
        ("bits_per_sample", answer.bits_per_sample.to_string()),
        ("encoding", string(encoding)),
        ("channels", answer.channels.to_string()),
        ("channel", answer.channel.to_string()),
        ("frames", answer.frames.to_string()),
        ("seconds", num(answer.seconds())),
        ("calibration", object(&calibration)),
        ("level_db", num(answer.level_db)),
        ("rms_pa", num(answer.rms_pa)),
        ("peak_pa", num(answer.peak_pa)),
        ("samples_at_full_scale", answer.at_full_scale.to_string()),
        ("field", string(field_name(answer.field))),
        (
            "loudness",
            metric(&answer.loudness, |&(sones, phons)| {
                vec![
                    ("sones", num(sones)),
                    ("phons", num(phons)),
                    ("skipped_s", num(answer.skip_s)),
                ]
            }),
        ),
        (
            "sharpness",
            metric(&answer.sharpness, |&acum| vec![("acum", num(acum))]),
        ),
        (
            "time_varying_loudness",
            metric(&answer.time_varying, |&(n5, largest)| {
                vec![("n5_sones", num(n5)), ("n_max_sones", num(largest))]
            }),
        ),
        (
            "roughness",
            metric(&answer.roughness, |&(asper, blocks)| {
                vec![("asper", num(asper)), ("blocks", blocks.to_string())]
            }),
        ),
        (
            "fluctuation_strength",
            metric(&answer.fluctuation, |&vacil| {
                vec![("vacil", num(vacil)), ("samples", FS_FRAME.to_string())]
            }),
        ),
        ("tone_to_noise", tonality(&answer.tone_to_noise)),
        ("prominence_ratio", tonality(&answer.prominence)),
        ("no_claim", string(NO_CLAIM)),
    ]);
    out.push('\n');
    out
}

fn line<T>(out: &mut String, label: &str, result: &Metric<T>, shown: impl FnOnce(&T) -> String) {
    let _ = match result {
        Ok(value) => writeln!(out, "  {label} {}", shown(value)),
        Err(reason) => writeln!(out, "  {label}: not computed: {reason}"),
    };
}

fn tones(found: &Tonality) -> String {
    let prominent: Vec<String> = found
        .tones
        .iter()
        .filter(|tone| tone.prominent)
        .map(|tone| format!("{:.1} Hz {:.2} dB", tone.frequency_hz, tone.ratio_db))
        .collect();
    if prominent.is_empty() {
        return format!(
            "finds no prominent tone among the {} it screened",
            found.tones.len()
        );
    }
    let more = prominent.len().saturating_sub(SHOWN_TONES);
    let mut text = format!(
        "{:.2} dB over {} prominent tone(s): {}",
        found.total_db,
        prominent.len(),
        prominent[..prominent.len().min(SHOWN_TONES)].join(", ")
    );
    if more > 0 {
        let _ = write!(text, ", and {more} more");
    }
    text
}

/// The few lines the terminal shows.
fn display(name: &str, request: &Request, answer: &Answer) -> String {
    let mut out = String::new();
    let kind = if answer.float { "float" } else { "PCM" };
    let channel = if answer.channels == 1 {
        "mono".to_owned()
    } else {
        format!("channel {} of {}", answer.channel, answer.channels)
    };
    let _ = writeln!(
        out,
        "sound: {name}, {:.3} s, {channel}, {}-bit {kind} at {} Hz",
        answer.seconds(),
        answer.bits_per_sample,
        answer.sample_rate
    );
    let source = match request.calibration {
        Calibration::Level(_) => "as stated",
        Calibration::FullScale(_) => "from the full scale",
    };
    let _ = writeln!(
        out,
        "  level {:.2} dB re 20 µPa unweighted ({source}); full scale {:.4} Pa, rms {:.4} Pa, \
         peak {:.4} Pa",
        answer.level_db, answer.pa_per_full_scale, answer.rms_pa, answer.peak_pa
    );
    if answer.at_full_scale > 0 {
        let _ = writeln!(
            out,
            "  {} sample(s) at full scale: the recording may be clipped",
            answer.at_full_scale
        );
    }
    let field = field_name(answer.field);
    line(&mut out, "loudness", &answer.loudness, |&(sones, phons)| {
        let skipped = if answer.skip_s > 0.0 {
            format!(", the first {} s left out", answer.skip_s)
        } else {
            String::new()
        };
        format!("{sones:.3} sone ({phons:.2} phon), ISO 532-1, {field} field{skipped}")
    });
    line(&mut out, "sharpness", &answer.sharpness, |&acum| {
        format!("{acum:.3} acum, DIN 45692")
    });
    line(
        &mut out,
        "time-varying loudness",
        &answer.time_varying,
        |&(n5, largest)| format!("N5 {n5:.3} sone, largest {largest:.3} sone"),
    );
    line(
        &mut out,
        "roughness",
        &answer.roughness,
        |&(asper, blocks)| {
            format!("{asper:.4} asper, Daniel-Weber, the mean of {blocks} block(s) of {DW_BLOCK}")
        },
    );
    line(
        &mut out,
        "fluctuation strength",
        &answer.fluctuation,
        |&vacil| format!("{vacil:.4} vacil, over the first {FS_FRAME} samples"),
    );
    line(
        &mut out,
        "tone-to-noise ratio (ECMA-74)",
        &answer.tone_to_noise,
        tones,
    );
    line(
        &mut out,
        "prominence ratio (ECMA-74)",
        &answer.prominence,
        tones,
    );
    let _ = writeln!(out, "  {NO_CLAIM}");
    out
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open `{}`: {error}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_WAV_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read `{}`: {error}", path.display()))?;
    if bytes.len() > MAX_WAV_BYTES {
        return Err(format!(
            "`{}` is larger than {} MiB",
            path.display(),
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }
    Ok(bytes)
}

/// Measure the recording the arguments name. The JSON document goes to stdout for the ledger; in
/// text mode `display_text` receives the short answer the terminal shows.
pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display_text: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("sound", "cli-sound", what, fix),
            None,
        )
    };
    let request = match request(args) {
        Ok(request) => request,
        Err(reason) => return refused(exit::USAGE, reason, USAGE),
    };
    let path = Path::new(&request.file);
    let bytes = match read_file(path) {
        Ok(bytes) => bytes,
        Err(reason) => return refused(exit::INPUT, reason, USAGE),
    };
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    match measure(&bytes, &request) {
        Ok(answer) => {
            *display_text = (mode == OutputMode::Text).then(|| display(&name, &request, &answer));
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: document(&name, &request, &answer),
                stderr: String::new(),
            }
        }
        Err(reason) => refused(exit::INPUT, format!("`{}`: {reason}", path.display()), FIX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    const SR: f64 = 48_000.0;

    /// A WAVE file of 64-bit floats, which keep every sample's bits, or of 16-bit integers.
    fn wav(sample_rate: u32, float: bool, channels: &[Vec<f64>]) -> Vec<u8> {
        let (tag, width) = if float { (3u16, 8u16) } else { (1, 2) };
        let count = channels.len() as u16;
        let mut data = Vec::new();
        for frame in 0..channels[0].len() {
            for channel in channels {
                let value = channel[frame];
                if float {
                    data.extend_from_slice(&value.to_le_bytes());
                } else {
                    let code = (value * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    data.extend_from_slice(&code.to_le_bytes());
                }
            }
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * u32::from(count * width)).to_le_bytes());
        out.extend_from_slice(&(count * width).to_le_bytes());
        out.extend_from_slice(&(width * 8).to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    fn ask(words: &[&str]) -> Result<Request, String> {
        let args: Vec<OsString> = words.iter().map(OsString::from).collect();
        request(&args)
    }

    /// The peak of a sine at `level_db`, Pa, as fs-psycho's signal fixtures make it.
    fn amplitude(level_db: f64) -> f64 {
        det::sqrt(2.0) * 2.0e-5 * det::pow(10.0, level_db / 20.0)
    }

    /// The uniform noise of fs-psycho's fixtures: a 32-bit LCG with the Numerical Recipes
    /// constants.
    fn lcg_noise(n: usize, seed: u32) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from(x) / 4_294_967_296.0 - 0.5
            })
            .collect()
    }

    /// A 1 kHz tone at 60 dB for 1.5 s, written as pascals, read with a full scale of 1 Pa: the
    /// command's stationary loudness is the ISO 532-1 reference program's on the same samples
    /// (4.017 710 193 205 207 5 sone, pinned in fs-psycho's tests; 4.019 published in Annex
    /// B.3), and its level is the sine's 60 dB. The terminal and the document say the same.
    #[test]
    fn a_tone_at_60_db_has_the_reference_loudness() {
        let a = amplitude(60.0);
        let tone: Vec<f64> = (0..72_000)
            .map(|i| a * det::sin(2.0 * core::f64::consts::PI * 1000.0 * i as f64 / SR))
            .collect();
        let bytes = wav(48_000, true, &[tone]);
        let asked = ask(&["tone.wav", "--pa-per-full-scale", "1"]).expect("request");
        let answer = measure(&bytes, &asked).expect("measured");
        let (sones, phons) = answer.loudness.clone().expect("loudness");
        let reference = 4.017_710_193_205_207_5;
        assert!(((sones - reference) / reference).abs() < 1e-9, "{sones}");
        assert!((phons - 60.0).abs() < 0.2, "{phons} phon");
        assert!((answer.level_db - 60.0).abs() < 1e-6, "{}", answer.level_db);
        assert_eq!((answer.skip_s, answer.at_full_scale), (0.5, 0));
        let (n5, _) = answer.time_varying.clone().expect("time-varying loudness");
        assert!(
            n5 >= sones * 0.99,
            "the plateau of a steady tone: {n5} vs {sones}"
        );
        assert!(answer.sharpness.is_ok() && answer.roughness.is_ok());
        assert!(
            answer
                .fluctuation
                .as_ref()
                .unwrap_err()
                .contains("131072 samples")
        );

        let json = JsonValue::parse(&document("tone.wav", &asked, &answer)).expect("JSON");
        assert_eq!(json.get("schema").and_then(JsonValue::as_str), Some(SCHEMA));
        assert_eq!(
            json.path(&["loudness", "sones"])
                .and_then(JsonValue::as_f64),
            Some(sones)
        );
        assert!(
            json.path(&["fluctuation_strength", "not_computed"])
                .and_then(JsonValue::as_str)
                .is_some()
        );
        let text = display("tone.wav", &asked, &answer);
        assert!(text.contains("level 60.00 dB re 20 µPa"), "{text}");
        assert!(
            text.contains(&format!("loudness {sones:.3} sone")),
            "{text}"
        );
    }

    /// Two tones over noise, fs-psycho's fixture A to the bit: the command finds the tones
    /// MoSQITo finds, at 999.76 and 3000 Hz, with its tone-to-noise and prominence ratios. Given
    /// as the level the first run measured instead of as a full scale, the same recording gives
    /// back that full scale and the same numbers.
    #[test]
    fn two_tones_in_noise_match_the_ecma_reference_and_either_calibration() {
        let a = amplitude(60.0);
        let noise = lcg_noise(65_536, 12_345);
        let fixture: Vec<f64> = (0..65_536)
            .map(|i| {
                let t = i as f64 / SR;
                a * det::sin(2.0 * core::f64::consts::PI * 1000.0 * t)
                    + 0.5 * a * det::sin(2.0 * core::f64::consts::PI * 3000.0 * t)
                    + 0.0007 * noise[i]
            })
            .collect();
        let bytes = wav(48_000, true, &[fixture]);
        let scaled = measure(
            &bytes,
            &ask(&["a.wav", "--pa-per-full-scale", "1"]).unwrap(),
        )
        .expect("measured");
        let tnr = scaled.tone_to_noise.as_ref().expect("tone-to-noise");
        let pins: [(f64, f64); 2] = [
            (999.755_859_375, 12.437_132_814_666_15),
            (3_000.0, 51.332_598_674_618_204),
        ];
        assert_eq!(tnr.tones.len(), 2, "{:?}", tnr.tones);
        for (tone, (frequency, ratio)) in tnr.tones.iter().zip(pins) {
            assert_eq!(tone.frequency_hz.to_bits(), frequency.to_bits());
            assert!(
                ((tone.ratio_db - ratio) / ratio).abs() < 1e-9,
                "{}",
                tone.ratio_db
            );
            assert!(tone.prominent);
        }
        assert!((tnr.total_db - 51.333_158_702_595_526).abs() < 1e-6);
        let pr = scaled.prominence.as_ref().expect("prominence ratio");
        assert!(
            (pr.total_db - 61.833_436_675_429_94).abs() < 1e-6,
            "{}",
            pr.total_db
        );

        let level = scaled.level_db.to_string();
        let stated =
            measure(&bytes, &ask(&["a.wav", "--level", &level]).unwrap()).expect("measured");
        assert!((stated.pa_per_full_scale - 1.0).abs() < 1e-12);
        let close = |x: f64, y: f64| (x - y).abs() <= 1e-9 * y.abs().max(1e-12);
        let sones = |answer: &Answer| answer.loudness.clone().unwrap().0;
        let total = |answer: &Answer| answer.tone_to_noise.as_ref().unwrap().total_db;
        assert!(close(sones(&stated), sones(&scaled)));
        assert!(close(total(&stated), total(&scaled)));
        assert!(close(
            stated.roughness.clone().unwrap().0,
            scaled.roughness.clone().unwrap().0
        ));
    }

    /// A stereo file is measured one channel at a time: the channel at half the amplitude of the
    /// other is 6.02 dB quieter.
    #[test]
    fn a_stereo_recording_is_measured_by_the_channel_named() {
        let sine = |amplitude: f64| -> Vec<f64> {
            (0..9_600)
                .map(|i| amplitude * det::sin(2.0 * core::f64::consts::PI * 1000.0 * i as f64 / SR))
                .collect()
        };
        let bytes = wav(48_000, false, &[sine(0.5), sine(0.25)]);
        let unnamed = measure(
            &bytes,
            &ask(&["s.wav", "--pa-per-full-scale", "1"]).unwrap(),
        );
        assert!(
            unnamed
                .err()
                .unwrap()
                .contains("--channel 1 to --channel 2")
        );
        let level = |channel: &str| {
            let asked = ask(&["s.wav", "--pa-per-full-scale", "1", "--channel", channel]);
            measure(&bytes, &asked.unwrap()).expect("measured")
        };
        let (first, second) = (level("1"), level("2"));
        let expected = 20.0 * (0.5 / 2f64.sqrt() / 2.0e-5).log10();
        assert!(
            (first.level_db - expected).abs() < 1e-3,
            "{}",
            first.level_db
        );
        let drop = first.level_db - second.level_db;
        assert!((drop - 20.0 * 2f64.log10()).abs() < 1e-3, "{drop}");
        assert_eq!(
            (second.channel, second.channels, second.skip_s),
            (2, 2, 0.0)
        );
        let asked = ask(&["s.wav", "--level", "70", "--channel", "3"]).unwrap();
        assert!(
            measure(&bytes, &asked)
                .err()
                .unwrap()
                .contains("no channel 3")
        );
    }

    /// The command runs on a recording in the repository, as its help page shows it.
    #[test]
    fn the_reed_recording_measures_at_its_stated_level() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/listening/reed-sustained.wav"
        );
        let args: Vec<OsString> = [file, "--level", "70"].iter().map(OsString::from).collect();
        let mut text = None;
        let out = run(&args, OutputMode::Text, &mut text);
        assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
        let json = JsonValue::parse(&out.stdout).expect("JSON");
        let level = json.get("level_db").and_then(JsonValue::as_f64).unwrap();
        assert!((level - 70.0).abs() < 1e-9, "{level}");
        assert!(json.path(&["loudness", "sones"]).is_some());
        assert!(
            text.expect("display")
                .starts_with("sound: reed-sustained.wav, 2.000 s, mono")
        );
    }

    /// What it cannot measure faithfully is refused, with the reason.
    #[test]
    fn requests_and_recordings_it_cannot_measure_are_refused() {
        for (words, expected) in [
            (&[][..], "it needs a recording"),
            (&["a.wav"][..], "holds no sound level"),
            (
                &["a.wav", "--level", "70", "--pa-per-full-scale", "1"][..],
                "not both",
            ),
            (&["a.wav", "--level", "loud"][..], "not `loud`"),
            (&["a.wav", "--pa-per-full-scale", "0"][..], "above zero"),
            (
                &["a.wav", "--level", "70", "--level", "71"][..],
                "given twice",
            ),
            (&["a.wav", "b.wav", "--level", "70"][..], "one recording"),
            (&["a.wav", "--level", "70", "--channel", "0"][..], "from 1"),
            (
                &["a.wav", "--level", "70", "--field", "sideways"][..],
                "`free` or `diffuse`",
            ),
            (&["a.wav", "--level", "70", "--loud"][..], "not an option"),
        ] {
            let reason = ask(words).unwrap_err();
            assert!(reason.contains(expected), "{words:?}: {reason}");
        }
        let asked = ask(&["a.wav", "--level", "70"]).unwrap();
        let reason = measure(b"not a wave file", &asked).err().unwrap();
        assert!(reason.contains("not a readable WAVE file"), "{reason}");
        let silent = wav(48_000, false, &[vec![0.0; 4_800]]);
        assert!(measure(&silent, &asked).err().unwrap().contains("silent"));
        let long = wav(1_000, false, &[vec![0.25; 121_000]]);
        assert!(
            measure(&long, &asked)
                .err()
                .unwrap()
                .contains("at most 120 s")
        );
        let missing = ask(&["missing.wav", "--level", "70"]).unwrap();
        let out = run(
            &[missing.file, "--level".into(), "70".into()],
            OutputMode::Json,
            &mut None,
        );
        assert_eq!(out.exit_code, exit::INPUT);
    }
}
