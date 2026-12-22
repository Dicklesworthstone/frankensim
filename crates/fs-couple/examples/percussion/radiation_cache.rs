//! Optional local reuse of the source solve. Receiver integrals, fitted
//! filters, impedance projection and held-out checks still run on a hit.
//! Only use a trusted directory. An integrity digest detects corruption,
//! and does not establish who produced the file.
use super::*;
use fs_bem::helmholtz::{Formulation, Medium};
use fs_blake3::{Blake3, ContentHash, hash_bytes};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const CACHE_KEY_SCHEMA: &[u8] = b"frankensim-radiation-cache-v2\0";
const MAX_BYTES: usize = 512 * 1024 * 1024;
const IO_CHUNK: usize = 1024 * 1024;

/// Transactional option removal: malformed or duplicate occurrences leave `args` intact.
pub fn option(args: &mut Vec<String>) -> Result<Option<PathBuf>, Error> {
    let mut occurrences = args
        .iter()
        .enumerate()
        .filter(|(_, a)| a.as_str() == "--radiation-cache");
    let Some((index, _)) = occurrences.next() else {
        return Ok(None);
    };
    if occurrences.next().is_some() {
        return Err("--radiation-cache may be supplied only once".into());
    }
    let dir = args
        .get(index + 1)
        .filter(|s| !s.is_empty() && !s.starts_with("--"))
        .ok_or("--radiation-cache requires a directory path")?
        .clone();
    args.drain(index..index + 2);
    Ok(Some(PathBuf::from(dir)))
}

pub fn admit_command(dir: Option<&Path>, command: &str) -> Result<(), Error> {
    if dir.is_some()
        && radiation_spec::Spec::default()
            .admit_command(command)
            .is_err()
    {
        return Err("--radiation-cache requires an existing pressure-audio command".into());
    }
    Ok(())
}

fn executable(gate: &CancelGate) -> Result<ContentHash, Error> {
    let mut file = File::open(std::env::current_exe()?)?;
    let mut buffer = [0; 32768];
    let mut hash = Blake3::new();
    loop {
        if gate.is_requested() {
            return Err("radiation cache lookup cancelled".into());
        }
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(hash.finalize());
        }
        hash.update(&buffer[..n]);
    }
}

struct Key {
    bytes: Vec<u8>,
    digest: ContentHash,
}

impl Key {
    pub(super) fn with_binary_digest(
        boundary: &Boundary,
        spec: radiation_spec::Spec,
        reciprocal: bool,
        formulation: Formulation,
        medium: Medium,
        binary_digest: &[u8; 32],
    ) -> Result<Self, Error> {
        let mut bytes = Vec::with_capacity(
            256 + boundary.triangles.len() * 72
                + boundary.weights.len() * boundary.triangles.len() * 8,
        );
        bytes.extend_from_slice(CACHE_KEY_SCHEMA);
        bytes.extend_from_slice(binary_digest);
        bytes.extend_from_slice(&OUTPUT_RATE.to_le_bytes());
        bytes.extend_from_slice(&medium.density.to_bits().to_le_bytes());
        bytes.extend_from_slice(&medium.sound_speed.to_bits().to_le_bytes());
        bytes.push(u8::from(reciprocal));
        let form_tag = match formulation {
            Formulation::PlainCbie => 0u8,
            Formulation::BurtonMiller => 1u8,
            _ => return Err("unsupported formulation for radiation cache".into()),
        };
        bytes.push(form_tag);
        bytes.extend_from_slice(&spec.band_hz[0].to_bits().to_le_bytes());
        bytes.extend_from_slice(&spec.band_hz[1].to_bits().to_le_bytes());
        bytes.extend_from_slice(&(spec.training_intervals as u64).to_le_bytes());
        bytes.extend_from_slice(&(spec.max_order as u64).to_le_bytes());
        bytes.extend_from_slice(&spec.subdivisions.to_le_bytes());
        bytes.extend_from_slice(&(spec.max_panels as u64).to_le_bytes());
        bytes.extend_from_slice(&spec.max_dense_work.to_le_bytes());

        bytes.extend_from_slice(&(boundary.triangles.len() as u64).to_le_bytes());
        for tri in &boundary.triangles {
            for vertex in tri {
                for coord in vertex {
                    bytes.extend_from_slice(&coord.to_bits().to_le_bytes());
                }
            }
        }
        bytes.extend_from_slice(&(boundary.weights.len() as u64).to_le_bytes());
        for row in &boundary.weights {
            bytes.extend_from_slice(&(row.len() as u64).to_le_bytes());
            for w in row {
                bytes.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }
        bytes.push(u8::from(spec.image == radiation_spec::Image::Reciprocal));
        for w in spec.frequencies()? {
            bytes.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        let digest = hash_bytes(&bytes);
        Ok(Self { bytes, digest })
    }

    fn path(&self, dir: &Path) -> PathBuf {
        dir.join(format!("{}.fsrc", self.digest))
    }
}

// Each mode is one diagnostic (condition estimate or backward residual)
// followed by complex P0 pressures or P1/P0 coefficients. The admitted
// geometry and spec determine every allocation and offset, including on hits.
pub(super) struct Sweep {
    path: PathBuf,
    bytes: Vec<u8>,
    start: usize,
    stride: usize,
    width: usize,
    pub(super) hit: bool,
}

impl Sweep {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        dir: &Path,
        boundary: &Boundary,
        spec: radiation_spec::Spec,
        reciprocal: bool,
        formulation: Formulation,
        medium: Medium,
        width: usize,
        samples: usize,
        gate: &CancelGate,
    ) -> Result<Self, Error> {
        let key = Key::with_binary_digest(
            boundary,
            spec,
            reciprocal,
            formulation,
            medium,
            executable(gate)?.as_bytes(),
        )?;
        let path = key.path(dir);
        let channels = boundary.weights.len();
        let start = key.bytes.len();
        let stride = width
            .checked_mul(16)
            .and_then(|n| n.checked_add(8))
            .and_then(|n| n.checked_mul(channels))
            .ok_or("radiation cache row size overflow")?;
        let len = stride
            .checked_mul(samples)
            .and_then(|n| n.checked_add(start))
            .filter(|&n| n <= MAX_BYTES - 32 && stride > 0)
            .ok_or("radiation cache entry exceeds 512 MiB ceiling")?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len)?;
        bytes.resize(len, 0);
        let hit = match File::open(&path) {
            Ok(mut file) => {
                if file.metadata()?.len() != (len + 32) as u64 {
                    return Err("wrong radiation cache size".into());
                }
                let mut hash = Blake3::new();
                for chunk in bytes.chunks_mut(IO_CHUNK) {
                    if gate.is_requested() {
                        return Err("radiation cache read cancelled".into());
                    }
                    file.read_exact(chunk)?;
                    hash.update(chunk);
                }
                let mut digest = [0; 32];
                file.read_exact(&mut digest)?;
                if bytes[..start] != key.bytes || digest != *hash.finalize().as_bytes() {
                    return Err("radiation cache key or content digest mismatch".into());
                }
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bytes[..start].copy_from_slice(&key.bytes);
                false
            }
            Err(e) => return Err(e.into()),
        };
        eprintln!("radiation cache: hit={hit}, key={}", key.digest);
        Ok(Self {
            path,
            bytes,
            start,
            stride,
            width,
            hit,
        })
    }

    pub(super) fn row(&self, i: usize) -> Vec<(f64, Vec<C64>)> {
        let start = self.start + i * self.stride;
        let scalar = |v: &[u8]| f64::from_le_bytes(v.try_into().expect("eight-byte scalar"));
        self.bytes[start..start + self.stride]
            .chunks_exact(8 + 16 * self.width)
            .map(|mode| {
                (
                    scalar(&mode[..8]),
                    mode[8..]
                        .chunks_exact(16)
                        .map(|z| C64::new(scalar(&z[..8]), scalar(&z[8..])))
                        .collect(),
                )
            })
            .collect()
    }

    pub(super) fn record(&mut self, i: usize, row: &[u8]) -> Result<(), Error> {
        if row.len() != self.stride {
            return Err("wrong radiation source batch width".into());
        }
        let start = self.start + i * self.stride;
        self.bytes[start..start + self.stride].copy_from_slice(row);
        Ok(())
    }

    pub(super) fn publish(self, gate: &CancelGate) -> Result<(), Error> {
        let dir = self
            .path
            .parent()
            .ok_or("invalid radiation cache directory")?;
        if gate.is_requested() {
            return Err("radiation cache write cancelled".into());
        }
        fs::create_dir_all(dir)?;
        let mut hash = Blake3::new();
        let key = self.path.file_stem().ok_or("invalid cache key")?;
        let tmp = dir.join(format!(
            ".{}.{}.{}.tmp",
            key.to_string_lossy(),
            std::process::id(),
            unique_counter()
        ));
        let mut file = File::create_new(&tmp)?;
        for chunk in self.bytes.chunks(IO_CHUNK) {
            if gate.is_requested() {
                return Err("radiation cache write cancelled".into());
            }
            hash.update(chunk);
            file.write_all(chunk)?;
        }
        file.write_all(hash.finalize().as_bytes())?;
        file.sync_all()?;
        if gate.is_requested() {
            return Err("radiation cache publication cancelled".into());
        }
        fs::rename(tmp, self.path)?;
        Ok(())
    }
}

pub(super) fn encode(row: &mut Vec<u8>, diagnostic: f64, field: &[C64]) {
    row.extend_from_slice(&diagnostic.to_le_bytes());
    for z in field {
        row.extend_from_slice(&z.re.to_le_bytes());
        row.extend_from_slice(&z.im.to_le_bytes());
    }
}

fn unique_counter() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mechanics;
    use fs_couple::render::plate::impact::{BodyPotential, ImpactBody, ImpactSystem};

    fn unique_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "frankensim-rad-cache-{}-{}-{}",
            tag,
            std::process::id(),
            unique_counter()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn thin_source(scale_z: f64, separation_z: f64) -> Boundary {
        let sphere = SpherePanels::icosphere(0.02, 0).unwrap();
        let mut triangles = sphere.triangles().unwrap().to_vec();
        for p in triangles.iter_mut().flatten() {
            p[2] = p[2] * scale_z + separation_z;
        }
        let surface = SpherePanels::from_triangles(triangles.clone()).unwrap();
        let row0: Vec<_> = surface.normals().iter().map(|n| n[2]).collect();
        let row1: Vec<_> = surface
            .normals()
            .iter()
            .map(|n| 0.55 * n[2] + 0.15 * n[0])
            .collect();
        Boundary {
            triangles,
            weights: vec![row0, row1],
            state_modes: vec![0, 1],
        }
    }

    fn reciprocal_spec() -> radiation_spec::Spec {
        radiation_spec::Spec {
            image: radiation_spec::Image::Reciprocal,
            band_hz: [40.0, 280.0],
            training_intervals: 8,
            max_order: 4,
            subdivisions: 0,
            max_panels: 80,
            max_dense_work: 2_000_000_000,
        }
    }

    fn collocation_spec() -> radiation_spec::Spec {
        radiation_spec::Spec {
            image: radiation_spec::Image::Collocation,
            ..reciprocal_spec()
        }
    }

    fn two_mode_experiment(
        boundary: Boundary,
        frames: u64,
        strike_speed_m_s: f64,
        strike_mix: [f64; 2],
    ) -> Experiment {
        let mut body0 = ImpactBody::free_mass(1.0, 0.0, strike_speed_m_s * strike_mix[0])
            .unwrap()
            .0;
        body0.potential = BodyPotential::Linear(vec![950.0]);
        let mut body1 = ImpactBody::free_mass(1.0, 0.0, strike_speed_m_s * strike_mix[1])
            .unwrap()
            .0;
        body1.potential = BodyPotential::Linear(vec![1650.0]);
        let system = ImpactSystem::new(
            vec![body0, body1],
            vec![],
            vec![],
            vec![],
            crate::config(frames * SUBSTEPS as u64, MECHANICAL_DT),
        )
        .unwrap();
        Experiment {
            flexible_sticks: [None, None],
            mute: None,
            system: Mechanics::Reference(system),
            force: vec![0.0, 0.0],
            stick_weight: 1.0,
            second_stick: None,
            observer_a: vec![strike_mix[0], strike_mix[1]],
            observer_b: vec![0.0, 0.0],
            pressure: None,
            acoustics: Some(boundary),
            air: None,
            structural_mode_count: 2,
            ambient: crate::ambient::Ambient::reference(),
            head_materials: [None, None],
        }
    }

    #[test]
    fn option_and_command_admission_are_transactional_and_reject_non_audio_commands() {
        let mut args = vec![
            "hihat-wav".to_string(),
            "pair.fshh".to_string(),
            "--radiation-cache".to_string(),
            "/tmp/fs-rad-cache".to_string(),
        ];
        let parsed = option(&mut args).unwrap();
        assert_eq!(parsed.as_deref(), Some(Path::new("/tmp/fs-rad-cache")));
        assert_eq!(args, vec!["hihat-wav", "pair.fshh"]);

        for bad in [
            vec!["--radiation-cache".to_string()],
            vec!["--radiation-cache".to_string(), "--other".to_string()],
            vec![
                "--radiation-cache".to_string(),
                "a".to_string(),
                "--radiation-cache".to_string(),
                "b".to_string(),
            ],
        ] {
            let mut copy = bad.clone();
            assert!(option(&mut copy).is_err());
            assert_eq!(copy, bad);
        }

        for ok_cmd in [
            "splash-wav",
            "splash-mic",
            "drum-wav",
            "drum-mic",
            "drum-stretch-wav",
            "drum-modal-mic",
            "snare-wav",
            "snare-off-mic",
            "hihat-wav",
            "hihat-mic",
        ] {
            admit_command(Some(Path::new("/tmp/fs-rad-cache")), ok_cmd).unwrap();
        }
        for bad_cmd in ["splash", "drum", "snare", "hihat", "export-shell-mesh"] {
            assert!(admit_command(Some(Path::new("/tmp/fs-rad-cache")), bad_cmd).is_err());
        }
    }

    #[test]
    fn g5_warm_source_matches_cold_wav_after_changing_strike_and_receivers() {
        let gate = CancelGate::new_clock_free();
        let receivers = [
            Receiver::FinitePoint([0.0, 0.0, 0.12]),
            Receiver::FinitePoint([0.1, 0.0, 0.08]),
        ];
        let frames = 96;
        let scale = 1e-4;
        for (spec, thickness) in [(reciprocal_spec(), 0.05), (collocation_spec(), 1.0)] {
            let dir = unique_test_dir("parity");
            let shot = |speed, mix| {
                two_mode_experiment(thin_source(thickness, 0.0), frames as u64, speed, mix)
            };
            let mut first = shot(0.0012, [1.0, 0.25]);
            let original = render_cached(
                &mut first,
                frames,
                scale,
                &receivers,
                spec,
                Some(&dir),
                &gate,
            )
            .unwrap();
            let entry = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
            let modified = entry.metadata().unwrap().modified().unwrap();
            let second = |cache| {
                render_cached(
                    &mut shot(0.0031, [0.3, -0.9]),
                    frames,
                    scale,
                    &receivers,
                    spec,
                    cache,
                    &gate,
                )
                .unwrap()
            };
            let warm = second(Some(&dir));
            assert!(warm[44..].iter().any(|&b| b != 0));
            assert_eq!(warm, second(None));
            assert_ne!(original, warm);
            let feedback = |cache| {
                let (mut e, prep) = feedback::prepare_cached(
                    shot(0.0025, [0.6, 0.8]),
                    frames,
                    scale,
                    &receivers[1..],
                    spec,
                    cache,
                    &gate,
                )
                .unwrap();
                prep.render(&mut e, frames, scale, &gate).unwrap()
            };
            assert_eq!(feedback(Some(&dir)), feedback(None));
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
            assert_eq!(entry.metadata().unwrap().modified().unwrap(), modified);

            // Neither cancellation on a hit nor a damaged entry can consume a strike.
            let mut untouched = shot(0.0031, [0.3, -0.9]);
            let before = untouched.system.state().to_vec();
            let cancelled = CancelGate::new_clock_free();
            cancelled.request();
            assert!(
                render_cached(
                    &mut untouched,
                    frames,
                    scale,
                    &receivers,
                    spec,
                    Some(&dir),
                    &cancelled,
                )
                .is_err()
            );
            assert_eq!(untouched.system.state(), before.as_slice());
            let bad = unique_test_dir("damaged");
            let mut bytes = fs::read(&entry).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 1;
            fs::write(bad.join(entry.file_name().unwrap()), bytes).unwrap();
            let err = render_cached(
                &mut untouched,
                frames,
                scale,
                &receivers,
                spec,
                Some(&bad),
                &gate,
            )
            .unwrap_err();
            assert!(err.to_string().contains("digest mismatch"), "{err}");
            assert_eq!(untouched.system.state(), before.as_slice());
        }
    }

    #[test]
    fn g3_key_binds_geometry_sources_medium_image_band_budgets_and_binary() {
        use radiation_spec::Spec;
        let spec = reciprocal_spec();
        let base = thin_source(0.05, 0.0);
        let air = Medium::air();
        let form = Formulation::PlainCbie;
        let key = |b: &Boundary, s, effective, f, m, digest| {
            Key::with_binary_digest(b, s, effective, f, m, &[digest; 32])
                .unwrap()
                .digest
        };
        let k = key(&base, spec, true, form, air, 1);
        for s in [
            Spec {
                band_hz: [40., 420.],
                ..spec
            },
            Spec {
                training_intervals: 12,
                ..spec
            },
            Spec {
                max_order: 2,
                ..spec
            },
            Spec {
                subdivisions: 1,
                ..spec
            },
            Spec {
                max_panels: 81,
                ..spec
            },
            Spec {
                max_dense_work: 1_000_000_000,
                ..spec
            },
            collocation_spec(),
        ] {
            assert_ne!(k, key(&base, s, true, form, air, 1));
        }
        let mut other = thin_source(0.05, 0.);
        other.weights[0][0] += 0.1;
        for b in [other, thin_source(0.06, 0.), thin_source(0.05, 0.008)] {
            assert_ne!(k, key(&b, spec, true, form, air, 1));
        }
        assert_ne!(k, key(&base, spec, false, form, air, 1));
        assert_ne!(k, key(&base, spec, true, Formulation::BurtonMiller, air, 1));
        assert_ne!(
            k,
            key(
                &base,
                spec,
                true,
                form,
                Medium {
                    density: air.density * 1.01,
                    ..air
                },
                1
            )
        );
        assert_ne!(
            k,
            key(
                &base,
                spec,
                true,
                form,
                Medium {
                    sound_speed: air.sound_speed + 1.0,
                    ..air
                },
                1
            )
        );
        assert_ne!(k, key(&base, spec, true, form, air, 2));
    }
}
