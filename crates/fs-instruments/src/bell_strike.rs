//! Profile-defined struck church bell engine (bead `frankensim-rc-1109-root-3gc12.29.58`):
//! meridian profile -> variable-thickness MITC3+ revolved shell (`fs-plate`) ->
//! eigenmodes & `(m, n)` Fourier mode classification (`fs-modal`) ->
//! closed double-walled 3-D Burton-Miller BEM radiation & self-radiation damping (`fs-bem`) +
//! tracked vacuum bronze loss (`data/matdb/`) ->
//! Hertz clapper impact (`fs-dcontact::impact::PowerImpactor`) +
//! energy-conserving modal time synthesis (`fs-couple::modal_acoustic_time`) ->
//! partials table + PCM16/Float32 WAV files (files only; never plays audio).
//!
//! No partial frequency, decay time, or acoustic gain is fitted to a recording.
//! Reference partial frequencies in a `.bell` card are strictly for post-solve
//! reporting in cents and are never read by the structural, acoustic, or strike solvers.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_bem::helmholtz::{
    Formulation, HelmholtzError, Medium, exterior_pressure_at_points, far_field,
    solve_radiation_batch, with_dense_workers,
};
use fs_bem::panel3d::SpherePanels;
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
use fs_dcontact::impact::PowerImpactor;
use fs_math::{c64::C64, det};
use fs_modal::time::ports::ModalPort;
use fs_modal::{ModePair, SliceOptions};
use fs_plate::shell::mitc::{
    ConstraintFrame, MitcBudget, MitcShellModel, NodalDirectors, ShearShellSection,
    ShellConstraint, ShellMass, assemble_mitc3p,
};
use fs_plate::shell::profile::{ProfileBudget, ProfileShell, ProfileStation, revolve};
use fs_plate::shell::{ShellMesh, modes_shell};

const CARD_HEADER: &str = "frankensim.bell-card.v1";
const SHEAR_CORRECTION_KAPPA: f64 = 5.0 / 6.0;
// Hughes-Brezzi relative-spin drilling stabilization: vanishes identically on
// rigid motions and physical membrane deformations; alpha = 0.5 keeps spurious
// drilling-DOF eigenvalues above 15 kHz even on 50 mm thick bell soundbows
// (alpha = 1e-3 drops spurious drilling modes down to ~800 Hz for h ~ 48 mm).
const DRILLING_ALPHA: f64 = 0.5;
const MAX_DENSE_BEM_WORKERS: usize = 4;

/// One meridian profile station `(r, z, thickness)` in SI metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellStation {
    /// Midsurface radius from axis of revolution [m] (strictly increasing crown -> lip).
    pub radius_m: f64,
    /// Midsurface axial height above mouth plane [m].
    pub height_m: f64,
    /// Local bronze wall thickness [m].
    pub thickness_m: f64,
}

/// Report-only published reference partial frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferencePartial {
    /// Conventional name (`hum`, `prime`, `tierce`, `quint`, `nominal`).
    pub name: String,
    /// Nodal meridians `m` (2m nodes around circumference).
    pub m: usize,
    /// Meridional nodal-circle ordinal `n` (0 = lowest `m` mode, 1 = second `m` mode, etc.).
    pub n_ordinal: usize,
    /// Published measured frequency [Hz].
    pub freq_hz: f64,
}

/// Complete declarative bell profile, bronze card, clapper, receiver, and report references.
#[derive(Clone, Debug)]
pub struct BellCard {
    pub name: String,
    pub source: String,
    pub bronze_youngs_pa: f64,
    pub bronze_poisson: f64,
    pub bronze_density_kg_m3: f64,
    pub bronze_loss_pack: PathBuf,
    pub bronze_loss_property: String,
    /// Material loss factor `eta` read from `bronze_loss_pack` (in vacuum, zero air share).
    pub bronze_loss_factor: f64,
    pub published_mass_kg: Option<f64>,
    pub stations: Vec<BellStation>,
    pub azimuths: usize,
    pub meridian_subdivide: usize,
    pub bem_azimuths: usize,
    pub bem_meridian_stride: usize,
    pub band_min_hz: f64,
    pub band_max_hz: f64,
    pub rim_zone_max_height_m: f64,
    pub air_density_kg_m3: f64,
    pub air_sound_speed_m_s: f64,
    pub clapper_mass_kg: f64,
    pub clapper_speed_m_s: f64,
    pub clapper_k_n_per_m_alpha: f64,
    pub clapper_alpha: f64,
    pub strike_height_m: f64,
    pub receiver_m: [f64; 3],
    pub sample_rate_hz: u32,
    pub substeps: u32,
    pub duration_s: f64,
    pub full_scale_pa: f64,
    pub references: Vec<ReferencePartial>,
    pub card_blake3: String,
    pub loss_pack_blake3: String,
}

impl BellCard {
    /// Parse a `frankensim.bell-card.v1` text file and resolve its bronze loss card under `repo_root`.
    pub fn parse(text: &str, repo_root: &Path) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let header = lines
            .next()
            .ok_or_else(|| "empty bell profile card".to_string())?;
        if header != CARD_HEADER {
            return Err(format!("expected header `{CARD_HEADER}`, got `{header}`"));
        }

        let mut kv: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut stations = Vec::new();
        let mut references = Vec::new();

        for line in lines {
            let fields: Vec<&str> = line.split('\t').collect();
            let key = fields[0];
            match key {
                "station" => {
                    if fields.len() != 4 {
                        return Err(format!("station row needs 3 values: `{line}`"));
                    }
                    let radius_m = parse_f64(fields[1], "station.radius_m")?;
                    let height_m = parse_f64(fields[2], "station.height_m")?;
                    let thickness_m = parse_f64(fields[3], "station.thickness_m")?;
                    stations.push(BellStation {
                        radius_m,
                        height_m,
                        thickness_m,
                    });
                }
                "reference" => {
                    if fields.len() != 5 {
                        return Err(format!(
                            "reference row needs name m n_ordinal freq_hz: `{line}`"
                        ));
                    }
                    references.push(ReferencePartial {
                        name: fields[1].to_string(),
                        m: parse_usize(fields[2], "reference.m")?,
                        n_ordinal: parse_usize(fields[3], "reference.n_ordinal")?,
                        freq_hz: parse_f64(fields[4], "reference.freq_hz")?,
                    });
                }
                _ => {
                    kv.insert(
                        key.to_string(),
                        fields[1..].iter().map(|s| (*s).to_string()).collect(),
                    );
                }
            }
        }

        let req_str = |k: &str| -> Result<String, String> {
            kv.get(k)
                .and_then(|v| v.first())
                .cloned()
                .ok_or_else(|| format!("missing required key `{k}`"))
        };
        let req_f64 = |k: &str| -> Result<f64, String> { parse_f64(&req_str(k)?, k) };
        let req_usize = |k: &str| -> Result<usize, String> { parse_usize(&req_str(k)?, k) };
        let req_u32 = |k: &str| -> Result<u32, String> {
            req_str(k)?
                .parse::<u32>()
                .map_err(|e| format!("invalid u32 `{k}`: {e}"))
        };

        let loss_rel = PathBuf::from(req_str("bronze_loss_pack")?);
        let loss_path = if loss_rel.is_absolute() {
            loss_rel
        } else {
            repo_root.join(loss_rel)
        };
        let loss_text = std::fs::read_to_string(&loss_path)
            .map_err(|e| format!("bronze loss pack {}: {e}", loss_path.display()))?;
        let loss_prop = req_str("bronze_loss_property")?;
        let bronze_loss_factor = read_matdb_scalar(&loss_text, &loss_prop)?;
        if !(bronze_loss_factor > 0.0 && bronze_loss_factor <= 0.1) {
            return Err(format!(
                "bronze loss factor {bronze_loss_factor} out of (0, 0.1]"
            ));
        }

        let recv_vals = kv
            .get("receiver_m")
            .filter(|v| v.len() == 3)
            .ok_or_else(|| "receiver_m requires 3 coordinates (x y z)".to_string())?;
        let receiver_m = [
            parse_f64(&recv_vals[0], "receiver_m.x")?,
            parse_f64(&recv_vals[1], "receiver_m.y")?,
            parse_f64(&recv_vals[2], "receiver_m.z")?,
        ];

        let published_mass_kg = kv
            .get("published_mass_kg")
            .and_then(|v| v.first())
            .map(|s| parse_f64(s, "published_mass_kg"))
            .transpose()?;

        let card = Self {
            name: req_str("name")?,
            source: kv
                .get("source")
                .map(|v| v.join("\t"))
                .unwrap_or_else(|| "unspecified".into()),
            bronze_youngs_pa: req_f64("bronze_youngs_pa")?,
            bronze_poisson: req_f64("bronze_poisson")?,
            bronze_density_kg_m3: req_f64("bronze_density_kg_m3")?,
            bronze_loss_pack: loss_path,
            bronze_loss_property: loss_prop,
            bronze_loss_factor,
            published_mass_kg,
            stations,
            azimuths: req_usize("azimuths")?,
            meridian_subdivide: req_usize("meridian_subdivide")?,
            bem_azimuths: req_usize("bem_azimuths")?,
            bem_meridian_stride: req_usize("bem_meridian_stride")?,
            band_min_hz: req_f64("band_min_hz")?,
            band_max_hz: req_f64("band_max_hz")?,
            rim_zone_max_height_m: req_f64("rim_zone_max_height_m")?,
            air_density_kg_m3: req_f64("air_density_kg_m3")?,
            air_sound_speed_m_s: req_f64("air_sound_speed_m_s")?,
            clapper_mass_kg: req_f64("clapper_mass_kg")?,
            clapper_speed_m_s: req_f64("clapper_speed_m_s")?,
            clapper_k_n_per_m_alpha: req_f64("clapper_k_n_per_m_alpha")?,
            clapper_alpha: req_f64("clapper_alpha")?,
            strike_height_m: req_f64("strike_height_m")?,
            receiver_m,
            sample_rate_hz: req_u32("sample_rate_hz")?,
            substeps: req_u32("substeps")?,
            duration_s: req_f64("duration_s")?,
            full_scale_pa: req_f64("full_scale_pa")?,
            references,
            card_blake3: fs_blake3::hash_bytes(text.as_bytes()).to_hex(),
            loss_pack_blake3: fs_blake3::hash_bytes(loss_text.as_bytes()).to_hex(),
        };
        card.validate()?;
        Ok(card)
    }

    /// Load a `.bell` file from disk, resolving relative material paths from `repo_root`.
    pub fn load(path: &Path, repo_root: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading bell card {}: {e}", path.display()))?;
        Self::parse(&text, repo_root)
    }

    /// Validate all physical and numerical invariants on the bell card.
    pub fn validate(&self) -> Result<(), String> {
        if self.stations.len() < 4 {
            return Err("bell profile needs at least 4 meridian stations".into());
        }
        for (i, s) in self.stations.iter().enumerate() {
            if ![s.radius_m, s.height_m, s.thickness_m]
                .iter()
                .all(|x| x.is_finite())
                || s.radius_m <= 0.0
                || s.thickness_m <= 0.0
            {
                return Err(format!("invalid geometry at station {i}"));
            }
            if i > 0 && s.radius_m <= self.stations[i - 1].radius_m {
                return Err(format!(
                    "station radii must strictly increase crown->lip (station {i})"
                ));
            }
        }
        if !(self.bronze_youngs_pa > 0.0
            && self.bronze_density_kg_m3 > 0.0
            && self.bronze_poisson >= 0.0
            && self.bronze_poisson < 0.5)
        {
            return Err("invalid bronze elastic constants".into());
        }
        if self.azimuths < 12 || !self.azimuths.is_multiple_of(2) {
            return Err("azimuths must be an even integer >= 12".into());
        }
        if self.meridian_subdivide == 0 || self.bem_azimuths < 8 || self.bem_meridian_stride == 0 {
            return Err("invalid mesh subdivision or BEM stride".into());
        }
        if !(self.band_min_hz > 0.0 && self.band_max_hz > self.band_min_hz) {
            return Err("invalid modal frequency band".into());
        }
        if !(self.clapper_mass_kg > 0.0
            && self.clapper_speed_m_s > 0.0
            && self.clapper_k_n_per_m_alpha > 0.0
            && self.clapper_alpha >= 1.0)
        {
            return Err("invalid clapper contact parameters".into());
        }
        if self.sample_rate_hz == 0 || self.substeps == 0 || !(self.duration_s > 0.0) {
            return Err("invalid audio render parameters".into());
        }
        Ok(())
    }

    /// Return a uniformly scaled geometric copy (radii, heights, wall thicknesses, strike height,
    /// and rim zone height all scaled by `factor`; frequency search band scaled by `1/factor`).
    pub fn scaled(&self, factor: f64) -> Result<Self, String> {
        if !(factor.is_finite() && factor > 0.0) {
            return Err(format!("scale factor must be positive finite, got {factor}"));
        }
        let mut out = self.clone();
        for s in &mut out.stations {
            s.radius_m *= factor;
            s.height_m *= factor;
            s.thickness_m *= factor;
        }
        out.strike_height_m *= factor;
        out.rim_zone_max_height_m *= factor;
        out.band_min_hz /= factor;
        out.band_max_hz /= factor;
        out.validate()?;
        Ok(out)
    }

    /// Return a copy with wall thickness in the rim/soundbow zone (`height_m <= rim_zone_max_height_m`)
    /// scaled by `factor`, with a smooth cosine blend across one station above the zone.
    pub fn with_rim_thickness_scale(&self, factor: f64) -> Result<Self, String> {
        if !(factor.is_finite() && factor > 0.1 && factor < 5.0) {
            return Err(format!(
                "rim thickness scale must lie in (0.1, 5.0), got {factor}"
            ));
        }
        let mut out = self.clone();
        let z_cut = self.rim_zone_max_height_m;
        let z_blend = z_cut * 1.45;
        for s in &mut out.stations {
            let weight = if s.height_m <= z_cut {
                1.0
            } else if s.height_m >= z_blend {
                0.0
            } else {
                let u = (s.height_m - z_cut) / (z_blend - z_cut);
                0.5 * (1.0 + det::cos(PI * u))
            };
            s.thickness_m *= 1.0 + weight * (factor - 1.0);
        }
        out.validate()?;
        Ok(out)
    }

    /// Subdivide meridian intervals by `meridian_subdivide` using linear interpolation.
    pub fn subdivided_stations(&self) -> Vec<BellStation> {
        subdivide_stations(&self.stations, self.meridian_subdivide)
    }
}

fn subdivide_stations(stations: &[BellStation], sub: usize) -> Vec<BellStation> {
    if sub <= 1 {
        return stations.to_vec();
    }
    let mut out = Vec::with_capacity((stations.len() - 1) * sub + 1);
    for w in stations.windows(2) {
        let (a, b) = (w[0], w[1]);
        for k in 0..sub {
            let t = (k as f64) / (sub as f64);
            out.push(BellStation {
                radius_m: a.radius_m + t * (b.radius_m - a.radius_m),
                height_m: a.height_m + t * (b.height_m - a.height_m),
                thickness_m: a.thickness_m + t * (b.thickness_m - a.thickness_m),
            });
        }
    }
    if let Some(&last) = stations.last() {
        out.push(last);
    }
    out
}

fn parse_f64(s: &str, field: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|e| format!("invalid f64 for `{field}` (`{s}`): {e}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite f64 for `{field}`"));
    }
    Ok(v)
}

fn parse_usize(s: &str, field: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|e| format!("invalid usize for `{field}` (`{s}`): {e}"))
}

fn read_matdb_scalar(text: &str, property: &str) -> Result<f64, String> {
    for line in text.lines() {
        let mut fields = line.split('\t');
        if fields.next() == Some("scalar") && fields.nth(2) == Some(property) {
            let val = fields
                .next()
                .ok_or_else(|| format!("missing scalar value for `{property}`"))?;
            return parse_f64(val, property);
        }
    }
    Err(format!(
        "property `{property}` not found in bronze loss pack"
    ))
}

/// Outward unit nodal directors computed as area-weighted averages of incident facet normals.
pub fn outward_nodal_directors(mesh: &ShellMesh) -> Result<Vec<[f64; 3]>, String> {
    let mut acc = vec![[0.0_f64; 3]; mesh.nodes.len()];
    for (e, tri) in mesh.tris.iter().enumerate() {
        let facet = mesh
            .facet(e)
            .map_err(|err| format!("shell facet {e}: {err:?}"))?;
        let n = facet.frame[2];
        let a = facet.area_m2;
        for &node in tri {
            acc[node][0] += a * n[0];
            acc[node][1] += a * n[1];
            acc[node][2] += a * n[2];
        }
    }
    let mut out = Vec::with_capacity(mesh.nodes.len());
    for (i, v) in acc.into_iter().enumerate() {
        let len = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if !(len.is_finite() && len > 0.0) {
            return Err(format!("degenerate nodal director at node {i}"));
        }
        out.push([v[0] / len, v[1] / len, v[2] / len]);
    }
    Ok(out)
}

/// Assembled bell shell, solved eigenmodes, and classified partials.
pub struct BellStructure {
    pub stations: Vec<BellStation>,
    pub azimuths: usize,
    pub shell: ProfileShell,
    pub directors: Vec<[f64; 3]>,
    pub model: MitcShellModel,
    pub modes: Vec<ModePair>,
    pub classified: Vec<ClassifiedMode>,
    pub partials: Vec<ClassifiedPartial>,
    pub wall_s: f64,
}

/// Classification of one individual eigenvector.
#[derive(Clone, Debug)]
pub struct ClassifiedMode {
    pub mode_index: usize,
    pub freq_hz: f64,
    pub freq_uncertainty_hz: f64,
    /// Dominant azimuthal nodal-meridian count `m` (`2m` nodes around lip).
    pub m: usize,
    /// Fraction of normal modal energy in harmonic `m` (in `[0, 1]`).
    pub azimuthal_purity: f64,
    /// Count of radial/normal sign changes along the meridian below the shoulder.
    pub nodal_circles: usize,
    /// Ordinal index among distinct doublets/singlets of the same `m` (0 = lowest `m` mode).
    pub m_ordinal: usize,
    /// Assigned partial name (e.g. `"hum"`, `"prime"`, `"tierce"`, `"quint"`, `"nominal"`), if matched.
    pub partial_name: Option<String>,
}

/// A physical bell partial (doublet pair for `m >= 1`, or singlet for `m == 0`).
#[derive(Clone, Debug)]
pub struct ClassifiedPartial {
    pub label: String,
    pub m: usize,
    pub m_ordinal: usize,
    pub nodal_circles: usize,
    pub mode_indices: Vec<usize>,
    pub freq_hz: f64,
    pub doublet_split_cents: f64,
    pub reference_hz: Option<f64>,
    pub error_cents: Option<f64>,
}

/// Assemble the revolved variable-thickness MITC3+ bell shell, solve all modes in the card's
/// band, and classify every mode by its 3-D azimuthal/meridional eigenvector shape.
pub fn solve_bell_modes(card: &BellCard) -> Result<BellStructure, String> {
    let started = Instant::now();
    let stations = card.subdivided_stations();
    let prof_stations: Vec<ProfileStation> = stations
        .iter()
        .map(|s| ProfileStation {
            radius_m: s.radius_m,
            height_m: s.height_m,
            thickness_m: s.thickness_m,
        })
        .collect();
    let n_nodes_est = stations.len() * card.azimuths;
    let n_tris_est = 2 * (stations.len() - 1) * card.azimuths;
    let shell = revolve(
        &prof_stations,
        card.azimuths,
        card.bronze_youngs_pa,
        card.bronze_poisson,
        card.bronze_density_kg_m3,
        &[],
        &[],
        ProfileBudget {
            max_nodes: n_nodes_est + 64,
            max_triangles: n_tris_est + 64,
            max_feature_evaluations: 1024,
        },
    )
    .map_err(|e| format!("revolve bell profile: {e:?}"))?;

    let dir_vecs = outward_nodal_directors(&shell.mesh)?;
    let directors = NodalDirectors::new(&shell.mesh, dir_vecs.clone(), 0.40)
        .map_err(|e| format!("bell nodal directors: {e:?}"))?;

    let g_mod = card.bronze_youngs_pa / (2.0 * (1.0 + card.bronze_poisson));
    let mut sections = Vec::with_capacity(shell.mesh.tris.len());
    for tri in &shell.mesh.tris {
        let h = (shell.nodal_thickness_m[tri[0]]
            + shell.nodal_thickness_m[tri[1]]
            + shell.nodal_thickness_m[tri[2]])
            / 3.0;
        let sec = ShearShellSection::from_orthotropic_solid(
            card.bronze_youngs_pa,
            card.bronze_youngs_pa,
            card.bronze_poisson,
            g_mod,
            g_mod,
            g_mod,
            h,
            card.bronze_density_kg_m3,
            0.0,
            SHEAR_CORRECTION_KAPPA,
        )
        .map_err(|e| format!("bell MITC3+ section: {e:?}"))?;
        sections.push(sec);
    }

    // Clamp the crown ring (headstock attachment).
    let constraints: Vec<ShellConstraint> = shell
        .inner_nodes
        .iter()
        .map(|&node| ShellConstraint {
            node,
            mask: [true; 6],
            frame: ConstraintFrame::Global,
        })
        .collect();

    let model = assemble_mitc3p(
        &shell.mesh,
        &directors,
        &sections,
        &constraints,
        ShellMass::Consistent,
        MitcBudget {
            max_nodes: shell.mesh.nodes.len(),
            max_triangles: shell.mesh.tris.len(),
        },
        DRILLING_ALPHA,
        || false,
    )
    .map_err(|e| format!("assemble MITC3+ bell: {e:?}"))?;

    let w_min = TAU * card.band_min_hz;
    let w_max = TAU * card.band_max_hz;
    let opts = SliceOptions::default();
    let report = modes_shell(model.pencil(), (w_min * w_min, w_max * w_max), &opts)
        .map_err(|e| format!("solve bell modes: {e:?}"))?;

    let (classified, partials) = classify_bell_modes(
        &stations,
        card.azimuths,
        &dir_vecs,
        model.pencil().dof_map.as_slice(),
        &report.modes,
        &card.references,
    );

    Ok(BellStructure {
        stations,
        azimuths: card.azimuths,
        shell,
        directors: dir_vecs,
        model,
        modes: report.modes,
        classified,
        partials,
        wall_s: started.elapsed().as_secs_f64(),
    })
}

/// Extract the physical 3-D translational displacement `[ux, uy, uz]` at `node` from a reduced mode vector.
fn mode_node_disp(dof_map: &[Option<usize>], phi: &[f64], node: usize) -> [f64; 3] {
    let mut u = [0.0; 3];
    for c in 0..3 {
        if let Some(idx) = dof_map[6 * node + c] {
            u[c] = phi[idx];
        }
    }
    u
}

/// Classify all computed eigenvectors by azimuthal Fourier harmonic `m` and meridional nodal circles,
/// pair degenerate doublets, and compare the five canonical Simpson partials against any card references.
fn classify_bell_modes(
    stations: &[BellStation],
    azimuths: usize,
    directors: &[[f64; 3]],
    dof_map: &[Option<usize>],
    modes: &[ModePair],
    references: &[ReferencePartial],
) -> (Vec<ClassifiedMode>, Vec<ClassifiedPartial>) {
    let n_st = stations.len();
    let max_m = (azimuths / 2).min(10);

    let mut raw: Vec<ClassifiedMode> = Vec::with_capacity(modes.len());
    for (idx, mode) in modes.iter().enumerate() {
        let freq_hz = det::sqrt(mode.lambda.max(0.0)) / TAU;
        let freq_uncertainty_hz = if mode.lambda > 0.0 {
            mode.residual / (2.0 * TAU * det::sqrt(mode.lambda))
        } else {
            0.0
        };

        // Compute azimuthal Fourier spectrum of outward-normal displacement over all stations.
        let mut power = vec![0.0_f64; max_m + 1];
        let mut station_amp: Vec<Vec<(f64, f64)>> = vec![vec![(0.0, 0.0); n_st]; max_m + 1];
        for j in 0..n_st {
            for i in 0..azimuths {
                let node = j * azimuths + i;
                let u = mode_node_disp(dof_map, &mode.phi, node);
                let n = directors[node];
                let un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
                let theta = TAU * (i as f64) / (azimuths as f64);
                for m in 0..=max_m {
                    let ang = (m as f64) * theta;
                    station_amp[m][j].0 += un * det::cos(ang);
                    station_amp[m][j].1 += un * det::sin(ang);
                }
            }
            for m in 0..=max_m {
                let (c, s) = station_amp[m][j];
                let weight = if m == 0 || 2 * m == azimuths { 1.0 } else { 2.0 };
                power[m] += weight * (c * c + s * s);
            }
        }
        let total_power: f64 = power.iter().sum();
        let (best_m, best_pow) = power
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        let azimuthal_purity = if total_power > 0.0 {
            best_pow / total_power
        } else {
            0.0
        };

        // Project harmonic `best_m` onto its dominant azimuthal phase along the meridian
        // and count sign changes below the clamped crown ring to determine nodal circles.
        let mut phase_re = 0.0_f64;
        let mut phase_im = 0.0_f64;
        for &(c, s) in &station_amp[best_m] {
            if c * c + s * s > phase_re * phase_re + phase_im * phase_im {
                phase_re = c;
                phase_im = s;
            }
        }
        let norm = det::sqrt(phase_re * phase_re + phase_im * phase_im).max(1.0e-30);
        let (pr, pi) = (phase_re / norm, phase_im / norm);
        let profile: Vec<f64> = station_amp[best_m]
            .iter()
            .map(|&(c, s)| c * pr + s * pi)
            .collect();
        let peak = profile.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let threshold = 0.08 * peak;
        let mut nodal_circles = 0usize;
        let mut prev_sign = 0i8;
        // Skip the clamped crown ring (station 0).
        for &val in profile.iter().skip(1) {
            if val.abs() < threshold {
                continue;
            }
            let s = if val > 0.0 { 1i8 } else { -1i8 };
            if prev_sign != 0 && s != prev_sign {
                nodal_circles += 1;
            }
            prev_sign = s;
        }

        raw.push(ClassifiedMode {
            mode_index: idx,
            freq_hz,
            freq_uncertainty_hz,
            m: best_m,
            azimuthal_purity,
            nodal_circles,
            m_ordinal: 0,
            partial_name: None,
        });
    }

    // Group degenerate doublets (same `m >= 1` within 3% relative frequency).
    let mut visited = vec![false; raw.len()];
    let mut m_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut partials: Vec<ClassifiedPartial> = Vec::new();

    for i in 0..raw.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let m = raw[i].m;
        let mut group = vec![i];
        if m >= 1 {
            // Find the closest unpaired partner with the same `m` within 3%.
            let mut best_j = None;
            let mut best_rel = 0.03;
            for j in (i + 1)..raw.len() {
                if !visited[j] && raw[j].m == m {
                    let rel = (raw[j].freq_hz - raw[i].freq_hz).abs() / raw[i].freq_hz.max(1e-9);
                    if rel < best_rel {
                        best_rel = rel;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(j) = best_j {
                visited[j] = true;
                group.push(j);
            }
        }

        let ord = *m_counts.entry(m).or_insert(0);
        *m_counts.get_mut(&m).expect("entry exists") += 1;

        let mean_hz = group.iter().map(|&k| raw[k].freq_hz).sum::<f64>() / (group.len() as f64);
        let split_cents = if group.len() == 2 {
            1200.0 * (det::ln(raw[group[1]].freq_hz / raw[group[0]].freq_hz) / core::f64::consts::LN_2).abs()
        } else {
            0.0
        };
        let nodal_circles = raw[group[0]].nodal_circles;

        // Conventional Western church bell naming (Perrin, Charnley & de Pont 1983):
        //   (m=2, ord=0) -> hum, (m=2, ord=1) -> prime,
        //   (m=3, ord=0) -> tierce, (m=3, ord=1) -> quint,
        //   (m=4, ord=0) -> nominal, (m=5, ord=0) -> superquint, (m=6, ord=0) -> octave_nominal
        let conventional = match (m, ord) {
            (2, 0) => Some("hum"),
            (2, 1) => Some("prime"),
            (3, 0) => Some("tierce"),
            (3, 1) => Some("quint"),
            (4, 0) => Some("nominal"),
            (5, 0) => Some("superquint"),
            (6, 0) => Some("octave_nominal"),
            _ => None,
        };
        let label = conventional
            .map(str::to_string)
            .unwrap_or_else(|| format!("mode_m{m}_k{ord}"));

        for &k in &group {
            raw[k].m_ordinal = ord;
            raw[k].partial_name = conventional.map(str::to_string);
        }

        let reference_hz = references
            .iter()
            .find(|r| r.name == label)
            .map(|r| r.freq_hz);
        let error_cents = reference_hz.map(|r| 1200.0 * det::ln(mean_hz / r) / core::f64::consts::LN_2);

        partials.push(ClassifiedPartial {
            label,
            m,
            m_ordinal: ord,
            nodal_circles,
            mode_indices: group,
            freq_hz: mean_hz,
            doublet_split_cents: split_cents,
            reference_hz,
            error_cents,
        });
    }

    (raw, partials)
}

/// Closed double-walled 3-D acoustic boundary surface built from the bell's midsurface and thickness.
pub struct BellBemSurface {
    pub panels: SpherePanels,
    /// Mapping from each BEM panel to `(structural_node_indices, panel_outward_normal)`.
    panel_nodes: Vec<([usize; 3], [f64; 3])>,
    pub enclosed_volume_m3: f64,
}

/// Build the closed watertight 3-D outer+inner+lip+crown surface mesh of the bell wall for
/// Burton-Miller exterior Helmholtz BEM. Every triangle is oriented strictly outward into air.
pub fn build_bell_bem_surface(
    card: &BellCard,
    s: &BellStructure,
) -> Result<BellBemSurface, String> {
    let n_st = s.stations.len();
    let stride_m = card.bem_meridian_stride.max(1);
    let mut st_idx: Vec<usize> = (0..n_st).step_by(stride_m).collect();
    if *st_idx.last().unwrap_or(&0) != n_st - 1 {
        st_idx.push(n_st - 1);
    }
    if st_idx.len() < 3 {
        st_idx = (0..n_st).collect();
    }

    // Choose azimuthal indices dividing `s.azimuths` cleanly so every BEM vertex coincides with
    // an exact structural shell vertex (zero interpolation mismatch).
    let az_stride = (s.azimuths / card.bem_azimuths.min(s.azimuths)).max(1);
    let mut az_idx: Vec<usize> = (0..s.azimuths).step_by(az_stride).collect();
    if az_idx.len() < 8 {
        az_idx = (0..s.azimuths).collect();
    }
    let n_s = st_idx.len();
    let n_a = az_idx.len();

    let node_of = |js: usize, ia: usize| -> usize { st_idx[js] * s.azimuths + az_idx[ia] };
    let outer_pt = |js: usize, ia: usize| -> [f64; 3] {
        let idx = node_of(js, ia);
        let p = s.shell.mesh.nodes[idx];
        let n = s.directors[idx];
        let half_h = 0.5 * s.shell.nodal_thickness_m[idx];
        [
            p[0] + half_h * n[0],
            p[1] + half_h * n[1],
            p[2] + half_h * n[2],
        ]
    };
    let inner_pt = |js: usize, ia: usize| -> [f64; 3] {
        let idx = node_of(js, ia);
        let p = s.shell.mesh.nodes[idx];
        let n = s.directors[idx];
        let half_h = 0.5 * s.shell.nodal_thickness_m[idx];
        [
            p[0] - half_h * n[0],
            p[1] - half_h * n[1],
            p[2] - half_h * n[2],
        ]
    };

    let mut tris: Vec<[[f64; 3]; 3]> = Vec::new();
    let mut panel_nodes: Vec<([usize; 3], [f64; 3])> = Vec::new();

    let mut push_tri = |pts: [[f64; 3]; 3], nodes: [usize; 3]| {
        let ab = [
            pts[1][0] - pts[0][0],
            pts[1][1] - pts[0][1],
            pts[1][2] - pts[0][2],
        ];
        let ac = [
            pts[2][0] - pts[0][0],
            pts[2][1] - pts[0][1],
            pts[2][2] - pts[0][2],
        ];
        let c = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let len = det::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        let normal = [c[0] / len, c[1] / len, c[2] / len];
        tris.push(pts);
        panel_nodes.push((nodes, normal));
    };

    // 1. Outer bell wall (outward normal points radially outward & upward into air).
    for js in 0..(n_s - 1) {
        for ia in 0..n_a {
            let nia = (ia + 1) % n_a;
            let (a, b, c, d) = (
                outer_pt(js, ia),
                outer_pt(js, nia),
                outer_pt(js + 1, ia),
                outer_pt(js + 1, nia),
            );
            let (na, nb, nc, nd) = (
                node_of(js, ia),
                node_of(js, nia),
                node_of(js + 1, ia),
                node_of(js + 1, nia),
            );
            push_tri([a, c, d], [na, nc, nd]);
            push_tri([a, d, b], [na, nd, nb]);
        }
    }

    // 2. Inner bell cavity wall (reversed winding so outward-of-bronze normal points into cavity air).
    for js in 0..(n_s - 1) {
        for ia in 0..n_a {
            let nia = (ia + 1) % n_a;
            let (a, b, c, d) = (
                inner_pt(js, ia),
                inner_pt(js, nia),
                inner_pt(js + 1, ia),
                inner_pt(js + 1, nia),
            );
            let (na, nb, nc, nd) = (
                node_of(js, ia),
                node_of(js, nia),
                node_of(js + 1, ia),
                node_of(js + 1, nia),
            );
            push_tri([a, d, c], [na, nd, nc]);
            push_tri([a, b, d], [na, nb, nd]);
        }
    }

    // 3. Rim lip strip closing outer lip ring to inner lip ring (normal points downward -z into air).
    let last = n_s - 1;
    for ia in 0..n_a {
        let nia = (ia + 1) % n_a;
        let (o0, o1, i0, i1) = (
            outer_pt(last, ia),
            outer_pt(last, nia),
            inner_pt(last, ia),
            inner_pt(last, nia),
        );
        let (n0, n1) = (node_of(last, ia), node_of(last, nia));
        push_tri([o0, i0, i1], [n0, n0, n1]);
        push_tri([o0, i1, o1], [n0, n1, n1]);
    }

    // 4. Closed crown disc caps (outer top face +z and inner ceiling face -z, clamped zero motion).
    let z_crown_out = outer_pt(0, 0)[2];
    let z_crown_in = inner_pt(0, 0)[2];
    let crown_out_center = [0.0, 0.0, z_crown_out];
    let crown_in_center = [0.0, 0.0, z_crown_in];
    let crown_ref = node_of(0, 0);
    for ia in 0..n_a {
        let nia = (ia + 1) % n_a;
        let (n0, n1) = (node_of(0, ia), node_of(0, nia));
        push_tri(
            [crown_out_center, outer_pt(0, ia), outer_pt(0, nia)],
            [crown_ref, n0, n1],
        );
        push_tri(
            [crown_in_center, inner_pt(0, nia), inner_pt(0, ia)],
            [crown_ref, n1, n0],
        );
    }

    // Verify strictly positive enclosed bronze solid volume (guarantees outward orientation everywhere).
    let mut signed_vol6 = 0.0_f64;
    for &[a, b, c] in &tris {
        let bxc = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        signed_vol6 += a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2];
    }
    let enclosed_volume_m3 = signed_vol6 / 6.0;
    if !(enclosed_volume_m3 > 0.0) {
        return Err(format!(
            "bell BEM surface has non-positive enclosed volume {enclosed_volume_m3:.6e} m^3"
        ));
    }

    let panels =
        SpherePanels::from_triangles(tris).map_err(|e| format!("bell BEM panels: {e:?}"))?;
    Ok(BellBemSurface {
        panels,
        panel_nodes,
        enclosed_volume_m3,
    })
}

/// Radiation method actually executed for one mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadiationMethod {
    BurtonMillerBem,
    KirchhoffDoubleSurfaceFallback,
}

impl RadiationMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BurtonMillerBem => "burton-miller-bem",
            Self::KirchhoffDoubleSurfaceFallback => "kirchhoff-3d-fallback",
        }
    }
}

/// Per-mode acoustic transfer and radiation damping receipt.
#[derive(Clone, Debug)]
pub struct ModeRadiation {
    pub mode_index: usize,
    pub freq_hz: f64,
    pub pressure_per_modal_velocity: C64,
    pub radiated_power_w: f64,
    pub zeta_material: f64,
    pub zeta_radiation: f64,
    pub zeta_total: f64,
    pub t60_s: f64,
    pub panels_per_wavelength: f64,
    pub method: RadiationMethod,
}

/// Aggregate acoustic radiation output for all retained modes of a bell.
pub struct BellRadiation {
    pub bem_panels: usize,
    pub enclosed_volume_m3: f64,
    pub modes: Vec<ModeRadiation>,
    pub wall_s: f64,
}

/// Compute per-mode complex receiver pressure transfer `p(r_mic)` and radiation damping
/// `zeta_rad = W_rad / omega` via 3-D Burton-Miller BEM (falling back honestly to thickness-separated
/// 3-D free-space Kirchhoff-Helmholtz dipole integration only when a high-frequency mode exceeds
/// the dense BEM surface's panels-per-wavelength ceiling).
pub fn radiate_bell_modes(card: &BellCard, s: &BellStructure) -> Result<BellRadiation, String> {
    let started = Instant::now();
    let bem = build_bell_bem_surface(card, s)?;
    let medium = Medium {
        density: card.air_density_kg_m3,
        sound_speed: card.air_sound_speed_m_s,
    };
    let dof_map = s.model.pencil().dof_map.as_slice();
    let n_panels = bem.panel_nodes.len();
    let zeta_mat = 0.5 * card.bronze_loss_factor;

    // Precompute normal velocity vectors on every BEM panel for every mode.
    let vel_fields: Vec<Vec<C64>> = s
        .modes
        .iter()
        .map(|mode| {
            bem.panel_nodes
                .iter()
                .map(|&(nodes, normal)| {
                    let mut v_avg = [0.0; 3];
                    for &node in &nodes {
                        let u = mode_node_disp(dof_map, &mode.phi, node);
                        v_avg[0] += u[0] / 3.0;
                        v_avg[1] += u[1] / 3.0;
                        v_avg[2] += u[2] / 3.0;
                    }
                    let vn = v_avg[0] * normal[0] + v_avg[1] * normal[1] + v_avg[2] * normal[2];
                    C64::from_re(vn)
                })
                .collect()
        })
        .collect();

    let mut mode_rad: Vec<Option<ModeRadiation>> = vec![None; s.modes.len()];

    let far_dirs = sphere_quadrature_directions(16, 32);

    // Solve each partial doublet together in one shared Burton-Miller LU factorization!
    with_dense_workers(MAX_DENSE_BEM_WORKERS, || -> Result<(), String> {
        for partial in &s.partials {
            let f_hz = partial.freq_hz;
            let omega = TAU * f_hz;
            let k = omega / medium.sound_speed;
            let batch_slices: Vec<&[C64]> = partial
                .mode_indices
                .iter()
                .map(|&idx| vel_fields[idx].as_slice())
                .collect();

            match solve_radiation_batch(
                &bem.panels,
                k,
                medium,
                &batch_slices,
                Formulation::BurtonMiller,
            ) {
                Ok(sols) => {
                    for (&mode_idx, sol) in partial.mode_indices.iter().zip(sols.iter()) {
                        let p = exterior_pressure_at_points(
                            &bem.panels,
                            sol,
                            medium,
                            &[card.receiver_m],
                        )
                        .map_err(|e| format!("BEM exterior pressure at {f_hz:.1} Hz: {e:?}"))?[0];
                        // Compute manifestly non-negative radiated power via the BEM far-field
                        // amplitude F(u): W = (1 / (2 rho c)) oint |F(u)|^2 dOmega.
                        // Unlike the surface dot product (which suffers reactive cancellation on
                        // thin-walled low-ka quadrupole modes), far-field integration is strictly >= 0.
                        let f_vals = far_field(&bem.panels, sol, medium, &far_dirs.0);
                        let w_rad = f_vals
                            .iter()
                            .map(|f| f.re * f.re + f.im * f.im)
                            .sum::<f64>()
                            * far_dirs.1
                            / (2.0 * medium.density * medium.sound_speed);
                        let m_omega = TAU * s.classified[mode_idx].freq_hz;
                        let zeta_rad = w_rad / m_omega;
                        let zeta_tot = zeta_mat + zeta_rad;
                        let t60_s = det::ln(1000.0) / (zeta_tot * m_omega);
                        mode_rad[mode_idx] = Some(ModeRadiation {
                            mode_index: mode_idx,
                            freq_hz: s.classified[mode_idx].freq_hz,
                            pressure_per_modal_velocity: p,
                            radiated_power_w: w_rad,
                            zeta_material: zeta_mat,
                            zeta_radiation: zeta_rad,
                            zeta_total: zeta_tot,
                            t60_s,
                            panels_per_wavelength: sol.panels_per_wavelength,
                            method: RadiationMethod::BurtonMillerBem,
                        });
                    }
                }
                Err(HelmholtzError::TooCoarse { .. }) => {
                    // Explicit thickness-separated 3-D Kirchhoff-Helmholtz fallback for high modes
                    // above the dense BEM mesh resolution cap.
                    for &mode_idx in &partial.mode_indices {
                        let m_freq = s.classified[mode_idx].freq_hz;
                        let m_omega = TAU * m_freq;
                        let m_k = m_omega / medium.sound_speed;
                        let (p, w_rad) = kirchhoff_3d_double_surface(
                            &bem.panels,
                            &vel_fields[mode_idx],
                            m_k,
                            medium,
                            card.receiver_m,
                        );
                        let zeta_rad = w_rad.max(0.0) / m_omega;
                        let zeta_tot = zeta_mat + zeta_rad;
                        let t60_s = det::ln(1000.0) / (zeta_tot * m_omega);
                        mode_rad[mode_idx] = Some(ModeRadiation {
                            mode_index: mode_idx,
                            freq_hz: m_freq,
                            pressure_per_modal_velocity: p,
                            radiated_power_w: w_rad,
                            zeta_material: zeta_mat,
                            zeta_radiation: zeta_rad,
                            zeta_total: zeta_tot,
                            t60_s,
                            panels_per_wavelength: 0.0,
                            method: RadiationMethod::KirchhoffDoubleSurfaceFallback,
                        });
                    }
                }
                Err(e) => {
                    return Err(format!(
                        "Burton-Miller BEM failed at {f_hz:.1} Hz ({n_panels} panels): {e:?}"
                    ));
                }
            }
        }
        Ok(())
    })?;

    let modes: Vec<ModeRadiation> = mode_rad
        .into_iter()
        .map(|opt| opt.ok_or_else(|| "internal error: missing mode radiation".to_string()))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(BellRadiation {
        bem_panels: n_panels,
        enclosed_volume_m3: bem.enclosed_volume_m3,
        modes,
        wall_s: started.elapsed().as_secs_f64(),
    })
}

/// Equal-solid-angle midpoint quadrature directions on the unit sphere `S^2`.
fn sphere_quadrature_directions(n_th: usize, n_ph: usize) -> (Vec<[f64; 3]>, f64) {
    let d_cos = 2.0 / (n_th as f64);
    let d_ph = TAU / (n_ph as f64);
    let d_omega = d_cos * d_ph;
    let mut dirs = Vec::with_capacity(n_th * n_ph);
    for it in 0..n_th {
        let cos_t = -1.0 + (it as f64 + 0.5) * d_cos;
        let sin_t = det::sqrt((1.0 - cos_t * cos_t).max(0.0));
        for ip in 0..n_ph {
            let ph = (ip as f64 + 0.5) * d_ph;
            dirs.push([sin_t * det::cos(ph), sin_t * det::sin(ph), cos_t]);
        }
    }
    (dirs, d_omega)
}

/// Free-space thickness-separated double-surface monopole radiation integral
/// `p(r) = -i omega rho / (4 pi) sum_j v_n,j A_j exp(i k R_j) / R_j` (exp(-i omega t) convention)
/// and far-field sphere quadrature for radiated power `W_rad = 1/(2 rho c) oint |p_inf|^2 dOmega`.
fn kirchhoff_3d_double_surface(
    panels: &SpherePanels,
    vel: &[C64],
    k: f64,
    medium: Medium,
    receiver: [f64; 3],
) -> (C64, f64) {
    let omega = k * medium.sound_speed;
    let coeff = C64::new(0.0, -omega * medium.density / (4.0 * PI));
    let centroids = panels.centroids();
    let areas = panels.areas();

    let mut p_rx = C64::ZERO;
    for ((&c, &a), &v) in centroids.iter().zip(areas.iter()).zip(vel.iter()) {
        let dx = receiver[0] - c[0];
        let dy = receiver[1] - c[1];
        let dz = receiver[2] - c[2];
        let r = det::sqrt(dx * dx + dy * dy + dz * dz).max(1.0e-9);
        let phase = C64::new(det::cos(k * r), det::sin(k * r));
        p_rx = p_rx + coeff * v * C64::from_re(a / r) * phase;
    }

    // 16 x 32 Gauss-midpoint sphere quadrature for far-field radiated power.
    let n_th = 16usize;
    let n_ph = 32usize;
    let d_cos = 2.0 / (n_th as f64);
    let d_ph = TAU / (n_ph as f64);
    let mut power_acc = 0.0_f64;
    for it in 0..n_th {
        let cos_t = -1.0 + (it as f64 + 0.5) * d_cos;
        let sin_t = det::sqrt((1.0 - cos_t * cos_t).max(0.0));
        for ip in 0..n_ph {
            let ph = (ip as f64 + 0.5) * d_ph;
            let u = [sin_t * det::cos(ph), sin_t * det::sin(ph), cos_t];
            let mut f_dir = C64::ZERO;
            for ((&c, &a), &v) in centroids.iter().zip(areas.iter()).zip(vel.iter()) {
                let proj = u[0] * c[0] + u[1] * c[1] + u[2] * c[2];
                let phase = C64::new(det::cos(-k * proj), det::sin(-k * proj));
                f_dir = f_dir + coeff * v * C64::from_re(a) * phase;
            }
            let mag2 = f_dir.re * f_dir.re + f_dir.im * f_dir.im;
            power_acc += mag2 * d_cos * d_ph;
        }
    }
    let w_rad = power_acc / (2.0 * medium.density * medium.sound_speed);
    (p_rx, w_rad)
}

/// Complete struck-bell audio synthesis and energy ledger result.
pub struct BellStrikeResult {
    pub strike_station_index: usize,
    pub strike_node: usize,
    pub strike_position_m: [f64; 3],
    pub samples_pa: Vec<f64>,
    pub force_n: Vec<f64>,
    pub step_hz: u32,
    pub contact_time_s: f64,
    pub peak_force_n: f64,
    pub peak_pa: f64,
    pub rms_pa: f64,
    pub initial_clapper_j: f64,
    pub modal_work_j: f64,
    pub final_kinetic_j: f64,
    pub final_strain_j: f64,
    pub integrated_loss_j: f64,
    pub modal_energy_residual_j: f64,
    pub contact_energy_residual_j: f64,
    pub wall_s: f64,
}

/// Strike the bell at its inner soundbow (`theta = 0`, station closest to `card.strike_height_m`)
/// with the existing Hertz `PowerImpactor` contact law and step all retained shell modes through
/// `ModalAcousticTimeModel`.
pub fn strike_bell(
    card: &BellCard,
    s: &BellStructure,
    rad: &BellRadiation,
) -> Result<BellStrikeResult, String> {
    let started = Instant::now();
    // Pick the meridian station closest to `card.strike_height_m` (excluding clamped crown station 0).
    let (strike_station_index, _) = s
        .stations
        .iter()
        .enumerate()
        .skip(1)
        .min_by(|(_, a), (_, b)| {
            (a.height_m - card.strike_height_m)
                .abs()
                .total_cmp(&(b.height_m - card.strike_height_m).abs())
        })
        .ok_or_else(|| "bell has no non-crown stations to strike".to_string())?;
    let strike_node = strike_station_index * s.azimuths; // azimuth i = 0 (theta = 0, facing +x)
    let strike_pos = s.shell.mesh.nodes[strike_node];
    let strike_dir = s.directors[strike_node]; // outward unit normal (+x, +z) at the soundbow

    let dof_map = s.model.pencil().dof_map.as_slice();
    // Outward normal displacement at the soundbow strike node per unit modal coordinate.
    let projection: Vec<f64> = s
        .modes
        .iter()
        .map(|m| {
            let u = mode_node_disp(dof_map, &m.phi, strike_node);
            u[0] * strike_dir[0] + u[1] * strike_dir[1] + u[2] * strike_dir[2]
        })
        .collect();
    let port = ModalPort::new(&projection)?;

    let modal_modes: Vec<ModalAcousticMode> = rad
        .modes
        .iter()
        .map(|mr| ModalAcousticMode {
            angular_frequency_rad_s: TAU * mr.freq_hz,
            damping_ratio: mr.zeta_total,
            pressure_per_modal_velocity: mr.pressure_per_modal_velocity,
        })
        .collect();

    let step_hz = card
        .sample_rate_hz
        .checked_mul(card.substeps)
        .filter(|&r| r > 0)
        .ok_or_else(|| "sample_rate_hz * substeps overflow".to_string())?;
    let budget = ModalAcousticTimeBudget {
        maximum_abs_displacement_m_sqrt_kg: 100.0,
        ..ModalAcousticTimeBudget::audible_reference()
    };
    let mut model = ModalAcousticTimeModel::try_new(step_hz, modal_modes, budget)
        .map_err(|e| format!("bell modal time model: {e:?}"))?;
    let mut workspace = ModalAcousticWorkspace::new(&model);

    let impactor = PowerImpactor {
        mass_kg: card.clapper_mass_kg,
        speed_m_s: card.clapper_speed_m_s,
        k_n_per_m_alpha: card.clapper_k_n_per_m_alpha,
        alpha: card.clapper_alpha,
    };
    let mut clapper = impactor
        .launch(0.0)
        .map_err(|e| format!("clapper launch: {e}"))?;
    let initial_clapper_j = clapper.kinetic_j();

    let h = 1.0 / f64::from(step_hz);
    let frames = (card.duration_s * f64::from(card.sample_rate_hz)).round() as usize;
    let mut samples_pa = Vec::with_capacity(frames);
    let mut force_n = Vec::new();
    let mut forces = vec![0.0_f64; projection.len()];
    let mut contact_time_s: Option<f64> = None;
    let mut peak_force_n = 0.0_f64;
    let mut work_j = 0.0_f64;
    let mut loss_j = 0.0_f64;
    let mut step = 0usize;
    let mut last_pressure = 0.0_f64;

    for sample in 0..frames {
        for _ in 0..card.substeps {
            let load = if contact_time_s.is_none() {
                let surface = port
                    .displacement(model.states())
                    .map_err(|e| format!("strike displacement: {e}"))?;
                let (pos, spd) = clapper.motion();
                if pos < surface && spd < 0.0 {
                    contact_time_s = Some(step as f64 * h);
                    0.0
                } else {
                    let (next_c, f) = clapper
                        .step(surface, h)
                        .map_err(|e| format!("clapper step: {e}"))?;
                    clapper = next_c;
                    force_n.push(f);
                    f
                }
            } else {
                0.0
            };
            peak_force_n = peak_force_n.max(load);
            port.force_into(load, &mut forces)?;
            let frame = model
                .step_into(&forces, &mut workspace)
                .map_err(|e| format!("bell modal step at sample {sample}: {e:?}"))?;
            last_pressure = frame.observer_pressure_pa;
            work_j += frame.input_work_j;
            loss_j += frame.viscous_dissipation_j;
            step += 1;
        }
        if !last_pressure.is_finite() {
            return Err(format!("nonfinite receiver pressure at sample {sample}"));
        }
        samples_pa.push(last_pressure);
    }

    let contact_time_s =
        contact_time_s.ok_or_else(|| "clapper never separated within render duration".to_string())?;
    let mut final_kinetic_j = 0.0_f64;
    let mut final_strain_j = 0.0_f64;
    for (st, mode) in model.states().iter().zip(model.modes().iter()) {
        final_kinetic_j += 0.5 * st.velocity_m_sqrt_kg_per_s * st.velocity_m_sqrt_kg_per_s;
        let wx = mode.angular_frequency_rad_s * st.displacement_m_sqrt_kg;
        final_strain_j += 0.5 * wx * wx;
    }
    let modal_energy_residual_j = work_j - final_kinetic_j - final_strain_j - loss_j;
    let contact_energy_residual_j = initial_clapper_j - clapper.kinetic_j() - work_j;
    let peak_pa = samples_pa.iter().fold(0.0_f64, |m, &p| m.max(p.abs()));
    let rms_pa =
        det::sqrt(samples_pa.iter().map(|&p| p * p).sum::<f64>() / (samples_pa.len() as f64));

    Ok(BellStrikeResult {
        strike_station_index,
        strike_node,
        strike_position_m: strike_pos,
        samples_pa,
        force_n,
        step_hz,
        contact_time_s,
        peak_force_n,
        peak_pa,
        rms_pa,
        initial_clapper_j,
        modal_work_j: work_j,
        final_kinetic_j,
        final_strain_j,
        integrated_loss_j: loss_j,
        modal_energy_residual_j,
        contact_energy_residual_j,
        wall_s: started.elapsed().as_secs_f64(),
    })
}

/// Format a human-readable & TSV table logging every partial:
/// `mode, (m,n), freq_hz, doublet_split_cents, zeta_mat, zeta_rad, t60_s, radiation_method, ref_hz, error_cents`.
pub fn format_partials_tsv(s: &BellStructure, rad: Option<&BellRadiation>) -> String {
    let mut out = String::from(
        "mode\tm\tm_ordinal\tnodal_circles\tfreq_hz\tdoublet_split_cents\tzeta_mat\tzeta_rad\tt60_s\tradiation_method\tref_hz\terror_cents\n",
    );
    for p in &s.partials {
        let (zm, zr, t60, meth) = if let Some(r) = rad {
            let n = p.mode_indices.len() as f64;
            let zm = p
                .mode_indices
                .iter()
                .map(|&i| r.modes[i].zeta_material)
                .sum::<f64>()
                / n;
            let zr = p
                .mode_indices
                .iter()
                .map(|&i| r.modes[i].zeta_radiation)
                .sum::<f64>()
                / n;
            let t60 = p
                .mode_indices
                .iter()
                .map(|&i| r.modes[i].t60_s)
                .sum::<f64>()
                / n;
            let meth = r.modes[p.mode_indices[0]].method.as_str();
            (
                format!("{zm:.6e}"),
                format!("{zr:.6e}"),
                format!("{t60:.3}"),
                meth.to_string(),
            )
        } else {
            (
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "none".to_string(),
            )
        };
        let ref_s = p
            .reference_hz
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let err_s = p
            .error_cents
            .map_or_else(|| "-".to_string(), |v| format!("{v:+.1}"));
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            p.label,
            p.m,
            p.m_ordinal,
            p.nodal_circles,
            p.freq_hz,
            p.doublet_split_cents,
            zm,
            zr,
            t60,
            meth,
            ref_s,
            err_s
        ));
    }
    out
}

/// Exact Reissner (1946) / Soedel (2004, Eq. 6.9.22) Donnell-Mushtari-Vlasov analytical natural
/// frequency [Hz] for a simply-supported (S2 diaphragm) shallow spherical shell panel of planform
/// `a x b`, radius of curvature `r_curv`, thickness `h`, Young's modulus `e_pa`, Poisson's ratio
/// `nu`, and density `rho`:
/// `omega_{mn}^2 = (D / (rho h)) * ((m pi / a)^2 + (n pi / b)^2)^2 + E / (rho R^2)`.
#[must_use]
pub fn reissner_soedel_shallow_spherical_hz(
    a_m: f64,
    b_m: f64,
    r_curv_m: f64,
    h_m: f64,
    e_pa: f64,
    nu: f64,
    rho: f64,
    m: usize,
    n: usize,
) -> f64 {
    let d_rigidity = e_pa * h_m * h_m * h_m / (12.0 * (1.0 - nu * nu));
    let alpha = (m as f64) * PI / a_m;
    let beta = (n as f64) * PI / b_m;
    let lam2 = alpha * alpha + beta * beta;
    let omega_sq = (d_rigidity / (rho * h_m)) * lam2 * lam2 + e_pa / (rho * r_curv_m * r_curv_m);
    det::sqrt(omega_sq) / TAU
}

/// Assemble and solve the lowest natural frequencies [Hz] of an `a x b` simply-supported (S2)
/// shallow spherical shell panel (`z(x, y) = -(x^2 + y^2) / (2 R)`) with an `nx x ny` MITC3+
/// mesh using the exact same `assemble_mitc3p` + `modes_shell` solver path used for bells.
#[allow(clippy::too_many_arguments)]
pub fn shallow_spherical_panel_s2_frequencies(
    a_m: f64,
    b_m: f64,
    r_curv_m: f64,
    h_m: f64,
    e_pa: f64,
    nu: f64,
    rho: f64,
    nx: usize,
    ny: usize,
    band_hz: (f64, f64),
) -> Result<Vec<f64>, String> {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut dirs = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut constraints = Vec::new();
    for iy in 0..=ny {
        let y = -0.5 * b_m + b_m * (iy as f64) / (ny as f64);
        for ix in 0..=nx {
            let x = -0.5 * a_m + a_m * (ix as f64) / (nx as f64);
            let z = -(x * x + y * y) / (2.0 * r_curv_m);
            let id = nodes.len();
            nodes.push([x, y, z]);
            // Exact unit upward normal to z = -(x^2 + y^2)/(2R): (x/R, y/R, 1) normalized.
            let nx_v = x / r_curv_m;
            let ny_v = y / r_curv_m;
            let len = det::sqrt(nx_v * nx_v + ny_v * ny_v + 1.0);
            dirs.push([nx_v / len, ny_v / len, 1.0 / len]);

            // S2 shear-diaphragm simply supported edges:
            //   on x = +-a/2: v = 0, w = 0 (u free, rotations free)
            //   on y = +-b/2: u = 0, w = 0 (v free, rotations free)
            let on_x = ix == 0 || ix == nx;
            let on_y = iy == 0 || iy == ny;
            if on_x || on_y {
                let mut mask = [false; 6];
                mask[2] = true; // w = 0
                if on_x {
                    mask[1] = true; // tangential v = 0
                }
                if on_y {
                    mask[0] = true; // tangential u = 0
                }
                constraints.push(ShellConstraint {
                    node: id,
                    mask,
                    frame: ConstraintFrame::Global,
                });
            }
        }
    }
    let mut tris = Vec::with_capacity(2 * nx * ny);
    let idx = |ix: usize, iy: usize| iy * (nx + 1) + ix;
    for iy in 0..ny {
        for ix in 0..nx {
            let (a, b, c, d) = (
                idx(ix, iy),
                idx(ix + 1, iy),
                idx(ix, iy + 1),
                idx(ix + 1, iy + 1),
            );
            // Alternate diagonals for mesh symmetry.
            if (ix + iy) % 2 == 0 {
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            } else {
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
    }
    let mesh = ShellMesh::new(nodes, tris).map_err(|e| format!("spherical panel mesh: {e:?}"))?;
    let directors =
        NodalDirectors::new(&mesh, dirs, 0.85).map_err(|e| format!("panel directors: {e:?}"))?;
    let g_mod = e_pa / (2.0 * (1.0 + nu));
    let sec = ShearShellSection::from_orthotropic_solid(
        e_pa,
        e_pa,
        nu,
        g_mod,
        g_mod,
        g_mod,
        h_m,
        rho,
        0.0,
        SHEAR_CORRECTION_KAPPA,
    )
    .map_err(|e| format!("panel section: {e:?}"))?;
    let sections = vec![sec; mesh.tris.len()];
    let model = assemble_mitc3p(
        &mesh,
        &directors,
        &sections,
        &constraints,
        ShellMass::Consistent,
        MitcBudget {
            max_nodes: mesh.nodes.len(),
            max_triangles: mesh.tris.len(),
        },
        DRILLING_ALPHA,
        || false,
    )
    .map_err(|e| format!("assemble panel: {e:?}"))?;
    let w_lo = TAU * band_hz.0;
    let w_hi = TAU * band_hz.1;
    let rep = modes_shell(model.pencil(), (w_lo * w_lo, w_hi * w_hi), &SliceOptions::default())
        .map_err(|e| format!("solve panel modes: {e:?}"))?;
    Ok(rep
        .modes
        .iter()
        .map(|m| det::sqrt(m.lambda.max(0.0)) / TAU)
        .collect())
}

/// End-to-end CLI driver: profile file -> partials table + PCM16/Float32 WAV files + JSON receipt.
///
/// Usage:
///   `bell_strike CARD.bell [--scale S] [--rim-thickness-scale R] [--azimuths N] [--subdivide K] [--modes-only | OUT_DIR]`
pub fn run_cli(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: bell_strike CARD.bell [--scale S] [--rim-thickness-scale R] [--azimuths N] [--subdivide K] [--modes-only | OUT_DIR]";
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        eprintln!("{usage}");
        return Ok(());
    }
    let card_path = PathBuf::from(&args[0]);
    let root = std::env::current_dir()?;
    let mut card = BellCard::load(&card_path, &root)?;

    let mut scale = 1.0_f64;
    let mut rim_scale = 1.0_f64;
    let mut modes_only = false;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--scale" => {
                i += 1;
                scale = parse_f64(args.get(i).ok_or(usage)?, "--scale")?;
            }
            "--rim-thickness-scale" => {
                i += 1;
                rim_scale = parse_f64(args.get(i).ok_or(usage)?, "--rim-thickness-scale")?;
            }
            "--azimuths" => {
                i += 1;
                card.azimuths = parse_usize(args.get(i).ok_or(usage)?, "--azimuths")?;
            }
            "--subdivide" => {
                i += 1;
                card.meridian_subdivide = parse_usize(args.get(i).ok_or(usage)?, "--subdivide")?;
            }
            "--modes-only" => {
                modes_only = true;
            }
            other if !other.starts_with("--") && out_dir.is_none() => {
                out_dir = Some(PathBuf::from(other));
            }
            _ => return Err(usage.into()),
        }
        i += 1;
    }

    if (scale - 1.0).abs() > 0.0 {
        card = card.scaled(scale)?;
    }
    if (rim_scale - 1.0).abs() > 0.0 {
        card = card.with_rim_thickness_scale(rim_scale)?;
    }
    card.validate()?;

    let structure = solve_bell_modes(&card)?;
    if modes_only {
        let table = format_partials_tsv(&structure, None);
        print!("{table}");
        return Ok(());
    }

    let out = out_dir.ok_or_else(|| format!("missing OUT_DIR (or pass --modes-only)\n{usage}"))?;
    std::fs::create_dir_all(&out)?;

    let radiation = radiate_bell_modes(&card, &structure)?;
    let stroke = strike_bell(&card, &structure, &radiation)?;

    let table = format_partials_tsv(&structure, Some(&radiation));
    print!("{table}");
    std::fs::write(out.join(format!("{}-partials.tsv", card.name)), &table)?;

    let (wav16, clipped) = fs_couple::pcm_wav::encode_pcm16_wav(
        &stroke.samples_pa,
        card.sample_rate_hz,
        card.full_scale_pa,
    )
    .map_err(|e| format!("pcm16 wav: {e:?}"))?;
    let wav16_hash = fs_blake3::hash_domain("org.frankensim.bell-strike.wav16.v1", &wav16).to_hex();
    std::fs::write(out.join(format!("{}.wav", card.name)), wav16)?;

    let wav32 = fs_couple::pcm_wav::high_resolution::encode_pressure_wav(
        &stroke.samples_pa,
        card.sample_rate_hz,
        1,
        card.full_scale_pa,
        fs_couple::pcm_wav::high_resolution::Encoding::Float32,
    )
    .map_err(|e| format!("float32 wav: {e:?}"))?;
    let wav32_hash = fs_blake3::hash_domain("org.frankensim.bell-strike.wav32.v1", &wav32).to_hex();
    std::fs::write(out.join(format!("{}-f32.wav", card.name)), wav32)?;

    let mut force_tsv = format!("step_hz\t{}\nstep\tforce_n\n", stroke.step_hz);
    for (idx, &f) in stroke.force_n.iter().enumerate() {
        force_tsv.push_str(&format!("{idx}\t{f}\n"));
    }
    std::fs::write(out.join(format!("{}-force.tsv", card.name)), force_tsv)?;

    let receipt = format!(
        "{{\"suite\":\"bell-strike\",\"bell\":\"{}\",\"card_blake3\":\"{}\",\"loss_pack_blake3\":\"{}\",\
        \"scale\":{scale},\"rim_thickness_scale\":{rim_scale},\
        \"nodes\":{},\"triangles\":{},\"free_dofs\":{},\"computed_mass_kg\":{:.3},\
        \"bem_panels\":{},\"bem_volume_m3\":{:.6e},\"mode_count\":{},\"partial_count\":{},\
        \"contact_time_s\":{:.6e},\"peak_force_n\":{:.3},\"peak_pa\":{:.6e},\"rms_pa\":{:.6e},\
        \"clipped_samples\":{clipped},\"modal_energy_residual_j\":{:.6e},\
        \"contact_energy_residual_j\":{:.6e},\"wav16_blake3\":\"{wav16_hash}\",\
        \"wav32_blake3\":\"{wav32_hash}\",\"solve_wall_s\":{:.3},\"rad_wall_s\":{:.3},\"strike_wall_s\":{:.3}}}\n",
        card.name,
        card.card_blake3,
        card.loss_pack_blake3,
        structure.shell.mesh.nodes.len(),
        structure.shell.mesh.tris.len(),
        structure.model.pencil().free,
        structure.shell.mass_kg,
        radiation.bem_panels,
        radiation.enclosed_volume_m3,
        structure.modes.len(),
        structure.partials.len(),
        stroke.contact_time_s,
        stroke.peak_force_n,
        stroke.peak_pa,
        stroke.rms_pa,
        stroke.modal_energy_residual_j,
        stroke.contact_energy_residual_j,
        structure.wall_s,
        radiation.wall_s,
        stroke.wall_s,
    );
    std::fs::write(out.join(format!("{}-receipt.json", card.name)), &receipt)?;
    eprint!("{receipt}");
    Ok(())
}
