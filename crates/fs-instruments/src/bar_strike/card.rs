//! The bar card: one struck bar as data (geometry, wood, mallet, gas, receiver, render controls).
//!
//! Format `frankensim.bar-card.v1`: a header line, then tab-separated `key value...` rows. `#` starts a
//! comment. Every physical value is expected to carry its source in a `source` row of the card; the
//! parser does not interpret `source`/`note` rows. Paths in the card are relative to the repository root.
use fs_mesh::solid_parts::{DepthProfile, HermiteKnot, ProfileBarSpec, ReferenceState, ThroughHole};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const HEADER: &str = "frankensim.bar-card.v1";

/// The bar's thickness along its length. The cut is on the lower face; the top face stays flat.
#[derive(Clone, Debug, PartialEq)]
pub enum Profile {
    Uniform,
    /// Thickness measurements in metres, with shape-preserving cubic interpolation.
    Stations(DepthProfile),
    /// A straight section of `straight_length_m` centred on the bar, flanked by circular arcs of the
    /// grindstone `stone_radius_m` that rise from `middle_thickness_m` to the full thickness.
    Arc {
        stone_radius_m: f64,
        middle_thickness_m: f64,
        straight_length_m: f64,
    },
}

/// A Helmholtz resonator under the bar: a closed box of `volume_m3` with one opening of `opening_area_m2`
/// in a plate `neck_length_m` thick (the circular neck of the same area; both ends flanged), over which
/// the bar's lower face sits across the interval `wet_x_m` along its length, over its whole width.
#[derive(Clone, Debug, PartialEq)]
pub struct Resonator {
    pub volume_m3: f64,
    pub opening_area_m2: f64,
    pub neck_length_m: f64,
    pub wet_x_m: [f64; 2],
    /// The printed resonance of this resonator alone, for the report only.
    pub measured_hz: Option<f64>,
}

/// The broadband observer's declared fit: complete poles per mode, and the largest relative error allowed
/// on the withheld frequencies, over every mode and frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverRow {
    pub fit_order: usize,
    pub held_out_budget: f64,
    /// `observer_rigid_rows on`: the rigid coordinates the strike drives are heard as well. Absent, they are
    /// silent, as in the narrow-band receiver.
    pub rigid_rows: bool,
}

/// A closed-open tube under the bar's middle: air column from the stopper to the open end, inner radius, and the
/// gap from the plane of the bar's uncut lower face to the mouth. See `tube.rs`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tube {
    pub radius_m: f64,
    pub air_length_m: f64,
    pub gap_m: f64,
    /// How many odd plane-wave modes to carry.
    pub modes: usize,
    /// The optional row `tube_bore_m`: the bore as drawn, points (height above the floor face, radius) [m] joined by
    /// straight lines, from the floor face (height 0) to the mouth (`air_length_m`, at `radius_m`); two points at
    /// one height are a step. Absent, the bore is one cylinder of `radius_m`, as every card before it.
    pub bore: Option<Vec<[f64; 2]>>,
}

#[derive(Clone, Debug)]
pub struct Card {
    pub name: String,
    pub text: String,
    pub length_m: f64,
    pub width_m: f64,
    pub thickness_m: f64,
    pub profile: Profile,
    pub density_kg_m3: f64,
    /// (E_L, E_T, E_R) along the mesh axes (x = length, y = width, z = thickness).
    pub youngs_pa: [f64; 3],
    /// (nu_12, nu_13, nu_23) in the mesh axes.
    pub poisson: [f64; 3],
    /// (G_12, G_23, G_31) in the mesh axes.
    pub shear_pa: [f64; 3],
    /// Grid counts of rung 1 along (x, y, z); rung r uses r times these.
    pub mesh_counts: [usize; 3],
    pub mesh_rungs: Vec<usize>,
    pub band_hz: f64,
    pub windows: usize,
    pub strike_fraction: f64,
    pub receiver_m: [f64; 3],
    pub bem_stride: usize,
    pub gas_path: PathBuf,
    pub loss_path: Option<PathBuf>,
    pub mallet_contact_pack: String,
    pub mallet_contact_path: PathBuf,
    pub mallet_properties_path: PathBuf,
    pub mallet_speed_m_s: f64,
    pub duration_s: f64,
    pub substeps: u32,
    pub rate_hz: u32,
    pub full_scale_pa: f64,
    /// Largest certificate half-width a mode may carry, relative to its eigenvalue. The optional row
    /// `maximum_relative_halfwidth`; absent, 1e-8. It builds the same bar and loosens only what is accepted, so
    /// a card that sets it says so, with the half-width in Hz from the report's `eigen_uncertainty_hz`.
    pub maximum_relative_halfwidth: f64,
    /// Bytes each band window's LDLT factor may take. The optional row `window_factor_gib`, whole GiB in
    /// 1..=8; absent, 1 GiB, as every card before it. A mesh fine enough for a high band's radiation floor
    /// outgrows 1 GiB in its factor; the row raises the cap and nothing else, so the bar and its windows are
    /// the same.
    pub window_factor_bytes: usize,
    /// Bytes the whole band plan may take (`WindowPlan::maximum_bytes`). The optional row `window_budget_gib`,
    /// whole GiB in 16..=64; absent, 16 GiB, as every card before it.
    pub window_budget_bytes: usize,
    /// The optional rows `observer broadband`, `observer_fit_order` and `observer_held_out_budget`: the
    /// receiver is the engine's broadband modal observer. Absent, the narrow-band receiver, as ever.
    pub observer: Option<ObserverRow>,
    /// The optional row `bar_self_radiation on`: each band mode's own radiated power, from the receiver's
    /// Burton-Miller solve, joins its loss as max(W, 0) (`render::bar_modes`). Its loss row must be
    /// measured in vacuum (`render::self_radiation_loss`). Absent, off, as every card before it.
    pub bar_self_radiation: bool,
    /// Printed modal frequencies of the same bar, for the report only (never used to build the bar).
    pub reference_vertical_hz: Vec<f64>,
    pub resonator: Option<Resonator>,
    pub tube: Option<Tube>,
}

impl Profile {
    /// Thickness at distance `x` from the bar's end.
    pub fn thickness(&self, length: f64, full: f64, x: f64) -> f64 {
        match *self {
            Profile::Uniform => full,
            Profile::Stations(ref stations) => stations.depth(x),
            Profile::Arc {
                stone_radius_m: r,
                middle_thickness_m: h_m,
                straight_length_m: s,
            } => {
                let d = (x - 0.5 * length).abs() - 0.5 * s;
                if d <= 0.0 {
                    return h_m;
                }
                let depth = full - h_m;
                let reach = (2.0 * r * depth - depth * depth).max(0.0).sqrt();
                if d >= reach {
                    full
                } else {
                    (h_m + r - (r * r - d * d).sqrt()).min(full)
                }
            }
        }
    }
}

struct Rows(BTreeMap<String, Vec<String>>);

impl Rows {
    fn get(&self, key: &str) -> Result<&[String], String> {
        self.0
            .get(key)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("bar card is missing the row `{key}`"))
    }

    fn number(&self, key: &str) -> Result<f64, String> {
        let v = self.get(key)?;
        if v.len() != 1 {
            return Err(format!("row `{key}` needs exactly one value"));
        }
        parse_f64(key, &v[0])
    }

    fn numbers<const N: usize>(&self, key: &str) -> Result<[f64; N], String> {
        let v = self.get(key)?;
        if v.len() != N {
            return Err(format!("row `{key}` needs exactly {N} values"));
        }
        let mut out = [0.0; N];
        for (slot, text) in out.iter_mut().zip(v) {
            *slot = parse_f64(key, text)?;
        }
        Ok(out)
    }

    fn count(&self, key: &str) -> Result<usize, String> {
        let x = self.number(key)?;
        if x.fract() != 0.0 || x < 1.0 {
            return Err(format!("row `{key}` must be a positive integer"));
        }
        Ok(x as usize)
    }

    fn text(&self, key: &str) -> Result<&str, String> {
        let v = self.get(key)?;
        if v.len() != 1 {
            return Err(format!("row `{key}` needs exactly one value"));
        }
        Ok(&v[0])
    }
}

fn parse_f64(key: &str, text: &str) -> Result<f64, String> {
    let x: f64 = text
        .parse()
        .map_err(|_| format!("row `{key}`: `{text}` is not a number"))?;
    if x.is_finite() {
        Ok(x)
    } else {
        Err(format!("row `{key}`: `{text}` is not finite"))
    }
}

/// Whole GiB as bytes, refused outside `low..=high`.
fn gib(n: usize, key: &str, low: usize, high: usize) -> Result<usize, String> {
    if (low..=high).contains(&n) {
        Ok(n << 30)
    } else {
        Err(format!("row `{key}` must lie in {low}..={high}"))
    }
}

/// One `scalar` row of a matdb properties file, converted to SI by its unit column. Only units whose factor
/// is exact are accepted; anything else is refused rather than guessed.
pub fn pack_scalar(path: &Path, property: &str) -> Result<f64, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    scalar_from_text(path, &text, property)
}

fn scalar_from_text(path: &Path, text: &str, property: &str) -> Result<f64, String> {
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.first() != Some(&"scalar") || f.get(3) != Some(&property) {
            continue;
        }
        let value: f64 = f
            .get(4)
            .and_then(|v| v.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("{}: `{property}` is not a finite number", path.display()))?;
        let factor = match f.get(5).copied() {
            Some("Pa" | "kg/m3" | "1") => 1.0,
            Some("MPa") => 1e6,
            Some("GPa") => 1e9,
            other => {
                return Err(format!(
                    "{}: `{property}` has unit {other:?}, which the bar card does not convert",
                    path.display()
                ));
            }
        };
        return Ok(value * factor);
    }
    Err(format!("{}: no scalar `{property}`", path.display()))
}

impl Rows {
    fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
        if lines.next().map(str::trim) != Some(HEADER) {
            return Err(format!("bar card must start with `{HEADER}`"));
        }
        let mut rows = BTreeMap::new();
        for line in lines {
            let mut fields = line.split('\t').map(str::trim);
            let key = fields.next().unwrap_or_default().to_string();
            if rows
                .insert(key.clone(), fields.map(str::to_string).collect())
                .is_some()
            {
                return Err(format!("row `{key}` appears twice"));
            }
        }
        Ok(Self(rows))
    }

    fn stations(&self) -> Result<ProfileBarSpec, String> {
        if self.text("profile")? != "stations" || self.0.contains_key("profile_arc") {
            return Err("station geometry requires `profile stations` without `profile_arc`".into());
        }
        if self.text("reference_state")? != "unloaded" {
            return Err("a free bar requires `reference_state unloaded`".into());
        }
        let length_m = self.number("length_m")?;
        let width_m = self.number("width_m")?;
        let full = self.number("thickness_m")?;
        let cells = self.get("profile_stations_m")?;
        if cells.len() < 4 || cells.len() % 2 != 0 {
            return Err("profile_stations_m needs at least two (x, thickness) pairs".into());
        }
        let mut knots = Vec::with_capacity(cells.len() / 2);
        for pair in cells.chunks_exact(2) {
            let x_m = parse_f64("profile_stations_m", &pair[0])?;
            let depth_m = parse_f64("profile_stations_m", &pair[1])?;
            if !(depth_m > 0.0 && depth_m <= full) {
                return Err("profile_stations_m thickness must lie in (0, thickness_m]".into());
            }
            knots.push(HermiteKnot { x_m, depth_m, slope: 0.0 });
        }
        if knots[0].x_m != 0.0 || knots[knots.len() - 1].x_m != length_m
            || knots.windows(2).any(|p| p[0].x_m >= p[1].x_m)
        {
            return Err("profile_stations_m must increase strictly from 0 to length_m".into());
        }
        // Flat end tangents. At an interior point the harmonic mean is at most
        // twice either adjacent secant in magnitude. Never overshoot a measured cut.
        let secant = |a: HermiteKnot, b: HermiteKnot| (b.depth_m - a.depth_m) / (b.x_m - a.x_m);
        for i in 1..knots.len() - 1 {
            let a = secant(knots[i - 1], knots[i]);
            let b = secant(knots[i], knots[i + 1]);
            if a.is_sign_positive() == b.is_sign_positive() && a != 0.0 && b != 0.0 {
                knots[i].slope = 2.0 / (a.recip() + b.recip());
            }
        }
        let holes = self.get("through_holes_m")?;
        let mut through_holes = Vec::new();
        if holes != ["none"] {
            if holes.is_empty() || holes.len() % 3 != 0 {
                return Err("through_holes_m needs (x, z, radius) triples or `none`".into());
            }
            for triple in holes.chunks_exact(3) {
                through_holes.push(ThroughHole {
                    x_m: parse_f64("through_holes_m", &triple[0])?,
                    z_m: parse_f64("through_holes_m", &triple[1])?,
                    radius_m: parse_f64("through_holes_m", &triple[2])?,
                });
            }
        }
        Ok(ProfileBarSpec {
            length_m, width_m, depth_profile: DepthProfile { knots }, through_holes,
            reference_state: Some(ReferenceState::Unloaded),
        })
    }
}

/// Read just the measured geometry of a bar. The flat striking face is z = 0.
/// Pass to `fs_mesh::solid_parts::profile_bar` for bore clearance and mesh checks.
pub fn station_geometry(text: &str) -> Result<ProfileBarSpec, String> {
    Rows::parse(text)?.stations()
}

impl Card {
    /// Read and validate a card; `root` resolves the card's relative paths.
    pub fn load(path: &Path, root: &Path) -> Result<Card, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Card::parse(&text, root)
    }

    pub fn parse(text: &str, root: &Path) -> Result<Card, String> {
        Self::parse_recorded(text, root, &mut super::Inputs::new())
    }

    pub(super) fn parse_recorded(
        text: &str,
        root: &Path,
        inputs: &mut super::Inputs,
    ) -> Result<Card, String> {
        inputs.insert("card", fs_blake3::hash_bytes(text.as_bytes()).to_hex());
        let rows = Rows::parse(text)?;
        let length_m = rows.number("length_m")?;
        let width_m = rows.number("width_m")?;
        let thickness_m = rows.number("thickness_m")?;
        let kind = rows.text("profile")?;
        if kind != "stations" && (rows.0.contains_key("profile_stations_m") || rows.0.contains_key("through_holes_m")) {
            return Err("profile_stations_m and through_holes_m require `profile stations`".into());
        }
        let profile = match kind {
            "uniform" => Profile::Uniform,
            "stations" => {
                let spec = rows.stations()?;
                if !spec.through_holes.is_empty() {
                    return Err("through_holes_m requires --solid: the structured strike mesh cannot represent holes".into());
                }
                Profile::Stations(spec.depth_profile)
            }
            "arc" => {
                let p = rows.numbers::<3>("profile_arc")?;
                Profile::Arc {
                    stone_radius_m: p[0],
                    middle_thickness_m: p[1],
                    straight_length_m: p[2],
                }
            }
            other => return Err(format!("profile must be `uniform`, `arc` or `stations`, got {other:?}")),
        };
        // The wood is three cited packs, never numbers typed into the card: the density's pack, the
        // longitudinal modulus' pack and the pack whose Handbook ratios stand in for the unmeasured ones.
        let mut wood = |role, property| {
            let path = root.join(rows.text(role)?);
            let source = super::read_input(inputs, role, &path)?;
            scalar_from_text(&path, &source, property)
        };
        let density_kg_m3 = wood("wood_density", "density")?;
        let e_l = wood("wood_youngs_longitudinal", "young_modulus_longitudinal")?;
        let ratios_pack = root.join(rows.text("wood_ratios")?);
        let ratios = super::read_input(inputs, "wood_ratios", &ratios_pack)?;
        let ratio = |property: &str| scalar_from_text(&ratios_pack, &ratios, property);
        // Mesh axes: x = length (L), y = width (T), z = thickness (R), as in Rucz et al. Sec. III.A.
        let youngs_pa = [e_l, e_l * ratio("et_over_el")?, e_l * ratio("er_over_el")?];
        let poisson = [ratio("nu_lt")?, ratio("nu_lr")?, ratio("nu_tr")?];
        let shear_pa = [
            e_l * ratio("glt_over_el")?,
            e_l * ratio("grt_over_el")?,
            e_l * ratio("glr_over_el")?,
        ];
        let card = Card {
            name: rows.text("name")?.to_string(),
            text: text.to_string(),
            length_m,
            width_m,
            thickness_m,
            profile,
            density_kg_m3,
            youngs_pa,
            poisson,
            shear_pa,
            mesh_counts: {
                let c = rows.numbers::<3>("mesh_counts")?;
                [c[0] as usize, c[1] as usize, c[2] as usize]
            },
            mesh_rungs: rows
                .get("mesh_rungs")?
                .iter()
                .map(|r| r.parse::<usize>().map_err(|_| format!("bad rung `{r}`")))
                .collect::<Result<_, _>>()?,
            band_hz: rows.number("band_hz")?,
            windows: rows.count("windows")?,
            strike_fraction: rows.number("strike_fraction")?,
            receiver_m: rows.numbers::<3>("receiver_m")?,
            bem_stride: rows.count("bem_stride")?,
            gas_path: root.join(rows.text("gas")?),
            loss_path: match rows.text("loss")? {
                "none" => None,
                p => Some(root.join(p)),
            },
            mallet_contact_pack: rows.text("mallet_contact_pack")?.to_string(),
            mallet_contact_path: root.join(rows.text("mallet_contact")?),
            mallet_properties_path: root.join(rows.text("mallet_properties")?),
            mallet_speed_m_s: rows.number("mallet_speed_m_s")?,
            duration_s: rows.number("duration_s")?,
            substeps: rows.count("substeps")? as u32,
            rate_hz: rows.count("rate_hz")? as u32,
            full_scale_pa: rows.number("full_scale_pa")?,
            maximum_relative_halfwidth: match rows.get("maximum_relative_halfwidth") {
                Err(_) => 1e-8,
                Ok(_) => rows.number("maximum_relative_halfwidth")?,
            },
            window_factor_bytes: match rows.get("window_factor_gib") {
                Err(_) => 1 << 30,
                Ok(_) => gib(rows.count("window_factor_gib")?, "window_factor_gib", 1, 8)?,
            },
            window_budget_bytes: match rows.get("window_budget_gib") {
                Err(_) => 16 << 30,
                Ok(_) => gib(
                    rows.count("window_budget_gib")?,
                    "window_budget_gib",
                    16,
                    64,
                )?,
            },
            observer: match rows.get("observer") {
                Err(_) => None,
                Ok(kind) if kind.first().map(String::as_str) == Some("broadband") => {
                    Some(ObserverRow {
                        fit_order: rows.count("observer_fit_order")?,
                        held_out_budget: rows.number("observer_held_out_budget")?,
                        rigid_rows: match rows.get("observer_rigid_rows") {
                            Err(_) => false,
                            Ok(v) if v.first().map(String::as_str) == Some("on") => true,
                            Ok(_) => return Err("observer_rigid_rows must be `on`".into()),
                        },
                    })
                }
                Ok(_) => return Err("observer must be `broadband`".into()),
            },
            bar_self_radiation: match rows.get("bar_self_radiation") {
                Err(_) => false,
                Ok([on]) if on == "on" => true,
                Ok(_) => return Err("bar_self_radiation must be `on`".into()),
            },
            reference_vertical_hz: rows
                .get("reference_vertical_hz")
                .map(|v| v.iter().filter_map(|x| x.parse().ok()).collect())
                .unwrap_or_default(),
            resonator: match rows.get("resonator") {
                Err(_) => None,
                Ok(kind) if kind.first().map(String::as_str) == Some("helmholtz") => {
                    Some(Resonator {
                        volume_m3: rows.number("resonator_volume_m3")?,
                        opening_area_m2: rows.number("resonator_opening_area_m2")?,
                        neck_length_m: rows.number("resonator_neck_length_m")?,
                        wet_x_m: rows.numbers::<2>("resonator_wet_x_m")?,
                        measured_hz: rows.number("resonator_measured_hz").ok(),
                    })
                }
                Ok(_) => return Err("resonator must be `helmholtz`".into()),
            },
            tube: match rows.get("tube") {
                Err(_) => None,
                Ok(kind) if kind.first().map(String::as_str) == Some("closed_open") => Some(Tube {
                    radius_m: rows.number("tube_radius_m")?,
                    air_length_m: rows.number("tube_air_length_m")?,
                    gap_m: rows.number("tube_gap_m")?,
                    modes: rows.count("tube_modes")?,
                    bore: match rows.get("tube_bore_m") {
                        Err(_) => None,
                        Ok(v) if v.len() >= 4 && v.len() % 2 == 0 => Some(
                            v.chunks(2)
                                .map(|p| {
                                    Ok([
                                        parse_f64("tube_bore_m", &p[0])?,
                                        parse_f64("tube_bore_m", &p[1])?,
                                    ])
                                })
                                .collect::<Result<Vec<_>, String>>()?,
                        ),
                        Ok(_) => {
                            return Err(
                                "row `tube_bore_m` needs two or more points, each a height and a radius"
                                    .into(),
                            );
                        }
                    },
                }),
                Ok(_) => return Err("tube must be `closed_open`".into()),
            },
        };
        card.validate()?;
        Ok(card)
    }

    fn validate(&self) -> Result<(), String> {
        let positive = [
            ("length_m", self.length_m),
            ("width_m", self.width_m),
            ("thickness_m", self.thickness_m),
            ("density_kg_m3", self.density_kg_m3),
            ("band_hz", self.band_hz),
            ("mallet_speed_m_s", self.mallet_speed_m_s),
            ("duration_s", self.duration_s),
            ("full_scale_pa", self.full_scale_pa),
        ];
        for (name, v) in positive {
            if !(v > 0.0) {
                return Err(format!("`{name}` must be positive"));
            }
        }
        if !(self.maximum_relative_halfwidth > 0.0 && self.maximum_relative_halfwidth <= 1e-6) {
            return Err("maximum_relative_halfwidth must lie in (0, 1e-6]".into());
        }
        if let Some(o) = self.observer {
            if !(o.held_out_budget > 0.0) {
                return Err("observer_held_out_budget must be positive".into());
            }
            if self.resonator.is_some() {
                return Err("the broadband observer is not wired to a resonator's body".into());
            }
        }
        let [nx, ny, nz] = self.mesh_counts;
        if nx % 4 != 0 || ny % 2 != 0 || nz == 0 {
            return Err("mesh_counts need nx divisible by 4, ny even, nz >= 1".into());
        }
        if self.mesh_rungs.is_empty() || self.mesh_rungs.iter().any(|&r| r == 0) {
            return Err("mesh_rungs must be positive integers".into());
        }
        let finest = self.mesh_rungs.iter().copied().max().unwrap_or(1);
        if self
            .mesh_counts
            .iter()
            .any(|c| (c * finest) % self.bem_stride != 0)
        {
            return Err("bem_stride must divide the finest mesh counts".into());
        }
        if !(0.0..=1.0).contains(&self.strike_fraction) {
            return Err("strike_fraction must lie in [0, 1]".into());
        }
        if let Some(r) = &self.resonator {
            let [x0, x1] = r.wet_x_m;
            if !(r.volume_m3 > 0.0
                && r.opening_area_m2 > 0.0
                && r.neck_length_m > 0.0
                && 0.0 <= x0
                && x0 < x1
                && x1 <= self.length_m)
            {
                return Err("resonator needs positive volume, opening and neck, and a wet interval inside the bar".into());
            }
        }
        if let Some(t) = &self.tube {
            if self.resonator.is_some() {
                return Err("a card takes a resonator or a tube, not both".into());
            }
            if !(t.radius_m > 0.0 && t.air_length_m > 2.0 * t.radius_m && t.gap_m > 0.0) {
                return Err(
                    "tube needs a positive radius and gap and a column longer than its diameter"
                        .into(),
                );
            }
            if let Some(bore) = &t.bore {
                let (first, last) = (bore[0], bore[bore.len() - 1]);
                if !(first[0] == 0.0 && last[0] == t.air_length_m && last[1] == t.radius_m) {
                    return Err("tube_bore_m runs from the floor face (height 0) to the mouth (tube_air_length_m, at tube_radius_m)".into());
                }
                if bore.windows(2).any(|p| !(p[1][0] >= p[0][0]))
                    || bore.iter().any(|p| !(p[1] > 0.0))
                {
                    return Err(
                        "tube_bore_m needs heights that never fall and positive radii".into(),
                    );
                }
            }
        }
        if let Profile::Arc {
            stone_radius_m,
            middle_thickness_m,
            straight_length_m,
        } = self.profile
        {
            let depth = self.thickness_m - middle_thickness_m;
            let reach = (2.0 * stone_radius_m * depth - depth * depth)
                .max(0.0)
                .sqrt();
            if !(stone_radius_m > 0.0
                && middle_thickness_m > 0.0
                && middle_thickness_m < self.thickness_m
                && straight_length_m >= 0.0
                && straight_length_m + 2.0 * reach <= self.length_m)
            {
                return Err("the cut does not fit the bar: check stone radius, middle thickness and straight length".into());
            }
        }
        Ok(())
    }
}
