//! Trees standing in the wind.
//!
//! Each stem is a tapered cantilever of green wood that carries its crown and
//! its own weight; `fs_modal::standing_column` finds how it bends and how fast.
//! `fs_atmo` blows a log-law wind over the stand with Mann's sheared turbulence
//! in it, averaged over each crown, and shelters each tree by those upwind of
//! it. Drag on the crown pushes the first mode, and
//! `fs_modal::time` steps that mode exactly. Frequency, lean and how neighbours
//! fall in and out of step follow from the trees' sizes and wood; how gusty it
//! is follows from the wind and the roughness of the country.
//!
//! The wind blows along `+x`; `y` is to its left. The page turns the result.

use fs_atmo::canopy::{Plant, winds_among};
use fs_atmo::mann::MannParams;
use fs_atmo::mann_field::filter::MannBoxFilter;
use fs_atmo::mann_field::{HomogeneousMannField, MannQuadrature, MannSpectralModel};
use fs_atmo::{FlatSiteLogLaw, TICK_HZ};
use fs_math::c64::C64;
use fs_modal::standing_column::{ColumnMode, StandingColumn, standing_column_modes};
use fs_modal::time::{ModalAcousticMode, ModalAcousticState, advance_exact_zoh};

const G: f64 = 9.806_65;
const PI: f64 = core::f64::consts::PI;
/// Share of critical damping from wood, roots and branches rubbing. Moore and
/// Maguire (2004) found internal damping under 0.05 across eight conifers. Drag
/// on the moving crown adds the rest.
const DAMPING: f64 = 0.045;
/// Drag coefficient of a crown on its solid outline in still air, up to 5 m/s.
/// From there each kind of tree folds at its own rate, [`Tree::fold`].
const DRAG: f64 = 0.85;
/// Dry air at 20 C and one atmosphere [kg/m^3].
const AIR: f64 = 1.204;
/// Roughness length of country with trees and buildings scattered over it [m]:
/// "very rough" in the classes of Davenport and others (2000).
const ROUGHNESS: f64 = 0.5;

/// One tree, as `treePhysics` on the page describes it. SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    /// Along-wind and crosswind coordinates of the base [m].
    pub place_m: [f64; 2],
    /// Height to the tip [m].
    pub height_m: f64,
    /// Stem radius at ground level [m].
    pub base_radius_m: f64,
    /// Radius falls off as (1 - height share) to this power.
    pub taper: f64,
    /// Effective longitudinal Young's modulus [Pa].
    pub modulus_pa: f64,
    /// Stem mass per unit volume [kg/m³].
    pub density_kg_m3: f64,
    /// Additional moving mass of foliage and branches [kg].
    pub crown_mass_kg: f64,
    /// Height of the lowest branches [m].
    pub crown_base_m: f64,
    /// Height at which the model applies crown drag [m].
    pub crown_centre_m: f64,
    /// Frontal area of the crown outline [m²].
    pub crown_area_m2: f64,
    /// Fraction of the outline occupied by foliage and branches.
    pub solidity: f64,
    /// Above 5 m/s the drag coefficient goes as the wind to this power (Vogel's
    /// exponent). Crowns in wind tunnels: near -1 for hardwoods in leaf, 0.15 to
    /// 0.22 left at 20 m/s (Vollsinger and others 2005), and about -0.43 for
    /// hemlock and pine, 0.47 left (Rudnicki, Mitchell and Novak 2004).
    pub fold: f64,
}

/// Numbers that describe one tree on the way in.
pub const TREE_FIELDS: usize = 13;

impl Tree {
    fn read(v: &[f64]) -> Self {
        Self {
            place_m: [v[0], v[1]],
            height_m: v[2],
            base_radius_m: v[3],
            taper: v[4],
            modulus_pa: v[5],
            density_kg_m3: v[6],
            crown_mass_kg: v[7],
            crown_base_m: v[8],
            crown_centre_m: v[9],
            crown_area_m2: v[10],
            solidity: v[11],
            fold: v[12],
        }
    }

    /// The first way the stem bends.
    ///
    /// # Errors
    /// If the numbers do not describe a tree that can stand.
    pub fn mode(&self) -> Result<ColumnMode, String> {
        let long = self.height_m - self.crown_base_m;
        if !(self.height_m > 0.0 && long > 0.0 && self.base_radius_m > 0.0) {
            return Err(format!("{self:?} is not a tree"));
        }
        let radius = |z: f64| {
            let left = (1.0 - z / self.height_m).max(0.0);
            (self.base_radius_m * left.powf(self.taper)).max(0.004)
        };
        // The crown's weight lies along the stem, heaviest a quarter of the way up the crown.
        let lay = |z: f64| {
            let u = (z - self.crown_base_m) / long;
            if u > 0.0 && u < 1.0 {
                (PI * u.sqrt()).sin()
            } else {
                0.0
            }
        };
        let whole: f64 = (0..200)
            .map(|k| lay(self.crown_base_m + long * (f64::from(k) + 0.5) / 200.0) * long / 200.0)
            .sum();
        let modes = standing_column_modes(
            &StandingColumn {
                length_m: self.height_m,
                bending_stiffness_n_m2: &|z| self.modulus_pa * PI * radius(z).powi(4) / 4.0,
                mass_per_length_kg_m: &|z| {
                    self.density_kg_m3 * PI * radius(z).powi(2)
                        + self.crown_mass_kg * lay(z) / whole
                },
                gravity_m_s2: G,
            },
            8,
            1,
        )
        .map_err(|e| e.to_string())?;
        modes
            .into_iter()
            .next()
            .ok_or_else(|| "no mode".to_string())
    }
}

struct Stem {
    place: [f64; 2],
    crown_z: f64,
    /// The crown's own box, over which it feels the gusts.
    crown: MannBoxFilter,
    /// Mean wind that the trees around leave it [m/s].
    wind: f64,
    /// Strength of its gusts over those in the open.
    gust: f64,
    /// Half of air density times drag area, times the crown's share of the tip's sway, over the modal mass.
    grip: f64,
    fold: f64,
    share: f64,
    mode: ModalAcousticMode,
    sway: [ModalAcousticState; 2],
    /// Turns the mass-normalised coordinate into metres at the tip.
    metres: f64,
}

/// Neutral air over rough country, with the gusts it carries.
struct Air {
    mean: FlatSiteLogLaw,
    gusts: HomogeneousMannField,
    /// Part of a tick that the last step left over.
    owed: f64,
}

impl Air {
    /// The wind at `speed_10m`, with the turbulence that belongs to it at the
    /// height `z` of the crowns: Mann's fit to neutral surface-layer spectra
    /// (Probabilistic Engineering Mechanics 13, 1998), which takes its strength
    /// from the friction velocity and the size of its eddies from the height.
    fn new(speed_10m: f64, z: f64, roughness_m: f64, seed: u64) -> Result<Self, String> {
        let mean = FlatSiteLogLaw {
            scenario_effective_z0_m: roughness_m,
            displacement_height_m: 0.0,
            reference_height_m: 10.0,
            reference_speed_mps: speed_10m,
        };
        mean.admit().map_err(|e| e.message)?;
        let friction = mean.u_star();
        let model = MannSpectralModel::build(
            seed,
            MannParams {
                alpha_eps23: 3.2 * friction * friction / z.powf(2.0 / 3.0),
                length_m: 0.59 * z,
                gamma: 3.9,
            },
            // From eddies far wider than the stand down to ones that a crown averages away.
            MannQuadrature {
                n_modes: 256,
                min_kl: 0.06,
                max_kl: 30.0,
            },
            [mean.speed(z), 0.0, 0.0],
        )
        .map_err(|e| e.message)?;
        let lifetimes = model
            .eddy_lifetimes_s(mean.dspeed_dh(z))
            .map_err(|e| e.message)?;
        let gusts =
            HomogeneousMannField::at_anchor(model, seed, lifetimes).map_err(|e| e.message)?;
        Ok(Self {
            mean,
            gusts,
            owed: 0.0,
        })
    }

    fn advance(&mut self, dt: f64) -> Result<(), String> {
        let ticks = self.owed + dt * TICK_HZ;
        let whole = ticks.floor();
        let target = self
            .gusts
            .tick()
            .checked_add(whole as i64)
            .ok_or("wind clock overflow")?;
        // The field can refuse an oversized advance. Keep the fraction until it accepts.
        self.gusts.advance_to(target).map_err(|e| e.message)?;
        self.owed = ticks - whole;
        Ok(())
    }
}

/// A stand of trees and the wind over it.
pub struct Stand {
    stems: Vec<Stem>,
    air: Air,
    /// Which half of the stand is stepped next.
    half: usize,
    /// Duration of the frame skipped by the next half.
    previous_dt: Option<f64>,
    /// Tip displacement along and across the wind for every tree [m].
    pub tips: Vec<f32>,
}

impl Stand {
    /// `trees` holds [`TREE_FIELDS`] numbers for each tree. The wind's speed is
    /// the one ten metres up.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn new(trees: &[f64], speed_10m: f64, seed: u32) -> Result<Self, String> {
        Self::at_site(trees, speed_10m, ROUGHNESS, seed)
    }

    /// Set the upwind terrain roughness length z₀ [m]. The reference wind
    /// is still measured at 10 m. The trees supply their own shelter.
    ///
    /// # Errors
    /// Refuses an invalid log law, tree description or gust field.
    pub fn at_site(
        trees: &[f64],
        speed_10m: f64,
        roughness_m: f64,
        seed: u32,
    ) -> Result<Self, String> {
        if trees.is_empty() || trees.len() % TREE_FIELDS != 0 {
            return Err(format!("each tree takes {TREE_FIELDS} numbers"));
        }
        let trees: Vec<Tree> = trees.chunks_exact(TREE_FIELDS).map(Tree::read).collect();
        let z = trees.iter().map(|t| t.crown_centre_m).sum::<f64>() / trees.len() as f64;
        let air = Air::new(speed_10m, z, roughness_m, u64::from(seed))?;
        let drag = |tree: &Tree| DRAG * tree.crown_area_m2 * tree.solidity;
        let plants: Vec<Plant> = trees
            .iter()
            .map(|tree| Plant {
                place_m: tree.place_m,
                height_m: tree.height_m,
                centre_m: tree.crown_centre_m,
                drag_area_m2: drag(tree),
            })
            .collect();
        let winds = winds_among(&air.mean, &plants).map_err(|e| e.message)?;
        let mut stems = Vec::with_capacity(trees.len());
        for (tree, wind) in trees.iter().zip(winds) {
            let mode = tree.mode()?;
            let share = mode.displacement(tree.crown_centre_m / tree.height_m);
            let root = mode.tip_mass_kg.sqrt();
            let long = tree.height_m - tree.crown_base_m;
            let wide = tree.crown_area_m2 / long;
            let crown = MannBoxFilter::prepare(
                air.gusts.model(),
                [
                    [0.5 * wide, 0.0, 0.0],
                    [0.0, 0.5 * wide, 0.0],
                    [0.0, 0.0, 0.5 * long],
                ],
                1 << 14,
                || false,
            )
            .map_err(|e| e.message)?;
            stems.push(Stem {
                place: tree.place_m,
                crown_z: tree.crown_centre_m,
                crown,
                wind: wind.speed_mps,
                gust: wind.friction_mps / air.mean.u_star(),
                grip: 0.5 * AIR * drag(tree) * share / root,
                fold: tree.fold,
                share,
                mode: ModalAcousticMode {
                    angular_frequency_rad_s: mode.angular_frequency_rad_s,
                    damping_ratio: DAMPING,
                    pressure_per_modal_velocity: C64::ZERO,
                },
                sway: [ModalAcousticState::default(); 2],
                metres: 1.0 / root,
            });
        }
        let mut stand = Self {
            tips: vec![0.0; 2 * stems.len()],
            stems,
            air,
            half: 0,
            previous_dt: None,
        };
        // Start the stand already moving.
        for _ in 0..900 {
            stand.step(1.0 / 30.0)?;
        }
        // Both halves have finished the 30 s warm-up. The first display
        // interval sets the initial stagger, independent of the warm-up rate.
        stand.previous_dt = None;
        Ok(stand)
    }

    /// First bending frequency [Hz] for the zero-based tree index.
    #[must_use]
    pub fn hertz(&self, tree: usize) -> f64 {
        self.stems[tree].mode.angular_frequency_rad_s / core::f64::consts::TAU
    }

    /// Advance the wind by `dt` seconds. Each half updates every other frame,
    /// holding its sampled force over the two elapsed intervals. On the first
    /// frame the leading half starts one display interval ahead as before.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        super::check_elapsed(dt)?;
        if dt == 0.0 {
            return Ok(());
        }
        self.air.advance(dt)?;
        let elapsed = self.previous_dt.unwrap_or(dt) + dt;
        for (i, stem) in self.stems.iter_mut().enumerate().skip(self.half).step_by(2) {
            let gust = self
                .air
                .gusts
                .sample_filtered([stem.place[0], stem.place[1], stem.crown_z], &stem.crown)
                .map_err(|e| e.message)?;
            let wind = [stem.wind + stem.gust * gust.u[0], stem.gust * gust.u[1]];
            // Air speed past the crown, which is itself moving.
            let past = [0, 1].map(|k| {
                wind[k] - stem.share * stem.metres * stem.sway[k].velocity_m_sqrt_kg_per_s
            });
            let speed = (past[0] * past[0] + past[1] * past[1]).sqrt();
            let folded = (speed / 5.0).max(1.0).powf(stem.fold);
            for k in 0..2 {
                stem.sway[k] = advance_exact_zoh(
                    stem.mode,
                    stem.sway[k],
                    stem.grip * folded * speed * past[k],
                    elapsed,
                );
                self.tips[2 * i + k] = (stem.metres * stem.sway[k].displacement_m_sqrt_kg) as f32;
            }
        }
        self.previous_dt = Some(dt);
        self.half ^= 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plantation loblolly, by its height and its girth at breast height.
    fn pine(height_m: f64, dbh_m: f64) -> [f64; TREE_FIELDS] {
        let taper = 0.75;
        [
            0.0,
            0.0,
            height_m,
            0.5 * dbh_m / (1.0 - 1.37 / height_m).powf(taper),
            taper,
            9.7e9 * 0.44,
            960.0,
            0.30 * 960.0 * PI * 0.25 * dbh_m * dbh_m * height_m * 0.45,
            0.55 * height_m,
            0.75 * height_m,
            0.45 * height_m * 0.2 * height_m,
            0.5,
            -0.43,
        ]
    }

    #[test]
    fn rejected_steps_preserve_the_wind_clock_and_next_half_of_the_stand() {
        let mut stand = Stand::new(&pine(20.0, 0.28), 4.0, 11).unwrap();
        stand.step(0.25 / TICK_HZ).unwrap();
        let tick = stand.air.gusts.tick();
        let owed = stand.air.owed;
        let half = stand.half;
        let previous_dt = stand.previous_dt;
        let tips = stand.tips.clone();
        for dt in [-0.1, f64::NAN, f64::INFINITY, f64::MAX, 3601.0] {
            assert!(stand.step(dt).is_err());
        }
        stand.step(0.0).unwrap();
        assert_eq!(stand.air.gusts.tick(), tick);
        assert_eq!(stand.air.owed, owed);
        assert_eq!(stand.half, half);
        assert_eq!(stand.previous_dt, previous_dt);
        assert_eq!(stand.tips, tips);
        stand.step(0.75 / TICK_HZ).unwrap();
        assert_eq!(stand.air.gusts.tick(), tick + 1);
    }

    #[test]
    fn terrain_sets_the_exposed_wind_without_changing_the_tree() {
        let tree = pine(20.0, 0.28);
        let open = Stand::at_site(&tree, 4.0, 0.03, 11).unwrap();
        let rough = Stand::new(&tree, 4.0, 11).unwrap();
        for (stand, z0) in [(&open, 0.03), (&rough, 0.5)] {
            let expected = 4.0 * (tree[9] / z0).ln() / (10.0 / z0).ln();
            assert!((stand.stems[0].wind - expected).abs() < 1e-10);
        }
        assert!(open.air.mean.u_star() < rough.air.mean.u_star());
        assert_eq!(open.hertz(0), rough.hertz(0));
        assert_ne!(open.tips, rough.tips);
        for z0 in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(Stand::at_site(&tree, 4.0, z0, 11).is_err());
        }
    }

    #[test]
    fn both_halves_keep_time_across_unequal_display_intervals() {
        let mut pair = pine(20.0, 0.28).repeat(2);
        pair[TREE_FIELDS + 1] = 40.0;
        let mut stand = Stand::new(&pair, 4.0, 11).unwrap();
        // Release both stems from the same displacement without further forcing.
        let initial = ModalAcousticState {
            displacement_m_sqrt_kg: 1.0,
            velocity_m_sqrt_kg_per_s: 0.0,
        };
        for stem in &mut stand.stems {
            stem.grip = 0.0;
            stem.sway[0] = initial;
        }
        // Equal first and last intervals line up the staggered endpoints.
        // Doubling each displayed interval would advance one side 4 ticks
        // and the other 8, even though 6 ticks elapsed.
        for ticks in [1.0, 3.0, 0.0, 1.0, 1.0] {
            stand.step(ticks / 128.0).unwrap();
        }
        for stem in &stand.stems {
            let one = advance_exact_zoh(stem.mode, initial, 0.0, 6.0 / 128.0);
            let got = stem.sway[0];
            assert!((got.displacement_m_sqrt_kg - one.displacement_m_sqrt_kg).abs() < 1e-12);
            assert!((got.velocity_m_sqrt_kg_per_s - one.velocity_m_sqrt_kg_per_s).abs() < 1e-12);
        }
    }

    /// Moore and Maguire's regression for pines, f = 0.0948 + 2.6552 dbh[cm] / H^2.
    /// The stiffness was fitted to it for loblollies; that a taller, thinner
    /// tree is slower by the right amount was not.
    #[test]
    fn taller_thinner_pines_swing_slower_as_measured() {
        for (h, d) in [(14.0, 0.22), (20.0, 0.28), (26.0, 0.34)] {
            let f = Tree::read(&pine(h, d))
                .mode()
                .unwrap()
                .angular_frequency_rad_s
                / (2.0 * PI);
            let field = 0.0948 + 2.6552 * d * 100.0 / (h * h);
            println!("{h} m by {d} m: {f:.3} Hz, measured trees {field:.3} Hz");
            assert!((f / field - 1.0).abs() < 0.3, "{f} against {field}");
        }
    }

    /// Drag on a leafy hardwood grew in proportion to the wind in the tunnel,
    /// and on pine by more, but by less than its square. So must the lean.
    #[test]
    fn a_harder_wind_leans_them_further_but_not_by_the_square() {
        let mut both = pine(20.0, 0.28).to_vec();
        let mut leafy = pine(20.0, 0.28);
        leafy[0] = 30.0;
        leafy[12] = -1.0;
        both.extend(leafy);
        let lean = |speed: f64| {
            let mut s = Stand::new(&both, speed, 3).unwrap();
            let mut sum = [0.0; 2];
            for _ in 0..7_200 {
                s.step(1.0 / 60.0).unwrap();
                for (i, sum) in sum.iter_mut().enumerate() {
                    *sum += f64::from(s.tips[2 * i]) / 7_200.0;
                }
            }
            println!(
                "{speed} m/s: the pine leans {:.3} m, the leafy {:.3} m",
                sum[0], sum[1]
            );
            sum
        };
        let (slow, fast) = (lean(5.0), lean(10.0));
        assert!(slow[0] > 0.005 && fast[0] < 2.0);
        let [pine, leafy] = [0, 1].map(|i| fast[i] / slow[i]);
        assert!(pine > 2.5 && pine < 3.6, "{pine}");
        assert!(leafy > 1.6 && leafy < 2.5, "{leafy}");
    }

    /// Nothing here says how gusty it is. Neutral air over many sites has gusts
    /// of 2.39, 1.92 and 1.25 friction velocities along, across and up (Panofsky
    /// and Dutton 1984), and carries one of them squared down as momentum.
    #[test]
    fn gusts_are_about_as_strong_as_measured_ones() {
        let air = Air::new(4.0, 14.0, ROUGHNESS, 5).unwrap();
        let u = air.mean.u_star();
        let r = air.gusts.model().covariance([0.0; 3]).unwrap();
        let rms = [0, 1, 2].map(|i| r[i][i].sqrt() / u);
        let down = -r[0][2] / (u * u);
        println!("gusts of {rms:.2?} friction velocities, {down:.2} carried down");
        for (got, field) in rms.into_iter().zip([2.39, 1.92, 1.25]) {
            assert!((got / field - 1.0).abs() < 0.3, "{got} against {field}");
        }
        assert!((down - 1.0).abs() < 0.3, "{down}");
        assert!(
            Air::new(0.0, 14.0, ROUGHNESS, 5).is_err(),
            "still air has no gusts"
        );
    }

    /// Gardiner and Stacey (1996) bent model spruces in a wind tunnel. Five tree
    /// heights into a wood, at spacings of 1.7 to 5.2 m, the mean load was 0.09
    /// to 0.52 of the load at its edge, and the hardest gusts stood 4 to 5 times
    /// over the mean where at the edge they stood 2 to 3 times over it.
    #[test]
    fn a_tree_in_a_wood_leans_less_than_one_at_its_edge_and_rocks_more() {
        let wood: Vec<f64> = (0..20)
            .flat_map(|row| (-4..=4).map(move |file| (row, file)))
            .flat_map(|(row, file)| {
                let mut tree = pine(15.0, 0.2);
                tree[0] = 4.0 * f64::from(row);
                tree[1] = 4.0 * f64::from(file);
                tree
            })
            .collect();
        let mut stand = Stand::new(&wood, 8.0, 5).unwrap();
        let mut tips = [Vec::new(), Vec::new()];
        for _ in 0..7_200 {
            stand.step(1.0 / 60.0).unwrap();
            for (row, tips) in [0, 19].into_iter().zip(&mut tips) {
                // The middle five of the row, which have neighbours on both sides.
                tips.extend((2..7).map(|file| f64::from(stand.tips[2 * (9 * row + file)])));
            }
        }
        let [edge, inside] = tips.map(|tips| {
            let mean = tips.iter().sum::<f64>() / tips.len() as f64;
            let most = tips.iter().fold(0.0, |a: f64, &b| a.max(b));
            println!("leans {mean:.3} m, {most:.3} m at most");
            [mean, most / mean]
        });
        let share = inside[0] / edge[0];
        println!(
            "inside {share:.2} of the edge's lean; peaks {:.1} and {:.1} means",
            edge[1], inside[1]
        );
        assert!((0.09..0.52).contains(&share), "{share}");
        assert!(
            inside[1] > 1.3 * edge[1],
            "{} against {}",
            inside[1],
            edge[1]
        );
    }

    /// The pace of a tree is read in the field off the peak in the spectrum of
    /// its acceleration. Gusts have no peak there, so it is the tree's own.
    #[test]
    fn trees_rock_at_their_own_pace_in_the_gusts() {
        const RATE: usize = 12;
        const PIECE: usize = 60 * RATE;
        let mut both = pine(23.0, 0.42).to_vec();
        let mut near = pine(12.0, 0.17);
        near[0] = 25.0;
        both.extend(near);
        let mut stand = Stand::new(&both, 4.0, 11).unwrap();
        let film: Vec<[f64; 4]> = (0..12 * PIECE)
            .map(|_| {
                for _ in 0..2 {
                    stand.step(0.5 / RATE as f64).unwrap();
                }
                [0, 1, 2, 3].map(|k| f64::from(stand.tips[k]))
            })
            .collect();
        for tree in 0..2 {
            let mut power = [0.0; PIECE / 2];
            for piece in film.chunks_exact(PIECE) {
                for k in [2 * tree, 2 * tree + 1] {
                    let mean = piece.iter().map(|m| m[k]).sum::<f64>() / PIECE as f64;
                    for (f, p) in power.iter_mut().enumerate().skip(1) {
                        let (mut re, mut im) = (0.0, 0.0);
                        for (j, m) in piece.iter().enumerate() {
                            let turn = 2.0 * PI * j as f64 / PIECE as f64;
                            let v = (0.5 - 0.5 * turn.cos()) * (m[k] - mean);
                            re += v * (turn * f as f64).cos();
                            im += v * (turn * f as f64).sin();
                        }
                        *p += (re * re + im * im) * (f as f64).powi(4);
                    }
                }
            }
            let peak = (1..PIECE / 2)
                .max_by(|&a, &b| power[a].total_cmp(&power[b]))
                .unwrap() as f64
                / 60.0;
            let own = stand.hertz(tree);
            println!("rocks at {peak:.3} Hz, its own pace {own:.3} Hz");
            assert!((peak / own - 1.0).abs() < 0.15, "{peak} against {own}");
        }
    }
}
