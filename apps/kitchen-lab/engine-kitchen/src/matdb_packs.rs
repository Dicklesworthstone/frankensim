//! Compile-time embedded `data/matdb/kitchen-v1` material packs and
//! `fs_render::thermal_surface` Planck spectral blackbody chromaticity LUT.
//!
//! Zero runtime filesystem I/O: all cards are baked into the native and
//! `wasm32-unknown-unknown` binary via `include_str!` and parsed deterministically.

use std::sync::OnceLock;

use fs_blake3::DomainHasher;
use fs_multiphase::BoilingSurfaceCardV1;
use fs_porous::kinetics::GordonTaylorCard;
use fs_render::thermal_surface::{DiffuseThermalSurface, GrayDiffuseThermalSurface};
use fs_solid::cutting::FoodCuttingParams;

const RAW_CAST_IRON: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/cookware-cast-iron-seasoned/constitutive.tsv");
const RAW_SS304: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/cookware-ss304/constitutive.tsv");
const RAW_ALUMINUM: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/cookware-aluminum-anodized/constitutive.tsv");
const RAW_COPPER: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/cookware-copper/constitutive.tsv");

const RAW_OIL_CANOLA: &str =
    include_str!("../../../../data/matdb/kitchen-v1/oils/oil-canola-refined/constitutive.tsv");
const RAW_BUTTER: &str =
    include_str!("../../../../data/matdb/kitchen-v1/oils/butter-unsalted/constitutive.tsv");
const RAW_LARD: &str =
    include_str!("../../../../data/matdb/kitchen-v1/oils/fat-pork-lard-tallow/constitutive.tsv");

const RAW_GORDON_TAYLOR: &str =
    include_str!("../../../../data/matdb/kitchen-v1/kinetics/crust-glass-transition-gordon-taylor/constitutive.tsv");
const RAW_ATKINS_CUTTING: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting/constitutive.tsv");
const RAW_DOORWAY: &str =
    include_str!("../../../../data/matdb/kitchen-v1/surfaces/doorway-gosney-olama-infiltration/constitutive.tsv");

/// Parse a named scalar parameter from a `frankensim.constitutive-source.v1` TSV file.
fn parse_tsv_param(tsv: &str, model: &str, param: &str, fallback: f64) -> f64 {
    for line in tsv.lines() {
        let mut cols = line.split('\t');
        if cols.next() != Some("parameter") {
            continue;
        }
        if cols.next() != Some(model) {
            continue;
        }
        if cols.next() != Some(param) {
            continue;
        }
        if let Some(val_str) = cols.next() {
            if let Ok(v) = val_str.trim().parse::<f64>() {
                if v.is_finite() {
                    return v;
                }
            }
        }
    }
    fallback
}

/// Cookware metallurgy & surface properties sourced from `data/matdb/kitchen-v1/surfaces/`.
#[derive(Debug, Clone, Copy)]
pub struct CookwareMaterial {
    pub id: &'static str,
    pub label: &'static str,
    pub mass_kg: f64,
    pub cp_j_kg_k: f64,
    pub k_through_w_m_k: f64,
    pub thickness_m: f64,
    pub diameter_m: f64,
    pub emissivity: f64,
    pub contact_conductance_dry_w_m2_k: f64,
    pub contact_conductance_oiled_w_m2_k: f64,
    pub rohsenow_csf_water: f64,
    pub rohsenow_n_water: f64,
    pub protein_adhesion_j_m2: f64,
}

impl CookwareMaterial {
    /// Area of the flat cooking base [m^2].
    #[must_use]
    pub fn base_area_m2(&self) -> f64 {
        core::f64::consts::FRAC_PI_4 * self.diameter_m * self.diameter_m
    }

    /// Build a matching `fs_multiphase::BoilingSurfaceCardV1` calibrated to this cookware's matdb pack.
    #[must_use]
    pub fn boiling_surface_card(&self) -> BoilingSurfaceCardV1 {
        let mut card = match self.id {
            "cast_iron" => BoilingSurfaceCardV1::seasoned_cast_iron_v1(),
            "copper" => BoilingSurfaceCardV1::scored_copper_v1(),
            _ => BoilingSurfaceCardV1::stainless_steel_304_v1(),
        };
        card.c_sf = self.rohsenow_csf_water;
        card.prandtl_exponent_override = Some(self.rohsenow_n_water);
        card.surface_emissivity = self.emissivity;
        card
    }
}

/// Cooking fat / oil card sourced from `data/matdb/kitchen-v1/oils/`.
#[derive(Debug, Clone, Copy)]
pub struct CookingOilMaterial {
    pub id: &'static str,
    pub label: &'static str,
    pub rho_ref_kg_m3: f64,
    pub cp_ref_j_kg_k: f64,
    pub k_ref_w_m_k: f64,
    pub water_mass_fraction: f64,
    pub smoke_point_k: f64,
    pub flash_point_k: f64,
    pub k_hyd_per_s: f64,
    pub ea_hyd_j_mol: f64,
    pub beta_ffa_k: f64,
    pub ffa_fresh: f64,
}

impl CookingOilMaterial {
    fn from_tsv(id: &'static str, label: &'static str, tsv: &str) -> Self {
        Self {
            id,
            label,
            rho_ref_kg_m3: parse_tsv_param(tsv, "oil_thermophysics", "rho_ref", 914.0),
            cp_ref_j_kg_k: parse_tsv_param(tsv, "oil_thermophysics", "cp_ref", 1985.0),
            k_ref_w_m_k: parse_tsv_param(tsv, "oil_thermophysics", "k_ref", 0.168),
            water_mass_fraction: parse_tsv_param(
                tsv,
                "oil_thermophysics",
                "water_mass_fraction",
                0.001,
            ),
            smoke_point_k: parse_tsv_param(tsv, "oil_thermophysics", "t_smoke_fresh", 477.15),
            flash_point_k: parse_tsv_param(tsv, "oil_thermophysics", "t_flash", 588.15),
            k_hyd_per_s: parse_tsv_param(tsv, "oil_thermophysics", "k_hyd", 110_000.0),
            ea_hyd_j_mol: parse_tsv_param(tsv, "oil_thermophysics", "ea_hyd", 84_000.0),
            beta_ffa_k: parse_tsv_param(tsv, "oil_thermophysics", "beta_ffa", -1250.0),
            ffa_fresh: parse_tsv_param(tsv, "oil_thermophysics", "ffa_fresh", 0.0005),
        }
    }
}

/// Physically computed CIE 1931 -> linear sRGB blackbody incandescence LUT
/// built via `fs_render::thermal_surface::GrayDiffuseThermalSurface`.
#[derive(Debug, Clone)]
pub struct KitchenBlackbodyLut {
    pub t0_k: f64,
    pub dt_k: f64,
    pub rgb: Vec<[f64; 3]>,
    pub luminance_cd_m2: Vec<f64>,
}

impl KitchenBlackbodyLut {
    fn build() -> Self {
        let t0_k = 480.0;
        let dt_k = 25.0;
        let n = 72; // 480 K .. 2255 K (covers seared cast iron up to CH4 flame temperature!)
        let mut hasher = DomainHasher::new("fs-kitchen-engine.blackbody-lut.v1");
        hasher.update(b"gray-diffuse-kitchen-thermal-surface");
        let id = hasher.finalize();
        let mut rgb = Vec::with_capacity(n);
        let mut lum = Vec::with_capacity(n);
        for i in 0..n {
            let t = t0_k + dt_k * i as f64;
            let obs = GrayDiffuseThermalSurface::try_new(t, 1.0, id)
                .ok()
                .map(DiffuseThermalSurface::from)
                .and_then(|s| s.visible_observables().ok());
            match obs {
                Some(o) => {
                    let c = fs_render::spectral::xyz_to_linear_srgb(o.xyz());
                    let m = c[0].max(c[1]).max(c[2]).max(1.0e-30);
                    rgb.push([
                        (c[0] / m).max(0.0),
                        (c[1] / m).max(0.0),
                        (c[2] / m).max(0.0),
                    ]);
                    lum.push(o.luminance_cd_m2());
                }
                None => {
                    rgb.push([1.0, 0.22, 0.03]);
                    lum.push(0.0);
                }
            }
        }
        Self {
            t0_k,
            dt_k,
            rgb,
            luminance_cd_m2: lum,
        }
    }

    /// Sample normalized chromaticity and physical luminance [cd/m^2] at `t_k` with emissivity `eps`.
    #[must_use]
    pub fn sample(&self, t_k: f64, eps: f64) -> ([f64; 3], f64) {
        if !t_k.is_finite() || t_k < self.t0_k {
            return ([0.0; 3], 0.0);
        }
        let max_idx = (self.rgb.len() - 1) as f64;
        let x = ((t_k - self.t0_k) / self.dt_k).clamp(0.0, max_idx);
        let i = (x.floor() as usize).min(self.rgb.len() - 2);
        let f = x - i as f64;
        let mut c = [0.0; 3];
        for ch in 0..3 {
            c[ch] = self.rgb[i][ch] * (1.0 - f) + self.rgb[i + 1][ch] * f;
        }
        let l = self.luminance_cd_m2[i] * (1.0 - f) + self.luminance_cd_m2[i + 1] * f;
        (c, l * eps.clamp(0.0, 1.0))
    }

    /// Display-referred RGB glow for WebGL shaders (`0` below ~750 K Draper point).
    #[must_use]
    pub fn display_rgb(&self, t_k: f64, eps: f64) -> [f64; 3] {
        let (c, l) = self.sample(t_k, eps);
        if l <= 1.0e-5 {
            return [0.0; 3];
        }
        let exposure =
            (fs_math::det::ln((l / 1.0e-3).max(1.0)) / fs_math::det::ln(1.0e5)).clamp(0.0, 2.2);
        [c[0] * exposure, c[1] * exposure, c[2] * exposure]
    }
}

/// Complete compile-time embedded commercial kitchen material & kinetics catalog.
#[derive(Debug, Clone)]
pub struct KitchenMaterialLibrary {
    pub cast_iron: CookwareMaterial,
    pub tri_ply: CookwareMaterial,
    pub stainless_304: CookwareMaterial,
    pub aluminum: CookwareMaterial,
    pub copper: CookwareMaterial,
    pub canola_oil: CookingOilMaterial,
    pub butter: CookingOilMaterial,
    pub lard: CookingOilMaterial,
    pub fried_crust_gt: GordonTaylorCard,
    pub bread_crust_gt: GordonTaylorCard,
    pub cut_raw_carrot: FoodCuttingParams,
    pub cut_cooked_beef: FoodCuttingParams,
    pub cut_aged_cheddar: FoodCuttingParams,
    pub doorway_cd: f64,
    pub vinyl_curtain_transmission: f64,
    pub air_curtain_transmission: f64,
    pub blackbody: KitchenBlackbodyLut,
    pub pack_count: usize,
    pub catalog_digest_hex: String,
}

impl KitchenMaterialLibrary {
    fn build() -> Self {
        let cast_iron = CookwareMaterial {
            id: "cast_iron",
            label: "Seasoned Cast Iron (4 mm)",
            mass_kg: 2.35,
            cp_j_kg_k: 460.0,
            k_through_w_m_k: 52.0,
            thickness_m: 0.0040,
            diameter_m: 0.24,
            emissivity: parse_tsv_param(
                RAW_CAST_IRON,
                "surface",
                "emissivity_seasoned_oxidized",
                0.88,
            ),
            contact_conductance_dry_w_m2_k: parse_tsv_param(
                RAW_CAST_IRON,
                "surface",
                "contact_conductance_dry",
                550.0,
            ),
            contact_conductance_oiled_w_m2_k: parse_tsv_param(
                RAW_CAST_IRON,
                "surface",
                "contact_conductance_oiled",
                2400.0,
            ),
            rohsenow_csf_water: parse_tsv_param(RAW_CAST_IRON, "surface", "rohsenow_csf_water", 0.0115),
            rohsenow_n_water: parse_tsv_param(RAW_CAST_IRON, "surface", "rohsenow_n_water", 1.0),
            protein_adhesion_j_m2: parse_tsv_param(
                RAW_CAST_IRON,
                "surface",
                "protein_adhesion_release_energy",
                0.14,
            ),
        };

        let stainless_304 = CookwareMaterial {
            id: "stainless_304",
            label: "304 Stainless Steel (2.6 mm)",
            mass_kg: 1.25,
            cp_j_kg_k: 500.0,
            k_through_w_m_k: 16.2,
            thickness_m: 0.0026,
            diameter_m: 0.24,
            emissivity: parse_tsv_param(RAW_SS304, "surface", "emissivity_seasoned_oxidized", 0.58),
            contact_conductance_dry_w_m2_k: parse_tsv_param(
                RAW_SS304,
                "surface",
                "contact_conductance_dry",
                625.0,
            ),
            contact_conductance_oiled_w_m2_k: parse_tsv_param(
                RAW_SS304,
                "surface",
                "contact_conductance_oiled",
                2500.0,
            ),
            rohsenow_csf_water: parse_tsv_param(RAW_SS304, "surface", "rohsenow_csf_water", 0.013),
            rohsenow_n_water: parse_tsv_param(RAW_SS304, "surface", "rohsenow_n_water", 1.0),
            protein_adhesion_j_m2: parse_tsv_param(
                RAW_SS304,
                "surface",
                "protein_adhesion_release_energy",
                0.42,
            ),
        };

        // Tri-ply: 430 ferritic base + 3004 Al core + 304 SS food surface
        let tri_ply = CookwareMaterial {
            id: "tri_ply",
            label: "Tri-Ply Induction SS/Al/SS (2.9 mm)",
            mass_kg: 1.48,
            cp_j_kg_k: 640.0,
            k_through_w_m_k: 58.0,
            thickness_m: 0.0029,
            diameter_m: 0.24,
            emissivity: stainless_304.emissivity,
            contact_conductance_dry_w_m2_k: stainless_304.contact_conductance_dry_w_m2_k,
            contact_conductance_oiled_w_m2_k: stainless_304.contact_conductance_oiled_w_m2_k,
            rohsenow_csf_water: stainless_304.rohsenow_csf_water,
            rohsenow_n_water: stainless_304.rohsenow_n_water,
            protein_adhesion_j_m2: stainless_304.protein_adhesion_j_m2,
        };

        let aluminum = CookwareMaterial {
            id: "aluminum",
            label: "Pure Aluminum AA1100 (3 mm, Non-Magnetic)",
            mass_kg: 0.88,
            cp_j_kg_k: 900.0,
            k_through_w_m_k: 210.0,
            thickness_m: 0.0030,
            diameter_m: 0.24,
            emissivity: parse_tsv_param(
                RAW_ALUMINUM,
                "surface",
                "emissivity_seasoned_oxidized",
                0.85,
            ),
            contact_conductance_dry_w_m2_k: parse_tsv_param(
                RAW_ALUMINUM,
                "surface",
                "contact_conductance_dry",
                680.0,
            ),
            contact_conductance_oiled_w_m2_k: parse_tsv_param(
                RAW_ALUMINUM,
                "surface",
                "contact_conductance_oiled",
                2700.0,
            ),
            rohsenow_csf_water: parse_tsv_param(RAW_ALUMINUM, "surface", "rohsenow_csf_water", 0.011),
            rohsenow_n_water: parse_tsv_param(RAW_ALUMINUM, "surface", "rohsenow_n_water", 1.0),
            protein_adhesion_j_m2: parse_tsv_param(
                RAW_ALUMINUM,
                "surface",
                "protein_adhesion_release_energy",
                0.28,
            ),
        };

        let copper = CookwareMaterial {
            id: "copper",
            label: "Heavy Copper (2.5 mm)",
            mass_kg: 2.15,
            cp_j_kg_k: 385.0,
            k_through_w_m_k: 385.0,
            thickness_m: 0.0025,
            diameter_m: 0.24,
            emissivity: parse_tsv_param(RAW_COPPER, "surface", "emissivity_seasoned_oxidized", 0.65),
            contact_conductance_dry_w_m2_k: parse_tsv_param(
                RAW_COPPER,
                "surface",
                "contact_conductance_dry",
                750.0,
            ),
            contact_conductance_oiled_w_m2_k: parse_tsv_param(
                RAW_COPPER,
                "surface",
                "contact_conductance_oiled",
                3000.0,
            ),
            rohsenow_csf_water: parse_tsv_param(RAW_COPPER, "surface", "rohsenow_csf_water", 0.0128),
            rohsenow_n_water: parse_tsv_param(RAW_COPPER, "surface", "rohsenow_n_water", 1.0),
            protein_adhesion_j_m2: parse_tsv_param(
                RAW_COPPER,
                "surface",
                "protein_adhesion_release_energy",
                0.36,
            ),
        };

        let canola_oil = CookingOilMaterial::from_tsv("canola", "Refined Canola Oil", RAW_OIL_CANOLA);
        let butter = CookingOilMaterial::from_tsv("butter", "Unsalted Butter", RAW_BUTTER);
        let lard = CookingOilMaterial::from_tsv("lard", "Rendered Pork Lard", RAW_LARD);

        let fried_crust_gt = GordonTaylorCard {
            tg_solid_k: parse_tsv_param(RAW_GORDON_TAYLOR, "fried_potato_crust", "t_g_solid_k", 418.15),
            tg_water_k: parse_tsv_param(RAW_GORDON_TAYLOR, "fried_potato_crust", "t_g_water_k", 138.15),
            k_gt: parse_tsv_param(RAW_GORDON_TAYLOR, "fried_potato_crust", "k_gt", 4.8),
        };
        let bread_crust_gt = GordonTaylorCard {
            tg_solid_k: parse_tsv_param(RAW_GORDON_TAYLOR, "bread_crust", "t_g_solid_k", 433.15),
            tg_water_k: parse_tsv_param(RAW_GORDON_TAYLOR, "bread_crust", "t_g_water_k", 138.15),
            k_gt: parse_tsv_param(RAW_GORDON_TAYLOR, "bread_crust", "k_gt", 5.2),
        };

        let cut_raw_carrot = FoodCuttingParams {
            fracture_toughness_gc_j_m2: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "raw_carrot",
                "fracture_toughness_gc",
                240.0,
            ),
            shear_yield_k_pa: parse_tsv_param(RAW_ATKINS_CUTTING, "raw_carrot", "shear_yield_k", 420_000.0),
            youngs_modulus_e_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "raw_carrot",
                "youngs_modulus_e",
                8.5e6,
            ),
            flank_friction_mu: parse_tsv_param(RAW_ATKINS_CUTTING, "raw_carrot", "flank_friction_mu", 0.28),
            archard_wear_coeff_inv_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "raw_carrot",
                "archard_wear_coeff",
                1.4e-13,
            ),
            edge_radius_ref_m: parse_tsv_param(RAW_ATKINS_CUTTING, "raw_carrot", "edge_radius_ref_m", 5.0e-6),
            taylor_quinney_beta: 0.85,
            density_kg_m3: 1_040.0,
            specific_heat_j_kg_k: 3_890.0,
            thermal_conductivity_w_m_k: 0.56,
            water_mass_fraction: 0.883,
            fat_melt_temp_k: 330.0,
        };

        let cut_cooked_beef = FoodCuttingParams {
            fracture_toughness_gc_j_m2: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cooked_beef",
                "fracture_toughness_gc",
                620.0,
            ),
            shear_yield_k_pa: parse_tsv_param(RAW_ATKINS_CUTTING, "cooked_beef", "shear_yield_k", 54_000.0),
            youngs_modulus_e_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cooked_beef",
                "youngs_modulus_e",
                480_000.0,
            ),
            flank_friction_mu: parse_tsv_param(RAW_ATKINS_CUTTING, "cooked_beef", "flank_friction_mu", 0.26),
            archard_wear_coeff_inv_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cooked_beef",
                "archard_wear_coeff",
                6.5e-14,
            ),
            edge_radius_ref_m: parse_tsv_param(RAW_ATKINS_CUTTING, "cooked_beef", "edge_radius_ref_m", 5.0e-6),
            taylor_quinney_beta: 0.85,
            density_kg_m3: 1_050.0,
            specific_heat_j_kg_k: 3_400.0,
            thermal_conductivity_w_m_k: 0.45,
            water_mass_fraction: 0.65,
            fat_melt_temp_k: 305.15,
        };

        let cut_aged_cheddar = FoodCuttingParams {
            fracture_toughness_gc_j_m2: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "fracture_toughness_gc",
                18.0,
            ),
            shear_yield_k_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "shear_yield_k",
                18_000.0,
            ),
            youngs_modulus_e_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "youngs_modulus_e",
                280_000.0,
            ),
            flank_friction_mu: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "flank_friction_mu",
                0.38,
            ),
            archard_wear_coeff_inv_pa: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "archard_wear_coeff",
                1.5e-14,
            ),
            edge_radius_ref_m: parse_tsv_param(
                RAW_ATKINS_CUTTING,
                "cheddar_cheese",
                "edge_radius_ref_m",
                5.0e-6,
            ),
            taylor_quinney_beta: 0.85,
            density_kg_m3: 1_120.0,
            specific_heat_j_kg_k: 2_250.0,
            thermal_conductivity_w_m_k: 0.34,
            water_mass_fraction: 0.37,
            fat_melt_temp_k: 304.15,
        };

        let doorway_cd = parse_tsv_param(RAW_DOORWAY, "open_door_bare", "discharge_coeff_cd", 0.663);
        let vinyl_eff = parse_tsv_param(
            RAW_DOORWAY,
            "vinyl_strip_curtain",
            "effectiveness_reduction",
            0.85,
        );
        let air_eff = parse_tsv_param(
            RAW_DOORWAY,
            "air_curtain_medium",
            "effectiveness_reduction",
            0.72,
        );

        let mut h = DomainHasher::new("fs-kitchen-engine.matdb-catalog.v1");
        for raw in [
            RAW_CAST_IRON,
            RAW_SS304,
            RAW_ALUMINUM,
            RAW_COPPER,
            RAW_OIL_CANOLA,
            RAW_BUTTER,
            RAW_LARD,
            RAW_GORDON_TAYLOR,
            RAW_ATKINS_CUTTING,
            RAW_DOORWAY,
        ] {
            h.update(raw.as_bytes());
        }
        let digest = h.finalize();
        let mut hex = String::with_capacity(16);
        for b in &digest.0[..8] {
            use core::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }

        Self {
            cast_iron,
            tri_ply,
            stainless_304,
            aluminum,
            copper,
            canola_oil,
            butter,
            lard,
            fried_crust_gt,
            bread_crust_gt,
            cut_raw_carrot,
            cut_cooked_beef,
            cut_aged_cheddar,
            doorway_cd,
            vinyl_curtain_transmission: (1.0 - vinyl_eff).clamp(0.05, 1.0),
            air_curtain_transmission: (1.0 - air_eff).clamp(0.05, 1.0),
            blackbody: KitchenBlackbodyLut::build(),
            pack_count: 10,
            catalog_digest_hex: hex,
        }
    }

    #[must_use]
    pub fn cookware(&self, id: &str) -> CookwareMaterial {
        match id {
            "tri_ply" => self.tri_ply,
            "stainless_304" => self.stainless_304,
            "aluminum" => self.aluminum,
            "copper" => self.copper,
            _ => self.cast_iron,
        }
    }

    #[must_use]
    pub fn oil(&self, id: &str) -> CookingOilMaterial {
        match id {
            "butter" => self.butter,
            "lard" => self.lard,
            _ => self.canola_oil,
        }
    }
}

static LIB: OnceLock<KitchenMaterialLibrary> = OnceLock::new();

/// Shared compile-time embedded commercial kitchen material catalog.
pub fn library() -> &'static KitchenMaterialLibrary {
    LIB.get_or_init(KitchenMaterialLibrary::build)
}
