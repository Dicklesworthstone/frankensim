// Adult study body, inherited preloads and tissue estimates from the
// normal press study. No subject-specific measurements. The canonical
// deep flexor moment arms of digits 2 to 5 are in press.json.
// Thumb MCP/IP in mm from Franko et al. (2011), table 1,
// https://doi.org/10.1016/j.jbiomech.2011.04.025. Saddle arm estimated.
const THUMB_ARMS_MM: [f64; 3] = [11., 16.63, 11.74];
const CLOSURE: [f64; 3] = [1., 0.23, 0.13];
const THUMB_CLOSURE: [f64; 3] = [1., 0.34, 0.16];
const SLEEVE_DENSITY_KG_M3: f64 = 1120.;
const TAPER_M: f64 = 0.0006;
const EXTENSOR_RATIO: f64 = 0.74;

// The mass here is a translating share of the hand. The caller adds
// reflected link inertia and projects both tendon excursions.
const HAND: Limb = Limb {
    pad: Layered {
        layers: [
            Layer { thickness_m: 0.0011, modulus_pa: 125_000. },
            Layer { thickness_m: 0.0054, modulus_pa: 33_000. },
        ],
        radius_m: 0.0145,
        max_area_m2: 0.00016,
        rate_s_m: 0.75,
    },
    mass_kg: 0.048,
    flexion: 0.,
    extension: 0.,
    jacobian: 0.,
    ligament_nm_rad: 0.037,
    tendon_n_m: 176_000.,
    tendon_ns_m: 485.,
    cocontraction_n: 0.58,
};

/// Stationary heel. The metatarsal head lies 182 mm from the ankle
/// pivot. Effective plantar and dorsiflexor arms are 47 and 32 mm.
/// Estimated plantar tissues and passive restraint, no shoe friction.
pub const FOREFOOT: Limb = Limb {
    pad: Layered {
        layers: [
            Layer { thickness_m: 0.002, modulus_pa: 285_000. },
            Layer { thickness_m: 0.009, modulus_pa: 92_000. },
        ],
        radius_m: 0.027,
        max_area_m2: 0.00087,
        rate_s_m: 1.25,
    },
    mass_kg: 0.43,
    flexion: 0.047 / 0.182,
    extension: 0.032 / 0.182,
    jacobian: 0.182,
    ligament_nm_rad: 3.1,
    tendon_n_m: 315_000.,
    tendon_ns_m: 2_100.,
    cocontraction_n: 4.,
};
