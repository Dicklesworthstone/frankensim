// Two cheeks represented by one wall. Area, travel, mass, stiffness and
// recruitment are estimates for one adult. Cine MRI (PMID 25234541)
// motivates the order of inflation, posterior closure and inspiration.
pub const AREA: f64 = 0.0024; // m², two patches of 12 cm²
pub const STROKE: f64 = 0.017; // m
pub const MASS: f64 = 0.020; // kg
pub const STIFFNESS: f64 = 320.; // N/m
pub const CHARGE: f64 = 0.0145; // m of passive distension with relaxed cheeks
pub const BRACE: f64 = 0.8; // fraction of resting pressure load opposed
pub const SQUEEZE: f64 = 0.10; // N in addition to the static balance
pub const DAMPING: [f64; 3] = [12., 45., 6.5]; // N s/m, base, added on charge, released on closure
pub const RELAXATION: f64 = 0.028; // s
pub const SEAL_RATE: f64 = 32.; // full excursions per second
pub const NOSTRIL_RATE: f64 = 24.; // full excursions per second
// AWMF 061-009 p.31, 670 mL/s at 150 Pa. Assume orifice scaling at
// 600 Pa peak suction, half that flow between efforts.
pub const INSPIRATION: f64 = 0.00134; // m³/s
