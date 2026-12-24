//! Straight, finger-vented double reed. SI throughout. The swept area
//! belongs to the *relative* gap, with no extra factor of two.
use super::*;
use crate::blade::alloy;

#[cfg(all(target_arch = "wasm32",feature="fine-grid",not(feature="direct-contact")))]
#[path="ghamish.rs"]
mod ghamish;

const DIMENSIONS: &str = include_str!(
    "../../../../data/instruments/geometry/duduk-a-simon-maugeais-dalmont2024/dimensions.tsv"
);
pub const DUDUK: Description = Description {
    performance: include_str!("../../../../data/instruments/descriptions/duduk/description.tsv"),
    // The two ends sit low, the centre high. A symmetric tent of
    // peak-to-edge height one scrape gauge has uniformly distributed
    // clearances. The existing area and seating integrals apply exactly.
    edge: [75e-6, 1.],
    ..ORIGINAL
};

/// An authored low E instrument. See the drilling schedule below.
pub const DUDUK_LOW: Description = Description {
    lattice: Some(DIMENSIONS),
    ..DUDUK
};

pub const DUDUK_GOLD: Description = Description {
    stock: Some(BladeStock::Gold),
    ..DUDUK_LOW
};

#[cfg(feature="fine-grid")]
pub fn duduk_player(card:Description)->Result<player::Player,crate::Refusal>{
    let density=if card.stock.is_some(){
        alloy::scalar(alloy::CARD,"density","kg/m^3").unwrap()/8500.
    }else{1.};
    player::Player::new(crate::Voice::new(duduk_setup(card))?,card.lattice.map(|_|density))
}

pub fn duduk_setup(description: Description) -> crate::Setup {
    crate::Setup {
        description,
        tapered_reed: false,
        side_loss: true,
        // The measured opening and fitted reed in Maugeais & Dalmont
        // (2024), Eq. 1, use the full slit area in the Bernoulli law.
        // Keep the channel's viscous loss and inertia. A contraction
        // for a sharp-edged slot would change the fitted flow scale.
        separated_jet: false,
        pads: crate::PadModel::High,
        mri_airway: true,
        ..crate::Setup::default()
    }
}

pub(super) fn lower(card: Description) -> Profile {
    let value = |key: &str| -> f64 {
        card.performance.lines().find_map(|r| {
            let (k, v) = r.split_once('\t')?;
            (k == key).then(|| v.split('\t').next().unwrap().parse().unwrap())
        }).unwrap()
    };
    let dim = |part: &str, feature: &str, key: &str| -> f64 {
        DIMENSIONS.lines().find_map(|r| {
            let mut row = r.split('\t');
            (row.next()? == part && row.next()? == feature && row.next()? == key)
                .then(|| row.next().unwrap().parse().unwrap())
        }).unwrap()
    };
    // Maker's design in mm from the reed tip. Derived from effective
    // quarter-wave lengths and playing trials on the simulated bore.
    // Same diameters, chimneys and reed, different length and drillings.
    let low = card.lattice.is_some();
    let axes = [164.,184.,200.,228.,264.,284.,322.,356.,405.,426.];
    let length = if low {0.490} else {dim("bore","station-001","axial-position")};
    let bore = dim("bore", "station-001", "diameter") / 2.;
    let holes: [Hole; HOLES] = std::array::from_fn(|i| {
        let n = (i+1).min(10);
        let id = format!("hole-{n:02}");
        let d = |q| dim("tone-holes",&id,q);
        let radius = d("hole-diameter")/2.;
        Hole { x: if low {axes[n-1]/1000.} else {d("axial-position")}, radius, chimney: d("chimney-height"),
            bore, inlet: radius, cut: 0., azimuth: if n==10 || n==if low {1} else {2} {PI} else {0.},
            // The low E extension uses one normally closed key underneath.
            // Estimate 1.5 mm overhang and one radius of free travel.
            // Elsewhere use the same curtain law under a round finger
            // pad. Approximate a 14 mm fingertip rising by 7 mm.
            pad_radius: if low && n==10 { radius + 0.0015 } else { 0.007 },
            rise: if low && n==10 { radius } else { 0.007 } }
    });
    let rest = value("reed.rest_opening_m");
    let width = value("reed.width_m");
    let face = value("reed.effective_area_m2");
    let mut k = value("reed.stiffness_per_area_pa_m")*face;
    let mut m = value("reed.mass_per_area_kg_m2")*face;
    let mut resistance = value("reed.damping_rate_1_s")*m;
    let gauge: f64 = 0.00015; // assumed wet scrape thickness
    let mut gas = Gas::mixture(value("ambient.temperature_k"), 0.0289, 29.5);
    let (young, nu) = if card.stock.is_some() {
        let cane = include_str!("../../../../data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv");
        let wet = |key,u| alloy::scalar(cane,key,u).unwrap();
        let gold = |key,u| alloy::scalar(alloy::CARD,key,u).unwrap();
        // First cantilever mode, per blade. Retain participating lip mass
        // and external viscous resistance. Exchange only the solid.
        resistance -= wet("eta-l-untreated-wet","1")*(m*k).sqrt();
        m += 0.5*0.236*gauge*face*(gold("density","kg/m^3")-wet("density-untreated-wet","kg/m^3"));
        k *= gold("young","Pa")/wet("e-l-untreated-wet","Pa");
        resistance += gold("loss","1")*(m*k).sqrt();
        (gold("young","Pa"),gold("nu","1"))
    } else {
        (1e9, 0.3) // assumed transverse hardwood proxy
    };
    // Thick circular wall, plane stress. Retain radial compliance in
    // series with the gas. This omits bending and wall radiation.
    let outer = bore+holes[0].chimney;
    let ratio = (outer*outer+bore*bore)/(outer*outer-bore*bore);
    gas.bulk = 1./(1./gas.bulk + 2.*(ratio+nu)/young);
    let z = resistance/(2.*(m*k).sqrt());
    let force = k*rest;
    let h1 = rest*0.65;
    let span: f64 = 0.7; // assumed upper lip travel shortens the free scrape by 30%
    let k1 = k/span.powi(3);
    Profile {
        mould:false, edge:card.edge, arch:card.arch, ports:10, pieces:vec![Frustum{x0:0.,x1:length,r0:bore,r1:bore}],
        holes, length, gas: vec![(0.,gas),(length,gas)], recovery:Some((0.,PI*bore*bore)),
        pinched:Some([h1,k1*h1/(face*span),m*span,k1,z]),
        reed:[rest,width,force/face,m,k,z,force/gauge.powi(2),2.,0.,0.],
        noise:[1969.,bore],slit:gauge,tongue_force:force,tongue_slew:force/0.005,
        barrel:0.,barrel_span:0.,mouthpiece_length:0.,window_width:None,
        blade:crate::Blade::reference(26e-6),
    }
}
