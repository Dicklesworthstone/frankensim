//! `gear_pair`: two external involute gears on their shafts, fs-mbd's
//! [`CompliantGearMesh`]. The ratio is the tooth counts' and the stiffness is
//! a card's or the scene's.
//!
//! fs-machine checks that the teeth can mesh at the centre distance. A card
//! that states its gears supplies them, and refuses gears it is not for.

use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_machine::gears::{InvoluteGearSpec, InvolutePairSpec, analyze_involute_pair};
use fs_machine::{MachineError, MachineFrameSpec};
use fs_matdb::{
    InterfaceSystemCard, NormalizedInterfacePack, PropertyValue, QueryPoint, SelectionPolicy,
};
use fs_mbd::component::mechanisms::{CompliantGearMesh, GearMeshState};
use fs_ports::component::PortSpec;
use fs_qty::Dims;
use fs_system::{NodeId, System, SystemBuilder};

use super::materials::read_pack;
use super::{J, Refusal, add as add_element, fields, number, number_or, quote};
use crate::cards::{MAX_CARD_PACK_BYTES, MAX_CARD_PACK_SOURCE_BYTES};

const FIELDS: [&str; 10] = [
    "kind",
    "teeth_driver",
    "teeth_driven",
    "module_m",
    "pressure_angle_rad",
    "face_width_m",
    "center_distance_m",
    "mesh_stiffness_n_m_rad",
    "mesh_damping_n_m_s_rad",
    "pack",
];
/// The gears: the scene's field, the card's property and its dimensions.
const GEARS: [(&str, &str, Dims); 5] = [
    ("teeth_driver", "gear_teeth_driver", Dims::NONE),
    ("teeth_driven", "gear_teeth_driven", Dims::NONE),
    ("module_m", "gear_module", LENGTH),
    ("pressure_angle_rad", "gear_pressure_angle", Dims::NONE),
    ("face_width_m", "gear_face_width", LENGTH),
];
const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
/// Of a twist of the driver's shaft [N m/rad].
const STIFFNESS: Dims = Dims([2, 1, -2, 0, 0, 0]);
const DAMPING: Dims = Dims([2, 1, -1, 0, 0, 0]);

/// The pair as built, for its report.
pub(super) struct Declared {
    ratio: f64,
    stiffness_nm_per_rad: f64,
    driver_base_radius_m: f64,
    contact_ratio: f64,
    /// Teeth above the fewest a rack cutter can cut whole, on the smaller gear.
    undercut_margin_teeth: f64,
    /// The report's card reference, if the stiffness is a card's.
    pub card: Option<String>,
}

/// A `gear_pair` added to `builder` as `name`, unloaded.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    scene: &Path,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let card = definition
        .get("pack")
        .map(|_| Card::load(definition, scene, what))
        .transpose()?;
    let mut gears = [0.0; GEARS.len()];
    for (value, (field, property, dims)) in gears.iter_mut().zip(GEARS) {
        let stated = match &card {
            Some(card) => card.stated(property, dims, what)?,
            None => None,
        };
        *value = match (definition.get(field), stated) {
            (None, Some(stated)) => stated,
            (_, None) => number(definition, field, what)?,
            (Some(_), Some(stated)) => {
                let given = number(definition, field, what)?;
                if (given - stated).abs() > 1e-9 * stated.abs() {
                    return Err(format!(
                        "{what}.{field}: the card is for gears with {property} {stated}, not \
                         {given}; use a card for these gears"
                    )
                    .into());
                }
                given
            }
        };
    }
    let [driver, driven, module_m, pressure_angle_rad, face_width_m] = gears;
    let center_m = number_or(
        definition,
        "center_distance_m",
        0.5 * module_m * (driver + driven),
        what,
    )?;
    let gear = |id: &str, field: &str, teeth: f64| -> Result<InvoluteGearSpec, String> {
        if teeth.fract() != 0.0 || !(5.0..=1e6).contains(&teeth) {
            return Err(format!(
                "{what}.{field}: a whole number of teeth, 5 or more"
            ));
        }
        Ok(InvoluteGearSpec {
            id: id.to_owned(),
            frame: MachineFrameSpec::default(),
            // Checked above to be a small whole number.
            teeth: teeth as usize,
            module_m,
            pressure_angle_rad,
            profile_shift: 0.0,
            addendum_coeff: 1.0,
            dedendum_coeff: 1.25,
            face_width_m,
            is_internal: false,
        })
    };
    let geometry = analyze_involute_pair(&InvolutePairSpec {
        pinion: gear("driver", "teeth_driver", driver)?,
        wheel: gear("driven", "teeth_driven", driven)?,
        center_distance_override_m: Some(center_m),
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    })
    .map_err(|error| match error {
        MachineError::UndercutOrInterference { kind, margin } => format!(
            "{what}: these gears cannot mesh at a centre distance of {center_m} m: {kind} \
             (margin {margin:.3e})"
        ),
        error => format!("{what}: {error}"),
    })?;
    let (stiffness, damping, report) = match &card {
        Some(card) => {
            if definition.get("mesh_stiffness_n_m_rad").is_some()
                || definition.get("mesh_damping_n_m_s_rad").is_some()
            {
                return Err(format!(
                    "{what}: the mesh's stiffness and damping are the card's; leave them out or \
                     leave out pack"
                )
                .into());
            }
            let (stiffness, receipt) = card.query("mesh_stiffness", STIFFNESS, what)?;
            let damping = if card.card().claims_for("mesh_damping").is_empty() {
                0.0
            } else {
                card.query("mesh_damping", DAMPING, what)?.0
            };
            (stiffness, damping, Some(card.report(&receipt)))
        }
        None => (
            number(definition, "mesh_stiffness_n_m_rad", what)?,
            number_or(definition, "mesh_damping_n_m_s_rad", 0.0, what)?,
            None,
        ),
    };
    // External gears turn opposite ways.
    let mesh = CompliantGearMesh::new(-(driven / driver), stiffness, damping)
        .map_err(|error| format!("{what}: {error}"))?;
    let unloaded = GearMeshState { twist_rad: 0.0 };
    let (node, ports) = add_element(builder, name, mesh, unloaded)?;
    let declared = Declared {
        ratio: driven / driver,
        stiffness_nm_per_rad: stiffness,
        driver_base_radius_m: 0.5 * module_m * driver * pressure_angle_rad.cos(),
        contact_ratio: geometry.transverse_contact_ratio,
        undercut_margin_teeth: geometry
            .pinion_undercut_margin
            .min(geometry.wheel_undercut_margin),
        card: report,
    };
    Ok((node, ports, declared))
}

/// An interface pack at a path relative to the scene. Its claims are read
/// without a state: one that holds only at some state refuses.
struct Card {
    pack: NormalizedInterfacePack,
    bytes_hash: String,
}

impl Card {
    fn load(definition: &J, scene: &Path, what: &str) -> Result<Self, String> {
        let path = definition
            .str_field("pack")
            .filter(|path| !path.trim().is_empty() && path.len() <= MAX_CARD_PACK_SOURCE_BYTES)
            .ok_or_else(|| format!("{what}.pack: an interface pack path is required"))?;
        let path = scene.parent().unwrap_or(Path::new(".")).join(path);
        let bytes = read_pack(&path, MAX_CARD_PACK_BYTES, &format!("{what}.pack"))?;
        let pack = NormalizedInterfacePack::from_bytes(&bytes)
            .map_err(|error| format!("{what}.pack: {error}"))?;
        Ok(Self {
            pack,
            bytes_hash: hash_bytes(&bytes).to_hex(),
        })
    }

    fn card(&self) -> &InterfaceSystemCard {
        self.pack.card()
    }

    /// `property` and the claim it came from.
    fn query(&self, property: &str, dims: Dims, what: &str) -> Result<(f64, String), String> {
        let answer = self
            .card()
            .claims()
            .query(
                property,
                &QueryPoint::new(),
                SelectionPolicy::SingleClaimOnly,
            )
            .map_err(|error| format!("{what}: {property}: {error}"))?;
        let sample = answer.evidence.value;
        if sample.dims != dims || !sample.value.is_finite() {
            return Err(format!(
                "{what}: the card's {property} has other units than this element's"
            ));
        }
        Ok((sample.value, answer.receipt.selected.0.to_hex()))
    }

    /// What the card says of its own gears, if it says it.
    fn stated(&self, property: &str, dims: Dims, what: &str) -> Result<Option<f64>, String> {
        let claims = self.card().claims_for(property);
        match claims.first().map(|(_, claim)| &claim.value) {
            None => Ok(None),
            Some(PropertyValue::Scalar { value, dims: found })
                if *found == dims && value.is_finite() && *value > 0.0 =>
            {
                Ok(Some(*value))
            }
            Some(_) => Err(format!(
                "{what}: the card's {property} is not a positive number in the expected units"
            )),
        }
    }

    fn report(&self, claim: &str) -> String {
        format!(
            "{{\"pack_id\":{},\"pack_hash\":{},\"pack_bytes_hash\":{},\"mesh_stiffness_claim\":{}}}",
            quote(self.pack.pack_id()),
            quote(&self.pack.content_hash().to_hex()),
            quote(&self.bytes_hash),
            quote(claim),
        )
    }
}

/// Both shafts over the last step (null before the first), the teeth's force
/// and what the pair was built with.
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let shaft = |name: &str| {
        system
            .port(node, name)
            .filter(|_| system.steps() > 0)
            // The mesh is given minus its shaft's speed, as every element end
            // on a shaft is, and returns the torque it puts on the shaft.
            .map_or([f64::NAN; 2], |port| {
                [-system.last_input(port)[0], system.last_output(port)[0]]
            })
    };
    let [driver_rad_s, driver_nm] = shaft("shaft_a");
    let [driven_rad_s, driven_nm] = shaft("shaft_b");
    let heat_w = system
        .port(node, "heat")
        .filter(|_| system.steps() > 0)
        .map_or(f64::NAN, |port| -system.last_output(port)[0]);
    let twist_rad = system
        .state::<GearMeshState>(node)
        .map_or(f64::NAN, |state| state.twist_rad);
    [
        ("driver_rad_s", driver_rad_s),
        ("driven_rad_s", driven_rad_s),
        ("driver_torque_n_m", driver_nm),
        ("driven_torque_n_m", driven_nm),
        (
            "tooth_force_n",
            (driver_nm / declared.driver_base_radius_m).abs(),
        ),
        ("heat_w", heat_w),
        ("mesh_twist_rad", twist_rad),
        ("ratio", declared.ratio),
        ("mesh_stiffness_n_m_rad", declared.stiffness_nm_per_rad),
        ("contact_ratio", declared.contact_ratio),
        ("undercut_margin_teeth", declared.undercut_margin_teeth),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

/// A sentence or two per pair.
pub(super) fn text_report(values: &[(&str, Vec<(String, f64)>)]) -> String {
    let mut out = String::new();
    for (name, values) in values {
        let at = |key: &str| {
            values
                .iter()
                .find(|(known, _)| known == key)
                .map_or(f64::NAN, |(_, value)| *value)
        };
        let rpm = |key: &str| at(key) * 60.0 / std::f64::consts::TAU;
        let _ = writeln!(
            out,
            "\nGear pair {name}, {:.4} to 1:\n  driver at {:.1} rpm carrying {:.4} N m, driven \
             gear at {:.1} rpm carrying {:.4} N m, {:.3} N between the teeth, {:.2} teeth in \
             contact on average",
            at("ratio"),
            rpm("driver_rad_s"),
            at("driver_torque_n_m").abs(),
            rpm("driven_rad_s"),
            at("driven_torque_n_m").abs(),
            at("tooth_force_n"),
            at("contact_ratio"),
        );
        if at("undercut_margin_teeth") < 0.0 {
            let _ = writeln!(
                out,
                "  a gear this small is cut away at the root by a straight cutter: use {:.0} more \
                 teeth or a profile shift, which this element does not model",
                (-at("undercut_margin_teeth")).ceil()
            );
        }
    }
    out
}

/// What the report must not be read as saying.
pub(super) const NO_CLAIM: &str = "a gear_pair has one constant mean stiffness and teeth that \
     stay in contact: no backlash, no stiffness that varies as teeth enter and leave, no tooth \
     friction and no bending or contact stress check";
