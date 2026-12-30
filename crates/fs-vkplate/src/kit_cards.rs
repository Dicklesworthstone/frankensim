//! The kit's default build, offline and in the browser (.370): heads and stick
//! from sourced material cards, no recording-fitted head T60, a head film loss
//! from the film card's derived loss-tangent curve (ruling 7468), snare wires
//! that are coils of sourced steel (ruling 7373), and in place of every value
//! adopted because it graded closer to a recording (96ccf8f1b), the
//! recording's pitch for the tensions and 88cccbb78's declared estimates for
//! the rest (ruling 7486). The crash struck with the shaft takes its stick,
//! and the wood's crush across the grain, from the same hickory card (ruling
//! 7476).

use fs_matdb::QueryPoint;
use fs_qty::{QuantitySpec, semantic::{MoistureBasis, QuantityKind, SemanticType, ValueForm}};
use crate::kit::{self, CymbalSpec, DrumSpec, Piece};
use crate::materials::{KitMaterials, ThinSolid, temperature_frequency_point, temperature_point};
use crate::shaft::{SHOULDER_STATION_M, ShaftStrike};
use crate::carried_frame::StiffFrame;
use crate::cylinder::{Cylinder, CylinderAirMode};
use crate::end_shadow::{FreeCylinder, stand_free};
use crate::live::{ImpactInterface, Live, SurfaceImpact};
use crate::pillow::{Backing, Pillow, PillowCard};
use crate::{Body, Floor, Law};

/// The PET head-film card and the hickory stick card, both compiled from
/// data/matdb/seed-v1 (see the crate README).
const HEAD_FILM: &[u8] =
    include_bytes!("../packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
const HICKORY: &[u8] = include_bytes!("../packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");

/// The card gives the wood's density at 12 % of its dry mass.
pub(crate) fn hickory_point(temperature_k: f64) -> Result<QueryPoint, String> {
    temperature_point("T", temperature_k)?
        .with_quantity("moisture_content",
            QuantitySpec::semantic(SemanticType::new(QuantityKind::Moisture(MoistureBasis::DryMass), ValueForm::Static)), 0.12)
        .map_err(|error| error.to_string())
}

/// The snare wires' steel: the music-wire string card (Heptonstall, Waller and
/// Robertson, LIGO P1400229) and, for its shear modulus, the music-wire spring
/// moduli card (Fuchs 1968). Both compiled from data/matdb/seed-v1.
const WIRE_STEEL: &[u8] =
    include_bytes!("../packs/steel-music-wire-string-heptonstall-ligo-p1400229.fsmatpk");
const WIRE_SHEAR: &[u8] = include_bytes!("../packs/music-wire-spring-moduli-fuchs-1968.fsmatpk");

/// The steel card's loss tangent holds from 8 to 3000 Hz on its typed
/// `frequency` axis, so the card is read at 1 kHz inside that band, as the
/// piano reads it; all its claims are constant there.
const WIRE_STEEL_FREQUENCY: (&str, f64) = ("frequency", 1000.0);

/// The shear card's only state: its untyped `temperature` axis at 293 K, the
/// one temperature it is valid at (the kit's gas is at 293.15 K).
const WIRE_SHEAR_STATE: (&str, f64) = ("temperature", 293.0);

/// The film card's loss-tangent curve lies on its typed `frequency` axis.
const FILM_FREQUENCY_AXIS: &str = "frequency";

/// What the film card's curve is, for the drums' notes (the card's
/// hitachi-dma9 observation states it in full).
pub const FILM_LOSS_SOURCE_NOTE: &str = "head film loss source: DERIVED on the PET film card from Hitachi High-Tech DMA brief No. 9 (a 10 um annealed biaxially oriented film, not head gauge): its 1 Hz tan delta trace, shifted to 20 C by the beta relaxation's Arrhenius law (Ea 76 kJ/mol), 20 Hz to 20 kHz, about +/- 30 %";

/// The density at which kit::STICK_TIP_KG, the Z5A profile's contact-effective
/// mass, was integrated (crates/fs-couple/examples/percussion). The mass over
/// this density is the profile's own effective volume, so the hickory card's
/// density sets the stick's moving mass without rescaling its geometry.
const Z5A_DENSITY_ESTIMATE_KG_M3: f64 = 800.0;

/// The stick tip's radius (as the presets' kit::hertz_stick) and its
/// Hunt-Crossley loss, 88cccbb78's declared estimate (ruling 7486). Neither is
/// a card property.
const TIP_RADIUS_M: f64 = 0.005;

pub const PRESET_HEADS_FLAG: &str = "--preset-heads";
pub const PRESET_HEADS_RECEIPT: &str =
    "heads: PRESET, recording-fitted T60 (opt-in --preset-heads); not a sourced head loss";

/// Builds a drum from a preset spec, with both head tensions scaled by `tune`
/// (a drummer's tuning turn; 1 is the drum's own tuning). By default the drum
/// is `kit::card_drum(spec)`, whose tensions, strike point, wires and kick
/// beater replace the values fitted to a recording (ruling 7486); its heads
/// come from the film card and its stick from the hickory card, at the
/// standard gas's temperature. The heads' film loss is the film card's
/// loss-tangent curve, read at each head mode's own frequency; its receipt,
/// FILM_LOSS_SOURCE_NOTE and the edge loss's stated unknown join the notes.
/// The kick keeps the spec's felt beater, card_drum's declared estimate, and
/// says so (ruling 6433 (b)); its notes also say that no pillow is modelled.
/// A drum with snare wires binds the wire steel cards, so its strands are
/// coils. With `preset_heads` the drum is the recording-fitted preset, and
/// PRESET_HEADS_RECEIPT joins its notes.
pub fn drum(
    spec: &DrumSpec,
    tune: f64,
    hits: &[(f64, f64)],
    kick: bool,
    preset_heads: bool,
) -> Result<Piece, String> {
    if preset_heads {
        let mut piece = kit::drum(&kit::retune(*spec, tune), hits)?;
        piece.notes.push(PRESET_HEADS_RECEIPT.into());
        return Ok(piece);
    }
    let spec = &kit::retune(kit::card_drum(spec)?, tune);
    let gas = crate::standard_gas();
    let point = hickory_point(gas.temperature)?;
    let cards = KitMaterials::from_card_packs(
        HEAD_FILM,
        &[],
        HICKORY,
        &point,
        *kit::STICK_TIP_KG / Z5A_DENSITY_ESTIMATE_KG_M3,
        TIP_RADIUS_M,
        *kit::DECLARED_STICK_LOSS_S_M,
    )
    .and_then(|m| m.with_film_loss_curve("T", FILM_FREQUENCY_AXIS, gas.temperature))?;
    let cards = if spec.wires.is_some() {
        let shear = QueryPoint::new()
            .with(WIRE_SHEAR_STATE.0, WIRE_SHEAR_STATE.1)
            .map_err(|e| e.to_string())?;
        cards.with_snare_wire(
            WIRE_STEEL,
            &temperature_frequency_point(
                "T",
                gas.temperature,
                WIRE_STEEL_FREQUENCY.0,
                WIRE_STEEL_FREQUENCY.1,
            )?,
            WIRE_SHEAR,
            &shear,
        )?
    } else {
        cards
    };
    let cards = match spec.thin_parts {
        Some(solid) => cards.all_thin_parts_of(solid)?,
        None => cards,
    };
    let cards = if spec.head_losses == [None, None] { cards } else { cards.heads_lose(spec.head_losses)? };
    let mut piece = if kick {
        kit::kick_with_materials(spec, hits, gas, &cards)
    } else {
        kit::drum_with_materials(spec, hits, gas, &cards)
    }?;
    if spec.thin_parts.is_none() { piece.notes.push(FILM_LOSS_SOURCE_NOTE.into()); }
    // A solid of its own brings its own loss, and no coat.
    for (head, tangent) in ["struck", "other"].into_iter().zip(spec.head_losses) {
        if let (Some(t), None) = (tangent, spec.thin_parts) { piece.notes.push(format!("the {head} head loses as a sheet of the loss tangent {t} at every frequency, not as its bare film")); }
    }
    Ok(piece)
}

/// The ride the examples play: by default `kit::card_ride()`, the preset's
/// shape at the recorded ride's printed weight (MB 14574) in its alloy, CuSn8
/// (MB 13551); with `preset` the recording-fitted preset, in B20.
pub fn ride(preset: bool) -> CymbalSpec {
    if preset {
        kit::ride()
    } else {
        kit::card_ride()
    }
}

/// The crash the examples play: by default `kit::card_crash()`, the preset's
/// shape at one printed weight of the recorded crash's model (MB 14574) in its
/// alloy, CuSn8 (MB 13551); with `preset` the preset, in B20.
pub fn crash(preset: bool) -> CymbalSpec {
    if preset {
        kit::crash()
    } else {
        kit::card_crash()
    }
}

/// A cymbal struck with 88cccbb78's declared stick loss
/// (kit::DECLARED_CYMBAL_INTERFACE), or with `preset` the presets' fitted one.
pub fn cymbal(
    spec: &CymbalSpec,
    hits: &[(f64, f64, f64, f64)],
    preset: bool,
) -> Result<Piece, String> {
    if preset {
        kit::cymbal(spec, hits)
    } else {
        kit::cymbal_with_interface(spec, hits, &kit::DECLARED_CYMBAL_INTERFACE)
    }
}

/// The hi-hat with 88cccbb78's declared rim law, flat rims and 5 mm stick tip
/// (kit::DECLARED_HIHAT_RIM_LAW, DECLARED_CYMBAL_INTERFACE) on the card shells,
/// `kit::card_hihat_spec()`: the preset pair's shapes at one retailer's printed
/// weights for the recorded pair's model (MB 14574, 14839). With `preset`, the
/// presets' fitted interface on the preset shells.
pub fn hihat(gap: f64, pedal_n: f64, hits: &[(f64, f64)], preset: bool) -> Result<Piece, String> {
    if preset {
        kit::hihat(gap, pedal_n, hits)
    } else {
        kit::hihat_with_interface_and_specs(
            gap,
            pedal_n,
            hits,
            *kit::DECLARED_HIHAT_RIM_LAW,
            &kit::DECLARED_CYMBAL_INTERFACE,
            kit::card_hihat_spec(),
        )
    }
}

/// The hickory stick's shaft across a rounded edge of a solid (E Pa, nu).
pub fn shaft_over_edge(station_m: f64, edge_radius_m: f64, solid: (f64, f64)) -> Result<ShaftStrike, String> {
    let point = hickory_point(crate::standard_gas().temperature)?;
    ShaftStrike::from_card(HICKORY, &point, station_m, edge_radius_m, solid)
}

/// A cymbal struck once at its edge, at `speed` m/s, by the
/// hickory card's shaft at the declared shoulder station, the wood crushing
/// across its grain. The edge is taken fully rounded (half its thickness).
/// There is no default speed: a shaft strike is rendered as a ladder of speeds
/// (ruling 7373).
pub fn shaft_cymbal(spec: &kit::CymbalSpec, speed: Option<f64>) -> Result<Piece, String> {
    let speed = speed.ok_or(
        "crash-shaft has no default speed: give SPEED_M_S, the shaft's speed at the edge (render a ladder of speeds, ruling 7373)",
    )?;
    let gas = crate::standard_gas();
    let shaft = ShaftStrike::from_card(
        HICKORY,
        &hickory_point(gas.temperature)?,
        SHOULDER_STATION_M,
        0.5 * kit::edge_thickness(spec),
        (spec.elastic.0, spec.elastic.1),
    )?;
    kit::cymbal_struck_by(
        spec,
        &[(0.005, speed, 1.0)],
        gas,
        (shaft.mass_kg, shaft.law, Some(shaft.crush)),
        &shaft.notes,
    )
}

/// The open hat's rim opening on the card route: 88cccbb78's declared 8 mm (ruling 7520 G2).
pub const OPEN_HAT_OPENING_M: f64 = 0.008;
pub const OPEN_HAT_OPENING_NOTE: &str = "open hi-hat: rim opening 8 mm, the declared opening (88cccbb78); the recording's pedal position is unknown";
/// The presets' open-hat opening, picked by grade (bb1e5abf3).
pub const PRESET_OPEN_HAT_OPENING_M: f64 = 0.002;
pub const PRESET_OPEN_HAT_OPENING_NOTE: &str = "open hi-hat: rim opening 2 mm, PRESET, picked by grade (bb1e5abf3); not a declared or measured opening";

/// The open hi-hat, no pedal force: `hihat` at the declared opening, or with `preset` at the
/// presets' graded one. Its notes say which.
pub fn open_hihat(hits: &[(f64, f64)], preset: bool) -> Result<Piece, String> {
    let (gap, note) = if preset {
        (PRESET_OPEN_HAT_OPENING_M, PRESET_OPEN_HAT_OPENING_NOTE)
    } else {
        (OPEN_HAT_OPENING_M, OPEN_HAT_OPENING_NOTE)
    };
    let mut piece = hihat(gap, 0.0, hits, preset)?;
    piece.notes.push(note.into());
    Ok(piece)
}

/// `hihat` on the card route with its two shells given as (top, bottom), e.g. each with its T60
/// pair from print (`--shell-loss`). There is no preset form: the flag is refused on `--preset-heads`.
pub fn hihat_with_shells(gap: f64, pedal_n: f64, hits: &[(f64, f64)], shells: (CymbalSpec, CymbalSpec)) -> Result<Piece, String> {
    kit::hihat_with_interface_and_specs(
        gap,
        pedal_n,
        hits,
        *kit::DECLARED_HIHAT_RIM_LAW,
        &kit::DECLARED_CYMBAL_INTERFACE,
        shells,
    )
}

/// `open_hihat` on the card route (the declared opening) with its two shells given as (top, bottom).
pub fn open_hihat_with_shells(hits: &[(f64, f64)], shells: (CymbalSpec, CymbalSpec)) -> Result<Piece, String> {
    let mut piece = hihat_with_shells(OPEN_HAT_OPENING_M, 0.0, hits, shells)?;
    piece.notes.push(OPEN_HAT_OPENING_NOTE.into());
    Ok(piece)
}

/// The enclosed air of a drum of radius `a` is solved in its standing waves up to `c` times this over
/// `2 pi a`, so that it still loads head shapes of wavenumber 13 / a (the (0,4) and (7,2) shapes); the rest
/// of it is the uniform pressure of the cavity. A numerical choice, as the described vessels' cutoff is.
pub const AIR_MODES_ACROSS: f64 = 13.0;

/// What a bronze rim loses in closing on another, `F = K d^1.5 (1 + mu d')` [s/m]. BORROWED from glass spheres on brass
/// (Sandeep 2020, `data/matdb/seed-v1/sandeep-2020-glass-brass-n2-air-impact-interface`): they rebound at 0.80 of
/// 1.74 m/s and 0.76 of 2.43 m/s, so e = 1 - 0.107 v, and mu = 1.5 x 0.107 (Hunt and Crossley's relation, as
/// Marhefka and Orin give it, IEEE ICRA 1996, eq. 7). Without a loss two rims pressed together ring as a perfect spring.
pub const RIM_CLOSING_LOSS_S_M: f64 = 0.16;

/// What a drum's hoop and bearing edge give way with loss under a head's pull [m^2/N]
/// (`Body::attach_edge_loss`). FITTED to how fast the main note of real drums falls, on drums that stand free and
/// send out the sound of every shape: an undamped 12-inch tom loses 20 dB in 752 ms, 26.6 dB/s (R. Toulson,
/// Journal on the Art of Record Production 4, 2009, Fig. 5), one of the Salamander kit 30 dB/s. The 12-inch tom
/// with heads at 1886 and 1848 N/m, on a 16 mm grid, loses 26, 28, 31, 35 and 44 dB/s with 0, 2, 4, 8 and
/// 16e-8. A 14-inch snare drum without its strands agrees: beside two recorded strokes (VCSL, snare 2) its
/// four bands from 150 to 5000 Hz fall closest with 2e-8. Every other drum uses the same number.
pub const HOOP_LOSS_COMPLIANCE: f64 = 2e-8;

/// The pillow in a bass drum, against both heads: the measured porous fleece of [`crate::pillow`],
/// 0.10 m thick with air behind it. Thickness, backing and place are choices, not measurements.
const PILLOW: Pillow = Pillow {
    card: PillowCard::PintaFleeceFoam02,
    thickness_m: 0.10,
    backing: Backing::Air,
    patch: (0.0, -0.16, 0.0766),
};

/// The radius of a stick's patch on a head [m], four fifths of the cards' 5 mm tip. A stretched sheet wraps a
/// round tip of radius R until the slope at the patch's edge carries the load: sqrt(F R / 2 pi T), which
/// reaches 4 mm at 29 N on the snare's head and at 8 N on the floor tom's. The estimate only sets how deep the
/// head dents under the tip, by its logarithm.
pub const STICK_PATCH_M: f64 = 0.004;

/// What whoever plays or records a piece decides before the first stroke. The default is the piece's own
/// receiver, no floor, and every value of its cards.
#[derive(Clone, Debug, Default)]
pub struct Setup {
    /// Where the pressure is wanted, in the piece's own frame (origin at the centre of the struck surface,
    /// z out of it). None keeps the receiver the piece brings. A drum someone plays ([`playable`]) sends its sound
    /// round its shell to one place, so more than one is refused there unless `drums_in_wall` is set.
    pub receivers: Vec<[f64; 3]>,
    pub floor: Option<Floor>,
    /// Another loss compliance of a drum's hoops than [`HOOP_LOSS_COMPLIANCE`] [m^2/N]; 0 for none.
    pub hoop_loss: Option<f64>,
    /// How hard the strainer presses each strand on a drum's head [N/m].
    pub strand_load_per_m: Option<f64>,
    /// How hard the strainer pulls each strand of a drum's wires [N].
    pub strand_tension_n: Option<f64>,
    /// Each strand's pull as a multiple of the mean, from one side of the drum to the other
    /// ([`crate::kit::DrumSpec::strand_pulls`]). None pulls all alike.
    pub strand_pulls: Option<[f64; crate::kit::STRANDS]>,
    /// Strands whose pull stays the same however far they bow, for a comparison.
    pub strands_slack: bool,
    /// A drum whose heads load on the gas as if a wide wall surrounded each, for a comparison.
    pub drums_in_wall: bool,
    /// What the player has tuned a drum's struck head and its other head to [N/m]; None keeps the card's tensions.
    pub head_tensions: Option<[f64; 2]>,
    /// How the lugs of a drum's struck head and of its other head pull against one another, at equal steps
    /// from the x axis ([`crate::uneven_stretch`]); an empty list is an even pull.
    pub head_pulls: [Vec<f64>; 2],
    /// A drum's heads stretch where they slope ([`crate::Body::attach_held_stretch`]), not by one mean over all of a head.
    pub heads_stretch_locally: bool,
    /// What a drum's two heads and its wires are held on, if that is to move: shell, hoops and rods, on their stand.
    pub frame: Option<StiffFrame>,
    /// Another solid for a drum's heads and wires or for a plate, at the same thickness. A plate then loses inside
    /// itself what that solid's loss tangent takes at the two frequencies its own description states a decay for.
    pub solid: Option<ThinSolid>,
    /// Another striker: mass [kg], the law `F = K d^alpha (1 + mu d')`, and the radius of its patch [m].
    pub striker: Option<[f64; 5]>,
    /// A plate without the loss of the sound its own shapes send out.
    pub plates_silent: bool,
    /// A plate that loses the sound of all the waves its grid holds, not only of those it resolves
    /// ([`crate::Body::extend_shell_radiation`]).
    pub plates_lose_every_wave: bool,
    /// A plate whose short waves run at the sheet's speed on the grid it has ([`crate::wave_speed`]), not at the slower
    /// one of a plain lattice.
    pub waves_matched: bool,
    /// The slowest clock the solver may choose [Hz]: a half, a third or a quarter of the output's. None is the output's own.
    pub slowest_clock_hz: Option<f64>,
    /// The clock a single plate is stepped at [Hz] whatever its fastest shapes ask: the few that are too fast are slowed
    /// ([`crate::slowed_shapes`]). It stands before `slowest_clock_hz`.
    pub held_clock_hz: Option<f64>,
    /// Another end for a drum's standing air waves than [`AIR_MODES_ACROSS`].
    pub air_modes_across: Option<f64>,
    /// Another loss than [`RIM_CLOSING_LOSS_S_M`] of two plates' rims closing on each other, `F = K d^alpha (1 + mu d')` [s/m].
    pub rim_loss_s_m: Option<f64>,
    /// Another dry friction between two plates' rims than the card's.
    pub rim_friction: Option<f64>,
    /// Places at equal steps round two plates' rims at which the edges themselves meet
    /// ([`crate::Instrument::attach_line_contacts`]). None lets them meet only at the grid's nodes.
    pub rim_places: Option<usize>,
    /// Two plates on one rod held by felt that loses energy by an angle ([`crate::lossy_mount`]): the stiffness under the
    /// lower plate and that of the two felts about the upper one [N/m], and the loss tangent.
    pub felts: Option<[f64; 3]>,
    /// The waves a coarse grid cannot carry on a single plate: from the plate's own grid coarsened this much, up to
    /// this frequency [Hz] ([`crate::short_waves`]).
    pub short_waves: Option<(f64, f64)>,
    /// How far apart two plates' rims stand at equal steps round them, the first on the x axis, beside their opening [m]
    /// ([`crate::round_the_rim`]). Empty for rims that are flat.
    pub rim_relief_m: Vec<f64>,
    /// Another porous layer against a bass drum's heads than this file's [`PILLOW`]: the radius of the patch it covers on
    /// each and its thickness [m]. A radius of 0 leaves the drum empty, without the dashpot its card has in place of a pillow.
    pub pillow_m: Option<[f64; 2]>,
    /// The height up to which a drum lying on its side holds the pillow's porous stuff, in the heads' frame [m]. Its
    /// flat top faces the enclosed air and takes sound out of it ([`crate::absorbing_face`]). None leaves the air's
    /// waves to the shell's and the heads' skin friction.
    pub filled_to_m: Option<f64>,
    /// The loss tangents of the struck head and the other one as whole sheets, coat and all
    /// ([`crate::materials::KitMaterials::heads_lose`]). None keeps the bare film's.
    pub head_losses: [Option<f64>; 2],
    /// The share of a diffuse field's energy that a drum's round wall keeps at one reflection, in the six octaves from
    /// 125 Hz to 4 kHz ([`crate::absorbing_face::MeasuredWall`]). None leaves it the skins of a smooth rigid wall.
    pub wall_shares: Option<[f64; 6]>,
    /// Solve touching rims by sweeps, to this accuracy ([`crate::Instrument::contact_sweeps`]).
    pub sweeps: Option<crate::ContactSweeps>,
    /// Another relative accuracy than ten digits for contacts that are solved jointly
    /// ([`crate::ContactSolveControls::at_accuracy`]).
    pub contact_accuracy: Option<f64>,
}

impl Setup {
    /// One setting in the words of a description: its name and its value, several numbers parted by commas. These are
    /// the rows `set PIECE NAME VALUE` of a strike score and the rows a playable engine is given, so that both routes
    /// understand a described kit alike. `Ok(false)` is a name no setup has.
    pub fn read(&mut self, name: &str, value: &str) -> Result<bool, String> {
        let list = |text: &str| -> Result<Vec<f64>, String> {
            text.split(',')
                .map(|c| c.trim().parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("{name}: {c:?} is not a number")))
                .collect()
        };
        let sizes = || -> Result<Vec<f64>, String> {
            let values = list(value)?;
            if values.iter().any(|v| *v < 0.0) { return Err(format!("the numbers of {name} are not negative: {value:?}")); }
            Ok(values)
        };
        let one = || -> Result<f64, String> {
            match list(value)?.as_slice() {
                &[v] => Ok(v),
                _ => Err(format!("{name} is one number, not {value:?}")),
            }
        };
        let either = |yes: &str, no: &str| -> Result<bool, String> {
            if value == yes { return Ok(true); }
            if value == no { return Ok(false); }
            Err(format!("{name} is {yes} or {no}, not {value:?}"))
        };
        match name {
            "strand-load" => self.strand_load_per_m = Some(one()?),
            "strand-tension" => {
                let (pull, slack) = value.split_once(',').map_or((value, false), |(pull, how)| (pull, how.trim() == "constant"));
                if value.contains(',') && !slack { return Err(format!("a strand's pull may be followed by \"constant\", not {value:?}")); }
                self.strand_tension_n = Some(list(pull)?[0]);
                self.strands_slack = slack;
            }
            "strand-pulls" => {
                self.strand_pulls = Some(sizes()?.try_into()
                    .map_err(|_| format!("strand-pulls are {} numbers, one for every strand, not {value:?}", crate::kit::STRANDS))?);
            }
            "stands" => self.drums_in_wall = either("in-wall", "free")?,
            "heads" => self.head_tensions = Some(sizes()?.try_into().map_err(|_| format!("heads are two tensions, not {value:?}"))?),
            "lugs" => {
                let heads: Vec<Vec<f64>> = value.split(';').map(&list).collect::<Result<_, _>>()?;
                self.head_pulls = heads.try_into().map_err(|_| format!("lugs are two lists of pulls, not {value:?}"))?;
            }
            "stretch" => self.heads_stretch_locally = either("local", "mean")?,
            "frame" => {
                let [mass_kg, gyration_m, support_hz, support_damping]: [f64; 4] = sizes()?.try_into()
                    .map_err(|_| "a frame is a mass, a radius of gyration, a frequency and a damping".to_string())?;
                self.frame = Some(StiffFrame { mass_kg, gyration_m, support_hz, support_damping });
            }
            "solid" => self.solid = Some(ThinSolid::from_numbers(&list(value)?)?),
            "striker" => self.striker = Some(sizes()?.try_into().map_err(|_| format!("a striker is five numbers, not {value:?}"))?),
            "air-loss" if value == "off" => self.plates_silent = true,
            "air-loss" if value == "all" => self.plates_lose_every_wave = true,
            "wave-speed" if value == "sheet" => self.waves_matched = true,
            "clock" => self.slowest_clock_hz = Some(one()?),
            "clock-held" => self.held_clock_hz = Some(one()?),
            "air-reach" => self.air_modes_across = Some(one()?),
            "rim-relief" => self.rim_relief_m = list(value)?,
            "filled-to" => self.filled_to_m = Some(one()?),
            "head-loss" => self.head_losses = match sizes()?.as_slice() {
                &[struck] => [Some(struck), None],
                &[struck, other] => [Some(struck), Some(other)],
                _ => return Err(format!("head-loss is the struck head's loss tangent, and the other's after a comma, not {value:?}")),
            },
            "wall-absorbs" => {
                self.wall_shares = Some(sizes()?.try_into().map_err(|_| format!("a wall absorbs six shares, from 125 Hz to 4 kHz, not {value:?}"))?);
            }
            "pillow" => {
                self.pillow_m = Some(sizes()?.try_into().map_err(|_| format!("a pillow is the radius of its patch and its thickness, not {value:?}"))?);
            }
            "rim-loss" => self.rim_loss_s_m = Some(one()?),
            "rim-friction" => self.rim_friction = Some(one()?),
            "felts" => {
                self.felts = Some(sizes()?.try_into().map_err(|_| format!("felts are two stiffnesses and a loss tangent, not {value:?}"))?);
            }
            "rim-places" => {
                self.rim_places = Some(value.parse().ok().filter(|n| *n > 0).ok_or_else(|| format!("rim-places is a count, not {value:?}"))?);
            }
            "short-waves" => match sizes()?.as_slice() {
                &[scale, hz] if scale > 0.0 && hz > 0.0 => self.short_waves = Some((scale, hz)),
                _ => return Err(format!("short waves are the scale of the grid they come from and the highest frequency, not {value:?}")),
            },
            "contact-accuracy" => match one()? {
                relative if (1e-10..=1e-3).contains(&relative) => self.contact_accuracy = Some(relative),
                other => return Err(format!("contact-accuracy lies between 1e-10 and 1e-3, not {other:e}")),
            },
            "sweeps" => {
                let (most, tolerance) = value.split_once(',').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))
                    .ok_or_else(|| format!("sweeps are a count and a tolerance, not {value:?}"))?;
                self.sweeps = Some(crate::ContactSweeps { most, tolerance });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// A piece of the kit ready for [`crate::live::Live::from_assembly`].
pub struct Assembly {
    pub piece: Piece,
    pub impact: SurfaceImpact,
    /// What a foot can pull on: a (body, node).
    pub pull: Option<(usize, usize)>,
    /// A drum's enclosed air and the standing waves the solve keeps in it.
    pub air: Option<(Cylinder, Vec<CylinderAirMode>)>,
    /// The patch of the striker where a head dents under it ([`Live::giving_under_patch`]).
    pub patch_m: Option<f64>,
    /// The body of the struck plate's short waves ([`Live::with_short_waves`]).
    pub short: Option<usize>,
}

/// A piece on its cards for someone to play: under its own name, asleep while nothing moves.
pub fn playable(name: &str, scale: f64, setup: &Setup) -> Result<Live, String> {
    let Assembly { mut piece, impact, pull, patch_m, short, air } = assemble(name, scale, setup)?;
    // A drum has no wall round either head: its sound passes round the shell to whoever plays it.
    let round = match &air {
        Some((shell, _)) if !setup.drums_in_wall => {
            let body = FreeCylinder { top: [0.0; 3], radius: shell.radius, depth: shell.depth };
            Some(stand_free(&mut piece.instrument, body).map_err(|e| format!("{name}: {e}"))?)
        }
        _ => None,
    };
    let mut live = Live::from_assembly(piece.instrument, impact, pull, piece.settle)
        .map_err(|e| format!("{name} at scale {scale}: {e}"))?;
    live.round = round;
    if let Some(patch) = patch_m { live = live.giving_under_patch(patch)?; }
    if let Some(short) = short { live = live.with_short_waves(short)?; }
    live.name = name.into();
    // The slowest motion under the foot is the rod on its spring, at about 6 Hz: critical at 2 x 2 pi x 6 = 80 1/s.
    Ok(live.sleeping_when_quiet().folding_mirrors().settling_by_drag(80.0))
}

/// A receipt's first lines; the rest lists every shape.
fn summary(lines: Vec<String>, notes: &mut Vec<String>) {
    notes.extend(lines.into_iter().take(3));
}

/// A piece of the kit on its sourced cards, its described grid coarsened by `scale`. A drum's two heads also
/// push air round its shell when they move the same way (the piece's closed-body table gives the length of
/// that dipole), stir the standing waves inside, and pull on hoops that lose energy; a plate loses the sound
/// its shapes send out.
pub fn assemble(name: &str, scale: f64, setup: &Setup) -> Result<Assembly, String> {
    if !scale.is_finite() || scale < 1.0 { return Err(format!("the grid scale must be a number of at least 1, not {scale}")); }
    // The builder's one stroke only creates the stick's contact; it is taken out again below.
    let one = [(0.0, 1.0)];
    let hoop = setup.hoop_loss.unwrap_or(HOOP_LOSS_COMPLIANCE);
    if ["hihat", "splash", "crash", "ride"].contains(&name) {
        // What only a drum has would do nothing here, without a word.
        let drums = [("filled-to", setup.filled_to_m.is_some()), ("wall-absorbs", setup.wall_shares.is_some()),
            ("head-loss", setup.head_losses != [None, None]), ("strand-pulls", setup.strand_pulls.is_some())];
        if let Some((row, _)) = drums.iter().find(|(_, set)| *set) { return Err(format!("{name}: {row} is a drum's, and this is none")); }
    }
    if setup.plates_lose_every_wave && (setup.plates_silent || !["hihat", "splash", "crash", "ride"].contains(&name)) {
        return Err(format!("{name}: air-loss all is for a cymbal, and not beside air-loss off"));
    }
    if setup.rim_places.is_some() && name != "hihat" { return Err(format!("{name}: rim-places are where two rims meet, and it has no second one")); }
    if setup.felts.is_some() && name != "hihat" { return Err(format!("{name}: felts are those of two plates on one rod, and it has no such pair")); }
    type Built = (Piece, f64, f64, Option<(Cylinder, Vec<CylinderAirMode>)>);
    let drum_of = |mut spec: DrumSpec, kick: bool, table: &str| -> Result<Built, String> {
        spec.grid *= scale;
        spec.strand_load_per_m = setup.strand_load_per_m;
        spec.strand_tension_n = setup.strand_tension_n;
        spec.strand_pulls = setup.strand_pulls;
        spec.strands_stretch = !setup.strands_slack;
        spec.head_tensions = setup.head_tensions;
        spec.free_standing = !setup.drums_in_wall;
        spec.local_stretch = setup.heads_stretch_locally;
        spec.thin_parts = setup.solid;
        spec.head_losses = setup.head_losses;
        let air_modes_hz = setup.air_modes_across.unwrap_or(AIR_MODES_ACROSS) * 343.0 / (2.0 * std::f64::consts::PI * spec.radius);
        spec.head_dipole = Some(kit::head_dipole_from_table(table, Some(air_modes_hz))?);
        spec.pillow = match (kick, setup.pillow_m) {
            (true, None) => Some(PILLOW),
            (true, Some([radius, thickness_m])) if radius > 0.0 =>
                Some(Pillow { thickness_m, patch: (PILLOW.patch.0, PILLOW.patch.1, radius), ..PILLOW }),
            (true, Some(_)) => { spec.muffle = None; None }
            (false, None) => None,
            (false, Some(_)) => return Err(format!("{} holds no pillow", spec.name)),
        };
        let foot = if kick { kit::card_drum(&spec)?.striker.2 } else { 0.0 };
        let mut piece = drum(&spec, 1.0, &one, kick, false)?;
        if let Some([struck, other]) = setup.head_tensions { piece.notes.push(format!("heads tuned by the player to {struck} and {other} N/m, not to the card's tensions")); }
        if setup.heads_stretch_locally { piece.notes.push("heads that stretch where they slope".into()); }
        // The fastest air wave must be followed too: the fit of its wall layers ends at a fifth of the clock.
        if let Some(hz) = setup.slowest_clock_hz { kit::slow_clock(&mut piece, kit::clock_from(hz, 5.0 * air_modes_hz))?; }
        let air = kit::attach_cavity_modes_with(&mut piece, &spec, air_modes_hz, true)?;
        piece.notes.push(air);
        let shape = Cylinder { radius: spec.radius, depth: spec.depth };
        let waves = shape.modes(piece.instrument.gas().sound_speed, air_modes_hz)?;
        if let Some(level) = setup.filled_to_m {
            let layer = crate::absorbing_face::Layer { card: PILLOW.card.card(), thickness_m: shape.mean_depth_below(level)? };
            let full = shape.share_below(level)?;
            if full > 0.25 {
                return Err(format!("{}: filled to {level} m it would be {:.0} % full, and past a quarter the waves' loss comes out several times too low (absorbing_face.rs)", spec.name, 100.0 * full));
            }
            let (from, to) = layer.measured_hz();
            let past = waves.iter().filter(|md| !(from..=to).contains(&(md.omega / (2.0 * std::f64::consts::PI)))).count();
            let faces = waves.iter().map(|md| shape.flat_face_sq(md, level)).collect::<Result<Vec<f64>, String>>()?;
            let air = piece.instrument.air_modes.len() - 1;
            let rates = piece.instrument.attach_absorbing_face(air, &layer, &faces)?;
            let (least, most) = rates.iter().fold((f64::INFINITY, 0.0f64), |(l, m), &r| (l.min(r), m.max(r)));
            piece.notes.push(format!("{}: filled with {} up to {level} m, {:.0} mm deep in the mean; its top takes sound from the {} waves of the air, which fall by {least:.0} to {most:.0} 1/s for it ({past} of them outside the {from} to {to} Hz the layer was measured at; first order, each wave at its own frequency)",
                spec.name, layer.card.name, 1e3 * layer.thickness_m, rates.len()));
        }
        if let Some(shares) = setup.wall_shares {
            let wall = crate::absorbing_face::MeasuredWall::new(shares.iter().enumerate().map(|(i, a)| (125.0 * f64::from(1u32 << i), *a)).collect())?;
            // Stuffing covers the wall below its top.
            let bare = setup.filled_to_m.unwrap_or(-spec.radius);
            let faces = waves.iter().map(|md| shape.round_wall_sq(md, bare)).collect::<Result<Vec<f64>, String>>()?;
            let air = piece.instrument.air_modes.len() - 1;
            let rates = piece.instrument.attach_absorbing_face(air, &wall, &faces)?;
            let (least, most) = rates.iter().fold((f64::INFINITY, 0.0f64), |(l, m), &r| (l.min(r), m.max(r)));
            piece.notes.push(format!("{}: its round wall keeps {shares:?} of a diffuse field at one reflection from 125 Hz to 4 kHz, its skins included; the {} waves of the air fall by {least:.0} to {most:.0} 1/s for it",
                spec.name, rates.len()));
        }
        for (head, pulls) in ["batter", "resonant"].into_iter().zip(&setup.head_pulls) {
            let head = format!("{} {head}", spec.name);
            let body = piece.instrument.bodies.iter_mut().find(|b| b.name == head).ok_or_else(|| format!("no body named {head:?}"))?;
            if hoop > 0.0 { piece.notes.extend(body.attach_edge_loss(spec.radius, hoop)?); }
            if !pulls.is_empty() { piece.notes.extend(body.attach_uneven_stretch(spec.radius, 0.0, pulls)?); }
        }
        Ok((piece, spec.radius, foot, Some((shape, waves))))
    };
    let mut short_waves: Option<Body> = None;
    if setup.short_waves.is_some() && !["splash", "crash", "ride"].contains(&name) {
        return Err(format!("{name}: short waves are kept beside the grid of a single plate only"));
    }
    if setup.held_clock_hz.is_some() && !["splash", "crash", "ride"].contains(&name) {
        return Err(format!("{name}: a clock is held for a single plate only"));
    }
    if setup.waves_matched && !["splash", "crash", "ride", "hihat"].contains(&name) {
        return Err(format!("{name}: wave-speed sheet is for a cymbal"));
    }
    let cast = |spec: CymbalSpec| {
        let spec = CymbalSpec { waves_matched: setup.waves_matched, ..spec };
        match &setup.solid {
            Some(solid) => CymbalSpec { elastic: solid.elastic(), t60: spec.t60.map(|(hz, _)| (hz, solid.t60_s(hz))), ..spec },
            None => spec,
        }
    };
    let mut plate = |spec: CymbalSpec, tip: f64| -> Result<Built, String> {
        let mut spec = cast(spec);
        let own_grid = spec.grid;
        spec.grid *= scale;
        let radius = spec.radius;
        let mut piece = cymbal(&spec, &[(0.0, 1.0, 0.6, tip)], false)?;
        match (setup.held_clock_hz, setup.slowest_clock_hz) {
            (Some(hz), _) => kit::hold_clock(&mut piece, hz)?,
            (None, Some(hz)) => kit::slow_clock(&mut piece, hz)?,
            (None, None) => {}
        }
        if let Some((fine, to_hz)) = setup.short_waves {
            if setup.plates_silent { return Err(format!("{name}: its short waves come with the sound they lose, so they cannot be kept on a plate that loses none")); }
            if !(fine < scale) { return Err(format!("{name}: short waves come from a finer grid than the plate's own, not from scale {fine} beside {scale}")); }
            let fine_plate = kit::cymbal_plate(&CymbalSpec { grid: own_grid * fine, ..spec })?;
            let ins = &piece.instrument;
            short_waves = Body::short_waves(&fine_plate, &ins.bodies[0], to_hz, ins.rate, ins.gas(), radius)?;
            if let Some(hz) = short_waves.as_ref().map(Body::short_wave_hz) {
                piece.notes.push(format!("{} short waves of {:.0} to {:.0} Hz beside the grid, from one of {:.1} mm",
                    hz.len(), hz[0], hz[hz.len() - 1], own_grid * fine * 1e3));
            }
        }
        if !setup.plates_silent { summary(kit::attach_shell_radiation(&mut piece, &spec)?, &mut piece.notes); }
        if setup.plates_lose_every_wave { let line = kit::extend_shell_radiation(&mut piece, &spec)?; piece.notes.push(line); }
        Ok((piece, radius, 0.0, None))
    };
    let (mut piece, radius_m, mut footprint_m, air) = match name {
        "kick" => drum_of(kit::kick(), true, include_str!("../data/closed-body/kick.tsv"))?,
        "snare" => drum_of(kit::snare(), false, include_str!("../data/closed-body/snare.tsv"))?,
        "snare-off" => drum_of(kit::snare_wires_off(), false, include_str!("../data/closed-body/snare-off.tsv"))?,
        "tom-12" => drum_of(kit::tom(12.0), false, include_str!("../data/closed-body/tom-12.tsv"))?,
        "tom-14" => drum_of(kit::tom(14.0), false, include_str!("../data/closed-body/tom-14.tsv"))?,
        "hihat" => {
            let (top, bottom) = kit::card_hihat_spec();
            let (mut top, mut bottom) = (cast(top), cast(bottom));
            top.grid *= scale;
            bottom.grid *= scale;
            let radius = top.radius;
            // The rest opening of the shared browser pair; the pedal closes it.
            let own = |c: &CymbalSpec| CymbalSpec { ..*c };
            let mut rims = *kit::DECLARED_HIHAT_RIM_LAW;
            let Law::Power { mu, .. } = &mut rims;
            *mu = setup.rim_loss_s_m.unwrap_or(RIM_CLOSING_LOSS_S_M);
            let loss = *mu;
            let mut faces = *kit::DECLARED_CYMBAL_INTERFACE;
            if let Some(friction) = setup.rim_friction { faces.hat_rim_friction = friction; }
            if let Some(places) = setup.rim_places { faces.hat_rim_places = places; }
            faces.hat_felts = setup.felts.map(|[cup_n_m, clutch_n_m, loss_tangent]| kit::HatFelts { cup_n_m, clutch_n_m, loss_tangent });
            let mut piece = kit::hihat_with_interface_and_specs(0.002, 0.0, &one, rims, &faces, (own(&top), own(&bottom)))?;
            piece.notes.push(format!("in this piece, unlike the shared interface's note, the rims also lose energy as they close, mu {loss} s/m, beside their friction {}", faces.hat_rim_friction));
            if !setup.rim_relief_m.is_empty() {
                let rise = |[x, y]: [f64; 2]| crate::round_the_rim(&setup.rim_relief_m, y.atan2(x));
                let pairs = piece.instrument.add_face_relief(1, 0, rise)?;
                piece.notes.push(format!("rims with relief at {pairs} contacts: {:?} m at equal steps", setup.rim_relief_m));
            }
            if let Some(hz) = setup.slowest_clock_hz { kit::slow_clock(&mut piece, hz)?; }
            if !setup.plates_silent {
                for shell in [&top, &bottom] { summary(kit::attach_shell_radiation(&mut piece, shell)?, &mut piece.notes); }
            }
            if setup.plates_lose_every_wave {
                for shell in [&top, &bottom] { let line = kit::extend_shell_radiation(&mut piece, shell)?; piece.notes.push(line); }
            }
            (piece, radius, 0.0, None)
        }
        "splash" => plate(kit::card_splash(), 0.005)?,
        "crash" => plate(crash(false), 0.008)?,
        "ride" => plate(ride(false), 0.004)?,
        other => return Err(format!("unknown kit piece {other}")),
    };
    if setup.solid.is_some() && setup.head_losses != [None, None] {
        piece.notes.push("the heads are of another solid, whose own loss stands in place of head-loss".into());
    }
    if setup.waves_matched {
        piece.notes.push("its short waves run at the sheet's speed on this grid, their error of the fourth order in the pitch (wave_speed)".into());
    }
    if let Some(s) = &setup.solid {
        piece.notes.push(format!("its thin parts are of another solid: E {:.3e} Pa, nu {}, {} kg/m^3, loss tangent {}", s.young_pa, s.poisson, s.density_kg_m3, s.loss_tangent));
    }
    let patch_m = (air.is_some() && footprint_m == 0.0 && setup.striker.is_none()).then_some(STICK_PATCH_M);
    let ins = &mut piece.instrument;
    ins.contact_sweeps = setup.sweeps;
    if let Some(relative) = setup.contact_accuracy { ins.contact_solver_controls = ins.contact_solver_controls.at_accuracy(relative); }
    ins.strikes.clear();
    if !setup.receivers.is_empty() {
        let own = ins.mics.first().ok_or("the piece brings no receiver")?.clone();
        ins.mics = setup.receivers.iter().map(|&pos| {
            let mut mic = own.clone();
            mic.pos = pos;
            mic.floor = None;
            mic
        }).collect();
    }
    if setup.floor.is_some() {
        for mic in &mut ins.mics { mic.floor = setup.floor; }
    }
    if let Some([mass, k, alpha, mu, patch]) = setup.striker {
        // Every kit builder adds its striker and that striker's contact last.
        let (Some(body), Some(contact)) = (ins.bodies.last_mut(), ins.contacts.last_mut()) else { return Err(format!("{name} has no striker")) };
        body.mass[0] = mass;
        contact.law = Law::Power { k, alpha, mu };
        footprint_m = patch;
    }
    if ins.contacts.is_empty() { return Err(format!("{name} has no striker")); }
    if let Some(frame) = &setup.frame {
        if air.is_none() { return Err(format!("{name} hangs on no shell that could move")); }
        // `w` counts outward: up on the struck head, down on the other and on the wires below it.
        let held: Vec<(usize, f64)> = ins.bodies.iter().enumerate()
            .filter(|(_, b)| b.radiates || b.name.starts_with("wire ")).map(|(i, b)| (i, if b.radiates { b.facing } else { -1.0 })).collect();
        ins.carry(frame, &held)?;
        piece.notes.push(format!("{} of its bodies are held on a stiff frame of {} kg, radius of gyration {} m, free to move at {} Hz on its stand with {} of the critical damping", held.len(), frame.mass_kg, frame.gyration_m, frame.support_hz, frame.support_damping));
    }
    let impact = SurfaceImpact {
        surface: 0,
        probe: ins.bodies.len() - 1,
        interface: ImpactInterface::Existing(ins.contacts.len() - 1),
        radius_m,
        footprint_m,
        clearance_m: 2e-4,
    };
    let pull = ins.bodies.iter().position(|b| b.name == "rod").map(|body| (body, 0));
    let short = short_waves.map(|body| ins.add(body));
    Ok(Assembly { piece, impact, pull, air, patch_m, short })
}
