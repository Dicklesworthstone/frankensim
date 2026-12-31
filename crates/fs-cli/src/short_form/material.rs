//! A material by the name people use, and the one card it means.
//!
//! Search built-in cards, cards beside the short file and installed materials. A card answers to a name when it has
//! every word of it. Cards without a thermal conductivity over the temperatures of the run are left out first; if two
//! different ones remain, both are shown and the reader chooses.

use std::path::Path;

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSelection, ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack,
    NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey, PropertySample, PropertyValue,
    Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_project::{TEMPERATURE_AXIS, THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY};
use fs_qty::{Dims, QtyAny};

use super::measure::Kind;
use super::{Assumed, Effect, Line, Lines, Refused};
use crate::cards::{CardPackKind, CardPackRefusal, CardPackSet, RawCardPack};

/// A card that comes with the program, so that a short file runs in an empty folder.
struct BuiltIn {
    /// As a reader writes it.
    name: &'static str,
    file: &'static str,
    bytes: &'static [u8],
    /// How far off its conductivity may be, and why.
    tolerance: (f64, &'static str),
}

/// The source of the cast alloys' cards and of their 7 percent.
const CAST: &str = "Roy and others (2017), Table 5, for one composition and heat treatment; the authors put the uncertainty at about 7 percent and name no confidence level";

const BUILT_IN: &[BuiltIn] = &[
    BuiltIn {
        name: "aluminum 6061-T6",
        file: "aluminum-6061-t6-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-6061-t6-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.10,
            "MIL-HDBK-5J Figure 3.6.2.0 for the T6 temper, which states no uncertainty; 10 percent is an assumption of the short form and reaches the 167 W/m/K of many data sheets",
        ),
    },
    BuiltIn {
        name: "aluminum 2024-T3",
        file: "aluminum-2024-t3-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-2024-t3-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.10,
            "MIL-HDBK-5J Figure 3.2.3.0 for the T3 and T4 tempers, which states no uncertainty; 10 percent is an assumption of the short form",
        ),
    },
    BuiltIn {
        name: "aluminum 7075-T6",
        file: "aluminum-7075-t6-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-7075-t6-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.10,
            "MIL-HDBK-5J Figure 3.7.6.0 for the T6 tempers, which states no uncertainty; 10 percent is an assumption of the short form",
        ),
    },
    BuiltIn {
        name: "aluminum A356-T6",
        file: "aluminum-a356-t6-cast-ornl.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-a356-t6-cast-ornl.fsmcdpk"),
        tolerance: (0.07, CAST),
    },
    BuiltIn {
        name: "aluminum 356-T6",
        file: "aluminum-356-t6-cast-ornl.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-356-t6-cast-ornl.fsmcdpk"),
        tolerance: (0.07, CAST),
    },
    BuiltIn {
        name: "aluminum 319-T7",
        file: "aluminum-319-t7-cast-ornl.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-319-t7-cast-ornl.fsmcdpk"),
        tolerance: (0.07, CAST),
    },
    BuiltIn {
        name: "aluminum 206-T6",
        file: "aluminum-206-t6-cast-ornl.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-206-t6-cast-ornl.fsmcdpk"),
        tolerance: (0.07, CAST),
    },
    BuiltIn {
        name: "pure aluminum",
        file: "aluminum-pure-nasa.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-pure-nasa.fsmcdpk"),
        tolerance: (
            0.10,
            "NASA-CR-71699 Table I-1, for annealed aluminum of 99.996 percent, which states no uncertainty; 10 percent is an assumption of the short form, and alloys conduct less",
        ),
    },
    BuiltIn {
        name: "pure copper",
        file: "copper-pure-nasa.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/copper-pure-nasa.fsmcdpk"),
        tolerance: (
            0.10,
            "NASA-CR-71699 Table I-4, for annealed copper of 99.999 percent, which states no uncertainty; 10 percent is an assumption of the short form, and alloys conduct less",
        ),
    },
    BuiltIn {
        name: "mild steel",
        file: "steel-mild-carbon-structural-a36-nist-ncstar-1-3.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/steel-mild-carbon-structural-a36-nist-ncstar-1-3.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "NIST NCSTAR 1-3E, which says that structural steel of an unknown composition cannot be given to better than 20 percent",
        ),
    },
    BuiltIn {
        name: "magnesium AZ31B",
        file: "magnesium-az31b-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/magnesium-az31b-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.30,
            "MIL-HDBK-5J Figure 4.2.1.0 for the O and H24 tempers, which states no uncertainty; 30 percent reaches the 96 W/m/K of several suppliers' sheets",
        ),
    },
    BuiltIn {
        name: "titanium Ti-6Al-4V",
        file: "titanium-ti6al4v-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/titanium-ti6al4v-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.10,
            "MIL-HDBK-5J Figure 5.4.1.0, which states no uncertainty; 10 percent is an assumption of the short form",
        ),
    },
    BuiltIn {
        name: "brass 70/30",
        file: "brass-70-30-c26000-ho-1978.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/brass-70-30-c26000-ho-1978.fsmcdpk"),
        tolerance: (
            0.10,
            "Ho and others, J. Phys. Chem. Ref. Data 7, 959 (1978), Table 17, which states 10 percent, for an alloy without lead",
        ),
    },
    BuiltIn {
        name: "red brass 85/15",
        file: "brass-85-15-c23000-ho-1978.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/brass-85-15-c23000-ho-1978.fsmcdpk"),
        tolerance: (
            0.10,
            "Ho and others, J. Phys. Chem. Ref. Data 7, 959 (1978), Table 17, which states 10 percent, for an alloy without lead",
        ),
    },
    BuiltIn {
        name: "expanded polystyrene",
        file: "eps-nist-srm1453-2013.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk"
        ),
        tolerance: (
            0.015,
            "NIST SP 260-175 for SRM 1453, 1.5 percent at 95 percent confidence",
        ),
    },
    BuiltIn {
        name: "glass wool",
        file: "glass-wool-fiberglass-batt-nbs-srm1451.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/glass-wool-fiberglass-batt-nbs-srm1451.fsmcdpk"
        ),
        tolerance: (
            0.10,
            "NBS SP 260-103, 3 percent for the lot of SRM 1451; 10 percent is an assumption of the short form and reaches the other blankets of 1974 in NIST SRD 81",
        ),
    },
    BuiltIn {
        name: "stainless 304",
        file: "stainless-304-304l-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-304-304l-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.15,
            "Ho and Chu, CINDAS Report 45 (1977), Table 2, stated to 5 percent; 15 percent reaches the lower values that ANL-75-55 gives for 304L",
        ),
    },
    BuiltIn {
        name: "stainless 316",
        file: "stainless-316-316l-nasa-cr-54151.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/stainless-316-316l-nasa-cr-54151.fsmcdpk"
        ),
        tolerance: (
            0.12,
            "NASA CR-54151, measured on 316 to 5 percent; 12 percent reaches NIST's higher curve for 316 up to 300 K and its lower one for 316L from 500 K",
        ),
    },
    BuiltIn {
        name: "dry plywood",
        file: "plywood-dry-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/plywood-dry-nist-srd81.fsmcdpk"),
        tolerance: (
            0.15,
            "NIST SRD 81, nine measurements within 4 percent of the card, which states no uncertainty; 15 percent is an assumption of the short form and reaches the dried plywood that FSRI measured",
        ),
    },
    BuiltIn {
        name: "damp plywood",
        file: "plywood-10-percent-water-nist-srd81.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/plywood-10-percent-water-nist-srd81.fsmcdpk"
        ),
        tolerance: (
            0.15,
            "NIST SRD 81, three measurements of one sample with 10 percent water, which states no uncertainty; 15 percent is an assumption of the short form and reaches the plywood that FSRI measured as delivered",
        ),
    },
    BuiltIn {
        name: "Douglas fir",
        file: "douglas-fir-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/douglas-fir-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "southern pine",
        file: "pine-loblolly-southern-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/pine-loblolly-southern-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "white pine",
        file: "pine-eastern-white-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/pine-eastern-white-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "spruce",
        file: "spruce-white-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/spruce-white-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "western red cedar",
        file: "cedar-western-red-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/cedar-western-red-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "red oak",
        file: "oak-northern-red-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/oak-northern-red-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "sugar maple",
        file: "maple-sugar-12-percent-water-fpl-gtr282.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/maple-sugar-12-percent-water-fpl-gtr282.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "the Wood Handbook of 2021 warns that actual wood may differ by as much as 20 percent",
        ),
    },
    BuiltIn {
        name: "corkboard",
        file: "corkboard-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/corkboard-nist-srd81.fsmcdpk"),
        tolerance: (
            0.10,
            "NIST SRD 81, 107 measurements within 5 percent of the card, for 101 to 139 kg/m3, which states no uncertainty; 10 percent is an assumption of the short form",
        ),
    },
    BuiltIn {
        name: "mineral wool",
        file: "mineral-wool-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/mineral-wool-nist-srd81.fsmcdpk"),
        tolerance: (
            0.15,
            "NIST SRD 81, 25 measurements within 10 percent of the card, for 58 to 104 kg/m3, which states no uncertainty; 15 percent is an assumption of the short form, and lighter wool conducts more",
        ),
    },
    BuiltIn {
        name: "wood fiberboard",
        file: "wood-fiberboard-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/wood-fiberboard-nist-srd81.fsmcdpk"),
        tolerance: (
            0.15,
            "NIST SRD 81, 110 measurements within 15 percent of the card, for insulating board of 203 to 327 kg/m3, which states no uncertainty; 15 percent is an assumption of the short form",
        ),
    },
    BuiltIn {
        name: "acrylic",
        file: "acrylic-pmma-npl-mat7.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/acrylic-pmma-npl-mat7.fsmcdpk"),
        tolerance: (
            0.06,
            "NPL Report MAT 7, Table 3, stated to 3 percent; 6 percent reaches what NIST measured on other acrylic",
        ),
    },
    BuiltIn {
        name: "rigid PVC",
        file: "pvc-rigid-sheldon-lane-1965.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/pvc-rigid-sheldon-lane-1965.fsmcdpk"),
        tolerance: (
            0.15,
            "Sheldon and Lane (1965), read from a figure, which states no uncertainty; 15 percent is an assumption of the short form and reaches the 0.138 W/(m K) of one maker of pipe",
        ),
    },
    BuiltIn {
        name: "polypropylene",
        file: "polypropylene-isotactic-eiermann-1965.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/polypropylene-isotactic-eiermann-1965.fsmcdpk"
        ),
        tolerance: (
            0.20,
            "Eiermann (1965), read from a figure, which states no uncertainty; 20 percent is an assumption of the short form and reaches 0.280 W/(m K), measured on one other sample",
        ),
    },
    BuiltIn {
        name: "low density polyethylene",
        file: "polyethylene-low-density-eiermann-1962.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/polyethylene-low-density-eiermann-1962.fsmcdpk"
        ),
        tolerance: (
            0.10,
            "Eiermann (1962), read from a figure, for 923 kg/m3, which states no uncertainty; 10 percent is an assumption of the short form, and high-density polyethylene conducts about 30 percent more",
        ),
    },
    BuiltIn {
        name: "PTFE",
        file: "ptfe-teflon-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/ptfe-teflon-nist-srd81.fsmcdpk"),
        tolerance: (
            0.25,
            "NIST SRD 81, two measurements of one sample, stated to 1 percent; 25 percent reaches the 0.20 W/(m K) of one maker and the 0.273 of another NIST card",
        ),
    },
    BuiltIn {
        name: "unfilled epoxy",
        file: "epoxy-828-unfilled-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/epoxy-828-unfilled-nist-srd81.fsmcdpk"),
        tolerance: (
            0.10,
            "NIST SRD 81, two measurements of one sample, to the 10 percent of the database's field notes; epoxy with a mineral filler conducts more",
        ),
    },
    BuiltIn {
        name: "nylon 6",
        file: "nylon-6-hattori-1962.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/nylon-6-hattori-1962.fsmcdpk"),
        tolerance: (
            0.15,
            "Hattori (1962), a line read from a figure, which states no uncertainty; 15 percent is an assumption of the short form and reaches the 0.33 W/(m K) of one maker at 23 C. Water changes nylon",
        ),
    },
    BuiltIn {
        name: "acetal",
        file: "polyoxymethylene-acetal-eiermann-1965.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/polyoxymethylene-acetal-eiermann-1965.fsmcdpk"
        ),
        tolerance: (
            0.10,
            "Eiermann (1965), read from a figure, for 1441 kg/m3, which states no uncertainty; 10 percent is an assumption of the short form and reaches the 0.39 W/(m K) of one maker of the copolymer",
        ),
    },
    BuiltIn {
        name: "PET",
        file: "pet-crystalline-eiermann-hellwege-1962.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/pet-crystalline-eiermann-hellwege-1962.fsmcdpk"
        ),
        tolerance: (
            0.12,
            "Eiermann and Hellwege (1962), read from a figure, for partly crystalline PET of 1409 kg/m3, which states no uncertainty; 12 percent is an assumption of the short form and reaches the 0.31 W/(m K) of one maker. Clear amorphous PET conducts a quarter less",
        ),
    },
    BuiltIn {
        name: "natural rubber",
        file: "natural-rubber-gum-nist-srd81.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/natural-rubber-gum-nist-srd81.fsmcdpk"),
        tolerance: (
            0.10,
            "NIST SRD 81, 47 measurements of unfilled gum rubber within 6 percent of the card, which states no uncertainty; 10 percent is an assumption of the short form, and filled rubber conducts more",
        ),
    },
    BuiltIn {
        name: "window glass",
        file: "glass-float-soda-lime-geotti-bianchini-1993.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/glass-float-soda-lime-geotti-bianchini-1993.fsmcdpk"
        ),
        tolerance: (
            0.027,
            "Geotti-Bianchini and Lohrengel (1993), Table 1, the average of eleven float glasses, clear and coloured; 2.7 percent holds their 1.5 percent of error and the glass farthest from the average",
        ),
    },
    BuiltIn {
        name: "borosilicate glass",
        file: "glass-borosilicate-7740-nsrds-nbs-8.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/glass-borosilicate-7740-nsrds-nbs-8.fsmcdpk"
        ),
        tolerance: (
            0.05,
            "NSRDS-NBS 8, Table 14, for Corning code 7740 (Pyrex), which states 5 percent at moderate temperatures",
        ),
    },
    BuiltIn {
        name: "fused quartz",
        file: "fused-quartz-clear-nsrds-nbs-8.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/fused-quartz-clear-nsrds-nbs-8.fsmcdpk"),
        tolerance: (
            0.04,
            "NSRDS-NBS 8, Table 14, for clear fused quartz of high purity, which states 4 percent from 200 to 500 K",
        ),
    },
    BuiltIn {
        name: "silver",
        file: "silver-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/silver-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 395, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "gold",
        file: "gold-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/gold-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 340, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "tungsten",
        file: "tungsten-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/tungsten-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 408, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "zinc",
        file: "zinc-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/zinc-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 416, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "tin",
        file: "tin-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/tin-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 406, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "lead",
        file: "lead-pure-ho-1972.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/lead-pure-ho-1972.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1, 279 (1972), p. 359, for the well-annealed metal of high purity; 5 percent is the larger figure they state for these temperatures, and an alloy conducts less",
        ),
    },
    BuiltIn {
        name: "stainless 303",
        file: "stainless-303-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-303-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho and Chu, CINDAS Report 45 (1977), Table 1, stated to 5 percent",
        ),
    },
    BuiltIn {
        name: "stainless 321",
        file: "stainless-321-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-321-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho and Chu, CINDAS Report 45 (1977), Table 6, stated to 5 percent",
        ),
    },
    BuiltIn {
        name: "stainless 347",
        file: "stainless-347-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-347-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.05,
            "Ho and Chu, CINDAS Report 45 (1977), Table 7, stated to 5 percent",
        ),
    },
    BuiltIn {
        name: "stainless 410",
        file: "stainless-410-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-410-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.12,
            "Ho and Chu, CINDAS Report 45 (1977), Table 8, stated to 12 percent",
        ),
    },
    BuiltIn {
        name: "stainless 430",
        file: "stainless-430-ho-chu-1977.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/stainless-430-ho-chu-1977.fsmcdpk"),
        tolerance: (
            0.15,
            "Ho and Chu, CINDAS Report 45 (1977), Table 9, stated to 7 percent; 15 percent reaches the 25 W/(m K) that a producer gives at 20 C",
        ),
    },
];

/// The stiffness that one handbook gives to every aluminum alloy.
const ANY_ALUMINUM: &str = "MIL-HDBK-694A, section 8: one value for aluminum alloys in general, and 9.9 to 11.4 million psi for single alloys";

/// Cards that say how stiff a material is.
const STIFF: &[BuiltIn] = &[
    BuiltIn {
        name: "aluminum 2024-T3",
        file: "aluminum-2024-t3-nasa-tn-d6448.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk"
        ),
        tolerance: (0.0, "NASA TN D-6448, which states no uncertainty"),
    },
    BuiltIn {
        name: "aluminum 6061-T6",
        file: "aluminum-6061-t6-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-6061-t6-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.6.2.0(b1) for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 6063-T6",
        file: "aluminum-6063-t6-mil-hdbk-694a.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-6063-t6-mil-hdbk-694a.fsmcdpk"),
        tolerance: (0.107, ANY_ALUMINUM),
    },
    BuiltIn {
        name: "aluminum A380",
        file: "aluminum-a380-die-cast-mil-hdbk-694a.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/aluminum-a380-die-cast-mil-hdbk-694a.fsmcdpk"
        ),
        tolerance: (0.107, ANY_ALUMINUM),
    },
    BuiltIn {
        name: "aluminum A356-T6",
        file: "aluminum-a356-t6-cast-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/aluminum-a356-t6-cast-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.9.5.0(b), typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 356-T6",
        file: "aluminum-356-t6-cast-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/aluminum-356-t6-cast-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.9.4.0(b), typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "mild steel",
        file: "steel-mild-carbon-structural-a36-nist-ncstar-1-3.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/steel-mild-carbon-structural-a36-nist-ncstar-1-3.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "NIST NCSTAR 1-3D Eqs. 2-2 and 2-3 for structural steel, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "steel 1025",
        file: "steel-1025-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/steel-1025-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.2.1.0(b), typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "printed PLA",
        file: "pla-printed-90-percent-infill-pastor-artigues-2020.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/pla-printed-90-percent-infill-pastor-artigues-2020.fsmcdpk"
        ),
        tolerance: (
            0.163,
            "Pastor-Artigues and others (2020), Table 3: six prints of 90 % infill pulled along their layers, the farthest 16 % from the mean",
        ),
    },
    BuiltIn {
        name: "stainless 304",
        file: "stainless-304-nist-nasa-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/stainless-304-nist-nasa-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.7.1.0(b) for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "stainless 316",
        file: "stainless-316-annealed-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/stainless-316-annealed-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.7.1.0(b), footnote c, for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 7075-T6",
        file: "aluminum-7075-t6-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-7075-t6-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.7.6.0(b1) for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "magnesium AZ31B",
        file: "magnesium-az31b-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/magnesium-az31b-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 4.2.1.0(b) for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "titanium Ti-6Al-4V",
        file: "titanium-ti6al4v-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/titanium-ti6al4v-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 5.4.1.0(b) for sheet, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "brass 70/30",
        file: "brass-70-30-c26000-ho-1978.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/brass-70-30-c26000-ho-1978.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-698A Table XV, alloy 260, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "red brass 85/15",
        file: "brass-85-15-c23000-ho-1978.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/brass-85-15-c23000-ho-1978.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-698A Table XV, alloy 230, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 5052",
        file: "aluminum-5052-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-5052-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.5.1.0(b1) for sheet and plate, O and H32 to H38, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 5052-H32",
        file: "aluminum-5052-h32-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-5052-h32-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.5.1.0(b1) for sheet and plate, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 5052-H34",
        file: "aluminum-5052-h34-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-5052-h34-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.5.1.0(b1) for sheet and plate, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "aluminum 7050-T7451",
        file: "aluminum-7050-t7451-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/aluminum-7050-t7451-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 3.7.4.0(b1) for plate, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "steel 4130",
        file: "steel-4130-sheet-normalized-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/steel-4130-sheet-normalized-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.3.1.0(c1) for thin normalized sheet and tubing, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "gray cast iron",
        file: "gray-cast-iron-brake-disc-zyska-2024.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/gray-cast-iron-brake-disc-zyska-2024.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "Zyska and others (2024), Table 4, which gives stiffness and weight and no conductivity",
        ),
    },
    BuiltIn {
        name: "steel 1020",
        file: "steel-1020-cold-drawn-nbs-1960.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/steel-1020-cold-drawn-nbs-1960.fsmcdpk"),
        tolerance: (
            0.0,
            "measured by resonance on one cold-drawn bar at the National Bureau of Standards in 1960, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "steel 4140",
        file: "steel-4140-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/steel-4140-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.3.1.0(g2) for quenched and tempered steel, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "steel 4340",
        file: "steel-4340-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/steel-4340-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.3.1.0(g2) for quenched and tempered steel, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "stainless 17-4PH H900",
        file: "stainless-17-4ph-h900-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/stainless-17-4ph-h900-mil-hdbk-5j.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 2.6.9.0(b) for sheet and plate, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "Inconel 718",
        file: "inconel-718-mil-hdbk-5j.fsmcdpk",
        bytes: include_bytes!("../../../../examples/packs/inconel-718-mil-hdbk-5j.fsmcdpk"),
        tolerance: (
            0.0,
            "MIL-HDBK-5J Table 6.3.5.0(b) for aged sheet and plate, typical values without an uncertainty",
        ),
    },
    BuiltIn {
        name: "copper C11000",
        file: "copper-c11000-wrought-mil-hdbk-698a.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/copper-c11000-wrought-mil-hdbk-698a.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-698A Table XV, alloy 110, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "brass C36000",
        file: "brass-free-cutting-c36000-wrought-mil-hdbk-698a.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/brass-free-cutting-c36000-wrought-mil-hdbk-698a.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "MIL-HDBK-698A Table XV, alloy 360, without an uncertainty",
        ),
    },
    BuiltIn {
        name: "polycarbonate",
        file: "polycarbonate-lexan-nasa-cr-71897.fsmcdpk",
        bytes: include_bytes!(
            "../../../../examples/packs/polycarbonate-lexan-nasa-cr-71897.fsmcdpk"
        ),
        tolerance: (
            0.0,
            "NASA CR-71897 Table 9, one batch of Lexan pulled at room temperature",
        ),
    },
];

/// A material's name, and the file and content of a card with its density.
type Weight = (&'static str, &'static str, &'static [u8]);

macro_rules! weight {
    ($name:literal, $card:literal) => {
        (
            $name,
            concat!($card, ".fsmcdpk"),
            include_bytes!(concat!("../../../../examples/packs/", $card, ".fsmcdpk")),
        )
    };
}

/// What a material weighs if its card in the lists above does not say so, under the same name. The other names are for `part`
/// alone. Most of these are property tables without a material state.
const WEIGHTS: &[Weight] = &[
    weight!("ABS", "abs-mil-hdbk-700a"),
    weight!("PETG", "formfutura-petg-a1-plate"),
    weight!("PLA", "bambu-pla-basic-a1-plate"),
    weight!("PTFE", "ptfe-mil-hdbk-700a"),
    weight!("acetal", "acetal-delrin-nasa-cr-71897"),
    weight!("acrylic", "acrylic-plexiglas-nasa-cr-71897"),
    weight!(
        "high density polyethylene",
        "polyethylene-hdpe-alathon-nasa-cr-71897"
    ),
    weight!(
        "low density polyethylene",
        "polyethylene-low-density-mil-hdbk-700a"
    ),
    weight!("natural rubber", "natural-rubber-density-nist-srd81"),
    weight!("nylon 6", "nylon-6-mil-hdbk-700a"),
    weight!("nylon 66", "nylon-101-nasa-cr-71897"),
    weight!("polypropylene", "polypropylene-dow-nasa-cr-71897"),
    weight!("polystyrene", "polystyrene-styron-nasa-cr-71897"),
    weight!("rigid PVC", "pvc-rigid-boltaron-6200-nasa-cr-71897"),
    weight!("unfilled epoxy", "epoxy-cast-unfilled-mil-hdbk-700a"),
    weight!("aluminum 206-T6", "aluminum-206-t6-cast-ornl-2017"),
    weight!("aluminum 319-T7", "aluminum-319-t7-cast-ornl-2017"),
    weight!("mild steel", "steel-structural-nist-ncstar-1-3d"),
    weight!(
        "phosphor bronze C51000",
        "phosphor-bronze-c51000-wrought-mil-hdbk-698a"
    ),
    weight!("pure aluminum", "aluminum-pure-nbs-c447"),
    weight!("pure copper", "copper-pure-nbs-c447"),
    weight!("pure titanium", "titanium-nbs-c447-table-67"),
    weight!("gold", "gold-pure-nbs-c447"),
    weight!("lead", "lead-pure-nbs-c447"),
    weight!("silver", "silver-nbs-c447-table-67"),
    weight!("tin", "tin-pure-nbs-c447"),
    weight!("tungsten", "tungsten-nbs-c447-table-67"),
    weight!("zinc", "zinc-pure-nbs-c447"),
    weight!("Douglas fir", "douglas-fir-coast-fpl-gtr282"),
    weight!("red oak", "oak-northern-red-fpl-gtr282"),
    weight!("southern pine", "pine-loblolly-fpl-gtr282"),
    weight!("spruce", "spruce-white-fpl-gtr282"),
    weight!("sugar maple", "maple-sugar-fpl-gtr282"),
    weight!("western red cedar", "cedar-western-red-fpl-gtr282"),
    weight!("white oak", "oak-white-fpl-gtr282"),
    weight!("white pine", "pine-eastern-white-fpl-gtr282"),
    weight!("yellow poplar", "yellow-poplar-fpl-gtr282"),
    weight!(
        "borosilicate glass",
        "glass-borosilicate-duran-ntrs-19860021558"
    ),
];
const YOUNG: [&str; 2] = ["young-modulus", "young_modulus"];
const POISSON: [&str; 2] = ["poisson-ratio", "poisson_ratio"];
/// Where a card gives a range, its numbers are read at this temperature [K].
const ROOM: f64 = 293.15;

/// How far off a number may be, as a share of it, and who says so.
type Off = (f64, &'static str);

/// How stiff a material is.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Stiffness {
    /// Young's modulus [Pa].
    pub(super) modulus: f64,
    pub(super) poisson: f64,
    /// How far off each of the two may be, as a share, and why, where the card says it.
    pub(super) modulus_off: Option<Off>,
    pub(super) poisson_off: Option<Off>,
    /// The material, and where its numbers come from.
    pub(super) named: String,
    pub(super) source: String,
    /// The temperature the numbers hold at [K], when the card names one.
    pub(super) at: Option<f64>,
    /// The file states the numbers itself.
    pub(super) given: bool,
}

/// `material aluminum 2024-T3`, or `material 200 GPa, poisson 0.26`.
pub(super) fn stiffness(line: &Line, file: &Path) -> Result<Stiffness, Refused> {
    const WRITE: &str = "material 200 GPa, poisson 0.26";
    if let Some(own) = own_numbers(line, WRITE)? {
        return Ok(own);
    }
    let cards = called(line, &line.rest, file, STIFF, None).map_err(|refused| Refused {
        fix: format!("{}; or give the numbers: `{WRITE}`", refused.fix),
        ..refused
    })?;
    let (mut found, mut lacks) = (Vec::new(), Vec::new());
    for (name, bytes, built_in) in cards {
        let Some(set) = admit(&name, &bytes) else {
            continue;
        };
        let library = set.library();
        for pack in set.materials() {
            let Some(card) = library.material(&pack.card().to_hex()) else {
                continue;
            };
            let read =
                number(card.claims(), &YOUNG, "Young's modulus").and_then(|(modulus, at)| {
                    let (poisson, _) = number(card.claims(), &POISSON, "Poisson ratio")?;
                    Ok((modulus, poisson, at))
                });
            match read {
                Ok(((modulus, modulus_off), (poisson, poisson_off), at)) => found.push(Stiffness {
                    modulus,
                    poisson,
                    modulus_off,
                    poisson_off,
                    named: pack.identity().to_owned(),
                    source: built_in
                        .map_or_else(|| name.clone(), |(_, why)| format!("{name}: {why}")),
                    at,
                    given: false,
                }),
                Err(why) => lacks.push(format!("{} {why}", pack.identity())),
            }
        }
    }
    // Of a material in several tempers, and equally stiff in all of them, there is nothing to choose.
    let same = |one: &Stiffness, other: &Stiffness| {
        let named = |card: &Stiffness| card.named.split('/').next().map(str::to_owned);
        let numbers = |card: &Stiffness| [card.modulus, card.poisson].map(f64::to_bits);
        let off = |card: &Stiffness| (card.modulus_off, card.poisson_off);
        named(one) == named(other) && numbers(one) == numbers(other) && off(one) == off(other)
    };
    match found.as_slice() {
        [first, rest @ ..] if rest.iter().all(|card| same(first, card)) => Ok(first.clone()),
        [] => Err(line.refused(
            format!(
                "no card for `{}` can be used: {}",
                line.rest,
                lacks.join("; ")
            ),
            format!("give the numbers: `{WRITE}`"),
        )),
        several => {
            let names: Vec<&str> = several
                .iter()
                .map(|card| match card.source.split_once(": ") {
                    Some((file, _)) => short_name(STIFF, file, &card.named),
                    None => &card.named,
                })
                .collect();
            let choices: Vec<String> = several
                .iter()
                .zip(&names)
                .map(|(card, name)| format!("`{name}` ({:.1} GPa)", card.modulus * 1e-9))
                .collect();
            Err(line.refused(
                format!(
                    "`{}` fits {} cards: {}",
                    line.rest,
                    several.len(),
                    choices.join(" and ")
                ),
                format!(
                    "write one of these names, for example `material {}`",
                    names[0]
                ),
            ))
        }
    }
}

/// The two numbers, when the line gives them in place of a name.
fn own_numbers(line: &Line, write: &str) -> Result<Option<Stiffness>, Refused> {
    let Ok(parts) = super::measure::phrases(&line.rest) else {
        return Ok(None);
    };
    let of = |kind: Kind| parts.iter().find_map(|part| part.one(kind));
    let Some(modulus) = of(Kind::Pressure) else {
        return Ok(None);
    };
    let Some(poisson) = of(Kind::Count) else {
        return Err(line.refused(
            "a stiffness takes two numbers, Young's modulus and the Poisson ratio",
            format!("write for example `{write}`"),
        ));
    };
    if of(Kind::Percent).is_some() {
        return Err(line.refused(
            "this line takes no percentage: it does not say which of the two numbers is meant",
            format!("write for example `{write}`; the largest and the smallest value, each in a run of its own, show what it is worth"),
        ));
    }
    // Pressure units also fit shear and bulk moduli. This plate model takes
    // Young's modulus only. A material name instead goes through card lookup.
    if parts.len() != 2
        || parts.iter().any(|part| {
            if part.one(Kind::Pressure).is_some() {
                !part.labelled(&["", "young's modulus", "young’s modulus"])
            } else {
                !part.labelled(&[
                    "",
                    "poisson",
                    "poisson ratio",
                    "poisson's ratio",
                    "poisson’s ratio",
                ])
            }
        })
    {
        return Err(line.refused(
            format!(
                "give only Young's modulus and the Poisson ratio in `{}`",
                line.rest
            ),
            format!("write `{write}`"),
        ));
    }
    let (modulus, poisson) = (modulus.si(), poisson.si());
    if !(modulus.is_finite() && modulus > 0.0 && (0.0..0.5).contains(&poisson)) {
        return Err(line.refused(
            "Young's modulus has to be above 0, and the Poisson ratio between 0 and 0.5",
            format!("write for example `{write}`"),
        ));
    }
    Ok(Some(Stiffness {
        modulus,
        poisson,
        modulus_off: None,
        poisson_off: None,
        named: format!("{:.1} GPa, Poisson ratio {poisson:.3}", modulus * 1e-9),
        source: "the file".to_owned(),
        at: None,
        given: true,
    }))
}

/// One number of a card at room temperature or as near as the card goes, with how far off the card says it may be, and
/// the temperature it holds at.
fn number(
    claims: &ClaimSet,
    names: &[&str],
    says: &str,
) -> Result<((f64, Option<Off>), Option<f64>), String> {
    for property in names {
        let conditions = fs_project::claim_conditions(claims, property);
        let claim = match conditions.as_slice() {
            [] => continue,
            [one] => one,
            _ => return Err(format!("gives several values of the {says}")),
        };
        if let Some((_, words)) = claim.open.first() {
            return Err(format!(
                "gives a {says} for {words}, and this form cannot say which"
            ));
        }
        let at = claim.covers.map(|(low, high)| ROOM.clamp(low, high));
        let kelvin = at.unwrap_or(ROOM);
        return value(claims, property, &claim.only, kelvin, kelvin)
            .map(|(number, _)| {
                let off = stated_by_card(claims, property, &claim.only, kelvin, kelvin);
                ((number, off), at)
            })
            .ok_or_else(|| format!("gives a {says} without the temperature it holds at"));
    }
    Err(format!("has no {says}"))
}

/// Conditions with their values.
pub(super) type Stated = Vec<(String, QtyAny)>;

/// The card a name means.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Choice {
    pub(super) file: String,
    pub(super) bytes: Vec<u8>,
    /// Content hash of the card, in hex.
    pub(super) card: String,
    pub(super) state: String,
    /// The temperatures the card covers [K].
    pub(super) covers: (f64, f64),
    /// How far off its conductivity may be, and why, where this program or the reader says so.
    pub(super) tolerance: Option<(f64, &'static str)>,
    /// The same as the card itself states it.
    pub(super) stated: Option<(f64, &'static str)>,
    /// The reader's own number, not a card's.
    pub(super) given: bool,
    /// What the card holds for besides a temperature: conditions it gives one value of.
    pub(super) conditions: Stated,
    /// What the card calls its temperature.
    pub(super) axis: String,
    /// Its conductivity at the two ends of the run's temperatures [W/(m K)].
    pub(super) conductivity: (f64, f64),
}

/// A card that has the name, whether or not it can be used.
struct Named {
    choice: Choice,
    /// Why it cannot be used.
    lacks: Option<String>,
    /// What to change in the file to make it usable.
    fix: Option<String>,
    /// Where it ends inside the run's temperatures [K], and its conductivity there [W/(m K)].
    ends: Option<(f64, f64)>,
}

impl Choice {
    /// Read the actual breakpoints at the selected conditions. Sampled surfaces
    /// can cross more than one cell even in a small temperature interval.
    pub(super) fn conductivity_line(
        &self,
        low: f64,
        high: f64,
    ) -> Option<(Vec<(f64, f64)>, Option<(f64, &'static str)>)> {
        let set = admit(&self.file, &self.bytes)?;
        let library = set.library();
        let claims = library.material(&self.card)?.claims();
        let property = THERMAL_CONDUCTIVITY_PROPERTY;
        let query =
            fs_project::material_query("the part", claims, property, None, &self.conditions)
                .ok()?;
        let at = |t| match &query {
            Some(query) => query.at(t).ok(),
            None => QueryPoint::new().with(TEMPERATURE_AXIS, t).ok(),
        };
        let plain = PropertyKey::new(property, THERMAL_CONDUCTIVITY_DIMS);
        let key = query.as_ref().map_or(&plain, |query| &query.key);
        let line = claims
            .query_line_typed(
                key,
                &self.axis,
                &at(low)?,
                &at(high)?,
                ClaimSelection::Policy(SelectionPolicy::SingleClaimOnly),
            )
            .ok()?;
        let mut knots = Vec::with_capacity(line.knots.len());
        let mut range = Some(0.0_f64);
        let mut product = false;
        for (t, answer) in line.knots {
            let sample = answer.evidence.value;
            let k = sample.value;
            if !k.is_finite() || k <= 0.0 {
                return None;
            }
            knots.push((t, k));
            // A statistical interval or sample scatter alone cannot certify a
            // tolerance. Keep it out of the pass/fail decision.
            range = range.and_then(|worst| {
                if sample.uncertainty.confidence().is_some() {
                    return None;
                }
                let width = sample.uncertainty.half_width_at(k)?;
                let tolerance = sample.product_variation.tolerance;
                product |= tolerance.is_some();
                Some(worst.max((width + tolerance.unwrap_or(0.0)) / k))
            });
        }
        let why = if product {
            "the source range plus the separate tolerance for delivered pieces"
        } else {
            "the stated range over the card's conductivity curve"
        };
        Some((
            knots,
            range.filter(|share| *share < 1.0).map(|share| (share, why)),
        ))
    }

    /// How far off the conductivity may be, and why: as this program or the reader says, or else the card.
    pub(super) fn may_be_off(&self) -> Option<(f64, &'static str)> {
        self.tolerance.or(self.stated)
    }

    /// From where to where a run from `coldest` to `hottest` can ask it [K]: beyond both, for which it was chosen, as far
    /// as one claim of it holds.
    pub(super) fn reach(&self, coldest: f64, hottest: f64) -> (f64, f64) {
        let set = admit(&self.file, &self.bytes);
        let library = set.as_ref().map(CardPackSet::library);
        let claims = library
            .as_ref()
            .and_then(|library| library.material(&self.card))
            .map(|card| card.claims());
        let holds = |low: f64, high: f64| {
            claims.is_some_and(|claims| conductivity(claims, &self.conditions, low, high).is_some())
        };
        let twice = (2.0 * hottest - coldest).min(self.covers.1);
        let high = [self.covers.1, twice]
            .into_iter()
            .find(|end| *end > hottest && holds(coldest, *end))
            .unwrap_or(hottest);
        let below = (2.0 * coldest - hottest).max(self.covers.0);
        let low = if below < coldest && holds(below, high) {
            below
        } else {
            coldest
        };
        (low, high)
    }

    /// Its conductivity [W/(m K)] at each of these temperatures [K], if the card reaches all of them.
    pub(super) fn along(&self, kelvins: &[f64]) -> Option<Vec<f64>> {
        let set = admit(&self.file, &self.bytes)?;
        let library = set.library();
        let claims = library.material(&self.card)?.claims();
        kelvins
            .iter()
            .map(|&kelvin| {
                conductivity(claims, &self.conditions, kelvin, kelvin).map(|(low, _)| low)
            })
            .collect()
    }
}

/// How far off a conductivity may be when nobody says it, as a share of it.
pub(super) const UNKNOWN_TOLERANCE: f64 = 0.10;
/// Up to where a number is taken that a short file states without a temperature [K]. It is far above any limit, so that
/// a part that gets much too hot is told how hot, and not that a card ends.
pub(super) const STATED_UP_TO: f64 = 1273.15;

/// Down to where such a number is taken [K]. It is far below any air.
pub(super) const STATED_DOWN_TO: f64 = 1.0;
/// How a reader gives a conductivity instead of a card.
pub(super) const OWN: &str = "material brick, 0.72 W/(m K), 10 %";

/// The reader's own conductivity: a name, a number, and how far off it may be, of which only the number is needed.
/// `None` when the line has no such number and so names a card.
///
/// The number becomes a card that holds from the first temperature of `span` to the second, so that the full file
/// and its solver treat it as they treat every other.
pub(super) fn own(
    line: &Line,
    span: (f64, f64),
    conditions: &Stated,
) -> Result<Option<Choice>, Refused> {
    let (mut number, mut share, mut name) = (None, None, Vec::new());
    let mut repeated_share = false;
    for part in line.rest.split(',').map(str::trim) {
        let read = super::measure::phrases(part)
            .ok()
            .and_then(|mut all| all.pop());
        let one = |kind| read.as_ref().and_then(|phrase| phrase.one(kind));
        let words = read
            .as_ref()
            .map_or_else(String::new, |phrase| phrase.words.join(" "));
        if let Some(value) = one(Kind::Conductivity) {
            if number.replace(value.si()).is_some() {
                return Err(line.refused(
                    "the conductivity is given twice",
                    format!("keep one of the two: `{OWN}`"),
                ));
            }
            name.push(words);
        } else if let Some(value) = one(Kind::Percent).filter(|_| words.is_empty()) {
            // `30 % glass` is a name.
            repeated_share |= share.replace(value.si()).is_some();
        } else {
            name.push(part.to_owned());
        }
    }
    let Some(number) = number else {
        return Ok(None);
    };
    if repeated_share {
        return Err(line.refused(
            format!("the tolerance is given twice in `{}`", line.rest),
            format!("write `{OWN}`"),
        ));
    }
    let number = super::heatsink::positive(line, number, "a conductivity")?;
    let tolerance = match share {
        Some(share) if (0.0..1.0).contains(&share) => (share, "stated in the short file"),
        Some(share) => {
            return Err(line.refused(
                format!("a tolerance of {:.0} % is out of range", share * 100.0),
                "give less than 100 %",
            ));
        }
        None => (
            UNKNOWN_TOLERANCE,
            "the short file does not say; 10 percent is an assumption of the short form",
        ),
    };
    name.retain(|part| !part.is_empty());
    let name = if name.is_empty() {
        "material of the short file".to_owned()
    } else {
        name.join(" ")
    };
    let file = file_of("stated", &name);
    let fault = |why: String| {
        line.refused(
            format!("`{}` cannot be made into a card: {why}", line.rest),
            format!("write a short name and one number: `{OWN}`"),
        )
    };
    let bytes = Own {
        name: &name,
        said: &format!("material {}", line.rest),
        method: "none: stated by the reader",
        caveats: "one number, taken at every temperature of the run",
        terms: "a number the reader wrote; no source is known",
        property: (THERMAL_CONDUCTIVITY_PROPERTY, THERMAL_CONDUCTIVITY_DIMS),
        value: number,
        span,
    }
    .card()
    .map_err(fault)?;
    let named = read(file, bytes, Some(tolerance), span, conditions)
        .ok_or_else(|| fault("it cannot be read back".to_owned()))?;
    if let Some(lacks) = named.lacks {
        return Err(line.refused(
            format!("your own conductivity {lacks}"),
            named
                .fix
                .unwrap_or_else(|| format!("write for example `{OWN}`")),
        ));
    }
    Ok(Some(Choice {
        given: true,
        ..named.choice
    }))
}

/// The file of a card that a short file brings along.
pub(super) fn file_of(kind: &str, name: &str) -> String {
    let plain: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    format!("{kind}-{plain}.fsmcdpk")
}

/// The content hash by which a project names the card in a file, in hex.
pub(super) fn hash_of(file: &str, bytes: &[u8]) -> Option<String> {
    let set = admit(file, bytes)?;
    Some(set.materials().first()?.card().to_hex())
}

/// One number that a short file states, or that follows from what it states.
pub(super) struct Own<'a> {
    /// What it is a property of.
    pub(super) name: &'a str,
    /// The line it comes from, how, and what has to be known about it.
    pub(super) said: &'a str,
    pub(super) method: &'a str,
    pub(super) caveats: &'a str,
    /// Whose number it is.
    pub(super) terms: &'a str,
    pub(super) property: (&'a str, Dims),
    pub(super) value: f64,
    /// The temperatures it is taken at, from the coldest to the hottest [K].
    pub(super) span: (f64, f64),
}

impl Own<'_> {
    /// A card with that number alone. Its claim points at no observation, so it never counts as measured.
    pub(super) fn card(&self) -> Result<Vec<u8>, String> {
        let source = fs_blake3::hash_bytes(self.said.as_bytes());
        let provenance = || Provenance {
            source: format!("the line `{}` of a short file", self.said),
            license: self.terms.to_owned(),
            artifact: None,
        };
        let (property, dims) = self.property;
        let mut claims = ClaimSet::new();
        // A pack has to hold the text it was made from.
        claims
            .register_observation(ObservationDataset {
                specimen: self.name.to_owned(),
                method: self.method.to_owned(),
                artifact: source,
                caveats: self.caveats.to_owned(),
                provenance: provenance(),
            })
            .map_err(|error| error.to_string())?;
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(property, dims),
                value: PropertyValue::Scalar {
                    value: self.value,
                    dims,
                },
                validity: ValidityDomain::unconstrained().with(
                    TEMPERATURE_AXIS,
                    self.span.0,
                    self.span.1,
                ),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: provenance(),
            })
            .map_err(|error| error.to_string())?;
        let pack = NormalizedPack::new(
            "stated-in-a-short-file",
            "frankensim-short-form",
            source,
            self.terms,
            claims,
            Vec::new(),
            Vec::new(),
        )
        .map_err(|error| error.to_string())?;
        let state = MaterialStateId {
            chemistry: self.name.to_owned(),
            phase: "stated".to_owned(),
            process: "short file".to_owned(),
            revision: 0,
        };
        NormalizedMaterialCardPack::new(state, pack)
            .map(|card| card.to_bytes())
            .map_err(|error| error.to_string())
    }
}

/// The `with` line: what the reader states of the material, each by the name its card has for it.
pub(super) fn conditions(lines: &mut Lines) -> Result<Stated, Refused> {
    const WRITE: &str = "bulk-density 41 kg/m3";
    let Some(line) = lines.take("with")? else {
        return Ok(Vec::new());
    };
    let mut stated: Stated = Vec::new();
    for part in line
        .rest
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (name, value) = part.split_once(char::is_whitespace).unwrap_or((part, ""));
        // `kg/m3` is what people write for `kg/m^3`.
        let mut spelled = String::new();
        let mut last = ' ';
        for c in value.trim().chars() {
            if c.is_ascii_digit() && last.is_alphabetic() {
                spelled.push('^');
            }
            spelled.push(c);
            last = c;
        }
        let value = fs_qty::parse::parse_qty(&spelled).map_err(|_| {
            line.refused(
                format!("cannot read `{part}`"),
                format!("write a condition of the card, a number and its unit: `with {WRITE}`"),
            )
        })?;
        if stated.iter().any(|(other, _)| other == name) {
            return Err(line.refused(format!("`{name}` is given twice"), "keep one of the two"));
        }
        stated.push((name.to_owned(), value));
    }
    Ok(stated)
}

/// The conditions that nobody stated, taken because the card gives one value of each.
pub(super) fn taken_conditions(card: &Choice, stated: &Stated) -> Option<Assumed> {
    let taken: Stated = card
        .conditions
        .iter()
        .filter(|(name, _)| stated.iter().all(|(said, _)| said != name))
        .cloned()
        .collect();
    (!taken.is_empty()).then(|| Assumed {
        what: "what the card holds for",
        value: fs_project::conditions_text(&taken),
        source: format!("{}: the only values its source gives", card.file),
        write: "another card, if the part is something else",
        effect: Effect::Said("nothing to try: the card has no other numbers".to_owned()),
    })
}

/// The one card that `name` means for a run between two temperatures [K].
pub(super) fn find(
    line: &Line,
    name: &str,
    file: &Path,
    span: (f64, f64),
    stated: &Stated,
) -> Result<Choice, Refused> {
    let cards = called(line, name, file, BUILT_IN, None).map_err(|refused| Refused {
        fix: format!("{}; or give its conductivity: `{OWN}`", refused.fix),
        ..refused
    })?;
    let named: Vec<Named> = cards
        .into_iter()
        .filter_map(|(name, bytes, built_in)| read(name, bytes, built_in, span, stated))
        .collect();
    let usable: Vec<&Named> = named.iter().filter(|card| card.lacks.is_none()).collect();
    match usable.as_slice() {
        [only] => Ok(only.choice.clone()),
        [] => {
            let why: Vec<String> = named
                .iter()
                .map(|card| {
                    format!(
                        "{} {}",
                        card.choice.state,
                        card.lacks.as_deref().unwrap_or("")
                    )
                })
                .collect();
            let last = named.iter().find_map(|card| card.ends);
            let own = last.map(|(end, there)| {
                format!(
                    "give its conductivity yourself: `material {name}, {there:.4} W/(m K), 10 %`; the number is what the card \
                     has at {}, and how far off it may be is yours to say",
                    super::celsius(end)
                )
            });
            Err(line.refused(
                format!("no card for `{name}` can be used: {}", why.join("; ")),
                own.or_else(|| named.iter().find_map(|card| card.fix.clone()))
                    .unwrap_or_else(|| {
                        format!("name another material; built in: {}", built_in(BUILT_IN))
                    }),
            ))
        }
        several => {
            let names: Vec<&str> = several
                .iter()
                .map(|card| match card.choice.tolerance {
                    Some(_) => short_name(BUILT_IN, &card.choice.file, &card.choice.state),
                    None => &card.choice.state,
                })
                .collect();
            let choices: Vec<String> = several
                .iter()
                .zip(&names)
                .map(|(card, name)| {
                    format!(
                        "`{name}` ({:.4} W/(m K), {})",
                        card.choice.conductivity.0, card.choice.file
                    )
                })
                .collect();
            Err(line.refused(
                format!(
                    "`{name}` fits {} cards: {}",
                    several.len(),
                    choices.join(" and ")
                ),
                format!(
                    "write one of these names, for example `material {}`",
                    names[0]
                ),
            ))
        }
    }
}

/// The most cards of the catalog that a refusal names.
const MOST_OFFERED: usize = 6;

/// The cards that have a name: file, content, and the tolerance of a built-in one.
type Called = Vec<(String, Vec<u8>, Option<(f64, &'static str)>)>;

/// The built-in, nearby and installed material cards that `name` fits, each once. Without one, the card of the catalog with
/// exactly this name. `to_weigh`: the card has to say how heavy its material is and nothing about its state, so a property
/// table serves too, and a refusal names only what can be weighed. The cards given with it are asked before the catalog.
fn called(
    line: &Line,
    name: &str,
    file: &Path,
    shipped: &'static [BuiltIn],
    to_weigh: Option<&[Weight]>,
) -> Result<Called, Refused> {
    // A heatsink has already consumed its optional conductivity tolerance.
    // Otherwise a trailing "3 %" can match the 3 in a card's file name.
    if let Some(part) = name.split(',').map(str::trim).find(|s| s.ends_with('%')) {
        return Err(line.refused(
            format!("`{part}` ends in a percentage, and the name of a card does not"),
            "leave the percentage out",
        ));
    }
    let wanted = tokens(name);
    if wanted.is_empty() {
        return Err(line.refused(
            "the material has no name",
            format!(
                "write for example `material {}`; built in: {}",
                shipped[0].name,
                built_in(shipped)
            ),
        ));
    }
    let mut found: Called = Vec::new();
    let mut cards: Vec<String> = Vec::new();
    let mut unread: Vec<String> = Vec::new();
    let beside = crate::beside::material_packs(file).map(|(path, bytes)| {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        (name, bytes, None)
    });
    let own = shipped.iter().map(|card| {
        (
            card.file.to_owned(),
            card.bytes.to_vec(),
            Some(card.tolerance),
        )
    });
    // The built-in ones first: a copy of one beside the file is still that card.
    for (name, bytes, tolerance) in own.chain(beside) {
        let set = match admitted(&name, &bytes) {
            Ok(set) => set,
            Err(why) => {
                let has = tokens(&name);
                if wanted.iter().all(|word| has.contains(word)) {
                    unread.push(why.what);
                }
                continue;
            }
        };
        let Some(pack) = set.materials().first() else {
            continue;
        };
        let card = pack.card().to_hex();
        let has = tokens(&format!("{} {name}", pack.identity()));
        if wanted.iter().all(|word| has.contains(word)) && !cards.contains(&card) {
            cards.push(card);
            found.push((name, bytes, tolerance));
        }
    }
    if let Some(last) = to_weigh
        && found.is_empty()
        && unread.is_empty()
    {
        found.extend(weights(last, &wanted, &[]));
    }
    // A card of the catalog is taken under its whole name only. One word of it may belong to another material.
    let mut catalog: Vec<String> = Vec::new();
    if found.is_empty() && unread.is_empty() {
        let fits = |card: &str| {
            let has = tokens(card);
            wanted.iter().all(|word| has.contains(word))
        };
        for (card, bytes) in crate::beside::catalog_cards(file, to_weigh.is_some(), fits) {
            let table = bytes.starts_with(b"FSMATPK\0");
            if tokens(&card) != wanted {
                if to_weigh.is_none() || weighs(&card, &bytes) {
                    catalog.push(format!("`{}`", card.trim_end_matches(".fsmcdpk")));
                }
            } else if !table && let Err(why) = admitted(&card, &bytes) {
                unread.push(why.what);
            } else {
                found.push((card, bytes, None));
            }
        }
    }
    if found.is_empty() && !unread.is_empty() {
        return Err(line.refused(
            format!(
                "the card for `{name}` cannot be read: {}",
                unread.join("; ")
            ),
            "make the card again with this version of the program, or give the numbers instead",
        ));
    }
    if found.is_empty() {
        let near: Vec<&str> = shipped
            .iter()
            .map(|card| card.name)
            .filter(|known| nearly(&wanted, &tokens(known)))
            .collect();
        let meant = if near.is_empty() {
            String::new()
        } else {
            format!("perhaps `{}`; ", near.join("` or `"))
        };
        let more = match catalog.len().saturating_sub(MOST_OFFERED) {
            0 => String::new(),
            more => format!(" and {more} more, all listed in CATALOG.tsv"),
        };
        catalog.truncate(MOST_OFFERED);
        let whole = if catalog.is_empty() {
            String::new()
        } else {
            format!(
                "the catalog has {}{more}: write the whole name of the one you mean; ",
                catalog.join(", ")
            )
        };
        return Err(line.refused(
            format!("no card is called `{name}`"),
            format!(
                "{whole}{meant}built in: {}. Put a card (.fsmcdpk) beside the file, in its `packs` or `../packs` folder, or in `materials` beside the program or under the working directory",
                if to_weigh.is_some() {
                    weighed().join(", ")
                } else {
                    built_in(shipped)
                }
            ),
        ));
    }
    Ok(found)
}

/// Whether a card or a property table says how heavy its material is in a room.
fn weighs(file: &str, bytes: &[u8]) -> bool {
    states(file, bytes, "density", fs_qty::Density::DIMS)
}

/// Whether a card or a property table has a value of `property` in a room.
fn states(file: &str, bytes: &[u8], property: &str, dims: fs_qty::Dims) -> bool {
    let known = |pack: fs_matdb_store::CatalogPack| {
        let claims = pack.claims_pack()?.claims();
        let known = crate::material_command::find::in_a_room(claims, property, dims);
        Some(!known.is_empty())
    };
    let pack = crate::discover::decode_pack(Path::new(file), bytes);
    pack.ok().and_then(known).unwrap_or(false)
}

/// Those of `cards` that have all the words `wanted`, or one of the names `same`.
fn weights(cards: &[Weight], wanted: &[String], same: &[&str]) -> Called {
    let fits = |(name, file, _): &&Weight| {
        let has = tokens(&format!("{name} {file}"));
        same.contains(name) || wanted.iter().all(|word| has.contains(word))
    };
    let own = |(_, file, bytes): &Weight| ((*file).to_owned(), bytes.to_vec(), None);
    cards.iter().filter(fits).map(own).collect()
}

/// The names of the built-in materials that a part can be weighed with.
pub(crate) fn weighed() -> Vec<&'static str> {
    let mut names: Vec<&str> = Vec::new();
    for card in BUILT_IN.iter().chain(STIFF) {
        if !names.contains(&card.name) && weighs(card.file, card.bytes) {
            names.push(card.name);
        }
    }
    for (name, ..) in WEIGHTS {
        if !names.contains(name) {
            names.push(name);
        }
    }
    names
}

/// The materials of the catalog that have a density and all the words of `name` in theirs, those that begin with it first. Empty
/// without a catalog.
pub(crate) fn weighed_in_catalog(name: &str, file: &Path) -> String {
    let wanted = tokens(name);
    let fits = |card: &str| {
        let has = tokens(card);
        wanted.iter().all(|word| has.contains(word))
    };
    let mut cards: Vec<String> = crate::beside::catalog_cards(file, true, fits)
        .into_iter()
        .filter(|(card, bytes)| weighs(card, bytes))
        .map(|(card, _)| card.trim_end_matches(".fsmcdpk").to_owned())
        .collect();
    cards.sort_by_key(|card| tokens(card).first() != wanted.first());
    let more = match cards.len().saturating_sub(MOST_OFFERED) {
        0 => String::new(),
        more => format!(" and {more} more"),
    };
    cards.truncate(MOST_OFFERED);
    if cards.is_empty() {
        return String::new();
    }
    format!("`{}`{more}", cards.join("`, `"))
}

/// The cards that a name on a command line fits, as a short file beside `file` would find them: file name and content. If none
/// of them has a density, the built-in cards that say how stiff a material is are asked too, then `WEIGHTS`: stainless 304 has
/// one card for its conductivity and another for its weight. If one of them has, a stiff card without a density joins it, and
/// one with a density takes its place if it is not stiff itself: two densities would be one too many.
/// If there is none, what is wrong with the name and what to write instead.
pub(crate) fn cards_called(
    name: &str,
    file: &Path,
) -> Result<Vec<(String, Vec<u8>)>, (String, String)> {
    let line = Line {
        number: 1,
        key: "material".to_owned(),
        rest: name.to_owned(),
    };
    let any_weighs = |found: &Called| (found.iter()).any(|(file, bytes, _)| weighs(file, bytes));
    // `WEIGHTS` come last: `PLA` is there too, and the stiff card of printed PLA says more than its weight.
    let mut found = match called(&line, name, file, BUILT_IN, Some(&[])) {
        Ok(mut found) if any_weighs(&found) => {
            // Stainless 316 conducts and weighs by one card, and is stiff and strong by another that leaves its weight out.
            let stiff = called(&line, name, file, STIFF, Some(&[]));
            let own = |card: &(String, Vec<u8>, _)| STIFF.iter().any(|stiff| stiff.file == card.0);
            let stiff = stiff.into_iter().flatten().filter(own);
            let (whole, more): (Called, Called) = stiff.partition(|card| weighs(&card.0, &card.1));
            let bends = |card: &(String, Vec<u8>, _)| {
                states(&card.0, &card.1, "young-modulus", fs_qty::Stress::DIMS)
            };
            // Of cast A356 the card with the conductivity gives a weight and no stiffness, the handbook's gives both.
            if !whole.is_empty() && !found.iter().any(bends) {
                found = whole;
            }
            found.extend(more);
            found
        }
        first => match (first, called(&line, name, file, STIFF, Some(WEIGHTS))) {
            (Ok(mut found), Ok(stiff)) => {
                for card in stiff {
                    if !found.iter().any(|(_, bytes, _)| *bytes == card.1) {
                        found.push(card);
                    }
                }
                found
            }
            (Ok(found), Err(_)) | (Err(_), Ok(found)) => found,
            (Err(why), Err(_)) => return Err((why.what, why.fix)),
        },
    };
    if !any_weighs(&found) {
        let mut names = Vec::new();
        for card in BUILT_IN.iter().chain(STIFF) {
            if found.iter().any(|(file, ..)| file == card.file) {
                names.push(card.name);
            }
        }
        found.extend(weights(WEIGHTS, &tokens(name), &names));
    }
    Ok(found
        .into_iter()
        .map(|(name, bytes, _)| (name, bytes))
        .collect())
}

fn admit(file: &str, bytes: &[u8]) -> Option<CardPackSet> {
    admitted(file, bytes).ok()
}

fn admitted(file: &str, bytes: &[u8]) -> Result<CardPackSet, CardPackRefusal> {
    CardPackSet::admit(vec![RawCardPack {
        kind: CardPackKind::Material,
        source: file.to_owned(),
        bytes: bytes.to_vec(),
        expect: None,
    }])
}

/// Read a pack as a material card, and find out whether it knows a conductivity over these temperatures.
fn read(
    file: String,
    bytes: Vec<u8>,
    tolerance: Option<(f64, &'static str)>,
    (coldest, hottest): (f64, f64),
    stated: &Stated,
) -> Option<Named> {
    let set = admit(&file, &bytes)?;
    let pack = set.materials().first()?;
    let card = pack.card().to_hex();
    let library = set.library();
    let claims = library.material(&card)?.claims();
    let mut covers: Option<(f64, f64)> = None;
    let mut sets: Vec<Stated> = Vec::new();
    let mut open: Vec<String> = Vec::new();
    let mut unknown: Option<&str> = None;
    for claim in fs_project::claim_conditions(claims, THERMAL_CONDUCTIVITY_PROPERTY) {
        if let Some((low, high)) = claim.covers {
            covers = Some(covers.map_or((low, high), |(a, b)| (low.min(a), high.max(b))));
        }
        let mut all = claim.only;
        let mut left = claim.open;
        for (name, value) in stated {
            if let Some(own) = all.iter_mut().find(|(own, _)| own == name) {
                own.1 = *value;
            } else if let Some(at) = left.iter().position(|(own, _)| own == name) {
                // Kept in words in case the value is out of its range.
                open.push(left.remove(at).1);
                all.push((name.clone(), *value));
            } else {
                unknown = Some(name);
            }
        }
        if left.is_empty() && unknown.is_none() && !sets.contains(&all) {
            sets.push(all);
        }
        open.extend(left.into_iter().map(|(_, words)| words));
    }
    // A condition with one possible value is taken and listed. A choice between values is the reader's.
    let ends = match (covers, sets.as_slice()) {
        (Some((low, high)), [only]) if unknown.is_none() && (coldest < low || hottest > high) => {
            let end = if coldest < low { low } else { high };
            conductivity(claims, only, end, end).map(|(there, _)| (end, there))
        }
        _ => None,
    };
    let mut answers: Vec<(Stated, (f64, f64))> = sets
        .into_iter()
        .filter_map(|stated| {
            let ends = conductivity(claims, &stated, coldest, hottest)?;
            Some((stated, ends))
        })
        .collect();
    let lacks = match (covers, answers.len()) {
        (_, 1) => None,
        (_, 2..) => Some(
            "has different values under different conditions; the full form can say which"
                .to_owned(),
        ),
        (None, 0) => Some("has no thermal conductivity over a range of temperatures".to_owned()),
        (Some((low, high)), 0) if coldest < low || hottest > high => Some(format!(
            "covers {} to {}, and this run goes from {} to {}",
            super::celsius(low),
            super::celsius(high),
            super::celsius(coldest),
            super::celsius(hottest)
        )),
        (Some(_), 0) if open.is_empty() => {
            Some("does not give one conductivity over these temperatures".to_owned())
        }
        (Some(_), 0) => Some(format!(
            "holds for {}, and the file does not say which value in that range",
            open.join(", ")
        )),
    };
    let lacks = match (unknown, covers) {
        (Some(name), Some(_)) => Some(format!("has no condition `{name}`")),
        _ => lacks,
    };
    let fix = match (unknown, open.first()) {
        (Some(name), _) => Some(format!(
            "take `{name}` out of the line that begins with `with`: it is a condition of other cards"
        )),
        (None, Some(words)) if lacks.is_some() => words.split(' ').next().map(|name| {
            format!("add the line `with {name} <a number in this range and its unit>`")
        }),
        _ => None,
    };
    let (conditions, conductivity) = if lacks.is_none() {
        answers.remove(0)
    } else {
        (Vec::new(), (f64::NAN, f64::NAN))
    };
    let itself = if lacks.is_none() {
        stated_by_card(
            claims,
            THERMAL_CONDUCTIVITY_PROPERTY,
            &conditions,
            coldest,
            hottest,
        )
    } else {
        None
    };
    let lacks = match itself {
        Some((share, _)) if tolerance.is_none() && share >= 1.0 => {
            Some("states an uncertainty as large as the conductivity itself".to_owned())
        }
        _ => lacks,
    };
    let query = fs_project::material_query(
        "the part",
        claims,
        THERMAL_CONDUCTIVITY_PROPERTY,
        None,
        &conditions,
    );
    let axis = query.ok().flatten().map_or_else(
        || TEMPERATURE_AXIS.to_owned(),
        |query| query.temperature_axis,
    );
    Some(Named {
        choice: Choice {
            axis,
            state: pack.identity().to_owned(),
            card,
            covers: covers.unwrap_or((coldest, hottest)),
            conductivity,
            tolerance,
            stated: itself,
            given: false,
            conditions,
            file,
            bytes,
        },
        lacks,
        fix,
        ends,
    })
}

/// The conductivity at both ends of the run's temperatures, when one claim holds over all of them.
fn conductivity(
    claims: &ClaimSet,
    stated: &[(String, QtyAny)],
    coldest: f64,
    hottest: f64,
) -> Option<(f64, f64)> {
    value(
        claims,
        THERMAL_CONDUCTIVITY_PROPERTY,
        stated,
        coldest,
        hottest,
    )
}

/// How far off a card says a property may be, as a share that holds at both ends of the run's temperatures.
fn stated_by_card(
    claims: &ClaimSet,
    property: &str,
    stated: &[(String, QtyAny)],
    coldest: f64,
    hottest: f64,
) -> Option<Off> {
    let (low, high) = samples(claims, property, stated, coldest, hottest)?;
    let share = |at: &PropertySample| {
        at.uncertainty
            .half_width_at(at.value)
            .map(|half| half / at.value.abs())
    };
    let share = share(&low)?.max(share(&high)?);
    Some(match low.uncertainty.confidence() {
        None => (share, "the card states it and names no confidence level"),
        // One standard deviation is no limit; two are what a source with 95 percent would have given.
        Some(level) if level < 0.9 => (
            2.0 * share,
            "twice what the card states, which it gives with less than 90 percent confidence",
        ),
        Some(_) => (
            share,
            "the card states it with 90 percent confidence or more",
        ),
    })
}

/// A property at two temperatures, when one claim holds over both.
fn value(
    claims: &ClaimSet,
    property: &str,
    stated: &[(String, QtyAny)],
    coldest: f64,
    hottest: f64,
) -> Option<(f64, f64)> {
    let (low, high) = samples(claims, property, stated, coldest, hottest)?;
    Some((low.value, high.value))
}

/// What the card answers at two temperatures, when one claim holds over both.
fn samples(
    claims: &ClaimSet,
    property: &str,
    stated: &[(String, QtyAny)],
    coldest: f64,
    hottest: f64,
) -> Option<(PropertySample, PropertySample)> {
    let selection = ClaimSelection::Policy(SelectionPolicy::SingleClaimOnly);
    let query = fs_project::material_query("the part", claims, property, None, stated).ok()?;
    let answer = match query {
        Some(query) => {
            let (low, high) = (query.at(coldest).ok()?, query.at(hottest).ok()?);
            claims.query_envelope_typed(&query.key, &low, &high, selection)
        }
        None => {
            let at = |t: f64| QueryPoint::new().with(TEMPERATURE_AXIS, t).ok();
            claims.query_envelope(property, &at(coldest)?, &at(hottest)?, selection)
        }
    }
    .ok()?;
    Some((answer.lower.evidence.value, answer.upper.evidence.value))
}

/// Whether the one card in a file has a property at a temperature [K].
#[cfg(test)]
pub(super) fn holds_at(file: &str, bytes: &[u8], property: &str, kelvin: f64) -> bool {
    let set = admit(file, bytes).unwrap();
    let card = set.materials().first().unwrap().card().to_hex();
    let library = set.library();
    let claims = library.material(&card).unwrap().claims();
    value(claims, property, &[], kelvin, kelvin).is_some()
}

/// What a reader writes to mean this card alone: the name of a built-in one, or else the whole `state`.
fn short_name<'a>(cards: &'static [BuiltIn], file: &str, state: &'a str) -> &'a str {
    cards
        .iter()
        .find(|card| card.file == file)
        .map_or(state, |card| card.name)
}

/// The names of the built-in cards, as a reader would write them.
fn built_in(cards: &[BuiltIn]) -> String {
    cards
        .iter()
        .map(|card| card.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether every word is in the known name, with one slip allowed in a long word. A wrong grade is not a slip.
fn nearly(typed: &[String], known: &[String]) -> bool {
    typed.iter().all(|word| {
        known.iter().any(|meant| {
            let letters = word.chars().chain(meant.chars()).all(char::is_alphabetic);
            word == meant || (letters && meant.len() > 3 && super::one_slip(word, meant))
        })
    })
}

/// A grade is a number, or one with the `l` of a low-carbon steel: `304`, `316l`.
fn numbered(grade: &str) -> bool {
    let number = grade.strip_suffix('l').unwrap_or(grade);
    !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
}

/// The words of a name: lower case, with `aluminium`, `fibreboard`, `AA6061` and `SS 304` written one way.
pub(crate) fn tokens(name: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut parts = name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .peekable();
    while let Some(mut word) = parts.next() {
        if matches!(word.as_str(), "aa" | "ss" | "aisi")
            && let Some(grade) = parts.next_if(|next| numbered(next))
        {
            word += &grade;
        }
        let grade = word.trim_start_matches(|c: char| c.is_alphabetic());
        match (&word[..word.len() - grade.len()], numbered(grade)) {
            ("aa" | "al" | "en", true) => words.extend(["aluminum".to_owned(), grade.to_owned()]),
            // AISI numbers stainless steels with three digits, carbon and alloy steels with four.
            ("aisi", true) if grade.trim_end_matches('l').len() != 3 => {
                words.extend(["aisi".to_owned(), grade.to_owned()]);
            }
            ("ss" | "aisi", true) => words.extend(["stainless".to_owned(), grade.to_owned()]),
            ("az", true) if grade == "31" => words.push("az31b".to_owned()),
            ("aluminium" | "al", false) if grade.is_empty() => words.push("aluminum".to_owned()),
            ("cu", false) if grade.is_empty() => words.push("copper".to_owned()),
            ("fibreboard", false) if grade.is_empty() => words.push("fiberboard".to_owned()),
            ("fibreglass", false) if grade.is_empty() => words.push("fiberglass".to_owned()),
            ("fsmcdpk" | "rev", false) if grade.is_empty() => {}
            _ => words.push(word),
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> Line {
        Line {
            number: 2,
            key: "material".to_owned(),
            rest: String::new(),
        }
    }

    fn find(name: &str, file: &Path, hottest: f64) -> Result<Choice, Refused> {
        super::find(&line(), name, file, (293.15, hottest), &Vec::new())
    }

    #[test]
    fn a_space_before_a_grade_changes_nothing() {
        assert_eq!(tokens("SS 304"), ["stainless", "304"]);
        for name in ["SS 316L", "SS316L", "AISI 316L", "stainless 316L"] {
            assert_eq!(tokens(name), ["stainless", "316l"], "{name}");
        }
        assert_eq!(tokens("AA 6061-T6"), tokens("aluminium 6061 T6"));
        assert_eq!(tokens("magnesium AZ31"), tokens("Magnesium AZ31B"));
        // Carbon steel, whichever way it is written.
        for name in ["AISI1018", "AISI 1018"] {
            assert_eq!(tokens(name), ["aisi", "1018"]);
        }
        // A prefix without a number stays a word.
        assert_eq!(tokens("AISI steel 1018"), ["aisi", "steel", "1018"]);
    }

    #[test]
    fn the_usual_spellings_mean_the_built_in_card() {
        let nowhere = Path::new("/nowhere/part.txt");
        for name in [
            "aluminum 6061-T6",
            "Aluminium 6061",
            "AA6061-T6",
            "AA 6061-T6",
        ] {
            let card = find(name, nowhere, 348.15).expect(name);
            assert_eq!(card.state, "Aluminum 6061/wrought/T6 rev 0");
            assert_eq!(card.covers, (200.0, 589.0));
            // Read between the card's own knots: 148.8 at 275 K, 152.4 at 300 K, 155.7 at 325 K, 158.9 at 350 K.
            let between = |low: f64, high: f64, share: f64| low + share * (high - low);
            let (cold, warm) = card.conductivity;
            assert!((cold - between(148.8, 152.4, (293.15 - 275.0) / 25.0)).abs() < 1e-9);
            assert!((warm - between(155.7, 158.9, (348.15 - 325.0) / 25.0)).abs() < 1e-9);
        }
        let bracket = Line {
            rest: "aluminum 6061-T6".to_owned(),
            ..line()
        };
        let stiff = stiffness(&bracket, nowhere).unwrap();
        assert_eq!((stiff.modulus, stiff.poisson), (68.3e9, 0.33));
    }

    #[test]
    fn steel_is_found_by_the_names_people_use() {
        let nowhere = Path::new("/nowhere/part.txt");
        for name in ["mild steel", "structural steel", "Carbon Steel", "A36"] {
            let steel = find(name, nowhere, 350.0).expect(name);
            assert_eq!(
                steel.state, "Structural steel A36/plate/unspecified rev 0",
                "{name}"
            );
            assert_eq!(steel.tolerance.unwrap().0, 0.20);
            // Read between the card's own knots: 49.9 at 273.15 K, 50.2 at 300 K, 50.0 at 350 K.
            let cold = 49.9 + 0.3 * (293.15 - 273.15) / (300.0 - 273.15);
            let (first, last) = steel.conductivity;
            assert!((first - cold).abs() < 1e-9 && (last - 50.0).abs() < 1e-9);
        }
        for name in [
            "stainless 304",
            "SS304",
            "AISI304",
            "SS 304",
            "304L",
            "SS 304L",
        ] {
            let steel = find(name, nowhere, 348.15).expect(name);
            assert_eq!(
                steel.state,
                "Stainless steel 304 304L/wrought/quench-annealed rev 0"
            );
            // 14.76 at 293 K, 14.89 at 300 K and 15.79 at 350 K, straight lines in between.
            let (first, last) = steel.conductivity;
            assert!((first - (14.76 + 0.13 * 0.15 / 7.0)).abs() < 1e-9);
            assert!((last - (14.89 + 0.90 * 0.963)).abs() < 1e-9);
            assert_eq!(steel.tolerance.unwrap().0, 0.15);
        }
        // Measured on 316, and what Argonne recommends for 316L as well: 13.65 at 293.15 K, 14.74 at 350 K.
        for name in ["stainless 316", "SS 316", "316L", "SS 316L", "AISI 316L"] {
            let steel = find(name, nowhere, 350.0).expect(name);
            assert_eq!(
                steel.state, "Stainless steel 316 316L/wrought/annealed rev 0",
                "{name}"
            );
            assert_eq!(steel.conductivity, (13.65, 14.74), "{name}");
            assert_eq!(steel.covers, (256.0, 1255.0));
            assert_eq!(steel.tolerance.unwrap().0, 0.12);
        }
        // More than one steel comes with the program: the reader is shown the names to choose from.
        let which = find("steel", nowhere, 348.15).unwrap_err();
        for name in [
            "`mild steel` (50.1",
            "`stainless 304` (14.7",
            "`stainless 430` (21.8",
            "`stainless 316` (13.",
        ] {
            assert!(which.what.contains(name), "{}", which.what);
        }
        assert_eq!(
            which.fix,
            "write one of these names, for example `material mild steel`"
        );
        let bracket = |rest: &str| {
            let named = Line {
                rest: rest.to_owned(),
                ..line()
            };
            stiffness(&named, nowhere)
        };
        let mild = bracket("mild steel").unwrap();
        assert!((mild.modulus * 1e-9 - 205.1).abs() < 0.05, "{mild:?}");
        assert!((mild.poisson - 0.288).abs() < 0.0005, "{mild:?}");
        let stainless = bracket("stainless 304").unwrap();
        assert!((stainless.modulus * 1e-9 - 199.9).abs() < 1e-6 && stainless.poisson == 0.27);
        let which = bracket("steel").unwrap_err();
        assert!(
            which.what.contains("`mild steel` (205.1 GPa)")
                && which.what.contains("`stainless 304` (199.9 GPa)"),
            "{}",
            which.what
        );
    }

    #[test]
    fn the_light_metals_are_found_by_the_names_people_use() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The card's own knots at 300 and 325 K, and the share its conductivity may be off.
        for (names, state, knots, share) in [
            (
                ["aluminum 2024-T3", "AA2024", "2024"],
                "Aluminum 2024/sheet/T3 rev 0",
                (123.3, 127.9),
                0.10,
            ),
            (
                ["aluminum 7075-T6", "AL7075", "7075-T6"],
                "Aluminum 7075/sheet/T6 rev 0",
                (132.0, 135.5),
                0.10,
            ),
            (
                ["magnesium AZ31B", "AZ31B", "magnesium"],
                "Magnesium AZ31B/sheet/O-or-H24 rev 0",
                (76.0, 79.6),
                0.30,
            ),
            (
                ["titanium", "Ti-6Al-4V", "Ti6Al4V"],
                "Titanium Ti-6Al-4V/sheet/annealed rev 0",
                (7.3, 7.43),
                0.10,
            ),
        ] {
            for name in names {
                let metal =
                    super::find(&line(), name, nowhere, (300.0, 325.0), &Vec::new()).expect(name);
                assert_eq!(metal.state, state, "{name}");
                assert_eq!(metal.conductivity, knots, "{name}");
                assert_eq!(metal.tolerance.unwrap().0, share, "{name}");
            }
        }
        // The handbook's curve for 7075 starts at 72 F: it says nothing about a run at 20 C.
        let cold = find("7075-T6", nowhere, 348.15).unwrap_err();
        assert!(cold.what.contains("covers 22.9 C to"), "{}", cold.what);
        for (name, modulus) in [
            ("7075-T6", 71.0),
            ("AZ31B", 44.8),
            ("titanium", 110.3),
            ("aluminum 2024-T3", 72.4),
            ("aluminum 6063-T6", 71.0),
            ("die cast aluminum A380", 71.0),
        ] {
            let named = Line {
                rest: name.to_owned(),
                ..line()
            };
            let stiff = stiffness(&named, nowhere).expect(name);
            assert!((stiff.modulus * 1e-9 - modulus).abs() < 0.05, "{stiff:?}");
        }
    }

    #[test]
    fn the_metals_of_a_machine_shop_are_stiff_under_their_names() {
        let nowhere = Path::new("/nowhere/part.txt");
        let bracket = |rest: &str| {
            let named = Line {
                rest: rest.to_owned(),
                ..line()
            };
            stiffness(&named, nowhere)
        };
        for (names, gpa, poisson) in [
            (["steel 4130", "AISI 4130"], 199.95, 0.32),
            (["steel 4140", "AISI 4140"], 199.9, 0.32),
            (["steel 1020", "AISI 1020"], 208.4, 0.2805),
            (["cast iron", "grey iron"], 120.75, 0.265),
            (["steel 4340", "AISI 4340"], 199.9, 0.32),
            (["stainless 17-4PH", "17-4 PH"], 196.5, 0.27),
            (["Inconel 718", "inconel"], 202.7, 0.29),
            (["aluminum 7050", "7050-T7451"], 71.0, 0.33),
            (["aluminum 5052", "AA5052"], 69.6, 0.33),
            (["aluminum A356-T6", "A356"], 71.7, 0.33),
            (["aluminum 356-T6", "cast aluminum 356"], 71.0, 0.33),
            (["aluminum 5052-H32", "5052-H34"], 69.6, 0.33),
            (["stainless 316", "SS 316"], 199.9, 0.27),
            (["copper C11000", "copper"], 117.2, 0.33),
            (["brass C36000", "free-cutting brass"], 96.5, 0.32),
            (["polycarbonate", "Lexan"], 2.3373, 0.373),
        ] {
            for name in names {
                let stiff = bracket(name).expect(name);
                assert!((stiff.modulus * 1e-9 / gpa - 1.0).abs() < 1e-9, "{stiff:?}");
                assert_eq!(stiff.poisson, poisson, "{name}");
            }
        }
        // One yields at more than six times the stress of the other: the word alone does not say which is meant.
        let which = bracket("stainless").unwrap_err();
        for name in [
            "`stainless 304` (199.9 GPa)",
            "`stainless 17-4PH H900` (196.5 GPa)",
        ] {
            assert!(which.what.contains(name), "{}", which.what);
        }
        // 4140 and 4340 are equally stiff, and the answer would name one of them.
        let which = bracket("alloy steel").unwrap_err();
        assert!(which.what.contains("`steel 4140`"), "{}", which.what);
        // This name has one card only, as before.
        assert_eq!(
            bracket("cartridge brass").unwrap().poisson,
            bracket("brass 70/30").unwrap().poisson
        );
    }

    #[test]
    fn cast_aluminum_is_found_by_its_alloy() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The table's own rows at 298 and 323 K.
        let warm = |name: &str| super::find(&line(), name, nowhere, (298.0, 323.0), &Vec::new());
        for (names, state, knots) in [
            (
                ["aluminum A356-T6", "A356", "cast aluminum A356"],
                "Aluminum A356/cast/T6 rev 0",
                (163.0, 168.0),
            ),
            (
                ["aluminum 356-T6", "356", "cast aluminum 356"],
                "Aluminum 356/cast/T6 rev 0",
                (159.0, 162.0),
            ),
            (
                ["aluminum 319-T7", "319", "cast aluminum 319"],
                "Aluminum 319/cast/T7 rev 0",
                (141.0, 145.0),
            ),
            (
                ["aluminum 206-T6", "206", "cast aluminum 206"],
                "Aluminum 206/cast/T6 rev 0",
                (151.0, 156.0),
            ),
        ] {
            for name in names {
                let metal = warm(name).expect(name);
                assert_eq!(metal.state, state, "{name}");
                assert_eq!(metal.conductivity, knots, "{name}");
                assert_eq!(metal.tolerance.unwrap().0, 0.07, "{name}");
            }
        }
        // The four differ by up to 16 percent, so the word alone does not choose one.
        let which = warm("cast aluminum").unwrap_err();
        for name in [
            "aluminum A356-T6",
            "aluminum 356-T6",
            "aluminum 319-T7",
            "aluminum 206-T6",
        ] {
            assert!(which.what.contains(&format!("`{name}`")), "{}", which.what);
        }
        // An alloy or a temper without a card is not taken for a neighbour.
        for name in ["aluminum 380", "aluminum A356-T61"] {
            let none = warm(name).unwrap_err();
            assert!(none.what.contains("no card is called"), "{}", none.what);
        }
        // The measurements start at 298 K: they say nothing about a run at 20 C.
        let cold = find("A356", nowhere, 348.15).unwrap_err();
        assert!(cold.what.contains("covers 24.9 C to"), "{}", cold.what);
    }

    #[test]
    fn brass_is_found_by_its_composition_and_its_number() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The table's own rows at 300 and 350 K.
        for (names, state, knots, modulus) in [
            (
                ["brass 70/30", "cartridge brass", "C26000", "CuZn30"],
                "Cartridge brass 70/30 CuZn30 C26000/wrought/annealed rev 0",
                (122.0, 130.0),
                110.3,
            ),
            (
                ["brass 85/15", "red brass", "C23000", "CuZn15"],
                "Red brass 85/15 CuZn15 C23000/wrought/annealed rev 0",
                (162.0, 173.0),
                117.2,
            ),
        ] {
            for name in names {
                let brass =
                    super::find(&line(), name, nowhere, (300.0, 350.0), &Vec::new()).expect(name);
                assert_eq!(brass.state, state, "{name}");
                assert_eq!(brass.conductivity, knots, "{name}");
                assert_eq!(brass.tolerance.unwrap().0, 0.10, "{name}");
                let named = Line {
                    rest: name.to_owned(),
                    ..line()
                };
                let stiff = stiffness(&named, nowhere).expect(name);
                assert!((stiff.modulus * 1e-9 - modulus).abs() < 0.05, "{stiff:?}");
            }
        }
        // They conduct a third apart, so the word alone shows both.
        let which = find("brass", nowhere, 348.15).unwrap_err();
        assert!(
            which.what.contains("`brass 70/30`") && which.what.contains("`red brass 85/15`"),
            "{}",
            which.what
        );
        // Free-cutting brass holds lead and is another alloy.
        assert!(find("C36000", nowhere, 348.15).is_err());
    }

    #[test]
    fn boards_wool_and_rubber_are_found_by_their_everyday_names() {
        let nowhere = Path::new("/nowhere/part.txt");
        // Over its whole range each card gives the two ends of its line.
        for (names, range, ends, share) in [
            (
                ["dry plywood", "plywood dry"],
                (278.0, 320.0),
                (0.10613, 0.11298),
                0.15,
            ),
            (
                ["damp plywood", "plywood 10 percent water"],
                (278.0, 294.0),
                (0.12651, 0.13110),
                0.15,
            ),
            (
                ["Douglas fir", "douglas-fir"],
                (273.15, 323.15),
                (0.13395, 0.15177),
                0.20,
            ),
            (
                ["southern pine", "loblolly pine"],
                (273.15, 323.15),
                (0.1408, 0.15952),
                0.20,
            ),
            (
                ["white pine", "eastern white pine"],
                (273.15, 323.15),
                (0.10199, 0.11555),
                0.20,
            ),
            (
                ["spruce", "white spruce"],
                (273.15, 323.15),
                (0.10199, 0.11555),
                0.20,
            ),
            (
                ["western red cedar", "cedar"],
                (273.15, 323.15),
                (0.09286, 0.10521),
                0.20,
            ),
            (
                ["red oak", "oak"],
                (273.15, 323.15),
                (0.16591, 0.18798),
                0.20,
            ),
            (
                ["sugar maple", "maple"],
                (273.15, 323.15),
                (0.1682, 0.19056),
                0.20,
            ),
            (
                ["cork", "corkboard"],
                (267.0, 327.0),
                (0.03768, 0.04387),
                0.10,
            ),
            (
                ["mineral wool", "rock wool"],
                (293.0, 309.0),
                (0.03671, 0.03913),
                0.15,
            ),
            (
                ["wood fiberboard", "wood fibreboard"],
                (278.0, 322.0),
                (0.04988, 0.05363),
                0.15,
            ),
            (
                ["natural rubber", "gum rubber"],
                (256.0, 328.0),
                (0.15587, 0.15264),
                0.10,
            ),
        ] {
            for name in names {
                let card = super::find(&line(), name, nowhere, range, &Vec::new()).expect(name);
                assert_eq!(card.conductivity, ends, "{name}");
                assert_eq!(card.covers, range, "{name}");
                assert_eq!(card.tolerance.unwrap().0, share, "{name}");
            }
        }
        // Damp plywood conducts a fifth more than dry, so the word alone shows both.
        let which = find("plywood", nowhere, 294.0).unwrap_err();
        assert!(
            which.what.contains("`dry plywood`") && which.what.contains("`damp plywood`"),
            "{}",
            which.what
        );
    }

    #[test]
    fn glass_wool_asks_for_its_density() {
        let nowhere = Path::new("/nowhere/part.txt");
        let density = |text: &str| {
            vec![(
                "bulk-density".to_owned(),
                fs_qty::parse::parse_qty(text).unwrap(),
            )]
        };
        // Corners of the card: the equation of NBS SP 260-103 at 250 and 330 K.
        for (name, stated, ends) in [
            ("glass wool", "10 kg/m^3", (0.0343550, 0.0571987)),
            ("fibreglass", "16 kg/m^3", (0.0302177, 0.0466083)),
        ] {
            let card =
                super::find(&line(), name, nowhere, (250.0, 330.0), &density(stated)).expect(name);
            assert!(
                (card.conductivity.0 - ends.0).abs() < 1e-9
                    && (card.conductivity.1 - ends.1).abs() < 1e-9,
                "{name}: {:?}",
                card.conductivity
            );
            assert_eq!(card.tolerance.unwrap().0, 0.10);
        }
        // Without a density, or with that of a stiff board, the range is named.
        for stated in [Vec::new(), density("120 kg/m^3")] {
            let left =
                super::find(&line(), "glass wool", nowhere, (273.15, 313.15), &stated).unwrap_err();
            assert!(
                left.what.contains("bulk-density from 10")
                    && left.fix.contains("with bulk-density"),
                "{left:?}"
            );
        }
    }

    #[test]
    fn plastics_are_found_by_their_names_and_abbreviations() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The two ends of each card's own table, and how wide the card is taken.
        for (names, range, ends, share) in [
            (
                ["acrylic", "PMMA"],
                (263.15, 333.15),
                (0.184036, 0.192744),
                0.06,
            ),
            (
                ["rigid PVC", "PVC"],
                (293.15, 373.15),
                (0.1594, 0.165),
                0.15,
            ),
            (
                ["polypropylene", "PP"],
                (253.15, 353.15),
                (0.2353, 0.2328),
                0.20,
            ),
            (
                ["low density polyethylene", "LDPE"],
                (253.15, 353.15),
                (0.3806, 0.2875),
                0.10,
            ),
            (
                ["PTFE", "Teflon"],
                (290.21, 327.53),
                (0.25598, 0.25387),
                0.25,
            ),
            (["nylon", "PA6"], (293.15, 383.15), (0.3117, 0.2433), 0.15),
            (["acetal", "POM"], (253.15, 353.15), (0.432, 0.3988), 0.10),
            (
                ["PET", "crystalline PET"],
                (275.15, 348.15),
                (0.2817, 0.2868),
                0.12,
            ),
            (
                ["unfilled epoxy", "epoxy"],
                (296.89, 328.15),
                (0.2179, 0.21698),
                0.10,
            ),
        ] {
            for name in names {
                let card = super::find(&line(), name, nowhere, range, &Vec::new()).expect(name);
                assert!(
                    (card.conductivity.0 - ends.0).abs() < 1e-9
                        && (card.conductivity.1 - ends.1).abs() < 1e-9,
                    "{name}: {:?}",
                    card.conductivity
                );
                assert_eq!(card.tolerance.unwrap().0, share, "{name}");
            }
        }
        // High-density polyethylene and polycarbonate conduct differently and have no card here.
        for name in ["HDPE", "high density polyethylene", "polycarbonate"] {
            assert!(find(name, nowhere, 313.15).is_err(), "{name}");
        }
    }

    /// The comments of the template are typed by hand, because a reader wants them grouped.
    #[test]
    fn a_new_slab_file_lists_every_name() {
        let words: Vec<&str> = include_str!("slab.txt")
            .split(|c: char| c.is_whitespace() || ",()".contains(c))
            .map(|word| word.trim_end_matches('.'))
            .collect();
        for known in BUILT_IN {
            assert!(
                known.name.split(' ').all(|word| words.contains(&word)),
                "`frankensim new slab` does not list {}",
                known.name
            );
        }
    }

    #[test]
    fn three_glasses_are_known_by_their_names() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The first and the last row of the table, at 10 and 90 C.
        for name in ["window glass", "float glass", "soda-lime glass"] {
            let card =
                super::find(&line(), name, nowhere, (283.15, 363.15), &Vec::new()).expect(name);
            assert_eq!(card.conductivity, (1.022, 1.108), "{name}");
            assert_eq!(card.tolerance.unwrap().0, 0.027, "{name}");
        }
        // The table's own rows at 300 and 400 K.
        for (names, ends, share) in [
            (
                ["borosilicate glass", "pyrex", "Pyrex 7740"],
                (1.10, 1.24),
                0.05,
            ),
            (
                ["fused quartz", "fused silica", "quartz glass"],
                (1.38, 1.51),
                0.04,
            ),
        ] {
            for name in names {
                let card =
                    super::find(&line(), name, nowhere, (300.0, 400.0), &Vec::new()).expect(name);
                assert_eq!(card.conductivity, ends, "{name}");
                assert_eq!(card.tolerance.unwrap().0, share, "{name}");
            }
        }
        let which = find("glass", nowhere, 348.15).unwrap_err();
        for name in ["`window glass`", "`borosilicate glass`", "`fused quartz`"] {
            assert!(which.what.contains(name), "{}", which.what);
        }
        // Its measurements end at 90 C.
        assert!(find("window glass", nowhere, 373.15).is_err());
    }

    #[test]
    fn a_pure_metal_goes_by_its_plain_name_and_its_alloys_do_not() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The table's own rows at 300 and 400 K.
        for (name, ends) in [
            ("silver", (429.0, 425.0)),
            ("gold", (317.0, 311.0)),
            ("tungsten", (174.0, 159.0)),
            ("zinc", (116.0, 111.0)),
            ("tin", (66.6, 62.2)),
            ("lead", (35.3, 34.0)),
        ] {
            for name in [name.to_owned(), format!("pure {name}")] {
                let card =
                    super::find(&line(), &name, nowhere, (300.0, 400.0), &Vec::new()).expect(&name);
                assert!(
                    (card.conductivity.0 - ends.0).abs() < 1e-9
                        && (card.conductivity.1 - ends.1).abs() < 1e-9,
                    "{name}: {:?}",
                    card.conductivity
                );
                assert_eq!(card.tolerance.unwrap().0, 0.05, "{name}");
            }
        }
        for alloy in [
            "sterling silver",
            "tin bronze",
            "lead-free solder",
            "zinc alloy",
        ] {
            assert!(find(alloy, nowhere, 348.15).is_err(), "{alloy}");
        }
        // Lead melts at 600.7 K, and the card says nothing about the liquid.
        assert!(super::find(&line(), "lead", nowhere, (300.0, 620.0), &Vec::new()).is_err());
    }

    #[test]
    fn a_stainless_steel_goes_by_its_number() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The table's own rows at 300 and 400 K, how wide the card is taken, and where it ends.
        for (grade, ends, wide, last) in [
            (303, (14.89, 16.61), 0.05, 1500.0),
            (321, (14.16, 15.86), 0.05, 1500.0),
            (347, (14.16, 15.86), 0.05, 1500.0),
            (410, (26.33, 26.99), 0.12, 1000.0),
            (430, (21.86, 22.32), 0.15, 1100.0),
        ] {
            for name in [format!("stainless {grade}"), format!("SS {grade}")] {
                let steel =
                    super::find(&line(), &name, nowhere, (300.0, 400.0), &Vec::new()).expect(&name);
                assert!(
                    (steel.conductivity.0 - ends.0).abs() < 1e-9
                        && (steel.conductivity.1 - ends.1).abs() < 1e-9,
                    "{name}: {:?}",
                    steel.conductivity
                );
                assert_eq!(steel.tolerance.unwrap().0, wide, "{name}");
                assert_eq!(steel.covers, (250.0, last), "{name}");
            }
        }
        // 317 has no measurement behind it, and 440 is another steel.
        for name in ["stainless 317", "stainless 440"] {
            assert!(find(name, nowhere, 348.15).is_err(), "{name}");
        }
    }

    #[test]
    fn a_built_in_card_with_conditions_is_taken_with_them() {
        let nowhere = Path::new("/nowhere/part.txt");
        // The table's own rows: 401 at 273 K, 398 at 300 K, 394 at 350 K.
        let copper = find("copper", nowhere, 350.0).unwrap();
        let first = 401.0 - 3.0 * (293.15 - 273.0) / 27.0;
        assert!((copper.conductivity.0 - first).abs() < 1e-9 && copper.conductivity.1 == 394.0);
        assert_eq!(copper.covers, (273.0, 1350.0));
        assert_eq!(
            fs_project::conditions_row(&copper.conditions),
            "(source-pressure-known 0.0 source_phase_liquid 0.0)"
        );
        let frozen =
            super::find(&line(), "copper", nowhere, (253.15, 348.15), &Vec::new()).unwrap_err();
        assert!(
            frozen.what.contains("covers -0.1 C to 1076.8 C"),
            "{}",
            frozen.what
        );
        // The template's own line for the foam, left behind when its material was changed.
        let foam = vec![(
            "bulk-density".to_owned(),
            fs_qty::parse::parse_qty("41 kg/m^3").unwrap(),
        )];
        let left =
            super::find(&line(), "mild steel", nowhere, (293.15, 348.15), &foam).unwrap_err();
        assert!(
            left.what.contains("has no condition `bulk-density`")
                && left.fix.starts_with("take `bulk-density` out"),
            "{left:?}"
        );
        let two = find("aluminum", nowhere, 348.15).unwrap_err();
        assert!(
            two.what.contains("`aluminum 6061-T6`") && two.what.contains("`pure aluminum`"),
            "{}",
            two.what
        );
    }

    #[test]
    fn a_reader_can_give_the_conductivity_instead_of_a_card() {
        let own = |rest: &str| {
            let line = Line {
                rest: rest.to_owned(),
                ..line()
            };
            super::own(&line, (273.15, 323.15), &Vec::new())
        };
        let brick = own("brick, 0.72 W/(m K), 5 %").unwrap().unwrap();
        assert_eq!(brick.conductivity, (0.72, 0.72));
        assert_eq!(brick.covers, (273.15, 323.15));
        assert_eq!(brick.along(&[300.0]), Some(vec![0.72]));
        assert_eq!(brick.along(&[300.0, 330.0]), None);
        assert_eq!(brick.tolerance.unwrap().0, 0.05);
        assert!(brick.given && brick.conditions.is_empty());
        assert_eq!(brick.state, "brick/stated/short file rev 0");
        assert_eq!(brick.file, "stated-brick.fsmcdpk");
        // It may not pass for a measurement: its claim points at no observation.
        let set = admit(&brick.file, &brick.bytes).unwrap();
        let library = set.library();
        let claims = library.material(&brick.card).unwrap().claims();
        for (_, claim) in claims.claims_for(THERMAL_CONDUCTIVITY_PROPERTY) {
            assert!(claim.observations.is_empty());
        }
        // The number alone, a name without a comma, and a name with a percentage and a grade in it.
        let bare = own("0.72 W/(m K)").unwrap().unwrap();
        assert_eq!(bare.tolerance.unwrap().0, UNKNOWN_TOLERANCE);
        assert_eq!(own("brick 0.72 W/mK").unwrap().unwrap().file, brick.file);
        let filled = own("PBT with 30 % glass, 0.27 W/(m K)").unwrap().unwrap();
        assert_eq!(filled.tolerance.unwrap().0, UNKNOWN_TOLERANCE);
        assert!(filled.state.starts_with("PBT with 30 % glass/"));
        // The same line is the same card, and another number is another.
        assert_eq!(own("0.72 W/(m K)").unwrap().unwrap(), bare);
        assert_ne!(own("0.73 W/(m K)").unwrap().unwrap().card, bare.card);
        // The name of a card is left to the search.
        for name in ["aluminum 6061-T6", "aluminum 6061-T6, 3 %", ""] {
            assert_eq!(own(name).unwrap(), None, "{name}");
        }
        for (wrong, says) in [
            ("brick, 0 W/(m K)", "more than zero"),
            ("brick, 0.7 W/(m K), 0.8 W/(m K)", "given twice"),
            ("brick, 0.7 W/(m K), 120 %", "out of range"),
        ] {
            let refused = own(wrong).unwrap_err();
            assert!(refused.what.contains(says), "{}", refused.what);
        }
        let foam = vec![(
            "bulk-density".to_owned(),
            fs_qty::parse::parse_qty("41 kg/m^3").unwrap(),
        )];
        let line = Line {
            rest: "brick, 0.72 W/(m K)".to_owned(),
            ..line()
        };
        let left = super::own(&line, (273.15, 323.15), &foam).unwrap_err();
        assert!(left.fix.starts_with("take `bulk-density` out"), "{left:?}");
        let unknown = find("brick", Path::new("/nowhere/wall.txt"), 323.15).unwrap_err();
        assert!(unknown.fix.contains(OWN), "{}", unknown.fix);
    }

    #[test]
    fn a_wrong_name_and_a_run_too_hot_for_the_card_are_explained() {
        let nowhere = Path::new("/nowhere/part.txt");
        let wrong = find("unobtainium", nowhere, 348.15).unwrap_err();
        assert!(wrong.what.contains("`unobtainium`") && wrong.fix.starts_with("built in: "));
        assert!(wrong.fix.contains("aluminum 6061-T6"));
        for (typed, meant) in [
            ("Duglas fir", "perhaps `Douglas fir`; built in: "),
            ("aluminm 6061", "perhaps `aluminum 6061-T6`; "),
            // Another grade is not a misspelling.
            ("stainless 305", "built in: "),
        ] {
            let left = find(typed, nowhere, 303.15).unwrap_err();
            assert!(left.fix.starts_with(meant), "{typed}: {}", left.fix);
        }
        let hot = find("aluminum 6061", nowhere, 623.15).unwrap_err();
        assert!(
            hot.what.contains("covers -73.1 C to 315.9 C"),
            "{}",
            hot.what
        );
        assert!(hot.what.contains("350.0 C"), "{}", hot.what);
        // The line it offers instead is one that is taken: with the card's last value, or with its first one.
        let sheet = find("aluminum 7075-T6", nowhere, 348.15).unwrap_err();
        for (left, end) in [(hot, "315.9 C"), (sheet, "22.9 C")] {
            assert!(left.fix.contains(end), "{}", left.fix);
            let offered = left.fix.split('`').nth(1).unwrap();
            let line = Line {
                rest: offered.strip_prefix("material ").unwrap().to_owned(),
                ..line()
            };
            let own = own(&line, (293.15, 623.15), &Vec::new()).unwrap().unwrap();
            assert!(
                own.given && (100.0..200.0).contains(&own.conductivity.0),
                "{offered}"
            );
        }
    }

    /// A damaged card, or one from a newer program, is not "no card".
    #[test]
    fn a_card_that_cannot_be_read_is_named_with_the_reason() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-unread-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut bytes = crate::cards::tests::material_bytes("bronze C932", "bronze C932");
        bytes.truncate(bytes.len() / 2);
        std::fs::write(folder.join("bronze-C932.fsmcdpk"), bytes).unwrap();
        let unread = find("bronze C932", &folder.join("part.txt"), 348.15).unwrap_err();
        for part in ["cannot be read", "bronze-C932.fsmcdpk"] {
            assert!(unread.what.contains(part), "{}", unread.what);
        }
    }

    #[test]
    fn a_card_that_states_how_far_off_it_may_be_is_believed() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-stated-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let range = |half_width: f64, relative: bool| UncertaintyModel::Range {
            half_width,
            relative,
        };
        let sure = |fraction: f64, confidence: f64| UncertaintyModel::RelativeHalfWidth {
            fraction,
            confidence,
        };
        // The conductivity of every card is 167 W/(m K).
        for (grade, uncertainty) in [
            ("monel wide", range(0.30, true)),
            ("monel printed", range(8.35, false)),
            ("monel sure", sure(0.04, 0.95)),
            ("monel sigma", sure(0.04, 0.68)),
            ("monel silent", UncertaintyModel::Unstated),
            ("monel useless", sure(0.60, 0.68)),
        ] {
            let bytes = crate::cards::tests::stated_material_bytes(grade, grade, uncertainty);
            let name = format!("{}.fsmcdpk", grade.replace(' ', "-"));
            std::fs::write(folder.join(name), bytes).unwrap();
        }
        let file = folder.join("part.txt");
        for (grade, share, words) in [
            ("monel wide", 0.30, "names no confidence level"),
            ("monel printed", 0.05, "names no confidence level"),
            ("monel sure", 0.04, "90 percent confidence or more"),
            ("monel sigma", 0.08, "twice what the card states"),
        ] {
            let card = find(grade, &file, 348.15).expect(grade);
            assert!(
                card.tolerance.is_none(),
                "{grade}: the program says nothing"
            );
            let (off, why) = card.may_be_off().expect(grade);
            assert!((off - share).abs() < 1e-12, "{grade}: {off}");
            assert!(why.contains(words), "{grade}: {why}");
        }
        let silent = find("monel silent", &file, 348.15).unwrap();
        assert!(silent.may_be_off().is_none());
        let useless = find("monel useless", &file, 348.15).unwrap_err();
        assert!(
            useless.what.contains("as large as the conductivity itself"),
            "{}",
            useless.what
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// `tin` must not become the solder that has tin in its name, and a catalog must not make a built-in name ambiguous.
    #[test]
    fn a_card_of_the_catalog_answers_to_its_whole_name_only() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-catalog-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("catalog")).unwrap();
        let write = |name: &str, bytes: &[u8]| {
            std::fs::write(folder.join("catalog").join(name), bytes).unwrap();
        };
        for name in [
            "monel-400-table-3",
            "monel-K500-table-9",
            "mild-steel-table-1",
        ] {
            let bytes = crate::cards::tests::material_bytes(name, name);
            write(&format!("{name}.fsmcdpk"), &bytes);
        }
        // Property tables and damaged cards lie in the same folder.
        write("monel-density.fsmcdpk", b"FSMATPK\0");
        write("bronze-table-4.fsmcdpk", b"FSMCDPK\0");
        let file = folder.join("part.txt");
        let word = find("monel", &file, 348.15).unwrap_err();
        assert_eq!(word.what, "no card is called `monel`");
        assert!(
            word.fix.starts_with(
                "the catalog has `monel-400-table-3`, `monel-K500-table-9`: write the whole name"
            ),
            "{}",
            word.fix
        );
        let whole = find("Monel K500 table 9", &file, 348.15).unwrap();
        assert_eq!(whole.file, "monel-K500-table-9.fsmcdpk");
        assert!(whole.tolerance.is_none(), "the program says nothing");
        let steel = find("mild steel", &file, 348.15).unwrap();
        assert!(steel.tolerance.is_some(), "{}", steel.file);
        let damaged = find("bronze-table-4", &file, 348.15).unwrap_err();
        assert!(damaged.what.contains("cannot be read"), "{}", damaged.what);
        for table in 5..12 {
            let bytes = crate::cards::tests::material_bytes("monel", "monel");
            write(&format!("monel-table-{table}.fsmcdpk"), &bytes);
        }
        let many = find("monel", &file, 348.15).unwrap_err();
        assert!(many.fix.contains(" and 3 more, "), "{}", many.fix);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_name_that_fits_two_cards_is_not_decided_here() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-cards-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for grade in ["monel 400", "monel K500"] {
            let bytes = crate::cards::tests::material_bytes(grade, grade);
            std::fs::write(
                folder.join(format!("{}.fsmcdpk", grade.replace(' ', "-"))),
                bytes,
            )
            .unwrap();
        }
        let file = folder.join("part.txt");
        let both = find("monel", &file, 348.15).unwrap_err();
        for grade in ["fits 2 cards", "monel 400", "monel K500"] {
            assert!(both.what.contains(grade), "{}", both.what);
        }
        let one = find("Monel K500", &file, 348.15).unwrap();
        assert!(one.state.contains("K500") && one.tolerance.is_none());
        assert_eq!(
            find("aluminum 6061", &file, 348.15).unwrap().file,
            "aluminum-6061-t6-mil-hdbk-5j.fsmcdpk"
        );
    }
}
