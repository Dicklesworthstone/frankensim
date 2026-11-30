//! FS-K2 (franken_electrician B-W0-QTY-01): electrical semantic kinds, the
//! phasor time-sign marker, amplitude conversion and complex power. Each case
//! logs one JSONL verdict line, like `conformance.rs`.

use fs_qty::semantic::{
    ElectricalKind, PhasorAmplitude, PhasorQty, PhasorTimeSign, QuantityKind, SemanticError,
    SemanticQty, SemanticType, ValueForm, ValueRequirement, phasor_complex_power,
};
use fs_qty::{Dims, QtyAny, QuantitySpec};

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-qty/electrical_kinds\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn e(kind: ElectricalKind) -> QuantityKind {
    QuantityKind::Electrical(kind)
}

fn phasor(re: f64, im: f64, kind: ElectricalKind, amp: PhasorAmplitude) -> PhasorQty {
    let dims = e(kind).expected_dims();
    PhasorQty::new(QtyAny::new(re, dims), QtyAny::new(im, dims), e(kind), amp).unwrap()
}

fn signed(p: PhasorQty, sign: PhasorTimeSign) -> PhasorQty {
    p.declare_time_sign(sign).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn ek_001_dimensions_compose() {
    let v = e(ElectricalKind::Voltage).expected_dims();
    let i = e(ElectricalKind::Current).expected_dims();
    let z = e(ElectricalKind::Impedance).expected_dims();
    let y = e(ElectricalKind::Admittance).expected_dims();
    let p = e(ElectricalKind::ActivePower).expected_dims();
    let add = |a: Dims, b: Dims| Dims(core::array::from_fn(|k| a.0[k] + b.0[k]));
    let neg = |a: Dims| Dims(core::array::from_fn(|k| -a.0[k]));
    verdict("ek-001/v-times-i-is-watt", add(v, i) == p, "V*A = W");
    verdict("ek-001/z-is-v-per-a", add(z, i) == v, "ohm*A = V");
    verdict("ek-001/y-is-inverse-z", y == neg(z), "S = 1/ohm");
    for kind in [
        ElectricalKind::ReactivePower,
        ElectricalKind::ApparentPower,
        ElectricalKind::NonactivePower,
    ] {
        verdict(
            "ek-001/power-kinds-share-watt-dims",
            e(kind).expected_dims() == p && e(kind) != e(ElectricalKind::ActivePower),
            &format!("{kind:?}"),
        );
    }
    verdict(
        "ek-001/power-factors-dimensionless",
        e(ElectricalKind::TruePowerFactor).expected_dims() == Dims::NONE
            && e(ElectricalKind::DisplacementPowerFactor).expected_dims() == Dims::NONE,
        "PF",
    );
}

#[test]
fn ek_002_canonical_bytes_and_names_round_trip() {
    let mut tokens = std::collections::BTreeSet::new();
    for kind in ElectricalKind::ALL {
        let spec = QuantitySpec::semantic(SemanticType::new(e(kind), ValueForm::Static));
        let bytes = spec.canonical_bytes();
        let decoded = QuantitySpec::from_canonical_bytes(&bytes);
        let name = e(kind).material_convention_name().unwrap();
        verdict(
            "ek-002/bytes",
            decoded == Ok(spec) && tokens.insert(bytes),
            &format!("{kind:?}"),
        );
        verdict(
            "ek-002/name",
            QuantityKind::from_material_convention_name(name) == Some(e(kind)),
            name,
        );
    }
    let mut bad = QuantitySpec::semantic(SemanticType::new(
        e(ElectricalKind::Voltage),
        ValueForm::Static,
    ))
    .canonical_bytes();
    // Planted negative: an unknown electrical code must not decode.
    let pos = bad.iter().position(|&b| b == 27).expect("kind tag 27");
    bad[pos + 1] = 99;
    verdict(
        "ek-002/unknown-code-refused",
        QuantitySpec::from_canonical_bytes(&bad).is_err(),
        "code 99",
    );
}

#[test]
fn ek_003_phasor_admission_policy() {
    for kind in ElectricalKind::ALL {
        let expect = matches!(
            kind,
            ElectricalKind::Voltage
                | ElectricalKind::Current
                | ElectricalKind::Impedance
                | ElectricalKind::Admittance
        );
        verdict(
            "ek-003/admits-phasor",
            e(kind).admits_phasor() == expect,
            &format!("{kind:?}"),
        );
    }
    verdict(
        "ek-003/impedance-has-no-rms-scalar",
        !e(ElectricalKind::Impedance).admits_scalar_form(ValueForm::Rms)
            && e(ElectricalKind::Voltage).admits_scalar_form(ValueForm::Rms),
        "Z static only; V waveform",
    );
}

#[test]
fn ek_004_time_sign_declaration_and_conversion() {
    let v = phasor(3.0, 4.0, ElectricalKind::Voltage, PhasorAmplitude::Rms);
    verdict("ek-004/new-is-undeclared", v.time_sign().is_none(), "None");
    let undeclared = v.to_time_sign(PhasorTimeSign::MinusIOmegaT);
    verdict(
        "ek-004/convert-undeclared-refused",
        matches!(
            undeclared,
            Err(SemanticError::PhasorTimeSignUndeclared { .. })
        ),
        &format!("{undeclared:?}"),
    );
    let plus = signed(v, PhasorTimeSign::PlusJOmegaT);
    let minus = plus.to_time_sign(PhasorTimeSign::MinusIOmegaT).unwrap();
    verdict(
        "ek-004/conjugates",
        minus.real().value.to_bits() == 3.0_f64.to_bits()
            && minus.imaginary().value.to_bits() == (-4.0_f64).to_bits(),
        "3+4j -> 3-4j",
    );
    let back = minus.to_time_sign(PhasorTimeSign::PlusJOmegaT).unwrap();
    verdict("ek-004/round-trip-exact", back == plus, "bitwise");
    let relabel = plus.declare_time_sign(PhasorTimeSign::MinusIOmegaT);
    verdict(
        "ek-004/conflicting-declaration-refused",
        matches!(relabel, Err(SemanticError::PhasorTimeSignMismatch { .. })),
        "relabel is not conversion",
    );
    verdict(
        "ek-004/same-declaration-ok",
        plus.declare_time_sign(PhasorTimeSign::PlusJOmegaT) == Ok(plus),
        "idempotent",
    );
}

#[test]
fn ek_005_amplitude_conversion() {
    let v = signed(
        phasor(120.0, -10.0, ElectricalKind::Voltage, PhasorAmplitude::Rms),
        PhasorTimeSign::PlusJOmegaT,
    );
    let vp = v.to_amplitude(PhasorAmplitude::Peak).unwrap();
    verdict(
        "ek-005/voltage-scales-sqrt2",
        close(vp.real().value, 120.0 * core::f64::consts::SQRT_2)
            && close(vp.imaginary().value, -10.0 * core::f64::consts::SQRT_2)
            && vp.time_sign() == Some(PhasorTimeSign::PlusJOmegaT),
        "and keeps its time sign",
    );
    let back = vp.to_amplitude(PhasorAmplitude::Rms).unwrap();
    verdict(
        "ek-005/voltage-round-trip",
        close(back.real().value, 120.0) && close(back.imaginary().value, -10.0),
        "rms->peak->rms",
    );
    let z = phasor(0.2, 0.1, ElectricalKind::Impedance, PhasorAmplitude::Rms);
    let zp = z.to_amplitude(PhasorAmplitude::Peak).unwrap();
    verdict(
        "ek-005/impedance-invariant",
        zp.real().value.to_bits() == 0.2_f64.to_bits()
            && zp.imaginary().value.to_bits() == 0.1_f64.to_bits(),
        "label only",
    );
}

#[test]
fn ek_006_complex_power() {
    // 120 V RMS feeding an inductive load drawing I = 8 - j6 A RMS
    // (exp(+jwt)): S = V conj(I) = 960 + j720.
    let plus = PhasorTimeSign::PlusJOmegaT;
    let v = signed(
        phasor(120.0, 0.0, ElectricalKind::Voltage, PhasorAmplitude::Rms),
        plus,
    );
    let i = signed(
        phasor(8.0, -6.0, ElectricalKind::Current, PhasorAmplitude::Rms),
        plus,
    );
    let s = phasor_complex_power(v, i).unwrap();
    verdict(
        "ek-006/rms",
        close(s.active().value(), 960.0) && close(s.reactive().value(), 720.0),
        "P=960 W, Q=+720 var",
    );
    verdict(
        "ek-006/typed-outputs",
        s.active().semantic_type()
            == SemanticType::new(e(ElectricalKind::ActivePower), ValueForm::Static)
            && s.reactive().semantic_type()
                == SemanticType::new(e(ElectricalKind::ReactivePower), ValueForm::Static),
        "P and Q kinds",
    );
    // The same physical state in the exp(-iwt) convention gives the same P, Q.
    let minus = PhasorTimeSign::MinusIOmegaT;
    let s2 = phasor_complex_power(
        v.to_time_sign(minus).unwrap(),
        i.to_time_sign(minus).unwrap(),
    )
    .unwrap();
    verdict(
        "ek-006/time-sign-invariant",
        close(s2.active().value(), 960.0) && close(s2.reactive().value(), 720.0),
        "Q stays positive (inductive)",
    );
    // Peak phasors: the 1/2 is applied here, so S is unchanged.
    let peak = PhasorAmplitude::Peak;
    let s3 =
        phasor_complex_power(v.to_amplitude(peak).unwrap(), i.to_amplitude(peak).unwrap()).unwrap();
    verdict(
        "ek-006/peak-preserves-s",
        close(s3.active().value(), 960.0) && close(s3.reactive().value(), 720.0),
        "S_h preserved across peak<->rms",
    );
    // Planted negatives.
    let mixed_amp = phasor_complex_power(v, i.to_amplitude(peak).unwrap());
    verdict(
        "ek-006/mixed-amplitude-refused",
        matches!(
            mixed_amp,
            Err(SemanticError::PhasorAmplitudeMismatch { .. })
        ),
        "rms with peak",
    );
    let mixed_sign = phasor_complex_power(v, i.to_time_sign(minus).unwrap());
    verdict(
        "ek-006/mixed-time-sign-refused",
        matches!(
            mixed_sign,
            Err(SemanticError::PhasorTimeSignMismatch { .. })
        ),
        "+jwt with -iwt",
    );
    let undeclared = phasor_complex_power(
        v,
        phasor(8.0, -6.0, ElectricalKind::Current, PhasorAmplitude::Rms),
    );
    verdict(
        "ek-006/undeclared-refused",
        matches!(
            undeclared,
            Err(SemanticError::PhasorTimeSignUndeclared { .. })
        ),
        "current without a sign",
    );
    let wrong_kind = phasor_complex_power(i, i);
    verdict(
        "ek-006/current-times-current-refused",
        matches!(wrong_kind, Err(SemanticError::KindMismatch { .. })),
        "not a power",
    );
}

#[test]
fn ek_007_scalar_domains() {
    let st = |kind| SemanticType::new(e(kind), ValueForm::Static);
    let make =
        |value: f64, kind| SemanticQty::new(QtyAny::new(value, e(kind).expected_dims()), st(kind));
    verdict(
        "ek-007/pf-in-range",
        make(-0.9, ElectricalKind::TruePowerFactor).is_ok()
            && make(1.0, ElectricalKind::DisplacementPowerFactor).is_ok(),
        "-0.9 and 1.0 admitted",
    );
    verdict(
        "ek-007/pf-out-of-range-refused",
        matches!(
            make(1.2, ElectricalKind::TruePowerFactor),
            Err(SemanticError::InvalidValue {
                requirement: ValueRequirement::SignedUnitInterval,
                ..
            })
        ),
        "1.2 refused",
    );
    verdict(
        "ek-007/negative-apparent-power-refused",
        make(-1.0, ElectricalKind::ApparentPower).is_err()
            && make(-1.0, ElectricalKind::ActivePower).is_ok()
            && make(-1.0, ElectricalKind::ReactivePower).is_ok(),
        "S >= 0; P, Q signed",
    );
}
