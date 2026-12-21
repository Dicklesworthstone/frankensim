// Zero-based port, digit scale, flexor activation time (s), return
// preload (N) and linkage. Proxy from tools/player/touch.rs.
// The time and preload were fitted there to flute key travel (Almeida
// et al. 2009, Table I), not to a particular oboe, performer or pitch.
// The effective slider-to-seat ratio is 1:1. Six direct plates,
// left and right little fingers on the low B and C spatulas and an
// opposed thumb pressing upwards on the normally closed register key.
// The 1.47 mm stop is the estimated stroke in oboeMechanism.ts.
{
    use crate::keybank::Link;
    let plate = Link::default();
    let register = Link { thumb: true, opens: true, stroke_m: Some(0.00147) };
    [
        (5, 1.00, 0.0198159, 0.0577133, plate),
        (7, 1.10, 0.0282349, 0.0524509, plate),
        (10, 1.03, 0.0319272, 0.0344553, plate),
        (12, 1.00, 0.0195229, 0.0595975, plate),
        (14, 1.10, 0.0149370, 0.0614706, plate),
        (16, 1.03, 0.0130308, 0.0533572, plate),
        (21, 0.80, 0.0185493, 0.0812241, plate),
        (20, 0.80, 0.0185493, 0.0812241, plate),
        (2, 0.92, 0.0146499, 0.1440494, register),
    ]
}
