// Zero-based port, digit scale, activation time (s), return preload
// (N), polarity and opposition. The shared woodwind contact estimates
// (oboe/touch.rs, tools/player/touch.rs), mapped to this keywork.
{
    use crate::keybank::Link;
    let down = Link::default();
    let up = Link { opens: true, thumb: false };
    let thumb = Link { opens: false, thumb: true };
    [
        (3, 1.00, 0.0198159, 0.0577133, down), // LH I opens part-way for the half-hole
        (4, 1.10, 0.0282349, 0.0524509, down),
        (5, 1.03, 0.0319272, 0.0344553, down),
        (7, 1.00, 0.0195229, 0.0595975, down),
        (8, 1.10, 0.0149370, 0.0614706, down),
        (11, 1.03, 0.0130308, 0.0533572, down),
        (19, 0.80, 0.0185493, 0.0812241, up),
        (17, 0.80, 0.0185493, 0.0812241, down),
        (0, 0.92, 0.0146499, 0.1440494, thumb),
        (9, 0.92, 0.0146499, 0.1440494, Link { opens: true, ..thumb }),
    ]
}
