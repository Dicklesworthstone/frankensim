// Adult arm used for constrained hand travel. Assumptions inherited from
// the live study player (7c8c10c0ae), not a subject-specific measurement.
// Joint-centre lengths in m, effective inertias in kg m² and rates in rad/s.
// The hand and attached load translate together and are supplied separately.
pub const STUDY_ARM: Arm = Arm {
    upper: 0.302,
    forearm: 0.255,
    rotational_inertia: [0.037, 0.015],
    rate_limits: [5., 8., 9.],
    force_limit: 42., // N along the guide
    response: 0.011,  // s, local velocity feedback
};
