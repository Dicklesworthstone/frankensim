use super::*;

const WIDE: LinkageLimits = LinkageLimits {
    fixed: Rectangle {
        x_m: [-3.0, 3.0],
        y_m: [-3.0, 3.0],
    },
    moving: Rectangle {
        x_m: [-3.0, 3.0],
        y_m: [-3.0, 3.0],
    },
    link_m: [0.01, 6.0],
    min_transmission_rad: 0.1,
};

/// A crank-rocker known in advance: its pivots on the ground and on the body.
const CRANK: ([f64; 2], [f64; 2]) = ([0.10, -0.05], [0.03, -0.02]);
const ROCKER: ([f64; 2], [f64; 2]) = ([0.48, 0.07], [0.33, 0.12]);
const CRANK_M: f64 = 0.12;
const ROCKER_M: f64 = 0.30;

/// Where the known linkage puts the body, from the crossing of two circles.
fn known(crank_rad: f64) -> BodyPosition {
    let a = [
        CRANK.0[0] + CRANK_M * crank_rad.cos(),
        CRANK.0[1] + CRANK_M * crank_rad.sin(),
    ];
    let bar = [ROCKER.1[0] - CRANK.1[0], ROCKER.1[1] - CRANK.1[1]];
    let coupler = bar[0].hypot(bar[1]);
    let (dx, dy) = (ROCKER.0[0] - a[0], ROCKER.0[1] - a[1]);
    let d = dx.hypot(dy);
    let along = (coupler * coupler - ROCKER_M * ROCKER_M + d * d) / (2.0 * d);
    let across = (coupler * coupler - along * along).sqrt();
    let b = [
        a[0] + (along * dx - across * dy) / d,
        a[1] + (along * dy + across * dx) / d,
    ];
    let angle_rad = (b[1] - a[1]).atan2(b[0] - a[0]) - bar[1].atan2(bar[0]);
    let (s, c) = angle_rad.sin_cos();
    BodyPosition {
        x_m: a[0] - (c * CRANK.1[0] - s * CRANK.1[1]),
        y_m: a[1] - (s * CRANK.1[0] + c * CRANK.1[1]),
        angle_rad,
    }
}

fn design(positions: &[BodyPosition], limits: &LinkageLimits) -> LinkageSynthesis {
    synthesize_four_bar(positions, limits, LinkageGoal::Smallest, &mut || false).unwrap()
}

/// How far the pair's distance is from its length at any position.
fn uneven(pair: &PivotPair, positions: &[BodyPosition]) -> f64 {
    positions
        .iter()
        .map(|p| {
            let (s, c) = p.angle_rad.sin_cos();
            let [u, v] = pair.moving_m;
            let x = p.x_m + c * u - s * v - pair.fixed_m[0];
            let y = p.y_m + s * u + c * v - pair.fixed_m[1];
            (x.hypot(y) - pair.length_m).abs()
        })
        .fold(0.0, f64::max)
}

fn is(pair: &PivotPair, (fixed, moving): ([f64; 2], [f64; 2]), within: f64) -> bool {
    distance(pair.fixed_m, fixed) < within && distance(pair.moving_m, moving) < within
}

fn millimetres(positions: [[f64; 3]; 5]) -> Vec<BodyPosition> {
    positions
        .map(|[x, y, angle]| BodyPosition {
            x_m: x * 1.0e-3,
            y_m: y * 1.0e-3,
            angle_rad: angle.to_radians(),
        })
        .to_vec()
}

#[test]
fn five_positions_of_a_known_linkage_give_it_back() {
    let positions = [0.3, 0.8, 1.4, 2.1, 2.9].map(known);
    let found = design(&positions, &WIDE);
    assert_eq!(found.verdict, LinkageVerdict::Found);
    for pair in &found.pivots {
        assert!(uneven(pair, &positions) < 1.0e-12, "{pair:?}");
    }
    let back = found
        .linkages
        .iter()
        .find(|l| is(&l.driver, CRANK, 1.0e-9) && is(&l.follower, ROCKER, 1.0e-9))
        .expect("the linkage the positions came from");
    for pair in [&back.driver, &back.follower] {
        assert!(pair.proven_within_m.unwrap() < 1.0e-9, "{pair:?}");
    }
    assert!((back.bar.l2_crank - CRANK_M).abs() < 1.0e-9);
    assert!((back.bar.l4_rocker - ROCKER_M).abs() < 1.0e-9);
    // Between the positions it moves as the known one does, too.
    for i in 0..=100 {
        let turn = 2.6 * f64::from(i) / 100.0;
        let (ours, known) = (
            back.body_at(back.crank_rad[0] + turn).unwrap(),
            known(0.3 + turn),
        );
        assert!(distance([ours.x_m, ours.y_m], [known.x_m, known.y_m]) < 1.0e-8);
        assert!(wrap_angle_pi(ours.angle_rad - known.angle_rad).abs() < 1.0e-8);
    }
    for linkage in &found.linkages {
        assert!(linkage.position_error_m < 1.0e-12 && linkage.angle_error_rad < 1.0e-11);
    }
}

/// Tables 1, 3, 4 and 6 of K. Al-Widyan, J. Angeles and J. J.
/// Cervantes-Sanchez, "The Burmester problem for four-bar linkages", Trans.
/// CSME 32(2), 2008, in mm and degrees. The tolerances are what rounding the
/// printed positions does to each pair.
#[test]
fn the_published_pivots_come_out() {
    let first = millimetres([
        [0.0, 0.0, 0.0],
        [-3.1182, 0.3225, -14.523],
        [-8.6373, -0.9378, -21.870],
        [-14.5056, -2.8354, -18.945],
        [-19.4033, -5.1301, -7.097],
    ]);
    let second = millimetres([
        [0.0, 0.0, 0.0],
        [-0.4948, 0.0209, 11.0981],
        [-0.9600, -0.2280, 22.9064],
        [-1.2645, -0.6955, 34.6220],
        [-1.3178, -1.2750, 45.9544],
    ]);
    let mm = |p: [f64; 2]| p.map(|x| x * 1.0e3);
    let nearest = |found: &LinkageSynthesis, moving: [f64; 2], fixed: [f64; 2]| {
        let off =
            |p: &PivotPair| distance(mm(p.moving_m), moving).max(distance(mm(p.fixed_m), fixed));
        let pair = found
            .pivots
            .iter()
            .min_by(|a, b| off(a).total_cmp(&off(b)))
            .unwrap();
        println!("published {moving:?} {fixed:?}: {:.4} mm off", off(pair));
        off(pair)
    };
    let (one, two) = (design(&first, &WIDE), design(&second, &WIDE));
    for (found, positions) in [(&one, &first), (&two, &second)] {
        assert_eq!(found.pivots.len(), 4);
        for pair in &found.pivots {
            assert!(uneven(pair, positions) < 1.0e-9 * pair.length_m.max(1.0));
        }
    }
    assert!(nearest(&one, [-11.729, -9.350], [-20.921, -17.063]) < 0.01);
    assert!(nearest(&one, [23.799, 9.406], [12.964, 9.007]) < 0.01);
    assert!(nearest(&two, [0.50, 0.0], [0.029, -0.882]) < 0.01);
    assert!(nearest(&two, [-2.773, -3.054], [0.933, -2.126]) < 0.01);
    assert!(nearest(&two, [1.991, -7.287], [-9.654, 12.437]) < 0.5);

    // The printed second pair of the first example is no solution: it misses
    // the fourth position by 0.09 mm. The pair near it that the solver proves
    // meets all five.
    let printed = PivotPair {
        fixed_m: [-15.694e-3, 42.678e-3],
        moving_m: [9.175e-3, -1.512e-3],
        length_m: 50.7086e-3,
        proven_within_m: None,
    };
    assert!(uneven(&printed, &first) > 8.0e-5);
    assert!(nearest(&one, [7.193, 0.638], [-20.270, 54.807]) < 0.01);

    // Each example also has a slider. With the positions rounded, the pivot it
    // slides towards is hundreds of metres or several metres off, in the
    // printed direction.
    let slider = |found: &LinkageSynthesis| {
        *found
            .pivots
            .iter()
            .max_by(|a, b| a.length_m.total_cmp(&b.length_m))
            .unwrap()
    };
    let towards = |p: [f64; 2], way: [f64; 2]| (p[0] * way[0] + p[1] * way[1]) / p[0].hypot(p[1]);
    let pair = slider(&one);
    assert!(distance(mm(pair.moving_m), [8.048, -6.372]) < 0.01);
    assert!(pair.length_m > 10.0 && towards(pair.fixed_m, [-0.287, 0.957]) > 0.999);
    let pair = slider(&two);
    assert!(distance(mm(pair.fixed_m), [1.621, 0.345]) < 0.03);
    assert!(pair.length_m > 1.0 && towards(pair.moving_m, [-0.642, -0.766]) > 0.999);
}

#[test]
fn moving_one_position_by_a_millimetre_changes_the_linkage_to_suit() {
    let mut positions = [0.3, 0.8, 1.4, 2.1, 2.9].map(known);
    let before = design(&positions, &WIDE);
    positions[2].x_m += 1.0e-3;
    let after = design(&positions, &WIDE);
    assert_eq!(after.verdict, LinkageVerdict::Found);
    for linkage in &after.linkages {
        assert!(linkage.position_error_m < 1.0e-12);
    }
    // The old one misses the new position by about that much.
    let missed = uneven(&before.linkages[0].driver, &positions)
        .max(uneven(&before.linkages[0].follower, &positions));
    assert!(missed > 1.0e-4, "{missed}");
}

#[test]
fn positions_no_linkage_can_reach_are_proven_so_twice() {
    let positions = [
        [0.00, 0.00, 0.00],
        [0.53, -0.04, -0.82],
        [0.11, -0.49, -0.54],
        [0.65, -1.25, -0.56],
        [-0.45, -1.41, -1.14],
    ]
    .map(|[x_m, y_m, angle_rad]| BodyPosition {
        x_m,
        y_m,
        angle_rad,
    });
    let found = design(&positions, &WIDE);
    assert_eq!(
        found.verdict,
        LinkageVerdict::Impossible(Impossibility::TooFewPivots { exist: 0 })
    );
    assert_eq!(found.sliders, 0);
    // The other proof, piece by piece over the permitted region, agrees.
    let steps: Vec<_> = positions[1..]
        .iter()
        .map(|to| Step::<Interval>::new(&positions[0], to, 2.0))
        .collect();
    let problem = Problem {
        positions: &positions,
        limits: &WIDE,
        goal: LinkageGoal::Smallest,
        unit: 2.0,
        flat: steps.iter().map(Step::<Interval>::middle).collect(),
        steps,
    };
    assert_eq!(problem.nowhere(&mut || false), Ok(true));
}

#[test]
fn four_and_three_positions_give_linkages_no_larger_than_the_known_one() {
    let size = CRANK_M + ROCKER_M + 0.38_f64.hypot(0.12) + 0.30_f64.hypot(0.14);
    for angles in [&[0.3, 1.0, 1.9, 2.9][..], &[0.3, 1.4, 2.9][..]] {
        let positions: Vec<BodyPosition> = angles.iter().copied().map(known).collect();
        let found = design(&positions, &WIDE);
        assert_eq!(found.verdict, LinkageVerdict::Found);
        let best = &found.linkages[0];
        assert!(best.size_m < size, "{} against {size}", best.size_m);
        for linkage in &found.linkages {
            assert!(uneven(&linkage.driver, &positions) < 1.0e-9);
            assert!(uneven(&linkage.follower, &positions) < 1.0e-9);
            assert!(linkage.position_error_m < 1.0e-9 && linkage.angle_error_rad < 1.0e-8);
            assert!(linkage.min_transmission_rad >= WIDE.min_transmission_rad);
        }
        assert!(found.linkages.len() > 1, "alternatives to choose from");
        let easy = synthesize_four_bar(
            &positions,
            &WIDE,
            LinkageGoal::BestTransmission,
            &mut || false,
        )
        .unwrap();
        assert!(easy.linkages[0].min_transmission_rad > best.min_transmission_rad);
    }
}

/// A linkage for all the positions also serves for fewer of them, so leaving
/// one out never makes the best one larger. A tray lifted, moved aside and
/// turned.
#[test]
fn fewer_positions_never_need_a_larger_linkage() {
    let limits = LinkageLimits {
        fixed: Rectangle {
            x_m: [-0.3, 0.4],
            y_m: [-0.3, 0.3],
        },
        moving: Rectangle {
            x_m: [-0.15, 0.15],
            y_m: [-0.15, 0.15],
        },
        link_m: [0.04, 0.6],
        min_transmission_rad: 25.0_f64.to_radians(),
    };
    let all = [
        [0.0, 0.0, 0.0],
        [0.04, 0.08, 25.0],
        [0.09, 0.12, 50.0],
        [0.14, 0.17, 80.0],
    ]
    .map(|[x_m, y_m, degrees]: [f64; 3]| BodyPosition {
        x_m,
        y_m,
        angle_rad: degrees.to_radians(),
    });
    let best = |positions: &[BodyPosition]| design(positions, &limits).linkages[0].size_m;
    let whole = best(&all);
    for left_out in [1, 2] {
        let mut fewer = all.to_vec();
        fewer.remove(left_out);
        let size = best(&fewer);
        println!("all four: {whole:.6} m, without position {left_out}: {size:.6} m");
        assert!(size <= whole);
    }
}

/// The pieces between positions, walked in small steps instead of from the
/// extremes: the linkage closes everywhere, never comes closer to jamming than
/// said, and passes each position once.
#[test]
fn accepted_linkages_carry_the_body_all_the_way() {
    let positions = [0.3, 1.0, 1.9, 2.9].map(known);
    for linkage in design(&positions, &WIDE).linkages {
        let (from, to) = (linkage.crank_rad[0], linkage.crank_rad[3]);
        let mut least = f64::INFINITY;
        for i in 0..=2_000 {
            let crank = from + (to - from) * f64::from(i) / 2_000.0;
            let at = linkage
                .bar
                .assemble_analytic(crank, linkage.branch)
                .unwrap();
            least = least.min(at.transmission_sin.asin());
        }
        assert!(least > linkage.min_transmission_rad - 1.0e-9);
        assert!(least < linkage.min_transmission_rad + 1.0e-2);
        let sense = (to - from).signum();
        assert!(
            linkage
                .crank_rad
                .windows(2)
                .all(|w| sense * (w[1] - w[0]) > 0.0)
        );
    }
}

/// Every discarded linkage really has the fault it was discarded for.
#[test]
fn each_reason_for_discarding_holds_when_the_linkage_is_walked() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut seen = DiscardCounts::default();
    let strict = LinkageLimits {
        link_m: [0.3, 6.0],
        min_transmission_rad: 0.5,
        ..WIDE
    };
    for round in 0..300 {
        // Five positions of a crank with a random body on it, so that many of
        // the linkages stay together.
        let from = 6.0 * next();
        let mut crank = from;
        let mut positions = core::array::from_fn::<_, 5, _>(|_| {
            crank += 0.2 + 0.9 * next();
            let mut at = known(crank);
            at.x_m += 0.01 * next();
            at
        });
        if round % 3 == 0 {
            positions.swap(1, 3);
        }
        for DiscardedLinkage {
            driver,
            follower,
            why,
        } in design(&positions, &strict).discarded
        {
            seen.count(why);
            let ground = [0, 1].map(|i| follower.fixed_m[i] - driver.fixed_m[i]);
            let bar = PlanarFourBar {
                l1_ground: ground[0].hypot(ground[1]),
                l2_crank: driver.length_m,
                l3_coupler: distance(driver.moving_m, follower.moving_m),
                l4_rocker: follower.length_m,
            };
            let ground_rad = ground[1].atan2(ground[0]);
            let lean = {
                let [k1, k2] = [driver.moving_m, follower.moving_m];
                (k2[1] - k1[1]).atan2(k2[0] - k1[0])
            };
            let crank: Vec<f64> = positions
                .iter()
                .map(|p| {
                    let arm = turned(driver.moving_m, p.angle_rad);
                    let pin = [p.x_m + arm[0], p.y_m + arm[1]];
                    wrap_angle_pi(
                        (pin[1] - driver.fixed_m[1]).atan2(pin[0] - driver.fixed_m[0]) - ground_rad,
                    )
                })
                .collect();
            // The way it must be put together to be at a position.
            let way = |j: usize| {
                let off = |branch| {
                    bar.assemble_analytic(crank[j], branch).map_or(PI, |a| {
                        wrap_angle_pi(a.theta3_rad + ground_rad - lean - positions[j].angle_rad)
                            .abs()
                    })
                };
                off(BranchSign::Plus) < off(BranchSign::Minus)
            };
            match why {
                Discard::Length { length_m, .. } => assert!(length_m > 6.0 || length_m < 0.3),
                Discard::Apart { position } => {
                    assert_ne!(way(0), way(position - 1));
                    assert!((1..position - 1).all(|j| way(j) == way(0)));
                }
                Discard::Order => {
                    let turns = |sense: f64| -> f64 {
                        crank
                            .windows(2)
                            .map(|w| (sense * (w[1] - w[0])).rem_euclid(TAU))
                            .sum()
                    };
                    assert!(turns(1.0) >= TAU && turns(-1.0) >= TAU);
                }
                Discard::Jams { crank_rad, .. } => {
                    let branch = if way(0) {
                        BranchSign::Plus
                    } else {
                        BranchSign::Minus
                    };
                    let sin = bar
                        .assemble_analytic(crank_rad, branch)
                        .map_or(0.0, |a| a.transmission_sin);
                    assert!(sin < strict.min_transmission_rad.sin() + 1.0e-9, "{sin}");
                }
            }
        }
    }
    println!("{seen:?}");
    assert!(seen.length > 0 && seen.apart > 0 && seen.order > 0 && seen.jams > 0);
}

#[test]
fn a_region_that_holds_no_pivot_is_excluded_piece_by_piece() {
    let positions = [0.3, 1.0, 1.9, 2.9].map(known);
    let far = LinkageLimits {
        fixed: Rectangle {
            x_m: [2.0, 2.1],
            y_m: [2.0, 2.1],
        },
        moving: Rectangle {
            x_m: [0.0, 0.1],
            y_m: [0.0, 0.1],
        },
        ..WIDE
    };
    assert_eq!(
        design(&positions, &far).verdict,
        LinkageVerdict::Impossible(Impossibility::NowhereWithinLimits)
    );
    // Pivots the longest link cannot reach, from any point of the body.
    let beyond = LinkageLimits {
        fixed: Rectangle {
            x_m: [30.0, 40.0],
            y_m: [30.0, 40.0],
        },
        ..WIDE
    };
    assert_eq!(
        design(&positions, &beyond).verdict,
        LinkageVerdict::Impossible(Impossibility::NowhereWithinLimits)
    );
    // Five positions: both pivots exist, and lie elsewhere.
    let positions = [0.3, 0.8, 1.4, 2.1, 2.9].map(known);
    let found = design(&positions, &far);
    assert!(matches!(
        found.verdict,
        LinkageVerdict::Impossible(Impossibility::PivotsOutsideLimits {
            exist: 2..=4,
            within: 0
        })
    ));
}

/// Where the pivots exist and only the linkages fail, nothing is claimed to be
/// impossible.
#[test]
fn a_search_that_finds_nothing_does_not_claim_a_proof() {
    let positions = [0.3, 1.0, 1.9, 2.9].map(known);
    let strict = LinkageLimits {
        min_transmission_rad: 89.0_f64.to_radians(),
        ..WIDE
    };
    let found = design(&positions, &strict);
    let LinkageVerdict::NoneFound { pivots, spacing_m } = found.verdict else {
        panic!("{:?}", found.verdict);
    };
    assert!(pivots > 0 && spacing_m > 0.0 && found.discards.jams > 0);
}

/// Without turning, the positions leave no isolated pivots; a parallelogram
/// does it if they lie on a circle.
#[test]
fn a_body_that_only_shifts_along_a_circle_gets_a_parallelogram() {
    let positions = [0.2, 0.5, 0.9, 1.4, 1.8].map(|a: f64| BodyPosition {
        x_m: 0.3 * a.cos(),
        y_m: 0.3 * a.sin(),
        angle_rad: 0.0,
    });
    let found = design(&positions, &WIDE);
    assert_eq!(found.verdict, LinkageVerdict::Found);
    let bar = found.linkages[0].bar;
    assert!((bar.l2_crank - 0.3).abs() < 1.0e-9 && (bar.l4_rocker - 0.3).abs() < 1.0e-9);
    assert!((bar.l1_ground - bar.l3_coupler).abs() < 1.0e-9);
}

/// G3: where the ground's frame is does not matter, nor how long a metre is.
#[test]
fn the_same_task_elsewhere_and_larger_has_the_same_linkages() {
    let positions = [0.3, 0.8, 1.4, 2.1, 2.9].map(known);
    let (turn, shift, scale) = (0.7, [0.4, -0.9], 4.0);
    let moved = positions.map(|p| {
        let q = turned([scale * p.x_m, scale * p.y_m], turn);
        BodyPosition {
            x_m: q[0] + shift[0],
            y_m: q[1] + shift[1],
            angle_rad: p.angle_rad + turn,
        }
    });
    let open = LinkageLimits {
        fixed: Rectangle {
            x_m: [-50.0, 50.0],
            y_m: [-50.0, 50.0],
        },
        moving: Rectangle {
            x_m: [-50.0, 50.0],
            y_m: [-50.0, 50.0],
        },
        link_m: [1.0e-3, 100.0],
        ..WIDE
    };
    let (here, there) = (design(&positions, &open), design(&moved, &open));
    assert_eq!(here.pivots.len(), there.pivots.len());
    assert_eq!(here.linkages.len(), there.linkages.len());
    for (a, b) in here.linkages.iter().zip(&there.linkages) {
        assert!((scale * a.size_m - b.size_m).abs() < 1.0e-7 * b.size_m);
        assert!((a.min_transmission_rad - b.min_transmission_rad).abs() < 1.0e-7);
    }
}

#[test]
fn tasks_that_make_no_sense_are_refused() {
    let refused = |positions: &[BodyPosition], limits: &LinkageLimits| {
        synthesize_four_bar(positions, limits, LinkageGoal::Smallest, &mut || false).unwrap_err()
    };
    let three = [0.3, 1.4, 2.9].map(known);
    for (positions, limits) in [
        (&three[..2], WIDE),
        (&[0.3, 0.6, 0.9, 1.2, 1.5, 1.8].map(known)[..], WIDE),
        (&[three[0], three[1], three[0]][..], WIDE),
        (
            &[0.0, 0.5, 1.0].map(|angle_rad| BodyPosition {
                x_m: 0.2,
                y_m: 0.1,
                angle_rad,
            })[..],
            WIDE,
        ),
        (
            &[
                three[0],
                three[1],
                BodyPosition {
                    x_m: f64::NAN,
                    ..three[2]
                },
            ][..],
            WIDE,
        ),
        (
            &three[..],
            LinkageLimits {
                link_m: [0.5, 0.1],
                ..WIDE
            },
        ),
        (
            &three[..],
            LinkageLimits {
                min_transmission_rad: 0.0,
                ..WIDE
            },
        ),
        (
            &three[..],
            LinkageLimits {
                fixed: Rectangle {
                    x_m: [1.0, 1.0],
                    y_m: [0.0, 1.0],
                },
                ..WIDE
            },
        ),
    ] {
        assert!(matches!(
            refused(positions, &limits),
            KinematicsError::InvalidInput(_)
        ));
    }
    let mut polls = 0;
    assert_eq!(
        synthesize_four_bar(&three, &WIDE, LinkageGoal::Smallest, &mut || {
            polls += 1;
            polls > 5
        }),
        Err(KinematicsError::Cancelled)
    );
}
