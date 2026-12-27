//! What the numbers of each result are: the order they come in, their names and units, and the pictures that suit them.
//!
//! The app reads this table as `ios/Sources/ResultLayouts.json`, takes a result apart with it and draws the named
//! columns. The tests hold the file equal to this table and take every kernel's real result apart with it, to the last
//! number, so a kernel cannot change its layout unnoticed.

use std::fmt::Write as _;

/// A column or a single number. `unit` is empty for a dimensionless one, `yes/no` for a flag, and `evidence` for a
/// rank of 0 estimated, 1 validated or 2 verified.
#[derive(Clone, Copy)]
pub struct Field {
    pub key: &'static str,
    pub name: &'static str,
    pub unit: &'static str,
}

/// How many there are of something.
#[derive(Clone, Copy)]
pub enum Count {
    Is(usize),
    /// As many as an earlier [`Part::Value`] says, or the packet's own `width`, `height` or `frames`.
    Of(&'static str),
    /// As many as the numbers that are left make.
    Rest,
}

/// A column that is not in the result because it is evenly spaced.
#[derive(Clone, Copy)]
pub enum Spacing {
    /// From the first row's value to the last row's.
    Across(f64, f64),
    /// The first row's value and what each further row adds.
    From(f64, f64),
}

#[derive(Clone, Copy)]
pub enum Part {
    Value(Field),
    /// Row after row, each with these columns.
    Rows {
        key: &'static str,
        name: &'static str,
        rows: Count,
        along: Option<(Field, Spacing)>,
        columns: &'static [Field],
    },
    /// Column after column; the whole list comes `sets` times.
    Columns {
        key: &'static str,
        name: &'static str,
        rows: Count,
        sets: Count,
        along: Option<(Field, Spacing)>,
        columns: &'static [Field],
    },
    /// Row after row of pixels, x fastest, one frame after another.
    Image {
        field: Field,
        width: Count,
        height: Count,
        frames: Count,
        /// What one frame is: `frame` in time or `slice` in space.
        frame: &'static str,
        /// The first row is the lowest, as in a drawing with y pointing up.
        up: bool,
        /// A value that is not a measurement, and what it says.
        hole: Option<(f64, &'static str)>,
    },
}

#[derive(Clone, Copy)]
pub enum Marks {
    Line,
    Dots,
    Bars,
}

/// One thing drawn on a plane with equal scales. Columns are named `table.column`; `table.column*` is every set of it.
#[derive(Clone, Copy)]
pub enum Layer {
    Dots {
        x: &'static str,
        y: &'static str,
        colour: Option<&'static str>,
    },
    Path {
        x: &'static str,
        y: &'static str,
        closed: bool,
    },
    Arrows {
        x: &'static str,
        y: &'static str,
        to_x: &'static str,
        to_y: &'static str,
    },
    /// Squares by their centre and side, coloured by class.
    Squares {
        x: &'static str,
        y: &'static str,
        side: &'static str,
        class: &'static str,
        classes: &'static [&'static str],
    },
    /// Bars between numbered nodes, as thick as their size, with an optional critical-path bar list highlighted.
    Links {
        from: &'static str,
        to: &'static str,
        size: &'static str,
        x: &'static str,
        y: &'static str,
        highlight: Option<&'static str>,
    },
}

#[derive(Clone, Copy)]
pub enum Picture {
    Curve {
        title: &'static str,
        log_x: bool,
        log_y: bool,
        /// x, y and how to draw them.
        series: &'static [(&'static str, &'static str, Marks)],
        /// A variance around the first series, drawn as two standard deviations either side.
        variance: Option<&'static str>,
        /// Optional explicit lower/upper enclosure columns around the first series.
        low: Option<&'static str>,
        high: Option<&'static str>,
    },
    Image {
        title: &'static str,
        image: &'static str,
    },
    Plane {
        title: &'static str,
        layers: &'static [Layer],
    },
    /// The marching-tetrahedra surface of `triangles`.
    Surface { title: &'static str },
    /// Campaign schedule / decision tree drawn from decoded study latencies, slacks, and critical path.
    Schedule { title: &'static str },
    /// Operating-point CFD credibility map drawn from decoded `(Re, ny)` errors and flags.
    Map { title: &'static str },
}

pub struct Layout {
    pub parts: &'static [Part],
    pub pictures: &'static [Picture],
}

use Count::{Is, Of, Rest};
use Marks::{Bars, Dots, Line};
use Spacing::{Across, From};

const fn f(key: &'static str, name: &'static str, unit: &'static str) -> Field {
    Field { key, name, unit }
}
const fn v(key: &'static str, name: &'static str, unit: &'static str) -> Part {
    Part::Value(f(key, name, unit))
}
const fn rows(
    key: &'static str,
    name: &'static str,
    rows: Count,
    along: Option<(Field, Spacing)>,
    columns: &'static [Field],
) -> Part {
    Part::Rows {
        key,
        name,
        rows,
        along,
        columns,
    }
}
const fn cols(
    key: &'static str,
    name: &'static str,
    rows: Count,
    along: Option<(Field, Spacing)>,
    columns: &'static [Field],
) -> Part {
    Part::Columns {
        key,
        name,
        rows,
        sets: Is(1),
        along,
        columns,
    }
}
const fn film(key: &'static str, name: &'static str, unit: &'static str, up: bool) -> Part {
    Part::Image {
        field: f(key, name, unit),
        width: Of("width"),
        height: Of("height"),
        frames: Of("frames"),
        frame: "frame",
        up,
        hole: None,
    }
}
const fn still(
    key: &'static str,
    name: &'static str,
    width: Count,
    height: Count,
    up: bool,
    hole: Option<(f64, &'static str)>,
) -> Part {
    Part::Image {
        field: f(key, name, ""),
        width,
        height,
        frames: Is(1),
        frame: "frame",
        up,
        hole,
    }
}
const fn curve(
    title: &'static str,
    series: &'static [(&'static str, &'static str, Marks)],
) -> Picture {
    Picture::Curve {
        title,
        log_x: false,
        log_y: false,
        series,
        variance: None,
        low: None,
        high: None,
    }
}
const fn log_curve(
    title: &'static str,
    log_x: bool,
    series: &'static [(&'static str, &'static str, Marks)],
) -> Picture {
    Picture::Curve {
        title,
        log_x,
        log_y: true,
        series,
        variance: None,
        low: None,
        high: None,
    }
}
const fn image(title: &'static str, image: &'static str) -> Picture {
    Picture::Image { title, image }
}
const fn plane(title: &'static str, layers: &'static [Layer]) -> Picture {
    Picture::Plane { title, layers }
}
const fn index(name: &'static str) -> Option<(Field, Spacing)> {
    Some((f("n", name, ""), From(0.0, 1.0)))
}
const fn number(name: &'static str) -> Option<(Field, Spacing)> {
    Some((f("n", name, ""), From(1.0, 1.0)))
}

/// Seconds between two samples of the reed.
const REED_STEP_S: f64 = 1.0 / fs_wasm::INSTRUMENT_REED_SAMPLE_RATE_HZ as f64;

/// By catalog number.
#[rustfmt::skip]
pub static LAYOUTS: &[Layout] = &[
    // 0 heat
    Layout { parts: &[film("t", "Temperature", "", false)], pictures: &[image("Temperature", "t")] },
    // 1 Orr-Sommerfeld
    Layout {
        parts: &[rows("growth", "Growth", Rest, Some((f("re", "Reynolds number", ""), Across(4000.0, 8000.0))), &[f("rate", "Largest growth rate", "")])],
        pictures: &[curve("Growth rate of the least stable wave: it grows above zero", &[("growth.re", "growth.rate", Line)])],
    },
    // 2 Chebyshev fit
    Layout {
        parts: &[rows("fit", "Fit", Rest, Some((f("x", "x", ""), Across(-1.0, 1.0))), &[f("f", "Function", ""), f("p", "Chebyshev fit", ""), f("dp", "Derivative of the fit", "")])],
        pictures: &[
            curve("The function and its fit", &[("fit.x", "fit.f", Line), ("fit.x", "fit.p", Dots)]),
            curve("The derivative of the fit", &[("fit.x", "fit.dp", Line)]),
        ],
    },
    // 3 Taylor enclosure of exp(sin x)
    Layout {
        parts: &[
            rows("bound", "Width of the proven remainder", Is(12), number("Order"), &[f("width", "Proven remainder width", "")]),
            v("lower", "The function is never below", ""),
            v("upper", "The function is never above", ""),
        ],
        pictures: &[log_curve("The proven error shrinks with the order", false, &[("bound.n", "bound.width", Dots)])],
    },
    // 4 automatic differentiation
    Layout {
        parts: &[rows("d", "Function and derivatives", Rest, None, &[f("x", "x", ""), f("f", "f = sin 3x exp(-x²/4)", ""), f("f1", "f′", ""), f("f2", "f″", "")])],
        pictures: &[curve("A function with its first two derivatives", &[("d.x", "d.f", Line), ("d.x", "d.f1", Line), ("d.x", "d.f2", Line)])],
    },
    // 5 randomized SVD
    Layout {
        parts: &[
            cols("s", "Singular values", Is(8), number("Number"), &[f("full", "Full solve", ""), f("sketch", "Randomized", "")]),
            v("error", "Relative error of the rank-8 matrix", ""),
        ],
        pictures: &[log_curve("Singular values, largest first", false, &[("s.n", "s.full", Line), ("s.n", "s.sketch", Dots)])],
    },
    // 6 FFT power spectrum
    Layout {
        parts: &[rows("s", "Spectrum", Rest, Some((f("k", "Cycles in the window", ""), From(0.0, 1.0))), &[f("power", "Power", "")])],
        pictures: &[log_curve("Three tones above the noise", false, &[("s.k", "s.power", Line)])],
    },
    // 7 Laplacian modes
    Layout {
        parts: &[
            rows("e", "Eigenvalues", Is(5), number("Mode"), &[f("value", "Eigenvalue", "")]),
            Part::Columns { key: "m", name: "Modes", rows: Is(36), sets: Is(5), along: number("Node"), columns: &[f("shape", "Mode", "")] },
        ],
        pictures: &[curve("The five lowest standing waves", &[("m.n", "m.shape*", Line)])],
    },
    // 8 QMC against Monte Carlo
    Layout {
        parts: &[rows("e", "Error of an estimate of π", Rest, None, &[f("n", "Samples", ""), f("mc", "Monte Carlo", ""), f("qmc", "Scrambled Sobol", "")])],
        pictures: &[log_curve("Error of an estimate of π", true, &[("e.n", "e.mc", Line), ("e.n", "e.qmc", Line)])],
    },
    // 9 robust hull
    Layout {
        parts: &[
            v("points", "Points", ""),
            rows("p", "Points", Of("points"), None, &[f("x", "x", ""), f("y", "y", "")]),
            v("corners", "Corners of the hull", ""),
            rows("h", "Hull", Of("corners"), None, &[f("x", "x", ""), f("y", "y", "")]),
        ],
        pictures: &[plane("The hull of a lattice, with exact turns", &[Layer::Dots { x: "p.x", y: "p.y", colour: None }, Layer::Path { x: "h.x", y: "h.y", closed: true }])],
    },
    // 10 topology forge
    Layout { parts: &[film("density", "Material density", "", false)], pictures: &[image("Material density: clamped left, loaded right", "density")] },
    // 11 signed-distance volume
    Layout {
        parts: &[Part::Image { field: f("d", "Signed distance", ""), width: Of("width"), height: Of("height"), frames: Of("frames"), frame: "slice", up: true, hole: None }],
        pictures: &[image("Distance to the surface, negative inside", "d")],
    },
    // 12 marching tetrahedra
    Layout {
        parts: &[
            v("triangles", "Triangles", ""),
            rows(
                "t",
                "Triangles",
                Of("triangles"),
                None,
                &[
                    f("x0", "x of corner 1", ""), f("y0", "y of corner 1", ""), f("z0", "z of corner 1", ""),
                    f("x1", "x of corner 2", ""), f("y1", "y of corner 2", ""), f("z1", "z of corner 2", ""),
                    f("x2", "x of corner 3", ""), f("y2", "y of corner 3", ""), f("z2", "z of corner 3", ""),
                    f("nx0", "x of normal 1", ""), f("ny0", "y of normal 1", ""), f("nz0", "z of normal 1", ""),
                    f("nx1", "x of normal 2", ""), f("ny1", "y of normal 2", ""), f("nz1", "z of normal 2", ""),
                    f("nx2", "x of normal 3", ""), f("ny2", "y of normal 3", ""), f("nz2", "z of normal 3", ""),
                ],
            ),
        ],
        pictures: &[Picture::Surface { title: "The surface where the field is zero" }],
    },
    // 13 Lorenz
    Layout {
        parts: &[rows("p", "Path", Rest, Some((f("t", "Time", ""), From(0.0, 0.006))), &[f("x", "x", ""), f("y", "y", ""), f("z", "z", "")])],
        pictures: &[plane("The path seen along y", &[Layer::Path { x: "p.x", y: "p.z", closed: false }]), curve("x over time", &[("p.t", "p.x", Line)])],
    },
    // 14 spectral wave
    Layout { parts: &[film("h", "Height", "", false)], pictures: &[image("Height of the wave", "h")] },
    // 15 smoke: the first row is the floor
    Layout { parts: &[film("s", "Smoke density", "", true)], pictures: &[image("Smoke density", "s")] },
    // 16 Gray-Scott
    Layout { parts: &[film("v", "Concentration of v", "", false)], pictures: &[image("Concentration of the second chemical", "v")] },
    // 17 certified Mandelbrot
    Layout {
        parts: &[still("e", "Escape iteration", Of("width"), Of("height"), false, Some((0.0, "not proven outside")))],
        pictures: &[image("Iterations until escape is proven", "e")],
    },
    // 18 screw motor: 80 positions of a ring of 28 points
    Layout {
        parts: &[rows("p", "Points", Rest, None, &[f("x", "x", ""), f("y", "y", ""), f("z", "z", "")])],
        pictures: &[plane("80 positions of a ring, seen along y", &[Layer::Dots { x: "p.x", y: "p.z", colour: Some("p.y") }])],
    },
    // 19 symplectic against Euler
    Layout {
        parts: &[
            v("steps", "Steps", ""),
            rows("v", "Orbit, Verlet", Of("steps"), None, &[f("x", "x", ""), f("y", "y", "")]),
            rows("e", "Orbit, Euler", Of("steps"), None, &[f("x", "x", ""), f("y", "y", "")]),
            cols("h", "Energy", Of("steps"), Some((f("t", "Time", ""), From(0.0, 0.015))), &[f("v", "Verlet", ""), f("e", "Euler", "")]),
        ],
        pictures: &[
            curve("Energy of the same orbit under two integrators", &[("h.t", "h.v", Line), ("h.t", "h.e", Line)]),
            plane("The two orbits: Verlet closes, Euler spirals out", &[Layer::Path { x: "v.x", y: "v.y", closed: false }, Layer::Path { x: "e.x", y: "e.y", closed: false }]),
        ],
    },
    // 20 Hodge decomposition
    Layout {
        parts: &[
            v("shape", "Shape (0 disk, 1 ring, 2 two holes)", ""),
            v("b0", "Pieces", ""), v("b1", "Holes", ""), v("b2", "Cavities", ""), v("b3", "Fourth Betti number", ""),
            v("r01", "Overlap of gradient and curl parts", ""), v("r02", "Overlap of gradient and harmonic parts", ""), v("r12", "Overlap of curl and harmonic parts", ""),
            v("e0", "Energy of the gradient part", ""), v("e1", "Energy of the curl part", ""), v("e2", "Energy of the harmonic part", ""),
            v("edges", "Edges", ""),
            rows("e", "Edges", Of("edges"), None, &[
                f("x", "x of the middle", ""), f("y", "y of the middle", ""), f("z", "z of the middle", ""),
                f("exact", "Gradient part", ""), f("coexact", "Curl part", ""), f("harmonic", "Harmonic part", ""),
            ]),
        ],
        pictures: &[
            plane("Circulation along each edge: harmonic part", &[Layer::Dots { x: "e.x", y: "e.y", colour: Some("e.harmonic") }]),
            plane("Circulation along each edge: gradient part", &[Layer::Dots { x: "e.x", y: "e.y", colour: Some("e.exact") }]),
            plane("Circulation along each edge: curl part", &[Layer::Dots { x: "e.x", y: "e.y", colour: Some("e.coexact") }]),
        ],
    },
    // 21 lid-driven cavity: the first row is the floor, the lid is at the top
    Layout { parts: &[film("u", "Speed over the lid's", "", true)], pictures: &[image("Speed under a moving lid", "u")] },
    // 22 Gaussian process
    Layout {
        parts: &[
            v("train", "Known points", ""),
            rows("k", "Known points", Of("train"), None, &[f("x", "x", ""), f("y", "Known point", "")]),
            v("dense", "Points of the curve", ""),
            rows("g", "Prediction", Of("dense"), None, &[f("x", "x", ""), f("mean", "Mean", ""), f("var", "Variance", ""), f("ei", "Expected improvement", "")]),
            v("next", "Where to look next", ""),
            v("gain", "Expected improvement there", ""),
        ],
        pictures: &[
            Picture::Curve { title: "The prediction, two standard deviations either side", log_x: false, log_y: false, series: &[("g.x", "g.mean", Line), ("k.x", "k.y", Dots)], variance: Some("g.var"), low: None, high: None },
            curve("What another point would be worth", &[("g.x", "g.ei", Line)]),
        ],
    },
    // 23 CMA-ES
    Layout {
        parts: &[
            v("generations", "Generations", ""),
            rows("g", "Search", Of("generations"), None, &[f("n", "Generation", ""), f("best", "Best value", ""), f("x", "x of the best", ""), f("y", "y of the best", ""), f("sigma", "Step size", "")]),
            rows("m", "The four minima", Is(4), None, &[f("x", "x", ""), f("y", "y", "")]),
        ],
        pictures: &[
            plane("The best point so far, and the four minima", &[Layer::Path { x: "g.x", y: "g.y", closed: false }, Layer::Dots { x: "m.x", y: "m.y", colour: None }]),
            log_curve("Best value and step size", false, &[("g.n", "g.best", Line), ("g.n", "g.sigma", Line)]),
        ],
    },
    // 24 optimal transport
    Layout {
        parts: &[
            v("bins", "Bins", ""),
            v("residual", "Largest error of the marginals", ""),
            cols("m", "Marginals", Of("bins"), None, &[f("x", "Place", ""), f("a", "Mass at the start", ""), f("b", "Mass at the end", "")]),
            still("plan", "Mass moved (start up, end across)", Of("bins"), Of("bins"), true, None),
            v("cost", "Cost of the transport", ""),
        ],
        pictures: &[image("How much goes from where to where", "plan"), curve("Mass before and after", &[("m.x", "m.a", Line), ("m.x", "m.b", Line)])],
    },
    // 25 cyclic symmetry
    Layout {
        parts: &[
            v("sectors", "Sectors", ""),
            cols("s", "Around the ring", Of("sectors"), index("Sector"), &[f("row", "First row of the stiffness", ""), f("load", "Load", ""), f("x", "Displacement", "")]),
            cols("h", "Harmonics", Of("sectors"), index("Harmonic"), &[f("size", "Size", "")]),
        ],
        pictures: &[curve("Displacement around the ring", &[("s.n", "s.x", Bars)]), curve("The same response by harmonic", &[("h.n", "h.size", Bars)])],
    },
    // 26 Krylov convergence
    Layout {
        parts: &[
            v("size", "Unknowns", ""),
            v("n1", "Steps of CG", ""),
            rows("cg", "CG", Of("n1"), number("Step"), &[f("r", "CG", "")]),
            v("n2", "Steps of MINRES", ""),
            rows("minres", "MINRES", Of("n2"), number("Step"), &[f("r", "MINRES", "")]),
            v("n3", "Restarts of GMRES", ""),
            rows("gmres", "GMRES", Of("n3"), number("Restart"), &[f("r", "GMRES", "")]),
        ],
        pictures: &[
            log_curve("Residual over the load", false, &[("cg.n", "cg.r", Line), ("minres.n", "minres.r", Line)]),
            log_curve("Residual over the load at each restart of 30 steps", false, &[("gmres.n", "gmres.r", Dots)]),
        ],
    },
    // 27 CutFEM quadtree
    Layout {
        parts: &[
            v("leaves", "Cells", ""),
            rows("c", "Cells", Of("leaves"), None, &[f("x", "x of the centre", ""), f("y", "y of the centre", ""), f("side", "Side", ""), f("class", "Class (0 outside, 1 inside, 2 cut)", "")]),
            v("edge", "Points on the boundary", ""),
            rows("b", "Boundary", Of("edge"), None, &[f("x", "x", ""), f("y", "y", ""), f("nx", "x of the normal", ""), f("ny", "y of the normal", "")]),
            v("bulk", "Points inside", ""),
            rows("q", "Integration points", Of("bulk"), None, &[f("x", "x", ""), f("y", "y", ""), f("w", "Weight", "")]),
        ],
        pictures: &[plane("Cells refined toward a circle", &[
            Layer::Squares { x: "c.x", y: "c.y", side: "c.side", class: "c.class", classes: &["outside", "inside", "cut"] },
            Layer::Dots { x: "b.x", y: "b.y", colour: None },
        ])],
    },
    // 28 free-form deformation
    Layout {
        parts: &[
            v("samples", "Points", ""),
            rows("p", "Points", Of("samples"), None, &[f("x", "x before", ""), f("y", "y before", ""), f("u", "x after", ""), f("w", "y after", "")]),
            v("nodes", "Control points", ""),
            rows("c", "Control points", Of("nodes"), None, &[f("x", "x before", ""), f("y", "y before", ""), f("u", "x after", ""), f("w", "y after", "")]),
            v("folded", "The map folds over", "yes/no"),
            v("jacobian", "Smallest local change of area", ""),
        ],
        pictures: &[plane("Where each point goes", &[
            Layer::Arrows { x: "p.x", y: "p.y", to_x: "p.u", to_y: "p.w" },
            Layer::Dots { x: "c.u", y: "c.w", colour: None },
        ])],
    },
    // 29 Betti shapes
    Layout {
        parts: &[
            v("b0", "Pieces", ""), v("b1", "Holes", ""), v("b2", "Cavities", ""), v("b3", "Fourth Betti number", ""),
            v("edges", "Edges", ""),
            rows("e", "Edges", Of("edges"), None, &[f("x", "x of the middle", ""), f("y", "y of the middle", ""), f("z", "z of the middle", "")]),
            v("loops", "Independent loops", ""),
            Part::Columns { key: "h", name: "Loops", rows: Of("edges"), sets: Of("loops"), along: None, columns: &[f("flow", "Loop", "")] },
        ],
        pictures: &[plane("A flow that only a hole allows, first loop", &[Layer::Dots { x: "e.x", y: "e.y", colour: Some("h.flow") }])],
    },
    // 30 ProofRobust
    Layout {
        parts: &[
            v("families", "Designs", ""), v("proven", "Optima proven", ""), v("reorders", "Tolerances change the winner", "yes/no"), v("rank", "Evidence for the winner", "evidence"),
            v("nominal", "Winner without tolerances", ""), v("robust", "Winner with tolerances", ""),
            rows("d", "Designs", Of("families"), index("Design"), &[
                f("x", "Best setting", ""), f("cost", "Cost without tolerances", ""), f("tail", "Cost in the worst cases", ""), f("ok", "Optimum proven", "yes/no"),
                f("lo", "Optimum at least", ""), f("hi", "Optimum at most", ""),
            ]),
        ],
        pictures: &[
            Picture::Curve {
                title: "Nominal cost (with proven optimum bounds) vs worst-case cost",
                log_x: false,
                log_y: false,
                series: &[("d.n", "d.cost", Bars), ("d.n", "d.tail", Bars)],
                variance: None,
                low: Some("d.lo"),
                high: Some("d.hi"),
            },
            curve("Nominal cost against worst-case cost", &[("d.cost", "d.tail", Dots)]),
        ],
    },
    // 31 MetamatCert
    Layout {
        parts: &[
            v("points", "Porosities", ""), v("solid", "Stiffness of the solid", ""), v("stable", "Every point stable", "yes/no"), v("admissible", "Every point within the Voigt bound", "yes/no"),
            v("monotone", "Stiffness falls with porosity", "yes/no"), v("best", "The solid is stiffest for its weight", "yes/no"), v("verified", "Verified", "yes/no"),
            rows("p", "Porosities", Of("points"), None, &[
                f("r", "Radius of the hole", ""), f("rho", "Density", ""), f("c", "Stiffness", ""), f("s", "Stiffness over density", ""), f("ok", "Stable", "yes/no"), f("in", "Within the bound", "yes/no"),
            ]),
        ],
        pictures: &[
            curve("Stiffness–density frontier", &[("p.rho", "p.c", Line)]),
            curve("Specific stiffness against hole radius", &[("p.r", "p.s", Line)]),
        ],
    },
    // 32 FlutterCert
    Layout {
        parts: &[
            v("samples", "Samples", ""), v("lyapunov", "Proven stable up to μ", ""), v("eigen", "Stable by its eigenvalues up to μ", ""), v("agree", "The two agree", "yes/no"),
            v("naive", "Plain staggering converges up to μ", ""), v("aitken", "Aitken staggering converges up to μ", ""), v("beats", "Aitken reaches further", "yes/no"),
            v("witness", "μ where only Aitken works", ""), v("rate", "Decay rate enclosed there", "yes/no"),
            rows("s", "Samples", Of("samples"), None, &[
                f("mu", "Added mass μ", ""), f("ok", "Proven stable", "yes/no"), f("rate", "Growth rate", ""), f("naive", "Plain staggering converges", "yes/no"), f("aitken", "Aitken converges", "yes/no"),
            ]),
        ],
        pictures: &[
            curve("Growth rate across added mass μ: it flutters above zero", &[("s.mu", "s.rate", Line)]),
            curve("Stability proof and solver convergence across μ", &[("s.mu", "s.ok", Line), ("s.mu", "s.naive", Dots), ("s.mu", "s.aitken", Dots)]),
        ],
    },
    // 33 schedule
    Layout {
        parts: &[
            v("makespan", "Length of the campaign", ""), v("lo", "At least", ""), v("hi", "At most", ""), v("studies", "Studies", ""), v("steps", "Studies on the critical path", ""), v("bottleneck", "Bottleneck", ""),
            v("evpi", "Worth of perfect information", ""), v("flip", "Chance that the ranking flips", ""), v("stop", "Stop now", "yes/no"), v("leader", "Leading design", ""),
            v("code", "Advice (0 act, 1 stop, 2 widen the menu)", ""), v("value", "Worth over cost of the advised study", ""),
            cols("s", "Studies", Of("studies"), index("Study"), &[f("latency", "Length", ""), f("slack", "Slack", "")]),
            rows("p", "Critical path", Of("steps"), number("Step"), &[f("study", "Study", "")]),
        ],
        pictures: &[
            Picture::Schedule { title: "Campaign schedule, critical path, and EVPI decision" },
            curve("Length of each study, and how much it may slip", &[("s.n", "s.latency", Bars), ("s.n", "s.slack", Bars)]),
        ],
    },
    // 34 TrussPath
    Layout {
        parts: &[
            v("members", "Possible bars", ""), v("active", "Bars used", ""), v("volume", "Volume", ""), v("gap", "Relative gap", ""), v("balance", "Error of equilibrium", ""), v("iterations", "Iterations", ""),
            v("converged", "Converged", "yes/no"), v("steps", "Bars on the critical path", ""), v("path_volume", "Volume of the critical path", ""), v("bottleneck", "Bottleneck bar", ""),
            v("nodes", "Nodes", ""), v("load", "Loaded node", ""),
            rows("n", "Nodes", Of("nodes"), index("Node"), &[f("x", "x", ""), f("y", "y", "")]),
            rows("b", "Bars", Of("members"), index("Bar"), &[f("from", "From node", ""), f("to", "To node", ""), f("force", "Force", ""), f("volume", "Volume", ""), f("on", "Used", "yes/no")]),
            rows("p", "Critical path", Of("steps"), number("Step"), &[f("bar", "Bar", "")]),
            v("path_rank", "Evidence for the path", "evidence"), v("path_ok", "Path verified", "yes/no"), v("path_lo", "Path at least", ""), v("path_hi", "Path at most", ""),
            v("golden_lo", "Drift check, low word", ""), v("golden_hi", "Drift check, high word", ""),
            v("rank", "Evidence for the optimum", "evidence"), v("ok", "Optimum verified", "yes/no"), v("lo", "Optimum at least", ""), v("hi", "Optimum at most", ""),
        ],
        pictures: &[
            plane("Bars by member force, critical load path highlighted", &[Layer::Links { from: "b.from", to: "b.to", size: "b.force", x: "n.x", y: "n.y", highlight: Some("p.bar") }]),
            plane("Material volume along the structure", &[Layer::Links { from: "b.from", to: "b.to", size: "b.volume", x: "n.x", y: "n.y", highlight: Some("p.bar") }]),
        ],
    },
    // 35 SensorForge
    Layout {
        parts: &[
            v("candidates", "Designs", ""), v("sensors", "Sensors placed", ""), v("before", "Variance before", ""), v("after", "Variance after", ""), v("less", "Variance removed", ""),
            v("evpi0", "Worth of perfect information before", ""), v("evpi1", "Worth of perfect information after", ""), v("robust", "The decision is settled", "yes/no"), v("chosen", "Chosen design", ""), v("trace", "Steps", ""),
            rows("e", "Worth of perfect information", Of("trace"), index("Sensors placed"), &[f("evpi", "Worth of perfect information", "")]),
            rows("s", "Placed", Of("sensors"), number("Sensor"), &[f("on", "On design", "")]),
            rows("c", "Designs", Of("candidates"), index("Design"), &[f("mean", "Mean", ""), f("var", "Variance", "")]),
            rows("t", "Tolerances", Of("candidates"), index("Design"), &[f("tol", "Tolerance", "")]),
        ],
        pictures: &[
            Picture::Curve { title: "Candidate designs: posterior mean with 2σ uncertainty", log_x: false, log_y: false, series: &[("c.n", "c.mean", Dots)], variance: Some("c.var"), low: None, high: None },
            log_curve("What more knowledge would be worth", false, &[("e.n", "e.evpi", Dots)]),
            curve("Which design each sensor measured", &[("s.n", "s.on", Bars)]),
        ],
    },
    // 36 NeuroShape
    Layout {
        parts: &[
            v("grid", "Grid", ""), v("lo", "Window from", ""), v("hi", "Window to", ""), v("lipschitz", "Lipschitz bound", ""), v("origin", "Value at the middle", ""), v("step", "Proven safe step", ""),
            v("near", "Nearest surface", ""), v("far", "Farthest surface", ""), v("in_lo", "Middle box at least", ""), v("in_hi", "Middle box at most", ""), v("inside", "Middle box proven inside", "yes/no"),
            v("strips", "Boundary strips proven outside", ""), v("of", "Boundary strips", ""), v("frame", "Whole frame proven outside", "yes/no"), v("hessian", "Curves up at the middle", "yes/no"),
            v("crossings", "Surface crossings", ""), v("component", "An enclosed piece is proven", "yes/no"), v("count", "Pieces (-1 unknown)", ""), v("ring", "Half-width of the frame", ""), v("inner", "Half-width of the middle box", ""),
            v("status", "Evidence of a piece (1 proven)", ""), v("least", "Pieces at least", ""), v("schema", "Layout version", ""), v("margin", "Proven margin at the middle", ""), v("step_status", "Safe step (1 proven)", ""),
            v("schema2", "Evidence version", ""), v("local", "Surface search (1 done)", ""), v("stage", "Stage that failed", ""), v("schema3", "Search version", ""),
            rows("diagnostic", "Diagnostic words of the surface search", Is(23), None, &[f("word", "Word", "")]),
            still("d", "Field, negative inside", Of("grid"), Of("grid"), true, None),
        ],
        pictures: &[image("The neural field, negative inside", "d")],
    },
    // 37 GrammarForge
    Layout {
        parts: &[
            v("r_bins", "Bins of material", ""), v("d_bins", "Bins of separation", ""), v("elites", "Shapes kept", ""), v("capacity", "Places", ""), v("coverage", "Share of places filled", ""), v("qd", "Total quality", ""),
            v("best", "Smallest mismatch", ""), v("r1", "Best shape, first radius", ""), v("r2", "Best shape, second radius", ""), v("sep", "Best shape, separation", ""), v("off", "Best shape, offset", ""),
            v("before", "Program size before", ""), v("after", "Program size after", ""), v("simplified", "Programs simplified", ""), v("error", "Largest proven error", ""), v("sound", "Every simplification holds", "yes/no"),
            v("fab", "Can be made", ""), v("verified", "Verified", "yes/no"), v("grid", "Grid of the picture", ""), v("lo", "Picture from", ""), v("hi", "Picture to", ""),
            v("threshold", "Radius dropped below", ""), v("checked", "Largest checked error", ""), v("status", "Check status", ""), v("n1", "Checks", ""), v("n2", "Refused simplifications", ""),
            v("n3", "Certificates not finite", ""), v("n4", "Certificates negative", ""), v("n5", "Refused comparisons", ""), v("n6", "Empty shapes agreed", ""), v("n7", "Checks over their bound", ""), v("n8", "Threshold mismatches", ""),
            still("niches", "Quality (material up, separation across)", Of("d_bins"), Of("r_bins"), true, Some((-1.0, "empty"))),
            still("d", "Distance to the best shape, negative inside", Of("grid"), Of("grid"), true, None),
        ],
        pictures: &[image("The best shape", "d"), image("Quality by material and separation", "niches")],
    },
    // 38 Anytime BO
    Layout {
        parts: &[
            v("run", "Iterations run", ""), v("ville", "Evidence needed to stop", ""), v("early", "Stopped early", "yes/no"), v("best_x", "Best x", ""), v("best", "Best value", ""), v("evaluations", "Evaluations", ""),
            v("centre", "Best value, centre of the interval", ""), v("radius", "Best value, half-width of the interval", ""),
            v("first", "Starting points", ""),
            rows("i", "Starting points", Of("first"), None, &[f("x", "x", ""), f("y", "Start", "")]),
            v("count", "Iterations", ""),
            rows("s", "Search", Of("count"), number("Iteration"), &[f("x", "x", ""), f("y", "Tried", ""), f("best", "Best so far", ""), f("e", "Evidence of a stall", "")]),
            v("grid", "Points of the curve", ""),
            rows("g", "Objective", Of("grid"), None, &[f("x", "x", ""), f("y", "Objective", "")]),
        ],
        pictures: &[
            curve("The objective and the points tried", &[("g.x", "g.y", Line), ("i.x", "i.y", Dots), ("s.x", "s.y", Dots)]),
            curve("Best objective value found by iteration", &[("s.n", "s.best", Line)]),
            curve("Evidence that the search has stalled", &[("s.n", "s.e", Line)]),
        ],
    },
    // 39 FlowCert
    Layout {
        parts: &[
            v("points", "Operating points", ""), v("coverage", "Share of the map filled", ""), v("qd", "Total quality", ""), v("niches", "Places filled", ""), v("best", "Smallest error", ""), v("stable", "Share in the stable range", ""),
            v("accurate", "All accurate", "yes/no"), v("rank", "Evidence", "evidence"), v("schema", "Layout version", ""), v("converged", "All steady", "yes/no"),
            rows("p", "Operating points", Of("points"), None, &[
                f("re", "Reynolds number", ""), f("ny", "Cells across", ""), f("error", "Largest error", ""), f("accurate", "Accurate", "yes/no"), f("stable", "Stable range", "yes/no"), f("credible", "Credible", "yes/no"),
                f("tau", "Relaxation time", ""), f("nu", "Viscosity", ""), f("steady", "Steady", "yes/no"), f("steps", "Steps", ""),
            ]),
            v("spotlights", "Profiles", ""),
            v("re1", "First profile, Reynolds number", ""), v("ny1", "First profile, cells across", ""),
            rows("a", "First profile", Of("ny1"), index("Cell"), &[f("u", "Computed", ""), f("exact", "Exact", "")]),
            v("re2", "Second profile, Reynolds number", ""), v("ny2", "Second profile, cells across", ""),
            rows("b", "Second profile", Of("ny2"), index("Cell"), &[f("u", "Computed", ""), f("exact", "Exact", "")]),
        ],
        pictures: &[
            Picture::Map { title: "CFD credibility map across Reynolds number and resolution" },
            curve("Velocity across the channel at the lower Reynolds number", &[("a.n", "a.u", Dots), ("a.n", "a.exact", Line)]),
            curve("Velocity across the channel at the higher Reynolds number", &[("b.n", "b.u", Dots), ("b.n", "b.exact", Line)]),
        ],
    },
    // 40 ornithoid
    Layout {
        parts: &[
            v("schema", "Layout version", ""), v("candidates", "Wings", ""), v("outline", "Points of the outline", ""), v("events", "Wings dropped", ""), v("nx", "Cells along", ""), v("ny", "Cells across", ""),
            v("front", "Wings on the front", ""), v("population", "Population", ""), v("generations", "Generations", ""), v("adjoint_error", "Error of the gradient", ""), v("slope", "Lift slope at the hero", "1/rad"),
            v("winner", "Winner", ""), v("used", "Evaluations used", ""), v("fixed", "Evaluations without racing", ""), v("dropped", "Dropped", ""), v("lift", "Lift, lattice units", ""), v("drag", "Drag, lattice units", ""),
            v("cl", "Lift coefficient of the winner", ""), v("steady", "Change of the flow near the end", ""), v("roa", "Stable region of the hero", ""), v("coverage", "Coverage of the surrogate's band", ""), v("band", "Half-width of the band", ""),
            v("volume", "Hypervolume of the front", ""), v("knee", "Knee of the front", ""), v("ld0", "Lift over drag at the knee, before", ""), v("ld1", "Lift over drag at the knee, after", ""),
            rows("o", "Outline of the hero", Of("outline"), None, &[f("x", "x over chord", ""), f("y", "y over chord", "")]),
            v("inlet", "Inlet", ""), v("slope2", "Lift slope", "1/rad"), v("thick", "Lift against thickness", ""),
            rows("c", "Wings", Of("candidates"), index("Wing"), &[f("ld", "Lift over drag", ""), f("cl", "Lift coefficient", ""), f("t", "Thickness", ""), f("a", "Angle of attack", "")]),
            rows("x", "Dropped", Of("events"), None, &[f("round", "Round", ""), f("wing", "Wing", "")]),
            v("particles", "Wake particles", ""),
            rows("w", "Wake", Of("particles"), None, &[f("x", "x over chord", ""), f("y", "y over chord", ""), f("g", "Circulation", "")]),
            still("u", "Speed, lattice units", Of("nx"), Of("ny"), true, Some((-1.0, "solid"))),
            v("x0", "Force box from x", ""), v("y0", "Force box from y", ""), v("x1", "Force box to x", ""), v("y1", "Force box to y", ""),
            v("k", "Stiffness", ""), v("d", "Damping", ""), v("p11", "Lyapunov matrix 11", ""), v("p12", "Lyapunov matrix 12", ""), v("p22", "Lyapunov matrix 22", ""),
            v("level", "Level of the stable region", ""), v("region", "Stable region", ""), v("agility", "Manoeuvrability", ""), v("certified", "Certified", "yes/no"),
            rows("r", "Edge of the stable region", Is(64), None, &[f("x", "Angle", ""), f("y", "Rate", "")]),
            v("guess", "Lift over drag by the surrogate", ""), v("band2", "Half-width of its band", ""),
            rows("f", "Front", Of("front"), None, &[
                f("ld", "Lift over drag", ""), f("roa", "Stable region", ""), f("agility", "Manoeuvrability", ""), f("inlet", "Inlet violation", ""), f("ok", "Certified", "yes/no"), f("guess", "Lift over drag by the surrogate", ""),
                f("g0", "Gene 1", ""), f("g1", "Gene 2", ""), f("g2", "Gene 3", ""), f("g3", "Gene 4", ""), f("g4", "Gene 5", ""),
            ]),
            v("before", "Polish, lift over drag before", ""), v("after", "Polish, lift over drag after", ""), v("h0", "Polished gene 1", ""), v("h1", "Polished gene 2", ""), v("h2", "Polished gene 3", ""), v("h3", "Polished gene 4", ""), v("h4", "Polished gene 5", ""),
        ],
        pictures: &[
            image("Speed of the air past the wing", "u"),
            plane("Outline of the wing", &[Layer::Path { x: "o.x", y: "o.y", closed: true }]),
            curve("The best trade-offs", &[("f.ld", "f.roa", Dots)]),
            plane("The wake, coloured by circulation", &[Layer::Dots { x: "w.x", y: "w.y", colour: Some("w.g") }]),
        ],
    },
    // 41 vessel
    Layout {
        parts: &[
            v("schema", "Layout version", ""), v("samples", "Points of the profile", ""), v("stations", "Stations", ""), v("modes", "Modes", ""), v("nx", "Cells across", ""), v("ny", "Cells up", ""), v("frames", "Frames", ""),
            v("view", "Pixels of the view", ""), v("lips", "Lips tried", ""), v("corners", "Corners of the fluid band", ""), v("growth", "Largest sampled growth at this lip", ""), v("growth_off", "The same off its nominal fluid", ""),
            v("mass_error", "Largest drift of the poured mass", ""), v("poured", "Mass past the lip", ""), v("contact", "Change of that mass with wetting", ""), v("dribble", "Change of the dribble with wetting", ""), v("fragments", "Pieces of liquid", ""),
            v("robust_worst", "Worst growth off the band, robust lip", ""), v("nominal_worst", "Worst growth off the band, nominal lip", ""), v("reserved", "Unused", ""),
            rows("p", "Profile", Of("samples"), None, &[f("z", "Height", ""), f("r", "Radius", "")]),
            cols("g", "Growth", Of("stations"), index("Station"), &[f("a", "Nominal fluid", ""), f("b", "Off nominal", "")]),
            Part::Image { field: f("m", "Liquid", ""), width: Of("nx"), height: Of("ny"), frames: Of("frames"), frame: "frame", up: true, hole: None },
            rows("c", "Lips", Of("lips"), None, &[f("lip", "Width of the lip", ""), f("a", "Nominal growth", ""), f("b", "Growth in the worst cases", "")]),
            rows("b", "Corners of the fluid band", Of("corners"), index("Corner"), &[f("loss", "Growth at the robust lip", "")]),
            still("light", "Light let through", Of("view"), Of("view"), true, None),
            v("robust", "Robust lip", ""), v("nominal", "Nominal lip", ""), v("beta", "Share of cases not in the tail", ""),
        ],
        pictures: &[
            image("The pour", "m"),
            curve("Growth of the film against the width of the lip", &[("c.lip", "c.a", Line), ("c.lip", "c.b", Line)]),
            curve("Profile of the vessel", &[("p.z", "p.r", Line)]),
            image("Light through the poured liquid", "light"),
        ],
    },
    // 42 seismic frame
    Layout {
        parts: &[
            v("magic", "Format", ""), v("schema", "Layout version", ""), v("seed", "Seed", ""), v("o1", "Start of the layout", ""), v("o2", "Start of the sizing", ""), v("o3", "Start of the history", ""), v("o4", "Start of the fragility", ""),
            v("o5", "Start of the design", ""), v("total", "Numbers", ""), v("z1", "Unused", ""), v("z2", "Unused", ""), v("z3", "Unused", ""),
            v("gap", "Relative gap", ""), v("balance", "Error of equilibrium", ""), v("volume", "Volume for one newton", "m³"), v("iterations", "Iterations", ""), v("converged", "Converged", "yes/no"), v("nodes", "Nodes", ""), v("members", "Possible bars", ""), v("load", "Loaded node", ""),
            rows("n", "Nodes", Of("nodes"), index("Node"), &[f("x", "x", "m"), f("y", "y", "m")]),
            rows("b", "Bars", Of("members"), index("Bar"), &[f("from", "From node", ""), f("to", "To node", ""), f("force", "Force for one newton", "N"), f("on", "Kept", "yes/no")]),
            v("rank", "Evidence for the optimum", "evidence"), v("ok", "Optimum verified", "yes/no"), v("lo", "Optimum at least", "m³"), v("hi", "Optimum at most", "m³"),
            v("pass", "Every bar passes", "yes/no"), v("balance2", "Error of equilibrium after pruning", ""), v("pruned", "Bars pruned", ""), v("kept", "Bars kept", ""),
            rows("s", "Sizes", Of("kept"), None, &[
                f("bar", "Bar", ""), f("from", "From node", ""), f("to", "To node", ""), f("force", "Force", "N"), f("yield", "Area against yield", "m²"), f("euler", "Area against buckling", "m²"), f("area", "Area from the catalog", "m²"),
            ]),
            v("peak", "Largest drift over height", ""), v("dt", "Time step", "s"), v("samples", "Samples", ""), v("k0", "First stiffness", "N/m"), v("vy", "Largest shear", "N"),
            cols("h", "Earthquake", Of("samples"), Some((f("t", "Time", "s"), From(0.0, 0.02))), &[f("ag", "Ground acceleration", "m/s²"), f("x", "Drift", "m"), f("v", "Shear", "N")]),
            v("p", "Chance of too much drift", ""), v("p_radius", "Half-width of its interval", ""), v("used", "Earthquakes used", ""), v("early", "Stopped early", "yes/no"), v("alpha", "Error allowed", ""), v("confidence", "Confidence", ""),
            v("over", "Earthquakes over the limit", ""), v("limit", "Limit of drift over height", ""), v("margin", "Margin", ""), v("mlmc", "Chance by the multilevel estimate", ""), v("levels", "Its levels", ""), v("curve", "Points of the curve", ""),
            rows("f", "The estimate as earthquakes come in", Of("curve"), None, &[f("n", "Earthquake", ""), f("p", "Estimated chance", ""), f("r", "Half-width", "")]),
            v("scale", "Smallest scale that passes", ""), v("snapped", "Scale from the catalog", ""), v("tail", "Drift in the worst cases there", ""), v("tail2", "The same at the catalog scale", ""), v("limit2", "Limit of drift over height", ""),
            v("mass", "Mass", ""), v("iterations2", "Iterations", ""), v("beta", "Share of cases not in the tail", ""), v("scales", "Scales tried", ""), v("catalog", "Scales in the catalog", ""),
            rows("k", "Catalog", Of("catalog"), None, &[f("scale", "Scale", "")]),
            rows("c", "Drift against scale", Of("scales"), None, &[f("scale", "Scale of the section", ""), f("tail", "Drift over height in the worst cases", "")]),
        ],
        pictures: &[
            curve("Drift of the storey in one earthquake", &[("h.t", "h.x", Line)]),
            curve("Ground acceleration", &[("h.t", "h.ag", Line)]),
            curve("Shear against drift", &[("h.x", "h.v", Line)]),
            plane("Bars, as thick as their force", &[Layer::Links { from: "b.from", to: "b.to", size: "b.force", x: "n.x", y: "n.y", highlight: None }]),
            curve("Drift in the worst cases against the size of the section", &[("c.scale", "c.tail", Line)]),
        ],
    },
    // 43 reed bore
    Layout {
        parts: &[rows("s", "Sound", Rest, Some((f("t", "Time", "s"), From(0.0, REED_STEP_S))), &[f("p", "Pressure over full scale", "")])],
        pictures: &[curve("10 ms of sound", &[("s.t", "s.p", Line)])],
    },
];

/// The table as the app's file.
pub fn json() -> String {
    let mut out = String::from(
        "{\n  \"schema\": \"frankensim.apple-result-layouts.v1\",\n  \"results\": [\n",
    );
    for (id, layout) in LAYOUTS.iter().enumerate() {
        let parts: Vec<String> = layout.parts.iter().map(part).collect();
        let pictures: Vec<String> = layout.pictures.iter().map(picture).collect();
        let _ = write!(
            out,
            "    {{\n      \"id\": {id},\n      \"parts\": [\n        {}\n      ],\n      \"pictures\": [\n        {}\n      ]\n    }}{}\n",
            parts.join(",\n        "),
            pictures.join(",\n        "),
            if id + 1 == LAYOUTS.len() { "" } else { "," },
        );
    }
    out.push_str("  ]\n}\n");
    out
}

/// The texts of this file hold neither quotes nor backslashes.
fn text(s: &str) -> String {
    format!("\"{s}\"")
}
fn texts(list: &[&str]) -> String {
    list.iter().map(|s| text(s)).collect::<Vec<_>>().join(", ")
}
fn maybe(s: Option<&str>) -> String {
    s.map_or_else(|| "null".into(), text)
}
fn count(c: Count) -> String {
    match c {
        Is(n) => n.to_string(),
        Of(key) => text(key),
        Rest => text("rest"),
    }
}
fn field(x: Field) -> String {
    format!(
        "\"key\": {}, \"name\": {}, \"unit\": {}",
        text(x.key),
        text(x.name),
        text(x.unit)
    )
}
fn along(a: Option<(Field, Spacing)>) -> String {
    match a {
        None => "null".into(),
        Some((x, Across(first, last))) => {
            format!("{{{}, \"first\": {first}, \"last\": {last}}}", field(x))
        }
        Some((x, From(first, step))) => {
            format!("{{{}, \"first\": {first}, \"step\": {step}}}", field(x))
        }
    }
}
fn columns(list: &[Field]) -> String {
    list.iter()
        .map(|x| format!("{{{}}}", field(*x)))
        .collect::<Vec<_>>()
        .join(", ")
}
fn part(p: &Part) -> String {
    let table = |kind: &str, key: &str, name: &str, rows: Count, sets: Count, a, list| {
        format!(
            "{{\"kind\": \"{kind}\", \"key\": {}, \"name\": {}, \"rows\": {}, \"sets\": {}, \"along\": {}, \"columns\": [{}]}}",
            text(key),
            text(name),
            count(rows),
            count(sets),
            along(a),
            columns(list)
        )
    };
    match *p {
        Part::Value(x) => format!("{{\"kind\": \"value\", {}}}", field(x)),
        Part::Rows {
            key,
            name,
            rows,
            along,
            columns,
        } => table("rows", key, name, rows, Is(1), along, columns),
        Part::Columns {
            key,
            name,
            rows,
            sets,
            along,
            columns,
        } => table("columns", key, name, rows, sets, along, columns),
        Part::Image {
            field: x,
            width,
            height,
            frames,
            frame,
            up,
            hole,
        } => format!(
            "{{\"kind\": \"image\", {}, \"width\": {}, \"height\": {}, \"frames\": {}, \"frame\": {}, \"up\": {up}, \"hole\": {}}}",
            field(x),
            count(width),
            count(height),
            count(frames),
            text(frame),
            hole.map_or_else(
                || "null".into(),
                |(value, name)| format!("{{\"value\": {value}, \"name\": {}}}", text(name))
            )
        ),
    }
}
fn layer(l: &Layer) -> String {
    match *l {
        Layer::Dots { x, y, colour } => format!(
            "{{\"kind\": \"dots\", \"x\": {}, \"y\": {}, \"colour\": {}}}",
            text(x),
            text(y),
            maybe(colour)
        ),
        Layer::Path { x, y, closed } => format!(
            "{{\"kind\": \"path\", \"x\": {}, \"y\": {}, \"closed\": {closed}}}",
            text(x),
            text(y)
        ),
        Layer::Arrows { x, y, to_x, to_y } => format!(
            "{{\"kind\": \"arrows\", \"x\": {}, \"y\": {}, \"toX\": {}, \"toY\": {}}}",
            text(x),
            text(y),
            text(to_x),
            text(to_y)
        ),
        Layer::Squares {
            x,
            y,
            side,
            class,
            classes,
        } => {
            format!(
                "{{\"kind\": \"squares\", \"x\": {}, \"y\": {}, \"side\": {}, \"class\": {}, \"classes\": [{}]}}",
                text(x),
                text(y),
                text(side),
                text(class),
                texts(classes)
            )
        }
        Layer::Links {
            from,
            to,
            size,
            x,
            y,
            highlight,
        } => format!(
            "{{\"kind\": \"links\", \"from\": {}, \"to\": {}, \"size\": {}, \"x\": {}, \"y\": {}, \"highlight\": {}}}",
            text(from),
            text(to),
            text(size),
            text(x),
            text(y),
            maybe(highlight)
        ),
    }
}
fn picture(p: &Picture) -> String {
    match *p {
        Picture::Curve {
            title,
            log_x,
            log_y,
            series,
            variance,
            low,
            high,
        } => {
            let list: Vec<String> = series
                .iter()
                .map(|(x, y, marks)| {
                    let marks = match marks {
                        Line => "line",
                        Dots => "dots",
                        Bars => "bars",
                    };
                    format!(
                        "{{\"x\": {}, \"y\": {}, \"marks\": \"{marks}\"}}",
                        text(x),
                        text(y)
                    )
                })
                .collect();
            format!(
                "{{\"kind\": \"curve\", \"title\": {}, \"logX\": {log_x}, \"logY\": {log_y}, \"variance\": {}, \"low\": {}, \"high\": {}, \"series\": [{}]}}",
                text(title),
                maybe(variance),
                maybe(low),
                maybe(high),
                list.join(", ")
            )
        }
        Picture::Image { title, image } => format!(
            "{{\"kind\": \"image\", \"title\": {}, \"image\": {}}}",
            text(title),
            text(image)
        ),
        Picture::Plane { title, layers } => format!(
            "{{\"kind\": \"plane\", \"title\": {}, \"layers\": [{}]}}",
            text(title),
            layers.iter().map(layer).collect::<Vec<_>>().join(", ")
        ),
        Picture::Surface { title } => {
            format!("{{\"kind\": \"surface\", \"title\": {}}}", text(title))
        }
        Picture::Schedule { title } => {
            format!("{{\"kind\": \"schedule\", \"title\": {}}}", text(title))
        }
        Picture::Map { title } => {
            format!("{{\"kind\": \"map\", \"title\": {}}}", text(title))
        }
    }
}

/// How many numbers a layout takes from a payload whose packet declares these dimensions, or what does not fit.
#[cfg(test)]
pub fn takes(layout: &Layout, dimensions: [f64; 3], payload: &[f64]) -> Result<usize, String> {
    let mut known: Vec<(&str, f64)> = vec![
        ("width", dimensions[0]),
        ("height", dimensions[1]),
        ("frames", dimensions[2]),
    ];
    let mut at = 0usize;
    for p in layout.parts {
        let size = |c: Count, each: usize| -> Result<usize, String> {
            match c {
                Is(n) => Ok(n),
                Rest if (payload.len() - at).is_multiple_of(each) => {
                    Ok((payload.len() - at) / each)
                }
                Rest => Err(format!(
                    "{} numbers are left for rows of {each}",
                    payload.len() - at
                )),
                Of(key) => {
                    let n = known
                        .iter()
                        .rev()
                        .find(|(k, _)| *k == key)
                        .ok_or_else(|| format!("{key} is not known yet"))?
                        .1;
                    if n >= 0.0 && n.fract() == 0.0 && n <= payload.len() as f64 {
                        Ok(n as usize)
                    } else {
                        Err(format!("{key} = {n} is no count"))
                    }
                }
            }
        };
        let taken = match *p {
            Part::Value(x) => {
                known.push((
                    x.key,
                    *payload
                        .get(at)
                        .ok_or_else(|| format!("{} is missing", x.key))?,
                ));
                1
            }
            Part::Rows { rows, columns, .. } => size(rows, columns.len())? * columns.len(),
            Part::Columns {
                rows,
                sets,
                columns,
                ..
            } => size(rows, columns.len())? * size(sets, 1)? * columns.len(),
            Part::Image {
                width,
                height,
                frames,
                ..
            } => size(width, 1)? * size(height, 1)? * size(frames, 1)?,
        };
        at += taken;
        if at > payload.len() {
            return Err(format!(
                "the layout asks for {at} numbers and there are {}",
                payload.len()
            ));
        }
    }
    Ok(at)
}
