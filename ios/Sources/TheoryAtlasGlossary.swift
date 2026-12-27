import Foundation

/// A plain-English definition for one quantity shown in a simulation result, displayed in the Theory Atlas
/// and linked directly from every reading, field, and table column in the studio.
struct QuantityDefinition: Identifiable, Hashable, Sendable {
    enum Category: String, CaseIterable, Identifiable, Sendable {
        case fluids = "Fluids & Aerodynamics"
        case structures = "Structures & Mechanics"
        case geometry = "Geometry & Topology"
        case optimization = "Optimization & Decisions"
        case uncertainty = "Uncertainty & Statistics"
        case numerics = "Numerics & Solvers"
        case evidence = "Verification & Evidence"
        case coordinates = "Coordinates & Packet"

        var id: String { rawValue }
    }

    let id: String
    let term: String
    let category: Category
    let unitHint: String?
    let summary: String
    let aliases: [String]

    init(
        _ term: String,
        category: Category,
        unitHint: String? = nil,
        aliases: [String] = [],
        summary: String
    ) {
        self.id = term.lowercased()
        self.term = term
        self.category = category
        self.unitHint = unitHint
        self.aliases = aliases
        self.summary = summary
    }
}

/// What each campaign's subject picture shows, and which richer spatial or graph picture (if any) would
/// require additional output from the Rust kernel.
struct CampaignPictureGuide: Sendable {
    let experimentID: UInt32
    let subjectSummary: String
    let additionalKernelOutputNote: String?

    static let all: [UInt32: CampaignPictureGuide] = [
        30: CampaignPictureGuide(
            experimentID: 30,
            subjectSummary: "Compares each design family's proven nominal cost interval against its worst-case CVaR cost under tolerances, showing when uncertainty changes the winner.",
            additionalKernelOutputNote: "Plotting the full objective curve J(x) across each family's setting would require exporting sampled objective profiles from fs-robustopt-e2e."
        ),
        31: CampaignPictureGuide(
            experimentID: 31,
            subjectSummary: "Draws the certified stiffness-density frontier and specific stiffness across hole radii for a homogenized periodic unit cell.",
            additionalKernelOutputNote: "Drawing the 2-D unit-cell displacement or stress field would require exporting the homogenized finite-element mesh field from fs-metamat-e2e."
        ),
        32: CampaignPictureGuide(
            experimentID: 32,
            subjectSummary: "Shows the eigenvalue flutter growth rate crossing zero near added mass mu = 2, alongside the Lyapunov proof and plain vs Aitken solver convergence.",
            additionalKernelOutputNote: "Showing the time-domain oscillation envelope at the witness added mass would require exporting time histories from fs-flutter-e2e."
        ),
        33: CampaignPictureGuide(
            experimentID: 33,
            subjectSummary: "Draws the campaign study schedule and decision tree with each study's duration, critical-path links, slack, and the EVPI Act/Stop recommendation.",
            additionalKernelOutputNote: "The kernel outputs per-study latencies, slacks, and the critical path for the fixed 5-study demo; arbitrary user DAGs would require explicit parent-child edge pairs in the packet."
        ),
        34: CampaignPictureGuide(
            experimentID: 34,
            subjectSummary: "Draws the ground-structure truss with bar thickness and sign-colour from decoded member forces, highlighting the critical load path and material volume.",
            additionalKernelOutputNote: nil
        ),
        35: CampaignPictureGuide(
            experimentID: 35,
            subjectSummary: "Shows each candidate design's posterior mean with two-sigma uncertainty bands, the drop in EVPI as sensors are added, and which candidate each sensor measured.",
            additionalKernelOutputNote: "Plotting the full prior-to-posterior density overlays at every intermediate placement would require exporting per-step posterior beliefs from fs-oed-e2e."
        ),
        36: CampaignPictureGuide(
            experimentID: 36,
            subjectSummary: "Draws the 64x64 neural signed-distance field around the origin where negative values lie inside the certified enclosed surface and positive values lie outside.",
            additionalKernelOutputNote: nil
        ),
        37: CampaignPictureGuide(
            experimentID: 37,
            subjectSummary: "Draws both the signed-distance slice of the best discovered CSG shape program and the 6x4 MAP-Elites quality archive across material and separation.",
            additionalKernelOutputNote: nil
        ),
        38: CampaignPictureGuide(
            experimentID: 38,
            subjectSummary: "Plots the 1-D objective with starting and queried points, the running best value, and the anytime-valid Ville stall e-value crossing its stopping threshold.",
            additionalKernelOutputNote: "Overlaying the final Gaussian-process posterior mean and uncertainty band would require exporting the GP grid prediction from fs-adaptbo-e2e."
        ),
        39: CampaignPictureGuide(
            experimentID: 39,
            subjectSummary: "Maps CFD credibility and relative error across Reynolds number and grid resolution, paired with computed-versus-exact channel velocity profiles.",
            additionalKernelOutputNote: "Drawing a full 2-D channel velocity field rather than 1-D cross-channel Poiseuille profiles would require exporting the 2-D lattice velocity field from fs-flowcert-e2e."
        ),
    ]

    static func disclosure(for experimentID: UInt32) -> CampaignPictureGuide? {
        all[experimentID]
    }
}

/// Complete glossary for every quantity reported across the 44 native kernels.
/// Lookup never synthesizes a vague placeholder: an unknown term returns `nil` so tests catch any undocumented quantity.
enum TheoryAtlasGlossary {
    static let definitions: [QuantityDefinition] = [
        // MARK: Fluids & Aerodynamics
        QuantityDefinition(
            "Reynolds number",
            category: .fluids,
            aliases: ["First profile, Reynolds number", "Second profile, Reynolds number"],
            summary: "The dimensionless ratio of inertial forces to viscous forces in a fluid flow. Higher Reynolds numbers make laminar flow more sensitive to disturbances and harder for coarse grids to resolve steadily."
        ),
        QuantityDefinition(
            "Largest growth rate",
            category: .fluids,
            aliases: ["Growth rate"],
            summary: "The largest real part among the linearized eigenvalues governing a flow or fluid-structure perturbation. Negative values decay back to equilibrium; positive values amplify exponentially into instability or flutter."
        ),
        QuantityDefinition(
            "Added mass μ",
            category: .fluids,
            aliases: ["μ where only Aitken works", "Proven stable up to μ", "Stable by its eigenvalues up to μ", "Plain staggering converges up to μ", "Aitken staggering converges up to μ"],
            summary: "The dimensionless ratio of displaced fluid inertia to structural mass in a fluid-structure interaction problem. As added mass rises toward the stability limit, explicit staggered coupling diverges earlier unless Aitken relaxation is used."
        ),
        QuantityDefinition(
            "Smoke density",
            category: .fluids,
            summary: "The scalar concentration of buoyant tracer advected through the incompressible velocity field on the grid. Brighter values mark denser plumes rising and folding under pressure-projected flow."
        ),
        QuantityDefinition(
            "Speed over the lid's",
            category: .fluids,
            summary: "Local fluid speed normalized by the speed of the sliding top wall in the lid-driven cavity flow. Values near 1 appear immediately under the moving lid, decaying toward zero at stationary walls and corners."
        ),
        QuantityDefinition(
            "Speed, lattice units",
            category: .fluids,
            summary: "Local flow speed around the airfoil measured in lattice-Boltzmann units (lattice spacing per time step). Kept small relative to lattice sound speed so compressibility error stays bounded."
        ),
        QuantityDefinition(
            "Lift, lattice units",
            category: .fluids,
            aliases: ["Drag, lattice units"],
            summary: "Aerodynamic lift or drag force integrated around the airfoil control box in lattice-Boltzmann units. Lift acts perpendicular to the incoming stream and drag acts along it."
        ),
        QuantityDefinition(
            "Lift coefficient",
            category: .fluids,
            aliases: ["Lift coefficient of the winner"],
            summary: "Dimensionless lift obtained by normalizing aerodynamic lift by dynamic pressure and wing reference chord. Measures how strongly the airfoil turns the incoming air at its operating angle of attack."
        ),
        QuantityDefinition(
            "Lift over drag",
            category: .fluids,
            aliases: ["Lift over drag at the knee, before", "Lift over drag at the knee, after", "Lift over drag by the surrogate", "Polish, lift over drag before", "Polish, lift over drag after"],
            summary: "Aerodynamic efficiency (L/D): the ratio of lift force to drag force. Higher lift over drag means less drag penalty for a given weight carried."
        ),
        QuantityDefinition(
            "Lift slope",
            category: .fluids,
            unitHint: "1/rad",
            aliases: ["Lift slope at the hero"],
            summary: "The derivative of lift coefficient with respect to angle of attack, in inverse radians. Quantifies how quickly lift responds to pitch changes; thin-airfoil theory predicts approximately 2π per radian."
        ),
        QuantityDefinition(
            "Lift against thickness",
            category: .fluids,
            summary: "The sensitivity of aerodynamic lift to airfoil thickness around the hero design, computed from the adjoint gradient so structural-aerodynamic trade-offs are explicit."
        ),
        QuantityDefinition(
            "Angle of attack",
            category: .fluids,
            aliases: ["Angle"],
            summary: "The pitch angle between the airfoil chord line and the oncoming airflow, or the pitch-angle coordinate on the stability-region boundary."
        ),
        QuantityDefinition(
            "Circulation",
            category: .fluids,
            summary: "The strength of a shed vortex particle in the wing wake, equal to the line integral of velocity around the vortex core. Oppositely signed wake vortices reflect lift changes and boundary-layer shedding."
        ),
        QuantityDefinition(
            "Wake particles",
            category: .fluids,
            summary: "The count of discrete vortex blobs released behind the trailing edge to trace the unsteady wake structure and circulation transport."
        ),
        QuantityDefinition(
            "Inlet",
            category: .fluids,
            aliases: ["Inlet violation"],
            summary: "A check on the incoming boundary flow or its constraint residual. Zero inlet violation indicates the candidate wing meets the declared inflow admissibility condition."
        ),
        QuantityDefinition(
            "Change of the flow near the end",
            category: .fluids,
            summary: "The relative change in the fluid field over the final lattice-Boltzmann steps, measuring how closely the flow has settled toward a steady state."
        ),
        QuantityDefinition(
            "Manoeuvrability",
            category: .fluids,
            summary: "A scalar responsiveness metric on the aircraft trade-off front measuring how readily the wing pitches and changes state, traded directly against passive stability."
        ),
        QuantityDefinition(
            "Viscosity",
            category: .fluids,
            summary: "Kinematic viscosity of the simulated fluid in lattice units. Governs momentum diffusion across the channel and sets the Reynolds number together with channel width and speed."
        ),
        QuantityDefinition(
            "Relaxation time",
            category: .fluids,
            summary: "The lattice-Boltzmann BGK collision relaxation parameter τ linking viscosity to the discrete time step. Values too close to 0.5 destabilize the scheme, while overly large values inflate numerical error."
        ),
        QuantityDefinition(
            "Computed",
            category: .fluids,
            aliases: ["Exact"],
            summary: "The velocity profile across the channel height: Computed is the lattice-Boltzmann numerical velocity at each cell, and Exact is the analytic parabolic Poiseuille reference solution."
        ),
        QuantityDefinition(
            "Liquid",
            category: .fluids,
            aliases: ["Pieces of liquid"],
            summary: "The volume fraction or occupancy of poured liquid on the spout grid, together with the count of disconnected fluid drops or streams formed during pouring."
        ),
        QuantityDefinition(
            "Width of the lip",
            category: .fluids,
            aliases: ["Robust lip", "Nominal lip", "Lips tried"],
            summary: "The geometry parameter describing the pouring spout lip width. A sharper or better-shaped lip detaches the liquid sheet cleanly rather than letting it cling and dribble."
        ),
        QuantityDefinition(
            "Nominal growth",
            category: .fluids,
            aliases: ["Largest sampled growth at this lip", "The same off its nominal fluid", "Growth in the worst cases", "Growth at the robust lip", "Worst growth off the band, robust lip", "Worst growth off the band, nominal lip", "Nominal fluid", "Off nominal"],
            summary: "The hydrodynamic instability growth rate of the liquid film leaving the vessel lip, evaluated both for the nominal fluid properties and across perturbed off-nominal viscosity or surface tension."
        ),
        QuantityDefinition(
            "Mass past the lip",
            category: .fluids,
            aliases: ["Largest drift of the poured mass", "Change of that mass with wetting", "Change of the dribble with wetting"],
            summary: "Quantities tracking poured liquid mass conservation and its sensitivity to wall wetting angle: how much fluid clears the spout, how tightly total mass is conserved, and how strongly contact-angle shifts change dribbling."
        ),
        QuantityDefinition(
            "Light let through",
            category: .fluids,
            summary: "Optical transmittance rendered through the poured liquid sheet, turning the fluid volume into a visual check of sheet continuity and breakup."
        ),
        QuantityDefinition(
            "Pressure over full scale",
            category: .fluids,
            summary: "Normalized acoustic pressure sample in the range [-1, 1] emitted by the coupled reed-bore instrument kernel over a 10 ms audio block at 48 kHz."
        ),

        // MARK: Structures & Mechanics
        QuantityDefinition(
            "Stiffness",
            category: .structures,
            aliases: ["Stiffness of the solid", "First row of the stiffness", "First stiffness"],
            summary: "Resistance to elastic deformation under applied load: the homogenized axial modulus C₁₁ of a metamaterial cell, the base lateral stiffness of a seismic frame, or the circulant stiffness kernel around a symmetric ring."
        ),
        QuantityDefinition(
            "Stiffness over density",
            category: .structures,
            summary: "Specific stiffness (C₁₁ divided by relative density): how much load-carrying stiffness a porous metamaterial delivers per unit of material weight."
        ),
        QuantityDefinition(
            "Density",
            category: .structures,
            aliases: ["Material density"],
            summary: "The fraction of solid material filling a cell or design element (between 0 for void and 1 for fully solid), governing both structural weight and local elastic stiffness."
        ),
        QuantityDefinition(
            "Radius of the hole",
            category: .structures,
            aliases: ["Porosities"],
            summary: "The radius of the circular void carved out of a periodic metamaterial unit cell, and the count of porosity levels swept to trace the stiffness-density frontier."
        ),
        QuantityDefinition(
            "Damping",
            category: .structures,
            summary: "Energy-dissipation coefficient opposing velocity or pitch rate in the coupled dynamical model, helping oscillations settle instead of growing."
        ),
        QuantityDefinition(
            "Displacement",
            category: .structures,
            summary: "Elastic deflection of each sector around a cyclically symmetric ring under the applied load distribution."
        ),
        QuantityDefinition(
            "Force",
            category: .structures,
            unitHint: "N",
            aliases: ["Force for one newton"],
            summary: "Axial internal force carried by a structural truss bar: positive for tension (pulling) and negative for compression (pushing). Bar thickness in the truss picture scales directly with its magnitude."
        ),
        QuantityDefinition(
            "Volume",
            category: .structures,
            unitHint: "m³",
            aliases: ["Volume for one newton", "Volume of the critical path"],
            summary: "Total structural material volume required to carry the declared load at admissible stress, or the portion of that volume concentrated along the critical load path from load to supports."
        ),
        QuantityDefinition(
            "Possible bars",
            category: .structures,
            aliases: ["Bars used", "Bars kept", "Bars pruned", "Bars on the critical path", "Bar", "Bottleneck bar", "Used", "Kept"],
            summary: "Counts and identifiers of ground-structure truss members: candidate bars in the initial layout, active bars retained after optimization or catalog sizing, and the critical load-path members carrying load to the supports."
        ),
        QuantityDefinition(
            "Area against yield",
            category: .structures,
            unitHint: "m²",
            aliases: ["Area against buckling", "Area from the catalog"],
            summary: "Minimum cross-sectional area a frame bar needs to avoid material yielding, minimum area needed to prevent Euler buckling in compression, and the discrete standard section area chosen from the catalog."
        ),
        QuantityDefinition(
            "Drift",
            category: .structures,
            unitHint: "m",
            aliases: ["Largest drift over height", "Drift in the worst cases there", "Drift over height in the worst cases", "Limit of drift over height"],
            summary: "Lateral storey displacement during seismic shaking, often expressed as inter-storey drift ratio (displacement divided by height). Exceeding the declared drift limit indicates unacceptable structural damage."
        ),
        QuantityDefinition(
            "Shear",
            category: .structures,
            unitHint: "N",
            aliases: ["Largest shear"],
            summary: "Total horizontal restoring force resisted by the seismic frame at its base during ground motion. Plotting shear against drift traces the hysteresis loop and energy dissipation."
        ),
        QuantityDefinition(
            "Ground acceleration",
            category: .structures,
            unitHint: "m/s²",
            summary: "Horizontal earthquake base acceleration history applied to the structural frame at each time step."
        ),
        QuantityDefinition(
            "Scale",
            category: .structures,
            aliases: ["Scale of the section", "Smallest scale that passes", "Scale from the catalog", "Scales tried", "Scales in the catalog", "The same at the catalog scale"],
            summary: "Uniform sizing multiplier applied to structural member sections so the frame meets its seismic worst-case drift limit, compared both continuously and after snapping up to an available catalog section."
        ),
        QuantityDefinition(
            "Mass",
            category: .structures,
            summary: "Total structural mass of the sized seismic frame associated with the chosen catalog section scale."
        ),
        QuantityDefinition(
            "Margin",
            category: .structures,
            aliases: ["Proven margin at the middle"],
            summary: "Safety clearance between a computed or enclosed response and its admissibility boundary: positive margin indicates the requirement is satisfied with room to spare."
        ),
        QuantityDefinition(
            "Load",
            category: .structures,
            aliases: ["Loaded node"],
            summary: "External force applied to a sector of the ring or the index of the truss node where the external load enters the structure."
        ),

        // MARK: Geometry & Topology
        QuantityDefinition(
            "Signed distance",
            category: .geometry,
            aliases: ["Field, negative inside", "Distance to the best shape, negative inside", "Value at the middle"],
            summary: "Shortest Euclidean distance from a point to a shape's boundary, signed negative inside the solid and positive outside. The zero level set defines the exact geometric surface without a mesh."
        ),
        QuantityDefinition(
            "Triangles",
            category: .geometry,
            summary: "Number of triangular surface facets extracted on the zero level set by marching tetrahedra."
        ),
        QuantityDefinition(
            "Corners of the hull",
            category: .geometry,
            aliases: ["Points", "Control points", "Points of the outline", "Points of the profile", "Points on the boundary", "Points inside"],
            summary: "Counts of geometric vertices defining a convex hull, airfoil outline, vessel profile, free-form deformation control lattice, or CutFEM quadrature/boundary point sets."
        ),
        QuantityDefinition(
            "Pieces",
            category: .geometry,
            aliases: ["Holes", "Cavities", "Fourth Betti number", "Pieces (-1 unknown)", "Pieces at least", "Independent loops"],
            summary: "Topological Betti numbers of a discrete complex or shape: connected components (β₀, pieces), independent tunnels/loops (β₁, holes), enclosed voids (β₂, cavities), and β₃, computed exactly from boundary-operator ranks."
        ),
        QuantityDefinition(
            "Edges",
            category: .geometry,
            aliases: ["Loop"],
            summary: "Simplicial mesh edges carrying discrete 1-cochain circulations in Hodge decomposition or harmonic loop representatives around topological holes."
        ),
        QuantityDefinition(
            "Gradient part",
            category: .geometry,
            aliases: ["Curl part", "Harmonic part", "Energy of the gradient part", "Energy of the curl part", "Energy of the harmonic part"],
            summary: "The three mutually orthogonal components of discrete Hodge decomposition on a mesh: the curl-free gradient (exact) part, the divergence-free curl (coexact) part, and the topological harmonic part that exists only around holes."
        ),
        QuantityDefinition(
            "Overlap of gradient and curl parts",
            category: .geometry,
            aliases: ["Overlap of gradient and harmonic parts", "Overlap of curl and harmonic parts"],
            summary: "Inner-product residuals between pairs of Hodge-decomposed components. Values near machine epsilon confirm the discrete exterior-calculus subspaces are orthogonal."
        ),
        QuantityDefinition(
            "Shape (0 disk, 1 ring, 2 two holes)",
            category: .geometry,
            summary: "Discrete domain topology selected by the seed for Hodge decomposition: 0 for a simply connected disk, 1 for an annulus with one hole, or 2 for a domain with two holes."
        ),
        QuantityDefinition(
            "Cells",
            category: .geometry,
            aliases: ["Side", "Class (0 outside, 1 inside, 2 cut)", "Cell", "Cells across", "Cells along", "Cells up", "Grid", "Grid of the picture", "First profile, cells across", "Second profile, cells across"],
            summary: "Spatial discretization cells in a quadtree or uniform grid, their side lengths, and their CutFEM classification relative to the implicit boundary (0 outside, 1 inside, 2 cut by the interface)."
        ),
        QuantityDefinition(
            "The map folds over",
            category: .geometry,
            aliases: ["Smallest local change of area"],
            summary: "Injectivity check for a free-form deformation map: the minimum Jacobian determinant across sampled points. A non-positive Jacobian means the deformed mesh folds back over itself."
        ),
        QuantityDefinition(
            "Lipschitz bound",
            category: .geometry,
            summary: "A certified upper bound L on how fast the neural field can change per unit distance (|f(x) - f(y)| <= L ||x - y||). Combined with the field value at a point, it guarantees a collision-free ball of radius |f|/L."
        ),
        QuantityDefinition(
            "Proven safe step",
            category: .geometry,
            aliases: ["Safe step (1 proven)", "Nearest surface", "Farthest surface", "Surface crossings", "Surface search (1 done)"],
            summary: "Certified geometric clearance and root-localization metrics for NeuroShape: the guaranteed step radius free of surface crossings, nearest and farthest zero-crossing radii found along rays, and total crossings detected."
        ),
        QuantityDefinition(
            "Middle box at least",
            category: .geometry,
            aliases: ["Middle box at most", "Middle box proven inside", "Half-width of the middle box", "Half-width of the frame", "Boundary strips", "Boundary strips proven outside", "Whole frame proven outside", "Curves up at the middle", "An enclosed piece is proven", "Evidence of a piece (1 proven)"],
            summary: "Interval-arithmetic topological certification fields for NeuroShape: proving that an inner box stays strictly negative (inside) while an enclosing boundary frame stays strictly positive (outside) guarantees at least one enclosed zero-level-set component."
        ),
        QuantityDefinition(
            "Best shape, first radius",
            category: .geometry,
            aliases: ["Best shape, second radius", "Best shape, separation", "Best shape, offset", "Thickness", "Radius", "Height"],
            summary: "Geometric dimensions characterizing a discovered CSG dipole shape, vessel profile (height and radius), wave elevation, or wing section thickness."
        ),
        QuantityDefinition(
            "Program size before",
            category: .geometry,
            aliases: ["Program size after", "Programs simplified", "Radius dropped below", "Can be made", "Smallest mismatch"],
            summary: "Shape-program metrics for GrammarForge: AST node counts before and after simplification, how many elite programs simplified below the radius threshold, minimum-feature fabricability count, and closest SDF match to the target."
        ),
        QuantityDefinition(
            "Bins of material",
            category: .geometry,
            aliases: ["Bins of separation", "Shapes kept", "Places", "Places filled", "Share of places filled", "Share of the map filled", "Total quality", "Quality (material up, separation across)"],
            summary: "MAP-Elites quality-diversity archive statistics: the behavioral grid bins, number of occupied niches, archive coverage fraction, and summed quality-diversity (QD) score across all discovered elites."
        ),

        // MARK: Optimization & Decisions
        QuantityDefinition(
            "Designs",
            category: .optimization,
            aliases: ["Design", "Chosen design", "Leading design", "Winner", "Winner without tolerances", "Winner with tolerances", "Tolerances change the winner", "On design"],
            summary: "Candidate engineering designs evaluated in a decision or robust-optimization campaign, identifying both the nominal winner (ignoring uncertainty) and the robust winner that survives worst-case variations."
        ),
        QuantityDefinition(
            "Best setting",
            category: .optimization,
            aliases: ["Best x", "Best value", "Best so far", "Objective", "Tried", "Start", "Starting points"],
            summary: "Decision variable values and objective evaluations during search: initial starting samples, queried candidate points, the objective curve, and the best value achieved so far."
        ),
        QuantityDefinition(
            "Cost without tolerances",
            category: .optimization,
            aliases: ["Cost in the worst cases"],
            summary: "A design family's objective cost at its exact nominal setting versus its conditional value-at-risk (CVaR) cost averaged over the worst-case tail of manufacturing or operating tolerances."
        ),
        QuantityDefinition(
            "Expected improvement",
            category: .optimization,
            aliases: ["Expected improvement there", "Where to look next"],
            summary: "Acquisition criterion in Bayesian optimization: the expected reduction below the current best observed value under the Gaussian process posterior, pinpointing the next input most worth evaluating."
        ),
        QuantityDefinition(
            "Worth of perfect information",
            category: .optimization,
            aliases: ["Worth of perfect information before", "Worth of perfect information after", "Worth over cost of the advised study"],
            summary: "Expected Value of Perfect Information (EVPI): the expected decision loss caused by remaining uncertainty. When EVPI drops below the cost or threshold of further measurement, stopping is optimal."
        ),
        QuantityDefinition(
            "Chance that the ranking flips",
            category: .optimization,
            aliases: ["Stop now", "The decision is settled", "Advice (0 act, 1 stop, 2 widen the menu)"],
            summary: "Decision-readiness outputs from value-of-information analysis: the probability that uncertainty reverses the top two designs, whether the decision is already robust enough to stop, and the planner's action code."
        ),
        QuantityDefinition(
            "Length of the campaign",
            category: .optimization,
            aliases: ["At least", "At most", "Length", "Slack", "Studies", "Study", "Studies on the critical path", "Bottleneck"],
            summary: "Max-plus (tropical) schedule metrics: total campaign makespan with outward-rounded interval bounds, individual study durations, available slack before a study delays completion, and the critical-path bottleneck."
        ),
        QuantityDefinition(
            "Sensor",
            category: .optimization,
            aliases: ["Sensors placed", "Tolerance"],
            summary: "Greedy value-of-information sensor placements and resulting design tolerance budgets: each sensor reduces the posterior variance of the candidate most likely to change the final decision."
        ),
        QuantityDefinition(
            "Evaluations",
            category: .optimization,
            aliases: ["Evaluations used", "Evaluations without racing", "Dropped", "Wings", "Wing", "Wings dropped", "Wings on the front", "Round"],
            summary: "Search-budget accounting in evolutionary optimization and adaptive racing: total candidate evaluations performed, savings from eliminating dominated wings early, and surviving Pareto-front candidates."
        ),
        QuantityDefinition(
            "Hypervolume of the front",
            category: .optimization,
            aliases: ["Knee of the front", "Population", "Generation", "Generations", "Gene 1", "Gene 2", "Gene 3", "Gene 4", "Gene 5", "Polished gene 1", "Polished gene 2", "Polished gene 3", "Polished gene 4", "Polished gene 5"],
            summary: "Multi-objective Pareto optimization metrics: the hypervolume dominated by the non-dominated trade-off front, the balanced knee point, evolutionary population/generation counts, and the continuous design genes before and after local polishing."
        ),
        QuantityDefinition(
            "Cost of the transport",
            category: .optimization,
            aliases: ["Bins", "Mass at the start", "Mass at the end", "Mass moved (start up, end across)", "Largest error of the marginals", "Place"],
            summary: "Entropic optimal transport (Sinkhorn) quantities: the source and target probability histograms, the coupling matrix showing how much mass moves between each pair of bins, total transport cost, and marginal conservation residual."
        ),
        QuantityDefinition(
            "Step size",
            category: .optimization,
            summary: "The global exploration scale σ adapted by CMA-ES at each generation: grows while the search moves steadily downhill and shrinks as it narrows onto a minimum."
        ),

        // MARK: Uncertainty & Statistics
        QuantityDefinition(
            "Mean",
            category: .uncertainty,
            aliases: ["Known point", "Known points"],
            summary: "Posterior mean prediction of a Gaussian process or candidate belief, anchored at the known observed training points."
        ),
        QuantityDefinition(
            "Variance",
            category: .uncertainty,
            aliases: ["Variance before", "Variance after", "Variance removed"],
            summary: "Posterior predictive variance (squared standard deviation) quantifying remaining uncertainty in a surrogate or candidate belief, and how much variance new sensor measurements eliminated."
        ),
        QuantityDefinition(
            "Monte Carlo",
            category: .uncertainty,
            aliases: ["Scrambled Sobol", "Samples"],
            summary: "Estimation error versus sample count comparing standard pseudorandom Monte Carlo against scrambled Sobol quasi-Monte Carlo low-discrepancy sequences, which converge faster on smooth integrands."
        ),
        QuantityDefinition(
            "Evidence of a stall",
            category: .uncertainty,
            aliases: ["Evidence needed to stop", "Stopped early"],
            summary: "Log betting e-value accumulated by an anytime-valid e-process watching whether optimization has stalled. Crossing the Ville threshold -ln(alpha) justifies stopping immediately at any iteration without inflating false-stop risk."
        ),
        QuantityDefinition(
            "Best value, centre of the interval",
            category: .uncertainty,
            aliases: ["Best value, half-width of the interval", "Half-width", "Half-width of its interval", "Half-width of the band", "Half-width of its band", "Coverage of the surrogate's band"],
            summary: "Center and radius of an anytime confidence sequence or conformal prediction band around an estimate, together with the empirical coverage rate verifying how often true values fall inside the band."
        ),
        QuantityDefinition(
            "Chance of too much drift",
            category: .uncertainty,
            aliases: ["Estimated chance", "Chance by the multilevel estimate", "Its levels", "Earthquake", "Earthquakes used", "Earthquakes over the limit", "Error allowed", "Confidence"],
            summary: "Seismic fragility probability that inter-storey drift exceeds its limit across ground motions, tracked sequentially with an anytime-valid confidence radius and cross-checked by multilevel Monte Carlo."
        ),
        QuantityDefinition(
            "Share of cases not in the tail",
            category: .uncertainty,
            aliases: ["Corner", "Corners of the fluid band"],
            summary: "The confidence level β defining a conditional value-at-risk (CVaR) worst-case tail (for example β = 0.90 averages the worst 10% of cases), or the extreme corners of an uncertain physical-property box."
        ),

        // MARK: Numerics & Solvers
        QuantityDefinition(
            "Temperature",
            category: .numerics,
            summary: "Scalar temperature field evolving under the discrete sparse heat-diffusion Laplacian across frames."
        ),
        QuantityDefinition(
            "Concentration of v",
            category: .numerics,
            summary: "Local concentration of the autocatalytic chemical species v in the coupled Gray-Scott reaction-diffusion system."
        ),
        QuantityDefinition(
            "Function",
            category: .numerics,
            aliases: ["Chebyshev fit", "Derivative of the fit", "f = sin 3x exp(-x²/4)", "f′", "f″"],
            summary: "An analytic test function alongside its adaptive Chebyshev polynomial approximation, spectral derivative, or exact first and second forward-mode automatic derivatives."
        ),
        QuantityDefinition(
            "Eigenvalue",
            category: .numerics,
            aliases: ["Mode", "Modes"],
            summary: "Characteristic frequencies or spatial standing-wave eigenmodes of the discrete symmetric Laplacian or structural vibration operator."
        ),
        QuantityDefinition(
            "Full solve",
            category: .numerics,
            aliases: ["Randomized", "Relative error of the rank-8 matrix", "Number"],
            summary: "Leading singular values computed by an exact SVD versus a seeded randomized range-finder sketch, plus the relative Frobenius or spectral approximation error of the low-rank reconstruction."
        ),
        QuantityDefinition(
            "Power",
            category: .numerics,
            aliases: ["Cycles in the window"],
            summary: "Spectral power density at each integer frequency bin (cycles per observation window) from a real fast Fourier transform."
        ),
        QuantityDefinition(
            "Verlet",
            category: .numerics,
            aliases: ["Euler"],
            summary: "Total mechanical energy along an orbital trajectory comparing symplectic Velocity Verlet (which preserves a shadow Hamiltonian with bounded oscillation) against explicit forward Euler (which drifts systematically)."
        ),
        QuantityDefinition(
            "CG",
            category: .numerics,
            aliases: ["MINRES", "GMRES", "Steps of CG", "Steps of MINRES", "Restarts of GMRES", "Restart", "Unknowns"],
            summary: "Relative linear-system residual histories for three Krylov subspace solvers—Conjugate Gradient (SPD), MINRES (symmetric indefinite), and restarted GMRES (general non-symmetric)—on a sparse system of the stated number of unknowns."
        ),
        QuantityDefinition(
            "Sector",
            category: .numerics,
            aliases: ["Sectors", "Harmonic", "Size"],
            summary: "Cyclic-symmetry indices around a periodic ring and the corresponding Fourier harmonic modes that block-diagonalize the circulant stiffness operator."
        ),
        QuantityDefinition(
            "Iterations",
            category: .numerics,
            aliases: ["Iteration", "Iterations run", "Step", "Steps", "Escape iteration", "Converged", "Steady", "All steady", "Time", "Time step"],
            summary: "Iterative solver step counts, time-integration step size, Mandelbrot escape iteration count, and flags indicating whether the primal-dual or steady-state flow march converged within its budget."
        ),
        QuantityDefinition(
            "Relative gap",
            category: .numerics,
            aliases: ["Error of equilibrium", "Error of equilibrium after pruning", "Error of the gradient"],
            summary: "Numerical solver residuals: primal-dual optimality gap in truss layout optimization, force-balance equilibrium residual at nodes, or adjoint-versus-finite-difference gradient mismatch."
        ),
        QuantityDefinition(
            "Plain staggering converges",
            category: .numerics,
            aliases: ["Aitken converges", "Aitken reaches further"],
            summary: "Convergence flags comparing unrelaxed partitioned coupling against Aitken dynamic under-relaxation across increasing added-mass ratios."
        ),
        QuantityDefinition(
            "Lyapunov matrix 11",
            category: .numerics,
            aliases: ["Lyapunov matrix 12", "Lyapunov matrix 22", "Level of the stable region", "Stable region", "Stable region of the hero", "Rate"],
            summary: "Entries of the 2x2 positive-definite Lyapunov quadratic form V(x) = xᵀPx and its sublevel contour certifying a provably invariant region of attraction in angle-and-rate phase space."
        ),
        QuantityDefinition(
            "Weight",
            category: .numerics,
            summary: "Numerical quadrature weight assigned to an interior integration point inside a CutFEM cell."
        ),

        // MARK: Verification & Evidence
        QuantityDefinition(
            "Evidence",
            category: .evidence,
            unitHint: "evidence",
            aliases: ["Evidence for the winner", "Evidence for the optimum", "Evidence for the path"],
            summary: "Conservative epistemic rank assigned by FrankenSim's evidence algebra: estimated (0), validated (1), or verified (2). A composed result never rises above its weakest required ingredient."
        ),
        QuantityDefinition(
            "Verified",
            category: .evidence,
            unitHint: "yes/no",
            aliases: ["Certified", "Optimum proven", "Optima proven", "Optimum verified", "Path verified", "Proven stable", "Decay rate enclosed there", "Every point stable", "Every point within the Voigt bound", "Stiffness falls with porosity", "The solid is stiffest for its weight", "Stable", "Within the bound", "The two agree", "Every bar passes"],
            summary: "Boolean proof or admissibility predicates stating whether an outward-rounded interval enclosure, Lyapunov/SOS stability certificate, Voigt bound, or structural sizing check passed."
        ),
        QuantityDefinition(
            "Proven remainder width",
            category: .evidence,
            aliases: ["Order", "The function is never below", "The function is never above"],
            summary: "Width of the outward-rounded Taylor-model remainder interval as polynomial order increases, together with the certified global lower and upper bounds enclosing the function over its interval."
        ),
        QuantityDefinition(
            "Optimum at least",
            category: .evidence,
            aliases: ["Optimum at most", "Path at least", "Path at most"],
            summary: "Outward-rounded lower and upper enclosure endpoints certifying the true global optimum or critical-path volume from rigorous duality and interval arithmetic."
        ),
        QuantityDefinition(
            "Accurate",
            category: .evidence,
            unitHint: "yes/no",
            aliases: ["All accurate", "Stable range", "Share in the stable range", "Credible", "Largest error", "Smallest error", "Operating points", "Profiles"],
            summary: "FlowCert verification criteria across operating points: a point is Accurate only when it converged to steady state within tolerance, Stable when relaxation time stays in the safe LBM regime, and Credible when both hold."
        ),
        QuantityDefinition(
            "Every simplification holds",
            category: .evidence,
            unitHint: "yes/no",
            aliases: ["Largest proven error", "Largest checked error", "Check status", "Checks", "Refused simplifications", "Certificates not finite", "Certificates negative", "Refused comparisons", "Empty shapes agreed", "Checks over their bound", "Threshold mismatches"],
            summary: "Certifying-the-certifier audit counters for GrammarForge: independently re-measuring every simplified CSG program against its claimed error bound and counting any refusals or exceedances."
        ),
        QuantityDefinition(
            "Drift check, low word",
            category: .evidence,
            aliases: ["Drift check, high word"],
            summary: "The low and high 32-bit halves of the 64-bit replay sentinel hash carried alongside the TrussPath certificate to detect silent numerical drift."
        ),

        // MARK: Coordinates & Packet
        QuantityDefinition(
            "x",
            category: .coordinates,
            aliases: [
                "y", "z", "x before", "y before", "x after", "y after",
                "x of the best", "y of the best", "x of the centre", "y of the centre",
                "x of the middle", "y of the middle", "z of the middle",
                "x of the normal", "y of the normal", "x over chord", "y over chord",
                "Force box from x", "Force box from y", "Force box to x", "Force box to y",
                "Window from", "Window to", "Picture from", "Picture to",
            ],
            summary: "Spatial or parameter-space coordinates (before/after deformation, cell centers, edge midpoints, surface normals, chord-normalized airfoil coordinates, or bounding-box limits)."
        ),
        QuantityDefinition(
            "Corner & normal coordinates",
            category: .coordinates,
            aliases: [
                "x of corner 1", "y of corner 1", "z of corner 1",
                "x of corner 2", "y of corner 2", "z of corner 2",
                "x of corner 3", "y of corner 3", "z of corner 3",
                "x of normal 1", "y of normal 1", "z of normal 1",
                "x of normal 2", "y of normal 2", "z of normal 2",
                "x of normal 3", "y of normal 3", "z of normal 3",
            ],
            summary: "Vertex positions and outward unit surface normals for each of the three corners of an extracted triangle facet."
        ),
        QuantityDefinition(
            "Node",
            category: .coordinates,
            aliases: ["Nodes", "From node", "To node", "Station", "Stations"],
            summary: "Discrete structural joints, mesh nodes, bar endpoint indices, or axial stations along a pouring vessel profile."
        ),
        QuantityDefinition(
            "Layout version",
            category: .coordinates,
            aliases: [
                "Format", "Seed", "Numbers", "Frames", "Pixels of the view", "Points of the curve",
                "Evidence version", "Search version", "Stage that failed", "Word",
                "Start of the layout", "Start of the sizing", "Start of the history",
                "Start of the fragility", "Start of the design", "Unused",
            ],
            summary: "Self-describing packet metadata emitted by the Rust kernel: wire schema version, deterministic seed, section offsets, array lengths, diagnostic words, or reserved slots that keep decoding strictly checked."
        ),
    ]

    private static let byNormalizedName: [String: QuantityDefinition] = {
        var table = [String: QuantityDefinition]()
        for def in definitions {
            table[normalize(def.term)] = def
            for alias in def.aliases {
                table[normalize(alias)] = def
            }
        }
        return table
    }()

    /// Looks up the explicit definition for a quantity name shown in any result.
    /// Returns `nil` when no definition exists (never fabricates a generic fallback).
    static func definition(for name: String) -> QuantityDefinition? {
        let key = normalize(name)
        if let exact = byNormalizedName[key] {
            return exact
        }
        // Multi-set table columns append a 1-based set number (for example "Mode 1", "Loop 2").
        if let space = key.lastIndex(of: " "),
           let index = Int(key[key.index(after: space)...]), index >= 1
        {
            let base = String(key[..<space])
            if let matched = byNormalizedName[base] {
                return matched
            }
        }
        return nil
    }

    static func filtered(query: String, category: QuantityDefinition.Category? = nil) -> [QuantityDefinition] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return definitions.filter { def in
            let categoryMatches = category == nil || def.category == category
            guard categoryMatches else { return false }
            guard !needle.isEmpty else { return true }
            if def.term.localizedCaseInsensitiveContains(needle)
                || def.summary.localizedCaseInsensitiveContains(needle)
                || def.category.rawValue.localizedCaseInsensitiveContains(needle)
            {
                return true
            }
            return def.aliases.contains { $0.localizedCaseInsensitiveContains(needle) }
        }
    }

    private static func normalize(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }
}
