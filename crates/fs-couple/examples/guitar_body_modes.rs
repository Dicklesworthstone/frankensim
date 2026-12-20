//! Original Esteso plan and vertical displacement report for shell tables
//! that predate explicit force ports. Both formats run one shell reduction.
#[path = "shell_body_modes/analysis.rs"]
mod analysis;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: guitar_body_modes ASSEMBLY.tsv PACK_DIR [--modes N] [--fmin HZ] [--fmax HZ] [--omega RAD_S] [--shapes PATH]".into());
    }
    // The plan gives no saddle station. Infer x from the centre of the
    // 313–356 mm gap between axis strips. Hole pitch is 11.7 mm across
    // 58.5 mm. The ordering of the two outer strings is unknown.
    let plan = analysis::PlanarSurvey {
        schema: "frankensim.guitar-shell-assembly.v1",
        driven_part: "top",
        points_m: &[
            ("outer string, -y side", [0.3345, -0.02925]),
            ("G string position", [0.3345, 0.00585]),
            ("outer string, +y side", [0.3345, 0.02925]),
        ],
        shape_columns: 12,
    };
    analysis::run(args, Some(plan))
}
