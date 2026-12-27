//! An operator's own kitchen, screened in the browser (bead `frankensim-hzfis.17`).
//!
//! `kitchen-run` (with the month's bill when the request carries a schedule and a tariff) and
//! `kitchen-whatif`, compiled for wasm32 from fs-cli's own source files, unchanged: the modules
//! below are those files, so the browser and the `frankensim` binary run the same code. JSON goes
//! in and the report JSON and `report.html` come out; nothing is read from or written to a disk
//! and nothing is sent anywhere. The food cards the kitchen uses are compiled in
//! (`kitchen_food::EMBEDDED_FOOD_CARDS`, bead `frankensim-jm0o9.2.2`), so fried and cooked loads
//! run here; a request that names any other file (a climate CSV, a reference record, a card the
//! build does not carry) is refused by the module that reads it, with the file named.

#![forbid(unsafe_code)]
// The CLI wrappers (`run`) of the included modules are not called here.
#![allow(dead_code)]

#[path = "../../../../crates/fs-cli/src/cli_output.rs"]
mod cli_output;
use cli_output::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

#[path = "../../../../crates/fs-cli/src/json_read.rs"]
mod json_read;
#[path = "../../../../crates/fs-cli/src/kitchen_appliance.rs"]
mod kitchen_appliance;
#[path = "../../../../crates/fs-cli/src/kitchen_capex_demand.rs"]
mod kitchen_capex_demand;
#[path = "../../../../crates/fs-cli/src/kitchen_cfd_tables.rs"]
mod kitchen_cfd_tables;
#[path = "../../../../crates/fs-cli/src/kitchen_cold.rs"]
mod kitchen_cold;
#[path = "../../../../crates/fs-cli/src/kitchen_cook_yield.rs"]
mod kitchen_cook_yield;
#[path = "../../../../crates/fs-cli/src/kitchen_cooling.rs"]
mod kitchen_cooling;
#[path = "../../../../crates/fs-cli/src/kitchen_delivery.rs"]
mod kitchen_delivery;
#[path = "../../../../crates/fs-cli/src/kitchen_food.rs"]
mod kitchen_food;
#[path = "../../../../crates/fs-cli/src/kitchen_heat.rs"]
mod kitchen_heat;
#[path = "../../../../crates/fs-cli/src/kitchen_ops.rs"]
mod kitchen_ops;
#[path = "../../../../crates/fs-cli/src/kitchen_recipe.rs"]
mod kitchen_recipe;
#[path = "../../../../crates/fs-cli/src/kitchen_run.rs"]
mod kitchen_run;
#[path = "../../../../crates/fs-cli/src/kitchen_rush.rs"]
mod kitchen_rush;
#[path = "../../../../crates/fs-cli/src/kitchen_vent.rs"]
mod kitchen_vent;
#[path = "../../../../crates/fs-cli/src/kitchen_whatif.rs"]
mod kitchen_whatif;
#[path = "../../../../crates/fs-cli/src/live.rs"]
mod live;

use fs_scenario::kitchen::write_canonical_json;

/// The bytes `frankensim kitchen-run <request> <out_dir>` writes as `kitchen_run.json`.
///
/// # Errors
/// kitchen-run's refusal of the request, word for word.
pub fn run_report(request: &str) -> Result<String, String> {
    let report = kitchen_run::screen_request(request)?;
    write_canonical_json(&report).map_err(|e| e.to_string())
}

/// The bytes `frankensim kitchen-whatif <request> <changes> <out_dir>` writes as
/// `kitchen_whatif.json` and `report.html`.
///
/// # Errors
/// kitchen-whatif's refusal of the request or the change set, word for word.
pub fn whatif_report(request: &str, changes: &str) -> Result<(String, String), String> {
    let w = kitchen_whatif::whatif(request, changes)?;
    let json = write_canonical_json(&w.json).map_err(|e| e.to_string())?;
    Ok((json, w.html))
}

#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::prelude::*;

    /// `kitchen_run.json` for one request.
    ///
    /// # Errors
    /// The refusal, as a JS `Error` whose message is kitchen-run's.
    #[wasm_bindgen(js_name = kitchenRun)]
    pub fn kitchen_run(request: &str) -> Result<String, JsError> {
        super::run_report(request).map_err(|e| JsError::new(&e))
    }

    /// kitchen-whatif's two files.
    #[wasm_bindgen]
    pub struct WhatIfReport {
        json: String,
        html: String,
    }

    #[wasm_bindgen]
    impl WhatIfReport {
        /// `kitchen_whatif.json`.
        #[wasm_bindgen(getter)]
        pub fn json(&self) -> String {
            self.json.clone()
        }

        /// `report.html`.
        #[wasm_bindgen(getter)]
        pub fn html(&self) -> String {
            self.html.clone()
        }
    }

    /// kitchen-whatif on a request and a change set.
    ///
    /// # Errors
    /// The refusal, as a JS `Error` whose message is kitchen-whatif's.
    #[wasm_bindgen(js_name = kitchenWhatIf)]
    pub fn kitchen_whatif(request: &str, changes: &str) -> Result<WhatIfReport, JsError> {
        let (json, html) = super::whatif_report(request, changes).map_err(|e| JsError::new(&e))?;
        Ok(WhatIfReport { json, html })
    }
}
