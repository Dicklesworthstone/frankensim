//! Inspect the duct layout of one .fsim description.
#![deny(unsafe_code)]

use aeroacoustic::packet;

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("Expected a .fsim file")?;
    let header = packet::load_fsim(
        &std::fs::read_to_string(path).map_err(|e| e.to_string())?,
        0,
    )?;
    println!(
        "{} axial cells, {} side ports, {} probe columns",
        header[5], header[7], header[4]
    );
    Ok(())
}
