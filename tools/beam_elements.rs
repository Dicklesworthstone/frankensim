---
[package]
edition = "2024"

[dependencies]
fs-plate = { path = "../crates/fs-plate" }
---
#![forbid(unsafe_code)]
//! Batch export of 3-D Timoshenko elements for offline reduced assemblies.
//! Each line in SI: p0, p1, section z, E, G, rho, A, Iy, Iz, J, Ay, Az.
//! Each response: K then M (12x12 row-major f64, little endian). Endpoints
//! carry three translations followed by three infinitesimal rotations.
use fs_plate::shell::stiffened::{
    BeamSection,
    timoshenko::{BeamKind, ShearAreas, segment_matrices},
};
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Consume the request before writing a larger response so neither
    // pipe can stall the other. Limit input for offline batches.
    let mut batch = String::new();
    io::stdin().take(1 << 20).read_to_string(&mut batch)?;
    if batch.len() >= 1 << 20 {
        return Err("beam batch must be smaller than 1 MiB".into());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in batch.lines() {
        let row = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        if row.len() != 18 || !row.iter().all(|x| x.is_finite()) {
            return Err("expected 18 finite values per segment".into());
        }
        let section = BeamSection {
            young_pa: row[9],
            shear_pa: row[10],
            density_kg_m3: row[11],
            area_m2: row[12],
            iy_m4: row[13],
            iz_m4: row[14],
            torsion_m4: row[15],
        };
        let kind = BeamKind::Timoshenko(ShearAreas {
            y_m2: row[16],
            z_m2: row[17],
        });
        let (k, m) = segment_matrices(
            row[0..3].try_into()?,
            row[3..6].try_into()?,
            row[6..9].try_into()?,
            section,
            kind,
        )
        .map_err(|e| format!("invalid segment: {e:?}"))?;
        for value in k.into_iter().chain(m) {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
