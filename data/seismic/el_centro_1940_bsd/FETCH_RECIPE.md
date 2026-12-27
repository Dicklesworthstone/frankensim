# Recorded Ground-Motion Fetch & Verification Recipe (`frankensim-rc-1109-root-3gc12.29.14`)

This pack ships the BSD-3-Clause licensed Peknold El Centro 1940 NS record (`el_centro_1940_ns.at2`) directly so offline verification and `frankensim study examples/marquee/seismic-frame-recorded.fsim` run out of the box with zero network dependency.

For full multi-station hazard ensembles (e.g. FEMA P695 far-field / PEER NGA-West2 / CESMD suites whose terms forbid third-party redistribution), download the `.AT2` files directly under your own archive licence and declare a `frankensim.seismic.ground-motion-pack.v1` manifest.

## 1. Re-verifying the bundled BSD-3-Clause record

```bash
curl -fsSL \
  https://raw.githubusercontent.com/peer-open-source/opensees-gallery/fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2/content/en/examples/Example3/elCentro.AT2 \
  -o /tmp/elCentro.AT2
# Upstream byte count = 16031, SHA-256 = e096f0458ae7565ac8e9fac80eda018e4715a357ea4c14504ce1cfa6556c53a6
shasum -a 256 /tmp/elCentro.AT2
# Normalized with single terminal LF -> 16032 bytes:
# SHA-256 = e9ae5a8c2163c28a2e52f29f8b363e2f19a3eac400e61ff73c547f8eb309b6ab
# BLAKE3  = 2cb578f16a0be9bdae11d660f3b54884ca9788045414af680ab77be3adab4b9f
```

## 2. Adding multi-station PEER NGA-West2 / CESMD records

1. Download the desired horizontal components in PEER `.AT2` format (`ACCELERATION TIME SERIES IN UNITS OF G`, `NPTS=..., DT=... SEC`) from:
   - PEER NGA-West2: <https://ngawest2.berkeley.edu/>
   - Center for Engineering Strong Motion Data (CESMD): <https://www.strongmotioncenter.org/>
2. Compute the BLAKE3 digest of each downloaded `.AT2` file (`b3sum *.AT2`) and SHA-256 (`shasum -a 256 *.AT2`).
3. Create a `pack.json` with:
   - `"schema": "frankensim.seismic.ground-motion-pack.v1"`
   - `"source"`: exact archive URL / search query / date
   - `"license"`: explicit licence identifier (packs without a non-empty `license` field are refused fail-closed)
   - `"motions"`: one entry per component with `"format": "peer-at2"`, `"units": "g"`, `"station"`, `"event"`, `"component"`, `"blake3"`, and `"scaling"` (`factor`, `pga_g`, or `psa_g`).
4. Point your `.fsim` study's `(motions :pack "<path/to/pack.json>" :dt-substeps 1)` at the new manifest and run `frankensim study`.
