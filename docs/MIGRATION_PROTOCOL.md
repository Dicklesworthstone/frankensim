# Pairing-Family Migration Protocol (`frankensim-rc-1109-root-3gc12.9.1`)

Governs family-by-family migration of legacy hand-coupled modules onto the
frozen `fs-ports::Component` v1 composition kernel (`docs/COMPONENT_CONTRACT_V1.md`).

## 1. Owner Retention & Deletion Rulings (Binding)

- **Default retention (Owner ruling, 2026-11-11, recorded on `.6.1` / `.9.1`):**
  Legacy hand-coupled modules in `fs-couple` are retained as regression
  references for the composition kernel rather than deleted upon equivalence.
  A family migration closes once the composed `fs-system::System` graph agrees
  with the legacy module within a justified bound and the comparison test is
  committed on `main`.
- **When deletion is requested (AGENTS.md RULE 1 & Operating Rule 5):**
  No file is ever deleted without express written owner permission naming the
  deletion list (paths + line counts) alongside passing kernel-equivalence
  evidence. Any commit that removes legacy code lowers `enumeration-ratchet.json`
  in the same commit via `cargo run -p xtask -- generate-enumeration-ratchet`.

## 2. Per-Family Migration Checklist

Each Track `.9` bead (`.9.2`–`.9.7`) produces:

1. **Composition map:** exact `fs_ports::Component` v1 owners, connections /
   junctions / transformers / mapped field transfers, and card packs replacing
   the bespoke stepping loop.
2. **Kernel equivalence tests:** existing family tests re-run on the composed
   `fs_system::System` graph, asserting trajectory agreement against the legacy
   module with the bound and its numerical cause documented (bitwise where
   arithmetic order matches; step-order or tolerance-bounded otherwise).
3. **Moved-symbols entry:** append old-path -> new-Component / assembly rows to
   `docs/MIGRATION_MOVED_SYMBOLS.tsv`.
4. **Migration ledger row:** append one compact JSON object line to
   `data/validation/migration_ledger.jsonl` recording `bead`, `family`,
   `legacy_paths`, `lines_before`, `lines_after`, `tests_before`, `tests_after`,
   `max_deviation`, `deviation_unit`, `retention_status` (`retained_as_oracle`
   or `deleted_with_owner_approval`), and `ratchet_with_fns`.
5. **Same-binary byte controls (Operating Rule 6):** if a migration touches any
   code path reached by `music_render`, record a same-binary A/B on identical
   inputs before and after and commit updated controls naming both commit hashes.
