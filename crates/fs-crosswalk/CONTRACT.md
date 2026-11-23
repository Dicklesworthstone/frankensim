# CONTRACT: fs-crosswalk

Regulatory vocabulary crosswalk (plan addendum, Proposal 12): maps
evidence-package fields onto the regulator's existing standards language.

## Purpose and layer

Layer UTIL (pure data + audit; no dependencies). It owns risk R9
(standards-body latency): every field is mapped or explicitly flagged, so the
package doubles as internal-QA / B2B diligence collateral regardless of
standards-body pace. `CROSSWALK_VERSION = 7` identifies this vocabulary and
`SUPPORTED_PACKAGE_FORMAT = 9` makes package compatibility explicit without a
dependency cycle.

## Public types and semantics

- `PackageConcept` (12) — the evidence-package fields (three colors,
  certificate including its portable semantic witness when present, falsifier
  log, regime tag, anchoring dataset, provenance (including the optional exact
  source-manifest citation), Merkle
  root, signature, re-verified claim origin, and authenticated waiver
  authorization); `Standard` (5) — ASME V&V 10 / 20 / 40, FAA/EASA CbA, and
  `FoodservicePreOperationalDesignScreen` (commercial foodservice pre-operational
  design screen referencing ASTM Committee F26, ASHRAE 154, UL 710, FDA Food
  Code 2022, and USDA FSIS Appendix A under a non-waivable
  `PreOperationalDesignScreen / NoRegulatoryCertification` firewall).
  Both expose `ALL` and `label()`; `Standard::full_name()`.
- `CrosswalkEntry { concept, standard, counterpart }`; `Counterpart` is
  `Mapped { clause, note }` or `NoCounterpart { reason }`.
- `crosswalk()` — all 60 rows. `for_concept` / `for_standard` slices;
  `lookup(concept, standard)` — the single row.
- `audit() -> CrosswalkAudit` — every `(concept, standard)` pair must have
  exactly one row (mapped or an explicit no-counterpart); `ok()` iff no gaps.
- `to_json()` — deterministic machine-readable record carrying both the
  vocabulary version and supported package format.

## Invariants

- COMPLETENESS: all 12 × 5 = 60 pairs are covered; `mapped + no_counterpart ==
  60`, no gaps.
- HONESTY: a concept with no named counterpart in a standard is flagged
  `NoCounterpart` (with a reason), never force-mapped — the crosswalk contains
  real no-counterpart rows (content-addressed integrity across all standards;
  adversarial falsification logs in V&V 10/20; typed claim origins in V&V
  10/20; authenticated waivers in all ASME vocabularies and in the foodservice
  pre-operational design screen).
- HACCP / CERTIFICATION FIREWALL: every `FoodservicePreOperationalDesignScreen`
  row explicitly carries both `PreOperationalDesignScreen` and
  `NoRegulatoryCertification`, and names zero commercial kitchen OEM brands.

## Error model

Total functions; no panics.

## Determinism class

Fully deterministic: a pure `const` table; `to_json` reproduces byte-for-byte.

## Cancellation behavior

None.

## Unsafe boundary

None. `#![deny(unsafe_code)]` via the workspace lint.

## Feature flags

None.

## Conformance tests

`tests/crosswalk.rs` (Proposal 12 + KM7.6): explicit package/vocabulary
compatibility versions (`CROSSWALK_VERSION == 7`, `SUPPORTED_PACKAGE_FORMAT ==
9`); full coverage + no silent gaps (`60` entries across `5` standards); honesty
(explicit no-counterpart rows exist, verified-color does map); per-concept (×5)
and per-standard (×12) slices; representative validation, claim-origin, waiver,
and portable-witness decisions; mechanical verification of
`PreOperationalDesignScreen` and `NoRegulatoryCertification` on every
foodservice row plus zero OEM brand names; unique labels; deterministic JSON.

## Vocabulary v7: commercial foodservice pre-operational design screen on schema v9

Crosswalk vocabulary v7 adds `Standard::FoodservicePreOperationalDesignScreen`
while holding `SUPPORTED_PACKAGE_FORMAT = 9` unchanged so existing format-9
`.fspkg` bundles remain backward compatible. All 12 `PackageConcept` rows map
package provenance, kitchen geometry, thermophysical material cards,
conservation ledgers, uncertainty/conformal bounds, holdout calibration, and
no-claim disclosures onto ASTM Committee F26 (F1275, F1361, F1496, F1521,
F1704, F2144, F2861), ASHRAE 154, UL 710, FDA Food Code 2022 (section
3-501.14), and USDA FSIS Appendix A, with `MerkleRoot` and
`WaiverAuthorization` explicitly marked `NoCounterpart`. Every row carries the
non-waivable `PreOperationalDesignScreen / NoRegulatoryCertification` boundary.

## Vocabulary v6: source-manifest provenance on schema v9

Package format 9 adds an optional exact structural source-manifest identity to
the provenance object. The static crosswalk keeps this under `Provenance`: when
present, it strengthens traceability by naming the source inventory address
that the package root binds; when absent, no source-closure claim is implied.
The mapping does not establish that the manifest exists, is authentic, covers a
release, or actually produced the package. Those are external admission and
release-envelope questions.

## Vocabulary v5: portable certificate transport on schema v8 (historical basis)

Package format 8 adds a portable semantic witness to a source certificate.
The static crosswalk subsumes that envelope into `Certificate`: the raw bound
and its family-owned witness are one verification-evidence record in every
target vocabulary. Each certificate row explicitly states that this mapping
alone does not establish semantic re-verification. Only a successful
`fs-checker` plugin pass can establish that proof state.

## Vocabulary v4: authenticated concepts (historical basis)

Package format 6 introduced scientific claim origin and waiver authorization as
independently observable proof states. `ClaimOrigin` maps to
credibility-evidence traceability in ASME V&V 40 and analysis-data traceability
in FAA/EASA CbA; Estimated declarations, administrative waivers, and
waiver-dependent descendants do not establish this concept. V&V 10/20 have
explicit no-counterpart rows. `WaiverAuthorization` maps only to FAA/EASA's
approved deviations/limitations vocabulary. Signature rows refer specifically
to a policy-authenticated signature carrying release-purpose intent bound to
checker protocol, package root, and semantic-checker context. This mapping does
not establish checker admission and does not claim signer identity, role,
authorization, or authorship.

## Package-grounded coverage (owned by fs-package)

This crate provides ONLY the static concept↔standard MAPPING — never coverage.
Judging which mapped concepts are actually PRESENT in a verified package
(`package_presence`, `package_presence_with`, `PackagePresenceReport`,
`PackageCoverageReport`, and the `Covered`/`MappedButAbsent` verdicts) lives in
`fs-package` (see its CONTRACT, bead qmao.6.1), which consumes this table. None
of that API exists in fs-crosswalk; this section previously described it here by
mistake.

## No-claim boundaries

- The mappings are a FIRST-PARTY engineering reading of the standards to frame
  the artifact — NOT an official ASME/FAA/EASA determination. The kill
  criterion (R9) is market: if no auditor engages the machine-checkable format
  even as supplementary evidence in the first regulated-vertical cycle, the
  package stays internal-QA / B2B collateral and crosswalk investment pauses.
- This crate is DATA + audit; it does not parse a package or drive the checker
  (fs-package / fs-checker do). A tool that renders a package AS a given
  standard's evidence dossier is a downstream consumer.
- A mapped waiver authorization means only that the configured policy accepted
  the bounded exception through the recorded day. It does not identify a
  responsible person and is not a certificate, validation result, or proof of
  the waived claim.
- Clause references are indicative concept names, not verbatim clause numbers
  (which move between standard editions); the crosswalk is versioned so it can
  track a specific edition.
- `Standard::FoodservicePreOperationalDesignScreen` is strictly a
  `PreOperationalDesignScreen` / `NoRegulatoryCertification` engineering mapping.
  It is never an operational HACCP plan, FDA Food Code 2022 or USDA FSIS
  Appendix A compliance approval, UL 710 listing, ASHRAE 154 code sign-off, or
  accredited ASTM Committee F26 laboratory certification.
