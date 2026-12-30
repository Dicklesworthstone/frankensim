# Reader notes, blind prediction 3 (sealed)

## Source used
The author manuscript deposited on HAL (hal-01024479v1, 21 pages, deposited
2014-07-17), downloaded from
https://hal.archives-ouvertes.fr/hal-01024479/file/Article-JVC_HAL.pdf. Copies are in
`sealed/downloads/c7/`: `hal.pdf`, the extracted `hal.txt`, and `p5.png`, a 150 dpi
render of the page that holds Table 1. The reader could not open the published SAGE
version, so any change between the manuscript and the journal version (for example in
the mass) is not checked.

## How each number was read
- **Frequencies (observations.csv):** taken from Table 1, "Identified modes of the
  35 cm x 40 cm x 2 mm free aluminum plate" (PDF page 5, printed page 4). The table has
  four row blocks: Mode, Frequency [Hz], Damping [Hz]. The text was extracted with
  `pdftotext -layout`, the page was rendered with `mutool draw` and read by eye, and a
  script checked that all 26 labels and frequencies in the CSV match the extracted text
  in the same order. The values in the table already rise with mode order.
- **Uncertainty:** left empty. The source gives no uncertainty per mode. It states only
  a frequency resolution of 0.125 Hz (PDF page 4, text lines 126-127). Half of that,
  0.0625 Hz, is the smallest bound anyone could defend. Air loading, the suspension and
  the ±0.1 mm tolerance matter far more.
- **Shape labels:** the source's (m,n) pairs, copied as printed. The source does not
  say which index belongs to which plate axis. From the frequency order, the reader
  infers that the first index counts nodal lines across the 0.35 m side and the second
  counts them across the 0.40 m side, or the reverse. Compare by label only with care.
- **Measured damping (Table 1, the same source; measured, not computed):** values in Hz,
  defined as the imaginary part of the complex angular frequency (loss factor =
  alpha / (pi f)), in mode order 1..26:
  0.13, 0.37, 1.11, 0.49, 0.51, 1.17, 0.74, 0.73, 1.28, 1.29, 0.93, 1.32, 1.01, 1.33,
  1.71, 1.50, 1.19, 1.30, 1.74, 1.62, 1.61, 1.41, 1.43, 1.67, 2.11, 1.99.
  These are not part of the blind comparison.

## Whether K = 26 is the complete set of the first modes
The source says that 26 out-of-plane modes were identified over its measured band. It
does not say in so many words that these are the first 26. The reader's check: the
labels list every (m,n) pair with m, n in 0..5 except the three rigid-body pairs
(0,0), (1,0) and (0,1), up to the highest mode reported. Nothing that would fall inside
the band seems to be missing. Simple scaling of the (0,n) and (m,0) families puts
(0,6), (4,4), (3,5) and (5,2) above the last reported mode. On a 2 mm plate the first
in-plane mode lies far above the band (a few kHz at least), so the first 26 elastic
modes should all be out-of-plane. This is the reader's inference, not the source's
claim.

## Ambiguities and defects in the source
1. **The mass is inconsistent.** The text says the plate weighs 190.5 g. The nominal
   dimensions at the stated density of 2700 kg/m^3 give 756 g, and 190.5 g over the
   nominal volume gives 680 kg/m^3, which is impossible for aluminium. The measured
   frequencies fit a 2 mm aluminium plate (the order of magnitude was checked by the
   reader; no number goes in the spec), so the mass is most likely a typo or belongs to
   another specimen. The spec gives the mass as stated, marks the arithmetic, and says
   the source does not explain it.
2. **No alloy is named:** only "aluminum". E = 70 GPa, nu = 0.3 and rho = 2700 kg/m^3
   appear in the source's "Model characteristics" table (Table 2, PDF page 8) as model
   inputs, not as measured properties of this specimen.
3. **The tolerance is ambiguous:** "(± 0.1 mm)" follows the triple of dimensions; it is
   most likely the thickness tolerance. Note that ±0.1 mm on 2 mm is ±5 %, and plate
   bending frequencies scale with thickness.
4. **The laser model disagrees:** the text says "polytech OFV 303", while the Figure 1
   label says "Laser Polytec OFV 350". The spec says only "Polytec laser vibrometer".
5. **Bores:** "two tiny bores have been drilled out on one edge". Their size and
   position, and whether they go through the face or into the edge, are not stated.
6. **Test temperature** is not stated. The 295.15 K value comes from the thermoelastic
   model (Table 3, PDF page 15).
7. **Air:** the plate was tested in air, unbaffled. The paper computes the effects of
   air flow and acoustic radiation, but reports them as damping, not frequency shifts.

## The paper's own computed values (labelled COMPUTED; not given to the predictor)
- No table of computed natural frequencies appears in the manuscript.
- The paper's FE model: an in-house program with a 27-node solid (hexahedral) element,
  full Gauss integration, and a mesh of 30 x 30 x 3 elements (x, y, z) for the thermal
  model (Table 3). It uses E, nu and rho from Table 2.
- Computed results appear only in figures: air-flow damping (Fig. 5), acoustic radiation
  damping (Fig. 6), thermoelastic damping (Figs 7-8), and the thermoelastic frequency
  shift for several boundary conditions (Fig. 9). The reader did not digitise them.
- The text gives a computed coincidence frequency of about 5970 Hz for this plate.
  COMPUTED; it was left out of the spec because it is a frequency value.

## What was left out of the spec, and why
- Title, authors, journal, year, DOI and HAL id: instructions.
- Every frequency value, the frequency band (lowest to highest mode), the mode labels
  and their order, the damping values and the coincidence frequency: these are results
  or hints.
- The paper's FE element type and mesh: these are the paper's own model. They are not
  results, but they were left out to keep the prediction independent.
- The reader's completeness argument (above): it names mode labels. The spec says only
  that K is the first 26 elastic modes and that the measurement was out-of-plane only.

## Other files written by the reader
- `sealed/downloads/`: downloaded PDFs and text of every candidate examined (c2..c12, w1).
  Only `c7/` is the chosen source.
- `blind3/dl/w1/`, outside sealed/: two PDFs of rejected candidates (student
  slide decks), downloaded first. The dcg guard blocked moving them into sealed/, so
  copies were placed in `sealed/downloads/w1/` and the originals stay where they are.
  They are unrelated to the chosen source.

## Candidates examined and rejected (short)
- A 2023 operational modal analysis of a stainless steel plate on a sponge: the measured
  first mode is far below a plausible free-plate value, so the data quality is
  doubtful.
- A 2009 two-page note on a thick annular steel disc (free on a cushion): kept as a
  backup. Rejected because the steel is unnamed, E and rho are not given, and only 7
  out-of-plane plus 4 in-plane values are reported.
- A 2002 conference paper on an aluminium block: excellent ultrasonic E and nu and a
  measured mass, but only 3-4 symmetric flexural modes.
- A 2022 dataset of a 6082-T6 plate: raw time histories only, with no tabulated
  frequencies.
- Others: student slide decks, a 2018 thesis on centre-clamped Chladni plates, a 2023
  thesis on a pyroshock resonant plate (material unknown), an RUS paper on unnamed
  commercial samples, and a composite plate. All fail one or more requirements.

## Repository absence check
`rg -i` over `data/` for the authors' surnames, the DOI, the HAL id, "Damping analysis
of a free", "190.5 g", the dimension strings and the laser model found nothing related.
One number string matched, coincidentally, in instrument audio metadata. The source is
not in `data/vv-corpus/level-c/acquisition-log-v1.tsv`, which has 10 rows and no
structural modal entry except the Olson and Hazell clamped panel. A repo-wide `rg` for
the surname, the HAL id and the DOI also found nothing.
