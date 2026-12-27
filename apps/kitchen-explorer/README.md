# Kitchen Explorer

Zero-dependency static verification dashboard for all 19 commercial kitchen
appliance and process families plus coupled full-kitchen shift benchmarks.

**Not public at the moment.** The page is written for `frankensim.org/kitchen-tests/`,
but that address forwards to the [Kitchen Lab](https://frankensim.org/kitchen-lab/)
(checked on 2026-12-27). To see it, follow the commands at the end of this file.

On **Limits & Status**, choose **Download kitchen input (JSON)**. Drop the
file in the [local Kitchen Lab](../kitchen-lab/README.md) request panel
or run the command shown on the page in the download folder.
Eight families have scheduled operating days. The other eleven use appliance
assemblies for checking layout, connected loads and fixture directions. They
have no operating schedule or cooking result. For the fryer example, use
`frankensim kitchen-run commissary_fried_3200.request.json results`.
Open `results/kitchen_run.json` to see energy use. **Download family data**
provides the evidence behind the tabs. The example has its own operating
schedule and rates, and does not reproduce the grading experiment.

## Regulatory Scope (Non-Waivable)

> **PreOperationalDesignScreen / NoRegulatoryCertification**
>
> Outputs published by `apps/kitchen-explorer` are pre-operational engineering design
> screens computed from first-principles physics. They are not regulatory HACCP
> certification, health-department variance approval, or a substitute for calibrated
> physical probes.

## Architecture

- Zero npm, zero bundler, zero external CDN/font/script dependencies.
- Static assets: `index.html`, `styles.css`, `app.js`, `js/{store,charts,overview,family,shift,method,decisions,provenance}.js`.

## Subsystem Origin

| Subsystem | Origin | Where | Notes |
| --- | --- | --- | --- |
| Appliance & shift benchmark scores | core solve | Committed `kitchengrade` JSON receipts on `origin/main` | Read-only static presentation of receipts produced by `fs-cli` / physics crates |
| Dashboard views & charts | scripted | `apps/kitchen-explorer/js/*.js` | Pure static rendering and badge recomputation from receipt numbers; no browser physics stepping |
| Static build & redaction publisher | scripted | `apps/kitchen-explorer/tools/{build,publish,serve}.py` | Deterministic bundler and Law V-L16 private-name/path audit |
- `tools/build.py`: reads strictly committed git state (`git show origin/main:<path>` by
  default, `--ref <ref>` for another commit, or `--fixture-dir <dir>` for isolated tests)
  and recomputes every family/shift badge (`inside | mixed | off | ungraded`) purely from
  raw `kitchengrade` receipt numbers: the loose ruler decides pass or fail, the strict ruler
  separates inside from mixed (`judge_family` in `tools/build.py`).
- `tools/publish.py`: stages the public bundle, strips designated internal /
  non-redistributable clip refs, and hard-fails (exit code `!= 0`) if any private-name
  regex, local host path (`/Users/...`, `/home/...`, `C:\...`), PII, API token, or
  Law V-L16 OEM brand token matches any staged file.

## Commands

```bash
# Build from committed origin/main state (never reads dirty working tree)
python3 apps/kitchen-explorer/tools/build.py --ref origin/main --out apps/kitchen-explorer/data

# Stage & audit public bundle with a private-names policy file
python3 apps/kitchen-explorer/tools/publish.py \
  --src apps/kitchen-explorer \
  --data apps/kitchen-explorer/data \
  --out /tmp/kitchen-explorer-staged \
  --private-names /path/to/private-names.txt

# Preview locally
python3 apps/kitchen-explorer/tools/serve.py --dir /tmp/kitchen-explorer-staged --port 8787

# Run automated pure-Python test suite
python3 -m unittest -v apps/kitchen-explorer/tools/test_build_and_publish.py
```
