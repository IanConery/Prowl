# Technical Runbook

I wrote this runbook so you can explore the results immediately, reproduce every dataset from free public archives, run custom shipwreck searches, execute all eight analysis notebooks, and verify the test suite from a clean terminal.

> **New to nautical, ocean-physics, or ML terminology?** Start with the [Plain-English Domain Primer & Glossary](domain_primer_and_glossary.md).

---

## 1. Zero-Install Quick Tour (Pre-Built Outputs)

If you want to inspect results before running any Python commands:

1. **Interactive Web Explorer (all 22 wrecks — 10 historical benchmarks + 12 unfound wrecks):**
   Open [`docs/explorer/index.html`](../docs/explorer/index.html) directly in any modern desktop browser (`Chrome`, `Firefox`, `Edge`, `Safari`). No local server or API key is required. Use the top bar to switch wrecks, scrub the storm/drift timeline, toggle the on-map legend layers (forward drift, backward evidence paths, 50%/80%/95% search contours, storm track, and confirmed wreck markers on benchmarks), or compare pure physics against the experimental crew-psychology overlay.
2. **Per-Wreck Dossiers & Maps:**
   Browse [`cases/missing/`](../cases/missing/). Each of the 12 unfound shipwrecks has its own folder containing:
   - `dossier.yaml` — cited archival inputs, hull dimensions, navigation uncertainty, and prior negative surveys
   - `README.md` — priority search coordinates, depth, area reduction, and why the physics place the wreck there
   - `search_contours.png` — static bathymetric contour chart
   - `search_map.html` — standalone interactive Leaflet map for that single wreck
3. **Executed Jupyter Notebooks:**
   Open [`notebooks/01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) through [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](../notebooks/08_hyperparameter_and_simulation_choices.ipynb) on GitHub, VS Code, or JupyterLab—every cell is pre-executed with charts and tables saved inline.

---

## 2. Local Python Environment Setup

I target **Python 3.11+** on Linux, macOS, or WSL2. No paid accounts, proprietary libraries, or API keys are used anywhere in the repository.

```bash
# Option A: Conda (matches my development environment)
conda create -n smd-drift python=3.11 -y
conda activate smd-drift
pip install -e ".[dev]"

# Option B: Standard Python venv
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify the installation by running the unit and integration test suite:

```bash
pytest -q
```

---

## 3. Reproducing All Raw & Processed Datasets (100% Free, No API Keys)

All processed catalogs (`data/processed/`), fitted model JSONs, and core environmental grids (`data/raw/environmental/`) are cached locally so searches run offline out of the box. To rebuild or re-download everything from authoritative public servers (NOAA NCEI, NOAA ERDDAP, NOAA CO-OPS, Copernicus/Open-Meteo ERA5, Ifremer Global Argo GDAC, U.S. IOOS Glider DAC, Natural Earth, and Wikimedia):

```bash
# 1. Fetch & build core bathymetry, coastlines, IBTrACS cyclones, AOML currents,
#    NOAA GDP drifter legs, and the 5,647-wreck multi-source catalog:
python scripts/reproduce_data.py

# 2. Fetch the 8 supplemental 3D water-column, storm-surge, non-U.S. coastal DEM,
#    colonial logbook (CLIWOC 2.1), and paleoclimate cyclone datasets (~20.2 MB):
python scripts/fetch_water_column_and_surge_data.py
```

If an external government ERDDAP server is temporarily slow, both scripts validate existing local files first and skip redundant downloads unless `--force` is passed.

---

## 4. Running Shipwreck Searches from the Command Line

Use [`scripts/run_search.py`](../scripts/run_search.py) to run the coupled `300`-particle forward drift + paired-wreck inverse verification + downstream backtracking engine on any YAML dossier (or all dossiers at once):

```bash
# Run a single missing-wreck dossier at the canonical 300-particle setting
python scripts/run_search.py cases/missing/ss_sylvia_l_ossa_1976 \
  --particles 300 \
  --seed 42 \
  --geojson data/processed/sylvia_l_ossa.geojson \
  --html data/processed/sylvia_l_ossa_map.html

# Run all 12 missing-wreck dossiers and export a combined GeoJSON + Leaflet HTML atlas
python scripts/run_search.py --all-missing \
  --particles 300 \
  --seed 42 \
  --geojson data/processed/missing_wrecks_search_polygons.geojson \
  --html data/processed/missing_wrecks_atlas.html

# Run all 10 withheld historical validation benchmarks
python scripts/run_search.py --all-benchmarks \
  --particles 300 \
  --html data/processed/historical_benchmarks_atlas.html

# Run a two-pass counterfactual comparison with the experimental captain/crew psychology layer
python scripts/run_search.py cases/experimental/queen_annes_revenge_1718.yaml \
  --particles 300 \
  --crew-psych compare
```

To add a new shipwreck case, copy any `cases/missing/<case_id>/dossier.yaml`, update the vessel dimensions, archival LKP, credibility tier, and optional downstream debris clue, and pass the new YAML path to `scripts/run_search.py`.

---

## 5. Running Validation & Benchmark Suites

To reproduce the out-of-sample benchmark numbers reported in [README.md](../README.md) and [Benchmarks & Data](benchmarks_and_data.md):

```bash
# 1. 10 withheld historical benchmarks (1622–2015) + 13 strictly blind NOAA AWOIS holdouts
python -c "
from src.models.validation import HistoricalBenchmarkRunner
runner = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=True)
exp = runner.generate_suite_report(runner.run_expanded(rng_seed=42))
blind = runner.generate_suite_report(runner.run_blind_paired_benchmark(rng_seed=42))
print('10 Historical Benchmarks:', {k: exp[k] for k in ('containment_rate_95_pct', 'containment_rate_80_pct', 'containment_rate_50_pct', 'mean_search_area_reduction_pct', 'mean_centroid_error_km')})
print('13 Blind AWOIS Holdouts :', {k: blind[k] for k in ('containment_rate_95_pct', 'mean_search_area_reduction_pct', 'mean_centroid_error_km')})
"

# 2. Refit and cross-validate the 78-wreck paired inverse backtracker (55 calibration / 10 curated withheld / 13 blind holdout)
python -c "
from src.models.inverse_backtracker import train_and_save_inverse_backtracker
m = train_and_save_inverse_backtracker()
print(m.metrics)
"
```

---

## 6. Rebuilding Case Folders, Web Explorer, Figures & Notebooks

Whenever physics modules, datasets, or hyperparameters change, run these four commands in order to keep every derived file synchronized:

```bash
# 1. Rebuild all 12 self-contained folders under cases/missing/<case_id>/ at 300 particles
python scripts/build_case_packages.py --particles 300 --seed 42

# 2. Rebuild the interactive 22-wreck web explorer (docs/explorer/index.html)
python scripts/build_web_explorer.py --missing-particles 300 --bench-particles 300

# 3. Regenerate all static PNG figures in docs/assets/
python scripts/generate_doc_figures.py --num-particles 300

# 4. Regenerate and execute notebooks 01 through 08 in place
python scripts/build_notebooks.py
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

---

## 7. Repository Directory Map

| Path | Role |
| :--- | :--- |
| [`README.md`](../README.md) | High-level overview, results summary, and visual tour for general readers |
| [`docs/domain_primer_and_glossary.md`](domain_primer_and_glossary.md) | Plain-English nautical, ocean-physics, and ML/statistics primer |
| [`docs/runbook.md`](runbook.md) | Operational guide for setup, data reproduction, CLI runs, and rebuilds |
| [`docs/methodology.md`](methodology.md) | Physical equations, residual ML architecture, and leak-free validation design |
| [`docs/benchmarks_and_data.md`](benchmarks_and_data.md) | Complete benchmark tables, hyperparameter sweeps, and dataset inventory |
| [`docs/explorer/index.html`](../docs/explorer/index.html) | Interactive 22-wreck Leaflet + time-slider browser application |
| [`cases/missing/`](../cases/missing/) | 12 self-contained unfound-shipwreck dossiers, static maps, and interactive maps |
| [`notebooks/`](../notebooks/) | 8 executed Jupyter notebooks (`01` EDA through `08` hyperparameter & simulation sweeps) |
| [`src/profiles/`](../src/profiles/README.md) | Vessel hull geometry, windage ratios, cargo density, and historical archetypes |
| [`src/modules/`](../src/modules/README.md) | Wind, currents, waves, storm surge, 3D water column, bathymetry, and sinking physics |
| [`src/models/`](../src/models/README.md) | Forward drift, foundering hazard, inverse verification, backtracking, and residual ML |
| [`src/ingest/`](../src/ingest/README.md) | YAML dossier validation, archival coordinate parsers, and navigation uncertainty priors |
| [`src/psychology/`](../src/psychology/README.md) | Experimental captain/crew crisis decision layer (`off` by default) |
| [`src/voyage/`](../src/voyage/README.md) & [`src/agents/`](../src/agents/README.md) | Optional colonial convoy route priors and offline archival text extractors |
| [`src/utils/`](../src/utils/README.md) | Geodesy, HPD contour metrics, and standalone HTML map rendering |
| [`tests/`](../tests/) | Automated `pytest` verification covering physics symmetry, leakage guards, and cases |

---

## 8. Common Troubleshooting

- **`ModuleNotFoundError: No module named 'src'` when running a script directly:** Run `pip install -e .` from the repository root (or prefix your command with `PYTHONPATH=.`).
- **Explorer map background tiles appear blank offline:** `docs/explorer/index.html` runs all trajectories, contours, and playback logic locally, while pulling optional Esri Ocean / OSM background tiles over HTTPS when online. Coastline and contour overlays render even without internet access.
- **Slow runtime when testing code edits:** Pass `--particles 80` to `scripts/run_search.py` for quick ~15-second smoke checks; use the default `--particles 300` for final search polygons and reported benchmarks.
