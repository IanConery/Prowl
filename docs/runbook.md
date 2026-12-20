# Technical Runbook

Operational guide for environment setup, public dataset reproduction, CLI search execution, validation benchmarks, and artifact rebuilds in **PROWL**. For terminology definitions, see [Domain Primer & Glossary](domain_primer_and_glossary.md).

---

## 1. Pre-Built Outputs (Zero Setup Required)

1. **Interactive Web Explorer (22 cases — 10 historical benchmarks + 12 unfound wrecks):**
   Visit [**ianconery.github.io/Prowl**](https://ianconery.github.io/Prowl/) or open [`docs/explorer/index.html`](../docs/explorer/index.html) directly in a desktop browser (`Chrome`, `Firefox`, `Edge`, `Safari`). No local server or API key is required. Switch cases in the top bar, scrub the storm and drift timeline, toggle map layers via the visual legend, or test negative-survey boxes.
2. **Per-Wreck Case Packages:**
   Inspect [`cases/missing/`](../cases/missing/). Each target folder contains:
   - `dossier.yaml` — cited archival inputs, hull dimensions, navigation uncertainty, and prior negative surveys
   - `README.md` — search summary coordinates, depth, area reduction, and physical localization rationale
   - `search_contours.png` — static bathymetric contour chart
   - `search_map.html` — standalone interactive Leaflet map for that single target
3. **Executed Jupyter Notebooks:**
   Open [`notebooks/01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) through [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](../notebooks/08_hyperparameter_and_simulation_choices.ipynb) in GitHub, VS Code, or JupyterLab—all cells are pre-executed with inline charts and tables.

---

## 2. Environment Setup

PROWL targets **Python 3.11+** on Linux, macOS, or WSL2 with zero paid services or API keys.

```bash
# Option A: Conda (recommended for pre-compiled GDAL / GEOS / PROJ / NetCDF4)
conda env create -f environment.yml
conda activate prowl
pip install -e ".[dev]"

# Option B: Python venv (requires system libgdal, libgeos, libproj, libnetcdf headers)
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -q
```

---

## 3. Reproducing Raw & Processed Datasets (Public, No API Keys)

Processed catalogs (`data/processed/`), fitted JSON model weights, and environmental grids (`data/raw/environmental/`) are cached locally for offline execution. To rebuild or refresh from public servers (NOAA NCEI, NOAA ERDDAP, NOAA CO-OPS, EMODnet / UKHO / SHOM WFS, Open-Meteo/ECMWF ERA5, Ifremer Global Argo GDAC, U.S. IOOS Glider DAC, Natural Earth, and Wikimedia):

```bash
# 1. Core bathymetry, coastlines, IBTrACS cyclones, AOML currents,
#    NOAA GDP drifter legs, and the 7,092-wreck multi-source catalog:
python scripts/reproduce_data.py

# 2. Supplemental 3D water-column (WOA23, Argo, IOOS gliders), CO-OPS storm surge,
#    non-U.S. Caribbean DEMs, CLIWOC 2.1 logbooks, and paleo-cyclone series (~20.2 MB):
python scripts/fetch_water_column_and_surge_data.py
```

Both scripts validate cached files first and skip redundant downloads unless `--force` is passed.

---

## 4. Running Shipwreck Searches from the CLI

[`scripts/run_search.py`](../scripts/run_search.py) runs the `300`-particle forward drift, paired-wreck inverse verification, and reverse backtracking engine on individual dossiers or batch directories:

```bash
# Single missing-wreck dossier at 300 particles
python scripts/run_search.py cases/missing/ss_sylvia_l_ossa_1976 \
  --particles 300 \
  --seed 42 \
  --geojson data/processed/sylvia_l_ossa.geojson \
  --html data/processed/sylvia_l_ossa_map.html

# All 12 missing-wreck dossiers -> combined GeoJSON + Leaflet HTML atlas
python scripts/run_search.py --all-missing \
  --particles 300 \
  --seed 42 \
  --geojson data/processed/missing_wrecks_search_polygons.geojson \
  --html data/processed/missing_wrecks_atlas.html

# All 10 withheld historical validation benchmarks
python scripts/run_search.py --all-benchmarks \
  --particles 300 \
  --html data/processed/historical_benchmarks_atlas.html

# Two-pass counterfactual comparison with the experimental captain/crew psychology layer
python scripts/run_search.py cases/experimental/queen_annes_revenge_1718.yaml \
  --particles 300 \
  --crew-psych compare
```

To evaluate a new case, copy any `cases/missing/<case_id>/dossier.yaml`, populate vessel dimensions, LKP coordinates, credibility tier, and optional downstream clues, and pass the new YAML path to `scripts/run_search.py`.

---

## 5. Running Validation & Calibration Benchmarks

```bash
# 1. 10 withheld historical benchmarks (1622–2015) + 13 strictly blind NOAA AWOIS holdouts
python -c "
from src.models.validation import HistoricalBenchmarkRunner
runner = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=True)
exp = runner.generate_suite_report(runner.run_expanded(rng_seed=42))
blind = runner.generate_suite_report(runner.run_blind_paired_benchmark(rng_seed=42))
keys = ('containment_rate_95_pct', 'containment_rate_80_pct', 'containment_rate_50_pct', 'mean_search_area_reduction_pct', 'mean_centroid_error_km')
print('10 Historical Benchmarks:', {k: exp[k] for k in keys})
print('13 Blind AWOIS Holdouts :', {k: blind[k] for k in keys})
"

# 2. Refit and cross-validate the 91-wreck paired inverse backtracker (68 fit / 10 benchmark withheld / 13 blind holdout)
python -c "
from src.models.inverse_backtracker import train_and_save_inverse_backtracker
m = train_and_save_inverse_backtracker()
print(m.metrics)
"
```

---

## 6. Rebuilding Case Packages, Web Explorer, Figures & Notebooks

After modifying physics solvers, datasets, or hyperparameters, run these four commands in order to synchronize all derived outputs:

```bash
# 1. Rebuild all 12 folders under cases/missing/<case_id>/ at 300 particles
python scripts/build_case_packages.py --particles 300 --seed 42

# 2. Rebuild the interactive 22-wreck web explorer (docs/explorer/index.html)
python scripts/build_web_explorer.py --missing-particles 300 --bench-particles 300

# 3. Regenerate static PNG figures in docs/assets/
python scripts/generate_doc_figures.py --num-particles 300

# 4. Regenerate and execute notebooks 01 through 08 in place
python scripts/build_notebooks.py
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

---

## 7. Repository Layout

| Path | Contents |
| :--- | :--- |
| [`README.md`](../README.md) | Project overview, validation summary, and missing-wreck search projections |
| [`docs/domain_primer_and_glossary.md`](domain_primer_and_glossary.md) | Definitions of nautical, ocean-physics, and statistical/ML terms |
| [`docs/runbook.md`](runbook.md) | Setup, data reproduction, CLI execution, and rebuild workflows |
| [`docs/methodology.md`](methodology.md) | Governing physical equations, residual ML architecture, and CV design |
| [`docs/benchmarks_and_data.md`](benchmarks_and_data.md) | Dataset inventory, per-wreck metrics, hyperparameter sweeps, and ablations |
| [`docs/explorer/index.html`](../docs/explorer/index.html) | Standalone 22-wreck interactive browser explorer |
| [`cases/missing/`](../cases/missing/) | 12 unfound-shipwreck YAML dossiers, narratives, and static/interactive maps |
| [`notebooks/`](../notebooks/) | 8 executed Jupyter notebooks (`01` catalog EDA through `08` hyperparameter sweeps) |
| [`src/profiles/`](../src/profiles/README.md) | Hull geometry, windage ratios, cargo density, and vessel archetypes |
| [`src/modules/`](../src/modules/README.md) | Wind, currents, waves, storm surge, 3D water column, bathymetry, and sinking physics |
| [`src/models/`](../src/models/README.md) | Forward drift, foundering survival, inverse verification, backtracking, and ML pipelines |
| [`src/ingest/`](../src/ingest/README.md) | YAML dossier schemas, archival parsers, and navigation uncertainty priors |
| [`src/psychology/`](../src/psychology/README.md) | Experimental captain and crew crisis decision layer (`off` by default) |
| [`src/voyage/`](../src/voyage/README.md) & [`src/agents/`](../src/agents/README.md) | Experimental zero-LKP port-to-port voyage prototype and archival extraction compatibility shims |
| [`src/utils/`](../src/utils/README.md) | Geodesy, HPD contour metrics, and HTML map generators |
| [`tests/`](../tests/) | `pytest` unit, physical-symmetry, anti-leakage, and regression tests |

---

## 8. Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`:** Run `pip install -e .` from the repository root (or prefix commands with `PYTHONPATH=.`).
- **Blank background tiles in HTML maps when offline:** Trajectory, coastline, and HPD contour layers render locally offline; optional Esri Ocean / OpenStreetMap basemap tiles load over HTTPS when online.
- **Fast smoke runs during development:** Pass `--particles 80` to `scripts/run_search.py` for ~15-second checks; use the default `--particles 300` for production contours and benchmarks.
