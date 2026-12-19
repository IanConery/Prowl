# Stochastic Marine Drift (SMD)

I built **Stochastic Marine Drift (SMD)** to reconstruct how crippled ships drift, sink, and come to rest on the seafloor—and to narrow down where to search for unlocated historical shipwrecks using ocean physics and machine learning.

Built and tested across the Caribbean, Gulf of Mexico, and Western Atlantic (and adaptable to any ocean basin by swapping regional depth and weather grids), my engine turns uncertain archival logs and distress reports into ranked seafloor search polygons, storm-scatter estimates, GeoJSON survey files, and standalone interactive HTML maps.

* **Live Interactive Shipwreck & Storm Explorer:** [**ianconery.github.io/stochastic-marine-drift**](https://ianconery.github.io/stochastic-marine-drift/) *(local copy: [`docs/explorer/index.html`](docs/explorer/index.html))* — Explore all 12 unfound shipwreck projections and 10 historical benchmarks in your browser with hour-by-hour storm and drift playback, an on-map visual legend, ocean depth basemaps, and negative-survey testing (no install required).
* **New to nautical, oceanography, or ML terms?** Read my [**Plain-English Domain Primer & Glossary**](docs/domain_primer_and_glossary.md) first—it translates every concept in the project into everyday language.
* **Want to run searches, tests, or rebuild notebooks?** Follow the step-by-step [**Technical Runbook**](docs/runbook.md).

<p align="center">
  <img src="docs/assets/herman_moll_1732_caribbean.jpg" alt="Herman Moll 1732 Map of the West Indies, Trade Winds, and Galleon Routes" width="100%"/>
  <br>
  <em>Herman Moll (1732), "A Map of the West-Indies or the Islands of America in the North Sea... Explaining also ye Contrary Winds & Trade-Winds, and the Tracts made by the Gallions and Flota from Place to Place." Public Domain, Wikimedia Commons.</em>
</p>

---

## Why Finding Lost Shipwrecks Is Hard

When a ship vanished in a 17th-century hurricane—or lost propulsion during a modern storm—the last recorded coordinate is almost never where the hull rests on the seabed:

1. **Uncertain Starting Positions:** Pre-GPS navigation relied on sun or star sights for north–south latitude and compass-and-speed guesswork (*dead reckoning*) for east–west longitude. Under overcast storm skies—especially before marine chronometers (~1780)—starting uncertainty easily spans thousands of square kilometers.
2. **Hours of Surface Drift Before Sinking:** A dismasted galleon or disabled freighter does not sink the instant trouble starts. High upper decks and rigging catch storm winds (*windage*), rolling waves shove the hull forward (*Stokes drift*), and ocean boundary currents like the Florida Current or Gulf Stream carry it sideways at 2 to 4 knots. Along the way, hurricane storm surge can lift a ship over outer sandbars, masts snap, or water floods the hold until the vessel either grounds on a shallow reef or sinks in open water.
3. **Sideways Drift While Falling Through Deep Water:** In ocean basins `1,000 to 5,000 meters` deep, a flooded ship takes `15 to 45 minutes` to reach the bottom. As it falls through layered subsurface currents and density boundaries, an elongated hull glides laterally—landing hundreds of meters to several kilometers away from where it slipped beneath the surface.
4. **Centuries of Seafloor Storm Scatter & Sea-Level Change:** In shallow water, heavy ballast stones and iron cannon stay anchored near the initial wreck site while passing hurricanes push lighter timbers and artifacts across the seabed—and sea levels 300 to 400 years ago sat roughly `35 to 40 cm` lower across shallow coral flats than today.

---

## How My Forward and Backward Search Engines Work Together

Simulating drift in only one direction leaves wide uncertainty fans. Instead, I bracket the resting site from **both ends of the timeline**—the way Coast Guard search planners narrow down a lost boat's location by projecting where wind and currents push it *forward* from its last radio call while tracing *backward* from floating debris found days later, focusing survey ships where both tracks overlap.

<p align="center">
  <img src="docs/assets/forward_backward_explainer.png" alt="Forward Drift, Backward Cross-Checking, and Combined Search Contours on Nuestra Senora de Atocha (1622)" width="100%"/>
</p>

1. **Forward Simulation (From Last Known Position to the Seafloor):**
   Starting from the ship's Last Known Position (widened to match the reliability of the historical record), I launch **300 virtual ships** in 5-minute physics steps through historical storm winds, moving hurricane wind fields, ocean currents, astronomical tides, coastal storm surge, and storm waves. Each virtual ship responds according to its physical hull geometry—above-water wind area, underwater keel area, draft, and weight—until it either strikes a shallow reef/sandbar on high-resolution seafloor charts (`10 m` to `450 m` coastal grids) or floods and sinks through 3D layered deep-ocean currents to the bottom.
2. **Backward Tracking & Inverse Cross-Checking:**
   * **Rewinding Floating Clues:** Whenever survivors, lifeboats, or floating wreckage were spotted hours or days later, my reverse-time tracker rewinds those sightings backward against the winds, waves, and currents (blocked from crossing islands and coastlines) to map where the debris entered the water.
   * **Closed-Loop Seafloor Verification:** Even when zero floating wreckage was ever found, an inverse model that I calibrated on 55 discovered shipwrecks tests every candidate square of seafloor in reverse—checking whether a ship resting at that depth and coordinate could plausibly rewind back to the reported distress position under that storm's winds and currents.
3. **Ranked Search Zones, Prior Surveys & Debris Scatter:**
   Combining the forward and backward probability maps—and discounting boxes already swept empty by prior sonar or magnetometer surveys—yields nested **50%, 80%, and 95% search zones** (the smallest seafloor polygons holding 50%, 80%, and 95% of the total probability), a single highest-probability **Predicted Peak**, and an estimated **storm-scatter ellipse** showing where later hurricanes would push lighter artifacts.

---

## Predicted Wreck Sites vs. Historical Discovery Expeditions

To verify that my model narrows real search areas without peeking at the answers, I held out **10 well-documented shipwrecks** (1622–2015, spanning `4 m` surf bars to `4,694 m` abyssal plains) from all model fitting and ran the search engine blind using only pre-discovery information.

The chart below compares **(1) the confirmed seafloor wreck site**, **(2) my predicted peak resting place**, **(3) my 50%/80%/95% search zones**, and **(4) the historical survey area searched when each wreck was pursued or found**.

<p align="center">
  <img src="docs/assets/historical_vs_model_search.png" alt="Comparison of Actual Wreck Sites, Predicted Resting Places, Model Search Zones, and Historical Discovery Expedition Grids" width="100%"/>
</p>

| Shipwreck | Depth | Historical Expedition / Prior Search Zone | My 95% Search Zone | My 50% Core Zone | Peak Distance Error | Result |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `2,200 m` | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar grid (Columbus-America expedition) | **`1,040 km²`** | **`243 km²`** | **`10.36 km`** | **3.5× smaller** than the 1986 sonar grid; confirmed wreck sits inside my 80% & 95% zones |
| ***Nuestra Señora de Atocha* (1622)** | `17 m` | `~610 km²` Marquesas / Quicksands corridor searched 1970–1985 (after years searching 100+ km east) | **`585 km²`** | **`132 km²`** | **`1.83 km`** | Lands **`1.83 km`** from the primary ballast mound (inside my 50% core) and aligns with the Hawk Channel storm-scatter trail |
| ***El Cazador* (1784)** | `88 m` | `15,560 km²` (`38 nmi`) open-Gulf winter *Norte* dead-reckoning circle; unfound until a trawler snagged it in 1993 | **`5,618 km²`** | **`1,281 km²`** | **`23.09 km`** | Cuts the open-Gulf search zone by **`63.9%`** using only pre-discovery 1784 priors and captures the wreck inside my 80% & 95% zones |
| ***SS El Faro* (2015)** | `4,694 m` | `~343 km²` (`100 sq nmi`) USNS *Apache* sonar box guided by modern minute-by-minute GPS (`6,735 km²` archival-equivalent circle) | **`911 km²`** | **`216 km²`** | **`14.37 km`** | Driven by daily 3D HYCOM currents, Bahamas `15s` bathymetry, and 102-level seawater density; holds the `4,694 m` wreck inside my 95% corridor (`-86.5%` area) |

---

## Why I Calibrate a Backward Model on Found Shipwrecks

Modern 20th- and 21st-century shipwrecks often have **both** a surveyed sonar coordinate on the seafloor **and** a documented surface sinking fix (**SPS**) or distress coordinate (**LKP**) from Coast Guard or naval logs. By describing every vessel through universal physical traits—the ratio of above-water wind area to underwater hull area ($\sqrt{A_{\text{above}} / A_{\text{below}}}$) and displacement weight—drift relationships learned on modern surveyed wrecks transfer directly to 16th–19th century wooden sailing hulls.

<p align="center">
  <img src="docs/assets/sps_backtrack_accuracy.png" alt="Backward Model Validation: Estimated vs. Actual Surface Sinking (SPS) and Origin Coordinates" width="100%"/>
</p>

* **Rapid-Plunge `SPS` Wrecks (`47` wrecks across my 78-wreck paired catalog, `2 m` to `1,524 m` depth):** When a vessel sinks quickly at a witnessed surface fix (green dots in Panel A, including *U-166* and *SS Robert E. Lee* at `~1,500 m` in the Gulf of Mexico), the offset between surface report and seabed wreck measures underwater current shear, hull glide, and surface-fix precision (`1.04 km` median offset across the 39 calibration SPS pairs).
* **Surface-Drifting `LKP` Losses:** When a crippled vessel drifts for hours before going down (Panel B), rewinding from the seafloor wreck with learned hull windage and local currents cuts median out-of-sample surface-origin error by **`60.8%`** (`6.28 km` zero-drift baseline down to **`2.46 km` median / `3.95 km` mean** under Leave-One-Wreck-Out cross-validation).
* **Cross-Century Transfer Check:** Fitting the inverse model strictly on 20th-century steel vessels and testing it blind on pre-1900 wooden and iron ships lowers mean origin error from `5.83 km` to **`4.90 km`** with zero historical parameter tuning.

---

## Out-of-Sample Validation Summary

I tested every simulation and machine learning component strictly out-of-sample (with all hyperparameter selection curves documented visually in [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](notebooks/08_hyperparameter_and_simulation_choices.ipynb)):

<p align="center">
  <img src="docs/assets/benchmark_comparison.png" alt="Search Area Reduction Across 10 Historical Shipwrecks and 24-Hour NOAA Ocean Drifter Error Reduction" width="100%"/>
</p>

* **10 Withheld Historical Shipwrecks (1622–2015, `N = 300` particles, `dt = 5 min`):**
  * **`10 / 10` (`100.0%`)** confirmed wreck sites fall inside my 95% search zone (**`9 / 10` [`90.0%`] inside the 80% zone**; **`6 / 10` [`60.0%`] inside the 50% core**).
  * Mean Search Area Reduction is **`81.3%`**, with **`8.43 km` mean / `7.87 km` median** peak distance error (*Urca de Lima* `0.99 km`, *Santa Margarita* `1.55 km`, *Atocha* `1.83 km`, *RMS Rhone* `2.97 km`, *HMS Fowey* `7.73 km`, *HMS Looe* `8.01 km`, *SS Central America* `10.36 km`, *SS Valbanera* `13.43 km`, *SS El Faro* `14.37 km`, *El Cazador* `23.09 km`).
* **13 Strictly Blind NOAA Hydrographic Survey Holdouts:**
  * Tested on 13 NOAA wire-drag, multibeam, and side-scan sonar wrecks withheld from all calibration, **`13 / 13` (`100.0%`)** fall inside my 95% search zone with **`1.98 km` mean / `1.09 km` median** peak localization error (**`1.84 km`** inverse backtrack error) and **`53.1%`** area reduction.
* **1,463 Unseen 24-Hour NOAA Ocean Drifter Buoy Tracks (`56` held-out buoys out of `226` total buoys / `6,004` legs):**
  * Pairing ocean current, wind Ekman, and Stokes wave physics with residual machine learning (`RandomForest` / `HistGradientBoosting` under 5-fold `GroupKFold` by buoy ID) cuts 24-hour open-ocean drift error by **`55.2%`** (`21.39 km` $\rightarrow$ **`9.58 km`**, $R^2 = 0.770$).
* **1,109 Directly Sounded Shipwrecks (from my `5,647`-wreck six-registry catalog):**
  * Under leak-free `1° × 1°` spatial-block cross-validation, adding in-fold `PCA + k-means` seafloor regime residuals lifts log-depth prediction from $R^2 = -0.009$ (coarse ETOPO1 alone) to **$R^2 = 0.520$**.

---

## Search Projections for 12 Unfound Historical Shipwrecks (1551–1976)

Running my validated `300`-particle pipeline on twelve unlocated historical shipwrecks (`cases/missing/<case_id>/`) produces a self-contained folder for each target with a cited `dossier.yaml`, forensic narrative `README.md`, static contour chart `search_contours.png`, and interactive Leaflet map `search_map.html`:

<p align="center">
  <img src="docs/assets/missing_wrecks_basin_map.png" alt="Caribbean Basin and Florida Straits Map of Predicted Resting Positions and 95% Search Zones for Twelve Unfound Shipwrecks" width="100%"/>
</p>

| # | Unfound Vessel | Year | Loss Region | Naive Area | My 95% Search Zone | Area Reduction | Predicted Peak | Mean Depth | Case Folder |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | ***1715 Plate Fleet Consort*** (*Nieves / El Ciervo*) | 1715 | Treasure Coast shelf, Florida | `5,215 km²` | **`457 km²`** | **`91.2%`** | `27.85°N, 80.43°W` | `16 m` | [Dossier & Map](cases/missing/plate_fleet_1715_consort/README.md) |
| **2** | ***USS Sea Hawk (SP-2365)*** | 1919 | Florida Keys Hurricane corridor | `6,735 km²` | **`1,988 km²`** | **`70.5%`** | `24.44°N, 81.89°W` | `212 m` | [Dossier & Map](cases/missing/uss_sea_hawk_1919/README.md) |
| **3** | ***SS Marine Sulphur Queen*** | 1963 | SW Florida Straits / Dry Tortugas slope | `21,820 km²` | **`4,891 km²`** | **`77.6%`** | `24.52°N, 82.95°W` | `182 m` | [Dossier & Map](cases/missing/marine_sulphur_queen_1963/README.md) |
| **4** | ***USS Cyclops (AC-4)*** | 1918 | Northern Puerto Rico Trench approach | `38,791 km²` | **`11,918 km²`** | **`69.3%`** | `19.77°N, 66.72°W` | `7,552 m` | [Dossier & Map](cases/missing/uss_cyclops_1918/README.md) |
| **5** | ***SS Sylvia L. Ossa*** | 1976 | Sargasso Sea, west of Bermuda | `21,820 km²` | **`2,960 km²`** | **`86.4%`** | `32.20°N, 67.50°W` | `5,034 m` | [Dossier & Map](cases/missing/ss_sylvia_l_ossa_1976/README.md) |
| **6** | ***HMS Atalanta*** | 1880 | North Atlantic / Bermuda gale corridor | `32,596 km²` | **`12,347 km²`** | **`62.1%`** | `32.60°N, 63.96°W` | `3,871 m` | [Dossier & Map](cases/missing/hms_atalanta_1880/README.md) |
| **7** | ***San Miguel*** (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | `8,448 km²` | **`2,299 km²`** | **`72.8%`** | `19.92°N, 70.94°W` | `401 m` | [Dossier & Map](cases/missing/san_miguel_1551/README.md) |
| **8** | ***Nuestra Señora del Juncal*** | 1631 | Outer Campeche Bank north of Cayo Arcas | `11,034 km²` | **`2,812 km²`** | **`74.5%`** | `20.69°N, 91.92°W` | `95 m` | [Dossier & Map](cases/missing/nuestra_senora_del_juncal_1631/README.md) |
| **9** | ***Santísima Trinidad*** (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | `13,200 km²` | **`4,713 km²`** | **`64.3%`** | `23.37°N, 82.16°W` | `1,402 m` | [Dossier & Map](cases/missing/santisima_trinidad_1711/README.md) |
| **10** | ***HMS Persian*** (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | `6,735 km²` | **`3,533 km²`** | **`47.5%`** | `20.61°N, 69.82°W` | `333 m` | [Dossier & Map](cases/missing/hms_persian_1813/README.md) |
| **11** | ***SS Cubadist*** | 1920 | Gulf Stream wall SSW of Diamond Shoals | `8,448 km²` | **`3,870 km²`** | **`54.2%`** | `33.61°N, 75.74°W` | `2,974 m` | [Dossier & Map](cases/missing/ss_cubadist_1920/README.md) |
| **12** | ***I'm Alone*** (*1923 Rum-Runner*) | 1929 | Deep central Gulf of Mexico off Louisiana | `6,207 km²` | **`3,326 km²`** | **`46.4%`** | `25.94°N, 90.75°W` | `3,377 m` | [Dossier & Map](cases/missing/im_alone_1929/README.md) |

---

## Quickstart

Every dataset used by this project is **100% free and public with zero API keys required**. For complete operational details and troubleshooting, see [`docs/runbook.md`](docs/runbook.md).

```bash
# 1. Install environment and verify tests
conda env create -f environment.yml
conda activate smd-drift
pytest -q

# 2. Run a 300-particle search on a single unfound wreck and export GeoJSON + interactive HTML map
python scripts/run_search.py cases/missing/marine_sulphur_queen_1963 \
  --html data/processed/msq_search.html \
  --geojson data/processed/msq_search.geojson

# 3. Run all 10 historical benchmarks and print localization accuracy
python scripts/run_search.py --all-benchmarks \
  --html data/processed/historical_benchmarks_atlas.html

# 4. Rebuild all 12 missing-wreck packages and the 22-wreck interactive web explorer
python scripts/build_case_packages.py
python scripts/build_web_explorer.py

# 5. Fetch/refresh all raw public ocean, water-column, storm-surge, and wreck datasets
python scripts/reproduce_data.py
python scripts/fetch_water_column_and_surge_data.py
```

---

## Documentation & Notebook Map

* **Onboarding & Operations:**
  * [`docs/domain_primer_and_glossary.md`](docs/domain_primer_and_glossary.md) — Plain-English guide to nautical terms, ocean/hurricane physics, and ML/statistical concepts.
  * [`docs/runbook.md`](docs/runbook.md) — Step-by-step setup, dataset reproduction, CLI search commands, and artifact rebuilds.
* **Methods & Empirical Tables:**
  * [`docs/methodology.md`](docs/methodology.md) — Governing physical equations, 3D stratified descent, opinion-pooled KDE closure (`w = 0.35`, `γ = 0.45`), and anti-leakage CV design.
  * [`docs/benchmarks_and_data.md`](docs/benchmarks_and_data.md) — Dataset provenance, per-wreck validation tables, hyperparameter sweeps, and ML ablations.
* **Executed Jupyter Notebooks (`notebooks/`):**
  1. [`01_shipwreck_catalog_eda.ipynb`](notebooks/01_shipwreck_catalog_eda.ipynb) — Six-registry shipwreck catalog exploration (`5,647` wrecks) and archival casualty patterns (`783` vessels).
  2. [`02_spatial_corridors_and_regimes.ipynb`](notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` hazard corridors (`11` corridors, `701` pelagic sites) and `PCA + k-means` regimes (`k = 5`).
  3. [`03_cyclone_climatology_forecasting.ipynb`](notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS cyclone energy decomposition and `2015–2025` `ARMA` / `SARIMA` holdout forecasting.
  4. [`04_drift_and_bathymetry_residual_models.ipynb`](notebooks/04_drift_and_bathymetry_residual_models.ipynb) — 24-hour NOAA drifter physics + residual ML (`6,004` legs) and spatial-block sounded depth models (`1,109` wrecks).
  5. [`05_historical_bidirectional_search.ipynb`](notebooks/05_historical_bidirectional_search.ipynb) — `300`-particle localization across the `10` historical benchmarks, `13` blind NOAA AWOIS holdouts, `4`-way ablations, and `12` unfound wrecks.
  6. [`06_scenario_weighting_and_fate_classification.ipynb`](notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Top-3 physics scenario weighting, tree-ensemble drift residuals, and casualty/hazard classification (`4,339` NOAA wrecks).
  7. [`07_experimental_crew_psychology.ipynb`](notebooks/07_experimental_crew_psychology.ipynb) — Optional experimental captain & crew crisis decision layer (`off | on | compare`) and 11-wreck counterfactual ablation.
  8. [`08_hyperparameter_and_simulation_choices.ipynb`](notebooks/08_hyperparameter_and_simulation_choices.ipynb) — Empirical trade-off curves visually justifying `N = 300` particles, `dt = 5 min`, `K = 5` grouped/spatial-block CV, `KNN k`, `Ridge`/`LASSO α`, `DBSCAN 35 km`, `k-means k = 5`, `ARMA(3,0,3)`, and `w = 0.35` opinion pooling.
* **Package Guides (`src/`):**
  [`src/profiles/README.md`](src/profiles/README.md) | [`src/ingest/README.md`](src/ingest/README.md) | [`src/modules/README.md`](src/modules/README.md) | [`src/models/README.md`](src/models/README.md) | [`src/psychology/README.md`](src/psychology/README.md) | [`src/voyage/README.md`](src/voyage/README.md) | [`src/agents/README.md`](src/agents/README.md) | [`src/utils/README.md`](src/utils/README.md)
