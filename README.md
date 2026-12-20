# (PR)obabilistic (O)cean (W)reck (L)ocalization

**Prowl** combines ocean physics, historical weather archives, and machine learning to reconstruct how disabled ships drift, sink, and settle on the seafloor—producing ranked search zones for unlocated historical shipwrecks.

Validated across the Caribbean, Gulf of Mexico, and Western Atlantic (and adaptable to other ocean basins by swapping regional bathymetry and weather grids), Prowl converts uncertain archival logs and distress reports into Highest Posterior Density (HPD) search polygons, storm-scatter estimates, GeoJSON survey layers, and standalone interactive HTML maps.

* **Interactive Explorer:** [**ianconery.github.io/Prowl**](https://ianconery.github.io/Prowl/) *(local bundle: [`docs/explorer/index.html`](docs/explorer/index.html))* — Inspect all 12 unfound shipwreck projections and 10 historical benchmarks in the browser with storm and drift timeline playback, ocean depth basemaps, an on-map symbol legend, and negative-survey testing.
* **Documentation:** [Domain Primer & Glossary](docs/domain_primer_and_glossary.md) · [Technical Runbook](docs/runbook.md) · [Methodology](docs/methodology.md) · [Benchmarks & Data](docs/benchmarks_and_data.md)

<p align="center">
  <img src="docs/assets/herman_moll_1732_caribbean.jpg" alt="Herman Moll 1732 Map of the West Indies, Trade Winds, and Galleon Routes" width="100%"/>
  <br>
  <em>Herman Moll (1732), "A Map of the West-Indies or the Islands of America in the North Sea... Explaining also ye Contrary Winds & Trade-Winds, and the Tracts made by the Gallions and Flota from Place to Place." Public Domain, Wikimedia Commons.</em>
</p>

---

## Why Shipwreck Localization Is Difficult

When a vessel disappeared during a 17th-century hurricane or lost propulsion in a modern storm, its last recorded coordinate rarely matches its resting place on the seabed:

1. **Uncertain Starting Coordinates:** Pre-GPS navigation relied on sun or star sights for north–south latitude and compass-and-speed dead reckoning for east–west longitude. Under overcast storm skies—particularly before marine chronometers (~1780)—starting position uncertainty spans thousands of square kilometers.
2. **Surface Drift Before Sinking:** A dismasted galleon or disabled freighter drifts for hours before going down. Upper decks and rigging catch storm winds (*windage*), breaking waves push the hull forward (*Stokes drift*), and boundary currents such as the Florida Current or Gulf Stream carry it laterally at 2 to 4 knots. Along the way, hurricane storm surge can float a hull over outer sandbars before it grounds inshore, or progressive flooding can sink it in open water.
3. **Subsurface Drift During Deep-Water Descent:** In ocean basins `1,000 to 5,000 meters` deep, a flooded ship takes `15 to 45 minutes` to reach the bottom. Falling through stratified density layers and subsurface currents, an elongated hull glides laterally hundreds of meters to several kilometers from where it left the surface.
4. **Post-Loss Storm Scatter & Sea-Level Change:** In shallow water, heavy ballast stones and iron cannon remain near the impact site while subsequent hurricanes push lighter timbers and artifacts across the seabed. In addition, sea levels 300 to 400 years ago sat roughly `35 to 40 cm` lower across shallow reefs than today.

---

## Bidirectional Search Architecture

Simulating drift in a single direction leaves wide uncertainty fans. PROWL brackets the resting site from both ends of the timeline—projecting **forward** from the vessel's Last Known Position while tracing **backward** from floating debris sightings and testing candidate seafloor cells in reverse, retaining the seafloor region consistent with both directions.

<p align="center">
  <img src="docs/assets/forward_backward_explainer.png" alt="Forward Drift, Backward Cross-Checking, and Combined Search Contours on Nuestra Senora de Atocha (1622)" width="100%"/>
</p>

1. **Forward Drift Simulation (Last Known Position to Seafloor):**
   Starting from the vessel's Last Known Position (scaled to the reliability of the historical record), the engine integrates **300 virtual vessels** in 5-minute physics steps through historical winds, moving hurricane wind fields, ocean currents, astronomical tides, coastal storm surge, and surface waves. Each hull responds according to its physical dimensions—above-water windage area, submerged keel area, draft, and displacement—until it either strikes a shoal on high-resolution coastal bathymetry (`10 m` to `450 m` grids) or founders and descends through 3D layered ocean currents to the seabed.
2. **Backward Tracking & Inverse Seafloor Verification:**
   * **Rewinding Downstream Clues:** When survivors, lifeboats, or floating debris were sighted hours or days later, a coastline-blocked reverse particle tracker rewinds those coordinates against winds, waves, and currents to estimate where the wreckage entered the water.
   * **Closed-Loop Seafloor Verification:** Even when no floating debris was recovered, an inverse displacement model calibrated on 68 discovered shipwrecks scores every candidate seafloor grid cell in reverse—testing whether a hull resting at that depth and location rewinds consistently to the reported distress position.
3. **Ranked Search Zones, Prior Surveys & Debris Scatter:**
   Fusing the forward and backward probability surfaces—and discounting polygons already swept empty by prior sonar or magnetometer surveys—produces nested **50%, 80%, and 95% search zones** (the smallest seafloor polygons containing 50%, 80%, and 95% of the probability mass), a highest-probability **Predicted Peak**, and a **storm-scatter ellipse** modeling subsequent hurricane bedload transport.

---

## Comparison Against Historical Discovery Expeditions

To evaluate localization without target leakage, I withheld **10 documented shipwrecks** (1622–2015, spanning `4 m` surf bars to `4,694 m` abyssal plains) from all model calibration and ran the search engine blind using only pre-discovery records.

The maps below compare **(1) the confirmed seafloor wreck site**, **(2) the predicted peak resting place**, **(3) the 50%/80%/95% search zones**, and **(4) the historical survey area searched during discovery expeditions**.

<p align="center">
  <img src="docs/assets/historical_vs_model_search.png" alt="Comparison of Actual Wreck Sites, Predicted Resting Places, Model Search Zones, and Historical Discovery Expedition Grids" width="100%"/>
</p>

| Shipwreck | Depth | Historical Expedition / Prior Search Zone | Model 95% Zone | 50% Core Zone | Peak Error | Comparison |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `2,200 m` | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar grid (Columbus-America expedition) | **`1,022 km²`** | **`241 km²`** | **`10.36 km`** | **3.5× smaller** than the 1986 sonar grid; wreck lies inside the 80% & 95% contours |
| ***Nuestra Señora de Atocha* (1622)** | `17 m` | `~610 km²` Marquesas / Quicksands corridor searched 1970–1985 (after years searching 100+ km east) | **`585 km²`** | **`133 km²`** | **`1.76 km`** | Peak lands **`1.76 km`** from the primary ballast mound (inside the 50% core) and aligns with the Hawk Channel scatter trail |
| ***El Cazador* (1784)** | `88 m` | `15,560 km²` (`38 nmi`) open-Gulf winter *Norte* dead-reckoning circle; unfound until snagged by a trawler in 1993 | **`5,573 km²`** | **`1,270 km²`** | **`23.09 km`** | Reduces the open-Gulf search zone by **`64.2%`** using strictly pre-discovery 1784 priors; wreck lies inside the 80% & 95% contours |
| ***SS El Faro* (2015)** | `4,694 m` | `~343 km²` (`100 sq nmi`) USNS *Apache* sonar box guided by minute-by-minute GPS (`6,735 km²` archival-equivalent circle) | **`912 km²`** | **`224 km²`** | **`14.88 km`** | Forced by daily 3D HYCOM currents, Bahamas `15s` bathymetry, and 102-level seawater density; contains the `4,694 m` wreck inside the 95% corridor (`-86.5%` area) |

---

## Inverse Calibration & Cross-Century Transfer

Modern 20th- and 21st-century shipwrecks often preserve both a surveyed seafloor sonar coordinate and a documented **Surface Point of Sinking (SPS)** or distress **Last Known Position (LKP)** from Coast Guard or naval logs. Parameterizing vessels through physical hull traits—the windage ratio $\sqrt{A_{\text{above}} / A_{\text{below}}}$ and displacement mass—allows drift and descent relationships fitted on modern surveyed wrecks to transfer directly to 16th–19th century wooden sailing vessels.

<p align="center">
  <img src="docs/assets/sps_backtrack_accuracy.png" alt="Backward Model Validation: Estimated vs. Actual Surface Sinking (SPS) and Origin Coordinates" width="100%"/>
</p>

* **Rapid-Plunge `SPS` Wrecks (`56` wrecks in the 91-wreck paired catalog, `2 m` to `1,524 m` depth):** When a vessel sinks quickly near a witnessed surface coordinate (green markers in Panel A, including *U-166* and *SS Robert E. Lee* at `~1,500 m`), the horizontal offset between surface report and seabed site measures underwater shear, hull glide, and surface-fix uncertainty (`1.04 km` median offset across the 48 calibration SPS pairs; `1.00 km` across all 56 SPS pairs).
* **Surface-Drifting `LKP` Losses:** When a disabled vessel drifts for hours before sinking (Panel B), rewinding from the seafloor wreck using learned hull windage and local currents cuts median out-of-sample surface-origin error by **`56.2%`** (`6.17 km` zero-drift baseline down to **`2.70 km` median / `3.81 km` mean** under Leave-One-Wreck-Out cross-validation across `20` LKP calibration pairs).
* **Cross-Century Transfer:** Fitting the inverse model strictly on 20th-century steel ships and evaluating it blind on `5` pre-1900 wooden and iron vessels reduces mean origin error from `7.46 km` to **`5.55 km`** (`-25.6%`) with zero historical parameter tuning.

---

## Out-of-Sample Validation Summary

Every simulation and machine learning component is evaluated out-of-sample (hyperparameter selection curves are documented in [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](notebooks/08_hyperparameter_and_simulation_choices.ipynb)):

<p align="center">
  <img src="docs/assets/benchmark_comparison.png" alt="Search Area Reduction Across 10 Historical Shipwrecks and 24-Hour NOAA Ocean Drifter Error Reduction" width="100%"/>
</p>

* **10 Withheld Historical Shipwrecks (1622–2015, `N = 300` particles, `dt = 5 min`):**
  * **`10 / 10` (`100.0%`)** confirmed wreck sites fall inside the 95% search zone (**`9 / 10` [`90.0%`] inside the 80% zone**; **`6 / 10` [`60.0%`] inside the 50% core**).
  * Mean Search Area Reduction is **`81.6%`**, with **`8.43 km` mean / `7.74 km` median** peak localization error (*Urca de Lima* `0.99 km`, *Atocha* `1.76 km`, *Santa Margarita* `1.79 km`, *RMS Rhone* `3.71 km`, *HMS Fowey* `7.47 km`, *HMS Looe* `8.01 km`, *SS Central America* `10.36 km`, *SS Valbanera* `12.27 km`, *SS El Faro* `14.88 km`, *El Cazador* `23.09 km`).
* **13 Strictly Blind NOAA Hydrographic Survey Holdouts:**
  * Evaluated on 13 NOAA wire-drag, multibeam, and side-scan sonar wrecks excluded from calibration, **`13 / 13` (`100.0%`)** fall inside the 50%, 80%, and 95% search zones with **`1.87 km` mean** peak localization error (**`1.83 km`** standalone inverse backtrack error) and **`55.1%`** area reduction.
* **1,463 Unseen 24-Hour NOAA Ocean Drifter Buoy Tracks (`56` held-out buoys out of `226` total buoys / `6,004` legs):**
  * Combining ocean current, wind Ekman, and Stokes wave physics with residual machine learning (`RandomForest` / `HistGradientBoosting` under 5-fold `GroupKFold` by buoy ID) reduces 24-hour open-ocean drift error by **`55.2%`** (`21.39 km` $\rightarrow$ **`9.58 km`**, $R^2 = 0.770$).
* **2,514 Directly Sounded Shipwrecks (from the `7,092`-wreck eight-registry catalog):**
  * Under `1° × 1°` spatial-block cross-validation across U.S. NOAA and non-U.S. UKHO/SHOM Caribbean hydrographic surveys, adding in-fold `PCA + k-means` seafloor regime residuals improves log-depth prediction from $R^2 = 0.386$ (coarse ETOPO1 alone) to **$R^2 = 0.735$** (`3.97 m` median physical depth error), and feeds a leak-free sub-grid shoaling correction on coarse non-U.S. coastal shelves.

---

## Search Projections for 12 Unfound Historical Shipwrecks (1551–1976)

Running the `300`-particle pipeline across twelve unlocated shipwrecks (`cases/missing/<case_id>/`) generates a self-contained directory per target containing `dossier.yaml`, `README.md`, `search_contours.png`, and `search_map.html`:

<p align="center">
  <img src="docs/assets/missing_wrecks_basin_map.png" alt="Caribbean Basin and Florida Straits Map of Predicted Resting Positions and 95% Search Zones for Twelve Unfound Shipwrecks" width="100%"/>
</p>

| # | Unfound Vessel | Year | Loss Region | Naive Area | Model 95% Zone | Area Reduction | Predicted Peak | Mean Depth | Case Folder |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | ***1715 Plate Fleet Consort*** (*Nieves / El Ciervo*) | 1715 | Treasure Coast shelf, Florida | `5,215 km²` | **`443 km²`** | **`91.5%`** | `27.85°N, 80.43°W` | `14 m` | [Dossier & Map](cases/missing/plate_fleet_1715_consort/README.md) |
| **2** | ***USS Sea Hawk (SP-2365)*** | 1919 | Florida Keys Hurricane corridor | `6,735 km²` | **`1,901 km²`** | **`71.8%`** | `24.43°N, 81.88°W` | `211 m` | [Dossier & Map](cases/missing/uss_sea_hawk_1919/README.md) |
| **3** | ***SS Marine Sulphur Queen*** | 1963 | SW Florida Straits / Dry Tortugas slope | `21,820 km²` | **`4,808 km²`** | **`78.0%`** | `24.54°N, 82.95°W` | `182 m` | [Dossier & Map](cases/missing/marine_sulphur_queen_1963/README.md) |
| **4** | ***USS Cyclops (AC-4)*** | 1918 | Northern Puerto Rico Trench approach | `38,791 km²` | **`11,827 km²`** | **`69.5%`** | `19.77°N, 66.70°W` | `7,552 m` | [Dossier & Map](cases/missing/uss_cyclops_1918/README.md) |
| **5** | ***SS Sylvia L. Ossa*** | 1976 | Sargasso Sea, west of Bermuda | `21,820 km²` | **`2,960 km²`** | **`86.4%`** | `32.20°N, 67.53°W` | `5,034 m` | [Dossier & Map](cases/missing/ss_sylvia_l_ossa_1976/README.md) |
| **6** | ***HMS Atalanta*** | 1880 | North Atlantic / Bermuda gale corridor | `32,596 km²` | **`12,715 km²`** | **`61.0%`** | `32.59°N, 63.98°W` | `3,842 m` | [Dossier & Map](cases/missing/hms_atalanta_1880/README.md) |
| **7** | ***San Miguel*** (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | `8,448 km²` | **`2,116 km²`** | **`75.0%`** | `19.92°N, 70.94°W` | `327 m` | [Dossier & Map](cases/missing/san_miguel_1551/README.md) |
| **8** | ***Nuestra Señora del Juncal*** | 1631 | Outer Campeche Bank north of Cayo Arcas | `11,034 km²` | **`2,902 km²`** | **`73.7%`** | `20.70°N, 91.92°W` | `97 m` | [Dossier & Map](cases/missing/nuestra_senora_del_juncal_1631/README.md) |
| **9** | ***Santísima Trinidad*** (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | `13,200 km²` | **`4,709 km²`** | **`64.3%`** | `23.38°N, 82.13°W` | `1,387 m` | [Dossier & Map](cases/missing/santisima_trinidad_1711/README.md) |
| **10** | ***HMS Persian*** (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | `6,735 km²` | **`3,497 km²`** | **`48.1%`** | `20.61°N, 69.82°W` | `333 m` | [Dossier & Map](cases/missing/hms_persian_1813/README.md) |
| **11** | ***SS Cubadist*** | 1920 | Gulf Stream wall SSW of Diamond Shoals | `8,448 km²` | **`3,798 km²`** | **`55.0%`** | `33.61°N, 75.77°W` | `2,974 m` | [Dossier & Map](cases/missing/ss_cubadist_1920/README.md) |
| **12** | ***I'm Alone*** (*1923 Rum-Runner*) | 1929 | Deep central Gulf of Mexico off Louisiana | `6,207 km²` | **`3,322 km²`** | **`46.5%`** | `25.94°N, 90.75°W` | `3,377 m` | [Dossier & Map](cases/missing/im_alone_1929/README.md) |

---

## Quickstart

All datasets are public and free with zero API keys required. Full setup and rebuild instructions appear in [`docs/runbook.md`](docs/runbook.md).

```bash
# 1. Create environment and run test suite
conda env create -f environment.yml
conda activate prowl
pytest -q

# 2. Run a 300-particle search on a single unfound wreck and export GeoJSON + HTML map
python scripts/run_search.py cases/missing/marine_sulphur_queen_1963 \
  --html data/processed/msq_search.html \
  --geojson data/processed/msq_search.geojson

# 3. Run all 10 historical benchmarks and print localization metrics
python scripts/run_search.py --all-benchmarks \
  --html data/processed/historical_benchmarks_atlas.html

# 4. Rebuild all 12 missing-wreck packages and the 22-wreck interactive web explorer
python scripts/build_case_packages.py
python scripts/build_web_explorer.py

# 5. Fetch or refresh raw public ocean, water-column, storm-surge, and wreck datasets
python scripts/reproduce_data.py
python scripts/fetch_water_column_and_surge_data.py
```

---

## Documentation & Notebook Index

* **Guides & Reference:**
  * [`docs/domain_primer_and_glossary.md`](docs/domain_primer_and_glossary.md) — Nautical terminology, ocean and hurricane physics, and statistical/ML concepts.
  * [`docs/runbook.md`](docs/runbook.md) — Environment setup, dataset reproduction, CLI usage, and artifact rebuilds.
  * [`docs/methodology.md`](docs/methodology.md) — Governing physical equations, 3D stratified descent, opinion-pooled KDE closure (`w = 0.35`, `γ = 0.45`), and cross-validation design.
  * [`docs/benchmarks_and_data.md`](docs/benchmarks_and_data.md) — Dataset provenance, per-wreck validation tables, hyperparameter sweeps, and ML ablations.
* **Executed Jupyter Notebooks (`notebooks/`):**
  1. [`01_shipwreck_catalog_eda.ipynb`](notebooks/01_shipwreck_catalog_eda.ipynb) — Eight-registry shipwreck catalog exploration (`7,092` wrecks) and archival casualty distributions (`783` vessels).
  2. [`02_spatial_corridors_and_regimes.ipynb`](notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` hazard corridors (`29` corridors, `1,296` pelagic sites) and `PCA + k-means` regimes (`k = 5`).
  3. [`03_cyclone_climatology_forecasting.ipynb`](notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS cyclone energy decomposition and `2015–2025` `ARMA` / `SARIMA` holdout forecasting.
  4. [`04_drift_and_bathymetry_residual_models.ipynb`](notebooks/04_drift_and_bathymetry_residual_models.ipynb) — 24-hour NOAA drifter physics + residual ML (`6,004` legs) and spatial-block sounded depth models (`2,514` wrecks).
  5. [`05_historical_bidirectional_search.ipynb`](notebooks/05_historical_bidirectional_search.ipynb) — `300`-particle localization across `10` historical benchmarks, `13` blind NOAA AWOIS holdouts, `4`-way ablations, and `12` unfound wrecks.
  6. [`06_scenario_weighting_and_fate_classification.ipynb`](notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Top-3 physics scenario weighting, tree-ensemble drift residuals, and casualty/hazard classification (`5,832` S-57 wrecks).
  7. [`07_experimental_crew_psychology.ipynb`](notebooks/07_experimental_crew_psychology.ipynb) — Experimental captain and crew crisis decision layer (`off | on | compare`) and 11-wreck counterfactual ablation.
  8. [`08_hyperparameter_and_simulation_choices.ipynb`](notebooks/08_hyperparameter_and_simulation_choices.ipynb) — Empirical selection curves for `N = 300` particles, `dt = 5 min`, `K = 5` grouped/spatial-block CV, `KNN k`, `Ridge`/`LASSO α`, `DBSCAN 35 km`, `k-means k = 5`, `ARMA(3,0,3)`, and `w = 0.35` opinion pooling.
* **Package Reference (`src/`):**
  [`src/profiles/README.md`](src/profiles/README.md) · [`src/ingest/README.md`](src/ingest/README.md) · [`src/modules/README.md`](src/modules/README.md) · [`src/models/README.md`](src/models/README.md) · [`src/psychology/README.md`](src/psychology/README.md) · [`src/voyage/README.md`](src/voyage/README.md) · [`src/agents/README.md`](src/agents/README.md) · [`src/utils/README.md`](src/utils/README.md)
