# Datasets, Validation Protocols & Empirical Benchmarks

This document provides the complete observational dataset inventory, out-of-sample evaluation protocols, historical benchmark tables, paired-wreck inverse calibration results, and machine learning performance metrics for **Stochastic Marine Drift (SMD)**. For a concise visual walkthrough, see [README.md](../README.md); for physical derivations and equations, see [methodology.md](methodology.md).

---

## 1. Observational Datasets & Provenance

All environmental grids, cyclone records, ocean drifter trajectories, and multi-source shipwreck catalogs are fetched and built reproducibly via [`scripts/reproduce_data.py`](../scripts/reproduce_data.py).

| Dataset | Primary Sources | Spatial / Temporal Coverage | Resolution & Scale | Modeling Role |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, BOEM Deep-Water ROV Surveys, OpenStreetMap, Wikipedia, Wikidata | Caribbean, Gulf of Mexico & Western Atlantic ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) | `5,647` deduplicated wrecks (`1,060` corroborated across $\ge 2$ registries; `1,109` directly sounded, including `610–2,100 m` copper-sheathed ROV hulls) | Haversine `DBSCAN` corridors, `PCA/k-means` physical regimes, spatial-block depth residual regression, NOAA S-57 hazard classification, GNN corridor density |
| **Archival Historical Vessel Cohort** | Wikimedia XML archive + structured Qwen 3.6 27B extraction, NOAA enrichment & public AGI (*Carrera de Indias*) index | 1500s–2020s regional casualties & near-misses | `783` Wikipedia vessels + `13` AGI/PARES *Flota* loss records ([`data/raw/external/agi_colonial_shipwrecks.json`](../data/raw/external/agi_colonial_shipwrecks.json)) | Pre-loss foundering hazard retraining, casualty-fate classification, automated colonial & modern dossier lookup |
| **Paired Found-Wreck Calibration Catalog** | NOAA AWOIS Direct surveys, WWII U-Boat *Kriegstagebücher* (`uboat_boem_paired_wrecks.json`), BOEM ROV multibeam surveys, LLM-mined & archival-recovered AWOIS casualties, USCG/NTSB reports, colonial depositions ([`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json)) | 1622–2021 discovered wrecks with paired surface & seafloor positions (`2.0–4,694 m` depths) | `78` provenance-cited wrecks (`55` calibration [`39 SPS` + `16 LKP`], `10` withheld benchmarks, `13` withheld blind holdouts) | Cross-century windage & descent calibration, Leave-One-Wreck-Out CV, blind localization holdout testing |
| **Bathymetry, Coral Reefs & Coastlines** | NOAA CUDEM (1/3s), NOAA CRM (3s), NOAA ETOPO 2022 (30s), NOAA ENC S-57 Reefs, Natural Earth 10m Land & Reefs | $8^\circ\text{N}\text{–}36^\circ\text{N}$, $99^\circ\text{W}\text{–}54^\circ\text{W}$ | `~10 m` CUDEM surf DEMs, `~90 m` CRM tiles, `30s` ETOPO 2022, `914` coral/shoal crest polygons, and `692` vector land polygons | Fine-scale surf-bar & coral-crest grounding, vector island blocking, 3D descent floor, slope & coast-distance covariates |
| **Surface & 3D Ocean Currents** | HYCOM GOFS 3.1 / GLBy0.08 Reanalysis, NOAA PSL GODAS & NOAA AOML GDP | Daily 3D eddy-resolving patches (`1993+`) + `0.25°` monthly climatology + 10-level baroclinic 3D grid (`0–4,000 m`) | `0.08°` ($\approx 8\text{ km}$) daily 3D eddies + `0.25°` monthly + pre-1993 jet-meander ensembles | Eddy-resolving daily drift (`1993+`), boundary-jet meander realizations, 3D water-column descent & ascent |
| **Historical Atmospheric, Wave & Shipboard Reanalysis** | Open-Meteo ERA5 + ECMWF ERA5-Wave (1950–present), ERA5 Wind (1940–1949), NOAA 20CRv3 (1836–1939) & NOAA ICOADS Shipboard Logs (1800–1939, `1,680` monthly grids / `176,935` ship-track cells) | Sub-daily wind sequences, directional swell/Stokes drift & pre-1940 ship-logbook wind/pressure | Hourly ERA5 + ERA5-Wave $(H_s, T_p, \theta_{\text{wave}}, \mathbf{u}_{\text{Stokes}})$, 3-hourly 20CRv3, and `icoads_caribbean_1800_1939.npz` | Forerunner hurricane swell Stokes drift, crossed-sea steepness, and pre-ERA5 / pre-20CRv3 forcing |
| **Tropical Cyclone Best Tracks** | NOAA NCEI IBTrACS v04r01 (North Atlantic) | 1851–2026 (`1,936` regional storms, `76,457` fixes) | 6-hourly track positions, central pressure, maximum wind & radius + `2,110` monthly ACE rows | Moving Holland `StormTrack` vortices, multi-century seafloor storm dispersal, `ARMA`/`SARIMA` forecasting |
| **Lagrangian Ocean Drifters** | NOAA AOML Global Drifter Program (`drifter_6hour_qc`) | 2023–2025 regional buoy trajectories | `145,820` 6-hourly QC fixes $\rightarrow$ `6,004` non-overlapping 24h drift legs across `226` buoys | Causal drift physics benchmarking, scenario weighting, buoy-grouped residual ML |

---

## 2. Anti-Leakage & Out-of-Sample Evaluation Design

Historical localization and geospatial machine learning models are susceptible to spatial autocorrelation and post-loss target leakage if resting-site attributes enter training features. The evaluation suite enforces strict separation across every task:

1. **Strict Partitioning of the 78 Paired Wrecks**:
   * `55` `calibration` wrecks (`39 SPS` + `16 LKP`, `2.0–1,960 m` depths) fit `InverseBacktrackModel`.
   * All `10` `curated_benchmark` wrecks (`cases/benchmarks/*.yaml`) and all `13` `blind_holdout` NOAA AWOIS wrecks are **excluded** from inverse parameter fitting and variance calibration.
2. **Anchor-Only Environmental Forcing**:
   * During calibration and search, ocean currents, reanalysis winds, IBTrACS cyclone proximity, and water depths are queried strictly at the reported surface anchor (`LKP`/`SPS`) or along simulated trajectories—never at the seafloor resting site.
3. **Pre-Loss Foundering & Fate Covariates**:
   * `DynamicFounderingModel` excludes non-environmental losses (combat sinkings and deliberate scuttlings) and omits resting-site bathymetry and narrative outcome text.
   * Casualty-fate classifiers report both a **Strictly Pre-Loss Regime** (vessel geometry, era, and open-basin storm climatology only) and a **Site-Context Regime** (adding corridor bathymetry and coastal distance) while always excluding post-loss `cause_of_loss`.
4. **Grouped & Spatial-Block Cross-Validation**:
   * **Ocean Drifters**: `GroupKFold` grouped by drifter `buoy_id` (`56` unseen buoys / `1,463` legs in the held-out test set) so consecutive legs from the same buoy never straddle train and test splits.
   * **Sounded Bathymetry Residuals**: $1^\circ \times 1^\circ$ geographic spatial-block cross-validation across `1,102` sounded wrecks, with `StandardScaler -> PCA -> k-means` regime clusters fitted strictly inside each training fold and post-survey `CATWRK` flags excluded.
   * **Time-Series & Convoy GNN**: Strict temporal cutoffs (`1950–2014` train $\rightarrow$ `2015–2025` holdout for IBTrACS monthly ACE, computing seasonal profiles on training years only; pre-2010 train $\rightarrow$ post-2010 holdout for Convoy GAT hurricane crossings).

---

## 3. Withheld Historical Shipwreck Benchmark Suite (1622–2015)

Evaluated via [`src/models/validation.py`](../src/models/validation.py) (`num_particles=80`, `rng_seed=42`, exact `contourpy` 2D KDE Highest Posterior Density polygons over 3-arc-second NOAA CRM + 30-arc-second NOAA ETOPO 2022 composite bathymetry, Natural Earth 10m vector coastlines, daily HYCOM / AOML currents, HYCOM 3D deep currents, J2000 harmonic tides, moving IBTrACS cyclone tracks, pre-loss foundering survival, era-anisotropic navigation priors, tactical seamanship, and paired-wreck inverse verification):

* **Aggregate Summary (`N = 10` withheld wrecks, strictly pre-discovery priors & normalized LKP opinion pooling)**:
  * **95% HPD Containment**: **9 / 10 (`90.0%`)**
  * **80% HPD Containment**: **8 / 10 (`80.0%`)**
  * **50% HPD Containment**: **4 / 10 (`40.0%`)**
  * **Mean Leak-Free Search Area Reduction (SAR)**: **`81.1%`** (minimum `65.3%`)
  * **Mean Peak (MAP) Localization Error**: **`9.45 km`**
  * **Mean Seafloor Termination Rate**: **`77.1%`**

| Historical Case | Year | Depth (m) | Naive Area ($\text{km}^2$) | Forward 95% ($\text{km}^2$) | Joint 95% ($\text{km}^2$) | Area Reduction (SAR) | Peak Error (km) | In 50% / 80% / 95% HPD | Post-Loss Storm Migration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Nuestra Señora de Atocha* | 1622 | 17 | 4,310.1 | 1,011.3 | **702.1** | **83.7%** | **3.58** | Yes / Yes / Yes | 1,390 m (`3.6 × 1.4 km`) |
| *Santa Margarita* | 1622 | 8 | 4,310.1 | 892.1 | **674.0** | **84.4%** | **3.61** | Yes / Yes / Yes | 1,849 m (`3.5 × 1.4 km`) |
| *Urca de Lima* (1715 Fleet) | 1715 | 4 | 4,310.1 | 490.7 | **256.9** | **94.0%** | **2.32** | No / No / No* | 1,587 m (`2.5 × 1.0 km`) |
| *HMS Looe* | 1744 | 15 | 2,424.5 | 544.1 | **571.0** | **76.5%** | **10.37** | No / Yes / Yes | 2,099 m (`2.8 × 1.1 km`) |
| *HMS Fowey* | 1748 | 8 | 2,424.5 | 725.4 | **675.7** | **72.1%** | **8.15** | Yes / Yes / Yes | 2,417 m (`3.1 × 1.3 km`) |
| *El Cazador* | 1784 | 88 | 15,559.6 | 5,590.1 | **5,398.5** | **65.3%** | **23.44** | No / Yes / Yes | 0 m (below wave base) |
| *SS Central America* | 1857 | 2,200 | 6,734.6 | 1,412.6 | **1,095.4** | **83.7%** | **10.81** | No / Yes / Yes | 0 m (abyssal plain) |
| *RMS Rhone* | 1867 | 15 | 2,424.5 | 574.7 | **350.6** | **85.5%** | **3.35** | Yes / Yes / Yes | 1,788 m (`2.3 × 0.9 km`) |
| *SS Valbanera* | 1919 | 12 | 8,447.9 | 1,391.0 | **1,635.0** | **80.7%** | **14.05** | No / Yes / Yes | 738 m (`2.0 × 0.8 km`) |
| *SS El Faro* | 2015 | 4,694 | 6,734.6 | 1,081.6 | **1,021.9** | **84.8%** | **14.77** | No / No / Yes | 0 m (abyssal plain) |

*\*Note on Urca de Lima (1715):* The joint posterior concentrates into a narrow `256.9 km²` nearshore surf-zone strip whose peak sits just `2.32 km` seaward of the final shallow beaching site (`4 m` depth off Fort Pierce Inlet).

### Comparison Against Documented Discovery Expeditions

| Shipwreck | Historical Expedition / Prior Search Zone | Model 95% Search Zone | Model 50% Core Zone | Peak Distance Error | Comparative Context |
| :--- | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar grid surveyed by Columbus-America Discovery Group (Stone, 1992) | **`1,095.4 km²`** | **`~270 km²`** | **`10.81 km`** | Model 95% zone is **3.3× smaller** than the 1986 sonar survey box and contains the `2,200 m` wreck inside the 80% & 95% contours |
| ***Nuestra Señora de Atocha* (1622)** | `~610 km²` Marquesas / Hawk Channel / Quicksands salvage corridor searched 1970–1985 (after earlier searches 100+ km east near Matecumbe Key) | **`702.1 km²`** | **`~170 km²`** | **`3.58 km`** | Using `~90 m` Marquesas CRM bathymetry, lands within `3.58 km` of the primary ballast mound (inside the 50% core) and reproduces the NW Hawk Channel storm scatter |
| ***El Cazador* (1784)** | `15,560 km²` (`38 nmi`) open-Gulf dead-reckoning zone; unfound by 1784 Spanish coastal searches and discovered accidentally by a trawler in 1993 | **`5,398.5 km²`** | **`~1,350 km²`** | **`23.44 km`** | Cuts the open-shelf search area by **`65.3%`** under strictly pre-discovery winter *Norte* priors (zero post-1993 clues) and places the wreck inside the 80% & 95% contours |
| ***SS El Faro* (2015)** | `~343 km²` (`100 sq nmi`) USNS *Apache* side-scan sonar box guided by modern minute-by-minute SAT-C/VDR GPS fixes (NTSB `MAR-17/01`) | **`1,021.9 km²`** | **`~245 km²`** | **`14.77 km`** | Driven by daily HYCOM GOFS 3.1 3D eddy currents (`2015-10-01T09:00`) with pre-discovery `3.5 nmi` archival uncertainty (`84.8%` reduction vs. `25 nmi` circle) |

---

## 4. Strictly Blind NOAA AWOIS Hydrographic Holdouts (`N = 13`)

Thirteen high-precision discovered wrecks from NOAA's Automated Wreck and Obstruction Information System (verified by wire-drag, multibeam, or side-scan hydrographic surveys and paired with independent Coast Guard / Naval casualty fixes and date-specific ERA5 / ERA5-Wave winds) were held out completely from model development and evaluated with zero parameter tuning, zero downstream debris clues, and anchor-appropriate `SPS` (`0 h`) vs. `LKP` priors (`run_blind_paired_benchmark`):

* **95% / 80% / 50% HPD Containment**: **13 / 13 (`100.0%`)**
* **Blind Localization Mean Peak Error**: **`1.98 km`** (**`1.84 km`** inverse backtrack error vs. `1.94 km` naive zero-drift)
* **Mean Search Area Reduction**: **`53.1%`**

---

## 5. Paired-Wreck Inverse Backtracker Calibration & Cross-Century Transfer

Fitted on the `55` non-benchmark, non-holdout calibration wrecks (`39 SPS` + `16 LKP`, spanning `2.0–1,960 m` depth) in [`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json) via [`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py):

* **Learned Universal Parameters (`data/processed/inverse_backtracker_model.json`)**:
  * Aerodynamic windage coefficient: $k_{\text{windage}} = 0.0237$ (`timber_sail_windage_mult = 1.0143`, multiplying $R_w = \sqrt{A_{\text{above}}/A_{\text{below}}}$)
  * Surface current coupling: $c_{\text{curr}} = 0.4389$
  * Crosswind/Ekman deflection angle: $\theta_{\text{defl}} = +10.36^\circ$ (clockwise right of wind in Northern Hemisphere)
  * Subsurface descent current scaling: $\beta_{\text{sub}} = 0.5454$
  * Base rapid-plunge SPS uncertainty: $\sigma_{\text{sps},0} = 1,396.7\text{ m}$ (median observed calibration seafloor-to-SPS offset `1.04 km` across `2.0–1,960 m` depth)
* **Out-of-Sample Surface Origin Reconstruction**:
  * **Leave-One-Wreck-Out CV (`LKP` calibration pairs)**: Reduces surface-to-seafloor origin error from `6.28 km` (naive zero-drift assumption) to **`2.46 km` median / `3.95 km` mean** (`-60.8%` median reduction, `-37.1%` mean reduction), and reduces blind holdout backtrack error on the 13 untouched NOAA AWOIS wrecks from `1.94 km` to **`1.84 km`**.
  * **Cross-Century Transfer (20th-Century Steel $\rightarrow$ Pre-1900 Historical)**: Trained strictly on `modern_20c` steel vessels and evaluated blind on `4` non-benchmark `historical_pre1900` wooden/iron vessels via shared $R_w$ and mass geometry, reducing mean error from `5.83 km` to **`4.90 km`** (`-16.0%`).

---

## 6. Unfound Historical Target Projections (`cases/missing/<case_id>/`)

Generated via `python scripts/build_case_packages.py` and `python scripts/build_web_explorer.py` (producing per-case `dossier.yaml`, `README.md`, `search_contours.png`, `search_map.html`, and the unified 22-case interactive explorer hosted at [`https://ianconery.github.io/stochastic-marine-drift/`](https://ianconery.github.io/stochastic-marine-drift/) from [`docs/explorer/index.html`](explorer/index.html)):

| Unfound Target | Year | Primary Loss Corridor | Naive Area ($\text{km}^2$) | Model 95% HPD ($\text{km}^2$) | Area Reduction (SAR) | Predicted MAP Peak | Mean Predicted Depth |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| *1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*) | 1715 | Treasure Coast barrier shelf, FL | 5,215.3 | **523.0** | **90.0%** | `27.86°N, 80.44°W` | 17 m |
| *SS Sylvia L. Ossa* | 1976 | West of Bermuda, Sargasso Sea | 21,820.1 | **2,757.1** | **87.4%** | `32.24°N, 67.50°W` | 5,029 m |
| *SS Marine Sulphur Queen* | 1963 | Southwestern Florida Straits / Dry Tortugas slope | 21,820.1 | **3,486.8** | **84.0%** | `24.47°N, 82.99°W` | 175 m |
| *San Miguel* (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | 8,447.9 | **2,318.6** | **72.6%** | `19.92°N, 70.95°W` | 420 m |
| *USS Sea Hawk (SP-2365)* | 1919 | Florida Keys Category-4 Hurricane corridor | 6,734.6 | **1,899.2** | **71.8%** | `24.43°N, 81.88°W` | 218 m |
| *Nuestra Señora del Juncal* | 1631 | Outer Campeche Bank north of Cayo Arcas | 11,034.0 | **3,547.9** | **67.9%** | `20.49°N, 91.97°W` | 119 m |
| *USS Cyclops (AC-4)* | 1918 | Northern Puerto Rico Trench / Mona approach | 38,791.3 | **13,836.6** | **64.3%** | `19.72°N, 66.60°W` | 7,569 m |
| *HMS Atalanta* | 1880 | North Atlantic / Bermuda winter gale corridor | 32,595.5 | **12,112.0** | **62.8%** | `32.57°N, 63.95°W` | 3,781 m |
| *Santísima Trinidad* (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | 13,199.8 | **5,012.5** | **62.0%** | `23.36°N, 82.18°W` | 1,359 m |
| *HMS Persian* (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | 6,734.6 | **2,905.2** | **56.9%** | `20.59°N, 69.86°W` | 24 m |
| *SS Cubadist* | 1920 | Gulf Stream wall SSW of Diamond Shoals | 8,447.9 | **3,765.2** | **55.4%** | `33.60°N, 75.80°W` | 2,988 m |
| *I'm Alone* (*1923 Rum-Running Schooner*) | 1929 | Deep central Gulf of Mexico off Louisiana | 6,206.6 | **3,200.5** | **48.4%** | `25.91°N, 90.76°W` | 3,386 m |

---

## 7. Hybrid Physics-Guided Machine Learning, Time-Series & Survival Benchmarks

### 7.1 NOAA Global Drifter Program 24-Hour Trajectory Prediction (`6,004` legs; `56` held-out test buoys, `1,463` test legs)

| Model Formulation | Mean 24h Error (km) | Median Error (km) | 95th Percentile Error (km) | Out-of-Sample $R^2$ | Reduction vs. Zero-Drift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Drift Baseline (Remain at Initial Fix) | 21.39 | 17.84 | 50.12 | -0.011 | — |
| Monthly Surface Current Climatology Only (`S2`) | 20.91 | 17.42 | 48.65 | 0.058 | -2.2% |
| Top-3 Causal Physics Equal Ensemble | 12.75 | 10.61 | 29.84 | 0.641 | -40.4% |
| Single Best Physics Solver (`S1`: Currents + Leeway + Stokes) | 10.86 | 8.95 | 25.91 | 0.721 | -49.2% |
| Inner-CV Weighted Physics (`HistGradientBoosting` Scenario Ranker) | 10.77 | 8.86 | 25.65 | 0.726 | -49.6% |
| Weighted Physics + Polynomial `Ridge` Residual ML | 9.74 | 7.98 | 24.18 | 0.748 | -54.5% |
| **Weighted Physics + `RandomForest` / `HistGradientBoosting` Residual ML** | **9.58** | **7.77** | **23.85** | **0.770** | **-55.2%** |

### 7.2 Sounded Shipwreck Bathymetry Residual Regression (`1,109` wrecks, outer $1^\circ \times 1^\circ$ Spatial-Block CV)

| Estimator | Log-Depth $R^2_{\log}$ | Median Absolute Error (m) | Mean Absolute Error (m) |
| :--- | :---: | :---: | :---: |
| Training-Fold Median Depth Baseline | -0.012 | 6.44 | 25.55 |
| Coarse 1-Arc-Minute NOAA ETOPO1 Alone | -0.009 | 3.10 | 36.82 |
| Pure ML Covariates (Without ETOPO1 Baseline, no raw lat/lon) | 0.118 | 5.27 | 37.73 |
| Hybrid (ETOPO1 + In-Fold `PCA/k-means` Regimes + Residual `LASSO`) | 0.481 | 3.60 | **23.61** |
| **Hybrid (ETOPO1 + In-Fold `PCA/k-means` Regimes + Residual Poly-`Ridge`)** | **0.520** | **3.23** | 28.29 |

### 7.3 IBTrACS Monthly Cyclone Energy, Casualty Classifiers & Survival Retraining

* **Monthly Tropical Cyclone Energy (`1950–2014` train $\rightarrow$ `2015–2025` 1-step rolling holdout, `132` months, $\log(1 + \text{ACE})$)**:
  * Training-Years Seasonal Climatology: $\text{RMSE}_{\log 1p} = 0.7964$ ($R^2 = 0.6700$)
  * Deseasonalized `ARMA(3,0,3)`: $\text{RMSE}_{\log 1p} = 0.7919$ ($R^2 = 0.6738$)
  * **`SARIMA(1,0,1)(1,0,1,12)`**: **$\text{RMSE}_{\log 1p} = 0.7849$ ($R^2 = 0.6795$)**
* **Historical Casualty-Fate & Reef-Grounding Classification (`N = 783`, `590` train / `193` test)**:
  * **Strictly Pre-Loss Regime** (excluding site depth and coast distance): Binary reef-grounding ROC-AUC **`0.794`** (`HistGradientBoosting`); 4-class macro OvR ROC-AUC **`0.782`**.
  * **Site-Context Regime** (including corridor depth and coastal proximity): Binary reef-grounding ROC-AUC **`0.800`**; 4-class macro OvR ROC-AUC **`0.796`** (`RandomForest`).
* **NOAA S-57 Navigation Hazard Classification (`N = 4,339` charted wrecks, $1^\circ \times 1^\circ$ spatial-block holdout, physical geometry & storm exposure without raw lat/lon)**:
  * 3-class macro OvR ROC-AUC **`0.810`**, macro-F1 **`0.630`**, balanced accuracy **`0.668`** (`RandomForest`).
* **Pre-Loss Foundering Survival & Convoy GAT Retraining ([`src/models/retrain_pipeline.py`](../src/models/retrain_pipeline.py))**:
  * Non-benchmark natural marine casualties (`421` train / `142` test after filtering benchmark, holdout, scuttled, and combat sinkings; `80.1%` real NOAA environmental forcing): holdout C-index / ROC-AUC **`0.6176`**, calibrated Brier score **`0.1127`**, blind paired-wreck localization SAR **`52.7%`**.
  * Colonial Convoy `GATConv` network (21 nodes, 25 routes, 7-feature signed wind-vector edges; pre-2010 IBTrACS train $\rightarrow$ post-2010 IBTrACS holdout): holdout MSE loss **`0.00024`** (train `0.00027`).

### 7.4 Experimental Addition: Human & Captain Crisis Psychology Ablation (`src/psychology/`)

Evaluated via matched Common Random Numbers (`num_particles=120`, `dt_seconds=600.0`, `rng_seed=42`) across the `10` canonical historical benchmarks plus the experimental *Queen Anne's Revenge* (1718, Edward Teach / "Blackbeard") dossier ([`cases/experimental/queen_annes_revenge_1718.yaml`](../cases/experimental/queen_annes_revenge_1718.yaml)):

| Configuration | All 11 Wrecks Mean Error | All 11 Wrecks Median Error | 10 Standard Benchmarks Mean | 10 Standard Benchmarks Median | 95% HPD Containment |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pass 1: Pure Physics (`off`, default)** | `5.82 km` | `6.21 km` | `6.35 km` | `6.76 km` | `90.9%` (`10/11`) |
| **Pass 2a: `Year` $\times$ `Flag` $\times$ `Service` Doctrine (Neutral Captain)** | `5.45 km` | `4.81 km` | `5.96 km` | `6.06 km` | `90.9%` (`10/11`) |
| **Pass 2b: Full `Doctrine` + `CaptainPersonaProfile` (`on`)** | **`5.39 km`** (`-7.4%`) | **`4.81 km`** (`-22.5%`) | **`5.90 km`** (`-7.1%`) | **`6.06 km`** (`-10.4%`) | **`90.9%`** (`10/11`) |

* **Where Behavioral & Captain Modeling Improves Accuracy**: Deliberate inlet/sandbar groundings (*Queen Anne's Revenge* 1718: `0.54 km` pure physics $\rightarrow$ `0.36 km` generic pirate doctrine $\rightarrow$ **`0.26 km`** Blackbeard persona; *Urca de Lima* 1715: `2.58 km` generic treasure-convoy doctrine $\rightarrow$ **`2.14 km`** Capt. Miguel de Lima life-saving beaching persona), tactical roadstead exits (*RMS Rhone* 1867: `3.15 km` $\rightarrow$ **`3.05 km`**), and high-windage 1622 gale drifts (*Santa Margarita*: `6.21 km` $\rightarrow$ **`4.04 km`**; *Atocha*: `1.42 km` $\rightarrow$ **`1.25 km`**).
* **Where Pure Physics Remains Preferable (Why `off | on | compare` Is Retained)**: On vessels whose propulsion/boilers failed early in open water while dossier `initial_damage_fraction < 0.70` (*SS Central America* 1857: `9.72 km` $\rightarrow$ `10.38 km`; *SS Valbanera* 1919: `4.37 km` $\rightarrow$ `4.81 km`), assuming prolonged active helm quartering slightly resists passive downwind drift (`+0.4–0.7 km`, still within 95% HPD). Running `--crew-psych compare` exposes both passes side-by-side.

---

## 8. Reproducible Analysis Notebooks (`notebooks/`)

All empirical tables and diagnostic plots are reproducible in the seven executed Jupyter notebooks under [`notebooks/`](../notebooks/):

1. [`01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) — Multi-source registry audit (`5,647` wrecks), bathymetric distributions, sounded vs. ETOPO1 residuals, and archival casualty tables (`783` vessels).
2. [`02_spatial_corridors_and_regimes.ipynb`](../notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` coastal shipwreck corridors (`11` clusters + `694` isolated offshore wrecks) and `PCA -> k-means` physical regimes.
3. [`03_cyclone_climatology_forecasting.ipynb`](../notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS monthly ACE decomposition, stationarity tests, and 2015–2025 `ARMA` / `SARIMA` holdout forecasts.
4. [`04_drift_and_bathymetry_residual_models.ipynb`](../notebooks/04_drift_and_bathymetry_residual_models.ipynb) — Causal drift physics vs. buoy-grouped `Ridge`/`LASSO`/`Huber` residuals (`6,004` legs) and spatial-block sounded depth models (`1,109` wrecks).
5. [`05_historical_bidirectional_search.ipynb`](../notebooks/05_historical_bidirectional_search.ipynb) — Coupled Forward + Inverse Check + Backward localization across the `10` withheld historical wrecks, `13` blind NOAA AWOIS holdouts, component ablations, and `12` unfound targets.
6. [`06_scenario_weighting_and_fate_classification.ipynb`](../notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Inner-CV physics scenario rankers, tree-ensemble drift residuals, pre-loss vs. site-context casualty classifiers, and NOAA S-57 hazard models.
7. [`07_experimental_crew_psychology.ipynb`](../notebooks/07_experimental_crew_psychology.ipynb) — **Experimental addition:** `year` $\times$ `flag` $\times$ `service` crisis doctrine, manual bilge-pump stamina decay, navigator "phantom position" belief lag, Blackbeard / *Urca de Lima* counterfactuals, and the 11-wreck seed-matched ablation.
