# Datasets, Validation Protocols & Empirical Benchmarks

Observational dataset inventory, anti-leakage cross-validation protocols, historical benchmark results, hyperparameter sweeps, and unfound-shipwreck projections for **PROWL** (**PR**obabilistic **O**cean **W**reck **L**ocalization).

* **Overview & Terminology:** [README.md](../README.md) · [Domain Primer & Glossary](domain_primer_and_glossary.md) · [Technical Runbook](runbook.md)
* **Equations & Derivations:** [Methodology](methodology.md)

---

## 1. Public Datasets & Provenance (No API Keys Required)

All environmental grids, cyclone records, drifter buoy tracks, and shipwreck catalogs are fetched and built via [`scripts/reproduce_data.py`](../scripts/reproduce_data.py) and [`scripts/fetch_water_column_and_surge_data.py`](../scripts/fetch_water_column_and_surge_data.py).

| Dataset | Public Sources | Spatial / Temporal Scope | Scale & Resolution | Modeling Role |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct (`3,291`), NOAA AWOIS (`1,731`), EMODnet / UKHO (`1,418`), Wikipedia (`227`), OpenStreetMap (`217`), EMODnet / SHOM (`120`), Wikidata (`81`), BOEM Deep-Water ROV (`7`) | Caribbean, Gulf of Mexico & Western Atlantic ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) | **`7,092`** deduplicated wrecks (`1,296` corroborated across $\ge 2$ registries; **`2,514`** directly sounded; **`5,832`** S-57 hazard-classified) | Haversine `DBSCAN` hazard corridors, `PCA + k-means` physical regimes, spatial-block depth residual regression, S-57 hazard classification |
| **Archival Historical Vessel Cohort** | Wikimedia XML archive + structured extraction, NOAA enrichment & public AGI (*Carrera de Indias*) index | 1500s–2020s regional casualties & near-misses | **`783`** archival vessels (`590` train / `193` test) + `13` AGI/PARES *Flota* loss records | Pre-loss foundering survival model (`563` natural casualties: `421` train / `142` test), casualty-fate classification, dossier drafting |
| **Paired Found-Wreck Catalog** | NOAA AWOIS hydrographic surveys, UKHO/EMODnet surveys, WWII U-Boat logs, BOEM ROV multibeam surveys, USCG/NTSB boards, colonial depositions ([`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json)) | 1622–2021 discovered wrecks pairing surface (`SPS`/`LKP`) & seafloor fixes (`2.0–4,694 m`) | **`91`** cited wrecks (`56 SPS` + `35 LKP`): **`68`** calibration (`48 SPS` + `20 LKP`), **`10`** withheld historical benchmarks, **`13`** withheld blind holdouts | Cross-century windage & descent calibration (`InverseBacktrackModel`), Leave-One-Wreck-Out CV, blind holdout localization |
| **Multi-Scale Bathymetry, Reefs & Coastlines** | NOAA CUDEM (`1/3s`), U.S. NOAA CRM (`3s`), NOAA Global DEM Mosaic (`9s–15s`), NOAA ETOPO 2022 (`30s`), leak-free `SubgridBathymetryResidualGrid`, NOAA S-57 Reefs, Natural Earth `10m` | $8^\circ\text{N}\text{–}36^\circ\text{N}$, $99^\circ\text{W}\text{–}54^\circ\text{W}$ | `23` regional high-res tiles (`6` `~10 m` CUDEM + `10` `~90 m` U.S. CRM + `7` `~270–450 m` non-U.S. Caribbean/Bermuda DEMs) over `~900 m` ETOPO 2022 + `0.05°` shoaling grid (`1,803` train wrecks), `914` coral/shoal polygons, `692` vector land polygons | Surf-bar & reef-crest grounding, coarse non-U.S. shelf shoaling correction, vector island blocking, 3D descent seabed floor |
| **Surface & 3D Ocean Currents** | HYCOM GOFS 3.1 / `GLBy0.08`, NOAA GODAS, NOAA AOML GDP & Global Argo GDAC | Daily 3D eddy patches (`1993+`), `0.25°` monthly surface climatology, `10`-level HYCOM 3D (`0–4,000 m`), `~1,000 m` Argo drift | `1/12°` (`~8 km`) daily 3D eddies + `0.25°` monthly + **`35,785`** Argo `~1,000 m` subsurface drift legs (`399` floats) | Daily eddy-resolving drift (`1993+`), pre-1993 Loop Current / Gulf Stream meander draws, 3D subsurface plunge & inverse verification |
| **Historical Weather, Waves & Ship Logs** | Open-Meteo ERA5 + ECMWF ERA5-Wave (`1950+`), ERA5 (`1940–1949`), NOAA 20CRv3 (`1836–1939`), NOAA ICOADS (`1800–1939`), CLIWOC 2.1 (`1750–1855`) | Hourly/3-hourly winds, directional swell/Stokes drift & digitized colonial logbooks | Hourly ERA5/ERA5-Wave, 3-hourly 20CRv3, `1,680` monthly ICOADS grids, **`17,411`** CLIWOC 2.1 Caribbean ship fixes (`14,668` wind vectors) | Sub-daily storm winds, forerunner hurricane swell, crossed-sea wave stress, pre-1851 shipboard wind priors |
| **Tropical Cyclones & Paleotempestology** | NOAA NCEI IBTrACS v04r01 + NOAA Paleo Study `20105` (Trouet et al. 2016 *PNAS*) | `1851–2026` best tracks (`1,936` regional storms, `76,457` fixes) + `1495–2010` annual paleo-cyclone index | 6-hourly eye positions, central pressure, $V_{\max}$ & `2,110` monthly ACE rows + `516` annual paleo-cyclone rows | Moving Holland `StormTrack` vortices, multi-century seafloor artifact scour, `ARMA`/`SARIMA` cyclone forecasting |
| **Ocean Drifters, Gliders & Storm Surge** | NOAA AOML GDP (`drifter_6hour_qc`), U.S. IOOS Hurricane Gliders, NOAA WOA23, NOAA CO-OPS Tides & Currents | `2017–2025` buoys, hurricane gliders, `102`-level (`0–5,500 m`) density & `12` hurricane landfall tide gauges | **`6,004`** 24h buoy legs (`226` buoys) + **`2,918`** storm/wake fixes (`143` buoys) + **`3,333`** glider rows + **`1,266`** hourly surge records | 24h drift residual ML, post-storm inertial wake, 3D seawater density $\rho(z)$ & pycnocline braking, coastal hurricane storm surge ($\eta_{\text{surge}}$) |

### 1.1 Cached 3D Water-Column, Storm-Surge, Non-U.S. Reef & Colonial Archive Files (`data/raw/environmental/`)

Fetched via [`scripts/fetch_water_column_and_surge_data.py`](../scripts/fetch_water_column_and_surge_data.py) (`20.2 MB` total on disk):

| Local File | Public Endpoint | Verified Contents | Active Module |
| :--- | :--- | :--- | :--- |
| `caribbean_woa23_3d_stratification.nc` (`8.28 MB`) | NOAA NCEI `WOA23` (`1991–2020` `1.00°` NetCDF) | `102` depth levels (`0–5,500 m`), `annual` / `winter` / `hurricane_season` $T$, $S$, UNESCO EOS-80 $\rho(z)$ (`1,022.9 → 1,048.4 kg/m³`), mixed-layer & pycnocline depth | [`src/modules/water_column.py`](../src/modules/water_column.py), [`src/modules/deep_water.py`](../src/modules/deep_water.py) |
| `argo_subsurface_drift_caribbean.csv` (`4.80 MB`) | Ifremer Global Argo GDAC ERDDAP (`ArgoFloats`) | `35,785` `~1,000 m` parking-depth drift legs across `399` floats (`2020–2025`, median `0.045 m/s`, P90 `0.111 m/s`) | [`src/modules/water_column.py`](../src/modules/water_column.py), [`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py) |
| `ioos_hurricane_glider_profiles.csv` (`0.39 MB`) | U.S. IOOS Hurricane Glider DAC (`gliders.ioos.us`) | `3,333` stratified `0–1,000 m` rows across `10` NOAA AOML & Navy hurricane ocean gliders | [`src/modules/water_column.py`](../src/modules/water_column.py) |
| `non_us_caribbean_bathymetry_tiles.npz` (`5.30 MB`) | NOAA NCEI Global DEM Mosaic ImageServer | `7` `9s–15s` (`~270–450 m`) tiles: Crooked/Acklins, W. Bahama Banks, Campeche/Cayo Arcas, Havana/Matanzas, Silver/Navidad Banks, Bermuda Reef Ring, Anegada/BVI | [`src/modules/coastal_bathymetry.py`](../src/modules/coastal_bathymetry.py) |
| `cliwoc21_caribbean_logbooks_1662_1855.csv` (`0.94 MB`) | PANGAEA CLIWOC 2.1 (`10.1594/PANGAEA.743343`) | `17,411` Spanish, British, Dutch & French ship logbook fixes (`1750–1855`), `14,668` wind vectors, `2,288` barometer readings | [`src/modules/icoads.py`](../src/modules/icoads.py) |
| `noaa_paleo_caribbean_pre1851_cyclones.csv` (`0.01 MB`) | NOAA NCEI Paleo Study `20105` | `516` annual `1495–2010 CE` Caribbean shipwreck & Florida Keys tree-ring hurricane activity records | [`src/modules/paleoclimate.py`](../src/modules/paleoclimate.py), [`src/models/post_depositional.py`](../src/models/post_depositional.py) |
| `noaa_coops_hurricane_storm_surge.csv` (`0.12 MB`) | NOAA CO-OPS DataGetter REST API | `1,266` verified hourly tide-gauge surge residuals across `12` hurricane landfall windows (`2017–2024`, peak surges `+0.63` to `+3.15 m`) | [`src/modules/storm_surge.py`](../src/modules/storm_surge.py), [`src/modules/collision.py`](../src/modules/collision.py) |
| `noaa_gdp_hurricane_passage_drifters.csv` (`0.36 MB`) | NOAA GDP $\times$ NOAA IBTrACS v04r01 | `2,918` storm-vortex (`1,376`) and `+12..48 h` post-storm inertial-wake (`1,542`) fixes across `143` buoys | [`src/modules/water_column.py`](../src/modules/water_column.py) |

---

## 2. Anti-Leakage & Out-of-Sample Evaluation Design

Geospatial and historical search models suffer from spatial autocorrelation and post-discovery target leakage if resting-site attributes enter training features. Four anti-leakage boundaries are enforced across every evaluation task:

1. **Three-Way Split of the 91 Paired Found Wrecks:**
   * `68` `calibration` wrecks (`48 SPS` + `20 LKP`, `2.0–1,960 m` depth) fit `InverseBacktrackModel`.
   * All `10` `curated_benchmark` wrecks (`cases/benchmarks/*.yaml`) and all `13` `blind_holdout` NOAA AWOIS survey wrecks are **excluded** from parameter fitting, uncertainty calibration, and the `1,803`-wreck `SubgridBathymetryResidualGrid` shoaling lookup (`10 km` spatial exclusion radius).
2. **Surface-Anchor Environmental Lookups Only:**
   * During calibration and search, winds, currents, hurricane distances, and water depths are queried strictly at the reported surface anchor (`LKP`/`SPS`) or along simulated trajectories—never at the ground-truth wreck coordinate.
3. **Strictly Pre-Loss Survival & Fate Predictors:**
   * `DynamicFounderingModel` excludes combat sinkings, deliberate scuttlings, and benchmark/holdout ships, training solely on pre-loss wave energy, freeboard, and cumulative storm stress while omitting resting-site water depth.
   * Casualty-fate classifiers report a **Strictly Pre-Loss Regime** (hull geometry, era, and basin storm rate only) alongside a **Site-Context Regime** (adding corridor depth and coast distance), while always excluding post-loss `cause_of_loss`.
4. **Grouped, Spatial-Block & Temporal Cross-Validation:**
   * **Ocean Drifters (`6,004` legs / `226` buoys):** 5-fold `GroupKFold(drifter_id)` keeps every buoy 100% in train (`170` buoys / `4,541` legs) or 100% in test (`56` unseen buoys / `1,463` legs).
   * **Sounded Bathymetry (`2,514` wrecks) & S-57 Hazard (`5,832` wrecks):** Outer `1° × 1°` geographic spatial-block `GroupKFold` (fitting `StandardScaler → PCA → k-means` strictly inside each fold and excluding raw lat/lon coordinates) prevents co-located harbor memorization.
   * **Time-Series & Convoy GNN:** Chronological cutoffs (`1950–2014` train $\rightarrow$ `2015–2025` holdout on IBTrACS monthly ACE; pre-2010 train $\rightarrow$ post-2010 holdout on Convoy GAT storm crossings).

---

## 3. Withheld Historical Shipwreck Benchmark Suite (`N = 10`, 1622–2015)

Evaluated via [`src/models/validation.py`](../src/models/validation.py) at **`num_particles = 300`**, **`dt_seconds = 300.0` (`5 min`)**, `rng_seed = 42`, blind to ground-truth wreck sites during simulation and spatial closure:

* **95% HPD Contour Containment:** **`10 / 10` (`100.0%`)**
* **80% HPD Contour Containment:** **`9 / 10` (`90.0%`)**
* **50% Core Contour Containment:** **`6 / 10` (`60.0%`)**
* **Mean Search Area Reduction (SAR):** **`81.6%`** (range `64.2%` to `95.0%`)
* **Peak (MAP) Localization Error:** **`8.43 km` mean / `7.74 km` median**
* **Mean Seafloor Termination Rate:** **`77.0%`**

| Historical Benchmark | Year | Depth (m) | Naive Area ($\text{km}^2$) | Model 95% HPD ($\text{km}^2$) | Area Reduction (SAR) | Peak Error (km) | In 50% / 80% / 95% HPD | Modeled Post-Loss Storm Scatter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Urca de Lima* (1715 Fleet) | 1715 | 4 | 4,310.1 | **217.3** | **95.0%** | **0.99** | Yes / Yes / Yes | `1,461 m` (`4.2 × 1.7 km`) |
| *Nuestra Señora de Atocha* | 1622 | 17 | 4,310.1 | **585.1** | **86.4%** | **1.76** | Yes / Yes / Yes | `1,657 m` (`7.1 × 2.9 km`) |
| *Santa Margarita* | 1622 | 8 | 4,310.1 | **610.6** | **85.8%** | **1.79** | Yes / Yes / Yes | `2,066 m` (`7.1 × 2.9 km`) |
| *RMS Rhone* | 1867 | 15 | 2,424.5 | **334.1** | **86.2%** | **3.71** | Yes / Yes / Yes | `1,625 m` (`4.3 × 1.7 km`) |
| *HMS Fowey* | 1748 | 8 | 2,424.5 | **667.8** | **72.5%** | **7.47** | Yes / Yes / Yes | `2,408 m` (`6.3 × 2.5 km`) |
| *HMS Looe* | 1744 | 15 | 2,424.5 | **564.5** | **76.7%** | **8.01** | No / Yes / Yes | `2,095 m` (`5.6 × 2.3 km`) |
| *SS Central America* | 1857 | 2,200 | 6,734.6 | **1,021.7** | **84.8%** | **10.36** | No / Yes / Yes | `0 m` (abyssal plain) |
| *SS Valbanera* | 1919 | 12 | 8,447.9 | **1,895.6** | **77.6%** | **12.27** | Yes / Yes / Yes | `696 m` (`4.0 × 1.6 km`) |
| *SS El Faro* | 2015 | 4,694 | 6,734.6 | **911.8** | **86.5%** | **14.88** | No / No / Yes | `0 m` (abyssal plain) |
| *El Cazador* | 1784 | 88 | 15,559.6 | **5,573.4** | **64.2%** | **23.09** | No / Yes / Yes | `0 m` (below wave base) |

### 3.1 Four-Way Coupling Ablation (`N = 300` Particles, 10 Historical Benchmarks)

Controlled ablation across the 10 historical benchmarks (`seed = 42`) isolating survival modeling, inverse verification, and open-ocean buoy residual transfer:

| Engine Configuration | 95% HPD | 80% HPD | 50% Core | Mean SAR | Mean Peak Error | Seafloor Termination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Physics Only (Multi-Scale DEMs + Currents + Surge + WOA23/Argo 3D + Storms) | `100.0%` | `90.0%` | `40.0%` | `81.5%` | `8.63 km` | `75.7%` |
| Physics + Pre-Loss Foundering Survival (`foundering_model.json`) | `100.0%` | `90.0%` | `50.0%` | `81.1%` | `9.04 km` | `77.0%` |
| **Physics + Foundering Survival + Paired-Wreck Inverse Check (Default, `w = 0.35`)** | **`100.0%`** | **`90.0%`** | **`60.0%`** | **`81.6%`** | **`8.43 km`** | **`77.0%`** |
| Physics + Foundering Survival + Pelagic GDP Buoy Residual (Domain Mismatch Check) | `100.0%` | `90.0%` | `50.0%` | `79.6%` | `8.59 km` | `75.1%` |

Adding pre-loss foundering survival and 68-wreck inverse verification lifts 50%-core containment from `40%` $\rightarrow$ `50%` $\rightarrow$ **`60%`**, reaches the highest search area reduction (**`81.6%`**), and achieves the lowest mean peak error (**`8.43 km`**), whereas applying a residual corrector trained on `15 m`-drogued open-ocean buoys degrades coastal reef precision (`8.59 km`, `79.6%` SAR) due to pelagic-vs.-littoral domain mismatch.

---

## 4. Strictly Blind NOAA AWOIS Hydrographic Holdouts (`N = 13`)

Thirteen hydrographically surveyed NOAA AWOIS wrecks (wire-drag, multibeam, and side-scan sonar sites paired with Coast Guard / naval casualty fixes and date-specific ERA5 / ERA5-Wave winds) were withheld from development and evaluated with zero downstream debris clues (`run_blind_paired_benchmark` at `num_particles = 300`):

* **95% / 80% / 50% HPD Containment:** **`13 / 13` (`100.0%`)**
* **Blind Localization Mean Peak Error:** **`1.87 km`** (**`1.83 km`** standalone inverse backtrack error vs. `1.94 km` naive zero-drift)
* **Mean Search Area Reduction:** **`55.1%`**

---

## 5. Paired-Wreck Inverse Backtracker Calibration & Cross-Century Transfer

Fitted on `68` non-benchmark, non-holdout wrecks (`48 SPS` + `20 LKP`, `2.0–1,960 m` depth) in [`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json) via [`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py):

* **Fitted Universal Constants (`data/processed/inverse_backtracker_model.json`):**
  * Windage coefficient: `k_windage = 0.0193` (`timber_sail_windage_mult = 1.099`, scaling $R_w = \sqrt{A_{\text{above}}/A_{\text{below}}}$)
  * Surface current coupling: `c_curr = 0.4596`
  * Crosswind/Ekman deflection: `deflection_deg = +4.98°` (clockwise right of wind in Northern Hemisphere)
  * Fallback column current scaling: `beta_subsurface = 0.3739` (superseded by 3D WOA23 baroclinic + Argo `1,000 m` column velocity when available)
  * Rapid-plunge SPS uncertainty base: `sps_sigma_base_m = 1,396.7 m` (`1.04 km` median observed seafloor-to-SPS offset across the 48 calibration SPS pairs; `1.00 km` across all 56 SPS pairs)
* **Out-of-Sample Origin Reconstruction:**
  * **Leave-One-Wreck-Out CV (`20` LKP calibration pairs):** Reduces surface-origin error from `6.17 km` (zero-drift baseline) to **`2.70 km` median / `3.81 km` mean** (`-56.2%` median / `-38.2%` mean reduction).
  * **Cross-Century Transfer (20th-Century Steel $\rightarrow$ Pre-1900 Wooden/Iron):** Trained strictly on `modern_20c` steel ships and tested blind on `5` non-benchmark `historical_pre1900` vessels via shared $R_w$ and mass geometry, lowering mean error from `7.46 km` to **`5.55 km`** (`-25.6%`).

---

## 6. Projections for 12 Unfound Historical Shipwrecks (`N = 300` Particles)

Generated via [`scripts/build_case_packages.py`](../scripts/build_case_packages.py) and [`scripts/build_web_explorer.py`](../scripts/build_web_explorer.py) (`num_particles = 300`, `dt = 300 s`, `seed = 42`):

| Unfound Target | Year | Primary Loss Corridor | Naive Area ($\text{km}^2$) | 50% Core ($\text{km}^2$) | 95% Search Zone ($\text{km}^2$) | Area Reduction (SAR) | Predicted MAP Peak | Mean Depth |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *1715 Plate Fleet Consort* (*Nieves / El Ciervo*) | 1715 | Treasure Coast barrier shelf, FL | 5,215.3 | **110.7** | **442.7** | **91.5%** | `27.8531°N, 80.4290°W` | 14 m |
| *SS Sylvia L. Ossa* | 1976 | West of Bermuda, Sargasso Sea | 21,820.1 | **661.7** | **2,959.8** | **86.4%** | `32.1956°N, 67.5329°W` | 5,034 m |
| *SS Marine Sulphur Queen* | 1963 | SW Florida Straits / Dry Tortugas slope | 21,820.1 | **977.1** | **4,808.2** | **78.0%** | `24.5406°N, 82.9451°W` | 182 m |
| *San Miguel* (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | 8,447.9 | **504.6** | **2,115.7** | **75.0%** | `19.9249°N, 70.9371°W` | 327 m |
| *Nuestra Señora del Juncal* | 1631 | Outer Campeche Bank north of Cayo Arcas | 11,034.0 | **640.6** | **2,901.9** | **73.7%** | `20.6961°N, 91.9210°W` | 97 m |
| *USS Sea Hawk (SP-2365)* | 1919 | Florida Keys Category-4 Hurricane corridor | 6,734.6 | **439.0** | **1,900.5** | **71.8%** | `24.4308°N, 81.8762°W` | 211 m |
| *USS Cyclops (AC-4)* | 1918 | Northern Puerto Rico Trench / Mona approach | 38,791.3 | **2,699.6** | **11,827.3** | **69.5%** | `19.7714°N, 66.6989°W` | 7,552 m |
| *Santísima Trinidad* (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | 13,199.8 | **1,217.0** | **4,709.0** | **64.3%** | `23.3822°N, 82.1345°W` | 1,387 m |
| *HMS Atalanta* | 1880 | North Atlantic / Bermuda winter gale corridor | 32,595.5 | **2,751.6** | **12,714.8** | **61.0%** | `32.5932°N, 63.9824°W` | 3,842 m |
| *SS Cubadist* | 1920 | Gulf Stream wall SSW of Diamond Shoals | 8,447.9 | **919.8** | **3,797.6** | **55.0%** | `33.6105°N, 75.7684°W` | 2,974 m |
| *HMS Persian* (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | 6,734.6 | **758.1** | **3,496.6** | **48.1%** | `20.6137°N, 69.8168°W` | 333 m |
| *I'm Alone* (*1923 Rum-Running Schooner*) | 1929 | Deep central Gulf of Mexico off Louisiana | 6,206.6 | **769.8** | **3,321.9** | **46.5%** | `25.9366°N, 90.7518°W` | 3,377 m |

---

## 7. Supervised, Unsupervised & Time-Series ML Benchmarks

### 7.1 24-Hour NOAA Ocean Drifter Trajectory Prediction (`6,004` legs / `226` buoys; `1,463` unseen test legs across `56` held-out buoys)

Evaluated under 5-fold `GroupKFold(drifter_id)`:

| Model Variant | Mean 24h Error (km) | Median Error (km) | 95th Percentile Error (km) | RMSE (km) | Out-of-Sample $R^2$ | Reduction vs. Zero-Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Zero-Drift Baseline (Remain at Start Fix) | 21.39 | 18.79 | 46.64 | 26.15 | -0.011 | — |
| Monthly Surface Current Climatology Only (`S2`) | 20.91 | 18.18 | 46.59 | 25.23 | 0.058 | -2.2% |
| Top-3 Physics Equal Mean (`S1, S2, S3`) | 12.75 | 10.92 | 28.00 | 15.59 | 0.641 | -40.4% |
| Single Best Physics (`S1`: Persistence + Ekman + Stokes) | 10.86 | 9.02 | 25.57 | 13.77 | 0.721 | -49.2% |
| OOF-Weighted Top-3 Physics (`HistGradientBoosting` Ranker) | 10.77 | 8.96 | 25.65 | 13.71 | 0.722 | -49.6% |
| Hybrid Physics + Polynomial `Ridge` Residual ($\alpha = 2000$) | 9.71 | 7.78 | **23.01** | 13.22 | 0.741 | -54.6% |
| Hybrid Weighted Physics + `HistGradientBoosting` Residual | 9.59 | 7.80 | 23.85 | **12.42** | **0.770** | -55.1% |
| **Hybrid Weighted Physics + `RandomForest` Residual** | **9.58** | **7.77** | 24.01 | 12.55 | 0.766 | **-55.2%** |

### 7.2 Sounded Shipwreck Bathymetry Residual Regression (`2,514` wrecks: `1,862` train / `652` test, `1° × 1°` Spatial-Block CV)

| Estimator | $\text{RMSE}_{\log 1p}$ | Log-Depth $R^2_{\log 1p}$ | Median Abs Error (m) | Mean Abs Error (m) |
| :--- | :---: | :---: | :---: | :---: |
| Training-Block Median Depth Baseline | 1.7410 | -0.0250 | 7.00 | 161.94 |
| Coarse 1-Arc-Minute NOAA ETOPO1 Alone | 1.3473 | 0.3861 | 4.96 | **36.96** |
| Direct ML-Only (`Poly-Ridge` without ETOPO1, no raw lat/lon) | 1.1006 | 0.5904 | 4.79 | 128.17 |
| Hybrid (`ETOPO1 + In-Fold PCA/k-means + Residual LASSO`, $\alpha = 0.005$) | 0.9263 | 0.7098 | 4.54 | 86.55 |
| **Hybrid (`ETOPO1 + In-Fold PCA/k-means + Residual Poly-Ridge`, $\alpha = 50$)** | **0.8858** | **0.7346** | **3.97** | 58.39 |

### 7.3 Clustering, Cyclone Time-Series, Classifiers & GNN Benchmarks

* **Unsupervised Spatial Corridors & Regimes (`7,092` wrecks):**
  * Haversine `DBSCAN` (`eps = 35 km`, `min_samples = 15`): identifies **`29`** coastal, island-arc, and reef shipwreck corridors while isolating **`1,296`** (`18.3%`) open-ocean wrecks as unforced pelagic points (`-1`).
  * Train-fitted `StandardScaler → PCA → k-means`: **`5`** principal components capture **`96.5%`** variance (exceeding the `90%` retention threshold, vs. `88.7%` at `4` PCs), partitioned into **`k = 5`** physical casualty regimes (including the low-Coriolis `Low-Cyclone Southern Caribbean Shelf`).
* **Monthly Tropical Cyclone Energy (`1950–2014` train $\rightarrow$ `2015–2025` 1-step rolling holdout, `132` unseen months, $\log(1 + \text{ACE})$):**
  * ADF stationarity test on deseasonalized training series: **`-13.68`** ($p < 10^{-16}$).
  * Seasonal Climatology Baseline: $\text{RMSE}_{\log 1p} = 0.7964$ ($R^2 = 0.6700$).
  * Deseasonalized `ARMA(3, 0, 3)` (`AIC = 1,749.2`): $\text{RMSE}_{\log 1p} = 0.7919$ ($R^2 = 0.6738$, raw RMSE `13.98`).
  * **`SARIMA(1,0,1)(1,0,1,12)`**: **$\text{RMSE}_{\log 1p} = 0.7849$ ($R^2 = 0.6795$)**.
* **Historical Casualty-Fate & Reef-Grounding Classification (`783` archival vessels: `590` train / `193` test):**
  * **Strictly Pre-Loss Regime** (zero resting-site bathymetry): Binary reef-grounding ROC-AUC **`0.7942`** (`HistGradientBoosting`); 4-class Macro-F1 **`0.5286`** (`RandomForest`, OvR ROC-AUC **`0.7823`**).
  * **Site-Context Regime** (including corridor bathymetry & coast proximity): Binary reef-grounding ROC-AUC **`0.8003`**; 4-class Macro-F1 **`0.5745`** (`RandomForest`, OvR ROC-AUC **`0.7964`**).
* **S-57 Navigation Wreck Hazard Classification (`5,832` charted wrecks across NOAA ENC & UKHO: `4,377` train / `1,455` test, `1° × 1°` Spatial-Block CV):**
  * `RandomForest` achieves **`0.6547` Macro-F1**, **`0.6835` balanced accuracy**, and **`0.8254` OvR ROC-AUC** using physical seafloor geometry and cyclone exposure without coordinate memorization.
* **Pre-Loss Foundering Survival & Colonial Convoy GNN ([`src/models/retrain_pipeline.py`](../src/models/retrain_pipeline.py)):**
  * `DynamicFounderingModel` (`563` non-benchmark natural casualties: `421` train / `142` test): holdout C-index / ROC-AUC **`0.6176`**, Brier score **`0.1127`**.
  * **`ConvoyBreakdownGNN`** (21 nodes, 25 routes; pre-2010 IBTrACS train $\rightarrow$ post-2010 holdout): holdout MSE **`0.00023`**.

### 7.4 Experimental Captain & Crew Crisis Psychology Ablation (`N = 300` Particles)

Evaluated via matched Common Random Numbers (`num_particles = 300`, `dt_seconds = 300.0`, `rng_seed = 42`) across all `10` historical benchmarks plus Blackbeard's *Queen Anne's Revenge* (1718, [`cases/experimental/queen_annes_revenge_1718.yaml`](../cases/experimental/queen_annes_revenge_1718.yaml)):

| Configuration | All 11 Wrecks Mean Error | All 11 Wrecks Median Error | 10 Standard Benchmarks Mean | 10 Standard Benchmarks Median | 95% HPD Containment |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pass 1: Pure Physics (`off`, default)** | **`7.90 km`** | **`7.47 km`** | **`8.43 km`** | **`7.74 km`** | **`100.0%` (`11/11`)** |
| **Pass 2a: `Year × Flag × Service` Doctrine (Neutral Captain)** | `8.16 km` | `7.71 km` | `8.68 km` | `8.37 km` | **`100.0%` (`11/11`)** |
| **Pass 2b: Full `Doctrine + CaptainPersonaProfile` (`on`)** | `8.20 km` | `7.71 km` | `8.72 km` | `8.37 km` | **`100.0%` (`11/11`)** |

* **Where Behavioral Modeling Improves Localization:** Deliberate inlet beachings and documented storm maneuvers improve under matched random seeds—*Atocha* (`1.76 → 1.54 km`), *HMS Looe* (`8.01 → 7.71 km`), *SS Central America* (`10.36 → 10.07 km`), *Urca de Lima* (`0.99 → 0.96 km`), and *RMS Rhone* (`3.71 → 3.21 km` under naval doctrine).
* **Why `off` Remains the Baseline:** On open-shelf Tier-3 losses or calm reef groundings with broad dead-reckoning uncertainty (*El Cazador* 1784: `23.09 → 24.72 km`; *HMS Fowey* 1748: `7.47 → 9.03 km`), prolonged helm-quartering assumptions introduce unverified drift offsets (`8.43 km` pure physics vs. `8.72 km` full persona across the 10 benchmarks). Keeping `off` as the baseline and exposing `--crew-psych compare` separates fluid mechanics from behavioral hypotheses.

---

## 8. Hyperparameter & Simulation Design Sweeps

Full validation and convergence sweeps appear in [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](../notebooks/08_hyperparameter_and_simulation_choices.ipynb):

<p align="center">
  <img src="assets/hyperparameter_selection.png" alt="PROWL — Empirical Hyperparameter and Simulation Design Choices" width="100%"/>
</p>

| Parameter | Selected Value | Empirical Justification |
| :--- | :---: | :--- |
| **Particles per Search (`N`)** | **`300`** | Sweeping `N ∈ {50, 80, 140, 200, 300, 500}` across the 10 withheld benchmarks reaches the localization elbow at `300` (`8.43 km` mean / `7.74 km` median, `10/10` in 95% HPD); `500` plateaus at `8.82 km`. |
| **RK2 Time Step (`dt`)** | **`300 s` (`5 min`)** | With `2.5 min` RK2 reef-grounding sub-steps (`~225 m` travel in hurricane drift), `dt = 5 min` matches `dt = 1 min` within seed variance while cutting runtime substantially. |
| **CV Folds & Grouping (`K`)** | **`K = 5` Grouped / Spatial** | Sweeping `K ∈ {2, 3, 5, 8, 10}` places `K = 5` at the bias–variance knee, while `GroupKFold(drifter_id)` and `1° × 1°` spatial blocks eliminate same-buoy and same-harbor leakage. |
| **KNN Neighbors (`k`)** | **`k = 15` / `k = 11`** | Out-of-fold sweeps across `k ∈ {1..45}` reach minimum drift error / stabilized Macro-F1 at `k = 15` on `4,377–4,541` training rows, while the smaller `590`-train vessel cohort peaks at `k = 11`. |
| **Regularization (`α`)** | **`Ridge 2000 / 50`; `LASSO 50 / 0.005`** | Degree-2 polynomial expansion produces `300+` interaction columns; 5-fold grouped/spatial-block RMSE reaches interior minima at `α = 2,000` (24h drift) and `α = 50` (sounded depth), while `LASSO α = 50` induces feature sparsity. |
| **Clustering (`eps`, `PCs`, `k`)** | **`35 km, m = 15`; `5 PCs`; `k = 5`** | The sorted 15th-nearest-neighbor Haversine distance curve bends at `35 km`; `5` PCs exceed the `90%` variance threshold (`96.5%`, vs. `88.7%` at `4` PCs); `k = 5` balances inertia elbow and silhouette score. |
| **Time-Series & Pooling (`p,q`, `w,γ`)** | **`ARMA(3,0,3)`; `w = 0.35, γ = 0.45`** | `ARMA(3,0,3)` minimizes `1950–2014` training AIC (`1,749.2`); logarithmic opinion-pooling weight `w = 0.35` (with `γ = 0.45` on independent downstream clues) lowers peak error while maintaining `100%` 95% HPD containment. |

---

## 9. Executed Analysis Notebooks (`notebooks/`)

1. [`01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) — Eight-source catalog audit (`7,092` wrecks), log-transformed bathymetric correlations, sounded vs. ETOPO1 residuals, and archival casualty tables (`783` vessels).
2. [`02_spatial_corridors_and_regimes.ipynb`](../notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` coastal and island-arc shipwreck corridors (`29` corridors + `1,296` isolated pelagic wrecks) and train-fitted `PCA → k-means` physical regimes (`k = 5`).
3. [`03_cyclone_climatology_forecasting.ipynb`](../notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS monthly ACE decomposition, ADF stationarity diagnostics, and `2015–2025` `ARMA` / `SARIMA` holdout forecasts.
4. [`04_drift_and_bathymetry_residual_models.ipynb`](../notebooks/04_drift_and_bathymetry_residual_models.ipynb) — 24-hour NOAA drifter physics vs. buoy-grouped `Ridge`/`LASSO`/`Huber` residuals (`6,004` legs) and `1° × 1°` spatial-block sounded depth models (`2,514` wrecks).
5. [`05_historical_bidirectional_search.ipynb`](../notebooks/05_historical_bidirectional_search.ipynb) — `300`-particle coupled localization across `10` withheld historical wrecks, `13` blind NOAA AWOIS holdouts, `4`-way coupling ablation, and `12` unfound targets.
6. [`06_scenario_weighting_and_fate_classification.ipynb`](../notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Inner-CV physics scenario rankers, tree-ensemble drift residuals, pre-loss vs. site-context casualty classifiers, and S-57 hazard models (`5,832` wrecks).
7. [`07_experimental_crew_psychology.ipynb`](../notebooks/07_experimental_crew_psychology.ipynb) — Experimental captain and crew crisis psychology (`Year × Flag × Service` doctrine, bilge-pump stamina decay, navigator "phantom position" lag, and 11-wreck `300`-particle counterfactual ablation).
8. [`08_hyperparameter_and_simulation_choices.ipynb`](../notebooks/08_hyperparameter_and_simulation_choices.ipynb) — Empirical selection curves for `N = 300` particles, `dt = 5 min`, `K = 5` folds & anti-leakage grouping, `KNN k`, `Ridge`/`LASSO α`, `DBSCAN 35 km`, `PCA/k-means`, `ARMA(3,0,3)`, and `w = 0.35` opinion pooling.
