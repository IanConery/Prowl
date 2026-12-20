# Simulation Engines & Statistical / ML Models (`src/models/`)

Forward Monte Carlo drift simulator, pre-loss foundering survival model, paired-wreck inverse verifier, coastline-blocked reverse backtracker, and cross-validated ML pipelines in **PROWL**. Full equations and benchmark tables appear in [`docs/methodology.md`](../../docs/methodology.md) and [`docs/benchmarks_and_data.md`](../../docs/benchmarks_and_data.md).

---

## 1. Coupled Forward + Inverse + Backward Search Architecture

```mermaid
flowchart TD
    subgraph PairedCal["1. Paired Found-Wreck Calibration (68 Wrecks)"]
        FOUND["91 Provenance-Verified Found Wrecks<br/>(68 Fit | 10 Benchmarks + 13 Blind Holdouts Withheld)"] --> INVFIT["Fit InverseBacktrackModel<br/>(k_windage, c_curr, deflection, beta_sub)"]
    end

    subgraph ForwardLoop["2. 300-Particle RK2 Forward Drift & Survival"]
        LKP["Archival LKP + Era Navigation Ellipse"] --> FWD["ForwardDriftSimulator (N=300, dt=300s)<br/>(CUDEM/CRM/Non-US DEMs + Surge + WOA23/Argo 3D + Moving Storms)"]
        FWD --> CAND["Forward Seafloor Density P_fwd(x)"]
    end

    subgraph ClosureLoop["3. Closed-Loop Verification, Debris Rewind & Negative Surveys"]
        INVFIT --> CHECK["Inverse Seafloor Verification<br/>P_check(LKP/SPS | x_cand, hull, env)"]
        DEBRIS["Downstream Surface Clue<br/>(Debris / Lifeboat / Survivors)"] --> BWD["Coastline-Blocked Reverse Backtracker<br/>P_bwd(x)"]
        CAND --> KDE["Wet-Masked 2D Gaussian KDE<br/>P_post ∝ P_fwd^(1-w) · P_check^w · P_bwd^γ · Π(1 - P_det)"]
        CHECK --> KDE
        BWD --> KDE
        KDE --> HPD["50% / 80% / 95% HPD Search Polygons<br/>(w = 0.35, γ = 0.45)"]
    end
```

### Three Coupled Directional Constraints
1. **Forward Monte Carlo Drift (`forward_drift.py`):** Integrates **`N = 300` virtual vessels** at **`dt = 300 s` (`5 min`)** RK2 steps (with `2.5 min` reef-grounding midpoint checks) through time-correlated winds, currents, tides, storm surge, Stokes wave drift, progressive flooding, and 3D stratified descent.
2. **Closed-Loop Paired-Wreck Inverse Verification (`inverse_backtracker.py`):** `score_seafloor_grid` tests every candidate seafloor cell by rewinding a virtual hull toward the surface and scoring agreement with the reported LKP/SPS. Because forward drift and the inverse check share the same LKP and weather inputs, they combine via **normalized logarithmic opinion pooling** ($P_{\text{pool}} \propto P_{\text{fwd}}^{1-w} P_{\text{check}}^{w}$ with **$w = 0.35$**) to prevent double-counting variance shrinkage.
3. **Independent Downstream Backtracking (`backtrack.py`, `bidirectional_search.py`):** When survivors, lifeboats, or floating debris were sighted downstream, `ReverseLagrangianBacktracker` rewinds those surface clues through coastline-blocked winds, waves, and currents, multiplying the pooled seafloor density by $P_{\text{bwd}}^{\gamma}$ (**$\gamma = 0.45$**) and applying prior negative-survey discounts $\prod (1 - P_{\text{detect}})$.

---

## 2. Core Simulation & Physics-Guided Models

* **`forward_drift.py` (`ForwardDriftSimulator`):** Integrates $\vec{V} = \vec{V}_{\text{current}} + \vec{V}_{\text{tide}} + \vec{V}_{\text{Ekman,anom}} + \vec{U}_{\text{Stokes}} + \vec{L}_{\text{wind}}$ with Poisson jibe tack switching and a six-state seamanship machine (`SAILING_DAMAGED` $\rightarrow$ `HEAVED_TO` $\rightarrow$ `JETTISONING_CARGO` $\rightarrow$ `DERELICT_DEAD_DRIFT` $\rightarrow$ `GROUNDED_ON_REEF` or `FOUNDERED`).
* **`foundering.py` (`DynamicFounderingModel`):** Pre-loss empirical logistic hazard model with Hierarchical Bayesian partial pooling across the five hull macro-archetypes ($\kappa = 5.0$, $12\text{ h}$ storm reference window). Trained on `563` natural marine casualties (`421` train / `142` test, excluding benchmark, blind-holdout, combat, and scuttled vessels) using strictly pre-loss wave energy and hull freeboard.
* **`inverse_backtracker.py` (`InverseBacktrackModel`):** Calibrated on `68` found wrecks (`48 SPS` + `20 LKP`) out of `91` provenance-verified pairs (`10` historical benchmarks and `13` blind NOAA AWOIS holdouts withheld). Learns `k_windage = 0.0193` (`timber_sail_windage_mult = 1.099`), `c_curr = 0.4596`, crosswind deflection `+4.98°`, and `beta_subsurface = 0.3739`, achieving `2.70 km` median (`3.81 km` mean vs. `6.17 km` naive) Leave-One-Wreck-Out CV error, `5.55 km` (vs. `7.46 km` naive across `5` pre-1900 vessels) blind transfer from 20th-century steel ships to pre-1900 wooden/iron hulls, and `1.83 km` standalone backtrack error on the 13 blind AWOIS holdouts.
* **`bathymetry_residual.py` (`SubgridBathymetryResidualGrid`):** Fits a leak-free Polynomial `Ridge` ($\alpha = 50$) + in-fold `PCA/k-means` shoaling residual grid (`data/processed/bathymetry_residual_grid.npz`) on `1,803` non-benchmark sounded wrecks and applies conservative sub-grid reef/bar shoaling strictly on coarse (`270–900 m`) non-U.S. shelf pixels outside `10 m` CUDEM and `90 m` U.S. CRM tiles.
* **`backtrack.py` (`ReverseLagrangianBacktracker`) & `neural_ode.py` (`PhysicsInformedNeuralODE`):** Discrete reverse-time seafloor-to-surface ascent and land-blocked surface backtracking, paired with a continuous PyTorch RK4 Physics-Informed Neural ODE kinematic check.
* **`debris_field.py` & `post_depositional.py`:** Separate heavy ballast mounds from lighter downstream artifact trails and replay the `1851–2026` IBTrACS storm chronology (plus pre-1851 paleotempestology scaling) to estimate wave-orbital scour and artifact scatter ellipses.
* **`convoy_gnn.py` (`ConvoyBreakdownGNN`):** Two-layer Graph Attention Network (`GATConv`) over the 21-node, 25-route colonial Caribbean convoy network trained on pre-2010 hurricane crossings and evaluated temporally on post-2010 storms.

---

## 3. Cross-Validated ML Suites (`hybrid_pipeline.py`, `classifiers.py`, `drift_residual.py`)

* **Unsupervised Spatial Corridors & Casualty Regimes (`7,092` wrecks):** Haversine `DBSCAN` (`eps = 35 km`, `min_samples = 15`) isolates `29` coastal and island-arc hazard corridors from `1,296` pelagic wrecks (`-1`); train-fitted `StandardScaler → PCA (5 PCs, 96.5% variance) → k-means (k = 5)` extracts physical casualty regimes without test leakage.
* **Cyclone Time-Series Forecasting (`2,110` monthly IBTrACS rows):** Log-stabilized (`log1p`) additive seasonal decomposition (`1950–2014` train), ADF stationarity verification (`-13.68`, $p < 10^{-16}$), and out-of-sample `2015–2025` forecasting (`132` unseen months) comparing seasonal climatology, `ARMA(3,0,3)`, and `SARIMA(1,0,1)(1,0,1,12)` ($R^2 = 0.680$).
* **24-Hour Ocean Drift Residuals (`6,004` NOAA GDP legs across `226` buoys, 5-fold `GroupKFold` by `drifter_id`):** Reduces unseen-buoy (`1,463` legs across `56` held-out buoys) mean 24-hour position error from `21.39 km` (zero-drift) $\rightarrow$ `10.86 km` (best single physics) $\rightarrow$ `10.77 km` (OOF `HistGradientBoosting` Top-3 scenario weighting) $\rightarrow$ `9.71 km` (polynomial `Ridge` residual, $\alpha = 2000$) $\rightarrow$ **`9.58 km`** (`RandomForest` residual) / **`9.59 km`** (`HistGradientBoosting` residual, $R^2 = 0.770$).
* **Sounded Bathymetry Residuals (`2,514` directly sounded wrecks, `1° × 1°` spatial-block `GroupKFold`):** In-fold `PCA + k-means` regime features + polynomial `Ridge` ($\alpha = 50$) improve out-of-block sounded-depth prediction from `RMSE_log1p = 1.347` ($R^2 = 0.386$, coarse ETOPO1 alone) to **`RMSE_log1p = 0.886` ($R^2 = 0.735$, `3.97 m` median error)**.
* **Casualty-Fate (`783` archival vessels) & S-57 Hazard (`5,832` NOAA/UKHO charted wrecks) Classifiers:** Compares `KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, and `HistGradientBoosting`, separating strictly pre-loss predictors (`0.794` binary reef-grounding ROC-AUC) from site-context predictors (`0.800` ROC-AUC) and achieving `0.825` OvR ROC-AUC (`0.655` Macro-F1) on 3-class navigation hazard prediction under `1° × 1°` spatial-block CV.

---

## 4. End-to-End Localization Validation (`bidirectional_search.py`, `validation.py`)

* **10 Withheld Historical Shipwrecks (1622–2015, `N = 300` particles):** **`10/10` (`100.0%`)** inside the 95% HPD contour, **`9/10` (`90.0%`)** inside the 80% contour, **`6/10` (`60.0%`)** inside the 50% contour, **`81.6%`** mean Search Area Reduction, and **`8.43 km` mean / `7.74 km` median** peak localization error.
* **13 Strictly Blind NOAA AWOIS Survey Holdouts (`N = 300` particles):** **`13/13` (`100.0%`)** containment across 50%/80%/95% HPD, **`1.87 km` mean** peak localization error (`1.83 km` standalone inverse backtrack error), and **`55.1%`** Search Area Reduction under date-specific ERA5 winds with zero downstream debris clues.
