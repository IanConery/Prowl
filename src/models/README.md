# Simulation Engines & Statistical / ML Models (`src/models/`)

I built `src/models/` to couple forward physical particle simulation, pre-loss foundering survival modeling, paired-wreck inverse verification, coastline-blocked reverse backtracking, and leak-free residual machine learning. Full equations and validation tables live in [`docs/methodology.md`](../../docs/methodology.md) and [`docs/benchmarks_and_data.md`](../../docs/benchmarks_and_data.md).

---

## 1. Coupled Forward + Inverse + Backward Search Architecture

```mermaid
flowchart TD
    subgraph PairedCal["1. Paired Found-Wreck Calibration (55 Wrecks)"]
        FOUND["78 Provenance-Verified Found Wrecks<br/>(55 Fit | 10 Benchmarks + 13 Blind Holdouts Withheld)"] --> INVFIT["Fit InverseBacktrackModel<br/>(k_windage, c_curr, deflection, beta_sub)"]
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

### Why I Combine Three Directional Checks
1. **Forward Monte Carlo Drift (`forward_drift.py`):** Launches **`N = 300` virtual ships** at **`dt = 300 s` (`5 min`)** RK2 time steps (checking reef grounding at `2.5 min` midpoints) under time-correlated winds, currents, tides, storm surge, Stokes wave drift, hull damage, and 3D stratified sinking.
2. **Closed-Loop Paired-Wreck Inverse Verification (`inverse_backtracker.py`):** Even when zero floating wreckage was recovered, `score_seafloor_grid` tests every candidate seafloor cell by rewinding a virtual hull back toward the surface and checking whether it lands near the reported LKP/SPS. Because forward drift and the inverse check share the same LKP and wind/current inputs, I combine them via **normalized logarithmic opinion pooling** ($P_{\text{pool}} \propto P_{\text{fwd}}^{1-w} P_{\text{check}}^{w}$ with **$w = 0.35$**), preventing artificial variance shrinkage.
3. **Independent Downstream Backtracking (`backtrack.py`, `bidirectional_search.py`):** When survivors, lifeboats, or floating debris were sighted hours or days later, `ReverseLagrangianBacktracker` rewinds those surface clues backward through coastline-blocked winds, waves, and currents, multiplying the pooled seafloor density by $P_{\text{bwd}}^{\gamma}$ (**$\gamma = 0.45$**, tempered for sighting-time uncertainty) and applying prior negative-survey discounts $\prod (1 - P_{\text{detect}})$.

---

## 2. Core Simulation & Physics-Guided Models

* **`forward_drift.py` (`ForwardDriftSimulator`):** Integrates surface drift $\vec{V} = \vec{V}_{\text{current}} + \vec{V}_{\text{tide}} + \vec{V}_{\text{Ekman,anom}} + \vec{U}_{\text{Stokes}} + \vec{L}_{\text{wind}}$ with Poisson jibe tack switching and a six-state seamanship machine (`SAILING_DAMAGED` $\rightarrow$ `HEAVED_TO` $\rightarrow$ `JETTISONING_CARGO` $\rightarrow$ `DERELICT_DEAD_DRIFT` $\rightarrow$ `GROUNDED_ON_REEF` or `FOUNDERED`).
* **`foundering.py` (`DynamicFounderingModel`):** Pre-loss empirical logistic hazard model with Hierarchical Bayesian partial pooling across the five hull macro-archetypes ($\kappa = 5.0$, $12\text{ h}$ storm reference window). Trained on `563` natural marine casualties (`421` train / `142` test after excluding all benchmark, blind-holdout, combat, and scuttled vessels) using strictly pre-loss wave energy and hull freeboard—never resting-site depth.
* **`inverse_backtracker.py` (`InverseBacktrackModel`):** Calibrated on `55` found wrecks (`39 SPS` + `16 LKP`) out of `78` provenance-verified pairs (`10` historical benchmarks and `13` blind NOAA AWOIS holdouts strictly withheld). Learns `k_windage = 0.0237` (`timber_sail_windage_mult = 1.0143`), `c_curr = 0.4389`, crosswind deflection `+10.36°`, and `beta_subsurface = 0.5454`, achieving `2.46 km` median (`3.95 km` mean vs. `6.28 km` naive) Leave-One-Wreck-Out CV error, `4.90 km` (vs. `5.83 km` naive) blind transfer from 20th-century steel ships to pre-1900 wooden/iron hulls, and `1.84 km` mean backtrack error on the 13 blind AWOIS holdouts.
* **`backtrack.py` (`ReverseLagrangianBacktracker`) & `neural_ode.py` (`PhysicsInformedNeuralODE`):** Discrete reverse-time seafloor-to-surface ascent and land-blocked surface backtracking, paired with a continuous PyTorch RK4 Physics-Informed Neural ODE check verifying kinematic consistency and hull speed ceilings along backtracked paths.
* **`debris_field.py` & `post_depositional.py`:** Separate heavy ballast mounds from lighter downstream artifact trails and replay the `1851–2026` IBTrACS storm chronology (plus pre-1851 paleotempestology scaling) to estimate wave-orbital scour and artifact scatter ellipses.
* **`convoy_gnn.py` (`ConvoyBreakdownGNN`):** Two-layer Graph Attention Network (`GATConv`) over the 21-node, 25-route colonial Caribbean convoy network trained on pre-2010 hurricane crossings and evaluated temporally on post-2010 storms.

---

## 3. Cross-Validated ML Suites (`hybrid_pipeline.py`, `classifiers.py`, `drift_residual.py`)

* **Unsupervised Spatial Corridors & Casualty Regimes (`5,647` wrecks):** Haversine `DBSCAN` (`eps = 35 km`, `min_samples = 15`) isolates `11` coastal hazard corridors from `701` pelagic wrecks (`-1`); train-fitted `StandardScaler → PCA (5 PCs, 97.1% variance) → k-means (k = 5)` extracts physical casualty regimes without test leakage.
* **Cyclone Time-Series Forecasting (`2,110` monthly IBTrACS rows):** Log-stabilized (`log1p`) additive seasonal decomposition (`1950–2014` train), ADF stationarity verification (`-13.68`, $p < 10^{-16}$), and out-of-sample `2015–2025` forecasting (`132` unseen months) comparing seasonal climatology, `ARMA(3,0,3)`, and `SARIMA(1,0,1)(1,0,1,12)` ($R^2 = 0.680$).
* **24-Hour Ocean Drift Residuals (`6,004` NOAA GDP legs across `226` buoys, 5-fold `GroupKFold` by `drifter_id`):** Cuts unseen-buoy (`1,463` legs across `56` held-out buoys) mean 24-hour position error from `21.39 km` (zero-drift) $\rightarrow$ `10.86 km` (best single physics) $\rightarrow$ `10.77 km` (OOF `HistGradientBoosting` Top-3 scenario weighting) $\rightarrow$ `9.71 km` (polynomial `Ridge` residual, $\alpha = 2000$) $\rightarrow$ **`9.58 km`** (`RandomForest` residual) / **`9.59 km`** (`HistGradientBoosting` residual, $R^2 = 0.770$).
* **Sounded Bathymetry Residuals (`1,109` directly sounded wrecks, `1° × 1°` spatial-block `GroupKFold`):** In-fold `PCA + k-means` regime features + polynomial `Ridge` ($\alpha = 200$) lift out-of-block sounded-depth prediction from `RMSE_log1p = 1.139` ($R^2 = -0.009$, coarse ETOPO1 alone) to **`RMSE_log1p = 0.785` ($R^2 = 0.520$)**.
* **Casualty-Fate (`783` archival vessels) & NOAA S-57 Hazard (`4,339` charted wrecks) Classifiers:** Compares `KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, and `HistGradientBoosting`, separating strictly pre-loss predictors (`0.794` binary reef-grounding ROC-AUC) from site-context predictors (`0.800` ROC-AUC) and achieving `0.810` OvR ROC-AUC (`0.630` Macro-F1) on 3-class navigation hazard prediction under `1° × 1°` spatial-block CV.

---

## 4. End-to-End Localization Validation (`bidirectional_search.py`, `validation.py`)

* **10 Withheld Historical Shipwrecks (1622–2015, `N = 300` particles):** **`10/10` (`100.0%`)** inside the 95% HPD contour, **`9/10` (`90.0%`)** inside the 80% contour, **`6/10` (`60.0%`)** inside the 50% contour, **`81.3%`** mean Search Area Reduction, and **`8.43 km` mean / `7.87 km` median** peak localization error.
* **13 Strictly Blind NOAA AWOIS Survey Holdouts:** **`13/13` (`100.0%`)** 95% containment and **`1.98 km` mean / `1.09 km` median** peak localization error (`1.84 km` inverse backtrack error) under date-specific ERA5 winds with zero downstream debris clues.
