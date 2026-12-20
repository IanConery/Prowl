# Domain Primer & Glossary

Reference definitions for the maritime, oceanographic, and statistical concepts used across **PROWL** ([README.md](../README.md), [Methodology](methodology.md), [Benchmarks & Data](benchmarks_and_data.md), and `notebooks/`).

---

## 1. Physical Stages of a Shipwreck

Historical logs and radio calls rarely record where a hull came to rest on the seabed. Most records provide a **Last Known Position (LKP)** hours before the loss. Three physical stages separate that report from the seafloor site:

1. **Surface drift:** After propulsion or rigging fails, wind pushes against exposed upper hull and masts, surface waves drive the hull forward, and ocean currents carry it laterally.
2. **Grounding or foundering:** If the drifting hull enters water shallower than its draft (adjusted for tide, storm surge, and wave troughs), it **grounds** on a shoal or reef. If it remains over deeper water while flooding through damaged seams or hatches, it loses buoyancy and **founders** (sinks in open water).
3. **Water-column descent:** In shallow water (`5–20 m`), a hull settles almost directly beneath its surface sinking point. In deep basins (`1,000–5,000 m`), a hull descends for 15 to 45 minutes through layered subsurface currents while gliding at a shallow angle, landing up to several kilometers laterally from where it left the surface.

Because historical navigation fixes, storm winds, and ocean eddies carry uncertainty, PROWL simulates an ensemble of **300 virtual vessels** forward from the LKP and cross-checks in reverse—rewinding downstream debris or survivor sightings when available, and scoring every candidate seafloor cell with an inverse model calibrated on discovered shipwrecks.

---

## 2. Nautical & Shipwreck Terminology

| Term | Definition & Role in PROWL |
| :--- | :--- |
| **Last Known Position (LKP)** | Final documented coordinate of a vessel while still afloat (e.g., noon sun sight, landmark bearing, or final radio report). A disabled ship can drift tens of kilometers after its LKP before sinking. |
| **Surface Point of Sinking (SPS)** | Coordinate on the ocean surface where a vessel loses buoyancy and submerges. Deep subsurface currents and hull glide still offset the seabed wreck from the SPS. |
| **Dead Reckoning & Celestial Navigation** | Pre-GPS position estimation combining sun/star altitude sights (yielding north–south **latitude**) with compass heading and log-line speed estimates (yielding east–west **longitude**). Overcast skies and unmeasured ocean currents cause pre-chronometer longitude errors two to four times wider than latitude errors. |
| **Spanish Maritime League** | Colonial distance unit in 16th–18th century Spanish archives (*Archivo General de Indias*), approximately `3.0–3.45 nautical miles` (`5.56–6.39 km`). |
| **Draft ($T$)** | Vertical depth of a vessel's keel below the waterline (e.g., `4.8 m` on a loaded Spanish galleon; `11.5 m` on a modern freighter). Controls the water depth at which a hull grounds. |
| **Freeboard ($F$)** | Height of the watertight deck above the waterline. Higher freeboard increases wind exposure above water while providing reserve buoyancy before waves swamp the deck. |
| **Beam ($B$) & Slenderness ($L/B$)** | **Beam** is hull width. Wooden galleons had low length-to-beam ratios (`L/B ≈ 3.2`), whereas modern steel tankers and bulk carriers are slender (`L/B ≈ 7–8.5`), experiencing higher midships wave-bending stress and longer lateral glide during deep-water descent. |
| **Displacement & Tonnage (*Toneladas*, GRT)** | **Displacement** (metric tonnes) is actual vessel mass, equal to the mass of seawater displaced by the hull. Archival cargo volume units (*toneladas*, Gross Register Tons) are scaled into physical dimensions and mass in [`src/profiles/`](../src/profiles/README.md). |
| **Ballast & Cargo Density** | Heavy stone, iron (*kentledge*), artillery, bullion, or ore carried low in the hold for stability. Dense cargo increases sinking speed, and ballast piles persist on the seafloor centuries after wooden hull planking degrades. |
| **Windage & Windage Ratio ($R_w$)** | **Windage** is exposed lateral area above the waterline ($A_{\text{above}}$: hull sides, castles, masts, rigging, superstructure). The windage ratio $R_w = \sqrt{A_{\text{above}} / A_{\text{below}}}$ governs equilibrium wind-driven drift relative to underwater hull drag. |
| **Leeway & Jibe** | **Leeway** is wind-driven surface drift of an unpowered vessel—typically `2%–4.5%` of 10 m wind speed—angled slightly left or right of downwind (**crosswind divergence**) and occasionally switching tack (**jibe**). |
| **Square Rig vs. Fore-and-Aft Rig** | **Square-rigged** vessels (galleons, frigates, brigs) carry rectangular sails set across the hull on horizontal yards, creating high downwind drag. **Fore-and-aft** vessels (sloops, schooners) align sails fore-to-aft, producing lower downwind drag when bare-poled but wider crosswind divergence angles. |
| **Dismasting & Jettison** | **Dismasting** is the loss or cutting away of masts in severe winds, abruptly reducing above-water windage. **Jettison** is throwing heavy guns or deck cargo overboard to increase reserve buoyancy or refloat from a reef. |
| **Grounding vs. Foundering** | **Grounding** is striking the seabed, a sandbar, or a coral reef while afloat. **Foundering** is flooding and sinking in water deeper than hull draft. |
| **Lee Shore, Heaving To & Roadstead** | A **lee shore** lies downwind of a vessel, where wind and waves drive it toward shoals. **Heaving to** holds the bow into the seas under minimal canvas to slow drift. A **roadstead** is a semi-sheltered coastal anchorage outside an enclosed harbor. |

---

## 3. Ocean & Storm Physics Terminology

| Term | Definition & Role in PROWL |
| :--- | :--- |
| **Geostrophic & Boundary Currents** | Large-scale currents driven by basin wind stress and density gradients—including the **Yucatán / Loop Current**, **Florida Current**, and **Gulf Stream** (`1.0–2.0 m/s`, or `2–4 knots`). |
| **Mesoscale Eddies** | Rotating ocean current loops (`50–200 km` wide) shed from boundary currents. Monthly climatology smooths eddies out; post-1993 cases use daily eddy-resolving **HYCOM** 3D fields, while pre-1993 cases sample lateral streamline meanders across particles. |
| **Coriolis Effect & Ekman Transport** | Earth's rotation deflects wind-driven surface water (**Ekman layer**) `15°–45°` to the right of the wind vector in the Northern Hemisphere. |
| **Stokes Wave Drift** | Net forward mass transport imparted by orbital motion in surface gravity waves, adding `~1%–1.5%` of wind speed in the direction of wave propagation. |
| **Holland Cyclone Vortex & Eyewall** | Parametric radial pressure and wind model (Holland, 1980) reconstructing a moving hurricane's 2D wind field from central pressure, peak wind, and **radius of maximum winds (RMW)**. Forward storm translation amplifies wind speeds in the Northern Hemisphere right-hand semicircle. |
| **Post-Storm Inertial Wake** | Clockwise upper-ocean current oscillations (**near-inertial waves**, `24–36 h` period at Caribbean latitudes) persisting for 1–2 days after hurricane passage, calibrated against 143 storm-overrun NOAA drifter buoys. |
| **Storm Surge & Inverse-Barometer Lift** | Temporary coastal sea-level rise caused by onshore hurricane wind setup, breaking-wave setup, and low central barometric pressure (~1 cm per hPa drop), calibrated against 12 NOAA tide-gauge hurricane landfalls. Elevated water allows deep-draft vessels to cross outer sandbars before grounding closer inshore. |
| **Multi-Scale Bathymetry & Shoals** | Underwater seafloor topography, resolved by fusing `~10 m` **NOAA CUDEM** coastal lidar DEMs, `~90 m` **U.S. NOAA CRM** grids, `~270–450 m` non-U.S. Caribbean DEMs, and **NOAA S-57** reef-crest polygons over `~900 m` **ETOPO 2022** offshore bathymetry (with a leak-free sounded-depth shoaling correction applied on coarse non-U.S. shelf pixels). |
| **Mixed Layer, Pycnocline & Baroclinic Shear** | Vertical ocean stratification separating warm surface water (**mixed layer**, `30–100 m`) from denser deep water across a sharp density gradient (**pycnocline / thermocline**). Horizontal density gradients cause current speed and direction to vary with depth (**baroclinic shear**), resolved via **NOAA WOA23** (`0–5,500 m`), **HYCOM 3D**, and `35,785` **Argo** `1,000 m` float drift legs. |
| **Trapped-Air Venting & Hydrodynamic Glide ($L/D$)** | Air pockets in a sinking hull slow vertical fall over the upper `~100 m` until hydrostatic pressure vents them. Below that zone, a hull descends at terminal speed while gliding horizontally according to its lift-to-drag **glide ratio ($L/D$)**. |

---

## 4. Simulation, Statistics & Machine Learning Terminology

| Term | Definition & Role in PROWL |
| :--- | :--- |
| **Monte Carlo Ensemble (`N = 300`)** | Stochastic simulation launching 300 virtual vessels per case across sampled navigation fixes, turbulent wind gusts, eddy perturbations, and flooding times to map seafloor landing density. |
| **RK2 Integration (`dt = 5 min`)** | **2nd-Order Runge–Kutta (midpoint)** numerical time-stepping. Evaluates velocity and water depth at both the `2.5 min` midpoint and `5 min` endpoint (`~225 m` spacing in hurricane drift) so trajectories cannot skip across narrow coral reefs. |
| **Physics-Guided Residual Learning** | Decomposing prediction into $\mathbf{y} = \mathbf{y}_{\text{physics}} + \mathbf{r}_{\text{ML}}$, where fluid-mechanics solvers compute $\mathbf{y}_{\text{physics}}$ and regularized ML models predict only the remaining systematic residual $\mathbf{r}$. |
| **`log1p` Transform** | $\ln(1 + x)$, applied to zero-inclusive, heavy-tailed variables such as water depth (`0–5,000+ m`) and monthly cyclone energy (`ACE`) to stabilize variance. |
| **`StandardScaler` & `Pipeline`** | Zero-mean, unit-variance feature scaling encapsulated inside `scikit-learn Pipeline` objects so scaling statistics are computed strictly on training folds. |
| **PCA (Principal Component Analysis)** | Orthogonal linear projection compressing correlated geophysical variables into uncorrelated components retaining `≥ 90%` of training variance (`5` PCs = `96.5%`). |
| **`k-means` & Haversine `DBSCAN`** | Unsupervised clustering algorithms: **`k-means` (`k = 5`)** partitions wrecks into broad physical regimes, while **Haversine `DBSCAN` (`eps = 35 km, min_samples = 15`)** clusters curved-Earth geographic density into `29` coastal and island-arc corridors and labels `1,296` isolated open-ocean sites as unclustered (`-1`). |
| **Regularization (`Ridge`, `LASSO`, `Huber`)** | Regression penalties (`alpha`) controlling variance: **`Ridge` (L2)** shrinks correlated polynomial weights smoothly; **`LASSO` (L1)** zeroes out uninformative features; **`Huber`** bounds the influence of extreme cyclone/eddy outliers. |
| **KNN, Random Forest & GBDT** | Supervised estimators benchmarked across scenario weighting and casualty classification: **`KNN`** (distance-weighted $k$ nearest neighbors), **Random Forest** (bagged decorrelated trees), and **GBDT (`HistGradientBoosting`)** (sequential residual-correcting trees). |
| **`GroupKFold` & Spatial-Block CV** | Anti-leakage cross-validation strategies: **`GroupKFold(drifter_id)`** keeps all 24h legs from a given buoy in the same split, and **`1° × 1°` Spatial-Block CV** holds out entire geographic degree squares so harbor-specific depth biases cannot leak between train and validation folds. |
| **Survival / Hazard Model** | Time-to-event model (`DynamicFounderingModel`) estimating the hourly conditional probability that an afloat vessel founders during the next time step from pre-loss wave energy, freeboard, and cumulative storm stress. |
| **2D KDE, MAP Peak & 50/80/95% HPD Contours** | **2D Kernel Density Estimation** converts discrete particle landings into a continuous ocean-masked probability surface. The **MAP (Maximum A Posteriori) peak** is its highest-density coordinate, and **50%, 80%, and 95% Highest Posterior Density (HPD) contours** enclose the minimum-area polygons holding 50%, 80%, and 95% of posterior mass. |
| **Logarithmic Opinion Pooling ($w = 0.35$) & Clue Fusion ($\gamma = 0.45$)** | Because forward drift and the inverse seafloor check share the same LKP and storm forcing, combining them via a normalized geometric pool ($P_{\text{fwd}}^{1-w} P_{\text{check}}^{w}$, exponents summing to `1`) avoids double-counting the LKP. Independent downstream clues multiply the pooled density via $P_{\text{pool}} \cdot P_{\text{bwd}}^{\gamma}$. |
| **Negative-Survey Bayesian Updating** | Discounts posterior probability inside previously searched sonar or magnetometer polygons by $(1 - P_{\text{detect}})$ and renormalizes remaining probability across unsearched water. |
| **Search Area Reduction (SAR %)** | Fraction of naive circular LKP search area eliminated by the 95% HPD search polygon: $\text{SAR} = 100\% \times (1 - A_{95\%} / A_{\text{naive}})$. |
| **ADF Test, Seasonal Decomposition & `ARMA` / `SARIMA`** | Time-series methods separating the 12-month hurricane seasonal cycle from deseasonalized anomalies, verifying stationarity (**Augmented Dickey–Fuller test**), and forecasting out-of-sample monthly cyclone energy. |
