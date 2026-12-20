# Physical & Statistical Methodology

Fluid-mechanics formulations, hull geometry parameterizations, survival hazard models, inverse verification equations, and cross-validation design implemented in **PROWL** (**PR**obabilistic **O**cean **W**reck **L**ocalization).

* **Overview & Terminology:** [README.md](../README.md) · [Domain Primer & Glossary](domain_primer_and_glossary.md) · [Technical Runbook](runbook.md)
* **Empirical Tables & Sweeps:** [Benchmarks & Data](benchmarks_and_data.md)

---

## 1. Universal Hull Geometry & Cross-Century Scaling

Historical shipwreck records span four centuries of naval architecture, from 16th-century high-castled wooden *naos* to 20th-century steel freighters. Fitting separate drift parameters to individual ship names overfits small samples. Every vessel in [`src/profiles/vessel_class.py`](../src/profiles/vessel_class.py) and [`src/profiles/presets.py`](../src/profiles/presets.py) is parameterized instead through shared physical dimensions and mass:

* **Above-Water Windage Area ($A_{\text{above}}$, $\text{m}^2$):**
  $$A_{\text{above}} = L \cdot \left(F + H_{\text{super/rig}} \cdot s_{\text{rig}}\right)$$
  where $L$ is waterline length, $F$ is hull freeboard, $H_{\text{super/rig}}$ is superstructure or standing mast height above deck, and $s_{\text{rig}} \in [0, 1]$ is aerodynamic solidity (spars, rigging, or deckhouses).
* **Below-Water Lateral Hull Area ($A_{\text{below}}$, $\text{m}^2$):**
  $$A_{\text{below}} = L \cdot T \cdot C_{\text{lat}}$$
  where $T$ is keel draft and $C_{\text{lat}}$ is the underwater lateral profile coefficient.
* **Dimensionless Windage Ratio ($R_w$):**
  $$R_w = \sqrt{\frac{A_{\text{above}}}{A_{\text{below}}}}$$
  Balancing quadratic air drag ($\frac{1}{2}\rho_a C_{d,a} A_{\text{above}} |\vec{U}_{10} - \vec{V}|^2$) against quadratic water resistance ($\frac{1}{2}\rho_w C_{d,w} A_{\text{below}} |\vec{V} - \vec{V}_{\text{water}}|^2$) yields an equilibrium leeway speed proportional to $R_w \sqrt{\rho_a / \rho_w}\,|\vec{U}_{10}|$. Because $R_w$ and displacement mass ($M_{\text{disp}}$) are observable across eras, windage and descent parameters calibrated on 20th-century survey wrecks transfer directly to pre-1900 wooden and iron vessels.
* **Cube-Root Tonnage Scaling:** When archival sources report only rig class and tonnage $M$, linear dimensions scale around the macro-archetype reference mass $M_{\text{ref}}$ via $s = \operatorname{clip}\!\left((M / M_{\text{ref}})^{1/3},\, 0.6,\, 1.8\right)$.

While crew remain aboard, [`src/models/forward_drift.py`](../src/models/forward_drift.py) steps each virtual vessel through six operational states (`SAILING_DAMAGED`, `HEAVED_TO`, `JETTISONING_CARGO`, `DERELICT_DEAD_DRIFT`, `GROUNDED_ON_REEF`, and `FOUNDERED`).

### 1.1 Progressive Flooding, Dismasting, Anchor Dragging & Cargo Density

Above- and below-water hull geometry evolve continuously during severe casualties:

* **Progressive Flooding & Trim:** Once cumulative structural wave stress exceeds `35%` of capacity, water ingress $f_{\text{flood}}(t) \in [0, 0.88]$ lowers effective freeboard $F_{\text{eff}}(t) = F_0 \max(0.15, 1 - 0.78 f_{\text{flood}})$ and deepens keel draft $T_{\text{eff}}(t) = T_0 (1 + 0.42 f_{\text{flood}})$, while internal sloshing amplifies structural stress by $(1 + 0.30 f_{\text{flood}})$. As $A_{\text{above}}(t)$ shrinks and $A_{\text{below}}(t)$ grows, $R_w(t)$ drops smoothly—shifting a waterlogged ship from wind-driven leeway toward current- and wave-driven drift.
* **Hurricane Dismasting:** Masted vessels hit by gusts $\ge 24\text{ m/s}$ under high structural stress face a Poisson dismasting hazard, shedding `62%` of standing rig windage when masts snap or are cut away.
* **Shallow-Shelf Anchor Dragging:** On shallow approaches ($1.4 T_{\text{eff}} \le d \le 20\text{ m}$) in storm winds ($\ge 18\text{ m/s}$), bow anchors retard surface drift by `68%` until wave tension parts the cables.
* **Cargo Specific Gravity & Mid-Water Hull Breakup:** `cargo_density_class` (`light_buoyant`, `standard_mixed`, `dense_bullion_ore`) scales flooding rates and terminal sinking speed $w_{\text{term}}$. Slender steel bulk carriers and tankers ($L/B \ge 6.4$) carrying dense ore or molten sulphur in deep water ($d \ge 250\text{ m}$) allow stochastic mid-water hull breakup into faster-sinking stern/machinery sections and wider-gliding bow sections.

### 1.2 Separating Historical Era from Hull Construction

[`src/modules/paleoclimate.py`](../src/modules/paleoclimate.py) separates **loss year** from **hull construction** so modern wooden tall-ship losses (such as *HMS Bounty* in 2012) receive satellite-era weather and currents alongside timber-hull physics, whereas 16th–19th century losses apply period ocean boundary conditions:

1. **Historical Sea-Level & Delta Subsidence ($\Delta\text{SL}(\text{year}, \phi, \lambda)$):** Adjusts local bathymetry for Western Atlantic sea-level rise (`-0.36 to -0.40 m` during 1600–1715; `-0.22 m` in 1850; `0.0 m` today) plus localized Holocene subsidence over the Mississippi River Delta shelf.
2. **Little Ice Age Storm Ceiling, Paleo-Cyclone Activity & Paleocurrents:** Scales pre-1860 reconstructed hurricane wind ceilings by `0.94–1.00` to reflect `~0.9°C` cooler Little Ice Age Caribbean sea-surface temperatures (leaving post-1851 IBTrACS storms and winter *Nortes* unadjusted), draws pre-1851 multi-decadal cyclone activity rates from NOAA Paleoclimatology Study 20105 (`noaa_paleo_caribbean_pre1851_cyclones.csv`, Trouet et al. 2016 *PNAS*, 1495–2010), and scales Florida Current background speeds by `0.93–1.00`.

---

## 2. Forward Surface Drift Kinematics (`N = 300`, `dt = 300 s`)

Each search launches **`N = 300` Monte Carlo particles** from an era-calibrated navigation uncertainty ellipse $\mathbf{\Sigma}_0$ ([`src/ingest/epistemic.py`](../src/ingest/epistemic.py)—modeling tighter celestial latitude versus wider dead-reckoning longitude uncertainty on pre-chronometer losses, while resampling draws that fall on land). I selected `N = 300` and an RK2 time step of **`dt = 300 s` (`5 min`, with `2.5 min` midpoint checks)** from empirical sweeps across `N ∈ {50, 80, 140, 200, 300, 500}` and `dt ∈ {60, 150, 300, 600, 900, 1800} s`: `N = 300` reaches the accuracy elbow (`8.43 km` mean / `7.74 km` median benchmark error, whereas `500` particles plateaus at `8.82 km`), and `dt = 300 s` converges within seed noise of `dt = 60 s` because `2.5 min` RK2 midpoints sample reef depths every `~225 m` (see [`notebooks/08_hyperparameter_and_simulation_choices.ipynb`](../notebooks/08_hyperparameter_and_simulation_choices.ipynb)).

Each particle $\mathbf{x}_i(t) = (\phi_i(t), \lambda_i(t))$ advances via second-order Runge–Kutta (RK2) integration in [`src/models/forward_drift.py`](../src/models/forward_drift.py):

$$\frac{d\mathbf{x}}{dt} = \vec{V}_{\text{geo}}(\mathbf{x}, t) + \vec{V}_{\text{wake}}(\mathbf{x}, t) + \vec{V}_{\text{tide}}(\mathbf{x}, t) + \vec{V}_{\text{Ekman,anom}}(\mathbf{x}, t) + \vec{U}_{\text{Stokes}}(\mathbf{x}, t) + \vec{L}(\vec{U}_{10}, \text{hull}) + \vec{V}_{\text{tactical}}(\mathbf{x}, \vec{U}_{10}) + \vec{\eta}_{\text{OU}}(t)$$

where $\vec{V}_{\text{tactical}}$ ([`src/modules/roadstead_network.py`](../src/modules/roadstead_network.py)) acts only while a damaged crew retains partial steerage (`SAILING_DAMAGED`, undismasted), clawing off downwind lee shores or diverting toward reachable hurricane roadsteads within `45 nmi`.

### 2.1 Ocean Currents, Eddies, Inertial Wakes & Anomalous Ekman Transport

* **Daily Eddy-Resolving 3D Reanalysis (1993–present):** [`src/modules/eddy_currents.py`](../src/modules/eddy_currents.py) caches date-specific 1/12° (`~8 km`) 3D ocean velocity fields (`0–4,000 m`) from HYCOM GOFS 3.1 (1994–2015), HYCOM `GLBy0.08` (2018–2024), and NOAA GODAS, resolving the Loop Current, Gulf Stream, and mesoscale eddy state on the date of loss.
* **Climatological Currents & Pre-1993 Meander Ensembles ($\vec{V}_{\text{geo}}$):** For pre-1993 losses predating satellite altimetry, background surface currents are interpolated from NOAA AOML Global Drifter Program `0.25°` monthly climatology ([`src/modules/current.py`](../src/modules/current.py)), with cross-stream streamline meander shifts ($\pm 34\text{ km}$) sampled across particles to span inshore, central, and offshore boundary-jet positions.
* **Post-Hurricane Inertial Wake ($\vec{V}_{\text{wake}}$):** Calibrated on `2,918` storm-passage and post-storm buoy fixes across `143` NOAA GDP drifters overrun by IBTrACS hurricanes ([`src/modules/water_column.py`](../src/modules/water_column.py)), upper-ocean currents oscillate clockwise at the local Coriolis frequency $f = 2\Omega\sin\phi$ (`24–34 h` period, `38 h` decay timescale) for 1–2 days after eye passage whenever daily wind-forced HYCOM currents are not already active.
* **Anomalous Surface Ekman Shear ($\vec{V}_{\text{Ekman,anom}}$):** Wind stress $\tau = \rho_a C_d |\vec{U}_{10}|^2$ drives surface Ekman drift deflected `45°` right of the wind in the Northern Hemisphere:
  $$V_0 = \frac{\tau}{\rho_w \sqrt{|f| A_z}}$$
  Because 15 m drogued drifter climatology already embeds steady trade-wind Ekman drift, `compute_anomalous_ekman_velocity` subtracts seasonal background trade-wind stress and adds only excess storm-wind Ekman shear.

### 2.2 Draft-Averaged Stokes Wave Drift

Surface gravity waves impart forward mass transport aligned with wave propagation ([`src/modules/stokes.py`](../src/modules/stokes.py)). For significant wave height $H_s$, peak period $T_p$, and deep-water wavenumber $k = 4\pi^2 / (g T_p^2)$, integrating exponential wave-orbital decay from the waterline ($z = 0$) to keel draft ($z = -T$) yields hull-averaged Stokes speed:

$$U_s(0) = \frac{\pi^3 H_s^2}{g T_p^3}, \qquad \bar{U}_s(T) = \frac{1}{T}\int_{-T}^{0} U_s(0)e^{2kz}\,dz = U_s(0)\frac{1 - e^{-2kT}}{2kT}$$

### 2.3 Harmonic Shelf Tides

[`src/modules/tides.py`](../src/modules/tides.py) evaluates four astronomical tidal constituents ($M_2, S_2, K_1, O_1$) referenced to J2000.0 UTC (`2000-01-01 12:00:00 UTC`):

$$\eta_{\text{tide}}(\mathbf{x}, t) = \sum_{c \in \{M_2, S_2, K_1, O_1\}} A_c(\mathbf{x}) \cos\!\left(\omega_c (t_{\text{epoch}} + t) - \psi_c(\mathbf{x})\right)$$

coupling $\eta_{\text{tide}}$ into shallow reef clearance checks and adding depth-amplified flood/ebb shelf currents $\vec{V}_{\text{tide}}(\mathbf{x}, t)$.

### 2.4 Moving Hurricane Vortices, Historical Weather Logs & Gust Turbulence

For post-1851 storm casualties, [`src/modules/extreme_event.py`](../src/modules/extreme_event.py) interpolates multi-fix NOAA IBTrACS v04r01 storm tracks (`StormTrack`), computing forward storm translation $(u_{\text{trans}}, v_{\text{trans}})$ by finite differences. At radial distance $r$ from the moving eye, the Holland (1980) pressure and gradient-wind profiles are:

$$P(r) = P_c + (P_n - P_c)\exp\!\left(-\left(\frac{R_{\max}}{r}\right)^B\right)$$

$$V_{\text{grad}}(r) = \sqrt{\frac{B}{\rho_a}\left(\frac{R_{\max}}{r}\right)^B (P_n - P_c)\exp\!\left(-\left(\frac{R_{\max}}{r}\right)^B\right) + \left(\frac{rf}{2}\right)^2} - \frac{rf}{2}$$

Because IBTrACS peak winds already include forward translation, the translational share is subtracted before fitting peak rotational speed to prevent right-front quadrant double-counting (and $V_{\max} \to \Delta P$ is inverted when historical entries lack central pressure). Boundary-layer scaling (`0.85`), inward cross-isobar inflow (`15°–25°`), and radial blending (`3 R_max → 8 R_max`) merge the vortex into ambient winds from ERA5 + ERA5-Wave (1950–present), ERA5 (1940–1949), NOAA 20CRv3 + ICOADS ship logs (1836–1939), ICOADS (1800–1835), and `17,411` CLIWOC 2.1 colonial naval logbooks (1750–1855).

For frontal gales and winter *Nortes*, a two-timescale wave-relaxation solver ($\tau_{\text{sea}} = 1.6\text{ h}$, $\tau_{\text{swell}} = 9.5\text{ h}$) evolves wind-sea energy separately from lagging swell direction, capturing crossed-sea hull stress across sharp wind shifts. Sub-grid gusts and eddy anomalies evolve via 3-hour Ornstein–Uhlenbeck autocorrelation ($\tau_{\text{OU}} = 3\text{ h}$) and unit-mean Weibull gust draws.

### 2.5 Wind Leeway & Jibe Switching

Vessel leeway velocity $\vec{L}$ decomposes into downwind leeway ($L_{\text{dw}} = a_{\text{dw}} |\vec{U}_{10}| + b_{\text{dw}}$) and crosswind leeway ($L_{\text{cw}} = \pm L_{\text{dw}} \tan\theta_{\text{cw}}$), switching tack sign $\pm 1$ via a Poisson jibe hazard $P(\text{jibe}) = 1 - \exp(-\lambda_{\text{jibe}} \Delta t)$.

---

## 3. Reef Grounding, Foundering Hazard & 3D Stratified Sinking

### 3.1 Storm Surge, Wave-Trough Grounding & Multi-Scale Coastal Bathymetry

At both the midpoint (`2.5 min`) and endpoint (`5 min`) of every RK2 step, [`src/modules/collision.py`](../src/modules/collision.py), [`src/modules/storm_surge.py`](../src/modules/storm_surge.py), and [`src/modules/coastline.py`](../src/modules/coastline.py) evaluate two physical boundaries:

1. **Vector Coastlines with `10 m` Lidar Precedence:** Tests trajectory segments against 692 Natural Earth 10m island and mainland polygons (`shapely.STRtree`), while deferring to `~10 m` NOAA CUDEM lidar water depths ($d > 0.5\text{ m}$) inside inner surf zones where 1:10M generalized coastlines overlap wet sandbars.
2. **Storm-Surge & Breaking-Wave Keel Clearance:** Queries local depth $d$ finest-first across 23 regional coastal DEM tiles—6 `~10 m` NOAA CUDEM tiles, 10 `~90 m` U.S. NOAA CRM tiles, and 7 `~270–450 m` non-U.S. Caribbean/Bermuda tiles—clamped against 914 NOAA S-57 coral/rock shoal polygons, blending into `~900 m` NOAA ETOPO 2022 offshore, and applying a leak-free sub-grid sounded-depth shoaling residual (`SubgridBathymetryResidualGrid` in [`src/models/bathymetry_residual.py`](../src/models/bathymetry_residual.py), trained strictly on `1,803` non-benchmark sounded wrecks) on coarse (`270–900 m`) non-U.S. shelf pixels outside `10 m` CUDEM and `90 m` U.S. CRM tiles. Adjusting for historical sea level, astronomical tide $\eta_{\text{tide}}$, hurricane storm surge + wave setup $\eta_{\text{surge}}$ (calibrated on `1,266` hourly NOAA CO-OPS hurricane tide-gauge observations and gated to active storm winds $\ge 16.5\text{ m/s}$ or $\Delta P \ge 7\text{ hPa}$), and depth-limited breaking wave troughs ($H_{s,\text{eff}} = \min(H_s,\, 0.78 \max(0, d + \eta_{\text{tide}} + \eta_{\text{surge}}))$), grounding triggers when:
   $$D_{\text{eff}} = d + \eta_{\text{tide}} + \eta_{\text{surge}} - \frac{1}{2} H_{s,\text{eff}} \le T_{\text{eff}}$$

### 3.2 Pre-Loss Foundering Survival Model

Open-water sinking is governed by [`src/models/foundering.py`](../src/models/foundering.py) (`data/processed/foundering_model.json`). A sign-constrained regularized logistic hazard model is fitted on `563` non-benchmark natural marine casualties (`421` train / `142` test) using strictly **pre-loss covariates**—wave energy ($\ge 0$), hull freeboard ($\le 0$), and cumulative wave stress ($\ge 0$)—excluding resting-site bathymetry so water depth never leaks into the sinking trigger. Hierarchical Bayesian partial pooling ($\omega_j = n_j / (n_j + \kappa)$ with $\kappa = 5.0$) shrinks sparse vessel sub-classes toward their macro-archetype prior, converting 12-hour storm-window sinking probability $p_{\text{event}}(\mathbf{z})$ into an hourly hazard rate:

$$\lambda(\mathbf{z}) = -\frac{\ln\!\left(1 - p_{\text{event}}(\mathbf{z})\right)}{T_{\text{ref}}}, \qquad P(\text{founder in } \Delta t) = 1 - \exp\!\left(-\lambda(\mathbf{z})\frac{\Delta t}{3600}\right)$$

### 3.3 Stratified 3D Water-Column Descent & Post-Depositional Storm Scatter

When a vessel founders in water deeper than its draft, [`src/modules/deep_water.py`](../src/modules/deep_water.py) and [`src/modules/water_column.py`](../src/modules/water_column.py) integrate its 3D trajectory from surface to seabed:

* **Seawater Density, Trapped Air & Pycnocline Braking:** Vertical terminal speed $w_{\text{term}}(z)$ accounts for `0–110 m` trapped-air venting ($\phi_{\text{air}}(z)$), pycnocline density-jump braking ($\phi_{\text{pyc}}(z)$ calibrated against `3,333` U.S. IOOS hurricane glider rows), and 102-level (`0–5,500 m`) NOAA WOA23 UNESCO EOS-80 in-situ density $\rho_w(z)$ (`1,022.9 → 1,048.4 kg/m³`):
  $$w_{\text{term}}(z) = \phi_{\text{air}}(z)\,\phi_{\text{pyc}}(z)\sqrt{\frac{2(\rho_{\text{hull}} - \rho_w(z)) V_{\text{disp}} g}{\rho_w(z) C_d A_{\text{proj}}}}$$
* **Subsurface Current Shear & Hydrodynamic Glide:** Horizontal displacement integrates 10-level HYCOM 3D currents blended below the pycnocline with `35,785` Global Argo `~1,000 m` float drift legs (`ArgoSubsurfaceDriftGrid`) plus hull glide $\vec{V}_{\text{glide}}(z)$:
  $$\Delta \mathbf{x}_{\text{descent}} = \int_{0}^{d} \frac{\vec{V}_{3\text{D}}(\mathbf{x}(z), z) + \vec{V}_{\text{glide}}(z)}{w_{\text{term}}(z)}\,dz$$
* **Seafloor Debris Footprint & Multi-Century Storm Scour:** On touchdown, [`src/models/debris_field.py`](../src/models/debris_field.py) separates the heavy ballast/machinery core from lighter artifact scatter, and [`src/models/post_depositional.py`](../src/models/post_depositional.py) replays `1851–2026` IBTrACS cyclones within `150 km` (plus pre-1851 paleo-cyclone scaling) using Shields wave-orbital bedload transport $u_b = \pi H_s / (T_p \sinh(kd))$.

---

## 4. Inverse Verification, Reverse Backtracking & Spatial Closure

Three leak-free backward mechanisms constrain the search space without accessing ground-truth wreck coordinates:

### 4.1 Paired-Wreck Inverse Verification (`InverseBacktrackModel`)

[`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py) (`data/processed/inverse_backtracker_model.json`) calibrates an inverse displacement model on `68` discovered wrecks (`48 SPS` rapid-sinking pairs + `20 LKP` surface-drift pairs) from the `91`-wreck paired catalog (`data/paired_found_wrecks.json`), holding out all `10` historical benchmarks and `13` blind NOAA AWOIS survey wrecks:

$$\Delta \mathbf{x}_{\text{fwd}} = T_{\text{drift}} \left[c_{\text{curr}} \vec{V}_{\text{curr}} + k_{\text{windage}} R_w \mathbf{R}(\theta_{\text{defl}}) \vec{U}_{10}\right] + \vec{V}_{\text{sub}} \, t_{\text{descent}}$$

Precision-weighted ridge normal equations yield `k_windage = 0.0193` (`timber_sail_windage_mult = 1.099`), `c_curr = 0.4596`, crosswind deflection `+4.98°`, and fallback surface-to-column scaling `beta_subsurface = 0.3739` (superseded by column-averaged 3D WOA23 baroclinic + Argo subsurface velocity when available), with total uncertainty variance:

$$\sigma_{\text{total}}^2(d, T_{\text{drift}}) = \sigma_{\text{prior}}^2 + \left(\sigma_{\text{sps},0} + \sigma_{\text{sps},z}\,d\right)^2 + \left(\sigma_{\text{lkp},t}\,T_{\text{drift}}\right)^2$$

During search execution, `score_seafloor_grid` rewinds each candidate seafloor cell $\mathbf{x}_{\text{cand}}$ toward the surface and evaluates Gaussian agreement with the archival LKP/SPS.

### 4.2 Coastline-Blocked Reverse Backtracking & Neural ODE Continuity Check

When downstream clues exist (survivors, lifeboats, or floating wreckage), [`src/models/backtrack.py`](../src/models/backtrack.py) seeds `300` reverse-time RK2 particles at the clue location, integrates backward ($\Delta\mathbf{x} = -\vec{V}_{\text{eff}}(t)\Delta t$) across $[0.70, 1.30]\,T_{\text{after\_sink}}$ to bracket sighting-time uncertainty, enforces 10m vector coastline land-blocking, and projects candidate surface sink points to the seabed in water deeper than `30 m`. In parallel, [`src/models/neural_ode.py`](../src/models/neural_ode.py) runs a continuous PyTorch RK4 Physics-Informed Neural ODE diagnostic checking hull speed ceilings and reverse kinematic residuals.

### 4.3 Wet-Masked 2D KDE, Opinion Pooling (`w = 0.35`, `γ = 0.45`) & HPD Polygons

[`src/models/bidirectional_search.py`](../src/models/bidirectional_search.py) converts discrete particle landings into continuous probability mass on a latitude-corrected ($\cos\phi$), ocean-masked grid via 2D Gaussian Kernel Density Estimation:

1. **Logarithmic Opinion Pooling ($w = 0.35$):** Because $P_{\text{fwd}}(\mathbf{x})$ and $P_{\text{check}}(\mathbf{x})$ share the same LKP and environmental forcing, multiplying them naively double-counts the LKP and understates contour area. A normalized geometric pool $P_{\text{fwd}}^{1-w} P_{\text{check}}^{w}$ (exponents summing to `1.0`, with $w = 0.35$) sharpens localization while preserving calibrated 95% containment.
2. **Independent Clue Fusion ($\gamma = 0.45$) & Negative Surveys:** Independent downstream clues passing the Bhattacharyya overlap gate ($\ge 0.02$) multiply the pooled density via $P_{\text{bwd}}^{\gamma}$ ($\gamma = 0.45$), followed by $5 \times 5$ supersampled discounting across prior unsuccessful surveys $S_k$:

$$P_{\text{post}}(\mathbf{x}) \propto \mathbb{I}_{\text{ocean}}(\mathbf{x})\, P_{\text{fwd}}(\mathbf{x})^{1-w}\, P_{\text{check}}(\mathbf{x})^{w}\, P_{\text{bwd}}(\mathbf{x})^{\gamma} \prod_{k=1}^{K}\left(1 - P_{\text{detect},k}\,c_k(\mathbf{x})\right), \qquad (w = 0.35,\; \gamma = 0.45)$$

Sorting areal density $P_{\text{post}}(\mathbf{x}) / A_{\text{cell}}(\phi)$ downward yields exact **50%, 80%, and 95% Highest Posterior Density (HPD)** thresholds, converted via `contourpy` into hole-preserving GeoJSON polygons.

---

## 5. Leak-Free Machine Learning & Time-Series Pipelines

All statistical and ML benchmarks in [`src/models/hybrid_pipeline.py`](../src/models/hybrid_pipeline.py) and [`src/models/classifiers.py`](../src/models/classifiers.py) enforce grouped, spatial-block, or chronological train/test separation:

* **Unsupervised Spatial Corridors & Casualty Regimes (`7,092` wrecks):** Haversine `DBSCAN` (`eps = 35 km`, `min_samples = 15`) separates `29` coastal, island-arc, and reef wreck corridors from `1,296` isolated pelagic losses (`-1`); `StandardScaler → PCA (5 PCs, 96.5% variance) → k-means (k = 5)` fits strictly on `partition == "train"` rows before projecting held-out wrecks.
* **24-Hour Ocean Drift Residual Learning (`6,004` NOAA GDP legs across `226` buoys):** Evaluates three physics baselines (`S1` Damped Persistence + Ekman + Stokes, `S2` Monthly Climatology + Ekman + Stokes, `S3` Coriolis Inertial Rotation), learns out-of-fold scenario weights via an inner-CV `HistGradientBoosting` classifier, and fits `Ridge`, `LASSO`, `Huber`, `RandomForest`, and `HistGradientBoosting` residual regressors under **5-fold `GroupKFold(drifter_id)`** so zero buoys cross train and test.
* **Spatial-Block Sounded Bathymetry Residuals (`2,514` sounded wrecks):** Predicts $\log(1 + d_{\text{sounded}}) - \log(1 + d_{\text{ETOPO1}})$ under outer **`1° × 1°` spatial-block `GroupKFold`** with in-fold `RegimeClusterFeatureAdder(n_clusters=5, n_pca=3)`, excluding raw coordinates and post-survey `CATWRK` tags.
* **Casualty-Fate (`783` archival ships) & Navigation Hazard (`5,832` NOAA/UKHO S-57 wrecks) Classifiers:** Separates strictly pre-loss vessel/basin predictors from site-context bathymetry predictors on casualty fate, and evaluates 3-class navigation hazard prediction under `1° × 1°` spatial-block CV without raw lat/lon memorization.
* **Cyclone Time-Series Forecasting (`2,110` monthly IBTrACS observations):** Fits additive seasonal decomposition (`period = 12`), ADF stationarity checks, `ARMA(3,0,3)`, and `SARIMA(1,0,1)(1,0,1,12)` strictly on `1950–2014` (`log1p(ACE)`) and evaluates rolling 1-step forecasts on `2015–2025` (`132` unseen months).

---

## 6. Experimental Layer: Captain & Crew Crisis Decisions (`src/psychology/`)

[`src/psychology/`](../src/psychology/README.md) models pre-abandonment seamanship (`Year × Flag × Service` doctrine priors, crew bilge-pump stamina collapse, overcast dead-reckoning "phantom position" drift, and bounded captain risk/beaching traits). I keep this module disabled (`off`) by default so baseline benchmarks reflect physical forcing alone, and evaluate it via two-pass Common Random Numbers (`--crew-psych compare`).
