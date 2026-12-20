# Geodesy, Search Metrics & Interactive Map Viewers (`src/utils/`)

Shared coordinate transformations, HPD contour evaluation metrics, and standalone HTML map generators for **PROWL**.

---

## 1. Spherical & Local Metric Geodesy (`geo.py`)

Converts between WGS84 latitude/longitude (`degrees`) and local east/north Cartesian displacements (`meters`):

* **Local Meter Offsets:**
  $$\Delta \phi = \frac{dy}{\text{METERS\_PER\_DEGREE\_LAT}}, \qquad \Delta \lambda = \frac{dx}{\text{METERS\_PER\_DEGREE\_LAT} \cdot \cos(\phi)}$$
* **Great-Circle Haversine Distance:**
  $$a = \sin^2\!\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\!\left(\frac{\Delta \lambda}{2}\right), \qquad d = 2 R_{\text{earth}} \,\text{atan2}\!\left(\sqrt{a},\, \sqrt{1-a}\right)$$
* **Forward Compass Bearing:**
  $$\theta = \text{atan2}\!\left(\sin(\Delta \lambda)\cos(\phi_2),\; \cos(\phi_1)\sin(\phi_2) - \sin(\phi_1)\cos(\phi_2)\cos(\Delta \lambda)\right)$$

---

## 2. Search-Contour & Localization Metrics (`metrics.py`)

Predicted seafloor probability surfaces are evaluated against confirmed archaeological wreck coordinates on three metrics:

1. **HPD Contour Containment ($P_{50}, P_{80}, P_{95}$):** Tests whether the confirmed wreck site falls inside the non-rectangular 50%, 80%, and 95% Highest Posterior Density (HPD) polygons extracted from the ocean-masked 2D KDE surface.
2. **Search Area Reduction (SAR %):** Reduction in 95% HPD polygon area relative to a circular uncertainty zone of radius $R_{\text{naive}}$ around the archival Last Known Position:
   $$\text{SAR} = \left(1 - \frac{A_{\text{model, 95\%}}}{A_{\text{naive}}}\right) \times 100\%$$
   Across the 10 withheld historical shipwrecks (1622–2015, `N = 300` particles), the coupled engine achieves **`10/10` (`100.0%`)** 95%-contour containment, **`9/10` (`90.0%`)** 80%-contour containment, **`6/10` (`60.0%`)** 50%-contour containment, **`81.6%`** mean SAR, and **`8.43 km` mean / `7.74 km` median** peak localization error (alongside **`13/13` (`100.0%`)** containment, **`1.87 km`** mean peak error [`1.83 km` standalone inverse backtrack error], and **`55.1%`** SAR on the 13 strictly blind NOAA AWOIS survey holdouts).
3. **MAP Peak Error (`km`):** Great-circle distance from the predicted Maximum A Posteriori (MAP) density peak to the confirmed wreck site.

---

## 3. Standalone HTML Maps & 22-Wreck Interactive Explorer (`map_viewer.py`, `web_explorer.py`)

* **`map_viewer.py` (`render_search_map_html`):** Generates standalone single-case or multi-case Leaflet HTML search maps (`cases/missing/<case_id>/search_map.html` and `data/processed/missing_wrecks_atlas.html`).
* **`web_explorer.py` (`render_web_explorer_html` -> [`docs/explorer/index.html`](../../docs/explorer/index.html)):** Builds the zero-backend interactive browser explorer covering all **22 cases** (`12` unfound dossiers + `10` historical benchmarks) at `300` particles:
  * On-map symbol legend and layer toggles for 50%/80%/95% HPD contours, forward grounding/foundering paths, backward clue trajectories, storm tracks and wind rings, post-depositional storm-scatter ellipses, and confirmed wreck markers (enabled on benchmarks, disabled on unfound targets).
  * Scrubbable timeline slider animating moving storm vortices and drift trajectories hour by hour.
  * Client-side Bayesian negative-survey box simulator ($1 - P_{\text{detect}}$), GeoJSON export, and physics-versus-psychology comparison tabs.
