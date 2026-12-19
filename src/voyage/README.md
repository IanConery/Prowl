# Port-to-Port Voyage-Intercept Search (`src/voyage/`)

Port-to-port disappearance search in **PROWL** for historical losses where no Last Known Position (LKP) or downstream debris sighting was recorded—only **departure port**, **departure date**, **destination port**, and **vessel class**.

---

## 1. Navigable Passage Routing & Daily Isochrones (`routing.py`)

* **Physics-Aware A\* Marine Router (`route_marine_leg`):** Computes minimum-time navigable water corridors over NOAA ETOPO 2022 bathymetry, Natural Earth 10m coastlines, NOAA AOML monthly currents, and rig-dependent sailing polars (`sailing_polar_factor` for square-rigged, fore-and-aft, and powered hulls).
* **Multi-Channel Discovery:** Applies a corridor-overlap penalty to identify distinct navigable passages around island chains (such as outer Atlantic vs. Crooked Island Passage in the Bahamas, or Windward vs. Mona Passages).
* **Stochastic Voyage Ensemble (`generate_voyage_ensemble`):** Propagates departure-time jitter, cruising-speed variation, channel choice, and cumulative pre-chronometer dead-reckoning drift to construct daily reachability bands.

---

## 2. Competing Loss Hypotheses (`search.py`)

`VoyageInterceptEngine` scores every space–time passage segment under three competing loss mechanisms weighted by marginal physical evidence:

1. **`H_storm` (Hurricane / Gale Intercept):** Scans NOAA IBTrACS strictly by calendar date window (zero spatial peeking at wreck sites), checks daily NOAA 20CRv3 / ERA5 weather fields for 1836+ non-tropical gales, and passes top storm-intercept candidates to `ForwardDriftSimulator` for post-strike drift, reef grounding, and 3D descent.
2. **`H_reef` (Shoal Traps & Navigation Drift):** Combines shallow reef proximity within the era's dead-reckoning error ellipse with historical shipwreck corridor density (`multi_source_shipwrecks.csv`, excluding the target vessel during blinded validation).
3. **`H_structural` (Open-Water Structural Loss + Negative Debris Filter):** Weights cumulative open-ocean wave exposure by a 14-day forward floating-debris shoreline filter when `no_debris_found=True`, downweighting nearshore waters where floating wreckage would likely wash ashore.

---

## 3. CLI Usage (`scripts/run_voyage_search.py`)

```bash
# Run 6 blinded found-wreck tests (true LKP withheld)
python scripts/run_voyage_search.py --blind-benchmarks

# Run the port-to-port mystery suite (USS Cyclops, HMS Atalanta, Duc de Dantzig, 1718 sloop)
python scripts/run_voyage_search.py --mysteries

# Query a custom port-to-port disappearance
python scripts/run_voyage_search.py \
  --vessel-name "Custom Galleon" --year 1718 --departure "1718-09-10" \
  --origin-name "Havana" --origin-lat 23.14 --origin-lon -82.35 \
  --dest-name "Bermuda" --dest-lat 32.30 --dest-lon -64.75 \
  --preset spanish_galleon --no-debris
```
