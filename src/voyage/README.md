# Port-to-Port Voyage-Intercept Search (`src/voyage/`)

I built `src/voyage/` for historical maritime disappearances where no Last Known Position (LKP) or downstream debris sighting survived—only the **departure port**, **departure date**, **destination port**, and **vessel class**.

---

## 1. Navigable Passage Routing & Daily Isochrones (`routing.py`)

* **Physics-Aware A\* Marine Router (`route_marine_leg`):** Finds minimum-time navigable water corridors over NOAA ETOPO 2022 bathymetry, Natural Earth 10m coastlines, NOAA AOML monthly currents, and rig-specific sailing polars (`sailing_polar_factor` for square-rigged, fore-and-aft, and powered hulls).
* **Multi-Channel Discovery:** Applies a soft corridor-overlap penalty to surface distinct historical passages around island chains (such as outer Atlantic vs. Crooked Island Passage in the Bahamas, or Windward vs. Mona Passages).
* **Stochastic Voyage Ensemble (`generate_voyage_ensemble`):** Simulates departure-time jitter, cruising-speed variation, channel choice, and cumulative pre-chronometer dead-reckoning drift to map daily reachability bands along the voyage.

---

## 2. Competing Loss Hypotheses (`search.py`)

`VoyageInterceptEngine` evaluates every space–time passage segment under three competing loss mechanisms and weights them by physical evidence:

1. **`H_storm` (Hurricane / Gale Intercept):** Scans NOAA IBTrACS strictly by calendar date window (zero spatial peeking at any wreck site), checks daily NOAA 20CRv3 / ERA5 weather fields for 1836+ non-tropical gales, and hands top storm-intercept zones to `ForwardDriftSimulator` for post-strike drift, reef grounding, and 3D sinking.
2. **`H_reef` (Shoal Traps & Navigation Drift):** Combines shallow reef proximity within the era's dead-reckoning error ellipse with historical shipwreck corridor density (`multi_source_shipwrecks.csv`, excluding the target vessel during blinded tests).
3. **`H_structural` (Open-Water Structural Loss + Negative Debris Filter):** Weights cumulative open-ocean wave exposure by a 14-day forward floating-debris shoreline filter when `no_debris_found=True`, downweighting nearshore waters where floating wreckage would likely have washed onto beaches.

---

## 3. CLI Usage (`scripts/run_voyage_search.py`)

```bash
# Run the 6 blinded found-wreck tests (with true LKP completely hidden)
python scripts/run_voyage_search.py --blind-benchmarks

# Run the port-to-port mystery suite (USS Cyclops, HMS Atalanta, Duc de Dantzig, 1718 sloop)
python scripts/run_voyage_search.py --mysteries

# Query any custom port-to-port disappearance
python scripts/run_voyage_search.py \
  --vessel-name "Custom Galleon" --year 1718 --departure "1718-09-10" \
  --origin-name "Havana" --origin-lat 23.14 --origin-lon -82.35 \
  --dest-name "Bermuda" --dest-lat 32.30 --dest-lon -64.75 \
  --preset spanish_galleon --no-debris
```
