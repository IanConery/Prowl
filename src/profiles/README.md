# Vessel Profiles & Hull Geometry (`src/profiles/`)

Physical hull dimensions, windage geometry, draft, displacement, and rigging archetypes governing surface leeway, wave stress, and 3D water-column descent in **PROWL**. Full derivations appear in [`docs/methodology.md`](../../docs/methodology.md); nautical definitions appear in [`docs/domain_primer_and_glossary.md`](../../docs/domain_primer_and_glossary.md).

---

## 1. Universal Hull Geometry (Cross-Century Transfer)

Every `VesselProfile` carries explicit physical dimensions and mass so windage and descent parameters calibrated on 20th-century surveyed wrecks transfer directly to 16th–19th century sailing hulls:

* **Above-Water Windage Area ($A_{\text{above}}$, $\text{m}^2$):** Projected lateral area above the waterline combining freeboard and standing superstructure or mast/rigging height:
  $$A_{\text{above}} = L \cdot \left(F + H_{\text{super/rig}} \cdot s_{\text{rig}}\right)$$
* **Below-Water Lateral Hull Area ($A_{\text{below}}$, $\text{m}^2$):** Submerged lateral keel and hull drag area ($L \cdot T \cdot C_{\text{lat}}$).
* **Dimensionless Windage Ratio ($R_w = \sqrt{A_{\text{above}} / A_{\text{below}}}$):** Controls equilibrium surface leeway slope under air-versus-water drag balance (`physics_leeway_slope()`).
* **Displacement (`displacement_tonnes`), Cargo Density (`cargo_density_class`) & Slenderness ($L/B$):** Control terminal sinking speed (`effective_terminal_descent_rate`), progressive flooding draft/freeboard evolution (`effective_draft_at_flooding`, `effective_freeboard_at_flooding`, `dynamic_windage_scale`), underwater glide ratio ($L/D$), and mid-water hull breakup risk.

---

## 2. Five Physical Macro-Archetypes (Mast Count × Rig Type)

To prevent overfitting sparse archival vessel labels (*nao*, *urca*, *pinnace*, *snow*, *ketch*, *bilander*, *brigantine*), hulls map to **five physical macro-archetypes** defined by mast count and primary sail-plan orientation:

```text
                               PRIMARY RIG ORIENTATION
                      Square-Rigged          Fore-and-Aft Rigged
                  +----------------------+--------------------------+
           1 Mast | (Rare historical)    | ONE_MAST_FORE_AFT        |  <-- Sloop, Cutter
                  |                      | (Wide crosswind leeway)  |
                  +----------------------+--------------------------+
          2 Masts | TWO_MAST_SQUARE      | TWO_MAST_FORE_AFT        |  <-- Schooner, Ketch
 MAST             | (Brig, Snow)         | (Zigzag tack switching)  |
 COUNT            +----------------------+--------------------------+
         3+ Masts | THREE_MAST_SQUARE    | (Rare historical)        |  <-- Galleon, Frigate, Nao
                  | (High downwind drag) |                          |
                  +----------------------+--------------------------+
          0 Masts | MODERN_UNMASTED (Powered steel hull, longer deep-water glide)
                  +-------------------------------------------------+
```

### Baseline Macro-Archetype Constants (`presets.py`)

| Macro-Archetype | Typical Historical Vessels | Baseline Draft ($T$) | Downwind Leeway Slope ($a_{dw}$) | Crosswind Divergence ($\theta_{cw}$) | Ballast Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1_MAST_FORE_AFT` | Bermuda Sloop, Cutter | `2.2 m` | `0.024` (`2.4%`) | `26.0°` | `0.20` |
| `2_MAST_FORE_AFT` | Schooner, Ketch, Bilander | `3.2 m` | `0.028` (`2.8%`) | `20.0°` | `0.25` |
| `2_MAST_SQUARE` | Brig, Snow, Brigantine | `3.6 m` | `0.035` (`3.5%`) | `6.0°` | `0.28` |
| `3_MAST_SQUARE` | Spanish Galleon, Frigate, *Nao*, Fluyt | `5.0 m` | `0.040` (`4.0%`) | `2.0°` | `0.33` |
| `MODERN_UNMASTED` | Container Ship, Bulk Carrier, Tanker | `11.5 m` (`3.6 m` coastal) | `0.023` (`2.3%`) | `10.0°` | `0.15` |

---

## 3. Dimensional & Tonnage Scaling

* **Explicit Dimensions (`profile_from_physical_dimensions`):** Builds a `VesselProfile` directly from archival length, beam, draft, freeboard, rig/superstructure height, solidity, and displacement mass, computing leeway slope and terminal descent velocity from $A_{\text{above}}$, $A_{\text{below}}$, and hull density.
* **Tonnage Scaling (`profile_from_masts_and_rig`):** When an archive records only rig type and tonnage, linear dimensions scale via cube-root volume scaling $s = \text{clip}((M_{\text{tons}} / M_{\text{ref}})^{1/3}, 0.6, 1.8)$.

---

## 4. Core Files

* [`vessel_class.py`](vessel_class.py): Immutable `VesselProfile` dataclass, parameter validation, windage geometry properties (`above_water_windage_area_m2`, `below_water_lateral_area_m2`, `windage_ratio`, `slenderness_ratio`, `physics_leeway_slope()`), `RigType`, and `MacroArchetype`.
* [`presets.py`](presets.py): Calibrated presets (`SPANISH_GALLEON_1620`, `BERMUDA_SLOOP_1710`, `DUTCH_FLUYT_1680`, `HISTORICAL_FRIGATE_1750`, `IRON_MAIL_STEAMER_1867`, `ARCHETYPE_COASTAL_POWERED`, `FLOATING_DEBRIS_PROFILE`, `MODERN_CONTAINER_2015`, etc.) and scaling factories.
