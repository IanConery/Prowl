# Experimental Captain & Crew Decision Layer (`src/psychology/`)

> **Experimental Status:** `src/psychology/` is an optional behavioral sub-package decoupled from the core fluid-mechanics engine in **PROWL**. It defaults to `off` across baseline validation benchmarks and missing-wreck dossiers, and can be switched to `on` or `compare` (two-pass counterfactual execution using Common Random Numbers) via `--crew-psych {off,on,compare}` or YAML dossiers.

---

## Architecture

Ocean currents, windage, waves, and bathymetry govern where an unsteered hull drifts, whereas crews still aboard prior to abandonment pump bilges, heave to, jettison artillery, divert toward friendly roadsteads, or beach deliberately on sandbars. Separating human agency into five modules allows counterfactual testing of when behavioral modeling improves localization (such as deliberate inlet beachings like *Urca de Lima* or *Queen Anne's Revenge*) versus when pure physical drift is sufficient:

1. **`doctrine.py` (`Year × Flag × Service` Institutional Priors & Hostile-Port Masks):**
   Computes era- and service-specific seamanship priors (`DoctrinePriors`) from `year`, `flag` (`spanish`, `british`, `french`, `dutch`, `us`, `pirate_privateer`, `merchant_flag_of_convenience`), and `service_type` (`treasure_convoy`, `naval_warship`, `merchant_freighter`, `passenger_liner`, `privateer_smuggler`, `training_ship`). Encodes naval vs. merchant chronometer adoption lags, the ~1910 wireless SOS shift in offshore rescue expectation, crew-complement pumping manpower, and wartime hostile-port avoidance (`is_roadstead_friendly`).
2. **`persona.py` (`CaptainPersonaProfile` — Bounded Commander Traits):**
   Layers bounded trait adjustments ($\boldsymbol{\theta} = \boldsymbol{\theta}_{\text{era,flag}} + \Delta\boldsymbol{\theta}_{\text{captain}}$) over the doctrine baseline—loss-frame risk tolerance, local shoal familiarity, plan-continuation bias, crisis composure, beaching affinity, and crew-versus-cargo priority weights. Reverts to $\Delta\boldsymbol{\theta} = \mathbf{0}$ (`NEUTRAL_CAPTAIN_PERSONA`) whenever a commander is unknown.
3. **`fatigue.py` (Crew Stamina & Manual Bilge-Pump Collapse):**
   Evolves continuous crew stamina $E_{\text{crew}}(t) \in [0.08, 1.0]$ under storm wave height, active flooding, and night watches, modulating manual bilge-pump flooding rates and decision temperature.
4. **`belief.py` (Navigator "Phantom Position" Dead-Reckoning Drift):**
   Accumulates unmeasured boundary-current drift (such as the Gulf Stream or Florida Current) under overcast storm skies until shallow lead-line soundings ($\le 28\text{ m}$) trigger an acute coastal-shoaling surprise fix.
5. **`policy.py` (`CaptainPsychologyEngine` & Matched Random Seeds):**
   Evaluates discrete crisis actions (`FIGHT_FOR_SEA_ROOM`, `PLAN_CONTINUATION`, `RUN_FOR_SHELTER`, `INTENTIONAL_BEACHING`, `HEAVE_TO_CONSERVATIVE`, `CLUB_HAUL_ANCHOR_STAND`, `JETTISON_AND_SURVIVE`, `LAUNCH_BOATS_ABANDON`) on an isolated random stream (`psych_rng`) so `compare` mode runs Pass 1 (`off`) and Pass 2 (`on`) over identical starting draws, wind gusts, and ocean eddies.

See [`notebooks/07_experimental_crew_psychology.ipynb`](../../notebooks/07_experimental_crew_psychology.ipynb) for the 11-wreck `300`-particle counterfactual ablation.
