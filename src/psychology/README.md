# Experimental Captain & Crew Decision Layer (`src/psychology/`)

> **Experimental Status:** I keep `src/psychology/` strictly optional and separate from the baseline ocean-physics engine. It defaults to `off` in all standard benchmarks and missing-wreck dossiers, and can be switched to `on` or `compare` (two-pass counterfactual mode using matched random seeds) via CLI flags, Python runners, or YAML dossiers.

---

## Why I Built This Optional Layer

Ocean currents, windage, waves, and bathymetry govern where an unsteered hull drifts, yet before losing steerage or abandoning ship, human crews actively intervene—pumping bilges, heaving to, jettisoning cannon, running for a friendly roadstead, or deliberately beaching on a sandbar to save lives. I separated those human decisions into five auditable files so I can test empirically when modeling human behavior improves accuracy (such as deliberate inlet beachings like *Urca de Lima* or Blackbeard's *Queen Anne's Revenge*) versus when pure physics is cleaner (open-ocean founderings):

1. **`doctrine.py` (`Year × Flag × Service` Institutional Priors & Hostile-Port Masks):**
   Computes era- and service-specific seamanship priors (`DoctrinePriors`) from `year`, `flag` (`spanish`, `british`, `french`, `dutch`, `us`, `pirate_privateer`, `merchant_flag_of_convenience`), and `service_type` (`treasure_convoy`, `naval_warship`, `merchant_freighter`, `passenger_liner`, `privateer_smuggler`, `training_ship`). Captures naval vs. merchant chronometer adoption lags, the ~1910 wireless SOS jump in offshore rescue expectation, crew-size manual pump manpower, and wartime hostile-port avoidance (`is_roadstead_friendly`).
2. **`persona.py` (`CaptainPersonaProfile` — Bounded Commander Traits):**
   Layers bounded trait adjustments ($\boldsymbol{\theta} = \boldsymbol{\theta}_{\text{era,flag}} + \Delta\boldsymbol{\theta}_{\text{captain}}$) over the doctrine baseline—risk tolerance under loss framing, local shoal familiarity, plan-continuation bias, crisis composure, beaching affinity, and crew-vs.-cargo priority weights. Defaults cleanly to $\Delta\boldsymbol{\theta} = \mathbf{0}$ (`NEUTRAL_CAPTAIN_PERSONA`) whenever a commander is unknown.
3. **`fatigue.py` (Crew Stamina & Manual Bilge-Pump Collapse):**
   Tracks continuous crew stamina $E_{\text{crew}}(t) \in [0.08, 1.0]$ under storm wave height, active flooding, and night watches, increasing manual bilge-pump water ingress and decision noise as exhausted crews tire.
4. **`belief.py` (Navigator "Phantom Position" Dead-Reckoning Drift):**
   Accumulates unmeasured boundary-current drift (such as the Gulf Stream or Florida Current) under overcast storm skies when celestial sights are unavailable, until shallow lead-line soundings ($\le 28\text{ m}$) trigger an abrupt coastal-shoaling surprise fix.
5. **`policy.py` (`CaptainPsychologyEngine` & Matched Random Seeds):**
   Selects discrete crisis actions (`FIGHT_FOR_SEA_ROOM`, `PLAN_CONTINUATION`, `RUN_FOR_SHELTER`, `INTENTIONAL_BEACHING`, `HEAVE_TO_CONSERVATIVE`, `CLUB_HAUL_ANCHOR_STAND`, `JETTISON_AND_SURVIVE`, `LAUNCH_BOATS_ABANDON`) on an isolated random stream (`psych_rng`) so `compare` mode runs Pass 1 (`off`) and Pass 2 (`on`) over identical starting draws, wind gusts, and ocean eddies.

See [`notebooks/07_experimental_crew_psychology.ipynb`](../../notebooks/07_experimental_crew_psychology.ipynb) for the full 11-wreck counterfactual ablation.
