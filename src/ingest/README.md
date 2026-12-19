# Case Dossiers, Archival Intake & Navigation Priors (`src/ingest/`)

Archival intake, schema validation, and spatial/temporal uncertainty calibration converting historical shipwreck records and YAML dossiers into **PROWL** simulation inputs.

---

## 1. YAML Case Dossiers (`dossier.py`)

`WreckCaseDossier` defines the validated schema shared across `cases/benchmarks/*.yaml` (10 documented validation losses) and `cases/missing/<case_id>/dossier.yaml` (12 unfound target folders discovered via `discover_dossiers` and `resolve_dossier_path`):

* **`VesselDimensionsSpec`:** Hull length, beam, draft, freeboard, superstructure or rig height, rig solidity, displacement mass, hull material, cargo density, mast count, and rig type (with optional `preset_name` base profile plus explicit overrides).
* **`LKPSpec`:** Last Known Position (`lkp`) or Surface Point of Sinking (`sps`) coordinates, archival credibility tier (`1`–`3`), $1\sigma$ spatial and timing uncertainty (including anisotropic `lat_std_nmi`, `lon_std_nmi`, and dead-reckoning current bias offsets), naive circular search radius, drift duration, and initial structural damage fraction.
* **`EnvironmentSpec`:** Ambient 10 m winds, surface and subsurface currents, wave height/period, water depth, and optional pre-1851 parametric `ArchivalStormSpec` hurricane tracks.
* **`DownstreamEvidenceSpec`, `NegativeSurveySpec`, `AlternativeHypothesisSpec` & `SourceCitationSpec`:** Independent post-loss surface clues (floating debris, lifeboats, survivor beachings) for reverse backtracking, prior negative sonar/magnetometer survey polygons ($P_{\text{detect}}$) for Bayesian discounting, weighted alternative LKP hypotheses, primary archival citations, and optional `GroundTruthSpec` coordinates for benchmark scoring.

---

## 2. Automated Dossier Drafting (`archival_intake.py`)

`scripts/run_search.py` exposes three intake helpers (`--draft-name`, `--draft-url`, `--draft-text`) that generate inspectable YAML drafts:

1. **Archive & Catalog Lookup (`draft_dossier_from_name`):** Matches vessels against public *Archivo General de Indias* (*Carrera de Indias*) summaries (`data/raw/external/agi_colonial_shipwrecks.json`) and `data/processed/clean_shipwrecks.csv`, scales hull dimensions from tonnage, and resolves place names through `src/modules/gazetteer.py` when exact coordinates are absent.
2. **Narrative & URL Extraction (`draft_dossier_from_text`, `draft_dossier_from_url`):** Extracts hull attributes and coordinates via an OpenAI-compatible LLM endpoint (`settings.llm_host_url`) or deterministic regex/nautical rules (`parser.py`), verifies rig/hull consistency via `judge.py`, and assigns navigation priors via `epistemic.py`.
3. **Environmental Auto-Fill (`_auto_fill_environment`):** Samples water depth from NOAA ETOPO 2022, monthly surface currents from NOAA AOML 0.25° climatology, and date-specific winds and waves from cached ERA5 (1940–present) or NOAA 20CRv3 (1836–1939) reanalysis (`--offline` disables network calls).

---

## 3. Schemas, Verification & Navigation Uncertainty (`schemas.py`, `parser.py`, `judge.py`, `epistemic.py`)

* **`schemas.py`:** Defines `VesselExtractionRecord`, `JudgeEvaluationRecord`, and `EpistemicPrior` (converting nautical-mile $1\sigma$ uncertainties into local meter covariance matrices).
* **`parser.py` & `judge.py`:** Extract vessel type, loss year, dimensions, and decimal or degrees-minutes coordinates from raw text, flagging unsupported numbers or inconsistent hull/rig combinations.
* **`epistemic.py`:** Maps source quality to baseline $1\sigma$ starting uncertainty (`Tier 1` eyewitness log: `2.0 nmi / 1.0 h`; `Tier 2` convoy escort sighting: `8.0 nmi / 6.0 h`; `Tier 3` retrospective colonial inquest: `30.0 nmi / 48.0 h`) and stretches pre-chronometer longitude uncertainty relative to celestial latitude via `build_era_anisotropic_prior`.
