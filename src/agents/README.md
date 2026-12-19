# Archival Text Extraction & Verification Re-Exports (`src/agents/`)

Canonical implementations of archival text parsing (`parser.py`), extraction verification (`judge.py`), schemas (`schemas.py`), and navigation uncertainty priors (`epistemic.py`) reside in [`src/ingest/`](../ingest/README.md) alongside `dossier.py` and `archival_intake.py`. `src/agents/` provides backward-compatible re-exports of those symbols.

---

## 1. Two-Stage Extraction & Verification Workflow

When drafting a case dossier from historical prose (`scripts/run_search.py --draft-text` or `--draft-url`), extraction is separated from verification, with deterministic regex and physical-rule fallbacks when no local LLM server is configured:

```mermaid
flowchart TD
    RAW["Raw Archival Narrative<br/>(Logs, colonial dispatches, casualty boards)"] --> LLM["1. Structured Extractor (parser.py)<br/>(Local OpenAI-compatible LLM or regex rules)<br/>Extracts hull dimensions, rig, year, LKP"]
    LLM --> JSON["Candidate VesselExtractionRecord"]
    RAW --> JUDGE["2. Grounding & Consistency Judge (judge.py)<br/>(Kev/Jev /systemone head or physical rule checks)"]
    JSON --> JUDGE
    JUDGE --> VERDICT{"Numbers grounded in text?<br/>Rig & hull physically consistent?"}
    VERDICT -- "Pass" --> PRIOR["Assign Tier 1–3 EpistemicPrior<br/>& Draft YAML Dossier"]
    VERDICT -- "Flagged" --> REVIEW["Mark Fields for Human Audit"]
```

---

## 2. Navigation Credibility Tiers (`epistemic.py`)

Archival source provenance maps to baseline $1\sigma$ spatial and timing priors (stretched east–west on pre-chronometer voyages via `build_era_anisotropic_prior`):

| Credibility Tier | Source Type | Spatial $1\sigma$ | Timing $1\sigma$ | Basis |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | Eyewitness logbook, radar/GPS fix, or hydrographic survey | `2.0 nmi` (`3.7 km`) | `1.0 h` | Direct instrument or visual bearing at casualty |
| **Tier 2** | Companion convoy ship sighting or coastal landmark bearing | `8.0 nmi` (`14.8 km`) | `6.0 h` | Observed shortly before storm separation |
| **Tier 3** | Retrospective colonial inquest or overdue voyage projection | `30.0 nmi` (`55.6 km`) | `48.0 h` | Reconstructed days or weeks later from departure port |

---

## 3. Optional Local LLM Endpoint Configuration

All runtime searches and tests execute offline using YAML dossiers and deterministic parsers. Optional dossier drafting connects to an OpenAI-compatible endpoint configured via `LLM_HOST_URL` in `.env` (e.g., `http://localhost:8080/v1` for `llama-server`, `http://localhost:8000/v1` for `vLLM`, or `http://localhost:11434/v1` for `Ollama`).
