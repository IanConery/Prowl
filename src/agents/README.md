# Archival Text Extraction & Verification Re-Exports (`src/agents/`)

I consolidated the canonical implementations of archival text parsing (`parser.py`), extraction verification (`judge.py`), schemas (`schemas.py`), and navigation uncertainty priors (`epistemic.py`) inside [`src/ingest/`](../ingest/README.md) alongside `dossier.py` and `archival_intake.py`. I keep `src/agents/` as a lightweight compatibility shim that re-exports those classes and helpers for older scripts and tests.

---

## 1. Two-Stage Extraction & Verification Workflow

When drafting a new case dossier from raw historical prose (`scripts/run_search.py --draft-text` or `--draft-url`), I separate extraction from verification—and provide a deterministic local fallback when no local LLM server is running:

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

Historical accounts differ sharply in positional precision. I map archival source quality to baseline $1\sigma$ spatial and timing priors (further stretched east–west for pre-chronometer dead reckoning via `build_era_anisotropic_prior`):

| Credibility Tier | Source Type | Spatial $1\sigma$ | Timing $1\sigma$ | Reasoning |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | Eyewitness logbook, radar/GPS fix, or hydrographic survey | `2.0 nmi` (`3.7 km`) | `1.0 h` | Direct instrument or visual bearing at the time of casualty |
| **Tier 2** | Companion convoy ship sighting or coastal landmark bearing | `8.0 nmi` (`14.8 km`) | `6.0 h` | Observed shortly before storm separation |
| **Tier 3** | Retrospective colonial inquest or overdue voyage projection | `30.0 nmi` (`55.6 km`) | `48.0 h` | Reconstructed days or weeks later from last port departure |

---

## 3. Optional Local LLM Endpoint Configuration

By default, all runtime searches and tests execute 100% offline using deterministic YAML dossiers and heuristic parsers. To point optional dossier drafting at a local model server (`llama-server`, `vLLM`, or `Ollama`), set `LLM_HOST_URL` in `.env` (for example `http://localhost:8080/v1`).
