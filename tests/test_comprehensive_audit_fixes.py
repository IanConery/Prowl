"""Comprehensive regression tests covering Phase 0, Phase 1, and Phase 2 audit remediations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.ingest.archival_intake import (
    _validate_public_http_url,
    draft_dossier_from_text,
    draft_dossier_from_url,
)
from src.models.bidirectional_search import compute_kde_joint_closure
from src.models.drift_residual import DriftResidualCorrector
from src.models.forward_drift import (
    DriftParticle,
    EnvironmentalConditions,
    ForwardDriftSimulator,
)
from src.models.foundering import DynamicFounderingModel, SyntheticCohortGenerator
from src.models.validation import ATOCHA_1622, HistoricalBenchmarkRunner
from src.modules.coastline import CoastlineMask
from src.modules.collision import BathymetricGrid, evaluate_grounding_condition
from src.modules.data_loaders import ibtracs_row_to_cyclone
from src.modules.extreme_event import SURFACE_WIND_REDUCTION_FACTOR, TropicalCyclone
from src.modules.gazetteer import apply_gazetteer_backfill
from src.modules.multi_source import canonicalize_nationality
from src.modules.reanalysis import _compute_directional_swell_and_wind_sea
from src.modules.roadstead_network import RoadsteadNode, is_roadstead_extant
from src.profiles.presets import (
    FLOATING_DEBRIS_PROFILE,
    IRON_MAIL_STEAMER_1867,
    SPANISH_GALLEON_1620,
)
from src.psychology.doctrine import infer_flag_and_service_from_name, is_roadstead_friendly
from src.psychology.policy import (
    CaptainAction,
    CaptainPsychologyEngine,
    CrewPsychologyConfig,
    ParticlePsychState,
)
from src.utils.map_viewer import render_search_map_html
from src.utils.web_explorer import render_web_explorer_html


def test_phys01_phys04_ibtracs_missing_pressure_and_holland_swrf() -> None:
    """IBTrACS storms with NaN pressure invert Vmax -> delta-P and preserve Cat-4 eyewall winds."""
    row = pd.Series(
        {
            "name": "VALBANERA_1919",
            "season": 1919,
            "lat": 24.6,
            "lon": -81.8,
            "wind_ms": 61.7,  # 120 kt Category 4
            "pressure_hpa": float("nan"),
            "rmw_km": 32.0,
        }
    )
    cyc = ibtracs_row_to_cyclone(row)
    assert cyc.p_central_hpa < 955.0
    assert SURFACE_WIND_REDUCTION_FACTOR == pytest.approx(0.85, abs=0.05)

    # Sample around RMW (~32 km north of eye): wind speed must reach ~Vmax (not collapse to 11 m/s)
    u_rmw, v_rmw, p_rmw = cyc.evaluate_at_point(24.6 + 32.0 / 111.32, -81.8)
    spd_rmw = math.hypot(u_rmw, v_rmw)
    assert spd_rmw >= 50.0
    assert p_rmw < 985.0

    # Coriolis term reduces gradient wind slightly at high latitude compared to near-equatorial vortex
    cyc_low_lat = TropicalCyclone("EqTest", 1919, 8.0, -75.0, v_max_m_s=50.0, p_central_hpa=945.0, r_max_km=40.0)
    cyc_high_lat = TropicalCyclone("MidLatTest", 1919, 32.0, -75.0, v_max_m_s=50.0, p_central_hpa=945.0, r_max_km=40.0)
    spd_low = math.hypot(*cyc_low_lat.evaluate_at_point(8.0 + 1.2, -75.0)[:2])
    spd_high = math.hypot(*cyc_high_lat.evaluate_at_point(32.0 + 1.2, -75.0)[:2])
    assert spd_high < spd_low


def test_phys02_180deg_frontal_wind_reversal_preserves_swell_and_crossed_seas() -> None:
    """A 180-degree frontal wind reversal must retain scalar wave energy and flag ~180-deg crossed seas."""
    hours = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    # 4 hours of strong +18 m/s southerly wind followed by abrupt -18 m/s northerly frontal reversal
    u_seq = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    v_seq = [18.0, 18.0, 18.0, 18.0, -18.0, -18.0]

    hs_l, _tp_l, _dir_l, cross_l = _compute_directional_swell_and_wind_sea(hours, u_seq, v_seq)
    # Immediately after reversal (t = 4h, 5h), old southerly swell + new northerly wind-sea coexist
    assert hs_l[4] > 2.5
    assert cross_l[4] >= 150.0


def test_phys03_phys09_psychology_anchor_doctrine_plan_continuation_and_extant_ports() -> None:
    """Verify intentional beaching clears anchor drag, lowercase doctrine matches, and Port Royal cutoff."""
    # 1. Lowercase literal fix in doctrine.py ("spanish" + "passenger/cargo ocean liner", "royal navy")
    assert infer_flag_and_service_from_name(
        "SS Valbanera", 1919, "Spanish passenger/cargo ocean liner lost off Rebecca Shoal"
    ) == ("spanish", "passenger_liner")
    assert infer_flag_and_service_from_name(
        "Atalanta", 1880, "British Royal Navy training frigate"
    ) == ("british", "training_ship")

    # 2. Destroyed submerged colonial ports excluded after historical destruction year
    port_royal = RoadsteadNode(
        node_id="port_royal",
        name="Port Royal",
        node_type="submerged_port",
        latitude=17.937,
        longitude=-76.841,
        significance="Destroyed 1692 earthquake",
        holding_quality="submerged",
    )
    assert is_roadstead_extant(port_royal, 1680) is True
    assert is_roadstead_extant(port_royal, 1715) is False
    assert is_roadstead_friendly("port_royal", 1715, "british", "naval_warship") is False
    assert is_roadstead_friendly("nombre_de_dios", 1622, "spanish", "treasure_convoy") is False

    # 3. INTENTIONAL_BEACHING must clear is_dragging_anchor and steer onshore
    cfg = CrewPsychologyConfig.build(mode="on", year=1718, vessel_name="Queen Anne's Revenge", description="pirate")
    eng = CaptainPsychologyEngine(config=cfg, profile=SPANISH_GALLEON_1620, rng_seed=7)
    part = DriftParticle(particle_id=0, lat=24.5, lon=-82.0)
    part.is_dragging_anchor = True
    p_st = ParticlePsychState(current_action=CaptainAction.INTENTIONAL_BEACHING)
    eng._apply_discrete_state_side_effects(
        part, p_st, CaptainAction.INTENTIONAL_BEACHING, dmg_frac=0.25, wspd=18.0, true_depth_m=12.0
    )
    assert part.is_dragging_anchor is False
    assert p_st.intentional_beaching_committed is True

    # 4. PLAN_CONTINUATION steers away from emergency diversion shelter (dot product <= 0)
    p_pc = ParticlePsychState(current_action=CaptainAction.PLAN_CONTINUATION)
    shelter_dir = (0.7071, 0.7071)  # NE diversion harbor
    u_pc, v_pc = eng._compute_action_velocity(
        part,
        p_pc,
        u_wind=10.0,
        v_wind=0.0,
        dmg_frac=0.15,
        coast_info={"lee_shore_imminent": False, "gentle_sandy_bar_bearing_rad": None, "claw_off_unit": (0.0, 0.0)},
        shelter_dir=shelter_dir,
    )
    assert math.hypot(u_pc, v_pc) > 0.05
    assert (u_pc * shelter_dir[0] + v_pc * shelter_dir[1]) <= 0.0


def test_phys06_phys07_phys15_nan_bathymetry_heaved_to_glide_dt_invariance_and_profiles() -> None:
    """Verify NaN bathymetry safety, HEAVED_TO 180-deg underwater glide flip, dt invariance, and presets."""
    # 1. NaN cells in BathymetricGrid never produce false groundings or NaN outputs
    lats = np.array([24.0, 24.5, 25.0], dtype=np.float64)
    lons = np.array([-82.0, -81.5, -81.0], dtype=np.float64)
    depths = np.array([[50.0, np.nan, 40.0], [60.0, 55.0, 45.0], [70.0, 65.0, 50.0]], dtype=np.float64)
    bgrid = BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=depths)
    d_interp = bgrid.sample_depth_bilinear(24.1, -81.6)
    assert math.isfinite(d_interp) and d_interp > 40.0

    all_nan_grid = BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=np.full((3, 3), np.nan))
    d_fallback = all_nan_grid.sample_depth_bilinear(24.2, -81.5)
    assert math.isfinite(d_fallback) and d_fallback > 20.0
    is_g, _deff, _cause = evaluate_grounding_condition(float("nan"), vessel_draft_m=4.8)
    assert is_g is False

    # 2. Continuous-time dt invariance of DynamicFounderingModel
    df = SyntheticCohortGenerator.generate_cohort(num_cases=60, rng_seed=19)
    f_mod = DynamicFounderingModel().fit(df)
    p_5m = f_mod.predict_instantaneous_hazard(
        hs_m=6.0,
        tp_s=8.0,
        wind_speed_ms=24.0,
        freeboard_m=1.8,
        cumulative_stress=50.0,
        vessel_subtype="spanish_galleon",
        macro_archetype="3_mast_square",
        dt_seconds=300.0,
    )
    p_1h = f_mod.predict_instantaneous_hazard(
        hs_m=6.0,
        tp_s=8.0,
        wind_speed_ms=24.0,
        freeboard_m=1.8,
        cumulative_stress=50.0,
        vessel_subtype="spanish_galleon",
        macro_archetype="3_mast_square",
        dt_seconds=3600.0,
    )
    assert (1.0 - p_5m) ** 12 == pytest.approx(1.0 - p_1h, rel=1e-6)

    # 3. Presets check: low-draft unmasted floating debris & 2-masted iron mail steamer
    assert FLOATING_DEBRIS_PROFILE.draft_meters <= 0.6
    assert FLOATING_DEBRIS_PROFILE.mast_count == 0
    assert IRON_MAIL_STEAMER_1867.mast_count == 2
    assert IRON_MAIL_STEAMER_1867.hull_material == "iron"

    # 4. HEAVED_TO foundering preserves weather-bow (+180 deg) glide axis instead of losing pre_founder_state
    from src.profiles.presets import MODERN_CONTAINER_2015

    class _ImmediateFounderModel:
        is_fitted = True

        @staticmethod
        def predict_hourly_hazard_rate(**_kwargs: object) -> float:
            return 5000.0

    env_east = EnvironmentalConditions(
        u10_wind_m_s=26.0,  # Blowing due East -> HEAVED_TO bow points West (270 deg), drift goes East (90 deg)
        v10_wind_m_s=0.0,
        u_ocean_current_m_s=0.0,
        v_ocean_current_m_s=0.0,
        deep_current_u_m_s=0.0,
        deep_current_v_m_s=0.0,
        wave_height_hs_m=6.0,
        wave_period_tp_s=9.0,
        water_depth_m=3000.0,
    )
    # initial_damage_fraction=0.43 transitions SAILING_DAMAGED -> HEAVED_TO on step 1 and founders immediately
    sim_heave = ForwardDriftSimulator(
        profile=MODERN_CONTAINER_2015,
        survival_model=_ImmediateFounderModel(),  # type: ignore[arg-type]
        num_particles=24,
        dt_seconds=60.0,
        enable_crew_behavior=True,
        initial_damage_fraction=0.43,
        rng_seed=11,
    )
    sim_dead = ForwardDriftSimulator(
        profile=MODERN_CONTAINER_2015,
        survival_model=_ImmediateFounderModel(),  # type: ignore[arg-type]
        num_particles=24,
        dt_seconds=60.0,
        enable_crew_behavior=False,
        initial_damage_fraction=0.43,
        rng_seed=11,
    )
    res_heave = sim_heave.run(lkp_lat=24.0, lkp_lon=-80.0, total_hours=0.5, env=env_east)
    res_dead = sim_dead.run(lkp_lat=24.0, lkp_lon=-80.0, total_hours=0.5, env=env_east)
    assert len(res_heave.foundered_particles) >= 20
    assert len(res_dead.foundered_particles) >= 20
    heave_dlon = float(np.mean([float(p.seafloor_lon) - float(p.lon) for p in res_heave.foundered_particles]))
    dead_dlon = float(np.mean([float(p.seafloor_lon) - float(p.lon) for p in res_dead.foundered_particles]))
    assert heave_dlon < 0.0  # Weather-bow (+180 deg) westward glide
    assert dead_dlon > 0.0   # Downwind eastward glide


def test_stat01_stat02_normalized_lkp_pooling_honest_overlap_and_symmetric_land_mask() -> None:
    """Normalized LKP opinion pooling prevents double-counting and applies land mask symmetrically."""
    rng = np.random.default_rng(101)
    f_lat = rng.normal(24.50, 0.06, 200)
    f_lon = rng.normal(-82.20, 0.06, 200)

    # Without independent backward particles (bwd_lats=None), has_overlap MUST be False even with inverse_check_fn
    base_ov = compute_kde_joint_closure(f_lat, f_lon, bwd_lats=None, bwd_lons=None)
    assert base_ov.has_overlap is False

    # Uniform inverse_check_fn with weight w: geometric opinion pool P^(1-w) * U^w slightly broadens rather than
    # unphysically shrinking variance by 2x, and identical check P^(1-w) * P^w == P preserves area!
    def uniform_check(glats: np.ndarray, glons: np.ndarray) -> np.ndarray:
        return np.ones((len(glats), len(glons)), dtype=np.float64)

    pooled_ov = compute_kde_joint_closure(
        f_lat,
        f_lon,
        bwd_lats=None,
        bwd_lons=None,
        inverse_check_fn=uniform_check,
        inverse_check_weight=0.25,
    )
    assert pooled_ov.has_overlap is False
    # Area must NOT unphysically shrink below base_ov (unlike unnormalized p_f * p_chk)
    assert pooled_ov.area_95_km2 >= base_ov.area_95_km2 * 0.98

    # Symmetric dry-land mask removes land cells from forward & joint grids alike
    half_land = CoastlineMask([box(-82.20, 24.20, -81.90, 24.80)], source_label="east_half_island")
    masked_ov = compute_kde_joint_closure(
        f_lat,
        f_lon,
        marine_mask_fn=lambda glats, glons: np.array(
            [[not half_land.is_land(float(la), float(lo)) for lo in glons] for la in glats], dtype=bool
        ),
        inverse_check_fn=uniform_check,
        inverse_check_weight=0.25,
    )
    assert masked_ov.map_centroid_lon < -82.20
    assert masked_ov.area_95_km2 < base_ov.area_95_km2 * 0.75


def test_sec03_sec04_sec05_sec10_sec13_sec14_security_json_nationality_and_gazetteer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SSRF blocks, null-safe LLM JSON, XSS/SRI hardening, GBDT JSON roundtrip, nationality, and gazetteer."""
    # 1. SSRF protection blocks non-HTTP schemes, credentials, and loopback/private addresses
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/archive.txt",
        "http://user:secret@example.com/wreck",
        "http://127.0.0.1:8000/admin",
        "http://localhost/internal",
    ):
        with pytest.raises(ValueError):
            _validate_public_http_url(bad_url)
        with pytest.raises(ValueError):
            draft_dossier_from_url(bad_url, allow_reanalysis_network=False)

    # 2. Nullable LLM JSON fields do not raise TypeError/ValueError
    monkeypatch.setattr(
        "src.ingest.archival_intake._query_local_llm_for_dossier",
        lambda **_kw: {
            "vessel_name": "San Jose Test",
            "year": None,
            "loss_date_iso": None,
            "location_description": "Florida Keys",
            "lkp_lat": None,
            "lkp_lon": None,
            "length_m": None,
            "beam_m": None,
            "draft_m": None,
            "displacement_tonnes": None,
            "is_modern": None,
            "mast_count": None,
            "rig_type": None,
            "cause_of_loss": None,
            "credibility_tier": None,
        },
    )
    drafted = draft_dossier_from_text(
        "Spanish galleon lost in a 1733 hurricane off the Florida Keys.",
        use_llm=True,
        allow_reanalysis_network=False,
    )
    assert drafted.year == 1733
    assert drafted.vessel.mast_count >= 1

    # 3. XSS token/script injection prevention + Leaflet SHA-256 SRI hashes in HTML viewers
    runner = HistoricalBenchmarkRunner(
        num_particles=12,
        dt_seconds=600.0,
        use_real_etopo=False,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_survival_model=False,
        use_inverse_check=False,
        run_pinn_check=False,
    )
    res = runner.run_case(ATOCHA_1622, rng_seed=5)
    malicious_title = '__CASES_JSON__ </script><script>alert("xss")</script>'
    map_html = render_search_map_html({"atocha": res}, tmp_path / "map.html", title=malicious_title).read_text("utf-8")
    assert '<script>alert("xss")</script>' not in map_html
    assert 'integrity="sha256-' in map_html

    exp_html = render_web_explorer_html(
        cases={"atocha": res},
        out_html_path=tmp_path / "exp.html",
        forensic_map={"atocha": {"why_here": '</script><script>alert("xss2")</script>'}},
    ).read_text("utf-8")
    assert '<script>alert("xss2")</script>' not in exp_html
    assert 'integrity="sha256-' in exp_html

    # 4. GBDT backend of DriftResidualCorrector serializes to pure UTF-8 JSON (zero pickle)
    rng = np.random.default_rng(31)
    n = 90
    gdp = pd.DataFrame(
        {
            "drifter_id": [f"D{i // 9:02d}" for i in range(n)],
            "duration_hours": np.full(n, 24.0),
            "start_lat": rng.uniform(19.0, 27.0, n),
            "start_lon": rng.uniform(-86.0, -72.0, n),
            "season_sin": rng.uniform(-1.0, 1.0, n),
            "season_cos": rng.uniform(-1.0, 1.0, n),
            "is_undrogued": rng.integers(0, 2, n),
            "etopo_depth_m": rng.uniform(80.0, 2500.0, n),
            "seafloor_slope_deg": rng.uniform(0.05, 1.2, n),
            "dist_to_coast_km": rng.uniform(15.0, 180.0, n),
            "active_cyclone_wind_ms": np.zeros(n),
            "phys_s2_dx_m": rng.normal(8000.0, 2000.0, n),
            "phys_s2_dy_m": rng.normal(4000.0, 2000.0, n),
            "true_dx_m": rng.normal(11000.0, 2000.0, n),
            "true_dy_m": rng.normal(3000.0, 2000.0, n),
            "partition": ["train"] * 72 + ["test"] * 18,
        }
    )
    gbdt_corr = DriftResidualCorrector(backend="gbdt", max_correction_m_s=0.25).fit(gdp, n_splits=3)
    gbdt_json_path = tmp_path / "gbdt_residual.json"
    gbdt_corr.save(gbdt_json_path)
    parsed_json = json.loads(gbdt_json_path.read_text(encoding="utf-8"))
    assert parsed_json["backend"] == "gbdt"
    gbdt_loaded = DriftResidualCorrector.load(gbdt_json_path)
    assert gbdt_corr.predict_velocity_correction(23.5, -80.0, 8, 0.2, 0.1) == pytest.approx(
        gbdt_loaded.predict_velocity_correction(23.5, -80.0, 8, 0.2, 0.1), abs=1e-10
    )

    # 5. Substring-safe nationality canonicalization ("Russian" / "Australian" != "United States")
    assert canonicalize_nationality("Russian bark") == "Russia"
    assert canonicalize_nationality("Australian") == "Australia"
    assert canonicalize_nationality("Cyprus") == "Cyprus"
    assert canonicalize_nationality("U.S. Merchant") == "United States"
    assert canonicalize_nationality("US") == "United States"

    # 6. Idempotent gazetteer backfill
    records = [
        {"vessel_name": "Precise Wreck", "wreck_lat": 24.53, "wreck_lon": -82.25},
        {"vessel_name": "Gazetteer Wreck", "wreck_lat": None, "wreck_lon": None, "lkp_description": "Dry Tortugas"},
    ]
    c1 = apply_gazetteer_backfill(records)
    c2 = apply_gazetteer_backfill(records)
    assert c1 == c2
    assert records[1]["has_precise_wreck_coords"] is False
    assert records[1]["epistemic_tier"] in (2, 3)
