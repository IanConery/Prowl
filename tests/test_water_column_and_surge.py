"""Unit and integration tests for WOA23 3D stratification, Argo 1,000 m drift, IOOS gliders,
non-US Caribbean DEMs, NOAA CO-OPS storm surge, CLIWOC 2.1 logbooks, and pre-1851 paleo proxies."""

import math
import pytest

from src.models.bidirectional_search import get_cached_etopo_grid
from src.modules.coastal_bathymetry import CompositeBathymetricGrid
from src.modules.collision import evaluate_grounding_condition
from src.modules.deep_water import simulate_3d_ascent_backtrack, simulate_3d_descent
from src.modules.icoads import load_icoads_shipboard_grid, query_cliwoc_shipboard_archive
from src.modules.paleoclimate import EraSearchContext, paleo_caribbean_cyclone_activity_index
from src.modules.storm_surge import compute_coastal_storm_surge_m, load_coops_storm_surge_calibration
from src.modules.water_column import (
    evaluate_post_storm_inertial_wake,
    get_cached_argo_grid,
    get_cached_woa23_grid,
    load_hurricane_glider_calibration,
    load_inertial_wake_calibration,
)
from src.profiles.presets import MODERN_CONTAINER_2015, SPANISH_GALLEON_1620


def test_woa23_glider_stratification_and_density_profile() -> None:
    """WOA23 102-level stratification and IOOS hurricane glider calibration must provide physical density."""
    glider_cal = load_hurricane_glider_calibration()
    assert glider_cal.pycnocline_density_jump_kg_m3 >= 2.0
    assert 1020.0 <= glider_cal.mixed_layer_density_kg_m3 < glider_cal.sub_thermocline_density_kg_m3

    woa = get_cached_woa23_grid()
    if woa is None:
        pytest.skip("WOA23 stratification NetCDF not cached locally")

    assert len(woa.depths_m) == 102
    rho_0 = woa.sample_density_kg_m3(23.7, -73.9, depth_m=0.0, month=10)
    rho_500 = woa.sample_density_kg_m3(23.7, -73.9, depth_m=500.0, month=10)
    rho_4500 = woa.sample_density_kg_m3(23.7, -73.9, depth_m=4500.0, month=10)
    assert 1020.0 < rho_0 < rho_500 < rho_4500 < 1055.0

    pyc_calm, mld_calm = woa.sample_pycnocline_and_mld_m(23.7, -73.9, month=10, active_cyclone_wind_ms=0.0)
    pyc_hurr, mld_hurr = woa.sample_pycnocline_and_mld_m(23.7, -73.9, month=10, active_cyclone_wind_ms=50.0)
    assert mld_hurr > mld_calm
    assert pyc_hurr >= pyc_calm


def test_stratified_3d_descent_ascent_symmetry() -> None:
    """3D descent with WOA23 density stratification & pycnocline glide damping must remain symmetric with ascent."""
    dens_fn = lambda z: 1022.8 + 4.2 * (1.0 - math.exp(-z / 220.0)) + 0.0044 * z
    curr_fn = lambda x, y, z: (0.25 * math.exp(-z / 400.0) - 0.04, -0.15 * math.exp(-z / 300.0))

    fx, fy, t_down, _ = simulate_3d_descent(
        sps_x_m=250.0,
        sps_y_m=-400.0,
        seafloor_depth_m=2400.0,
        profile=MODERN_CONTAINER_2015,
        current_field_fn=curr_fn,
        glide_heading_deg=135.0,
        num_depth_steps=60,
        density_profile_fn=dens_fn,
        pycnocline_depth_m=75.0,
    )
    sx, sy, t_up = simulate_3d_ascent_backtrack(
        seafloor_x_m=fx,
        seafloor_y_m=fy,
        seafloor_depth_m=2400.0,
        profile=MODERN_CONTAINER_2015,
        current_field_fn=curr_fn,
        glide_heading_deg=135.0,
        num_depth_steps=60,
        density_profile_fn=dens_fn,
        pycnocline_depth_m=75.0,
    )
    assert math.isclose(t_down, t_up, rel_tol=1e-9)
    assert math.isclose(sx, 250.0, abs_tol=1.5)
    assert math.isclose(sy, -400.0, abs_tol=1.5)


def test_argo_subsurface_1000m_velocity_lookup() -> None:
    """Argo ~1,000 m subsurface drift grid must interpolate realistic sub-thermocline speeds."""
    argo = get_cached_argo_grid()
    if argo is None:
        pytest.skip("Argo subsurface CSV not cached locally")
    uv = argo.sample_velocity_1000m(31.5, -77.1)
    assert uv is not None
    spd = math.hypot(uv[0], uv[1])
    assert 0.0 <= spd < 0.35


def test_storm_surge_calibration_and_outer_bar_clearance() -> None:
    """Coastal hurricane storm surge must differentiate gentle barrier shelves from offshore winds."""
    cal = load_coops_storm_surge_calibration()
    assert cal.barrier_shelf_peak_mean_m > cal.steep_reef_peak_mean_m > 0.4

    # Onshore Category-3 hurricane wind blowing WNW (-34, +12 m/s) onto Fort Pierce barrier shelf (depth=4.8 m)
    surge_onshore = compute_coastal_storm_surge_m(
        lat=27.50,
        lon=-80.28,
        water_depth_m=4.8,
        u10_wind_m_s=-34.0,
        v10_wind_m_s=12.0,
        pressure_hpa=952.0,
        wave_height_hs_m=7.0,
        seafloor_slope_deg=0.10,
    )
    # Offshore wind of identical magnitude
    surge_offshore = compute_coastal_storm_surge_m(
        lat=27.50,
        lon=-80.28,
        water_depth_m=4.8,
        u10_wind_m_s=34.0,
        v10_wind_m_s=-12.0,
        pressure_hpa=995.0,
        wave_height_hs_m=4.0,
        seafloor_slope_deg=0.10,
    )
    assert surge_onshore >= 1.2
    assert surge_onshore > surge_offshore + 1.0

    # Without surge, a 4.8 m draft galleon in 4.9 m water + 4 m waves grounds immediately; with +2.2 m surge it clears
    grounded_no_surge, _, _ = evaluate_grounding_condition(
        water_depth_m=4.9, vessel_draft_m=SPANISH_GALLEON_1620.draft_meters, tide_height_m=0.1, wave_height_m=4.0
    )
    grounded_with_surge, _, _ = evaluate_grounding_condition(
        water_depth_m=4.9,
        vessel_draft_m=SPANISH_GALLEON_1620.draft_meters,
        tide_height_m=0.1,
        wave_height_m=4.0,
        storm_surge_m=3.2,
    )
    assert grounded_no_surge is True
    assert grounded_with_surge is False


def test_non_us_caribbean_dem_tiles_attached() -> None:
    """CompositeBathymetricGrid must resolve non-US Caribbean & Bermuda DEM tiles while preserving 10m CUDEM priority."""
    grid = get_cached_etopo_grid()
    if not isinstance(grid, CompositeBathymetricGrid):
        pytest.skip("CompositeBathymetricGrid not cached locally")

    # Non-US corridors
    bah_tile = grid.matching_tile(23.60, -73.89)  # Crooked Island Passage (SS El Faro)
    camp_tile = grid.matching_tile(20.49, -91.97)  # Campeche Bank (Juncal)
    berm_tile = grid.matching_tile(32.35, -64.78)  # Bermuda Reef Ring
    assert bah_tile is not None and "bahamas" in bah_tile.tile_id
    assert camp_tile is not None and "campeche" in camp_tile.tile_id
    assert berm_tile is not None and "bermuda" in berm_tile.tile_id

    # US 10m CUDEM priority preserved
    fp_tile = grid.matching_tile(27.51, -80.29)
    assert fp_tile is not None and fp_tile.tile_id == "cudem_urca_fort_pierce_10m"


def test_cliwoc_paleo_and_post_storm_inertial_wake() -> None:
    """CLIWOC 1750-1855 shipboard logs, Trouet 2016 paleo index, and post-storm inertial wake must evaluate cleanly."""
    obs = query_cliwoc_shipboard_archive(lat=24.2, lon=-81.5, year=1784, month=1)
    if obs is not None:
        assert obs.source.startswith("cliwoc21_")
        assert obs.contributing_cells >= 3
        icoads = load_icoads_shipboard_grid()
        if icoads is not None:
            q_1765 = icoads.query(lat=24.2, lon=-81.5, year=1765, month=7)
            assert q_1765 is not None and q_1765.source.startswith("cliwoc21_")

    idx_maunder = paleo_caribbean_cyclone_activity_index(1680)
    idx_modern = paleo_caribbean_cyclone_activity_index(2015)
    assert 0.75 <= idx_maunder <= 1.20
    assert idx_modern == 1.0
    ctx = EraSearchContext.from_year_and_location(1680, 24.5, -82.0, month=9)
    assert 0.75 <= ctx.paleo_cyclone_activity_index <= 1.20

    wake_cal = load_inertial_wake_calibration()
    assert 0.005 <= wake_cal.wake_to_wind_ratio <= 0.025
    u6, v6 = evaluate_post_storm_inertial_wake(lat=24.0, hours_since_storm_peak=6.0, peak_wind_u_m_s=-40.0, peak_wind_v_m_s=10.0)
    u14, v14 = evaluate_post_storm_inertial_wake(lat=24.0, hours_since_storm_peak=14.0, peak_wind_u_m_s=-40.0, peak_wind_v_m_s=10.0)
    u60, v60 = evaluate_post_storm_inertial_wake(lat=24.0, hours_since_storm_peak=60.0, peak_wind_u_m_s=-40.0, peak_wind_v_m_s=10.0)
    assert math.hypot(u6, v6) > math.hypot(u60, v60) > 0.0
    # Direction rotates over time (not collinear between +6h and +14h)
    cross = abs(u6 * v14 - v6 * u14)
    assert cross > 1e-4
