"""Unit and integration tests for leak-free sub-grid sounded-depth bathymetry residual shoaling."""

import math
import numpy as np

from src.models.bathymetry_residual import (
    DEFAULT_BATHY_RESIDUAL_GRID_PATH,
    SubgridBathymetryResidualGrid,
    load_bathymetry_residual_grid,
)
from src.modules.coastal_bathymetry import CoastalReliefTile, CompositeBathymetricGrid
from src.modules.collision import BathymetricGrid
from src.modules.data_loaders import resolve_data_path


def test_subgrid_residual_shoaling_only_and_shelf_taper():
    """Verify SubgridBathymetryResidualGrid only shoals shallow coarse pixels and tapers by 60 m."""
    lats = np.array([15.0, 16.0], dtype=np.float64)
    lons = np.array([-62.0, -61.0], dtype=np.float64)
    # Left column negative (shoaling reef), right column positive (deeper hole — must not artificially deepen)
    resid = np.array([[-0.40, 0.35], [-0.40, 0.35]], dtype=np.float32)
    grid = SubgridBathymetryResidualGrid(lats=lats, lons=lons, resid_log1p=resid, train_wrecks_n=1800)

    # Coarse 18 m pixel in shoaling zone becomes strictly shallower (> 0.5 m and < 18.0 m)
    adj_shallow = grid.adjust_coarse_depth_m(15.5, -62.0, 18.0, coarse_weight=1.0)
    assert 10.0 < adj_shallow < 18.0

    # Tapered between 32 m and 60 m, and untouched at >= 60 m
    adj_mid = grid.adjust_coarse_depth_m(15.5, -62.0, 46.0, coarse_weight=1.0)
    assert 35.0 < adj_mid < 46.0
    assert grid.adjust_coarse_depth_m(15.5, -62.0, 65.0, coarse_weight=1.0) == 65.0

    # Positive residual never artificially deepens coarse pixels
    assert grid.adjust_coarse_depth_m(15.5, -61.0, 18.0, coarse_weight=1.0) == 18.0


def test_composite_bathymetry_leaves_cudem_and_crm_tiles_untouched():
    """Verify CompositeBathymetricGrid skips residual adjustment inside ~10 m CUDEM and ~90 m CRM tiles."""
    base_lats = np.linspace(18.0, 20.0, 21)
    base_lons = np.linspace(-66.0, -64.0, 21)
    base_depths = np.full((21, 21), 20.0, dtype=np.float32)
    base = BathymetricGrid(lats=base_lats, lons=base_lons, depth_matrix_m=base_depths)

    # Fine 3-arc-second (~0.000833 deg) CRM tile covering [18.4..18.6, -65.6..-65.4] with exact 16.0 m depth
    crm_lats = np.arange(18.4, 18.6001, 0.000833)
    crm_lons = np.arange(-65.6, -65.3999, 0.000833)
    crm_depths = np.full((len(crm_lats), len(crm_lons)), 16.0, dtype=np.float32)
    crm_tile = CoastalReliefTile(
        tile_id="test_crm_3s",
        volume="usvi_test",
        lat_min=float(crm_lats[0]),
        lat_max=float(crm_lats[-1]),
        lon_min=float(crm_lons[0]),
        lon_max=float(crm_lons[-1]),
        grid=BathymetricGrid(lats=crm_lats, lons=crm_lons, depth_matrix_m=crm_depths),
    )
    assert crm_tile.resolution_tag == "noaa_crm_3s"

    # Coarse 15-arc-second (~0.004167 deg) non-US tile covering [19.2..19.6, -64.8..-64.4] with 20.0 m depth
    dem15_lats = np.arange(19.2, 19.6001, 0.004167)
    dem15_lons = np.arange(-64.8, -64.3999, 0.004167)
    dem15_depths = np.full((len(dem15_lats), len(dem15_lons)), 20.0, dtype=np.float32)
    dem15_tile = CoastalReliefTile(
        tile_id="test_non_us_15s",
        volume="non_us_test",
        lat_min=float(dem15_lats[0]),
        lat_max=float(dem15_lats[-1]),
        lon_min=float(dem15_lons[0]),
        lon_max=float(dem15_lons[-1]),
        grid=BathymetricGrid(lats=dem15_lats, lons=dem15_lons, depth_matrix_m=dem15_depths),
    )
    assert dem15_tile.resolution_tag == "noaa_dem_15s"

    resid = SubgridBathymetryResidualGrid(
        lats=np.array([18.0, 20.0], dtype=np.float64),
        lons=np.array([-66.0, -64.0], dtype=np.float64),
        resid_log1p=np.full((2, 2), -0.45, dtype=np.float32),
        train_wrecks_n=1800,
    )
    comp = CompositeBathymetricGrid(
        base_grid=base,
        coastal_tiles=(crm_tile, dem15_tile),
        reef_mask=None,
        residual_grid=resid,
    )

    # 1. Inside 3s CRM tile: exact 16.0 m sonar depth preserved untouched
    assert math.isclose(comp.sample_depth_bilinear(18.50, -65.50), 16.0, abs_tol=1e-4)

    # 2. Outside all coastal tiles (30s ETOPO base): full sub-grid shoaling applied (< 20.0 m)
    d_etopo = comp.sample_depth_bilinear(18.90, -65.00)
    assert 12.0 < d_etopo < 19.0

    # 3. Inside 15s non-US DEM tile: half-weight sub-grid shoaling applied (between d_etopo and 20.0 m)
    d_15s = comp.sample_depth_bilinear(19.40, -64.60)
    assert d_etopo < d_15s < 20.0


def test_cached_bathymetry_residual_grid_artifact_integrity():
    """Verify persisted bathymetry_residual_grid.npz loads cleanly with leak-free training count."""
    if not resolve_data_path(DEFAULT_BATHY_RESIDUAL_GRID_PATH).exists():
        return
    grid = load_bathymetry_residual_grid()
    assert grid is not None
    assert grid.train_wrecks_n >= 1500
    assert grid.resid_log1p.shape == (len(grid.lats), len(grid.lons))
    assert float(np.min(grid.resid_log1p)) < -0.2
