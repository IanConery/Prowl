"""Leak-free sub-grid sounded-depth bathymetry residual grid for coarse non-U.S. coastal shelves.

Trains the spatial-block validated Polynomial Ridge + in-fold PCA/k-means bathymetry residual
pipeline (`r = log1p(d_sounded) - log1p(d_ETOPO1)`) on `multi_source_shipwrecks.csv` training
wrecks (strictly excluding all 10 historical benchmarks and 13 blind holdouts within 10 km),
and precomputes a compact O(1) bilinear lookup grid (`data/processed/bathymetry_residual_grid.npz`)
applied by `CompositeBathymetricGrid` only where high-resolution ~10 m CUDEM / ~90 m CRM lidar
and sonar tiles are absent.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.models.hybrid_pipeline import RegimeClusterFeatureAdder
from src.modules.data_loaders import (
    DEFAULT_ETOPO_PATH,
    DEFAULT_IBTRACS_PATH,
    batch_sample_bathymetry_features,
    batch_summarize_cyclone_exposure,
    build_bathymetry_coast_trees,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
    resolve_data_path,
)
from src.modules.multi_source import classify_caribbean_subbasin, in_caribbean_box
from src.utils.geo import haversine_distance_m

DEFAULT_BATHY_RESIDUAL_GRID_PATH = "data/processed/bathymetry_residual_grid.npz"
DEFAULT_MULTI_SOURCE_WRECKS_PATH = "data/processed/multi_source_shipwrecks.csv"
DEFAULT_PAIRED_WRECKS_JSON = "data/paired_found_wrecks.json"


@dataclass(frozen=True)
class SubgridBathymetryResidualGrid:
    """Fast O(1) bilinear lookup of sub-grid log1p shoaling residuals for coarse non-U.S. DEM pixels."""

    lats: np.ndarray
    lons: np.ndarray
    resid_log1p: np.ndarray  # shape (len(lats), len(lons)), negative where reefs/bars are shallower than ETOPO
    train_wrecks_n: int = 0

    def sample_residual_log1p(self, lat: float, lon: float) -> float:
        """Bilinearly interpolate predicted log1p shoaling residual `log1p(d_sounded) - log1p(d_etopo)`."""
        if lat < self.lats[0] or lat > self.lats[-1] or lon < self.lons[0] or lon > self.lons[-1]:
            return 0.0
        n_lat = len(self.lats)
        n_lon = len(self.lons)
        dlat = (self.lats[-1] - self.lats[0]) / max(1, n_lat - 1)
        dlon = (self.lons[-1] - self.lons[0]) / max(1, n_lon - 1)
        fi = (lat - self.lats[0]) / dlat
        fj = (lon - self.lons[0]) / dlon
        i0 = min(max(0, int(fi)), n_lat - 2)
        j0 = min(max(0, int(fj)), n_lon - 2)
        wi = fi - i0
        wj = fj - j0
        m = self.resid_log1p
        v00 = float(m[i0, j0])
        v01 = float(m[i0, j0 + 1])
        v10 = float(m[i0 + 1, j0])
        v11 = float(m[i0 + 1, j0 + 1])
        return (1.0 - wi) * ((1.0 - wj) * v00 + wj * v01) + wi * ((1.0 - wj) * v10 + wj * v11)

    def adjust_coarse_depth_m(
        self,
        lat: float,
        lon: float,
        coarse_depth_m: float,
        coarse_weight: float = 1.0,
    ) -> float:
        """Apply conservative sub-grid reef/bar shoaling correction to a coarse (>250 m) shelf pixel.

        Only shoals (never artificially deepens uncharted hazards) within shallow coastal shelves
        (`0.5 m < coarse_depth_m <= 60.0 m`), tapering smoothly to zero by 60 m water depth.
        """
        if coarse_depth_m <= 0.5 or coarse_depth_m >= 60.0 or coarse_weight <= 0.0:
            return coarse_depth_m
        r_log = self.sample_residual_log1p(lat, lon)
        if r_log >= -0.02:
            return coarse_depth_m
        # Conservative shoaling clamp: cap maximum sub-grid reduction to -0.65 log1p (~45% depth reduction)
        clamped_r = max(-0.65, min(0.0, r_log))
        shelf_taper = 1.0 if coarse_depth_m <= 32.0 else max(0.0, (60.0 - coarse_depth_m) / 28.0)
        eff_r = clamped_r * shelf_taper * min(1.0, max(0.0, coarse_weight))
        adj = float(np.expm1(max(0.35, np.log1p(coarse_depth_m) + eff_r)))
        return min(coarse_depth_m, max(0.5, adj))


def _load_withheld_sites(paired_json: str | Path = DEFAULT_PAIRED_WRECKS_JSON) -> List[Tuple[float, float]]:
    path = resolve_data_path(paired_json)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", payload) if isinstance(payload, dict) else payload
    sites: List[Tuple[float, float]] = []
    for r in rows:
        if str(r.get("benchmark_role", "")) in ("curated_benchmark", "blind_holdout"):
            sites.append((float(r["resting_lat"]), float(r["resting_lon"])))
            sites.append((float(r["anchor_lat"]), float(r["anchor_lon"])))
    return sites


def train_and_save_bathymetry_residual_grid(
    wrecks_csv: str | Path = DEFAULT_MULTI_SOURCE_WRECKS_PATH,
    etopo_nc: str | Path = DEFAULT_ETOPO_PATH,
    ibtracs_csv: str | Path = DEFAULT_IBTRACS_PATH,
    paired_json: str | Path = DEFAULT_PAIRED_WRECKS_JSON,
    out_path: str | Path = DEFAULT_BATHY_RESIDUAL_GRID_PATH,
    grid_step_deg: float = 0.05,
    exclusion_radius_m: float = 10000.0,
) -> Tuple[SubgridBathymetryResidualGrid, Dict[str, float]]:
    """Fit leak-free Poly-Ridge sounded-depth residual model and export O(1) coastal shelf lookup grid."""
    ms_df = pd.read_csv(resolve_data_path(wrecks_csv))
    snd = ms_df[ms_df["reported_depth_m"].notna() & (ms_df["partition"] == "train")].copy().reset_index(drop=True)

    # Exclude any training wreck within 10 km of all 10 historical benchmarks and 13 blind holdouts
    excl_sites = _load_withheld_sites(paired_json)
    if excl_sites:
        keep_mask = []
        for row in snd.itertuples(index=False):
            la_r, lo_r = float(row.wreck_lat), float(row.wreck_lon)
            near_bench = any(
                haversine_distance_m(la_r, lo_r, ela, elo) <= exclusion_radius_m for ela, elo in excl_sites
            )
            keep_mask.append(not near_bench)
        snd = snd[np.asarray(keep_mask, dtype=bool)].reset_index(drop=True)

    snd["y_log"] = np.log1p(np.clip(snd["reported_depth_m"].astype(float), 0.0, None))
    snd["etopo_log"] = np.log1p(np.clip(snd["etopo_depth_m"].astype(float), 0.0, None))
    snd["log_slope"] = np.log1p(np.clip(snd["seafloor_slope_deg"].astype(float), 0.0, None))
    snd["log_coast_km"] = np.log1p(np.clip(snd["dist_to_coast_km"].astype(float), 0.0, None))
    snd["resid_log"] = snd["y_log"] - snd["etopo_log"]

    num_cols = ["etopo_log", "log_slope", "log_coast_km", "ibtracs_annual_storm_rate", "ibtracs_site_max_wind_ms"]
    cat_cols = ["region_subbasin"]

    pipe = Pipeline([
        (
            "prep",
            ColumnTransformer([
                (
                    "num",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("regm", RegimeClusterFeatureAdder(n_clusters=5, n_pca=3, random_state=42)),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ]),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    cat_cols,
                ),
            ]),
        ),
        ("reg", Ridge(alpha=50.0)),
    ])
    pipe.fit(snd[num_cols + cat_cols], snd["resid_log"].to_numpy(dtype=np.float64))

    # Build 0.05-deg coastal shelf grid across study basin (9..35N, -98..-55W)
    lats = np.round(np.arange(9.0, 35.0 + 1e-6, grid_step_deg), 4)
    lons = np.round(np.arange(-98.0, -55.0 + 1e-6, grid_step_deg), 4)
    resid_mat = np.zeros((len(lats), len(lons)), dtype=np.float32)

    bathy_grid = load_etopo_bathymetry(resolve_data_path(etopo_nc))
    coast_trees = build_bathymetry_coast_trees(bathy_grid)
    tracks_df = load_ibtracs_tracks(resolve_data_path(ibtracs_csv))

    LON_G, LAT_G = np.meshgrid(lons, lats)
    flat_lats = LAT_G.ravel().tolist()
    flat_lons = LON_G.ravel().tolist()
    b_feats = batch_sample_bathymetry_features(bathy_grid, flat_lats, flat_lons, coast_trees=coast_trees)

    # Evaluate ML residual strictly on shallow/shelf marine cells (0 < etopo_depth <= 80 m and coast <= 30 km)
    active_idx: List[int] = []
    for k, (la_k, lo_k, bf) in enumerate(zip(flat_lats, flat_lons, b_feats, strict=True)):
        if (
            in_caribbean_box(la_k, lo_k)
            and 0.0 < bf["etopo_depth_m"] <= 80.0
            and bf["dist_to_coast_km"] <= 30.0
        ):
            active_idx.append(k)

    if active_idx:
        act_lats = [flat_lats[k] for k in active_idx]
        act_lons = [flat_lons[k] for k in active_idx]
        s_feats = batch_summarize_cyclone_exposure(tracks_df, act_lats, act_lons, [None] * len(active_idx))
        rows = []
        for k_pos, flat_k in enumerate(active_idx):
            bf = b_feats[flat_k]
            sf = s_feats[k_pos]
            rows.append({
                "etopo_log": math.log1p(max(0.0, float(bf["etopo_depth_m"]))),
                "log_slope": math.log1p(max(0.0, float(bf["seafloor_slope_deg"]))),
                "log_coast_km": math.log1p(max(0.0, float(bf["dist_to_coast_km"]))),
                "ibtracs_annual_storm_rate": float(sf["ibtracs_annual_storm_rate"]),
                "ibtracs_site_max_wind_ms": float(sf["ibtracs_site_max_wind_ms"]),
                "region_subbasin": classify_caribbean_subbasin(act_lats[k_pos], act_lons[k_pos]),
            })
        preds = pipe.predict(pd.DataFrame(rows)).astype(np.float32)
        flat_out = resid_mat.ravel()
        for k_pos, flat_k in enumerate(active_idx):
            flat_out[flat_k] = float(np.clip(preds[k_pos], -1.0, 1.0))
        resid_mat = flat_out.reshape(resid_mat.shape)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        lats=lats.astype(np.float32),
        lons=lons.astype(np.float32),
        resid_log1p=resid_mat.astype(np.float32),
        train_wrecks_n=np.array(len(snd), dtype=np.int32),
    )

    grid_obj = SubgridBathymetryResidualGrid(
        lats=lats.astype(np.float64),
        lons=lons.astype(np.float64),
        resid_log1p=resid_mat,
        train_wrecks_n=len(snd),
    )
    info = {
        "train_wrecks_n": len(snd),
        "active_shelf_cells": len(active_idx),
        "shoaling_cells_n": int(np.sum(resid_mat < -0.02)),
        "min_resid_log1p": round(float(resid_mat.min()), 4),
        "median_shoaling_log1p": round(float(np.median(resid_mat[resid_mat < -0.02])), 4) if np.any(resid_mat < -0.02) else 0.0,
    }
    return grid_obj, info


def load_bathymetry_residual_grid(
    grid_path: str | Path = DEFAULT_BATHY_RESIDUAL_GRID_PATH,
) -> Optional[SubgridBathymetryResidualGrid]:
    """Load cached `bathymetry_residual_grid.npz` if present on disk."""
    resolved = resolve_data_path(grid_path)
    if not resolved.exists():
        return None
    data = np.load(resolved, allow_pickle=False)
    return SubgridBathymetryResidualGrid(
        lats=np.asarray(data["lats"], dtype=np.float64),
        lons=np.asarray(data["lons"], dtype=np.float64),
        resid_log1p=np.asarray(data["resid_log1p"], dtype=np.float32),
        train_wrecks_n=int(data["train_wrecks_n"].item()) if "train_wrecks_n" in data else 0,
    )
