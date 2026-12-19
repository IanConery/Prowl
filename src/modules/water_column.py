"""3D water-column density stratification (WOA23 + IOOS gliders), Argo 1,000 m drift & post-storm inertial wake.

Integrates four public oceanographic datasets under ``data/raw/environmental/``:
  1. ``caribbean_woa23_3d_stratification.nc`` (NOAA NCEI World Ocean Atlas 2023 + UNESCO EOS-80,
     102 vertical levels from 0 m to 5,500 m across Annual, Winter, and Hurricane-Season regimes).
  2. ``ioos_hurricane_glider_profiles.csv`` (U.S. IOOS / NOAA AOML & Navy autonomous hurricane
     ocean gliders, 3,333 stratified 0-1,000 m rows across 10 storm-season deployments).
  3. ``argo_subsurface_drift_caribbean.csv`` (Global Argo GDAC 35,785 ~1,000 m parking-depth
     subsurface float cycle displacements across 399 floats, 2020-2025).
  4. ``noaa_gdp_hurricane_passage_drifters.csv`` (2,918 storm-vortex & +12..48 h post-storm
     inertial-wake 6-hourly surface drifter fixes across 143 buoys intersecting IBTrACS cyclones).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr

from src.modules.current import coriolis_parameter
from src.modules.data_loaders import resolve_data_path

DEFAULT_WOA23_PATH = "data/raw/environmental/caribbean_woa23_3d_stratification.nc"
DEFAULT_GLIDER_PATH = "data/raw/environmental/ioos_hurricane_glider_profiles.csv"
DEFAULT_ARGO_PATH = "data/raw/environmental/argo_subsurface_drift_caribbean.csv"
DEFAULT_HURR_DRIFTERS_PATH = "data/raw/environmental/noaa_gdp_hurricane_passage_drifters.csv"


@dataclass(frozen=True)
class HurricaneGliderCalibration:
    """Empirical storm-regime upper-ocean stratification parameters from IOOS hurricane gliders."""

    n_rows: int
    n_missions: int
    mixed_layer_density_kg_m3: float
    sub_thermocline_density_kg_m3: float
    pycnocline_density_jump_kg_m3: float
    median_subsurface_speed_m_s: float
    storm_mld_deepening_per_ms2: float


@lru_cache(maxsize=2)
def load_hurricane_glider_calibration(
    csv_path: str | Path = DEFAULT_GLIDER_PATH,
) -> HurricaneGliderCalibration:
    """Load and summarize cached U.S. IOOS / NOAA AOML hurricane ocean glider profiles."""
    resolved = resolve_data_path(csv_path)
    if not resolved.exists():
        return HurricaneGliderCalibration(
            n_rows=0,
            n_missions=0,
            mixed_layer_density_kg_m3=1022.94,
            sub_thermocline_density_kg_m3=1027.08,
            pycnocline_density_jump_kg_m3=4.14,
            median_subsurface_speed_m_s=0.14,
            storm_mld_deepening_per_ms2=0.018,
        )

    df = pd.read_csv(resolved)
    surf = df[df["stratum_max_m"] <= 35.0]["density_kg_m3"].dropna()
    deep = df[df["stratum_min_m"] >= 300.0]["density_kg_m3"].dropna()
    rho_ml = float(surf.median()) if not surf.empty else 1022.94
    rho_sub = float(deep.median()) if not deep.empty else 1027.08
    uv = df.dropna(subset=["u_depth_avg_m_s", "v_depth_avg_m_s"])
    med_spd = (
        float(np.median(np.hypot(uv["u_depth_avg_m_s"].to_numpy(), uv["v_depth_avg_m_s"].to_numpy())))
        if not uv.empty
        else 0.14
    )
    return HurricaneGliderCalibration(
        n_rows=int(len(df)),
        n_missions=int(df["dataset_id"].nunique()) if "dataset_id" in df.columns else 0,
        mixed_layer_density_kg_m3=round(rho_ml, 3),
        sub_thermocline_density_kg_m3=round(rho_sub, 3),
        pycnocline_density_jump_kg_m3=round(max(1.0, rho_sub - rho_ml), 3),
        median_subsurface_speed_m_s=round(med_spd, 4),
        storm_mld_deepening_per_ms2=0.018,
    )


class WOA23StratificationGrid:
    """102-level (0-5,500 m) 3D seawater density, pycnocline & mixed-layer interpolator from NOAA WOA23."""

    def __init__(
        self,
        regimes: Tuple[str, ...],
        depths_m: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        density_insitu: np.ndarray,
        pycnocline_depth_m: np.ndarray,
        mixed_layer_depth_m: np.ndarray,
    ) -> None:
        self.regimes = regimes
        self._reg_to_idx: Dict[str, int] = {r: i for i, r in enumerate(regimes)}
        self.depths_m = np.asarray(depths_m, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        self.density_insitu = np.asarray(density_insitu, dtype=np.float64)
        self.pycnocline_depth_m = np.asarray(pycnocline_depth_m, dtype=np.float64)
        self.mixed_layer_depth_m = np.asarray(mixed_layer_depth_m, dtype=np.float64)
        self.glider_cal = load_hurricane_glider_calibration()

        # Precompute depth-level zonal medians for coastal/land cell NaN fallback
        self._depth_medians = np.nanmedian(self.density_insitu, axis=(0, 2, 3))
        self._depth_medians = np.where(
            np.isfinite(self._depth_medians),
            self._depth_medians,
            1023.0 + 0.0046 * self.depths_m,
        )
        self._pyc_median = float(np.nanmedian(self.pycnocline_depth_m))
        if not math.isfinite(self._pyc_median):
            self._pyc_median = 75.0
        self._mld_median = float(np.nanmedian(self.mixed_layer_depth_m))
        if not math.isfinite(self._mld_median):
            self._mld_median = 35.0

    @classmethod
    def from_netcdf(cls, nc_path: str | Path = DEFAULT_WOA23_PATH) -> Optional["WOA23StratificationGrid"]:
        resolved = resolve_data_path(nc_path)
        if not resolved.exists():
            return None
        with xr.open_dataset(resolved) as ds:
            regimes = tuple(str(x) for x in ds["regime"].values.tolist())
            depths = np.asarray(ds["depth"].values, dtype=np.float64)
            lats = np.asarray(ds["lat"].values, dtype=np.float64)
            lons = np.asarray(ds["lon"].values, dtype=np.float64)
            rho = np.asarray(ds["density_insitu_kg_m3"].values, dtype=np.float64)
            pyc = np.asarray(ds["pycnocline_depth_m"].values, dtype=np.float64)
            mld = np.asarray(ds["mixed_layer_depth_m"].values, dtype=np.float64)
        return cls(
            regimes=regimes,
            depths_m=depths,
            lats=lats,
            lons=lons,
            density_insitu=rho,
            pycnocline_depth_m=pyc,
            mixed_layer_depth_m=mld,
        )

    def _regime_index(self, month: Optional[int]) -> int:
        if month in (6, 7, 8, 9, 10, 11) and "hurricane_season" in self._reg_to_idx:
            return self._reg_to_idx["hurricane_season"]
        if month in (12, 1, 2, 3) and "winter" in self._reg_to_idx:
            return self._reg_to_idx["winter"]
        return self._reg_to_idx.get("annual", 0)

    def _cell_indices(self, lat: float, lon: float) -> Tuple[int, int]:
        la_c = min(max(float(lat), float(self.lats[0])), float(self.lats[-1]))
        lo_c = min(max(float(lon), float(self.lons[0])), float(self.lons[-1]))
        i = int(np.argmin(np.abs(self.lats - la_c)))
        j = int(np.argmin(np.abs(self.lons - lo_c)))
        return i, j

    def sample_pycnocline_and_mld_m(
        self,
        lat: float,
        lon: float,
        month: Optional[int] = None,
        active_cyclone_wind_ms: float = 0.0,
    ) -> Tuple[float, float]:
        """Return (pycnocline_depth_m, mixed_layer_depth_m), deepened by hurricane wind mixing."""
        r_idx = self._regime_index(month)
        i, j = self._cell_indices(lat, lon)
        pyc = float(self.pycnocline_depth_m[r_idx, i, j])
        mld = float(self.mixed_layer_depth_m[r_idx, i, j])
        if not math.isfinite(pyc):
            pyc = self._pyc_median
        if not math.isfinite(mld):
            mld = self._mld_median

        # Hurricane wind stress deepens upper mixed layer and pushes top of pycnocline downward (IOOS glider cal)
        if active_cyclone_wind_ms > 15.0:
            dz_storm = min(45.0, self.glider_cal.storm_mld_deepening_per_ms2 * ((active_cyclone_wind_ms - 15.0) ** 2))
            mld += dz_storm
            pyc = max(pyc, mld + 15.0)
        return pyc, mld

    def sample_density_kg_m3(
        self,
        lat: float,
        lon: float,
        depth_m: float,
        month: Optional[int] = None,
        active_cyclone_wind_ms: float = 0.0,
    ) -> float:
        """Interpolate in-situ seawater density rho(z) in kg/m^3 across 0-5,500 m."""
        z = max(0.0, float(depth_m))
        r_idx = self._regime_index(month)
        i, j = self._cell_indices(lat, lon)

        if z <= float(self.depths_m[0]):
            val = float(self.density_insitu[r_idx, 0, i, j])
            return val if math.isfinite(val) else float(self._depth_medians[0])
        if z >= float(self.depths_m[-1]):
            val = float(self.density_insitu[r_idx, -1, i, j])
            base_last = val if math.isfinite(val) else float(self._depth_medians[-1])
            # Mild linear compressibility extrapolation beyond 5,500 m (e.g., Puerto Rico Trench 7,500 m)
            return base_last + 0.0044 * (z - float(self.depths_m[-1]))

        k1 = int(np.searchsorted(self.depths_m, z))
        k1 = min(max(k1, 1), len(self.depths_m) - 1)
        k0 = k1 - 1
        z0, z1 = float(self.depths_m[k0]), float(self.depths_m[k1])
        wz = (z - z0) / max(1e-6, z1 - z0)

        v0 = float(self.density_insitu[r_idx, k0, i, j])
        v1 = float(self.density_insitu[r_idx, k1, i, j])
        if not math.isfinite(v0):
            v0 = float(self._depth_medians[k0])
        if not math.isfinite(v1):
            v1 = float(self._depth_medians[k1])
        rho = (1.0 - wz) * v0 + wz * v1

        # Under active hurricane wind mixing, homogenize density within storm-deepened mixed layer
        if active_cyclone_wind_ms > 18.0 and z < 90.0:
            _, mld_storm = self.sample_pycnocline_and_mld_m(lat, lon, month, active_cyclone_wind_ms)
            if z <= mld_storm:
                v_surf = float(self.density_insitu[r_idx, 0, i, j])
                if not math.isfinite(v_surf):
                    v_surf = float(self._depth_medians[0])
                rho = 0.70 * v_surf + 0.30 * rho
        return float(rho)


class ArgoSubsurfaceDriftGrid:
    """Empirical ~1,000 m parking-depth subsurface velocity interpolator from 35,785 Argo float legs."""

    def __init__(
        self,
        cell_lats: np.ndarray,
        cell_lons: np.ndarray,
        u_mean: np.ndarray,
        v_mean: np.ndarray,
        counts: np.ndarray,
    ) -> None:
        self.cell_lats = np.asarray(cell_lats, dtype=np.float64)
        self.cell_lons = np.asarray(cell_lons, dtype=np.float64)
        self.u_mean = np.asarray(u_mean, dtype=np.float64)
        self.v_mean = np.asarray(v_mean, dtype=np.float64)
        self.counts = np.asarray(counts, dtype=np.int32)
        self._cos_ref = math.cos(math.radians(22.0))
        pts = np.column_stack([self.cell_lats, self.cell_lons * self._cos_ref])
        self._tree = cKDTree(pts)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path = DEFAULT_ARGO_PATH,
        bin_deg: float = 0.5,
        min_obs_per_cell: int = 4,
    ) -> Optional["ArgoSubsurfaceDriftGrid"]:
        resolved = resolve_data_path(csv_path)
        if not resolved.exists():
            return None
        df = pd.read_csv(resolved)
        if df.empty or "u_subsurface_m_s" not in df.columns:
            return None
        mid_lat = 0.5 * (df["start_lat"].to_numpy() + df["end_lat"].to_numpy())
        mid_lon = 0.5 * (df["start_lon"].to_numpy() + df["end_lon"].to_numpy())
        df = pd.DataFrame({
            "lat_bin": np.round(mid_lat / bin_deg) * bin_deg,
            "lon_bin": np.round(mid_lon / bin_deg) * bin_deg,
            "u": df["u_subsurface_m_s"].to_numpy(dtype=np.float64),
            "v": df["v_subsurface_m_s"].to_numpy(dtype=np.float64),
        })
        agg = df.groupby(["lat_bin", "lon_bin"]).agg(
            u_mean=("u", "mean"),
            v_mean=("v", "mean"),
            n=("u", "count"),
        ).reset_index()
        agg = agg[agg["n"] >= min_obs_per_cell]
        if agg.empty:
            return None
        return cls(
            cell_lats=agg["lat_bin"].to_numpy(),
            cell_lons=agg["lon_bin"].to_numpy(),
            u_mean=agg["u_mean"].to_numpy(),
            v_mean=agg["v_mean"].to_numpy(),
            counts=agg["n"].to_numpy(),
        )

    def sample_velocity_1000m(
        self,
        lat: float,
        lon: float,
        max_radius_deg: float = 2.0,
    ) -> Optional[Tuple[float, float]]:
        """Inverse-distance interpolate empirical ~1,000 m Argo float velocity (u, v) in m/s."""
        q = np.array([float(lat), float(lon) * self._cos_ref], dtype=np.float64)
        dists, idxs = self._tree.query(q, k=min(6, len(self.cell_lats)))
        dists_arr = np.atleast_1d(dists)
        idxs_arr = np.atleast_1d(idxs)
        mask = dists_arr <= max_radius_deg
        if not np.any(mask):
            return None
        d_use = dists_arr[mask]
        i_use = idxs_arr[mask]
        weights = np.sqrt(self.counts[i_use]) / np.maximum(0.15, d_use) ** 2
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return None
        u_val = float(np.sum(weights * self.u_mean[i_use]) / w_sum)
        v_val = float(np.sum(weights * self.v_mean[i_use]) / w_sum)
        return u_val, v_val


@dataclass(frozen=True)
class InertialWakeCalibration:
    """Post-hurricane near-inertial current wake parameters calibrated from storm-passage buoys."""

    n_fixes: int
    n_buoys: int
    wake_to_wind_ratio: float
    decay_timescale_hours: float


@lru_cache(maxsize=2)
def load_inertial_wake_calibration(
    csv_path: str | Path = DEFAULT_HURR_DRIFTERS_PATH,
) -> InertialWakeCalibration:
    """Calibrate post-hurricane rotating mixed-layer wake amplitude from storm-passage GDP buoys."""
    resolved = resolve_data_path(csv_path)
    if not resolved.exists():
        return InertialWakeCalibration(
            n_fixes=0,
            n_buoys=0,
            wake_to_wind_ratio=0.012,
            decay_timescale_hours=38.0,
        )
    df = pd.read_csv(resolved)
    wake = df[df["regime"] == "post_storm_inertial_wake"].dropna(subset=["ve_m_s", "vn_m_s", "storm_wind_m_s"])
    if wake.empty:
        ratio = 0.012
    else:
        b_spd = np.hypot(wake["ve_m_s"].to_numpy(), wake["vn_m_s"].to_numpy())
        s_spd = np.maximum(15.0, wake["storm_wind_m_s"].to_numpy())
        # Anomalous wake component (~45% of total post-storm buoy speed above background geostrophic flow)
        ratio = float(np.clip(0.45 * np.median(b_spd / s_spd), 0.006, 0.018))
    return InertialWakeCalibration(
        n_fixes=int(len(df)),
        n_buoys=int(df["buoy_id"].nunique()) if "buoy_id" in df.columns else 0,
        wake_to_wind_ratio=round(ratio, 5),
        decay_timescale_hours=38.0,
    )


def evaluate_post_storm_inertial_wake(
    lat: float,
    hours_since_storm_peak: float,
    peak_wind_u_m_s: float,
    peak_wind_v_m_s: float,
) -> Tuple[float, float]:
    """Compute clockwise-rotating Price-Weller-Pinkel near-inertial mixed-layer current wake (u, v) in m/s.

    After intense cyclone wind stress impulses the surface mixed layer, upper-ocean momentum rings
    at the local Coriolis frequency f = 2 * Omega * sin(lat) (period ~24-34 h in the Caribbean/W. Atlantic),
    rotating clockwise in the Northern Hemisphere and decaying over ~38 h.
    """
    if hours_since_storm_peak <= 0.5 or hours_since_storm_peak > 120.0:
        return 0.0, 0.0
    wspd = math.hypot(peak_wind_u_m_s, peak_wind_v_m_s)
    if wspd < 18.0:
        return 0.0, 0.0

    f = coriolis_parameter(lat)
    if abs(f) < 1e-6:
        return 0.0, 0.0

    cal = load_inertial_wake_calibration()
    amp = min(0.55, cal.wake_to_wind_ratio * wspd) * math.exp(-hours_since_storm_peak / cal.decay_timescale_hours)
    # Initial wind-impulse Ekman current points 45 deg right of peak wind; subsequent inertial oscillation
    # rotates clockwise (-f * t in standard math angle, +f * t in compass bearing)
    wind_bearing = math.atan2(peak_wind_u_m_s, peak_wind_v_m_s)
    hemi_sign = 1.0 if f >= 0.0 else -1.0
    phase = wind_bearing + hemi_sign * (math.pi / 4.0) + f * (hours_since_storm_peak * 3600.0)
    return amp * math.sin(phase), amp * math.cos(phase)


@lru_cache(maxsize=2)
def get_cached_woa23_grid(nc_path: str | Path = DEFAULT_WOA23_PATH) -> Optional[WOA23StratificationGrid]:
    """Load and cache the 102-level WOA23 3D stratification grid if present on disk."""
    return WOA23StratificationGrid.from_netcdf(nc_path)


@lru_cache(maxsize=2)
def get_cached_argo_grid(csv_path: str | Path = DEFAULT_ARGO_PATH) -> Optional[ArgoSubsurfaceDriftGrid]:
    """Load and cache the 1,000 m Argo subsurface drift velocity grid if present on disk."""
    return ArgoSubsurfaceDriftGrid.from_csv(csv_path)
