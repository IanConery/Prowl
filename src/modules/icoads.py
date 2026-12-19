"""NOAA ICOADS (International Comprehensive Ocean-Atmosphere Data Set) pre-1940 shipboard observations.

Provides fast local lookup over digitized 1800–1939 Caribbean, Gulf of Mexico, and Western Atlantic
ship-logbook wind vectors (``uwnd``, ``vwnd``), scalar wind speeds (``wspd``), and sea-level barometric
pressures (``slp``) cached from NOAA CoastWatch ERDDAP (``esrlIcoads2ge_LonPM180``).

Bridges two historical forcing gaps:
  1. ``1800–1835``: Direct in-situ shipboard logbook wind & pressure observations prior to NOAA 20CRv3.
  2. ``1836–1939``: Instant local shipboard wind & barometric pressure observations complementing or
     backing up remote 20CRv3 OPeNDAP queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.modules.data_loaders import resolve_data_path

DEFAULT_ICOADS_NPZ_PATH = "data/raw/environmental/icoads_caribbean_1800_1939.npz"
DEFAULT_CLIWOC_CSV_PATH = "data/raw/environmental/cliwoc21_caribbean_logbooks_1662_1855.csv"


@dataclass(frozen=True)
class ICOADSShipboardObservation:
    """Spatially interpolated historical shipboard logbook observation from NOAA ICOADS."""

    source: str
    year: int
    month: int
    lat: float
    lon: float
    u10_wind_m_s: float
    v10_wind_m_s: float
    scalar_wind_speed_m_s: float
    pressure_hpa: float
    contributing_cells: int


class ICOADSShipboardGrid:
    """In-memory NaN-aware interpolator over cached 1800–1939 NOAA ICOADS 2-degree monthly ship logs."""

    def __init__(
        self,
        years: np.ndarray,
        months: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        uwnd: np.ndarray,
        vwnd: np.ndarray,
        wspd: np.ndarray,
        slp: np.ndarray,
    ) -> None:
        self.years = np.asarray(years, dtype=np.int32)
        self.months = np.asarray(months, dtype=np.int32)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        self.uwnd = np.asarray(uwnd, dtype=np.float32)
        self.vwnd = np.asarray(vwnd, dtype=np.float32)
        self.wspd = np.asarray(wspd, dtype=np.float32)
        self.slp = np.asarray(slp, dtype=np.float32)

        self._ym_to_idx = {
            (int(y), int(m)): idx
            for idx, (y, m) in enumerate(zip(self.years, self.months, strict=True))
        }

    @classmethod
    def from_npz(cls, path: str | Path = DEFAULT_ICOADS_NPZ_PATH) -> Optional["ICOADSShipboardGrid"]:
        resolved = resolve_data_path(path)
        if not resolved.exists():
            return None
        data = np.load(resolved, allow_pickle=False)
        return cls(
            years=data["years"],
            months=data["months"],
            lats=data["lats"],
            lons=data["lons"],
            uwnd=data["uwnd"],
            vwnd=data["vwnd"],
            wspd=data["wspd"],
            slp=data["slp"],
        )

    def _sample_slice_idw(
        self,
        t_idx: int,
        lat: float,
        lon: float,
        max_radius_deg: float = 4.2,
    ) -> Optional[Tuple[float, float, float, float, int]]:
        """Inverse-distance interpolate valid shipboard cells within ``max_radius_deg`` at ``t_idx``."""
        u_slice = self.uwnd[t_idx]
        v_slice = self.vwnd[t_idx]
        w_slice = self.wspd[t_idx]
        p_slice = self.slp[t_idx]

        dlat = np.abs(self.lats - lat)
        dlon = np.abs(self.lons - lon)
        lat_idx = np.where(dlat <= max_radius_deg)[0]
        lon_idx = np.where(dlon <= max_radius_deg)[0]
        if len(lat_idx) == 0 or len(lon_idx) == 0:
            return None

        weights = []
        us, vs, ws, ps = [], [], [], []
        for i in lat_idx:
            for j in lon_idx:
                ui = float(u_slice[i, j])
                vi = float(v_slice[i, j])
                if not (math.isfinite(ui) and math.isfinite(vi)):
                    continue
                dist_deg = math.hypot(float(self.lats[i] - lat), float(self.lons[j] - lon) * math.cos(math.radians(lat)))
                if dist_deg > max_radius_deg:
                    continue
                w = 1.0 / max(0.15, dist_deg) ** 2
                weights.append(w)
                us.append(ui)
                vs.append(vi)
                wi = float(w_slice[i, j])
                ws.append(wi if math.isfinite(wi) and wi > 0 else math.hypot(ui, vi))
                pi = float(p_slice[i, j])
                if math.isfinite(pi) and 940.0 <= pi <= 1050.0:
                    ps.append((w, pi))

        if not weights:
            return None

        w_sum = sum(weights)
        u_val = sum(w * u for w, u in zip(weights, us, strict=False)) / w_sum
        v_val = sum(w * v for w, v in zip(weights, vs, strict=False)) / w_sum
        wspd_val = max(math.hypot(u_val, v_val), sum(w * s for w, s in zip(weights, ws, strict=False)) / w_sum)
        if ps:
            pw_sum = sum(pw for pw, _ in ps)
            p_val = sum(pw * pv for pw, pv in ps) / pw_sum
        else:
            p_val = 1013.25
        return u_val, v_val, wspd_val, p_val, len(weights)

    def query(
        self,
        lat: float,
        lon: float,
        year: int,
        month: int,
    ) -> Optional[ICOADSShipboardObservation]:
        """Query exact year-month shipboard logbooks (CLIWOC 1662-1855 + NOAA ICOADS 1800-1939)."""
        if not (1500 <= int(year) <= 1939 and 1 <= int(month) <= 12):
            return None
        if not (float(self.lats.min()) - 2.0 <= lat <= float(self.lats.max()) + 2.0):
            return None
        if not (float(self.lons.min()) - 2.0 <= lon <= float(self.lons.max()) + 2.0):
            return None

        # Pre-1805 colonial era: prefer direct CLIWOC 2.1 Spanish/British/Dutch/French ship logbooks when nearby
        if int(year) < 1805:
            cliwoc_obs = query_cliwoc_shipboard_archive(lat=lat, lon=lon, year=int(year), month=int(month))
            if cliwoc_obs is not None:
                return cliwoc_obs
            if int(year) < 1780:
                return None

        exact_idx = self._ym_to_idx.get((int(year), int(month)))
        if exact_idx is not None:
            hit = self._sample_slice_idw(exact_idx, lat, lon, max_radius_deg=4.2)
            if hit is not None:
                u, v, ws, p, n_cells = hit
                return ICOADSShipboardObservation(
                    source=f"noaa_icoads_shipboard:{int(year):04d}-{int(month):02d}",
                    year=int(year),
                    month=int(month),
                    lat=round(lat, 4),
                    lon=round(lon, 4),
                    u10_wind_m_s=round(u, 3),
                    v10_wind_m_s=round(v, 3),
                    scalar_wind_speed_m_s=round(ws, 3),
                    pressure_hpa=round(p, 2),
                    contributing_cells=n_cells,
                )

        # Sparse early-1800s shipping lane fallback: composite +/- 8 years within 8.5 deg for same month
        ref_y = max(int(self.years.min()), min(int(self.years.max()), int(year)))
        nearby_vals = []
        for dy in range(-8, 9):
            idx = self._ym_to_idx.get((ref_y + dy, int(month)))
            if idx is None:
                continue
            hit = self._sample_slice_idw(idx, lat, lon, max_radius_deg=8.5)
            if hit is not None:
                nearby_vals.append(hit)

        # If early-century sub-basin cell was still unsailed, composite 1800-1869 pre-steam logs for same month
        if not nearby_vals:
            for y_hist in range(int(self.years.min()), min(1870, int(self.years.max()) + 1)):
                idx = self._ym_to_idx.get((y_hist, int(month)))
                if idx is None:
                    continue
                hit = self._sample_slice_idw(idx, lat, lon, max_radius_deg=10.0)
                if hit is not None:
                    nearby_vals.append(hit)

        if not nearby_vals:
            return None

        u_m = float(np.mean([h[0] for h in nearby_vals]))
        v_m = float(np.mean([h[1] for h in nearby_vals]))
        ws_m = max(math.hypot(u_m, v_m), float(np.mean([h[2] for h in nearby_vals])))
        p_m = float(np.mean([h[3] for h in nearby_vals]))
        n_tot = int(sum(h[4] for h in nearby_vals))
        return ICOADSShipboardObservation(
            source=f"noaa_icoads_decadal:{ref_y:04d}_m{int(month):02d}",
            year=int(year),
            month=int(month),
            lat=round(lat, 4),
            lon=round(lon, 4),
            u10_wind_m_s=round(u_m, 3),
            v10_wind_m_s=round(v_m, 3),
            scalar_wind_speed_m_s=round(ws_m, 3),
            pressure_hpa=round(p_m, 2),
            contributing_cells=n_tot,
        )


@lru_cache(maxsize=2)
def _load_cliwoc_dataframe(csv_path: str | Path = DEFAULT_CLIWOC_CSV_PATH) -> Optional[pd.DataFrame]:
    resolved = resolve_data_path(csv_path)
    if not resolved.exists():
        return None
    df = pd.read_csv(resolved)
    df = df.dropna(subset=["year", "month", "lat", "lon", "u10_m_s", "v10_m_s"]).copy()
    return df if not df.empty else None


def query_cliwoc_shipboard_archive(
    lat: float,
    lon: float,
    year: int,
    month: int,
    max_radius_deg: float = 5.5,
) -> Optional[ICOADSShipboardObservation]:
    """Query CLIWOC 2.1 (1750-1855) colonial naval logbook winds & barometric pressures."""
    df = _load_cliwoc_dataframe()
    if df is None or not (1 <= int(month) <= 12):
        return None

    cos_la = max(0.1, math.cos(math.radians(lat)))
    m_df = df[df["month"] == int(month)]
    if m_df.empty:
        return None

    # 1. Exact +/- 6 year window around loss year (when within CLIWOC 1750-1855 span)
    for half_yr, tag in ((6, "cliwoc21_decadal"), (120, "cliwoc21_colonial_clim")):
        sub = m_df[(m_df["year"] >= int(year) - half_yr) & (m_df["year"] <= int(year) + half_yr)]
        if sub.empty and tag == "cliwoc21_decadal":
            continue
        if sub.empty:
            sub = m_df
        d_deg = np.hypot(sub["lat"].to_numpy() - lat, (sub["lon"].to_numpy() - lon) * cos_la)
        keep = d_deg <= max_radius_deg
        if int(np.sum(keep)) < 3:
            continue
        sub_k = sub.iloc[np.where(keep)[0]]
        d_k = d_deg[keep]
        w = 1.0 / np.maximum(0.20, d_k) ** 2
        w_sum = float(np.sum(w))
        u_m = float(np.sum(w * sub_k["u10_m_s"].to_numpy()) / w_sum)
        v_m = float(np.sum(w * sub_k["v10_m_s"].to_numpy()) / w_sum)
        ws_m = max(math.hypot(u_m, v_m), float(np.sum(w * sub_k["wind_speed_m_s"].to_numpy()) / w_sum))
        slp_valid = sub_k["slp_hpa"].notna().to_numpy()
        if np.any(slp_valid):
            w_p = w[slp_valid]
            p_m = float(np.sum(w_p * sub_k["slp_hpa"].to_numpy()[slp_valid]) / float(np.sum(w_p)))
        else:
            p_m = 1013.25
        return ICOADSShipboardObservation(
            source=f"{tag}:{int(year):04d}_m{int(month):02d}",
            year=int(year),
            month=int(month),
            lat=round(lat, 4),
            lon=round(lon, 4),
            u10_wind_m_s=round(u_m, 3),
            v10_wind_m_s=round(v_m, 3),
            scalar_wind_speed_m_s=round(ws_m, 3),
            pressure_hpa=round(p_m, 2),
            contributing_cells=int(len(sub_k)),
        )
    return None


@lru_cache(maxsize=2)
def load_icoads_shipboard_grid(
    path: str | Path = DEFAULT_ICOADS_NPZ_PATH,
) -> Optional[ICOADSShipboardGrid]:
    """Load and cache the 1800–1939 NOAA ICOADS (+ 1750–1855 CLIWOC 2.1) shipboard grid if present on disk."""
    return ICOADSShipboardGrid.from_npz(path)
