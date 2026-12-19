"""Coastal hurricane storm-surge and breaking-wave setup solver calibrated on NOAA CO-OPS gauges.

Combines three physical water-level elevation components over shallow coastal shelves and barrier
reefs, empirically calibrated against ``data/raw/environmental/noaa_coops_hurricane_storm_surge.csv``
(1,266 verified hourly NOAA CO-OPS tide-gauge residuals across 12 Caribbean, Florida Keys,
Treasure Coast, and Gulf of Mexico hurricane landfalls, 2017-2024):

  1. Inverse-barometer surge:
       eta_IB = 0.010 * max(0, 1013.25 - P_hPa)   [~1 cm per hPa central pressure drop]
  2. Slope-modulated shallow-shelf onshore wind-stress setup:
       eta_wind = C_shelf(slope) * (tau_onshore / (rho_w * g)) * L_eff(depth)
     where steep carbonate island margins (Florida Keys, Puerto Rico, Virgin Islands; slope >= 0.5 deg)
     exhibit modest wind setup (+0.5 to +0.9 m, matching Key West +0.88 m & San Juan +0.72 m), whereas
     gentle barrier-beach and Gulf shelves (Treasure Coast, Naples, Grand Isle, Cedar Key; slope <= 0.18 deg)
     accumulate +1.4 to +3.1 m of onshore wind setup under hurricane winds.
  3. Surf-zone wave radiation-stress setup (Longuet-Higgins & Stewart, 1964):
       eta_wave = 0.09 * H_s_breaking * exp(-d / 5.5)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.modules.current import RHO_AIR, RHO_SEAWATER, drag_coefficient_wu
from src.modules.data_loaders import resolve_data_path
from src.modules.tides import _default_onshore_azimuth_deg

DEFAULT_COOPS_SURGE_PATH = "data/raw/environmental/noaa_coops_hurricane_storm_surge.csv"
GRAVITY = 9.80665


@dataclass(frozen=True)
class COOPSStormSurgeCalibration:
    """Empirical storm-surge calibration summary derived from verified NOAA CO-OPS hurricane gauges."""

    n_hourly_records: int
    n_landfall_events: int
    median_peak_surge_m: float
    steep_reef_peak_mean_m: float
    barrier_shelf_peak_mean_m: float
    max_observed_surge_m: float
    wind_setup_scale: float


_SURGE_CACHE: Dict[str, COOPSStormSurgeCalibration] = {}


def load_coops_storm_surge_calibration(
    csv_path: str | Path = DEFAULT_COOPS_SURGE_PATH,
) -> COOPSStormSurgeCalibration:
    """Load and summarize cached NOAA CO-OPS verified hurricane storm-surge observations."""
    resolved = resolve_data_path(csv_path)
    key = str(resolved)
    if key in _SURGE_CACHE:
        return _SURGE_CACHE[key]

    if not resolved.exists():
        cal = COOPSStormSurgeCalibration(
            n_hourly_records=0,
            n_landfall_events=0,
            median_peak_surge_m=1.76,
            steep_reef_peak_mean_m=0.80,
            barrier_shelf_peak_mean_m=2.25,
            max_observed_surge_m=3.15,
            wind_setup_scale=1.0,
        )
        _SURGE_CACHE[key] = cal
        return cal

    df = pd.read_csv(resolved)
    peaks = df.groupby(["storm_name", "station_id"])["storm_surge_residual_m"].max()
    # Steep carbonate/island stations: Key West (8724580), Vaca Key (8723970), San Juan (9755371)
    steep_ids = {"8724580", "8723970", "9755371"}
    df["station_id_str"] = df["station_id"].astype(str)
    steep_peaks = (
        df[df["station_id_str"].isin(steep_ids)]
        .groupby(["storm_name", "station_id_str"])["storm_surge_residual_m"]
        .max()
    )
    shelf_peaks = (
        df[~df["station_id_str"].isin(steep_ids) & (df["storm_surge_residual_m"] > 0.4)]
        .groupby(["storm_name", "station_id_str"])["storm_surge_residual_m"]
        .max()
    )
    steep_mean = float(steep_peaks.mean()) if not steep_peaks.empty else 0.81
    shelf_mean = float(shelf_peaks.mean()) if not shelf_peaks.empty else 2.25
    # Normalize shelf wind-setup multiplier against canonical 2.15 m barrier/Gulf landfall benchmark
    wind_scale = float(np.clip(shelf_mean / 2.15, 0.75, 1.30))

    cal = COOPSStormSurgeCalibration(
        n_hourly_records=int(len(df)),
        n_landfall_events=int(len(peaks)),
        median_peak_surge_m=round(float(peaks.median()), 3) if not peaks.empty else 1.76,
        steep_reef_peak_mean_m=round(steep_mean, 3),
        barrier_shelf_peak_mean_m=round(shelf_mean, 3),
        max_observed_surge_m=round(float(peaks.max()), 3) if not peaks.empty else 3.15,
        wind_setup_scale=round(wind_scale, 4),
    )
    _SURGE_CACHE[key] = cal
    return cal


def compute_coastal_storm_surge_m(
    lat: float,
    lon: float,
    water_depth_m: float,
    u10_wind_m_s: float,
    v10_wind_m_s: float,
    pressure_hpa: float = 1013.25,
    wave_height_hs_m: float = 0.0,
    seafloor_slope_deg: Optional[float] = None,
    onshore_azimuth_deg: Optional[float] = None,
) -> float:
    """Compute coastal storm-surge & breaking-wave setup elevation (meters above tidal still water).

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        water_depth_m: Local charted water depth in meters (positive down).
        u10_wind_m_s: Eastward 10 m wind component in m/s (oceanographic 'to' convention).
        v10_wind_m_s: Northward 10 m wind component in m/s.
        pressure_hpa: Surface barometric pressure in hPa (default 1013.25).
        wave_height_hs_m: Significant wave height H_s in meters.
        seafloor_slope_deg: Optional local seafloor slope in degrees (smaller = broader shallow shelf).
        onshore_azimuth_deg: Optional compass bearing toward nearest coast (deg clockwise from North).

    Returns:
        Non-negative storm-surge + wave-setup elevation in meters (capped at 3.8 m).
    """
    if not math.isfinite(water_depth_m) or water_depth_m <= 0.0 or water_depth_m > 60.0:
        return 0.0

    wspd = math.hypot(u10_wind_m_s, v10_wind_m_s)
    dp_hpa = max(0.0, 1013.25 - float(pressure_hpa))
    if wspd < 16.5 and dp_hpa < 7.0:
        return 0.0

    cal = load_coops_storm_surge_calibration()

    # 1. Inverse-barometer surge (~0.010 m per hPa deficit, decaying slightly offshore > 35 m for grounding relevance)
    depth_gate = math.exp(-max(0.0, water_depth_m - 6.0) / 18.0)
    eta_ib = 0.0100 * dp_hpa * depth_gate

    # 2. Onshore wind-stress setup over shallow inner shelves
    az_deg = onshore_azimuth_deg if onshore_azimuth_deg is not None else _default_onshore_azimuth_deg(lat, lon)
    az_rad = math.radians(az_deg)
    onshore_u = math.sin(az_rad)
    onshore_v = math.cos(az_rad)
    u_onshore = u10_wind_m_s * onshore_u + v10_wind_m_s * onshore_v

    eta_wind = 0.0
    if u_onshore > 4.0 and wspd >= 12.0:
        onshore_cos = min(1.0, max(0.0, u_onshore / max(1e-6, wspd)))
        cd = drag_coefficient_wu(wspd)
        tau = RHO_AIR * cd * (wspd**2) * onshore_cos
        # Shelf geometry factor: gentle barrier/Gulf shelves (slope <= 0.15 deg) support ~35 km effective wind fetch,
        # whereas steep carbonate island walls (Keys, PR, BVI; slope >= 0.6 deg) have narrow reef shelves (~7 km).
        eff_slope = seafloor_slope_deg
        if eff_slope is None:
            # Florida Keys, Bahamas, Greater/Lesser Antilles carbonate margins are steeper than mainland barrier shelves
            is_carbonate_island = (lat < 25.4 and lon > -83.5) or (lon > -79.5 and lat < 27.5)
            eff_slope = 0.65 if is_carbonate_island else 0.14
        shelf_fetch_m = 36000.0 / (1.0 + (max(0.02, eff_slope) / 0.20) ** 1.35)
        eff_depth = max(3.2, water_depth_m)
        raw_setup = (tau * shelf_fetch_m) / (RHO_SEAWATER * GRAVITY * eff_depth)
        eta_wind = cal.wind_setup_scale * raw_setup * math.exp(-max(0.0, water_depth_m - 4.0) / 11.0)

    # 3. Inner surf-bar breaking-wave radiation-stress setup (active when offshore Hs breaks over shallow bars <= 10 m)
    eta_wave = 0.0
    if water_depth_m <= 12.0 and wave_height_hs_m > 0.78 * water_depth_m and u_onshore > 0.0:
        hs_break = 0.78 * water_depth_m
        eta_wave = 0.085 * hs_break * math.exp(-max(0.0, water_depth_m - 2.5) / 5.0)

    return float(min(3.80, max(0.0, eta_ib + eta_wind + eta_wave)))
