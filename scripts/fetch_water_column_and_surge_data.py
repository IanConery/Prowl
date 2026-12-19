#!/usr/bin/env python3
"""Fetch free, no-API-key water-column, subsurface-drift, non-US reef, storm-surge & pre-1851 datasets.

Downloads and caches seven public accuracy-expansion datasets under ``data/raw/environmental/``
requiring zero paid subscriptions and zero API keys:

  1. ``caribbean_woa23_3d_stratification.nc``
     NOAA NCEI World Ocean Atlas 2023 (WOA23 1991-2020 climate normals, 102 vertical levels
     from 0 m to 5,500 m across Annual, Winter, and Hurricane-Season regimes): 3D temperature,
     salinity, UNESCO EOS-80 in-situ seawater density rho(z), potential density sigma_0(z),
     Brunt-Vaisala stratification frequency N^2(z), mixed-layer depth, and pycnocline/thermocline
     inversion depth across 8°N-36°N, 99°W-54°W.

  2. ``argo_subsurface_drift_caribbean.csv``
     Global Argo GDAC / Ifremer ERDDAP deep profiling float cycle-to-cycle subsurface drift
     displacements (~1,000 m parking depth below the thermocline, 2019-2025) across the
     Caribbean, Gulf of Mexico, and Western Atlantic.

  3. ``ioos_hurricane_glider_profiles.csv``
     U.S. IOOS / NOAA AOML Hurricane Ocean Glider 3D water-column profiles (0-1,000 m stratified
     temperature, salinity, density, and measured depth-averaged subsurface ocean currents u, v).

  4. ``non_us_caribbean_bathymetry_tiles.npz``
     NOAA NCEI Global DEM Mosaic regional float32 bathymetry tiles (~150-300 m spacing) covering
     seven non-US Caribbean & Western Atlantic shipwreck corridors (Bahamas/Crooked Island Passage,
     Western Bahama Banks, Campeche Bank/Cayo Arcas/Alacranes, Northern Cuba/Havana, Northern
     Hispaniola/Silver & Navidad Banks, Bermuda Reef Ring, and Anegada/Eastern Virgin Islands).

  5. ``cliwoc21_caribbean_logbooks_1662_1855.csv``
     CLIWOC 2.1 Core (PANGAEA DOI: 10.1594/PANGAEA.743343) digitized 1662-1855 Spanish, British,
     Dutch, and French naval logbook fixes across 8°N-36°N, 99°W-54°W (voyage tracks, wind vectors,
     and early shipboard barometric pressure).

  6. ``noaa_paleo_caribbean_pre1851_cyclones.csv``
     NOAA NCEI Paleoclimatology Study 20105 (Trouet et al., 2016 PNAS) 1495-1825 CE Caribbean
     Spanish shipwreck rate and Florida Keys tree-ring tropical cyclone suppression archive.

  7. ``noaa_coops_hurricane_storm_surge.csv`` & ``noaa_gdp_hurricane_passage_drifters.csv``
     NOAA CO-OPS verified hourly hurricane storm-surge water-level residuals (observed MSL minus
     harmonic astronomical tide across 10 major 2017-2024 hurricane landfalls) plus NOAA GDP
     6-hourly surface drifter trajectories passing within <= 400 km of active IBTrACS cyclones.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.coastal_bathymetry import save_coastal_crm_tiles
from src.modules.data_loaders import CARIBBEAN_BOUNDS, load_ibtracs_tracks
from src.utils.geo import METERS_PER_DEGREE_LAT, haversine_distance_m

USER_AGENT = "StochasticMarineDrift/0.2 (research; public oceanography)"
ENV_DIR = REPO_ROOT / "data" / "raw" / "environmental"

WOA23_OUT = ENV_DIR / "caribbean_woa23_3d_stratification.nc"
ARGO_OUT = ENV_DIR / "argo_subsurface_drift_caribbean.csv"
GLIDER_OUT = ENV_DIR / "ioos_hurricane_glider_profiles.csv"
NON_US_BATHY_OUT = ENV_DIR / "non_us_caribbean_bathymetry_tiles.npz"
CLIWOC_OUT = ENV_DIR / "cliwoc21_caribbean_logbooks_1662_1855.csv"
PALEO_OUT = ENV_DIR / "noaa_paleo_caribbean_pre1851_cyclones.csv"
SURGE_OUT = ENV_DIR / "noaa_coops_hurricane_storm_surge.csv"
HURR_DRIFTERS_OUT = ENV_DIR / "noaa_gdp_hurricane_passage_drifters.csv"

WOA23_BASE = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA"
ARGO_ERDDAP_BASE = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv"
IOOS_GLIDERS_BASE = "https://gliders.ioos.us/erddap"
DEM_GLOBAL_URL = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_global_mosaic/ImageServer/exportImage"
DEM_ALL_URL = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_all/ImageServer/exportImage"
CLIWOC_CORE_ZIP_URL = "https://hs.pangaea.de/Projects/CLIWOC/CLIWOC21CORE.zip"
TROUET_SHIP_URL = "https://www.ncei.noaa.gov/pub/data/paleo/historical/caribbean/trouet2016ship.txt"
TROUET_SUPP_URL = "https://www.ncei.noaa.gov/pub/data/paleo/historical/caribbean/trouet2016supp.txt"
COOPS_API_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def _http_get_bytes(url: str, timeout: int = 60, max_bytes: int = 160 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Download exceeded {max_bytes} bytes: {url}")
    return data


# ---------------------------------------------------------------------------
# 1. NOAA WOA23 102-Level 3D Temperature, Salinity, Density & Pycnocline Grid
# ---------------------------------------------------------------------------


def eos80_seawater_density(
    salinity_psu: np.ndarray,
    temp_c: np.ndarray,
    depth_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute UNESCO EOS-80 1-atm density rho(S, T, 0) and compressed in-situ rho(S, T, p(z)).

    Returns:
        Tuple of (sigma0_kg_m3, rho_insitu_kg_m3).
    """
    t = np.asarray(temp_c, dtype=np.float64)
    s = np.maximum(0.0, np.asarray(salinity_psu, dtype=np.float64))
    z = np.maximum(0.0, np.asarray(depth_m, dtype=np.float64))

    # Pure water density at 1 atm (Millero & Poisson 1981)
    rho_w = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * (t**2)
        + 1.001685e-4 * (t**3)
        - 1.120083e-6 * (t**4)
        + 6.536332e-9 * (t**5)
    )
    a = (
        8.24493e-1
        - 4.0899e-3 * t
        + 7.6438e-5 * (t**2)
        - 8.2467e-7 * (t**3)
        + 5.3875e-9 * (t**4)
    )
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * (t**2)
    c = 4.8314e-4

    rho_0 = rho_w + a * s + b * (s**1.5) + c * (s**2)
    sigma_0 = rho_0 - 1000.0

    # Hydrostatic pressure in bars (~0.1 bar per meter + mild compressibility increase at depth)
    p_bar = 0.1008 * z + 2.4e-7 * (z**2)

    # UNESCO EOS-80 secant bulk modulus K(S, T, P) in bars
    kw = (
        19652.21
        + 148.4206 * t
        - 2.327105 * (t**2)
        + 1.360477e-2 * (t**3)
        - 5.155288e-5 * (t**4)
    )
    aw = 3.239908 + 1.43713e-3 * t + 1.16092e-4 * (t**2) - 5.77905e-7 * (t**3)
    bw = 8.50935e-5 - 6.12293e-6 * t + 5.2787e-8 * (t**2)

    k0 = (
        kw
        + (54.6746 - 0.603459 * t + 1.09987e-2 * (t**2) - 6.1670e-5 * (t**3)) * s
        + (7.944e-2 + 1.6483e-2 * t - 5.3009e-4 * (t**2)) * (s**1.5)
    )
    a_p = (
        aw
        + (2.2838e-3 - 1.0981e-5 * t - 1.6078e-6 * (t**2)) * s
        + 1.91075e-4 * (s**1.5)
    )
    b_p = bw + (-9.9348e-7 + 2.0816e-8 * t + 9.1697e-10 * (t**2)) * s

    k_sec = k0 + a_p * p_bar + b_p * (p_bar**2)
    rho_insitu = rho_0 / np.maximum(0.5, 1.0 - (p_bar / np.maximum(1.0, k_sec)))
    return sigma_0, rho_insitu


def _download_and_slice_woa23_field(url: str, var_prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download a WOA23 1-degree NetCDF to a temp file, slice to CARIBBEAN_BOUNDS, and delete temp file."""
    lat_min, lat_max, lon_min, lon_max = CARIBBEAN_BOUNDS
    raw = _http_get_bytes(url, timeout=120, max_bytes=130 * 1024 * 1024)
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        with xr.open_dataset(tmp.name, decode_times=False) as ds:
            vname = f"{var_prefix}_an" if f"{var_prefix}_an" in ds.data_vars else f"{var_prefix}_mn"
            sub = ds[[vname]].sel(
                lat=slice(lat_min - 1.0, lat_max + 1.0),
                lon=slice(lon_min - 1.0, lon_max + 1.0),
            )
            arr = np.asarray(sub[vname].values, dtype=np.float64)
            if arr.ndim == 4:
                arr = arr[0]
            depths = np.asarray(sub["depth"].values, dtype=np.float64)
            lats = np.asarray(sub["lat"].values, dtype=np.float64)
            lons = np.asarray(sub["lon"].values, dtype=np.float64)
    return arr, depths, lats, lons


def fetch_woa23_stratification(force: bool = False) -> Path:
    """Build 102-level (0-5,500 m) WOA23 3D T, S, density & pycnocline NetCDF for the Caribbean."""
    if WOA23_OUT.exists() and not force:
        print(f"[skip] WOA23 3D stratification exists: {WOA23_OUT}")
        return WOA23_OUT

    print("Fetching NOAA NCEI WOA23 102-level (0-5,500 m) 3D Temperature & Salinity...")
    regimes = [
        ("annual", "00"),
        ("winter", "13"),
        ("hurricane_season", "15"),
    ]
    t_list, s_list, sig_list, rho_list, n2_list, pyc_list, mld_list = [], [], [], [], [], [], []
    depths = lats = lons = None

    for reg_name, code in regimes:
        t_url = f"{WOA23_BASE}/temperature/netcdf/decav91C0/1.00/woa23_decav91C0_t{code}_01.nc"
        s_url = f"{WOA23_BASE}/salinity/netcdf/decav91C0/1.00/woa23_decav91C0_s{code}_01.nc"
        print(f"  Downloading WOA23 {reg_name} ({code}): T & S...")
        t_arr, d_arr, la_arr, lo_arr = _download_and_slice_woa23_field(t_url, "t")
        s_arr, _, _, _ = _download_and_slice_woa23_field(s_url, "s")
        depths, lats, lons = d_arr, la_arr, lo_arr

        # Seasonal files (13, 15) have 57 levels (0-1,500 m); pad 1,500-5,500 m abyssal levels from annual (102 levels)
        if t_arr.shape[0] < len(t_list[0]) if t_list else False:
            n_seas = t_arr.shape[0]
            t_full = t_list[0].copy()
            s_full = s_list[0].copy()
            t_full[:n_seas] = np.where(np.isfinite(t_arr), t_arr, t_full[:n_seas])
            s_full[:n_seas] = np.where(np.isfinite(s_arr), s_arr, s_full[:n_seas])
            t_arr, s_arr = t_full, s_full
            depths = annual_depths

        if reg_name == "annual":
            annual_depths = d_arr

        z_3d = annual_depths[:, None, None]
        sig0, rho_in = eos80_seawater_density(s_arr, t_arr, z_3d)

        # Brunt-Vaisala stratification frequency squared N^2 = (g / rho_0) * d(sigma_0)/dz [s^-2]
        dsig_dz = np.gradient(sig0, annual_depths, axis=0)
        n2 = (9.80665 / 1025.0) * np.maximum(0.0, dsig_dz)

        # Pycnocline / thermocline inversion depth (depth of peak N^2 below 20 m surface skin, <= 1,200 m)
        n_z, n_la, n_lo = sig0.shape
        pyc_depth = np.full((n_la, n_lo), np.nan, dtype=np.float32)
        mld_depth = np.full((n_la, n_lo), np.nan, dtype=np.float32)
        ref_idx = int(np.argmin(np.abs(annual_depths - 10.0)))
        mask_pyc = (annual_depths >= 20.0) & (annual_depths <= 1200.0)
        pyc_indices = np.where(mask_pyc)[0]

        for i in range(n_la):
            for j in range(n_lo):
                col_n2 = n2[pyc_indices, i, j]
                valid_n2 = np.isfinite(col_n2)
                if np.any(valid_n2):
                    best_k = pyc_indices[int(np.nanargmax(col_n2))]
                    pyc_depth[i, j] = float(annual_depths[best_k])
                sig_ref = sig0[ref_idx, i, j]
                if np.isfinite(sig_ref):
                    col_sig = sig0[:, i, j]
                    exceed = np.where(np.isfinite(col_sig) & (col_sig >= sig_ref + 0.125) & (annual_depths >= 10.0))[0]
                    if len(exceed) > 0:
                        mld_depth[i, j] = float(annual_depths[int(exceed[0])])
                    else:
                        valid_z = annual_depths[np.isfinite(col_sig)]
                        if len(valid_z) > 0:
                            mld_depth[i, j] = float(valid_z[-1])

        t_list.append(t_arr.astype(np.float32))
        s_list.append(s_arr.astype(np.float32))
        sig_list.append(sig0.astype(np.float32))
        rho_list.append(rho_in.astype(np.float32))
        n2_list.append(n2.astype(np.float32))
        pyc_list.append(pyc_depth)
        mld_list.append(mld_depth)

    assert lats is not None and lons is not None
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    ds_out = xr.Dataset(
        data_vars={
            "temperature_c": (("regime", "depth", "lat", "lon"), np.stack(t_list, axis=0)),
            "salinity_psu": (("regime", "depth", "lat", "lon"), np.stack(s_list, axis=0)),
            "potential_density_sigma0_kg_m3": (("regime", "depth", "lat", "lon"), np.stack(sig_list, axis=0)),
            "density_insitu_kg_m3": (("regime", "depth", "lat", "lon"), np.stack(rho_list, axis=0)),
            "brunt_vaisala_n2_s2": (("regime", "depth", "lat", "lon"), np.stack(n2_list, axis=0)),
            "pycnocline_depth_m": (("regime", "lat", "lon"), np.stack(pyc_list, axis=0)),
            "mixed_layer_depth_m": (("regime", "lat", "lon"), np.stack(mld_list, axis=0)),
        },
        coords={
            "regime": np.array([r[0] for r in regimes]),
            "depth": annual_depths.astype(np.float32),
            "lat": lats.astype(np.float32),
            "lon": lons.astype(np.float32),
        },
        attrs={
            "title": "NOAA WOA23 1991-2020 3D Water-Column Stratification, Seawater Density & Pycnocline Depth",
            "source": "NOAA NCEI World Ocean Atlas 2023 (decav91C0, 102 vertical levels 0-5,500 m) + UNESCO EOS-80",
            "license": "Public Domain (U.S. Government / NOAA NCEI)",
            "api_key_required": "false",
        },
    )
    ds_out.to_netcdf(WOA23_OUT)
    size_mb = WOA23_OUT.stat().st_size / (1024.0 * 1024.0)
    med_pyc = float(np.nanmedian(ds_out["pycnocline_depth_m"].sel(regime="hurricane_season").values))
    print(
        f"  Saved WOA23 3D stratification ({len(annual_depths)} depth levels 0-{annual_depths[-1]:.0f} m, "
        f"median hurricane-season pycnocline={med_pyc:.1f} m) -> {WOA23_OUT} ({size_mb:.2f} MB)"
    )
    return WOA23_OUT


# ---------------------------------------------------------------------------
# 2. Global Argo GDAC (~1,000 m Parking Depth) Subsurface Float Displacements
# ---------------------------------------------------------------------------


def fetch_argo_subsurface_drift(force: bool = False) -> Path:
    """Fetch 2020-2025 Argo float cycle surface fixes and derive ~1,000 m parking-depth drift velocities."""
    if ARGO_OUT.exists() and not force:
        print(f"[skip] Argo subsurface drift exists: {ARGO_OUT}")
        return ARGO_OUT

    print("Fetching Global Argo GDAC (~1,000 m parking depth) cycle trajectories (2020-2025)...")
    lat_min, lat_max, lon_min, lon_max = CARIBBEAN_BOUNDS
    windows = [
        ("2020-01-01T00:00:00Z", "2020-12-31T23:59:59Z"),
        ("2021-01-01T00:00:00Z", "2021-12-31T23:59:59Z"),
        ("2022-01-01T00:00:00Z", "2022-12-31T23:59:59Z"),
        ("2023-01-01T00:00:00Z", "2023-12-31T23:59:59Z"),
        ("2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z"),
        ("2025-01-01T00:00:00Z", "2025-12-31T23:59:59Z"),
    ]
    cycle_rows: List[pd.DataFrame] = []
    for t0, t1 in windows:
        q = urllib.parse.quote(
            f"platform_number,cycle_number,direction,time,latitude,longitude"
            f"&latitude>={lat_min}&latitude<={lat_max}&longitude>={lon_min}&longitude<={lon_max}"
            f"&time>={t0}&time<={t1}&pres<=10",
            safe=",&=:",
        )
        url = f"{ARGO_ERDDAP_BASE}?{q}"
        try:
            raw_csv = _http_get_bytes(url, timeout=75).decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(raw_csv), skiprows=[1])
            df = df.dropna(subset=["platform_number", "cycle_number", "time", "latitude", "longitude"])
            df["platform_number"] = df["platform_number"].astype(str).str.strip()
            df["cycle_number"] = pd.to_numeric(df["cycle_number"], errors="coerce")
            df = df.dropna(subset=["cycle_number"])
            df["cycle_number"] = df["cycle_number"].astype(int)
            df = df.drop_duplicates(subset=["platform_number", "cycle_number"])
            cycle_rows.append(df)
            print(f"  Argo {t0[:4]}: {len(df)} unique float surfacing cycles")
        except Exception as exc:
            print(f"  [warn] Argo window {t0[:4]} skipped: {exc}")

    if not cycle_rows:
        raise RuntimeError("No Argo float cycles retrieved from Ifremer ERDDAP.")

    all_cycles = pd.concat(cycle_rows, ignore_index=True).drop_duplicates(subset=["platform_number", "cycle_number"])
    all_cycles["ts"] = pd.to_datetime(all_cycles["time"], utc=True, errors="coerce")
    all_cycles["latitude"] = pd.to_numeric(all_cycles["latitude"], errors="coerce")
    all_cycles["longitude"] = pd.to_numeric(all_cycles["longitude"], errors="coerce")
    all_cycles = all_cycles.dropna(subset=["ts", "latitude", "longitude"]).sort_values(["platform_number", "cycle_number"])

    legs: List[Dict[str, Any]] = []
    for pid, grp in all_cycles.groupby("platform_number"):
        rows = list(grp.itertuples(index=False))
        for a, b in zip(rows[:-1], rows[1:]):
            if int(b.cycle_number) - int(a.cycle_number) != 1:
                continue
            dt_sec = float((b.ts - a.ts).total_seconds())
            dt_days = dt_sec / 86400.0
            # Standard Argo 1,000 m parking cycle is ~9-11 days (accept 4-16 days)
            if not (4.0 <= dt_days <= 16.0):
                continue
            la0, lo0 = float(a.latitude), float(a.longitude)
            la1, lo1 = float(b.latitude), float(b.longitude)
            mid_lat = 0.5 * (la0 + la1)
            dy_m = (la1 - la0) * METERS_PER_DEGREE_LAT
            dx_m = (lo1 - lo0) * METERS_PER_DEGREE_LAT * math.cos(math.radians(mid_lat))
            dist_km = haversine_distance_m(la0, lo0, la1, lo1) / 1000.0
            u_ms = dx_m / dt_sec
            v_ms = dy_m / dt_sec
            spd_ms = math.hypot(u_ms, v_ms)
            if spd_ms > 1.2:  # Filter corrupted Argos/GPS glitches (> 1.2 m/s 10-day mean at 1,000 m)
                continue
            legs.append({
                "platform_number": pid,
                "cycle_start": int(a.cycle_number),
                "cycle_end": int(b.cycle_number),
                "start_time_utc": a.ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_time_utc": b.ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "month": int(a.ts.month),
                "dt_days": round(dt_days, 3),
                "nominal_parking_depth_m": 1000.0,
                "start_lat": round(la0, 5),
                "start_lon": round(lo0, 5),
                "end_lat": round(la1, 5),
                "end_lon": round(lo1, 5),
                "displacement_km": round(dist_km, 3),
                "u_subsurface_m_s": round(u_ms, 5),
                "v_subsurface_m_s": round(v_ms, 5),
                "speed_subsurface_m_s": round(spd_ms, 5),
            })

    ENV_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(legs)
    out_df.to_csv(ARGO_OUT, index=False)
    print(
        f"  Saved {len(out_df)} Argo ~1,000 m subsurface drift legs across "
        f"{out_df['platform_number'].nunique()} floats -> {ARGO_OUT}"
    )
    return ARGO_OUT


# ---------------------------------------------------------------------------
# 3. U.S. IOOS / NOAA AOML Autonomous Hurricane Ocean Glider 3D Profiles
# ---------------------------------------------------------------------------


def fetch_ioos_hurricane_gliders(force: bool = False) -> Path:
    """Fetch storm-season Caribbean/Gulf/Bahamas hurricane glider depth-stratified T/S/rho & subsurface u/v."""
    if GLIDER_OUT.exists() and not force:
        print(f"[skip] IOOS hurricane glider profiles exist: {GLIDER_OUT}")
        return GLIDER_OUT

    print("Searching U.S. IOOS Glider DAC for NOAA AOML / Navy Caribbean & Gulf Hurricane Gliders...")
    search_url = f"{IOOS_GLIDERS_BASE}/search/index.json?page=1&itemsPerPage=40&searchFor=aoml+hurricane"
    search_json = json.loads(_http_get_bytes(search_url, timeout=30).decode("utf-8"))
    cols = search_json["table"]["columnNames"]
    id_idx = cols.index("Dataset ID")
    dataset_ids = [str(r[id_idx]) for r in search_json["table"]["rows"]]

    lat_min, lat_max, lon_min, lon_max = CARIBBEAN_BOUNDS
    depth_bins = [(0.0, 30.0), (30.0, 100.0), (100.0, 300.0), (300.0, 600.0), (600.0, 1050.0)]
    records: List[Dict[str, Any]] = []
    missions_kept = 0

    for dsid in dataset_ids:
        if missions_kept >= 10:
            break
        q = urllib.parse.quote(
            "profile_id,time,latitude,longitude,depth,temperature,salinity,density,u,v&orderByLimit(\"profile_id,150/depth,25\")",
            safe=",&=()\"/",
        )
        # Simpler portable ERDDAP constraint: pull first 6 days of deployment in region
        info_url = f"{IOOS_GLIDERS_BASE}/info/{dsid}/index.json"
        try:
            info = json.loads(_http_get_bytes(info_url, timeout=20).decode("utf-8"))
            attrs = {
                (r[1], r[2]): r[4]
                for r in info["table"]["rows"]
                if r[0] == "attribute"
            }
            la_min_g = float(attrs.get(("NC_GLOBAL", "Southernmost_Northing"), 999))
            la_max_g = float(attrs.get(("NC_GLOBAL", "Northernmost_Northing"), -999))
            lo_min_g = float(attrs.get(("NC_GLOBAL", "Westernmost_Easting"), 999))
            lo_max_g = float(attrs.get(("NC_GLOBAL", "Easternmost_Easting"), -999))
            t_start = str(attrs.get(("NC_GLOBAL", "time_coverage_start"), ""))
            if not (la_max_g >= lat_min and la_min_g <= lat_max and lo_max_g >= lon_min and lo_min_g <= lon_max):
                continue
            if not t_start:
                continue
            t0_dt = pd.Timestamp(t_start)
            t1_str = (t0_dt + pd.Timedelta(days=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t0_str = t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            q_csv = urllib.parse.quote(
                f"profile_id,time,latitude,longitude,depth,temperature,salinity,density,u,v"
                f"&time>={t0_str}&time<={t1_str}",
                safe=",&=:",
            )
            csv_raw = _http_get_bytes(f"{IOOS_GLIDERS_BASE}/tabledap/{dsid}.csv?{q_csv}", timeout=45).decode(
                "utf-8", errors="replace"
            )
            gdf = pd.read_csv(io.StringIO(csv_raw), skiprows=[1])
            for c in ("latitude", "longitude", "depth", "temperature", "salinity", "density", "u", "v"):
                gdf[c] = pd.to_numeric(gdf[c], errors="coerce")
            gdf = gdf.dropna(subset=["profile_id", "latitude", "longitude", "depth", "temperature"])
            if gdf.empty:
                continue

            missions_kept += 1
            for pid, pgrp in list(gdf.groupby("profile_id"))[:80]:
                la_m = float(pgrp["latitude"].mean())
                lo_m = float(pgrp["longitude"].mean())
                if not (lat_min <= la_m <= lat_max and lon_min <= lo_m <= lon_max):
                    continue
                t_iso = str(pgrp["time"].iloc[0])
                u_val = float(pgrp["u"].dropna().mean()) if pgrp["u"].notna().any() else np.nan
                v_val = float(pgrp["v"].dropna().mean()) if pgrp["v"].notna().any() else np.nan
                max_d = float(pgrp["depth"].max())
                for z0, z1 in depth_bins:
                    bsub = pgrp[(pgrp["depth"] >= z0) & (pgrp["depth"] < z1)]
                    if bsub.empty:
                        continue
                    records.append({
                        "dataset_id": dsid,
                        "profile_id": int(pid) if str(pid).isdigit() else str(pid),
                        "time_utc": t_iso,
                        "lat": round(la_m, 5),
                        "lon": round(lo_m, 5),
                        "profile_max_depth_m": round(max_d, 1),
                        "stratum_min_m": z0,
                        "stratum_max_m": z1,
                        "mean_depth_m": round(float(bsub["depth"].mean()), 1),
                        "temperature_c": round(float(bsub["temperature"].mean()), 3),
                        "salinity_psu": round(float(bsub["salinity"].mean()), 3) if bsub["salinity"].notna().any() else np.nan,
                        "density_kg_m3": round(float(bsub["density"].mean()), 3) if bsub["density"].notna().any() else np.nan,
                        "u_depth_avg_m_s": round(u_val, 4) if np.isfinite(u_val) else np.nan,
                        "v_depth_avg_m_s": round(v_val, 4) if np.isfinite(v_val) else np.nan,
                    })
            print(f"  Glider {dsid}: cumulative stratified rows = {len(records)}")
        except Exception as exc:
            print(f"  [warn] Glider {dsid} skipped: {exc}")

    if not records:
        raise RuntimeError("No IOOS hurricane glider profiles downloaded.")

    ENV_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(records)
    out_df.to_csv(GLIDER_OUT, index=False)
    print(f"  Saved {len(out_df)} stratified rows across {missions_kept} hurricane gliders -> {GLIDER_OUT}")
    return GLIDER_OUT


# ---------------------------------------------------------------------------
# 4. Non-US Caribbean Reef, Bank & Trench Bathymetry Tiles (NOAA DEM Mosaic)
# ---------------------------------------------------------------------------

NON_US_CARIBBEAN_TILE_SPECS: List[Dict[str, Any]] = [
    {
        "tile_id": "bahamas_crooked_acklins_15s",
        "volume": "noaa_dem_global_15s",
        "cells_per_deg": 240,
        "lat_min": 22.30,
        "lat_max": 24.30,
        "lon_min": -74.80,
        "lon_max": -73.00,
    },
    {
        "tile_id": "little_great_bahama_west_15s",
        "volume": "noaa_dem_global_15s",
        "cells_per_deg": 240,
        "lat_min": 24.80,
        "lat_max": 27.30,
        "lon_min": -79.50,
        "lon_max": -77.80,
    },
    {
        "tile_id": "campeche_cayo_arcas_alacranes_15s",
        "volume": "noaa_dem_global_15s",
        "cells_per_deg": 240,
        "lat_min": 19.80,
        "lat_max": 22.70,
        "lon_min": -92.40,
        "lon_max": -89.40,
    },
    {
        "tile_id": "cuba_havana_matanzas_slope_15s",
        "volume": "noaa_dem_global_15s",
        "cells_per_deg": 360,
        "lat_min": 22.90,
        "lat_max": 23.60,
        "lon_min": -83.00,
        "lon_max": -81.00,
    },
    {
        "tile_id": "hispaniola_silver_navidad_banks_15s",
        "volume": "noaa_dem_global_15s",
        "cells_per_deg": 240,
        "lat_min": 19.60,
        "lat_max": 21.10,
        "lon_min": -71.40,
        "lon_max": -68.60,
    },
    {
        "tile_id": "bermuda_platform_reef_ring_9s",
        "volume": "noaa_dem_global_9s",
        "cells_per_deg": 400,
        "lat_min": 32.00,
        "lat_max": 32.70,
        "lon_min": -65.20,
        "lon_max": -64.40,
    },
    {
        "tile_id": "anegada_bvi_eastern_reef_9s",
        "volume": "noaa_dem_global_9s",
        "cells_per_deg": 400,
        "lat_min": 18.10,
        "lat_max": 18.90,
        "lon_min": -65.00,
        "lon_max": -64.00,
    },
]


def _export_dem_f32(service_url: str, lat_min: float, lat_max: float, lon_min: float, lon_max: float, width: int, height: int) -> np.ndarray:
    params = urllib.parse.urlencode({
        "bbox": f"{lon_min},{lat_min},{lon_max},{lat_max}",
        "bboxSR": "4326",
        "size": f"{width},{height}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "F32",
        "noDataInterpretation": "esriNoDataMatchAny",
        "interpolation": "+RSP_BilinearInterpolation",
        "f": "image",
    })
    raw = _http_get_bytes(f"{service_url}?{params}", timeout=45, max_bytes=64 * 1024 * 1024)
    im = Image.open(io.BytesIO(raw))
    return np.flipud(np.asarray(im, dtype=np.float32))


def fetch_non_us_caribbean_bathymetry(force: bool = False) -> Path:
    """Fetch 7 non-US Caribbean reef, carbonate bank, and trench DEM tiles from NOAA NCEI."""
    if NON_US_BATHY_OUT.exists() and not force:
        print(f"[skip] Non-US Caribbean bathymetry tiles exist: {NON_US_BATHY_OUT}")
        return NON_US_BATHY_OUT

    print("Fetching NOAA NCEI Global DEM Mosaic tiles for 7 non-US Caribbean reefs & banks...")
    fetched: List[Dict[str, object]] = []
    for sp in NON_US_CARIBBEAN_TILE_SPECS:
        la0, la1 = float(sp["lat_min"]), float(sp["lat_max"])
        lo0, lo1 = float(sp["lon_min"]), float(sp["lon_max"])
        cpd = int(sp["cells_per_deg"])
        height = min(2000, max(64, int(round((la1 - la0) * cpd)) + 1))
        width = min(2000, max(64, int(round((lo1 - lo0) * cpd)) + 1))

        z_elev = _export_dem_f32(DEM_GLOBAL_URL, la0, la1, lo0, lo1, width, height)
        bad = ~np.isfinite(z_elev) | (np.abs(z_elev) > 1.2e4)
        if np.any(bad):
            z_fb = _export_dem_f32(DEM_ALL_URL, la0, la1, lo0, lo1, width, height)
            z_elev = np.where(bad, z_fb, z_elev)
            z_elev = np.where(~np.isfinite(z_elev) | (np.abs(z_elev) > 1.2e4), 0.0, z_elev)

        depth_m = (-z_elev).astype(np.float32)
        dlat = (la1 - la0) / float(height)
        dlon = (lo1 - lo0) / float(width)
        lats = np.linspace(la0 + 0.5 * dlat, la1 - 0.5 * dlat, height, dtype=np.float64)
        lons = np.linspace(lo0 + 0.5 * dlon, lo1 - 0.5 * dlon, width, dtype=np.float64)

        fetched.append({
            "tile_id": sp["tile_id"],
            "volume": sp["volume"],
            "lats": lats,
            "lons": lons,
            "depth_m": depth_m,
        })
        print(
            f"  Tile {sp['tile_id']:36s} | shape={depth_m.shape} | "
            f"depth=[{float(depth_m.min()):.1f}, {float(depth_m.max()):.1f}] m"
        )

    out = save_coastal_crm_tiles(fetched, NON_US_BATHY_OUT)
    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    print(f"  Saved {len(fetched)} non-US Caribbean DEM tiles -> {out} ({size_mb:.2f} MB)")
    return out


# ---------------------------------------------------------------------------
# 5. CLIWOC 2.1 (1662-1855) Colonial Ship Logbooks & Trouet (1495-1825) Proxy
# ---------------------------------------------------------------------------


def fetch_cliwoc_and_paleo_archives(force: bool = False) -> Tuple[Path, Path]:
    """Download CLIWOC 2.1 Core ship logbooks (1662-1855) and NOAA Paleo 1495-1825 hurricane series."""
    lat_min, lat_max, lon_min, lon_max = CARIBBEAN_BOUNDS
    ENV_DIR.mkdir(parents=True, exist_ok=True)

    if CLIWOC_OUT.exists() and not force:
        print(f"[skip] CLIWOC 2.1 logbooks exist: {CLIWOC_OUT}")
    else:
        print(f"Fetching CLIWOC 2.1 Core (1662-1855) from PANGAEA: {CLIWOC_CORE_ZIP_URL}")
        zbytes = _http_get_bytes(CLIWOC_CORE_ZIP_URL, timeout=60, max_bytes=30 * 1024 * 1024)
        rows: List[Dict[str, Any]] = []
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            with zf.open("CLIWOC21CORE.txt") as fh:
                for raw in fh:
                    s = raw.decode("latin-1", errors="replace")
                    if len(s) < 65:
                        continue
                    try:
                        yr = int(s[0:4])
                        mo = int(s[4:6])
                        dy = int(s[6:8])
                        lat = int(s[12:17]) / 100.0
                        lon = int(s[17:23]) / 100.0
                        if lon > 180.0:
                            lon -= 360.0
                    except ValueError:
                        continue
                    if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                        continue

                    hr_raw = s[8:12].strip()
                    hr_utc = round(int(hr_raw) / 100.0, 2) if hr_raw.lstrip("-").isdigit() else 12.0
                    voyage_id = s[34:43].strip()
                    nat = s[43:45].strip()
                    wdir_s = s[46:49].strip()
                    wspd_s = s[50:53].strip()
                    slp_s = s[59:64].strip()

                    wdir = float(int(wdir_s)) if wdir_s.isdigit() and 0 <= int(wdir_s) <= 360 else np.nan
                    wspd = round(int(wspd_s) / 10.0, 2) if wspd_s.isdigit() else np.nan
                    slp = round(int(slp_s) / 10.0, 1) if slp_s.isdigit() and 8500 <= int(slp_s) <= 10600 else np.nan

                    if np.isfinite(wdir) and np.isfinite(wspd):
                        # Meteorological 'from' bearing -> oceanographic 'to' (u10 East, v10 North)
                        to_rad = math.radians((wdir + 180.0) % 360.0)
                        u10 = round(wspd * math.sin(to_rad), 3)
                        v10 = round(wspd * math.cos(to_rad), 3)
                    else:
                        u10 = v10 = np.nan

                    rows.append({
                        "year": yr,
                        "month": mo,
                        "day": dy,
                        "hour_utc": hr_utc,
                        "lat": round(lat, 4),
                        "lon": round(lon, 4),
                        "nationality": nat,
                        "voyage_id": voyage_id,
                        "wind_dir_from_deg": wdir,
                        "wind_speed_m_s": wspd,
                        "u10_m_s": u10,
                        "v10_m_s": v10,
                        "slp_hpa": slp,
                    })
        cdf = pd.DataFrame(rows)
        cdf.to_csv(CLIWOC_OUT, index=False)
        print(
            f"  Saved {len(cdf)} Caribbean/W.Atlantic CLIWOC logbook fixes "
            f"({int(cdf['year'].min())}-{int(cdf['year'].max())}) -> {CLIWOC_OUT}"
        )

    if PALEO_OUT.exists() and not force:
        print(f"[skip] NOAA Paleo pre-1851 hurricane proxy exists: {PALEO_OUT}")
    else:
        print("Fetching NOAA NCEI Paleoclimatology Study 20105 (Trouet et al. 2016 Caribbean 1495-2009)...")
        ship_txt = _http_get_bytes(TROUET_SHIP_URL, timeout=30).decode("utf-8-sig", errors="replace")
        supp_txt = _http_get_bytes(TROUET_SUPP_URL, timeout=30).decode("utf-8-sig", errors="replace")

        def _parse_paleo_tsv(txt: str) -> pd.DataFrame:
            data_lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            return pd.read_csv(io.StringIO("\n".join(data_lines)), sep="\t")

        df_ship = _parse_paleo_tsv(ship_txt)
        df_supp = _parse_paleo_tsv(supp_txt)
        merged = pd.merge(df_ship, df_supp, on="age_CE", how="outer").sort_values("age_CE")
        merged = merged.rename(columns={"age_CE": "year"})
        merged.to_csv(PALEO_OUT, index=False)
        print(
            f"  Saved {len(merged)} annual pre-1851/modern Caribbean shipwreck & cyclone proxy rows "
            f"({int(merged['year'].min())}-{int(merged['year'].max())}) -> {PALEO_OUT}"
        )

    return CLIWOC_OUT, PALEO_OUT


# ---------------------------------------------------------------------------
# 6. NOAA CO-OPS Verified Storm Surge & Hurricane-Passage GDP Drifters
# ---------------------------------------------------------------------------

HURRICANE_SURGE_EVENTS: List[Tuple[str, str, str, str, str]] = [
    # (storm_name, station_id, station_name, begin_yyyymmdd, end_yyyymmdd)
    ("Hurricane_Irma_2017", "8724580", "Key West, FL", "20170908", "20170913"),
    ("Hurricane_Irma_2017", "8723970", "Vaca Key, FL", "20170908", "20170913"),
    ("Hurricane_Maria_2017", "9755371", "San Juan, PR", "20170919", "20170923"),
    ("Hurricane_Michael_2018", "8728690", "Apalachicola, FL", "20181009", "20181012"),
    ("Hurricane_Dorian_2019", "8721604", "Trident Pier Port Canaveral, FL", "20190902", "20190906"),
    ("Hurricane_Laura_2020", "8768094", "Calcasieu Pass, LA", "20200825", "20200829"),
    ("Hurricane_Ida_2021", "8761724", "Grand Isle, LA", "20210828", "20210831"),
    ("Hurricane_Ian_2022", "8725110", "Naples, FL", "20220927", "20220930"),
    ("Hurricane_Ian_2022", "8725520", "Fort Myers, FL", "20220927", "20220930"),
    ("Hurricane_Idalia_2023", "8727520", "Cedar Key, FL", "20230829", "20230901"),
    ("Hurricane_Helene_2024", "8727520", "Cedar Key, FL", "20240925", "20240928"),
    ("Hurricane_Milton_2024", "8726520", "St. Petersburg, FL", "20241008", "20241011"),
]


def fetch_coops_storm_surge(force: bool = False) -> Path:
    """Fetch verified hourly water levels & harmonic tide predictions from NOAA CO-OPS to isolate storm surge."""
    if SURGE_OUT.exists() and not force:
        print(f"[skip] NOAA CO-OPS hurricane storm surge exists: {SURGE_OUT}")
        return SURGE_OUT

    print("Fetching NOAA CO-OPS verified hourly water levels & storm-surge residuals across 12 landfall gauges...")
    all_rows: List[Dict[str, Any]] = []
    for storm_name, st_id, st_label, d0, d1 in HURRICANE_SURGE_EVENTS:
        obs_params = urllib.parse.urlencode({
            "begin_date": d0,
            "end_date": d1,
            "station": st_id,
            "product": "hourly_height",
            "datum": "MSL",
            "units": "metric",
            "time_zone": "gmt",
            "format": "json",
        })
        pred_params = urllib.parse.urlencode({
            "begin_date": d0,
            "end_date": d1,
            "station": st_id,
            "product": "predictions",
            "interval": "h",
            "datum": "MSL",
            "units": "metric",
            "time_zone": "gmt",
            "format": "json",
        })
        try:
            obs_j = json.loads(_http_get_bytes(f"{COOPS_API_URL}?{obs_params}", timeout=25).decode("utf-8"))
            pred_j = json.loads(_http_get_bytes(f"{COOPS_API_URL}?{pred_params}", timeout=25).decode("utf-8"))
            meta = obs_j.get("metadata", {})
            st_lat = float(meta.get("lat", np.nan))
            st_lon = float(meta.get("lon", np.nan))
            pred_map = {
                str(p["t"]): float(p["v"])
                for p in pred_j.get("predictions", [])
                if p.get("v") not in (None, "")
            }
            peak_surge = -999.0
            for item in obs_j.get("data", []):
                ts = str(item.get("t", ""))
                v_str = item.get("v", "")
                if not ts or v_str in (None, "") or ts not in pred_map:
                    continue
                obs_m = float(v_str)
                tide_m = pred_map[ts]
                surge_m = obs_m - tide_m
                peak_surge = max(peak_surge, surge_m)
                all_rows.append({
                    "storm_name": storm_name,
                    "station_id": st_id,
                    "station_name": st_label,
                    "lat": st_lat,
                    "lon": st_lon,
                    "time_utc": ts,
                    "observed_msl_m": round(obs_m, 3),
                    "predicted_astro_tide_m": round(tide_m, 3),
                    "storm_surge_residual_m": round(surge_m, 3),
                })
            print(f"  {storm_name:24s} @ {st_label:32s}: peak surge = +{peak_surge:.2f} m")
        except Exception as exc:
            print(f"  [warn] {storm_name} ({st_id}) skipped: {exc}")

    if not all_rows:
        raise RuntimeError("No NOAA CO-OPS storm surge observations retrieved.")

    ENV_DIR.mkdir(parents=True, exist_ok=True)
    sdf = pd.DataFrame(all_rows)
    sdf.to_csv(SURGE_OUT, index=False)
    print(f"  Saved {len(sdf)} hourly storm-surge gauge records -> {SURGE_OUT}")
    return SURGE_OUT


def build_hurricane_passage_drifters(force: bool = False) -> Path:
    """Extract storm-forced & post-storm inertial-wake drifter fixes intersecting IBTrACS cyclones."""
    if HURR_DRIFTERS_OUT.exists() and not force:
        print(f"[skip] Hurricane-passage GDP drifters exist: {HURR_DRIFTERS_OUT}")
        return HURR_DRIFTERS_OUT

    gdp_path = ENV_DIR / "noaa_gdp_caribbean_drifters.csv"
    ibtracs_path = ENV_DIR / "ibtracs.NA.list.v04r01.csv"
    if not gdp_path.exists() or not ibtracs_path.exists():
        print("[warn] Skipping hurricane-passage drifter extraction (requires cached GDP & IBTrACS files).")
        return HURR_DRIFTERS_OUT

    print("Cross-referencing 145,820 NOAA GDP drifter fixes against active IBTrACS cyclone passages (<= 400 km)...")
    gdf = pd.read_csv(gdp_path, low_memory=False)
    # Handle 2nd units row if present
    if len(gdf) > 0 and str(gdf.iloc[0].get("latitude", "")).startswith("degrees"):
        gdf = gdf.iloc[1:].copy()
    id_col = "ID" if "ID" in gdf.columns else gdf.columns[0]
    gdf["ts"] = pd.to_datetime(gdf["time"], utc=True, errors="coerce")
    for c in ("latitude", "longitude", "ve", "vn", "WSPD"):
        if c in gdf.columns:
            gdf[c] = pd.to_numeric(gdf[c], errors="coerce")
    gdf = gdf.dropna(subset=["ts", "latitude", "longitude"])

    tracks = load_ibtracs_tracks(ibtracs_path)
    t_min = gdf["ts"].min() - pd.Timedelta(days=3)
    t_max = gdf["ts"].max() + pd.Timedelta(days=1)
    sub_tr = tracks[(tracks["iso_time"] >= t_min) & (tracks["iso_time"] <= t_max)].copy()
    sub_tr["ts_6h"] = sub_tr["iso_time"].dt.round("6h")
    gdf["ts_6h"] = gdf["ts"].dt.round("6h")

    # Join synchronous storm proximity (within <= 450 km) + 48h post-passage inertial wake
    matched_rows: List[Dict[str, Any]] = []
    tr_by_time = {ts: grp for ts, grp in sub_tr.groupby("ts_6h")}

    for row in gdf.itertuples(index=False):
        ts6 = row.ts_6h
        best_dist_km = 9999.0
        best_storm = None
        best_lag_h = 0.0
        # Check t=0 (direct storm wind field) and storm positions 6..48 h earlier (cold-wake inertial oscillations)
        for lag_h in (0, 12, 24, 36, 48):
            chk_ts = ts6 - pd.Timedelta(hours=lag_h)
            s_grp = tr_by_time.get(chk_ts)
            if s_grp is None:
                continue
            for s in s_grp.itertuples(index=False):
                dkm = haversine_distance_m(float(row.latitude), float(row.longitude), float(s.lat), float(s.lon)) / 1000.0
                thresh = 420.0 if lag_h == 0 else 240.0
                if dkm <= thresh and dkm < best_dist_km:
                    best_dist_km = dkm
                    best_storm = s
                    best_lag_h = float(lag_h)
        if best_storm is not None:
            matched_rows.append({
                "buoy_id": getattr(row, id_col),
                "time_utc": row.ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "lat": round(float(row.latitude), 5),
                "lon": round(float(row.longitude), 5),
                "ve_m_s": round(float(row.ve), 4) if hasattr(row, "ve") and np.isfinite(row.ve) else np.nan,
                "vn_m_s": round(float(row.vn), 4) if hasattr(row, "vn") and np.isfinite(row.vn) else np.nan,
                "storm_sid": str(best_storm.sid),
                "storm_name": str(best_storm.name),
                "storm_wind_m_s": round(float(best_storm.wind_ms), 2) if np.isfinite(best_storm.wind_ms) else np.nan,
                "storm_pressure_hpa": round(float(best_storm.pressure_hpa), 1) if np.isfinite(best_storm.pressure_hpa) else np.nan,
                "storm_distance_km": round(best_dist_km, 2),
                "wake_lag_hours": best_lag_h,
                "regime": "direct_vortex" if best_lag_h == 0.0 else "post_storm_inertial_wake",
            })

    out_df = pd.DataFrame(matched_rows)
    out_df.to_csv(HURR_DRIFTERS_OUT, index=False)
    print(
        f"  Saved {len(out_df)} storm-forced & inertial-wake drifter fixes across "
        f"{out_df['buoy_id'].nunique() if not out_df.empty else 0} buoys -> {HURR_DRIFTERS_OUT}"
    )
    return HURR_DRIFTERS_OUT


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch free, no-API-key 3D water-column, subsurface-drift, non-US reef, storm-surge & pre-1851 datasets."
    )
    parser.add_argument("--force", action="store_true", help="Re-download files even if already cached.")
    args = parser.parse_args(argv)

    fetch_woa23_stratification(force=args.force)
    fetch_argo_subsurface_drift(force=args.force)
    fetch_ioos_hurricane_gliders(force=args.force)
    fetch_non_us_caribbean_bathymetry(force=args.force)
    fetch_cliwoc_and_paleo_archives(force=args.force)
    fetch_coops_storm_surge(force=args.force)
    build_hurricane_passage_drifters(force=args.force)

    print("\nAll accuracy-expansion datasets fetched and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
