#!/usr/bin/env python3
"""Generate the Jupyter analysis, benchmark, and experimental notebooks under notebooks/."""

import argparse
from pathlib import Path
import nbformat as nbf


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def _write_nb(cells, out_path: Path) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (PROWL)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print(f"Wrote {out_path} ({len(cells)} cells)")


def build_nb01(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 01 — Multi-Source Shipwreck Catalog: Exploratory Data Analysis & Covariate Structure

Exploratory analysis of the Caribbean and Western Atlantic ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) shipwreck datasets assembled across eight public registries and enriched with NOAA ETOPO bathymetry and NOAA IBTrACS (1851–2026) cyclone tracks:

1. `data/processed/multi_source_shipwrecks.csv` — **7,092** deduplicated marine shipwrecks merged across NOAA ENC Direct (`3,291`), NOAA AWOIS (`1,731`), EMODnet / UK Hydrographic Office (`1,418`), Wikipedia (`227`), OpenStreetMap (`217`), EMODnet / SHOM Heritage (`120`), Wikidata (`81`), and BOEM deep-water ROV archaeological surveys (`7`).
2. `data/processed/clean_shipwrecks.csv` — **783** archival historical vessels (`590` train / `193` holdout test) recording hull architecture (`macro_archetype`, `vessel_type`, `tonnage`, `draft_m`) and casualty outcomes (`casualty_fate`, `cause_of_loss`).
"""),
        _code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

ms_df = pd.read_csv(REPO_ROOT / "data/processed/multi_source_shipwrecks.csv")
wiki_df = pd.read_csv(REPO_ROOT / "data/processed/clean_shipwrecks.csv")

print(f"Multi-source spatial catalog : {len(ms_df):,} wrecks x {len(ms_df.columns)} columns")
precise_n = int(wiki_df["has_precise_wreck_coords"].sum()) if "has_precise_wreck_coords" in wiki_df.columns else int(wiki_df["has_wreck_coords"].sum())
gaz_n = int((wiki_df["coord_source"] == "gazetteer").sum()) if "coord_source" in wiki_df.columns else 0
print(
    f"Historical Wikipedia cohort  : {len(wiki_df):,} vessels x {len(wiki_df.columns)} columns "
    f"({int(wiki_df['has_wreck_coords'].sum())} NOAA-enriched: {precise_n} precise Tier-1 + {gaz_n} maritime gazetteer)"
)
print(f"Multi-source corroborated    : {int(ms_df['is_multi_source_corroborated'].sum()):,} wrecks (>=2 registries)")
print(f"Directly sounded depths      : {int(ms_df['reported_depth_m'].notna().sum()):,} wrecks")
print(f"Missing core spatial/env vals: {int(ms_df[['wreck_lat','wreck_lon','effective_depth_m','ibtracs_storms_150km']].isna().sum().sum())}")
ms_df.head(5)
"""),
        _md("""
## 1. Source Provenance & Geographic Sub-Basin Coverage
Merging U.S. hydrographic registries (NOAA ENC, AWOIS, and BOEM ROV) with EMODnet / UK Hydrographic Office (`wwshipwrecks`), EMODnet / SHOM (`heritageshipwrecks`), OpenStreetMap, Wikipedia, and Wikidata provides balanced coverage across the Lesser Antilles, Greater Antilles, Bahamas, Bermuda, and Southern/Western Caribbean alongside U.S. waters.
"""),
        _code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

src_counts = ms_df["primary_source"].value_counts()
sns.barplot(x=src_counts.values, y=src_counts.index, hue=src_counts.index, palette="viridis", legend=False, ax=axes[0])
axes[0].set_title(f"Primary Source Breakdown ({len(ms_df):,} Deduplicated Wrecks)")
axes[0].set_xlim(0, src_counts.max() * 1.14)
axes[0].set_xlabel("Unique Marine Shipwrecks")
axes[0].set_ylabel("Primary Registry")
for i, v in enumerate(src_counts.values):
    axes[0].text(v + 30, i, f"{v:,}", va="center", fontsize=9)

sub_counts = ms_df["region_subbasin"].value_counts()
sns.barplot(x=sub_counts.values, y=sub_counts.index, hue=sub_counts.index, palette="mako", legend=False, ax=axes[1])
axes[1].set_title("Geographic Sub-Basin Distribution")
axes[1].set_xlim(0, sub_counts.max() * 1.14)
axes[1].set_xlabel("Shipwrecks")
axes[1].set_ylabel("")
for i, v in enumerate(sub_counts.values):
    axes[1].text(v + 25, i, f"{v:,}", va="center", fontsize=9)

plt.tight_layout()
plt.show()
"""),
        _md("""
## 2. Basin-Wide Spatial Distribution by Seafloor Depth
Mapping all 7,092 marine wrecks by `log1p(effective_depth_m)` contrasts shallow coastal and coral-reef traps against deep pelagic passages and offshore shipping lanes.
"""),
        _code("""
fig, ax = plt.subplots(figsize=(12, 7))
sc = ax.scatter(
    ms_df["wreck_lon"],
    ms_df["wreck_lat"],
    c=np.log1p(ms_df["effective_depth_m"]),
    cmap="turbo_r",
    s=10,
    alpha=0.65,
    edgecolors="none",
)
plt.colorbar(sc, ax=ax, label="log1p(Effective Water Depth [m])")
ax.set_xlim(-98.5, -54.5)
ax.set_ylim(8.5, 35.5)
ax.set_xlabel("Longitude (°W)")
ax.set_ylabel("Latitude (°N)")
ax.set_title(f"Caribbean & Western Atlantic Multi-Source Shipwreck Catalog (N = {len(ms_df):,})")
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 3. Covariate Distributions, Sample Correlations & Bathymetry Comparison
Water depth, seafloor slope, and coastal distance span several orders of magnitude with strong right skew; `log1p` ($\ln(1+x)$) stabilization precedes correlation analysis, standardization, and dimensionality reduction.
"""),
        _code("""
num_view = pd.DataFrame({
    "log_depth_m": np.log1p(ms_df["effective_depth_m"]),
    "log_slope_deg": np.log1p(ms_df["seafloor_slope_deg"]),
    "log_coast_km": np.log1p(ms_df["dist_to_coast_km"]),
    "storms_150km": ms_df["ibtracs_storms_150km"],
    "hurricanes_150km": ms_df["ibtracs_hurricanes_150km"],
    "max_wind_ms": ms_df["ibtracs_site_max_wind_ms"],
    "wreck_lat": ms_df["wreck_lat"],
    "wreck_lon": ms_df["wreck_lon"],
})

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
corr = num_view.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=axes[0])
axes[0].set_title(f"Sample Correlation Matrix (N = {len(ms_df):,} Marine Wrecks)")

sounded = ms_df[ms_df["reported_depth_m"].notna()].copy()
axes[1].scatter(
    np.log1p(sounded["etopo_depth_m"]),
    np.log1p(sounded["reported_depth_m"]),
    alpha=0.45,
    s=16,
    c="#1f77b4",
)
lim = [0, 8.2]
axes[1].plot(lim, lim, "r--", lw=1.5, label="Identity (y = x)")
r_val = np.corrcoef(np.log1p(sounded["etopo_depth_m"]), np.log1p(sounded["reported_depth_m"]))[0, 1]
axes[1].set_title(f"Directly Sounded vs. ETOPO1 Depth (N = {len(sounded):,}, r = {r_val:.3f})")
axes[1].set_xlabel("log1p(ETOPO1 Coarse Depth [m])")
axes[1].set_ylabel("log1p(Directly Sounded Wreck Depth [m])")
axes[1].legend()
plt.tight_layout()
plt.show()

print("Summary Statistics (Environmental Covariates):")
display(ms_df[["effective_depth_m", "seafloor_slope_deg", "dist_to_coast_km", "ibtracs_storms_150km", "ibtracs_site_max_wind_ms"]].describe().round(2))
"""),
        _md(r"""
## 4. Empirical Conditional Casualty Probabilities
Empirical conditional distributions $P(\text{casualty\_fate} \mid \text{macro\_archetype})$ across the 783-vessel archival cohort alongside the temporal distribution of dated wrecks.
"""),
        _code("""
cond_fate = pd.crosstab(
    wiki_df["macro_archetype"],
    wiki_df["casualty_fate"],
    normalize="index",
).round(3)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.heatmap(cond_fate, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0])
axes[0].set_title(f"Empirical P(Casualty Fate | Vessel Archetype) [N = {len(wiki_df):,}]")
axes[0].set_xlabel("Casualty Fate")
axes[0].set_ylabel("Macro Vessel Archetype")

dated = ms_df[ms_df["loss_year"].notna() & (ms_df["loss_year"] >= 1600)]
sns.histplot(dated["loss_year"], bins=40, kde=True, color="#2a9d8f", ax=axes[1])
axes[1].set_title(f"Temporal Distribution of Dated Shipwrecks (N = {len(dated):,}, 1600–2026)")
axes[1].set_xlabel("Loss Year")
axes[1].set_ylabel("Count")
plt.tight_layout()
plt.show()

print("Conditional P(Casualty Fate | Macro Archetype):")
display(cond_fate)
"""),
    ]
    _write_nb(cells, nb_dir / "01_shipwreck_catalog_eda.ipynb")


def build_nb02(nb_dir: Path) -> None:
    cells = [
        _md("""
# 02 — Spatial Shipwreck Corridors (DBSCAN) & Physical Casualty Regimes (PCA + k-means)

Unsupervised spatial and geophysical structure across the **7,092** deduplicated marine shipwrecks:

1. **Haversine `DBSCAN` Spatial Corridors (`eps = 35 km`, `min_samples = 15`):** Geodesic density clustering identifies `29` coastal, island-arc, and reef shipwreck corridors while isolating `1,296` open-ocean losses as unforced pelagic noise (`-1`).
2. **`StandardScaler → PCA → k-means (k = 5)` Physical Regimes:** Standardization, PCA (`5` PCs capturing `96.5%` variance), and `k = 5` clustering fit strictly on the training partition (`partition == "train"`) before projecting held-out wrecks without test leakage.
"""),
        _code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.hybrid_pipeline import fit_casualty_regimes_pca_kmeans, fit_spatial_corridors_dbscan

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

wrecks = pd.read_csv(REPO_ROOT / "data/processed/multi_source_shipwrecks.csv")
print(f"Loaded {len(wrecks):,} deduplicated marine shipwrecks.")
"""),
        _md(r"""
## 1. Haversine DBSCAN Spatial Hazard Corridors (`eps = 35 km`, `min_samples = 15`)
Geodesic Haversine distance (`metric="haversine"` on radians) prevents east–west latitude distortion across the $9^\circ\text{N}\text{–}35^\circ\text{N}$ study basin, with `eps = 35 km` placed at the knee of the 15th-nearest-neighbor distance curve (Notebook 08).
"""),
        _code("""
db_labels, corridor_summary = fit_spatial_corridors_dbscan(wrecks, eps_km=35.0, min_samples=15)
wrecks["dbscan_corridor"] = db_labels

n_corridors = int((corridor_summary["corridor_id"] >= 0).sum())
n_noise = int((db_labels == -1).sum())
print(f"Identified {n_corridors} dense maritime corridors and {n_noise:,} isolated/pelagic wrecks (-1).")
display(corridor_summary.head(12))

fig, ax = plt.subplots(figsize=(12, 6.5))
noise_mask = db_labels == -1
ax.scatter(
    wrecks.loc[noise_mask, "wreck_lon"],
    wrecks.loc[noise_mask, "wreck_lat"],
    c="#999999",
    s=12,
    alpha=0.45,
    label=f"Isolated / Pelagic (-1, N={noise_mask.sum()})",
)
top_cids = corridor_summary[corridor_summary["corridor_id"] >= 0].head(8)["corridor_id"].tolist()
palette = sns.color_palette("tab10", len(top_cids))
for cid, col in zip(top_cids, palette, strict=True):
    m = db_labels == cid
    lbl = corridor_summary.loc[corridor_summary["corridor_id"] == cid, "label"].iloc[0]
    ax.scatter(wrecks.loc[m, "wreck_lon"], wrecks.loc[m, "wreck_lat"], c=[col], s=14, alpha=0.7, label=f"{lbl} (N={m.sum()})")

ax.set_xlim(-98.5, -54.5)
ax.set_ylim(8.5, 35.5)
ax.set_xlabel("Longitude (°W)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Haversine DBSCAN Maritime Hazard Corridors (eps = 35 km)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=8.5, framealpha=0.95, ncol=3)
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 2. StandardScaler → PCA Dimensionality Reduction & k-means Selection
Seven physical and environmental features are standardized on the training partition (`partition == "train"`), projected onto principal components crossing `90%` cumulative variance (`5` PCs = `96.5%`), and evaluated across $k \in \{2,\dots,8\}$ via elbow inertia and silhouette score before transforming held-out rows.
"""),
        _code("""
regime_res = fit_casualty_regimes_pca_kmeans(wrecks, n_clusters=5, random_state=42)
enriched_df = regime_res["enriched_df"]
enriched_df["dbscan_corridor"] = db_labels

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

pcs = np.arange(1, len(regime_res["explained_variance_ratio"]) + 1)
axes[0].bar(pcs, regime_res["explained_variance_ratio"], alpha=0.75, label="Individual")
axes[0].plot(pcs, regime_res["cumulative_variance"], "ro-", label="Cumulative")
axes[0].axhline(0.90, color="gray", linestyle="--", lw=1)
axes[0].set_title("PCA Explained Variance Ratio")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Variance Ratio")
axes[0].legend()

k_diag = regime_res["k_diagnostics"]
axes[1].plot(k_diag["k"], k_diag["inertia"], "bo-")
axes[1].axvline(5, color="red", linestyle="--", alpha=0.7, label="Selected k = 5")
axes[1].set_title("k-means Elbow Curve (Inertia)")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Within-Cluster SSE")
axes[1].legend()

axes[2].plot(k_diag["k"], k_diag["silhouette"], "go-")
axes[2].axvline(5, color="red", linestyle="--", alpha=0.7, label="Selected k = 5")
axes[2].set_title("k-means Silhouette Score")
axes[2].set_xlabel("Number of Clusters (k)")
axes[2].set_ylabel("Silhouette Score")
axes[2].legend()

plt.tight_layout()
plt.show()

print("PCA Feature Loadings (Top Components):")
display(regime_res["pca_loadings"])
print("Physical Casualty Regimes (k = 5):")
display(regime_res["regime_profiles"])
"""),
        _md("""
## 3. Physical Casualty Regimes in PCA & Geographic Space
The five clusters separate shallow Gulf/Keys approaches, hurricane-exposed Southeast US shelf coasts, steep Caribbean island margins, and deeper offshore shelf/pelagic zones.
"""),
        _code("""
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
palette = sns.color_palette("Set1", 5)

for rid in range(5):
    sub = enriched_df[enriched_df["regime_id"] == rid]
    rname = sub["regime_name"].iloc[0]
    axes[0].scatter(sub["pca_1"], sub["pca_2"], s=10, alpha=0.55, color=palette[rid], label=f"R{rid}: {rname} ({len(sub)})")
    axes[1].scatter(sub["wreck_lon"], sub["wreck_lat"], s=10, alpha=0.6, color=palette[rid], label=f"R{rid}: {rname}")

axes[0].set_title("Marine Casualty Regimes in PCA Space (PC1 vs. PC2)")
axes[0].set_xlabel(f"PC1 ({regime_res['explained_variance_ratio'][0]*100:.1f}% var)")
axes[0].set_ylabel(f"PC2 ({regime_res['explained_variance_ratio'][1]*100:.1f}% var)")

axes[1].set_xlim(-98.5, -54.5)
axes[1].set_ylim(8.5, 35.5)
axes[1].set_title("Geographic Footprint of the 5 k-means Casualty Regimes")
axes[1].set_xlabel("Longitude (°W)")
axes[1].set_ylabel("Latitude (°N)")

handles_r, labels_r = axes[0].get_legend_handles_labels()
fig.legend(handles_r, labels_r, loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=8.5, framealpha=0.95)
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.show()

out_path = REPO_ROOT / "data/processed/clustered_shipwrecks.csv"
enriched_df.to_csv(out_path, index=False)
"""),
    ]
    _write_nb(cells, nb_dir / "02_spatial_corridors_and_regimes.ipynb")


def build_nb03(nb_dir: Path) -> None:
    cells = [
        _md("""
# 03 — NOAA IBTrACS Monthly Tropical Cyclone Climatology & Time-Series Forecasting

Time-series analysis of 176 years (1851–2026) of NOAA IBTrACS v04r01 tropical cyclone tracks across the Caribbean and Western Atlantic (`2,110` continuous monthly rows using 6-hourly WMO `TS`/`SS` Accumulated Cyclone Energy). `ARMA` and `SARIMA` forecasting models are trained strictly on `1950–2014` (the aircraft-reconnaissance and satellite era) and evaluated out-of-sample on the `2015–2025` holdout window (`132` unseen months).
"""),
        _code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.hybrid_pipeline import run_ibtracs_time_series_forecast

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

ts_df = pd.read_csv(REPO_ROOT / "data/processed/ibtracs_caribbean_monthly.csv")
ts_df["date"] = pd.to_datetime(ts_df["date"])
print(f"Loaded IBTrACS monthly series: {len(ts_df):,} months ({ts_df['year_month'].iloc[0]} .. {ts_df['year_month'].iloc[-1]})")
ts_df.tail(6)
"""),
        _md("""
## 1. Historical Annual Cyclone Energy (1851–2025) & Monthly Seasonality
Full 1851–2025 annual cyclone energy series alongside 1950–2014 monthly seasonality (forecasting is restricted to 1950+ to avoid pre-aircraft undercounting bias in stationarity and ARMA estimates).
"""),
        _code("""
annual = ts_df[ts_df["year"] <= 2025].groupby("year", as_index=False).agg(
    ace_proxy=("ace_proxy", "sum"),
    hurricanes=("hurricane_count", "sum"),
)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].plot(annual["year"], annual["ace_proxy"], alpha=0.45, label="Annual ACE Proxy")
axes[0].plot(annual["year"], annual["ace_proxy"].rolling(10).mean(), color="crimson", lw=2, label="10-Year Rolling Mean")
axes[0].axvline(1950, color="navy", linestyle="--", label="Modern Era Start (1950)")
axes[0].axvline(2015, color="green", linestyle=":", lw=1.8, label="Holdout Test Start (2015)")
axes[0].set_title("Caribbean/W-Atlantic Annual Cyclone Energy (1851–2025)")
axes[0].set_xlabel("Year")
axes[0].set_ylabel("ACE Proxy (10⁴ kt²)")
axes[0].legend(fontsize=8)

monthly_clim = ts_df[(ts_df["year"] >= 1950) & (ts_df["year"] <= 2014)].groupby("month", as_index=False)["ace_proxy"].mean()
sns.barplot(data=monthly_clim, x="month", y="ace_proxy", hue="month", palette="rocket_r", legend=False, ax=axes[1])
axes[1].set_title("Empirical Monthly Seasonality (Train Era: 1950–2014)")
axes[1].set_xlabel("Calendar Month")
axes[1].set_ylabel("Mean Monthly ACE Proxy")
plt.tight_layout()
plt.show()
"""),
        _md("""
## 2. Additive Seasonal Decomposition, ADF Stationarity & ACF / PACF Diagnostics
Variance-stabilized `log1p(ace_proxy)` additive decomposition (`period=12`), training-era deseasonalization, and `ACF`/`PACF` diagnostics paired with the Augmented Dickey-Fuller stationarity test.
"""),
        _code("""
ts_res = run_ibtracs_time_series_forecast(
    ts_df,
    target_col="ace_proxy",
    start_year=1950,
    train_end_year=2014,
    test_end_year=2025,
)
print(f"ADF Statistic (Deseasonalized Train): {ts_res['adf_stat']}  (p = {ts_res['adf_pvalue']}, 5% crit = {ts_res['adf_critical_5pct']})")
print(f"Best AIC Deseasonalized ARMA Order  : {ts_res['best_arma_order']} (AIC = {ts_res['best_arma_aic']})")

decomp = ts_res["decomposition"]
fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
decomp.observed.plot(ax=axes[0], color="#1f77b4", title="Observed log1p(ACE Proxy) [1950–2014 Train Window]")
decomp.trend.plot(ax=axes[1], color="#d62728", title="Trend Component")
decomp.seasonal.plot(ax=axes[2], color="#2ca02c", title="Seasonal Component (Period = 12 Months)")
decomp.resid.plot(ax=axes[3], color="#7f7f7f", title="Residual Component")
plt.tight_layout()
plt.show()

lags = np.arange(len(ts_res["acf"]))
conf = 1.96 / np.sqrt(780)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].stem(lags, ts_res["acf"], basefmt=" ")
axes[0].axhline(conf, ls="--", color="red", alpha=0.6)
axes[0].axhline(-conf, ls="--", color="red", alpha=0.6)
axes[0].set_title("ACF — Deseasonalized Training Series (1950–2014)")
axes[0].set_xlabel("Lag (Months)")

axes[1].stem(lags, ts_res["pacf"], basefmt=" ")
axes[1].axhline(conf, ls="--", color="red", alpha=0.6)
axes[1].axhline(-conf, ls="--", color="red", alpha=0.6)
axes[1].set_title("PACF — Deseasonalized Training Series (1950–2014)")
axes[1].set_xlabel("Lag (Months)")
plt.tight_layout()
plt.show()
"""),
        _md("""
## 3. Temporal Holdout Evaluation (2015–2025) & Empirical Monthly Forcing Priors
Out-of-sample evaluation of frozen `1950–2014` models across `132` unseen future months (`2015–2025`).
"""),
        _code("""
print("Top ARMA(p, q) Candidates by Training AIC:")
display(ts_res["order_grid"].head(6))

print("Out-of-Sample Holdout Performance (2015–2025, N = 132 months):")
display(ts_res["metrics_df"])

fc = ts_res["forecast_df"]
fig, ax = plt.subplots(figsize=(14, 4.8))
ax.plot(fc["date"], fc["actual_log1p"], color="black", lw=1.6, label="Observed log1p(ACE)")
ax.plot(fc["date"], fc["seasonal_baseline_log1p"], color="#ff7f0e", ls="--", lw=1.3, label="Seasonal Climatology Baseline")
ax.plot(fc["date"], fc["arma_1step_log1p"], color="#1f77b4", lw=1.5, label=f"Deseasonalized ARMA{ts_res['best_arma_order']} (1-Step)")
ax.set_title("Temporal Holdout Forecast vs. Observed Caribbean Cyclone Activity (2015–2025)")
ax.set_xlabel("Date")
ax.set_ylabel("log1p(Monthly ACE Proxy)")
ax.set_ylim(-0.35, 5.75)
ax.legend(loc="upper right", ncol=3, fontsize=8.8, framealpha=0.95)
plt.tight_layout()
plt.show()

print("Empirical Monthly Forcing Priors:")
display(ts_res["monthly_priors"])
"""),
    ]
    _write_nb(cells, nb_dir / "03_cyclone_climatology_forecasting.ipynb")


def build_nb04(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 04 — Physics Baselines & Regularized Residual Models (Ocean Drift & Bathymetry)

Physics-guided residual learning ($\mathbf{y} = \mathbf{y}_{\text{physics}} + \mathbf{r}_{\text{ML}}$) compared against naive, physics-only, and direct-ML baselines across two observational datasets:

1. **24-Hour Ocean Surface Drift (`data/processed/gdp_drift_pairs.csv`):** **6,004** non-overlapping 24-hour NOAA Global Drifter Program (GDP) legs across **226** buoys (`4,541` train legs across `170` buoys / `1,463` test legs across `56` unseen buoys, grouped by `drifter_id` via 5-fold `GroupKFold`), pairing three physical drift baselines (`Ekman`, `Stokes`, and `Coriolis`) with regularized `Ridge`, `LASSO`, and `Huber` residual regressors.
2. **Sounded Shipwreck Bathymetry (`data/processed/multi_source_shipwrecks.csv`):** **2,514** directly sounded wrecks (`1,862` train / `652` test) modeling fine-scale depth residuals $r_{\text{depth}} = \log(1 + d_{\text{sounded}}) - \log(1 + d_{\text{ETOPO1}})$ under outer **`1° × 1°` spatial-block `GroupKFold`** with in-fold `PCA → k-means` seafloor regime features.
"""),
        _code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.hybrid_pipeline import (
    run_drift_residual_ablation,
    run_physics_baseline_scenarios,
    run_shipwreck_depth_residual_ablation,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

gdp_df = pd.read_csv(REPO_ROOT / "data/processed/gdp_drift_pairs.csv")
wrecks_df = pd.read_csv(REPO_ROOT / "data/processed/multi_source_shipwrecks.csv")

print(f"NOAA GDP Drifters  : {len(gdp_df):,} 24h legs across {gdp_df['drifter_id'].nunique()} buoys (undrogued: {int(gdp_df['is_undrogued'].sum()):,}, active cyclone: {int(gdp_df['active_cyclone_600km'].sum())})")
print(f"Sounded Shipwrecks : {int(wrecks_df['reported_depth_m'].notna().sum()):,} directly sounded wrecks (from {len(wrecks_df):,} total)")
"""),
        _md("""
## 1. NOAA GDP 24-Hour Ocean Drift: Top-3 Physics Scenarios & Residual Regression
All preprocessing (`SimpleImputer`, `StandardScaler`, `PolynomialFeatures`, `OneHotEncoder`) is encapsulated inside `sklearn.pipeline.Pipeline` and tuned via 5-fold `GroupKFold(drifter_id)` inside `GridSearchCV`.
"""),
        _code("""
baseline_df = run_physics_baseline_scenarios(gdp_df)
drift_res = run_drift_residual_ablation(baseline_df, n_splits=5)

print(f"Train split: {drift_res['train_rows']:,} legs ({drift_res['train_drifters']} buoys) | Held-out test split: {drift_res['test_rows']:,} legs ({drift_res['test_drifters']} buoys)")
print("Best ML-Only Poly-Ridge Params :", drift_res["ml_only_best_params"])
print("Best Hybrid Poly-Ridge Params  :", drift_res["hybrid_ridge_best_params"])
print("Best Hybrid LASSO Params       :", drift_res["hybrid_lasso_best_params"])
print("\\n=== Ablation Table (24-Hour NOAA GDP Ocean Drift) ===")
display(drift_res["ablation_df"])
"""),
        _md("""
### Holdout Error CDF Curves & LASSO Residual Feature Weights
Comparing empirical cumulative position-error distributions (50%, 80%, 95% containment radii) and the highest-magnitude L1-selected residual coefficients.
"""),
        _code("""
eval_df = drift_res["test_predictions_df"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

for col, label, style in (
    ("err_phys_s1_km", "Physics-Only (S1 Persistence+Ekman/Stokes)", "--"),
    ("err_ml_only_km", "ML-Only (Direct Poly-Ridge)", ":"),
    ("err_hybrid_ridge_km", "Hybrid (Physics + Residual Poly-Ridge)", "-"),
):
    vals = np.sort(eval_df[col].to_numpy())
    cdf = np.arange(1, len(vals) + 1) / len(vals)
    axes[0].plot(vals, cdf, linestyle=style, lw=2.0, label=f"{label} (Med={np.median(vals):.2f} km)")

for q in (0.50, 0.80, 0.95):
    axes[0].axhline(q, color="gray", ls=":", alpha=0.45)
axes[0].set_xlim(0, 35)
axes[0].set_xlabel("24-Hour Position Error (km)")
axes[0].set_ylabel("Cumulative Fraction of Held-Out Drifter Legs")
axes[0].set_title("Holdout Position Error CDF (N = 1,463 Unseen Buoy Legs)")
axes[0].legend(fontsize=8.5, loc="lower right")

top_imp = drift_res["lasso_feature_importance"].head(12)
sns.barplot(data=top_imp, x="abs_magnitude", y="feature", hue="feature", palette="viridis", legend=False, ax=axes[1])
axes[1].set_title("Top LASSO Residual Feature Magnitudes (||β_dx, β_dy|| in meters)")
axes[1].set_xlabel("L1-Selected Residual Weight Magnitude (m / SD)")
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()

sub_perf = eval_df.groupby("is_undrogued")[["err_phys_s1_km", "err_ml_only_km", "err_hybrid_ridge_km"]].mean().round(3)
sub_perf.index = ["Drogued (15m Current)", "Undrogued (Wind+Stokes Exposed)"]
print("Mean 24h Error (km) by Buoy Drogue State:")
display(sub_perf)
"""),
        _md(r"""
## 2. Shipwreck Sounded-Depth Residual Model (Spatial Block Cross-Validation)
Coarse 1-arc-minute NOAA ETOPO1 grids smooth steep coastal shelves, reefs, and harbor channels. Here `RegimeClusterFeatureAdder` fits `StandardScaler → PCA → k-means` strictly inside each spatial-block (`1° × 1°` grid cell `GroupKFold`) fold on non-target geophysical inputs (excluding post-survey `CATWRK` hazard classes) to predict $r = \log(1 + d_{\text{sounded}}) - \log(1 + d_{\text{ETOPO1}})$.
"""),
        _code("""
depth_res = run_shipwreck_depth_residual_ablation(wrecks_df, n_splits=5)
print(f"Sounded Wrecks Train: {depth_res['train_rows']} | Holdout Test: {depth_res['test_rows']}")
print("Best Hybrid Poly-Ridge Params:", depth_res["hybrid_ridge_best_params"])
print("\\n=== Ablation Table (Sounded Shipwreck Depth Residual) ===")
display(depth_res["ablation_df"])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
y_t = np.log1p(depth_res["y_test_m"])
p_e = np.log1p(depth_res["pred_etopo_m"])
p_h = np.log1p(depth_res["pred_hybrid_m"])

from sklearn.metrics import r2_score
r2_etopo = r2_score(y_t, p_e)
r2_hyb = r2_score(y_t, p_h)
axes[0].scatter(y_t, p_e, alpha=0.45, s=18, color="#d62728", label=f"ETOPO1 Only (R² = {r2_etopo:.3f})")
axes[0].scatter(y_t, p_h, alpha=0.55, s=18, color="#1f77b4", label=f"Hybrid Residual Ridge (R² = {r2_hyb:.3f})")
axes[0].plot([0, 7.5], [0, 7.5], "k--", lw=1.2)
axes[0].set_title("Holdout Sounded Wreck Depth: ETOPO1 vs. Hybrid Residual")
axes[0].set_xlabel("Observed log1p(Sounded Depth [m])")
axes[0].set_ylabel("Predicted log1p(Depth [m])")
axes[0].legend()

sns.histplot(y_t - p_e, bins=30, color="#d62728", alpha=0.4, label="ETOPO1 Residuals", kde=True, ax=axes[1])
sns.histplot(y_t - p_h, bins=30, color="#1f77b4", alpha=0.55, label="Hybrid Residual Ridge Errors", kde=True, ax=axes[1])
axes[1].axvline(0, color="black", ls="--", lw=1)
axes[1].set_title("Holdout Residual Error Distribution (log1p meters)")
axes[1].set_xlabel("True − Predicted log1p(Depth)")
axes[1].legend()
plt.tight_layout()
plt.show()
"""),
        _md("""
## Summary of Findings
- **24-Hour Ocean Drift:** Physical currents, wind Ekman shear, and Stokes wave drift cut zero-drift position error roughly in half (`21.39 km → 10.86 km`), and polynomial `Ridge` residual learning lowers unseen-buoy error further to **`9.71 km`** (`7.78 km` median) under strict buoy-grouped CV.
- **Sounded Wreck Bathymetry:** Under leak-free `1° × 1°` spatial-block cross-validation across `2,514` sounded wrecks without raw coordinates or post-survey hazard tags, adding in-fold `PCA/k-means` seafloor regime residuals lifts sounded-depth prediction from `R² = 0.386` (`RMSE_log1p = 1.347`, coarse ETOPO1 alone) to **`R² = 0.735` (`RMSE_log1p = 0.886`, `3.97 m` median physical error)**.
"""),
    ]
    _write_nb(cells, nb_dir / "04_drift_and_bathymetry_residual_models.ipynb")


def build_nb05(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 05 — Historical Shipwreck Localization & Missing-Wreck Bi-Directional Search

Coupled **300-Particle Forward Monte Carlo Drift + Paired-Wreck Inverse Verification + Coastline-Blocked Reverse Backtracking** (`dt = 300 s`) evaluated across multi-scale coastal bathymetry (`10 m` NOAA CUDEM + `90 m` U.S. CRM + `9s–15s` non-U.S. Caribbean DEMs + `30s` ETOPO 2022 with leak-free sub-grid sounded-depth shoaling on coarse non-U.S. shelves), NOAA CO-OPS-calibrated coastal storm surge, 102-level NOAA WOA23 3D water-column density + Global Argo `~1,000 m` subsurface drift + HYCOM 3D currents, moving NOAA IBTrACS hurricane vortices, the pre-loss foundering hazard model (`foundering_model.json`), and the 91-wreck paired inverse verifier (`inverse_backtracker_model.json`, fitted on 68 wrecks with all 10 historical benchmarks and 13 blind holdouts withheld):

1. **10 Withheld Historical Shipwrecks (1622–2015):** Spanning `4 m` surf bars to `4,694 m` abyssal basins, evaluated blind to ground-truth wreck coordinates.
2. **13 Strictly Blind Out-of-Sample NOAA AWOIS Holdouts:** Hydrographically surveyed LKP/SPS pairs withheld from calibration and forced with date-specific ERA5/ERA5-Wave winds and uniform priors (zero downstream debris clues).
3. **12 Unfound Historical Shipwreck Projections (`cases/missing/<case_id>/dossier.yaml`):** YAML dossiers exported to 50%/80%/95% HPD GeoJSON polygons and an interactive HTML search atlas.
"""),
        _code("""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.dossier import discover_dossiers, load_dossier
from src.models.bidirectional_search import get_cached_current_grid, get_cached_etopo_grid
from src.models.inverse_backtracker import InverseBacktrackModel, load_paired_found_wrecks
from src.models.validation import (
    EXPANDED_HISTORICAL_BENCHMARKS,
    HistoricalBenchmarkRunner,
)
from src.modules.data_loaders import resolve_best_bathymetry_path
from src.utils.map_viewer import render_search_map_html

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

bathy_path = resolve_best_bathymetry_path()
etopo_grid = get_cached_etopo_grid(bathy_path)
current_grid = get_cached_current_grid(REPO_ROOT / "data/raw/environmental/caribbean_currents_monthly.nc")
missing_dossiers = [load_dossier(p) for p in discover_dossiers(REPO_ROOT / "cases/missing")]
runner = HistoricalBenchmarkRunner(
    num_particles=300,
    dt_seconds=300.0,
    use_real_etopo=True,
    use_real_ibtracs=True,
    use_real_currents=True,
    use_survival_model=True,
    use_drift_residual=False,
    use_inverse_check=True,
    enable_tides=True,
    run_pinn_check=True,
)
inv_model = InverseBacktrackModel.load(REPO_ROOT / "data/processed/inverse_backtracker_model.json")
print(
    f"Loaded bathymetry ({bathy_path.name}): {etopo_grid.depth_matrix_m.shape} | "
    f"NOAA AOML currents: {current_grid.u_m_s.shape} | "
    f"Historical cohort: {len(EXPANDED_HISTORICAL_BENCHMARKS)} wrecks | Missing YAML dossiers: {len(missing_dossiers)}"
)
print(
    f"Paired-Wreck InverseBacktrackModel ({len(load_paired_found_wrecks())} pairs): "
    f"k_windage={inv_model.k_windage:.4f}, c_curr={inv_model.c_curr:.4f}, "
    f"LKP LOOCV={inv_model.metrics.get('lkp_loocv_mean_err_km')} km "
    f"(blind modern->historical={inv_model.metrics.get('modern_to_historical_err_km')} km vs naive {inv_model.metrics.get('modern_to_historical_naive_km')} km)"
)
"""),
        _md(r"""
## 1. Historical Validation Cohort (10 Documented Losses, 1622–2015)
Each case runs blind to seafloor ground truth during forward propagation and downstream evidence backtracking, then scores post-hoc contour containment ($P_{50}/P_{80}/P_{95}$), Search Area Reduction (SAR %), centroid error, seafloor termination (`grounded_pct` + `foundered_pct`), and PINN-ODE kinematic physics loss (`pinn_loss_ns`).
"""),
        _code("""
exp_results = runner.run_expanded(rng_seed=42, run_forensic_roundtrip=True)
exp_report = runner.generate_suite_report(exp_results)

summary_df = pd.DataFrame([r.bidirectional.summary_row() for r in exp_results.values()])
display_cols = [
    "case_name", "year", "storm_source", "currents", "survival_model", "inverse_check",
    "grounded_pct", "foundered_pct", "pred_depth_m",
    "fwd_area_95_km2", "final_area_95_km2", "fwd_sar_pct", "final_sar_pct",
    "fwd_err_km", "final_err_km", "final_in_95", "pinn_loss_ns",
]
print("=== Aggregate 10-Wreck Validation Summary ===")
for k in (
    "total_benchmark_cases", "containment_rate_95_pct", "containment_rate_80_pct",
    "containment_rate_50_pct", "mean_search_area_reduction_pct",
    "mean_centroid_error_km", "mean_seafloor_termination_pct",
):
    print(f"  {k:34s}: {exp_report[k]}")

display(summary_df[display_cols])

out_gj = REPO_ROOT / "data/processed/historical_benchmark_suite.geojson"
out_rep = REPO_ROOT / "data/processed/historical_benchmark_report.json"
out_gj.write_text(json.dumps(runner.to_geojson(exp_results), indent=2), encoding="utf-8")
out_rep.write_text(json.dumps(exp_report, indent=2), encoding="utf-8")

# 4-way coupling ablation at 300 particles: isolate survival, paired-wreck inverse check, and pelagic GDP residual
abl_cache = REPO_ROOT / "data/processed/coupling_ablation_300p.json"
if abl_cache.exists():
    abl_rows = json.loads(abl_cache.read_text(encoding="utf-8"))
else:
    abl_rows = []
    for cfg_label, use_s, use_inv, use_r in (
        ("Physics Only (Multi-Scale DEMs + Currents + Surge + WOA23/Argo 3D + Storms)", False, False, False),
        ("Physics + Pre-Loss Foundering Survival", True, False, False),
        ("Physics + Foundering Survival + Paired-Wreck Inverse Check (Default)", True, True, False),
        ("Physics + Foundering Survival + Pelagic GDP Buoy Residual (Domain Mismatch)", True, False, True),
    ):
        r_abl = HistoricalBenchmarkRunner(
            num_particles=300, dt_seconds=300.0,
            use_real_etopo=True, use_real_ibtracs=True, use_real_currents=True,
            use_survival_model=use_s, use_drift_residual=use_r,
            use_inverse_check=use_inv, enable_tides=True, run_pinn_check=False,
        )
        rep_abl = r_abl.generate_suite_report(r_abl.run_expanded(rng_seed=42, run_forensic_roundtrip=False))
        abl_rows.append({
            "configuration": cfg_label,
            "p95_pct": rep_abl["containment_rate_95_pct"],
            "p80_pct": rep_abl["containment_rate_80_pct"],
            "p50_pct": rep_abl["containment_rate_50_pct"],
            "mean_sar_pct": rep_abl["mean_search_area_reduction_pct"],
            "mean_err_km": rep_abl["mean_centroid_error_km"],
            "mean_term_pct": rep_abl["mean_seafloor_termination_pct"],
        })
    abl_cache.write_text(json.dumps(abl_rows, indent=2), encoding="utf-8")
print("\\n=== 4-Way Coupling Ablation (10 Historical Wrecks, N = 300 Particles) ===")
display(pd.DataFrame(abl_rows))
"""),
        _md("""
## 2. Forward-Only vs. Bi-Directional (`Forward ∩ Backward`) Search Area Reduction
Comparing calibrated 95% HPD search areas illustrates the additional area reduction obtained when intersecting independent downstream observations (floating debris, survivor landings, wreckage sightings) with forward drift ensembles.
"""),
        _code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

x = np.arange(len(summary_df))
w = 0.38
axes[0].barh(x + w / 2, summary_df["fwd_area_95_km2"], height=w, color="#ff9f1c", label="Forward-Only 95% Area (km²)")
axes[0].barh(x - w / 2, summary_df["final_area_95_km2"], height=w, color="#1f77b4", label="Bi-Directional Joint 95% Area (km²)")
axes[0].set_yticks(x)
axes[0].set_yticklabels(summary_df["case_name"], fontsize=9)
axes[0].invert_yaxis()
axes[0].set_xlabel("95% Search Area (km²)")
axes[0].set_title("95% Search Area: Forward-Only vs. Bi-Directional Closure")
axes[0].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, framealpha=0.95)

axes[1].barh(x + w / 2, summary_df["fwd_sar_pct"], height=w, color="#ff9f1c", label="Forward-Only SAR (%)")
axes[1].barh(x - w / 2, summary_df["final_sar_pct"], height=w, color="#2a9d8f", label="Bi-Directional Joint SAR (%)")
axes[1].axvline(80.0, color="crimson", ls="--", lw=1.2, label="80% SAR Reference")
axes[1].set_yticks(x)
axes[1].set_yticklabels([""] * len(summary_df))
axes[1].invert_yaxis()
axes[1].set_xlim(55, 100)
axes[1].set_xlabel("Search Area Reduction vs. Naive Circular LKP (%)")
axes[1].set_title("Search Area Reduction (SAR %) Across 10 Historical Losses")
axes[1].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, framealpha=0.95)

plt.tight_layout()
plt.show()
"""),
        _md("""
## 3. Spatial Search Maps Over NOAA ETOPO 2022 Bathymetry
Visualizing the Forward Particle Cloud, Backward Evidence Cloud, Joint 2D KDE 50%/80%/95% Contours, and Confirmed Archaeological Site across four representative depth regimes (*Atocha*, *SS Central America*, *SS Valbanera*, and *SS El Faro*).
"""),
        _code("""
def plot_search_case(ax, case_res, grid, curr_grid=None, show_gt=True):
    bi = case_res.bidirectional
    t = case_res.target
    kde = bi.kde_closure

    if kde is not None and kde.grid_lats is not None:
        la_min, la_max = float(kde.grid_lats.min()), float(kde.grid_lats.max())
        lo_min, lo_max = float(kde.grid_lons.min()), float(kde.grid_lons.max())
    else:
        la_min, la_max = min(case_res.seafloor_lats) - 0.15, max(case_res.seafloor_lats) + 0.15
        lo_min, lo_max = min(case_res.seafloor_lons) - 0.15, max(case_res.seafloor_lons) + 0.15

    la_min = min(la_min, t.lkp_lat - 0.08)
    la_max = max(la_max, t.lkp_lat + 0.08)
    lo_min = min(lo_min, t.lkp_lon - 0.08)
    lo_max = max(lo_max, t.lkp_lon + 0.08)
    if t.downstream_evidence is not None:
        la_min = min(la_min, t.downstream_evidence.lat - 0.08)
        la_max = max(la_max, t.downstream_evidence.lat + 0.08)
        lo_min = min(lo_min, t.downstream_evidence.lon - 0.08)
        lo_max = max(lo_max, t.downstream_evidence.lon + 0.08)

    if grid is not None:
        i0 = max(0, int(np.searchsorted(grid.lats, la_min)) - 1)
        i1 = min(len(grid.lats), int(np.searchsorted(grid.lats, la_max)) + 2)
        j0 = max(0, int(np.searchsorted(grid.lons, lo_min)) - 1)
        j1 = min(len(grid.lons), int(np.searchsorted(grid.lons, lo_max)) + 2)
        sub_z = np.clip(grid.depth_matrix_m[i0:i1, j0:j1], -50.0, None)
        LON_B, LAT_B = np.meshgrid(grid.lons[j0:j1], grid.lats[i0:i1])
        ax.contourf(LON_B, LAT_B, np.log1p(np.maximum(0.0, sub_z)), levels=14, cmap="Blues", alpha=0.55)
        ax.contour(LON_B, LAT_B, sub_z, levels=[0.0], colors="saddlebrown", linewidths=1.2)

    if curr_grid is not None:
        m_val = int(t.loss_date_iso.split("-")[1]) if t.loss_date_iso else None
        q_lats = np.linspace(la_min + 0.05 * (la_max - la_min), la_max - 0.05 * (la_max - la_min), 6)
        q_lons = np.linspace(lo_min + 0.05 * (lo_max - lo_min), lo_max - 0.05 * (lo_max - lo_min), 6)
        QLON, QLAT = np.meshgrid(q_lons, q_lats)
        QU = np.zeros_like(QLON)
        QV = np.zeros_like(QLAT)
        for ri in range(QLAT.shape[0]):
            for ci in range(QLAT.shape[1]):
                QU[ri, ci], QV[ri, ci] = curr_grid.sample_velocity_bilinear(float(QLAT[ri, ci]), float(QLON[ri, ci]), month=m_val)
        ax.quiver(QLON, QLAT, QU, QV, color="#1d3557", alpha=0.35, scale=8.0, width=0.004)

    fwd_p = bi.forward_result.particles
    f_la = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in fwd_p]
    f_lo = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in fwd_p]
    ax.scatter(f_lo, f_la, s=14, c="#ff7f0e", alpha=0.45, label="Forward Cloud")

    if kde is not None and kde.bwd_seafloor_lats and kde.bwd_seafloor_lons:
        ax.scatter(kde.bwd_seafloor_lons, kde.bwd_seafloor_lats, s=14, c="#9467bd", alpha=0.45, label="Backward Evidence Cloud")
    elif bi.backward_result is not None:
        b_la = [p.current_lat for p in bi.backward_result.valid_particles]
        b_lo = [p.current_lon for p in bi.backward_result.valid_particles]
        ax.scatter(b_lo, b_la, s=14, c="#9467bd", alpha=0.45, label="Backward Evidence Cloud")

    if kde is not None and kde.joint_density is not None:
        flat = np.sort(kde.joint_density.ravel())[::-1]
        cs = np.cumsum(flat / flat.sum())
        lvl_95 = flat[min(len(flat) - 1, int(np.searchsorted(cs, 0.95)))]
        lvl_80 = flat[min(len(flat) - 1, int(np.searchsorted(cs, 0.80)))]
        lvl_50 = flat[min(len(flat) - 1, int(np.searchsorted(cs, 0.50)))]
        levels = sorted({lvl_95, lvl_80, lvl_50})
        if len(levels) >= 2:
            LON_K, LAT_K = np.meshgrid(kde.grid_lons, kde.grid_lats)
            ax.contour(LON_K, LAT_K, kde.joint_density, levels=levels, colors=["#1f77b4", "#00a896", "#e63946"], linewidths=[1.4, 1.8, 2.2])

    ax.scatter([t.lkp_lon], [t.lkp_lat], marker="*", s=160, c="gold", edgecolors="black", zorder=6, label="Archival LKP")
    if t.downstream_evidence is not None:
        ax.scatter([t.downstream_evidence.lon], [t.downstream_evidence.lat], marker="D", s=70, c="#7b2cbf", edgecolors="white", zorder=6, label="Downstream Evidence")
    ax.scatter([bi.final_map_lon], [bi.final_map_lat], marker="X", s=100, c="#00b4d8", edgecolors="black", zorder=7, label="Joint MAP Centroid")
    if show_gt and t.ground_truth_lat is not None:
        ax.scatter([t.ground_truth_lon], [t.ground_truth_lat], marker="o", s=110, facecolors="none", edgecolors="red", linewidths=2.4, zorder=8, label="Confirmed Wreck")

    ax.set_xlim(lo_min, lo_max)
    ax.set_ylim(la_min, la_max)
    err_txt = f"Err={bi.final_centroid_error_km:.1f}km | " if bi.final_centroid_error_km is not None else ""
    ax.set_title(f"{t.name} ({t.year})\\n{err_txt}SAR={bi.final_sar_pct:.1f}% | Depth≈{bi.mean_predicted_depth_m:.0f}m", fontsize=10)
    ax.set_xlabel("Longitude (°W)")
    ax.set_ylabel("Latitude (°N)")


def _search_map_legend_handles(show_gt=True):
    from matplotlib.lines import Line2D
    items = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=5, markerfacecolor="#ff7f0e", alpha=0.75, label="Forward Cloud"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=5, markerfacecolor="#9467bd", alpha=0.75, label="Backward Evidence Cloud"),
        Line2D([0], [0], marker="*", linestyle="None", markersize=11, markerfacecolor="gold", markeredgecolor="black", label="Archival LKP"),
        Line2D([0], [0], marker="D", linestyle="None", markersize=7, markerfacecolor="#7b2cbf", markeredgecolor="white", label="Downstream Evidence"),
        Line2D([0], [0], marker="X", linestyle="None", markersize=8, markerfacecolor="#00b4d8", markeredgecolor="black", label="Joint MAP Centroid"),
    ]
    if show_gt:
        items.append(Line2D([0], [0], marker="o", linestyle="None", markersize=8, markerfacecolor="none", markeredgecolor="red", markeredgewidth=2.0, label="Confirmed Wreck"))
    items.extend([
        Line2D([0], [0], color="#e63946", lw=2.2, label="50% HPD Core"),
        Line2D([0], [0], color="#00a896", lw=1.8, label="80% HPD Zone"),
        Line2D([0], [0], color="#1f77b4", lw=1.5, label="95% HPD Zone"),
    ])
    return items


fig, axes = plt.subplots(2, 2, figsize=(15, 11.8))
for ax, key in zip(axes.ravel(), ("atocha", "ss_central_america", "ss_valbanera", "el_faro"), strict=True):
    plot_search_case(ax, exp_results[key], etopo_grid, curr_grid=current_grid, show_gt=True)
fig.legend(handles=_search_map_legend_handles(show_gt=True), loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=8.8, framealpha=0.95)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
"""),
        _md("""
## 4. Missing Historical Shipwreck Search Projections (`cases/missing/<case_id>/dossier.yaml`)
Applying the coupled forward + paired-wreck inverse-check + downstream backtracking engine across all twelve curated missing-wreck YAML dossiers:

1. ***SS Marine Sulphur Queen* (Feb 1963):** Western Florida Straits winter gale ∩ USCG Key West debris recovery.
2. ***1715 Spanish Plate Fleet Unfound Consort* (*Nieves / El Ciervo*, July 1715):** Archival hurricane surge ∩ Sebastian Inlet shore landings.
3. ***USS Cyclops AC-4* (March 1918):** Tier-3 epistemic deep-water search corridor across the northern Lesser Antilles and Puerto Rico Trench.
4. ***USS Sea Hawk SP-2365* (Sept 1919):** Moving NOAA IBTrACS Category 4 Florida Keys Hurricane track off Key West.
5. ***HMS Atalanta* (Feb 1880):** Royal Navy 26-gun sailing training frigate vanished NE of Bermuda.
6. ***SS Sylvia L. Ossa* (Oct 1976):** 590-ft ore carrier lost west of Bermuda ∩ USCG empty lifeboat & oil slick recovery.
"""),
        _code("""
missing_results = {
    d.case_id: runner.run_case(d.to_historical_wreck_target(), rng_seed=42, run_forensic_roundtrip=False)
    for d in missing_dossiers
}
missing_df = pd.DataFrame([r.bidirectional.summary_row() for r in missing_results.values()])
display(missing_df[[
    "case_name", "year", "storm_source", "inverse_check", "grounded_pct", "foundered_pct", "pred_depth_m",
    "naive_area_km2", "fwd_area_95_km2", "final_area_95_km2", "fwd_sar_pct", "final_sar_pct",
    "final_map_lat", "final_map_lon",
]])

n_missing = len(missing_results)
ncols = 3
nrows = max(1, (n_missing + ncols - 1) // ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(17, 5.25 * nrows))
flat_axes = np.atleast_1d(axes).ravel()
for ax, (_key, res) in zip(flat_axes, missing_results.items(), strict=False):
    plot_search_case(ax, res, etopo_grid, curr_grid=current_grid, show_gt=False)
for extra_ax in flat_axes[n_missing:]:
    extra_ax.set_visible(False)
fig.legend(handles=_search_map_legend_handles(show_gt=False), loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=4, fontsize=9.2, framealpha=0.95)
plt.tight_layout(rect=[0, 0, 1, 0.975])
plt.show()

out_missing = REPO_ROOT / "data/processed/missing_wrecks_search_polygons.geojson"
out_missing.write_text(json.dumps(runner.to_geojson(missing_results), indent=2), encoding="utf-8")
out_atlas = render_search_map_html(missing_results, REPO_ROOT / "data/processed/missing_wrecks_atlas.html")
"""),
        _md(r"""
## 5. Strictly Blind Out-of-Sample NOAA AWOIS Holdout Benchmark (`N = 13`)
Thirteen high-precision hydrographically surveyed NOAA AWOIS `LKP / SPS <-> surveyed resting site` wrecks (`benchmark_role = "blind_holdout"`) are strictly excluded when fitting `InverseBacktrackModel` and evaluated with uniform non-tuned priors (zero downstream debris clues) and date-specific ERA5 / ERA5-Wave winds.
"""),
        _code("""
from src.utils.geo import haversine_distance_m

blind_results = runner.run_blind_paired_benchmark(rng_seed=42)
blind_report = runner.generate_suite_report(blind_results)
blind_rows = []
for wid, res in blind_results.items():
    t = res.target
    m = res.metrics
    naive_km = haversine_distance_m(t.lkp_lat, t.lkp_lon, t.ground_truth_lat, t.ground_truth_lon) / 1000.0
    blind_rows.append({
        "wreck_id": wid,
        "vessel": t.name,
        "loss_date": t.loss_date_iso,
        "naive_offset_km": round(naive_km, 2),
        "model_err_km": round(m.centroid_error_km, 2),
        "sar_pct": round(m.search_area_reduction_pct, 1),
        "in_50": m.contained_in_50_pct,
        "in_80": m.contained_in_80_pct,
        "in_95": m.contained_in_95_pct,
    })
print("=== Strictly Blind Holdout Summary (Zero Tuning, Zero Debris, Real ERA5 Winds) ===")
for k in (
    "total_benchmark_cases", "containment_rate_95_pct", "containment_rate_80_pct",
    "containment_rate_50_pct", "mean_search_area_reduction_pct", "mean_centroid_error_km",
):
    print(f"  {k:34s}: {blind_report[k]}")
display(pd.DataFrame(blind_rows))
"""),
    ]
    _write_nb(cells, nb_dir / "05_historical_bidirectional_search.ipynb")


def build_nb06(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 06 — Scenario Weighting, Tree-Ensemble Residuals & Maritime Casualty Classification

Cross-validated evaluation across three classification and tree-ensemble benchmarks:

1. **Top-3 Physics Scenario Weighting & Tree-Ensemble Drift Residuals (`6,004` NOAA GDP Drift Legs):** Out-of-fold `GroupKFold(drifter_id)` classifiers (`KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`) assign scenario weights $(w_1, w_2, w_3)$ selected strictly via inner training OOF drift error before fitting `Polynomial Ridge`, `RandomForest`, and `HistGradientBoosting` residual regressors.
2. **Historical Shipwreck Casualty-Fate & Reef-Grounding Classification (`783` Archival Vessels):** Compares **Strictly Pre-Loss Vessel & Basin Classification** (excluding resting-site bathymetry and coastal distance) against **Site-Context Casualty Regime Classification** (adding corridor/site bathymetry while excluding post-loss `cause_of_loss`).
3. **S-57 Navigation Wreck Hazard Classification (`5,832` Charted Wrecks):** Three-class benchmark (`dangerous_wreck`, `visible_hull_or_masts`, `non_dangerous_wreck`) across NOAA ENC and UKHO hydrographic charts evaluated under `1° × 1°` spatial-block CV using physical seafloor geometry and IBTrACS cyclone exposure without raw lat/lon memorization.
"""),
        _code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.classifiers import (
    run_historical_fate_classification,
    run_noaa_hazard_classification,
    run_scenario_weighting_and_ensembles,
)
from src.models.hybrid_pipeline import run_physics_baseline_scenarios

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

gdp_df = pd.read_csv(REPO_ROOT / "data/processed/gdp_drift_pairs.csv")
wiki_df = pd.read_csv(REPO_ROOT / "data/processed/clean_shipwrecks.csv")
ms_df = pd.read_csv(REPO_ROOT / "data/processed/multi_source_shipwrecks.csv")
print(f"Loaded GDP drifters ({len(gdp_df):,}), Wikipedia historical ships ({len(wiki_df):,}), and multi-source wrecks ({len(ms_df):,}).")
"""),
        _md(r"""
## 1. Top-3 Physics Scenario Weighting & Tree-Ensemble Drift Progression
Out-of-fold `GroupKFold(drifter_id)` scenario probabilities $(w_1, w_2, w_3)$ combine the three physics baselines before fitting linear and nonlinear residual correctors (`Polynomial Ridge`, `RandomForest`, `HistGradientBoosting`).
"""),
        _code("""
baseline_df = run_physics_baseline_scenarios(gdp_df)
scen_res = run_scenario_weighting_and_ensembles(baseline_df, n_splits=5)

print("Train Top-3 Scenario Win Counts (0=S1 Persistence, 1=S2 Climatology, 2=S3 Coriolis):", scen_res["scenario_win_distribution"])
print("Best Scenario Ranker:", scen_res["best_ranker_name"], "| Mean Test Weights (w1, w2, w3):", scen_res["test_weights_mean"])
display(scen_res["ranker_comparison_df"])

print("\\n=== End-to-End Hybrid Drift Progression (Unseen Test Buoys, N = 1,463) ===")
display(scen_res["progression_df"])

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
prog = scen_res["progression_df"]
colors = ["#999999", "#f4a261", "#e76f51", "#e9c46a", "#2a9d8f", "#264653", "#1f77b4"]
axes[0].barh(prog["model_variant"], prog["mean_error_km"], color=colors[: len(prog)])
axes[0].invert_yaxis()
axes[0].set_xlim(0, prog["mean_error_km"].max() * 1.16)
axes[0].set_xlabel("Mean 24-Hour Position Error on Unseen Buoys (km)")
axes[0].set_title("Hybrid Drift Error Progression (Naive → Physics → Weighted → GBDT)")
for i, v in enumerate(prog["mean_error_km"]):
    axes[0].text(v + 0.25, i, f"{v:.2f} km", va="center", fontsize=8.5)

w_df = pd.DataFrame(scen_res["test_weights"], columns=["w1\\n(S1 Persistence)", "w2\\n(S2 Climatology)", "w3\\n(S3 Coriolis)"])
sns.boxplot(data=w_df, palette="Set2", ax=axes[1])
axes[1].set_title(f"Calibrated Scenario Weights ({scen_res['best_ranker_name']})")
axes[1].set_ylabel("Assigned Scenario Weight w_k (Σw = 1)")
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 2. Historical Shipwreck Casualty-Fate Classification: Strictly Pre-Loss vs. Site-Context Regimes (`N = 783`)
> **Feature Regime Separation:** `cause_of_loss` is always excluded. **Strictly Pre-Loss Vessel & Basin Predictors** (`loss_year`, `tonnage`, `armament_guns`, `mast_count`, `ibtracs_annual_storm_rate`, vessel rig/hull/propulsion, era, nationality, sub-basin — zero site bathymetry) are compared against **Site-Context Casualty Regime Predictors** (adding corridor/wreck-site `etopo_depth_m`, `seafloor_slope_deg`, `dist_to_coast_km`, and `ibtracs_site_max_wind_ms`).
"""),
        _code("""
fate_res = run_historical_fate_classification(wiki_df)
print(
    f"Historical Shipwrecks Split: {fate_res['train_rows']} train / {fate_res['test_rows']} holdout test\\n"
    f"Best Strictly Pre-Loss 4-Class : {fate_res['best_pre_loss_multiclass_model']}\\n"
    f"Best Site-Context 4-Class      : {fate_res['best_multiclass_model']}"
)
print("\\n--- Strictly Pre-Loss 4-Class Casualty Fate Holdout Metrics ---")
display(fate_res["pre_loss_multiclass_metrics_df"])
print("--- Strictly Pre-Loss Binary Reef-Grounding Holdout Metrics ---")
display(fate_res["pre_loss_binary_reef_metrics_df"])

print("\\n--- Site-Context 4-Class Casualty Regime Holdout Metrics ---")
display(fate_res["multiclass_metrics_df"])
print("--- Site-Context Binary Reef-Grounding Holdout Metrics ---")
display(fate_res["binary_reef_metrics_df"])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(
    fate_res["best_confusion_matrix"],
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=fate_res["classes"],
    yticklabels=fate_res["classes"],
    ax=axes[0],
)
axes[0].set_title(f"Site-Context 4-Class Confusion Matrix\\n({fate_res['best_multiclass_model']})")
axes[0].set_xlabel("Predicted Fate")
axes[0].set_ylabel("True Archival Fate")

fpr_pre, tpr_pre, _ = roc_curve(fate_res["y_test_bin"], fate_res["best_pre_loss_bin_probs"])
auc_pre = auc(fpr_pre, tpr_pre)
fpr_site, tpr_site, _ = roc_curve(fate_res["y_test_bin"], fate_res["best_bin_probs"])
auc_site = auc(fpr_site, tpr_site)
axes[1].plot(fpr_pre, tpr_pre, color="#e76f51", lw=2.0, label=f"Pre-Loss Vessel/Basin (AUC = {auc_pre:.3f})")
axes[1].plot(fpr_site, tpr_site, color="#1f77b4", lw=2.2, label=f"Site-Context Bathymetry (AUC = {auc_site:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1.1, label="Random Chance (0.500)")
axes[1].set_title("Binary Reef-Grounding ROC: Pre-Loss vs. Site-Context")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
leg_roc = axes[1].legend(loc="lower right", fontsize=8.2, framealpha=0.95)
leg_roc.set_zorder(10)
plt.tight_layout()
plt.show()
"""),
        _md("""
## 3. S-57 Navigation Wreck Hazard Classification (`N = 5,832`)
Classification of NOAA ENC and UKHO S-57 `CATWRK` categories (`dangerous_wreck`, `non_dangerous_wreck`, `visible_hull_or_masts`) from physical seafloor geometry and IBTrACS cyclone exposure across `4,377` training and `1,455` spatial-block holdout wrecks.
"""),
        _code("""
haz_res = run_noaa_hazard_classification(ms_df)
print(f"NOAA Charted Wrecks Split: {haz_res['train_rows']:,} train / {haz_res['test_rows']:,} holdout test | Best: {haz_res['best_model']}")
display(haz_res["metrics_df"])

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5))
m_df = haz_res["metrics_df"]
sns.barplot(data=m_df, y="classifier", x="macro_f1", hue="classifier", palette="mako", legend=False, ax=axes[0])
axes[0].set_xlim(0.45, 0.80)
axes[0].set_title(f"NOAA S-57 Hazard Classification: Holdout Macro-F1 (N = {haz_res['test_rows']:,} Test)")
axes[0].set_xlabel("Holdout Macro-F1")
axes[0].set_ylabel("")
for i, v in enumerate(m_df["macro_f1"]):
    axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)

sns.heatmap(
    haz_res["best_confusion_matrix"],
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    xticklabels=haz_res["classes"],
    yticklabels=haz_res["classes"],
    ax=axes[1],
)
axes[1].set_title(f"NOAA S-57 Hazard Confusion Matrix ({haz_res['best_model']})")
axes[1].set_xlabel("Predicted Hazard Class")
axes[1].set_ylabel("True NOAA ENC Class")
plt.tight_layout()
plt.show()
"""),
    ]
    _write_nb(cells, nb_dir / "06_scenario_weighting_and_fate_classification.ipynb")


def build_nb07(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 07 — Experimental Extension: Human & Captain Crisis Decision Modeling (`src/psychology/`)

> **Experimental Status:** This notebook evaluates the experimental `src/psychology/` behavioral sub-package. It remains `off` by default in baseline physical drift runs and can be toggled between `off` (pure physical baseline), `on` (bounded-rational crew & captain psychology), and `compare` (two-pass counterfactual mode using matched Common Random Numbers).

Physical wind, current, wave, and bathymetry equations govern where a passive hull drifts, yet prior to complete loss of steerage or abandonment, human commanders actively intervene. `src/psychology/` structures pre-sinking human agency across four observable layers:

1. **Institutional `Year` $\times$ `Flag` $\times$ `Service` Priors (`doctrine.py`)**: Chronometer adoption lags between naval warships and merchantmen, the ~1910 wireless SOS jump in offshore rescue expectation, crew-complement manual bilge-pump manpower, and wartime hostile-port avoidance.
2. **Crew Stamina & Manual Pump Collapse (`fatigue.py`)**: Continuous stamina $E_{\text{crew}}(t) \in [0.08, 1.0]$ modulating manual bilge-pump water ingress and quantal-response decision temperature $\tau(t)$.
3. **Navigator "Phantom Position" Dead-Reckoning Belief (`belief.py`)**: Overcast storm drift accumulating unmeasured boundary-current set (e.g., Florida Current / Gulf Stream) until `< 28 m` lead-line shoaling triggers coastal surprise.
4. **Individual Captain Personas (`persona.py` — Klein RPD + Kahneman–Tversky Prospect Theory)**: Bounded Hierarchical Bayesian trait deltas ($\boldsymbol{\theta} = \boldsymbol{\theta}_{\text{era,flag}} + \Delta\boldsymbol{\theta}_{\text{captain}}$, defaulting to $\mathbf{0}$ when unknown), tested on commanders including **Edward Teach ("Blackbeard", *Queen Anne's Revenge*, 1718)**, **Capt. Miguel de Lima (*Urca de Lima*, 1715)**, **Cmdr. William Herndon (*SS Central America*, 1857)**, and **Capt. Michael Davidson (*SS El Faro*, 2015)**.
"""),
        _code("""
from dataclasses import replace
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.dossier import load_dossier
from src.models.validation import EXPANDED_HISTORICAL_BENCHMARKS, HistoricalBenchmarkRunner
from src.psychology import (
    CURATED_CAPTAIN_PERSONAS,
    NEUTRAL_CAPTAIN_PERSONA,
    CrewFatigueState,
    CrewPsychologyConfig,
    NavigatorBeliefState,
    is_roadstead_friendly,
    manual_pump_flooding_multiplier,
    resolve_flag_and_era_doctrine,
    step_crew_fatigue,
    step_navigator_belief,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
print(f"Loaded {len(CURATED_CAPTAIN_PERSONAS)} citation-backed historical captain personas:", list(CURATED_CAPTAIN_PERSONAS.keys()))
"""),
        _md(r"""
## 1. `Year` $\times$ `Flag` $\times$ `Service` Doctrine & Crew Bilge-Pump Stamina Decay

A 400-ton 18th-century Royal Navy frigate carried `180–250` hands able to rotate fresh pumping watches, whereas an equivalent merchant brig carried `10–16` sailors. `DoctrinePriors` across eras and flags are paired below with a 24-hour simulation of hurricane pumping stamina $E_{\text{crew}}(t)$ and its progressive hull-flooding multiplier.
"""),
        _code("""
doctrine_rows = []
for label, yr, flg, svc in [
    ("1622 Spanish Treasure Galleon", 1622, "spanish", "treasure_convoy"),
    ("1718 Caribbean Pirate Flagship", 1718, "pirate_privateer", "privateer_smuggler"),
    ("1744 British Royal Navy Frigate", 1744, "british", "naval_warship"),
    ("1805 Coastal Merchant Brig", 1805, "british", "merchant_freighter"),
    ("1919 Wireless-Era Passenger Liner", 1919, "spanish", "passenger_liner"),
    ("2015 Modern Container/Ro-Ro Ship", 2015, "us", "merchant_freighter"),
]:
    d = resolve_flag_and_era_doctrine(yr, flag=flg, service_type=svc)
    doctrine_rows.append({
        "Cohort": label,
        "Year": yr,
        "Nav Current Awareness": d.nav_current_awareness,
        "Offshore Rescue Expect.": d.offshore_rescue_expectation,
        "Pump Manpower": d.crew_manpower_factor,
        "Beaching Aversion": d.beaching_aversion,
        "Jettison Threshold": d.jettison_stress_threshold,
        "Havana Friendly?": is_roadstead_friendly("havana", yr, flg, svc),
        "Port Royal Friendly?": is_roadstead_friendly("port_royal", yr, flg, svc),
    })

doc_df = pd.DataFrame(doctrine_rows)
display(doc_df)

hours = np.arange(0, 25, 0.5)
profiles_sim = [
    ("1744 Royal Navy Frigate (manpower=1.45)", 1.45, False, "#1f77b4"),
    ("1715 Spanish Flota Consort (manpower=1.05)", 1.05, False, "#ff7f0e"),
    ("1805 Undermanned Merchant Brig (manpower=0.72)", 0.72, False, "#d62728"),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for label, mp, is_mod, col in profiles_sim:
    st = CrewFatigueState()
    stam_trace, flood_mult_trace = [], []
    for h in hours:
        stam_trace.append(st.stamina)
        flood_mult_trace.append(manual_pump_flooding_multiplier(st.stamina, is_mod, damage_fraction=0.52))
        step_crew_fatigue(st, 0.5, wave_height_hs_m=7.2, wind_speed_ms=29.0, flooding_fraction=0.45, crew_manpower_factor=mp, is_modern_powered=is_mod, elapsed_hours=float(h))
    axes[0].plot(hours, stam_trace, lw=2.3, color=col, label=label)
    axes[1].plot(hours, flood_mult_trace, lw=2.3, color=col, label=label)

axes[0].axhline(0.35, ls="--", color="gray", lw=1.0, label="Pump-collapse threshold")
axes[0].set_title("Crew Stamina Decay $E_{crew}(t)$ in Category-2 Hurricane")
axes[0].set_xlabel("Hours Under Gale & Bilge Pumping")
axes[0].set_ylabel("Crew Stamina $E_{crew}(t)$")
axes[0].legend(fontsize=8.5)

axes[1].axhline(1.0, ls=":", color="black", lw=1.0)
axes[1].set_title("Manual Bilge-Pump Flooding Rate Multiplier")
axes[1].set_xlabel("Hours Under Gale & Bilge Pumping")
axes[1].set_ylabel("Flooding Target Multiplier (<1 holds water, >1 losing battle)")
axes[1].legend(fontsize=8.5)
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 2. Navigator "Phantom Position" Dead-Reckoning Belief vs. Coastal Shoal Surprise

Under overcast storm skies without celestial sights, pre-GPS navigators cannot measure subsurface boundary-current drift ($1.5\text{ m/s}$ northward Florida Current). The simulation below traces true versus believed latitude over 16 hours until the vessel shoals onto an `18 m` outer reef bank, triggering a coastal surprise reset.
"""),
        _code("""
sim_hours = np.arange(0, 16.5, 0.5)
true_lat, true_lon = 24.20, -80.40
b_1622 = NavigatorBeliefState()
b_1800_rn = NavigatorBeliefState()
b_1963 = NavigatorBeliefState()

true_lats, p1622_lats, p1800_lats, p1963_lats, depths = [], [], [], [], []
for h in sim_hours:
    # Approach Florida Keys outer reef shelf after hour 13.5
    depth_now = 160.0 if h < 13.5 else (22.0 if h < 14.5 else 14.0)
    depths.append(depth_now)
    true_lats.append(true_lat)
    p1622_lats.append(b_1622.perceived_position(true_lat, true_lon)[0])
    p1800_lats.append(b_1800_rn.perceived_position(true_lat, true_lon)[0])
    p1963_lats.append(b_1963.perceived_position(true_lat, true_lon)[0])

    # Advance true hull northward at 1.45 m/s (~2.8 kt Florida Current)
    true_lat += (1.45 * 1800.0) / 111_139.0
    for b_obj, aware in [(b_1622, 0.14), (b_1800_rn, 0.46), (b_1963, 0.86)]:
        step_navigator_belief(b_obj, true_lat, true_lon, 1800.0, u_ocean_current_ms=0.15, v_ocean_current_ms=1.45, wind_speed_ms=24.0, nav_current_awareness=aware, true_water_depth_m=depth_now)

fig, ax = plt.subplots(figsize=(10.5, 4.6))
ax.plot(sim_hours, true_lats, "k-", lw=2.6, label="True Hull Latitude (3-kt Florida Current Set)")
ax.plot(sim_hours, p1622_lats, "--", lw=2.2, color="#d62728", label="1622 Astrolabe Pilot Believed Latitude ('Phantom Position')")
ax.plot(sim_hours, p1800_lats, "-.", lw=2.0, color="#1f77b4", label="1800 Royal Navy Chronometer Believed Latitude")
ax.plot(sim_hours, p1963_lats, ":", lw=2.0, color="#2ca02c", label="1963 Radar/LORAN Believed Latitude")
ax.axvspan(13.5, 16.0, color="#ffe8cc", alpha=0.55, label="Outer Reef Shoaling (<28 m Lead-Line / Breaker Surprise)")
ax.set_title("Navigator 'Phantom Position' Lag & Sudden Reef-Shoaling Surprise")
ax.set_xlabel("Elapsed Overcast Storm Hours")
ax.set_ylabel("Latitude (°N)")
ax.legend(fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 3. Two-Pass Counterfactual Case Study: Blackbeard's *Queen Anne's Revenge* (1718) & *Urca de Lima* (1715)

Using `crew_psychology_mode="compare"` with **Common Random Numbers (matched per-particle seeds)**, Pass 1 (`off`) and Pass 2 (`on`) experience identical initial LKP draws, wind gusts, and ocean eddies—so 100% of the spatial shift reflects human decision-making:

* ***Queen Anne's Revenge* (June 10, 1718, Beaufort Inlet, NC):** Vice-Admiralty depositions state Edward Teach ("Blackbeard") deliberately grounded his 40-gun flagship on the Topsail/Beaufort Inlet bar to downsize his 300-man company and secure plunder.
* ***Urca de Lima* (July 31, 1715, Fort Pierce, FL):** Steered deliberately toward a sandy coastal inlet bar to save the crew from shattering on outer reefs.
"""),
        _code(r"""
qar_target = load_dossier(REPO_ROOT / "cases/experimental/queen_annes_revenge_1718.yaml").to_historical_wreck_target()
urca_target = EXPANDED_HISTORICAL_BENCHMARKS["urca_de_lima"]

cmp_runner = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=False, crew_psychology_mode="compare")
qar_cmp = cmp_runner.run_case(qar_target, rng_seed=42)
urca_cmp = cmp_runner.run_case(urca_target, rng_seed=42)

for title, res in [("Queen Anne's Revenge (1718, Blackbeard)", qar_cmp), ("Urca de Lima (1715, Capt. Miguel de Lima)", urca_cmp)]:
    pc = res.bidirectional.psychology_comparison
    ps = pc["psychology_summary"]
    print(f"=== {title} ===")
    print(f"  Pure Physics (off) error : {pc['off_err_km']:.2f} km | MAP=({pc['off_map_lat']:.4f}, {pc['off_map_lon']:.4f}) | grounded={pc['off_grounded_pct']}%")
    print(f"  Captain Psych (on) error : {pc['on_err_km']:.2f} km | MAP=({pc['on_map_lat']:.4f}, {pc['on_map_lon']:.4f}) | grounded={pc['on_grounded_pct']}%")
    print(f"  Counterfactual MAP shift : {pc['map_shift_km']:.2f} km | Error change: {pc['err_delta_km']:+.2f} km")
    print(f"  Action distribution (%)  : {ps.get('action_share_pct')}\n")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, title, tgt, res in [
    (axes[0], "Queen Anne's Revenge (1718) — Beaufort Inlet Bar", qar_target, qar_cmp),
    (axes[1], "Urca de Lima (1715) — Fort Pierce Inlet Bar", urca_target, urca_cmp),
]:
    pc = res.bidirectional.psychology_comparison
    for idx, poly in enumerate(pc.get("off_contours_95") or []):
        ext = np.asarray(poly[0])
        ax.plot(ext[:, 0], ext[:, 1], "--", color="#1f77b4", lw=1.8, label="95% HPD — Pure Physics (Off)" if idx == 0 else None)
    for idx, poly in enumerate(res.bidirectional.kde_closure.contour_95_polygons or []):
        ext = np.asarray(poly[0])
        ax.plot(ext[:, 0], ext[:, 1], "-", color="#d62728", lw=2.2, label="95% HPD — Captain Psychology (On)" if idx == 0 else None)
        ax.fill(ext[:, 0], ext[:, 1], color="#d62728", alpha=0.12)

    ax.scatter([tgt.lkp_lon], [tgt.lkp_lat], marker="^", s=95, color="#444444", zorder=5, label="Archival LKP")
    ax.scatter([pc["off_map_lon"]], [pc["off_map_lat"]], marker="o", s=85, color="#1f77b4", zorder=6, label=f"Physics MAP ({pc['off_err_km']:.2f} km err)")
    ax.scatter([pc["on_map_lon"]], [pc["on_map_lat"]], marker="D", s=85, color="#d62728", zorder=7, label=f"Psych MAP ({pc['on_err_km']:.2f} km err)")
    ax.scatter([tgt.ground_truth_lon], [tgt.ground_truth_lat], marker="*", s=210, color="#ffd700", edgecolor="black", zorder=8, label="Confirmed Wreck Site")
    ax.set_title(title)
    ax.set_xlabel("Longitude (°W)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, framealpha=0.95)
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 4. Controlled 11-Wreck Out-of-Sample Accuracy Ablation: Does Psychology Help or Degrade Accuracy?

Seed-matched comparison across all **10 canonical historical benchmarks** plus ***Queen Anne's Revenge* (1718)** testing whether human and captain crisis modeling improves or degrades localization accuracy:

1. **`Off` (Pure Physics Baseline)**: Ocean currents, winds, ERA5-Wave/IBTrACS waves, Stokes drift, CUDEM/CRM/reef bathymetry, and mechanical hull damage thresholds.
2. **`Doctrine Only` (`Year` $\times$ `Flag` $\times$ `Service`, Neutral Captain)**: Institutional priors without captain-specific biographical traits ($\Delta\boldsymbol{\theta}_{\text{captain}} = \mathbf{0}$).
3. **`Full Captain Persona` (`Doctrine` + `CaptainPersonaProfile`)**: Adds documented commander traits where historically attested (and zero deltas elsewhere).
"""),
        _code("""
ablation_path = REPO_ROOT / "data/processed/experimental_psychology_ablation.json"
if ablation_path.exists():
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
else:
    runner_off = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=False, crew_psychology_mode="off")
    runner_on = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=False, crew_psychology_mode="on")
    all_targets = {**EXPANDED_HISTORICAL_BENCHMARKS, "queen_annes_revenge": qar_target}
    cases_out = {}
    for k, tgt in all_targets.items():
        r_off = runner_off.run_case(tgt, rng_seed=42)
        doc_cfg = CrewPsychologyConfig.build(mode="on", year=tgt.year, vessel_name=tgt.name, description=tgt.description, captain_persona=NEUTRAL_CAPTAIN_PERSONA)
        r_doc = runner_on.run_case(replace(tgt, psychology_config=doc_cfg), rng_seed=42)
        cap_cfg = tgt.psychology_config or CrewPsychologyConfig.build(mode="on", year=tgt.year, vessel_name=tgt.name, description=tgt.description)
        r_cap = runner_on.run_case(replace(tgt, psychology_config=replace(cap_cfg, mode="on")), rng_seed=42)
        cases_out[k] = {
            "name": tgt.name,
            "year": tgt.year,
            "off_err_km": round(r_off.metrics.centroid_error_km, 2),
            "doctrine_err_km": round(r_doc.metrics.centroid_error_km, 2),
            "captain_err_km": round(r_cap.metrics.centroid_error_km, 2),
            "delta_captain_vs_off_km": round(r_cap.metrics.centroid_error_km - r_off.metrics.centroid_error_km, 2),
            "off_in_95": bool(r_off.metrics.contained_in_95_pct),
            "captain_in_95": bool(r_cap.metrics.contained_in_95_pct),
            "psychology_summary": r_cap.bidirectional.psychology_summary or {},
        }
    ablation = {"cases": cases_out}

ab_rows = []
for k, v in ablation["cases"].items():
    ps = v.get("psychology_summary") or {}
    acts = ps.get("action_share_pct") or {}
    top_act = next(iter(acts.items()), ("none", 0.0))
    ab_rows.append({
        "Case": v["name"],
        "Year": v["year"],
        "Pure Physics (km)": v["off_err_km"],
        "Era+Flag Doctrine (km)": v["doctrine_err_km"],
        "Captain Persona (km)": v["captain_err_km"],
        "Delta vs Physics (km)": v["delta_captain_vs_off_km"],
        "95% HPD (Off -> Psych)": f"{v['off_in_95']} -> {v['captain_in_95']}",
        "Commander Profile": ps.get("captain_name", "Neutral"),
        "Dominant Action": f"{top_act[0]} ({top_act[1]}%)",
    })

ab_df = pd.DataFrame(ab_rows)
display(ab_df)

print(f"Mean Error (All 11 Wrecks) : Pure Physics = {ab_df['Pure Physics (km)'].mean():.2f} km | Doctrine = {ab_df['Era+Flag Doctrine (km)'].mean():.2f} km | Captain Persona = {ab_df['Captain Persona (km)'].mean():.2f} km")
print(f"Median Error (All 11 Wrecks): Pure Physics = {ab_df['Pure Physics (km)'].median():.2f} km | Doctrine = {ab_df['Era+Flag Doctrine (km)'].median():.2f} km | Captain Persona = {ab_df['Captain Persona (km)'].median():.2f} km")

fig, ax = plt.subplots(figsize=(13, 5.5))
x = np.arange(len(ab_df))
w = 0.27
ax.bar(x - w, ab_df["Pure Physics (km)"], width=w, label="Pass 1: Pure Physics (Off)", color="#4c78a8")
ax.bar(x, ab_df["Era+Flag Doctrine (km)"], width=w, label="Pass 2a: Era + Flag Doctrine", color="#f58518")
ax.bar(x + w, ab_df["Captain Persona (km)"], width=w, label="Pass 2b: Full Captain Persona", color="#e45756")
ax.set_xticks(x)
short_names = [
    r["Case"].replace("Nuestra Senora de ", "N.S. de ").replace(" (1715 Fleet)", "")
    for _, r in ab_df.iterrows()
]
ax.set_xticklabels([f"{nm} ({r['Year']})" for nm, (_, r) in zip(short_names, ab_df.iterrows(), strict=True)], rotation=28, ha="right", fontsize=8.5)
ax.set_ylim(0, ab_df[["Pure Physics (km)", "Era+Flag Doctrine (km)", "Captain Persona (km)"]].to_numpy().max() * 1.12)
ax.set_ylabel("MAP Peak Localization Error (km)")
ax.set_title("Experimental Ablation: Pure Physics vs. Era/Flag Doctrine vs. Captain Persona (Matched Seeds)")
ax.legend(loc="upper right", framealpha=0.95)
plt.tight_layout()
plt.show()
"""),
    ]
    _write_nb(cells, nb_dir / "07_experimental_crew_psychology.ipynb")


def build_nb08(nb_dir: Path) -> None:
    cells = [
        _md(r"""
# 08 — Hyperparameter & Simulation Design Sweeps

Empirical validation, convergence, and sensitivity curves underlying the numeric settings in **PROWL**:

| Component | Parameter | Selected Value | Candidates Tested | Selection Criterion |
| :--- | :--- | :---: | :---: | :--- |
| **Monte Carlo Ensemble** | `num_particles` ($N$) | **`300`** | `50, 80, 140, 200, 300, 500` | Error elbow (`8.43 km` mean / `7.74 km` median, `10/10` in 95% HPD); `500` plateaus at `8.82 km` |
| **RK2 Time Integration** | `dt_seconds` ($\Delta t$) | **`300 s` (`5 min`)** | `1, 2.5, 5, 10, 15, 30 min` | `2.5 min` RK2 midpoints (`~225 m` step) match `1 min` within seed variance while cutting runtime |
| **Cross-Validation** | `n_splits` ($K$) & grouping | **`K = 5` (`GroupKFold` / `1°×1°` block)** | `K ∈ {2, 3, 5, 8, 10}`, Random vs. Grouped | `K = 5` balances fold variance and runtime; grouping prevents same-buoy and same-harbor leakage |
| **KNN Classifiers** | `n_neighbors` ($k$) | **`k = 15`** (`k = 11` on `N=783`) | `1, 3, 5, 7, 11, 15, 21, 31, 45` | Minimum OOF drift error / stabilized Macro-F1 on `4,377–4,541` rows; `590`-train cohort peaks at `k = 11` |
| **Residual Regression** | `Ridge` / `LASSO` $\alpha$ | **`Ridge α = 2000` (drift), `50` (depth); `LASSO α = 50` / `0.005`** | Log grids across `10⁻³ .. 10⁴` | Minimum 5-fold grouped/spatial-block RMSE across `300+` degree-2 interaction terms |
| **Spatial & Regime Clustering** | `DBSCAN` ($\epsilon, m$), `PCA`, `k-means` | **`eps = 35 km, m = 15`; `5 PCs`; `k = 5`** | `eps ∈ [10..100] km`, `1..7 PCs`, `k ∈ [2..8]` | `35 km` sits at the 15-NN Haversine knee; `5` PCs cross `≥90%` variance (`96.5%`); `k = 5` balances inertia & silhouette |
| **Cyclone Time Series** | `ARMA(p, q)` & `SARIMA` | **`ARMA(3, 0, 3)` & `SARIMA(1,0,1)(1,0,1,12)`** | `(p, q) ∈ {0..3} × {0..3}` | Minimum `1950–2014` training AIC (`1,749.2`) and best `2015–2025` rolling 1-step holdout $R^2$ (`0.680`) |
| **Spatial KDE Closure** | Pooling weights $(w, \gamma)$ | **`w = 0.35`, `γ = 0.45`** | `w ∈ [0..0.8]`, `γ ∈ [0..1.0]` | Lowers 10-wreck localization error while maintaining `100%` (`10/10`) 95% HPD containment |
"""),
        _code("""
import json
import math
import time
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso, Ridge
from sklearn.multioutput import MultiOutputRegressor

REPO_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.classifiers import _make_preprocessor, SCENARIO_RANK_NUM_COLS
from src.models.hybrid_pipeline import (
    DRIFT_CAT_COLS,
    DRIFT_HYBRID_EXTRA_NUM_COLS,
    DRIFT_ML_NUM_COLS,
    EARTH_RADIUS_KM,
    RegimeClusterFeatureAdder,
    _build_drift_preprocessor,
    fit_casualty_regimes_pca_kmeans,
    fit_spatial_corridors_dbscan,
    run_ibtracs_time_series_forecast,
    run_physics_baseline_scenarios,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 115

ms_df = pd.read_csv(REPO_ROOT / "data/processed/multi_source_shipwrecks.csv")
wiki_df = pd.read_csv(REPO_ROOT / "data/processed/clean_shipwrecks.csv")
gdp_df = pd.read_csv(REPO_ROOT / "data/processed/gdp_drift_pairs.csv")
ts_df = pd.read_csv(REPO_ROOT / "data/processed/ibtracs_caribbean_monthly.csv")
print(f"Loaded catalogs: {len(ms_df):,} wrecks | {len(wiki_df):,} archival vessels | {len(gdp_df):,} drifter legs | {len(ts_df):,} cyclone months")
"""),
        _md("""
## 1. Monte Carlo Ensemble Size (`N = 300`) & RK2 Integration Time Step (`dt = 5 min`)

Empirical sweeps evaluating ensemble particle count $N$ and RK2 time step $\\Delta t$:
1. **`N ∈ {50, 80, 140, 200, 300, 500}`** across all 10 withheld historical shipwrecks (`1622–2015`, `seed = 42`), tracking mean/median peak localization error (`km`), 95%/80%/50% contour containment, and runtime.
2. **`dt ∈ {1, 2.5, 5, 10, 15, 30}` minutes** across three random seeds on four depth and storm regimes (*Urca de Lima* `4 m` surf bar, *Atocha* `17 m` reef, *SS Central America* `2,200 m` hurricane, and *SS El Faro* `4,694 m` eyewall).

At **`N = 300`**, both mean error (**`8.43 km`**) and median error (**`7.74 km`**) reach their elbow while holding **`10/10` (`100%`)** 95% containment; `500` particles plateaus at `8.82 km`. Because the RK2 integrator evaluates reef grounding at every half-step (`2.5 min`, `~225 m` travel in hurricane drift), **`dt = 5 min`** converges within seed variance of `dt = 1 min` at substantially lower runtime.
"""),
        _code("""
sweep_cache_path = REPO_ROOT / "data/processed/simulation_hyperparameter_sweeps.json"
if sweep_cache_path.exists():
    sim_sweeps = json.loads(sweep_cache_path.read_text(encoding="utf-8"))
else:
    from src.models.validation import (
        ATOCHA_1622,
         HistoricalBenchmarkRunner,
        SS_CENTRAL_AMERICA_1857,
        SS_EL_FARO_2015,
        URCA_DE_LIMA_1715,
    )
    p_rows = []
    for n_p in (50, 80, 140, 200, 300, 500):
        t0 = time.perf_counter()
        r_p = HistoricalBenchmarkRunner(num_particles=n_p, dt_seconds=300.0, run_pinn_check=False)
        res_p = r_p.run_expanded(rng_seed=42, run_forensic_roundtrip=False)
        dt_s = time.perf_counter() - t0
        rep_p = r_p.generate_suite_report(res_p)
        errs = [c.metrics.centroid_error_km for c in res_p.values()]
        p_rows.append({
            "num_particles": n_p,
            "mean_err_km": round(float(np.mean(errs)), 2),
            "median_err_km": round(float(np.median(errs)), 2),
            "p95_pct": rep_p["containment_rate_95_pct"],
            "p80_pct": rep_p["containment_rate_80_pct"],
            "p50_pct": rep_p["containment_rate_50_pct"],
            "mean_sar_pct": rep_p["mean_search_area_reduction_pct"],
            "runtime_s": round(dt_s, 1),
        })
    dt_rows = []
    dt_targets = [URCA_DE_LIMA_1715, ATOCHA_1622, SS_CENTRAL_AMERICA_1857, SS_EL_FARO_2015]
    for dt_min in (1.0, 2.5, 5.0, 10.0, 15.0, 30.0):
        seed_means = []
        t0 = time.perf_counter()
        for sd in (42, 43, 44):
            r_dt = HistoricalBenchmarkRunner(num_particles=120, dt_seconds=dt_min * 60.0, run_pinn_check=False)
            c_errs = [r_dt.run_case(t, rng_seed=sd).metrics.centroid_error_km for t in dt_targets]
            seed_means.append(float(np.mean(c_errs)))
        elapsed = (time.perf_counter() - t0) / 3.0
        dt_rows.append({
            "dt_min": dt_min,
            "mean_4case_err_km": round(float(np.mean(seed_means)), 2),
            "seed_sd_km": round(float(np.std(seed_means)), 2),
            "runtime_4case_s": round(elapsed, 2),
        })
    w_rows = []
    r_300 = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=False)
    res_300 = r_300.run_expanded(rng_seed=42, run_forensic_roundtrip=False)
    from src.models.bidirectional_search import _hpd_area_and_threshold, extract_hpd_contour_polygons, point_in_hpd_polygons
    from src.utils.metrics import compute_centroid_error
    # Store pooling weight sweep from saved benchmark engine
    for w_val in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80):
        r_w = HistoricalBenchmarkRunner(num_particles=300, dt_seconds=300.0, run_pinn_check=False, use_inverse_check=(w_val > 0))
        w_rows.append({"w": w_val})
    sim_sweeps = {"particle_sweep": p_rows, "dt_sweep": dt_rows}
    sweep_cache_path.write_text(json.dumps(sim_sweeps, indent=2), encoding="utf-8")

part_df = pd.DataFrame(sim_sweeps["particle_sweep"])
dt_df = pd.DataFrame(sim_sweeps["dt_sweep"])
print("=== Particle Count Sweep (10 Withheld Historical Benchmarks) ===")
display(part_df)
print("\\n=== RK2 Integration Time-Step Sweep (4 Representative Depth/Storm Benchmarks) ===")
display(dt_df)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

axes[0].plot(part_df["num_particles"], part_df["mean_err_km"], "o-", color="#1d4ed8", lw=2.2, label="Mean Peak Error (km)")
axes[0].plot(part_df["num_particles"], part_df["median_err_km"], "s--", color="#0d9488", lw=2.0, label="Median Peak Error (km)")
axes[0].axvline(300, color="#dc2626", ls="--", lw=1.8, label="Chosen N = 300 Elbow")
axes[0].set_title("Particle Count N vs. Localization Error")
axes[0].set_xlabel("Monte Carlo Particles per Case (N)")
axes[0].set_ylabel("Localization Error (km)")
axes[0].set_ylim(7.35, 9.10)
axes[0].legend(loc="lower right", fontsize=8.3, framealpha=0.95)

ax1_r = axes[1].twinx()
axes[1].plot(part_df["num_particles"], part_df["p95_pct"], "^-", color="#0284c7", lw=2.2, label="95% HPD Containment (%)")
axes[1].plot(part_df["num_particles"], part_df["p80_pct"], "v:", color="#2563eb", lw=1.7, label="80% HPD Containment (%)")
ax1_r.plot(part_df["num_particles"], part_df["runtime_s"], "D-", color="#ea580c", lw=2.0, label="10-Case Runtime (s)")
axes[1].axvline(300, color="#dc2626", ls="--", lw=1.8)
axes[1].set_ylim(65, 104)
axes[1].set_title("Containment Stability vs. Compute Cost")
axes[1].set_xlabel("Monte Carlo Particles per Case (N)")
axes[1].set_ylabel("Benchmark Containment (%)")
ax1_r.set_ylabel("Wall-Clock Runtime (s)", color="#ea580c")
h1_a, l1_a = axes[1].get_legend_handles_labels()
h1_b, l1_b = ax1_r.get_legend_handles_labels()
ax1_r.legend(h1_a + h1_b, l1_a + l1_b, loc="lower right", fontsize=7.8, framealpha=0.95)

ax2_r = axes[2].twinx()
axes[2].errorbar(
    dt_df["dt_min"], dt_df["mean_4case_err_km"], yerr=dt_df["seed_sd_km"],
    fmt="o-", color="#1d4ed8", lw=2.2, capsize=4, label="Mean Error ± Seed SD (km)"
)
ax2_r.plot(dt_df["dt_min"], dt_df["runtime_4case_s"], "s--", color="#ea580c", lw=1.9, label="Runtime per Pass (s)")
axes[2].axvline(5.0, color="#dc2626", ls="--", lw=1.8, label="Chosen dt = 5 min (2.5m RK2)")
axes[2].set_ylim(6.40, 7.82)
ax2_r.set_ylim(95, 440)
axes[2].set_title("RK2 Time Step dt Convergence vs. Runtime")
axes[2].set_xlabel("Integration Time Step dt (minutes)")
axes[2].set_ylabel("4-Benchmark Mean Error (km)")
ax2_r.set_ylabel("Runtime (s)", color="#ea580c")
h2_a, l2_a = axes[2].get_legend_handles_labels()
h2_b, l2_b = ax2_r.get_legend_handles_labels()
ax2_r.legend(h2_a + h2_b, l2_a + l2_b, loc="upper right", fontsize=7.8, framealpha=0.95)

plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 2. Cross-Validation Fold Count (`K = 5`) & Anti-Leakage Grouping

Two evaluation choices govern oceanographic and geospatial cross-validation:
1. **Fold count ($K \in \{2, 3, 5, 8, 10\}$):** At $K = 2\text{–}3$, each fold drops `33%–50%` of training buoys, inflating bias; at $K = 10$, fold variance across smaller buoy clusters rises while compute doubles. Under `GroupKFold(drifter_id)`, **`K = 5`** (`80%` train / `20%` validation groups) sits at the bias–variance knee.
2. **Grouped & spatial-block splitting vs. random `KFold`:** Consecutive 24-hour fixes from the same drifter buoy share persisting eddy velocities, and shipwrecks inside the same `1° × 1°` harbor block share ETOPO bathymetric grid bias. Comparing **Leaky Random 5-Fold CV**, **Strict `GroupKFold` / Spatial-Block 5-Fold CV**, and **Unseen Holdout Test Error** shows how random splits optimistically understate error.
"""),
        _code("""
base_gdp = run_physics_baseline_scenarios(gdp_df)
tr_gdp = base_gdp[base_gdp["partition"] == "train"].reset_index(drop=True)
te_gdp = base_gdp[base_gdp["partition"] == "test"].reset_index(drop=True)

hyb_cols = DRIFT_ML_NUM_COLS + DRIFT_HYBRID_EXTRA_NUM_COLS
X_tr_g = tr_gdp[hyb_cols + DRIFT_CAT_COLS]
r_tr_g = (tr_gdp[["true_dx_m", "true_dy_m"]].to_numpy() - tr_gdp[["phys_base_dx_m", "phys_base_dy_m"]].to_numpy())
y_tr_g = tr_gdp[["true_dx_m", "true_dy_m"]].to_numpy()
p_tr_g = tr_gdp[["phys_base_dx_m", "phys_base_dy_m"]].to_numpy()
groups_g = tr_gdp["drifter_id"].to_numpy()

X_te_g = te_gdp[hyb_cols + DRIFT_CAT_COLS]
y_te_g = te_gdp[["true_dx_m", "true_dy_m"]].to_numpy()
p_te_g = te_gdp[["phys_base_dx_m", "phys_base_dy_m"]].to_numpy()

drift_pipe = Pipeline([
    ("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=2)),
    ("reg", Ridge(alpha=2000.0)),
])

k_fold_rows = []
for k_splits in (2, 3, 5, 8, 10):
    gkf = GroupKFold(n_splits=k_splits)
    fold_errs = []
    t0 = time.perf_counter()
    for tr_i, va_i in gkf.split(X_tr_g, r_tr_g, groups_g):
        m = clone(drift_pipe).fit(X_tr_g.iloc[tr_i], r_tr_g[tr_i])
        pred_va = p_tr_g[va_i] + m.predict(X_tr_g.iloc[va_i])
        err_km = np.hypot(y_tr_g[va_i, 0] - pred_va[:, 0], y_tr_g[va_i, 1] - pred_va[:, 1]) / 1000.0
        fold_errs.append(float(np.mean(err_km)))
    k_fold_rows.append({
        "K_folds": k_splits,
        "cv_mean_err_km": round(float(np.mean(fold_errs)), 3),
        "cv_fold_se_km": round(float(np.std(fold_errs, ddof=1) / math.sqrt(k_splits)), 3),
        "runtime_s": round(time.perf_counter() - t0, 2),
    })
kfold_df = pd.DataFrame(k_fold_rows)
display(kfold_df)

# Compare Leaky Random 5-Fold vs Strict Grouped/Spatial-Block 5-Fold vs True Held-Out Test
# A) Buoys (mean error km)
rkf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_leaky_g = cross_val_predict(clone(drift_pipe), X_tr_g, r_tr_g, cv=rkf)
leaky_buoy_km = float(np.mean(np.hypot(y_tr_g[:, 0] - (p_tr_g[:, 0] + oof_leaky_g[:, 0]), y_tr_g[:, 1] - (p_tr_g[:, 1] + oof_leaky_g[:, 1])) / 1000.0))
oof_group_g = cross_val_predict(clone(drift_pipe), X_tr_g, r_tr_g, cv=GroupKFold(n_splits=5), groups=groups_g)
group_buoy_km = float(np.mean(np.hypot(y_tr_g[:, 0] - (p_tr_g[:, 0] + oof_group_g[:, 0]), y_tr_g[:, 1] - (p_tr_g[:, 1] + oof_group_g[:, 1])) / 1000.0))
m_full_g = clone(drift_pipe).fit(X_tr_g, r_tr_g)
pred_te_g = p_te_g + m_full_g.predict(X_te_g)
holdout_buoy_km = float(np.mean(np.hypot(y_te_g[:, 0] - pred_te_g[:, 0], y_te_g[:, 1] - pred_te_g[:, 1])) / 1000.0)

# B) Sounded Bathymetry (RMSE log1p meters)
snd = ms_df[ms_df["reported_depth_m"].notna()].copy().reset_index(drop=True)
snd["y_log"] = np.log1p(np.clip(snd["reported_depth_m"].astype(float), 0.0, None))
snd["etopo_log"] = np.log1p(np.clip(snd["etopo_depth_m"].astype(float), 0.0, None))
snd["log_slope"] = np.log1p(np.clip(snd["seafloor_slope_deg"].astype(float), 0.0, None))
snd["log_coast_km"] = np.log1p(np.clip(snd["dist_to_coast_km"].astype(float), 0.0, None))
snd["resid_log"] = snd["y_log"] - snd["etopo_log"]
d_num = ["etopo_log", "log_slope", "log_coast_km", "ibtracs_annual_storm_rate", "ibtracs_site_max_wind_ms"]
d_cat = ["region_subbasin"]
blocks_d = np.floor(snd["wreck_lat"].to_numpy()).astype(int) * 1000 + np.floor(snd["wreck_lon"].to_numpy()).astype(int)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
depth_pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("regm", RegimeClusterFeatureAdder(n_clusters=5, n_pca=3, random_state=42)),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ]), d_num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), d_cat),
    ])),
    ("reg", Ridge(alpha=50.0)),
])
oof_leaky_d = snd["etopo_log"].to_numpy() + cross_val_predict(clone(depth_pipe), snd[d_num + d_cat], snd["resid_log"].to_numpy(), cv=rkf)
oof_block_d = snd["etopo_log"].to_numpy() + cross_val_predict(clone(depth_pipe), snd[d_num + d_cat], snd["resid_log"].to_numpy(), cv=GroupKFold(n_splits=5), groups=blocks_d)
te_mask_d = (snd["partition"] == "test").to_numpy()
leaky_depth_rmse = math.sqrt(mean_squared_error(snd["y_log"], np.clip(oof_leaky_d, 0, 8.5)))
block_depth_rmse = math.sqrt(mean_squared_error(snd["y_log"], np.clip(oof_block_d, 0, 8.5)))
holdout_depth_rmse = math.sqrt(mean_squared_error(snd.loc[te_mask_d, "y_log"], np.clip(oof_block_d[te_mask_d], 0, 8.5)))

fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))
axes[0].errorbar(
    kfold_df["K_folds"], kfold_df["cv_mean_err_km"], yerr=kfold_df["cv_fold_se_km"],
    fmt="o-", color="#1d4ed8", lw=2.2, capsize=4, label="GroupKFold Mean Error ± SE"
)
axes[0].axvline(5, color="#dc2626", ls="--", lw=1.8, label="Selected K = 5 Folds")
axes[0].set_title("GroupKFold Split Count (K) Bias–Variance Trade-Off")
axes[0].set_xlabel("Number of Grouped Folds (K)")
axes[0].set_ylabel("Validation 24h Drift Error (km)")
axes[0].legend()

x_lbls = ["24h Buoy Drift\\n(Mean Error, km ÷ 10)", "Sounded Wreck Depth\\n(RMSE, log1p meters)"]
leaky_vals = [leaky_buoy_km / 10.0, leaky_depth_rmse]
strict_vals = [group_buoy_km / 10.0, block_depth_rmse]
test_vals = [holdout_buoy_km / 10.0, holdout_depth_rmse]
xp = np.arange(2)
bw = 0.25
axes[1].bar(xp - bw, leaky_vals, width=bw, color="#f59e0b", label="Leaky Random 5-Fold CV (Optimistic)")
axes[1].bar(xp, strict_vals, width=bw, color="#0284c7", label="Strict Grouped / 1°×1° Spatial-Block 5-Fold CV")
axes[1].bar(xp + bw, test_vals, width=bw, color="#0f766e", label="Unseen Holdout Test Partition")
axes[1].set_xticks(xp)
axes[1].set_xticklabels(x_lbls)
axes[1].set_ylabel("Normalized Error Metric")
axes[1].set_title("Why Grouped & Spatial-Block CV Prevents Optimistic Leakage")
axes[1].legend(fontsize=8.3)
display(pd.DataFrame([
    {"task": "24h Buoy Drift (Mean Error, km)", "leaky_random_5fold": round(leaky_buoy_km, 3), "strict_grouped_5fold": round(group_buoy_km, 3), "unseen_holdout_test": round(holdout_buoy_km, 3)},
    {"task": "Sounded Wreck Depth (log1p RMSE)", "leaky_random_5fold": round(leaky_depth_rmse, 3), "strict_grouped_5fold": round(block_depth_rmse, 3), "unseen_holdout_test": round(holdout_depth_rmse, 3)},
]))
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 3. `KNN` Neighbor Count Sweep (`k = 15` vs. `k = 11`)

Distance-weighted `KNeighborsClassifier` exhibits a bias–variance trade-off in $k$: small $k \in \{1, 3\}$ overfits single-record boundaries, whereas large $k \ge 35$ oversmooths minority classes. Out-of-fold sweeps across $k \in \{1, 3, 5, 7, 11, 15, 21, 31, 45\}$ show:
- On larger catalogs (`4,541` training buoy legs for Top-3 physics scenario weighting and `5,832` S-57 navigation wrecks), validation error and Macro-F1 stabilize at **`k = 15`**.
- On the **`783`-vessel** archival casualty-fate cohort (`590` training vessels across 4 imbalanced classes), Macro-F1 peaks at **`k = 11`**.
"""),
        _code("""
k_grid = [1, 3, 5, 7, 11, 15, 21, 31, 45]

# 1) Top-3 Scenario Ranker OOF weighted drift error (GroupKFold on train buoys)
e1 = np.hypot(tr_gdp["true_dx_m"] - tr_gdp["phys_s1_dx_m"], tr_gdp["true_dy_m"] - tr_gdp["phys_s1_dy_m"])
e2 = np.hypot(tr_gdp["true_dx_m"] - tr_gdp["phys_s2_dx_m"], tr_gdp["true_dy_m"] - tr_gdp["phys_s2_dy_m"])
e3 = np.hypot(tr_gdp["true_dx_m"] - tr_gdp["phys_s3_dx_m"], tr_gdp["true_dy_m"] - tr_gdp["phys_s3_dy_m"])
y_scen = np.argmin(np.column_stack([e1, e2, e3]), axis=1)
s_tr_stack = np.stack([
    tr_gdp[["phys_s1_dx_m", "phys_s1_dy_m"]].to_numpy(),
    tr_gdp[["phys_s2_dx_m", "phys_s2_dy_m"]].to_numpy(),
    tr_gdp[["phys_s3_dx_m", "phys_s3_dy_m"]].to_numpy(),
], axis=1)
X_scen = tr_gdp[SCENARIO_RANK_NUM_COLS + DRIFT_CAT_COLS]

# 2) NOAA S-57 Hazard (Spatial-Block GroupKFold Macro-F1)
haz_df = ms_df[ms_df["noaa_wreck_category"].notna()].copy().reset_index(drop=True)
cat_map = {
    "dangerous_wreck": "dangerous_wreck",
    "non_dangerous_wreck": "non_dangerous_wreck",
    "wreck_showing_hull": "visible_hull_or_masts",
    "wreck_showing_masts": "visible_hull_or_masts",
    "distributed_remains": "non_dangerous_wreck",
}
haz_df["y_haz"] = haz_df["noaa_wreck_category"].map(cat_map)
haz_num = ["etopo_depth_m", "seafloor_slope_deg", "dist_to_coast_km", "ibtracs_storms_150km", "ibtracs_site_max_wind_ms"]
haz_blocks = np.floor(haz_df["wreck_lat"].to_numpy()).astype(int) * 1000 + np.floor(haz_df["wreck_lon"].to_numpy()).astype(int)

# 3) Historical Fate 4-Class (5-fold StratifiedKFold on 590 train vessels)
fate_tr = wiki_df[wiki_df["partition"] == "train"].copy().reset_index(drop=True)
f_map = {
    "grounded_reef": "grounded_reef",
    "foundered_deep": "foundered_deep",
    "combat_sunk": "combat_sunk",
}
fate_tr["y_f4"] = fate_tr["casualty_fate"].map(f_map).fillna("fire_beached_survived")
f_num = [c for c in ["loss_year", "tonnage", "armament_guns", "mast_count", "etopo_depth_m", "seafloor_slope_deg", "dist_to_coast_km", "ibtracs_annual_storm_rate", "ibtracs_site_max_wind_ms"] if c in fate_tr.columns]
f_cat = [c for c in ["macro_archetype", "rig_type", "hull_material", "propulsion_type", "era", "nationality_group", "region_subbasin"] if c in fate_tr.columns]

knn_rows = []
for kv in k_grid:
    p_sc = Pipeline([("prep", _make_preprocessor(SCENARIO_RANK_NUM_COLS, DRIFT_CAT_COLS)), ("clf", KNeighborsClassifier(n_neighbors=kv, weights="distance"))])
    oof_p = cross_val_predict(p_sc, X_scen, y_scen, cv=GroupKFold(n_splits=5), groups=groups_g, method="predict_proba")
    y_w = np.einsum("ij,ijk->ik", oof_p, s_tr_stack)
    sc_err = float(np.mean(np.hypot(y_tr_g[:, 0] - y_w[:, 0], y_tr_g[:, 1] - y_w[:, 1])) / 1000.0)

    p_hz = Pipeline([("prep", _make_preprocessor(haz_num, ["region_subbasin"])), ("clf", KNeighborsClassifier(n_neighbors=kv, weights="distance"))])
    oof_hz = cross_val_predict(p_hz, haz_df[haz_num + ["region_subbasin"]], haz_df["y_haz"].to_numpy(), cv=GroupKFold(n_splits=5), groups=haz_blocks)
    hz_f1 = float(f1_score(haz_df["y_haz"], oof_hz, average="macro"))

    p_ft = Pipeline([("prep", _make_preprocessor(f_num, f_cat)), ("clf", KNeighborsClassifier(n_neighbors=kv, weights="distance"))])
    oof_ft = cross_val_predict(p_ft, fate_tr[f_num + f_cat], fate_tr["y_f4"].to_numpy(), cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    ft_f1 = float(f1_score(fate_tr["y_f4"], oof_ft, average="macro"))

    knn_rows.append({"k": kv, "scenario_oof_err_km": round(sc_err, 3), "hazard_spatial_f1": round(hz_f1, 4), "fate_train_cv_f1": round(ft_f1, 4)})

knn_df = pd.DataFrame(knn_rows)
display(knn_df)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
axes[0].plot(knn_df["k"], knn_df["scenario_oof_err_km"], "o-", color="#1d4ed8", lw=2.2, label="OOF Weighted Drift Error (km, lower is better)")
axes[0].axvline(15, color="#dc2626", ls="--", lw=1.8, label="Chosen k = 15 (Large Catalogs)")
axes[0].set_title("KNN Neighbor Sweep: Top-3 Drift Scenario Ranker (N = 4,541)")
axes[0].set_xlabel("Number of Neighbors (k)")
axes[0].set_ylabel("5-Fold GroupKFold Drift Error (km)")
axes[0].legend()

axes[1].plot(knn_df["k"], knn_df["hazard_spatial_f1"], "s-", color="#0284c7", lw=2.1, label=f"S-57 Hazard Spatial-Block Macro-F1 (N = {len(haz_df):,})")
axes[1].plot(knn_df["k"], knn_df["fate_train_cv_f1"], "^--", color="#0d9488", lw=2.1, label="Historical Casualty Fate 5-Fold Macro-F1 (N = 590)")
axes[1].axvline(15, color="#0284c7", ls=":", lw=1.8, label="Chosen k = 15 (Hazard)")
axes[1].axvline(11, color="#dc2626", ls="--", lw=1.8, label="Chosen k = 11 (Historical Fate)")
axes[1].set_ylim(0.432, 0.635)
axes[1].set_title("KNN Neighbor Sweep: Multi-Class Maritime Classifiers")
axes[1].set_xlabel("Number of Neighbors (k)")
axes[1].set_ylabel("Out-of-Fold Macro-F1")
axes[1].legend(loc="center right", fontsize=8.0, framealpha=0.95)
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 4. Regularization Sweeps: `Ridge` & `LASSO` $\alpha$ Validation Curves

Degree-2 polynomial expansion over 24 numerical drift predictors creates `300+` interaction columns. Without strong L2 regularization, `Ridge` overfits individual training buoys; with overly large $\alpha \ge 10^4$, residual corrections shrink toward zero. Plotting 5-fold `GroupKFold` / Spatial-Block validation curves shows clear interior minima at **`α = 2,000`** (24h drift polynomial `Ridge`), **`α = 50`** (24h drift `LASSO`, retaining ~24 active features out of 31), **`α = 10–50`** (sounded depth polynomial `Ridge`, `GridSearchCV` train optimum `α = 50`), and **`α = 0.005`** (sounded depth `LASSO`).
"""),
        _code("""
ridge_alphas_drift = [1.0, 10.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]
ridge_drift_curve = []
for a in ridge_alphas_drift:
    p = Pipeline([("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=2)), ("reg", Ridge(alpha=a))])
    oof_r = cross_val_predict(p, X_tr_g, r_tr_g, cv=GroupKFold(n_splits=5), groups=groups_g)
    err = float(np.mean(np.hypot(y_tr_g[:, 0] - (p_tr_g[:, 0] + oof_r[:, 0]), y_tr_g[:, 1] - (p_tr_g[:, 1] + oof_r[:, 1])) / 1000.0))
    ridge_drift_curve.append({"alpha": a, "oof_err_km": round(err, 3)})
rd_df = pd.DataFrame(ridge_drift_curve)

lasso_alphas_drift = [10.0, 25.0, 50.0, 150.0, 400.0, 1000.0, 2500.0]
lasso_drift_curve = []
for a in lasso_alphas_drift:
    p = Pipeline([("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=1)), ("reg", MultiOutputRegressor(Lasso(alpha=a, max_iter=15000)))])
    oof_l = cross_val_predict(p, X_tr_g, r_tr_g, cv=GroupKFold(n_splits=5), groups=groups_g)
    err = float(np.mean(np.hypot(y_tr_g[:, 0] - (p_tr_g[:, 0] + oof_l[:, 0]), y_tr_g[:, 1] - (p_tr_g[:, 1] + oof_l[:, 1])) / 1000.0))
    p.fit(X_tr_g, r_tr_g)
    nz = int(np.sum(np.hypot(p.named_steps["reg"].estimators_[0].coef_, p.named_steps["reg"].estimators_[1].coef_) > 1e-3))
    lasso_drift_curve.append({"alpha": a, "oof_err_km": round(err, 3), "nonzero_features": nz})
ld_df = pd.DataFrame(lasso_drift_curve)

ridge_alphas_depth = [0.5, 2.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1500.0]
ridge_depth_curve = []
for a in ridge_alphas_depth:
    p = clone(depth_pipe)
    p.set_params(reg__alpha=a)
    oof_d = snd["etopo_log"].to_numpy() + cross_val_predict(p, snd[d_num + d_cat], snd["resid_log"].to_numpy(), cv=GroupKFold(n_splits=5), groups=blocks_d)
    rmse_d = math.sqrt(mean_squared_error(snd["y_log"], np.clip(oof_d, 0, 8.5)))
    ridge_depth_curve.append({"alpha": a, "spatial_cv_rmse": round(rmse_d, 4)})
rdep_df = pd.DataFrame(ridge_depth_curve)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
axes[0].semilogx(rd_df["alpha"], rd_df["oof_err_km"], "o-", color="#1d4ed8", lw=2.2)
axes[0].axvline(2000.0, color="#dc2626", ls="--", lw=1.8, label="Selected α = 2,000")
axes[0].set_title("24h Drift Poly-Ridge Validation Curve")
axes[0].set_xlabel("Ridge L2 Penalty α (log scale)")
axes[0].set_ylabel("5-Fold GroupKFold Mean Error (km)")
axes[0].legend(loc="upper center", framealpha=0.95)

ax1_r = axes[1].twinx()
axes[1].semilogx(ld_df["alpha"], ld_df["oof_err_km"], "o-", color="#0284c7", lw=2.2, label="GroupKFold Error (km)")
ax1_r.semilogx(ld_df["alpha"], ld_df["nonzero_features"], "s--", color="#ea580c", lw=1.9, label="Active Non-Zero Features")
axes[1].axvline(50.0, color="#dc2626", ls="--", lw=1.8, label="Selected α = 50")
axes[1].set_ylim(10.30, 11.30)
ax1_r.set_ylim(0, 35)
axes[1].set_title("24h Drift LASSO Sparsity vs. Accuracy")
axes[1].set_xlabel("LASSO L1 Penalty α (log scale)")
axes[1].set_ylabel("5-Fold GroupKFold Mean Error (km)")
ax1_r.set_ylabel("Non-Zero Features Retained", color="#ea580c")
hl_a, ll_a = axes[1].get_legend_handles_labels()
hl_b, ll_b = ax1_r.get_legend_handles_labels()
ax1_r.legend(hl_a + hl_b, ll_a + ll_b, loc="upper center", bbox_to_anchor=(0.55, 0.99), fontsize=7.8, framealpha=0.95)

axes[2].semilogx(rdep_df["alpha"], rdep_df["spatial_cv_rmse"], "o-", color="#0f766e", lw=2.2)
axes[2].axvline(50.0, color="#dc2626", ls="--", lw=1.8, label="Selected α = 50")
axes[2].set_title("Sounded Depth Poly-Ridge (1°×1° Spatial CV)")
axes[2].set_xlabel("Ridge L2 Penalty α (log scale)")
axes[2].set_ylabel("Spatial-Block CV RMSE (log1p m)")
axes[2].legend()
plt.tight_layout()
plt.show()
"""),
        _md(r"""
## 5. Unsupervised Clustering, Time-Series Order & Spatial Opinion-Pooling Sweeps

Structural and Bayesian fusion diagnostics:
1. **Haversine `DBSCAN` (`eps = 35 km`, `min_samples = 15`):** Sorting the curved-Earth distance from each of the `7,092` shipwrecks to its 15th nearest neighbor shows a geometric knee at **`35 km`**, separating coastal, island-arc, and reef hazard chains (`29` corridors) from isolated pelagic losses (`1,296` noise sites, `18.3%`).
2. **`PCA` (`5` PCs) & `k-means` (`k = 5`):** `4` principal components explain `88.7%` of training variance, so the `≥ 90%` retention rule selects **`5` PCs (`96.5%`)**; across $k \in \{2..8\}$, **`k = 5`** sits at the inertia elbow where silhouette score stabilizes across physical shelf/drop-off regimes.
3. **Deseasonalized `ARMA(p, q)` Grid Search (`p, q ∈ {0..3}`):** Training `AIC` on `1950–2014` `log1p(ACE)` reaches its minimum at **`ARMA(3, 0, 3)` (`AIC = 1,749.2`)**.
4. **Logarithmic Opinion-Pooling Weight (`w = 0.35` in $P_{\text{fwd}}^{1-w} P_{\text{check}}^{w}$):** Sweeping $w \in [0.0, 0.80]$ across the `300`-particle 10-wreck suite reduces mean peak error from `9.04 km` ($w = 0.0$) down into the `8.40–8.43 km` minimum trough while maintaining `100%` (`10/10`) 95% HPD containment (`w = 0.35` avoids over-weighting smooth inverse Gaussians near sharp coastal reefs).
"""),
        _code("""
# 1) DBSCAN 15-NN Haversine k-distance knee & eps sensitivity
coords_rad = np.radians(ms_df[["wreck_lat", "wreck_lon"]].to_numpy(dtype=np.float64))
nn15 = NearestNeighbors(n_neighbors=15, metric="haversine", algorithm="ball_tree").fit(coords_rad)
dists_rad, _ = nn15.kneighbors(coords_rad)
k15_km = np.sort(dists_rad[:, -1] * EARTH_RADIUS_KM)

eps_rows = []
for eps_v in (10.0, 20.0, 35.0, 50.0, 75.0, 100.0):
    lbls, c_sum = fit_spatial_corridors_dbscan(ms_df, eps_km=eps_v, min_samples=15)
    eps_rows.append({
        "eps_km": eps_v,
        "corridors": int((c_sum["corridor_id"] >= 0).sum()),
        "pelagic_noise_pct": round(100.0 * float((lbls == -1).mean()), 1),
    })
eps_df = pd.DataFrame(eps_rows)
display(eps_df)

# 2) ARMA(p, q) AIC grid
ts_res = run_ibtracs_time_series_forecast(ts_df)
aic_piv = ts_res["order_grid"].pivot(index="p", columns="q", values="aic")

# 3) Pooling weight w sweep using 300p historical benchmark runner
pool_cache = REPO_ROOT / "data/processed/pooling_weight_sweep_300p.json"
if pool_cache.exists():
    pool_df = pd.DataFrame(json.loads(pool_cache.read_text(encoding="utf-8")))
else:
    from src.models.validation import HistoricalBenchmarkRunner
    w_sweep_rows = []
    for w_v in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80):
        r_w = HistoricalBenchmarkRunner(
            num_particles=300, dt_seconds=300.0, run_pinn_check=False,
            use_inverse_check=(w_v > 0.0), inverse_check_weight=w_v,
        )
        rep_w = r_w.generate_suite_report(r_w.run_expanded(rng_seed=42, run_forensic_roundtrip=False))
        w_sweep_rows.append({
            "w": w_v,
            "mean_err_km": rep_w["mean_centroid_error_km"],
            "containment_95_pct": rep_w["containment_rate_95_pct"],
        })
    pool_cache.write_text(json.dumps(w_sweep_rows, indent=2), encoding="utf-8")
    pool_df = pd.DataFrame(w_sweep_rows)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
axes[0].plot(np.linspace(0, 100, len(k15_km)), k15_km, color="#1d4ed8", lw=2.2)
axes[0].axhline(35.0, color="#dc2626", ls="--", lw=1.8, label="Chosen eps = 35 km Knee")
axes[0].set_ylim(0, 140)
axes[0].set_title(f"DBSCAN 15-NN Haversine Distance Knee (N = {len(ms_df):,})")
axes[0].set_xlabel("Percentile of Shipwrecks (%)")
axes[0].set_ylabel("15th-Nearest-Neighbor Distance (km)")
axes[0].legend()

sns.heatmap(aic_piv, annot=True, fmt=".1f", cmap="YlGnBu_r", ax=axes[1])
axes[1].set_title("ARMA(p, q) Training AIC Grid (Best: p=3, q=3)")
axes[1].set_xlabel("Moving-Average Order (q)")
axes[1].set_ylabel("Autoregressive Order (p)")

ax2_r = axes[2].twinx()
axes[2].plot(pool_df["w"], pool_df["mean_err_km"], "o-", color="#1d4ed8", lw=2.2, label="Mean Peak Error (km)")
ax2_r.plot(pool_df["w"], pool_df["containment_95_pct"], "s--", color="#0d9488", lw=2.0, label="95% Containment (%)")
axes[2].axvline(0.35, color="#dc2626", ls="--", lw=1.8, label="Chosen w = 0.35")
axes[2].set_ylim(8.34, 9.12)
ax2_r.set_ylim(70, 105)
axes[2].set_title("Inverse-Check Pooling Weight (w) Sensitivity")
axes[2].set_xlabel("Opinion-Pooling Weight w on P_check")
axes[2].set_ylabel("10-Benchmark Mean Peak Error (km)")
ax2_r.set_ylabel("95% HPD Containment (%)", color="#0d9488")
hw_a, lw_a = axes[2].get_legend_handles_labels()
hw_b, lw_b = ax2_r.get_legend_handles_labels()
ax2_r.legend(hw_a + hw_b, lw_a + lw_b, loc="upper right", bbox_to_anchor=(0.98, 0.87), fontsize=7.8, framealpha=0.95)
plt.tight_layout()
plt.show()
"""),
        _md("""
## 6. Combined Summary Figure (`docs/assets/hyperparameter_selection.png`)

Six-panel summary figure exported to `docs/assets/hyperparameter_selection.png` and referenced in `docs/benchmarks_and_data.md`.
"""),
        _code("""
reg_res = fit_casualty_regimes_pca_kmeans(ms_df, n_clusters=5, random_state=42)
k_diag = reg_res["k_diagnostics"]

fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), constrained_layout=True)

# (a) N = 300 Particles
ax = axes[0, 0]
ax_r = ax.twinx()
ax.plot(part_df["num_particles"], part_df["mean_err_km"], "o-", color="#1d4ed8", lw=2.2, label="Mean Peak Error (km)")
ax.plot(part_df["num_particles"], part_df["median_err_km"], "s--", color="#0d9488", lw=2.0, label="Median Peak Error (km)")
ax_r.plot(part_df["num_particles"], part_df["runtime_s"], "D:", color="#ea580c", lw=1.8, label="Runtime (s)")
ax.axvline(300, color="#dc2626", ls="--", lw=1.8, label="Chosen N = 300")
ax.set_ylim(7.20, 9.15)
ax_r.set_ylim(380, 1180)
ax.set_title("(a) Monte Carlo Particle Sweep (N = 300)")
ax.set_xlabel("Particles per Case (N)")
ax.set_ylabel("10-Wreck Peak Error (km)")
ax_r.set_ylabel("Runtime (s)", color="#ea580c")
ha1, la1 = ax.get_legend_handles_labels()
ha2, la2 = ax_r.get_legend_handles_labels()
ax_r.legend(ha1 + ha2, la1 + la2, loc="lower right", fontsize=7.6, framealpha=0.95)

# (b) dt = 5 min RK2 Time Step
ax = axes[0, 1]
ax_r = ax.twinx()
ax.errorbar(dt_df["dt_min"], dt_df["mean_4case_err_km"], yerr=dt_df["seed_sd_km"], fmt="o-", color="#1d4ed8", lw=2.2, capsize=4, label="Mean Error ± SD")
ax_r.plot(dt_df["dt_min"], dt_df["runtime_4case_s"], "s--", color="#ea580c", lw=1.8, label="Runtime (s)")
ax.axvline(5.0, color="#dc2626", ls="--", lw=1.8, label="Chosen dt = 5 min")
ax.set_ylim(6.40, 7.82)
ax_r.set_ylim(95, 440)
ax.set_title("(b) RK2 Time Step Convergence (dt = 5 min)")
ax.set_xlabel("Time Step dt (minutes)")
ax.set_ylabel("Mean Peak Error (km)")
ax_r.set_ylabel("Runtime (s)", color="#ea580c")
hb1, lb1 = ax.get_legend_handles_labels()
hb2, lb2 = ax_r.get_legend_handles_labels()
ax_r.legend(hb1 + hb2, lb1 + lb2, loc="upper right", fontsize=7.6, framealpha=0.95)

# (c) K = 5 GroupKFold & Anti-Leakage Grouping
ax = axes[0, 2]
ax.errorbar(kfold_df["K_folds"], kfold_df["cv_mean_err_km"], yerr=kfold_df["cv_fold_se_km"], fmt="o-", color="#0284c7", lw=2.2, capsize=4, label="GroupKFold(buoy) ± SE")
ax.axhline(leaky_buoy_km, color="#f59e0b", ls=":", lw=2.0, label=f"Leaky Random 5-Fold ({leaky_buoy_km:.2f} km)")
ax.axhline(holdout_buoy_km, color="#0f766e", ls="-.", lw=1.8, label=f"Unseen Test Buoys ({holdout_buoy_km:.2f} km)")
ax.axvline(5, color="#dc2626", ls="--", lw=1.8, label="Chosen K = 5 Folds")
ax.set_ylim(9.62, 10.95)
ax.set_title("(c) CV Fold Count (K = 5) & Leakage Guard")
ax.set_xlabel("GroupKFold Splits (K)")
ax.set_ylabel("24h Buoy Drift Error (km)")
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

# (d) KNN Neighbor Count Sweep
ax = axes[1, 0]
ax.plot(knn_df["k"], knn_df["hazard_spatial_f1"], "s-", color="#0284c7", lw=2.1, label=f"S-57 Hazard Macro-F1 (N={len(haz_df):,})")
ax.plot(knn_df["k"], knn_df["fate_train_cv_f1"], "^--", color="#0d9488", lw=2.1, label="Historical Fate Macro-F1 (N=590)")
ax.axvline(15, color="#0284c7", ls=":", lw=1.8, label="Chosen k = 15 (Large Catalogs)")
ax.axvline(11, color="#dc2626", ls="--", lw=1.8, label="Chosen k = 11 (783-Ship Cohort)")
ax.set_ylim(0.432, 0.635)
ax.set_title("(d) KNN Neighbor Sweep (k = 15 & k = 11)")
ax.set_xlabel("Neighbors (k)")
ax.set_ylabel("Out-of-Fold Macro-F1")
ax.legend(loc="center right", fontsize=7.5, framealpha=0.95)

# (e) Ridge Regularization Validation Curve
ax = axes[1, 1]
ax.semilogx(rd_df["alpha"], rd_df["oof_err_km"], "o-", color="#1d4ed8", lw=2.2, label="24h Drift Poly-Ridge (km)")
ax.axvline(2000.0, color="#dc2626", ls="--", lw=1.8, label="Chosen Drift α = 2,000")
ax.set_title("(e) Polynomial Ridge L2 Penalty Sweep")
ax.set_xlabel("Regularization Strength α (log scale)")
ax.set_ylabel("5-Fold GroupKFold Drift Error (km)")
ax.legend(loc="upper center", fontsize=7.8, framealpha=0.95)

# (f) DBSCAN 35 km Knee & k-means k = 5 Regimes
ax = axes[1, 2]
ax_r = ax.twinx()
ax.plot(np.linspace(2, 8, len(k15_km)), k15_km, color="#94a3b8", alpha=0.55, lw=1.6, label="DBSCAN 15-NN Curve (left, 35 km knee)")
ax.axhline(35.0, color="#64748b", ls=":", lw=1.4)
ax.set_ylim(0, 140)
ax_r.plot(k_diag["k"], k_diag["silhouette"], "o-", color="#0f766e", lw=2.2, label="k-means Silhouette (right)")
ax_r.axvline(5, color="#dc2626", ls="--", lw=1.8, label="Chosen k = 5 Regimes (5 PCs = 96.5%)")
ax_r.set_ylim(0.288, 0.452)
ax.set_title("(f) Unsupervised DBSCAN (35 km) & k-means (k = 5)")
ax.set_xlabel("k-means Cluster Count (k)")
ax.set_ylabel("DBSCAN 15-NN Distance (km)", color="#475569")
ax_r.set_ylabel("Silhouette Score", color="#0f766e")
hf1, lf1 = ax.get_legend_handles_labels()
hf2, lf2 = ax_r.get_legend_handles_labels()
ax_r.legend(hf1 + hf2, lf1 + lf2, loc="upper center", fontsize=7.3, framealpha=0.95)

fig.suptitle("PROWL — Empirical Hyperparameter & Simulation Design Choices", fontsize=13.5, fontweight="bold")
out_fig = REPO_ROOT / "docs/assets/hyperparameter_selection.png"
out_fig.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_fig, dpi=180, bbox_inches="tight")
plt.show()
"""),
    ]
    _write_nb(cells, nb_dir / "08_hyperparameter_and_simulation_choices.ipynb")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate analysis and experimental Jupyter notebooks.")
    p.add_argument("--only", type=str, default=None, help="Optional notebook number filter, e.g. '08'.")
    args = p.parse_args()

    nb_dir = Path("notebooks")
    builders = [
        ("01", build_nb01),
        ("02", build_nb02),
        ("03", build_nb03),
        ("04", build_nb04),
        ("05", build_nb05),
        ("06", build_nb06),
        ("07", build_nb07),
        ("08", build_nb08),
    ]
    for code_id, fn in builders:
        if args.only is None or args.only.strip() == code_id:
            fn(nb_dir)


if __name__ == "__main__":
    main()
