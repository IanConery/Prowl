"""Climatological-forcing drift residual velocity corrector for forward and reverse drift engines.

Trains a leak-free residual velocity model r(x, m) = (du, dv) [m/s] over observational NOAA
Global Drifter Program (GDP) 24-hour trajectories using only covariates available during
historical shipwreck search (position, calendar month, climatological ocean current, local
bathymetry, surface windage exposure, and active cyclone wind intensity — no GPS buoy speed).

The resulting corrector can be serialized and applied symmetrically inside ForwardDriftSimulator
(+r) and ReverseLagrangianBacktracker (-r) to reduce systematic sub-grid current and windage bias.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.models.hybrid_pipeline import _basin_climatological_current
from src.modules.current import OceanCurrentGrid
from src.modules.data_loaders import DEFAULT_CURRENTS_PATH, load_ocean_currents, resolve_data_path

DEFAULT_DRIFT_RESIDUAL_PATH = "data/processed/drift_residual_model.json"
DEFAULT_GDP_PAIRS_PATH = "data/processed/gdp_drift_pairs.csv"


def _compute_pure_current_baseline(
    gdp_df: pd.DataFrame,
    current_grid: Optional[OceanCurrentGrid] = None,
    use_real_currents: bool = True,
) -> pd.DataFrame:
    """Integrate pure climatological ocean current displacement without adding trade-wind Ekman/Stokes slip.

    Prevents double-counting windage/Ekman/Stokes when ForwardDriftSimulator and ReverseLagrangianBacktracker
    subsequently add vessel-specific leeway, storm Ekman shear, and Stokes drift at simulation runtime.
    """
    grid = current_grid
    if grid is None and use_real_currents:
        cp = resolve_data_path(DEFAULT_CURRENTS_PATH)
        if cp.exists():
            grid = load_ocean_currents(cp)

    out = gdp_df.copy()
    n = len(out)
    s2_dx = np.zeros(n, dtype=np.float64)
    s2_dy = np.zeros(n, dtype=np.float64)
    lats = out["start_lat"].to_numpy(dtype=np.float64)
    lons = out["start_lon"].to_numpy(dtype=np.float64)
    months = out["month"].to_numpy(dtype=int) if "month" in out.columns else np.full(n, 7, dtype=int)
    durs_h = out["duration_hours"].to_numpy(dtype=np.float64)

    n_steps = 8
    for idx in range(n):
        cur_lat = float(lats[idx])
        cur_lon = float(lons[idx])
        m_val = int(months[idx])
        sub_dt = (float(durs_h[idx]) * 3600.0) / n_steps
        dx_acc = 0.0
        dy_acc = 0.0
        for _ in range(n_steps):
            if grid is not None:
                u_c, v_c = grid.sample_velocity_bilinear(
                    cur_lat, cur_lon, month=m_val, fallback=_basin_climatological_current(cur_lat, cur_lon)
                )
            else:
                u_c, v_c = _basin_climatological_current(cur_lat, cur_lon)
            step_dx = u_c * sub_dt
            step_dy = v_c * sub_dt
            dx_acc += step_dx
            dy_acc += step_dy
            cur_lat += step_dy / 111139.0
            cur_lon += step_dx / max(1000.0, 111139.0 * math.cos(math.radians(cur_lat)))
        s2_dx[idx] = dx_acc
        s2_dy[idx] = dy_acc

    out["phys_s2_dx_m"] = s2_dx
    out["phys_s2_dy_m"] = s2_dy
    return out

RESIDUAL_VELOCITY_FEATURES: List[str] = [
    "start_lat",
    "start_lon",
    "season_sin",
    "season_cos",
    "s2_u_ms",
    "s2_v_ms",
    "s2_spd_ms",
    "is_undrogued",
    "etopo_depth_m",
    "seafloor_slope_deg",
    "dist_to_coast_km",
    "active_cyclone_wind_ms",
]


def _extract_feature_matrix(base_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build feature matrix X, residual velocity target y_resid_ms, and S2 displacement matrix."""
    dt_s = base_df["duration_hours"].to_numpy(dtype=np.float64) * 3600.0
    s2_dx = base_df["phys_s2_dx_m"].to_numpy(dtype=np.float64)
    s2_dy = base_df["phys_s2_dy_m"].to_numpy(dtype=np.float64)
    true_dx = base_df["true_dx_m"].to_numpy(dtype=np.float64)
    true_dy = base_df["true_dy_m"].to_numpy(dtype=np.float64)

    s2_u = s2_dx / dt_s
    s2_v = s2_dy / dt_s
    s2_spd = np.hypot(s2_u, s2_v)

    df = base_df.copy()
    df["s2_u_ms"] = s2_u
    df["s2_v_ms"] = s2_v
    df["s2_spd_ms"] = s2_spd

    X = df[RESIDUAL_VELOCITY_FEATURES].to_numpy(dtype=np.float64)
    y_resid = np.column_stack([(true_dx - s2_dx) / dt_s, (true_dy - s2_dy) / dt_s])
    s2_disp = np.column_stack([s2_dx, s2_dy])
    return X, y_resid, s2_disp


class DriftResidualCorrector:
    """Bounded residual velocity corrector (du, dv) [m/s] calibrated on NOAA GDP trajectories."""

    def __init__(
        self,
        backend: str = "ridge",
        max_correction_m_s: float = 0.25,
        random_state: int = 42,
    ) -> None:
        if backend not in ("ridge", "gbdt"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'ridge' or 'gbdt'")
        self.backend = backend
        self.max_correction_m_s = float(max_correction_m_s)
        self.random_state = random_state
        self.feature_cols = list(RESIDUAL_VELOCITY_FEATURES)
        self.pipeline: Optional[Pipeline] = None
        self.is_fitted: bool = False
        self.best_params: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        # Fast closed-form numpy cache for degree-2 Polynomial Ridge or GBDT tree-array inference
        self._fast_medians: Optional[np.ndarray] = None
        self._fast_mean: Optional[np.ndarray] = None
        self._fast_scale: Optional[np.ndarray] = None
        self._fast_powers: Optional[np.ndarray] = None
        self._fast_coef_t: Optional[np.ndarray] = None
        self._fast_intercept: Optional[np.ndarray] = None
        self._gbdt_forests: Optional[List[Dict[str, Any]]] = None

    def _cache_ridge_weights(self) -> None:
        """Extract numpy arrays from fitted Polynomial Ridge pipeline for microsecond inference."""
        if self.backend != "ridge" or self.pipeline is None:
            return
        imp: SimpleImputer = self.pipeline.named_steps["imputer"]
        sc: StandardScaler = self.pipeline.named_steps["scaler"]
        poly: PolynomialFeatures = self.pipeline.named_steps["poly"]
        reg: Ridge = self.pipeline.named_steps["reg"]

        self._fast_medians = np.asarray(imp.statistics_, dtype=np.float64)
        self._fast_mean = np.asarray(sc.mean_, dtype=np.float64)
        self._fast_scale = np.asarray(sc.scale_, dtype=np.float64)
        self._fast_powers = np.asarray(poly.powers_, dtype=np.int64)
        self._fast_coef_t = np.asarray(reg.coef_, dtype=np.float64).T  # shape (n_poly, 2)
        self._fast_intercept = np.asarray(reg.intercept_, dtype=np.float64)  # shape (2,)

    def fit(
        self,
        gdp_df: pd.DataFrame,
        current_grid: Optional[OceanCurrentGrid] = None,
        use_real_currents: bool = True,
        n_splits: int = 5,
    ) -> "DriftResidualCorrector":
        """Fit residual velocity corrector on training buoys using buoy-grouped CV."""
        if "phys_s2_dx_m" not in gdp_df.columns:
            base_df = _compute_pure_current_baseline(
                gdp_df,
                current_grid=current_grid,
                use_real_currents=use_real_currents,
            )
        else:
            base_df = gdp_df.copy()

        has_split = "partition" in base_df.columns and (base_df["partition"] == "test").any()
        train_df = base_df[base_df["partition"] == "train"].reset_index(drop=True) if has_split else base_df.reset_index(drop=True)
        test_df = base_df[base_df["partition"] == "test"].reset_index(drop=True) if has_split else train_df

        X_tr, y_tr, _ = _extract_feature_matrix(train_df)
        X_te, _, s2_te_disp = _extract_feature_matrix(test_df)
        y_te_disp = test_df[["true_dx_m", "true_dy_m"]].to_numpy(dtype=np.float64)
        dt_te = test_df["duration_hours"].to_numpy(dtype=np.float64)[:, None] * 3600.0

        groups = train_df["drifter_id"].to_numpy()
        n_groups = int(len(np.unique(groups)))
        cv = GroupKFold(n_splits=min(n_splits, max(2, n_groups)))

        if self.backend == "ridge":
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("reg", Ridge()),
            ])
            grid = GridSearchCV(
                pipe,
                param_grid={
                    "poly__degree": [1, 2],
                    "reg__alpha": [10.0, 100.0, 500.0, 2000.0],
                },
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            grid.fit(X_tr, y_tr, groups=groups)
            self.pipeline = grid.best_estimator_
            self.best_params = dict(grid.best_params_)
            self._cache_ridge_weights()
        else:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    MultiOutputRegressor(
                        HistGradientBoostingRegressor(
                            max_iter=150,
                            max_depth=4,
                            learning_rate=0.04,
                            l2_regularization=10.0,
                            random_state=self.random_state,
                        )
                    ),
                ),
            ])
            pipe.fit(X_tr, y_tr)
            self.pipeline = pipe
            self.best_params = {"max_depth": 4, "l2_regularization": 10.0}
            self._cache_gbdt_trees()

        self.is_fitted = True

        # Evaluate holdout improvement on unseen buoys
        r_hat_te = self.predict_velocity_correction_batch(X_te)
        pred_te_disp = s2_te_disp + r_hat_te * dt_te

        err_s2 = np.hypot(y_te_disp[:, 0] - s2_te_disp[:, 0], y_te_disp[:, 1] - s2_te_disp[:, 1]) / 1000.0
        err_corr = np.hypot(y_te_disp[:, 0] - pred_te_disp[:, 0], y_te_disp[:, 1] - pred_te_disp[:, 1]) / 1000.0
        r2_s2 = 0.5 * (
            float(r2_score(y_te_disp[:, 0], s2_te_disp[:, 0]))
            + float(r2_score(y_te_disp[:, 1], s2_te_disp[:, 1]))
        )
        r2_corr = 0.5 * (
            float(r2_score(y_te_disp[:, 0], pred_te_disp[:, 0]))
            + float(r2_score(y_te_disp[:, 1], pred_te_disp[:, 1]))
        )
        self.metrics = {
            "backend": self.backend,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_buoys": int(train_df["drifter_id"].nunique()),
            "test_buoys": int(test_df["drifter_id"].nunique()),
            "holdout_s2_mean_err_km": round(float(err_s2.mean()), 3),
            "holdout_corrected_mean_err_km": round(float(err_corr.mean()), 3),
            "holdout_s2_median_err_km": round(float(np.median(err_s2)), 3),
            "holdout_corrected_median_err_km": round(float(np.median(err_corr)), 3),
            "holdout_s2_p95_err_km": round(float(np.percentile(err_s2, 95)), 3),
            "holdout_corrected_p95_err_km": round(float(np.percentile(err_corr, 95)), 3),
            "holdout_s2_r2": round(r2_s2, 4),
            "holdout_corrected_r2": round(r2_corr, 4),
            "max_correction_m_s": self.max_correction_m_s,
        }
        return self

    def _cache_gbdt_trees(self) -> None:
        """Extract pure-Python tree node tables from HistGradientBoostingRegressor for pickle-free JSON persistence."""
        if self.backend != "gbdt" or self.pipeline is None:
            return
        imp: SimpleImputer = self.pipeline.named_steps["imputer"]
        mor: MultiOutputRegressor = self.pipeline.named_steps["reg"]
        self._fast_medians = np.asarray(imp.statistics_, dtype=np.float64)
        forests: List[Dict[str, Any]] = []
        for est in mor.estimators_:
            base_val = float(np.ravel(est._baseline_prediction)[0])
            trees_out: List[List[Dict[str, Any]]] = []
            for iter_preds in est._predictors:
                pred_tree = iter_preds[0]
                nodes_list = [
                    {
                        "val": float(nd["value"]),
                        "feat": int(nd["feature_idx"]),
                        "thr": float(nd["num_threshold"]),
                        "miss_left": bool(nd["missing_go_to_left"]),
                        "left": int(nd["left"]),
                        "right": int(nd["right"]),
                        "leaf": bool(nd["is_leaf"]),
                    }
                    for nd in pred_tree.nodes
                ]
                trees_out.append(nodes_list)
            forests.append({"baseline": base_val, "trees": trees_out})
        self._gbdt_forests = forests

    @staticmethod
    def _eval_cached_gbdt(clean: np.ndarray, forests: List[Dict[str, Any]]) -> np.ndarray:
        n_samples = clean.shape[0]
        out = np.zeros((n_samples, len(forests)), dtype=np.float64)
        for dim_idx, f_spec in enumerate(forests):
            col_pred = np.full(n_samples, float(f_spec["baseline"]), dtype=np.float64)
            for nodes in f_spec["trees"]:
                for s_i in range(n_samples):
                    nid = 0
                    while not nodes[nid]["leaf"]:
                        nd = nodes[nid]
                        v = clean[s_i, nd["feat"]]
                        if math.isnan(v):
                            nid = nd["left"] if nd["miss_left"] else nd["right"]
                        else:
                            nid = nd["left"] if v <= nd["thr"] else nd["right"]
                    col_pred[s_i] += nodes[nid]["val"]
            out[:, dim_idx] = col_pred
        return out

    def predict_velocity_correction_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict bounded residual velocity corrections (N, 2) in m/s."""
        if not self.is_fitted:
            raise RuntimeError("DriftResidualCorrector must be fitted before predicting.")

        arr = np.asarray(X, dtype=np.float64)
        if self.backend == "ridge" and self._fast_coef_t is not None and self._fast_powers is not None:
            # Fast numpy path avoiding sklearn validation overhead inside Monte Carlo loops
            clean = np.where(np.isfinite(arr), arr, self._fast_medians)
            z = (clean - self._fast_mean) / self._fast_scale
            # Compute polynomial terms from powers matrix
            if self._fast_powers.shape[0] == z.shape[1] and int(self._fast_powers.sum(axis=1).max()) == 1:
                phi = z
            else:
                n_samples = z.shape[0]
                n_poly = self._fast_powers.shape[0]
                phi = np.ones((n_samples, n_poly), dtype=np.float64)
                for col_idx in range(z.shape[1]):
                    p = self._fast_powers[:, col_idx]
                    m1 = p == 1
                    m2 = p == 2
                    if np.any(m1):
                        phi[:, m1] *= z[:, col_idx : col_idx + 1]
                    if np.any(m2):
                        phi[:, m2] *= (z[:, col_idx : col_idx + 1] ** 2)
            raw = phi @ self._fast_coef_t + self._fast_intercept
        elif self.pipeline is not None:
            raw = np.asarray(self.pipeline.predict(arr), dtype=np.float64)
        elif self.backend == "gbdt" and self._gbdt_forests is not None and self._fast_medians is not None:
            clean = np.where(np.isfinite(arr), arr, self._fast_medians)
            raw = self._eval_cached_gbdt(clean, self._gbdt_forests)
        else:
            raise RuntimeError("DriftResidualCorrector weights are not initialized.")

        # Clip radial magnitude smoothly so out-of-distribution states never diverge
        mags = np.hypot(raw[:, 0], raw[:, 1])
        limit = self.max_correction_m_s
        scale = np.where(mags > limit, limit / np.maximum(mags, 1e-12), 1.0)
        return raw * scale[:, None]

    def predict_velocity_correction(
        self,
        lat: float,
        lon: float,
        month: Optional[int],
        u_clim: float,
        v_clim: float,
        is_surface_exposed: int = 1,
        water_depth_m: float = 200.0,
        slope_deg: float = 0.5,
        dist_to_coast_km: float = 25.0,
        active_cyclone_wind_ms: float = 0.0,
    ) -> Tuple[float, float]:
        """Predict bounded residual velocity correction (du_m_s, dv_m_s) at a single point."""
        m = int(month) if month is not None else 7
        angle = 2.0 * math.pi * ((m - 0.5) / 12.0)
        row = np.array([[
            float(lat),
            float(lon),
            math.sin(angle),
            math.cos(angle),
            float(u_clim),
            float(v_clim),
            math.hypot(float(u_clim), float(v_clim)),
            float(is_surface_exposed),
            float(max(0.0, water_depth_m)),
            float(max(0.0, slope_deg)),
            float(max(0.0, dist_to_coast_km)),
            float(max(0.0, active_cyclone_wind_ms)),
        ]], dtype=np.float64)
        out = self.predict_velocity_correction_batch(row)
        return float(out[0, 0]), float(out[0, 1])

    def save(self, filepath: str | Path = DEFAULT_DRIFT_RESIDUAL_PATH) -> Path:
        """Serialize fitted corrector parameters to safe UTF-8 JSON (zero pickle)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "ridge" and self._fast_coef_t is None and self.pipeline is not None:
            self._cache_ridge_weights()
        elif self.backend == "gbdt" and self._gbdt_forests is None and self.pipeline is not None:
            self._cache_gbdt_trees()
        payload: Dict[str, Any] = {
            "format_version": 2,
            "backend": self.backend,
            "max_correction_m_s": float(self.max_correction_m_s),
            "random_state": int(self.random_state),
            "feature_cols": list(self.feature_cols),
            "is_fitted": bool(self.is_fitted),
            "best_params": dict(self.best_params),
            "metrics": dict(self.metrics),
            "medians": self._fast_medians.tolist() if self._fast_medians is not None else None,
            "ridge": (
                {
                    "mean": self._fast_mean.tolist(),
                    "scale": self._fast_scale.tolist(),
                    "powers": self._fast_powers.tolist(),
                    "coef_t": self._fast_coef_t.tolist(),
                    "intercept": self._fast_intercept.tolist(),
                }
                if (
                    self.backend == "ridge"
                    and self._fast_mean is not None
                    and self._fast_scale is not None
                    and self._fast_powers is not None
                    and self._fast_coef_t is not None
                    and self._fast_intercept is not None
                )
                else None
            ),
            "gbdt": self._gbdt_forests if self.backend == "gbdt" else None,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, filepath: str | Path = DEFAULT_DRIFT_RESIDUAL_PATH) -> "DriftResidualCorrector":
        """Deserialize fitted corrector from safe UTF-8 JSON."""
        path = resolve_data_path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Drift residual model not found: {path}")
        obj = json.loads(path.read_text(encoding="utf-8"))
        model = cls(
            backend=str(obj["backend"]),
            max_correction_m_s=float(obj["max_correction_m_s"]),
            random_state=int(obj.get("random_state", 42)),
        )
        model.feature_cols = list(obj.get("feature_cols", RESIDUAL_VELOCITY_FEATURES))
        model.is_fitted = bool(obj.get("is_fitted", True))
        model.best_params = dict(obj.get("best_params", {}))
        model.metrics = dict(obj.get("metrics", {}))
        if obj.get("medians") is not None:
            model._fast_medians = np.asarray(obj["medians"], dtype=np.float64)
        ridge_d = obj.get("ridge")
        if ridge_d is not None:
            model._fast_mean = np.asarray(ridge_d["mean"], dtype=np.float64)
            model._fast_scale = np.asarray(ridge_d["scale"], dtype=np.float64)
            model._fast_powers = np.asarray(ridge_d["powers"], dtype=np.int64)
            model._fast_coef_t = np.asarray(ridge_d["coef_t"], dtype=np.float64)
            model._fast_intercept = np.asarray(ridge_d["intercept"], dtype=np.float64)
        if obj.get("gbdt") is not None:
            model._gbdt_forests = list(obj["gbdt"])
        return model


def train_and_save_drift_residual_corrector(
    gdp_csv: str | Path = DEFAULT_GDP_PAIRS_PATH,
    output_path: str | Path = DEFAULT_DRIFT_RESIDUAL_PATH,
    backend: str = "ridge",
    max_correction_m_s: float = 0.25,
) -> DriftResidualCorrector:
    """Train DriftResidualCorrector on cached NOAA GDP drift legs and serialize to disk."""
    csv_path = resolve_data_path(gdp_csv)
    gdp_df = pd.read_csv(csv_path)
    model = DriftResidualCorrector(backend=backend, max_correction_m_s=max_correction_m_s)
    model.fit(gdp_df, use_real_currents=True, n_splits=5)
    model.save(output_path)
    return model


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train and save the climatological drift residual velocity corrector.")
    parser.add_argument("--gdp-csv", default=DEFAULT_GDP_PAIRS_PATH)
    parser.add_argument("--out", default=DEFAULT_DRIFT_RESIDUAL_PATH)
    parser.add_argument("--backend", choices=["ridge", "gbdt"], default="ridge")
    parser.add_argument("--max-correction", type=float, default=0.25)
    args = parser.parse_args(argv)

    model = train_and_save_drift_residual_corrector(
        gdp_csv=args.gdp_csv,
        output_path=args.out,
        backend=args.backend,
        max_correction_m_s=args.max_correction,
    )
    print(f"Saved drift residual corrector -> {args.out}")
    print("Holdout metrics:", model.metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
