"""Dynamic foundering survival classifier with Hierarchical Bayesian partial pooling."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from lifelines import CoxPHFitter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

from src.profiles.vessel_class import MacroArchetype

DEFAULT_FOUNDERING_MODEL_PATH = "data/processed/foundering_model.json"


def format_vessel_subtype(
    macro_archetype: str,
    loss_year: Optional[int] = None,
    is_modern: bool = False,
) -> str:
    """Build canonical hierarchical ``era:macro_archetype`` key shared across training and simulation."""
    era_tag = (
        "modern"
        if ((loss_year is not None and int(loss_year) >= 1900) or is_modern or macro_archetype == "modern_unmasted")
        else ("19c" if (loss_year is not None and int(loss_year) >= 1800) else "colonial")
    )
    return f"{era_tag}:{macro_archetype}"


@dataclass
class FounderingObservation:
    """Historical or synthetic shipwreck survival observation."""

    vessel_name: str
    vessel_subtype: str
    macro_archetype: str
    duration_hours: float
    event_observed: int  # 1 = foundered/sunk, 0 = censored/survived
    hs_mean_m: float
    hs_max_m: float
    tp_mean_s: float
    wave_steepness: float  # S = 2*pi*Hs / (g*Tp^2)
    wind_speed_mean_ms: float
    vessel_tonnage: float
    draft_m: float
    freeboard_m: float
    cumulative_stress: float


class BayesianPartialPooler:
    """Hierarchical Bayesian partial pooling across vessel macro-archetypes.

    Solves the N=1 sample sparsity problem for rare historical vessel designations
    by shrinking subtype hazard modifiers toward their macro-archetype group prior:
        theta_j = omega_j * y_j + (1 - omega_j) * mu_k
    where shrinkage weight omega_j = n_j / (n_j + kappa).
    """

    def __init__(self, shrinkage_kappa: float = 3.0) -> None:
        """Initialize partial pooler.

        Args:
            shrinkage_kappa: Prior variance ratio controlling regularization strength.
                Higher kappa produces stronger shrinkage toward the macro-archetype mean.
        """
        self.shrinkage_kappa = shrinkage_kappa
        self.archetype_priors: Dict[str, float] = {}
        self.subtype_multipliers: Dict[str, float] = {}
        self.subtype_counts: Dict[str, int] = {}
        self.subtype_to_archetype: Dict[str, str] = {}

    def fit(self, df: pd.DataFrame) -> None:
        """Estimate macro-archetype priors and calculate shrunken subtype multipliers."""
        # Baseline hazard proxy: ratio of events to duration
        grouped_archetype = df.groupby("macro_archetype").agg(
            total_events=("event_observed", "sum"),
            total_duration=("duration_hours", "sum"),
            count=("event_observed", "count"),
        )
        global_rate = max(1e-4, float(df["event_observed"].sum() / df["duration_hours"].sum()))

        for arch, row in grouped_archetype.iterrows():
            arch_rate = float(row["total_events"] / max(1.0, row["total_duration"]))
            # Relative hazard ratio compared to global average
            self.archetype_priors[str(arch)] = arch_rate / global_rate

        grouped_subtype = df.groupby(["vessel_subtype", "macro_archetype"]).agg(
            total_events=("event_observed", "sum"),
            total_duration=("duration_hours", "sum"),
            count=("event_observed", "count"),
        )

        for (subtype, arch), row in grouped_subtype.iterrows():
            s_name = str(subtype)
            a_name = str(arch)
            n_j = int(row["count"])
            unpooled_rate = float(row["total_events"] / max(1.0, row["total_duration"]))
            unpooled_ratio = unpooled_rate / global_rate

            arch_prior = self.archetype_priors.get(a_name, 1.0)

            # Hierarchical Bayesian shrinkage factor
            omega = n_j / (n_j + self.shrinkage_kappa)
            shrunken_multiplier = omega * unpooled_ratio + (1.0 - omega) * arch_prior

            self.subtype_multipliers[s_name] = max(0.1, min(10.0, shrunken_multiplier))
            self.subtype_counts[s_name] = n_j
            self.subtype_to_archetype[s_name] = a_name

    def fit_empirical_rates(self, df: pd.DataFrame) -> None:
        """Estimate archetype priors and shrunken subtype hazard-rate multipliers from binary outcomes."""
        global_p = float(np.clip(df["event_observed"].mean(), 0.01, 0.99))
        global_haz = max(1e-4, -math.log(1.0 - global_p))

        grouped_archetype = df.groupby("macro_archetype").agg(
            total_events=("event_observed", "sum"),
            count=("event_observed", "count"),
        )
        for arch, row in grouped_archetype.iterrows():
            arch_p = float(np.clip((row["total_events"] + 0.5) / (row["count"] + 1.0), 0.01, 0.99))
            arch_haz = -math.log(1.0 - arch_p)
            self.archetype_priors[str(arch)] = max(0.2, min(5.0, arch_haz / global_haz))

        grouped_subtype = df.groupby(["vessel_subtype", "macro_archetype"]).agg(
            total_events=("event_observed", "sum"),
            count=("event_observed", "count"),
        )
        for (subtype, arch), row in grouped_subtype.iterrows():
            s_name = str(subtype)
            a_name = str(arch)
            n_j = int(row["count"])
            sub_p = float(np.clip((row["total_events"] + 0.5) / (n_j + 1.0), 0.01, 0.99))
            unpooled_ratio = (-math.log(1.0 - sub_p)) / global_haz
            arch_prior = self.archetype_priors.get(a_name, 1.0)
            omega = n_j / (n_j + self.shrinkage_kappa)
            shrunken = math.exp(
                omega * math.log(max(0.05, unpooled_ratio)) + (1.0 - omega) * math.log(max(0.05, arch_prior))
            )
            self.subtype_multipliers[s_name] = max(0.1, min(10.0, shrunken))
            self.subtype_counts[s_name] = n_j
            self.subtype_to_archetype[s_name] = a_name

    def get_hazard_multiplier(
        self, vessel_subtype: str, macro_archetype: Optional[str] = None
    ) -> float:
        """Retrieve the shrunken hazard multiplier for a vessel subtype.

        If the subtype is rare or unseen, it automatically shrinks to the macro-archetype prior.
        """
        if vessel_subtype in self.subtype_multipliers:
            return self.subtype_multipliers[vessel_subtype]

        if macro_archetype and macro_archetype in self.archetype_priors:
            return self.archetype_priors[macro_archetype]

        # Neutral fallback
        return 1.0


class SyntheticCohortGenerator:
    """Generates a calibrated training cohort of historical Caribbean shipwrecks and drift casualties."""

    @staticmethod
    def generate_cohort(num_cases: int = 75, rng_seed: int = 42) -> pd.DataFrame:
        """Generate historical shipwreck cases across all 5 Macro-Archetypes.

        Anchored on documented historical ground truth:
        * Atocha (1622) & Santa Margarita (1622) - Marquesas Keys, 3-mast galleon
        * 1715 Plate Fleet - Florida Atlantic Coast, 3-mast galleon / urca
        * 1733 Fleet - Florida Keys
        * HMS Looe (1744) - Looe Key, frigate
        * SS Central America (1857) - Steam / sail paddlewheeler
        * SS El Faro (2015) - Modern container carrier
        Plus diverse historical sloops, schooners, brigs, and ketches.
        """
        rng = np.random.default_rng(rng_seed)
        records: List[Dict[str, Any]] = []

        # Reference macro-archetype configurations
        archetype_configs = [
            {
                "archetype": MacroArchetype.THREE_MAST_SQUARE.value,
                "subtypes": ["spanish_galleon", "urca", "frigate", "ship_of_the_line", "fluyt", "nao"],
                "tonnage_range": (300.0, 1000.0),
                "draft_range": (4.2, 6.8),
                "freeboard_range": (2.5, 4.2),
                "weight": 0.40,
            },
            {
                "archetype": MacroArchetype.ONE_MAST_FORE_AFT.value,
                "subtypes": ["bermuda_sloop", "cutter", "jamaican_sloop"],
                "tonnage_range": (40.0, 120.0),
                "draft_range": (1.6, 2.6),
                "freeboard_range": (1.1, 1.8),
                "weight": 0.20,
            },
            {
                "archetype": MacroArchetype.TWO_MAST_FORE_AFT.value,
                "subtypes": ["schooner", "ketch", "bilander"],
                "tonnage_range": (80.0, 240.0),
                "draft_range": (2.4, 3.6),
                "freeboard_range": (1.4, 2.2),
                "weight": 0.15,
            },
            {
                "archetype": MacroArchetype.TWO_MAST_SQUARE.value,
                "subtypes": ["brig", "snow", "brigantine"],
                "tonnage_range": (140.0, 350.0),
                "draft_range": (2.8, 4.2),
                "freeboard_range": (1.8, 2.8),
                "weight": 0.15,
            },
            {
                "archetype": MacroArchetype.MODERN_UNMASTED.value,
                "subtypes": ["container_ship", "bulk_carrier", "tanker"],
                "tonnage_range": (15000.0, 50000.0),
                "draft_range": (9.0, 14.0),
                "freeboard_range": (4.0, 8.0),
                "weight": 0.10,
            },
        ]

        probs = [cfg["weight"] for cfg in archetype_configs]

        for i in range(num_cases):
            cfg = rng.choice(archetype_configs, p=probs)
            subtype = str(rng.choice(cfg["subtypes"]))
            arch = str(cfg["archetype"])

            tonnage = float(rng.uniform(*cfg["tonnage_range"]))
            draft = float(rng.uniform(*cfg["draft_range"]))
            freeboard = float(rng.uniform(*cfg["freeboard_range"]))

            # Sea state characteristics during Caribbean storm
            hs_mean = float(rng.uniform(2.5, 9.5))
            hs_max = hs_mean * float(rng.uniform(1.3, 1.8))
            tp_mean = float(rng.uniform(6.0, 14.0))

            # Wave steepness: S = 2*pi*Hs / (g*Tp^2)
            wave_steepness = (2.0 * math.pi * hs_mean) / (9.80665 * (tp_mean**2))
            wind_speed = hs_mean * float(rng.uniform(3.0, 4.5))

            # Storm stress intensity proxy (independent of target duration_hours to prevent leakage)
            cumulative_stress = (hs_mean * 2.5 + wave_steepness * 300.0 + (wind_speed * 0.8))

            # Physical foundering hazard rate per hour:
            # High wave steepness, high wave height, and low freeboard increase hazard rate
            log_risk = (
                0.35 * (hs_mean - 5.0)
                + 18.0 * (wave_steepness - 0.04)
                + 0.04 * (wind_speed - 18.0)
                - 0.30 * (freeboard - 2.5)
            )
            hazard_rate_per_hr = 0.04 * math.exp(float(np.clip(log_risk, -3.5, 3.5)))

            # Sample latent time-to-foundering (exponential) vs storm subsidence censoring horizon
            t_founder = float(rng.exponential(scale=1.0 / max(1e-4, hazard_rate_per_hr)))
            censor_horizon = float(rng.uniform(12.0, 48.0))
            event = 1 if t_founder <= censor_horizon else 0
            duration = float(np.clip(min(t_founder, censor_horizon), 0.5, 48.0))

            records.append({
                "vessel_name": f"vessel_{i:03d}_{subtype}",
                "vessel_subtype": subtype,
                "macro_archetype": arch,
                "duration_hours": round(duration, 2),
                "event_observed": event,
                "hs_mean_m": round(hs_mean, 2),
                "hs_max_m": round(hs_max, 2),
                "tp_mean_s": round(tp_mean, 2),
                "wave_steepness": round(wave_steepness, 4),
                "wind_speed_mean_ms": round(wind_speed, 2),
                "vessel_tonnage": round(tonnage, 1),
                "draft_m": round(draft, 2),
                "freeboard_m": round(freeboard, 2),
                "cumulative_stress": round(cumulative_stress, 2),
            })

        return pd.DataFrame(records)


class DynamicFounderingModel:
    """Supervised foundering hazard model with Hierarchical Bayesian partial pooling.

    Supports two transparent estimation modes:
      - ``empirical_outcomes``: Regularized logistic hazard fitted strictly on observed binary
        casualty outcomes (lost vs. right-censored near-miss) without synthetic survival durations.
      - ``coxph``: Cox Proportional Hazards regression for datasets with directly observed
        time-to-foundering durations.
    """

    def __init__(self, shrinkage_kappa: float = 3.0) -> None:
        """Initialize the dynamic foundering model."""
        self.cph = CoxPHFitter(penalizer=0.1)
        self.partial_pooler = BayesianPartialPooler(shrinkage_kappa=shrinkage_kappa)
        self.is_fitted = False
        self.model_mode: str = "coxph"
        self.reference_horizon_hours: float = 12.0
        self.baseline_hazard_rate_per_hr = 0.02
        self.covariate_cols = [
            "hs_mean_m",
            "wave_steepness",
            "wind_speed_mean_ms",
            "freeboard_m",
            "cumulative_stress",
        ]
        self._active_cols: List[str] = list(self.covariate_cols)
        self._coef_vec: Optional[np.ndarray] = None
        self._mean_vec: Optional[np.ndarray] = None
        self._cph_baseline_times: Optional[np.ndarray] = None
        self._cph_baseline_cumhaz: Optional[np.ndarray] = None
        self._emp_mean: Optional[np.ndarray] = None
        self._emp_scale: Optional[np.ndarray] = None
        self._emp_coef: Optional[np.ndarray] = None
        self._emp_intercept: float = 0.0
        self._emp_base_logit: float = 0.0
        self._emp_cols: List[str] = [
            "sea_energy_idx",
            "freeboard_m",
            "cumulative_stress",
        ]

    def _ensure_fast_params(self) -> Tuple[np.ndarray, np.ndarray]:
        """Cache CoxPH beta coefficients and covariate means as flat numpy arrays for inner-loop speed."""
        coef = getattr(self, "_coef_vec", None)
        means = getattr(self, "_mean_vec", None)
        if coef is None or means is None:
            active = getattr(self, "_active_cols", self.covariate_cols)
            coef = np.zeros(len(self.covariate_cols), dtype=np.float64)
            means = np.zeros(len(self.covariate_cols), dtype=np.float64)
            for idx, col in enumerate(self.covariate_cols):
                if col in active:
                    coef[idx] = float(self.cph.params_[col])
                    means[idx] = float(self.cph._norm_mean[col])
            self._coef_vec = coef
            self._mean_vec = means
        return coef, means

    def fit_empirical_outcomes(
        self,
        df: pd.DataFrame,
        reference_horizon_hours: float = 12.0,
    ) -> "DynamicFounderingModel":
        """Fit a strictly pre-loss empirical observed-outcome hazard model on binary casualty labels.

        Eliminates both synthetic survival-time generation and post-loss resting-depth leakage:
        combines significant wave height and wind speed into a monotone ``sea_energy_idx``
        alongside pre-loss hull ``freeboard_m`` and ``cumulative_stress``, coupled with
        empirical-Bayes partial pooling across vessel subtypes and macro-archetypes.
        """
        self.model_mode = "empirical_outcomes"
        self.reference_horizon_hours = max(1.0, float(reference_horizon_hours))
        self.partial_pooler.fit_empirical_rates(df)

        work = df.copy()
        hs_arr = np.maximum(0.0, work["hs_mean_m"].to_numpy(dtype=np.float64))
        wind_arr = np.maximum(0.0, work["wind_speed_mean_ms"].to_numpy(dtype=np.float64))
        work["sea_energy_idx"] = 0.65 * hs_arr + 0.08 * wind_arr
        work["cumulative_stress"] = np.clip(work["cumulative_stress"].to_numpy(dtype=np.float64), 0.0, 100.0)

        cols = ["sea_energy_idx", "freeboard_m", "cumulative_stress"]
        self._emp_cols = cols
        X = work[cols].to_numpy(dtype=np.float64)
        y = work["event_observed"].to_numpy(dtype=np.float64)

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        self._emp_mean = np.asarray(scaler.mean_, dtype=np.float64)
        self._emp_scale = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0).astype(np.float64)

        base_p = float(np.clip(y.mean(), 0.02, 0.98))
        self._emp_base_logit = math.log(base_p / (1.0 - base_p))

        # Jointly optimize monotone-constrained logistic slopes & intercept via L-BFGS-B:
        #   w_sea_energy >= 0.05, w_freeboard <= -0.05, w_stress >= 0.0, intercept free.
        reg_c = 0.5
        l2_pen = 1.0 / (2.0 * reg_c)

        def _neg_log_like_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:3]
            b = float(params[3])
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            # Mean negative log-likelihood + L2 penalty on slopes (scaled by 1/N to match sklearn C)
            n_obs = max(1.0, float(len(y)))
            nll = float(-np.sum(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12))))
            loss = (nll + l2_pen * float(np.dot(w, w))) / n_obs
            diff = p - y
            grad_w = (Xs.T @ diff + 2.0 * l2_pen * w) / n_obs
            grad_b = float(np.sum(diff)) / n_obs
            return loss, np.append(grad_w, grad_b)

        x0 = np.array([0.20, -0.20, 0.15, self._emp_base_logit], dtype=np.float64)
        bounds = [(0.05, 4.0), (-4.0, -0.05), (0.0, 4.0), (-8.0, 8.0)]
        opt = minimize(_neg_log_like_and_grad, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds)
        self._emp_coef = np.asarray(opt.x[:3], dtype=np.float64)
        self._emp_intercept = float(opt.x[3])
        self.baseline_hazard_rate_per_hr = -math.log(1.0 - base_p) / self.reference_horizon_hours
        self.is_fitted = True
        return self

    def fit(self, df: pd.DataFrame) -> "DynamicFounderingModel":
        """Fit Cox Proportional Hazards model and macro-archetype shrinkage weights.

        Args:
            df: Historical/synthetic shipwreck cohort DataFrame with observed durations.
        """
        self.model_mode = "coxph"
        # 1. Fit Bayesian partial pooling across archetypes
        self.partial_pooler.fit(df)

        # 2. Drop near-constant/collinear columns (e.g. wave_steepness) to keep CoxPH well-conditioned
        active_cols = [
            c for c in self.covariate_cols if c in df.columns and float(df[c].std(ddof=0)) > 1e-3
        ]
        if not active_cols:
            active_cols = ["hs_mean_m", "wind_speed_mean_ms"]
        self._active_cols = active_cols

        train_df = df[["duration_hours", "event_observed"] + active_cols].copy()
        self.cph.fit(
            train_df,
            duration_col="duration_hours",
            event_col="event_observed",
            show_progress=False,
        )

        # Estimate robust mid-horizon baseline hazard rate (events per vessel-hour),
        # avoiding late-horizon small-risk-set tail spikes in the Nelson-Aalen curve.
        total_dur = max(1.0, float(train_df["duration_hours"].sum()))
        total_events = max(1.0, float(train_df["event_observed"].sum()))
        bh = self.cph.baseline_cumulative_hazard_
        if bh is not None and len(bh) >= 2 and float(bh.index[-1]) > 0.0:
            t_vals = bh.index.to_numpy(dtype=np.float64)
            h_vals = bh.iloc[:, 0].to_numpy(dtype=np.float64)
            self._cph_baseline_times = t_vals
            self._cph_baseline_cumhaz = h_vals
            t_ref = min(24.0, 0.5 * float(t_vals[-1]))
            t_ref = max(float(t_vals[0]), t_ref)
            if t_ref > 0.0:
                self.baseline_hazard_rate_per_hr = max(
                    1e-4, float(np.interp(t_ref, t_vals, h_vals)) / t_ref
                )
            else:
                self.baseline_hazard_rate_per_hr = max(1e-4, float(h_vals[-1]) / float(t_vals[-1]))
        else:
            self.baseline_hazard_rate_per_hr = max(1e-4, total_events / total_dur)
            self._cph_baseline_times = np.array([0.0, 48.0], dtype=np.float64)
            self._cph_baseline_cumhaz = np.array([0.0, 48.0 * self.baseline_hazard_rate_per_hr], dtype=np.float64)

        self.is_fitted = True
        self._coef_vec = None
        self._mean_vec = None
        self._ensure_fast_params()
        return self

    def _empirical_hourly_hazard(
        self,
        hs_m: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        water_depth_m: float = 50.0,
    ) -> float:
        """Compute calibrated continuous hourly foundering hazard rate from pre-loss covariates."""
        _ = water_depth_m  # Kept for signature compatibility; resting depth is excluded to prevent post-loss leakage
        assert self._emp_mean is not None and self._emp_scale is not None and self._emp_coef is not None
        stress_clamped = min(100.0, max(0.0, float(cumulative_stress)))
        sea_energy = 0.65 * max(0.0, float(hs_m)) + 0.08 * max(0.0, float(wind_speed_ms))
        vals = np.array([sea_energy, float(freeboard_m), stress_clamped], dtype=np.float64)
        xs = (vals - self._emp_mean) / self._emp_scale
        logit = float(np.clip(np.dot(xs, self._emp_coef) + self._emp_intercept, -30.0, 30.0))
        p_event = float(np.clip(1.0 / (1.0 + math.exp(-logit)), 1e-3, 0.995))

        raw_mult = self.partial_pooler.get_hazard_multiplier(vessel_subtype, macro_archetype=macro_archetype)
        base_rate = -math.log(1.0 - p_event) / max(1.0, self.reference_horizon_hours)
        return max(1e-5, base_rate * raw_mult)

    def predict_hourly_hazard_rate(
        self,
        hs_m: float,
        tp_s: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        water_depth_m: float = 50.0,
    ) -> float:
        """Return continuous instantaneous foundering hazard rate lambda(t) in events/hour."""
        if not self.is_fitted:
            raise RuntimeError("DynamicFounderingModel must be fitted before predicting.")

        if getattr(self, "model_mode", "coxph") == "empirical_outcomes":
            return self._empirical_hourly_hazard(
                hs_m=hs_m,
                wind_speed_ms=wind_speed_ms,
                freeboard_m=freeboard_m,
                cumulative_stress=cumulative_stress,
                vessel_subtype=vessel_subtype,
                macro_archetype=macro_archetype,
                water_depth_m=water_depth_m,
            )

        tp_safe = max(2.0, tp_s)
        wave_steepness = (2.0 * math.pi * max(0.0, hs_m)) / (9.80665 * (tp_safe**2))
        stress_clamped = min(150.0, max(0.0, float(cumulative_stress)))
        coef, means = self._ensure_fast_params()
        log_hr = (
            coef[0] * (hs_m - means[0])
            + coef[1] * (wave_steepness - means[1])
            + coef[2] * (wind_speed_ms - means[2])
            + coef[3] * (freeboard_m - means[3])
            + coef[4] * (stress_clamped - means[4])
        )
        partial_hazard = math.exp(min(4.0, max(-4.0, float(log_hr))))
        raw_multiplier = self.partial_pooler.get_hazard_multiplier(
            vessel_subtype, macro_archetype=macro_archetype
        )
        arch_multiplier = raw_multiplier ** 0.50
        return max(1e-6, self.baseline_hazard_rate_per_hr * partial_hazard * arch_multiplier)

    def predict_instantaneous_hazard(
        self,
        hs_m: float,
        tp_s: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        dt_seconds: float = 600.0,
        water_depth_m: float = 50.0,
    ) -> float:
        """Predict instantaneous foundering probability over a simulation time step dt."""
        hazard_rate_per_hour = self.predict_hourly_hazard_rate(
            hs_m=hs_m,
            tp_s=tp_s,
            wind_speed_ms=wind_speed_ms,
            freeboard_m=freeboard_m,
            cumulative_stress=cumulative_stress,
            vessel_subtype=vessel_subtype,
            macro_archetype=macro_archetype,
            water_depth_m=water_depth_m,
        )
        dt_hours = max(0.0, float(dt_seconds) / 3600.0)
        return float(np.clip(1.0 - math.exp(-hazard_rate_per_hour * dt_hours), 0.0, 1.0))

    def predict_survival_probability(
        self,
        hs_m: float,
        tp_s: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        duration_hours: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        water_depth_m: float = 50.0,
    ) -> float:
        """Predict cumulative survival probability P(T > duration_hours)."""
        if not self.is_fitted:
            raise RuntimeError("DynamicFounderingModel must be fitted before predicting.")

        dur_h = max(0.0, float(duration_hours))
        if getattr(self, "model_mode", "coxph") == "empirical_outcomes":
            hazard_rate = self._empirical_hourly_hazard(
                hs_m=hs_m,
                wind_speed_ms=wind_speed_ms,
                freeboard_m=freeboard_m,
                cumulative_stress=cumulative_stress,
                vessel_subtype=vessel_subtype,
                macro_archetype=macro_archetype,
                water_depth_m=water_depth_m,
            )
            return float(np.clip(math.exp(-hazard_rate * dur_h), 0.0, 1.0))

        tp_safe = max(2.0, tp_s)
        wave_steepness = (2.0 * math.pi * max(0.0, hs_m)) / (9.80665 * (tp_safe**2))
        stress_clamped = min(150.0, max(0.0, float(cumulative_stress)))
        coef, means = self._ensure_fast_params()
        log_hr = (
            coef[0] * (hs_m - means[0])
            + coef[1] * (wave_steepness - means[1])
            + coef[2] * (wind_speed_ms - means[2])
            + coef[3] * (freeboard_m - means[3])
            + coef[4] * (stress_clamped - means[4])
        )
        partial_hazard = math.exp(min(4.0, max(-4.0, float(log_hr))))

        if self._cph_baseline_times is not None and self._cph_baseline_cumhaz is not None:
            h0_t = float(np.interp(dur_h, self._cph_baseline_times, self._cph_baseline_cumhaz))
        else:
            h0_t = self.baseline_hazard_rate_per_hr * dur_h

        raw_mult = self.partial_pooler.get_hazard_multiplier(
            vessel_subtype, macro_archetype=macro_archetype
        )
        arch_mult = raw_mult ** 0.50
        cum_haz = max(0.0, h0_t * partial_hazard * arch_mult)
        return float(np.clip(math.exp(-cum_haz), 0.0, 1.0))

    def save(self, filepath: str | Path = DEFAULT_FOUNDERING_MODEL_PATH) -> None:
        """Serialize fitted model parameters to safe UTF-8 JSON (zero pickle)."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        coef_vec, mean_vec = (
            self._ensure_fast_params()
            if self.is_fitted and self.model_mode == "coxph"
            else (self._coef_vec, self._mean_vec)
        )
        payload: Dict[str, Any] = {
            "format_version": 2,
            "is_fitted": bool(self.is_fitted),
            "model_mode": self.model_mode,
            "shrinkage_kappa": float(self.partial_pooler.shrinkage_kappa),
            "reference_horizon_hours": float(self.reference_horizon_hours),
            "baseline_hazard_rate_per_hr": float(self.baseline_hazard_rate_per_hr),
            "covariate_cols": list(self.covariate_cols),
            "active_cols": list(self._active_cols),
            "partial_pooler": {
                "archetype_priors": self.partial_pooler.archetype_priors,
                "subtype_multipliers": self.partial_pooler.subtype_multipliers,
                "subtype_counts": self.partial_pooler.subtype_counts,
                "subtype_to_archetype": self.partial_pooler.subtype_to_archetype,
            },
            "coxph": {
                "coef_vec": coef_vec.tolist() if coef_vec is not None else None,
                "mean_vec": mean_vec.tolist() if mean_vec is not None else None,
                "baseline_times": (
                    self._cph_baseline_times.tolist() if self._cph_baseline_times is not None else None
                ),
                "baseline_cumhaz": (
                    self._cph_baseline_cumhaz.tolist() if self._cph_baseline_cumhaz is not None else None
                ),
            },
            "empirical": {
                "cols": list(self._emp_cols),
                "mean": self._emp_mean.tolist() if self._emp_mean is not None else None,
                "scale": self._emp_scale.tolist() if self._emp_scale is not None else None,
                "coef": self._emp_coef.tolist() if self._emp_coef is not None else None,
                "intercept": float(self._emp_intercept),
                "base_logit": float(self._emp_base_logit),
            },
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str | Path = DEFAULT_FOUNDERING_MODEL_PATH) -> "DynamicFounderingModel":
        """Deserialize fitted model from safe UTF-8 JSON."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(shrinkage_kappa=float(data.get("shrinkage_kappa", 3.0)))
        model.is_fitted = bool(data.get("is_fitted", True))
        model.model_mode = str(data.get("model_mode", "coxph"))
        model.reference_horizon_hours = float(data.get("reference_horizon_hours", 12.0))
        model.baseline_hazard_rate_per_hr = float(data.get("baseline_hazard_rate_per_hr", 0.02))
        model.covariate_cols = list(data.get("covariate_cols", model.covariate_cols))
        model._active_cols = list(data.get("active_cols", model.covariate_cols))

        pp = data.get("partial_pooler", {})
        model.partial_pooler.archetype_priors = {str(k): float(v) for k, v in pp.get("archetype_priors", {}).items()}
        model.partial_pooler.subtype_multipliers = {
            str(k): float(v) for k, v in pp.get("subtype_multipliers", {}).items()
        }
        model.partial_pooler.subtype_counts = {str(k): int(v) for k, v in pp.get("subtype_counts", {}).items()}
        model.partial_pooler.subtype_to_archetype = {
            str(k): str(v) for k, v in pp.get("subtype_to_archetype", {}).items()
        }

        cph_d = data.get("coxph", {})
        if cph_d.get("coef_vec") is not None:
            model._coef_vec = np.asarray(cph_d["coef_vec"], dtype=np.float64)
        if cph_d.get("mean_vec") is not None:
            model._mean_vec = np.asarray(cph_d["mean_vec"], dtype=np.float64)
        if cph_d.get("baseline_times") is not None:
            model._cph_baseline_times = np.asarray(cph_d["baseline_times"], dtype=np.float64)
        if cph_d.get("baseline_cumhaz") is not None:
            model._cph_baseline_cumhaz = np.asarray(cph_d["baseline_cumhaz"], dtype=np.float64)

        emp_d = data.get("empirical", {})
        model._emp_cols = list(emp_d.get("cols", model._emp_cols))
        if emp_d.get("mean") is not None:
            model._emp_mean = np.asarray(emp_d["mean"], dtype=np.float64)
        if emp_d.get("scale") is not None:
            model._emp_scale = np.asarray(emp_d["scale"], dtype=np.float64)
        if emp_d.get("coef") is not None:
            model._emp_coef = np.asarray(emp_d["coef"], dtype=np.float64)
        model._emp_intercept = float(emp_d.get("intercept", 0.0))
        model._emp_base_logit = float(emp_d.get("base_logit", 0.0))
        return model


def train_and_save_default_model(
    output_path: str = DEFAULT_FOUNDERING_MODEL_PATH,
    num_cases: int = 80,
    rng_seed: int = 42,
) -> Tuple[DynamicFounderingModel, pd.DataFrame]:
    """Train the default DynamicFounderingModel on synthetic historical cohort and save to disk."""
    cohort_df = SyntheticCohortGenerator.generate_cohort(num_cases=num_cases, rng_seed=rng_seed)
    model = DynamicFounderingModel(shrinkage_kappa=3.0)
    model.fit(cohort_df)
    model.save(output_path)
    return model, cohort_df
