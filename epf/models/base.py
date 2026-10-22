"""Shared model scaffolding: the forecaster contract, the config and prepared-input
containers, the MI pre-filter, the Berhu loss, and the helpers every family needs
(scaling, calendar encoding, device/seed resolution, the Optuna search loop).

Kept importable without the `[ml]` extra: torch, optuna and sklearn are imported
inside the functions that need them.
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from epf.models.param_store import load_best, save_best, season_of

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelConfig:
    """Immutable per-experiment config (frozen for reproducibility).
    Cross-cutting fields are first-class attributes; model-family
    hyperparameters go in `params`."""
    name: str
    seed: int = 42
    target_col: str = "price_eur_mwh"
    region: str = ""  # bidding zone of the artifact; keys the best-params store
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.params is None:     # an empty family YAML loads as None
            object.__setattr__(self, "params", {})


@dataclass
class PreparedInputs:
    """Output of `prepare_inputs`, in whatever shape the family needs:
    per-row families give X (n_samples, n_features) and y (n_samples,);
    per-day families give X (n_days, n_wide) and y (n_days, 24)."""
    X: pd.DataFrame | np.ndarray
    y: np.ndarray
    index: pd.DatetimeIndex
    feature_names: list[str] | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Forecast:
    """What `predict` returns: the served point forecast plus whatever else the
    model produces, every array aligned with the rows predicted. The runner writes
    each field to forecasts.parquet (evaluation.runner.forecast_columns)."""
    y_pred: np.ndarray
    members: Mapping[int, np.ndarray] = field(default_factory=dict)      # y_pred_seed_<seed>
    quantiles: Mapping[float, np.ndarray] = field(default_factory=dict)  # y_q<per-mille>
    mean: np.ndarray | None = None                                       # y_pred_mean
    extra: Mapping[str, np.ndarray] = field(default_factory=dict)        # as named


def mi_select_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_k: int,
    always_keep: tuple[str, ...] = (),
    seed: int = 42,
) -> list[str]:
    """Rank features by mutual information with the target (Kapoor &
    Wichitaksorn 2023: MI pre-filter for nonlinear models) and keep the
    top_k plus every name matching an always_keep fnmatch pattern.
    Fit on the training slice ONLY. Returns names in artifact order."""
    from sklearn.feature_selection import mutual_info_regression

    finite = np.isfinite(y)
    X, y = X[finite], y[finite]

    protected = {
        name for name in feature_names
        if any(fnmatch.fnmatch(name, pat) for pat in always_keep)
    }
    if top_k >= len(feature_names):
        return list(feature_names)

    mi = mutual_info_regression(X, y, random_state=seed)
    ranked = [
        feature_names[i] for i in np.argsort(mi)[::-1]
        if feature_names[i] not in protected
    ]
    keep = protected | set(ranked[:top_k])
    return [n for n in feature_names if n in keep]


def subset_prepared(prep: PreparedInputs, keep: list[str]) -> PreparedInputs:
    """Column-subset a PreparedInputs (DataFrame or ndarray X), preserving
    artifact column order. Updates extras['categorical_cols'] if present."""
    keep_set = set(keep)
    names = [n for n in prep.feature_names if n in keep_set]
    if isinstance(prep.X, pd.DataFrame):
        X = prep.X[names]
    else:
        idx = [i for i, n in enumerate(prep.feature_names) if n in keep_set]
        X = prep.X[:, idx]
    extras = dict(prep.extras)
    if "categorical_cols" in extras:
        extras["categorical_cols"] = [
            c for c in extras["categorical_cols"] if c in keep_set
        ]
    return PreparedInputs(
        X=X, y=prep.y, index=prep.index, feature_names=names, extras=extras,
    )


# Residuals up to the median absolute residual keep the L1 penalty (good median
# calibration on ordinary hours); larger residuals — the price spikes — get a
# quadratic penalty so the model stops shrinking their magnitude. The transition
# delta = median(|residual|) is recomputed from the residuals on every call
# (each SGD batch / each boosting round), so it auto-calibrates to the current
# error scale and shrinks as the fit improves. No magic numbers.

def _berhu_delta(abs_e: np.ndarray) -> float:
    """Self-calibrating transition point: the median absolute residual."""
    return float(np.median(abs_e))


def berhu_grad_hess(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the Berhu loss for GBDT custom objectives
    (LightGBM/XGBoost). The Hessian is the quadratic-region curvature 1/delta
    *everywhere* — this keeps Newton leaf steps in target (price) units so the
    booster climbs to the price level immediately and needs no init/base score;
    delta auto-calibrates from the current residuals each boosting round."""
    e = pred - y
    abs_e = np.abs(e)
    delta = _berhu_delta(abs_e)
    if delta <= 0.0:  # degenerate (near-perfect fit) -> plain L1 step
        return np.sign(e), np.ones_like(e)
    grad = np.where(abs_e <= delta, np.sign(e), e / delta)
    hess = np.full_like(e, 1.0 / delta)
    return grad, hess


def berhu_error(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean Berhu loss — the self-consistent model-selection metric to pair with
    `berhu_grad_hess` (tree early stopping / Optuna objective)."""
    e = pred - y
    abs_e = np.abs(e)
    delta = _berhu_delta(abs_e)
    if delta <= 0.0:
        return float(np.mean(abs_e))
    quad = (e * e + delta * delta) / (2.0 * delta)
    return float(np.mean(np.where(abs_e <= delta, abs_e, quad)))


def berhu_torch(pred, target):
    """Berhu loss for the DNN families. Autograd supplies the gradient; delta is
    detached so it acts as a constant scale (its own gradient is meaningless).
    `torch` is imported lazily so `base` stays importable without the [ml] extra."""
    import torch

    e = pred - target
    abs_e = e.abs()
    # torch.quantile(.5) interpolates like np.median; torch.median would take the
    # lower median, giving the DNN a different delta than the GBDT objectives.
    delta = torch.quantile(abs_e, 0.5).detach()
    if delta <= 0:  # degenerate batch -> plain L1
        return abs_e.mean()
    quad = (e * e + delta * delta) / (2.0 * delta)
    return torch.where(abs_e <= delta, abs_e, quad).mean()


@dataclass
class InvariantScaler:
    """arcsinh-median variance stabilizer (Uniejewski et al. 2018):
    z = arcsinh((x - median)/MAD). Spike-robust, heavy-tail damping.
    `mad_floor` guards zero-MAD pathologies on near-constant columns."""

    median_: np.ndarray | None = None
    mad_: np.ndarray | None = None
    mad_floor: float = 1e-8

    def fit(self, X: np.ndarray) -> "InvariantScaler":
        self.median_ = np.nanmedian(X, axis=0)
        # scipy/statsmodels convention: median(|x - median|) * 1.4826 == std on normal data
        self.mad_ = np.nanmedian(np.abs(X - self.median_), axis=0) * 1.4826
        self.mad_ = np.where(self.mad_ < self.mad_floor, 1.0, self.mad_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.arcsinh((X - self.median_) / self.mad_)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.sinh(Z) * self.mad_ + self.median_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def _check_fitted(self) -> None:
        if self.median_ is None or self.mad_ is None:
            raise RuntimeError("InvariantScaler used before fit")


# Calendar columns one-hot encoded unless `feature_handling.one_hot_columns` says otherwise.
DEFAULT_ONE_HOT: tuple[str, ...] = ("day_of_week", "month")

# Fixed domains so the dummy / categorical schema is identical across train/test
# slices — plain get_dummies or astype("category") would drift on a slice that
# happens to miss a category.
CALENDAR_CATEGORIES: dict[str, list[int]] = {
    "hour_of_day": list(range(24)),
    "day_of_week": list(range(7)),    # 0=Mon..6=Sun
    "month":       list(range(1, 13)),
    "iso_week":    list(range(1, 54)),
    "is_dst":      [0, 1],
    "is_holiday":  [0, 1],
}


def one_hot_calendar(df: pd.DataFrame, one_hot_cols: tuple[str, ...]) -> pd.DataFrame:
    """One-hot the integer calendar columns over their full fixed domain.
    A column outside CALENDAR_CATEGORIES falls through on the values present."""
    present = [c for c in one_hot_cols if c in df.columns]
    if not present:
        return df

    df = df.copy()
    for col in present:
        if col in CALENDAR_CATEGORIES:
            df[col] = pd.Categorical(
                df[col], categories=CALENDAR_CATEGORIES[col], ordered=False
            )
    return pd.get_dummies(
        df, columns=present, prefix=present, prefix_sep="_",
        drop_first=False, dtype=np.int8,
    )


def one_hot_inputs(feature_df: pd.DataFrame, target_col: str,
                   one_hot_cols: tuple[str, ...]) -> PreparedInputs:
    """The per-row numeric layout dnn and LEAR consume: calendar one-hot over its
    fixed domain, target split off as y."""
    df = one_hot_calendar(feature_df, one_hot_cols)
    X = df.drop(columns=[target_col])
    return PreparedInputs(
        X=X.to_numpy(dtype=np.float64),
        y=df[target_col].to_numpy(dtype=np.float64),
        index=df.index,
        feature_names=list(X.columns),
    )


def split_continuous_vs_dummy(
    feature_names: list[str],
    one_hot_cols: tuple[str, ...],
    passthrough: tuple[str, ...] = ("is_dst", "is_holiday"),
) -> tuple[list[int], list[int]]:
    """Column indices of continuous (scale-able) vs dummy columns. Dummies are
    the one-hot expansions plus `passthrough`. Families differ here on purpose:
    LEAR passes its whole `passthrough_calendar` (so hour_of_day / iso_week stay
    unscaled), the DNNs pass only the binaries and scale the rest."""
    one_hot_prefixes = tuple(f"{c}_" for c in one_hot_cols)
    passthrough_set = set(passthrough)
    cont, dummy = [], []
    for i, name in enumerate(feature_names):
        is_dummy = name.startswith(one_hot_prefixes) or name in passthrough_set
        (dummy if is_dummy else cont).append(i)
    return cont, dummy


def resolve_device(device_setting: str):
    """Translate config 'auto' / 'cuda' / 'cpu' into a torch.device."""
    import torch

    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA unavailable.")
        return torch.device("cuda")
    if device_setting == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device setting: {device_setting!r}")


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed python/numpy/torch for one training run."""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Slows some CUDA kernels; acceptable for reproducible thesis runs.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def suggest_param(trial, name: str, spec: dict) -> Any:
    """Translate one YAML search-space entry into an Optuna suggestion."""
    dist = spec["distribution"]
    if dist == "log_uniform":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    if dist == "uniform":
        return trial.suggest_float(name, spec["low"], spec["high"])
    if dist == "int_uniform":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
    if dist == "int_log_uniform":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=True)
    if dist == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown distribution {dist!r} for param {name!r}")


def run_search(objective, tune_cfg: dict, log) -> dict[str, Any]:
    """Optuna study over `objective`, returning the best params. Every family
    minimises whatever loss it also early-stops on, so direction is fixed."""
    import optuna
    from optuna.samplers import RandomSampler, TPESampler

    sampler_name = tune_cfg.get("sampler", "tpe")
    seed = int(tune_cfg.get("sampler_seed", 42))
    if sampler_name == "tpe":
        sampler = TPESampler(seed=seed)
    elif sampler_name == "random":
        sampler = RandomSampler(seed=seed)
    else:
        raise ValueError(f"Unknown sampler {sampler_name!r}")

    n_trials = int(tune_cfg.get("n_trials", 50))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        objective, n_trials=n_trials, show_progress_bar=False,
        callbacks=[tuning_log_callback(log, n_trials)],
    )
    return dict(study.best_params)


def tail_split(n: int, val_cfg: Mapping[str, Any], floor: int) -> int:
    """Row where the chronological validation tail starts: `tail_fraction` of the
    rows (at least `floor`) or a fixed `tail_rows`."""
    method = val_cfg.get("method", "tail_fraction")
    if method == "tail_fraction":
        n_val = max(int(n * float(val_cfg.get("fraction", 0.10))), floor)
    elif method == "tail_rows":
        n_val = int(val_cfg["rows"])
    else:
        raise ValueError(f"Unknown validation method: {method!r}")
    if n_val >= n:
        raise ValueError(f"Validation size ({n_val}) >= training size ({n}); "
                         "training window too short.")
    return n - n_val


class BaseForecaster:
    """One fit/predict lifecycle for every searchable family:

    fit:     season -> prepare_inputs -> drop non-finite rows -> MI filter ->
             chronological split -> Optuna search if the season has no stored
             params -> final fit -> feature schema
    predict: prepare_inputs -> MI filter -> schema check -> _predict

    A family implements `prepare_inputs`, `_make_data` (train/val in the shape its
    trainer wants), `_train` (one model + its validation loss, which the search
    minimises), `_fit_final` and `_predict`. `prepare_inputs` is the ONLY place a
    model may reshape the shared artifact (so every family sees identical features);
    the harness owns forecast I/O."""

    name: str = "base"
    min_val_rows: int = 168     # validation tail floor, in prepared rows
    distributional: bool = False  # predict returns a quantile grid

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig(name=self.name)
        self._fitted: bool = False
        self._feature_schema: tuple[str, ...] | None = None
        # MI pre-filter state (see _apply_feature_filter)
        self._selected_features: list[str] | None = None
        self._filter_season: str | None = None
        # Best-params store state (see _resolve_season_params); unused by families
        # that never search, e.g. LEAR.
        self._fit_call_count: int = -1   # -1 == fit not called yet
        self._best_params: dict[str, Any] | None = None
        self._params_season: str | None = None
        self._best_params_history: list[dict[str, Any]] = []
        self._set_seed(self.config.seed)

    @property
    def _params(self) -> Mapping[str, Any]:
        return self.config.params

    def _one_hot_cols(self) -> tuple[str, ...]:
        return tuple(self._params.get("feature_handling", {})
                     .get("one_hot_columns", DEFAULT_ONE_HOT))

    @property
    def _log(self) -> logging.Logger:
        """Logger named for the SUBCLASS's module, so an inherited method logs
        under e.g. `epf.models.ddnn` when ddnn is the one running."""
        return logging.getLogger(type(self).__module__)

    # ---- family hooks ---------------------------------------------------------

    def prepare_inputs(self, feature_df: pd.DataFrame, config: ModelConfig) -> PreparedInputs:
        """Reshape the shared feature frame (target column included) into this
        family's PreparedInputs (see PreparedInputs for the shape conventions)."""
        raise NotImplementedError

    def _make_data(self, prep: PreparedInputs, split: int) -> Any:
        """Train rows [:split] and validation rows [split:] in the trainer's shape.
        Fitted preprocessing (scalers, anchors) is kept on self for predict."""
        raise NotImplementedError

    def _train(self, data: Any, params: dict[str, Any], seed: int) -> tuple[Any, float]:
        """One model on `data` with `params`; returns (model, validation loss)."""
        raise NotImplementedError

    def _fit_final(self, data: Any, params: dict[str, Any]) -> None:
        """Train and keep the served model(s) with the locked params."""
        raise NotImplementedError

    def _predict(self, prep: PreparedInputs, index: pd.DatetimeIndex) -> Forecast:
        """The forecast aligned with `index` (the rows predict was called on)."""
        raise NotImplementedError

    def _finite_rows(self, prep: PreparedInputs) -> np.ndarray:
        """Training rows to keep: a finite target."""
        return np.isfinite(prep.y)

    def _mi_target(self, y: np.ndarray) -> np.ndarray:
        """The 1-D target the MI filter ranks against."""
        return y

    def _season_key(self, ts: pd.Timestamp) -> str:
        """Best-params store key of the block starting at `ts`."""
        return season_of(ts)

    # ---- lifecycle ------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseForecaster":
        """Cold-start training over this block's window."""
        season, block_idx = self._resolve_season_params(X)
        prep = self.prepare_inputs(self._with_target(X, y), self.config)
        keep = self._finite_rows(prep)
        if not keep.any():
            raise ValueError(f"{self.name}.fit received an empty training set.")
        if not keep.all():
            # `index` keeps the unmasked rows; fit never reads it.
            prep = replace(prep, y=prep.y[keep], X=(
                prep.X.loc[keep] if isinstance(prep.X, pd.DataFrame) else prep.X[keep]))
        prep = self._apply_feature_filter(prep, season=season)

        tuning = self._params.get("tuning", {})
        split = tail_split(len(prep.y), tuning.get("validation", {}), self.min_val_rows)
        if self._best_params is None:
            self._log.info("%s tuning at block %d: season=%s, %d trials", self.name,
                           block_idx, season, int(tuning.get("n_trials", 50)))
            self._save_tuned(self._search(self._make_data(prep, split)), block_idx, season)
        self._fit_final(self._make_data(prep, split), self._best_params)
        self._feature_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> Forecast:
        """The forecast for the rows of `X`."""
        self._require_fitted()
        prep = self._apply_feature_filter(self.prepare_inputs(self._with_target(X), self.config))
        if tuple(prep.feature_names) != self._feature_schema:
            raise ValueError(
                f"{self.name}: feature schema drift between fit and predict: "
                f"train={len(self._feature_schema)}, predict={len(prep.feature_names)}.")
        return self._predict(prep, X.index)

    def _search(self, data: Any) -> dict[str, Any]:
        """Optuna over `search_space`, minimising the loss `_train` early-stops on."""
        space = self._params["search_space"]

        def objective(trial) -> float:
            sampled = {name: suggest_param(trial, name, spec) for name, spec in space.items()}
            return self._train(data, sampled, 42 + trial.number)[1]

        return run_search(objective, self._params["tuning"], self._log)

    def _with_target(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """The single frame `prepare_inputs` consumes. At predict time there is no
        target, so a NaN placeholder column stands in and gets dropped downstream."""
        if "weather_source" in X.columns:
            raise ValueError("weather_source must be excluded via the evaluation "
                             f"config's metadata_cols before reaching {self.name}.")
        col = self.config.target_col
        target = y.rename(col) if y is not None else pd.Series(np.nan, index=X.index, name=col)
        return pd.concat([target, X], axis=1)

    def _resolve_season_params(self, X: pd.DataFrame) -> tuple[str, int]:
        """Season of the upcoming test block (the train slice ends right before it)
        and this fit's block index. Stored params win; only a season with no stored
        entry leaves `self._best_params` None, which triggers one search."""
        self._fit_call_count += 1
        season = self._season_key(X.index.max() + pd.Timedelta(hours=1))
        if season != self._params_season:
            self._best_params = load_best(self.name, self.config.region, season)
            self._params_season = season
            if self._best_params is not None:
                self._log.info(
                    "%s block %d: stored params for %s/%s — skipping search",
                    self.name, self._fit_call_count,
                    self.config.region or "default", season,
                )
        return season, self._fit_call_count

    def _save_tuned(self, params: dict[str, Any], block_idx: int, season: str) -> dict[str, Any]:
        """Record a fresh Optuna result: keep it, trace it for metadata.yaml, persist it."""
        self._best_params = params
        self._best_params_history.append(
            {"block_idx": int(block_idx), "season": season, "params": dict(params)}
        )
        save_best(self.name, self.config.region, season, params)
        self._log.info(
            "%s tuned params @ block %d stored for %s/%s: %s",
            self.name, block_idx, self.config.region or "default", season, params,
        )
        return params

    def _apply_feature_filter(
        self,
        prep: PreparedInputs,
        season: str | None = None,
    ) -> PreparedInputs:
        """MI top-k pre-filter, driven by the `feature_filter` config block
        (absent/null top_k = no-op). Selection is recomputed when the season
        changes (same cadence as the best-params store) at fit time; predict
        passes season=None and reuses the fitted selection unchanged."""
        cfg = self._params.get("feature_filter") or {}
        top_k = cfg.get("top_k")
        if not top_k:
            return prep

        if season is not None and (
            self._selected_features is None or season != self._filter_season
        ):
            X = prep.X
            if isinstance(X, pd.DataFrame):
                X = X.astype(np.float64).to_numpy()
            self._selected_features = mi_select_features(
                X=X,
                y=self._mi_target(np.asarray(prep.y, dtype=np.float64)),
                feature_names=prep.feature_names,
                top_k=int(top_k),
                always_keep=tuple(cfg.get("always_keep", ())),
                seed=self.config.seed,
            )
            self._filter_season = season
            self._log.info(
                "%s MI filter (season=%s): kept %d/%d features",
                self.name, season,
                len(self._selected_features), len(prep.feature_names),
            )

        if self._selected_features is None:
            raise RuntimeError(
                "feature_filter enabled but no selection fitted; "
                "predict called before fit."
            )
        return subset_prepared(prep, self._selected_features)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f"{self.__class__.__name__}.predict called before fit."
            )

    @staticmethod
    def _set_seed(seed: int) -> None:
        import random
        random.seed(seed)
        np.random.seed(seed)


def tuning_log_callback(log, n_trials: int):
    """Optuna per-trial callback: streams search progress through `log` (INFO),
    so it reaches the app's live log (Optuna's own handler writes to stderr and
    never propagates to the root logger)."""
    def _cb(study, trial) -> None:
        value = float("nan") if trial.value is None else trial.value
        # "loss", not "MAE": the objective is whatever the family selects on
        # (Berhu for the GBDTs/DNNs, the distributional NLL for ddnn).
        log.info("  trial %d/%d: val loss=%.4f (best=%.4f)",
                 trial.number + 1, n_trials, value, study.best_value)
    return _cb


_REGISTRY: dict[str, type[BaseForecaster]] = {}


def register(name: str):
    """Decorator (`@register("lear")`) so the orchestrator can resolve a model
    family from a config string without hardcoded imports. The enforced contract
    is the runner's — fit/predict — not BaseForecaster inheritance, so the naive
    benchmark registers alongside the real families."""
    def _decorator(cls):
        missing = [m for m in ("fit", "predict") if not callable(getattr(cls, m, None))]
        if missing:
            raise TypeError(
                f"{cls.__name__} must define {missing} to be registered as a model."
            )
        if name in _REGISTRY:
            raise ValueError(f"Model family '{name}' already registered.")
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return _decorator


def get_forecaster(name: str, config: ModelConfig) -> BaseForecaster:
    """Instantiate a registered forecaster by name. Every family takes the
    ModelConfig, including the ones that ignore it (the naive)."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown model family '{name}'. "
            f"Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](config)
