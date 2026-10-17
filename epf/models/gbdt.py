"""What LightGBM and XGBoost share: one global model over the artifact, native
categoricals with fixed domains, a booster per fit. The families differ only in
dataset construction, how a custom objective is anchored at the price level, and
where the validation score is read (`_make_data` / `_train` / `_predict`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from epf.models.base import CALENDAR_CATEGORIES, BaseForecaster, ModelConfig, PreparedInputs


def cast_categorical(df: pd.DataFrame, categorical_cols: tuple[str, ...]) -> pd.DataFrame:
    """Cast `categorical_cols` to pandas Categorical, over CALENDAR_CATEGORIES'
    fixed domain where it has one, so train/test slices share one schema."""
    out = df.copy()
    for col in categorical_cols:
        if col not in out.columns:
            continue
        if col in CALENDAR_CATEGORIES:
            out[col] = pd.Categorical(out[col].astype(int),
                                      categories=CALENDAR_CATEGORIES[col], ordered=False)
        else:
            out[col] = out[col].astype("category")
    return out


class GBDTForecaster(BaseForecaster):
    """Hyperparameters come from the best-params store per (region, season); Optuna
    searches only a season with no stored entry. `fixed_params` hold everything not
    searched, including `n_estimators` / `early_stopping_rounds`."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__(config)
        self._booster: Any = None

    @property
    def _fixed(self) -> dict[str, Any]:
        return dict(self._params.get("fixed_params", {}))

    def prepare_inputs(self, feature_df: pd.DataFrame, config: ModelConfig) -> PreparedInputs:
        """Calendar columns cast to Categorical; X stays a DataFrame because the
        category dtype is what both libraries read (numpy cannot carry it)."""
        categorical = tuple((config.params or {}).get("feature_handling", {})
                            .get("categorical_columns", ()))
        df = cast_categorical(feature_df, categorical)
        X = df.drop(columns=[config.target_col])
        return PreparedInputs(
            X=X, y=df[config.target_col].to_numpy(dtype=np.float64), index=df.index,
            feature_names=list(X.columns),
            extras={"categorical_cols": [c for c in categorical if c in X.columns]},
        )

    def _fit_final(self, data: Any, params: dict[str, Any]) -> None:
        self._booster = self._train(data, params, self.config.seed)[0]
