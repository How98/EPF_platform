"""Live imbalance models (T7 step 4): daily fit, per-quarter predict. A subprocess.

    python -m scripts.imbalance_live fit [--day 2026-10-07]
    python -m scripts.imbalance_live predict --target "2026-10-07 10:15"
    python -m scripts.imbalance_live parity --day 2026-06-15

Runs as its own process, like operational_forecast: it loads LightGBM and the full
artifacts, which must not stay resident in the web process, and it opens no DuckDB
file (the server holds it). The server builds the artifact tails from the DB
(imbalance_update.build_tails); `predict` splices them in first.

fit: one TwoStageForecaster per artifact on every row before `day` 00:00 UTC with a
published target — the training set of the backtest's daily block, so a live
forecast reproduces the backtest (`parity`). E2 reads the tuned store
(EPF_PARAM_STORE); E1, the feed-gap fallback, is untuned (decided 2026-10-07).
Models are replaced atomically; a failed fit leaves yesterday's serving.

predict: both models on the target quarter -> LIVE_DIR/prediction.parquet, one row
per model with a status. Choosing E2 -> E1 -> spot is the caller's (step 5).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys

import numpy as np
import pandas as pd

from epf import PROJECT_ROOT
from epf.evaluation.orchestrate import build_walk_forward_config, instantiate_model, load_full_config
from epf.evaluation.runner import _distribution_columns
from epf.features.imbalance import splice_artifact, write_artifact
from epf.models.two_stage import AT, DOWN, UP, regimes
from scripts.imbalance_update import ARTIFACT_CONFIGS, LIVE_DIR, PREDICTION, artifact_path, tail_path

LOG = logging.getLogger("imbalance_live")

EVAL_CONFIG = PROJECT_ROOT / "configs" / "evaluation_imbalance.yaml"
MODEL = "two_stage"


def model_config(name: str) -> dict:
    cfg = load_full_config(EVAL_CONFIG, MODEL)
    params = cfg[MODEL]
    if name == "e1":
        params.pop("tuning", None)      # fixed-param fallback (2026-10-07)
    # The config's 22 threads would oversubscribe a small container; results may
    # then differ from the backtest at rounding level. In a container os.cpu_count()
    # is the host's cores, not the plan's vCPUs, hence the cap (2026-10-13).
    cap = int(os.environ.get("EPF_IMBALANCE_THREADS", 4))
    for stage in ("classifier", "regressor"):
        params[stage]["num_threads"] = min(params[stage].get("num_threads", 1), cap, os.cpu_count() or 1)
    return cfg


def model_path(name: str):
    return LIVE_DIR / f"{name}.pkl"


def fit(name: str, day: pd.Timestamp) -> dict:
    """Fit on every row before `day` with a published target; save atomically."""
    cfg = model_config(name)
    df = pd.read_parquet(artifact_path(name))
    target = cfg["artifact"]["target_col"]
    meta_cols = set(cfg["artifact"].get("metadata_cols") or [])
    features = [c for c in df.columns if c != target and c not in meta_cols]
    start = build_walk_forward_config(cfg["walk_forward"]).train_start
    rows = (df.index >= start) & (df.index < day) & df[target].notna()

    np.random.seed(cfg["model"].get("random_seed", 42))        # as the runner, per block
    model = instantiate_model(cfg["model"], cfg).fit(df.loc[rows, features], df.loc[rows, target])
    meta = {"name": name, "day": day, "fit_at": pd.Timestamp.now(tz="UTC"),
            "trained_through": df.index[rows].max(), "n_rows": int(rows.sum()),
            "features": features}
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = model_path(name).with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump((model, meta), fh)
    tmp.replace(model_path(name))
    # Training-sample regime shares, for the server's drift check (step 9) — a small
    # JSON beside the model, so the server never reads the artifact or unpickles.
    p = cfg[MODEL]
    r = regimes((df.loc[rows, target] - df.loc[rows, p["spot_col"]]).to_numpy(float), p.get("tol", 0.01))
    side = {"day": str(day), "trained_through": str(meta["trained_through"]), "n_rows": meta["n_rows"],
            "shares": {k: float(np.mean(r == v)) for k, v in (("down", DOWN), ("at", AT), ("up", UP))}}
    model_path(name).with_suffix(".json").write_text(json.dumps(side, indent=1))
    LOG.info("Fitted %s for %s: %d rows through %s", name, day.date(), meta["n_rows"],
             meta["trained_through"])
    return meta


def load(name: str):
    with open(model_path(name), "rb") as fh:
        return pickle.load(fh)


def predict_rows(model, meta: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Every forecast column the backtest writes (y_pred, quantiles, regime probs...)."""
    out = pd.DataFrame({"y_pred": model.predict(X[meta["features"]])}, index=X.index)
    dist, _ = _distribution_columns(model)
    extra = getattr(model, "_last_extra_cols", None) or {}
    return pd.concat([out, pd.DataFrame({**dist, **extra}, index=X.index)], axis=1)


def predict(target: pd.Timestamp) -> pd.DataFrame:
    """Splice the server's tails, then every model on `target`. A model with no
    complete row for the quarter (feed gap) or no saved fit gets a status, not a row."""
    rows = []
    for name in ARTIFACT_CONFIGS:
        try:
            if tail_path(name).exists():
                df = splice_artifact(artifact_path(name), pd.read_parquet(tail_path(name)))
                tail_path(name).unlink()
            else:
                df = pd.read_parquet(artifact_path(name))
            if target not in df.index:
                rows.append({"model": name, "status": "no_row"})
                continue
            model, meta = load(name)
            r = predict_rows(model, meta, df.loc[[target]]).iloc[0].to_dict()
            rows.append({"model": name, "status": "ok", "trained_through": meta["trained_through"],
                         "model_day": meta["day"], **r})
        except Exception as exc:                              # noqa: BLE001 - reported per model
            LOG.exception("Predict %s failed.", name)
            rows.append({"model": name, "status": f"error: {type(exc).__name__}: {exc}"[:300]})
    out = pd.DataFrame(rows)
    out.insert(0, "target_utc", target)
    out.insert(1, "issued_utc", pd.Timestamp.now(tz="UTC"))
    write_artifact(out, PREDICTION)
    return out


def parity(day: pd.Timestamp, name: str = "e2",
           run: str = "results/imbalance/two_stage_h15_e2_tuned") -> float:
    """Fit as the live job would for `day`, predict its quarters, compare with the
    backtest run's forecasts. Returns the max abs difference over y_pred."""
    meta = fit(name, day)
    model, _ = load(name)
    df = pd.read_parquet(artifact_path(name))
    X = df.loc[(df.index >= day) & (df.index < day + pd.Timedelta(days=1))]
    live = predict_rows(model, meta, X)
    ref = pd.read_parquet(PROJECT_ROOT / run / "forecasts.parquet").loc[live.index]
    cols = [c for c in live.columns if c in ref.columns]
    diff = (live[cols] - ref[cols]).abs().max()
    LOG.info("Parity %s %s: %d quarters, %d columns, max |diff| y_pred %.3g, any column %.3g",
             name, day.date(), len(live), len(cols), diff["y_pred"], diff.max())
    return float(diff["y_pred"])


def _utc(s: str) -> pd.Timestamp:
    ts = pd.Timestamp(s)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["fit", "predict", "parity"])
    p.add_argument("--day", type=_utc, default=pd.Timestamp.now(tz="UTC").floor("D"))
    p.add_argument("--target", type=_utc)
    args = p.parse_args(argv)

    if args.cmd == "fit":
        failed = []
        for name in ARTIFACT_CONFIGS:
            try:
                fit(name, args.day)
            except Exception:                                  # noqa: BLE001 - the other still fits
                LOG.exception("Fit %s failed; the previous model keeps serving.", name)
                failed.append(name)
        return 1 if failed else 0
    if args.cmd == "predict":
        if args.target is None:
            p.error("predict needs --target")
        out = predict(args.target)
        return 0 if (out["status"] == "ok").any() else 1
    return 0 if parity(args.day.floor("D")) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
