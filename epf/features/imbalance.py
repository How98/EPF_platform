"""15-minute imbalance-price feature artifact — the sibling of the hourly
day-ahead pipeline (feature_view + build_features), not a bend of it.

The information set is "everything published h minutes before the quarter
opens" (configs/<region>_imbalance_features.yaml: `lead_time_min`):
- realized balancing series enter lagged-only, in quarter steps, and every lag
  must clear its source's publication delay + h (validation.assert_lead_time_admissible);
- day-ahead series (spot, load and RES forecasts) are future-known at the quarter;
- 1-minute real-time series (E2) enter as window means ending at the last minute
  published at T−h: minute m (covering [m, m+1)) is visible once m + 1 + delay <= T−h.

Reads the DB with plain SELECTs and writes nothing to it, so it needs no view and
no DB lock. Same standing rules as the hourly pipeline: drop, don't impute; no
fill past what a source published.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from epf import DB_PATH, PROJECT_ROOT
from epf.data.database import connect as db_connect
from epf.features.calendar import build_calendar_features
from epf.features.lags import build_lag_features
from epf.features.validation import assert_lead_time_admissible, run_all_gates

QUARTER = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class RealizedSource:
    table: str
    publication_delay_min: int
    lags_q: tuple[int, ...]
    columns: tuple[str, ...]
    region: str | None = None    # None = the config's region

    @property
    def features(self) -> tuple[str, ...]:
        """Column names in the frame: another region's columns carry its suffix."""
        return tuple(f"{c}_{self.region.lower()}" for c in self.columns) \
            if self.region else self.columns


@dataclass(frozen=True)
class RealtimeSource:
    publication_delay_min: int
    windows_min: tuple[int, ...]
    columns: tuple[str, ...]


@dataclass(frozen=True)
class ImbalanceConfig:
    region: str
    holiday_country: str
    local_tz: str
    start: str
    output_path: Path
    target_col: str
    lead_time_min: int
    regime_breaks: Mapping[str, str]
    realized: Mapping[str, RealizedSource]            # group -> source (table defaults to the key)
    future_known: Mapping[str, Mapping[str, str]]     # table -> {DB column: feature}
    realtime: Mapping[str, RealtimeSource] = None     # table -> 1-minute source (E2)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ImbalanceConfig":
        with open(path, encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)
        realized = {t: RealizedSource(s.get("table", t), int(s["publication_delay_min"]),
                                      tuple(s["lags_q"]), tuple(s["columns"]), s.get("region"))
                    for t, s in raw["realized"].items()}
        cols = [c for s in realized.values() for c in s.features]
        if len(cols) != len(set(cols)):
            raise ValueError(f"A column appears in two realized sources: {cols}")
        if not any(raw["target_col"] in s.features for s in realized.values()):
            raise ValueError("target_col must be one of the realized columns.")
        return cls(
            region=raw["region"], holiday_country=raw["holiday_country"],
            local_tz=raw["local_tz"], start=raw["start"],
            output_path=PROJECT_ROOT / raw["output_path"],
            target_col=raw["target_col"], lead_time_min=int(raw["lead_time_min"]),
            regime_breaks=raw.get("regime_breaks") or {},
            realized=realized, future_known=raw.get("future_known") or {},
            realtime={t: RealtimeSource(int(s["publication_delay_min"]), tuple(s["windows_min"]),
                                        tuple(s["columns"]))
                      for t, s in (raw.get("realtime") or {}).items()},
        )

    @property
    def max_lag_q(self) -> int:
        return max(k for s in self.realized.values() for k in s.lags_q)


def to_quarters(s: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Put a series of mixed resolution on the quarter grid. A native-hourly hour
    (only a :00 row) holds its value across its four quarters — an hourly
    day-ahead price *is* the price of each quarter. An hour that publishes
    quarters keeps exactly those: a missing quarter stays missing, and nothing
    runs past the last hour the source published."""
    quarterly_hours = s.index[s.index.minute != 0].floor("h").unique()
    hour = grid.floor("h")
    held = s.reindex(hour).set_axis(grid).where(~hour.isin(quarterly_hours))
    return s.reindex(grid).fillna(held)


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def _read(con, table: str, cols, region: str, start: pd.Timestamp) -> pd.DataFrame:
    df = con.execute(
        f"SELECT timestamp_utc, {', '.join(cols)} FROM {table} "
        "WHERE region = ? AND timestamp_utc >= ? ORDER BY timestamp_utc",
        [region, start]).df()
    return df.set_index(pd.to_datetime(df.pop("timestamp_utc"), utc=True))


def realtime_windows(raw: pd.DataFrame, src: RealtimeSource, grid: pd.DatetimeIndex,
                     lead_time_min: int) -> pd.DataFrame:
    """Per quarter q: the mean of each column over the `w` minutes ending at the last
    minute visible at q − h, i.e. minute q − h − delay − 1. A window needs >= 80 % of
    its minutes; otherwise NaN (and the row is dropped — no fill)."""
    minutes = raw.asfreq("1min")
    last_visible = grid - pd.Timedelta(minutes=lead_time_min + src.publication_delay_min + 1)
    out = {}
    for w in src.windows_min:
        roll = minutes.rolling(f"{w}min", min_periods=max(1, int(0.8 * w))).mean()
        out.update({f"{c}_rt{w}m": roll[c].reindex(last_visible).to_numpy() for c in src.columns})
    return pd.DataFrame(out, index=grid)


def build_imbalance_frame(cfg: ImbalanceConfig, db_path: Path | str = DB_PATH,
                          since: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The artifact from `since` (default: cfg.start) to the last quarter with a
    published day-ahead price. Future quarters carry a NaN target and survive
    only while every lag is already published — which is exactly the set a live
    run at T−h can forecast."""
    # On the quarter grid: an unaligned `since` (the live job's now − 2 d) shifts
    # every grid point off the data and the build comes back empty.
    first = _utc(since or cfg.start).floor(QUARTER)
    load_from = max(first - cfg.max_lag_q * QUARTER, _utc(cfg.start))

    # Plain read-write open on purpose: DuckDB refuses mixed read-only/read-write
    # configs in one process, and this runs next to the app (see feature_view).
    with db_connect(db_path) as con:
        realized = [_read(con, s.table, s.columns, s.region or cfg.region, load_from)
                    .set_axis(s.features, axis=1) for s in cfg.realized.values()]
        future = {t: _read(con, t, list(m), cfg.region, load_from).rename(columns=m)
                  for t, m in cfg.future_known.items()}
        rt_from = load_from - pd.Timedelta(hours=3)  # covers h + delay + the longest window
        realtime = {t: _read(con, t, s.columns, cfg.region, rt_from)
                    for t, s in (cfg.realtime or {}).items()}

    da = future.get("day_ahead_prices")
    last = (da if da is not None and not da.empty else realized[0]).index.max()
    grid = pd.date_range(load_from, last.floor("h") + 3 * QUARTER, freq=QUARTER,
                         name="timestamp_utc")

    base = pd.concat([r.reindex(grid) for r in realized], axis=1)
    fk = pd.concat({c: to_quarters(f[c].dropna(), grid)
                    for f in future.values() for c in f.columns}, axis=1) \
        if future else pd.DataFrame(index=grid)

    lags = build_lag_features(
        base, {c: s.lags_q for s in cfg.realized.values() for c in s.features},
        step=QUARTER, suffix="q")
    cal = build_calendar_features(grid, cfg.holiday_country, cfg.local_tz)
    cal["quarter_of_hour"] = (grid.minute // 15).astype("int8")
    for name, date in cfg.regime_breaks.items():
        cal[name] = (grid >= pd.Timestamp(date, tz="UTC")).astype("int8")

    rt = [realtime_windows(realtime[t], s, grid, cfg.lead_time_min)
          for t, s in (cfg.realtime or {}).items()]
    out = pd.concat([base[[cfg.target_col]], lags, fk, *rt, cal], axis=1)
    out = out.loc[out.index >= max(first, load_from + cfg.max_lag_q * QUARTER)]
    out = out.dropna(subset=[c for c in out.columns if c != cfg.target_col])

    assert_lead_time_admissible(
        {t: (s.publication_delay_min, s.lags_q) for t, s in cfg.realized.items()},
        cfg.lead_time_min)
    run_all_gates(out, target_col=cfg.target_col,
                  actuals_lagged_only=[c for s in cfg.realized.values() for c in s.features])
    # Recorded with the artifact so every run on it can state its h (acceptance §10).
    out.attrs["lead_time_min"] = cfg.lead_time_min
    out.attrs["publication_delay_min"] = {t: s.publication_delay_min
                                          for t, s in {**cfg.realized, **(cfg.realtime or {})}.items()}
    return out


def update_imbalance_artifact(cfg: ImbalanceConfig, db_path: Path | str = DB_PATH,
                              tail_days: float | None = None) -> pd.DataFrame:
    """Write the artifact. With `tail_days` and an existing artifact, rebuild only
    from (its last row − tail_days) and splice — the live job's incremental mode.
    The tail must reach back past any row an earlier build dropped for a late feed."""
    path = cfg.output_path
    if tail_days is None or not path.exists():
        return write_artifact(build_imbalance_frame(cfg, db_path), path)
    since = pd.read_parquet(path, columns=[cfg.target_col]).index.max() - pd.Timedelta(days=tail_days)
    return splice_artifact(path, build_imbalance_frame(cfg, db_path, since=since))


def write_artifact(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Temp file + rename: a reader in another process never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, engine="pyarrow", compression="zstd", index=True)
    tmp.replace(path)
    return df


def splice_artifact(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """Replace the artifact's rows from new's first row on with `new`. The live job
    builds `new` from the DB in the server process and splices it in a subprocess:
    reading and rewriting the full parquet leaves ~500 MB resident."""
    old = pd.read_parquet(path)
    if list(new.columns) != list(old.columns) or old.attrs != new.attrs:
        raise ValueError("Config changed since the artifact was built: run a full build.")
    out = pd.concat([old.loc[old.index < new.index.min()], new]) if len(new) else old
    out.attrs = old.attrs
    return write_artifact(out, path)
