from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
import pandas as pd
import yaml

LOG = logging.getLogger(__name__)

# region: config
@dataclass(frozen=True)
class WalkForwardConfig:
    """
    Walk-forward evaluation configuration. Frozen so it can be hashed
    into run identifiers and passed by value to every helper.
    """
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    recalibration_step_hours: int
    min_train_hours: int = 8760 #one year, small window warning threshold
    train_window_hours: int | None = None

    def __post_init__(self) -> None:
        # Frozen dataclasses still execute __post_init__ for validation.
        for name in ("train_start", "test_start", "test_end"):
            ts = getattr(self, name)
            if not isinstance(ts, pd.Timestamp):
                raise TypeError(f"{name} must be pd.Timestamp; got {type(ts).__name__}.")
            if ts.tz is None:
                raise ValueError(f"{name} must be tz-aware (expected UTC); got {ts}.")

        if self.train_start >= self.test_start:
            raise ValueError(
                f"train_start ({self.train_start}) must precede "
                f"test_start ({self.test_start})."
            )
        if self.test_start >= self.test_end:
            raise ValueError(
                f"test_start ({self.test_start}) must precede "
                f"test_end ({self.test_end})."
            )
        if self.recalibration_step_hours <= 0:
            raise ValueError(
                f"recalibration_step_hours must be positive; "
                f"got {self.recalibration_step_hours}."
            )
        if self.min_train_hours <= 0:
            raise ValueError(
                f"min_train_hours must be positive; got {self.min_train_hours}."
            )
        if self.train_window_hours is not None and self.train_window_hours <= 0:
            raise ValueError(
                f"train_window_hours must be positive or None; "
                f"got {self.train_window_hours}."
            )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "WalkForwardConfig":
        """
        Load and freeze a config file. Date strings are parsed as UTC.
        """
        with open(path, "r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)

        # Tolerate either flat keys or nested under 'walk_forward'.
        if "walk_forward" in raw:
            raw = raw["walk_forward"]

        return cls(
            train_start=pd.Timestamp(raw["train_start"], tz="UTC"),
            test_start=pd.Timestamp(raw["test_start"], tz="UTC"),
            test_end=pd.Timestamp(raw["test_end"], tz="UTC"),
            recalibration_step_hours=int(raw["recalibration_step_hours"]),
            min_train_hours=int(raw.get("min_train_hours", 8760)),
            train_window_hours=(
                int(raw["train_window_hours"])
                if raw.get("train_window_hours") is not None
                else None
            ),
        )
# endregion


# region: iterator
def iterate_walk_forward(df: pd.DataFrame, cfg: WalkForwardConfig) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Yield (train_idx, test_idx) tuples for each recalibration window.

    For weekly recalibration over H1 2025, this yields ~26 tuples where
    each test_idx is one contiguous 168-hour block and each train_idx
    contains every artifact row strictly preceding that block.

    Both indices are intersected with `df.index`, so genuine ENTSOE
    publication gaps in the artifact propagate naturally
    — train_idx and test_idx contain only timestamps actually present
    in the data.
    """
    _validate_inputs(df, cfg)

    # Build the boundary timestamps for each recalibration block.
    step = pd.Timedelta(hours=cfg.recalibration_step_hours)
    block_starts = pd.date_range(
        start=cfg.test_start,
        end=cfg.test_end,
        freq=step,
    )
    # date_range with freq=step yields starts only; the last block ends at test_end.

    artifact_idx = df.index  
    n_yielded = 0

    for k, block_start in enumerate(block_starts):
        block_end_exclusive = min(block_start + step, cfg.test_end + pd.Timedelta(hours=1))

        # Test slice: artifact rows in [block_start, block_end_exclusive)
        test_mask = (artifact_idx >= block_start) & (artifact_idx < block_end_exclusive)
        test_idx = artifact_idx[test_mask]

        if len(test_idx) == 0:
            LOG.debug(
                "Step %d: no artifact rows in test block [%s, %s); skipping.",
                k, block_start, block_end_exclusive,
            )
            continue

        # Train slice: artifact rows strictly before block_start.
        if cfg.train_window_hours is None:
            train_lo = cfg.train_start
        else:
            train_lo = max(
                cfg.train_start,
                block_start - pd.Timedelta(hours=cfg.train_window_hours),
            )

        train_mask = (artifact_idx >= train_lo) & (artifact_idx < block_start)
        train_idx = artifact_idx[train_mask]

        # Soft floor: warn once if the first window is undersized.
        if k == 0 and len(train_idx) < cfg.min_train_hours:
            LOG.warning(
                "First training window has %d rows; below min_train_hours=%d. "
                "Results may be unstable.",
                len(train_idx), cfg.min_train_hours,
            )

        # Hard invariant — the handoff §7.1, §10.5 acceptance criterion.
        # Must hold for every yielded pair.
        if len(train_idx) > 0 and len(test_idx) > 0:
            if train_idx.max() >= test_idx.min():
                raise AssertionError(
                    f"Leakage at step {k}: max(train_idx)={train_idx.max()} "
                    f">= min(test_idx)={test_idx.min()}. This is a bug in "
                    f"iterate_walk_forward."
                )

        n_yielded += 1
        yield train_idx, test_idx

    LOG.info(
        "Walk-forward iterator: yielded %d (train, test) pairs over "
        "[%s, %s] with step=%dh.",
        n_yielded, cfg.test_start, cfg.test_end, cfg.recalibration_step_hours,
    )
# endregion


# region: validation
def _validate_inputs(df: pd.DataFrame, cfg: WalkForwardConfig) -> None:
    """Fail fast on malformed inputs."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            f"df must have a DatetimeIndex; got {type(df.index).__name__}."
        )
    if df.index.tz is None:
        raise ValueError("df.index must be tz-aware (expected UTC).")
    if not df.index.is_monotonic_increasing:
        raise ValueError("df.index must be monotonic increasing.")
    if not df.index.is_unique:
        raise ValueError("df.index must be unique (no duplicate timestamps).")

    # The artifact must contain at least the test window. Train data
    # before test_start may be partial if train_start precedes the
    # artifact's earliest row, which is fine (train_idx will just start
    # later than cfg.train_start).
    if cfg.test_start < df.index.min() or cfg.test_end > df.index.max():
        raise ValueError(
            f"Test window [{cfg.test_start}, {cfg.test_end}] not fully "
            f"contained in artifact range [{df.index.min()}, {df.index.max()}]."
        )
# endregion