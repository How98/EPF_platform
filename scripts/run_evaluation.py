"""Walk-forward evaluation CLI. All orchestration lives in
epf/evaluation/orchestrate.py (shared with the Forecasts page).

    python -m scripts.run_evaluation [--config configs/evaluation.yaml] [--run-id X]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from epf.evaluation.orchestrate import (
    DEFAULT_CONFIG_PATH,
    load_full_config,
    run_from_config,
)


def main(args: argparse.Namespace) -> int:
    """Returns the process exit code."""
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("run_evaluation")

    try:
        load_dotenv()  # load .env if present

        log.info("Loading config from %s", args.config)
        cfg = load_full_config(args.config, model_name=args.model)
        if args.artifact:
            cfg["artifact"]["path"] = str(args.artifact)
        result, out_dir = run_from_config(cfg, run_id=args.run_id)

        m = result.metrics
        print(
            f"[{result.model_name}] "
            f"n={len(result.forecasts)}  "
            f"MAE={m['mae']:.3f}  "
            f"RMSE={m['rmse']:.3f}  "
            f"sMAPE={m['smape']:.4f}  "
            f"rMAE={m['rmae']:.3f}  "
            f"-> {out_dir}"
        )
        return 0

    except Exception as exc:
        log.exception("Evaluation failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-forward evaluation harness."
    )
    p.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help=f"Path to the evaluation YAML (default: {DEFAULT_CONFIG_PATH}).",
    )
    p.add_argument(
        "--model", type=str, default=None,
        help="Override model.name from the YAML (any registered family).",
    )
    p.add_argument(
        "--run-id", type=str, default=None,
        help="Override the run_id from the YAML. Useful for ad-hoc runs.",
    )
    p.add_argument(
        "--artifact", type=Path, default=None,
        help="Override artifact.path from the YAML (e.g. one artifact per lead time).",
    )
    p.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main(parse_args()))
