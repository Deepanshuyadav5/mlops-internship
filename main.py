import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from io import StringIO

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    #Configure root logger with both file and stdout handlers
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stdout handler (so Docker can capture output)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def write_metrics(path: str, metrics: dict) -> None:
    #Write metrics dict to JSON and also print to stdout
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    # Print final metrics JSON to stdout (Docker requirement)
    print(json.dumps(metrics, indent=2))


def write_error_metrics(path: str, version: str, error_msg: str) -> None:
    """Write error-state metrics JSON."""
    metrics = {
        "version": version,
        "status": "error",
        "error_message": error_msg,
    }
    write_metrics(path, metrics)

# Validation
REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_and_validate_config(config_path: str, logger: logging.Logger) -> dict:
    """Load YAML config and validate required fields."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None or not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be a string, got {type(cfg['version']).__name__}")

    logger.info("Config loaded and validated successfully")
    logger.info("  seed   = %d", cfg["seed"])
    logger.info("  window = %d", cfg["window"])
    logger.info("  version= %s", cfg["version"])
    return cfg


def load_and_validate_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    #Load CSV and validate structure.
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        # Handle CSVs where each line is wrapped in double quotes
        with open(path, "r", encoding="utf-8") as fh:
            raw_lines = fh.readlines()
        cleaned = "\n".join(line.strip().strip('"') for line in raw_lines if line.strip())
        df = pd.read_csv(StringIO(cleaned))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (0 rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Missing required column 'close'. Found columns: {list(df.columns)}"
        )

    logger.info("Dataset loaded: %d rows, %d columns", len(df), len(df.columns))
    logger.debug("Columns: %s", list(df.columns))
    return df


# Processing


def compute_rolling_mean(
    df: pd.DataFrame, window: int, logger: logging.Logger
) -> pd.Series:
    """Compute rolling mean on `close`.

    The first (window-1) values are NaN and are excluded from signal
    computation downstream.
    """
    rolling_mean = df["close"].rolling(window=window).mean()
    n_nan = int(rolling_mean.isna().sum())
    logger.info(
        "Rolling mean computed (window=%d). NaN rows (first %d): %d",
        window, window - 1, n_nan,
    )
    return rolling_mean


def generate_signal(
    df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger
) -> pd.Series:
    """Generate binary signal: 1 if close > rolling_mean, else 0.

    Rows where rolling_mean is NaN receive signal = 0.
    """
    signal = (df["close"] > rolling_mean).astype(int)
    # Explicitly set NaN-rolling-mean rows to 0
    signal[rolling_mean.isna()] = 0
    logger.info(
        "Signal generated. Total signals=1: %d, signals=0: %d",
        int(signal.sum()), int((signal == 0).sum()),
    )
    return signal
# Main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job – rolling-mean signal pipeline"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    # Fallback version for error metrics when config hasn't loaded yet
    version = "unknown"

    try:
        start_ts = time.perf_counter()
        logger.info("=" * 60)
        logger.info("JOB START | %s", datetime.now(timezone.utc).isoformat())
        logger.info("=" * 60)

        # 1. Config
        logger.info("Step 1/5: Loading config from '%s'", args.config)
        cfg = load_and_validate_config(args.config, logger)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        # 2. Set seed for reproducibility
        np.random.seed(seed)
        logger.info("Step 2/5: Random seed set to %d", seed)

        # 3. Load data
        logger.info("Step 3/5: Loading dataset from '%s'", args.input)
        df = load_and_validate_data(args.input, logger)

        # 4. Rolling mean
        logger.info("Step 4/5: Computing rolling mean (window=%d)", window)
        rolling_mean = compute_rolling_mean(df, window, logger)

        # 5. Signal generation
        logger.info("Step 5/5: Generating binary signal")
        signal = generate_signal(df, rolling_mean, logger)

        # --- Metrics ---
        elapsed_ms = round((time.perf_counter() - start_ts) * 1000)
        rows_processed = len(df)
        signal_rate = round(float(signal.mean()), 4)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": elapsed_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics)

        logger.info("-" * 40)
        logger.info("METRICS SUMMARY")
        logger.info("  rows_processed : %d", rows_processed)
        logger.info("  signal_rate    : %.4f", signal_rate)
        logger.info("  latency_ms     : %d", elapsed_ms)
        logger.info("-" * 40)
        logger.info("JOB END   | status=success | %s",
                     datetime.now(timezone.utc).isoformat())
        return 0

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        write_error_metrics(args.output, version, str(exc))
        logger.info("JOB END   | status=error | %s",
                     datetime.now(timezone.utc).isoformat())
        return 1


if __name__ == "__main__":
    sys.exit(main())
