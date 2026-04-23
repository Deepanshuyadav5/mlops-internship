# MLOps Batch Job – Rolling-Mean Signal Pipeline

A minimal MLOps-style batch job that reads OHLCV data, computes a rolling mean on `close`, generates a binary trading signal, and produces structured metrics JSON + detailed logs.

## Features

- **Reproducibility** – Deterministic runs via YAML config + NumPy seed
- **Observability** – Timestamped logs (`run.log`) + machine-readable metrics (`metrics.json`)
- **Deployment-ready** – Dockerized, single-command execution

## Project Structure

```
├── main.py             # Main pipeline script
├── config.yaml         # Pipeline configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Pinned Python dependencies
├── Dockerfile          # Docker build configuration
├── metrics.json        # Sample output from successful run
├── run.log             # Sample log from successful run
└── README.md           # This file
```

## Configuration (`config.yaml`)

```yaml
seed: 42       # Random seed for reproducibility
window: 5      # Rolling mean window size
version: "v1"  # Pipeline version tag
```

## Pipeline Steps

1. **Load & validate config** – Parse YAML, check required fields (`seed`, `window`, `version`)
2. **Set random seed** – `numpy.random.seed(seed)` for determinism
3. **Load & validate data** – Read CSV, verify `close` column exists, check non-empty
4. **Rolling mean** – Compute rolling mean on `close` with configured `window`. First `window-1` rows produce NaN (excluded from signal → set to 0)
5. **Signal generation** – `signal = 1` if `close > rolling_mean`, else `signal = 0`
6. **Metrics & timing** – Compute `rows_processed`, `signal_rate`, `latency_ms`; write to JSON

## Local Run

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run

```bash
python main.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Includes `data.csv` and `config.yaml`
- Produces `metrics.json` and `run.log` inside the container
- Prints final metrics JSON to stdout
- Exits with code 0 on success, non-zero on failure

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 24,
  "seed": 42,
  "status": "success"
}
```

## Error Handling

If the pipeline encounters an error (missing file, invalid config, etc.), it still writes `metrics.json`:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

All exceptions are logged to both `run.log` and stdout.
