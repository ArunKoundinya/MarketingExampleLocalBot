import json
import os
from datetime import datetime


EXPERIMENTS_PATH = "artifacts/experiments.json"


def log_experiment(model_name: str, params: dict, metrics: dict) -> None:
    os.makedirs(os.path.dirname(EXPERIMENTS_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "params": params,
        "metrics": metrics,
    }
    existing = []
    if os.path.exists(EXPERIMENTS_PATH):
        with open(EXPERIMENTS_PATH, "r") as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = []
    existing.append(record)
    with open(EXPERIMENTS_PATH, "w") as f:
        json.dump(existing, f, indent=2)


def print_experiment_table() -> None:
    if not os.path.exists(EXPERIMENTS_PATH):
        return
    with open(EXPERIMENTS_PATH, "r") as f:
        try:
            runs = json.load(f)
        except Exception:
            return
    if not runs:
        return

    # Determine which metrics are present across all runs
    all_metric_keys = []
    for r in runs:
        for k in r.get("metrics", {}).keys():
            if k not in all_metric_keys:
                all_metric_keys.append(k)

    col_w = 14
    header = f"  {'#':<4} {'Timestamp':<20} {'Model':<22}" + "".join(f"{k:>{col_w}}" for k in all_metric_keys)
    print("\n" + "=" * len(header))
    print("  EXPERIMENT HISTORY")
    print("=" * len(header))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, r in enumerate(runs, 1):
        metrics_str = ""
        for k in all_metric_keys:
            v = r.get("metrics", {}).get(k, "N/A")
            metrics_str += f"{(f'{v:.4f}' if isinstance(v, float) else str(v)):>{col_w}}"
        print(f"  {i:<4} {r['timestamp']:<20} {r['model']:<22}{metrics_str}")
    print("=" * len(header))
