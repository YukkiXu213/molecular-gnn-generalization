# scripts/plot_run.py
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True, help="e.g. outputs/runs/20251215_145036_gcn_esol")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    run_dir = project_root / args.run_dir

    metrics_path = run_dir / "metrics.csv"
    pred_path = run_dir / "test_predictions.csv"
    out_fig_dir = project_root / "outputs" / "figures"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) val curve
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        plt.figure()
        plt.plot(df["epoch"], df["val_rmse"])
        plt.xlabel("Epoch")
        plt.ylabel("Val RMSE")
        plt.title(f"Val RMSE Curve: {run_dir.name}")
        fig1 = out_fig_dir / f"{run_dir.name}_val_rmse.png"
        plt.savefig(fig1, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[OK] saved: {fig1}")
    else:
        print(f"[WARN] metrics.csv not found: {metrics_path}")

    # 2) test scatter
    if pred_path.exists():
        dfp = pd.read_csv(pred_path)
        plt.figure()
        plt.scatter(dfp["y_true"], dfp["y_pred"])
        plt.xlabel("y_true")
        plt.ylabel("y_pred")
        plt.title(f"Test Predictions: {run_dir.name}")
        fig2 = out_fig_dir / f"{run_dir.name}_test_scatter.png"
        plt.savefig(fig2, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[OK] saved: {fig2}")
    else:
        print(f"[WARN] test_predictions.csv not found: {pred_path}")


if __name__ == "__main__":
    main()
