# scripts/summarize_runs.py
from __future__ import annotations

import json
from pathlib import Path


def safe_read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main():
    project_root = Path(__file__).resolve().parents[1]
    runs_dir = project_root / "outputs" / "runs"
    if not runs_dir.exists():
        print(f"[ERR] runs dir not found: {runs_dir}")
        return

    rows = []
    for run in sorted(runs_dir.iterdir()):
        if not run.is_dir():
            continue

        cfg = safe_read_json(run / "config.json") or {}
        test = safe_read_json(run / "test_metrics.json") or {}
        best = safe_read_json(run / "best_summary.json") or {}

        rows.append(
            {
                "run": run.name,
                "model": cfg.get("model", "unknown"),
                "split": (cfg.get("split_json", "") or "").split("/")[-1] or "unknown",
                "epochs": cfg.get("epochs", ""),
                "best_val_rmse": best.get("best_val_rmse", ""),
                "test_rmse": test.get("rmse", ""),
                "test_mae": test.get("mae", ""),
            }
        )

    # print markdown
    print("## Experiment Summary\n")
    print("| Run | Model | Split | Epochs | Best Val RMSE | Test RMSE | Test MAE |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['run']} | {r['model']} | {r['split']} | {r['epochs']} | "
            f"{r['best_val_rmse']} | {r['test_rmse']} | {r['test_mae']} |"
        )

    # also write a csv-ish json for convenience
    out = project_root / "outputs" / "runs_summary.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\n[OK] Wrote {out}")


if __name__ == "__main__":
    main()
