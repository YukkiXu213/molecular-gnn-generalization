# src/train.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
import csv

import torch
from torch_geometric.loader import DataLoader

from src.data.dataset import ESOLDataset
from src.models.gcn import GCNRegressor
from src.models.gin import GINRegressor
from src.utils.seed import seed_everything
from src.utils.metrics import rmse, mae


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_split(path: Path):
    obj = json.loads(path.read_text())
    return obj["train_idx"], obj["val_idx"], obj["test_idx"]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, ys = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        preds.append(pred.cpu())
        ys.append(batch.y.view(-1).cpu())
    pred = torch.cat(preds, dim=0)
    y = torch.cat(ys, dim=0)
    return {"rmse": rmse(pred, y), "mae": mae(pred, y)}

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, ys = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        preds.append(pred.detach().cpu().view(-1))
        ys.append(batch.y.detach().cpu().view(-1))
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_csv", type=str, default=str(PROJECT_ROOT / "data/raw/esol_delaney.csv"))
    p.add_argument("--data_root", type=str, default=str(PROJECT_ROOT / "data"))
    p.add_argument("--processed_name", type=str, default="esol_pyg.pt")
    p.add_argument("--split_json", type=str, default=str(PROJECT_ROOT / "data/splits/esol_random_split.json"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="gcn", choices=["gcn", "gin"])

    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=80)

    args = p.parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device}")

    ds = ESOLDataset(
        root=args.data_root,
        raw_csv_path=args.raw_csv,
        processed_filename=args.processed_name,
        force_reprocess=False,
    )

    train_idx, val_idx, test_idx = load_split(Path(args.split_json))
    train_ds = ds[train_idx]
    val_ds = ds[val_idx]
    test_ds = ds[test_idx]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    in_dim = ds[0].x.size(-1)
    edge_dim = ds[0].edge_attr.size(-1)

    if args.model == "gcn":
        model = GCNRegressor(in_dim=in_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout).to(device)
    else:
        model = GINRegressor(in_dim=in_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout, edge_dim=edge_dim).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.MSELoss()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "outputs" / "runs" / f"{args.model}_esol_{run_id}"

    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    metrics_csv = run_dir / "metrics.csv"
    with metrics_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse", "val_rmse", "val_mae", "best_val_rmse"])


    best_val = float("inf")
    best_path = run_dir / "best.pt"
    history_path = run_dir / "history.jsonl"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            y = batch.y.view(-1)
            loss = loss_fn(pred, y)

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item() * batch.num_graphs
            n_graphs += batch.num_graphs

        train_mse = total_loss / max(1, n_graphs)
        val_metrics = evaluate(model, val_loader, device)

        record = {
            "epoch": epoch,
            "train_mse": train_mse,
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
        }
        with history_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

        if val_metrics["rmse"] < best_val:
            best_val = val_metrics["rmse"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "optim": optim.state_dict(),
                    "epoch": epoch,
                    "best_val_rmse": best_val,
                    "args": vars(args),
                },
                best_path,
            )

        
        with metrics_csv.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_mse, val_metrics["rmse"], val_metrics["mae"], best_val])


        if epoch % 10 == 0 or epoch == 1:
            print(f"[E{epoch:03d}] train_mse={train_mse:.4f}  val_rmse={val_metrics['rmse']:.4f}  val_mae={val_metrics['mae']:.4f}")

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, device)
    # ---- save test predictions (for scatter plot) ----
    y_true, y_pred = predict(model, test_loader, device)
    pred_path = run_dir / "test_predictions.csv"
    with pred_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred"])
        for a, b in zip(y_true, y_pred):
            writer.writerow([float(a), float(b)])

    print("[OK] saved test predictions:", pred_path)

    # save best summary
    (best_path_summary := run_dir / "best_summary.json").write_text(
        json.dumps({"best_val_rmse": best_val, "best_ckpt": str(best_path.name)}, indent=2)
    )

    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    print("[DONE] best_val_rmse=", ckpt["best_val_rmse"])
    print("[DONE] test:", test_metrics)
    print("[OUT]  ", run_dir)


if __name__ == "__main__":
    main()