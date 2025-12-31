# scripts/preprocess.py
from __future__ import annotations

import argparse
from pathlib import Path
import json

# --- make imports & paths stable ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]

from src.data.dataset import ESOLDataset  # noqa: E402
from src.data.splits import random_split, scaffold_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_csv", type=str, default=str(PROJECT_ROOT / "data/raw/esol_delaney.csv"))
    parser.add_argument("--root", type=str, default=str(PROJECT_ROOT / "data"))  # PyG root
    parser.add_argument("--processed_name", type=str, default="esol_pyg.pt")
    parser.add_argument("--split", type=str, default="random", choices=["random", "scaffold"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ds = ESOLDataset(
        root=args.root,
        raw_csv_path=args.raw_csv,
        processed_filename=args.processed_name,
        force_reprocess=args.force,
    )
    print(f"[OK] Dataset loaded. graphs={len(ds)}")
    print(f"[OK] Example graph: {ds[0]}")

    if args.split == "random":
        split = random_split(len(ds), seed=args.seed)
        split_name = "esol_random_split.json"
    else:
        smiles_list = [ds[i].smiles for i in range(len(ds))]
        split = scaffold_split(smiles_list, seed=args.seed)
        split_name = "esol_scaffold_split.json"

        project_root = Path(__file__).resolve().parents[1]
    splits_dir = project_root / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_path = splits_dir / split_name
    payload = {
        "seed": args.seed,
        "train_idx": split.train_idx.tolist(),
        "val_idx": split.val_idx.tolist(),
        "test_idx": split.test_idx.tolist(),
    }
    split_path.write_text(json.dumps(payload, indent=2))
    print(f"[OK] Saved split to {split_path}")


if __name__ == "__main__":
    main()                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
