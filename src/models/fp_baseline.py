# src/baselines/fp_baseline.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


def morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros((n_bits,), dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    # ConvertToNumpyArray exists in rdkit.DataStructs
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(np.float32)


def load_split(path: Path):
    obj = json.loads(path.read_text())
    return np.array(obj["train_idx"]), np.array(obj["val_idx"]), np.array(obj["test_idx"])


def eval_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {"rmse": float(rmse), "mae": float(mae)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/esol_delaney.csv")
    parser.add_argument("--split_json", type=str, default="data/splits/esol_scaffold_split.json")
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--target_col", type=str, default="measured log solubility in mols per litre")

    parser.add_argument("--model", type=str, default="ridge", choices=["ridge", "rf"])
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n_bits", type=int, default=2048)

    # ridge
    parser.add_argument("--alpha", type=float, default=1.0)
    # rf
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    csv_path = project_root / args.csv
    split_path = project_root / args.split_json

    df = pd.read_csv(csv_path)
    smiles = df[args.smiles_col].astype(str).tolist()
    y = df[args.target_col].astype(float).values

    print("[INFO] Building Morgan fingerprints...")
    X = np.stack([morgan_fp(s, radius=args.radius, n_bits=args.n_bits) for s in smiles], axis=0)

    train_idx, val_idx, test_idx = load_split(split_path)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    if args.model == "ridge":
        model = Ridge(alpha=args.alpha, random_state=args.random_state)
    else:
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_m = eval_metrics(y_val, val_pred)
    test_m = eval_metrics(y_test, test_pred)

    print("[VAL]", val_m)
    print("[TEST]", test_m)


if __name__ == "__main__":
    main()
