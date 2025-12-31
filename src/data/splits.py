# src/data/splits.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import List, Dict

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


@dataclass
class SplitResult:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def random_split(n: int, train=0.8, val=0.1, test=0.1, seed: int = 42) -> SplitResult:
    assert abs(train + val + test - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)

    n_train = int(n * train)
    n_val = int(n * val)

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    return SplitResult(train_idx, val_idx, test_idx)

def _scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""  # treat invalid as empty scaffold
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold


def scaffold_split(smiles_list: List[str], train=0.8, val=0.1, test=0.1, seed: int = 42) -> SplitResult:
    """
    Deterministic-ish scaffold split:
    - group indices by Bemis–Murcko scaffold
    - sort scaffold groups by descending size (common practice)
    - then assign groups to train/val/test to match ratios
    """
    assert abs(train + val + test - 1.0) < 1e-6
    n = len(smiles_list)

    scaffold_to_indices: Dict[str, List[int]] = {}
    for i, smi in enumerate(smiles_list):
        scaf = _scaffold_smiles(smi)
        scaffold_to_indices.setdefault(scaf, []).append(i)

    # sort groups: largest first, tie-breaker by scaffold string for determinism
    groups = sorted(scaffold_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_train = int(n * train)
    n_val = int(n * val)
    n_test = n - n_train - n_val

    train_idx, val_idx, test_idx = [], [], []
    for _, idxs in groups:
        if len(train_idx) + len(idxs) <= n_train:
            train_idx.extend(idxs)
        elif len(val_idx) + len(idxs) <= n_val:
            val_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    return SplitResult(
        train_idx=np.array(train_idx, dtype=np.int64),
        val_idx=np.array(val_idx, dtype=np.int64),
        test_idx=np.array(test_idx, dtype=np.int64),
    )