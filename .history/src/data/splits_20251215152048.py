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
