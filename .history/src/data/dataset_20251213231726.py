# src/data/dataset.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset

from .featurize import GraphFeaturizer


class ESOLDataset(InMemoryDataset):
    """
    Loads ESOL Delaney CSV and converts SMILES -> molecular graphs.

    Target:
      'measured log solubility in mols per litre'  (regression)
    """

    def __init__(
        self,
        root: str,
        raw_csv_path: str,
        processed_filename: str = "esol_pyg.pt",
        smiles_col: str = "smiles",
        target_col: str = "measured log solubility in mols per litre",
        transform=None,
        pre_transform=None,
        force_reprocess: bool = False,
    ):
        self.root = str(Path(root))
        self.raw_csv_path = str(raw_csv_path)
        self.processed_filename = processed_filename
        self.smiles_col = smiles_col
        self.target_col = target_col
        self.force_reprocess = force_reprocess

        super().__init__(root=self.root, transform=transform, pre_transform=pre_transform)

        # load processed
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        # not used by our manual pipeline, but required by PyG
        return [Path(self.raw_csv_path).name]

    @property
    def processed_file_names(self):
        return [self.processed_filename]

    def process(self):
        out_path = Path(self.processed_paths[0])
        if out_path.exists() and not self.force_reprocess:
            return

        df = pd.read_csv(self.raw_csv_path)
        if self.smiles_col not in df.columns:
            raise KeyError(f"Missing smiles col: {self.smiles_col}")
        if self.target_col not in df.columns:
            raise KeyError(f"Missing target col: {self.target_col}")

        featurizer = GraphFeaturizer(add_hs=False)
        data_list = []

        for idx, row in df.iterrows():
            smi = row[self.smiles_col]
            y_val = float(row[self.target_col])

            x, edge_index, edge_attr = featurizer.smiles_to_graph(smi)

            g = Data(
                x=torch.tensor(x, dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float),
                y=torch.tensor([y_val], dtype=torch.float),
                smiles=smi,
                idx=int(idx),
            )

            data_list.append(g)

        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        data, slices = self.collate(data_list)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save((data, slices), out_path)
