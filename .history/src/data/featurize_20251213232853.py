# src/data/featurize.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from rdkit import Chem
from rdkit.Chem import rdchem


# --------- helpers ---------
def one_hot(x, allowable_set: List, unknown_value=None) -> List[int]:
    if x not in allowable_set:
        x = unknown_value if unknown_value in allowable_set else allowable_set[-1]
    return [int(x == s) for s in allowable_set]


def atom_features(atom: rdchem.Atom) -> np.ndarray:
    # Minimal but strong baseline features (common in molecular GNN tutorials)
    atom_symbol_set = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I", "Unknown"]
    degree_set = [0, 1, 2, 3, 4, 5, 6]
    charge_set = [-2, -1, 0, 1, 2]
    hybrid_set = [
        rdchem.HybridizationType.SP,
        rdchem.HybridizationType.SP2,
        rdchem.HybridizationType.SP3,
        rdchem.HybridizationType.SP3D,
        rdchem.HybridizationType.SP3D2,
        "other",
    ]

    sym = atom.GetSymbol()
    if sym not in atom_symbol_set:
        sym = "Unknown"

    hyb = atom.GetHybridization()
    if hyb not in hybrid_set:
        hyb = "other"

    feats = []
    feats += one_hot(sym, atom_symbol_set)
    feats += one_hot(atom.GetDegree(), degree_set, unknown_value=6)
    feats += one_hot(atom.GetFormalCharge(), charge_set, unknown_value=0)
    feats += one_hot(hyb, hybrid_set, unknown_value="other")
    feats.append(int(atom.GetIsAromatic()))
    feats.append(int(atom.IsInRing()))
    feats.append(atom.GetTotalNumHs(includeNeighbors=True))  # small integer

    return np.array(feats, dtype=np.float32)


def bond_features(bond: rdchem.Bond) -> np.ndarray:
    bond_type_set = [
        rdchem.BondType.SINGLE,
        rdchem.BondType.DOUBLE,
        rdchem.BondType.TRIPLE,
        rdchem.BondType.AROMATIC,
    ]

    btype = bond.GetBondType()
    feats = []
    feats += one_hot(btype, bond_type_set, unknown_value=rdchem.BondType.SINGLE)
    feats.append(int(bond.GetIsConjugated()))
    feats.append(int(bond.IsInRing()))
    feats.append(int(bond.GetStereo() != rdchem.BondStereo.STEREONONE))
    return np.array(feats, dtype=np.float32)


@dataclass
class GraphFeaturizer:
    add_hs: bool = False  # keep False for speed; can upgrade later

    def smiles_to_graph(
        self, smiles: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Returns:
          x: (num_nodes, node_feat_dim) float32
          edge_index: (2, num_edges) int64, bidirectional
          edge_attr: (num_edges, edge_feat_dim) float32 (or None)
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        if self.add_hs:
            mol = Chem.AddHs(mol)

        # Node features
        x = np.stack([atom_features(a) for a in mol.GetAtoms()], axis=0)

        # Edges (bidirectional)
        edge_index_list = []
        edge_attr_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            bf = bond_features(bond)

            edge_index_list.append((i, j))
            edge_attr_list.append(bf)
            edge_index_list.append((j, i))
            edge_attr_list.append(bf)

        if len(edge_index_list) == 0:
            # molecule with single atom (rare but possible)
            edge_index = np.zeros((2, 0), dtype=np.int64)
            # bond feature dim = len(bond_features) = 7
            bond_feat_dim = 7
            edge_attr = np.zeros((0, bond_feat_dim), dtype=np.float32)
        else:
            edge_index = np.array(edge_index_list, dtype=np.int64).T
            edge_attr = np.stack(edge_attr_list, axis=0).astype(np.float32)

        return x, edge_index, edge_attr
