# src/models/gin.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool


class GINRegressor(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 4, dropout: float = 0.2, edge_dim: int = 7):
        super().__init__()
        assert num_layers >= 2

        self.dropout = dropout
        self.convs = nn.ModuleList()

        def mlp():
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        # first layer projects in_dim -> hidden_dim
        self.node_encoder = nn.Linear(in_dim, hidden_dim)

        for _ in range(num_layers):
            self.convs.append(GINEConv(nn=mlp(), edge_dim=edge_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = self.node_encoder(x)

        for conv in self.convs:
            x = conv(x, edge_index, edge_attr)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        g = global_mean_pool(x, batch)
        out = self.head(g).view(-1)
        return out
