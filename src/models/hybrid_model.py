import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class HybridAMLModel(nn.Module):
    """
    Improved Hybrid GNN model for Anti-Money Laundering detection.

    Changes vs original:
    - 3 GCNConv layers  (was 2) for deeper neighbourhood reasoning
    - BatchNorm1d after each GCN layer for training stability
    - Deeper classifier head (3 linear layers)
    - NO Sigmoid in forward() — raw logits are returned so that
      BCEWithLogitsLoss can be used (numerically more stable)
    """

    def __init__(self, num_node_features=6, num_edge_features=3, hidden_dim=64):
        super(HybridAMLModel, self).__init__()

        # ── 1. GNN Layers ──────────────────────────────────────────────────
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.bn1   = nn.BatchNorm1d(hidden_dim)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2   = nn.BatchNorm1d(hidden_dim)

        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.bn3   = nn.BatchNorm1d(hidden_dim)

        # ── 2. Edge (Transaction) Feature Processor ─────────────────────────
        self.edge_processor = nn.Sequential(
            nn.Linear(num_edge_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # ── 3. Classifier Head ──────────────────────────────────────────────
        # Input: [src_embed | dst_embed | edge_embed]  => hidden_dim * 3
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            # NOTE: No Sigmoid here — BCEWithLogitsLoss handles it internally
        )

    def forward(self, x, edge_index, edge_attr):
        # ── A. Graph Convolution (account-level context) ────────────────────
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # ── B. Transaction Feature Projection (edge-level) ──────────────────
        transaction_embed = self.edge_processor(edge_attr)

        # ── C. Combine Sender + Receiver + Transaction ───────────────────────
        src_embed = x[edge_index[0]]
        dst_embed = x[edge_index[1]]

        combined = torch.cat([src_embed, dst_embed, transaction_embed], dim=1)

        # Returns RAW LOGITS (no Sigmoid) — apply torch.sigmoid() at inference
        return self.classifier(combined)