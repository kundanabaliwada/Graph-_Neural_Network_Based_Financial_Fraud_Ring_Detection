"""GraphSAGE node classifier implemented with PyTorch Geometric."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SAGEConv


class GraphSAGEClassifier(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(x, edge_index).relu()
        hidden = nn.functional.dropout(hidden, p=0.25, training=self.training)
        hidden = self.conv2(hidden, edge_index).relu()
        return self.lin(hidden).squeeze(-1)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_graphsage(
    features: np.ndarray,
    edge_index: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int,
    epochs: int = 60,
    hidden: int = 32,
) -> tuple[GraphSAGEClassifier, dict]:
    set_seed(seed)
    device = torch.device("cpu")
    x = torch.tensor(features, dtype=torch.float32, device=device)
    edges = torch.tensor(edge_index, dtype=torch.long, device=device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    train_idx = torch.tensor(train_mask, dtype=torch.bool, device=device)
    val_idx = torch.tensor(val_mask, dtype=torch.bool, device=device)

    model = GraphSAGEClassifier(features.shape[1], hidden).to(device)
    positives = float(y[train_idx].sum().item())
    negatives = float(train_idx.sum().item() - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

    best_state = None
    best_val = float("inf")
    patience = 12
    stalled = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edges)
        loss = loss_fn(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x, edges)
            val_loss = float(loss_fn(val_logits[val_idx], y[val_idx]).item()) if val_idx.any() else float(loss.item())
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss})
        if val_loss + 1e-4 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    meta = {
        "epochs_ran": len(history),
        "best_val_loss": best_val,
        "history": history[-8:],
        "hidden_channels": hidden,
        "architecture": "GraphSAGE-2layer",
    }
    return model, meta


@torch.no_grad()
def predict_graphsage(model: GraphSAGEClassifier, features: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    model.eval()
    x = torch.tensor(features, dtype=torch.float32)
    edges = torch.tensor(edge_index, dtype=torch.long)
    logits = model(x, edges)
    return torch.sigmoid(logits).cpu().numpy()


def save_graphsage(model: GraphSAGEClassifier, path: Path, in_channels: int, hidden: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "in_channels": in_channels, "hidden_channels": hidden},
        path,
    )


def load_graphsage(path: Path) -> GraphSAGEClassifier:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = GraphSAGEClassifier(payload["in_channels"], payload["hidden_channels"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
