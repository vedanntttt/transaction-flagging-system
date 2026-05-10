import torch
import torch.nn as nn
import torch.optim as optim
from src.models.hybrid_model import HybridAMLModel
import os
import sys
from datetime import datetime


class DualLogger:
    """Writes output to both terminal and a log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def compute_f1(pred, y):
    tp = ((pred == 1) & (y == 1)).sum().float()
    fp = ((pred == 1) & (y == 0)).sum().float()
    fn = ((pred == 0) & (y == 1)).sum().float()
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision.item(), recall.item(), f1.item()


def train():
    sys.stdout = DualLogger("training_log.txt")

    print(f"--- Training Run: {datetime.now()} ---")

    data_path = "data/processed_graph.pt"
    if not os.path.exists(data_path):
        print("ERROR: processed_graph.pt not found. Run data_loader.py first.")
        return

    print(f"Loading data from {data_path}...")
    data = torch.load(data_path, weights_only=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")
    data = data.to(device)

    num_neg = (data.y == 0).sum().float()
    num_pos = (data.y == 1).sum().float()
    ratio   = (num_neg / num_pos).item()
    print(f"Stats: {int(num_neg)} Legitimate vs {int(num_pos)} Fraud transactions.")
    print(f"Class imbalance ratio: {ratio:.1f}x  →  using as pos_weight")

    # ── Model ──────────────────────────────────────────────────────────────
    model = HybridAMLModel(num_node_features=6, num_edge_features=3)
    model = model.to(device)

    # ── Loss: BCEWithLogitsLoss with auto class weight ──────────────────────
    # pos_weight tells the loss to penalise missed fraud `ratio` times harder
    pos_weight = torch.tensor(ratio, device=device)
    criterion  = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)

    # ── Optimiser + LR Scheduler ────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=20, factor=0.5, min_lr=1e-5
    )

    # ── Training Loop with Early Stopping ───────────────────────────────────
    MAX_EPOCHS    = 300
    PATIENCE      = 30      # stop if no improvement for 30 epochs
    LOG_EVERY     = 10
    THRESHOLD     = 0.40    # classification threshold for logging metrics

    best_loss     = float('inf')
    patience_ctr  = 0

    print(f"\nStarting Training ({MAX_EPOCHS} epochs max, early stopping patience={PATIENCE})...")
    print(f"{'Epoch':<8} {'Loss':<10} {'Recall%':<10} {'Precision%':<12} {'F1':<8} {'LR'}")
    print("-" * 65)

    model.train()

    for epoch in range(MAX_EPOCHS):
        optimizer.zero_grad()

        logits = model(data.x, data.edge_index, data.edge_attr).squeeze()
        loss   = criterion(logits, data.y).mean()

        loss.backward()

        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        current_loss = loss.item()
        scheduler.step(current_loss)

        # ── Early Stopping Check ─────────────────────────────────────────
        if current_loss < best_loss - 1e-5:
            best_loss    = current_loss
            patience_ctr = 0
            torch.save(model.state_dict(), "src/models/saved_model.pth")
        else:
            patience_ctr += 1

        # ── Logging ──────────────────────────────────────────────────────
        if (epoch + 1) % LOG_EVERY == 0:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                pred  = (probs > THRESHOLD).float()
                prec, rec, f1 = compute_f1(pred, data.y)
                current_lr    = optimizer.param_groups[0]['lr']

            print(f"{epoch+1:<8} {current_loss:<10.4f} {rec*100:<10.1f} {prec*100:<12.1f} {f1:<8.4f} {current_lr:.6f}")

        if patience_ctr >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}  (no improvement for {PATIENCE} epochs).")
            break

    print("\nTraining Complete!")
    print(f"Best model (lowest loss={best_loss:.4f}) saved to src/models/saved_model.pth")


if __name__ == "__main__":
    train()