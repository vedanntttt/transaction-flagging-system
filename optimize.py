import os

import torch

from src.models.hybrid_model import HybridAMLModel


def optimize():
    print("--- Loading Model for Optimization ---")

    data_path = "data/processed_graph.pt"
    model_path = "src/models/saved_model.pth"

    if not os.path.exists(data_path):
        print("Error: processed_graph.pt not found.")
        return

    if not os.path.exists(model_path):
        print("Error: src/models/saved_model.pth not found.")
        return

    data = torch.load(data_path, weights_only=False)

    model = HybridAMLModel(
        num_node_features=data.x.shape[1],
        num_edge_features=data.edge_attr.shape[1],
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    print("Generating Predictions (this takes a moment)...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_attr)
        probs = torch.sigmoid(logits).squeeze()

    print("\n--- THRESHOLD ANALYSIS ---")
    print(f"{'Threshold':<10} | {'Caught':<10} | {'% Recall':<10} | {'False Alarms':<15} | {'Precision':<10}")
    print("-" * 75)

    total_frauds = (data.y == 1).sum().item()
    thresholds = [0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99]

    for threshold in thresholds:
        pred = (probs > threshold).float()

        caught = ((pred == 1) & (data.y == 1)).sum().item()
        false_alarms = ((pred == 1) & (data.y == 0)).sum().item()

        recall = (caught / total_frauds) * 100 if total_frauds else 0
        precision = (caught / (caught + false_alarms + 1e-6)) * 100

        print(
            f"{threshold:<10.2f} | {caught:<10} | {recall:<9.1f}% | "
            f"{false_alarms:<15} | {precision:.1f}%"
        )

    print("-" * 75)
    print("Look for the row where 'False Alarms' is acceptable (e.g. < 100,000).")


if __name__ == "__main__":
    optimize()
