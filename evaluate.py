import torch
from sklearn.metrics import f1_score
from src.models.hybrid_model import HybridAMLModel
import os


def evaluate_thresholds():
    print("--- Loading Data & Model ---")
    data_path  = "data/processed_graph.pt"
    model_path = "src/models/saved_model.pth"

    if not os.path.exists(data_path) or not os.path.exists(model_path):
        print("ERROR: Missing processed_graph.pt or saved_model.pth")
        return

    data   = torch.load(data_path, weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data   = data.to(device)

    model = HybridAMLModel(num_node_features=6, num_edge_features=3)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    print("Running Inference...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_attr).squeeze()
        probs  = torch.sigmoid(logits)   # convert raw logits → probabilities

    y_true = data.y.cpu()
    probs_cpu = probs.cpu()

    total_frauds = (y_true == 1).sum().item()
    print(f"Total actual frauds: {total_frauds}")

    print("\n--- PERFORMANCE REPORT ---")
    header = f"{'Threshold':<10} | {'Caught':<8} | {'Recall%':<9} | {'False Alarms':<14} | {'Precision%':<12} | {'F1':<8}"
    print(header)
    print("-" * len(header))

    thresholds = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

    best_f1    = -1
    best_thresh = 0.40

    results = []
    for t in thresholds:
        pred = (probs_cpu > t).float()

        caught       = ((pred == 1) & (y_true == 1)).sum().item()
        false_alarms = ((pred == 1) & (y_true == 0)).sum().item()

        recall    = (caught / total_frauds) * 100  if total_frauds > 0 else 0
        precision = (caught / (caught + false_alarms)) * 100 if (caught + false_alarms) > 0 else 0
        f1        = f1_score(y_true.numpy(), pred.numpy(), zero_division=0)

        results.append((t, caught, recall, false_alarms, precision, f1))

        if f1 > best_f1:
            best_f1     = f1
            best_thresh = t

    for t, caught, recall, false_alarms, precision, f1 in results:
        marker = "  ***" if t == best_thresh else ""
        print(f"{t:<10.2f} | {caught:<8} | {recall:<8.1f}% | {false_alarms:<14} | {precision:<11.1f}% | {f1:<8.4f}{marker}")

    print("-" * len(header))
    print(f"\nBest Threshold by F1: {best_thresh:.2f}  (F1={best_f1:.4f})")
    print("Tip: Use a lower threshold to catch more fraud; higher to reduce false alarms.")


if __name__ == "__main__":
    evaluate_thresholds()