import torch
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from src.models.hybrid_model import HybridAMLModel
import os


def plot_confusion_matrix(threshold=0.40):
    """
    Generate and save the confusion matrix at the given threshold.
    Default threshold = 0.40 (better recall than the old 0.95).
    """
    print(f"Generating Report at threshold = {threshold}...")

    data_path  = "data/processed_graph.pt"
    model_path = "src/models/saved_model.pth"

    if not os.path.exists(data_path) or not os.path.exists(model_path):
        print("ERROR: Missing processed_graph.pt or saved_model.pth")
        return

    data  = torch.load(data_path, weights_only=False)
    model = HybridAMLModel(num_node_features=6, num_edge_features=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_attr).squeeze()
        probs  = torch.sigmoid(logits)   # raw logits → probabilities

    preds  = (probs > threshold).float()
    y_true = data.y

    # ── Confusion Matrix ────────────────────────────────────────────────────
    cm = confusion_matrix(y_true.numpy(), preds.numpy())

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predicted Legal', 'Predicted Fraud'],
                yticklabels=['Actual Legal', 'Actual Fraud'])

    plt.title(f'AI Fraud Detection Performance (Threshold {threshold})')
    plt.ylabel('True Label')
    plt.xlabel('AI Prediction')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.show()

    # ── Per-Class Metrics ───────────────────────────────────────────────────
    prec = precision_score(y_true.numpy(), preds.numpy(), zero_division=0)
    rec  = recall_score   (y_true.numpy(), preds.numpy(), zero_division=0)
    f1   = f1_score       (y_true.numpy(), preds.numpy(), zero_division=0)

    total_fraud = (y_true == 1).sum().item()
    caught      = cm[1, 1]
    missed      = cm[1, 0]
    false_alarms= cm[0, 1]

    print(f"\n{'='*45}")
    print(f"  FINAL STATS  (Threshold = {threshold})")
    print(f"{'='*45}")
    print(f"  Total Actual Fraud     : {total_fraud}")
    print(f"  Frauds CAUGHT (TP)     : {caught}  ({caught/total_fraud*100:.1f}%)")
    print(f"  Frauds MISSED (FN)     : {missed}  ({missed/total_fraud*100:.1f}%)")
    print(f"  False Alarms (FP)      : {false_alarms}")
    print(f"{'─'*45}")
    print(f"  Precision              : {prec*100:.1f}%")
    print(f"  Recall                 : {rec*100:.1f}%")
    print(f"  F1 Score               : {f1:.4f}")
    print(f"{'='*45}")
    print("Confusion matrix saved as 'confusion_matrix.png'")


if __name__ == "__main__":
    plot_confusion_matrix(threshold=0.40)