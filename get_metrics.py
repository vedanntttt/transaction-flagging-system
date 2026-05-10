import torch
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from src.models.hybrid_model import HybridAMLModel
import json

def generate_metrics():
    print("Loading Data & Model...")
    data_path = "new output/processed_graph.pt"
    model_path = "new output/saved_model.pth"

    data = torch.load(data_path, weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    model = HybridAMLModel(num_node_features=6, num_edge_features=3)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    print("Running Inference...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_attr).squeeze()
        probs = torch.sigmoid(logits)

    y_true = data.y.cpu().numpy()
    probs_cpu = probs.cpu().numpy()

    threshold = 0.40
    preds = (probs_cpu > threshold).astype(float)

    accuracy = accuracy_score(y_true, preds)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    metrics = {
        "threshold": threshold,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn
        }
    }

    with open("new output/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    
    print("Metrics written to new output/metrics.json")

if __name__ == "__main__":
    generate_metrics()
