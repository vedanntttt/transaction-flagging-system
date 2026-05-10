from flask import Flask, jsonify, send_from_directory
import torch
import numpy as np
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from src.models.hybrid_model import HybridAMLModel

app = Flask(__name__, static_folder='static')

# -------------------------------------------------------------------
# Load model + data once at startup
# -------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "processed_graph.pt")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "src", "models", "saved_model.pth")

data = None
probs = None
model_loaded = False
load_error = None

try:
    if os.path.exists(DATA_PATH) and os.path.exists(MODEL_PATH):
        data = torch.load(DATA_PATH, weights_only=False)
        model = HybridAMLModel(
            num_node_features=data.x.shape[1],
            num_edge_features=data.edge_attr.shape[1]
        )
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index, data.edge_attr)
            probs = torch.sigmoid(out).squeeze().numpy()
        model_loaded = True
        print(f"Model loaded. {len(probs):,} transactions ready.")
    else:
        missing = []
        if not os.path.exists(DATA_PATH): missing.append("processed_graph.pt")
        if not os.path.exists(MODEL_PATH): missing.append("saved_model.pth")
        load_error = f"Missing files: {', '.join(missing)}"
        print(f"WARNING: {load_error}")
except Exception as e:
    load_error = str(e)
    print(f"ERROR loading model: {e}")


# -------------------------------------------------------------------
# API Routes
# -------------------------------------------------------------------
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/status')
def status():
    return jsonify({
        "model_loaded": model_loaded,
        "error": load_error,
        "total_transactions": int(len(probs)) if probs is not None else 0,
        "total_frauds": int((data.y == 1).sum().item()) if data is not None else 0,
        "total_legit": int((data.y == 0).sum().item()) if data is not None else 0,
    })


@app.route('/api/metrics/<float:threshold>')
def metrics(threshold):
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    y = data.y.numpy()
    preds = (probs > threshold).astype(float)

    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + fp + tn + fn)

    return jsonify({
        "threshold": threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2),
        "accuracy": round(accuracy * 100, 2),
        "total_flagged": tp + fp,
        "confusion_matrix": [[tn, fp], [fn, tp]]
    })


@app.route('/api/threshold-sweep')
def threshold_sweep():
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    y = data.y.numpy()
    total_frauds = int((y == 1).sum())
    results = []

    for t in np.arange(0.05, 1.0, 0.05):
        t = round(float(t), 2)
        preds = (probs > t).astype(float)
        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        results.append({
            "threshold": t,
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
            "false_alarms": fp,
            "caught": tp,
            "total_frauds": total_frauds
        })

    return jsonify(results)


@app.route('/api/transactions')
def transactions():
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    from flask import request
    threshold = float(request.args.get('threshold', 0.95))
    filter_type = request.args.get('filter', 'all')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 100))
    account = request.args.get('account', '')

    y = data.y.numpy()
    preds = (probs > threshold).astype(float)
    edges = data.edge_index.numpy()

    # Build full array of indices
    indices = np.arange(len(probs))

    # Apply filters
    if filter_type == 'fraud':
        mask = preds == 1
        indices = indices[mask]
    elif filter_type == 'missed':
        mask = (y == 1) & (preds == 0)
        indices = indices[mask]
    elif filter_type == 'false_alarm':
        mask = (y == 0) & (preds == 1)
        indices = indices[mask]
    elif filter_type == 'caught':
        mask = (y == 1) & (preds == 1)
        indices = indices[mask]

    # Account search
    if account:
        try:
            acc = int(account)
            acc_mask = (edges[0][indices] == acc) | (edges[1][indices] == acc)
            indices = indices[acc_mask]
        except ValueError:
            pass

    total = len(indices)
    start = (page - 1) * per_page
    end = start + per_page
    page_indices = indices[start:end]

    rows = []
    for i in page_indices:
        i = int(i)
        rows.append({
            "id": i,
            "from": int(edges[0][i]),
            "to": int(edges[1][i]),
            "prob": round(float(probs[i]), 4),
            "predicted": "fraud" if preds[i] == 1 else "legit",
            "actual": "fraud" if y[i] == 1 else "legit",
            "correct": bool(preds[i] == y[i])
        })

    return jsonify({
        "transactions": rows,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page
    })


@app.route('/api/score-distribution')
def score_distribution():
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    y = data.y.numpy()
    bins = np.linspace(0, 1, 51)

    legit_hist, _ = np.histogram(probs[y == 0], bins=bins)
    fraud_hist, _ = np.histogram(probs[y == 1], bins=bins)

    return jsonify({
        "bins": [round(float(b), 2) for b in bins[:-1]],
        "legit": legit_hist.tolist(),
        "fraud": fraud_hist.tolist(),
        "stats": {
            "legit_mean": round(float(probs[y == 0].mean()), 4),
            "legit_median": round(float(np.median(probs[y == 0])), 4),
            "fraud_mean": round(float(probs[y == 1].mean()), 4),
            "fraud_median": round(float(np.median(probs[y == 1])), 4),
        }
    })


@app.route('/api/predict')
def predict():
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    from flask import request as flask_request
    from_acc  = flask_request.args.get('from_account', type=int)
    to_acc    = flask_request.args.get('to_account',   type=int)
    threshold = float(flask_request.args.get('threshold', 0.95))

    if from_acc is None and to_acc is None:
        return jsonify({"error": "Provide from_account or to_account"}), 400

    edges = data.edge_index.numpy()
    y     = data.y.numpy()

    if from_acc is not None and to_acc is not None:
        mask = (edges[0] == from_acc) & (edges[1] == to_acc)
    elif from_acc is not None:
        mask = edges[0] == from_acc
    else:
        mask = edges[1] == to_acc

    indices = np.where(mask)[0]

    if len(indices) == 0:
        return jsonify({
            "found": False,
            "message": "No transactions found for this account in the dataset.",
            "transactions": []
        })

    results = []
    for idx in indices[:100]:
        idx = int(idx)
        results.append({
            "id":        idx,
            "from":      int(edges[0][idx]),
            "to":        int(edges[1][idx]),
            "prob":      round(float(probs[idx]), 4),
            "predicted": "fraud" if probs[idx] > threshold else "legit",
            "actual":    "fraud" if y[idx] == 1 else "legit",
        })
    results.sort(key=lambda x: -x["prob"])

    max_prob    = max(r["prob"] for r in results)
    avg_prob    = round(float(np.mean([r["prob"] for r in results])), 4)
    fraud_count = sum(1 for r in results if r["predicted"] == "fraud")

    return jsonify({
        "found":              True,
        "account":            from_acc if from_acc is not None else to_acc,
        "total_transactions": int(len(indices)),
        "showing":            len(results),
        "max_prob":           max_prob,
        "avg_prob":           avg_prob,
        "fraud_count":        fraud_count,
        "risk_level":         "CRITICAL" if max_prob > 0.9 else "HIGH" if max_prob > 0.7 else "MEDIUM" if max_prob > 0.4 else "LOW",
        "transactions":       results,
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  AML Transaction Flagging Dashboard")
    print("  Open: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, port=5000)
