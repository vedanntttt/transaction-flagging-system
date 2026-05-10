# Transaction Flagging System

Graph-based transaction flagging project for identifying suspicious transfers with a hybrid GNN model, offline evaluation scripts, and a small Flask dashboard for interactive inspection.

## Project layout

- `src/preprocessing/data_loader.py`: loads the transaction CSV and builds the graph tensors.
- `src/models/hybrid_model.py`: hybrid GNN + edge-feature model used for scoring transactions.
- `train.py`: trains the model and saves weights to `src/models/saved_model.pth`.
- `evaluate.py`, `optimize.py`, `visualize.py`: evaluation and threshold-analysis helpers.
- `server.py`: Flask app that serves the dashboard in `static/index.html`.
- `Transaction_Flagging_Colab.ipynb`: notebook workflow for Colab experiments.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

1. Put the source CSV in `data/`.
2. Generate graph tensors:

```bash
python src/preprocessing/data_loader.py
```

3. Train the model:

```bash
python train.py
```

4. Start the dashboard:

```bash
python server.py
```

## Notes

- Large datasets, model weights, and generated outputs are intentionally excluded from git.
- The Flask app expects `data/processed_graph.pt` and `src/models/saved_model.pth` to exist locally.
