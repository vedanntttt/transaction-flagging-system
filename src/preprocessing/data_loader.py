import pandas as pd
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import Data
import os

def load_and_process_data(csv_path):
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # 1. Basic Cleanup
    df.columns = df.columns.str.strip()
    rename_map = {
        'Timestamp':       'timestamp',
        'From Bank':       'from_bank',
        'Account':         'from_account',
        'To Bank':         'to_bank',
        'Account.1':       'to_account',
        'Amount Received': 'amount',
        'Is Laundering':   'label'
    }
    df = df.rename(columns=rename_map)
    df = df[['timestamp', 'from_account', 'to_account', 'amount', 'label']]

    # Convert timestamps to unix seconds
    print("Converting Timestamps to Numbers...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['timestamp'] = df['timestamp'].astype('int64') // 10**9

    # 2. Encode Account IDs
    print("Encoding Account IDs...")
    le = LabelEncoder()
    all_accounts = pd.concat([df['from_account'], df['to_account']]).unique()
    le.fit(all_accounts)

    df['from_id'] = le.transform(df['from_account'])
    df['to_id']   = le.transform(df['to_account'])

    num_nodes = len(all_accounts)
    print(f"Total unique accounts : {num_nodes}")
    print(f"Total transactions    : {len(df)}")

    # 3. Build REAL Node Features (6 per account)
    # ----------------------------------------------------------
    # Feature  0: out_count           — how many times this account SENT money
    # Feature  1: in_count            — how many times this account RECEIVED money
    # Feature  2: out_amount_total    — total amount sent
    # Feature  3: in_amount_total     — total amount received
    # Feature  4: out_fraud_ratio     — fraction of outgoing txns that are fraud
    # Feature  5: unique_counterparts — number of unique accounts it transacted with
    # ----------------------------------------------------------
    print("Building real node features (this may take a moment)...")

    node_features = np.zeros((num_nodes, 6), dtype=np.float32)

    # Aggregate per sender
    from_grp = df.groupby('from_id')
    out_count       = from_grp['amount'].count()
    out_amount      = from_grp['amount'].sum()
    out_fraud_count = from_grp['label'].sum()   # sum of 1s = fraud txns sent

    node_features[out_count.index, 0] = out_count.values
    node_features[out_amount.index, 2] = out_amount.values
    # fraud ratio: fraud_sent / total_sent  (avoid div-by-zero)
    fraud_ratio = (out_fraud_count / (out_count + 1e-6)).reindex(range(num_nodes), fill_value=0)
    node_features[:, 4] = fraud_ratio.values

    # Aggregate per receiver
    to_grp   = df.groupby('to_id')
    in_count  = to_grp['amount'].count()
    in_amount = to_grp['amount'].sum()

    node_features[in_count.index, 1] = in_count.values
    node_features[in_amount.index, 3] = in_amount.values

    # Unique counterparts (union of recipients and senders)
    out_unique = from_grp['to_id'].nunique()
    in_unique  = to_grp['from_id'].nunique()
    unique_cp  = out_unique.reindex(range(num_nodes), fill_value=0).values \
               + in_unique.reindex(range(num_nodes), fill_value=0).values
    node_features[:, 5] = unique_cp

    # Normalise all 6 features to zero-mean / unit-std
    mean = node_features.mean(axis=0)
    std  = node_features.std(axis=0) + 1e-6
    node_features = (node_features - mean) / std

    x = torch.tensor(node_features, dtype=torch.float)
    print(f"Node feature tensor shape: {x.shape}  (num_nodes x 6)")

    # 4. Build Graph Edges
    print("Building Graph Tensors...")
    src = torch.tensor(df['from_id'].values, dtype=torch.long)
    dst = torch.tensor(df['to_id'].values,   dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    # 3 Edge features: mean-normalised amount, mean-normalised time, log1p(amount)
    amount_norm = (df['amount'] - df['amount'].mean()) / (df['amount'].std() + 1e-6)
    time_norm   = (df['timestamp'] - df['timestamp'].mean()) / (df['timestamp'].std() + 1e-6)
    log_amount  = np.log1p(df['amount'].values).astype(np.float32)
    log_amount  = (log_amount - log_amount.mean()) / (log_amount.std() + 1e-6)

    edge_attr = torch.stack([
        torch.tensor(amount_norm.values, dtype=torch.float),
        torch.tensor(time_norm.values,   dtype=torch.float),
        torch.tensor(log_amount,         dtype=torch.float),
    ], dim=1)
    print(f"Edge feature tensor shape: {edge_attr.shape}  (num_edges x 3)")

    y = torch.tensor(df['label'].values, dtype=torch.float)

    graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

    df_sorted = df.sort_values('timestamp')
    return graph_data, df_sorted


if __name__ == "__main__":
    base_path  = r"c:\Users\Vedant\Desktop\Transaction Flagging\Transaction Flagging\data"
    input_file = os.path.join(base_path, "HI-Small_Trans.csv")
    output_graph = os.path.join(base_path, "processed_graph.pt")

    if os.path.exists(input_file):
        try:
            graph, df = load_and_process_data(input_file)
            print("Saving processed data...")
            torch.save(graph, output_graph)
            print(f"SUCCESS: Graph saved to {output_graph}")
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"ERROR: Could not find file at: {input_file}")