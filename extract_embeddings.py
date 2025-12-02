'''
After MoleMCL.py works properly, this file is executed. 
Command for extracting embeddings using DCM masking:
--dataset_root dataset/qac_combined \
  --dataset_name qac_combined \
  --checkpoint ./runs/no_dcm/no_dcm_encoder.pth \
  --out_npz ./runs/no_dcm/no_dcm_embeddings.npz \
  --out_csv ./runs/no_dcm/no_dcm_embeddings.csv \
  --batch_size 1024 --num_workers 4 \
  --num_layer 5 --emb_dim 300 --JK last --gnn_type gin --dropout_ratio 0.5

Command for extracting embeddings using no DCM masking:
python extract_embeddings.py \
  --dataset_root dataset/qac_combined \
  --dataset_name qac_combined \
  --checkpoint ./runs/with_dcm/dcm_encoder.pth \
  --out_npz ./runs/with_dcm/dcm_embeddings.npz \
  --out_csv ./runs/with_dcm/dcm_embeddings.csv \
  --batch_size 1024 --num_workers 4 \
  --num_layer 5 --emb_dim 300 --JK last --gnn_type gin --dropout_ratio 0.5

'''
import argparse, os, torch, numpy as np, pandas as pd
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from loader import MoleculeDataset
from model import GNN

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, default="dataset/qac_combined")
    ap.add_argument("--dataset_name", type=str, default="qac_combined")
    ap.add_argument("--checkpoint", type=str, required=True)          # e.g. ./runs/no_dcm/encoder.pth
    ap.add_argument("--out_npz", type=str, required=True)             # e.g. ./runs/no_dcm/embeddings.npz
    ap.add_argument("--out_csv", type=str, required=True)             # e.g. ./runs/no_dcm/embeddings.csv
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    # must match training
    ap.add_argument("--num_layer", type=int, default=5)
    ap.add_argument("--emb_dim", type=int, default=300)
    ap.add_argument("--JK", type=str, default="last")
    ap.add_argument("--gnn_type", type=str, default="gin")
    ap.add_argument("--dropout_ratio", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Dataset (no masking)
    dataset = MoleculeDataset(args.dataset_root, dataset=args.dataset_name)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Rebuild encoder GNN and load weights
    gnn = GNN(args.num_layer, args.emb_dim, JK=args.JK, drop_ratio=args.dropout_ratio, gnn_type=args.gnn_type).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    gnn.load_state_dict(state)
    gnn.eval()

    all_emb, all_lbl, all_idx = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = batch.to(device)
            node_h = gnn(batch.x, batch.edge_index, batch.edge_attr)          # [num_nodes, D]
            graph_h = global_mean_pool(node_h, batch.batch)                   # [B, D]  (pre-projection embedding)
            all_emb.append(graph_h.cpu())
            # labels are graph-level (0/1)
            all_lbl.append(batch.y.view(-1).cpu())
            # keep row indices to align with smiles.csv
            # PyG preserves original order in this loader; we can track via a running counter if needed
            # Here we record absolute indices of this mini-batch within the dataset:
            start = i * loader.batch_size
            idxs = torch.arange(start, start + graph_h.size(0))
            all_idx.append(idxs)

    E = torch.cat(all_emb, dim=0).numpy()
    y = torch.cat(all_lbl, dim=0).numpy().astype(int)
    idx = torch.cat(all_idx, dim=0).numpy()

    # Attach smiles (already saved by dataset processing)
    smiles_path = os.path.join(args.dataset_root, "processed", "smiles.csv")
    smiles = pd.read_csv(smiles_path, header=None)[0].tolist()
    smiles_col = [smiles[i] for i in idx]

    # Save .npz
    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
    np.savez(args.out_npz, h_embeddings=E, labels=y, indices=idx, smiles=np.array(smiles_col, dtype=object))

    # Save .csv (for quick inspection)
    df = pd.DataFrame({
        "index": idx,
        "label": y,
        **{f"e{k}": E[:, k] for k in range(E.shape[1])},
        "smiles": smiles_col
    })
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print(f"Saved: {args.out_npz} and {args.out_csv}")
    print(f"Shapes: embeddings={E.shape}, labels={y.shape}")

if __name__ == "__main__":
    main()
