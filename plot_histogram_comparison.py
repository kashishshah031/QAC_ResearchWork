'''
Plot DCM and no DCM masking histrogram
Command :
python plot_histogram_comparison.py \
--no_dcm_npz ./runs/no_dcm/embeddings.npz \
  --with_dcm_npz ./runs/with_dcm/embeddings.npz \
  --out_dir ./runs/analysis


'''

import os, argparse, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_distances
from scipy.stats import ks_2samp

def analyze_embeddings(npz_path, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    data = np.load(npz_path, allow_pickle=True)
    E, y = data["h_embeddings"], data["labels"]

    # split
    qac = E[y == 1]
    non = E[y == 0]
    print(f"[{tag}] QAC={len(qac)}, nonQAC={len(non)}")

    # centroid of QAC embeddings
    centroid = qac.mean(axis=0, keepdims=True)

    # cosine distances to QAC centroid
    d_qac = cosine_distances(qac, centroid).ravel()
    d_non = cosine_distances(non, centroid).ravel()

    # summary metrics
    med_qac, med_non = np.median(d_qac), np.median(d_non)
    gap = med_non - med_qac
    ks = ks_2samp(d_qac, d_non).statistic

    stats = {
        "median_QAC": float(med_qac),
        "median_nonQAC": float(med_non),
        "median_gap": float(gap),
        "KS_statistic": float(ks),
    }
    json.dump(stats, open(os.path.join(out_dir, f"{tag}_metrics.json"), "w"), indent=2)

    # Save per-molecule distances
    df = pd.DataFrame({
        "label": np.concatenate([np.ones_like(d_qac), np.zeros_like(d_non)]),
        "distance": np.concatenate([d_qac, d_non]),
    })
    df.to_csv(os.path.join(out_dir, f"{tag}_distances.csv"), index=False)

    # Plot
    plt.figure(figsize=(6, 4))
    plt.hist(d_qac, bins=40, alpha=0.6, label="QAC", color="tab:blue")
    plt.hist(d_non, bins=40, alpha=0.6, label="non-QAC", color="tab:orange")
    plt.xlabel("Cosine distance to QAC centroid")
    plt.ylabel("Count")
    plt.title(f"Embedding separation: {tag}\nMedian gap={gap:.3f}, KS={ks:.3f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{tag}_histogram.png"), dpi=300)
    plt.close()
    print(f"[{tag}] saved histogram & metrics → {out_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_dcm_npz",  required=True)
    ap.add_argument("--with_dcm_npz", required=True)
    ap.add_argument("--out_dir", default="runs/analysis")
    args = ap.parse_args()

    analyze_embeddings(args.no_dcm_npz,  args.out_dir, "no_dcm")
    analyze_embeddings(args.with_dcm_npz, args.out_dir, "with_dcm")

    print("\n✅ Comparison complete — check 'runs/analysis' for plots & metrics.\n")

if __name__ == "__main__":
    main()
