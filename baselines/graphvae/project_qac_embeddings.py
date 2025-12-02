"""
Step 5: Project QAC embeddings through adapter
Projects MolMCL embeddings of QAC molecules into GraphVAE latent space.
The command to execute this file is :
python baselines/graphvae/project_qac_embeddings.py \
    --molemcl_embeddings runs/with_dcm/dcm_embeddings.npz \
    --adapter_model results/adapter/adapter_best_model.pt \
    --adapter_config results/adapter/adapter_config.pkl \
    --output results/adapter/qac_latent_embeddings.pkl

"""

import argparse
import pickle
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import os


class AdapterMLP(nn.Module):
    def __init__(self, h_dim=300, z_dim=256, hidden_factor=2):
        super().__init__()

        hidden_dim = max(h_dim, z_dim) * hidden_factor

        self.net = nn.Sequential(
            nn.LayerNorm(h_dim),               # net.0

            nn.Linear(h_dim, hidden_dim),      # net.1
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, hidden_dim), # net.4
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, hidden_dim), # net.7
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, z_dim)       # net.10
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def load_adapter(adapter_path, config_path, device):
    print(f"Loading adapter from {adapter_path}...")

    # Load configuration
    with open(config_path, 'rb') as f:
        config = pickle.load(f)

    h_dim = config['h_dim']
    z_dim = config['z_dim']
    hidden_factor = config['hidden_factor']

    print(f"  h_dim: {h_dim}")
    print(f"  z_dim: {z_dim}")
    print(f"  hidden_factor: {hidden_factor}")

    # Build model
    model = AdapterMLP(h_dim, z_dim, hidden_factor).to(device)

    # Load checkpoint OR raw state dict
    checkpoint = torch.load(adapter_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print("  Loaded model_state_dict from checkpoint")
    else:
        model.load_state_dict(checkpoint)
        print("  Loaded raw state_dict")

    model.eval()
    print("  Adapter loaded successfully!")
    return model, z_dim



def load_qac_embeddings(molemcl_path, qac_indices_path=None):
    """
    Load MolMCL embeddings and filter for QAC molecules.
    
    Args:
        molemcl_path: Path to MolMCL embeddings (.pkl or .npz)
        qac_indices_path: Optional path to file with QAC indices
    
    Returns:
        h_qac: QAC embeddings
        qac_indices: Indices of QAC molecules
    """
    print(f"\nLoading MolMCL embeddings from {molemcl_path}...")
    
    # Handle .npz format
    if molemcl_path.endswith('.npz'):
        data = np.load(molemcl_path, allow_pickle=True)
        h_embeddings = data['h_embeddings']
        labels = data.get('labels', None)
        if labels is not None:
            labels = labels.item() if isinstance(labels, np.ndarray) and labels.ndim == 0 else labels
        print(f"  Loaded .npz format")
    else:
        # Handle .pkl format
        with open(molemcl_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            if 'embeddings' in data:
                h_embeddings = data['embeddings']
                labels = data.get('labels', None)
            elif 'h' in data:
                h_embeddings = data['h']
                labels = data.get('labels', None)
            else:
                raise KeyError(f"Expected 'embeddings' or 'h' in data. Found: {data.keys()}")
        else:
            h_embeddings = data
            labels = None
        print(f"  Loaded .pkl format")
    
    print(f"  Total embeddings: {h_embeddings.shape}")
    
    # Filter for QAC molecules
    if qac_indices_path and Path(qac_indices_path).exists():
        print(f"\nLoading QAC indices from {qac_indices_path}...")
        with open(qac_indices_path, 'rb') as f:
            qac_indices = pickle.load(f)
        h_qac = h_embeddings[qac_indices]
    elif labels is not None:
        print("\nFiltering QAC molecules using labels...")
        qac_indices = np.where(labels == 1)[0]  # Assuming 1 = QAC
        h_qac = h_embeddings[qac_indices]
        print(f"  Found {len(qac_indices)} QAC molecules (label=1)")
    else:
        print("\n⚠️  WARNING: No labels or indices found!")
        print("  Using all embeddings as QAC.")
        print("  This will project ALL molecules, not just QACs!")
        qac_indices = np.arange(len(h_embeddings))
        h_qac = h_embeddings
    
    print(f"  QAC molecules: {len(qac_indices)}")
    print(f"  QAC embeddings shape: {h_qac.shape}")
    
    return h_qac, qac_indices


def project_embeddings(adapter, h_qac, device, batch_size=128):
    """
    Project QAC embeddings through adapter: z = g(h)
    
    Args:
        adapter: Trained adapter model
        h_qac: QAC embeddings (N x h_dim)
        device: torch device
        batch_size: Batch size for projection
    
    Returns:
        z_qac: Projected embeddings in GraphVAE space (N x z_dim)
    """
    print("\nProjecting QAC embeddings through adapter...")
    print(f"  Input shape: {h_qac.shape}")
    print(f"  Using batch size: {batch_size}")
    
    adapter.eval()
    z_qac_list = []
    
    num_samples = len(h_qac)
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, num_samples)
            
            h_batch = torch.tensor(h_qac[start_idx:end_idx], 
                                  dtype=torch.float32).to(device)
            z_batch = adapter(h_batch)
            z_qac_list.append(z_batch.cpu().numpy())
            
            if (i + 1) % 10 == 0 or (i + 1) == num_batches:
                print(f"  Processed {end_idx}/{num_samples} molecules...", end='\r')
    
    z_qac = np.vstack(z_qac_list)
    print(f"\n  ✓ Projected embeddings shape: {z_qac.shape}")
    
    return z_qac


def compute_statistics(z_qac):
    """Compute basic statistics of projected embeddings."""
    stats = {
        'mean': np.mean(z_qac, axis=0),
        'std': np.std(z_qac, axis=0),
        'min': np.min(z_qac, axis=0),
        'max': np.max(z_qac, axis=0),
        'median': np.median(z_qac, axis=0)
    }
    
    print("\nProjected embedding statistics:")
    print(f"  Mean norm: {np.linalg.norm(stats['mean']):.4f}")
    print(f"  Std (avg): {np.mean(stats['std']):.4f}")
    print(f"  Range: [{np.min(stats['min']):.4f}, {np.max(stats['max']):.4f}]")
    
    return stats


def arg_parse():
    parser = argparse.ArgumentParser(
        description='Step 5: Project QAC embeddings through adapter'
    )
    
    parser.add_argument('--molemcl_embeddings', type=str,
                       default='runs/with_dcm/embeddings.npz',
                       help='Path to MolMCL embeddings (.pkl or .npz)')
    parser.add_argument('--qac_indices', type=str,
                       default=None,
                       help='Path to QAC indices (optional, will use labels if not provided)')
    parser.add_argument('--adapter_model', type=str,
                       default='results/adapter/adapter_final.pt',
                       help='Path to trained adapter model')
    parser.add_argument('--adapter_config', type=str,
                       default='results/adapter/adapter_config.pkl',
                       help='Path to adapter configuration')
    parser.add_argument('--output', type=str,
                       default='results/adapter/qac_latent_embeddings.pkl',
                       help='Output file for projected embeddings')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for projection')
    
    return parser.parse_args()


def main():
    args = arg_parse()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Step 5: Project QAC Embeddings")
    print("=" * 60)
    print(f"Device: {device}\n")
    
    # Load adapter
    adapter, z_dim = load_adapter(
        args.adapter_model,
        args.adapter_config,
        device
    )
    
    # Load QAC embeddings
    h_qac, qac_indices = load_qac_embeddings(
        args.molemcl_embeddings,
        args.qac_indices
    )
    
    # Project embeddings
    z_qac = project_embeddings(adapter, h_qac, device, args.batch_size)
    
    # Compute statistics
    stats = compute_statistics(z_qac)
    
    # Save projected embeddings
    output_data = {
        'z_qac': z_qac,
        'qac_indices': qac_indices,
        'z_dim': z_dim,
        'num_qac': len(z_qac),
        'statistics': stats
    }
    
    print(f"\nSaving projected embeddings to {args.output}...")
    with open(args.output, 'wb') as f:
        pickle.dump(output_data, f)
    
    print("\n" + "=" * 60)
    print("Step 5 Complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {args.output}")
    print(f"  ✓ {os.path.basename(args.output)}")
    print(f"\nProjected {len(z_qac)} QAC molecules")
    print(f"Latent dimension: {z_dim}")
    print("\n" + "=" * 60)
    print("Next Step: Fit latent distribution (Step 6)")
    print("=" * 60)


if __name__ == '__main__':
    main()