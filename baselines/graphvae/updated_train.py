#updated_train.py - step 3 : Training the graphvae. To execute this file the command is this:
'''
python baselines/graphvae/updated_train.py --num_epochs 300 --batch_size 32
'''

import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import pickle
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import random_split
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

from model import GraphVAE

OUTPUT_DIR = "results/graphvae"
os.makedirs(OUTPUT_DIR, exist_ok=True)


#CUDA = 2
LR_milestones = [200, 400]  # Adjusted for fewer epochs

def build_model(args, max_num_nodes, input_dim):
    """Build GraphVAE model with correct dimensions."""
    model = GraphVAE(input_dim, 64, 256, max_num_nodes)
    return model

def validate(model, dataloader,device, epoch):
    """Validate the model and return average loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for data in dataloader:
            adj_input = data['adj'].float().to(device)
            features = data['features'].float().to(device)
            #beta = min(1.0, epoch / 100)  # schedule over first 100 epochs
            loss = model(adj_input, features, return_all = False)
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    model.train()
    return avg_loss

def train(args, train_loader, val_loader, model, max_num_nodes, device, graphs_all):
    """Train GraphVAE with validation, detailed loss tracking, and save best model."""

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, milestones=[200, 400], gamma=0.1)

    print("Starting GraphVAE Training")
    print(f"Device: {device}")
    print(f"Total epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    
    # Tracking variables
    train_total, train_adj, train_feat, train_kl = [], [], [], []
    val_losses = []
    best_val_loss = float("inf")

    for epoch in range(args.num_epochs):

        # KL warmup — ONLY HERE (correct)
        kl_weight = min(1.0, epoch / 50)   # warmup over first 50 epochs

        model.train()
        total_loss_epoch = adj_loss_epoch = feat_loss_epoch = kl_loss_epoch = 0.0
        num_batches = 0

        for batch in train_loader:
            adj_input = batch["adj"].float().to(device)
            features = batch["features"].float().to(device)

            optimizer.zero_grad()

            # Forward pass
            loss_total, loss_adj, loss_feat, loss_kl = model(
                adj_input, features, return_all=True
            )

            # FINAL LOSS — clean, correct, and stable
            loss = (
                5.0 * loss_adj +
                1.0 * loss_feat +
                kl_weight * 0.001 * loss_kl   # KL term lightly weighted
            )

            loss.backward()
            optimizer.step()

            # Logging
            total_loss_epoch += loss_total.item()
            adj_loss_epoch += loss_adj.item()
            feat_loss_epoch += loss_feat.item()
            kl_loss_epoch += loss_kl.item()
            num_batches += 1

        scheduler.step()

        # Compute epoch averages
        avg_total = total_loss_epoch / num_batches
        avg_adj = adj_loss_epoch / num_batches
        avg_feat = feat_loss_epoch / num_batches
        avg_kl = kl_loss_epoch / num_batches

        train_total.append(avg_total)
        train_adj.append(avg_adj)
        train_feat.append(avg_feat)
        train_kl.append(avg_kl)

        # Validation
        val_loss = validate(model, val_loader, device, epoch)
        val_losses.append(val_loss)

        # Epoch log
        if epoch % 5 == 0 or epoch == args.num_epochs - 1:
            print(
                f"Epoch {epoch:3d}/{args.num_epochs} | "
                f"Total: {avg_total:.4f} | Adj: {avg_adj:.4f} | "
                f"Feat: {avg_feat:.4f} | KL: {avg_kl:.4f} | Val: {val_loss:.4f}"
            )

        # Save best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                os.path.join(OUTPUT_DIR, "graphvae_best_model.pt")
,
            )

        # Quick structural validation every 50 epochs
        if (epoch + 1) % 50 == 0:
            print(f"\n{'='*60}")
            print(f"🔍 CHECKPOINT VALIDATION - Epoch {epoch+1}")
            print(f"{'='*60}")
            
            model.eval()
            quick_valid = 0

            for i in range(min(10, len(graphs_all))):
                A, X, N = graphs_all[i]
                adj_in = torch.tensor(A).unsqueeze(0).float().to(device)
                feat_in = torch.tensor(X).unsqueeze(0).float().to(device)

                with torch.no_grad():
                    recon_adj, recon_feat, _ = model.encode_decode(adj_in, feat_in)

                if recon_adj.dim() == 3:
                    recon_adj = recon_adj[0]

                mse_adj = F.mse_loss(
                    torch.sigmoid(recon_adj[:N, :N]),
                    adj_in[0, :N, :N]
                )

                if mse_adj < 0.1:
                    quick_valid += 1

            print(f"📊 Quick validation: {quick_valid}/10 molecules reconstructed well")
            print(f"{'='*60}\n")
            model.train()

        # Save checkpoint every 100 epochs
        if (epoch + 1) % 100 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                os.path.join(OUTPUT_DIR, f"graphvae_checkpoint_epoch_{epoch+1}.pt")
,
            )
            print(f"Saved checkpoint at epoch {epoch+1}")

    # Save training curves
    plot_training_curves(train_total, train_adj, train_feat, train_kl, val_losses)

    # Restore best model
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load("results/graphvae/graphvae_best_model.pt")
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Best model from epoch {checkpoint['epoch']} | Val Loss: {checkpoint['val_loss']:.4f}")
    torch.save(model.state_dict(),
           os.path.join(OUTPUT_DIR, "graphvae_model_final.pt"))


    return model



def plot_training_curves(train_total, train_adj, train_feat, train_kl, val_losses):
    """Plot and save detailed training curves."""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(len(train_total))
    
    # Total loss
    axes[0, 0].plot(epochs, train_total, 'b-', label='Train Total', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Val Total', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Adjacency loss
    axes[0, 1].plot(epochs, train_adj, 'g-', label='Adj Loss', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Adjacency Loss')
    axes[0, 1].set_title('Adjacency Reconstruction Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Feature loss
    axes[1, 0].plot(epochs, train_feat, 'm-', label='Feature Loss', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Feature Loss')
    axes[1, 0].set_title('Feature Reconstruction Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # KL loss
    axes[1, 1].plot(epochs, train_kl, 'c-', label='KL Loss', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('KL Divergence')
    axes[1, 1].set_title('KL Divergence Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=300)

    plt.close()
    print("\n✅ Saved training curves to training_curves.png")

def extract_encoder_means(model, dataloader,device):
    """
    Extract encoder means μ_E(x) for all molecules.
    This is needed for Step 4 (adapter training).
    """
    print("\nExtracting encoder means μ_E(x)...")
    model.eval()
    all_means = []
    all_indices = []
    
    with torch.no_grad():
        idx_counter = 0
        for batch_idx, data in enumerate(dataloader):
            adj_input = data['adj'].float().to(device)
            features = data['features'].float().to(device)
            
            B = adj_input.size(0)
            N = model.max_num_nodes
            
            # Flatten adjacency and pass through VAE encoder
            feat_flat = features.view(B, N * model.feature_dim).float()
            adj_flat = adj_input.view(B, N * N).float()
            graph_h = torch.cat([adj_flat, feat_flat], dim=1)

            
            # Get encoder outputs: (h_decode, z_mu, z_lsgms)
            _, z_mu, _ = model.vae(graph_h)
            
            all_means.append(z_mu.cpu().numpy())
            
            for i in range(B):
                all_indices.append(idx_counter)
                idx_counter += 1
            
            if batch_idx % 10 == 0:
                print(f"  Processed {idx_counter} molecules...", end='\r')
    
    all_means = np.vstack(all_means)
    print(f"\n  Total molecules processed: {len(all_means)}")
    
    # Save encoder means for adapter training
    with open(os.path.join(OUTPUT_DIR, 'encoder_means.pkl'), 'wb') as f:

        pickle.dump({
            'means': all_means,
            'indices': all_indices,
            'latent_dim': all_means.shape[1]
        }, f)
    
    print(f"  Saved to encoder_means.pkl")
    print(f"  Shape: {all_means.shape} (num_molecules x latent_dim)")
    
    return all_means

class MolGraphDataset(torch.utils.data.Dataset):
    """Dataset for RDKit-generated molecular graphs."""
    def __init__(self, graphs):
        self.graphs = graphs
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        A, X, N = self.graphs[idx]
        sample = {
            'adj': torch.tensor(A, dtype=torch.float32),
            'features': torch.tensor(X, dtype=torch.float32),
            'num_nodes': int(N)
        }
        return sample

def arg_parse():
    parser = argparse.ArgumentParser(description='GraphVAE Training Script')
    
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Number of training epochs (default: 500)')
    parser.add_argument('--graphs_file', type=str, default='results/graphvae/rdkit_graphs.pkl',
                        help='Path to preprocessed graphs (default: rdkit_graphs.pkl)')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation set fraction (default: 0.1)')
    
    return parser.parse_args()

def main():
    prog_args = arg_parse()
    
    #os.environ['CUDA_VISIBLE_DEVICES'] = str(CUDA)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #print(f"Using CUDA device: {CUDA}")
    
    # Load preprocessed RDKit graphs
    print(f"\nLoading graphs from {prog_args.graphs_file}...")
    with open(prog_args.graphs_file, 'rb') as f:
        data = pickle.load(f)
    
    # Handle both old and new formats
    if isinstance(data, dict):
        graphs_all = data['graphs']
        # --- Oversample halogen molecules to improve Br/I learning ---
        rare_graphs = [g for g in graphs_all if any(sym in str(g[1]) for sym in ["Br", "I"])]
        if rare_graphs:
            graphs_all.extend(rare_graphs)
            print(f"Oversampled {len(rare_graphs)} halogen molecules to balance dataset.")

        max_num_nodes = data['max_num_nodes']
        input_dim = data['feature_dim']
        elements = data['elements']
        print(f"Loaded {data['num_graphs']} graphs")
        print(f"Elements: {elements}")
    else:
        graphs_all = data
        max_num_nodes = graphs_all[0][0].shape[0]
        input_dim = graphs_all[0][1].shape[1]
        print(f"Loaded {len(graphs_all)} graphs")
    
    print(f"Max nodes (Nmax): {max_num_nodes}")
    print(f"Feature dimension: {input_dim}")
    
    # Create full dataset
    full_dataset = MolGraphDataset(graphs_all)
    
    # Split into train/val
    val_size = int(len(full_dataset) * prog_args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"\nDataset split:")
    print(f"  Training: {train_size} molecules")
    print(f"  Validation: {val_size} molecules")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=prog_args.batch_size,
        num_workers=prog_args.num_workers,
        shuffle=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=prog_args.batch_size,
        num_workers=prog_args.num_workers,
        shuffle=False
    )
    
    # Also create a loader for the full dataset (for encoder mean extraction)
    full_loader = torch.utils.data.DataLoader(
        full_dataset,
        batch_size=prog_args.batch_size,
        num_workers=prog_args.num_workers,
        shuffle=False
    )
    
    # Build model
    model = build_model(prog_args, max_num_nodes, input_dim).to(device)
    print(f"\nModel architecture:")
    print(f"  Input dim: {input_dim}")
    print(f"  Hidden dim: 64")
    print(f"  Latent dim: 256")
    print(f"  Max nodes: {max_num_nodes}")
    
    # ✅ FIXED: Pass graphs_all to train function
    trained_model = train(prog_args, train_loader, val_loader, model, max_num_nodes, device, graphs_all)
    
    # Extract encoder means for ALL molecules (needed for adapter training)
    encoder_means = extract_encoder_means(trained_model, full_loader, device)
    
    # Final summary
    print("\nGenerated files:")
    print(os.path.join(OUTPUT_DIR, "graphvae_best_model.pt"))
    print(os.path.join(OUTPUT_DIR, "graphvae_model_final.pt"))
    print(os.path.join(OUTPUT_DIR, "encoder_means.pkl"))
    print(os.path.join(OUTPUT_DIR, "training_curves.png"))

    print("\n" + "="*60)
   

if __name__ == '__main__':
    main()