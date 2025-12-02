"""
Step 4: Train Adapter Network
==============================
Trains adapter g to map MolMCL embeddings h(x) to GraphVAE encoder means μ_E(x).
The command to run this file is this :
python baselines/graphvae/adapter_training.py     --molemcl_embeddings runs/with_dcm/dcm_embeddings.npz     --encoder_means results/graphvae/encoder_means.pkl     --lr 0.001     --batch_size 64     --num_epochs 200     --patience 20
"""

import torch
import torch.nn as nn
from torch.optim import Adam
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm


class AdapterMLP(nn.Module):
    def __init__(self, h_dim=300, z_dim=256, hidden_factor=2): 
        super().__init__()
        
        # Larger hidden layers for better capacity
        hidden_dim = max(h_dim, z_dim) * hidden_factor
        
        self.net = nn.Sequential(
            # Input normalization
            nn.LayerNorm(h_dim),
            
            # Deeper network with residual-like structure
            nn.Linear(h_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, z_dim),
            
            # Output normalization (optional but can help)
            # nn.LayerNorm(z_dim)
        )

        # Xavier initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class AdapterDataset(Dataset):
    def __init__(self, h_embeddings, mu_embeddings):
        assert len(h_embeddings) == len(mu_embeddings), \
            f"Size mismatch: {len(h_embeddings)} vs {len(mu_embeddings)}"
        self.h_embeddings = torch.tensor(h_embeddings, dtype=torch.float32)
        self.mu_embeddings = torch.tensor(mu_embeddings, dtype=torch.float32)
    
    def __len__(self):
        return len(self.h_embeddings)
    
    def __getitem__(self, idx):
        return self.h_embeddings[idx], self.mu_embeddings[idx]


def load_embeddings(molemcl_path, encoder_means_path):
    """Load embeddings from .pkl or .npz files."""
    print("Loading embeddings...")
    
    # Load MolMCL embeddings h(x)
    if molemcl_path.endswith('.npz'):
        # Load from .npz format
        molemcl_data = np.load(molemcl_path, allow_pickle=True)
        h_embeddings = molemcl_data['h_embeddings']
        print(f"  Loaded .npz format from {molemcl_path}")
    else:
        # Load from .pkl format
        with open(molemcl_path, 'rb') as f:
            molemcl_data = pickle.load(f)
        
        if isinstance(molemcl_data, dict):
            if 'embeddings' in molemcl_data:
                h_embeddings = molemcl_data['embeddings']
            elif 'h' in molemcl_data:
                h_embeddings = molemcl_data['h']
            else:
                raise KeyError(f"MolMCL data keys: {molemcl_data.keys()}")
        else:
            h_embeddings = molemcl_data
        print(f"  Loaded .pkl format from {molemcl_path}")
    
    # Load GraphVAE encoder means μ_E(x)
    with open(encoder_means_path, 'rb') as f:
        encoder_data = pickle.load(f)
    
    mu_embeddings = encoder_data['means']
    z_dim = encoder_data['latent_dim']
    
    # Validate dimensions
    h_dim = h_embeddings.shape[1]
    n_samples = h_embeddings.shape[0]
    
    print(f"  MolMCL embeddings h(x): {h_embeddings.shape} (N x h_dim)")
    print(f"  Encoder means μ_E(x): {mu_embeddings.shape} (N x z_dim)")
    print(f"  h_dim: {h_dim}, z_dim: {z_dim}")
    print(f"  Number of molecules: {n_samples}")
    
    assert n_samples == mu_embeddings.shape[0], \
        f"Sample mismatch: {n_samples} vs {mu_embeddings.shape[0]}"
    
    return h_embeddings, mu_embeddings, h_dim, z_dim


def train_adapter(model, train_loader, val_loader, optimizer, criterion, 
                  num_epochs, device, patience, output_dir):
    """Train adapter with early stopping and save to output_dir."""
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("\nStarting adapter training...")
    print(f"Total epochs: {num_epochs}")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        train_batches = 0
        
        for batch_h, batch_mu in train_loader:
            batch_h = batch_h.to(device)
            batch_mu = batch_mu.to(device)
            
            optimizer.zero_grad()
            pred_z = model(batch_h)
            loss = criterion(pred_z, batch_mu)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = epoch_train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        epoch_val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch_h, batch_mu in val_loader:
                batch_h = batch_h.to(device)
                batch_mu = batch_mu.to(device)
                
                pred_z = model(batch_h)
                loss = criterion(pred_z, batch_mu)
                
                epoch_val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = epoch_val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        # Print progress
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f'Epoch {epoch:3d}/{num_epochs} | '
                  f'Train Loss: {avg_train_loss:.6f} | '
                  f'Val Loss: {avg_val_loss:.6f}')
        
        # Save best model to output_dir
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, os.path.join(output_dir, 'adapter_best_model.pt'))
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            break
    
    # Load best model
    print("\nLoading best model...")
    checkpoint = torch.load(os.path.join(output_dir, 'adapter_best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model from epoch {checkpoint['epoch']} loaded")
    print(f"Best validation loss: {checkpoint['val_loss']:.6f}")
    
    # Save final model to output_dir
    torch.save(model.state_dict(), os.path.join(output_dir, 'adapter_final.pt'))
    
    return model, train_losses, val_losses


def plot_training_curves(train_losses, val_losses, output_dir):
    """Plot and save training curves to output_dir."""
    plt.figure(figsize=(10, 6))
    epochs = range(len(train_losses))
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Adapter Network Training', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'adapter_training_loss.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved training curve to {save_path}")


def evaluate_alignment(model, dataloader, device):
    """Evaluate alignment quality."""
    model.eval()
    all_errors = []
    
    with torch.no_grad():
        for batch_h, batch_mu in dataloader:
            batch_h = batch_h.to(device)
            batch_mu = batch_mu.to(device)
            
            pred_z = model(batch_h)
            errors = torch.norm(pred_z - batch_mu, dim=1)
            all_errors.append(errors.cpu().numpy())
    
    all_errors = np.concatenate(all_errors)
    
    metrics = {
        'mean_error': np.mean(all_errors),
        'std_error': np.std(all_errors),
        'median_error': np.median(all_errors),
        'max_error': np.max(all_errors),
        'min_error': np.min(all_errors)
    }
    
    return metrics


def arg_parse():
    parser = argparse.ArgumentParser(
        description='Train adapter network to align MolMCL and GraphVAE spaces'
    )
    
    parser.add_argument('--molemcl_embeddings', type=str, 
                        default='runs/with_dcm/dcm_embeddings.npz',
                        help='Path to MolMCL embeddings h(x) (.pkl or .npz)')
    parser.add_argument('--encoder_means', type=str,
                        default='results/graphvae/encoder_means.pkl',
                        help='Path to GraphVAE encoder means μ_E(x)')
    parser.add_argument('--output_dir', type=str,
                        default='results/adapter',
                        help='Directory to save output files')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=200,
                        help='Maximum number of epochs')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation set fraction')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--hidden_factor', type=int, default=2,
                        help='Factor for hidden layer size')
    
    return parser.parse_args()


def main():
    args = arg_parse()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 60)
    print("Step 4: Train Adapter Network")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Output directory: {args.output_dir}\n")
    
    # Load embeddings
    h_embeddings, mu_embeddings, h_dim, z_dim = load_embeddings(
        args.molemcl_embeddings, 
        args.encoder_means
    )
    
    # Create dataset
    full_dataset = AdapterDataset(h_embeddings, mu_embeddings)
    
    # Split into train/val
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"\nDataset split:")
    print(f"  Training: {train_size} pairs")
    print(f"  Validation: {val_size} pairs")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Build adapter model
    model = AdapterMLP(h_dim, z_dim, args.hidden_factor).to(device)
    
    print(f"\nAdapter architecture:")
    print(f"  Input (h_dim): {h_dim}")
    print(f"  Hidden: {max(h_dim, z_dim) * 2}")
    print(f"  Output (z_dim): {z_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # Train adapter
    trained_model, train_losses, val_losses = train_adapter(
        model, train_loader, val_loader, optimizer, criterion,
        args.num_epochs, device, args.patience, args.output_dir
    )
    
    # Plot training curves
    plot_training_curves(train_losses, val_losses, args.output_dir)
    
    # Evaluate alignment
    print("\nEvaluating alignment quality...")
    metrics = evaluate_alignment(trained_model, val_loader, device)
    
    print("\nAlignment metrics (validation set):")
    print(f"  Mean L2 error: {metrics['mean_error']:.6f}")
    print(f"  Std L2 error: {metrics['std_error']:.6f}")
    print(f"  Median L2 error: {metrics['median_error']:.6f}")
    print(f"  Min/Max error: {metrics['min_error']:.6f} / {metrics['max_error']:.6f}")
    
    # Save configuration
    config = {
        'h_dim': h_dim,
        'z_dim': z_dim,
        'hidden_factor': args.hidden_factor,
        'num_molecules': len(full_dataset),
        'best_val_loss': float(min(val_losses)),
        'alignment_metrics': metrics
    }
    
    config_path = os.path.join(args.output_dir, 'adapter_config.pkl')
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    
    # Final summary
    print("\n" + "=" * 60)
    print("Step 4 Complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {args.output_dir}")
    print("  ✓ adapter_best_model.pt")
    print("  ✓ adapter_final.pt")
    print("  ✓ adapter_training_loss.png")
    print("  ✓ adapter_config.pkl")
    print("\n" + "=" * 60)
    print("Next: Project QAC embeddings and fit distribution (Steps 5-6)")
    print("=" * 60)


if __name__ == '__main__':
    main()