"""
Step 6: Train Adapter Network (MolMCL → GraphRNN)
====================================================
Trains adapter g to map MolMCL embeddings h(x) to GraphRNN latent vectors h_RNN(x).

Usage:
    python train_adapter_graphrnn.py
"""

import torch
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm


class AdapterMLP(nn.Module):
    """
    Adapter network to map MolMCL h-embeddings to GraphRNN latent space.
    """
    def __init__(self, h_dim=128, z_dim=128, hidden_factor=2): 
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
    """Dataset for adapter training."""
    def __init__(self, h_embeddings, graphrnn_latents, labels):
        assert len(h_embeddings) == len(graphrnn_latents), \
            f"Size mismatch: {len(h_embeddings)} vs {len(graphrnn_latents)}"
        self.h_embeddings = torch.tensor(h_embeddings, dtype=torch.float32)
        self.graphrnn_latents = torch.tensor(graphrnn_latents, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self):
        return len(self.h_embeddings)
    
    def __getitem__(self, idx):
        return self.h_embeddings[idx], self.graphrnn_latents[idx], self.labels[idx]


def load_and_align_embeddings():
    """
    Load MolMCL and GraphRNN embeddings and align them using the mapping.
    
    Returns:
        h_embeddings: MolMCL h-layer embeddings (N, h_dim)
        graphrnn_latents: GraphRNN latent vectors (N, z_dim)
        labels: Molecule labels (N,) - 1 for QAC, 0 for non-QAC
        h_dim: Dimension of MolMCL embeddings
        z_dim: Dimension of GraphRNN latents
    """
    print("Loading embeddings...")
    
    # 1. Load MolMCL embeddings
    molemcl_path = '../runs/with_dcm/dcm_embeddings.npz'
    print(f"  Loading MolMCL embeddings from {molemcl_path}")
    molemcl_data = np.load(molemcl_path, allow_pickle=True)
    h_embeddings_full = molemcl_data['h_embeddings']
    print(f"  MolMCL embeddings shape: {h_embeddings_full.shape}")
    
    # 2. Load GraphRNN latent vectors
    graphrnn_path = '../results/graphrnn/graphrnn_latent_vectors.npy'
    print(f"  Loading GraphRNN latents from {graphrnn_path}")
    graphrnn_latents_full = np.load(graphrnn_path)
    print(f"  GraphRNN latents shape: {graphrnn_latents_full.shape}")
    
    # 3. Load mapping to align indices
    mapping_path = '../results/graphrnn/molecule_labels_mapping.csv'
    print(f"  Loading index mapping from {mapping_path}")
    mapping_df = pd.read_csv(mapping_path)
    print(f"  Mapping entries: {len(mapping_df)}")
    
    # 4. Align embeddings
    print("\nAligning embeddings using mapping...")
    
    h_embeddings_aligned = []
    graphrnn_latents_aligned = []
    labels = []
    
    for idx, row in mapping_df.iterrows():
        graph_index = row['graph_index']  # Index in GraphRNN graphs
        original_index = row['original_index']  # Index in original CSV/MolMCL
        label = row['label']  # 1 = QAC, 0 = non-QAC
        
        # Get corresponding embeddings
        h_emb = h_embeddings_full[original_index]
        graphrnn_lat = graphrnn_latents_full[graph_index]
        
        h_embeddings_aligned.append(h_emb)
        graphrnn_latents_aligned.append(graphrnn_lat)
        labels.append(label)
    
    h_embeddings_aligned = np.array(h_embeddings_aligned)
    graphrnn_latents_aligned = np.array(graphrnn_latents_aligned)
    labels = np.array(labels)
    
    h_dim = h_embeddings_aligned.shape[1]
    z_dim = graphrnn_latents_aligned.shape[1]
    
    print(f"\nAligned embeddings:")
    print(f"  Shape: {h_embeddings_aligned.shape} → {graphrnn_latents_aligned.shape}")
    print(f"  h_dim (MolMCL): {h_dim}")
    print(f"  z_dim (GraphRNN): {z_dim}")
    print(f"  Number of molecules: {len(h_embeddings_aligned)}")
    print(f"  QAC molecules (label=1): {np.sum(labels == 1)}")
    print(f"  Non-QAC molecules (label=0): {np.sum(labels == 0)}")
    
    return h_embeddings_aligned, graphrnn_latents_aligned, labels, h_dim, z_dim


def train_adapter(model, train_loader, val_loader, optimizer, criterion, 
                  num_epochs, device, patience, output_dir):
    """Train adapter with early stopping."""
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
        
        for batch_h, batch_graphrnn, batch_labels in train_loader:
            batch_h = batch_h.to(device)
            batch_graphrnn = batch_graphrnn.to(device)
            
            optimizer.zero_grad()
            pred_z = model(batch_h)
            loss = criterion(pred_z, batch_graphrnn)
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
            for batch_h, batch_graphrnn, batch_labels in val_loader:
                batch_h = batch_h.to(device)
                batch_graphrnn = batch_graphrnn.to(device)
                
                pred_z = model(batch_h)
                loss = criterion(pred_z, batch_graphrnn)
                
                epoch_val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = epoch_val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        # Print progress
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f'Epoch {epoch:3d}/{num_epochs} | '
                  f'Train Loss: {avg_train_loss:.6f} | '
                  f'Val Loss: {avg_val_loss:.6f}')
        
        # Save best model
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
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(output_dir, 'adapter_final.pt'))
    
    return model, train_losses, val_losses


def plot_training_curves(train_losses, val_losses, output_dir):
    """Plot and save training curves."""
    plt.figure(figsize=(10, 6))
    epochs = range(len(train_losses))
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Adapter Network Training (MolMCL → GraphRNN)', fontsize=14)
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
        for batch_h, batch_graphrnn, batch_labels in dataloader:
            batch_h = batch_h.to(device)
            batch_graphrnn = batch_graphrnn.to(device)
            
            pred_z = model(batch_h)
            errors = torch.norm(pred_z - batch_graphrnn, dim=1)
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


def main():
    # Configuration (hardcoded as per your request)
    output_dir = '../results/adapter_graphrnn'
    lr = 0.001
    batch_size = 64
    num_epochs = 200
    val_split = 0.1
    patience = 20
    hidden_factor = 2
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 60)
    print("Step 6-7: Train Adapter Network (MolMCL → GraphRNN)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}\n")
    
    # Load and align embeddings
    h_embeddings, graphrnn_latents, labels, h_dim, z_dim = load_and_align_embeddings()
    
    # Create dataset
    full_dataset = AdapterDataset(h_embeddings, graphrnn_latents, labels)
    
    # Split into train/val
    val_size = int(len(full_dataset) * val_split)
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
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Build adapter model
    model = AdapterMLP(h_dim, z_dim, hidden_factor).to(device)
    
    print(f"\nAdapter architecture:")
    print(f"  Input (h_dim): {h_dim}")
    print(f"  Hidden: {max(h_dim, z_dim) * hidden_factor}")
    print(f"  Output (z_dim): {z_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Train adapter
    trained_model, train_losses, val_losses = train_adapter(
        model, train_loader, val_loader, optimizer, criterion,
        num_epochs, device, patience, output_dir
    )
    
    # Plot training curves
    plot_training_curves(train_losses, val_losses, output_dir)
    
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
        'hidden_factor': hidden_factor,
        'num_molecules': len(full_dataset),
        'best_val_loss': float(min(val_losses)),
        'alignment_metrics': metrics,
        'qac_count': int(np.sum(labels == 1)),
        'non_qac_count': int(np.sum(labels == 0))
    }
    
    config_path = os.path.join(output_dir, 'adapter_config.pkl')
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    
    # Final summary
    print("\n" + "=" * 60)
    print("Step 6-7 Complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {output_dir}")
    print("  ✓ adapter_best_model.pt")
    print("  ✓ adapter_final.pt")
    print("  ✓ adapter_training_loss.png")
    print("  ✓ adapter_config.pkl")
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("  Step 8: Fit Gaussian on QAC embeddings")
    print("  Step 9-10: Generate and validate new QAC molecules")
    print("=" * 60)


if __name__ == '__main__':
    main()