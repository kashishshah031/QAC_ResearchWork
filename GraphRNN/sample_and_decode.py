# Step 8 : Translate the MoleMCL samples into GraphRNN latent vectors

"""
Step 8: Sample from Gaussian and Translate via Adapter
=======================================================
1. Sample new embeddings h* from N(μ_QAC, Σ_QAC) in MolMCL space
2. Pass through trained adapter: h*_RNN = Adapter(h*)
3. Save h*_RNN for GraphRNN decoding (Step 9)

Usage:
    python sample_and_translate.py
"""

import numpy as np
import torch
import pickle
import os
from adapter_training import AdapterMLP


def load_gaussian_params(gaussian_path):
    """
    Load Gaussian distribution parameters.
    
    Returns:
        mu: Mean vector (h_dim,)
        sigma: Covariance matrix (h_dim, h_dim)
        h_dim: Embedding dimension
    """
    print(f"Loading Gaussian parameters from {gaussian_path}...")
    
    with open(gaussian_path, 'rb') as f:
        data = pickle.load(f)
    
    params = data['params']
    h_dim = data['h_dim']
    
    if params['type'] == 'gaussian':
        mu = params['mean']
        sigma = params['covariance']
        print(f"  Distribution: Single Gaussian")
    elif params['type'] == 'gmm':
        print(f"  Distribution: GMM with {params['n_components']} components")
        # For GMM, we'll sample from each component
        mu = params['means']
        sigma = params['covariances']
    else:
        raise ValueError(f"Unknown distribution type: {params['type']}")
    
    print(f"  Embedding dimension (h_dim): {h_dim}")
    print(f"  ✓ Loaded successfully")
    
    return mu, sigma, params['type'], h_dim


def sample_from_gaussian(mu, sigma, n_samples=100):
    """
    Sample new embeddings from Gaussian N(μ, Σ).
    
    Args:
        mu: Mean vector
        sigma: Covariance matrix
        n_samples: Number of samples to generate
    
    Returns:
        samples: (n_samples, h_dim) array of new embeddings
    """
    print(f"\nSampling {n_samples} new embeddings from Gaussian...")
    
    samples = np.random.multivariate_normal(mu, sigma, size=n_samples)
    
    print(f"  ✓ Generated {len(samples)} samples")
    print(f"  Sample statistics:")
    print(f"    Mean norm: {np.linalg.norm(np.mean(samples, axis=0)):.4f}")
    print(f"    Std (avg): {np.mean(np.std(samples, axis=0)):.4f}")
    print(f"    Min/Max: {np.min(samples):.4f} / {np.max(samples):.4f}")
    
    return samples


def sample_from_gmm(means, covariances, weights, n_samples=100):
    """
    Sample from Gaussian Mixture Model.
    
    Args:
        means: Component means (K, h_dim)
        covariances: Component covariances (K, h_dim, h_dim)
        weights: Component weights (K,)
        n_samples: Number of samples
    
    Returns:
        samples: (n_samples, h_dim) array
    """
    print(f"\nSampling {n_samples} embeddings from GMM...")
    
    n_components = len(weights)
    
    # Determine samples per component
    component_samples = np.random.multinomial(n_samples, weights)
    
    samples = []
    for k in range(n_components):
        n_k = component_samples[k]
        if n_k > 0:
            samples_k = np.random.multivariate_normal(
                means[k],
                covariances[k],
                size=n_k
            )
            samples.append(samples_k)
    
    samples = np.vstack(samples)
    np.random.shuffle(samples)
    
    print(f"  ✓ Generated {len(samples)} samples")
    print(f"  Component distribution: {component_samples}")
    print(f"  Sample statistics:")
    print(f"    Mean norm: {np.linalg.norm(np.mean(samples, axis=0)):.4f}")
    print(f"    Std (avg): {np.mean(np.std(samples, axis=0)):.4f}")
    
    return samples


def load_adapter_model(adapter_path, h_dim, z_dim, device):
    """
    Load trained adapter model.
    
    Args:
        adapter_path: Path to adapter checkpoint
        h_dim: Input dimension (MolMCL)
        z_dim: Output dimension (GraphRNN)
        device: torch device
    
    Returns:
        adapter: Loaded adapter model
    """
    print(f"\nLoading adapter model from {adapter_path}...")
    
    # Load config to get architecture params
    config_path = os.path.join(os.path.dirname(adapter_path), 'adapter_config.pkl')
    with open(config_path, 'rb') as f:
        config = pickle.load(f)
    
    hidden_factor = config.get('hidden_factor', 2)
    
    # Initialize adapter
    adapter = AdapterMLP(h_dim, z_dim, hidden_factor).to(device)
    
    # Load weights
    checkpoint = torch.load(adapter_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        adapter.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"  Validation loss: {checkpoint.get('val_loss', 'unknown'):.6f}")
    else:
        adapter.load_state_dict(checkpoint)
    
    adapter.eval()
    
    print(f"  Architecture:")
    print(f"    Input (h_dim): {h_dim}")
    print(f"    Hidden: {max(h_dim, z_dim) * hidden_factor}")
    print(f"    Output (z_dim): {z_dim}")
    print(f"  ✓ Model loaded successfully")
    
    return adapter


def translate_via_adapter(samples_h, adapter, device):
    """
    Translate MolMCL embeddings to GraphRNN latent space via adapter.
    
    Args:
        samples_h: (N, h_dim) array of MolMCL embeddings
        adapter: Trained adapter model
        device: torch device
    
    Returns:
        samples_rnn: (N, z_dim) array of GraphRNN latent vectors
    """
    print(f"\nTranslating {len(samples_h)} embeddings via adapter...")
    print(f"  Input shape: {samples_h.shape}")
    
    # Convert to tensor
    samples_h_tensor = torch.tensor(samples_h, dtype=torch.float32).to(device)
    
    # Pass through adapter
    with torch.no_grad():
        samples_rnn_tensor = adapter(samples_h_tensor)
    
    # Convert back to numpy
    samples_rnn = samples_rnn_tensor.cpu().numpy()
    
    print(f"  Output shape: {samples_rnn.shape}")
    print(f"  Output statistics:")
    print(f"    Mean: {np.mean(samples_rnn):.4f}")
    print(f"    Std: {np.std(samples_rnn):.4f}")
    print(f"    Min/Max: {np.min(samples_rnn):.4f} / {np.max(samples_rnn):.4f}")
    print(f"  ✓ Translation complete")
    
    return samples_rnn


def save_graphrnn_latents(samples_rnn, samples_h, output_path):
    """
    Save GraphRNN latent vectors for decoding.
    
    Args:
        samples_rnn: GraphRNN latent vectors (N, z_dim)
        samples_h: Original MolMCL samples (N, h_dim) - for reference
        output_path: Output file path
    """
    print(f"\nSaving GraphRNN latent vectors to {output_path}...")
    
    data = {
        'h_rnn_samples': samples_rnn,
        'h_molmcl_samples': samples_h,
        'num_samples': len(samples_rnn),
        'z_dim': samples_rnn.shape[1],
        'h_dim': samples_h.shape[1]
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)
    
    # Also save as numpy for easy loading
    np.save(output_path.replace('.pkl', '.npy'), samples_rnn)
    
    print(f"  ✓ Saved pickle: {output_path}")
    print(f"  ✓ Saved numpy: {output_path.replace('.pkl', '.npy')}")


def main():
    # Configuration
    n_samples = 100  # Number of new QAC molecules to generate
    gaussian_path = '../results/graphrnn/qac_distribution.pkl'
    adapter_path = '../results/adapter_graphrnn/adapter_best_model.pt'
    output_dir = '../results/generation'
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Step 8: Sample from Gaussian and Translate via Adapter")
    print("=" * 60)
    print(f"Number of samples: {n_samples}")
    print(f"Device: {device}\n")
    
    # 1. Load Gaussian parameters
    mu, sigma, dist_type, h_dim = load_gaussian_params(gaussian_path)
    
    # 2. Sample from Gaussian
    if dist_type == 'gaussian':
        samples_h = sample_from_gaussian(mu, sigma, n_samples)
    elif dist_type == 'gmm':
        samples_h = sample_from_gmm(mu, sigma, 
                                     pickle.load(open(gaussian_path, 'rb'))['params']['weights'],
                                     n_samples)
    
    # 3. Load adapter configuration to get z_dim
    config_path = os.path.join(os.path.dirname(adapter_path), 'adapter_config.pkl')
    with open(config_path, 'rb') as f:
        config = pickle.load(f)
    z_dim = config['z_dim']
    
    print(f"\nDimensions:")
    print(f"  h_dim (MolMCL): {h_dim}")
    print(f"  z_dim (GraphRNN): {z_dim}")
    
    # 4. Load adapter model
    adapter = load_adapter_model(adapter_path, h_dim, z_dim, device)
    
    # 5. Translate via adapter: h* → h*_RNN
    samples_rnn = translate_via_adapter(samples_h, adapter, device)
    
    # 6. Save GraphRNN latent vectors for Step 9
    output_path = os.path.join(output_dir, 'sampled_graphrnn_latents.pkl')
    save_graphrnn_latents(samples_rnn, samples_h, output_path)
    
    # Summary
    print("\n" + "=" * 60)
    print("Step 8 Complete!")
    print("=" * 60)
    print(f"\nGenerated {n_samples} new embeddings:")
    print(f"  1. Sampled from N(μ_QAC, Σ_QAC) → {samples_h.shape}")
    print(f"  2. Translated via adapter → {samples_rnn.shape}")
    print(f"\nOutput saved to: {output_dir}")
    print(f"  ✓ sampled_graphrnn_latents.pkl")
    print(f"  ✓ sampled_graphrnn_latents.npy")
    print("\n" + "=" * 60)
    print("Next Step:")
    print("  Step 9: Decode h*_RNN with GraphRNN to generate molecular graphs")
    print("=" * 60)


if __name__ == '__main__':
    main()