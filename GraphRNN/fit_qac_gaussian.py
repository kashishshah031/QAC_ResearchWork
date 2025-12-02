# Step 7 : Fit a multivariate gaussian on QAC 
# Command to run this file : python GraphRNN/fit_qac_gaussian.py

"""
Step 7: Fit Multivariate Gaussian on QAC Embeddings (GraphRNN Pipeline)
========================================================================
Fits a Gaussian or GMM to model QAC variability in MolMCL h-embedding space.

Usage:
    python fit_gaussian_qac.py
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


def load_qac_embeddings():
    """
    Load MolMCL h-embeddings and filter for QAC molecules.
    
    Returns:
        h_qac: QAC embeddings in MolMCL h-space (N_qac, h_dim)
        h_dim: Embedding dimension
        num_qac: Number of QAC molecules
    """
    print("Loading QAC embeddings from MolMCL h-space...")
    
    # Load MolMCL embeddings
    molemcl_path = '../runs/with_dcm/dcm_embeddings.npz'
    print(f"  Loading MolMCL embeddings from {molemcl_path}")
    molemcl_data = np.load(molemcl_path, allow_pickle=True)
    h_embeddings_full = molemcl_data['h_embeddings']
    
    # Load mapping to get labels
    mapping_path = '../results/graphrnn/molecule_labels_mapping.csv'
    print(f"  Loading labels from {mapping_path}")
    mapping_df = pd.read_csv(mapping_path)
    
    # Filter for QAC molecules (label=1)
    qac_mask = mapping_df['label'] == 1
    qac_df = mapping_df[qac_mask]
    qac_indices = qac_df['original_index'].tolist()
    
    # Extract QAC embeddings
    h_qac = h_embeddings_full[qac_indices]
    h_dim = h_qac.shape[1]
    num_qac = h_qac.shape[0]
    
    print(f"  Number of QAC molecules: {num_qac}")
    print(f"  Latent dimension (h_dim): {h_dim}")
    print(f"  Embedding shape: {h_qac.shape}")
    
    return h_qac, h_dim, num_qac


def fit_gaussian(h_qac):
    """
    Fit a single multivariate Gaussian to QAC embeddings.
    
    Returns:
        params: Dictionary with mean and covariance
    """
    print("\nFitting single Gaussian distribution...")
    
    mean = np.mean(h_qac, axis=0)
    cov = np.cov(h_qac.T)
    
    # Add small regularization to diagonal for numerical stability
    cov += np.eye(cov.shape[0]) * 1e-6
    
    # Compute statistics
    var_explained = np.trace(cov) / h_qac.shape[1]
    
    print(f"  Mean norm: {np.linalg.norm(mean):.4f}")
    print(f"  Trace(Cov): {np.trace(cov):.4f}")
    print(f"  Variance per dimension: {var_explained:.4f}")
    print(f"  Cov matrix shape: {cov.shape}")
    print(f"  Cov matrix determinant: {np.linalg.det(cov):.4e}")
    
    params = {
        'type': 'gaussian',
        'mean': mean,
        'covariance': cov,
        'n_components': 1
    }
    
    return params


def fit_gmm(h_qac, n_components=3):
    """
    Fit a Gaussian Mixture Model to QAC embeddings.
    
    Args:
        h_qac: QAC embeddings
        n_components: Number of GMM components
    
    Returns:
        params: Dictionary with GMM parameters
    """
    print(f"\nFitting GMM with {n_components} components...")

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type='full',
        random_state=42,
        max_iter=200
    )

    gmm.fit(h_qac)

    print(f"  Converged: {gmm.converged_}")
    print(f"  BIC: {gmm.bic(h_qac):.2f}")
    print(f"  AIC: {gmm.aic(h_qac):.2f}")
    print(f"  Log-likelihood: {gmm.score(h_qac):.4f}")

    print("\n  Component weights:")
    for i, w in enumerate(gmm.weights_):
        print(f"    Component {i+1}: {w:.4f}")

    # Regularize covariances to ensure numerical stability
    covs = gmm.covariances_.copy()
    for i in range(len(covs)):
        covs[i] += np.eye(covs[i].shape[0]) * 1e-6

    params = {
        'type': 'gmm',
        'n_components': n_components,
        'weights': gmm.weights_,
        'means': gmm.means_,
        'covariances': covs,
        'converged': gmm.converged_
    }

    return params


def visualize_distribution(h_qac, params, output_dir):
    """
    Visualize the fitted distribution using PCA projection.
    """
    print(f"\nGenerating visualization...")
    
    # PCA for visualization (project to 2D)
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(h_qac)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Scatter of actual data
    ax = axes[0]
    ax.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.5, s=10, c='blue')
    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_title('QAC Embeddings (MolMCL h-space, PCA projection)', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Distribution info
    ax = axes[1]
    ax.axis('off')
    
    info_text = [
        f"Distribution Type: {params['type'].upper()}",
        f"Number of QAC molecules: {len(h_qac)}",
        f"Latent dimension (h_dim): {h_qac.shape[1]}",
        ""
    ]
    
    if params['type'] == 'gaussian':
        info_text.extend([
            "Single Gaussian Parameters:",
            f"  Mean norm: {np.linalg.norm(params['mean']):.4f}",
            f"  Trace(Cov): {np.trace(params['covariance']):.4f}",
        ])
    elif params['type'] == 'gmm':
        info_text.extend([
            f"GMM with K={params['n_components']} components",
            "",
            "Component weights:"
        ])
        for i, w in enumerate(params['weights']):
            info_text.append(f"  Component {i+1}: {w:.4f}")
    
    # Variance explained
    var_explained = pca.explained_variance_ratio_
    info_text.extend([
        "",
        "PCA Visualization:",
        f"  PC1 variance: {var_explained[0]:.2%}",
        f"  PC2 variance: {var_explained[1]:.2%}",
        f"  Total: {var_explained.sum():.2%}"
    ])
    
    ax.text(0.1, 0.5, '\n'.join(info_text), 
            fontsize=11, verticalalignment='center',
            family='monospace')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'qac_latent_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved visualization to {save_path}")
    print(f"  PC1+PC2 explain {var_explained.sum():.2%} of variance")


def sample_from_distribution(params, n_samples=100):
    """
    Sample from the fitted distribution for validation.
    
    Args:
        params: Distribution parameters
        n_samples: Number of samples to generate
    
    Returns:
        samples: Generated samples (n_samples x h_dim)
    """
    print(f"\nGenerating {n_samples} validation samples...")
    
    if params['type'] == 'gaussian':
        samples = np.random.multivariate_normal(
            params['mean'],
            params['covariance'],
            size=n_samples
        )
    
    elif params['type'] == 'gmm':
        # Sample from GMM
        samples = []
        n_components = params['n_components']
        
        # Determine samples per component
        component_samples = np.random.multinomial(
            n_samples,
            params['weights']
        )
        
        for k in range(n_components):
            n_k = component_samples[k]
            if n_k > 0:
                samples_k = np.random.multivariate_normal(
                    params['means'][k],
                    params['covariances'][k],
                    size=n_k
                )
                samples.append(samples_k)
        
        samples = np.vstack(samples)
        np.random.shuffle(samples)
    
    print(f"  ✓ Generated {len(samples)} samples")
    print(f"  Sample mean norm: {np.linalg.norm(np.mean(samples, axis=0)):.4f}")
    print(f"  Sample std (avg): {np.mean(np.std(samples, axis=0)):.4f}")
    
    return samples


def main():
    # Configuration (hardcoded for simplicity)
    distribution_type = 'gaussian'  # Options: 'gaussian' or 'gmm'
    n_components = 3  # Only used if distribution_type='gmm'
    output_dir = '../results/graphrnn'
    visualize = True
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Step 8: Fit Latent Distribution (MolMCL → GraphRNN)")
    print("=" * 60)
    print(f"Distribution type: {distribution_type.upper()}\n")
    
    # Load QAC embeddings in MolMCL h-space
    h_qac, h_dim, num_qac = load_qac_embeddings()
    
    # Fit distribution
    if distribution_type == 'gaussian':
        params = fit_gaussian(h_qac)
    elif distribution_type == 'gmm':
        params = fit_gmm(h_qac, n_components)
    else:
        raise ValueError(f"Unknown distribution type: {distribution_type}")
    
    # Generate validation samples
    validation_samples = sample_from_distribution(params, n_samples=100)
    
    # Visualize if requested
    if visualize:
        visualize_distribution(h_qac, params, output_dir)
    
    # Save distribution parameters
    output_file = os.path.join(output_dir, 'qac_distribution.pkl')
    output_data = {
        'params': params,
        'h_dim': h_dim,
        'num_training_points': num_qac,
        'distribution_type': distribution_type,
        'validation_samples': validation_samples
    }
    
    print(f"\nSaving distribution to {output_file}...")
    with open(output_file, 'wb') as f:
        pickle.dump(output_data, f)
    
    # Also save mean and covariance separately for easy access
    if params['type'] == 'gaussian':
        np.save(os.path.join(output_dir, 'qac_mu.npy'), params['mean'])
        np.save(os.path.join(output_dir, 'qac_sigma.npy'), params['covariance'])
        print(f"  ✓ Saved numpy arrays: qac_mu.npy, qac_sigma.npy")
    
    # Summary
    print("\n" + "=" * 60)
    print("Step 8 Complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {output_dir}")
    print(f"  ✓ qac_distribution.pkl")
    if params['type'] == 'gaussian':
        print(f"  ✓ qac_mu.npy")
        print(f"  ✓ qac_sigma.npy")
    if visualize:
        print(f"  ✓ qac_latent_distribution.png")
    print(f"\nFitted {distribution_type.upper()} to {num_qac} QAC molecules")
    print(f"Embedding dimension (h_dim): {h_dim}")
    if params['type'] == 'gmm':
        print(f"GMM components: {params['n_components']}")
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("  Step 9: Sample from Gaussian → Adapter → GraphRNN Decoder")
    print("  Step 10: Validate generated molecules")
    print("=" * 60)


if __name__ == '__main__':
    main()