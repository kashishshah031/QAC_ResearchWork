"""
Step 6: Fit latent distribution to QAC embeddings
Fits a Gaussian or GMM to model QAC variability in latent space.
The command to execute this file :
python baselines/graphvae/fit_distribution.py \
    --qac_latents results/adapter/qac_latent_embeddings.pkl \
    --distribution gaussian \
    --output results/adapter/qac_distribution_gaussian.pkl \
    --visualize

"""

import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


def load_qac_latents(filepath):
    """Load projected QAC embeddings."""
    print(f"Loading QAC latent embeddings from {filepath}...")
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    z_qac = data['z_qac']
    z_dim = data['z_dim']
    num_qac = data['num_qac']
    
    print(f"  Number of QAC molecules: {num_qac}")
    print(f"  Latent dimension: {z_dim}")
    print(f"  Embedding shape: {z_qac.shape}")
    
    return z_qac, z_dim


def fit_gaussian(z_qac):
    """
    Fit a single multivariate Gaussian to QAC embeddings.
    
    Returns:
        params: Dictionary with mean and covariance
    """
    print("\nFitting single Gaussian distribution...")
    
    mean = np.mean(z_qac, axis=0)
    cov = np.cov(z_qac.T)
    
    # Add small regularization to diagonal for numerical stability
    cov += np.eye(cov.shape[0]) * 1e-6
    
    # Compute statistics
    var_explained = np.trace(cov) / z_qac.shape[1]
    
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


def fit_gmm(z_qac, n_components=3):
    print(f"\nFitting GMM with {n_components} components...")

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type='full',
        random_state=42,
        max_iter=200
    )

    gmm.fit(z_qac)

    print(f"  Converged: {gmm.converged_}")
    print(f"  BIC: {gmm.bic(z_qac):.2f}")
    print(f"  AIC: {gmm.aic(z_qac):.2f}")
    print(f"  Log-likelihood: {gmm.score(z_qac):.4f}")

    print("\n  Component weights:")
    for i, w in enumerate(gmm.weights_):
        print(f"    Component {i+1}: {w:.4f}")

    # 🔧 Regularize covariances to ensure numerical stability
    covs = gmm.covariances_.copy()
    for i in range(len(covs)):
        covs[i] += np.eye(covs[i].shape[0]) * 1e-6

    params = {
        'type': 'gmm',
        'n_components': n_components,
        'weights': gmm.weights_,
        'means': gmm.means_,
        'covariances': covs,    # ← Use stabilized covariance
        'converged': gmm.converged_
    }

    return params



def visualize_distribution(z_qac, params, output_dir):
    """
    Visualize the fitted distribution using PCA projection.
    """
    print(f"\nGenerating visualization...")
    
    # PCA for visualization (project to 2D)
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(z_qac)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Scatter of actual data
    ax = axes[0]
    ax.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.5, s=10, c='blue')
    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_title('QAC Latent Embeddings (PCA projection)', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Distribution info
    ax = axes[1]
    ax.axis('off')
    
    info_text = [
        f"Distribution Type: {params['type'].upper()}",
        f"Number of QAC molecules: {len(z_qac)}",
        f"Latent dimension: {z_qac.shape[1]}",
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
    save_path = os.path.join(output_dir, 'latent_distribution.png')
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
        samples: Generated samples (n_samples x z_dim)
    """
    print(f"\nGenerating {n_samples} validation samples...")
    
    if params['type'] == 'gaussian':
        samples = np.random.multivariate_normal(
            params['mean'],
            params['covariance'],
            size=n_samples
        )
        samples = np.clip(samples, -15, 15)
    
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


def arg_parse():
    parser = argparse.ArgumentParser(
        description='Step 6: Fit latent distribution to QAC embeddings'
    )
    
    parser.add_argument('--qac_latents', type=str,
                       default='../../results/adapter/qac_latent_embeddings.pkl',
                       help='Path to projected QAC embeddings from Step 5')
    parser.add_argument('--distribution', type=str,
                       default='gaussian',
                       choices=['gaussian', 'gmm'],
                       help='Distribution type to fit (gaussian or gmm)')
    parser.add_argument('--n_components', type=int,
                       default=3,
                       help='Number of components for GMM (ignored for gaussian)')
    parser.add_argument('--output', type=str,
                       default='../../results/adapter/qac_distribution.pkl',
                       help='Output file for distribution parameters')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization')
    
    return parser.parse_args()


def main():
    args = arg_parse()
    
    # Create output directory
    output_dir = os.path.dirname(args.output)
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Step 6: Fit Latent Distribution")
    print("=" * 60)
    print(f"Distribution type: {args.distribution.upper()}\n")
    
    # Load QAC latent embeddings
    z_qac, z_dim = load_qac_latents(args.qac_latents)
    
    # Fit distribution
    if args.distribution == 'gaussian':
        params = fit_gaussian(z_qac)
    elif args.distribution == 'gmm':
        params = fit_gmm(z_qac, args.n_components)
    
    # Generate validation samples
    validation_samples = sample_from_distribution(params, n_samples=100)
    
    # Visualize if requested
    if args.visualize:
        visualize_distribution(z_qac, params, output_dir)
    
    # Save distribution
    output_data = {
        'params': params,
        'z_dim': z_dim,
        'num_training_points': len(z_qac),
        'distribution_type': args.distribution,
        'validation_samples': validation_samples
    }
    
    print(f"\nSaving distribution to {args.output}...")
    with open(args.output, 'wb') as f:
        pickle.dump(output_data, f)
    
    # Summary
    print("\n" + "=" * 60)
    print("Step 6 Complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {output_dir}")
    print(f" {os.path.basename(args.output)}")
    if args.visualize:
        print(f" Saved Latent_distribution.png")
    print(f"\nFitted {args.distribution.upper()} to {len(z_qac)} QAC molecules")
    print(f"Latent dimension: {z_dim}")
    if params['type'] == 'gmm':
        print(f"GMM components: {params['n_components']}")
    print("\n" + "=" * 60)
    print("Next Step: Sample and decode molecules (Step 7)")
    print("=" * 60)


if __name__ == '__main__':
    main()