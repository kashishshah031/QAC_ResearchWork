"""
Step 7: Sample from latent distribution and decode to molecules
The command to execute this file:
python baselines/graphvae/sample_and_decode.py \
    --distribution results/adapter/qac_distribution_gaussian.pkl \
    --graphvae_model results/graphvae/graphvae_model_final.pt \
    --graphs_file results/graphvae/rdkit_graphs.pkl \
    --n_samples 1000 \
    --batch_size 32 \
    --output results/generated/generated_results.pkl \
    --smiles_output results/generated/generated_smiles.txt

"""

import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm
import sys
import os

# Import GraphVAE model
try:
    from model import GraphVAE
except ImportError:
    print("ERROR: Could not import GraphVAE from model.py")
    sys.exit(1)


def load_distribution(dist_path):
    """Load fitted distribution parameters."""
    print(f"Loading distribution from {dist_path}...")
    
    with open(dist_path, 'rb') as f:
        data = pickle.load(f)
    
    params = data['params']
    z_dim = data['z_dim']
    dist_type = data['distribution_type']
    
    print(f"  Distribution type: {dist_type}")
    print(f"  Latent dimension: {z_dim}")
    
    return params, z_dim


def load_graphvae(model_path, graphs_path, device):
    """Load trained GraphVAE decoder."""
    print(f"\nLoading GraphVAE from {model_path}...")
    
    # Load graph metadata
    with open(graphs_path, 'rb') as f:
        graph_data = pickle.load(f)
    
    if isinstance(graph_data, dict):
        max_num_nodes = graph_data['max_num_nodes']
        input_dim = graph_data['feature_dim']
        elements = graph_data['elements']
        formal_charges = graph_data.get('formal_charges', [-1, 0, 1])
        chirality_tags = graph_data.get('chirality_tags', [])
    else:
        raise ValueError("Expecting dict format with metadata")
    
    print(f"  Max nodes: {max_num_nodes}")
    print(f"  Feature dim: {input_dim}")
    print(f"  Elements: {elements}")
    print(f"  Formal charges: {formal_charges}")
    
    # Build model (matching your training config)
    model = GraphVAE(input_dim, 64, 256, max_num_nodes).to(device)
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print("  GraphVAE loaded successfully!")
    
    return model, max_num_nodes, elements, formal_charges, chirality_tags


def sample_latent_vectors(params, n_samples):
    """Sample latent vectors from fitted distribution."""
    print(f"\nSampling {n_samples} latent vectors...")
    
    if params['type'] == 'gaussian':
        z_samples = np.random.multivariate_normal(
            params['mean'],
            params['covariance'],
            size=n_samples
        )
    elif params['type'] == 'gmm':
        samples = []
        n_components = params['n_components']
        
        component_samples = np.random.multinomial(n_samples, params['weights'])
        
        for k in range(n_components):
            n_k = component_samples[k]
            if n_k > 0:
                samples_k = np.random.multivariate_normal(
                    params['means'][k],
                    params['covariances'][k],
                    size=n_k
                )
                samples.append(samples_k)
        
        z_samples = np.vstack(samples)
        np.random.shuffle(z_samples)
    
    print(f"  Generated {len(z_samples)} samples")
    
    return z_samples


def decode_to_graphs(model, z_samples, device, elements, formal_charges, 
                     chirality_tags, batch_size=32):
    """
    FIXED: Properly decode latent vectors using GraphVAE's actual architecture.
    """
    print("\nDecoding latent vectors to graphs...")
    
    model.eval()
    adjacencies = []
    features_list = []
    
    n_samples = len(z_samples)
    n_batches = (n_samples + batch_size - 1) // batch_size
    
    N = model.max_num_nodes
    
    with torch.no_grad():
        for i in tqdm(range(n_batches), desc="Decoding"):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_samples)
            
            z_batch = torch.tensor(z_samples[start_idx:end_idx],
                                  dtype=torch.float32).to(device)
            
            B = z_batch.size(0)
            
            #  FIX: Use feature_decode (not vae.decode)
            feat_decode = model.feature_decode(z_batch)  # (B, N*F)
            feat_recon = feat_decode.view(B, N, model.feature_dim)  # (B, N, F)
            
            #  FIX: Use VAE decoder for adjacency
            # Reconstruct the full input format that VAE expects
            adj_flat_placeholder = torch.zeros(B, N * N, device=device)
            feat_flat = feat_decode
            graph_h = torch.cat([adj_flat_placeholder, feat_flat], dim=1)
            
            # Get adjacency reconstruction
            h_decode, _, _ = model.vae(graph_h)
            
            # Reconstruct adjacency matrices
            adjacency_matrices = []
            for b in range(B):
                adj_full = model.recover_adj_lower(h_decode[b])
                adj_full = torch.nn.functional.softplus(adj_full)
                adjacency_matrices.append(adj_full.cpu().numpy())
            
            # Store results
            feat_np = feat_recon.cpu().numpy()
            for b in range(B):
                adjacencies.append(adjacency_matrices[b])
                features_list.append(feat_np[b])
    
    print(f"   Decoded {len(adjacencies)} graphs with features")
    
    return adjacencies, features_list


def decode_multicomponent_features(features, elements, formal_charges, chirality_tags):
    """
    FIXED: Decode multi-component features (element + charge + chirality + aromatic).
    
    Feature layout: [Element(8) + Charge(3) + Chirality(3) + Aromatic(1)] = 15D
    """
    N = features.shape[0]
    
    num_elements = len(elements)
    num_charges = len(formal_charges)
    num_chirality = len(chirality_tags) if chirality_tags else 0
    
    # Feature indices
    elem_start, elem_end = 0, num_elements
    charge_start, charge_end = num_elements, num_elements + num_charges
    chiral_start, chiral_end = charge_end, charge_end + num_chirality
    aromatic_idx = chiral_end
    
    atom_info = []
    
    for i in range(N):
        # Decode element
        elem_logits = features[i, elem_start:elem_end]
        elem_probs = torch.softmax(torch.tensor(elem_logits), dim=0).numpy()
        elem_idx = np.argmax(elem_probs)
        element = elements[elem_idx]
        
        # Decode formal charge
        if num_charges > 0:
            charge_logits = features[i, charge_start:charge_end]
            charge_probs = torch.softmax(torch.tensor(charge_logits), dim=0).numpy()
            charge_idx = np.argmax(charge_probs)
            formal_charge = formal_charges[charge_idx]
        else:
            formal_charge = 0
        
        # Decode aromaticity
        if aromatic_idx < features.shape[1]:
            aromatic_val = features[i, aromatic_idx]
            is_aromatic = torch.sigmoid(torch.tensor(aromatic_val)).item() > 0.5
        else:
            is_aromatic = False
        
        atom_info.append({
            'element': element,
            'formal_charge': formal_charge,
            'is_aromatic': is_aromatic,
            'elem_prob': elem_probs[elem_idx]
        })
    
    return atom_info


def graph_to_smiles(adj, features, elements, formal_charges, chirality_tags, 
                   adj_threshold=0.5):
    """
     FIXED: Convert graph to SMILES with proper charge handling.
    """
    N = adj.shape[0]
    
    # Decode multi-component features
    atom_info = decode_multicomponent_features(features, elements, formal_charges, chirality_tags)
    
    # Apply threshold to adjacency
    adj_binary = (adj > adj_threshold).astype(int)
    
    # Find active atoms
    atom_mask = (adj_binary.sum(axis=1) > 0) | (adj_binary.sum(axis=0) > 0)
    active_indices = np.where(atom_mask)[0]
    n_atoms = len(active_indices)
    
    if n_atoms == 0:
        return None
    
    # Create RDKit molecule
    mol = Chem.RWMol()
    
    # Add atoms with charges
    atom_idx_map = {}
    for i, orig_idx in enumerate(active_indices):
        info = atom_info[orig_idx]
        
        atom = Chem.Atom(info['element'])
        
        #  CRITICAL: Set formal charge
        if info['formal_charge'] != 0:
            atom.SetFormalCharge(int(info['formal_charge']))
            # Protect charged atoms
            if info['element'] == 'N' and info['formal_charge'] != 0:
                atom.SetNoImplicit(True)
        
        new_idx = mol.AddAtom(atom)
        atom_idx_map[orig_idx] = new_idx
    
    # Protect all charged atoms
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != 0:
            atom.SetNoImplicit(True)
    
    # Add bonds
    for i, orig_i in enumerate(active_indices):
        for j in range(i + 1, n_atoms):
            orig_j = active_indices[j]
            bond_val = adj[orig_i, orig_j]
            
            if bond_val < adj_threshold:
                continue
            
            # Classify bond type
            if bond_val < 1.5:
                bond_type = Chem.BondType.SINGLE
            elif bond_val < 2.5:
                bond_type = Chem.BondType.DOUBLE
            else:
                bond_type = Chem.BondType.TRIPLE
            
            try:
                mol.AddBond(atom_idx_map[orig_i], 
                           atom_idx_map[orig_j], 
                           bond_type)
            except:
                pass
    
    # Sanitize and convert to SMILES
    try:
        mol = mol.GetMol()
        
        # Clear incorrect aromaticity
        for atom in mol.GetAtoms():
            atom.SetIsAromatic(False)
        for bond in mol.GetBonds():
            bond.SetIsAromatic(False)
        
        # Try full sanitization
        try:
            Chem.SanitizeMol(mol)
        except:
            # Try partial
            try:
                Chem.SanitizeMol(mol, 
                    sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ 
                               Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
            except:
                pass
        
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except:
        return None


def decode_graphs_to_smiles(adjacencies, features_list, elements, formal_charges, 
                            chirality_tags):
    """Convert all graphs to SMILES strings."""
    print("\nConverting graphs to SMILES...")
    
    smiles_list = []
    valid_indices = []
    
    for i, (adj, feat) in enumerate(tqdm(zip(adjacencies, features_list), 
                                          total=len(adjacencies),
                                          desc="Converting")):
        smiles = graph_to_smiles(adj, feat, elements, formal_charges, chirality_tags)
        smiles_list.append(smiles)
        
        if smiles is not None:
            valid_indices.append(i)
    
    n_valid = len(valid_indices)
    validity = n_valid / len(adjacencies) if adjacencies else 0
    
    print(f"\n  Total generated: {len(adjacencies)}")
    print(f"  Valid SMILES: {n_valid}")
    print(f"  Validity rate: {validity:.2%}")
    
    return smiles_list, valid_indices


def check_qac_likeness(smiles):
    """Check if molecule has quaternary ammonium characteristics."""
    if smiles is None:
        return False
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    
    # Check for quaternary nitrogen (N+ with 4 bonds)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == 'N' and atom.GetFormalCharge() == 1:
            if len(atom.GetBonds()) == 4:
                return True
    
    return False


def analyze_atom_distribution(smiles_list):
    """Analyze distribution of atom types in generated molecules."""
    atom_counts = {}
    charged_n_count = 0
    
    for smiles in smiles_list:
        if smiles is None:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            charge = atom.GetFormalCharge()
            
            if charge != 0:
                key = f"{symbol}{'+' if charge > 0 else ''}{charge if charge != 1 else '+'}"
            else:
                key = symbol
            
            atom_counts[key] = atom_counts.get(key, 0) + 1
            
            if symbol == 'N' and charge == 1:
                charged_n_count += 1
    
    return atom_counts, charged_n_count


def arg_parse():
    parser = argparse.ArgumentParser(
        description='Step 7: Sample and decode molecules'
    )
    
    parser.add_argument('--distribution', type=str, required=True,
                       help='Path to fitted distribution')
    parser.add_argument('--graphvae_model', type=str, required=True,
                       help='Path to trained GraphVAE model')
    parser.add_argument('--graphs_file', type=str, required=True,
                       help='Path to original graphs (for dimensions)')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of molecules to generate')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Decoding batch size')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file for generated molecules')
    parser.add_argument('--smiles_output', type=str, required=True,
                       help='Text file for valid SMILES')
    
    return parser.parse_args()


def main():
    args = arg_parse()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Step 7: Sample and Decode Molecules")
    print("=" * 60)
    print(f"Device: {device}\n")
    
    # Load distribution
    params, z_dim = load_distribution(args.distribution)
    
    # Load GraphVAE
    model, max_num_nodes, elements, formal_charges, chirality_tags = load_graphvae(
        args.graphvae_model,
        args.graphs_file,
        device
    )
    
    # Sample latent vectors
    z_samples = sample_latent_vectors(params, args.n_samples)
    
    # Decode to graphs
    adjacencies, features_list = decode_to_graphs(
        model, z_samples, device, elements, formal_charges, 
        chirality_tags, args.batch_size
    )
    
    # Convert to SMILES
    smiles_list, valid_indices = decode_graphs_to_smiles(
        adjacencies, features_list, elements, formal_charges, chirality_tags
    )
    
    valid_smiles = [smiles_list[i] for i in valid_indices]
    
    # Analyze atoms
    print("\nAnalyzing atom type distribution...")
    atom_counts, charged_n_count = analyze_atom_distribution(valid_smiles)
    print("  Atom types found:")
    for atom, count in sorted(atom_counts.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * count / sum(atom_counts.values())
        print(f"    {atom}: {count} ({pct:.1f}%)")
    
    # Check QAC-likeness
    print("\nChecking QAC characteristics...")
    qac_count = sum(1 for s in valid_smiles if check_qac_likeness(s))
    print(f"  Molecules with QAC characteristics: {qac_count}/{len(valid_smiles)}")
    print(f"  Charged N+ atoms total: {charged_n_count}")
    
    # Save results
    output_data = {
        'z_samples': z_samples,
        'smiles': smiles_list,
        'valid_indices': valid_indices,
        'valid_smiles': valid_smiles,
        'atom_counts': atom_counts,
        'n_generated': len(smiles_list),
        'n_valid': len(valid_smiles),
        'validity_rate': len(valid_smiles) / len(smiles_list) if smiles_list else 0,
        'qac_count': qac_count,
        'charged_n_count': charged_n_count
    }
    
    print(f"\nSaving results to {args.output}...")
    with open(args.output, 'wb') as f:
        pickle.dump(output_data, f)
    
    if valid_smiles:
        with open(args.smiles_output, 'w') as f:
            for smiles in valid_smiles:
                f.write(smiles + '\n')
        
        print("\n  First 10 generated SMILES:")
        for i, smiles in enumerate(valid_smiles[:10]):
            qac_mark = "✓QAC" if check_qac_likeness(smiles) else ""
            print(f"    {i+1}. {smiles} {qac_mark}")
    
    print("\n" + "=" * 60)
    print("Step 7 Complete!")
    print("=" * 60)
    print(f"  Sampled: {args.n_samples}")
    print(f"  Valid: {len(valid_smiles)} ({100*len(valid_smiles)/args.n_samples:.1f}%)")
    print(f"  QAC-like: {qac_count} ({100*qac_count/len(valid_smiles):.1f}% of valid)" if valid_smiles else "")
    print(f"  N+ atoms: {charged_n_count}")
    print("=" * 60)


if __name__ == '__main__':
    main()