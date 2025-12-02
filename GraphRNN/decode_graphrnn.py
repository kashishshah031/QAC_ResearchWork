# Step 9 - Use GraphRNN-E decoder to generate a new molecule graph from step 8 output
# Command to run this file : python GraphRNN/decode_graphrnn.py 

"""
Step 9: Decode GraphRNN Latent Vectors to Molecular Graphs
============================================================
Decode sampled latent vectors h*_RNN using trained GraphRNN to generate
new molecular graphs, then convert to SMILES and validate.

Usage:
    python decode_graphrnn.py
"""

import numpy as np
import torch
import pickle
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, AllChem
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import GraphRNN modules
from model import GRU_plain
from args import Args


def load_graphrnn_models(device):
    """
    Load trained GraphRNN models (RNN and output).
    
    Returns:
        rnn_model: Graph-level RNN
        output_model: Edge-level RNN
        args: GraphRNN arguments
    """
    print("Loading trained GraphRNN models...")
    
    # Load args
    args = Args()
    args.graph_type = 'molecular'
    if args.max_prev_node is None:
        args.max_prev_node = 90
    
    # Load graph-level RNN
    rnn_model = GRU_plain(
        input_size=args.max_prev_node,
        embedding_size=args.embedding_size_rnn,
        hidden_size=args.hidden_size_rnn,
        num_layers=args.num_layers,
        has_input=True,
        has_output=True,
        output_size=args.hidden_size_rnn_output
    ).to(device)
    
    rnn_model.load_state_dict(torch.load('graphs/rnn_model.pt', map_location=device))
    rnn_model.eval()
    
    # Load edge-level RNN (output model)
    output_model = GRU_plain(
        input_size=1,
        embedding_size=args.embedding_size_rnn_output,
        hidden_size=args.hidden_size_rnn_output,
        num_layers=args.num_layers,
        has_input=True,
        has_output=True,
        output_size=1
    ).to(device)
    
    output_model.load_state_dict(torch.load('graphs/output_model.pt', map_location=device))
    output_model.eval()
    
    print(f"  ✓ Graph-level RNN loaded (hidden: {args.hidden_size_rnn})")
    print(f"  ✓ Edge-level RNN loaded (hidden: {args.hidden_size_rnn_output})")
    
    return rnn_model, output_model, args


def decode_single_graph(h_rnn, rnn_model, output_model, args, device, max_nodes=90):
    """
    Decode a single latent vector into a molecular graph using GraphRNN.
    
    This implements the autoregressive generation process:
    - Initialize graph-level RNN with h_rnn
    - For each node: generate edges to previous nodes
    - Stop when EOS (all zeros) is generated
    
    Args:
        h_rnn: GraphRNN latent vector (z_dim,)
        rnn_model: Graph-level RNN
        output_model: Edge-level RNN
        args: GraphRNN arguments
        device: torch device
        max_nodes: Maximum number of nodes to generate
    
    Returns:
        G: NetworkX graph (or None if generation failed)
    """
    with torch.no_grad():
        # Initialize graph-level RNN hidden state with h_rnn
        # h_rnn is the "seed" for generation
        h_graph = torch.zeros(args.num_layers, 1, args.hidden_size_rnn).to(device)
        
        # Set the last layer's hidden state to h_rnn
        h_graph[-1, 0, :] = torch.tensor(h_rnn, dtype=torch.float32).to(device)
        
        # Initialize adjacency list
        adj_list = []
        
        # Generate nodes one by one
        for node_idx in range(max_nodes):
            # Current adjacency vector (connections to previous nodes)
            if node_idx == 0:
                # First node has no previous connections
                adj_vector = []
            else:
                # Generate edges to previous nodes using edge-level RNN
                adj_vector = generate_edges(
                    node_idx, 
                    h_graph[-1, 0, :],  # Current graph state
                    output_model, 
                    args, 
                    device
                )
            
            adj_list.append(adj_vector)
            
            # Check for EOS (stop condition)
            if node_idx > 0 and all(e == 0 for e in adj_vector):
                # All zeros means end of sequence
                break
            
            # Update graph-level RNN state
            # Prepare input: current adjacency vector
            if len(adj_vector) < args.max_prev_node:
                adj_padded = adj_vector + [0] * (args.max_prev_node - len(adj_vector))
            else:
                adj_padded = adj_vector[-args.max_prev_node:]
            
            x_step = torch.tensor([adj_padded], dtype=torch.float32).unsqueeze(0).to(device)
            
            # Pass through input layer
            x_input = rnn_model.input(x_step)
            
            # Update hidden state
            _, h_graph = rnn_model.rnn(x_input, h_graph)
        
        # Convert adjacency list to NetworkX graph
        G = adjacency_list_to_graph(adj_list)
        
        return G


def generate_edges(node_idx, h_graph_state, output_model, args, device):
    """
    Generate edges for a new node using the edge-level RNN.
    
    Args:
        node_idx: Current node index
        h_graph_state: Current graph-level hidden state
        output_model: Edge-level RNN
        args: GraphRNN arguments
        device: torch device
    
    Returns:
        edges: List of binary edge decisions [0/1] for connections to previous nodes
    """
    # Initialize edge-level RNN with graph state
    h_edge = torch.zeros(args.num_layers, 1, args.hidden_size_rnn_output).to(device)
    h_edge[-1, 0, :] = h_graph_state[:args.hidden_size_rnn_output]
    
    edges = []
    
    # Generate edges to previous nodes
    max_prev = min(node_idx, args.max_prev_node)
    
    for edge_idx in range(max_prev):
        # Current edge input (previous edge decision)
        if edge_idx == 0:
            x_edge = torch.tensor([[[0.0]]], dtype=torch.float32).to(device)
        else:
            x_edge = torch.tensor([[[float(edges[-1])]]], dtype=torch.float32).to(device)
        
        # Pass through edge-level RNN
        x_edge_input = output_model.input(x_edge)
        output, h_edge = output_model.rnn(x_edge_input, h_edge)
        
        # Get edge probability
        edge_prob = output_model.output(output).squeeze()
        edge_prob = torch.sigmoid(edge_prob).item()
        
        # Sample edge (binary decision)
        edge = 1 if edge_prob > 0.5 else 0
        edges.append(edge)
    
    return edges


def adjacency_list_to_graph(adj_list):
    """
    Convert adjacency list to NetworkX graph.
    
    Args:
        adj_list: List of adjacency vectors
    
    Returns:
        G: NetworkX graph
    """
    num_nodes = len(adj_list)
    G = nx.Graph()
    
    # Add nodes
    for i in range(num_nodes):
        G.add_node(i)
    
    # Add edges based on adjacency list
    for i, adj_vector in enumerate(adj_list):
        for j, edge_exists in enumerate(adj_vector):
            if edge_exists == 1 and j < i:
                G.add_edge(j, i)
    
    return G


def graph_to_smiles(G):
    """
    Convert NetworkX graph to SMILES string.
    
    This is a simplified conversion that assigns all atoms as Carbon.
    For better results, you'd need to predict atom types.
    
    Args:
        G: NetworkX graph
    
    Returns:
        smiles: SMILES string (or None if conversion failed)
    """
    if G is None or G.number_of_nodes() == 0:
        return None
    
    try:
        # Create RDKit molecule
        mol = Chem.RWMol()
        
        # Add atoms (all as Carbon for now)
        atom_map = {}
        for node in G.nodes():
            idx = mol.AddAtom(Chem.Atom(6))  # 6 = Carbon
            atom_map[node] = idx
        
        # Add bonds
        for edge in G.edges():
            mol.AddBond(atom_map[edge[0]], atom_map[edge[1]], Chem.BondType.SINGLE)
        
        # Convert to molecule
        mol = mol.GetMol()
        
        # Sanitize
        Chem.SanitizeMol(mol)
        
        # Get SMILES
        smiles = Chem.MolToSmiles(mol)
        
        return smiles
    
    except Exception as e:
        return None


def validate_molecule(smiles):
    """
    Validate SMILES and compute properties.
    
    Args:
        smiles: SMILES string
    
    Returns:
        dict with validity, properties, etc.
    """
    if smiles is None:
        return {'valid': False}
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {'valid': False}
        
        # Compute properties
        props = {
            'valid': True,
            'smiles': smiles,
            'num_atoms': mol.GetNumAtoms(),
            'num_bonds': mol.GetNumBonds(),
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Crippen.MolLogP(mol),
            'num_rings': Descriptors.RingCount(mol)
        }
        
        return props
    
    except:
        return {'valid': False}


def analyze_generated_molecules(molecules, output_dir):
    """
    Analyze and visualize generated molecules.
    
    Args:
        molecules: List of molecule properties
        output_dir: Directory to save results
    """
    valid_mols = [m for m in molecules if m['valid']]
    
    print(f"\n{'='*60}")
    print("GENERATION RESULTS")
    print(f"{'='*60}")
    print(f"Total generated: {len(molecules)}")
    print(f"Valid molecules: {len(valid_mols)}")
    print(f"Validity rate: {len(valid_mols)/len(molecules)*100:.2f}%")
    
    if len(valid_mols) > 0:
        # Uniqueness
        unique_smiles = set(m['smiles'] for m in valid_mols)
        print(f"Unique molecules: {len(unique_smiles)}")
        print(f"Uniqueness rate: {len(unique_smiles)/len(valid_mols)*100:.2f}%")
        
        # Property statistics
        num_atoms = [m['num_atoms'] for m in valid_mols]
        num_bonds = [m['num_bonds'] for m in valid_mols]
        mw = [m['molecular_weight'] for m in valid_mols]
        
        print(f"\nMolecular Properties:")
        print(f"  Atoms: {np.mean(num_atoms):.1f} ± {np.std(num_atoms):.1f} (range: {min(num_atoms)}-{max(num_atoms)})")
        print(f"  Bonds: {np.mean(num_bonds):.1f} ± {np.std(num_bonds):.1f}")
        print(f"  MW: {np.mean(mw):.1f} ± {np.std(mw):.1f}")
        
        # Save valid SMILES
        smiles_file = os.path.join(output_dir, 'generated_molecules.txt')
        with open(smiles_file, 'w') as f:
            for smiles in unique_smiles:
                f.write(smiles + '\n')
        print(f"\n✓ Saved valid SMILES to {smiles_file}")
        
        # Plot distribution
        plot_property_distributions(valid_mols, output_dir)


def plot_property_distributions(valid_mols, output_dir):
    """
    Plot distributions of molecular properties.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Number of atoms
    ax = axes[0, 0]
    num_atoms = [m['num_atoms'] for m in valid_mols]
    ax.hist(num_atoms, bins=20, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Number of Atoms')
    ax.set_ylabel('Count')
    ax.set_title('Atom Count Distribution')
    ax.grid(alpha=0.3)
    
    # Number of bonds
    ax = axes[0, 1]
    num_bonds = [m['num_bonds'] for m in valid_mols]
    ax.hist(num_bonds, bins=20, edgecolor='black', alpha=0.7, color='orange')
    ax.set_xlabel('Number of Bonds')
    ax.set_ylabel('Count')
    ax.set_title('Bond Count Distribution')
    ax.grid(alpha=0.3)
    
    # Molecular weight
    ax = axes[1, 0]
    mw = [m['molecular_weight'] for m in valid_mols]
    ax.hist(mw, bins=20, edgecolor='black', alpha=0.7, color='green')
    ax.set_xlabel('Molecular Weight')
    ax.set_ylabel('Count')
    ax.set_title('Molecular Weight Distribution')
    ax.grid(alpha=0.3)
    
    # LogP
    ax = axes[1, 1]
    logp = [m['logp'] for m in valid_mols]
    ax.hist(logp, bins=20, edgecolor='black', alpha=0.7, color='red')
    ax.set_xlabel('LogP')
    ax.set_ylabel('Count')
    ax.set_title('LogP Distribution')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'property_distributions.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved property distributions to {save_path}")


def main():
    # Configuration
    latents_path = '../results/generation/sampled_graphrnn_latents.pkl'
    output_dir = '../results/generation'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Step 9: Decode GraphRNN Latents to Molecular Graphs")
    print("=" * 60)
    print(f"Device: {device}\n")
    
    # Load sampled latents
    print(f"Loading sampled latents from {latents_path}...")
    with open(latents_path, 'rb') as f:
        data = pickle.load(f)
    
    h_rnn_samples = data['h_rnn_samples']
    num_samples = len(h_rnn_samples)
    
    print(f"  Number of samples: {num_samples}")
    print(f"  Latent dimension: {h_rnn_samples.shape[1]}")
    
    # Load GraphRNN models
    rnn_model, output_model, args = load_graphrnn_models(device)
    
    # Decode each latent vector
    print(f"\nDecoding {num_samples} latent vectors...")
    
    generated_graphs = []
    generated_smiles = []
    molecules = []
    
    for i in tqdm(range(num_samples), desc="Generating molecules"):
        h_rnn = h_rnn_samples[i]
        
        # Decode to graph
        G = decode_single_graph(h_rnn, rnn_model, output_model, args, device)
        generated_graphs.append(G)
        
        # Convert to SMILES
        smiles = graph_to_smiles(G)
        generated_smiles.append(smiles)
        
        # Validate
        mol_props = validate_molecule(smiles)
        molecules.append(mol_props)
    
    # Analyze results
    analyze_generated_molecules(molecules, output_dir)
    
    # Save all results
    results_file = os.path.join(output_dir, 'generation_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump({
            'graphs': generated_graphs,
            'smiles': generated_smiles,
            'molecules': molecules,
            'num_generated': num_samples
        }, f)
    
    print(f"\n✓ Saved detailed results to {results_file}")
    
    print("\n" + "=" * 60)
    print("Step 9 Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()