"""
Step 5 extract_graphrnn_latents.py - Extract latent vectors from trained GraphRNN encoder

This script:
1. Loads the trained GraphRNN RNN and output models
2. Runs the encoder on each molecular graph
3. Extracts the final hidden state (h_RNN) as the latent vector
4. Saves all latent vectors with their corresponding graph indices

Place this file in: GraphRNN/extract_graphrnn_latents.py

Usage:
    python extract_h_rnn.py
"""

import pickle
import numpy as np
import torch
import networkx as nx
from tqdm import tqdm
import os
import sys

# Import GraphRNN modules
from model import GRU_plain
from args import Args
from utils import *


def load_molecular_graphs(path='../results/graphrnn/molecular_graphs.pkl'):
    """
    Load molecular graphs from pickle file.
    Returns list of NetworkX graphs.
    """
    print(f"Loading molecular graphs from {path}")
    with open(path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"Loaded {len(graphs)} molecular graphs")
    
    # Remove node/edge attributes (GraphRNN uses structure only)
    clean_graphs = []
    for G in graphs:
        G_clean = nx.Graph()
        G_clean.add_nodes_from(range(G.number_of_nodes()))
        G_clean.add_edges_from(G.edges())
        clean_graphs.append(G_clean)
    
    return clean_graphs


def encode_adj(adj, max_prev_node=90):
    """
    Encode adjacency matrix to sequence (same as GraphRNN training).
    From utils.py encode_adj function.
    """
    # Get upper triangle
    adj_copy = adj.copy()
    n = adj_copy.shape[0]
    
    # BFS ordering would be applied during training, 
    # but for extraction we use the node order as-is
    adj_output = []
    
    for i in range(n):
        # Get connections to previous nodes
        adj_vector = []
        for j in range(i):
            adj_vector.append(adj_copy[j, i])
        
        # Truncate to max_prev_node
        if len(adj_vector) > max_prev_node:
            adj_vector = adj_vector[-max_prev_node:]
        
        # Pad to max_prev_node
        if len(adj_vector) < max_prev_node:
            adj_vector = adj_vector + [0] * (max_prev_node - len(adj_vector))
        
        adj_output.append(adj_vector)
    
    return adj_output


def graph_to_adj_encoded(G, max_prev_node=90):
    """
    Convert NetworkX graph to encoded adjacency sequence.
    Handles disconnected graphs by processing only the largest component.
    
    Returns:
        adj_encoded: numpy array of shape (num_nodes, max_prev_node)
    """
    # Handle disconnected graphs - use largest component only
    if not nx.is_connected(G):
        # Get largest connected component
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
        # Relabel nodes to 0, 1, 2, ...
        G = nx.convert_node_labels_to_integers(G)
    
    # Convert to adjacency matrix
    adj = nx.to_numpy_array(G)
    
    # Apply BFS ordering (same as training)
    start_idx = 0  # Use first node as start
    x_idx = [start_idx]
    
    for i in range(adj.shape[0]):
        if i >= len(x_idx):
            # This shouldn't happen now with connected graphs, but just in case
            break
        degree = adj[x_idx[i], :]
        x_idx_append = np.where(degree > 0)[0].tolist()
        
        for node in x_idx_append:
            if node not in x_idx:
                x_idx.append(node)
    
    # Add any remaining nodes (isolated nodes, if any)
    for node in range(adj.shape[0]):
        if node not in x_idx:
            x_idx.append(node)
    
    # Reorder adjacency matrix
    adj = adj[np.ix_(x_idx, x_idx)]
    
    # Encode
    adj_encoded = encode_adj(adj, max_prev_node=max_prev_node)
    
    return np.array(adj_encoded)


def extract_latent_from_graph(rnn_model, G, args, device):
    """
    Extract latent vector (h_RNN) from a single graph using the trained encoder.
    
    The latent vector is the final hidden state of the graph-level RNN (rnn_model)
    after processing all nodes in the graph.
    
    Args:
        rnn_model: Trained GRU_plain model (graph-level RNN)
        G: NetworkX graph
        args: Arguments object with model configuration
        device: torch device
    
    Returns:
        latent_vector: numpy array of shape (hidden_size_rnn,)
    """
    rnn_model.eval()
    
    with torch.no_grad():
        # Convert graph to encoded adjacency sequence
        adj_encoded = graph_to_adj_encoded(G, max_prev_node=args.max_prev_node)
        
        if adj_encoded.shape[0] == 0:
            # Empty graph - return zero vector
            return np.zeros(args.hidden_size_rnn)
        
        # Convert to tensor: [1, seq_len, max_prev_node]
        x = torch.from_numpy(adj_encoded).float().unsqueeze(0).to(device)
        
        # Pass through input layer (embedding)
        x_input = rnn_model.input(x)  # [batch, seq_len, embedding_size]
        
        # Pass through GRU and get hidden states
        output_rnn, hidden = rnn_model.rnn(x_input)
        # output_rnn shape: [batch, seq_len, hidden_size]
        # hidden shape: [num_layers, batch, hidden_size]
        
        # Extract final hidden state from last layer
        latent_vector = hidden[-1, 0, :].cpu().numpy()  # Last layer, first (only) batch
        
        return latent_vector


def main():
    """
    Main function to extract latent vectors from all molecular graphs.
    """
    print("=" * 60)
    print("GraphRNN Latent Vector Extraction")
    print("=" * 60)
    
    # Load arguments
    args = Args()
    
    # Override for molecular graphs
    args.graph_type = 'molecular'
    if args.max_prev_node is None:
        args.max_prev_node = 90
    if args.max_num_node is None:
        args.max_num_node = 90
    
    print(f"\nConfiguration:")
    print(f"  Graph type: {args.graph_type}")
    print(f"  Max prev node: {args.max_prev_node}")
    print(f"  Hidden size RNN: {args.hidden_size_rnn}")
    print(f"  Num layers: {args.num_layers}")
    print(f"  Note: {args.note}")
    
    # Set device - force to cuda:0 or cpu
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        print(f"\nUsing device: cuda:0")
    else:
        device = torch.device('cpu')
        print(f"\nUsing device: cpu")
    
    # Load molecular graphs
    print("\nLoading molecular graphs...")
    graphs = load_molecular_graphs('../results/graphrnn/molecular_graphs.pkl')
    print(f"Loaded {len(graphs)} graphs")
    
    # Print graph statistics
    num_nodes = [G.number_of_nodes() for G in graphs]
    print(f"  Min nodes: {min(num_nodes)}")
    print(f"  Max nodes: {max(num_nodes)}")
    print(f"  Avg nodes: {np.mean(num_nodes):.2f}")
    
    # Load trained models
    print("\nLoading trained GraphRNN models...")
    
    # Check if model files exist
    rnn_model_path = 'graphs/rnn_model.pt'
    output_model_path = 'graphs/output_model.pt'
    
    if not os.path.exists(rnn_model_path):
        print(f"ERROR: RNN model not found at {rnn_model_path}")
        print("\nLooking for alternative model files...")
        
        # Try to find in model_save directory
        if os.path.exists('model_save/'):
            model_files = [f for f in os.listdir('model_save/') if 'molecular' in f.lower() or 'grid' in f.lower()]
            if model_files:
                print("Found these model files:")
                for f in model_files:
                    print(f"  - {f}")
                print("\nPlease check which one to use and update the script.")
        sys.exit(1)
    
    # Initialize graph-level RNN (this is what encodes the graph structure)
    print("Initializing graph-level RNN model...")
    rnn = GRU_plain(
        input_size=args.max_prev_node,
        embedding_size=args.embedding_size_rnn,
        hidden_size=args.hidden_size_rnn,
        num_layers=args.num_layers,
        has_input=True,
        has_output=True,
        output_size=args.hidden_size_rnn_output
    ).to(device)
    
    # Load trained weights
    rnn.load_state_dict(torch.load(rnn_model_path, map_location=device))
    rnn.eval()
    print(f"✅ Loaded RNN model from {rnn_model_path}")
    
    # We don't need the output model for extraction (only for generation)
    print(f"Note: Output model at {output_model_path} not needed for latent extraction\n")
    
    # Extract latent vectors
    print("Extracting latent vectors from all graphs...")
    latent_vectors = []
    failed_indices = []
    
    for idx, G in enumerate(tqdm(graphs, desc="Processing graphs")):
        try:
            latent_vec = extract_latent_from_graph(rnn, G, args, device)
            latent_vectors.append(latent_vec)
        except Exception as e:
            print(f"\nError processing graph {idx}: {e}")
            failed_indices.append(idx)
            # Add zero vector as placeholder
            latent_vectors.append(np.zeros(args.hidden_size_rnn))
    
    # Convert to numpy array
    latent_vectors = np.array(latent_vectors)
    
    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total graphs: {len(graphs)}")
    print(f"Successfully extracted: {len(graphs) - len(failed_indices)}")
    print(f"Failed: {len(failed_indices)}")
    if failed_indices:
        print(f"Failed indices: {failed_indices[:10]}{'...' if len(failed_indices) > 10 else ''}")
    print(f"\nLatent vector shape: {latent_vectors.shape}")
    print(f"Latent dimension: {latent_vectors.shape[1]}")
    print(f"{'=' * 60}\n")
    
    # Save latent vectors
    output_dir = '../results/graphrnn/'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'graphrnn_latent_vectors.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump({
            'latent_vectors': latent_vectors,
            'num_graphs': len(graphs),
            'latent_dim': latent_vectors.shape[1],
            'failed_indices': failed_indices,
            'model_config': {
                'hidden_size_rnn': args.hidden_size_rnn,
                'num_layers': args.num_layers,
                'max_prev_node': args.max_prev_node,
                'embedding_size_rnn': args.embedding_size_rnn,
                'note': args.note
            }
        }, f)
    
    print(f"✅ Saved latent vectors to: {output_path}")
    
    # Also save as numpy for easy loading
    np_output_path = os.path.join(output_dir, 'graphrnn_latent_vectors.npy')
    np.save(np_output_path, latent_vectors)
    print(f"✅ Also saved as numpy array: {np_output_path}")
    
    # Print statistics
    print(f"\n{'=' * 60}")
    print("LATENT VECTOR STATISTICS")
    print(f"{'=' * 60}")
    print(f"Mean: {latent_vectors.mean():.4f}")
    print(f"Std: {latent_vectors.std():.4f}")
    print(f"Min: {latent_vectors.min():.4f}")
    print(f"Max: {latent_vectors.max():.4f}")
    print(f"\nFirst 5 latent vectors (first 10 dims):")
    for i in range(min(5, len(latent_vectors))):
        print(f"  Graph {i}: {latent_vectors[i][:10]}")
    print(f"{'=' * 60}")
    
    print("\n✅ Extraction complete!")
    print(f"\nNext step: Align these with MolMCL h-layer embeddings")
    print(f"  GraphRNN latents: {latent_vectors.shape}")
    print(f"  Expected MolMCL shape: (2240, 128) or similar")


if __name__ == "__main__":
    main()