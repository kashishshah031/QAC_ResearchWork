"""
prepare_rdkit_graphs_graphrnn.py - Prepare NetworkX graphs for GraphRNN-E
Converts SMILES to NetworkX graphs with node/edge attributes for molecular generation

Command: python prepare_rdkit_graphs_graphrnn.py
"""

import pickle
import numpy as np
import pandas as pd
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings('ignore')


# CONFIGURATION
ENCODE_FORMAL_CHARGE = True
ENCODE_CHIRALITY = True
ENCODE_AROMATICITY = True
HANDLE_MULTI_FRAGMENT = True
ADD_EXPLICIT_HYDROGENS = False

# --- Load data ---
csv_path = "dataset/qac_combined/raw/qac_data.csv"
df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} molecules from {csv_path}")

smiles_list = df['smiles'].tolist()
labels = df['label'].tolist()


# HELPER: Parse molecule robustly
def parse_molecule(smiles, add_hs=False, keep_largest_fragment=True):
    """
    Robustly parse SMILES with proper error handling.
    Returns: (mol, processed_smiles) or (None, None)
    """
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None, None

        # Run all normal cleaning steps except hydrogen/valence adjustment
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                        Chem.SanitizeFlags.SANITIZE_ADJUSTHS
        )

        # Manual fix: if SMILES has [N+] or [n+] but RDKit dropped the charge, reapply it
        if "[N+]" in smiles or "[n+]" in smiles:
            for atom in mol.GetAtoms():
                if atom.GetSymbol().upper() == "N" and atom.GetFormalCharge() == 0:
                    atom.SetFormalCharge(1)
        
        # Handle multi-fragment (salts, etc.)
        if '.' in smiles and keep_largest_fragment:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
            if len(frags) > 1:
                # Combine all fragments (keep counterions for QACs)
                combined_mol = frags[0]
                for frag in frags[1:]:
                    combined_mol = Chem.CombineMols(combined_mol, frag)
                mol = combined_mol
        
        # Add explicit hydrogens if requested
        if add_hs:
            mol = Chem.AddHs(mol)
        
        # Sanitize
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                        Chem.SanitizeFlags.SANITIZE_ADJUSTHS
        )
        
        # Get canonical SMILES
        processed_smiles = Chem.MolToSmiles(mol)
        
        return mol, processed_smiles
    
    except Exception as e:
        return None, None


# BUILD VOCABULARIES
print("\nBuilding vocabularies...")
atom_types = set()
formal_charges = set()
chirality_tags = set()
bond_types = set()
valid_indices = []
original_smiles_map = {}
failed_parsing = []

for idx, s in enumerate(smiles_list):
    mol, processed_smiles = parse_molecule(
        s, 
        add_hs=ADD_EXPLICIT_HYDROGENS,
        keep_largest_fragment=HANDLE_MULTI_FRAGMENT
    )
    
    if mol is None:
        failed_parsing.append((idx, s))
        continue
    
    valid_indices.append(idx)
    original_smiles_map[idx] = processed_smiles
    
    # Build vocabularies
    for atom in mol.GetAtoms():
        atom_types.add(atom.GetSymbol())
        
        if ENCODE_FORMAL_CHARGE:
            formal_charges.add(atom.GetFormalCharge())
        
        if ENCODE_CHIRALITY:
            chirality_tags.add(str(atom.GetChiralTag()))
    
    # Bond types
    for bond in mol.GetBonds():
        bond_types.add(str(bond.GetBondType()))

ELEMENTS = sorted(atom_types)
FORMAL_CHARGES = sorted(formal_charges) if ENCODE_FORMAL_CHARGE else []
if ENCODE_FORMAL_CHARGE and -1 not in FORMAL_CHARGES:
    FORMAL_CHARGES = sorted(set(FORMAL_CHARGES) | {-1, 0, 1})
CHIRALITY_TAGS = sorted(chirality_tags) if ENCODE_CHIRALITY else []
BOND_TYPES = sorted(bond_types)

print(f"Found {len(ELEMENTS)} unique elements: {ELEMENTS}")
print(f"Found {len(BOND_TYPES)} bond types: {BOND_TYPES}")
print(f"Valid molecules: {len(valid_indices)}/{len(smiles_list)}")

if len(failed_parsing) > 0:
    print(f"\n{len(failed_parsing)} molecules failed to parse:")
    for idx, smiles in failed_parsing[:5]:
        print(f"   Index {idx}: {smiles[:60]}...")
    if len(failed_parsing) > 5:
        print(f"   ... and {len(failed_parsing) - 5} more")

if ENCODE_FORMAL_CHARGE:
    print(f"Formal charges found: {FORMAL_CHARGES}")
if ENCODE_CHIRALITY:
    print(f"Chirality tags found: {len(CHIRALITY_TAGS)} types")


# CONVERSION FUNCTION: SMILES -> NetworkX Graph
def smiles_to_networkx_graph(smiles):
    """
    Convert SMILES to NetworkX graph with node and edge attributes.
    
    Node attributes:
        - element: atom symbol (str)
        - formal_charge: charge (int)
        - is_aromatic: aromaticity (bool)
        - chiral_tag: chirality (str)
    
    Edge attributes:
        - bond_type: 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'
    """
    mol, _ = parse_molecule(
        smiles,
        add_hs=ADD_EXPLICIT_HYDROGENS,
        keep_largest_fragment=HANDLE_MULTI_FRAGMENT
    )
    
    if mol is None:
        return None
    
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return None
    
    # Create NetworkX graph
    G = nx.Graph()
    
    # Add nodes with attributes
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        G.add_node(idx,
                   element=atom.GetSymbol(),
                   formal_charge=atom.GetFormalCharge() if ENCODE_FORMAL_CHARGE else 0,
                   is_aromatic=atom.GetIsAromatic() if ENCODE_AROMATICITY else False,
                   chiral_tag=str(atom.GetChiralTag()) if ENCODE_CHIRALITY else 'CHI_UNSPECIFIED')
    
    # Add edges with bond type attributes (NO SELF-LOOPS)
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type_str = str(bond.GetBondType())
        
        # GraphRNN-E needs discrete edge types
        G.add_edge(i, j, bond_type=bond_type_str)
    
    return G


# CONVERT TO NetworkX GRAPHS
print("\nConverting SMILES to NetworkX graphs...")
graphs = []
successful_indices = []
failed_indices = []
max_nodes_list = []

for idx in tqdm(valid_indices):
    s = original_smiles_map.get(idx, smiles_list[idx])
    
    try:
        G = smiles_to_networkx_graph(s)
        if G is not None and G.number_of_nodes() > 0:
            graphs.append(G)
            successful_indices.append(idx)
            max_nodes_list.append(G.number_of_nodes())
        else:
            failed_indices.append(idx)
    except Exception as e:
        failed_indices.append(idx)
        print(f"\nError at index {idx}: {e}")


# SUMMARY
print(f"\n{'='*60}")
print("CONVERSION SUMMARY")
print(f"{'='*60}")
print(f"Total molecules in CSV: {len(df)}")
print(f"Valid SMILES: {len(valid_indices)}")
print(f"Successfully converted: {len(successful_indices)}")
print(f"Failed conversions: {len(failed_indices)}")
print(f"Max atoms: {max(max_nodes_list)}")
print(f"Min atoms: {min(max_nodes_list)}")
print(f"Average atoms: {np.mean(max_nodes_list):.2f}")
print(f"\nElement types: {ELEMENTS}")
print(f"Bond types: {BOND_TYPES}")
if ENCODE_FORMAL_CHARGE:
    print(f"Formal charges: {FORMAL_CHARGES}")


# SAVE as NetworkX graph list (GraphRNN format)
output_path = "results/graphrnn/molecular_graphs.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "wb") as f:
    pickle.dump(graphs, f)  # Save as list of NetworkX graphs

print(f"\nSaved {len(graphs)} NetworkX graphs to {output_path}")


# SAVE METADATA
metadata_path = "results/graphrnn/graph_metadata.pkl"
with open(metadata_path, "wb") as f:
    pickle.dump({
        'elements': ELEMENTS,
        'bond_types': BOND_TYPES,
        'formal_charges': FORMAL_CHARGES if ENCODE_FORMAL_CHARGE else None,
        'chirality_tags': CHIRALITY_TAGS if ENCODE_CHIRALITY else None,
        'max_num_nodes': max(max_nodes_list),
        'num_graphs': len(graphs),
        'encoding_config': {
            'encode_formal_charge': ENCODE_FORMAL_CHARGE,
            'encode_chirality': ENCODE_CHIRALITY,
            'encode_aromaticity': ENCODE_AROMATICITY,
            'handle_multi_fragment': HANDLE_MULTI_FRAGMENT,
            'add_explicit_hydrogens': ADD_EXPLICIT_HYDROGENS,
        }
    }, f)

print(f"Saved metadata to {metadata_path}")


# SAVE MAPPING (graph index -> original CSV index + label)
mapping_df = pd.DataFrame({
    'graph_index': range(len(successful_indices)),
    'original_index': successful_indices,
    'smiles': [original_smiles_map.get(i, smiles_list[i]) for i in successful_indices],
    'label': [labels[i] for i in successful_indices]
})
mapping_path = "results/graphrnn/molecule_labels_mapping.csv"
mapping_df.to_csv(mapping_path, index=False)
print(f"Saved mapping to {mapping_path}")

# Count QAC vs non-QAC
qac_count = sum(1 for i in successful_indices if labels[i] == 1)
non_qac_count = sum(1 for i in successful_indices if labels[i] == 0)
print(f"\nLabel distribution:")
print(f"  QAC molecules (label=1): {qac_count}")
print(f"  Non-QAC molecules (label=0): {non_qac_count}")


# VALIDATION: Check NetworkX graph structure
print(f"\n{'='*60}")
print("NETWORKX GRAPH VALIDATION")
print(f"{'='*60}")

CHECK_COUNT = min(5, len(graphs))
for i in range(CHECK_COUNT):
    G = graphs[i]
    print(f"\nGraph {i}:")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    
    # Check node attributes
    sample_node = list(G.nodes())[0]
    print(f"  Sample node {sample_node} attributes: {G.nodes[sample_node]}")
    
    # Check edge attributes
    if G.number_of_edges() > 0:
        sample_edge = list(G.edges())[0]
        print(f"  Sample edge {sample_edge} attributes: {G.edges[sample_edge]}")


# COUNT N+ IONS
print(f"\n{'='*60}")
print("QAC VALIDATION - Counting N+ ions")
print(f"{'='*60}")

CHECK_COUNT = min(50, len(graphs))
n_plus_count = 0
n_count = 0

for i in range(CHECK_COUNT):
    G = graphs[i]
    for node in G.nodes():
        elem = G.nodes[node]['element']
        charge = G.nodes[node]['formal_charge']
        
        if elem == 'N':
            n_count += 1
            if charge == 1:
                n_plus_count += 1

print(f"Checked first {CHECK_COUNT} graphs:")
print(f"  Total nitrogen atoms (N): {n_count}")
print(f"  Charged nitrogens (N+): {n_plus_count}")
print(f"{'='*60}")