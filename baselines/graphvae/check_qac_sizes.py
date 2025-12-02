"""
check_qac_sizes.py - Analyze graph sizes for QAC vs non-QAC molecules
"""

import pickle
import pandas as pd
import numpy as np

# Load the NetworkX graphs
with open("results/graphrnn/molecular_graphs.pkl", "rb") as f:
    graphs = pickle.load(f)

# Load the mapping (has labels)
mapping_df = pd.read_csv("results/graphrnn/molecule_labels_mapping.csv")

print("="*60)
print("QAC vs NON-QAC MOLECULE SIZE ANALYSIS")
print("="*60)

# Extract number of nodes for each graph
num_nodes_list = []
for i, G in enumerate(graphs):
    num_nodes_list.append(G.number_of_nodes())

# Add to dataframe
mapping_df['num_atoms'] = num_nodes_list

# Separate QAC and non-QAC
qac_molecules = mapping_df[mapping_df['label'] == 1]
non_qac_molecules = mapping_df[mapping_df['label'] == 0]

# Statistics
print(f"\n{'OVERALL STATISTICS':^60}")
print("-"*60)
print(f"Total molecules: {len(mapping_df)}")
print(f"QAC molecules (label=1): {len(qac_molecules)}")
print(f"Non-QAC molecules (label=0): {len(non_qac_molecules)}")

print(f"\n{'QAC MOLECULES (label=1)':^60}")
print("-"*60)
print(f"Count: {len(qac_molecules)}")
print(f"Average atoms: {qac_molecules['num_atoms'].mean():.2f}")
print(f"Median atoms: {qac_molecules['num_atoms'].median():.0f}")
print(f"Min atoms: {qac_molecules['num_atoms'].min()}")
print(f"Max atoms: {qac_molecules['num_atoms'].max()}")
print(f"Std deviation: {qac_molecules['num_atoms'].std():.2f}")

print(f"\n{'NON-QAC MOLECULES (label=0)':^60}")
print("-"*60)
print(f"Count: {len(non_qac_molecules)}")
print(f"Average atoms: {non_qac_molecules['num_atoms'].mean():.2f}")
print(f"Median atoms: {non_qac_molecules['num_atoms'].median():.0f}")
print(f"Min atoms: {non_qac_molecules['num_atoms'].min()}")
print(f"Max atoms: {non_qac_molecules['num_atoms'].max()}")
print(f"Std deviation: {non_qac_molecules['num_atoms'].std():.2f}")

# Size distribution
print(f"\n{'SIZE DISTRIBUTION':^60}")
print("-"*60)

size_bins = [0, 10, 20, 30, 40, 50, 60, 70, 100]
bin_labels = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70+']

qac_distribution = pd.cut(qac_molecules['num_atoms'], bins=size_bins, labels=bin_labels, include_lowest=True).value_counts().sort_index()
non_qac_distribution = pd.cut(non_qac_molecules['num_atoms'], bins=size_bins, labels=bin_labels, include_lowest=True).value_counts().sort_index()

print(f"\n{'Atom Range':<15} {'QAC Count':<15} {'Non-QAC Count':<15}")
print("-"*45)
for bin_label in bin_labels:
    qac_count = qac_distribution.get(bin_label, 0)
    non_qac_count = non_qac_distribution.get(bin_label, 0)
    print(f"{bin_label:<15} {qac_count:<15} {non_qac_count:<15}")

# Large molecules (>50 atoms)
large_qac = len(qac_molecules[qac_molecules['num_atoms'] > 50])
large_non_qac = len(non_qac_molecules[non_qac_molecules['num_atoms'] > 50])

print(f"\n{'LARGE MOLECULES (>50 atoms)':^60}")
print("-"*60)
print(f"QAC molecules >50 atoms: {large_qac} ({large_qac/len(qac_molecules)*100:.1f}%)")
print(f"Non-QAC molecules >50 atoms: {large_non_qac} ({large_non_qac/len(non_qac_molecules)*100:.1f}%)")

# Show some examples of large QACs
print(f"\n{'EXAMPLES OF LARGE QAC MOLECULES':^60}")
print("-"*60)
large_qacs = qac_molecules[qac_molecules['num_atoms'] > 50].sort_values('num_atoms', ascending=False).head(5)
for idx, row in large_qacs.iterrows():
    print(f"Graph {row['graph_index']}: {row['num_atoms']} atoms")
    print(f"  SMILES: {row['smiles'][:80]}...")
    print()

print("="*60)

# Save updated mapping with atom counts
mapping_df.to_csv("results/graphrnn/molecule_labels_mapping_with_sizes.csv", index=False)
print(f"\nSaved extended mapping to: results/graphrnn/molecule_labels_mapping_with_sizes.csv")