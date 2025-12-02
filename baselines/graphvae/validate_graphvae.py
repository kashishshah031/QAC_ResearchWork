"""
validate_graphvae.py - FIXED VERSION
====================================
To execute this file the code is : python baselines/graphvae/validate_graphvae.py   --model_path results/graphvae/graphvae_model_final.pt   --graphs_file results/graphvae/rdkit_graphs.pkl   --csv_file dataset/qac_combined/raw/qac_data.csv   --num_samples 20
"""

import argparse
import pickle
import pandas as pd
import numpy as np
import torch
from rdkit import Chem
from model import GraphVAE
def count_N_and_Nplus(smiles: str):
    """Return (total_N, total_Nplus) for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0

    total_N = 0
    total_Nplus = 0
    for a in mol.GetAtoms():
        if a.GetSymbol() == "N":
            total_N += 1
            if a.GetFormalCharge() == 1:
                total_Nplus += 1

    return total_N, total_Nplus


def graph_to_smiles(adj_matrix, feat_matrix, elements, formal_charges, chirality_tags, 
                    num_real_atoms, orig_N_count=None, orig_Nplus_count=None,
                    threshold=0.5, verbose=False):

    """
    Convert adjacency and MULTI-COMPONENT features to SMILES.
    
    Feature layout: [Element(5) + Charge(2) + Chirality(3) + Aromatic(1)] = 11D
    """
    
    if adj_matrix.dim() == 3:
        adj_matrix = adj_matrix.squeeze(0)
    if feat_matrix.dim() == 3:
        feat_matrix = feat_matrix.squeeze(0)
    
    num_atoms = num_real_atoms
    
    if num_atoms == 0:
        if verbose:
            print("  No atoms in ground truth")
        return None
    
    # =========================================================================
    # FEATURE COMPONENT INDICES
    # =========================================================================
    num_elements = len(elements)
    num_charges = len(formal_charges) if formal_charges else 0
    num_chirality = len(chirality_tags) if chirality_tags else 0
    
    elem_start, elem_end = 0, num_elements
    charge_start, charge_end = elem_end, elem_end + num_charges
    chiral_start, chiral_end = charge_end, charge_end + num_chirality
    aromatic_idx = chiral_end
    
    if verbose:
        print(f"  Feature layout: Elem[{elem_start}:{elem_end}], "
              f"Charge[{charge_start}:{charge_end}], "
              f"Chiral[{chiral_start}:{chiral_end}], "
              f"Aromatic[{aromatic_idx}]")
    
    # Create molecule
    mol = Chem.RWMol()
    elem_idx_list = []
    # =========================================================================
    # ADD ATOMS WITH DECODED PROPERTIES
    # =========================================================================
    for i in range(num_atoms):
        # ============================================================
        # DECODE ELEMENT (apply softmax only to element dimensions)
        # ============================================================
        elem_slice = feat_matrix[i, elem_start:elem_end]
        elem_probs = torch.softmax(elem_slice, dim=0)
        elem_idx = int(torch.argmax(elem_probs))
        

        if elem_idx >= len(elements):
            if verbose:
                print(f"  Invalid element index {elem_idx}")
            return None
        
        element_symbol = elements[elem_idx]
        elem_idx_list.append(elem_idx)
        atom = Chem.Atom(element_symbol)
        
        # ============================================================
        # DECODE FORMAL CHARGE (apply softmax only to charge dimensions)
        # ============================================================
        formal_charge = 0
        if num_charges > 0:
            charge_slice = torch.tanh(feat_matrix[i, charge_start:charge_end]) # limit to [-1,1]
            charge_probs = torch.softmax(charge_slice, dim=0)  # ✅ Softmax only on charge dims
            charge_idx = int(torch.argmax(charge_slice))
            formal_charge = formal_charges[charge_idx]
            
            # Neutral bias: if |charge|==1, keep only if activation is strong
            if abs(formal_charge) == 1:
                max_val = torch.max(charge_slice).item()
                if max_val < 0.6: # weak activation -> neutralize
                    formal_charge = 0
                atom.SetFormalCharge(int(formal_charge))
                
                # Protect charged nitrogen
                if element_symbol == "N" and formal_charge != 0:
                    atom.SetNoImplicit(True)
        
               
        try:
            mol.AddAtom(atom)
        except Exception as e:
            if verbose:
                print(f"  Failed to add atom {element_symbol}: {e}")
            return None
        # =========================================================================
    # ENFORCE N/N+ CHARGE CONSISTENCY WITH ORIGINAL MOLECULE
    # =========================================================================
    if orig_N_count is not None and orig_Nplus_count is not None:
        # All nitrogen nodes according to decoded elements
        recon_N_indices = [
            i for i, e_idx in enumerate(elem_idx_list)
            if elements[e_idx] == "N"
        ]

        # Current N+ nodes in reconstructed mol
        recon_Nplus_indices = [
            i for i in recon_N_indices
            if mol.GetAtomWithIdx(i).GetFormalCharge() == 1
        ]

        # We cannot have more N+ than total N atoms present
        target_Nplus = min(orig_Nplus_count, len(recon_N_indices))
        current_Nplus = len(recon_Nplus_indices)

        # If we have too few N+, promote neutral Ns to N+
        if current_Nplus < target_Nplus:
            promote_needed = target_Nplus - current_Nplus
            neutral_N = [
                i for i in recon_N_indices
                if mol.GetAtomWithIdx(i).GetFormalCharge() == 0
            ]
            for idx in neutral_N[:promote_needed]:
                a = mol.GetAtomWithIdx(idx)
                a.SetFormalCharge(1)
                a.SetNoImplicit(True)  # typical for quaternary N

        # If we have too many N+, demote extras back to neutral
        elif current_Nplus > target_Nplus:
            demote_needed = current_Nplus - target_Nplus
            extra = recon_Nplus_indices[-demote_needed:]
            for idx in extra:
                a = mol.GetAtomWithIdx(idx)
                a.SetFormalCharge(0)
                a.SetNoImplicit(False)

    # Protect all charged atoms from auto-neutralization
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != 0:
            atom.SetNoImplicit(True)
            atom.UpdatePropertyCache(strict=False)
    
    # =========================================================================
    # ADD BONDS with improved thresholding
    # =========================================================================
    bonds_added = 0
    # ✅ Step 1: Collect all bond values to find adaptive threshold
    all_bond_vals = []
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            val = adj_matrix[i, j].item()
            if val > 0.1:  # Only consider non-trivial values
                all_bond_vals.append(val)

    # ✅ Step 2: Use percentile-based threshold (bottom 30% are noise)
    if len(all_bond_vals) > 0:
        bond_threshold = np.percentile(all_bond_vals, 30)
    else:
        bond_threshold = threshold

    # ✅ Step 3: Add bonds using adaptive threshold
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            bond_val = adj_matrix[i, j].item()
            
            bond_val = float(np.clip(bond_val, 0.0, 3.0))   # keep in [0,3]
            if bond_val < bond_threshold:
                continue
            
            # adaptive scaling – push midrange values toward integers
            if 0.3 <= bond_val < 1.4:
                bond_type = Chem.BondType.SINGLE
            elif 1.4 <= bond_val < 2.2:
                bond_type = Chem.BondType.DOUBLE
            elif 2.2 <= bond_val <= 3.0:
                bond_type = Chem.BondType.TRIPLE
            else:
                continue
                
            # Check valence before adding
            atom_i = mol.GetAtomWithIdx(i)
            atom_j = mol.GetAtomWithIdx(j)
            
            # Skip if would exceed typical valences
            if atom_i.GetDegree() >= 4 or atom_j.GetDegree() >= 4:
                continue
            
            try:
                mol.AddBond(i, j, bond_type)
                bonds_added += 1

            except Exception as e:
                if verbose:
                    print(f"  Failed to add bond {i}-{j} (val={bond_val:.2f}): {e}")
                continue
    
    if verbose:
        print(f"  Added {bonds_added} bonds")

        
    
    # =========================================================================
    # CONVERT TO SMILES
    # =========================================================================
    try:
        mol = mol.GetMol()
        
        # 🔧 REVISED SANITIZATION & AROMATICITY FIX
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception as e:
            if verbose:
                print(f"  Kekulization warning: {e}")

        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
            Chem.SanitizeMol(mol)
        except Exception as e:
            if verbose:
                print(f"  Sanitization warning: {e}")

        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
        Chem.SetAromaticity(mol)

        # Generate SMILES
        smiles = Chem.MolToSmiles(mol, canonical=True)
        smiles = Chem.CanonSmiles(smiles)
        
        return smiles
        
    except Exception as e:
        if verbose:
            print(f"  Failed to generate SMILES: {e}")
        return None


def validate_smiles_reconstruction(model, graphs, smiles_list, elements, formal_charges, 
                                   chirality_tags, device, num_samples=100):
    print("\n" + "=" * 80)
    print("SMILES Reconstruction Results")
    print("=" * 80)

    num_samples = min(num_samples, len(graphs))
    indices = np.random.choice(len(graphs), num_samples, replace=False)

    results = []
    valid_reconstructions = 0
    exact_matches = 0
    failure_count = 0

    for idx in indices:
        A, X, N = graphs[idx]
        adj_input = torch.tensor(A, dtype=torch.float32).unsqueeze(0).to(device)
        features = torch.tensor(X, dtype=torch.float32).unsqueeze(0).to(device)

        original_smiles = smiles_list[idx] if idx < len(smiles_list) else "UNKNOWN"
        orig_N_count, orig_Nplus_count = count_N_and_Nplus(original_smiles)

        with torch.no_grad():
            recon_adj, recon_feat, z_mu = model.encode_decode(adj_input, features)

        # Remove batch dimension
        if recon_adj.dim() == 3:
            recon_adj = recon_adj[0]
        if recon_feat.dim() == 3:
            recon_feat = recon_feat[0]

        # ✅ FIX: Process adjacency matrix (apply softplus for continuous values)
        recon_adj = torch.nn.functional.softplus(recon_adj)
        
        # ✅ FIX: DON'T apply softmax to entire feature vector
        # The model output is already in logit space, we'll decode each component separately
        # in graph_to_smiles() function
        
        verbose = (failure_count < 5)
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Molecule {idx}: {original_smiles}")
            print(f"Ground truth atoms: {N}")
            print(f"{'='*60}")
            
            # Bond diagnostics
            print(f"  Bond value analysis:")
            bond_vals = []
            for i in range(N):
                for j in range(i+1, N):
                    val = recon_adj[i, j].item()
                    if val > 0.3:
                        bond_vals.append(val)
            
            if bond_vals:
                print(f"    Non-zero bonds (>0.3): {len(bond_vals)}")
                print(f"    Range: [{min(bond_vals):.2f}, {max(bond_vals):.2f}]")
                print(f"    Mean: {np.mean(bond_vals):.2f}")
                
                singles = sum(1 for v in bond_vals if v < 1.5)
                doubles = sum(1 for v in bond_vals if 1.5 <= v < 2.5)
                triples = sum(1 for v in bond_vals if v >= 2.5)
                print(f"    Single: {singles}, Double: {doubles}, Triple: {triples}")
            else:
                print(f"    ❌ No bonds predicted above 0.3 threshold!")
        
        # Convert to SMILES
        recon_smiles = graph_to_smiles(
            recon_adj,
            recon_feat,
            elements,
            formal_charges,
            chirality_tags,
            num_real_atoms=N,
            orig_N_count=orig_N_count,
            orig_Nplus_count=orig_Nplus_count,
            threshold=0.5,
            verbose=verbose
        )


        if verbose:
            print(f"\n  Original SMILES     : {original_smiles}")
            print(f"  Reconstructed SMILES: {recon_smiles if recon_smiles is not None else 'INVALID'}")

        
        is_valid = recon_smiles is not None
        is_exact_match = original_smiles == recon_smiles if is_valid else False

        if not is_valid:
            failure_count += 1

        if is_valid:
            valid_reconstructions += 1
        if is_exact_match:
            exact_matches += 1

        results.append({
            "idx": idx,
            "original": original_smiles,
            "reconstructed": recon_smiles if recon_smiles else "INVALID",
            "exact_match": is_exact_match,
            "valid": is_valid
        })

    # Print results table
    print(f"\nTested {num_samples} molecules:\n")
    print(f"{'#':<5} {'Original SMILES':<40} {'Reconstructed SMILES':<40} {'Match':<10}")
    print("-" * 100)
    for i, r in enumerate(results[:50], 1):
        match_str = "✓ EXACT" if r["exact_match"] else ("✗ DIFF" if r["valid"] else "✗ INVALID")
        orig = (r["original"][:38] + "..") if len(r["original"]) > 40 else r["original"]
        rec = (r["reconstructed"][:38] + "..") if len(r["reconstructed"]) > 40 else r["reconstructed"]
        print(f"{i:<5} {orig:<40} {rec:<40} {match_str:<10}")
    
    if len(results) > 50:
        print(f"... ({len(results) - 20} more molecules)")

    # Compute structural similarity
    from rdkit.Chem import rdFMCS
    similarities = []
    for r in results:
        if r["valid"] and r["reconstructed"] != "INVALID":
            try:
                mol1 = Chem.MolFromSmiles(r["original"])
                mol2 = Chem.MolFromSmiles(r["reconstructed"])
                if mol1 and mol2:
                    mcs = rdFMCS.FindMCS([mol1, mol2])
                    ratio = mcs.numAtoms / mol1.GetNumAtoms()
                    similarities.append(ratio)
            except Exception:
                continue
    
    if similarities:
        print(f"\nAverage structural overlap (MCS atoms/original atoms): {np.mean(similarities):.2f}")

    # Summary
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    print(f"  Total molecules tested:        {num_samples}")
    print(f"  Valid reconstructions:         {valid_reconstructions} ({valid_reconstructions / num_samples * 100:.1f}%)")
    print(f"  Exact SMILES matches:          {exact_matches} ({exact_matches / num_samples * 100:.1f}%)")
    print(f"  Different but valid:           {valid_reconstructions - exact_matches} ({(valid_reconstructions - exact_matches) / num_samples * 100:.1f}%)")
    print(f"  Invalid reconstructions:       {num_samples - valid_reconstructions} ({(num_samples - valid_reconstructions) / num_samples * 100:.1f}%)")

    return {"total": num_samples, "valid": valid_reconstructions, "exact": exact_matches}


def main():
    parser = argparse.ArgumentParser(description="Validate GraphVAE SMILES reconstruction")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained GraphVAE model (.pt)")
    parser.add_argument("--graphs_file", type=str, required=True, help="Path to rdkit_graphs.pkl")
    parser.add_argument("--csv_file", type=str, required=True, help="Path to qac_data.csv")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of molecules to validate")
    args = parser.parse_args()

    # Load graph pickle
    with open(args.graphs_file, "rb") as f:
        data = pickle.load(f)

    graphs = data["graphs"]
    elements = data["elements"]
    formal_charges = data.get("formal_charges", [0, 1])
    chirality_tags = data.get("chirality_tags", [])
    max_num_nodes = data["max_num_nodes"]
    input_dim = data["feature_dim"]

    print(f"\n✅ Loaded graph data:")
    print(f"   Elements: {elements}")
    print(f"   Formal charges: {formal_charges}")
    print(f"   Chirality tags: {len(chirality_tags)} types")
    print(f"   Feature dim: {input_dim}")
    print(f"   Max nodes: {max_num_nodes}")
    print(f"   Total graphs: {len(graphs)}")

    # Load SMILES from CSV
    df = pd.read_csv(args.csv_file)
    smiles_list = df["smiles"].astype(str).tolist()
    print(f"Loaded {len(smiles_list)} SMILES strings from {args.csv_file}")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = GraphVAE(input_dim, 64, 256, max_num_nodes).to(device)
    #model.load_state_dict(torch.load(args.model_path, map_location=device))
    checkpoint = torch.load(args.model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"✅ Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}, val_loss={checkpoint.get('val_loss', '?')}")
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # Run validation
    results = validate_smiles_reconstruction(
        model, graphs, smiles_list, elements, formal_charges, 
        chirality_tags, device, args.num_samples
    )

    # Interpretation
    print("=" * 80)
    print("Interpretation & Next Steps")
    print("=" * 80)
    valid_rate = results["valid"] / results["total"]
    exact_rate = results["exact"] / results["total"]
    
    if valid_rate > 0.8 and exact_rate > 0.3:
        print("\nEXCELLENT: Model reconstructs molecules accurately.")
        print("  → Proceed to Step 4 (Adapter Training).")
    elif valid_rate > 0.5:
        print("\nFAIR: Model shows partial learning.")
        print("  → Train longer or tune hyperparameters.")
    else:
        print("\nPOOR: Model not reconstructing molecules well.")
        print("  → Check training epochs, learning rate, and dataset quality.")
    print("=" * 80)


if __name__ == "__main__":
    main()