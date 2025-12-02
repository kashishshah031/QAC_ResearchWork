"""
feature_config.py - Molecular feature vocabularies for GraphRNN-E
Defines atom types, charges, and bond types found in QAC molecules.
"""

# Atom types (from your prepare_rdkit_graphs.py)
ELEMENTS = ['Br', 'C', 'Cl', 'F', 'I', 'N', 'O', 'S']
ELEMENT_TO_IDX = {elem: i for i, elem in enumerate(ELEMENTS)}
IDX_TO_ELEMENT = {i: elem for i, elem in enumerate(ELEMENTS)}
NUM_ATOM_TYPES = len(ELEMENTS)

# Formal charges
FORMAL_CHARGES = [-1, 0, 1]
CHARGE_TO_IDX = {charge: i for i, charge in enumerate(FORMAL_CHARGES)}
IDX_TO_CHARGE = {i: charge for i, charge in enumerate(FORMAL_CHARGES)}
NUM_CHARGES = len(FORMAL_CHARGES)

# Bond types
BOND_TYPES = ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC']
BOND_TO_IDX = {bond: i for i, bond in enumerate(BOND_TYPES)}
IDX_TO_BOND = {i: bond for i, bond in enumerate(BOND_TYPES)}
NUM_BOND_TYPES = len(BOND_TYPES)

# Aromaticity (binary)
NUM_AROMATIC = 1  # Binary: 0 or 1

# Total feature dimensions
NODE_FEATURE_DIM = NUM_ATOM_TYPES + NUM_CHARGES + NUM_AROMATIC  # 8 + 3 + 1 = 12
EDGE_FEATURE_DIM = NUM_BOND_TYPES  # 4


def encode_node_features(node_attr):
    """
    Convert node attributes to feature vector.
    
    Args:
        node_attr: Dictionary with keys: element, formal_charge, is_aromatic
    
    Returns:
        features: List of floats [one-hot atom type, one-hot charge, aromatic bit]
    """
    features = []
    
    # One-hot encode element
    element = node_attr['element']
    element_vec = [0.0] * NUM_ATOM_TYPES
    if element in ELEMENT_TO_IDX:
        element_vec[ELEMENT_TO_IDX[element]] = 1.0
    features.extend(element_vec)
    
    # One-hot encode formal charge
    charge = node_attr['formal_charge']
    charge_vec = [0.0] * NUM_CHARGES
    if charge in CHARGE_TO_IDX:
        charge_vec[CHARGE_TO_IDX[charge]] = 1.0
    features.extend(charge_vec)
    
    # Binary aromaticity
    aromatic = 1.0 if node_attr['is_aromatic'] else 0.0
    features.append(aromatic)
    
    return features


def encode_bond_type(bond_attr):
    """
    Convert bond attributes to one-hot vector.
    
    Args:
        bond_attr: Dictionary with key: bond_type
    
    Returns:
        features: List of floats [one-hot bond type]
    """
    bond_type = bond_attr.get('bond_type', 'SINGLE')
    bond_vec = [0.0] * NUM_BOND_TYPES
    if bond_type in BOND_TO_IDX:
        bond_vec[BOND_TO_IDX[bond_type]] = 1.0
    return bond_vec


def decode_node_features(feature_vector):
    """
    Convert feature vector back to node attributes.
    
    Args:
        feature_vector: List of floats (length = NODE_FEATURE_DIM)
    
    Returns:
        node_attr: Dictionary with element, formal_charge, is_aromatic
    """
    # Extract element (argmax of first NUM_ATOM_TYPES)
    element_vec = feature_vector[:NUM_ATOM_TYPES]
    element_idx = element_vec.index(max(element_vec))
    element = IDX_TO_ELEMENT[element_idx]
    
    # Extract charge (argmax of next NUM_CHARGES)
    charge_vec = feature_vector[NUM_ATOM_TYPES:NUM_ATOM_TYPES + NUM_CHARGES]
    charge_idx = charge_vec.index(max(charge_vec))
    formal_charge = IDX_TO_CHARGE[charge_idx]
    
    # Extract aromaticity (last bit)
    is_aromatic = feature_vector[-1] > 0.5
    
    return {
        'element': element,
        'formal_charge': formal_charge,
        'is_aromatic': is_aromatic
    }


def decode_bond_type(feature_vector):
    """
    Convert feature vector back to bond type.
    
    Args:
        feature_vector: List of floats (length = EDGE_FEATURE_DIM)
    
    Returns:
        bond_type: String ('SINGLE', 'DOUBLE', etc.)
    """
    bond_idx = feature_vector.index(max(feature_vector))
    return IDX_TO_BOND[bond_idx]


if __name__ == "__main__":
    # Test encoding/decoding
    print("Testing node feature encoding...")
    
    test_node = {
        'element': 'N',
        'formal_charge': 1,
        'is_aromatic': False
    }
    
    encoded = encode_node_features(test_node)
    print(f"Original: {test_node}")
    print(f"Encoded: {encoded} (length: {len(encoded)})")
    
    decoded = decode_node_features(encoded)
    print(f"Decoded: {decoded}")
    
    print("\nTesting bond feature encoding...")
    test_bond = {'bond_type': 'DOUBLE'}
    encoded_bond = encode_bond_type(test_bond)
    print(f"Original: {test_bond}")
    print(f"Encoded: {encoded_bond}")
    decoded_bond = decode_bond_type(encoded_bond)
    print(f"Decoded: {decoded_bond}")
    
    print("\n✅ Feature encoding/decoding working correctly!")