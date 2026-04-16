import itertools
import numpy as np

from utils import combinations as comb


def decompose(H, d):

    dim = H.shape[0]

    pauli_num = np.log(dim) / np.log(d)
    if not np.isclose(pauli_num, round(pauli_num)):
        raise Exception(f"Sorry, Hamiltonian { dim } not a power of {d}")
    pauli_num = int(round(pauli_num))

    S, labels = use_gen_pauli(d=d)

    coeff_array = []
    tensor_labels = []
    tensors = []

    pauli_combs = comb(S, pauli_num)
    str_combs = comb(labels, pauli_num)

    for pauli_comb, str_comb in zip(pauli_combs, str_combs):

        label = [str_comb[0]]
        
        for str in str_comb[1:]:
            label.append(str)

        tot_kron = 1
        for pauli in pauli_comb:
            tot_kron = np.kron(tot_kron, pauli)
        div = np.linalg.norm(tot_kron)

        a_ij = 1/(div**2) * (np.dot(tot_kron.conj().T, H)).trace()

        if np.round(a_ij, 5) == 0.0:
            continue
        
        coeff_array.append(a_ij.real)
        tensor_labels.append(label)
        tensors.append(a_ij * tot_kron)

    # Check if the decomposition worked fine
    ham_decomp = np.sum(tensors, axis=0)
    success = all(np.isclose(np.diag(ham_decomp), np.diag(H)))

    return coeff_array, tensor_labels, tensors, success

# Decomposition for only qudit diagonal unitaries
def decompose(H, d):

    h_diag = np.diag(H)
    dim = len(h_diag)

    pauli_num = np.log(dim) / np.log(d)
    if not np.isclose(pauli_num, round(pauli_num)):
        raise Exception(f"Sorry, Hamiltonian { dim } not a power of {d}")
    pauli_num = int(round(pauli_num))

    # Get single-site diagonal basis
    S, labels = use_gen_pauli(d=d)

    coeff_array = []
    tensor_labels = []
    tensors = []

    for basis_indices in itertools.product(range(len(S)), repeat=pauli_num):
        
        diag_prod = np.ones(1)
        label = []

        for idx in basis_indices:
            diag_prod = np.kron(diag_prod, np.diag(S[idx]))
            label.append(labels[idx])

        norm_sq = np.sum(diag_prod**2)
        if norm_sq == 0:
            continue

        a_ij = 1/norm_sq * np.dot(diag_prod.conj().T, h_diag)
        
        if np.abs(a_ij) < 1e-10:
            continue
        
        coeff_array.append(a_ij.real)
        tensor_labels.append(label)
        tensors.append(a_ij * np.diag(diag_prod))
        
    ham_decomp = np.sum(tensors, axis=0)
    success = np.allclose(np.diag(ham_decomp), h_diag)
    
    return coeff_array, tensor_labels, tensors, success

def use_gen_pauli(d):
    # It only uses diagonal generalized Pauli operators

    def get_gpo(d):

        w = np.e ** (1j * 2/d * np.pi)

        w_lst = []
        for i in range(d):
            w_lst.append(w**i)

        return np.diag(w_lst) 

    z = get_gpo(d)
    
    if d % 2 == 0:
        limit = d//2
    else:
        limit = d//2 + 1

    # Definitions of the generators
    lst = [np.eye(d)]
    lst += [z**j + (z**j).conj() for j in range(1,limit)]
    lst += [1j*(z**j - (z**j).conj()) for j in range(1,limit)]

    # Gell-Mann matrices qutrit definitions
    # lst += [np.diag([1,-1,0])]
    # lst += [1/np.sqrt(3) * np.diag([1, 1, -2])]

    # Labels of the generators 
    labels = [(0,0)]
    labels += [(0,j) for j in range(1,limit)]
    labels += [(1,j) for j in range(1,limit)]

    if d % 2 == 0:
        lst += [z**(d//2)]
        labels += [(0,d//2)]

    return lst, labels

def print_pretty_format(coeffs, tensor_labels):

    for coeff, label in zip(coeffs, tensor_labels):
        
        print(f"{label} * {np.round(coeff, 10)}")
