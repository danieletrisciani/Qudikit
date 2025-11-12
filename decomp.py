import numpy as np
from numpy import emath 

from utils import combinations as comb


def decompose(H, d):

    S, labels = use_gen_pauli(d=d)

    dim = H.shape[0]
    dim_basis = len(S[0])

    if(not round(emath.logn(dim_basis, dim), 5).is_integer()):
        raise Exception("Sorry, Hamiltonian dim not a power of {}".format(dim_basis)) 

    coeff_array = []
    tensor_labels = []
    tensors = []
    pauli_num = int(emath.logn(dim_basis, dim))

    pauli_combs = comb(S, pauli_num)
    str_combs = comb(labels, pauli_num)

    for pauli_comb, str_comb in zip(pauli_combs, str_combs):

        label = [str_comb[0]]
        
        for str in str_comb[1:]: label.append(str)

        tot_kron = 1
        for pauli in pauli_comb: tot_kron = np.kron(tot_kron, pauli)
        div = np.linalg.norm(tot_kron)

        a_ij = 1/(div**2) * (np.dot(tot_kron.conj().T, H)).trace()

        if np.round(a_ij, 5) == 0.0: continue
        
        coeff_array.append(a_ij.real)
        tensor_labels.append(label)
        tensors.append(a_ij * tot_kron)

    # Check if the decomposition worked fine
    ham_decomp = np.sum(tensors, axis=0)
    success = all(np.isclose(np.diag(ham_decomp), np.diag(H)))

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
    
    if d%2 == 0:
        limit = d//2
    else:
        limit = d//2 + 1

    lst = [np.eye(d)]
    labels = ["I"]

    lst += [z**j + (z**j).conj() for j in range(1,limit)]
    labels += [(0,j) for j in range(1,limit)]

    lst += [1j*(z**j - (z**j).conj()) for j in range(1,limit)]
    labels += [(1,j) for j in range(1,limit)]

    if d%2 == 0:
        lst.append(z**(d//2))
        labels.append(f"Z{d//2}")

    return lst, labels

def print_pretty_format(coeffs, tensor_labels):

    for coeff, label in zip(coeffs, tensor_labels):
        
        print(f"{label} * {np.round(coeff, 10)}")
