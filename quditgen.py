import numpy as np

class QuditGen:

    def __init__(self, d, n=1):
        
        self.d = d
        self.n = n # number of qudits
        
    def zero_matrix(self):

        zero = np.zeros((self.d**self.n, self.d**self.n), dtype=np.complex128)
        return zero

    def zpauli(self, exp=1):

        w = np.e ** (1j * 2/self.d * np.pi)

        w_lst = []
        for i in range(self.d):
            w_lst.append(w**i)
        
        return np.diag(np.array(w_lst)**exp)
    
    def hadamard(self, exp=1):

        mat = np.zeros((self.d, self.d), dtype=complex)

        for i in range(self.d):
            for j in range(self.d):
                mat[i][j] = np.exp(2j * np.pi * i * j / self.d) / np.sqrt(self.d)

        mat = np.linalg.matrix_power(mat, exp)
        
        return mat
        
    def k(self, d):
        
        return np.sqrt(d*(d+1)/2)

    def gen_string(self, coeff, gen_lst):

        tot_kron = 1
        for sgn, exp in gen_lst:
            tot_kron = np.kron(tot_kron, self.gen(sgn, exp))
        
        return coeff * tot_kron

    def gen_zstring(self, coeff: float, x: list[int]) -> np.ndarray:
        # Returns H = coeff * Z^{x[0]} x Z^{x[1]} x ... x Z^{x[N-1]} 
        # where x is the tensor product

        tot_kron = 1
        herm = True
        for exp in x:
            if not exp == self.d/2 and not exp == 0:
                herm = False

            tot_kron = np.kron(tot_kron, self.zpauli(exp))

        if herm:
            return coeff * tot_kron
        else:
            return coeff * (tot_kron + tot_kron.conj())

    def gen(self, sgn, exp):
        
        mat = (1j)**sgn * (self.zpauli(exp) + (-1)**(sgn)*self.zpauli(-exp))
        return mat 
