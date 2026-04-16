from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.linalg import expm

import utils as ut

np.set_printoptions(threshold=np.inf)
np.set_printoptions(linewidth=np.nan)

class QuditGate():

    # This gives priority on __rmatmul__ over numpy
    __array_priority__ = 1

    def __init__(self, d: int = 2, n: int = 1, opt: bool = False):

        self.d = d # number of dimensions
        self.n = n # number of qudits
        self.name = "" # name of the gate
        self.opt = opt # If to optimize the gates when in sequenc

    def id(self):
        return Id(self.d, self.n)

    def z(self, exp=1, t=0):
        return Z(self.d, exp=exp)

    def h(self, exp=1, t=0):
        return H(self.d, exp=exp)
    
    def exp(self, t, coeff, exp):
        return EXP(self.d, self.n, t=t, coeff=coeff, exp=exp)
    
    def rz(self, t, sub, coeff):
        return Rz(self.d, self.n, t, sub=sub, coeff=coeff)
    
    def cx(self, t=1, c=0, exp=1):
        return CX(self.d, self.n, t=t, c=c, exp=exp)
    
    def matrix(self):
        # Method to be overridden by subclasses
        # Returns the numpy matrix representation of the gate
        return np.identity(self.d**self.n, dtype=complex)
    
    def __str__(self):
        # Method to be overridden by subclasses
        pass
    
    def is_identity(self):
        # Method to be overridden by subclasses
        return True
        
    def __rmatmul__(self, other):
        
        if isinstance(other, np.ndarray):
            return other @ self.matrix()

    def commute(self, other):
        
        if self.name == other.name:
            return True

        return False
    
class Id(QuditGate):
    
    def __init__(self, *args):
        
        super().__init__(*args)
        self.name = "ID"

    def matrix(self):
        return np.eye(self.d**self.n, dtype=complex)
    
    def __str__(self):
        return self.name + f"[{self.n}]"

class Z(QuditGate):
    
    def __init__(self, *args, exp=1):
        
        self.exp = exp
        super().__init__(*args)
        self.name = "Z"
        
    def matrix(self):
        
        coeff_list = [np.exp(1j * 2 * np.pi * k / self.d ) for k in range(self.d)]
        
        z = np.diag(coeff_list)**self.exp
        
        return z

    def is_identity(self):
        return False

class H(QuditGate):
    
    def __init__(self, *args, exp=1):
        
        self.exp = exp
        super().__init__(*args)
        self.name = "H"
        
    def matrix(self):
        
        mat = np.zeros((self.d, self.d), dtype=complex)

        for i in range(self.d):
            for j in range(self.d):
                mat[i][j] = np.exp(2j * np.pi * i * j / self.d) / np.sqrt(self.d)
        
        mat = np.linalg.matrix_power(mat, self.exp)

        return mat

    def is_identity(self):
        return False

class EXP(QuditGate):
    
    def __init__(self, *args, t=0, coeff=np.pi/2, exp=1):
        
        super().__init__(*args)

        self.coeff = coeff
        self.exp = exp
        self.t = t
        self.name = "EXP"

        self.exp = self.exp % self.d
        if self.exp > self.d//2:
            self.exp = self.d - self.exp
    
    def matrix(self):

        mat = np.identity(self.d, dtype=complex)
        z = self.coeff * Z(self.d, exp=self.exp).matrix()
        anc = -1j/2 * (z + z.conj())
        anc = np.array(anc, dtype=np.complex128)  
        mat = expm(anc)

        mat = ut.enlarge(mat, self.t, self.n, self.d)
        
        return mat
    
    def is_identity(self):
        
        coeff = self.coeff / (2 * np.pi)
        if abs(coeff) < 1e-9:
            return True
        return False

    def __str__(self):

        closed = sp.nsimplify(self.coeff, [sp.pi])
        coeff = self.coeff.real if self.coeff.imag == 0 else self.coeff
        return f"{self.name} Z^{self.exp}({coeff:.5g}) [t={self.t}]"
    
class Rz(QuditGate):
    
    def __init__(self, *args, t, sub, coeff):
        
        self.t = t
        self.sub = sub
        self.coeff = coeff
        super().__init__(*args)
        self.name = "Rz"
    
    def matrix(self, coeff):

        mat = np.identity(self.d, dtype=complex)
        mat[self.sub[0]][self.sub[0]] *= np.exp(-1j/2 * self.coeff)
        mat[self.sub[1]][self.sub[1]] *= np.exp(1j/2 * self.coeff)

        mat = ut.enlarge(mat, self.t, self.n, self.d)
        
        return mat
    
    def is_identity(self):
        
        if(self.t == 0): return True
        return False
    
    def __str__(self):
        return self.name + f"[{self.t}, ({self.sub})]"

class CX(QuditGate):
    
    def __init__(self, *args, t=1, c=0, exp=1):

        super().__init__(*args)

        self.exp = exp
        self.c = c
        self.t = t
        self.name = "CX"
        
    def matrix(self):

        def to_dnary_list(n):
            # Convert from decimal to d-nary as a list of integers
            digits = []
            temp_n = n
            for _ in range(self.n):
                digits.append(temp_n % self.d)
                temp_n //= self.d
            # Reverse to match standard significance (left to right)
            return digits[::-1] 

        # Initialize the diagonal of the CZ gate
        cz_diag = np.zeros(self.d**self.n, dtype=complex)

        for i in range(self.d**self.n):
            state_vec = to_dnary_list(i)
            # Use integer values directly from the list
            control_val = state_vec[self.c]
            target_val = state_vec[self.t]
            
            # Calculate phase: exp(2πi * c * t / d)
            cz_diag[i] = np.exp(2 * 1j * np.pi * control_val * target_val / self.d)
                
        # Apply exponentiation if needed
        cz_diag = cz_diag ** self.exp
        
        # Change basis to get CX (SUM gate)
        h_3 = self.h(exp=3).matrix()
        h_3_full = ut.enlarge(h_3, self.t, self.n, self.d)
        
        # CX = H_target @ CZ @ H_target_dagger
        cx = h_3_full @ np.diag(cz_diag) @ h_3_full.conj().T

        return cx
    
    def conj(self):
        
        return self.cx(self.t, c = self.c, exp = self.d-self.exp)
    
    def is_identity(self):
        
        if((self.exp % self.d) == 0): return True
        return False

    def __str__(self):
        
        num = Fraction(self.exp).limit_denominator().numerator
        den = Fraction(self.exp).limit_denominator().denominator
        
        if den == 1:
            return self.name + f"^{num} [c={self.c}, t={self.t}]"
        else:
            return self.name + f"^{num}/{den} [c={self.c}, t={self.t}]"

    def __eq__(self, other):

        if not isinstance(other, CX): return False
        
        return (self.c == other.c) and (self.t == other.t) 

    def __add__(self, other):
        # Operator addition for CX gates with the same control and target
        # Used in the optimization of the CX gates in the circuit
        
        if not isinstance(other, CX):
            return False
        
        new_exp = (self.exp + other.exp) % self.d
        return CX(self.d, self.n, t=self.t, c=self.c, exp=new_exp)
