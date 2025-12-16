from fractions import Fraction
import logging as log
from sys import exception
from warnings import simplefilter
from scipy.linalg import expm, logm
import numpy as np
from sympy import expand, symbols
from sympy.core.mul import expand_2arg
from sympy.physics.quantum import TensorProduct
import math

from decomp import decompose
from gates import QuditGate


class Qudikit:
    
    def __init__(self, matrix, d, check=True, opt=True):
        
        self.matrix = matrix
        self.decomp = None
        # Boolean flag, if true the circuit is optimized
        self.opt = opt
        
        # Check if matrix is diagonal
        if not np.allclose(matrix, np.diag(np.diag(matrix))):
            raise ValueError("Input matrix must be diagonal.")
        
        # Validate that d is a prime number
        # if d < 2 or (d > 2 and d % 2 == 0):
        #     raise ValueError("d must be prime")
        # limit = int(d**0.5) + 1
        # for p in range(3, limit, 2):
        #     if d % p == 0:
        #         raise ValueError("d must be prime")

        # number of dimensions
        self.d = d 
        # count of CX gates
        self.cx_count = 0
        self.opt_cx_count = 0
        # number of qudits
        self.n = int( np.log(matrix.shape[0]) / np.log(d) ) 
        # Class for qudit gates
        self.gates = QuditGate(self.d, self.n) 
        # Array of gates in the simplified circuit
        self.circuit = self.to_circuit()

        if check and not self.check():
            print("CIRCUITS DO NOT MATCH!")
        

    def to_circuit(self):

        # Get the list of generators strings
        coeff_array, gen_full, _, _ = decompose(self.matrix, self.d)
        
        # Get the list of GPauli strings
        z = [] # symbols for sympy
        for k in range(0, self.d):
            z.append(symbols(f'Z^{k}', commutative=False))

        expr = 0
        for coeff, gen_lst in zip(coeff_array, gen_full):
            gen_lst = [x for x in gen_lst if not isinstance(x, str)]

            expr_part = 1
            for sgn, exp in gen_lst:

                gen = (1j)**sgn * (z[exp] + (-1)**(sgn)*z[-exp])
                if exp == self.d//2 and self.d % 2 == 0:
                    gen = z[exp]
                expr_part = TensorProduct(expr_part, gen)
            expr += coeff * expr_part

        # Pauli string extracted (redundant)
        simplified = expand(expr, tensorproduct=True)

        # Extract coefficients and exponents of the Pauli strings
        pauli_str = self.to_gpstr(simplified)
        
        # Order the GPauli strings
        pauli_str = PauliStr.order(pauli_str)

        # Decompose into elementary gates
        circuit = []
        for pauli in pauli_str:
            circuit += pauli.decompose()
        
        # Count the CX gates
        self.cx_count = sum([gate.name == "CX" for gate in circuit])

        # Optimize it, combine consecutive same gates
        if self.opt:
            circuit = self.optimize(circuit)
        
        # Count the CX gates
        for gate in circuit:
            if gate.name == "CX":
                self.opt_cx_count += 1
        
        # Count the CX gates after optimization
        self.opt_cx_count = sum([gate.name == "CX" for gate in circuit])

        return circuit
    
    def to_gpstr(self, simplified):

        pauli_str = []

        simpl_lt = None
        # Apparently for just one gPauli string simplified.args
        # does not behave as expected
        only_one = str(simplified).count(" ") > 0
        if only_one:
            simpl_lt = simplified.args
        else:
            simpl_lt = [simplified]

        for term in simpl_lt:
            coeff, rest = term.as_coeff_Mul(rational=False)
        
            # Avoid very small coefficients
            if abs(coeff) < 1e-10:
                continue

            rest = str(rest)
            if rest[:2] == "I*":
                coeff = 1j * float(coeff)
                rest = rest[2:]

            gp_exp = []
            for c in str(rest)[2:]:
                if c.isdigit():
                    gp_exp.append( int(c) )
                
            # The cycle removes the redundant gpauli strings
            # i.e. the comp. conj. of each other
            redundant = False
            for x in range(1, len(gp_exp)+1):

                if gp_exp[-x] > self.d / 2:
                    redundant = True
                    break
                elif gp_exp[-x] < self.d / 2:
                    break
                elif gp_exp[-x] == self.d / 2: # Only for d even

                    # Case for gPauli string hermitian
                    if x == len(gp_exp):
                        redundant = False
                        coeff /= 2
                    else:
                        continue

            if not redundant:
        
                pauli_str.append( PauliStr(self.gates, coeff=coeff, exps=gp_exp) )

        return pauli_str
    
    def optimize(self, circuit):
        
        opt_circuit = []
        for g1, gate1 in enumerate(circuit):
                
            new_gate = gate1
            for g2, gate2 in enumerate(circuit[g1+1:]):
                
                if gate1 == gate2:
                    
                    new_gate = new_gate + gate2
                    circuit.pop(g2+g1+1)
                    continue
                
                if not gate1.commute(gate2):
                    break

            opt_circuit.append(new_gate)
          
        # Remove the identity gates
        opt_circuit = [gate for gate in opt_circuit if not gate.is_identity()]

        return opt_circuit
    
    def check(self):
        
        # Exponential of the input matrix
        self.matrix = self.matrix
        matrix = expm(-1j/2 * self.matrix)
        
        # Matrix generated by the simplified circuit
        gen_mat = np.eye(self.d**self.n, dtype=complex)
        
        for gate in self.circuit:
            # print(gate)
            gen_mat @= gate
        
        decomp = 2j * logm(gen_mat) * 1 
            
        # print("Original before exp:", np.diag(np.round(self.matrix, 8)))
        # print("Decomposed before exp:", np.diag(np.round(decomp, 8)))
        # print("Original:", np.diag(np.round(matrix, 8)))
        # print("Decomposed:", np.diag(np.round(gen_mat, 8)))

        # Exact comparison
        if np.allclose(matrix, gen_mat, atol=1e-8, rtol=1e-5):
            return True
        else:
            return False

    def to_latex(self):
        
        latex = [r"\newcommand{\cxg}[1]{\gate[style={minimum height=0.5cm}]{\scriptstyle \text{X}^{#1}} }"]

        latex += ["\\begin{quantikz}"]
        latex += [""] * self.n
        
        for gate in self.circuit:
            for i in range(self.n):
                
                if gate.name == "CX":
                    if i == gate.c:
                        latex[gate.c + 2] += f"& \\ctrl{{{gate.t - gate.c}}} "
                    elif i == gate.t:
                        latex[gate.t + 2] += f"& \\cxg{{{int(gate.exp)}}} "
                    else:
                        latex[i+2] += "& "
                    continue
                
                if gate.name == "EXP" and i == gate.t:
                    latex[gate.t + 2] += f"& \\gate[style={{fill=mycolor_3}}]{{Z^{gate.exp} + Z^{gate.d - gate.exp}}} " 
                    continue
                
                latex[i+2] += "& "
        
        for i in range(self.n):
            if i == self.n - 1:
                latex[i+2] += "& "
            else:
                latex[i+2] += "& \\\\"

        latex += ["\\end{quantikz}"]

        return "\n".join(latex) 

    def __str__(self):
        
        circ_str = ""
        for gate in self.circuit:
            circ_str += str(gate) + "\n"

        return circ_str
    
class PauliStr:
    
    def __init__(self, gates, coeff, exps):
        
        self.gates = gates
        self.coeff = float(coeff) # Complex coeff multiplying the gPauli string
        self.d = gates.d # Number of dimension
        self.exps = exps # The exponents of every Z in the string
        self.circuit = []
        
        # Exponential that identify the single qudit rotation
        self.target_exp = 0
        # print("EXPS: ", self.exps)
        # exit()

        log.info(f"Pauli string found: {self.__str__()}") 

        # Exponents of the CX gates and rotation target
        self.ratios, self.up_ratios, self.target = self.calc_exps()

    def calc_exps(self):

        # Exponents of the CX gates whose target is the rotation target
        ratios = [0]*len(self.exps)
        # Exponents of the CX gates whose control is the rotation target
        up_ratios = [0]*len(self.exps) # Array of zeros if d prime

        # By default the single qudit rotation is the last qudit
        target = -1

        # Look for the rotation target that require less CXs
        for n in range(len(self.exps)):

            tar_ok = True
            temp_target = -(n+1)
            gcd = math.gcd(self.exps[temp_target], self.d)
            cx_exps = self.exps.copy()
            cx_exps.pop(temp_target)

            for exp in cx_exps:

                if not exp % gcd == 0:
                   tar_ok = False

            if tar_ok:
                target = temp_target
                break

        den = self.exps[target]
        # Looks for the right CX exponents
        for i in range(len(self.exps)):

            # Skip the exponent of the rotation target
            if i == len(self.exps) + target:
                continue

            num = self.exps[i]

            t2 = 0
            is_float = True
            while is_float:
                if not num//den == num/den:

                    try:
                        den = t2 * num + den
                        if t2 == self.d:
                            exit()
                        den = pow(den, -1, self.d)
                        is_float = False
                    except Exception:
                        t2 += 1
                else:
                    den = 1 / den
                    is_float = False
                    # print("divisible", num, den)

            ratios[i] = (num * den % self.d)
            up_ratios[i] = self.d - t2

        # Delete the CX exps corresponding to the rotations target
        ratios = np.delete(ratios, target)
        up_ratios = np.delete(up_ratios, target)
        target = len(self.exps) + target

        # The exponent for the single qudit gate
        next_exp = (target + 1) % 2
        if up_ratios[0] % self.d == 0:
            self.target_exp = self.exps[target]
        else:
            self.target_exp = self.exps[next_exp] / (self.d - ratios[0])
            if not int(self.target_exp) == self.target_exp:
                self.target_exp = self.exps[next_exp] * pow(int(ratios[0]), -1, self.d)

        log.info(f"single qubit exp: {self.target_exp}") 

        return ratios, up_ratios, target

    def decompose(self):
        
        # Append the single qubit EXP gate on the target qudit
        exp_gate = self.gates.exp(t=self.target, coeff=self.coeff, exp=self.target_exp)
        self.circuit.append(exp_gate)
        
        # Calculate and Add the CX gates before and after the EXP gate
        for i in range(len(self.ratios)):
            add = 0
            if i >= self.target:
                add += 1 

            # Append at the beginning of the circuit
            cx = self.gates.cx(t=self.target, c=i+add, exp=self.ratios[i])
            self.circuit.insert(0, cx.conj())
            
            cx_up = None
            if not self.up_ratios[i] % self.d == 0:
                cx_up = self.gates.cx(t=i+add, c=self.target, exp=self.up_ratios[i])
                self.circuit.insert(0, cx_up.conj())
            
            # Append at the end of the circuit
            self.circuit.append(cx)
            if cx_up:
                self.circuit.append(cx_up)

        return self.circuit
    
    def __sub__(self, other):
        
        sum_ratio = sum(self.ratios + other.ratios) % self.d
        return sum_ratio

    def __str__(self):

        pauli_str = ""
        for exp in self.exps:
            pauli_str += f" Z^{exp}"

        return f"{np.round(self.coeff,3)}" + pauli_str

    @staticmethod
    def order(gp_lst):
        """
        Orders the GPauli strings to reduce the number of CX gates in the circuit.
        """
        
        ordered_lst = [gp_lst[0]]
        
        for i1 in range(len(gp_lst)-1):
            next_i = 0
            diff = float('inf')
            for i2 in range(i1+1, len(gp_lst)):
                
                if diff > (gp_lst[i1] - gp_lst[i2]):
                    next_i = i2
                    diff = gp_lst[i1] - gp_lst[i2]

            ordered_lst.append(gp_lst[next_i])
            gp_lst[i1+1], gp_lst[next_i] = gp_lst[next_i], gp_lst[i1+1]
            
        # print("Ordered GPauli list: ")
        # for lst in ordered_lst:
        #     print(f"Coeff: {lst.coeff:.3f}, Exps: {lst.exps}")
            
        return ordered_lst
