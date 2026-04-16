import math
import numpy as np
import logging as log

from gates import QuditGate


class PauliStr:
    
    def __init__(self, gates: QuditGate, coeff: float, exps: list[int]):
        
        self.gates = gates
        # if isinstance(coeff, complex):
        #     print("complex", coeff)
        #     coeff = coeff*1j * 2
        #     coeff = coeff.real
        self.coeff = complex(coeff) # Complex coeff multiplying the gPauli string
        # self.coeff = float(coeff) # Complex coeff multiplying the gPauli string
        self.d = gates.d # Number of dimension
        self.exps = exps # The exponents of every Z in the string
        # self.exps.reverse()
        self.circuit = []
        
        # Exponential that identify the single qudit rotation
        self.target_exp = 0
        # print("EXPS: ", self.exps)
        # exit()

        log.info(f"Pauli string found: {self}") 

        # Exponents of the CX gates and rotation target
        self.ratios, self.up_ratios, self.target = self.calc_exps()

        not_zeros = len([x for x in self.exps if x != 0])
        # if not_zeros == 1:
        #     self.coeff = self.coeff / 2

    def calc_exps(self):

        # Exponents of the CX gates whose target is the rotation target
        ratios = [0]*len(self.exps)
        # Exponents of the CX gates whose control is the rotation target
        up_ratios = [0]*len(self.exps) # Array of zeros if d prime

        # By default the single qudit rotation is the last qudit
        target = len(self.exps) - 1

        # Look for the rotation target that require less CXs
        # Only for d non prime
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

        # Looks for the right CX exponents
        for i in range(len(self.exps)):

            den = self.exps[target]

            # Skip the exponent of the rotation target
            if i == len(self.exps) + target:
                continue

            num = self.exps[i]

            t2 = 0
            is_float = True
            while is_float:
                try:
                    den = t2 * num + den
                    if t2 == self.d:
                        exit()
                    den = pow(den, -1, self.d)
                    is_float = False
                except Exception:
                    t2 += 1
                # else:
                #     den = 1 / den
                #     is_float = False
                #     # print("divisible", num, den)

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
            # Only for d non prime
            self.target_exp = self.exps[next_exp] / (self.d - ratios[0])
            if not int(self.target_exp) == self.target_exp:
                self.target_exp = self.exps[next_exp] * pow(int(ratios[0]), -1, self.d)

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
            # print(cx)
            # exit()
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
        
        sum_ratio = sum((self.d - self.ratios) % self.d + other.ratios) % self.d
        return sum_ratio

    def __str__(self):

        pauli_str = " "
        for i, exp in enumerate(self.exps):
            pauli_str += f"Z^{exp}"
            if not i == len(self.exps)-1:
                pauli_str += "\u2297"

        return f"{self.coeff:.5g}" + pauli_str

    def __len__(self):

        not_zeros = sum( not x == 0 for x in self.exps )
        return not_zeros

    @staticmethod
    def optimize(pauli_strs: list, opt: bool) -> tuple[list, int, int]:
        
        # Order the GPauli strings
        pauli_strs = PauliStr.order(pauli_strs)

        # Decompose into elementary gates
        circuit = []
        for pauli in pauli_strs:
            circuit += pauli.decompose()
        
        # Count the CX gates
        cx_count = sum([gate.name == "CX" for gate in circuit])

        if opt:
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
            circuit = opt_circuit
          
        # Remove the identity gates
        circuit = [gate for gate in circuit if not gate.is_identity()]

        # Count the CX gates
        opt_cx_count = sum([gate.name == "CX" for gate in circuit])

        return circuit, cx_count, opt_cx_count

    @staticmethod
    def order(gp_lst: list) -> list:
        if not gp_lst:
            return []
        
        # Work on a copy to avoid messing up the list outside the function
        working_list = gp_lst[:]
        ordered_lst = [working_list.pop(0)] # Start with the first one

        while working_list:
            current = ordered_lst[-1]
            best_dist = float('inf')
            best_idx = 0
            
            for i, candidate in enumerate(working_list):
                # Calculate "distance" (cost to transition between Pauli strings)
                # Minimize the number of qubits that need to change
                d = sum(1 for a, b in zip(current.exps, candidate.exps) if a != b)
                
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            
            # Move the best candidate from working to ordered
            ordered_lst.append(working_list.pop(best_idx))
                
        return ordered_lst


