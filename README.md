## What is Qudikit ?
Qudikit is a python library meant to decompose **diagonal qudit unitaries** into **one-qudit** and **two-qudit** gates. It can also generate the circuit diagrams in Latex using the `quantikz` library.

At the moment only circuit for prime dimensions are supported. Support for all dimensions will be added soon. The runtime of the algorithm exponential increases with the dimension d. The library is NOT meant to simulate qudit quantum circuits.

A detailed manuscript describing the general algorithm is currently unavailable. For the specific case of **qutrits** ($d=3$), the method is described in https://arxiv.org/pdf/2507.09781.


## How do I use Qudikit ?

Clone the repository inside your project folder:

```bash
git clone https://github.com/danieletrisciani/qudikit.git
```
Then import the library and provide a diagonal unitary as input. Example:

```python
import numpy as np
from qudikit import Qudikit

d = 3 # Qutrit system
unitary = np.diag([1,0,1,0,1,0,1,0,1]) # A two qutrit system

qk = Quikit(unitary, d)

print(qk) # Prints the gates of the decomposed circuit
```
Example output:
```
CX^1 [c=0, t=1]
EXP 1*Z^1+h.c. [t=1]
CX^2 [c=0, t=1]
```
To get the circuit represented in Latex:
```python
latex = qk.to_latex
print(latex) # Prints the circuit in latex
```
Example output:
```
\newcommand{\cxg}[1]{\gate[style={minimum height=0.5cm}]{\scriptstyle \text{X}^{#1}} }
\begin{quantikz}
& \ctrl{1} & & \ctrl{1} & \\
& \cxg{1} & \gate[style={fill=mycolor_3}]{Z^1 + Z^2} & \cxg{2} &
\end{quantikz}
```

## Planned Features:
- General support for any qudit dimension $d$.
- Possibility to choose arbitrary targets of single qudit gates.
- Decomposition of single qudit gates into $R_z^{(i,j)}(\theta)$ rotations.
- Runtime optimization.
- Support for qudit unitaries that are diagonal up to single qudit rotations.