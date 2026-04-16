## What is Qudikit ?
Qudikit is a python library designed to decompose **diagonal qudit unitaries** into **one-qudit** and **two-qudit** gates. It also generate the circuit diagrams in Latex using the `quantikz` library.

### Key features and limitations
1. The library takes a $d^N$ by $d^N$ unitary and returns a circuit composed by CX gates and single qudit rotations over the Z axis.
2. The dimension of the system must be **prime**. Support for **composite** dimensions will be available soon.
3. The library is not designed to run circuit simulations. It focuses on the decomposition of the unitary.
4. There is no hard coded limit in the dimension, but the running time of the algorithm will scale exponentially with it.

A detailed manuscript describing the general algorithm is currently unavailable. For the specific case of **qutrits** ($d=3$), the method is described here: https://arxiv.org/pdf/2507.09781.

## How do I use Qudikit ?

Clone the repository inside your project folder:

```bash
git clone https://github.com/danieletrisciani/qudikit.git
```
Then import the library and provide a diagonal unitary as input. Example:

```python
import numpy as np
from qudikit import Qudikit

d = 3 # The dimension of the system
unitary = np.diag([1,0,1,0,1,0,1,0,1]) # The unitary to decompose

qk = Qudikit(unitary, d) # Returns a string that describe the decomposition

print(qk) # Prints the gates of the decomposed circuit
```

Example output:
```
CX^1 [c=0, t=1]
EXP 1*Z^1+h.c. [t=1]
CX^2 [c=0, t=1]
```
Qudikit can export the library to latex. Example:
```python
latex = qk.to_latex()
print(latex) # Prints the circuit in latex
```
Example output:
```tex
\newcommand{\cxg}[1]{\gate[style={minimum height=0.5cm}]{\scriptstyle \text{X}^{#1}} }
\begin{quantikz}
& \ctrl{1} & & \ctrl{1} & \\
& \cxg{1} & \gate[style={fill=mycolor_3}]{Z^1 + Z^2} & \cxg{2} &
\end{quantikz}
```
