"""
Here, we build the global stiffness and force matrix using LM.
Note that we are not adding the nodal point loads here.
We will add them in the solve.py code.
"""
import numpy as np

def assembly(K, F, e, ke, fe, LM):
    dofs = LM[:, e]
    K[np.ix_(dofs, dofs)] += ke
    F[dofs] += fe
    return K, F
