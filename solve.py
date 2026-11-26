"""
Here before solving the system of equations that are represented in the
form of martix, we will add the nodal point loads to the force matrix.
"""
import numpy as np

def solve(K, F, model, d=None):
    K = K.copy()
    F = F.copy()

    if d is None:
        d = np.zeros(model.neq)

    # Nodal point loads, if the problem has.
    for dof, value in zip(model.load_dof, model.load_value):
        F[dof] += value

    Edof = model.bc_dof
    Fdof = np.setdiff1d(np.arange(model.neq), Edof)

    d[Edof] = model.bc_value

    K_EE = K[np.ix_(Edof, Edof)]
    K_EF = K[np.ix_(Edof, Fdof)]
    K_FE = K[np.ix_(Fdof, Edof)]
    K_FF = K[np.ix_(Fdof, Fdof)]

    d[Fdof] = np.linalg.solve(
        K_FF,
        F[Fdof] - K_FE @ d[Edof]
    )

    # Residual gives reactions at prescribed displacement DOFs.
    reactions = K @ d - F
    return d, reactions, F
