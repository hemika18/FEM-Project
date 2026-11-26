"""
This is the only file in which changes are to be done in order
to define another continuous Euler-Bernoulli beam problem.
"""
import numpy as np
from global_var import BeamModel

def get_model(ne=16):
    if ne < 2 or ne % 2 != 0:
        raise ValueError("Input should be an even number as number of elements cannot be odd.")

    x = np.linspace(0.0, 8.0, ne+1)

    # It denotes the connection of nodes in each element
    CONNECT = np.vstack((
        np.arange(1, ne+1),
        np.arange(2, ne+2)
    ))

    E = 210e6*np.ones(ne)       # kN/m^2
    I = 120e-6*np.ones(ne)      # m^4
    q = 110.0*np.ones(ne)      # kN/m, assuming downward as positive

    # DOF numbering
    bc_dof = np.array([
        0,                   # w at x=0
        2*(ne//2),           # w at x=4
        2*ne                 # w at x=8
    ])
    bc_value = np.zeros(3)

    # No separate nodal point loads; the full load is the element
    # uniformly distributed load q.
    load_dof = np.array([], dtype=int)
    load_value = np.array([])

    return BeamModel(
        x=x,
        CONNECT=CONNECT,
        E=E,
        I=I,
        q=q,
        bc_dof=bc_dof,
        bc_value=bc_value,
        load_dof=load_dof,
        load_value=load_value
    )
