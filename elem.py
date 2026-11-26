"""
Euler-Bernoulli beam element formulation.

Here, we calculate the shape functions, 
element(local) stiffness and force matrix.

Primary element:
    2-node cubic Hermite beam element
    d_e = [w1, theta1, w2, theta2]^T
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

def hermite_shapes(s, Le):
    N = np.array([
        1 - 3*s**2 + 2*s**3,
        Le*(s - 2*s**2 + s**3),
        3*s**2 - 2*s**3,
        Le*(-s**2 + s**3)
    ], dtype=float)

    d2N_ds2 = np.array([
        -6 + 12*s,
        Le*(-4 + 6*s),
        6 - 12*s,
        Le*(-2 + 6*s)
    ], dtype=float)

    d3N_ds3 = np.array([12, 6*Le, -12, 6*Le], dtype=float)

    B = d2N_ds2/Le**2
    B1 = d3N_ds3/Le**3
    return N, B, B1


def elem(e, model):
    Le = model.le[e]
    EI = model.EI[e]
    q = model.q[e]

    ke = (EI/Le**3)*np.array([
        [12,       6*Le,     -12,       6*Le],
        [6*Le,     4*Le**2,  -6*Le,     2*Le**2],
        [-12,      -6*Le,     12,      -6*Le],
        [6*Le,     2*Le**2,  -6*Le,     4*Le**2]
    ], dtype=float)

    # Consistent nodal load vector for uniform q.
    # Sign convention: q > 0 is downward, w > 0 downward.
    fe = np.array([
        q*Le/2,
        q*Le**2/12,
        q*Le/2,
        -q*Le**2/12
    ], dtype=float)

    return ke, fe


# Higher-order p=5 element
def quintic_shapes(s, Le):
    """
    Quintic C1 interpolation with nodal DOFs:
    [w, theta, w''] at each node.
    """
    N = np.array([
        -(s-1)**3*(6*s**2+3*s+1),
        -Le*s*(s-1)**3*(3*s+1),
        -Le**2*s**2*(s-1)**3/2,
        s**3*(6*s**2-15*s+10),
        -Le*s**3*(s-1)*(3*s-4),
        Le**2*s**3*(s-1)**2/2
    ], dtype=float)

    d2 = np.array([
        -60*s*(s-1)*(2*s-1),
        -12*Le*s*(s-1)*(5*s-3),
        -Le**2*(s-1)*(10*s**2-8*s+1),
        60*s*(s-1)*(2*s-1),
        -12*Le*s*(s-1)*(5*s-2),
        Le**2*s*(10*s**2-12*s+3)
    ], dtype=float)

    d3 = np.array([
        -60*(6*s**2-6*s+1),
        -12*Le*(15*s**2-16*s+3),
        -3*Le**2*(10*s**2-12*s+3),
        60*(6*s**2-6*s+1),
        -12*Le*(15*s**2-14*s+2),
        3*Le**2*(10*s**2-8*s+1)
    ], dtype=float)

    return N, d2/Le**2, d3/Le**3


def elem_p5(e, model):
    Le = model.le[e]
    EI = model.EI[e]
    q = model.q[e]

    # 8-point Gauss integration is exact for the polynomial products here.
    xi, wi = leggauss(8)
    ke = np.zeros((6,6), dtype=float)
    fe = np.zeros(6, dtype=float)

    for z, wt in zip(xi, wi):
        s = (z+1)/2
        J = Le/2
        N, B, _ = quintic_shapes(s, Le)
        ke += EI*np.outer(B, B)*J*wt
        fe += q*N*J*wt

    return ke, fe
