import numpy as np

L = 8.0
q = 110.0
E = 210e6
I = 120e-6
EI = E * I

x_star = (1.0 + np.sqrt(33.0)) / 4.0
w_ref = 11.0 * x_star * (x_star - 4.0)**2 * (x_star + 2.0) / 60480.0


def exact_deflection(x):
    x = np.asarray(x, dtype=float)
    z = np.minimum(x, L - x)
    return 11.0 * z * (z - 4.0)**2 * (z + 2.0) / 60480.0


def exact_moment(x):
    x = np.asarray(x, dtype=float)
    z = np.minimum(x, L - x)
    return 165.0 * z - 55.0 * z**2


def exact_shear(x):
    x = np.asarray(x, dtype=float)
    V = np.empty_like(x)
    left = x < 4.0
    right = x > 4.0
    V[left] = 165.0 - 110.0 * x[left]
    V[right] = -165.0 + 110.0 * (8.0 - x[right])
    V[np.isclose(x, 4.0)] = np.nan
    return V
